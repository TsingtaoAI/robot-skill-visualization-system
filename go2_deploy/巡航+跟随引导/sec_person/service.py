"""Lifecycle and observation state. Importing does not start processes or sensors."""
import math
import threading
import time
import uuid
from collections import deque
from .enrollment import Enrollment
from .front_transport import FrontFrameUnavailable
from .qwen_jobs import QwenJobs
from .qwen_review import Context
from .identity_assist import IdentityAssist
from .identity_diagnostics import IdentityDiagnostics, assist_status
from pathlib import Path
import io
from sec_common.guidance_policy import OBSERVATION_SECONDS, observation_age_ms
from sec_follow.reception import Reception
from sec_follow.preview import evaluate as follow_preview
from sec_follow.escort import EscortPreview, observation


def validate_packet(meta, jpeg):
    if meta.get('version') != 1 or (meta.get('width'), meta.get('height')) != (640, 480):
        raise ValueError('相机协议版本或尺寸不匹配')
    if not jpeg.startswith(b'\xff\xd8') or not jpeg.endswith(b'\xff\xd9'):
        raise ValueError('彩色帧格式错误')
    items = meta.get('detections')
    if not isinstance(items, list) or len(items) > 20:
        raise ValueError('人物检测结果异常')
    ids = set()
    for d in items:
        box = d.get('box', [])
        if (type(d.get('id')) is not int or d['id'] in ids or len(box) != 4
                or any(type(x) is not int for x in box)
                or not (0 <= box[0] < box[2] <= 640 and 0 <= box[1] < box[3] <= 480)):
            raise ValueError('人物框越界或编号重复')
        ids.add(d['id'])
        for key in ('confidence', 'bearing_deg'):
            if type(d.get(key)) not in (float, int) or not math.isfinite(d[key]):
                raise ValueError('人物测量值异常')
        if not 0 <= d['confidence'] <= 1:
            raise ValueError('置信度越界')
        depth = d.get('distance_m')
        if depth is not None and (type(depth) not in (int, float) or not math.isfinite(depth) or not 0.3 <= depth <= 8):
            raise ValueError('人物距离异常')


class PersonService:
    def __init__(self, factory, data, clock=time.monotonic, recognizer_factory=None,
                 front_factory=None, destinations=None, turn_factory=None):
        self.factory, self.clock = factory, clock
        self.enrollment = Enrollment(data)
        self.lock = threading.RLock()
        self.lifecycle = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.frames = deque(maxlen=12)
        self.phase, self.error = 'stopped', ''
        self.last_viewer = clock()
        self.count, self.started = 0, clock()
        self.recognizer_factory = recognizer_factory
        self.identity_enabled = False
        self.identity_epoch = 0
        self.identity_error = ''
        self.preview_enabled = False
        self.source = 'depth'
        self.front_factory = front_factory
        self.destinations = destinations
        self.escort = EscortPreview(clock)
        self._handoff_stopping = False
        self.qwen = QwenJobs(Path(data) / "qwen_config.json")
        self.reception = None
        self.assist = IdentityAssist()
        self.identity_audit = IdentityDiagnostics(Path(data)/'identity_events.jsonl')
        self.assist_diagnostic = None
        self.assist_binding = None
        self.turn_factory = turn_factory
        self.turn_requested = False
        self.turn_state = dict(state='idle')
        self.handoff_runner = None  # Optional reception coordinator; no SDK dependency.
        self.reconnect_count = 0

    def start(self):
        with self.lifecycle, self.lock:
            if self.thread and self.thread.is_alive():
                return self.status()
            self.stop_event.clear(); self.frames.clear()
            self.preview_enabled = False
            self.phase, self.error = 'starting', ''
            self.reconnect_count = 0
            self.identity_epoch += 1
            self.count, self.started, self.last_viewer = 0, self.clock(), self.clock()
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
            return self.status()

    def _run(self):
        transport = None
        recognizer, identity_epoch = None, -1
        try:
            source = self.source
            previous = -1
            failures = 0
            while not self.stop_event.is_set():
                if not self.escort.enabled and self.clock() - self.last_viewer > 20:
                    break
                if source != self.source:
                    break
                opening = transport is None
                if opening:
                    # Factory errors are configuration errors. Connection and
                    # warm-up errors from start() belong to the retry loop.
                    transport = (self.front_factory if source == 'front_native' else self.factory)()
                try:
                    if opening:
                        if self.stop_event.is_set():break
                        transport.start()
                    meta, jpeg, elapsed = transport.pull(startup=previous < 0)
                except FrontFrameUnavailable as exc:
                    # A missed HTTP frame or a fully consumed stale reply does
                    # not break the SSH detector pipe. Never reuse old evidence.
                    with self.lock:
                        self.frames.clear()
                        self.phase, self.error = 'waiting', '等待前相机新画面：' + str(exc)[-100:]
                        self.identity_epoch += 1
                        self.assist.lose()
                        self.status()
                    self.identity_audit.record('front_frame_discarded', dict(
                        source=source, reason=str(exc)[-100:]), sampled=True)
                    if self.stop_event.wait(.05):break
                    continue
                except (TimeoutError, OSError, RuntimeError, EOFError) as exc:
                    # Clear evidence before a potentially slow SSH/process close.
                    # A restarted camera has a new epoch: cached boxes and cloud
                    # replies cannot become permissions on a new stream.
                    with self.lock:
                        self.frames.clear();self.phase='reconnecting';self.error='相机正在自动重连：'+str(exc)[-160:]
                        self.identity_epoch+=1;self.assist.lose()
                        self.status()
                    failures += 1
                    self.reconnect_count+=1
                    self.identity_audit.record('camera_reconnect',dict(source=source,attempt=self.reconnect_count,error=str(exc)[-160:]))
                    transport.close();transport=None
                    if self.stop_event.wait(min(3.,.5*failures)):break
                    recognizer,identity_epoch,previous=None,-1,-1
                    continue
                validate_packet(meta, jpeg)
                source_frame = meta.get('source_frame')
                if type(source_frame) is not int or source_frame <= previous:
                    raise ValueError('相机帧编号没有前进')
                previous = source_frame
                # Source identity is assigned by the selected factory, not the browser.
                meta = dict(meta, source=source, depth_available=source == 'depth')
                # Camera acquisition cannot precede the worker's request receipt.
                # Use its conservative bound; retain full RTT separately for diagnostics.
                observed_elapsed = meta.pop('_observation_age_s', elapsed)
                if observed_elapsed > 1.5:
                    with self.lock:
                        self.phase = 'waiting'; self.frames.clear()
                    if recognizer:
                        recognizer.reset()
                    continue
                frame = dict(meta, _jpeg=jpeg)
                recognition_began = self.clock()
                with self.lock:
                    enabled = self.identity_enabled
                    epoch, target = self.identity_epoch, self.enrollment.target
                    identity_error = self.identity_error
                identity = dict(state='disabled', target_detection_id=None, scores=[])
                onboard=frame.get('onboard_guest') or {}
                locally_owned=(enabled and source=='depth' and onboard.get('approved_track')
                    and onboard.get('target_key')==[target.get('id'),target.get('updated_at')])
                if enabled and not locally_owned:
                    if identity_error:
                        identity = dict(state='error', target_detection_id=None, scores=[])
                    else:
                        try:
                            if recognizer is None:
                                recognizer = self.recognizer_factory()
                            if identity_epoch != epoch:
                                recognizer.reset(); identity_epoch = epoch
                            identity = recognizer.observe(frame, target, self.clock())
                        except Exception as exc:
                            identity = dict(state='error', target_detection_id=None, scores=[])
                            with self.lock:
                                if epoch == self.identity_epoch:
                                    self.identity_error = str(exc)[-200:]
                identity['processing_ms'] = round((self.clock()-recognition_began)*1000, 1)
                recognition_elapsed = self.clock()-recognition_began
                total_elapsed = elapsed + recognition_elapsed
                observed_elapsed += recognition_elapsed
                with self.lock:
                    if self.stop_event.is_set() or epoch != self.identity_epoch:
                        continue  # Enrollment/disable happened during inference; discard old identity.
                    if observed_elapsed > 1.5:
                        self.phase = 'waiting'; self.frames.clear()
                        if recognizer:
                            recognizer.reset()
                        continue
                    frame = dict(meta, frame_id=uuid.uuid4().hex,
                                 request_ms=round(total_elapsed * 1000, 1),
                                 observation_age_ms=round(observed_elapsed * 1000, 1),
                                 identity=identity, _received=self.clock(), _jpeg=jpeg)
                    self._assist_frame(frame, getattr(recognizer, 'candidates', []) if enabled and len(meta['detections']) == 1 else [])
                    if enabled and source == 'depth' and frame.get('onboard_guest'):
                        guest=frame['onboard_guest']
                        key=[target.get('id'),target.get('updated_at')]
                        if (guest.get('target_key')!=key or not guest.get('approved_track')) and frame['identity'].get('state')=='matched' and hasattr(transport,'approve'):
                            transport.approve(frame,frame['identity'].get('target_detection_id'),key)
                    self.frames.append(frame); self.phase = 'running'; self.error = ''
                    failures = 0
                    self.count += 1
                    # Advance rehearsal evidence on every accepted frame, even
                    # when a browser is slow. Re-reading the same frame cannot
                    # add confirmations; status reads also expire stale evidence.
                    if self.escort.enabled:
                        self.status()
                ticket = self._auto_handoff_ticket()
                if ticket is not None:
                    # Switch inside the existing acquisition worker: no second
                    # controller thread, self-join, or simultaneous GPU source.
                    transport.close()
                    transport = None
                    if self.turn_requested:
                        def valid():
                            with self.lock:
                                return (not self.stop_event.is_set() and self.escort.enabled
                                        and self.identity_enabled
                                        and ticket == (self.identity_epoch, self.escort.session_id, self.escort.target_key))
                        def progress(value):
                            with self.lock:
                                self.turn_state = dict(value)
                        try:
                            runner = self.handoff_runner or self.turn_factory().run
                            runner(valid, progress)
                        except Exception as exc:
                            with self.lock:
                                self.turn_state = dict(state='failed', message=str(exc)[-200:])
                                self.escort.cancel('转身中止：'+str(exc)[-160:])
                            break
                    with self.lock:
                        if not self._accept_auto_handoff(ticket):
                            break
                        source = 'depth'
                    if self.stop_event.is_set():
                        break
                    recognizer, identity_epoch, previous = None, -1, -1
                    continue
                self.stop_event.wait(max(0, 0.1 - total_elapsed))
        except Exception as exc:
            with self.lock:
                self.error = str(exc)[-300:]; self.phase = 'error'
        finally:
            try:
                if transport is not None:
                    if self.stop_event.is_set() and hasattr(transport,'release'):transport.release()
                    transport.close()
            finally:
                with self.lock:
                    self.frames.clear()
                    self.identity_enabled = False
                    self.preview_enabled = False
                    self.identity_epoch += 1
                    if not self._handoff_stopping:
                        self.escort.cancel('采集已退出，带路预演结束')
                    if self.phase != 'error':
                        self.phase = 'stopped'

    def _auto_handoff_ticket(self):
        with self.lock:
            if (self.stop_event.is_set() or self.source != 'front_native'
                    or not self.escort.enabled or self.escort.handed_off):
                return None
            status = self.status()
            if not self.escort.enabled or observation(status, 'front_native', self.escort.target_key)[0] is None:
                return None
            self.escort.handoff(status)
            frame=status.get('frame') or {}
            identity=frame.get('identity') or {}
            self.identity_audit.record('front_handoff_accepted',dict(
                source=self.source,escort_session=self.escort.session_id,
                frame_id=frame.get('frame_id'),confirmed_by=identity.get('confirmed_by'),
                qwen_job=identity.get('lock_job')))
            self.frames.clear()
            self.phase = 'switching'
            return (self.identity_epoch, self.escort.session_id, self.escort.target_key)

    def _accept_auto_handoff(self, ticket):
        # Called under lock only after the old source has fully closed. Stop,
        # enrollment/identity changes, cancellation or timeout invalidate it.
        self.status()
        current = (self.identity_epoch, self.escort.session_id, self.escort.target_key)
        if (self.stop_event.is_set() or not self.escort.enabled
                or not self.identity_enabled or ticket != current):
            return False
        self.source = 'depth'
        self.phase = 'starting'
        self.identity_epoch += 1
        self.identity_error = ''
        self.frames.clear()
        self.count, self.started = 0, self.clock()
        self.status()  # Start the rear camera's clock now, even with no browser.
        return True

    def stop(self):
        with self.lifecycle:
            # Revoke visible evidence before waiting for network/process exit.
            with self.lock:
                self.stop_event.set()
                self.phase = 'stopping'
                self.frames.clear()
                self.identity_enabled = self.preview_enabled = False
                self.identity_epoch += 1
                if not self._handoff_stopping:
                    self.escort.cancel('检测已停止，带路预演结束')
            if self.thread:
                self.thread.join(timeout=22)
                if self.thread.is_alive():
                    raise RuntimeError('采集进程正在退出，请稍后重试')
            with self.lock:
                self.frames.clear(); self.phase = 'stopped'
                self.identity_enabled = False; self.identity_epoch += 1
                self.preview_enabled = False
                if not self._handoff_stopping:
                    self.escort.cancel('检测已停止，带路预演结束')
            return self.status()

    def touch(self):
        with self.lock:
            self.last_viewer = self.clock()

    def status(self):
        with self.lock:
            frame = self.frames[-1] if self.frames else None
            age = self.clock() - frame['_received'] if frame else None
            fresh = frame is not None and age + observation_age_ms(frame) / 1000 <= 1.5
            public = {k: v for k, v in frame.items() if not k.startswith('_')} if fresh else None
            result = dict(phase=self.phase, error=self.error, fresh=fresh, frame=public,
                        reconnect_count=self.reconnect_count,
                        source=self.source, front_available=self.front_factory is not None,
                        age_ms=round(age * 1000) if age is not None else None,
                        fps=round(self.count / max(.1, self.clock()-self.started), 1),
                        target=self.enrollment.summary(), motion_enabled=self.turn_state.get('state') in ('turning','settling'),
                        identity_matching=self.identity_enabled,
                        identity_available=self.recognizer_factory is not None,
                        identity_error=self.identity_error,
                        turn=dict(self.turn_state), turn_available=self.turn_factory is not None,
                        identity=public.get('identity') if public else dict(
                            state='waiting' if self.identity_enabled else 'disabled', target_detection_id=None),
                        stage='appearance_matching', model='YOLO26n / TensorRT FP16')
            result['follow_preview'] = follow_preview(result, self.preview_enabled)
            result['escort_preview'] = self.escort.update(result)
            if self.turn_requested:
                result['escort_preview'].update(mode='turn_handoff_experiment', camera_mount='rear_confirmed',
                                               motion_enabled=result['motion_enabled'])
            return result

    def set_source(self, source):
        with self.lifecycle, self.lock:
            if source not in ('depth', 'front_native'):
                raise ValueError('相机来源无效')
            if self.thread and self.thread.is_alive():
                raise ValueError('请先停止检测，再切换相机')
            if source == 'front_native' and self.front_factory is None:
                raise ValueError('前视识别适配尚未安装')
            self.escort.cancel('相机来源已更换，请重新开始预演')
            self.source = source
            self.identity_enabled = self.preview_enabled = False
            self.identity_epoch += 1
            self.frames.clear()
            return self.status()

    def escort_start(self, body, *, prepare_identity=False):
        """Arm handoff; task callers may wait (None) for a live front frame."""
        if self.destinations is None:
            raise ValueError('目的地读取尚未配置')
        destination = self.destinations.resolve(body.get('destination'))
        if 'reception_version' in body:
            saved = self.reception.load() if self.reception else {}
            plan = saved.get('plan') or {}
            if (type(body['reception_version']) is not int or saved.get('version') != body['reception_version']
                    or plan.get('map_id') != destination['map_id'] or plan.get('revision') != destination['revision']
                    or destination['waypoint_id'] not in [p['waypoint_id'] for p in plan.get('stops', [])]):
                raise ValueError('接待配置已变化，请重新加载并保存后开始')
        with self.lifecycle, self.lock:
            if type(body.get('turn', False)) is not bool:
                raise ValueError('转身开关无效')
            if body.get('turn') and (self.turn_factory is None or body.get('rear_mount_confirmed') is not True):
                raise ValueError('请先确认后相机已固定朝后，且转身模块已安装')
            if self.preview_enabled:
                raise ValueError('请先结束原跟随预演')
            if prepare_identity:
                if self.escort.enabled:
                    raise ValueError('已有带路任务，请先停止')
                if self.source != 'front_native':
                    raise ValueError('前相机已被切换，接待已停止')
                if self.phase in ('error', 'stopped', 'stopping'):
                    raise ValueError(self.error or '前相机已停止，接待已停止')
                if self.phase != 'running' or not self.status()['fresh']:
                    return None
                # Enable and arm under the same camera locks: a transient
                # reconnect cannot slip between readiness and set_identity.
                self.set_identity(True)
            self.escort.start(destination, self.status())
            self.turn_requested = body.get('turn', False)
            self.turn_state = dict(state='armed' if self.turn_requested else 'idle')
            return self.status()

    def escort_handoff(self):
        with self.lifecycle:
            with self.lock:
                if self.turn_requested:
                    raise ValueError('转身任务由自动流程交接，请勿跳过转身')
                self.escort.handoff(self.status())
                self._handoff_stopping = True
            try:
                self.stop()
            except Exception:
                with self.lock:
                    self.escort.cancel('相机切换失败，请重新开始预演')
                raise
            finally:
                with self.lock:
                    self._handoff_stopping = False
            with self.lock:
                self.source = 'depth'
                self.identity_enabled = True
                self.identity_error = ''
                self.identity_epoch += 1
                # New acquisition thread creates a new matcher; front-camera
                # continuity/detection IDs cannot confirm a rear-camera target.
                return self.start()

    def escort_stop(self):
        with self.lifecycle, self.lock:
            self.escort.cancel()
            return self.status()

    def set_preview(self, enabled):
        with self.lock:
            if type(enabled) is not bool:
                raise ValueError('预演开关必须为布尔值')
            if enabled and (self.source != 'depth' or self.escort.enabled):
                raise ValueError('原跟随预演需要深度相机，且不能与带路预演同时开启')
            if enabled and (self.phase != 'running' or not self.identity_enabled
                            or not self.enrollment.target):
                raise ValueError('请先启动检测、登记目标并开启目标识别')
            self.preview_enabled = enabled
            return self.status()

    def frame(self, frame_id):
        with self.lock:
            f = next((f for f in self.frames if f['frame_id'] == frame_id), None)
            if f is None or self.clock() - f['_received'] + observation_age_ms(f) / 1000 > 1.5:
                raise ValueError('画面已过期，请在最新画面中重新选择')
            return f

    def enroll(self, body):
        with self.lock:
            if self.identity_enabled:
                raise ValueError('请先关闭目标识别，再修改登记样本')
            if self.phase != 'running':
                raise ValueError('请先启动检测并等待新画面')
            frame = self.frame(body.get('frame_id'))
            result = self.enrollment.save(frame, body.get('detection_id'), body.get('view'), body.get('label'))
            self.identity_epoch += 1; self.identity_error = ''; self.frames.clear()
            return result

    def clear(self):
        with self.lifecycle, self.lock:
            self.enrollment.clear()
            self.identity_enabled = False; self.identity_epoch += 1
            self.preview_enabled = False
            self.escort.cancel('登记已清除，带路预演结束')
            self.identity_error = ''; self.frames.clear()

    def set_identity(self, enabled):
        with self.lifecycle, self.lock:
            if type(enabled) is not bool:
                raise ValueError('身份识别开关必须为布尔值')
            if enabled and (self.phase != 'running' or not self.recognizer_factory or not self.enrollment.target):
                raise ValueError('请先启动检测、登记目标，并确认 ReID 模型可用')
            self.identity_enabled = enabled; self.identity_epoch += 1
            self.escort.cancel('身份识别设置已变化，请重新开始带路预演')
            self.preview_enabled = False
            self.identity_error = ''; self.frames.clear()
            return self.status()

    def qwen_binding(self):
        with self.lock:
            target = self.enrollment.summary() or {}
            return (self.identity_epoch, self.source, target.get('id'), target.get('updated_at'),
                    self.escort.session_id, self.qwen.revision)

    def _assist_frame(self, frame, candidates):
        """Under service lock; cloud worker only writes its own job mailbox."""
        binding = self.qwen_binding()
        state = self.qwen.status(binding)
        enabled = self.identity_enabled and state['enabled'] and state['automatic']
        local_identity = frame['identity']
        guest=frame.get('onboard_guest') or {}
        target=self.enrollment.summary() or {}
        onboard=(self.identity_enabled and self.source=='depth' and guest.get('approved_track')
                 and guest.get('target_key')==[target.get('id'),target.get('updated_at')])
        if onboard:
            selected=next((d for d in frame['detections'] if d.get('track_token')==guest['approved_track']),None)
            identity=dict(state='matched' if selected else 'searching',
                target_detection_id=selected['id'] if selected else None,
                confirmed_by='onboard_track',cloud_track='confirmed' if selected else 'temporarily_missing',
                lock_reason='机载连续跟踪' if selected else '短暂离开视野，机载保留身份')
            candidate=None
        else:
            identity, candidate = self.assist.update(candidates, local_identity, binding,
                                                self.clock(), state.get('job'), enabled,
                                                observations=frame['detections'],
                                                require_review=self.source=='front_native')
        frame['identity'] = identity
        self.assist_diagnostic = assist_status(self.assist,state,local_identity,identity,
            len(candidates),observation_age_ms(frame),self.clock(),enabled)
        if onboard:
            self.assist_diagnostic.update(reason=identity['lock_reason'],track=guest['approved_track'],owner='onboard')
        self.assist_binding = binding
        self.assist_diagnostic.update(source=self.source,escort_session=self.escort.session_id,
            escort_phase=self.escort.phase,frame_id=frame['frame_id'],
            detections=len(frame['detections']),request_ms=frame['request_ms'],
            observation_age_ms=observation_age_ms(frame),
            depth_quality=[d.get('depth_quality') for d in frame['detections']],
            distances_m=[d.get('distance_m') for d in frame['detections']],
            similarity=local_identity.get('similarity'))
        if self.identity_enabled:
            self.identity_audit.record('identity_frame',self.assist_diagnostic,sampled=True)
        if candidate is None or state['busy'] or observation_age_ms(frame) >= OBSERVATION_SECONDS*1000:
            return
        from PIL import Image
        target = self.enrollment.summary()
        refs = [self.enrollment.sample(v) for v in target['views']]
        with Image.open(io.BytesIO(frame['_jpeg'])) as image:
            buffer = io.BytesIO()
            image.crop(tuple(candidate['box'])).convert('RGB').save(buffer, format='JPEG', quality=90)
        context = Context(frame['frame_id'], target['id'], str(target['updated_at']), self.source, candidate['id'])
        try:
            job = self.qwen.start('auto', refs, buffer.getvalue(), context, binding)['job']
        except ValueError:
            return  # Configuration change or another request; never stop acquisition.
        self.assist.submitted(job, vars(context).copy(), self.clock())
        self.assist_diagnostic.update(reason='已自动提交 Qwen，等待复核结果',pending_job=job['id'])

    def qwen_status(self):
        with self.lock:
            result=self.qwen.status(self.qwen_binding())
            result['assist']=dict(self.assist_diagnostic) if self.assist_diagnostic else None
            if result['assist'] and self.assist_binding != self.qwen_binding():
                result['assist'].update(reason='识别状态已变化，等待当前相机的新诊断',stale=True)
            return result

    def qwen_review(self, body):
        from PIL import Image
        with self.lock:
            frame = self.frame(body.get('frame_id'))
            if type(body.get('detection_id')) is not int:
                raise ValueError('请选择要复核的人物框')
            detection = next((d for d in frame['detections'] if d['id'] == body['detection_id']), None)
            target = self.enrollment.summary()
            if detection is None or not target:
                raise ValueError('请先登记目标并选择当前画面中的人物')
            refs = [self.enrollment.sample(v) for v in target['views']]
            with Image.open(io.BytesIO(frame['_jpeg'])) as image:
                buffer=io.BytesIO();image.crop(tuple(detection['box'])).convert('RGB').save(buffer,format='JPEG',quality=90)
            context=Context(frame['frame_id'],target['id'],str(target['updated_at']),self.source,detection['id'])
            binding=self.qwen_binding()
            return self.qwen.start('review',refs,buffer.getvalue(),context,binding)
