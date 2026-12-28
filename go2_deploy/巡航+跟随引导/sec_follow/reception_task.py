"""One explicitly armed reception, composed from existing services.

No SDK, ROS, velocity publisher, persistent auto-start or second motion owner.
Each navigation leg has a fresh run ID; late responses cannot rearm a stopped task.
"""
import threading
import time
import uuid
import json
from .guidance import evidence


class ReceptionTask:
    def __init__(self, person, guidance, console, clock=time.monotonic):
        self.person, self.guidance, self.console, self.clock = person, guidance, console, clock
        self.lock = threading.RLock()
        self.id = None
        self.active = False
        self.job = None
        self.phase, self.message = 'idle', '保存配置后部署接待任务'
        self.cancelled = threading.Event()
        self.route = []
        self.stop_index = 0
        self.completed_count = 0

    def status(self):
        with self.lock:
            return dict(id=self.id, active=self.active, phase=self.phase, message=self.message,
                        route=[dict(waypoint_id=p['waypoint_id'],name=p['name']) for p in self.route],
                        stop_index=self.stop_index, completed_count=self.completed_count,
                        busy=bool(self.job and self.job.is_alive()))

    def touch(self, body):
        # Compatibility endpoint: browser visibility does not own a deployed task.
        return self.status()

    def _owns(self, tid):
        try:
            self._check(tid)
            return True
        except Exception:
            return False

    def _check(self, tid):
        with self.lock:
            if not self.active or self.id != tid or self.cancelled.is_set():
                raise ValueError('接待已停止或被替换；请重新部署任务')
        target = self.person.status().get('target') or {}
        if (target.get('id'), target.get('updated_at')) != self.target:
            raise ValueError('登记客人已变化，接待已停止')
        if self.person.reception.load()['version'] != self.version:
            raise ValueError('接待配置已变化，请重新部署任务')
        # The task is a camera consumer while travelling to the waiting point.
        # Reuse the capture idle lease even when no browser is viewing it.
        self.person.touch()

    def _phase(self, tid, phase, message):
        self._check(tid)
        with self.lock:
            self.phase, self.message = phase, message
        self._record()

    def _record(self):
        print(json.dumps(dict(event='reception_transition', task_id=self.id,
            phase=self.phase, active=self.active, message=self.message,
            stop_index=self.stop_index, completed_count=self.completed_count,
            waypoint_ids=[p['waypoint_id'] for p in self.route],
            wall_time=time.time()), ensure_ascii=False), flush=True)

    def start(self, body):
        with self.lock:
            if self.active or (self.job and self.job.is_alive()) or self.guidance.status()['active'] or self.guidance.status()['busy']:
                raise ValueError('已有接待或引导任务，请先停止并等待退出')
            if body.get('rear_mount_confirmed') is not True:
                raise ValueError('请确认后相机朝后、定位正确且现场具备运动条件')
            saved = self.person.reception.load()
            if type(body.get('reception_version')) is not int or body['reception_version'] != saved['version']:
                raise ValueError('接待配置已变化，请刷新页面')
            plan = self.person.reception.validate(saved.get('plan') or {})
            if 'waypoint_ids' in body and 'waypoint_id' in body:
                raise ValueError('请只提交一条目的地路线')
            ids=body.get('waypoint_ids') if 'waypoint_ids' in body else [body.get('waypoint_id')]
            available={p['waypoint_id']:p for p in plan['stops']}
            if (not isinstance(ids,list) or not 1<=len(ids)<=20
                    or any(not isinstance(w,str) or w not in available for w in ids)
                    or len(set(ids))!=len(ids)):
                raise ValueError('请选择 1–20 个已保存且不重复的目的地，并确认顺序')
            selection = dict(map_id=plan['map_id'], revision=plan['revision'])
            route=[dict(self.person.destinations.resolve(dict(selection,waypoint_id=wid)),
                        introduction=available[wid].get('introduction','')) for wid in ids]
            destination=route[0]
            waiting = self.person.destinations.resolve(dict(selection, waypoint_id=plan['waiting_id']))
            target = self.person.status().get('target') or {}
            if not target.get('id') or not self.person.recognizer_factory:
                raise ValueError('请先登记接待客人并准备识别模型')
            nav = self.console('status')
            current = nav.get('current') or {}
            if (not current.get('active') or current.get('map_id') != plan['map_id']
                    or (nav.get('status_evidence') or {}).get('freshness') != 'fresh'
                    or nav.get('motion_enabled') is not False or nav.get('starting_request')
                    or nav.get('reception_contract_revision') != 'nav2_reception_v2'):
                raise ValueError('请先重新启动所选地图定位、核对位姿并停止其他任务')
            voice = self.person.reception.voice_request('status')
            if not isinstance(voice.get('settings'), dict):
                raise ValueError('语音服务未就绪，暂不能部署接待')
            self.target = (target['id'], target['updated_at'])
            self.version, self.session_id = saved['version'], current['id']
            self.waiting, self.destination = waiting, destination
            self.route, self.stop_index, self.completed_count = route, 0, 0
            self.id = uuid.uuid4().hex
            self.active = True
            self.cancelled.clear()
            self.phase, self.message = 'preparing', '正在准备接待并前往等待点'
            self._record()
            self.job = threading.Thread(target=self._run, args=(self.id,), daemon=True)
            self.job.start()
            return self.status()

    def stop(self, message='接待任务已取消，等待停车确认'):
        with self.lock:
            self.active = False
            self.phase, self.message = 'stopped', message
            self.cancelled.set()
        self._record()
        self.guidance.stop()
        # Revoke handoff immediately, without waiting for a camera network join.
        with self.person.lock:
            self.person.escort.cancel(message)
        return self.status()

    def _wait_leg(self, tid, guest=False):
        while True:
            self._check(tid)
            state = self.guidance.status()
            if not state['active'] and not state['busy']:
                if state['phase'] == 'arrived': return state
                if guest and state.get('guest_hold') and state.get('navigation_state') == 'guidance_wait':
                    return state
                raise ValueError(state.get('message') or '导航未完成，接待已停止')
            self.cancelled.wait(.1)

    def _start_leg(self, tid, destination, turn=False, guest=False):
        # Serialize arming with stop. A stop arriving just before this call
        # must not be followed by a newly armed navigation run.
        with self.lock:
            self._check(tid)
            if guest:
                self.guidance.start(dict(rear_mount_confirmed=True), supervisor=lambda: self._owns(tid),
                                    destination=destination)
                with self.person.lock:
                    self.person.escort.destination=dict(destination)
            else:
                self.guidance.start_leg(destination, turn=turn, supervisor=lambda: self._owns(tid))

    def _speech(self, tid, text, *, key=None, phase='greeting', message='客人已确认，正在播报问候', timeout=25.):
        self._phase(tid, phase, message)
        key = key or 'reception-'+tid+'-greeting'
        self.person.reception.voice_request('say', dict(id=key, text=text))
        deadline = self.clock()+timeout
        while self.clock() < deadline:
            self._check(tid)
            voice = self.person.reception.voice_request('status')
            rows = [r for r in voice.get('history', []) if r.get('id') == key]
            if rows:
                if rows[-1]['status'] == 'played': return
                if rows[-1]['status'] in ('failed', 'cancelled', 'expired', 'dropped'):
                    raise ValueError('播报未完成，接待保持停止')
            self.cancelled.wait(.2)
        raise ValueError('播报超时，接待保持停止')

    def _handoff(self, tid, valid, progress):
        self._check(tid)
        if not valid(): raise ValueError('前方识别交接已取消')
        self._speech(tid, '您好，欢迎您的到来。请跟随我前往目的地。')
        self._check(tid)
        if not valid(): raise ValueError('前方识别交接已取消')
        self._phase(tid, 'turning', '正在原地转身，随后由后相机确认客人')
        progress(dict(state='turning', message='Nav2 正在完成接待转身'))
        self._start_leg(tid, self.waiting, turn=True)
        self._wait_leg(tid)
        if not valid(): raise ValueError('转身完成后任务已取消')
        progress(dict(state='done', message='转身完成，开始后视核验'))
        self._phase(tid, 'rear', '等待后视相机确认同一客人与有效距离')

    def _idle_nav_check(self, run=None, tid=None):
        # A stale display at a stationary transition is not a failed robot
        # task. Wait for evidence, without replaying a start or narration.
        deadline = self.clock()+120.
        while True:
            if tid is not None:self._check(tid)
            nav = self.console('status')
            if (nav.get('status_evidence') or {}).get('freshness') == 'fresh':break
            if tid is None or self.clock() >= deadline:
                raise ValueError('机载状态持续未更新，保持停止；请检查连接')
            if (nav.get('current') or {}).get('id') != self.session_id:
                raise ValueError('定位会话已变化，接待不会自动继续')
            self.cancelled.wait(.2)
        if ((nav.get('current') or {}).get('id') != self.session_id
                or (nav.get('status_evidence') or {}).get('freshness') != 'fresh'
                or nav.get('state') != 'arrived' or nav.get('motion_enabled') is not False
                or nav.get('starting_request')
                or (run is not None and nav.get('run_id')!=run.get('run_id'))):
            raise ValueError('导航状态已变化或被人工停止，接待不会自动继续')

    def _wait_guest_recovery(self, tid, deadline):
        """Reuse person-service eligibility on one new post-stop frame."""
        stopped_frame=(self.person.status().get('frame') or {}).get('frame_id')
        run=dict(self.guidance.run or {})
        while True:
            self._check(tid)
            if self.clock()>=deadline:
                raise ValueError('客人或许可链路持续不稳定超过120秒，请重新部署接待')
            nav=self.console('status')
            if ((nav.get('current') or {}).get('id')!=run.get('session_id')
                    or nav.get('run_id')!=run.get('run_id')
                    or nav.get('state')!='guidance_wait' or nav.get('motion_enabled') is not False
                    or (nav.get('status_evidence') or {}).get('freshness')!='fresh'):
                raise ValueError('等待期间导航被停止、替换或失联；禁止自动续行')
            current=self.person.status()
            frame=(current.get('frame') or {}).get('frame_id')
            if frame and frame!=stopped_frame and evidence(current,self.guidance.escort_id):
                return
            self.cancelled.wait(.1)

    def _run(self, tid):
        try:
            self._check(tid)
            self.person.stop()
            self._check(tid)
            self.person.reception.voice_request('settings', dict(enabled=True, auto_navigation=True))
            self._check(tid)
            self.person.reception.set_introductions(True)
            self._phase(tid, 'preparing_front', '正在打开前相机，画面就绪后前往等待点')
            self.person.set_source('front_native')
            self.person.start()
            deadline = self.clock()+120.
            while not self.person.status().get('fresh'):
                self._check(tid)
                if self.clock() >= deadline: raise ValueError('前相机120秒内未恢复，接待已停止')
                self.cancelled.wait(.1)
            self._phase(tid, 'to_waiting', '正在前往等待点：'+self.waiting['name'])
            self._start_leg(tid, self.waiting)
            self._wait_leg(tid)
            self._check(tid)
            self.person.handoff_runner = lambda valid, progress: self._handoff(tid, valid, progress)
            self._phase(tid, 'front', '已到等待点，等待前相机就绪并识别客人；确认后自动继续')
            deadline = self.clock()+120.
            while True:
                self._check(tid)
                self._idle_nav_check(tid=tid)
                with self.lock:
                    self._check(tid)
                    armed = self.person.escort_start(dict(destination=self.destination, reception_version=self.version,
                                              turn=True, rear_mount_confirmed=True), prepare_identity=True)
                if armed is not None:
                    break
                if self.clock() >= deadline:
                    raise ValueError('已到等待点，但前相机120秒内未恢复，接待已停止')
                self.cancelled.wait(.1)
            checked = 0.
            while True:
                self._check(tid)
                status = self.person.status()
                p = status.get('escort_preview') or {}
                if not p.get('enabled'): raise ValueError(p.get('reason') or '人物交接已退出')
                if evidence(status, p.get('session_id')): break
                if self.phase in ('front', 'rear') and self.clock()-checked > .5:
                    self._idle_nav_check(tid=tid); checked = self.clock()
                self.cancelled.wait(.1)
            for index,destination in enumerate(self.route):
                with self.lock:
                    self._check(tid)
                    self.stop_index=index;self.destination=destination
                label='%d/%d：%s'%(index+1,len(self.route),destination['name'])
                self._phase(tid, 'guiding', '正在引导至 '+label)
                self._start_leg(tid, self.destination, guest=True)
                recovery_deadline=None
                while True:
                    result = self._wait_leg(tid, guest=True)
                    if result['phase'] == 'arrived': break
                    # Same elapsed budget for retries within this one leg.
                    if recovery_deadline is None:recovery_deadline=self.clock()+120.
                    self._phase(tid, 'guest_wait', '已停车，等待同一客人的新画面与有效距离')
                    self._wait_guest_recovery(tid,recovery_deadline)
                    self._phase(tid, 'guiding', '目标与距离已恢复，继续引导至 '+label)
                    self._start_leg(tid, self.destination, guest=True)
                run=dict(self.guidance.run or {})
                if not run.get('run_id') or run.get('session_id')!=self.session_id:
                    raise ValueError('到点任务编号未确认，保持停止')
                self._idle_nav_check(run, tid=tid)
                # Identical ID to the existing arrival observer: whichever
                # submits first owns the single narration, never a duplicate.
                key=self.session_id+':'+run['run_id']+':done'
                self._speech(tid,destination.get('introduction') or '已到达'+destination['name']+'。',
                    key=key,phase='introducing',message='已到达 '+label+'，正在播报介绍',timeout=60.)
                self._check(tid)
                self._idle_nav_check(run, tid=tid)
                with self.lock:self.completed_count=index+1
            self._phase(tid, 'arrived', '全部 %d 个目的地引导及介绍已完成'%len(self.route))
            with self.lock: self.active = False
        except Exception as exc:
            self.stop(str(exc)[:240])
        finally:
            with self.person.lock:
                self.person.handoff_runner = None
                self.person.escort.cancel('本次接待已结束')

    def close(self):
        self.stop()
        if self.job: self.job.join(timeout=3)
