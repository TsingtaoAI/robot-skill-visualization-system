"""Stationary escort rehearsal: identity handoff and distance supervision only.

No navigator, velocity or actuator is reachable here. A successful observation
is evidence for commissioning, never a permission to drive a robot.
"""
import math
import time
import uuid
from sec_common.guidance_policy import OBSERVATION_SECONDS, START_CONFIRM_SECONDS, observation_age_ms

MAX_AGE_MS = OBSERVATION_SECONDS * 1000
WAIT_DISTANCE_M = 4.
RESUME_DISTANCE_M = 4.
MIN_DISTANCE_M = .8
RESUME_MIN_M = 1.2
CONFIRM_SECONDS = START_CONFIRM_SECONDS
HANDOFF_SECONDS = 60.
REAR_OPEN_SECONDS = 120.
REAR_CONFIRM_SECONDS = 120.


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def observation(status, source, target_key):
    """Require the same immutable gallery and an exact, fresh matching frame."""
    target = status.get('target') or {}
    if (target.get('id'), target.get('updated_at')) != target_key:
        return None, '登记目标已变化，请重新开始'
    frame = status.get('frame') or {}
    if (status.get('source') != source or frame.get('source') != source
            or status.get('phase') != 'running' or status.get('fresh') is not True
            or status.get('identity_matching') is not True):
        return None, '等待正确相机的新鲜识别画面'
    age, request = status.get('age_ms'), observation_age_ms(frame)
    if not finite(age) or not finite(request) or min(age, request) < 0 or age + request >= MAX_AGE_MS:
        return None, '识别数据已过期，等待新画面'
    identity = frame.get('identity') or {}
    if identity.get('state') != 'matched':
        return None, '目标未确认、丢失或有歧义，等待同一目标'
    did = identity.get('target_detection_id')
    items = frame.get('detections')
    if not isinstance(items, list) or type(did) is not int:
        return None, '目标与当前画面不对应'
    found = [d for d in items if isinstance(d, dict) and type(d.get('id')) is int and d['id'] == did]
    if len(found) != 1 or not isinstance(frame.get('frame_id'), str) or not frame['frame_id']:
        return None, '目标与当前画面不唯一'
    return dict(found[0], frame_id=frame['frame_id'], valid_for_ms=MAX_AGE_MS-age-request), ''


class EscortPreview:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.enabled = False
        self.phase = 'disabled'
        self.reason = '带路预演未开启'
        self.destination = None
        self.target_key = None
        self.session_id = None
        self.front_confirmed = False
        self.rear_confirmed = False
        self.handed_off = False
        self.front_until = 0.
        self.rear_stage = None
        self._reset_evidence()

    def _reset_evidence(self):
        self.good_since = None
        self.last_good = None
        self.last_frame = None
        self.good_frames = 0
        self.allowed = False
        self.carry_until = 0.
        self.carry_distance = None
        self.carry_frame = None

    def _carry(self, result, status, permitted):
        frame=status.get('frame') or {}
        remaining=self.carry_until-self.clock()
        if not (permitted and self.rear_confirmed and remaining>0
                and status.get('source')=='depth' and frame.get('source')=='depth'
                and status.get('phase')=='running' and status.get('fresh') is True
                and status.get('identity_matching') is True and frame.get('depth_available') is True
                and self.carry_distance is not None and 1.2<=self.carry_distance<=3.):
            return False
        # Never issue a new deadline from a missing/invalid frame.
        self.phase='eligible';self.allowed=True
        self.reason='短暂观测缺口，沿用上一有效观测的剩余时间'
        result.update(phase=self.phase,reason=self.reason,valid_for_ms=remaining*1000,
                      observation_state='brief_gap',last_distance_m=self.carry_distance)
        return True

    def _remember(self, selected, distance):
        deadline=self.clock()+selected['valid_for_ms']/1000
        if self.carry_frame==selected['frame_id']:
            self.carry_until=min(self.carry_until,deadline)
        else:
            self.carry_until=deadline;self.carry_frame=selected['frame_id']
        self.carry_distance=distance

    def start(self, destination, status):
        if self.enabled:
            raise ValueError('请先结束当前带路预演')
        target = status.get('target') or {}
        if (status.get('source') != 'front_native' or status.get('phase') != 'running'
                or status.get('identity_matching') is not True or not target.get('id')
                or not finite(target.get('updated_at'))):
            raise ValueError('请先使用机身前视相机启动检测，并开启已登记目标的识别')
        self.target_key = (target['id'], target['updated_at'])
        self.destination = dict(destination)
        self.enabled = True
        self.session_id = uuid.uuid4().hex
        self.phase, self.reason = 'awaiting_front', '等待前视相机确认指定人物'
        self.front_confirmed = self.handed_off = False
        self.rear_confirmed = False
        self.front_until = 0.  # Reception waits indefinitely; handoff is bounded.
        self.rear_stage = None
        self._reset_evidence()
        return self.update(status)

    def cancel(self, reason='带路预演已结束'):
        if self.enabled:
            self.phase, self.reason = 'cancelled', reason
        self.enabled = False
        self._reset_evidence()

    def handoff(self, status):
        self.update(status)
        if not self.enabled or not self.front_confirmed or self.handed_off:
            raise ValueError('先由前视相机确认目标，再进行一次深度相机接续核验')
        self.handed_off = True
        self._reset_evidence()

    def update(self, status):
        result = dict(enabled=self.enabled, phase=self.phase, reason=self.reason,
                      automatic_handoff=True,
                      session_id=self.session_id, destination=self.destination,
                      target_id=self.target_key[0] if self.target_key else None,
                      front_confirmed=self.front_confirmed, handed_off=self.handed_off,
                      motion_enabled=False, executable=False, mode='stationary_rehearsal',
                      camera_mount='unverified', distance_m=None, valid_for_ms=0.,
                      distance_semantics='estimated_horizontal_camera_range',
                      wait_distance_m=WAIT_DISTANCE_M, resume_distance_m=RESUME_DISTANCE_M)
        if not self.enabled:
            return result
        target = status.get('target') or {}
        if (target.get('id'), target.get('updated_at')) != self.target_key:
            self.cancel('登记目标已变化，预演已结束')
            return self.update(status)
        if self.front_confirmed and not self.rear_confirmed:
            now = self.clock()
            if now >= self.front_until:
                reason = {
                    None: '前视确认后未能及时完成切换，请重新开始接待',
                    'opening': '后相机启动超时，120 秒内未收到有效画面，请检查 D435i 连接',
                    'confirming': '后视核验超时，120 秒内未确认同一客人与有效距离，请重新开始接待',
                }[self.rear_stage]
                self.cancel(reason)
                return self.update(status)
            if self.handed_off and status.get('source') == 'depth':
                # Switch once after the turn. Reconnects and repeated status
                # reads cannot refresh either deadline or grant motion.
                if self.rear_stage is None:
                    self.rear_stage = 'opening'
                    self.front_until = now + REAR_OPEN_SECONDS
                if (self.rear_stage == 'opening' and status.get('phase') == 'running'
                        and status.get('fresh') is True
                        and (status.get('frame') or {}).get('source') == 'depth'):
                    self.rear_stage = 'confirming'
                    self.front_until = now + REAR_CONFIRM_SECONDS
        source = 'depth' if self.handed_off else 'front_native'
        selected, reason = observation(status, source, self.target_key)
        if not self.handed_off:
            if selected and not self.front_confirmed:
                self.front_confirmed = True
                self.front_until = self.clock() + HANDOFF_SECONDS
            self.phase = 'awaiting_rear' if self.front_confirmed else 'awaiting_front'
            self.reason = ('前方身份已核验；将自动切换深度相机，重新核验同一目标'
                           if self.front_confirmed else reason)
        elif selected is None:
            identity=(status.get('frame') or {}).get('identity') or {}
            missing=(identity.get('cloud_track')=='temporarily_missing'
                     or identity.get('tracking_state')=='temporarily_missing')
            if self._carry(result,status,missing and identity.get('state') in ('lost','searching')):
                return result
            self._reset_evidence()
            self.phase = 'waiting' if self.phase not in ('awaiting_front', 'awaiting_rear') else 'awaiting_rear'
            self.reason = '后相机正在启动或重连，等待首帧画面' if self.rear_stage == 'opening' else reason
        else:
            depth, angle = selected.get('distance_m'), selected.get('bearing_deg')
            frame = status.get('frame') or {}
            valid = (frame.get('depth_available') is True and finite(depth) and .3 <= depth <= 8
                     and finite(angle) and abs(angle) <= 50.)
            distance = depth / math.cos(math.radians(angle)) if valid else None
            result['distance_m'] = round(distance, 3) if distance is not None else None
            in_stop_band = distance is not None and MIN_DISTANCE_M <= distance <= WAIT_DISTANCE_M
            in_resume_band = distance is not None and RESUME_MIN_M <= distance <= RESUME_DISTANCE_M
            if not in_stop_band or (not self.allowed and not in_resume_band):
                quality=selected.get('depth_quality') or {}
                uncertain=(depth is None and finite(angle) and abs(angle)<=50.
                           and quality.get('reason') in ('mixed_depth','insufficient_depth'))
                if self._carry(result,status,uncertain):return result
                self._reset_evidence()
                self.phase = 'waiting'
                self.reason = ('距离无效或目标在视野边缘，建议停车等待' if distance is None else
                               '目标过远，建议停车等待' if distance > WAIT_DISTANCE_M else
                               '目标过近，建议停车等待，不倒退' if distance < MIN_DISTANCE_M else
                               '等待目标回到恢复距离范围 %.1f–%.1f 米' % (RESUME_MIN_M, RESUME_DISTANCE_M))
            else:
                # Confirm the handoff once. Afterwards the current matched
                # frame and range are enough; a transient wait must not turn
                # into another multi-frame identity/distance confirmation.
                if self.rear_confirmed:
                    self.allowed = True
                else:
                    now = self.clock()
                    if self.last_good is not None and now-self.last_good >= MAX_AGE_MS/1000:
                        self._reset_evidence()
                    if selected['frame_id'] != self.last_frame:
                        self.good_since = now if self.good_since is None else self.good_since
                        self.good_frames += 1
                        self.last_frame, self.last_good = selected['frame_id'], now
                        if self.good_frames >= 3 and now-self.good_since >= CONFIRM_SECONDS:
                            self.allowed = True
                            self.rear_confirmed = True
                self.phase = 'eligible' if self.allowed else 'waiting'
                self.reason = ('后方目标与距离满足预演条件，机器狗不运动' if self.allowed else
                               '已找到同一目标，等待连续有效距离确认')
                result['valid_for_ms'] = selected['valid_for_ms'] if self.allowed else 0.
                if self.allowed:self._remember(selected,distance)
        result.update(enabled=self.enabled, phase=self.phase, reason=self.reason,
                      front_confirmed=self.front_confirmed, handed_off=self.handed_off)
        return result
