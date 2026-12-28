"""Optional, bounded waypoint observation. Pure math + session JSON, no SDK/network/VLM.

The existing navigation coordinator owns the lease, body checks and only drive writer.
This module proposes zero-translation turns after checking fresh live costmap geometry.
"""
import json
import math
import time
import uuid
from pathlib import Path

REVISION = 'ring_spin_profile_20261013'

def spin_velocity(error, maximum=.55):
    """Nav2 Spin braking profile with a nonzero effective speed floor.

    Reference: navigation2/foxy-devel/nav2_recoveries/plugins/spin.cpp,
    Apache-2.0. SEC retains its existing footprint and command-lease guards.
    This is a profile adaptation, not a running Nav2 recovery action server.
    """
    maximum = min(.55, max(0., float(maximum)))
    return math.copysign(min(maximum, max(.40, math.sqrt(2*.8*abs(error)))), error)

def read(path):
    try: return json.loads(Path(path).read_text())
    except (OSError, ValueError): return {}

def wrap(angle): return (angle + math.pi) % (2 * math.pi) - math.pi

def rotation_clear(grid, local, rate, length=.70, width=.31, padding=.05):
    """Swept physical rectangle against lethal and unknown cells, no double inflation."""
    if not grid or time.time() - grid.get('wall_time', 0) > 1:
        return False, '实时障碍图不新鲜'
    pose = local.get('pose') if grid.get('frame') == 'sec_live_odom' else local.get('map_pose')
    if not pose or grid.get('frame') not in ('sec_live_odom', 'sec_live_map'):
        return False, '缺少有效的转向坐标'
    resolution = grid['resolution']; origin = grid['origin']; values = grid['values']
    co, si = math.cos(grid['origin_yaw']), math.sin(grid['origin_yaw'])
    radius = math.hypot(length / 2 + padding, width / 2 + padding)
    dx, dy = pose[0] - origin[0], pose[1] - origin[1]
    cx, cy = co * dx + si * dy, -si * dx + co * dy
    halfcell = resolution * math.sqrt(2) / 2
    for step in range(7):
        yaw = pose[2] + rate * .8 * step / 6 - grid['origin_yaw']
        c, s = math.cos(yaw), math.sin(yaw)
        for row in range(math.floor((cy-radius)/resolution), math.ceil((cy+radius)/resolution)+1):
            for col in range(math.floor((cx-radius)/resolution), math.ceil((cx+radius)/resolution)+1):
                x, y = (col+.5)*resolution-cx, (row+.5)*resolution-cy
                bx, by = c*x+s*y, -s*x+c*y
                if abs(bx) > length/2+padding+halfcell or abs(by) > width/2+padding+halfcell: continue
                if not 0 <= row < grid['h'] or not 0 <= col < grid['w']:
                    return False, '环视转向超出实时障碍图'
                value = int(values[row, col])
                if value < 0 or value >= 100:
                    return False, '环视转向范围内有实时障碍或未知区域'
    return True, None

def load_settings(robot_root):
    settings = read(Path(robot_root)/'sec_inspection/settings.json')
    if not settings.get('enabled'): return None
    health = read(Path(robot_root)/'sec_inspection/health.json')
    if time.monotonic() - health.get('monotonic', 0) > 6:
        raise RuntimeError('环视采集服务未在线，请关闭环视或恢复服务后重新预览')
    if settings.get('shots') != 6:
        raise RuntimeError('环视配置无效')
    return settings

class Observation:
    def __init__(self, session, run_id, goal, local, settings, lap=1):
        self.session = Path(session); self.run_id = run_id; self.goal = dict(goal)
        self.id = 'obs_' + uuid.uuid4().hex[:20]; self.settings = dict(settings)
        self.started = time.monotonic(); self.phase_started = self.started
        self.anchor = list(local['pose']); self.last_pose = list(local['pose'])
        self.angles = [i * 60 for i in range(6)]; self.index = 0; self.captured = 0
        self.phase = 'settling'; self.stable_since = None; self.last_stamp = None; self.samples = 0
        self.warnings = []; self.quality_since = None; self.lap = lap
        self.last_progress = self.started; self.best_error = math.inf
        self.done = False; self.failed = None
        self.turn_reached = False
        self.turn_error_deg = 0.; self.commanded_rate = 0.

    def set_phase(self, phase):
        self.phase = phase; self.phase_started = time.monotonic()
        self.stable_since = None; self.samples = 0; self.best_error = math.inf
        self.last_progress = self.phase_started
        self.turn_reached = False

    def status(self):
        return dict(id=self.id, run_id=self.run_id, goal=self.goal, phase=self.phase, lap=self.lap,
                    view_index=self.index, angle_deg=self.angles[self.index] if self.index < 6 else 0,
                    captured=self.captured, total=6, warnings=list(self.warnings),
                    complete_coverage=self.captured == 6, elapsed_s=round(time.monotonic()-self.started,1),
                    phase_wall_time=time.time()-(time.monotonic()-self.phase_started),
                    error=self.failed, done=self.done, turn_error_deg=round(self.turn_error_deg,2),
                    commanded_rate_rps=round(self.commanded_rate,3),turn_policy='nav2_spin_profile')

    def acknowledgement(self):
        suffix = str(self.index) if self.phase == 'capture' else 'analysis'
        data = read(self.session/'inspection'/('ack_'+self.id+'_'+suffix+'.json'))
        if data.get('id') != self.id or data.get('run_id') != self.run_id: return None
        if self.phase == 'capture' and data.get('view_index') != self.index: return None
        if data.get('monotonic',0) < self.phase_started: return None
        return data

    def finish_capture(self, warning=None):
        if warning: self.warnings.append(warning)
        self.set_phase('restore')

    def step(self, local, body, grid, quality_ok=True, controller_stopped=True):
        now=time.monotonic(); zero=[0.,0.,0.];self.commanded_rate=0.
        if now-self.started>150: return dict(error='环视任务超过150秒，已停止本次巡航', velocity=zero)
        pose=local.get('pose'); sport=body.get('sport') or {}
        if not pose or len(pose)!=3 or not all(math.isfinite(v) for v in pose):
            return dict(error='环视期间里程计无效',velocity=zero)
        if math.hypot(pose[0]-self.anchor[0],pose[1]-self.anchor[1])>.25:
            return dict(error='环视期间机身平移超过25厘米，已停车',velocity=zero)
        if math.hypot(pose[0]-self.last_pose[0],pose[1]-self.last_pose[1])>.15 or abs(wrap(pose[2]-self.last_pose[2]))>.25:
            return dict(error='环视期间里程计发生跳变，已停车',velocity=zero)
        self.last_pose=list(pose)
        if not quality_ok or not controller_stopped:
            self.quality_since=self.quality_since or now
            if now-self.quality_since>8: return dict(error='环视期间定位或控制器停止复核超时',velocity=zero)
            self.stable_since=None;self.samples=0
            return dict(velocity=zero,message='环视暂停，等待定位和停车状态稳定')
        self.quality_since=None
        v=sport.get('velocity',[9,9]); settled=math.hypot(*v[:2])<=.04 and abs(sport.get('yaw_speed',9))<=.06
        if self.phase in ('settling','turning','restore'):
            target=self.anchor[2]+(0 if self.phase=='restore' else math.radians(self.angles[self.index]))
            error=wrap(target-pose[2]); distance=abs(error)
            self.turn_error_deg=math.degrees(error)
            # Aim within 2 degrees; after braking allow <=8 degrees of Go2
            # settling for a wide-angle photograph, not final navigation yaw.
            if distance <= math.radians(2):self.turn_reached=True
            if self.turn_reached and distance <= math.radians(8):
                stamp=local.get('source_stamp')
                if settled and stamp != self.last_stamp:
                    self.stable_since=self.stable_since or now;self.samples+=1
                elif not settled: self.stable_since=None;self.samples=0
                self.last_stamp=stamp
                if self.stable_since and now-self.stable_since>=.8 and self.samples>=3:
                    if self.phase=='restore':self.set_phase('analyze')
                    else:self.set_phase('capture')
                return dict(velocity=zero,message='环视停稳拍照：%d/6'%min(self.index+1,6))
            self.stable_since=None;self.samples=0
            self.turn_reached=False
            rate=spin_velocity(error,self.settings.get('max_turn_rate',.55))
            allowed,reason=rotation_clear(grid,local,rate)
            if not allowed:
                if self.phase=='restore':return dict(error=reason+'，无法安全恢复朝向，已停止巡航',velocity=zero)
                self.finish_capture(reason+'；仅保留已拍方向')
                return dict(velocity=zero,message=reason)
            if distance < self.best_error-math.radians(3):self.best_error=distance;self.last_progress=now
            if now-self.last_progress>8 or now-self.phase_started>18:
                return dict(error='环视转向没有取得足够进展，已停车',velocity=zero)
            self.commanded_rate=rate
            return dict(velocity=[0.,0.,rate],message='原地环视：转向第%d个拍摄方向'%(self.index+1))
        if self.phase=='capture':
            ack=self.acknowledgement()
            if ack:
                if ack.get('ok'):
                    self.captured+=1;self.index+=1
                    self.set_phase('restore' if self.index==6 else 'turning')
                else:self.finish_capture('拍照失败：'+str(ack.get('error','未知错误'))[:100])
            elif now-self.phase_started>18:self.finish_capture('拍照响应超时')
            return dict(velocity=zero,message='已停稳，正在保存环视照片 %d/6'%min(self.index+1,6))
        if self.phase=='analyze':
            ack=self.acknowledgement()
            if ack:
                if not ack.get('ok'):self.warnings.append('环境分析未完成：'+str(ack.get('error','未知错误'))[:100])
                self.set_phase('done');self.done=True
            elif now-self.phase_started>60:
                self.warnings.append('环境分析超时，照片已保留');self.set_phase('done');self.done=True
            return dict(velocity=zero,done=self.done,message='照片已保存，正在分析环境并播报')
        return dict(velocity=zero,done=self.done,message='航点观察完成')
