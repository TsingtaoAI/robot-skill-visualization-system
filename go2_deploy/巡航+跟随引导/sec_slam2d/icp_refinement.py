"""One bounded stationary ICP request; optional conservative AMCL reseeding."""
import collections
import json
import math
import time
import numpy as np
from .scan_icp import MapICP, POLICY, wrap
from .localization_guard import refinement_status as tracking_status


class ICPRefinement:
    def __init__(self, grid, root):
        self.grid = grid; self.root = root; self.matcher = None
        self.request = None; self.requested = None; self.quiet_since = None
        self.last_scan = None; self.candidates = collections.deque(maxlen=3)
        self.seen = set(); self.result = dict(state='idle', policy=POLICY, message='站定后可进行 ICP 对比')

    def finish(self, state, message, **extra):
        self.result.update(state=state, message=message, wall_time=time.time(), **extra)
        p=self.root/'ICP_RESULT.json';temp=p.with_suffix('.tmp');temp.write_text(json.dumps(self.result));temp.replace(p)
        self.request = None

    def tick(self, local, amcl):
        now = time.monotonic(); path = self.root/'ICP_REQUEST.json'
        if path.exists():
            try:
                req = json.loads(path.read_text()); path.unlink()
                age = time.monotonic()-req.get('monotonic', 0)
                valid = req.get('session_id') == self.root.name and isinstance(req.get('id'), str) and len(req['id']) == 32 and type(req.get('apply')) is bool and 0 <= age <= 2.
                if valid and req['id'] not in self.seen:
                    self.seen.add(req['id']);self.request=req;self.requested=now;self.quiet_since=None;self.last_scan=None;self.candidates.clear()
                    self.result=dict(state='pending', policy=POLICY, id=req['id'], apply=req['apply'], applied=False,
                                     message='等待站定后的多帧 ICP 对比', wall_time=time.time())
            except (OSError, ValueError, TypeError):pass
        if self.result.get('state') == 'refining':
            status = amcl.status()
            if status.get('fresh') and not amcl.refinement_pending:
                pose = amcl.pose['xy_yaw']
                self.finish('applied', '已收到修正后的新 AMCL 定位', applied=True, feedback_pose=pose,
                            feedback_std_xy_m=status.get('std_xy_m'))
            elif now-self.result['applied_monotonic'] >= 3.:
                self.finish('feedback_timeout', 'ICP 修正请求已发出，等待新 AMCL 定位超时', applied=True)
            return dict(self.result)
        if self.request is None:return dict(self.result)
        cancel=self.root/'ICP_CANCEL.json'
        if cancel.exists():
            try:cancel_id=json.loads(cancel.read_text()).get('id')
            except (OSError,ValueError):cancel_id=None
            if cancel_id==self.request['id']:
                self.finish('rejected','ICP 请求已取消');return dict(self.result)
        if now-self.requested > 3.5:
            self.finish('rejected', (self.result.get('match') or {}).get('reason') or 'ICP 未取得连续稳定的结果，本次保留 AMCL')
            return dict(self.result)
        detail = local.get('localization') or {}; scan = local.get('scan'); pose = local.get('map_pose')
        if not detail.get('fresh') or not detail.get('initialized') or not scan or not pose:
            self.finish('rejected', '定位或雷达尚未就绪，ICP 本次跳过');return dict(self.result)
        if not ((local.get('resume') or {}).get('alignment') or {}).get('scan_ready'):
            self.finish('rejected', '雷达与地图未基本对齐，ICP 本次跳过');return dict(self.result)
        try:body=json.loads((self.root/'body.json').read_text())
        except (OSError, ValueError):body={}
        sport=body.get('sport') or {};v=sport.get('velocity',[99.,99.,99.]);yaw=sport.get('yaw_speed',99.)
        stationary=(time.time()-body.get('wall_time',0)<1 and len(v)>=2 and math.hypot(*v[:2])<=.05 and abs(yaw)<=.08 and .22<=sport.get('body_height',0)<=.45)
        if not stationary:
            self.quiet_since=None;self.candidates.clear();return dict(self.result)
        if self.quiet_since is None:self.quiet_since=now
        if now-self.quiet_since < .8:return dict(self.result)
        stamp=scan['stamp']
        if self.last_scan is not None and stamp-self.last_scan < .4:return dict(self.result)
        if local.get('source_stamp',stamp)-stamp > 1. or local.get('cloud_age_s',99.) > 1.:
            self.finish('rejected','ICP 扫描已过期');return dict(self.result)
        self.last_scan=stamp
        try:
            if self.matcher is None:self.matcher=MapICP(self.grid)
            from .resume_support import compose
            seed=compose(local['map_to_odom'],scan['odom_pose'])
            match=self.matcher.match(scan['xy'],seed)
        except Exception as exc:
            self.finish('rejected','ICP 本次跳过：'+str(exc)[:120]);return dict(self.result)
        self.result.update(match=match, wall_time=time.time())
        if not match['accepted'] and not match['unchanged']:
            self.candidates.clear();self.result['message']=match['reason'];return dict(self.result)
        self.candidates.append(match);self.result['message']='ICP 已取得 %d/3 帧一致性候选'%len(self.candidates)
        if len(self.candidates)<3:return dict(self.result)
        shifts=np.asarray([[m['candidate_pose'][0]-m['before_pose'][0],m['candidate_pose'][1]-m['before_pose'][1],wrap(m['candidate_pose'][2]-m['before_pose'][2])] for m in self.candidates])
        mean=np.mean(shifts,axis=0)
        if np.max(np.linalg.norm(shifts[:,:2]-mean[:2],axis=1))>.035 or np.max(np.abs(shifts[:,2]-mean[2]))>math.radians(1.5):
            self.result['message']='多帧 ICP 调整量尚未一致，继续观察';return dict(self.result)
        self.result['consistent_frames']=3
        if match['unchanged']:
            self.finish('unchanged',match['reason']);return dict(self.result)
        if not self.request['apply']:
            self.finish('preview','ICP 对比完成，本次仅显示候选结果');return dict(self.result)
        if not body.get('ready') or not tracking_status(local)['ready']:
            self.finish('rejected','ICP 有候选结果，但机身或 AMCL 跟踪质量未通过，保留原定位');return dict(self.result)
        now=time.monotonic()
        if now-self.requested > 3.5:
            self.finish('rejected','ICP 结果超时，本次保留原定位');return dict(self.result)
        corrected=[pose[0]+float(mean[0]),pose[1]+float(mean[1]),wrap(pose[2]+float(mean[2]))]
        cell=np.floor((np.asarray(corrected[:2])-self.grid['origin'])/self.grid['resolution']).astype(int)
        if not (0<=cell[0]<self.grid['w'] and 0<=cell[1]<self.grid['h']) or not 0<=self.grid['data'][int(cell[1])*self.grid['w']+int(cell[0])]<=19:
            self.finish('rejected','修正后的机身中心未落在已知空地');return dict(self.result)
        if amcl.refine_pose(corrected):
            self.result.update(state='refining',message='ICP 已通过，等待修正后的新 AMCL 定位',applied=True,
                               applied_monotonic=now,requested_pose=corrected,wall_time=time.time())
            self.request=None
        return dict(self.result)
