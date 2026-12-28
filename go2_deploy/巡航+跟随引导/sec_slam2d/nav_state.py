"""Navigation status scoring worker: one job, no backlog, true sample ages."""
import math,time
from concurrent.futures import ThreadPoolExecutor
from .resume_support import compose

class AsyncAlignment:
    def __init__(self,alignment):
        self.alignment=alignment;self.executor=ThreadPoolExecutor(max_workers=1)
        self.future=None;self.result=None;self.submitted=-float('inf')

    def _evaluate(self,scan,transform,tf_stamp,allowed):
        started=time.monotonic();wall=time.time();pose=compose(transform,scan['odom_pose'])
        check=self.alignment.evaluate(scan['xy'],pose,allow_occlusion=allowed)
        return dict(check=check,scan_stamp=scan['stamp'],scan_odom=scan['odom_pose'],scan_pose=pose,
                    map_tf_stamp=tf_stamp,evaluated_wall_time=wall,evaluation_ms=(time.monotonic()-started)*1000)

    def update(self,scan,transform,tf_stamp,allowed,source_stamp,now=None):
        now=time.monotonic() if now is None else now
        if self.future is not None and self.future.done():
            self.result=self.future.result();self.future=None
        if self.future is None and scan and transform is not None and now-self.submitted>=.5:
            self.future=self.executor.submit(self._evaluate,scan,list(transform),tf_stamp,allowed);self.submitted=now
        if self.result is None:return dict(ready=False,scan_ready=False,tracking_ready=False,reason='等待第一帧结构评分')
        r=self.result;check=dict(r['check']);age=max(0.,time.time()-r['evaluated_wall_time'])
        pose=compose(transform,r['scan_odom']) if transform is not None else None
        shifted=pose is None or math.hypot(pose[0]-r['scan_pose'][0],pose[1]-r['scan_pose'][1])>.20 or abs(math.atan2(math.sin(pose[2]-r['scan_pose'][2]),math.cos(pose[2]-r['scan_pose'][2])))>math.radians(10)
        fresh=age<1.5 and source_stamp is not None and 0<=source_stamp-r['scan_stamp']<1.5 and not shifted
        check.update(evaluated_wall_time=r['evaluated_wall_time'],evaluation_ms=r['evaluation_ms'],score_age_s=age,score_scan_stamp=r['scan_stamp'],score_tf_stamp=r['map_tf_stamp'],score_fresh=fresh)
        if 'translation_constraint' in check:
            constraint=dict(check['translation_constraint'])
            # Directional discrimination is sensitive to smaller pose changes
            # than the general fit gate. Do not validate a correction with an
            # old profile evaluated before that correction.
            if (pose is None or math.hypot(pose[0]-r['scan_pose'][0],pose[1]-r['scan_pose'][1])>.05
                    or abs(math.atan2(math.sin(pose[2]-r['scan_pose'][2]),math.cos(pose[2]-r['scan_pose'][2])))>math.radians(2)):
                constraint.update(valid=False,reason='定位已修正，等待新的方向约束评分')
            check['translation_constraint']=constraint
        if not fresh:check.update(ready=False,reason='定位已修正，等待新位置对应的结构评分' if shifted else '结构评分数据过期，等待新的雷达评分')
        return check

    def close(self):self.executor.shutdown(wait=True)
