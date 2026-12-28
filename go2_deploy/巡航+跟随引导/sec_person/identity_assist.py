"""Bind Qwen approval to a track; briefly remember empty frames without motion evidence."""
import math
import uuid
from sec_common.guidance_policy import OBSERVATION_SECONDS, TARGET_MEMORY_SECONDS

FRONT_CROP_SECONDS = 3.
QWEN_RETRY_SECONDS = 3.


def associate(previous, detections):
    a=previous['box'];aw=max(1,a[2]-a[0]);ah=max(1,a[3]-a[1]);scores=[]
    for d in detections:
        b=d['box'];bw=max(1,b[2]-b[0]);bh=max(1,b[3]-b[1])
        overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        iou=overlap/max(1,aw*ah+bw*bh-overlap)
        shift=math.hypot((a[0]+a[2]-b[0]-b[2])/2,(a[1]+a[3]-b[1]-b[3])/2)/max(ah,bh)
        if iou>=.15 or (shift<=.30 and .4<=bw/aw<=2.5 and .6<=bh/ah<=1.7):
            scores.append((iou+.25*max(0,1-shift),d))
    scores.sort(key=lambda x:x[0],reverse=True)
    if not scores or (len(scores)>1 and scores[0][0]-scores[1][0]<.15):return None
    return scores[0][1]


class IdentityAssist:
    def __init__(self):
        self.binding=None;self.next_request=0.;self.reset()

    def reset(self):
        self.track=self.previous=self.anchor=self.pending=None
        self.last=self.since=0.;self.count=self.attempts=0
        self.confirmed=False;self.require_cloud=False;self.lock_job=None
        self.missing=False
        self.front_review=False
        self.crop_since=self.crop_last=None

    def lose(self):
        must_review=self.confirmed or self.require_cloud
        self.reset();self.require_cloud=must_review

    def update(self,candidates,local,binding,now,job=None,enabled=False,observations=None,*,require_review=False):
        result=dict(local,confirmed_by='local' if local.get('state')=='matched' else None)
        # Front reception has one identity authority: a bound Qwen approval.
        # Local ReID still supplies candidates, including when it already matches.
        # Apply before the disabled/empty-candidate returns so neither can bypass it.
        if require_review:
            result['review_required']=True
            if local.get('state') in ('matched','confirming'):
                result.update(state='searching',target_detection_id=None,confirmed_by=None)
        boxes=candidates if observations is None else observations
        if binding!=self.binding or not enabled:
            self.reset();self.binding=binding
        self.front_review=require_review
        if not enabled or local.get('state') in ('disabled','unregistered'):
            self.reset();return result,None
        c=None
        if self.previous is not None:
            gap=now-self.last
            if self.confirmed and not boxes and 0<gap<=TARGET_MEMORY_SECONDS:
                self.missing=True
                result.update(state='searching',target_detection_id=None,confirmed_by=None,
                    cloud_track='temporarily_missing',lock_reason='短暂漏检，保留身份等待原轨迹恢复；当前无行走许可')
                return result,None
            # Delay is not evidence that the person changed. Keep the same
            # bounded identity memory for visible and empty frames.
            limit=TARGET_MEMORY_SECONDS
            c=associate(self.previous,boxes) if 0<gap<=limit else None
            if c is None:
                self.lose()
                result.update(state='searching',target_detection_id=None,confirmed_by=None,
                    cloud_track='lost',lock_reason='原人物框消失或关联有歧义，已解除锁定')
                return result,None
        elif len(candidates)==1 and local.get('state') not in ('error','crowded','ambiguous'):
            c=candidates[0];self.track=uuid.uuid4().hex;self.since=now
        if c is None:
            if self.require_cloud:result.update(state='searching',target_detection_id=None,confirmed_by=None)
            result['cloud_track']='unconfirmed';return result,None
        self.previous,self.last=c,now;self.count+=1;self.missing=False
        eligible=next((x for x in candidates if x['id']==c['id']),None)
        if require_review:
            if eligible is None:
                self.crop_since=self.crop_last=None
            else:
                if self.crop_since is None or self.crop_last is None or now-self.crop_last>=OBSERVATION_SECONDS:
                    self.crop_since=now
                self.crop_last=now
        if self.pending:
            if now-self.pending['at']>20:self.pending=None
            elif job and job.get('id')==self.pending['job'] and job.get('state') in ('done','error','discarded'):
                reply=job.get('result') or {}
                if (job['state']=='done' and reply.get('verdict')=='consistent'
                        and reply.get('context')==self.pending['context']):
                    self.confirmed=True;self.require_cloud=False;self.lock_job=job['id']
                self.pending=None
        if self.confirmed:
            result.update(state='matched',target_detection_id=c['id'],local_state=local.get('state'),
                confirmed_by='qwen_local_track',cloud_track='confirmed',lock_job=self.lock_job,
                lock_reason='Qwen 已审核，人物框持续锁定；不再重复身份核验')
            return result,None
        if self.require_cloud:result.update(state='searching',target_detection_id=None,confirmed_by=None)
        request=None
        if require_review:
            # One dwell replaces the frame-count gate. New tracks do not inherit
            # a previous person's cooldown; a pending request is never duplicated.
            if (eligible is not None and self.crop_since is not None
                    and now-self.crop_since>=FRONT_CROP_SECONDS and not self.pending
                    and (self.attempts==0 or now>=self.next_request)):
                request=eligible
        elif ((local.get('state')!='matched' or self.require_cloud) and eligible is not None
                and not self.pending and self.attempts<3 and now>=self.next_request
                and self.count>=3 and now-self.since>=.6):request=eligible
        result['cloud_track']='pending' if self.pending else 'unconfirmed'
        return result,request

    def submitted(self,job,context,now):
        self.pending=dict(job=job['id'],context=context,at=now)
        self.attempts+=1;self.next_request=now+QWEN_RETRY_SECONDS
