"""Bounded metadata-only diagnostics; never influence identity or motion."""
import json
import time
from pathlib import Path
from threading import RLock
from sec_common.guidance_policy import OBSERVATION_SECONDS
from .identity_assist import FRONT_CROP_SECONDS, QWEN_RETRY_SECONDS


class IdentityDiagnostics:
    def __init__(self, path):
        self.path=Path(path);self.lock=RLock();self.previous=None;self.written=0.

    def record(self, event, value, sampled=False):
        now=time.monotonic()
        # Values are explicitly selected metadata by the callers, never JPEGs,
        # gallery embeddings, configuration objects or HTTP bodies.
        with self.lock:
            signature=json.dumps(value,sort_keys=True,ensure_ascii=False)
            if sampled and signature==self.previous and now-self.written<2:return
            if sampled and now-self.written<.5:return
            try:
                self.path.parent.mkdir(parents=True,exist_ok=True)
                if self.path.exists() and self.path.stat().st_size>1024*1024:
                    self.path.replace(self.path.with_suffix('.jsonl.1'))
                with self.path.open('a') as f:
                    f.write(json.dumps(dict(event=event,wall_time=time.time(),**value),ensure_ascii=False)+'\n')
                self.previous=signature;self.written=now
            except OSError:
                pass  # Logging cannot stop the acquisition worker.


def assist_status(assist, state, local, identity, count, request_ms, now, enabled):
    job=state.get('job') or {}
    if not enabled:reason=('前视必须经 Qwen 确认；请开启人物识别和 Qwen 自动复核'
                          if identity.get('review_required') else '人物识别或 Qwen 自动复核未开启')
    elif identity.get('lock_reason'):reason=identity['lock_reason']
    elif identity.get('confirmed_by')=='qwen_local_track':reason='Qwen 已通过，并已用于当前人物识别'
    elif local.get('state')=='matched' and not identity.get('review_required'):reason='本地已确认目标，无需 Qwen 复核'
    elif local.get('state') in ('error','crowded','disabled','unregistered'):reason='本地识别未就绪：'+local['state']
    elif count==0:reason='没有符合裁剪要求的候选人物'
    elif count>1:reason='画面有多个候选人，当前自动复核只支持单人'
    elif assist.pending:reason='正在等待当前连续人物轨迹的 Qwen 结果'
    elif state.get('busy'):reason='上一条 Qwen 请求仍在处理中'
    elif request_ms>=OBSERVATION_SECONDS*1000:reason='当前帧处理与传输超过观测有效期，尚未提交复核'
    elif identity.get('review_required'):
        if assist.crop_since is None or now-assist.crop_since<FRONT_CROP_SECONDS:
            remaining=FRONT_CROP_SECONDS if assist.crop_since is None else max(0.,FRONT_CROP_SECONDS-(now-assist.crop_since))
            reason='等待同一人物连续可裁剪 3 秒（剩余 %.1f 秒）'%remaining
        elif assist.attempts and now<assist.next_request:
            reason='等待前视复核间隔（剩余 %.1f 秒）'%max(0.,assist.next_request-now)
        else:reason='人物已连续可裁剪 3 秒，等待提交前视 Qwen'
    elif assist.attempts>=3:reason='当前连续轨迹已用完 3 次复核机会'
    elif now<assist.next_request:reason='等待自动复核的 %g 秒调用间隔'%QWEN_RETRY_SECONDS
    elif assist.count<3 or now-assist.since<.6:reason='等待人物轨迹连续稳定后自动复核'
    else:reason='等待提交自动复核'
    return dict(reason=reason,source=None,candidate_count=count,local_state=local.get('state'),
        effective_state=identity.get('state'),confirmed_by=identity.get('confirmed_by'),
        track=assist.track,attempts=assist.attempts,pending_job=(assist.pending or {}).get('job'),
        last_job=job.get('id'),job_state=job.get('state'),
        verdict=(job.get('result') or {}).get('verdict'),request_ms=round(request_ms,1))
