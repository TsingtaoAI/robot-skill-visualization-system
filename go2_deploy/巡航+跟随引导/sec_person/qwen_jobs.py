"""Private configuration and one advisory cloud job; never in the camera loop."""
import io
import json
import os
import tempfile
import threading
import uuid
import time
from dataclasses import asdict, replace
from pathlib import Path
from .qwen_review import Config, Context, review
from .identity_diagnostics import IdentityDiagnostics


class QwenJobs:
    def __init__(self, path, reviewer=review):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.reviewer = reviewer
        self.config = Config()
        if self.path.exists():
            self.config = Config(**json.loads(self.path.read_text(encoding='utf8')))
        self.revision = 0
        self.job = None
        self.busy = False
        self.audit = IdentityDiagnostics(self.path.parent/'qwen_events.jsonl')

    def status(self, current=None):
        with self.lock:
            cfg = self.config
            job = dict(self.job) if self.job else None
            if job and job.get('kind') in ('review', 'auto') and job.get('binding') != current:
                job = dict(job, previous_state=job['state'], state='discarded',
                           message='相机、登记或识别状态已变化，本次复核已失效；保留来源和结果供排查')
                if 'result' in job:
                    job['previous_result'] = job.pop('result')
            if job:
                job.pop('binding', None)
            return dict(enabled=cfg.enabled, automatic=cfg.automatic, revision=self.revision, base_url=cfg.base_url, model=cfg.model,
                        has_key=bool(cfg.api_key), busy=self.busy, job=job)

    def configure(self, body):
        if set(body) - {'enabled', 'automatic', 'base_url', 'model', 'api_key', 'clear_key'}:
            raise ValueError('Qwen 配置字段无效')
        with self.lock:
            if type(body.get('enabled')) is not bool or type(body.get('clear_key', False)) is not bool:
                raise ValueError('启用开关须为布尔值')
            key = body.get('api_key', '')
            if not isinstance(key, str) or len(key) > 512:
                raise ValueError('API Key 格式无效')
            key = '' if body.get('clear_key') else key.strip() or self.config.api_key
            cfg = Config(body['enabled'], body.get('base_url', '').strip(), body.get('model', '').strip(), key)
            if type(body.get('automatic', self.config.automatic)) is not bool:
                raise ValueError('自动复核开关须为布尔值')
            cfg = replace(cfg, automatic=body.get('automatic', self.config.automatic))
            # Validate endpoint/model even when disabled; permit clearing credentials.
            replace(cfg, enabled=True, api_key=key or 'validation-placeholder').endpoint()
            if cfg.enabled and not key:
                raise ValueError('启用前请填写 API Key')
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, name = tempfile.mkstemp(dir=self.path.parent, prefix='.qwen-')
            try:
                os.chmod(name, 0o600)
                with os.fdopen(fd, 'w', encoding='utf8') as stream:
                    json.dump(asdict(cfg), stream); stream.flush(); os.fsync(stream.fileno())
                os.replace(name, self.path)
            finally:
                if os.path.exists(name): os.unlink(name)
            self.config = cfg
            self.revision += 1
            self.job = None
            return self.status()

    def start(self, kind, references=None, candidate=None, context=None, binding=None):
        with self.lock:
            self.config.endpoint()
            if self.busy:
                raise ValueError('已有 Qwen 请求正在处理，请等待结束')
            if kind == 'test':
                from PIL import Image
                buffer = io.BytesIO()
                Image.new('RGB', (64, 128), 'gray').save(buffer, format='JPEG')
                references, candidate = [buffer.getvalue()], buffer.getvalue()
                context = Context('connection-test', 'none', 'none', 'depth', 0)
            elif kind not in ('review', 'auto'):
                raise ValueError('复核类型无效')
            self.busy = True
            cfg, revision, jid = self.config, self.revision, uuid.uuid4().hex
            self.job = dict(id=jid, kind=kind, state='running', binding=binding,
                            source=context.source, submitted_at=time.time())
            began=time.monotonic()
            self.audit.record('submitted',dict(job_id=jid,kind=kind,source=context.source,
                frame_id=context.frame_id,escort_session=binding[4] if binding and len(binding)>4 else None))
            def worker():
                try:
                    result = self.reviewer(cfg, references, candidate, context)
                    outcome = dict(state='done', result=result)
                except Exception as exc:
                    from .qwen_review import ReviewError
                    outcome = dict(state='error', message=str(exc) if isinstance(exc, ReviewError) else 'Qwen 复核失败')
                with self.lock:
                    elapsed=round((time.monotonic()-began)*1000,1)
                    outcome.update(completed_at=time.time(),elapsed_ms=elapsed)
                    self.audit.record('completed',dict(job_id=jid,kind=kind,source=context.source,
                        state=outcome['state'],elapsed_ms=elapsed,
                        verdict=(outcome.get('result') or {}).get('verdict'),
                        config_current=self.revision==revision))
                    self.busy = False
                    if self.revision == revision and self.job and self.job['id'] == jid:
                        self.job.update(outcome)
            threading.Thread(target=worker, name='person-qwen-advisory', daemon=True).start()
            return self.status(binding)
