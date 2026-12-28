"""Observation settings, service health and fenced acknowledgements only."""

import json, re, shlex, subprocess


class Bridge:
    """Restricted robot writes; caller never supplies a shell command or target path."""

    def __init__(self, cfg):
        self.host = cfg["robot"]["ssh_host"]
        self.root = cfg["robot"]["remote_root"]

    def run(self, code):
        p = subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=3",
                self.host,
                "python3 -B -c " + shlex.quote(code),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
        )
        if p.returncode:
            raise RuntimeError("Go2 环视状态同步失败")
        return json.loads(p.stdout or b"{}")

    def settings(self, settings):
        payload = {k: settings[k] for k in ("enabled", "shots", "revision")}
        code = (
            "import os,json,time;from pathlib import Path;p=Path(%r)/'sec_inspection';p.mkdir(exist_ok=True);v=%r;t=p/'settings.tmp';t.write_text(json.dumps(v));os.replace(str(t),str(p/'settings.json'));print('{}')"
            % (self.root, payload)
        )
        return self.run(code)

    def heartbeat(self):
        code = (
            "import os,json,time;from pathlib import Path;p=Path(%r)/'sec_inspection';p.mkdir(exist_ok=True);t=p/'health.tmp';t.write_text(json.dumps(dict(monotonic=time.monotonic())));os.replace(str(t),str(p/'health.json'));print('{}')"
            % self.root
        )
        return self.run(code)

    def acknowledge(self, nav, obs, ok, error=None):
        session = (nav.get("current") or {}).get("id", "")
        if not re.fullmatch(r"nav_[A-Za-z0-9_]+", session) or not re.fullmatch(
            r"obs_[0-9a-f]{20}", obs["id"]
        ):
            raise ValueError("观察任务标识无效")
        suffix = str(obs["view_index"]) if obs["phase"] == "capture" else "analysis"
        value = dict(
            id=obs["id"],
            run_id=obs["run_id"],
            view_index=obs["view_index"],
            ok=ok,
            error=error,
        )
        # Fence delayed capture/model completions against current session, phase and run.
        code = """import json,time,os
from pathlib import Path
p=Path(%r)/'live_sessions'/%r
n=json.loads((p/'navigation_status.json').read_text());o=n.get('inspection') or {};v=%r
valid=n.get('motion_enabled') and o.get('id')==v['id'] and n.get('run_id')==v['run_id'] and o.get('phase')==%r and o.get('view_index')==v['view_index']
if valid:
 q=p/'inspection';q.mkdir(exist_ok=True);v['monotonic']=time.monotonic();t=q/'ack.tmp';t.write_text(json.dumps(v));os.replace(str(t),str(q/%r))
print(json.dumps(dict(accepted=bool(valid))))
""" % (
            self.root,
            session,
            value,
            obs["phase"],
            "ack_" + obs["id"] + "_" + suffix + ".json",
        )
        return self.run(code)
