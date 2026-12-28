"""SSH transport with the existing command, multiplexing, and timeout policy.

Construction does not connect or start threads. Heartbeats and uploads are not
queued behind each other; the caller retains its existing scheduling policy.
"""

import base64
import hashlib
from pathlib import Path
import shlex
import subprocess


def python_command(code):
    encoded = base64.b64encode(code.encode()).decode()
    return 'python3 -B -c ' + shlex.quote("import base64;exec(base64.b64decode(" + repr(encoded) + "))")


class SshTransport:
    def __init__(self, host, control_dir):
        self.host = host
        self.control_dir = Path(control_dir)

    def run(self, command, timeout=10):
        argv = [
            'ssh', '-n', '-o', 'ControlMaster=auto', '-o', 'ControlPersist=60',
            '-o', 'ControlPath=' + str(self.control_dir / hashlib.sha256(self.host.encode()).hexdigest()[:12]),
            '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'ServerAliveInterval=5',
            '-o', 'ServerAliveCountMax=2', self.host,
            'bash --noprofile --norc -c ' + shlex.quote(command),
        ]
        process = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        if process.returncode:
            raise RuntimeError(process.stderr.decode(errors='replace')[-1200:]
                               or process.stdout.decode(errors='replace')[-1200:] or 'SSH 命令失败')
        return process.stdout

    def put(self, path, data):
        command = 'python3 -c ' + shlex.quote(
            "from pathlib import Path;import sys;p=Path(" + repr(path)
            + ");p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(sys.stdin.buffer.read())")
        process = subprocess.run(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', self.host,
             'bash --noprofile --norc -c ' + shlex.quote(command)],
            input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        if process.returncode:
            raise RuntimeError(process.stderr.decode(errors='replace')[-800:] or 'SSH upload failed')
