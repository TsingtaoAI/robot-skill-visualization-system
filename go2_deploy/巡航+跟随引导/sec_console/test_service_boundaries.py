"""Offline checks of configuration and transport; subprocess is always mocked."""

import copy
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sec_common.config import ConfigError, load_config, validate_config
from sec_console.transport import SshTransport, python_command


class ServiceBoundaryTests(unittest.TestCase):
    def config(self):
        return dict(bind='0.0.0.0', public_host='localhost', port=8902, data_dir='data',
                    import_dirs=['../saved'], robot=dict(ssh_host='sec-go2',
                    remote_root='/home/unitree/nav_thesis_sec/slam2d_ws'))

    def test_config_preserves_valid_fields_and_rejects_invalid_before_start(self):
        original = self.config()
        self.assertEqual(validate_config(original, 'console'), original)
        for key, value in [('port', True), ('port', 70000), ('import_dirs', 'path')]:
            bad = copy.deepcopy(original); bad[key] = value
            with self.assertRaises(ConfigError):validate_config(bad, 'console')
        for key, value in [('ssh_host', '-oProxyCommand=example'), ('remote_root', '/home/unitree/nav_patrol')]:
            bad = copy.deepcopy(original); bad['robot'][key] = value
            with self.assertRaises(ConfigError):validate_config(bad, 'console')
        self.assertEqual(original, self.config())

    def test_config_errors_do_not_include_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'; path.write_text('secret-unparseable-content')
            with self.assertRaises(ConfigError) as result:load_config(path, 'console')
            self.assertNotIn('secret-unparseable-content', str(result.exception))

    def test_transport_command_bytes_match_ssh_contract(self):
        import base64, hashlib, shlex
        host='user@host'
        transport=SshTransport(host,Path('/tmp/ssh-test'))
        socket='/tmp/ssh-test/'+hashlib.sha256(host.encode()).hexdigest()[:12]
        result=SimpleNamespace(returncode=0, stdout=b'ok', stderr=b'')
        command="printf 'hello world'"
        with patch('subprocess.run',return_value=result) as run:
            self.assertEqual(transport.run(command,1.25),b'ok')
            run.assert_called_once_with(
                ['ssh','-n','-o','ControlMaster=auto','-o','ControlPersist=60',
                 '-o','ControlPath='+socket,'-o','BatchMode=yes','-o','ConnectTimeout=5',
                 '-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2',host,
                 'bash --noprofile --norc -c '+shlex.quote(command)],
                stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=1.25)
            run.reset_mock()
            transport.put('/tmp/name with space',b'abc')
            put="from pathlib import Path;import sys;p=Path('/tmp/name with space');p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(sys.stdin.buffer.read())"
            run.assert_called_once_with(
                ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',host,
                 'bash --noprofile --norc -c '+shlex.quote('python3 -c '+shlex.quote(put))],
                input=b'abc',stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60)
        code="print('literal $ and quotes')"
        encoded=base64.b64encode(code.encode()).decode()
        self.assertEqual(shlex.split(python_command(code)),
                         ['python3','-B','-c',"import base64;exec(base64.b64decode("+repr(encoded)+"))"])


class NavigationClockTests(unittest.TestCase):
    def test_remote_age_survives_clock_skew_and_frozen_file(self):
        import contextlib, io, os, threading
        from sec_console.navigation import Navigation
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status = root / "navigation_status.json"
            status.write_text(json.dumps(dict(session_id="fixture", state="ready", wall_time=1000.0)))
            os.utime(status, (1000.0, 1000.0))
            stop = threading.Event()
            remote_now = [1000.2]
            def remote(code):
                output = io.StringIO()
                with patch("time.time", return_value=remote_now[0]), contextlib.redirect_stdout(output):
                    exec(code, {})
                return output.getvalue()
            n = Navigation.__new__(Navigation)
            n.r = SimpleNamespace(shutdown=SimpleNamespace(
                is_set=stop.is_set, wait=lambda _: stop.set()), python=remote)
            n.telemetry = None
            n.current = dict(id="fixture", session=str(root), active=True)
            n.lock = threading.RLock()
            n.snapshot = {}; n.snapshot_received = n.snapshot_age = None
            n.last_archive = 100.0; n.starting = False
            n.settings = dict(linear_mps=.3, angular_rps=.4, revision=0)
            n.heartbeat_relay = SimpleNamespace(summary={}, record=lambda *a, **kw: None)
            # Workstation wall time differs by hours; only local monotonic is used.
            with patch("time.time", return_value=22000.0), patch(
                    "time.monotonic", side_effect=[100.0, 100.4, 100.4, 100.4]):
                n.poll()
            with patch("time.monotonic", return_value=101.0):
                self.assertAlmostEqual(n.status()["telemetry_age_s"], 1.2)
            with patch("time.monotonic", return_value=104.0):
                self.assertGreater(n.status()["telemetry_age_s"], 3.0)
            # A successful SSH read of an unchanged old file must not refresh it.
            stop.clear(); remote_now[0] = 1005.2; n.last_archive = 110.0
            with patch("time.monotonic", side_effect=[110.0, 110.4, 110.4, 110.4]):
                n.poll()
            with patch("time.monotonic", return_value=110.4):
                self.assertAlmostEqual(n.status()["telemetry_age_s"], 5.6)
            # A future file after a clock correction is untrusted until rewritten.
            stop.clear(); remote_now[0] = 900.0; n.last_archive = 120.0
            with patch("time.monotonic", side_effect=[120.0, 120.4, 120.4, 120.4]):
                n.poll()
            self.assertIsNone(n.status()["telemetry_age_s"])

    def test_restored_cache_needs_live_age(self):
        from sec_console.navigation import Navigation, restored_snapshot
        import threading
        with tempfile.TemporaryDirectory() as directory:
            r = SimpleNamespace(store=SimpleNamespace(root=Path(directory)), shutdown=threading.Event())
            n = Navigation(r, autostart=False)
            cached = dict(state="ready", wall_time=1000.0, telemetry_age_s=.1)
            n.snapshot = restored_snapshot(cached)
            self.assertNotIn("telemetry_age_s", n.snapshot)
            self.assertIsNone(n.status()["telemetry_age_s"])

if __name__ == '__main__':
    unittest.main()
