"""Lease expiry and independence regression checks. No robot or network required."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from sec_console.heartbeat import HeartbeatRelay, remote_code
from sec_console.navigation import Navigation


class FakeRobot:
    def __init__(self, root):
        self.store = SimpleNamespace(root=root)
        self.remote = str(root)
        self.shutdown = threading.Event()
        self.poll_started = threading.Event()
        self.poll_release = threading.Event()
        self.block_poll = False

    def python(self, code, timeout=10):
        if self.block_poll and 'navigation_status.json' in code and 'os.fstat' in code:
            self.poll_started.set()
            self.poll_release.wait(3)
        lines = []
        exec(compile(code, '<fake robot>', 'exec'), {'print': lambda text: lines.append(text)})
        return '\n'.join(lines).encode()


class HeartbeatTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.session = self.root/'live_sessions'/'session'
        self.session.mkdir(parents=True)
        (self.session/'navigation_status.json').write_text(json.dumps(dict(session_id='session',state='moving',motion_enabled=True,run_id='run')))
        self.robot = FakeRobot(self.root)
        self.source = dict(session=str(self.session),session_id='session',run_id='run',received=time.monotonic(),sequence=1,observed_until=time.monotonic()+30)
        self.relay = HeartbeatRelay(self.robot, lambda: self.source)

    def tearDown(self):
        self.robot.shutdown.set()
        self.robot.poll_release.set()
        self.temp.cleanup()

    def test_capped_control_deadline_still_refreshes_and_revokes_guest_proof(self):
        from sec_slam2d.nav_guidance import permitted
        gid='a'*32
        self.relay.exchange(self.source)
        boot=self.relay.anchor[2]
        deadline=time.monotonic()+2
        contract=dict(run_id='run',guidance_id=gid)
        control_expiry=None
        for seq in range(1,8):
            time.sleep(.06)  # exceed the first proof lifetime while control deadline stays fixed
            until=time.monotonic()+.3
            result=json.loads(self.robot.python(remote_code(str(self.session),'run',deadline,boot,seq,gid,until)))
            self.assertTrue(result['renewed'])
            lease=json.loads((self.session/'lease.json').read_text())
            if control_expiry is None:control_expiry=lease['monotonic']+lease['ttl']
            self.assertEqual(lease['monotonic']+lease['ttl'],control_expiry)
            self.assertEqual(lease['guidance_until'],until)
            self.assertTrue(permitted(contract,lease,'run',time.monotonic()))
        self.robot.python(remote_code(str(self.session),'run',deadline,boot,8,gid,0.))
        revoked=(self.session/'lease.json').read_bytes()
        self.assertFalse(permitted(contract,json.loads(revoked),'run',time.monotonic()))
        # A delayed older receipt cannot revive a revoked guest, even with a later control deadline.
        self.robot.python(remote_code(str(self.session),'run',deadline+.2,boot,7,gid,time.monotonic()+.3))
        self.assertEqual((self.session/'lease.json').read_bytes(),revoked)
        self.robot.python(remote_code(str(self.session),'run',deadline+.2,boot,9,'b'*32,time.monotonic()+.3))
        self.assertEqual((self.session/'lease.json').read_bytes(),revoked)
        (self.session/'STOP_NAV').touch()
        self.robot.python(remote_code(str(self.session),'run',deadline,boot,10,gid,time.monotonic()+.3))
        self.assertEqual((self.session/'lease.json').read_bytes(),revoked)

    def test_one_ssh_renewal_per_browser_receipt(self):
        self.relay.exchange(self.source)  # Initial read-only clock probe.
        original = self.robot.python
        calls = []
        def count(code, timeout=10):
            calls.append(code)
            return original(code, timeout)
        self.robot.python = count
        self.assertTrue(self.relay.exchange(self.source)['renewed'])
        before = (self.session/'lease.json').read_bytes()
        for _ in range(8):
            self.assertTrue(self.relay.exchange(self.source)['skipped_duplicate'])
        self.assertEqual(len(calls), 1)
        self.assertEqual(before, (self.session/'lease.json').read_bytes())
        self.source.update(received=time.monotonic(), sequence=2)
        self.relay.exchange(self.source)
        self.assertEqual(len(calls), 2)

    def test_failed_exchange_can_retry_same_receipt(self):
        self.relay.exchange(self.source)
        original = self.robot.python
        def fail(code, timeout=10):
            raise TimeoutError('simulated SSH timeout')
        self.robot.python = fail
        with self.assertRaises(TimeoutError):
            self.relay.exchange(self.source)
        self.assertIsNone(self.relay.forwarded_receipt)
        self.robot.python = original
        self.assertTrue(self.relay.exchange(self.source)['renewed'])
        self.assertTrue(self.relay.exchange(self.source)['skipped_duplicate'])

    def test_new_run_is_not_suppressed_by_previous_receipt(self):
        self.relay.exchange(self.source)
        self.relay.exchange(self.source)
        self.source['run_id'] = 'new-run'
        (self.session/'navigation_status.json').write_text(json.dumps(dict(motion_enabled=True,run_id='new-run')))
        self.assertTrue(self.relay.exchange(self.source)['renewed'])
        self.assertEqual(json.loads((self.session/'lease.json').read_text())['run_id'], 'new-run')

    def test_browser_expiry_does_not_renew(self):
        self.assertEqual(self.relay.exchange(self.source)['state'], 'clock_probe')
        self.assertTrue(self.relay.exchange(self.source)['renewed'])
        path = self.session/'lease.json'
        before = path.read_bytes()
        self.source['received'] -= 4
        self.assertEqual(self.relay.exchange(self.source)['state'], 'browser_expired')
        self.assertEqual(before, path.read_bytes())

    def test_delayed_command_expired_deadline_and_wrong_run(self):
        self.relay.exchange(self.source)
        boot = self.relay.anchor[2]
        result = json.loads(self.robot.python(remote_code(str(self.session),'run',time.monotonic()-1,boot,1)))
        self.assertEqual(result['reason'], 'deadline_expired')
        result = json.loads(self.robot.python(remote_code(str(self.session),'other',time.monotonic()+2,boot,2)))
        self.assertEqual(result['reason'], 'inactive_or_changed_run')
        result = json.loads(self.robot.python(remote_code(str(self.session),'run',time.monotonic()+2,'old-boot',3)))
        self.assertEqual(result['reason'], 'robot_rebooted')
        self.assertFalse((self.session/'lease.json').exists())

    def test_stop_and_out_of_order_requests(self):
        self.relay.exchange(self.source)
        self.relay.exchange(self.source)
        path = self.session/'lease.json'
        before = path.read_bytes()
        lease = json.loads(before)
        older = lease['monotonic']+lease['ttl']-.1
        result = json.loads(self.robot.python(remote_code(str(self.session),'run',older,self.relay.anchor[2],0)))
        self.assertEqual(result['reason'], 'newer_lease_already_present')
        (self.session/'STOP_NAV').touch()
        self.source['received']=time.monotonic()
        self.assertEqual(self.relay.exchange(self.source)['state'], 'stop_requested')
        self.assertEqual(before,path.read_bytes())

    def test_conservative_clock_anchor_never_adds_network_delay(self):
        # Simulated 400ms return latency consumes expiry budget, even without
        # synchronized workstation and robot clocks.
        self.relay.exchange(self.source)
        stamp, received, boot = self.relay.anchor
        self.relay.anchor = stamp-.4, received, boot
        self.relay.exchange(self.source)
        lease=json.loads((self.session/'lease.json').read_text())
        self.assertLessEqual(lease['monotonic']+lease['ttl'],self.source['received']+3-.39)

    def test_guidance_stale_observer_blocks_new_browser_heartbeats_and_caps_expiry(self):
        self.source["guidance_id"] = "a" * 32
        self.relay.exchange(self.source)
        self.source['observed_until']=time.monotonic()+.7
        self.assertTrue(self.relay.exchange(self.source)['renewed'])
        lease=json.loads((self.session/'lease.json').read_text())
        self.assertLessEqual(lease['monotonic']+lease['ttl'],self.source['observed_until'])
        before=(self.session/'lease.json').read_bytes()
        self.source.update(received=time.monotonic(),sequence=2,observed_until=time.monotonic()-1)
        self.assertEqual(self.relay.exchange(self.source)['state'],'observer_stale')
        self.assertEqual((self.session/'lease.json').read_bytes(),before)
        self.source['observed_until']=time.monotonic()+3
        self.assertTrue(self.relay.exchange(self.source)['renewed'])

    def test_guidance_unknown_observer_is_not_accepted(self):
        self.source["guidance_id"] = "a" * 32
        for value in (None,float('nan'),float('inf'),0):
            self.source['observed_until']=value
            self.assertEqual(self.relay.exchange(self.source)['state'],'observer_stale')
        self.assertFalse((self.session/'lease.json').exists())

    def test_patrol_stale_or_missing_display_does_not_expire_fresh_receipt(self):
        self.source.pop('observed_until')
        self.assertEqual(self.relay.exchange(self.source)['state'], 'clock_probe')
        for seq, value in enumerate((0, None, float('nan'), time.monotonic()-10), 2):
            self.source.update(sequence=seq, received=time.monotonic(), observed_until=value)
            self.assertTrue(self.relay.exchange(self.source)['renewed'])
            lease=json.loads((self.session/'lease.json').read_text())
            self.assertGreater(lease['ttl'], 2.)
            self.assertLessEqual(lease['monotonic']+lease['ttl'], self.source['received']+3.)
        before=(self.session/'lease.json').read_bytes()
        self.source.update(sequence=99, received=time.monotonic()-4)
        self.assertEqual(self.relay.exchange(self.source)['state'], 'browser_expired')
        self.assertEqual((self.session/'lease.json').read_bytes(), before)

    def test_slow_telemetry_does_not_block_heartbeat_or_lease(self):
        (self.root/'navigation_current.json').write_text(json.dumps(dict(id='session',session=str(self.session),active=True)))
        self.robot.block_poll = True
        nav = Navigation(self.robot)
        try:
            self.assertTrue(self.robot.poll_started.wait(1))
            with nav.lock:
                nav.browser_run='run'
                nav.current['robot_boot_id']='boot'
                nav.snapshot=dict(session_id='session',run_id='run')
                nav.snapshot_boot_id='boot'
                nav.snapshot_received=time.monotonic()-10
                nav.snapshot_age=10.
            before=time.monotonic()
            nav.heartbeat(dict(session_id='session',run_id='run',view_fresh=False,client={'visibility':'visible'}))
            self.assertLess(time.monotonic()-before,.1)
            deadline=time.monotonic()+1.2
            while time.monotonic()<deadline and not (self.session/'lease.json').exists():
                time.sleep(.02)
            self.assertTrue((self.session/'lease.json').exists())
            self.assertFalse(self.robot.poll_release.is_set())
        finally:
            self.robot.shutdown.set()
            self.robot.poll_release.set()
            time.sleep(.1)


if __name__=='__main__':
    unittest.main()


class PersistentLeaseTests(unittest.TestCase):
    def setUp(self):
        import subprocess
        import sys
        from unittest.mock import patch
        from sec_console.heartbeat import worker_code
        from sec_console.heartbeat_stream import LeaseStream
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.session = Path(self.tmp.name)
        (self.session/'navigation_status.json').write_text(json.dumps(dict(motion_enabled=True,run_id='run')))
        real_popen = subprocess.Popen
        self.starts = []
        def local_worker(argv, **kwargs):
            self.starts.append(argv)
            return real_popen([sys.executable, '-B', '-u', '-c', self.worker], **kwargs)
        self.worker = worker_code()
        mock = patch('sec_console.heartbeat_stream.subprocess.Popen',side_effect=local_worker)
        mock.start(); self.addCleanup(mock.stop)
        self.stream = LeaseStream('test-host', self.worker)
        self.addCleanup(self.stream.close)

    def exchange(self, **kwargs):
        args=dict(session=str(self.session),run_id='run',deadline=None,boot_id=None,sequence=1)
        args.update(kwargs)
        return self.stream.request(args,timeout=.8)

    def test_persistent_worker_reuses_process_and_rejects_stop_and_expired_messages(self):
        probe=self.exchange(); pid=self.stream.process.pid
        for sequence in range(2,7):
            result=self.exchange(deadline=time.monotonic()+1,boot_id=probe['boot_id'],sequence=sequence)
            self.assertTrue(result['renewed'])
        self.assertEqual(pid,self.stream.process.pid)
        self.assertEqual(len(self.starts),1)
        self.assertIn('StrictHostKeyChecking=yes',self.starts[0])
        before=(self.session/'lease.json').read_bytes()
        self.assertEqual(self.exchange(deadline=time.monotonic()-1,boot_id=probe['boot_id'])['reason'],'deadline_expired')
        (self.session/'STOP_NAV').touch()
        self.assertEqual(self.exchange(deadline=time.monotonic()+2,boot_id=probe['boot_id'])['reason'],'stop_requested')
        self.assertEqual(before,(self.session/'lease.json').read_bytes())

    def test_timeout_discards_channel_and_reconnect_probe_never_renews(self):
        self.worker='import time;time.sleep(10)'
        with self.assertRaises(TimeoutError):self.exchange()
        self.assertFalse(self.stream.connected)
        from sec_console.heartbeat import worker_code
        self.worker=worker_code()
        self.assertEqual(self.exchange()['reason'],'clock_probe')
        self.assertEqual(len(self.starts),2)
        self.assertFalse((self.session/'lease.json').exists())

    def test_silence_cannot_autonomously_extend_lease(self):
        probe=self.exchange()
        self.exchange(deadline=time.monotonic()+.1,boot_id=probe['boot_id'])
        path=self.session/'lease.json';before=path.read_bytes()
        time.sleep(.15)
        after=json.loads(path.read_bytes())
        self.assertEqual(path.read_bytes(),before)
        self.assertGreater(time.monotonic(),after['monotonic']+after['ttl'])

    def test_wrong_response_id_closes_channel(self):
        self.worker='import sys,json\nfor line in sys.stdin:print(json.dumps(dict(request_id=-1,result={})),flush=True)'
        with self.assertRaises(ValueError):self.exchange()
        self.assertFalse(self.stream.connected)


    def test_relay_stream_wiring_reconnect_probes_before_renewing(self):
        robot=SimpleNamespace(host='test-host',transport=object(),store=SimpleNamespace(root=self.session),shutdown=threading.Event())
        source=dict(session=str(self.session),session_id='session',run_id='run',received=time.monotonic(),sequence=1,observed_until=time.monotonic()+30)
        relay=HeartbeatRelay(robot,lambda:source)
        relay.stream=self.stream
        self.assertEqual(relay.exchange(source)['state'],'clock_probe')
        self.assertTrue(relay.exchange(source)['renewed'])
        self.assertTrue(relay.exchange(source)['skipped_duplicate'])
        self.stream.close()
        source.update(received=time.monotonic(),sequence=2)
        self.assertEqual(relay.exchange(source)['state'],'clock_probe')
        self.assertTrue(relay.exchange(source)['renewed'])
        self.assertEqual(len(self.starts),2)
        before=(self.session/'lease.json').read_bytes()
        source['received']-=4
        self.assertEqual(relay.exchange(source)['state'],'browser_expired')
        self.assertEqual((self.session/'lease.json').read_bytes(),before)

    def test_brief_link_delay_keeps_channel_without_extending_lease_deadline(self):
        from sec_console.heartbeat import worker_code
        self.worker = worker_code().replace("result = transact(message['args'])",
            "import time\n        if message['args'].get('sequence') == 2: time.sleep(1.15)\n        result = transact(message['args'])")
        robot=SimpleNamespace(host='test-host',transport=object(),store=SimpleNamespace(root=self.session),shutdown=threading.Event())
        source=dict(session=str(self.session),session_id='session',run_id='run',received=time.monotonic(),sequence=1,observed_until=time.monotonic()+30)
        relay=HeartbeatRelay(robot,lambda:source)
        relay.stream=self.stream
        self.assertEqual(relay.exchange(source)['state'],'clock_probe')
        source.update(received=time.monotonic(),sequence=2)
        self.assertTrue(relay.exchange(source)['renewed'])
        self.assertEqual(len(self.starts),1)
        self.assertTrue(self.stream.connected)
        lease=json.loads((self.session/'lease.json').read_bytes())
        self.assertLessEqual(lease['monotonic']+lease['ttl'],source['received']+3.)
        self.assertLess(lease['ttl'],2.)
