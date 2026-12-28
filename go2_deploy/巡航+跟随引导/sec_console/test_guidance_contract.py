import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from .heartbeat import HeartbeatRelay
from .navigation import Navigation
from .storage import ApiError
from .test_heartbeat import FakeRobot


class GuidanceContractTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name);self.robot=FakeRobot(self.root)
        self.nav=Navigation(self.robot,autostart=False)
        self.nav.current=dict(id='session',session=str(self.root),map_id='map',active=True)
        self.robot.store.waypoints=lambda _mid:dict(revision=1)
        self.nav.settings=dict(linear_mps=1.4,angular_rps=1.,revision=3)
        self.nav.snapshot=dict(motion_enabled=False,guidance_contract_revision='guest_permit_v1')
        self.nav.request=Mock(return_value={})
        self.body=dict(map_id='map',revision=1,plan_id='plan',speed_revision=3,guidance_id='a'*32)

    def test_guide_caps_forward_speed_without_changing_saved_settings(self):
        self.nav.move(self.body)
        self.assertEqual(self.nav.request.call_args.args[1]['speeds'],dict(linear_mps=.6,angular_rps=1.))
        self.assertEqual(self.nav.settings['revision'],3)
        self.assertEqual(self.nav.settings['linear_mps'],1.4)
        self.nav.move({k:v for k,v in self.body.items() if k!='guidance_id'})
        self.assertEqual(self.nav.request.call_args.args[1]['speeds']['linear_mps'],1.4)

    def test_old_runtime_rejects_guide_but_normal_navigation_still_works(self):
        self.nav.snapshot.pop('guidance_contract_revision')
        with self.assertRaises(ApiError):self.nav.move(self.body)
        self.nav.request.assert_not_called()
        self.nav.move({k:v for k,v in self.body.items() if k!='guidance_id'})
        self.nav.request.assert_called_once()

    def test_browser_cannot_extend_guest_deadline_without_matching_guide(self):
        self.nav.browser_run='run';self.nav.guidance_id='a'*32
        until=time.monotonic()+.2
        base=dict(session_id='session',run_id='run',view_fresh=True)
        self.nav.heartbeat(dict(base,guidance_id='a'*32,guidance_until=until))
        self.assertEqual(self.nav.guidance_until,until)
        self.nav.heartbeat(base)
        self.nav.heartbeat(dict(base,guidance_id='b'*32,guidance_until=time.monotonic()+.3))
        self.assertEqual(self.nav.guidance_until,until)
        self.nav.heartbeat(dict(base,guidance_id='a'*32,guidance_until=time.monotonic()+5))
        self.assertEqual(self.nav.guidance_until,0)

    def test_delayed_relay_never_refreshes_expired_identity_proof(self):
        (self.root/'navigation_status.json').write_text(json.dumps(dict(motion_enabled=True,run_id='run')))
        src=dict(session=str(self.root),session_id='session',run_id='run',received=time.monotonic(),
                 sequence=1,observed_until=time.monotonic()+3,guidance_id='a'*32,guidance_until=time.monotonic()+.2)
        relay=HeartbeatRelay(self.robot,lambda:src)
        relay.exchange(src)
        relay.exchange(src)
        first=json.loads((self.root/'lease.json').read_text())
        self.assertLessEqual(first['guidance_until'],src['guidance_until'])
        src.update(received=time.monotonic(),sequence=2,guidance_until=time.monotonic()-.1)
        relay.exchange(src)
        second=json.loads((self.root/'lease.json').read_text())
        self.assertEqual(second['guidance_until'],0)
        self.assertGreater(second['ttl'],0,'browser lease does not imply guest permission')


if __name__=='__main__':unittest.main()
