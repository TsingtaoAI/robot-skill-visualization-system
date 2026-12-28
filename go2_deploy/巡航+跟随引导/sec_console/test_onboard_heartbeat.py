import threading
import unittest
from types import SimpleNamespace as NS
from .navigation import Navigation


class OnboardHeartbeatTests(unittest.TestCase):
    def source(self, **changes):
        obj=NS(lock=threading.RLock(),active=lambda:True,browser_run='run',
            snapshot=dict(session_id='session',execution=dict(owner='onboard',run_id='run')),
            current=dict(id='session',session='/robot/session'),guidance_id=None,
            last_browser=100.,browser_sequence=1,guidance_until=0.)
        obj.__dict__.update(changes)
        return Navigation.heartbeat_source(obj)

    def test_local_run_stops_redundant_ssh_lease_forwarding(self):
        self.assertIsNone(self.source())

    def test_legacy_other_session_and_other_run_keep_lease_contract(self):
        for snapshot in [{},dict(session_id='different',execution=dict(owner='onboard',run_id='run')),
                         dict(session_id='session',execution=dict(owner='onboard',run_id='old'))]:
            self.assertEqual(self.source(snapshot=snapshot)['run_id'],'run')

    def test_stopped_browser_cannot_renew_any_task(self):
        self.assertIsNone(self.source(browser_run=None))


if __name__=='__main__':unittest.main()
