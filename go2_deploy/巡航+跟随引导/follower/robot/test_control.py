import unittest
import numpy as np
from control import FollowController
from opfollower.avoidance import Obstacle

class FakeSolver:
    def reset(self):self.previous=np.zeros(2)
    def solve(self,state):return dict(ok=True,status=0,command=np.array([.4,0.,.1]),solve_ms=1.)

class ControlTests(unittest.TestCase):
    def setUp(self):self.loop=FollowController(FakeSolver());self.loop.select(1)
    def test_rgb_only_cannot_enable_motion(self):
        self.assertFalse(self.loop.observe(1,320,None,1,1))
        np.testing.assert_equal(self.loop.tick(1)['command'],[0,0,0])
    def test_network_age_is_not_refreshed_by_receipt_or_prediction(self):
        self.assertTrue(self.loop.observe(1,320,2,1,1.4))
        self.assertTrue(self.loop.tick(1.5)['ok'])
        np.testing.assert_equal(self.loop.tick(1.61,[Obstacle((.7,.2),(-1,0))])['command'],[0,0,0])
        self.assertEqual(self.loop.last_capture,1.)
    def test_wrong_identity_or_stale_data_cannot_refresh_target(self):
        self.assertFalse(self.loop.observe(2,320,2,1,1))
        self.assertFalse(self.loop.observe(1,320,2,1,1.7))
        self.loop.observe(1,320,2,2,2);self.loop.select(2)
        self.assertFalse(self.loop.tick(2.1)['ok'])
    def test_returning_target_resets_expired_prediction(self):
        self.loop.observe(1,320,2,1,1);self.loop.tick(2)
        self.assertTrue(self.loop.observe(1,400,2.5,2.1,2.1))
        self.assertTrue(self.loop.tick(2.1)['ok'])
        np.testing.assert_equal(self.loop.predictor.mean,[400,2.5,0,0])

if __name__=='__main__':unittest.main()
