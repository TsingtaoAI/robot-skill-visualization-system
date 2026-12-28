import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .amcl_update_policy import AmclUpdatePolicy
from .amcl_support import AmclSession


def feed(policy, t, pose=(0., 0., 0.), tf=True):
    policy.observe_scan(100.+t, pose, t)
    if tf:
        policy.observe_tf(100.+t+.2, t)


def initialized():
    p = AmclUpdatePolicy()
    feed(p, 0.)
    assert p.observe_pose(100., 0.)
    return p


class AmclUpdateTests(unittest.TestCase):
    def test_stationary_refresh_is_two_seconds_not_two_hz(self):
        p = initialized()
        requested = []
        for i in range(1, 51):
            t = i*.1
            feed(p, t)
            if p.request_due(t):
                requested.append(t)
                p.requested(t)
                p.observe_pose(100.+t, t)
        self.assertEqual(requested, [2., 4.])

    def test_turning_both_directions_uses_native_updates_only(self):
        for sign in (-1, 1):
            p = initialized()
            for i in range(1, 101):
                t = i*.1
                feed(p, t, (0., 0., sign*.3*t))
                if i % 2 == 0:
                    p.observe_pose(100.+t, t)
                self.assertFalse(p.request_due(t))
                self.assertTrue(p.validity(t, .1)['fresh'])

    def test_stationary_output_can_be_held_without_rewriting_pose_stamp(self):
        p = initialized()
        for i in range(1, 20):
            feed(p, i*.1)
        self.assertTrue(p.validity(1.9, 1.9)['fresh'])
        self.assertTrue(p.validity(1.9, 1.9)['estimate_held'])
        self.assertEqual(p.pose_stamp, 100.)

    def test_frozen_estimate_eventually_fails_even_with_live_tf_and_scans(self):
        p = initialized()
        for i in range(1, 42):
            feed(p, i*.1)
        self.assertFalse(p.validity(4.1, 4.1)['fresh'])

    def test_frozen_scan_or_tf_cannot_be_refreshed_by_ui_ticks(self):
        p = initialized()
        for i in range(1, 21):
            p.observe_tf(100.+i*.1, i*.1)
        self.assertFalse(p.validity(2., .1)['fresh'])
        p = initialized()
        for i in range(1, 21):
            feed(p, i*.1, tf=False)
        self.assertFalse(p.validity(2., .1)['fresh'])
        self.assertEqual(p.tf_time, 0.)

    def test_movement_after_rest_has_response_window_not_immediate_stale_error(self):
        p = initialized()
        for i in range(1, 20):
            feed(p, i*.1)
        feed(p, 2., (.1, 0., 0.))
        self.assertTrue(p.validity(2., 2.)['fresh'])
        for i in range(21, 36):
            feed(p, i*.1, (.1, 0., 0.))
        status = p.validity(3.5, 3.5)
        self.assertFalse(status['fresh'])
        self.assertIn('机身已运动', status['reason'])
        self.assertFalse(p.request_due(3.5))

    def test_small_motion_accumulates_against_last_filter_update(self):
        p = initialized()
        for i in range(1, 21):
            feed(p, i*.1, (.004*i, 0., 0.))
        self.assertIsNotNone(p.wait_since)
        self.assertFalse(p.request_due(2.))

    def test_duplicate_or_delayed_pose_does_not_extend_validity(self):
        p = initialized()
        self.assertFalse(p.observe_pose(100., 1.))
        self.assertEqual(p.pose_time, 0.)
        feed(p, 1.)
        self.assertFalse(p.observe_pose(101., 3.))
        self.assertEqual(p.pose_time, 0.)
        self.assertFalse(p.observe_pose(999., 3.))

    def test_scan_clock_reversal_fails_closed(self):
        p = initialized()
        feed(p, 1.)
        self.assertFalse(p.observe_scan(100.5, (0., 0., 0.), 2.))
        self.assertIn('倒退', p.validity(2., .1)['reason'])
        self.assertFalse(p.request_due(2.))

    def test_tf_duplicate_does_not_refresh_age(self):
        p = initialized()
        p.observe_tf(100.2, 1.)
        self.assertEqual(p.tf_time, 0.)

    def test_out_and_back_does_not_count_as_standstill(self):
        p = initialized()
        for t, x in ((.1, .04), (.2, .06), (.3, .04), (.4, 0.), (.5, 0.)):
            feed(p, t, (x, 0., 0.))
        self.assertFalse(p.stationary())

    def test_session_does_not_call_no_motion_service_during_rotation(self):
        p = initialized()
        session = AmclSession.__new__(AmclSession)
        session.update_policy = p
        session.pending = None
        session.initialized = True
        session.error = None
        session.last_update = 0.
        calls = []
        session.empty_type = SimpleNamespace(Request=lambda: object())
        session.update_client = SimpleNamespace(service_is_ready=lambda: True,
                                               call_async=lambda req: calls.append(req))
        for i in range(1, 50):
            t = i*.1
            feed(p, t, (0., 0., t*.4))
            if i % 2 == 0:
                p.observe_pose(100.+t, t)
            with patch('time.monotonic', return_value=t):
                session.tick(True)
        self.assertEqual(calls, [])

    def test_stationary_three_real_estimates_fit_existing_eight_second_review(self):
        p = initialized()
        observations = []
        for i in range(1, 71):
            t = i*.1
            feed(p, t)
            if p.request_due(t):
                p.requested(t)
                p.observe_pose(100.+t, t)
                observations.append(t)
        self.assertEqual(observations, [2., 4., 6.])
        self.assertLess(observations[-1], 8.)

    def test_session_status_holds_actual_estimate_stamp_and_reports_policy(self):
        p = initialized()
        for i in range(1, 20):
            feed(p, i*.1)
        session = AmclSession.__new__(AmclSession)
        session.update_policy = p
        session.mode = 'manual'
        session.initialized = True
        session.error = None
        session.pose = dict(stamp=100., xy_yaw=[0., 0., 0.], covariance=[0.]*36)
        session.cloud = [[0., 0., 0.]]*100
        session.pose_time = session.cloud_time = 0.
        session.status_key = None
        with patch('time.monotonic', return_value=1.9):
            status = session.status()
        self.assertTrue(status['ready'])
        self.assertEqual(status['pose_stamp'], 100.)
        self.assertTrue(status['update_status']['estimate_held'])
        with patch('time.monotonic', return_value=4.):
            status = session.status()
        self.assertFalse(status['fresh'])
        self.assertFalse(status['ready'])


if __name__ == '__main__':
    unittest.main()
