"""Task continuation API tests: disposable files, mocked SSH, no robot access."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from .robot import Robot
from .storage import Store, ApiError


class TaskContinuityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        remote = "/home/unitree/nav_thesis_sec/fixture"
        self.robot = Robot(dict(robot=dict(ssh_host="unused", remote_root=remote),
                                clock_sync=dict(enabled=False)), Store(root / "data"),
                           root, autostart=False)
        self.nav = self.robot.navigation
        self.nav.current = dict(id="session", session=remote+"/live_sessions/session",
                                map_id="map", active=True, robot_boot_id="boot")
        self.nav.snapshot = dict(session_id="session", map_id="map", run_id="run",
            motion_enabled=True, state="network_hold", plan=dict(id="plan", revision=7),
            network_recovery=dict(active=True, kind="path", manual_required=True, pause_id="pause"))
        self.nav.snapshot_received = time.monotonic()
        self.nav.snapshot_age = .1
        self.nav.snapshot_boot_id = "boot"
        self.robot.store.waypoints = Mock(return_value=dict(revision=7))
        self.robot.python = Mock(side_effect=["ok", json.dumps(dict(ok=True, result=dict(run_id="run", reviewing=True)))])
        mode = patch("sec_console.navigation.check_motion_mode", return_value={})
        self.preflight = mode.start(); self.addCleanup(mode.stop)
        self.body = dict(session_id="session", map_id="map", run_id="run", pause_id="pause", plan_id="plan", revision=7)

    def test_resume_reviews_existing_run_after_same_boot_preflight(self):
        result = self.nav.resume(self.body)
        self.assertTrue(result["reviewing"])
        self.assertEqual((result["session_id"], result["run_id"]), ("session", "run"))
        self.preflight.assert_called_once_with(self.robot, expected_boot="boot")
        self.assertIn("'kind': 'resume'", self.robot.python.call_args_list[0].args[0])
        self.assertEqual(self.nav.browser_run, "run")
        self.assertFalse(self.nav.starting)

    def test_stale_or_unverified_state_cannot_request_resume(self):
        self.nav.snapshot_age = 4.
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.nav.snapshot_age = .1; self.nav.snapshot_boot_id = "other-boot"
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.robot.python.assert_not_called()
        self.assertIsNone(self.nav.browser_run)

    def test_closed_session_and_terminated_run_cannot_resume(self):
        self.nav.current["active"] = False
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.nav.current["active"] = True; self.nav.snapshot["motion_enabled"] = False
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.robot.python.assert_not_called()

    def test_all_identity_fields_and_waypoint_revision_are_required(self):
        for key in self.body:
            with self.subTest(key=key), self.assertRaises(ApiError):
                self.nav.resume(dict(self.body, **{key: "different"}))
        self.robot.store.waypoints.return_value = dict(revision=8)
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.robot.python.assert_not_called()

    def test_preflight_failure_does_not_renew_heartbeats(self):
        self.preflight.side_effect = ApiError(409, "robot_rebooted", "rebooted")
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.robot.python.assert_not_called()
        self.assertIsNone(self.nav.heartbeat_source())

    def test_task_changes_during_preflight_are_rechecked_before_write(self):
        def changed(*args, **kwargs):
            self.nav.snapshot["network_recovery"]["pause_id"] = "new-pause"
        self.preflight.side_effect = changed
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.robot.python.assert_not_called()

    def test_stop_during_preflight_cannot_submit_resume(self):
        self.preflight.side_effect = lambda *a, **k: self.nav.stop()
        self.robot.python.side_effect = None; self.robot.python.return_value = "ok"
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.assertEqual(self.robot.python.call_count, 1)
        self.assertIn("STOP_NAV", self.robot.python.call_args.args[0])
        self.assertIsNone(self.nav.browser_run)

    def test_stop_after_confirmation_before_request_dispatch_still_wins(self):
        self.robot.python.side_effect = None; self.robot.python.return_value = "ok"
        self.nav.audit = Mock(side_effect=lambda event, **kw: self.nav.stop() if event == "request" else None)
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.assertEqual(self.robot.python.call_count, 1)
        self.assertIn("STOP_NAV", self.robot.python.call_args.args[0])
        self.assertIsNone(self.nav.browser_run)

    def test_late_resume_response_after_stop_cannot_rearm_browser(self):
        def command(code):
            if "/responses/" in code:
                self.nav.stop()
                return json.dumps(dict(ok=True, result=dict(run_id="run", reviewing=True)))
            return "ok"
        self.robot.python.side_effect = command
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.assertIsNone(self.nav.browser_run)
        self.assertEqual(self.nav.last_browser, 0.)

    def test_remote_rejection_cannot_rearm_browser(self):
        self.robot.python.side_effect = ["ok", json.dumps(dict(ok=False, error="stale pause"))]
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.assertIsNone(self.nav.browser_run)

    def test_repeated_request_is_serialized(self):
        self.nav.starting = True
        with self.assertRaises(ApiError): self.nav.resume(self.body)
        self.robot.python.assert_not_called()

    def test_held_task_cannot_be_replaced_by_new_start_or_speed_changes(self):
        with self.assertRaises(ApiError):
            self.nav.move(dict(map_id="map", revision=7, plan_id="plan", speed_revision=0))
        with self.assertRaises(ApiError):
            self.nav.save_speed_settings(dict(revision=0, linear_mps=.25, angular_rps=.5))
        self.robot.python.assert_not_called()

    def test_guidance_observer_budget_requires_browser_and_identified_full_status(self):
        self.nav.guidance_id="a"*32
        self.nav.browser_run='run'
        self.nav.heartbeat(dict(session_id='session',run_id='run',guidance_id='a'*32,view_fresh=True))
        self.assertGreater(self.nav.heartbeat_source()['observed_until'],time.monotonic())
        self.nav.snapshot_age=3.1
        self.assertLess(self.nav.heartbeat_source()['observed_until'],time.monotonic())
        self.nav.snapshot_age=.1;self.nav.snapshot_boot_id='other-boot'
        self.assertEqual(self.nav.heartbeat_source()['observed_until'],0)
        self.nav.snapshot_boot_id='boot'
        self.nav.heartbeat(dict(session_id='session',run_id='run',guidance_id='a'*32,view_fresh=False))
        self.assertEqual(self.nav.heartbeat_source()['observed_until'],0)

    def test_navigation_page_cannot_overwrite_guidance_owner_evidence(self):
        self.nav.guidance_id='a'*32;self.nav.browser_run='run'
        self.nav.heartbeat(dict(session_id='session',run_id='run',guidance_id='a'*32,
            view_fresh=True,guidance_until=time.monotonic()+.25))
        source=self.nav.heartbeat_source()
        for gid in (None,'b'*32):
            result=self.nav.heartbeat(dict(session_id='session',run_id='run',guidance_id=gid,view_fresh=False))
            self.assertEqual(self.nav.heartbeat_source(),source)
            self.assertTrue(result['ignored'])
        self.nav.heartbeat_relay.wakeup.clear()
        self.nav.heartbeat(dict(session_id='session',run_id='run',guidance_id='a'*32,
            view_fresh=True,guidance_until=0.))
        self.assertEqual(self.nav.guidance_until,0.)
        self.assertTrue(self.nav.heartbeat_relay.wakeup.is_set())

    def test_patrol_heartbeat_source_does_not_read_telemetry_status(self):
        self.nav.browser_run='run'
        self.nav.snapshot_age=30.
        self.nav.heartbeat(dict(session_id='session',run_id='run',view_fresh=False))
        with patch.object(self.nav, 'status', side_effect=AssertionError('telemetry must be independent')):
            source=self.nav.heartbeat_source()
        self.assertEqual(source['run_id'], 'run')
        self.assertGreater(source['received'], time.monotonic()-1)
        self.assertIsNone(source['guidance_id'])


if __name__ == "__main__":
    unittest.main()
