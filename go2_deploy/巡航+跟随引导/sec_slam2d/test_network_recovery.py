"""Deterministic fault tests; no ROS, network or motor interfaces."""
import ast
import io
import time
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from .nav_network_recovery import NetworkPause, update_network_pause, request_network_resume
from .mission_context import MissionContext
from .nav_config import speed_profile, parameters


class NetworkRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.pause = NetworkPause()
        self.pause.begin("run", 100.)

    def tick(self, now, sequence=10, scan=None, **values):
        args = dict(now=now, run_id="run", valid_lease=True, sequence=sequence,
                    scan_stamp=now if scan is None else scan, pose=[1., 2., 0.], ready=True)
        args.update(values)
        return self.pause.step(**args)

    def test_fresh_link_and_scans_must_be_stable_before_resuming(self):
        for i in range(4):
            self.assertFalse(self.tick(101.+i*.6, 10+i).get("resumed"))
        self.assertTrue(self.tick(103.4, 14).get("resumed"))
        self.assertFalse(self.pause.active)

    def test_duplicate_or_missing_receipts_never_resume(self):
        for i in range(10):
            self.assertFalse(self.tick(101.+i*.3).get("resumed"))
        self.assertEqual(self.pause.receipts, 0)
        self.assertFalse(self.tick(105., None).get("resumed"))

    def test_frozen_scan_never_resumes_even_with_heartbeats(self):
        for i in range(10):
            self.assertFalse(self.tick(101.+i*.3, 10+i, scan=101.).get("resumed"))

    def test_bad_quality_or_link_restarts_stability_window(self):
        for key in ("valid_lease", "ready"):
            self.pause.reset(); self.pause.begin("run", 100.)
            self.tick(101., 10); self.tick(102., 11)
            self.tick(103., 12, **{key: False})
            self.assertIsNone(self.pause.stable_since)
            self.assertFalse(self.tick(103.5, 13).get("resumed"))

    def test_pose_drift_restarts_window(self):
        self.tick(101., 10); self.tick(102., 11)
        self.assertFalse(self.tick(104., 15, pose=[1.2, 2., 0.]).get("resumed"))
        self.assertEqual(self.pause.stable_since, 104.)

    def test_timeout_holds_task_and_changed_run_is_terminal(self):
        self.assertTrue(self.tick(220., 20)["manual_required"])
        self.assertTrue(self.pause.active)
        for i in range(10):
            self.assertFalse(self.tick(221.+i, 21+i).get("resumed"))
        self.assertIn("error", self.tick(232., 40, run_id="different"))
        self.assertFalse(self.pause.active)
        self.assertEqual(self.tick(233., 41), {})

    def test_cancel_does_not_resurrect_run_and_budget_is_bounded(self):
        self.pause.cancel()
        self.assertEqual(self.tick(101., 11), {})
        for now in (102., 104.):
            self.assertNotIn("error", self.pause.begin("run", now)); self.pause.cancel()
        self.assertNotIn("error", self.pause.begin("run", 106.))
        self.assertTrue(self.pause.manual_required)
        self.assertTrue(self.tick(107., 12)["manual_required"])

    def test_manual_confirmation_is_bound_to_pause_and_requires_new_stability(self):
        self.tick(220., 20)
        old_id = self.pause.pause_id
        for run, pause_id in (("other", old_id), ("run", "old")):
            with self.assertRaises(ValueError):
                self.pause.recheck(run, pause_id, 221.)
        self.pause.recheck("run", old_id, 221.)
        self.assertNotEqual(self.pause.pause_id, old_id)
        with self.assertRaises(ValueError):
            self.pause.recheck("run", old_id, 222.)
        for i in range(4):
            self.assertFalse(self.tick(222.+i*.6, 30+i).get("resumed"))
        self.assertTrue(self.tick(224.4, 34).get("resumed"))

    def test_observation_window_and_retry_budget_remain_unchanged(self):
        self.pause.reset(); self.pause.begin("run", 100., "observation")
        self.assertEqual(self.pause.status(101.)["timeout_s"], 20.)
        self.assertIn("error", self.tick(120., 20))
        self.assertFalse(self.pause.active)
        for now in (130., 140.):
            self.pause.begin("run", now, "observation"); self.pause.cancel()
        self.assertIn("error", self.pause.begin("run", 150., "observation"))

    def test_14_speed_ceiling_defaults_and_controller_agree(self):
        self.assertEqual(speed_profile()["linear_mps"], .25)
        speeds=speed_profile(dict(linear_mps=1.4, angular_rps=.5))
        config=parameters(speeds)["controller_server"]["ros__parameters"]
        for name in ("FollowPath", "TransitPath"):
            self.assertEqual(config[name]["max_vel_x"], 1.4)
            self.assertEqual(config[name]["max_speed_xy"], 1.4)
        for number in (1.40001, float("nan"), True):
            with self.assertRaises(ValueError):speed_profile(dict(linear_mps=number, angular_rps=.5))


class NetworkTransactionTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.m=MissionContext(root=Path(tmp.name), drive_path=Path(tmp.name)/"drive.json",
            run_id="run", state=dict(state="moving", motion_enabled=True),
            local=dict(source_stamp=100., map_pose=[1.,2.,0.], obstacle_scan=dict(wall_time=100.)),
            body=dict(sport=dict(velocity=[0.,0.], yaw_speed=0.)),
            plan=dict(goal=dict(name="test")), handle=Mock(), result=Mock(),
            recovery=Mock(active=False), correction_review=NS(active=False),
            localization_pause=NS(started=None), network_pause=NetworkPause(),
            event=Mock(), motion_progress=Mock(), passage=Mock(),
            last_cmd=[.8,0.,0.], last_cmd_time=99.)
        self.m.result.done.return_value=False
        self.m.recovery.begin.return_value=dict(waiting=True)
        self.stop=Mock(side_effect=self.stop_mission)
        self.track=patch("sec_slam2d.nav_network_recovery.tracking_status",return_value=dict(ready=True,mode="normal"))
        self.track.start();self.addCleanup(self.track.stop)

    def stop_mission(self, message, phase):
        self.m.network_pause.cancel();self.m.run_id=None
        self.m.state.update(state=phase,motion_enabled=False,message=message)

    def update(self, now=100., **kwargs):
        args=dict(independent_error=None, heartbeat=dict(valid=False), recovery_ready=True,
                  last_pose=None, stop=self.stop)
        args.update(kwargs)
        return update_network_pause(self.m, now, **args)

    def fresh(self, now, seq):
        (self.m.root/"lease.json").write_text(json.dumps(dict(run_id="run",monotonic=now,ttl=3.,browser_sequence=seq)))
        self.m.local["source_stamp"]=now
        with patch("sec_slam2d.nav_checks.time.monotonic",return_value=now):
            return self.update(now, heartbeat=dict(valid=True))

    def test_pause_event_uses_actual_runtime_logger_signature(self):
        from . import nav_runtime
        tree=ast.parse(Path(nav_runtime.__file__).read_text())
        function=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="event")
        output=io.StringIO()
        env=dict(json=json,time=time,mission=self.m,pose_trace=output)
        exec(compile(ast.Module(body=[function],type_ignores=[]),"<runtime event>","exec"),env)
        self.m.event=env["event"]
        expected="observation" if self.m.observation is not None else "path"
        self.assertTrue(self.update())
        rows=[json.loads(v) for v in output.getvalue().splitlines()]
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["event"],"network_pause_started")
        self.assertEqual(rows[0]["pause_kind"],expected)
        self.assertEqual(rows[0]["run_id"],"run")
        self.assertEqual(json.loads(self.m.drive_path.read_text())["velocity"],[0.,0.,0.])
        self.assertEqual(self.m.state["state"],"network_wait")
        self.stop.assert_not_called()
        # Other metadata named kind cannot collide with the event discriminator.
        self.m.event("diagnostic",kind="metadata")
        self.assertEqual(json.loads(output.getvalue().splitlines()[-1])["kind"],"metadata")

    def test_pause_cancels_old_goal_keeps_zero_then_requests_replan(self):
        handle=self.m.handle
        handle.cancel_goal_async.side_effect=lambda: self.assertEqual(json.loads(self.m.drive_path.read_text())["velocity"],[0.,0.,0.])
        self.assertTrue(self.update())
        handle.cancel_goal_async.assert_called_once()
        self.assertIsNone(self.m.last_cmd)
        self.assertTrue(self.m.state["motion_enabled"])
        self.assertEqual(self.m.state["state"],"network_wait")
        for i in range(5):self.fresh(101.+i*.6,10+i)
        self.m.recovery.begin.assert_not_called()  # Cancellation ACK is not action completion.
        self.m.arrival_result.done.return_value=True
        for i in range(5):self.fresh(105.+i*.6,20+i)
        self.m.recovery.begin.assert_called_once()
        self.assertEqual(self.m.recovery_kind,"network")
        self.assertEqual(self.m.state["state"],"controller_resume")
        self.assertEqual(json.loads(self.m.drive_path.read_text())["velocity"],[0.,0.,0.])
        self.stop.assert_not_called()

    def test_sensor_loss_or_gate_inhibit_during_pause_stops(self):
        self.update()
        self.update(101., independent_error="遥控器已接管")
        self.stop.assert_called_once_with("遥控器已接管","error")
        self.assertFalse(self.m.network_pause.active)
        self.assertFalse(self.fresh(104., 20))
        self.m.recovery.begin.assert_not_called()

    def test_other_phases_and_completed_actions_cannot_enter_pause(self):
        for phase in ("observing","aligning","verifying","controller_resume","localization_wait"):
            self.m.state["state"]=phase
            self.assertFalse(self.update())
        self.m.state["state"]="moving"
        self.m.result.done.return_value=True
        self.assertFalse(self.update())
        self.assertFalse(self.m.drive_path.exists())

    def test_replanning_error_does_not_reenable_motion(self):
        self.update();self.m.arrival_result.done.return_value=True
        self.m.recovery.begin.return_value=dict(error="恢复次数已达上限")
        for i in range(5):self.fresh(101.+i*.6,10+i)
        self.stop.assert_called_once_with("恢复次数已达上限","error")
        self.assertFalse(self.m.state["motion_enabled"])


class ObservationNetworkTests(NetworkTransactionTests):
    def setUp(self):
        super().setUp()
        from .nav_inspection import Observation
        self.m.local.update(pose=[0.,0.,0.])
        self.obs=Observation(self.m.root,'run',{},self.m.local,dict(shots=3))
        self.obs.started=90.;self.obs.phase_started=95.;self.obs.last_progress=99.
        self.obs.phase='turning';self.obs.captured=1;self.obs.index=1
        self.m.observation=self.obs
        self.m.state['state']='observing'
        self.m.handle=None;self.m.result=None;self.m.arrival_result=None

    # Inherit only fixture/helpers, not path-specific assertions.
    test_pause_cancels_old_goal_keeps_zero_then_requests_replan = None
    test_other_phases_and_completed_actions_cannot_enter_pause = None
    test_replanning_error_does_not_reenable_motion = None

    def test_resume_same_photo_and_phase_after_fresh_stable_link(self):
        self.assertTrue(self.update())
        self.assertEqual(self.m.network_pause.kind,'observation')
        self.assertEqual(json.loads(self.m.drive_path.read_text())['velocity'],[0.,0.,0.])
        for i in range(5):self.fresh(101.+i*.6,10+i)
        self.assertEqual(self.m.state['state'],'observing')
        self.assertIs(self.m.observation,self.obs)
        self.assertEqual((self.obs.phase,self.obs.index,self.obs.captured),('turning',1,1))
        self.assertIsNone(self.obs.link_paused_at)
        self.assertEqual(json.loads(self.m.drive_path.read_text())['velocity'],[0.,0.,0.])
        self.m.recovery.begin.assert_not_called()

        self.stop.assert_not_called()

    def test_pause_still_checks_body_displacement(self):
        self.update()
        self.m.local['pose']=[.3,0.,0.]
        self.update(101.)
        self.assertIn('平移超过',self.stop.call_args[0][0])
        self.assertFalse(self.m.state['motion_enabled'])

    def test_capture_ack_identity_and_absolute_timeout_are_preserved(self):
        self.obs.phase='capture';before=self.obs.phase_started
        self.update()
        for i in range(5):self.fresh(101.+i*.6,10+i)
        self.assertEqual(self.obs.phase_started,before)
        self.assertEqual(self.obs.started,90.)
        self.assertEqual(self.obs.captured,1)

    def test_observation_long_gap_still_ends_at_original_20_second_limit(self):
        self.update(); self.update(120.)
        self.assertIn("超过20秒", self.stop.call_args[0][0])
        self.assertFalse(self.m.network_pause.active)

    def test_observation_absolute_150_second_bound_remains_enforced(self):
        self.obs.started = -51.
        self.update(100.)
        self.assertIn("超过150秒", self.stop.call_args[0][0])
        self.m.recovery.begin.assert_not_called()

    def test_user_stop_cannot_resume_on_later_heartbeats(self):
        self.update();self.stop_mission('user stop','stopped')
        self.m.observation=None
        for i in range(5):self.assertFalse(self.fresh(101.+i*.6,10+i))
        self.assertFalse(self.m.state['motion_enabled'])
        self.m.recovery.begin.assert_not_called()


class ContinuityTransactionTests(NetworkTransactionTests):
    def setUp(self):
        super().setUp()
        self.m.state["map_id"] = "map"
        self.m.plan.update(id="plan", revision=7)
        self.m.patrol = NS(lap=3, index=2)
        self.m.observed_goals = {"already-photographed"}

    def resume_request(self):
        return dict(session_id=self.m.root.name, map_id="map", run_id="run",
                    pause_id=self.m.network_pause.pause_id, plan_id="plan", revision=7)

    def test_historical_38_second_gap_replans_same_waypoint_without_replaying_progress(self):
        patrol, plan, observed = self.m.patrol, self.m.plan, self.m.observed_goals
        self.update(100.)
        self.m.arrival_result.done.return_value = True
        self.update(120.)
        self.assertEqual(self.m.state["state"], "network_wait")
        for i in range(5): self.fresh(138.+i*.6, 40+i)
        self.assertEqual(self.m.state["state"], "controller_resume")
        self.assertIs(self.m.patrol, patrol)
        self.assertIs(self.m.plan, plan)
        self.assertIs(self.m.observed_goals, observed)
        self.assertEqual((patrol.lap, patrol.index), (3, 2))
        self.assertEqual(json.loads(self.m.drive_path.read_text())["velocity"], [0.,0.,0.])
        self.stop.assert_not_called()

    def test_expired_window_never_resumes_without_explicit_confirmation(self):
        self.update(100.); self.m.arrival_result.done.return_value = True
        self.update(220.)
        for i in range(5): self.fresh(222.+i*.6, 40+i)
        self.assertEqual(self.m.state["state"], "network_hold")
        self.m.recovery.begin.assert_not_called()
        req = self.resume_request()
        reply = request_network_resume(self.m, req, 230.)
        self.assertTrue(reply["reviewing"])
        self.m.recovery.begin.assert_not_called()
        with self.assertRaises(ValueError): request_network_resume(self.m, req, 230.1)
        for i in range(5): self.fresh(231.+i*.6, 50+i)
        self.m.recovery.begin.assert_called_once()
        self.stop.assert_not_called()

    def test_changed_plan_cannot_auto_resume(self):
        self.update(); self.m.plan["revision"] = 8
        self.fresh(101., 20)
        self.assertFalse(self.m.state["motion_enabled"])
        self.m.recovery.begin.assert_not_called()

    def test_manual_resume_rejects_stale_identity_or_stop_marker(self):
        self.update(); self.update(220.)
        req = self.resume_request()
        for key, value in (("session_id", "old"), ("map_id", "other"),
                           ("plan_id", "old"), ("revision", 8),
                           ("pause_id", "old"), ("run_id", "old")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                request_network_resume(self.m, dict(req, **{key: value}), 221.)
        for name in ("STOP_NAV", "SHUTDOWN"):
            marker = self.m.root / name; marker.touch()
            with self.assertRaises(ValueError): request_network_resume(self.m, req, 222.)
            marker.unlink()
        self.assertTrue(self.m.network_pause.manual_required)

    def test_sensor_failure_during_manual_hold_still_terminates(self):
        self.update(); self.update(220.)
        self.update(221., independent_error="实时避障扫描中断")
        self.stop.assert_called_once_with("实时避障扫描中断", "error")
        self.assertFalse(self.fresh(225., 80))


class ReplanLinkTests(NetworkTransactionTests):
    # Reuse transaction setup/helpers without duplicating path test cases.
    test_pause_event_uses_actual_runtime_logger_signature = None
    test_pause_cancels_old_goal_keeps_zero_then_requests_replan = None
    test_sensor_loss_or_gate_inhibit_during_pause_stops = None
    test_other_phases_and_completed_actions_cannot_enter_pause = None
    test_replanning_error_does_not_reenable_motion = None

    def prepare(self, phase='controller_resume'):
        from .nav_recovery import ControllerRecovery
        from concurrent.futures import Future
        self.pending = Future()
        self.m.handle = None; self.m.result = None
        self.m.state['state'] = phase
        self.m.recovery = ControllerRecovery(lambda: self.pending, lambda p: p, lambda p: self.pending)
        self.m.recovery.begin('blocked', 99., 99.)

    def test_recovery_phases_keep_original_goal_and_wait_for_fresh_review(self):
        for phase in ('obstacle_wait', 'replanning', 'controller_resume'):
            with self.subTest(phase=phase):
                self.m.network_pause.reset()
                self.prepare(phase)
                plan = self.m.plan
                self.assertTrue(self.update())
                self.assertFalse(self.m.recovery.active)
                self.assertEqual(self.m.state['state'], 'network_wait')
                for i in range(5): self.fresh(101.+i*.6, 10+i)
                self.assertEqual(self.m.state['state'], 'controller_resume')
                self.assertEqual(self.m.recovery.attempts, 1)
                self.assertIs(self.m.plan, plan)
                self.assertEqual(json.loads(self.m.drive_path.read_text())['velocity'], [0.,0.,0.])
                self.stop.assert_not_called()

    def test_pending_follow_completion_and_manual_stop_block_restart(self):
        from concurrent.futures import Future
        self.prepare()
        self.m.recovery.future = self.pending
        self.m.recovery.ack = True
        self.m.recovery.stage = 'follow_ack'
        self.update()
        result = Future()
        handle = Mock(accepted=True)
        handle.get_result_async.return_value = result
        self.pending.set_result(handle)
        handle.cancel_goal_async.assert_called_once()
        for i in range(5): self.fresh(101.+i*.6, 10+i)
        self.assertEqual(self.m.state['state'], 'network_wait')
        self.assertFalse(self.m.recovery.active)
        self.stop_mission('user stop', 'stopped')
        result.set_result(NS(status=5))
        for i in range(5): self.assertFalse(self.fresh(105.+i*.6, 20+i))
        self.assertFalse(self.m.recovery.active)

    def test_recovery_cannot_mask_independent_failure_or_changed_task(self):
        self.prepare()
        self.assertFalse(self.update(independent_error='sensor stale'))
        self.assertFalse(self.m.network_pause.active)
        self.update()
        self.m.plan = dict(goal=dict(name='different'))
        self.fresh(101., 10)
        self.stop.assert_called_once()
        self.assertFalse(self.m.recovery.active)


if __name__ == "__main__":
    unittest.main()
