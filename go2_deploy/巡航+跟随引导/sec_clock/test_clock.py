"""Focused checks: all clock setters, root privileges and SSH are mocked."""
import contextlib
import fcntl
import json
import math
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from sec_clock import helper
from sec_clock.client import ClockSync, select_sample


def sample(boot="boot", offset=100.0, installed=True):
    return dict(boot_id=boot, monotonic=900., wall_time=1704067200.-offset,
                reference_unix=1704067200., rtt_s=.02, wall_elapsed_s=.02,
                offset_s=offset, installed=installed)


class ClockTests(unittest.TestCase):
    def test_reference_uses_robot_elapsed_not_host_monotonic(self):
        request=dict(boot_id="boot", reference_monotonic=900., reference_unix=1704067200.)
        self.assertEqual(helper.target_time(request, 903., "boot"),1704067203.)
        for change, now, boot in [({}, 911., "boot"), ({},899.,"boot"), ({},903.,"new"),
                                  ({"reference_unix":float("nan")},903.,"boot"),
                                  ({"reference_unix":123.},903.,"boot")]:
            with self.assertRaises(ValueError): helper.target_time(dict(request,**change),now,boot)

    def test_bad_network_or_source_clock_jump_is_rejected(self):
        best=sample(); slow=dict(best,rtt_s=.8,wall_elapsed_s=.8)
        self.assertEqual(select_sample([slow,best]),best)
        for rows in ([slow],[dict(best,wall_elapsed_s=20)],[best,sample(boot="new")],[best,dict(best,reference_unix=1704067210.)]):
            with self.assertRaises(ValueError):select_sample(rows)

    def test_active_session_lock_prevents_clock_set(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"live_sessions").mkdir()
            with (root/"live_sessions/live.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with patch.object(helper,"navigation_processes",return_value=[]), patch.object(helper.time,"clock_settime") as setter:
                    with self.assertRaisesRegex(ValueError,"active"):
                        with helper.idle_locks(root): pass
                    setter.assert_not_called()

    def test_other_navigation_process_is_not_modified(self):
        with tempfile.TemporaryDirectory() as d:
            proc=Path(d);(proc/"123").mkdir()
            (proc/"123/cmdline").write_bytes(b"python3\0/home/unitree/nav_patrol/guard.py\0")
            self.assertEqual(helper.navigation_processes(proc),[123])
            with patch.object(helper,"navigation_processes",return_value=[123]):
                with self.assertRaisesRegex(ValueError,"navigation_processes_active"):
                    with helper.idle_locks(proc):pass

    def test_apply_only_changes_clock_after_guards(self):
        request=dict(boot_id="boot",reference_monotonic=900.,reference_unix=1704067200.)
        with tempfile.TemporaryDirectory() as d, patch.object(helper.os,"geteuid",return_value=0), patch.object(helper,"idle_locks",return_value=contextlib.nullcontext()), patch.object(helper,"probe",return_value=dict(boot_id="boot",wall_time=1000.,monotonic=903.,revision=helper.REVISION)), patch.object(helper.time,"monotonic",return_value=903.), patch.object(helper.time,"time",return_value=1000.), patch.object(helper.time,"clock_settime") as setter:
            out=helper.apply(request,Path(d),Path(d)/"state.json")
            setter.assert_called_once_with(helper.time.CLOCK_REALTIME,1704067203.)
            self.assertTrue(out["adjusted"])
            self.assertTrue((Path(d)/"state.json").is_file())
            setter.reset_mock()
            with self.assertRaises(ValueError): helper.apply(dict(request,boot_id="old"),Path(d))
            setter.assert_not_called()

    def robot(self, path, active=False):
        return SimpleNamespace(config={"clock_sync":{"enabled":True}},lock=threading.RLock(),
            current=None,operation=None,navigation=SimpleNamespace(active=lambda:active),
            store=SimpleNamespace(root=path),ssh=Mock(return_value=json.dumps(dict(ok=True,revision=helper.REVISION,adjusted=True,offset_before_s=100.)).encode()))

    def test_startup_reboot_and_reconnect_are_independent_of_host_ip(self):
        with tempfile.TemporaryDirectory() as d:
            robot=self.robot(Path(d));c=ClockSync(robot)
            with patch.object(c,"sample",side_effect=[sample(),sample(),sample(),sample(offset=.01),sample(offset=.01),sample(offset=.01)]):c.check_once()
            self.assertEqual(c.summary["state"],"synced");self.assertEqual(robot.ssh.call_count,1)
            self.assertFalse(c.synchronizing)
            with patch.object(c,"sample",return_value=sample(offset=.01)):c.check_once()
            self.assertEqual(robot.ssh.call_count,1)
            with patch.object(c,"sample",side_effect=[sample(boot="new"),sample(boot="new"),sample(boot="new"),sample(boot="new",offset=.01),sample(boot="new",offset=.01),sample(boot="new",offset=.01)]):c.check_once()
            self.assertEqual(robot.ssh.call_count,2)
            self.assertNotIn("192.168",str(robot.ssh.call_args))

    def test_busy_missing_helper_and_failed_apply_never_claim_success(self):
        with tempfile.TemporaryDirectory() as d:
            robot=self.robot(Path(d),active=True);c=ClockSync(robot)
            with patch.object(c,"sample",return_value=sample()):c.check_once()
            self.assertEqual(c.summary["state"],"waiting_idle");robot.ssh.assert_not_called()
            with patch.object(c,"sample",return_value=sample(installed=False)):c.check_once()
            self.assertEqual(c.summary["state"],"needs_install");robot.ssh.assert_not_called()
            robot.navigation.active=lambda:False;robot.ssh.side_effect=RuntimeError("SSH down")
            with patch.object(c,"sample",return_value=sample()),self.assertRaises(RuntimeError):c.check_once()
            self.assertIsNone(c.verified_boot);self.assertFalse(c.synchronizing)

class StartupClockTests(unittest.TestCase):
    robot = ClockTests.robot
    def test_own_startup_operation_does_not_block_clock_and_holds_transaction(self):
        with tempfile.TemporaryDirectory() as d:
            robot=self.robot(Path(d));robot.operation=dict(state="running")
            clock=ClockSync(robot)
            rows=[sample(),sample(),sample(),sample(offset=.01),sample(offset=.01),sample(offset=.01)]
            with patch.object(clock,"sample",side_effect=rows):
                with clock.startup(robot.operation) as boot:
                    self.assertEqual(boot,"boot")
                    self.assertFalse(clock._transaction.acquire(blocking=False))
            self.assertTrue(clock._transaction.acquire(blocking=False));clock._transaction.release()
            robot.ssh.assert_called_once()

    def test_other_operation_missing_helper_and_busy_navigation_prevent_launch(self):
        for active,installed in ((False,True),(False,False),(True,True)):
            with tempfile.TemporaryDirectory() as d:
                robot=self.robot(Path(d),active=active);robot.operation=dict(state="running")
                clock=ClockSync(robot)
                with patch.object(clock,"sample",return_value=sample(installed=installed)):
                    with self.assertRaises(ValueError):
                        with clock.startup(dict(state="running")):self.fail("launch must not run")
                robot.ssh.assert_not_called()

    def test_disabled_clock_keeps_explicit_configuration_and_does_not_connect(self):
        with tempfile.TemporaryDirectory() as d:
            robot=self.robot(Path(d));robot.config["clock_sync"]["enabled"]=False
            clock=ClockSync(robot)
            with patch.object(clock,"sample") as probe:
                with clock.startup({}) as boot:self.assertIsNone(boot)
                probe.assert_not_called()

if __name__=="__main__":unittest.main()
