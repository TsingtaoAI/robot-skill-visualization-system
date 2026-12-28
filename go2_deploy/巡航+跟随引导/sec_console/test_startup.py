"""Startup mode gates and reboot cleanup; all SSH and actuation are mocked."""
import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from sec_console.motion_preflight import validate_motion_state, check_motion_mode, PROBE
from sec_console.storage import Store, ApiError
from sec_console.robot import Robot


def ready():
    return dict(boot_id="boot", service_code=0, mode_code=0, mode=dict(name="mcf"),
                services=[dict(name=n,status=0 if n=="mcf" else 1)
                          for n in ("mcf","sport_mode","advanced_sport","ai_sport")])


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.robot=Robot(dict(robot=dict(ssh_host="unused",remote_root="/home/unitree/nav_thesis_sec/slam2d_ws")),Store(self.root/"data"),self.root,autostart=False)

    def wait(self):
        until=time.monotonic()+2
        while time.monotonic()<until:
            op=self.robot.operation
            if op["state"]!="running" and (self.robot.store.root/"operations"/(op["id"]+".json")).exists():break
            time.sleep(.01)
        self.assertNotEqual(self.robot.operation["state"],"running")
        return self.robot.operation

    def test_known_mcf_mode_passes_and_other_modes_fail(self):
        validate_motion_state(ready(), "boot")
        for key,value in (("service_code",1),("mode_code",1),("mode",dict(name="")),("services",[])):
            state=ready();state[key]=value
            with self.assertRaises(ApiError):validate_motion_state(state)
        state=ready();state["services"][1]["status"]=0
        with self.assertRaises(ApiError):validate_motion_state(state)
        with self.assertRaises(ApiError):validate_motion_state(ready(),"previous-boot")

    def test_probe_is_read_only_and_ignores_sdk_banner(self):
        for setter in ("SelectMode(","ServiceSwitch(","ReleaseMode(","Move(","StandUp("):
            self.assertNotIn(setter,PROBE)
        self.robot.ssh=Mock(return_value=('SDK banner\nSEC_MOTION_STATE='+json.dumps(ready())).encode())
        self.assertEqual(check_motion_mode(self.robot)["boot_id"],"boot")
        self.robot.ssh.side_effect=TimeoutError()
        with self.assertRaises(ApiError):check_motion_mode(self.robot)

    def test_startup_rejects_before_launch_if_clock_fails(self):
        launch=Mock()
        with patch.object(self.robot.clock_sync,"startup",side_effect=ValueError("clock failed")):
            self.robot.begin("start_localization",launch);op=self.wait()
        self.assertEqual(op["state"],"failed");launch.assert_not_called()

    def test_all_launch_types_check_mode_before_launch(self):
        for kind in ("start_localization","start_scan","resume_scan"):
            launch=Mock()
            with patch("sec_console.robot.check_motion_mode",side_effect=ApiError(409,"wrong_mode","wrong mode")):
                self.robot.begin(kind,launch);op=self.wait()
            self.assertEqual(op["state"],"failed");launch.assert_not_called()
        launch=Mock(return_value={"started":True})
        with patch("sec_console.robot.check_motion_mode",return_value=ready()):
            self.robot.begin("start_localization",launch);op=self.wait()
        self.assertEqual(op["state"],"succeeded");launch.assert_called_once()
        self.assertEqual(op["robot_boot_id"],"boot")

    def test_start_and_stand_rejected_without_writing_motion_request(self):
        nav=self.robot.navigation;nav.current=dict(id="n",session="unused",active=True,robot_boot_id="boot")
        self.robot.python=Mock()
        for kind in ("start","stand"):
            with patch("sec_console.navigation.check_motion_mode",side_effect=ApiError(409,"wrong_mode","wrong mode")):
                with self.assertRaises(ApiError):nav._request(kind)
        self.robot.python.assert_not_called()

    def test_reboot_invalidates_only_proven_old_sessions(self):
        nav=self.robot.navigation
        nav.current=dict(id="n",active=True,robot_boot_id="boot")
        self.robot.current=dict(id="m",phase="mapping",robot_boot_id="boot")
        self.robot.observe_boot("boot")
        self.assertTrue(nav.active());self.assertEqual(self.robot.current["phase"],"mapping")
        self.robot.observe_boot("new")
        self.assertFalse(nav.active());self.assertEqual(self.robot.current["phase"],"stopped")
        self.assertIsNone(nav.status()["telemetry_age_s"])
        nav.current=dict(id="legacy",active=True)
        self.robot.observe_boot("newer");self.assertTrue(nav.active())

if __name__ == "__main__":unittest.main()
