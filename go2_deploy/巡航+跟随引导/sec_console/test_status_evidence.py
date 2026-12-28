"""Offline state integrity regressions: all network and motion calls mocked."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sec_common.telemetry import navigation_is_fresh
from sec_console.robot import Robot, BOOT_PROBE
from sec_console.storage import Store
from sec_console.status_evidence import session_matches

REMOTE = "/home/unitree/nav_thesis_sec/slam2d_ws"


class StatusEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = Store(self.root / "data")
        self.cur = dict(id="nav_test", session=REMOTE + "/live_sessions/nav_test",
                        map_id="map", active=True, robot_boot_id="boot-a")
        self.snap = dict(session_id="nav_test", map_id="map", state="moving",
                         motion_enabled=True, message="正在前往测试点", wall_time=123,
                         run_id="run-a", localization=dict(ready=True))
        self.config = dict(robot=dict(ssh_host="unused", remote_root=REMOTE), clock_sync=dict(enabled=False))

    def robot(self, cache=True):
        if cache:
            (self.store.root / "navigation_current.json").write_text(json.dumps(self.cur))
            (self.store.root / "navigation_last_snapshot.json").write_text(json.dumps(self.snap))
        return Robot(self.config, self.store, self.root, autostart=False)

    def accept(self, nav, *, age=.1, boot="boot-a"):
        nav.snapshot = dict(self.snap)
        nav.snapshot_received = 100
        nav.snapshot_age = age
        nav.snapshot_boot_id = boot
        with patch("time.monotonic", return_value=100):
            return nav.status()

    def test_disk_cache_cannot_look_live_or_renew_motion(self):
        nav = self.robot().navigation
        value = nav.status()
        self.assertEqual(value["state"], "unknown")
        self.assertIsNone(value["motion_enabled"])
        self.assertEqual(value["last_known"]["state"], "moving")
        self.assertEqual(value["status_evidence"]["source"], "cache")
        self.assertFalse(navigation_is_fresh(value))
        self.assertIsNone(nav.heartbeat_source())

    def test_same_boot_fresh_snapshot_can_confirm_existing_task_without_starting_it(self):
        robot = self.robot()
        robot.python = Mock(side_effect=AssertionError("no command expected"))
        value = self.accept(robot.navigation)
        self.assertEqual(value["state"], "moving")
        self.assertTrue(navigation_is_fresh(value))
        self.assertIsNone(robot.navigation.heartbeat_source())
        robot.python.assert_not_called()

    def test_old_unknown_future_and_mismatched_data_are_not_live(self):
        nav = self.robot().navigation
        for age in (5.01, None, float("nan"), float("inf"), -1):
            value = self.accept(nav, age=age)
            self.assertEqual(value["state"], "unknown")
            self.assertIsNone(value["motion_enabled"])
            self.assertFalse(navigation_is_fresh(value))
        for boot in (None, "boot-b"):
            self.assertFalse(navigation_is_fresh(self.accept(nav, boot=boot)))
        self.snap["session_id"] = "other"
        self.assertFalse(navigation_is_fresh(self.accept(nav)))

    def test_source_mismatch_quarantines_cached_session(self):
        self.cur["session"] = "/home/unitree/nav_thesis_sec/other/live_sessions/nav_test"
        nav = self.robot().navigation
        self.assertFalse(nav.active())
        self.assertEqual(nav.status()["status_evidence"]["freshness"], "invalidated")
        for sid in ("", ".", "..", "../other", "a/b"):
            self.assertFalse(session_matches(dict(id=sid, session=REMOTE + "/live_sessions/" + sid), REMOTE))

    def test_reboot_check_does_not_depend_on_clock_sync(self):
        robot = self.robot()
        self.assertFalse(robot.clock_sync.enabled)
        nav = robot.navigation
        nav.browser_run = "run-a"
        robot.python = Mock(return_value=json.dumps(dict(boot_id="boot-b")))
        stop = threading.Event()
        robot.shutdown = Mock(is_set=stop.is_set, wait=lambda _: stop.set())
        robot.poll()
        robot.python.assert_called_once_with(BOOT_PROBE)
        self.assertFalse(nav.active())
        self.assertIsNone(nav.heartbeat_source())
        self.assertEqual(nav.current["ended_reason"], "robot_rebooted")
        self.assertIsNone(nav.status()["motion_enabled"])
        self.assertEqual(nav.status()["last_known"]["message"], self.snap["message"])
        # Re-reading the persisted old task cannot make it active again.
        again = self.robot(cache=False).navigation
        self.assertFalse(again.active())
        self.assertEqual(again.status()["status_evidence"]["freshness"], "invalidated")

    def test_late_probe_cannot_undo_newer_boot_evidence(self):
        robot = self.robot()
        robot.observe_boot("boot-a", observed_since=20)
        robot.observe_boot("obsolete", observed_since=10)
        self.assertEqual(robot.robot_boot_id, "boot-a")
        self.assertTrue(robot.navigation.active())

    def test_closed_local_session_still_invalidates_old_boot_cache(self):
        self.cur["active"] = False
        robot = self.robot()
        robot.observe_boot("boot-b")
        self.assertEqual(robot.navigation.current["ended_reason"], "robot_rebooted")
        self.assertEqual(robot.navigation.status()["status_evidence"]["freshness"], "invalidated")

    def test_connection_probe_expires_independently_of_navigation(self):
        robot = self.robot()
        robot.connected = True
        robot.connection_received = 100
        with patch("time.monotonic", return_value=101):
            value = robot.status()
            self.assertTrue(value["connected"])
            self.assertEqual(value["navigation"]["state"], "unknown")
        with patch("time.monotonic", return_value=121):
            self.assertIsNone(robot.status()["connected"])

    def test_close_request_is_not_confirmed_physical_stop(self):
        robot = self.robot()
        robot.python = Mock(return_value=b"")
        self.accept(robot.navigation)
        robot.navigation.stop(close=True)
        value = robot.navigation.status()
        self.assertFalse(value["current"]["active"])
        self.assertIsNone(value["motion_enabled"])
        self.assertEqual(value["current"]["ended_reason"], "close_requested")

    def test_unknown_status_cannot_finalize_an_existing_photo_task(self):
        from sec_inspection.photo_store import reconcile_interrupted
        identifier = "obs_" + "a" * 20
        folder = self.root / "photos" / identifier
        folder.mkdir(parents=True)
        path = folder / "manifest.json"
        original = dict(id=identifier, status="capturing", session_id="nav_test")
        path.write_text(json.dumps(original))
        # A robot clock ahead of the workstation must not make cached motion=False
        # or unknown motion look like a confirmed end to legacy media readers.
        self.snap.update(wall_time=4102444800, inspection=dict(id=identifier, phase="capture"))
        nav = self.robot().navigation
        value = nav.status()
        self.assertNotIn("wall_time", value)
        self.assertEqual(reconcile_interrupted(folder.parent, value), [])
        self.assertEqual(json.loads(path.read_text()), original)
        stale = self.accept(nav, age=6)
        self.assertEqual(reconcile_interrupted(folder.parent, stale), [])
        self.assertEqual(json.loads(path.read_text()), original)

    def test_mapping_cache_and_wrong_directory_are_unverified(self):
        robot = self.robot(cache=False)
        robot.current = dict(self.cur, phase="mapping")
        robot.snapshot = dict(session=self.cur["session"], state="running")
        self.assertEqual(robot.status()["mapping_status_evidence"]["freshness"], "unverified")
        robot.last_snapshot = 100
        robot.backend_age = .1
        robot.mapping_boot_id = "boot-a"
        with patch("time.monotonic", return_value=101):
            self.assertEqual(robot.status()["mapping_status_evidence"]["freshness"], "fresh")
        robot.snapshot["session"] = "other-session"
        with patch("time.monotonic", return_value=101):
            self.assertEqual(robot.status()["mapping_status_evidence"]["freshness"], "unverified")
        bad = dict(self.cur, phase="mapping", session="/other-project/live_sessions/nav_test")
        (self.store.root / "current_scan.json").write_text(json.dumps(bad))
        again = self.robot(cache=False)
        self.assertEqual(again.current["ended_reason"], "source_mismatch")
        self.assertNotEqual(again.current["phase"], "mapping")

    def test_display_cache_cannot_refresh_control_or_survive_identity_change(self):
        nav=self.robot().navigation
        packet=dict(session_id='nav_test',map_id='map',boot_id='boot-a',pose=[10,20,0])
        nav.display_frame=dict(packet=packet,age_s=.1)
        nav.display_received=100
        with patch('time.monotonic',return_value=100):
            self.assertFalse(nav.display_status()['available'])
            self.accept(nav)
            self.assertTrue(nav.display_status()['available'])
            self.assertNotEqual(nav.status().get('pose'),packet['pose'])
            self.assertIsNone(nav.heartbeat_source())
            for key,value in [('boot_id','old'),('session_id','old'),('map_id','old')]:
                saved=packet[key];packet[key]=value
                self.assertFalse(nav.display_status()['available'])
                packet[key]=saved
            nav.current['active']=False
            self.assertFalse(nav.display_status()['available'])
            nav.current['active']=True
        with patch('time.monotonic',return_value=102):
            self.assertFalse(nav.display_status()['available'])

    def test_multiplex_keeps_full_status_cadence_and_light_reads_cannot_renew_it(self):
        robot=self.robot();nav=robot.navigation
        clock=[100.];calls=[];full_receipts=[]
        def read(session,*,display_only=False):
            calls.append((clock[0],display_only))
            result=dict(boot_id='boot-a',display=dict(age_s=.1,packet=dict(
                session_id='nav_test',map_id='map',boot_id='boot-a')))
            if not display_only:result.update(snapshot=dict(self.snap),age_s=.1)
            return result
        def wait(delay):
            full_receipts.append(nav.snapshot_received)
            clock[0]+=delay+.000001
        robot.shutdown=Mock(is_set=lambda:len(calls)>=10,wait=wait)
        nav.telemetry=Mock(host=robot.host,read=read)
        nav.audit=Mock()
        with patch('time.monotonic',side_effect=lambda:clock[0]):nav.poll()
        self.assertEqual([light for _,light in calls],[False,True]*5)
        for i in range(0,10,2):self.assertEqual(full_receipts[i],full_receipts[i+1])
        self.assertEqual(nav.browser_sequence,0)
        self.assertIsNone(nav.heartbeat_source())


if __name__ == "__main__":
    unittest.main()
