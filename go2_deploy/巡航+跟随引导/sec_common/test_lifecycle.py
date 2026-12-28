"""Worker ownership checks; no SSH or ROS work is started."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from sec_common.lifecycle import WorkerGroup
from sec_console.robot import Robot
from sec_console.storage import Store

class LifecycleTests(unittest.TestCase):
    def test_idempotent_start_close_and_no_restart(self):
        stop=threading.Event(); entered=threading.Event(); calls=[]
        def worker():
            calls.append(1);entered.set();stop.wait(2)
        group=WorkerGroup(stop, [('test-worker',worker)])
        group.start();group.start();self.assertTrue(entered.wait(1))
        self.assertEqual(group.close(1), ());self.assertEqual(group.close(1), ())
        self.assertEqual(calls,[1])
        with self.assertRaises(RuntimeError):group.start()

    def test_pending_worker_reported_and_close_from_worker_does_not_join_itself(self):
        stop=threading.Event();release=threading.Event();entered=threading.Event()
        def blocked():entered.set();release.wait(2)
        group=WorkerGroup(stop,[('blocked',blocked)])
        group.start();self.assertTrue(entered.wait(1))
        try:self.assertEqual(group.close(0),('blocked',))
        finally:release.set();self.assertEqual(group.close(1),())
        ready=threading.Event();result=[];second=WorkerGroup(threading.Event(), [])
        def close_self():result.append(second.close());ready.set()
        second.workers=(('self-close',close_self),)
        second.start();self.assertTrue(ready.wait(1));self.assertEqual(second.close(1),())

    def test_robot_construction_can_be_passive_and_start_is_once(self):
        with tempfile.TemporaryDirectory() as d, patch('threading.Thread.start') as start:
            config=dict(robot=dict(ssh_host='test@invalid',remote_root='/home/unitree/nav_thesis_sec/slam2d_ws'))
            robot=Robot(config, Store(Path(d)/'data'), Path(d), autostart=False)
            start.assert_not_called()
            robot.start_workers();robot.start_workers()
            self.assertEqual(start.call_count,5)  # mapping, clock, telemetry, two lease workers
            # Threads were mocked rather than launched, so signal only.
            robot.shutdown.set()

if __name__=='__main__':unittest.main()
