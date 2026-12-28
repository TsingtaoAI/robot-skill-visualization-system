"""Regression tests for single-owner navigation decisions; no robot I/O."""
import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from .localization_guard import tracking_status, refinement_status
from .nav_progress import MotionProgress
from .nav_recovery import ControllerRecovery
from .test_scene_tracking import sample
from . import mission_transitions as transitions

class NavigationOwnershipTests(unittest.TestCase):
    def test_refinement_stays_conservative_without_blocking_patrol(self):
        value=sample();value['localization']['particles']['fraction']=.4
        self.assertTrue(tracking_status(value)['ready'])
        self.assertFalse(refinement_status(value)['ready'])

    def test_native_progress_owner_does_not_disable_obstacle_replan(self):
        monitor=MotionProgress();goal=dict(x=4.,y=0.,yaw=0.)
        for now in (0.,1.,3.1,16.,61.):
            result=monitor.update([0.,0.,0.],[0.,0.,0.],goal,[[0,0],[4,0]],False,now,
                                  blocked=True,grid_stamp=100.+now)
            self.assertIsNone(result)
        self.assertTrue(monitor.status['obstacle_replan'])
        self.assertFalse(monitor.status['enforced'])

    def test_recovery_budget_resets_only_after_real_progress(self):
        recovery=ControllerRecovery(lambda:None,lambda p:p,lambda p:None)
        recovery.attempts=3;recovery.spent=15.;recovery.stage='resumed'
        recovery.note_progress(0.)
        self.assertEqual(recovery.attempts,3)
        recovery.note_progress(.081)
        self.assertEqual(recovery.attempts,0)
        self.assertEqual(recovery.spent,0.)
        recovery.active=True;recovery.attempts=3;recovery.stage='resumed'
        recovery.note_progress(1.)
        self.assertEqual(recovery.attempts,3)

    def test_native_success_continues_task_without_secondary_goal_check(self):
        # Logged final map error .59 m: stateful Nav2 success is not overturned.
        for patrol,inspection,expected in ((None,None,'stop'),(True,None,'next'),(None,True,'observe')):
            mission=SimpleNamespace(plan={'goal':dict(id='a',name='A',x=0.,y=0.,yaw=0.)},
                local={'map_pose':[.59,0.,0.]},run_id='r',patrol=patrol,
                inspection_config=inspection,observed_goals=set(),event=lambda *a,**k:None)
            with patch.object(transitions,'stop') as stop,patch.object(transitions,'next_patrol_leg') as nxt,patch.object(transitions,'start_observation') as obs:
                transitions.native_goal_reached(mission)
                self.assertEqual([stop.called,nxt.called,obs.called],
                                 [expected=='stop',expected=='next',expected=='observe'])

    def test_runtime_has_no_soft_correction_cancel_or_second_followpath_check(self):
        source=Path(__file__).with_name('nav_runtime.py').read_text()
        tree=ast.parse(source)
        self.assertNotIn('correction_recovery_started',source)
        self.assertNotIn('begin_arrival("controller_succeeded")',source)
        self.assertNotIn('not quality(), last_pose',source)
        self.assertIn('mission_transitions.native_goal_reached(mission)',source)
        self.assertIn('not quality(tracking=True), last_pose',source)

if __name__=='__main__':unittest.main()
