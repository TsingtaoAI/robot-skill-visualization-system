"""Occupied-path recovery regression; fake actions, no ROS or robot."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np
from .nav_progress import MotionProgress
from .nav_observations import path_blocked
from .nav_recovery import begin_blocked_replan, ControllerRecovery


class BlockedPathTests(unittest.TestCase):
    def tick(self,m,now,odom,blocked,stamp,paused=False):
        m.update(odom,odom,dict(x=3,y=0,yaw=0),[[0,0],[3,0]],False,now,
                 paused=paused,blocked=blocked,grid_stamp=stamp)
        return m.status.get('obstacle_replan',False) if not paused else False

    def grid(self):
        return dict(frame='sec_live_map',wall_time=100.,origin=[0,0],origin_yaw=0.,
                    resolution=.1,w=40,h=40,values=np.zeros((40,40)))

    def test_path_intersection_uses_grid_frame_and_origin_rotation(self):
        grid=self.grid();grid['values'][0,10]=100
        self.assertTrue(path_blocked(grid,[[0,0],[2,0]],[0,0,0],None,100.2))
        grid.update(frame='sec_live_odom',origin=[1,1],origin_yaw=math.pi/2)
        # Map path (10,2)->(8,2) becomes odom (1,1)->(1,3), then grid +x.
        self.assertTrue(path_blocked(grid,[[10,2],[8,2]],[10,2,0],[11,1,math.pi/2],100.2))
        self.assertFalse(path_blocked(grid,[[10,2],[8,2]],[10,2,0],None,100.2))

    def test_stale_unknown_empty_and_off_path_do_not_create_obstacle_evidence(self):
        grid=self.grid();path=[[0,0],[2,0]]
        for value in (-1,0,98):
            grid['values'][0,10]=value
            self.assertFalse(path_blocked(grid,path,[0,0,0],None,100.2))
        grid['values'][0,10]=100
        self.assertFalse(path_blocked(grid,path,[0,0,0],None,102))
        self.assertFalse(path_blocked(grid,[[0,1],[2,1]],[0,1,0],None,100.2))
        self.assertFalse(path_blocked(grid,[],[0,0,0],None,100.2))

    def test_alternating_yaw_cannot_hide_stalled_translation(self):
        m=MotionProgress()
        for i in range(7):
            ready=self.tick(m,i*.5,[0,0,(-1)**i],True,100+i*.5)
            self.assertEqual(ready,i==6)
        self.assertFalse(self.tick(m,3.1,[0,0,0],False,103.1))
        self.assertFalse(self.tick(m,3.2,[0,0,0],True,103.2))

    def test_real_translation_new_goal_frozen_grid_and_other_phases_reset(self):
        for mode in ('moving','new_goal','other_phase','frozen'):
            m=MotionProgress()
            for i in range(12):
                if mode=='new_goal':m.reset()
                ready=self.tick(m,i*.5,
                    [i*.1 if mode=='moving' else 0,0,0],True,
                    100 if mode=='frozen' else 100+i*.5,mode=='other_phase')
                self.assertFalse(ready,mode)

    def test_transition_zeros_before_cancel_and_keeps_cancellation_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive=Path(tmp)/'drive.json';old=object()
            def cancelled():self.assertEqual(json.loads(drive.read_text())['velocity'],[0,0,0])
            mission=SimpleNamespace(drive_path=drive,run_id='run',result=old,
                handle=SimpleNamespace(cancel_goal_async=cancelled),last_cmd=[1,0,0],last_cmd_time=4,
                recovery=SimpleNamespace(begin=Mock(return_value={'waiting':True}),status=lambda t:{}),
                event=Mock(),plan={'goal':{'id':'goal'}},state={},local={'obstacle_scan':{'wall_time':99}})
            begin_blocked_replan(mission,100)
            self.assertIs(mission.arrival_result,old)
            self.assertIsNone(mission.handle);self.assertIsNone(mission.last_cmd)
            self.assertEqual(mission.state['state'],'obstacle_wait')
            self.assertEqual(mission.recovery.begin.call_count,1)

    def test_obstacle_uses_time_budget_without_attempt_cap_and_paused_progress_clears(self):
        recovery=ControllerRecovery(Mock(),Mock(),Mock())
        with tempfile.TemporaryDirectory() as tmp:
            mission=SimpleNamespace(drive_path=Path(tmp)/'drive.json',run_id='run',
                result=None,handle=None,recovery=recovery,event=Mock(),
                plan={'goal':{'id':'goal'}},state={},local={})
            for i in range(6):
                self.assertTrue(begin_blocked_replan(mission,float(i))['waiting'])
            self.assertIn('error',begin_blocked_replan(mission,20.))
            recovery.send_plan.assert_not_called()
        m=MotionProgress()
        for i in range(7):self.tick(m,i*.5,[0,0,0],True,100+i*.5)
        self.assertTrue(m.status['obstacle_replan'])
        self.tick(m,3.1,[0,0,0],True,103.1,paused=True)
        self.assertFalse(m.status['obstacle_replan'])
