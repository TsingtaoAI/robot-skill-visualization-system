"""Regression cases for stateful terminal XY, without ROS or motor writes."""
import math
import time
import unittest
from sec_slam2d.nav_goal_position import GoalPositionLatch
from sec_slam2d.nav_arrival import ArrivalCheck


class StatefulPositionTests(unittest.TestCase):
    def setUp(self):
        self.goal = dict(id='final', name='返回起点', x=0., y=0., yaw=0.)
        self.local = dict(map_pose=[.18,0.,1.], pose=[0.,0.,1.], source_stamp=1, wall_time=time.time())
        self.gate = GoalPositionLatch(self.goal,self.local)

    def test_small_map_shift_does_not_reopen_xy_check(self):
        self.local.update(map_pose=[.409,0.,0.],pose=[.065,0.,0.])
        self.assertIsNone(self.gate.error(self.goal,self.local))

    def test_translation_and_localization_jump_are_separate(self):
        # Odometry motion and a change in the map transform use distinct limits.
        for x,mx,stop in [(.26,.44,True),(0.,.81,False),(0.,2.19,True)]:
            self.local.update(pose=[x,0.,1.],map_pose=[mx,0.,1.])
            self.assertEqual(self.gate.error(self.goal,self.local) is not None,stop)

    def historical_actual_translation_and_large_correction_still_stop(self):
        for pose,map_pose in [([.26,0,0],[.44,0,0]),([0,0,0],[.81,0,0])]:
            self.local.update(pose=pose,map_pose=map_pose)
            self.assertIsNotNone(self.gate.error(self.goal,self.local))

    def test_new_goal_and_outside_entry_cannot_inherit_acceptance(self):
        self.assertIsNotNone(self.gate.error(dict(self.goal,id='another'),self.local))
        outside=dict(self.local,map_pose=[.41,0,1.])
        gate=GoalPositionLatch(self.goal,outside)
        self.assertIsNotNone(gate.error(self.goal,outside))

    def arrival(self, yaw, with_gate=True, tracking_error=None):
        self.local.update(map_pose=[.409,0.,yaw],pose=[.065,0.,yaw])
        check=ArrivalCheck(self.goal,self.local,True,position_gate=self.gate if with_gate else None)
        body=dict(wall_time=time.time(),sport=dict(velocity=[0,0,0],yaw_speed=0))
        result=None
        for i in range(1,8):
            self.local.update(source_stamp=i+2,wall_time=check.wall+.01*i)
            result=check.update(self.local,body,error=tracking_error,now=check.started+.7*i)
            if result:break
        return result

    def test_final_confirmation_retains_xy_but_requires_yaw(self):
        self.assertTrue(self.arrival(math.radians(6))['arrived'])
        self.setUp()
        self.assertFalse(self.arrival(math.radians(56))['arrived'])

    def test_no_latch_or_bad_tracking_cannot_accept(self):
        self.assertFalse(self.arrival(0,with_gate=False)['arrived'])
        self.setUp()
        self.assertFalse(self.arrival(0,tracking_error='数据中断')['arrived'])

if __name__=='__main__':unittest.main()
