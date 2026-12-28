"""Focused regressions for the observed stop and missed single-goal observation."""
import math
import time
import unittest
from types import SimpleNamespace
from sec_slam2d.nav_goal_policy import observation_due, observation_key
from sec_slam2d.nav_runtime import ArrivalCheck
from sec_slam2d.nav_config import parameters, GOAL_YAW_TOLERANCE


class GoalTaskChecks(unittest.TestCase):
    def test_single_observes_by_position_before_heading_and_once(self):
        goal=dict(id='a',name='A',x=1.,y=2.,yaw=0.)
        pose=[1.08,2.,math.pi]
        self.assertFalse(observation_due(None,set(),'r',goal,pose))
        self.assertTrue(observation_due({'enabled':True},set(),'r',goal,pose))
        seen={observation_key('r',goal)}
        self.assertFalse(observation_due({'enabled':True},seen,'r',goal,pose))
        self.assertTrue(observation_due({'enabled':True},seen,'next-run',goal,pose))
        self.assertFalse(observation_due({'enabled':True},set(),'r',goal,[1.6,2.,0.]))

    def test_patrol_lap_keys_and_disabled_navigation(self):
        goal=dict(id='a',x=0.,y=0.)
        patrol=SimpleNamespace(lap=1,index=0)
        seen={observation_key('r',goal,patrol)}
        self.assertFalse(observation_due({'enabled':True},seen,'r',goal,[0,0,2],patrol))
        patrol.lap=2
        self.assertTrue(observation_due({'enabled':True},seen,'r',goal,[0,0,2],patrol))

    def test_logged_11_degree_stopped_pose_passes_but_rebound_does_not(self):
        for degrees,passed in [(11.4132,True),(15.2,False)]:
            wall=time.time();goal=dict(id='a',name='A',x=0.,y=0.,yaw=0.)
            local=dict(map_pose=[.078,0,math.radians(degrees)],pose=[0,0,0],source_stamp=1,wall_time=wall)
            check=ArrivalCheck(goal,local,True);body=dict(wall_time=wall,sport=dict(velocity=[0,0,0],yaw_speed=0))
            outcome=None
            for step in range(1,8):
                local.update(source_stamp=step+1,wall_time=wall+.01*step)
                outcome=check.update(local,body,now=check.started+.7*step)
                if outcome:break
            self.assertEqual(outcome['arrived'],passed)

    def test_native_controller_contract(self):
        config=parameters()['controller_server']['ros__parameters']
        self.assertTrue(config['goal_checker']['stateful'])
        self.assertEqual(GOAL_YAW_TOLERANCE,math.radians(5))
        follow=config['FollowPath']
        self.assertIn('RotateToGoal',follow['critics'])
        self.assertIn('ObstacleFootprint',follow['critics'])
        self.assertEqual(follow['acc_lim_theta'],.8)


if __name__=='__main__':unittest.main()
