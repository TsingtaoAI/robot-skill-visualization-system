"""Regressions for final-angle rebound and cancelled action handoff. No robot I/O."""
import math
import time
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
import numpy as np
from sec_slam2d.nav_heading import TerminalSpin, relative_target
from sec_slam2d.nav_config import parameters

def well_constrained_alignment():
    return dict(score_fresh=True,sensor_ready=True,translation_constraint=dict(valid=True,
        directions=[dict(axis=[math.cos(i*math.pi/8),math.sin(i*math.pi/8)],fit_loss=.2) for i in range(8)]))

class Handle:
    accepted=True
    def __init__(self):self.result=Future();self.cancelled=False
    def cancel_goal_async(self):self.cancelled=True
    def get_result_async(self):return self.result

class TerminalHeadingChecks(unittest.TestCase):
    def setup_task(self, controller=None):
        self.ack=Future();self.sent=[];self.handle=Handle()
        def send(angle):self.sent.append(angle);return self.ack
        self.local=dict(pose=[0.,0.,0.],map_pose=[0.,0.,math.radians(-10)],source_stamp=0)
        self.local['resume']=dict(alignment=well_constrained_alignment())
        self.body=dict(sport=dict(velocity=[0,0,0],yaw_speed=0))
        self.grid=dict(frame='sec_live_odom',wall_time=time.time(),origin=[-2,-2],origin_yaw=0.,resolution=.05,w=80,h=80,values=np.zeros((80,80),dtype=int))
        return TerminalSpin(dict(x=0.,y=0.,yaw=math.radians(-36)),self.local,send,controller,0,.5)
    def step(self, task, now):
        self.local['source_stamp']+=1
        return task.step(self.local,self.body,self.grid,now,True)
    def launch(self,task):
        for t in (0.,.4,.8):self.step(task,t)
        self.ack.set_result(self.handle)
        return self.step(task,.9)
    def test_shortest_direction_both_sides_of_wrap(self):
        for goal,current,expected in [(-170,170,15),(170,-170,-15),(-36,-36.9,0)]:
            self.assertAlmostEqual(math.degrees(relative_target(math.radians(goal),math.radians(current))),expected)
    def test_waits_for_old_controller_cancellation_and_still_body(self):
        previous=Future();task=self.setup_task(previous)
        for t in (0,.4,.8):self.step(task,t)
        self.assertEqual(self.sent,[])
        previous.set_result(None);self.body['sport']['yaw_speed']=.2
        self.step(task,1.2);self.assertEqual(self.sent,[])
        self.body['sport']['yaw_speed']=0
        for t in (1.4,1.8,2.2):self.step(task,t)
        self.assertEqual(len(self.sent),1)
    def test_arrived_then_map_yaw_rebound_does_not_issue_reverse(self):
        task=self.setup_task();self.launch(task)
        task.receive_velocity([0.,0.,-.4],1.)
        self.local.update(map_pose=[0.,0.,math.radians(-36.9)],pose=[0.,0.,math.radians(-21)])
        self.assertEqual(self.step(task,1.)['velocity'][2],-.4)
        self.handle.result.set_result(SimpleNamespace(status=4))
        self.assertTrue(self.step(task,1.1)['done'])
        self.local['map_pose'][2]=math.radians(-34)
        outcome=self.step(task,1.2)
        self.assertTrue(outcome['done']);self.assertEqual(outcome['velocity'],[0,0,0])
        self.assertEqual(len(self.sent),1)  # only stopped verification may request a retry
    def test_cancel_catches_late_action_acceptance(self):
        task=self.setup_task()
        for t in (0,.4,.8):self.step(task,t)
        task.cancel();self.ack.set_result(self.handle)
        self.assertTrue(self.handle.cancelled)
    def test_reverse_or_obstacle_never_forwarded(self):
        task=self.setup_task();self.launch(task)
        task.receive_velocity([0,0,.4],1.)
        self.assertIn('error',self.step(task,1.))
        task.receive_velocity([0,0,-.4],1.1);self.grid['values'][40,44]=100
        self.assertIn('error',self.step(task,1.1))
    def test_native_server_uses_odom_and_operator_cap(self):
        cfg=parameters(dict(linear_mps=.5,angular_rps=.4))['sec_heading_server']['ros__parameters']
        self.assertEqual(cfg['global_frame'],'sec_live_odom')
        self.assertEqual(cfg['spin']['plugin'],'nav2_recoveries/Spin')
        self.assertEqual(cfg['max_rotational_vel'],.4)

    def fresh_review_step(self, task, now):
        self.local['localization']=dict(pose_stamp=now)
        self.body['wall_time']=time.time()
        return self.step(task,now)

    def test_ordinary_map_correction_does_not_cancel_or_reseed_spin(self):
        for offset in (.269,.45,.61):
            task=self.setup_task();self.launch(task)
            self.local['map_pose'][0]=offset
            task.receive_velocity([0.,0.,-.4],1.)
            outcome=self.fresh_review_step(task,1.)
            self.assertNotIn('error',outcome)
            self.assertEqual(outcome['velocity'],[0.,0.,-.4])
            self.assertFalse(self.handle.cancelled)
            self.assertEqual(task.review_count,0)
            self.assertEqual(len(self.sent),1)

    def test_catastrophic_jump_and_original_task_deadline_remain(self):
        task=self.setup_task();self.launch(task);self.local['map_pose'][0]=2.01
        self.assertIn('error',self.fresh_review_step(task,1.))
        task=self.setup_task();self.launch(task)
        self.assertIn('35秒',self.fresh_review_step(task,35.1)['error'])

if __name__=='__main__':unittest.main()
