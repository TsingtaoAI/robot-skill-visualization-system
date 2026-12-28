"""Path-start Spin and cumulative localization regressions; no robot or ROS."""
import ast
import copy
import math
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .nav_correction import CorrectionReview, correction_level
from .nav_heading import TerminalSpin, path_heading
from .nav_recovery import ControllerRecovery
from .mission_transitions import start_path_heading
from .test_translation_constraint import local, scene, ORIGIN, BODY
from sec_inspection import test_terminal_heading as fixtures
Handle=fixtures.Handle


def ready(value):
    f=Future();f.set_result(value);return f


class DriftTests(unittest.TestCase):
    def test_small_steps_accumulate_during_alternating_turns(self):
        review=CorrectionReview()
        for i in range(15):
            yaw=.3*math.sin(i)
            value=dict(map_pose=[.02*i,0.,yaw],pose=[0.,0.,yaw],source_stamp=i)
            origin,delta=review.observe(value)
            if i<=12:self.assertEqual(correction_level(delta),'normal')
        self.assertEqual(correction_level(delta),'review')
        self.assertTrue(delta['cumulative']);self.assertEqual(origin['map_pose'][0],0.)

    def test_true_translation_and_rotation_do_not_count_as_drift(self):
        review=CorrectionReview()
        for i in range(100):
            yaw=.2*i;odom=[.1*i,.2*math.sin(i),yaw]
            # Nonzero map/odom yaw and origin: subtraction alone would be wrong.
            value=dict(pose=odom,map_pose=[3-odom[1],4+odom[0],yaw+math.pi/2])
            _,delta=review.observe(value)
            self.assertEqual(correction_level(delta),'normal')

    def test_reset_prevents_previous_run_evidence_leaking(self):
        review=CorrectionReview();review.observe(ORIGIN)
        review.reset()
        _,delta=review.observe(dict(pose=[0,0,0],map_pose=[10,0,0]))
        self.assertEqual(correction_level(delta),'normal')

    def test_hard_single_jump_cannot_be_hidden_by_cumulative_choice(self):
        review=CorrectionReview();review.observe(ORIGIN)
        review.observe(dict(pose=[0,0,0],map_pose=[.2,0,0]))
        _,delta=review.observe(dict(pose=[0,0,0],map_pose=[-.5,0,0]))
        self.assertEqual(correction_level(delta),'hard')

    def check_review(self,alignment,require=True):
        value=local(alignment)
        review=CorrectionReview();review.begin(ORIGIN,value,0.,require_translation_constraint=require)
        with patch('time.time',return_value=100.):
            for t in (2.,4.,6.):
                out=review.update(local(alignment,stamp=t+1),BODY,t,True,True)
        return review,out

    @patch('sec_slam2d.nav_correction.ENFORCE_DIRECTIONAL_GATE', True)
    def test_weak_direction_cannot_resume_despite_stable_confident_pose(self):
        review,out=self.check_review(scene())
        self.assertTrue(out['active']);self.assertEqual(out['samples'],0)
        self.assertTrue(out['translation_constraint']['enforced'])
        self.assertIn('约束不足',out['reason'])
        self.assertIn('error',review.update(local(scene()),BODY,8.,True,True))

    @patch('sec_slam2d.nav_correction.ENFORCE_DIRECTIONAL_GATE', True)
    def test_stale_missing_and_invalid_evidence_cannot_resume(self):
        for a in ({},dict(score_fresh=False),dict(score_fresh=True,sensor_ready=True,
                                                      translation_constraint={'valid':False})):
            review,out=self.check_review(a)
            self.assertTrue(review.active);self.assertFalse(out.get('completed'))

    def test_good_direction_can_resume_and_rebases_only_after_review(self):
        review,out=self.check_review(scene(True))
        self.assertTrue(out['completed'])
        _,delta=review.observe(local(scene(True)))
        self.assertEqual(correction_level(delta),'normal')

    def test_duplicate_localization_stamps_do_not_complete_review(self):
        a=scene(True);review=CorrectionReview();value=local(a)
        review.begin(ORIGIN,value,0.,require_translation_constraint=True)
        with patch('time.time',return_value=100.):
            for t in (2.,4.,6.):out=review.update(value,BODY,t,True,True)
        self.assertFalse(out.get('completed'));self.assertEqual(out['samples'],0)

    def test_yaw_only_review_does_not_demand_translation_features(self):
        review=CorrectionReview();value=local({},(0,0,.2))
        review.begin(ORIGIN,value,0.,require_translation_constraint=True)
        with patch('time.time',return_value=100.):
            for t in (2.,4.,6.):
                value['localization']['pose_stamp']=t+1
                out=review.update(value,BODY,t,True,True)
        self.assertTrue(out['completed'])


class PathPolicyTests(unittest.TestCase):
    def test_behind_path_ignores_waypoint_final_heading(self):
        for yaw in (0.,1.,-2.):
            self.assertAlmostEqual(abs(path_heading(dict(xy=[[0,0],[-2,0]]),
                ORIGIN,dict(x=-2,y=0,yaw=yaw))),math.pi)

    def test_forward_small_angle_and_near_goal_keep_original_controller(self):
        for points,goal in [([[0,0],[2,0]],dict(x=2,y=0)),
                            ([[0,0],[2,1]],dict(x=2,y=1)),
                            ([[0,0],[-.3,0]],dict(x=-.3,y=0))]:
            self.assertIsNone(path_heading(dict(xy=points),ORIGIN,goal))

    def test_invalid_geometry_rejected(self):
        with self.assertRaises(ValueError):
            path_heading(dict(xy=[[float('nan'),0]]),ORIGIN,dict(x=2,y=0))

    def test_turn_is_for_initial_path_direction_not_goal_bearing(self):
        # Detour starts behind even though goal is in front.
        self.assertAlmostEqual(abs(path_heading(dict(xy=[[0,0],[-.6,0],[-.6,1],[2,1]]),
                                               ORIGIN,dict(x=2,y=1))),math.pi)

    def test_transition_zeros_and_waits_for_previous_action_without_latching_goal(self):
        previous=Future();writes=[]
        mission=SimpleNamespace(local=copy.deepcopy(ORIGIN),plan={'goal':dict(x=-2,y=0,yaw=0)},
            result=None,arrival_result=previous,handle=None,drive_path='fake',run_id='run',
            send_spin=Mock(),speeds={'angular_rps':.5},motion_progress=Mock(),event=Mock(),state={},
            position_latched=False,observed_goals=set(),correction_review=CorrectionReview(timeout=None))
        prepared=dict(path='path',xy=[[0,0],[-2,0]])
        with patch('sec_slam2d.mission_transitions.atomic',side_effect=lambda p,v:writes.append(v)):
            self.assertTrue(start_path_heading(mission,prepared,0.))
        self.assertEqual(writes[0]['velocity'],[0,0,0])
        self.assertIs(mission.terminal_spin.controller_result,previous)
        self.assertFalse(mission.position_latched);self.assertEqual(mission.observed_goals,set())
        mission.send_spin.assert_not_called()


class PathSpinTests(unittest.TestCase):
    # Reuse existing terminal test fixtures, without duplicating their tests.
    setup_task=fixtures.TerminalHeadingChecks.setup_task
    step=fixtures.TerminalHeadingChecks.step
    launch=fixtures.TerminalHeadingChecks.launch
    fresh_review_step=fixtures.TerminalHeadingChecks.fresh_review_step

    def task(self):
        task=self.setup_task();task.path_start=True
        return task

    def test_native_success_without_rotation_does_not_start_follow(self):
        task=self.task();self.launch(task)
        self.handle.result.set_result(SimpleNamespace(status=4))
        self.assertFalse(self.step(task,1.).get('done'))
        for t in (1.1,1.5,1.9):out=self.step(task,t)
        self.assertIn('方向仍未对齐',out['error']);self.assertEqual(out['velocity'],[0,0,0])

    def test_heading_requires_fresh_stopped_verification_before_handoff(self):
        task=self.task();self.launch(task)
        self.local.update(map_pose=[0,0,math.radians(-36)],pose=[0,0,math.radians(-26)])
        self.handle.result.set_result(SimpleNamespace(status=4));self.step(task,1.)
        self.body['sport']['yaw_speed']=.2
        for t in (1.1,1.5,1.9):self.assertFalse(self.step(task,t).get('done'))
        self.body['sport']['yaw_speed']=0
        for t in (2.,2.4,2.8):out=self.step(task,t)
        self.assertTrue(out['done']);self.assertEqual(out['velocity'],[0,0,0])

    def test_frozen_scan_cannot_complete_handoff(self):
        task=self.task();self.launch(task)
        self.local.update(map_pose=[0,0,math.radians(-36)],pose=[0,0,math.radians(-26)])
        self.handle.result.set_result(SimpleNamespace(status=4));self.step(task,1.)
        for t in (2.,4.,6.):
            self.assertFalse(task.step(self.local,self.body,self.grid,t,True).get('done'))
        self.assertIn('error',task.step(self.local,self.body,self.grid,9.1,True))

    def test_path_spin_uses_odometry_for_ordinary_corrections(self):
        for axis,offset in [(1,.3),(1,.65),(0,.3)]:
            task=self.task(); self.launch(task)
            self.local['map_pose'][axis]=offset
            out=self.fresh_review_step(task,1.)
            self.assertFalse(self.handle.cancelled)
            self.assertNotIn('error',out)
            self.assertFalse(out.get('done'))
            self.assertEqual(task.phase,'turning')

    def test_tracked_spin_rejects_large_pose_jump(self):
        task=self.task(); self.launch(task)
        self.local['map_pose'][1]=2.1
        out=self.fresh_review_step(task,1.)
        self.assertIn('error',out)
        self.assertEqual(out['velocity'],[0,0,0])

    def test_tracked_spin_holds_without_pose_quality(self):
        task=self.task(); self.launch(task)
        task.receive_velocity([0.,0.,-.2],1.)
        self.assertEqual(task.step(self.local,self.body,self.grid,1.,False)['velocity'],[0,0,0])
        self.assertIn('error',task.step(self.local,self.body,self.grid,9.2,False))

    def historical_path_spin_weak_direction_does_not_block_fresh_stable_review(self):
        task=self.task();self.launch(task)
        self.local['map_pose'][1]=.3;self.local['resume']['alignment']=scene()
        out=self.fresh_review_step(task,1.)
        self.assertEqual(task.phase,'review');self.assertTrue(self.handle.cancelled)
        self.handle.result.set_result(SimpleNamespace(status=5))
        for t in (2.,4.,6.):out=self.fresh_review_step(task,t)
        self.assertFalse(out.get('done'))  # Review completion is not goal arrival.
        self.assertEqual(task.phase,'settling')
        self.assertFalse(task.review.active)
        self.assertEqual(out['event'],'heading_correction_review_completed')

    def historical_production_path_spin_large_drift_holds_then_requests_relocalization(self):
        task=self.task();task.review.timeout=None
        task.review.request_relocalization=Mock(return_value='new-seed')
        self.launch(task);self.local['map_pose'][1]=.65
        out=self.fresh_review_step(task,1.)
        self.assertNotIn('error',out);self.assertEqual(task.phase,'review')
        self.assertEqual(out['velocity'],[0.,0.,0.]);self.assertTrue(self.handle.cancelled)
        self.local['localization']=dict(fresh=True,pose_stamp=5.)
        self.step(task,5.)
        task.review.request_relocalization.assert_not_called()
        self.handle.result.set_result(SimpleNamespace(status=5))
        self.local['localization']=dict(fresh=True,pose_stamp=5.1)
        out=self.step(task,5.1)
        task.review.request_relocalization.assert_called_once()
        self.assertEqual(out['velocity'],[0.,0.,0.]);self.assertFalse(out.get('done'))
        task.cancel()
        self.assertIn('error',self.fresh_review_step(task,5.2))

    def historical_review_rebase_does_not_retrigger_the_same_accepted_correction(self):
        task=self.task();self.launch(task);self.local['map_pose'][0]=.3
        self.fresh_review_step(task,1.);self.handle.result.set_result(SimpleNamespace(status=5))
        for t in (2.,2.5,3.1):out=self.fresh_review_step(task,t)
        self.assertEqual(out['event'],'heading_correction_review_completed')
        self.fresh_review_step(task,3.2)
        self.assertEqual(task.phase,'settling');self.assertEqual(task.review_count,1)

    def test_cancel_late_ack_and_collision_are_shared_with_terminal_mode(self):
        task=self.task()
        for t in (0.,.4,.8):self.step(task,t)
        task.cancel();self.ack.set_result(self.handle);self.assertTrue(self.handle.cancelled)
        task=self.task();self.launch(task);task.receive_velocity([0,0,-.4],1.)
        self.grid['values'][40,44]=100
        self.assertIn('error',self.step(task,1.))


class RecoveryHandoffTests(unittest.TestCase):
    def recovery(self):
        plan=Handle();plan.result.set_result(SimpleNamespace(status=4,result=SimpleNamespace(path='path')))
        pending=Future();calls=[]
        r=ControllerRecovery(lambda:ready(plan),lambda p:dict(path=p,xy=[[0,0],[-2,0]]),
                             lambda p:calls.append(p) or pending,needs_alignment=lambda p:True)
        r.begin('next waypoint',0.,0.)
        for t in (1.,1.1,1.2):out=r.step(t,1.)
        return r,out,pending,calls

    def test_replan_does_not_send_follow_before_alignment(self):
        r,out,pending,calls=self.recovery()
        self.assertTrue(out['aligning']);self.assertFalse(r.active);self.assertEqual(calls,[])
        spent=r.spent;r.follow_prepared(out['prepared'],12.)
        self.assertEqual(calls,[]);self.assertEqual(r.attempts,1);self.assertEqual(r.spent,spent)
        r.step(12.1,2.,allowed=False);self.assertEqual(calls,[])
        r.step(12.2,2.);self.assertEqual(calls,['path'])
        handle=Handle();pending.set_result(handle)
        self.assertTrue(r.step(12.3,2.)['resumed'])

    def test_stop_cancels_late_follow_ack_after_alignment(self):
        r,out,pending,calls=self.recovery();r.follow_prepared(out['prepared'],12.)
        r.step(12.1,2.);r.cancel();handle=Handle();pending.set_result(handle)
        self.assertTrue(handle.cancelled)

    def test_alignment_does_not_reset_recovery_budget(self):
        r,out,pending,calls=self.recovery();r.spent=19.9;r.attempts=3
        r.follow_prepared(out['prepared'],12.)
        self.assertIn('error',r.step(12.2,2.));self.assertEqual(calls,[])

    def test_initial_start_does_not_submit_follow_when_alignment_is_needed(self):
        tree=ast.parse(Path(__file__).with_name('nav_runtime.py').read_text(encoding='utf8'))
        branch=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and
                    ast.unparse(n.test)=='not initial_alignment and (not turn_only)')
        code=compile(ast.fix_missing_locations(ast.Module(body=[branch],type_ignores=[])),'initial_start','exec')
        controller=Mock();handle=Handle();controller.send_goal_async.return_value=handle
        mission=SimpleNamespace(handle=None,result=None,plan=dict(path='path',goal={}))
        scope=dict(initial_alignment=True,turn_only=False,mission=mission,controller=controller,
                   wait=lambda v:v,FollowPath=SimpleNamespace(Goal=SimpleNamespace))
        exec(code,scope);controller.send_goal_async.assert_not_called()
        scope.update(initial_alignment=False,turn_only=True);exec(code,scope)
        controller.send_goal_async.assert_not_called()
        scope['turn_only']=False
        scope['initial_alignment']=False;exec(code,scope)
        controller.send_goal_async.assert_called_once();self.assertIs(mission.handle,handle)

    def test_production_spin_handoff_never_declares_waypoint_arrival(self):
        tree=ast.parse(Path(__file__).with_name('nav_runtime.py').read_text(encoding='utf8'))
        branch=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and
                    isinstance(n.test,ast.Attribute) and ast.unparse(n.test)=='spin.path_start')
        code=compile(ast.fix_missing_locations(ast.Module(body=[branch],type_ignores=[])),'handoff','exec')
        for path_start in (True,False):
            mission=SimpleNamespace(recovery=Mock(),correction_review=Mock(),state={})
            arrival=Mock();prepared={'path':'p'};gate=object()
            from . import mission_transitions
            scope=dict(spin=SimpleNamespace(path_start=path_start,prepared=prepared,review_count=0),mission=mission,
                       mission_transitions=mission_transitions,stop=Mock(),
                       now=3.,begin_arrival=arrival,position_gate=gate)
            exec(code,scope)
            if path_start:
                arrival.assert_not_called();mission.recovery.follow_prepared.assert_called_once_with(prepared,3.)
            else:
                arrival.assert_called_once_with('native_spin_completed',position_gate=gate)
                mission.recovery.follow_prepared.assert_not_called()


if __name__=='__main__':unittest.main()
