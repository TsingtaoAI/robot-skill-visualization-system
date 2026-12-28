"""Retained navigation localization hold; deterministic, no ROS or robot."""
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import patch
from .nav_correction import CorrectionReview
from .localization_guard import LocalizationPause
from .nav_recovery import ControllerRecovery
from .test_translation_constraint import scene,local,ORIGIN,BODY
from sec_inspection import test_terminal_heading as fixtures
Handle=fixtures.Handle


def done(v):
    f=Future();f.set_result(v);return f


class RetainedHoldTests(unittest.TestCase):
    @patch('sec_slam2d.nav_correction.ENFORCE_DIRECTIONAL_GATE', True)
    def test_ambiguous_drift_stays_stopped_after_8_and_20_seconds_then_recovers(self):
        weak,strong=scene(),scene(True)
        review=CorrectionReview(timeout=None)
        review.begin(ORIGIN,local(weak,stamp=1),0.,require_translation_constraint=True)
        with patch('time.time',return_value=100.):
            for now in (1.,8.,20.,120.,600.):
                out=review.update(local(weak,stamp=now+2),BODY,now,True,True)
                self.assertTrue(review.active);self.assertNotIn('error',out)
                self.assertFalse(out.get('completed'));self.assertEqual(out['samples'],0)
            for now in (601.,601.6,602.2):
                out=review.update(local(strong,stamp=now+2),BODY,now,True,True)
        self.assertTrue(out['completed']);self.assertFalse(review.active)

    def test_frozen_samples_and_unsettled_action_never_release_long_hold(self):
        strong=scene(True);review=CorrectionReview(timeout=None)
        value=local(strong,stamp=1);review.begin(ORIGIN,value,0.,True)
        with patch('time.time',return_value=100.):
            for now in (8.,20.,120.):
                self.assertFalse(review.update(value,BODY,now,True,True).get('completed'))
            for now in (121.,122.,123.):
                self.assertFalse(review.update(local(strong,stamp=now),BODY,now,True,False).get('completed'))
        self.assertTrue(review.active)

    def test_hard_displacement_still_requires_relocalization(self):
        review=CorrectionReview(timeout=None);review.begin(ORIGIN,local(scene()),0.)
        self.assertIn('error',review.update(local(scene(),(0,.61,0)),BODY,100.,True,True))

    def test_tracking_pause_can_recover_late_but_not_from_duplicate_samples(self):
        pause=LocalizationPause(timeout=None)
        for now in (0.,8.,20.,300.):self.assertFalse(pause.update('uncertain',now,now)['timed_out'])
        for now in (301.,302.,303.):self.assertFalse(pause.update(None,301.,now)['recovered'])
        recovered=[pause.update(None,now,now)['recovered'] for now in (304.,304.6,305.2)]
        self.assertTrue(any(recovered))
        pause.reset();self.assertIsNone(pause.started)

    def test_recovery_wait_does_not_spend_planning_budget_or_accept_old_path(self):
        calls=[]
        plan=NS(accepted=True,cancel_goal_async=lambda:None,get_result_async=lambda:done(NS(status=4,result=NS(path='fresh'))))
        follow=NS(accepted=True,get_result_async=lambda:Future())
        rec=ControllerRecovery(lambda:calls.append('plan') or done(plan),lambda p:dict(path=p),lambda p:calls.append(p) or done(follow))
        rec.begin('correction',0.,1.)
        for now in (.1,8.,20.,600.):
            self.assertTrue(rec.step(now,now+2,allowed=False,localization_hold=True)['localization_wait'])
            self.assertLess(rec.status(now)['elapsed_s'],.2)
        self.assertEqual(calls,[]);self.assertEqual(rec.attempts,1)
        for now in (601.,602.1,602.2,602.3,602.4):out=rec.step(now,now+2)
        self.assertTrue(out['resumed']);self.assertEqual(calls,['plan','fresh'])
        self.assertLess(rec.spent,2.)

    def test_pending_ack_must_cancel_and_end_before_replanning(self):
        ack=Future();calls=[]
        rec=ControllerRecovery(lambda:calls.append('plan') or ack,lambda p:p,lambda p:p)
        rec.begin('blocked',0.,0.);rec.step(1.1,2.)
        rec.step(1.2,3.,localization_hold=True)
        rec.step(100.,101.);self.assertEqual(calls,['plan'])
        handle=Handle();ack.set_result(handle);self.assertTrue(handle.cancelled)
        rec.step(101.,102.);self.assertEqual(calls,['plan'])
        handle.result.set_result(NS(status=5))
        rec.step(102.,103.);rec.cancel()
        self.assertEqual(rec.step(104.,105.),{});self.assertEqual(calls,['plan'])

    def test_actual_planning_time_limit_unchanged(self):
        rec=ControllerRecovery(lambda:None,lambda p:p,lambda p:p)
        rec.begin('obstacle',0.,0.)
        self.assertIn('error',rec.step(20.,0.))

    def test_manual_cancel_during_spin_survives_a_fresh_pose(self):
        f=fixtures.TerminalHeadingChecks(); task=f.setup_task()
        f.launch(task)
        f.local['map_pose'][0]=.269
        f.fresh_review_step(task,1.)
        self.assertFalse(f.handle.cancelled)
        task.cancel()
        self.assertTrue(f.handle.cancelled)
        self.assertIn('error',f.fresh_review_step(task,1.1))
        self.assertEqual(len(f.sent),1)

    def historical_heading_wait_not_charged_as_turning_and_manual_cancel_still_wins(self):
        f=fixtures.TerminalHeadingChecks();task=f.setup_task();task.review.timeout=None
        f.launch(task);f.local['map_pose'][0]=.269
        f.fresh_review_step(task,1.);self.assertTrue(f.handle.cancelled)
        # Old action not finished: even fresh localization at 120 seconds cannot resume.
        out=f.fresh_review_step(task,120.);self.assertNotIn('error',out);self.assertEqual(out['velocity'],[0,0,0])
        self.assertEqual(len(f.sent),1)
        f.handle.result.set_result(NS(status=5))
        for now in (121.,121.6,122.2):out=f.fresh_review_step(task,now)
        self.assertEqual(out['event'],'heading_correction_review_completed')
        self.assertLess(task._active_elapsed(122.2),2.)
        task.cancel();self.assertIn('error',f.fresh_review_step(task,123.))
        self.assertEqual(len(f.sent),1)

    def test_heading_still_bounds_active_motion_work(self):
        f=fixtures.TerminalHeadingChecks();task=f.setup_task();task.review.timeout=None
        f.launch(task);f.local['map_pose'][0]=.269;f.fresh_review_step(task,1.)
        f.handle.result.set_result(NS(status=5))
        for now in (121.,121.6,122.2):f.fresh_review_step(task,now)
        self.assertIn('error',f.fresh_review_step(task,158.))

    def test_corrected_heading_replans_goal_instead_of_reusing_pre_drift_path(self):
        from unittest.mock import Mock
        from .mission_transitions import resume_path_heading
        goal=dict(id='same-goal',x=1.,y=2.,yaw=.5)
        mission=NS(recovery=Mock(),local={'obstacle_scan':{'wall_time':100.}},
                   correction_review=Mock(),state={},plan={'goal':goal})
        mission.recovery.begin.return_value={'waiting':True}
        resume_path_heading(mission,NS(review_count=1,prepared={'path':'stale'}),200.)
        mission.recovery.follow_prepared.assert_not_called()
        mission.recovery.begin.assert_called_once()
        self.assertIs(mission.plan['goal'],goal)
        mission.recovery.reset_mock()
        resume_path_heading(mission,NS(review_count=0,prepared={'path':'valid'}),201.)
        mission.recovery.begin.assert_not_called()
        mission.recovery.follow_prepared.assert_called_once_with({'path':'valid'},201.)
