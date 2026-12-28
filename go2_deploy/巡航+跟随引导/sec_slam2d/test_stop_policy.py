"""Regression cases for reducing duplicate SEC stop gates; no ROS or motion."""
import copy
import unittest
from .localization_guard import tracking_status, LocalizationPause
from .nav_progress import EndpointReview
from .test_scene_tracking import sample


class StopPolicyTests(unittest.TestCase):
    def test_statistics_are_diagnostics_in_all_tracking_stages(self):
        value=sample(10.)
        value['localization'].update(std_xy_m=3.,std_yaw_deg=60.)
        value['localization']['particles'].update(fraction=.1,count=10)
        for recovering in (False,True):
            status=tracking_status(value,recovering)
            self.assertTrue(status['ready'])
            self.assertFalse(status['uncertainty_diagnostic']['enforced'])

    def test_invalid_pose_and_missing_data_still_reject(self):
        for kind in ('fresh','initialized','sensor','pose'):
            value=sample(10.)
            if kind in ('fresh','initialized'):value['localization'][kind]=False
            elif kind=='sensor':value['resume']['alignment']['sensor_ready']=False
            else:value['map_pose'][0]=float('nan')
            self.assertFalse(tracking_status(value)['ready'])

    def test_tracking_geometry_is_diagnostic_but_startup_acceptance_is_unchanged(self):
        v=sample(10.,good=False)
        self.assertFalse(v['resume']['alignment']['ready'])
        for recovering in (False,True):
            self.assertTrue(tracking_status(v,recovering)['ready'])

    def test_recovery_still_requires_unique_stable_observations(self):
        p=LocalizationPause(timeout=None)
        self.assertTrue(p.update('uncertain',10.,0.)['holding'])
        for now in (1.,2.,3.):self.assertFalse(p.update(None,11.,now)['recovered'])
        self.assertFalse(p.update(None,12.,3.5)['recovered'])
        self.assertTrue(p.update(None,13.,4.)['recovered'])

    def test_near_goal_does_not_create_automatic_pause_or_timeout(self):
        review=EndpointReview();goal=dict(x=0.,y=0.)
        for x in (.6,.49,.35,.29,0.):
            for now in (0.,1.,10.):
                out=review.update(dict(map_pose=[x,0.,0.]),{},goal,now)
                self.assertFalse(out['holding']);self.assertFalse(out.get('timed_out'))
                self.assertFalse(out.get('completed'));self.assertFalse(out.get('arrived'))
        review.reset();self.assertFalse(review.enabled)

    def test_legacy_pre_goal_review_is_available_only_by_explicit_opt_in(self):
        review=EndpointReview(enabled=True)
        local=dict(map_pose=[.4,0.,0.],localization=dict(pose_stamp=10.))
        self.assertTrue(review.update(local,{},dict(x=0.,y=0.),0.)['started'])
