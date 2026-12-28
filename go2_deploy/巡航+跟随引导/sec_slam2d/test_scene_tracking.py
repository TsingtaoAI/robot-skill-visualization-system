"""Behavior tests for data/geometry separation and bounded task tracking."""
import copy
import math
import unittest
from .localization_guard import TrackingMonitor, tracking_status, limit_tracking_velocity
from .nav_scene_tracking import sensor_evidence, recovery_standstill
from .nav_checks import startup_alignment_reason


def sample(t=10., x=0., good=True):
    return dict(pose=[x,0.,0.], map_pose=[x,0.,0.], source_stamp=t,
                localization=dict(initialized=True, fresh=True, ready=True,
                    pose_stamp=t, std_xy_m=.1, std_yaw_deg=5.,
                    particles=dict(count=100, fraction=.98, xy90_m=.2, yaw90_deg=8.)),
                resume=dict(alignment=dict(ready=good, scan_ready=good,
                    sensor_ready=True, score_fresh=True, score_scan_stamp=t,
                    geometry_ready=good, model='occlusion_weighted_v2',
                    points=150, eligible_points=150, ratio=.95 if good else .30,
                    median_m=.03 if good else .5, reason=None if good else '结构匹配 30%')))


class SceneTrackingTests(unittest.TestCase):
    def test_data_freshness_is_independent_of_score_for_tracking_only(self):
        for score,points in ((True,150),(False,150),(True,0)):
            check=dict(ready=True,score_fresh=score,points=points)
            result=sensor_evidence(check,True,True)
            self.assertTrue(result['sensor_ready'])
            self.assertEqual(result['scan_ready'],score and points>=60)
            self.assertNotIn('sensor_ready',check)
            self.assertFalse(sensor_evidence(check,False,True)['sensor_ready'])
            self.assertFalse(sensor_evidence(check,True,False)['sensor_ready'])

    def test_low_match_does_not_grant_initial_position_but_does_not_block_tracking(self):
        local=sample(good=False)
        self.assertFalse(local['resume']['alignment']['ready'])
        self.assertEqual(startup_alignment_reason(local),'结构匹配 30%')
        self.assertTrue(tracking_status(local)['ready'])

    def test_wall_score_cannot_start_pause_or_expire_a_travel_budget(self):
        monitor=TrackingMonitor()
        for t in (0.,1.,7.,30.,60.):
            value=sample(10.+t,t*.2,False)
            value['resume']['alignment'].update(score_fresh=False,score_scan_stamp=1.,tracking_structure={'ready':False})
            original=copy.deepcopy(value)
            status=monitor.evaluate(value,t)
            self.assertTrue(status['ready'],status)
            self.assertEqual(status['mode'],'normal')
            self.assertFalse(status['geometry_diagnostic']['enforced'])
            self.assertEqual(value,original)
            self.assertEqual(limit_tracking_velocity([.5,0.,-.3],status),[.5,0.,-.3])
        self.assertNotIn('scene_change',status)

    def test_data_and_amcl_failures_still_hold(self):
        for kind in ('fresh','sensor','nan','uninitialized'):
            value=sample(11.,0.,False)
            if kind=='fresh':value['localization']['fresh']=False
            if kind=='sensor':value['resume']['alignment']['sensor_ready']=False
            if kind=='particles':value['localization']['particles']['fraction']=.7
            if kind=='nan':value['map_pose'][0]=math.nan
            if kind=='uninitialized':value['localization']['initialized']=False
            for recovering in (False,True):
                status=TrackingMonitor().evaluate(value,1.,recovering=recovering)
                self.assertFalse(status['ready'],kind)

    def test_missing_sensor_evidence_fails_closed_even_with_good_score(self):
        value=sample();del value['resume']['alignment']['sensor_ready']
        self.assertEqual(tracking_status(value)['failure_kind'],'data')

    def test_amcl_statistics_no_longer_limit_velocity(self):
        monitor=TrackingMonitor();value=sample()
        value['localization'].update(std_xy_m=1.2,std_yaw_deg=40.)
        value['localization']['particles']['fraction']=.3
        for now in (0.,2.1,60.):
            status=monitor.evaluate(value,now)
            self.assertTrue(status['ready'])
            self.assertEqual(limit_tracking_velocity([1.,0.,-1.],status),[1.,0.,-1.])

    def test_recovery_does_not_need_geometry_confirmation(self):
        value=sample(good=False)
        self.assertTrue(TrackingMonitor().evaluate(value,10.,recovering=True)['ready'])

    def test_recovery_wait_requires_fresh_measured_standstill(self):
        body={'wall_time':10.,'sport':{'velocity':[0.,0.,0.],'yaw_speed':0.}}
        self.assertTrue(recovery_standstill(body,True,10.2))
        for active,now in ((False,10.2),(True,11.),(True,9.)):
            self.assertFalse(recovery_standstill(body,active,now))
        for velocity,yaw in ((None,0.),([],0.),([.2,0.],0.),([0.,0.],float('nan'))):
            bad=copy.deepcopy(body);bad['sport'].update(velocity=velocity,yaw_speed=yaw)
            self.assertFalse(recovery_standstill(bad,True,10.2))

if __name__=='__main__':unittest.main()
