"""No robot/ROS: stopped AMCL recovery and retained goal contracts."""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from concurrent.futures import Future
from unittest.mock import Mock, patch
from .nav_relocalization import consume, verified, request
from .nav_correction import CorrectionReview
from .amcl_support import AmclSession
from .mission_context import MissionContext
from .mission_transitions import recover_arrival, stop
from .nav_arrival import ArrivalCheck
from .nav_recovery import ControllerRecovery


def local(x=0., stamp=10., loss=.1):
    return dict(map_pose=[x,0.,0.], pose=[0.,0.,0.], source_stamp=stamp, wall_time=100.,
                localization=dict(fresh=True, pose_stamp=stamp),
                obstacle_scan=dict(wall_time=100.),
                resume=dict(alignment=dict(score_fresh=True, sensor_ready=True, score_scan_stamp=stamp, score_tf_stamp=stamp+.2,
                    translation_constraint=dict(valid=True, weakest_fit_loss=loss,
                        directions=[dict(axis=[math.cos(i*math.pi/8),math.sin(i*math.pi/8)],fit_loss=loss) for i in range(8)]))))


BODY=dict(wall_time=100., ready=True, remote_active=False, blocked_runs=[],
          sport=dict(velocity=[0.,0.,0.],yaw_speed=0.))


class StationaryRelocalizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.req=dict(id='q',session_id=self.root.name,run_id='r',created_at=100.,initial_pose=[0.,0.,0.])
        self.docs={'navigation_status.json':dict(wall_time=100.,run_id='r',motion_enabled=True),
                   'drive.json':dict(kind='move',run_id='r',monotonic=100.,velocity=[0.,0.,0.]),
                   'body.json':copy.deepcopy(BODY),'lease.json':dict(run_id='r',monotonic=100.,ttl=3.)}
        self.amcl=NS(reseed=Mock(),minimum_stamp=10.)

    def receive(self):
        for name,doc in dict(self.docs,**{'RELOCALIZE_NAV.json':self.req}).items():
            (self.root/name).write_text(json.dumps(doc))
        with patch('time.time',return_value=100.),patch('time.monotonic',return_value=100.):
            return consume(self.root,self.amcl,local(.65))

    def test_only_stopped_fresh_matching_run_can_reseed_once(self):
        self.assertEqual(self.receive()['state'],'seeded')
        self.amcl.reseed.assert_called_once_with([0.,0.,0.],xy_std=.30,yaw_std=math.radians(10))
        self.assertIsNone(consume(self.root,self.amcl,local(.65)))

    def test_stop_replaced_run_expired_lease_motion_and_teleop_reject(self):
        cases=[('drive.json','velocity',[.1,0.,0.]),('drive.json','kind','stop'),
               ('drive.json','monotonic',99.),('navigation_status.json','run_id','new'),
               ('navigation_status.json','motion_enabled',False),('navigation_status.json','wall_time',98.),
               ('body.json','remote_active',True),('body.json','blocked_runs',['r']),
               ('body.json','wall_time',98.),('lease.json','monotonic',90.)]
        for name,key,val in cases:
            with self.subTest(case=(name,key)):
                old=copy.deepcopy(self.docs);self.docs[name][key]=val
                self.assertEqual(self.receive()['state'],'rejected');self.docs=old
        for marker in ('STOP','STOP_NAV','STOP_GATE','SHUTDOWN'):
            (self.root/marker).touch();self.assertEqual(self.receive()['state'],'rejected');(self.root/marker).unlink()
        for changes in (dict(created_at=98.),dict(session_id='old'),dict(initial_pose=[float('nan'),0,0])):
            old=self.req;self.req=dict(old,**changes)
            self.assertEqual(self.receive()['state'],'rejected');self.req=old
        self.amcl.reseed.assert_not_called()

    def test_ack_and_concentrated_particles_do_not_prove_new_correct_pose(self):
        v=local(stamp=11.);v['relocalization']=dict(id='q',state='seeded',minimum_stamp=10.)
        self.assertTrue(verified(v,'q')[0])
        for change in ('old_ack','old_pose','old_score','old_tf','stale_amcl','sensor_not_ready','stale_score'):
            bad=copy.deepcopy(v)
            if change=='old_ack':bad['relocalization']['id']='old'
            if change=='old_pose':bad['localization']['pose_stamp']=10.
            if change=='old_tf':bad['resume']['alignment']['score_tf_stamp']=10.
            if change=='old_score':bad['resume']['alignment']['score_scan_stamp']=10.
            if change=='stale_amcl':bad['localization']['fresh']=False
            if change=='sensor_not_ready':bad['resume']['alignment']['sensor_ready']=False
            if change=='stale_score':bad['resume']['alignment']['score_fresh']=False
            self.assertFalse(verified(bad,'q')[0],change)

    def test_direction_profile_is_diagnostic_after_reseed(self):
        for profile in ({}, dict(valid=False), dict(valid=True, weakest_fit_loss=-.003)):
            v=local(stamp=11.)
            v['relocalization']=dict(id='q', state='seeded', minimum_stamp=10.)
            v['resume']['alignment']['translation_constraint']=profile
            self.assertTrue(verified(v,'q')[0])
            with patch('sec_slam2d.nav_relocalization.ENFORCE_DIRECTIONAL_GATE', True):
                self.assertFalse(verified(v,'q')[0])

    def test_point_one_hard_drift_reseeds_then_requires_three_new_unique_observations(self):
        review=CorrectionReview(timeout=None);callback=Mock(return_value='q')
        review.request_relocalization=callback
        review.begin(local(),local(.27),0.,True)
        with patch('time.time',return_value=100.):
            # The actual failure was cancellation around 0.60 m. Keep zero/hold.
            v=local(.61,stamp=11.,loss=-.003)
            first=review.update(v,BODY,4.,True,False)
            self.assertNotIn('error',first);callback.assert_not_called()
            first=review.update(v,BODY,5.,True,True)
            callback.assert_called_once_with([0.,0.,0.]);self.assertFalse(first.get('completed'))
            # Old/displaced or unobservable estimates must not be accepted.
            v['relocalization']=dict(id='q',state='seeded',minimum_stamp=11.)
            for t in (12.,20.,120.):
                v['localization']['pose_stamp']=t;v['resume']['alignment']['score_scan_stamp']=t
                self.assertFalse(review.update(v,BODY,t,True,True).get('completed'))
            for t in (121.,121.6,122.2):
                v=local(.05,stamp=t);v['relocalization']=dict(id='q',state='seeded',minimum_stamp=11.)
                out=review.update(v,BODY,t,True,True)
            self.assertTrue(out['completed']);self.assertFalse(review.active)
            callback.assert_called_once()

    def test_amcl_reseed_discards_old_samples_and_uses_bounded_covariance(self):
        amcl=AmclSession.__new__(AmclSession)
        amcl.pending=Mock();old=amcl.pending
        amcl.node=NS(get_clock=lambda:NS(now=lambda:NS(nanoseconds=10_000_000_000)))
        amcl.reseed([1.,2.,.2],xy_std=.3,yaw_std=.1)
        old.cancel.assert_called_once();self.assertFalse(amcl.initialized)
        self.assertIsNone(amcl.pose);self.assertEqual(amcl.cloud,[])
        msg=lambda s:NS(header=NS(stamp=NS(sec=s,nanosec=0)))
        self.assertFalse(amcl.accepts(msg(11)))
        amcl.seed_time=100.
        self.assertFalse(amcl.accepts(msg(10)));self.assertTrue(amcl.accepts(msg(11)))
        self.assertEqual(amcl.seed_xy_std,.3)

    def test_missed_arrival_keeps_goal_and_old_result_barrier_then_uses_existing_planner(self):
        calls=[];old=Future();v=local(.63)
        m=MissionContext(root=self.root,drive_path=self.root/'drive.json',run_id='r',local=v,
            plan=dict(goal=dict(id='wp1',name='航点1',x=0.,y=0.,yaw=0.)),state={'motion_enabled':True},
            arrival_retries=0,arrival_result=old,correction_review=CorrectionReview(timeout=None),
            motion_progress=Mock(),endpoint_review=Mock(),event=Mock())
        m.arrival=ArrivalCheck(m.plan['goal'],local(.54))
        m.recovery=ControllerRecovery(lambda:calls.append('plan'),lambda p:p,lambda p:p)
        out=recover_arrival(m,'距目标0.63米',100.)
        self.assertNotIn('error',out);self.assertIsNone(m.arrival)
        self.assertEqual(m.plan['goal']['id'],'wp1');self.assertEqual(m.run_id,'r')
        self.assertIs(m.correction_result,old);self.assertTrue(m.correction_review.active)
        self.assertEqual(json.loads(m.drive_path.read_text())['velocity'],[0.,0.,0.])
        self.assertEqual(calls,[])
        # Existing planner retains its budget; no new controller or waypoint move.
        m.arrival=ArrivalCheck(m.plan['goal'],v);m.arrival_retries=2
        self.assertIn('error',recover_arrival(m,'still short',120.))

    def test_original_hard_guard_remains_without_adapter_and_extreme_jump_stops(self):
        for callback,x in ((None,.61),(Mock(),2.1)):
            review=CorrectionReview(timeout=None);review.request_relocalization=callback
            review.begin(local(),local(.27),0.,True)
            with patch('time.time',return_value=100.):
                self.assertIn('error',review.update(local(x),BODY,5.,True,True))

    def test_request_is_bounded_per_run_and_never_arms_an_inactive_run(self):
        m=NS(root=self.root,run_id='r',state={'motion_enabled':True},event=Mock())
        for _ in range(2):self.assertIsNotNone(request(m,[1,2,0]))
        self.assertIsNone(request(m,[1,2,0]));self.assertEqual(m.state['relocalization_attempts'],2)
        m.state['relocalization_attempts']=0;m.state['motion_enabled']=False
        self.assertIsNone(request(m,[1,2,0]))
