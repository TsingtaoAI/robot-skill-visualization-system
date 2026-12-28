"""Follow proposal and lifecycle checks: fixtures only, no sensors or motion."""
import ast
import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from .preview import evaluate, MAX_AGE_MS
from sec_person.service import PersonService


def snapshot(depth=3., bearing=0.):
    return dict(phase='running', fresh=True, identity_matching=True, age_ms=20,
                target={'id': 'enrolled-A'}, frame=dict(frame_id='frame-10', request_ms=100,
                identity=dict(state='matched', target_detection_id=7),
                detections=[dict(id=7, distance_m=depth, bearing_deg=bearing)]))


class PreviewTests(unittest.TestCase):
    def stopped(self, status, state):
        p = evaluate(status, True)
        self.assertEqual(p['state'], state)
        self.assertEqual((p['proposed_forward_mps'], p['proposed_yaw_rps']), (0., 0.))
        self.assertFalse(p['executable']); self.assertFalse(p['motion_enabled'])
        return p

    def test_default_disabled_and_does_not_modify_input(self):
        s=snapshot(); before=copy.deepcopy(s)
        self.assertEqual(evaluate(s)['state'],'disabled');evaluate(s,True)
        self.assertEqual(s,before)

    def test_centered_target_ahead_saturates_low_forward_speed(self):
        p=evaluate(snapshot(),True)
        self.assertEqual(p['state'],'advance');self.assertEqual(p['proposed_forward_mps'],.15)
        self.assertEqual(p['proposed_yaw_rps'],0.);self.assertFalse(p['executable'])

    def test_right_positive_optical_bearing_proposes_right_negative_yaw(self):
        for sign in [-1,1]:
            p=evaluate(snapshot(bearing=30*sign),True)
            self.assertEqual(p['proposed_forward_mps'],0.)
            self.assertAlmostEqual(p['proposed_yaw_rps'],-sign*.25)
            self.assertEqual(p['state'],'turn_right' if sign>0 else 'turn_left')

    def test_slightly_off_center_allows_slow_forward_and_small_yaw(self):
        p=evaluate(snapshot(depth=2.3,bearing=-8),True)
        self.assertEqual(p['state'],'advance');self.assertGreater(p['proposed_yaw_rps'],0)
        self.assertLess(p['proposed_forward_mps'],.15)

    def test_distance_band_stays_still_but_can_center(self):
        self.stopped(snapshot(depth=2.,bearing=4.),'hold')
        p=evaluate(snapshot(depth=2.,bearing=10),True)
        self.assertEqual(p['proposed_forward_mps'],0.);self.assertLess(p['proposed_yaw_rps'],0.)

    def test_close_person_never_requests_backward_or_rotation(self):
        for depth in [.3,1.,1.79]:self.stopped(snapshot(depth=depth,bearing=30),'too_close')

    def test_outside_experiment_range_stops(self):
        self.stopped(snapshot(depth=4.01),'out_of_range')

    def test_invalid_depth_cannot_be_interpreted_as_clear_space(self):
        for depth in [None,False,-1.,0.,8.1,float('nan'),float('inf'),'3']:
            self.stopped(snapshot(depth=depth),'invalid_distance')

    def test_invalid_bearing_stops(self):
        for angle in [None,True,90.,-91.,float('nan'),float('inf'),'2']:
            self.stopped(snapshot(bearing=angle),'invalid_observation')

    def test_uncertain_identity_does_not_reuse_last_green_box(self):
        for state in ['confirming','lost','ambiguous','searching','error','crowded']:
            s=snapshot();s['frame']['identity']['state']=state
            self.stopped(s,'unconfirmed')

    def test_only_exact_current_frame_target_is_selected(self):
        s=snapshot();s['frame']['detections'].append(dict(id=1,distance_m=1.,bearing_deg=-40))
        self.assertEqual(evaluate(s,True)['state'],'advance')
        for target in [None,True,99]:
            s['frame']['identity']['target_detection_id']=target
            self.stopped(s,'invalid_observation')

    def test_duplicate_detection_id_rejected(self):
        s=snapshot();s['frame']['detections']*=2;self.stopped(s,'invalid_observation')

    def test_no_identity_session_or_gallery_stops(self):
        for field,value in [('identity_matching',False),('target',None),('target',{})]:
            s=snapshot();s[field]=value;self.stopped(s,'unconfirmed')

    def test_processing_plus_residence_age_is_checked(self):
        s=snapshot();s['age_ms']=MAX_AGE_MS-100
        self.stopped(s,'stale')
        s['age_ms']=249
        self.assertEqual(evaluate(s,True)['valid_for_ms'],1.)

    def test_missing_or_invalid_age_and_frame_id_rejected(self):
        for value in [None,-1,True,float('nan'),float('inf')]:
            s=snapshot();s['age_ms']=value;self.stopped(s,'invalid_observation')
            s=snapshot();s['frame']['request_ms']=value;self.stopped(s,'invalid_observation')
        s=snapshot();s['frame']['frame_id']='';self.stopped(s,'invalid_observation')

    def test_sensor_errors_and_stale_status_stop(self):
        for key,value in [('phase','error'),('fresh',False),('frame',None)]:
            s=snapshot();s[key]=value;self.stopped(s,'waiting')

    def test_pure_module_has_no_actuation_imports_or_side_effect_calls(self):
        tree=ast.parse((Path(__file__).parent/'preview.py').read_text())
        imports=[a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names]
        self.assertEqual(imports,['math'])
        self.assertFalse(any(isinstance(n,ast.ImportFrom) for n in ast.walk(tree)))
        forbidden={'Move','StopMove','StandUp','open','Popen','system','exec','eval'}
        for n in ast.walk(tree):
            if isinstance(n,ast.Call):
                name=n.func.id if isinstance(n.func,ast.Name) else n.func.attr if isinstance(n.func,ast.Attribute) else ''
                self.assertNotIn(name,forbidden)


class PreviewLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.factory=Mock();self.now=100.
        self.s=PersonService(self.factory,self.temp.name,clock=lambda:self.now,recognizer_factory=Mock())
        self.s.phase='running';self.s.identity_enabled=True
        self.s.enrollment.target=dict(id='A',label='target',updated_at=1.,views={})
        frame=snapshot()['frame'];frame.update(_received=100.,_jpeg=b'fixture')
        self.s.frames.append(frame)

    def test_explicit_enable_computes_without_starting_camera(self):
        self.assertFalse(self.s.status()['follow_preview']['enabled'])
        self.assertEqual(self.s.set_preview(True)['follow_preview']['state'],'advance')
        self.factory.assert_not_called()

    def test_preview_get_expires_same_frame_without_extending_lifetime(self):
        self.s.set_preview(True);self.now=100.3
        self.assertEqual(self.s.status()['follow_preview']['state'],'stale')

    def test_stop_clear_and_identity_change_revoke_preview(self):
        for operation in [lambda:self.s.set_identity(False),self.s.clear,self.s.stop]:
            self.s.preview_enabled=True;operation()
            self.assertFalse(self.s.status()['follow_preview']['enabled'])

    def test_enable_requires_existing_running_identity_session(self):
        for name,value in [('phase','stopped'),('identity_enabled',False)]:
            old=getattr(self.s,name);setattr(self.s,name,value)
            with self.assertRaises(ValueError):self.s.set_preview(True)
            setattr(self.s,name,old)
        for value in ['true',1,None]:
            with self.assertRaises(ValueError):self.s.set_preview(value)


if __name__=='__main__':unittest.main()
