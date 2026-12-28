import copy
import unittest
from .onboard_tracking import OnboardTracker
from .identity_assist import IdentityAssist
from sec_slam2d.onboard_guest import check


def detection(**values):
    d=dict(id=0,box=[100,80,200,400],confidence=.9,bearing_deg=0.,distance_m=2.,
           depth_quality=dict(valid=True,reason='valid'),embedding=[1.,0.])
    d.update(values);return d


class LocalTrackingTests(unittest.TestCase):
    def setUp(self):
        self.t=OnboardTracker('stream');self.n=0
        boxes,_=self.tick(100.,[detection()])
        self.token=boxes[0]['track_token']
        self.assertTrue(self.t.approve('stream',self.token,['target',1],100.))
        self.tick(100.1,[detection()])

    def tick(self,now,boxes):
        self.n+=1
        return self.t.update(boxes,self.n,now-.02,now)

    def test_continuity_is_not_dependent_on_preview_requests(self):
        for i in range(80):
            boxes,e=self.tick(100.2+i*.125,[detection()])
            self.assertTrue(e['allowed']);self.assertEqual(boxes[0]['track_token'],self.token)

    def test_1535ms_gap_does_not_force_cloud_review(self):
        boxes,e=self.tick(101.635,[detection()])
        self.assertEqual(boxes[0]['track_token'],self.token)
        self.assertTrue(e['allowed'])

    def test_empty_frame_expires_motion_but_retains_identity(self):
        _,e=self.tick(100.5,[]);self.assertTrue(e['allowed']);deadline=e['valid_until']
        _,e=self.tick(101.2,[]);self.assertFalse(e['allowed'])
        self.assertEqual(e['approved_track'],self.token);self.assertEqual(e['valid_until'],deadline)
        _,e=self.tick(101.5,[detection()]);self.assertTrue(e['allowed'])

    def test_memory_expiry_requires_new_approval(self):
        boxes,e=self.tick(102.2,[detection()]);self.assertFalse(e['allowed'])
        self.assertNotEqual(boxes[0]['track_token'],self.token)
        self.assertEqual(e['target_key'],['target',1])
        self.assertIsNone(e['approved_track']);self.assertEqual(e['valid_until'],0.)
        # A retained task binding is not identity approval for the new box.
        boxes,e=self.tick(102.3,[detection()]);self.assertFalse(e['allowed'])
        self.assertTrue(self.t.approve('stream',boxes[0]['track_token'],['target',1],102.3))
        _,e=self.tick(102.4,[detection()]);self.assertTrue(e['allowed'])

    def test_explicit_stop_removes_retained_binding(self):
        self.tick(102.2,[])
        self.t.revoke()
        e=self.t.evidence(102.3)
        self.assertIsNone(e['target_key']);self.assertIsNone(e['approved_track'])
        self.assertFalse(e['allowed'])

    def test_invalid_depth_never_renews_deadline(self):
        for reason in ('mixed_depth','insufficient_depth'):
            with self.subTest(reason=reason):
                _,e=self.tick(100.7,[detection(distance_m=None,depth_quality=dict(reason=reason))])
                self.assertTrue(e['allowed']);self.assertAlmostEqual(e['valid_until'],101.08)
        _,e=self.tick(101.3,[detection(distance_m=None,depth_quality=dict(reason='mixed_depth'))])
        self.assertFalse(e['allowed'])

    def test_out_of_range_revokes_immediately(self):
        for values in (dict(distance_m=4.01),dict(distance_m=.7),dict(bearing_deg=51.),dict(distance_m=None,depth_quality=dict(reason='no_depth'))):
            self.setUp();_,e=self.tick(100.2,[detection(**values)])
            self.assertFalse(e['allowed'])

    def test_distance_is_horizontal_range(self):
        _,e=self.tick(100.2,[detection(distance_m=2.,bearing_deg=30.)])
        self.assertAlmostEqual(e['distance_m'],2.3094010768)

    def test_ambiguous_people_do_not_take_target(self):
        _,e=self.tick(100.2,[detection(id=0),detection(id=1)])
        self.assertAlmostEqual(e['valid_until'],101.08)
        _,e=self.tick(101.3,[detection(id=0),detection(id=1)])
        self.assertFalse(e['allowed'])

    def test_strong_appearance_mismatch_rejects_geometric_switch(self):
        _,e=self.tick(101.3,[detection(embedding=[0.,1.])])
        self.assertFalse(e['allowed'])

    def test_appearance_recovers_displaced_box_without_cloud(self):
        b,e=self.tick(100.4,[detection(box=[400,80,500,400])])
        self.assertTrue(e['allowed']);self.assertEqual(b[0]['track_token'],self.token)

    def test_bad_approval_and_replayed_frames(self):
        for session,token,key,now in [('old',self.token,['target',1],100.2),('stream','old',['target',1],100.2),('stream',self.token,[],100.2),('stream',self.token,['target',1],101.)]:
            self.assertFalse(self.t.approve(session,token,key,now))
        with self.assertRaises(ValueError):self.t.update([detection()],self.n,100.2,100.2)

    def test_stale_capture_cannot_be_fresh_permission(self):
        _,e=self.t.update([detection()],99,98.,100.2)
        self.assertFalse(e['allowed'])

    def test_contract_binding_freshness_and_camera_liveness(self):
        e=dict(self.t.evidence(100.1),camera_active=True)
        binding=dict(session='stream',target_key=['target',1])
        self.assertTrue(check(binding,e,100.2))
        for change in (dict(camera_active=False),dict(approved_track=None),dict(target_key=['other',1]),dict(session='old'),dict(updated=98.),dict(valid_until=0.),dict(valid_until=999.),dict(valid_until=float('nan'))):
            self.assertFalse(check(binding,dict(e,**change),100.2))

    def test_workstation_assist_uses_same_two_second_memory(self):
        a=IdentityAssist();box=detection();binding=('binding',)
        local=dict(state='searching')
        a.update([box],local,binding,100.,enabled=True)
        a.confirmed=True
        result,_=a.update([box],local,binding,101.535,enabled=True)
        self.assertEqual(result['state'],'matched')


class OnboardDisplayTests(unittest.TestCase):
    def test_local_owner_suppresses_repeated_cloud_checks_and_reports_actual_owner(self):
        import tempfile
        from unittest.mock import Mock
        from .service import PersonService
        with tempfile.TemporaryDirectory() as tmp:
            s=PersonService(Mock(),tmp,clock=lambda:100.)
            s.identity_enabled=True;s.enrollment.summary=lambda:dict(id='guest',updated_at=1)
            s.qwen.status=Mock(return_value=dict(enabled=False,automatic=False,busy=False))
            s.assist.update=Mock(side_effect=AssertionError('PC must not recheck onboard identity'))
            base=dict(frame_id='frame',request_ms=140.,observation_age_ms=140.,identity=dict(state='disabled'),
                onboard_guest=dict(approved_track='track',target_key=['guest',1]))
            f=dict(base,detections=[detection(track_token='track')]);s._assist_frame(f,[])
            self.assertEqual(f['identity']['state'],'matched')
            self.assertEqual(s.assist_diagnostic['reason'],'机载连续跟踪')
            f=dict(base,detections=[]);s._assist_frame(f,[])
            self.assertEqual(f['identity']['cloud_track'],'temporarily_missing')
            self.assertEqual(s.assist_diagnostic['owner'],'onboard')


if __name__=='__main__':unittest.main()
