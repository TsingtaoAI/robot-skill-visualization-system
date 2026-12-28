import unittest
from .identity import TargetMatcher
from .identity_assist import IdentityAssist
from .transport import CameraTransport
from sec_follow.escort import observation

def candidate(i=0,feature=(1.,0.),box=(20,20,120,240)):
    return dict(id=i,feature=feature,box=box)

class OcclusionTests(unittest.TestCase):
    def matcher(self):
        m=TargetMatcher()
        for t in (0.,.1,.2):m.decide([candidate()],[(1.,0.)],t)
        return m

    def test_short_gap_keeps_memory_without_current_identity_or_motion_evidence(self):
        m=self.matcher()
        for t in (.3,.8,1.5):
            r=m.decide([],[(1.,0.)],t)
            self.assertEqual(r['state'],'lost');self.assertIsNone(r['target_detection_id'])
            self.assertEqual(r['tracking_state'],'temporarily_missing')
        r=m.decide([candidate(7)],[(1.,0.)],1.6)
        self.assertEqual(r['state'],'matched');self.assertEqual(r['target_detection_id'],7)

    def test_repeated_misses_do_not_extend_memory(self):
        m=self.matcher()
        for t in (.5,1.,1.5,2.21):m.decide([],[(1.,0.)],t)
        self.assertEqual(m.decide([candidate()],[(1.,0.)],2.3)['state'],'confirming')

    def test_ambiguity_wrong_person_and_spatial_jump_do_not_fast_resume(self):
        cases=[[candidate(),candidate(1)], [candidate(feature=(0.,1.))],
               [candidate(box=(400,20,500,240))]]
        for items in cases:
            m=self.matcher();m.decide([],[(1.,0.)],.5)
            self.assertNotEqual(m.decide(items,[(1.,0.)],1.)['state'],'matched')

    def assist(self):
        a=IdentityAssist();a.binding='epoch';a.confirmed=True;a.previous=candidate();a.last=.2
        a.track='track';a.lock_job='approved'
        return a

    def test_cloud_confirmed_track_survives_short_empty_frames(self):
        a=self.assist();local=dict(state='lost',target_detection_id=None)
        r,_=a.update([],local,'epoch',1.,enabled=True)
        self.assertNotEqual(r['state'],'matched');self.assertTrue(a.confirmed)
        r,request=a.update([candidate(8)],local,'epoch',1.9,enabled=True)
        self.assertEqual(r['target_detection_id'],8);self.assertIsNone(request)

    def test_expiry_and_camera_epoch_revoke_cloud_memory(self):
        for epoch,now in [('epoch',2.21),('new-epoch',.5)]:
            a=self.assist();r,_=a.update([],dict(state='lost'),'epoch',.3,enabled=True)
            r,_=a.update([],dict(state='lost'),epoch,now,enabled=True)
            self.assertFalse(a.confirmed);self.assertNotEqual(r['state'],'matched')

    def test_no_camera_side_effects_or_ssh_in_local_transport_constructor(self):
        t=CameraTransport(None,'/opt/person','serial',local=True)
        self.assertEqual(t.argv,['/opt/person/worker','/opt/person/models/yolo26n_fp16.engine','serial','/opt/person/camera.lock'])
        self.assertIsNone(t.process)
        remote=CameraTransport('test-host','/opt/person','serial')
        self.assertEqual(remote.argv[0],'ssh')

    def test_missing_identity_is_not_eligible_even_with_last_distance(self):
        status=dict(target=dict(id='guest',updated_at=1),source='depth',phase='running',fresh=True,
                    identity_matching=True,age_ms=0,frame=dict(source='depth',request_ms=10,
                    frame_id='frame',identity=dict(state='lost',tracking_state='temporarily_missing'),
                    detections=[dict(id=0,distance_m=2.)]))
        selected,_=observation(status,'depth',('guest',1))
        self.assertIsNone(selected)
