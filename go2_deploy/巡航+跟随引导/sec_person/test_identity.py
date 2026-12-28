"""Identity policy, lifecycle and concurrency tests without hardware/model downloads."""
import base64
import io
import math
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock
from PIL import Image
from .identity import AppearanceRecognizer, TargetMatcher
from .service import PersonService


def candidate(id=0, feature=(1., 0.), box=(20, 20, 120, 240)):
    return dict(id=id, feature=feature, box=box)


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.matcher = TargetMatcher()
        self.gallery = [(1., 0.)]

    def decide(self, items, t):
        return self.matcher.decide(items, self.gallery, t)

    def test_requires_three_frames_and_does_not_trust_detector_id(self):
        for i, state in enumerate(('confirming', 'confirming', 'matched')):
            result = self.decide([candidate(id=i)], i*.1)
            self.assertEqual(result['state'], state)
        self.assertEqual(result['target_detection_id'], 2)

    def test_absent_target_clears_immediately_and_requires_reconfirmation(self):
        for t in (0., .1, .2): self.decide([candidate()], t)
        result = self.decide([], .3)
        self.assertEqual(result['state'], 'lost')
        self.assertIsNone(result['target_detection_id'])
        self.assertEqual(self.decide([], .4)['state'], 'lost')
        for t, state in ((.5,'confirming'),(.6,'confirming'),(.7,'matched')):
            self.assertEqual(self.decide([candidate(box=(400,20,500,240))],t)['state'],state)

    def test_similar_people_are_ambiguous_even_after_match(self):
        for t in (0.,.1,.2): self.decide([candidate()],t)
        result=self.decide([candidate(),candidate(id=1,feature=(.99,.1))],.3)
        self.assertEqual(result['state'],'ambiguous');self.assertIsNone(result['target_detection_id'])

    def test_wrong_person_and_same_detector_number_do_not_match(self):
        for t in (0.,.1,.2): self.decide([candidate()],t)
        result=self.decide([candidate(feature=(0.,1.))],.3)
        self.assertEqual(result['state'],'lost');self.assertIsNone(result['target_detection_id'])

    def test_gap_and_spatial_jump_restart_confirmation(self):
        for t in (0.,.1,.2): self.decide([candidate()],t)
        self.assertEqual(self.decide([candidate()],2.)['confirmation_count'],1)
        self.assertEqual(self.decide([candidate(box=(450,20,550,240))],2.1)['confirmation_count'],1)

    def test_different_views_can_match_without_updating_gallery(self):
        self.gallery.append((0.,1.))
        for t in (0.,.1,.2): result=self.decide([candidate(feature=(0.,1.))],t)
        self.assertEqual(result['state'],'matched')
        self.assertEqual(self.gallery,[(1.,0.),(0.,1.)])

    def test_invalid_features_fail_closed(self):
        for feature in ((float('nan'),0.),(0.,0.),(1.,)):
            with self.assertRaises(ValueError): self.decide([candidate(feature=feature)],0.)

    def test_hysteresis_only_for_confirmed_continuous_target(self):
        high=candidate(feature=(.84,math.sqrt(1-.84**2)))
        near=candidate(feature=(.76,math.sqrt(1-.76**2)))
        for t in (0.,.1,.2): result=self.decide([high],t)
        self.assertEqual(result['state'],'matched')
        self.assertEqual(self.decide([near],.3)['state'],'matched')
        self.decide([],.4)
        self.assertEqual(self.decide([near],.5)['state'],'lost','reacquisition must use strict threshold')
        for t in (.6,.7,.8): self.decide([high],t)
        self.assertEqual(self.decide([dict(near,box=(450,20,550,240))],.9)['state'],'lost')

    def test_retention_still_rejects_ambiguous_candidates(self):
        high=candidate(feature=(.84,math.sqrt(1-.84**2)))
        for t in (0.,.1,.2): self.decide([high],t)
        a=candidate(feature=(.77,math.sqrt(1-.77**2)))
        b=candidate(id=1,feature=(.75,math.sqrt(1-.75**2)))
        result=self.decide([a,b],.3)
        self.assertEqual(result['state'],'ambiguous');self.assertIsNone(result['target_detection_id'])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        raw=io.BytesIO();Image.new('RGB',(640,480),'blue').save(raw,format='JPEG');self.jpeg=raw.getvalue()
        self.target=dict(id='target',updated_at=1,views={'front':{'jpeg64':base64.b64encode(self.jpeg).decode()}})
        self.meta=dict(version=1,width=640,height=480,source_frame=1,
            detections=[dict(id=0,box=[20,20,120,240],confidence=.9,bearing_deg=0.,distance_m=2.)])
        self.frame=dict(self.meta,_jpeg=self.jpeg)

    def test_lazy_loading_cached_gallery_and_crowd_bound(self):
        embed=Mock(side_effect=lambda images:[[1.,0.] for _ in images]);factory=Mock(return_value=embed)
        rec=AppearanceRecognizer(factory);factory.assert_not_called()
        self.assertEqual(rec.observe(self.frame,None,0)['state'],'unregistered');factory.assert_not_called()
        for t in (0.,.1,.2): result=rec.observe(self.frame,self.target,t)
        self.assertEqual(result['state'],'matched');self.assertEqual(embed.call_count,4)
        self.frame['detections']*=7
        self.assertEqual(rec.observe(self.frame,self.target,.3)['state'],'crowded')
        self.assertEqual(embed.call_count,4)

    def test_new_gallery_invalidates_previous_identity(self):
        rec=AppearanceRecognizer(lambda:lambda images:[[1.,0.] for _ in images])
        for t in (0.,.1,.2): rec.observe(self.frame,self.target,t)
        self.target['updated_at']=2
        self.assertEqual(rec.observe(self.frame,self.target,.3)['state'],'confirming')

    def test_explicit_enable_and_no_enrollment_while_recognizing(self):
        service=PersonService(Mock(),self.temp.name,recognizer_factory=Mock())
        self.assertFalse(service.status()['identity_matching'])
        with self.assertRaises(ValueError):service.set_identity(True)
        service.phase='running';service.enrollment.target=dict(self.target,label='target')
        service.set_identity(True)
        with self.assertRaises(ValueError):service.enroll({})
        service.clear();self.assertFalse(service.status()['identity_matching'])
        self.assertIsNone(service.enrollment.target)

    def test_disabling_during_inference_discards_result(self):
        entered,release=threading.Event(),threading.Event()
        rec=Mock()
        def observe(*_):
            entered.set();release.wait(3)
            return dict(state='matched',target_detection_id=0)
        rec.observe.side_effect=observe
        transport=Mock(); counter=[0]
        def pull(**_):
            counter[0]+=1
            return dict(self.meta,source_frame=counter[0]),self.jpeg,.05
        transport.pull.side_effect=pull
        service=PersonService(lambda:transport,self.temp.name,recognizer_factory=lambda:rec)
        service.enrollment.target=dict(self.target,label='target')
        service.identity_enabled=True
        service.start();self.addCleanup(service.stop)
        self.assertTrue(entered.wait(2))
        service.set_identity(False);release.set()
        deadline=time.monotonic()+2
        while not service.status()['fresh'] and time.monotonic()<deadline:time.sleep(.01)
        self.assertEqual(service.status()['identity']['state'],'disabled')

    def test_reid_failure_keeps_detection_and_never_claims_target(self):
        transport=Mock();counter=[0]
        def pull(**_):
            counter[0]+=1
            return dict(self.meta,source_frame=counter[0]),self.jpeg,.05
        transport.pull.side_effect=pull
        factory=Mock(side_effect=RuntimeError('model unavailable'))
        service=PersonService(lambda:transport,self.temp.name,recognizer_factory=factory)
        service.identity_enabled=True;service.start();self.addCleanup(service.stop)
        deadline=time.monotonic()+2
        while not service.status()['fresh'] and time.monotonic()<deadline:time.sleep(.01)
        result=service.status()
        self.assertTrue(result['fresh']);self.assertEqual(result['phase'],'running')
        self.assertEqual(result['identity']['state'],'error')
        self.assertIsNone(result['identity']['target_detection_id'])
        self.assertIn('model unavailable',result['identity_error'])
        time.sleep(.15);self.assertEqual(factory.call_count,1)

    def test_expired_frame_does_not_expose_old_identity(self):
        service=PersonService(Mock(),self.temp.name,clock=lambda:5.)
        service.identity_enabled=True
        service.frames.append(dict(self.frame,frame_id='old',request_ms=50,_received=1.,identity=dict(state='matched',target_detection_id=0)))
        self.assertFalse(service.status()['fresh'])
        self.assertIsNone(service.status()['identity']['target_detection_id'])


if __name__=='__main__':unittest.main()
