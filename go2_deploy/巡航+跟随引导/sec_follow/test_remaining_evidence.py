import copy
import unittest
from . import test_escort as fixtures
from .escort import observation

class RemainingEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.c=fixtures.EscortTests();self.c.setUp();self.c.rear();self.c.tick(8)
        self.deadline=self.c.session.carry_until

    def miss(self):
        self.c.status['frame']['identity']=dict(state='searching',target_detection_id=None,cloud_track='temporarily_missing')
        self.c.status['frame']['detections']=[]

    def test_short_miss_spends_previous_deadline_without_renewing(self):
        self.miss();r=self.c.tick()
        self.assertEqual(r['phase'],'eligible');self.assertEqual(r['observation_state'],'brief_gap')
        self.assertAlmostEqual(self.c.now+r['valid_for_ms']/1000,self.deadline)
        r=self.c.tick(4)
        self.assertEqual(r['phase'],'waiting');self.assertEqual(r['valid_for_ms'],0)

    def test_invalid_depth_may_use_remaining_evidence_but_cannot_extend_it(self):
        self.c.status['frame']['detections'][0].update(distance_m=None,depth_quality=dict(reason='mixed_depth'))
        r=self.c.tick();self.assertEqual(r['phase'],'eligible')
        self.assertAlmostEqual(self.c.now+r['valid_for_ms']/1000,self.deadline)
        self.assertEqual(self.c.tick(4)['phase'],'waiting')

    def test_near_far_ambiguous_reconnect_and_gallery_change_revoke(self):
        for kind in ('near','far','ambiguous','reconnect','gallery','below_minimum_range'):
            self.setUp()
            if kind in ('near','far'):self.c.status['frame']['detections'][0]['distance_m']=.5 if kind=='near' else 4.1
            elif kind=='ambiguous':self.c.status['frame']['identity']['state']='ambiguous'
            elif kind=='reconnect':self.miss();self.c.status['phase']='reconnecting'
            elif kind=='gallery':self.c.status['target']['updated_at']=11
            else:self.c.status['frame']['detections'][0].update(distance_m=None,depth_quality=dict(reason=kind))
            r=self.c.tick();self.assertNotEqual(r['phase'],'eligible',kind)
            self.assertEqual(r['valid_for_ms'],0)

    def test_no_bridge_near_four_metre_boundary(self):
        self.c.status['frame']['detections'][0]['distance_m']=3.8;self.c.tick()
        self.miss();self.assertEqual(self.c.tick()['phase'],'waiting')

    def test_missing_marker_does_not_authorize_initial_handoff(self):
        self.c=fixtures.EscortTests();self.c.setUp();self.c.rear();self.miss()
        self.assertNotEqual(self.c.tick()['phase'],'eligible')

    def test_polling_same_frame_cannot_extend_deadline(self):
        for _ in range(5):
            self.c.now+=.02;self.c.session.update(self.c.status)
            self.assertLessEqual(self.c.session.carry_until,self.deadline)

    def test_freshness_uses_camera_age_while_preserving_round_trip_diagnostics(self):
        self.c.status['frame'].update(request_ms=1400,observation_age_ms=200)
        selected,_=observation(self.c.status,'depth',('person1',10.))
        self.assertIsNotNone(selected);self.assertEqual(self.c.status['frame']['request_ms'],1400)
        self.c.status['frame']['observation_age_ms']=1100
        self.assertIsNone(observation(self.c.status,'depth',('person1',10.))[0])
