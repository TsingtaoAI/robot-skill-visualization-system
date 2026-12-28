"""Deterministic identity handoff/failure scenarios, no devices or motion."""
import copy
import unittest
from .escort import EscortPreview
from .destinations import Destinations


class EscortTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.session = EscortPreview(lambda: self.now)
        self.status = dict(source='front_native', phase='running', fresh=True,
                           identity_matching=True, target=dict(id='person1', updated_at=10.), age_ms=10,
                           frame=dict(source='front_native', depth_available=False, frame_id='front1', request_ms=100,
                                      identity=dict(state='matched', target_detection_id=1),
                                      detections=[dict(id=1, distance_m=None, bearing_deg=0.)]))
        self.destination = dict(map_id='m', revision=1, waypoint_id='w', name='A', x=1., y=2., yaw=0.)

    def rear(self):
        self.session.start(self.destination, self.status)
        self.session.handoff(self.status)
        self.status['source'] = self.status['frame']['source'] = 'depth'
        self.status['frame']['depth_available'] = True
        self.status['frame']['detections'][0]['distance_m'] = 2.

    def tick(self, steps=1):
        result = None
        for _ in range(steps):
            self.now += .2
            self.status['frame']['frame_id'] = str(self.now)
            result = self.session.update(self.status)
        return result

    def test_front_confirmation_is_not_permission_and_rear_needs_new_confirmation(self):
        self.rear()
        self.status['frame']['identity']['state'] = 'confirming'
        self.assertNotEqual(self.tick(8)['phase'], 'eligible')
        self.status['frame']['identity']['state'] = 'matched'
        self.assertEqual(self.tick(8)['phase'], 'eligible')
        self.assertFalse(self.tick()['executable'])

    def test_too_far_waits_then_resumes_on_current_frame_inside_four_metres(self):
        self.rear(); self.assertEqual(self.tick(8)['phase'], 'eligible')
        self.status['frame']['detections'][0]['distance_m'] = 4.01
        self.assertEqual(self.tick()['phase'], 'waiting')
        self.status['frame']['detections'][0]['distance_m'] = 3.9
        self.assertEqual(self.tick()['phase'], 'eligible')
        self.assertEqual(self.tick(8)['phase'], 'eligible')
        self.status['frame']['detections'][0]['distance_m'] = 3.9
        self.assertEqual(self.tick()['phase'], 'eligible')

    def test_four_metre_boundary_and_initial_guest_at_3_6m(self):
        self.rear()
        self.status['frame']['detections'][0]['distance_m'] = 3.6
        result=self.tick(8)
        self.assertEqual(result['phase'], 'eligible')
        self.assertEqual(result['wait_distance_m'], 4.)
        self.assertEqual(result['resume_distance_m'], 4.)
        self.status['frame']['detections'][0]['distance_m'] = 4.
        self.assertEqual(self.tick()['phase'], 'eligible')
        self.status['frame']['detections'][0]['distance_m'] = 4.001
        self.assertEqual(self.tick()['phase'], 'waiting')

    def test_lost_ambiguous_stale_error_all_remove_eligibility(self):
        for kind in ('lost', 'ambiguous', 'stale', 'error', 'disabled', 'duplicate'):
            with self.subTest(kind=kind):
                self.setUp(); self.rear(); self.tick(8)
                if kind in ('lost','ambiguous','error'):
                    self.status['frame']['identity']['state'] = kind
                elif kind == 'stale': self.status['age_ms'] = 1000
                elif kind == 'disabled': self.status['identity_matching'] = False
                else: self.status['frame']['detections'] *= 2
                result = self.tick()
                self.assertNotEqual(result['phase'], 'eligible')
                self.assertEqual(result['valid_for_ms'], 0)

    def test_repeated_frame_cannot_satisfy_dwell(self):
        self.rear()
        for _ in range(8):
            self.now += .2
            result = self.session.update(self.status)
        self.assertNotEqual(result['phase'], 'eligible')

    def test_missing_depth_near_distance_or_edge_not_eligible(self):
        for depth, angle in [(None,0),(float('nan'),0),(.5,0),(2,60),(2,float('nan'))]:
            with self.subTest(depth=depth,angle=angle):
                self.setUp(); self.rear()
                self.status['frame']['detections'][0].update(distance_m=depth, bearing_deg=angle)
                self.assertNotEqual(self.tick(8)['phase'], 'eligible')

    def test_range_uses_horizontal_bearing_not_optical_depth_alone(self):
        self.rear()
        self.status['frame']['detections'][0].update(distance_m=3., bearing_deg=45.)
        result = self.tick(8)
        self.assertGreater(result['distance_m'], 4.)
        self.assertEqual(result['phase'], 'waiting')

    def test_no_camera_or_gallery_spoofing(self):
        self.rear(); self.tick(8)
        self.status['frame']['source'] = 'front_native'
        self.assertEqual(self.tick()['phase'], 'waiting')
        self.status['target']['updated_at'] = 11.
        self.assertEqual(self.tick()['phase'], 'cancelled')
        self.assertFalse(self.session.enabled)

    def test_manual_cancel_and_restart_never_rearm(self):
        self.rear(); self.tick(8); self.session.cancel()
        self.assertEqual(self.tick(8)['phase'], 'cancelled')
        self.assertFalse(EscortPreview().update(self.status)['enabled'])

    def test_handoff_is_one_use_and_expires(self):
        self.session.start(self.destination,self.status)
        self.now += 61
        with self.assertRaises(ValueError): self.session.handoff(self.status)

    def test_cold_start_from_dec_15_keeps_camera_wait_separate_from_identity(self):
        # Front accepted at 16:50:08, turn completed at :24, first frame
        # at 16:52:10 after a series of failed opens. No motion in the gap.
        self.session.start(self.destination, self.status)
        self.session.handoff(self.status)
        self.status.update(source='depth', phase='starting', fresh=False, frame=None)
        self.now += 16
        started = self.now
        for elapsed in (0,7,15,24,33,42,52,63,74,85,97,105):
            self.now = started+elapsed
            state = self.session.update(self.status)
            self.assertTrue(state['enabled'])
            self.assertEqual(state['valid_for_ms'],0.)
            self.assertFalse(state['motion_enabled'])
            self.assertIn('首帧',state['reason'])
            self.status['phase']='reconnecting'
        self.now = started+106
        self.status.update(phase='running',fresh=True,frame=dict(source='depth',frame_id='new',
            depth_available=True,request_ms=90.,identity=dict(state='searching'),detections=[]))
        self.assertEqual(self.session.update(self.status)['phase'],'awaiting_rear')
        self.now += 18
        self.status['frame'].update(identity=dict(state='matched',target_detection_id=2),
                                    detections=[dict(id=2,distance_m=2.,bearing_deg=0.)])
        self.assertNotEqual(self.tick()['phase'],'eligible')
        self.assertEqual(self.tick(5)['phase'],'eligible')

    def test_no_first_frame_has_one_fixed_timeout_and_cannot_rearm(self):
        self.rear()
        frame = self.status['frame']
        self.status.update(frame=None, phase='starting',fresh=False)
        self.session.update(self.status)
        self.now += 119
        self.status.update(phase='reconnecting')
        self.assertTrue(self.session.update(self.status)['enabled'])
        self.now += 1
        result = self.session.update(self.status)
        self.assertFalse(result['enabled'])
        self.assertIn('后相机启动超时',result['reason'])
        self.status.update(phase='running',fresh=True,frame=frame)
        self.assertEqual(self.tick(8)['phase'],'cancelled')

    def test_reconnect_does_not_restart_rear_identity_timer(self):
        self.rear()
        self.status['frame']['identity']['state']='searching'
        self.session.update(self.status)
        self.now += 100
        self.status.update(phase='reconnecting',fresh=False)
        self.session.update(self.status)
        self.now += 10
        self.status.update(phase='running',fresh=True)
        self.session.update(self.status)
        self.now += 10
        self.assertIn('后视核验超时',self.session.update(self.status)['reason'])

    def test_waiting_for_guest_has_no_fixed_deadline(self):
        self.status['frame']['identity']['state'] = 'searching'
        self.session.start(self.destination,self.status)
        self.now += 86400
        result=self.session.update(self.status)
        self.assertTrue(result['enabled'])
        self.assertEqual(result['phase'],'awaiting_front')
        self.assertEqual(self.session.front_until,0.)
        self.session.cancel()
        self.assertFalse(self.session.update(self.status)['enabled'])

    def test_partial_rear_confirmation_does_not_remove_handoff_deadline(self):
        self.rear(); self.tick()
        self.now += 121
        self.assertEqual(self.tick(8)['phase'],'cancelled')
        self.setUp(); self.rear()
        with self.assertRaises(ValueError): self.session.handoff(self.status)

    def test_no_front_identity_no_handoff(self):
        self.status['frame']['identity']['state'] = 'ambiguous'
        self.session.start(self.destination,self.status)
        with self.assertRaises(ValueError): self.session.handoff(self.status)
        self.assertEqual(self.session.update(self.status)['phase'],'awaiting_front')

    def test_snapshot_is_non_actuating_for_every_phase(self):
        values = [self.session.update(self.status),self.session.start(self.destination,self.status)]
        self.session.handoff(self.status)
        values.append(self.session.update(self.status)); self.session.cancel()
        values.append(self.session.update(self.status))
        for value in values:
            self.assertFalse(value['motion_enabled']); self.assertFalse(value['executable'])
            self.assertFalse(any(k in value for k in ('velocity','cmd_vel','run_id')))


class DestinationTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(id='m1',name='地图',waypoint_count=1)
        self.doc = dict(revision=3,waypoints=[dict(id='w1',name='终点',x=1.,y=2.,yaw=0.)])
        self.calls = []
        def read(path):
            self.calls.append(path)
            return copy.deepcopy({'/api/maps':dict(maps=[self.meta]),'/api/maps/m1':self.meta,
                                  '/api/maps/m1/waypoints':self.doc}[path])
        self.client = Destinations('fixture',read)

    def test_reuses_saved_point_and_ignores_browser_coordinates(self):
        chosen = self.client.list()['destinations'][0]
        chosen['x'] = 999
        self.assertEqual(self.client.resolve(chosen)['x'],1.)
        self.assertTrue(all(path.startswith('/api/maps') for path in self.calls))

    def test_changed_deleted_unvalidated_point_rejected(self):
        chosen = self.client.list()['destinations'][0]
        self.doc['revision'] = 4
        with self.assertRaises(ValueError): self.client.resolve(chosen)
        self.doc['waypoints'] = []
        with self.assertRaises(ValueError): self.client.resolve(chosen)
        self.meta['waypoints_require_revalidation'] = True
        self.assertEqual(self.client.list()['destinations'],[])
        with self.assertRaises(ValueError): self.client.resolve(chosen)

    def test_external_or_path_injection_never_sent(self):
        with self.assertRaises(ValueError): self.client.resolve(dict(map_id='../../api/navigation/start'))
        self.assertEqual(self.calls,[])


if __name__ == '__main__': unittest.main()
