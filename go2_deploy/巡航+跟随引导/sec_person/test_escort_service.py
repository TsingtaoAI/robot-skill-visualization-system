"""Service boundaries for explicit source changes and observation-only handoff."""
import tempfile
import io
from PIL import Image
import threading
import unittest
from unittest.mock import Mock
from .service import PersonService


class ServiceEscortTests(unittest.TestCase):
    def test_workbench_start_revalidates_saved_reception_version_and_destination(self):
        s=self.service
        s.reception=Mock()
        s.reception.load.return_value=dict(version=2,plan=dict(map_id='m',revision=1,stops=[dict(waypoint_id='w')]))
        for version in (1,True,'2'):
            with self.assertRaises(ValueError):s.escort_start(dict(destination={},reception_version=version))
        s.reception.load.return_value['plan']['stops']=[]
        with self.assertRaises(ValueError):s.escort_start(dict(destination={},reception_version=2))
        self.assertFalse(s.escort.enabled)
        s.reception.load.return_value['plan']['stops']=[dict(waypoint_id='w')]
        self.assertTrue(s.escort_start(dict(destination={},reception_version=2))['escort_preview']['enabled'])

    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.factory, self.front = Mock(), Mock()
        self.service = PersonService(self.factory,temp.name,front_factory=self.front,
                                     recognizer_factory=Mock(),clock=lambda:100.)
        self.service.destinations = Mock()
        self.service.destinations.resolve.return_value = dict(map_id='m',revision=1,waypoint_id='w')
        self.service.enrollment.target = dict(id='target',label='P',updated_at=1.,views={})
        self.service.source = 'front_native'
        self.service.phase = 'running'
        self.service.identity_enabled = True
        self.service.frames.append(dict(source='front_native',frame_id='f',request_ms=100.,
             _received=100.,depth_available=False,identity=dict(state='matched',target_detection_id=1),
             detections=[dict(id=1,distance_m=None,bearing_deg=0)]))

    def test_explicit_start_only_and_stop_does_not_start_any_source(self):
        self.assertFalse(self.service.status()['escort_preview']['enabled'])
        result = self.service.escort_start(dict(destination={}))
        self.assertTrue(result['escort_preview']['front_confirmed'])
        self.assertFalse(result['escort_preview']['executable'])
        self.service.escort_stop()
        self.factory.assert_not_called(); self.front.assert_not_called()

    def test_handoff_restarts_matcher_and_preserves_same_target(self):
        self.service.escort_start(dict(destination={}))
        epoch = self.service.identity_epoch
        self.service.start = Mock(side_effect=self.service.status)
        result = self.service.escort_handoff()
        self.service.start.assert_called_once()
        self.assertEqual(result['source'],'depth')
        self.assertTrue(result['identity_matching'])
        self.assertGreater(self.service.identity_epoch,epoch)
        self.assertIsNone(result['frame'])
        self.assertEqual(result['target']['id'],'target')
        self.assertEqual(result['escort_preview']['phase'],'awaiting_rear')
        self.assertFalse(result['escort_preview']['executable'])

    def test_clear_stop_identity_change_and_arbitrary_source_change_cancel(self):
        for kind in ('clear','stop','identity','source'):
            with self.subTest(kind=kind):
                self.setUp(); self.service.escort_start(dict(destination={}))
                if kind=='clear': self.service.clear()
                elif kind=='stop': self.service.stop()
                elif kind=='identity': self.service.set_identity(False)
                else: self.service.set_source('depth')
                self.assertFalse(self.service.status()['escort_preview']['enabled'])

    def test_mutual_exclusion_with_old_follow_and_source_constraints(self):
        with self.assertRaises(ValueError): self.service.set_preview(True)
        self.service.escort_start(dict(destination={}))
        self.service.source = 'depth'
        with self.assertRaises(ValueError): self.service.set_preview(True)
        with self.assertRaises(ValueError): self.service.set_source('other')
        self.service.thread = Mock(); self.service.thread.is_alive.return_value = True
        with self.assertRaises(ValueError): self.service.set_source('depth')

    def test_transport_exit_during_handoff_cancels_instead_of_rearming(self):
        self.service.escort_start(dict(destination={}))
        self.service.stop = Mock(side_effect=RuntimeError('close failed'))
        with self.assertRaises(RuntimeError): self.service.escort_handoff()
        self.assertFalse(self.service.escort.enabled)
        self.assertFalse(self.service._handoff_stopping)

    def test_stop_revokes_evidence_before_waiting_for_worker_exit(self):
        self.service.escort_start(dict(destination={}))
        thread = Mock()
        thread.is_alive.return_value = False
        during = []
        thread.join.side_effect = lambda **kw: during.append(self.service.status())
        self.service.thread = thread
        self.service.stop()
        self.assertFalse(during[0]['identity_matching'])
        self.assertFalse(during[0]['escort_preview']['enabled'])
        self.assertIsNone(during[0]['frame'])

    def test_auto_switch_only_for_armed_fresh_confirmed_target(self):
        self.assertIsNone(self.service._auto_handoff_ticket())
        self.service.escort_start(dict(destination={}))
        self.service.frames[-1]['identity']['state']='ambiguous'
        self.assertIsNone(self.service._auto_handoff_ticket())
        self.service.frames[-1]['identity']['state']='matched'
        self.service.frames[-1]['request_ms']=1001
        self.assertIsNone(self.service._auto_handoff_ticket())
        self.service.frames[-1]['request_ms']=100
        ticket=self.service._auto_handoff_ticket()
        self.assertIsNotNone(ticket)
        self.assertEqual(self.service.status()['phase'],'switching')
        self.assertIsNone(self.service.status()['frame'])
        self.assertIsNone(self.service._auto_handoff_ticket())
        with self.service.lock:
            self.assertTrue(self.service._accept_auto_handoff(ticket))
        self.assertEqual(self.service.source,'depth')

    def test_cancel_stop_or_identity_change_while_closing_source_prevents_switch(self):
        for action in ('cancel','stop','identity','clear'):
            with self.subTest(action=action):
                self.setUp();self.service.escort_start(dict(destination={}))
                ticket=self.service._auto_handoff_ticket()
                if action=='cancel':self.service.escort_stop()
                elif action=='stop':self.service.stop()
                elif action=='identity':self.service.set_identity(False)
                else:self.service.clear()
                with self.service.lock:
                    self.assertFalse(self.service._accept_auto_handoff(ticket))
                self.factory.assert_not_called()

    def test_same_worker_closes_front_before_depth_and_rebuilds_recognizer(self):
        self.run_handoff(False)

    def test_controlled_turn_completes_before_rear_source_starts(self):
        self.run_handoff(True)

    def run_handoff(self, turn):
        events=[]; rear_seen=threading.Event(); release=threading.Event()
        s=self.service
        # Front reception now requires a bound Qwen verdict. Feed an actual
        # crop through the service and return a synthetic, matching reply.
        buf=io.BytesIO();Image.new('RGB',(640,480)).save(buf,'JPEG')
        now=[100.]
        s.clock=s.escort.clock=lambda:now[0]
        qstate=dict(enabled=True,automatic=True,job=None,busy=False)
        def approve(mode, refs, image, context, binding):
            self.assertEqual(context.source,'front_native')
            qstate['job']=dict(id='approved-front',state='done',
                result=dict(verdict='consistent',context=vars(context).copy()))
            return qstate
        s.qwen=Mock(revision=1)
        s.qwen.status.return_value=qstate
        s.qwen.start.side_effect=approve
        class Transport:
            def __init__(self,name):self.name=name;self.n=0
            def start(self):events.append(self.name+'_start')
            def close(self):events.append(self.name+'_close')
            def pull(self,startup=False):
                self.n+=1
                if self.name=='front':now[0]+=.5
                if self.name=='depth' and self.n>=2:
                    rear_seen.set();release.wait(3)
                return dict(version=1,width=640,height=480,source_frame=self.n,
                     detections=[dict(id=1,box=[10,10,100,300],confidence=.9,bearing_deg=0.,
                                      distance_m=2. if self.name=='depth' else None)]),buf.getvalue(),.01
        class Recognizer:
            def __init__(self):self.n=0
            def reset(self):pass
            def observe(self,frame,*args):
                self.candidates=frame['detections']
                self.n+=1
                return dict(state='matched' if self.n>=3 else 'confirming',target_detection_id=1 if self.n>=3 else None)
        s.factory=Mock(return_value=Transport('depth'))
        s.front_factory=Mock(return_value=Transport('front'))
        s.recognizer_factory=Mock(side_effect=Recognizer)
        if turn:
            def run(valid, progress):
                self.assertTrue(valid());events.append('turn');progress(dict(state='done', degrees=180))
            s.turn_factory=Mock(return_value=Mock(run=run))
        s.escort_start(dict(destination={},turn=turn,rear_mount_confirmed=turn))
        try:
            s.start()
            self.assertTrue(rear_seen.wait(3),'depth must start without browser status requests')
            s.qwen.start.assert_called_once()
            self.assertEqual(events[:4] if turn else events[:3],['front_start','front_close','turn','depth_start'] if turn else ['front_start','front_close','depth_start'])
            self.assertEqual(s.source,'depth')
            self.assertEqual(s.status()['frame']['source'],'depth')
            self.assertEqual(s.status()['frame']['identity']['state'],'confirming',
                             'rear must start new identity confirmation instead of inheriting green')
            self.assertIsNone(s.status()['frame']['identity']['target_detection_id'])
            self.assertEqual(s.recognizer_factory.call_count,2)
            s.escort_stop()
        finally:
            s.stop_event.set();release.set();s.stop()
        s.factory.assert_called_once();s.front_factory.assert_called_once()
        self.assertEqual(events[-1],'depth_close')

    def test_turn_requires_mount_and_factory_and_manual_handoff_cannot_skip(self):
        s=self.service
        with self.assertRaises(ValueError):s.escort_start(dict(destination={},turn=True,rear_mount_confirmed=True))
        s.turn_factory=Mock()
        with self.assertRaises(ValueError):s.escort_start(dict(destination={},turn=True))
        s.escort_start(dict(destination={},turn=True,rear_mount_confirmed=True))
        with self.assertRaises(ValueError):s.escort_handoff()
        s.turn_factory.assert_not_called()

    def test_armed_reception_keeps_acquiring_after_browser_idle(self):
        s=self.service
        s.frames[-1]['identity']['state']='searching'
        s.escort_start(dict(destination={}))
        s.last_viewer=-1000.
        transport=Mock();transport.pull.side_effect=ValueError('fixture end')
        s.front_factory=Mock(return_value=transport)
        s._run()
        transport.pull.assert_called_once()
        self.assertEqual(s.error,'fixture end')

    def test_depth_start_failure_does_not_retry_or_restore_front_identity(self):
        self.service.escort_start(dict(destination={}))
        ticket=self.service._auto_handoff_ticket()
        with self.service.lock:self.assertTrue(self.service._accept_auto_handoff(ticket))
        self.factory.side_effect=RuntimeError('depth unavailable')
        self.service._run()
        self.assertEqual(self.service.status()['phase'],'error')
        self.assertFalse(self.service.escort.enabled)
        self.assertFalse(self.service.identity_enabled)
        self.factory.assert_called_once()


if __name__=='__main__': unittest.main()
