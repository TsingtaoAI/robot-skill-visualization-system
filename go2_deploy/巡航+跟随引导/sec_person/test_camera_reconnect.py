"""Retry connection startup as well as reads; no network or hardware."""
import io
import tempfile
import unittest
from unittest.mock import Mock
from PIL import Image
from .service import PersonService
from .front_transport import FrontFrameUnavailable


class CameraReconnectTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.now=100.;self.transports=[];self.waits=[];self.observed=[]
        buf=io.BytesIO();Image.new('RGB',(640,480)).save(buf,format='JPEG')
        self.packet=(dict(version=1,width=640,height=480,source_frame=1,detections=[]),buf.getvalue(),.01)
        self.factory=Mock(side_effect=self.next_transport)
        self.s=PersonService(self.factory,self.temp.name,clock=lambda:self.now,front_factory=self.factory)
        self.s.source='front_native';self.s.last_viewer=self.now
        self.s.stop_event=Mock();self.stopped=False
        self.s.stop_event.is_set.side_effect=lambda:self.stopped
        self.s.stop_event.wait.side_effect=self.wait
        self.pattern=[];self.action=None

    def next_transport(self):
        if self.transports:self.transports[-1].close.assert_called_once()
        start,pull=self.pattern[len(self.transports)]
        t=Mock();t.start.side_effect=start
        if pull:t.pull.side_effect=pull
        else:t.pull.return_value=self.packet
        self.transports.append(t);return t

    def wait(self,seconds):
        self.waits.append(seconds);self.observed.append(self.s.status())
        self.now+=seconds;self.s.touch()
        if self.s.phase=='running':self.stopped=True
        if self.action:self.action()
        return self.stopped

    def test_initial_warmup_failure_recovers_without_another_start_command(self):
        self.pattern=[(TimeoutError('connect'),None),(None,None)]
        self.s._run()
        self.assertEqual(self.factory.call_count,2)
        self.assertEqual([o['phase'] for o in self.observed],['reconnecting','running'])
        self.assertFalse(self.observed[0]['fresh']);self.assertIsNone(self.observed[0]['frame'])
        self.assertTrue(self.observed[-1]['fresh']);self.assertEqual(self.observed[-1]['error'],'')

    def test_front_miss_drops_evidence_without_reloading_worker(self):
        self.s.frames.append(dict(_received=self.now,request_ms=10.,frame_id='old'))
        self.s.assist.pending=dict(job='previous')
        self.pattern=[(None,[FrontFrameUnavailable('missing'),FrontFrameUnavailable('expired'),self.packet])]
        self.s._run()
        self.assertEqual([s['phase'] for s in self.observed],['waiting','waiting','running'])
        self.assertTrue(all(s['frame'] is None for s in self.observed[:2]))
        self.assertEqual(self.s.reconnect_count,0)
        self.assertIsNone(self.s.assist.pending)
        self.assertEqual(self.factory.call_count,1)
        self.transports[0].start.assert_called_once()
        self.assertTrue(self.observed[-1]['fresh'])

    def test_broken_detector_pipe_is_reopened(self):
        self.pattern=[(None,EOFError('closed')),(None,None)]
        self.s._run()
        self.assertEqual(self.s.reconnect_count,1)
        self.assertTrue(self.observed[-1]['fresh'])

    def test_read_failure_and_repeated_failed_reconnect_starts_stay_retryable(self):
        self.pattern=[(None,TimeoutError('read'))]+[(RuntimeError('SSH disconnected'),None)]*4+[(None,None)]
        self.s._run()
        self.assertEqual(self.s.reconnect_count,5)
        self.assertEqual(self.factory.call_count,6)
        self.assertTrue(self.observed[-1]['fresh'])
        self.assertTrue(all(o['phase']=='reconnecting' and not o['fresh'] for o in self.observed[:-1]))
        self.assertTrue(all(0<=v<=3. for v in self.waits))

    def test_cancel_during_backoff_prevents_another_connection(self):
        self.pattern=[(TimeoutError('connect'),None)]
        self.action=lambda:setattr(self,'stopped',True)
        self.s._run();self.assertEqual(self.factory.call_count,1)
        self.assertEqual(self.s.phase,'stopped')

    def test_source_change_prevents_old_source_retry(self):
        self.pattern=[(TimeoutError('connect'),None)]
        self.action=lambda:setattr(self.s,'source','depth')
        self.s._run();self.assertEqual(self.factory.call_count,1)

    def test_protocol_error_remains_fatal_and_does_not_retry_bad_frames(self):
        self.pattern=[(ValueError('invalid ready protocol'),None)]
        self.s._run();self.assertEqual(self.factory.call_count,1)
        self.assertEqual(self.s.phase,'error');self.assertEqual(self.s.reconnect_count,0)
        self.assertIsNone(self.s.status()['frame'])


if __name__=='__main__':unittest.main()
