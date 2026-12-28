"""Front approval contract; fake cloud replies and no camera or motion hardware."""
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
from .identity_assist import IdentityAssist
from .identity_diagnostics import assist_status
from .service import PersonService


class FrontPolicyTests(unittest.TestCase):
    def setUp(self):
        self.assist=IdentityAssist()
        self.c=dict(id=1,box=[10,10,100,250],feature=[1.,0.])
        self.local=dict(state='matched',target_detection_id=1,similarity=.99)
        self.context=dict(frame_id='submitted-frame',source='front_native',target_id='guest')

    def step(self,now,**kw):
        options=dict(candidates=[self.c],local=self.local,binding='front-session',now=now,
                     enabled=True,require_review=True)
        options.update(kw)
        return self.assist.update(**options)

    def submit(self):
        for t in (100.,100.5,101.,101.5,102.,102.5,103.):
            result,candidate=self.step(t)
            self.assertNotEqual(result['state'],'matched')
            self.assertIsNone(result['target_detection_id'])
        self.assertEqual(candidate,self.c)
        self.assist.submitted(dict(id='job'),dict(self.context),103.)

    def reply(self,verdict='consistent',state='done',context=None):
        return dict(id='job',state=state,result=dict(verdict=verdict,
            context=self.context if context is None else context))

    def test_local_match_still_requests_review_and_waits_while_pending(self):
        self.submit()
        result,request=self.step(103.2,job=dict(id='job',state='running'))
        self.assertEqual(result['state'],'searching')
        self.assertIsNone(request)
        self.assertEqual(self.local['state'],'matched')

    def test_only_consistent_current_reply_accepts_current_box(self):
        self.submit();self.c=dict(self.c,id=20)
        result,request=self.step(103.2,job=self.reply())
        self.assertEqual((result['state'],result['target_detection_id']),('matched',20))
        self.assertEqual(result['confirmed_by'],'qwen_local_track')
        self.assertEqual(result['lock_job'],'job')
        self.assertIsNone(request)
        result,request=self.step(103.4)
        self.assertEqual(result['state'],'matched')
        self.assertIsNone(request)  # No new review on every frame after approval.

    def test_uncertain_rejected_error_discarded_and_wrong_context_cannot_accept(self):
        for verdict,state,context in [('uncertain','done',None),('inconsistent','done',None),
                ('consistent','error',None),('consistent','discarded',None),
                ('consistent','done',{'frame_id':'other'})]:
            with self.subTest(verdict=verdict,state=state,context=context):
                self.setUp();self.submit()
                result,_=self.step(103.2,job=self.reply(verdict,state,context))
                self.assertEqual(result['state'],'searching')
                self.assertIsNone(result['target_detection_id'])

    def test_disabled_review_and_no_eligible_candidate_never_fall_back_to_local(self):
        for kw in [dict(enabled=False),dict(candidates=[]),dict(candidates=[self.c,dict(self.c,id=2)])]:
            with self.subTest(kw=kw):
                self.setUp()
                result,request=self.step(100.,**kw)
                self.assertNotEqual(result['state'],'matched')
                self.assertIsNone(result['target_detection_id'])
                self.assertIsNone(request)

    def test_binding_change_and_expired_request_cannot_accept(self):
        self.submit()
        result,_=self.step(103.2,binding='new-front-session',job=self.reply())
        self.assertNotEqual(result['state'],'matched')
        self.setUp();self.submit()
        for n in range(1,43):self.step(103.+n*.5)
        result,_=self.step(124.2,job=self.reply())
        self.assertNotEqual(result['state'],'matched')

    def test_lost_track_requires_new_review_even_with_local_match(self):
        self.submit();self.step(103.2,job=self.reply())
        self.step(103.4,candidates=[])
        result,_=self.step(105.5,job=self.reply())
        self.assertNotEqual(result['state'],'matched')
        result,_=self.step(105.7,job=self.reply())
        self.assertNotEqual(result['state'],'matched')

    def test_rear_default_retains_local_acceptance(self):
        for enabled in (True,False):
            for verdict in ('uncertain','inconsistent'):
                self.setUp()
                result,request=self.step(100.,require_review=False,enabled=enabled,
                                         job=self.reply(verdict))
                self.assertEqual(result['state'],'matched')
                self.assertEqual(result['confirmed_by'],'local')
                self.assertNotIn('review_required',result)
                self.assertIsNone(request)

    def test_front_diagnostic_never_says_local_match_needs_no_review(self):
        result,_=self.step(100.)
        status=assist_status(self.assist,dict(busy=False),self.local,result,1,100,100.,True)
        self.assertNotIn('无需',status['reason'])
        status=assist_status(self.assist,dict(busy=False),self.local,result,1,100,100.,False)
        self.assertIn('前视必须经 Qwen 确认',status['reason'])


class FrontServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.now=100.
        self.s=PersonService(None,self.temp.name,clock=lambda:self.now,front_factory=Mock())
        self.s.source='front_native';self.s.phase='running';self.s.identity_enabled=True
        buf=io.BytesIO();Image.new('RGB',(320,320),'gray').save(buf,format='JPEG')
        self.jpeg=buf.getvalue()
        self.s.enrollment.target=dict(id='guest',label='Guest',updated_at=1.,views={
            'front':dict(jpeg64=base64.b64encode(self.jpeg).decode('ascii'))})
        self.qstate=dict(enabled=True,automatic=True,busy=False,job=None)
        self.s.qwen=Mock(revision=0)
        self.s.qwen.status.side_effect=lambda binding:self.qstate
        self.s.qwen.start.return_value=dict(job=dict(id='front-job'))
        self.c=dict(id=1,box=[10,10,100,250],feature=[1.,0.],confidence=.9,
                    bearing_deg=0.,distance_m=2.)
        self.process(100.)
        self.s.escort.start(dict(waypoint_id='w'),self.s.status())
        self.process(100.01)  # The new escort session starts a new review binding.

    def process(self,t,extra=None,candidates=None):
        self.now=t
        frame=dict(source=self.s.source,frame_id='frame-'+str(t),request_ms=20.,_received=t,
                   _jpeg=self.jpeg,depth_available=self.s.source=='depth',detections=[dict(self.c)],
                   identity=dict(state='matched',target_detection_id=1,similarity=.99))
        frame.update(extra or {})
        with self.s.lock:
            self.s._assist_frame(frame,[self.c] if candidates is None else candidates)
            self.s.frames.append(frame)
        return frame

    def test_front_cannot_handoff_until_bound_qwen_pass_then_logs_acceptance(self):
        self.assertIsNone(self.s._auto_handoff_ticket())
        for t in (100.5,101.,101.5,102.,102.5,103.01):self.process(t)
        self.s.qwen.start.assert_called_once()
        args=self.s.qwen.start.call_args.args
        context=args[3]
        self.assertEqual(context.source,'front_native')
        for verdict in ('uncertain','inconsistent'):
            self.qstate['job']=dict(id='front-job',state='done',result=dict(
                verdict=verdict,context=vars(context).copy()))
            self.process(self.now+.1)
            self.assertIsNone(self.s._auto_handoff_ticket())
        # A later positive result must belong to a new actual submitted request.
        self.process(111.)  # Expire old association, then build a fresh candidate.
        for t in (111.1,111.6,112.1,112.6,113.1,113.6,114.2):self.process(t)
        self.assertEqual(self.s.qwen.start.call_count,2)
        context=self.s.qwen.start.call_args.args[3]
        self.qstate['job']=dict(id='front-job',state='done',result=dict(
            verdict='consistent',context=vars(context).copy()))
        frame=self.process(114.3)
        self.assertEqual(frame['identity']['confirmed_by'],'qwen_local_track')
        self.assertIsNotNone(self.s._auto_handoff_ticket())
        rows=[json.loads(x) for x in (Path(self.temp.name)/'identity_events.jsonl').read_text().splitlines()]
        accepted=[x for x in rows if x['event']=='front_handoff_accepted']
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]['qwen_job'],'front-job')
        self.assertEqual(accepted[0]['frame_id'],frame['frame_id'])

    def test_front_with_automatic_review_disabled_does_not_handoff(self):
        self.qstate['automatic']=False
        self.process(100.7)
        self.assertIsNone(self.s._auto_handoff_ticket())
        self.s.qwen.start.assert_not_called()

    def test_rear_local_and_onboard_paths_are_unchanged(self):
        self.s.source='depth';self.s.identity_epoch+=1
        frame=self.process(100.7)
        self.assertEqual(frame['identity']['confirmed_by'],'local')
        self.s.qwen.start.assert_not_called()
        self.c['track_token']='approved'
        frame=self.process(100.9,dict(onboard_guest=dict(approved_track='approved',target_key=['guest',1.])))
        self.assertEqual(frame['identity']['confirmed_by'],'onboard_track')
        self.assertEqual(frame['identity']['state'],'matched')
        self.s.qwen.start.assert_not_called()


if __name__=='__main__':unittest.main()
