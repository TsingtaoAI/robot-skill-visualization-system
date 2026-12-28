import math
import os
import tempfile
import unittest
import io
import json
from unittest.mock import patch, Mock
from pathlib import Path
from sec_person.identity_assist import IdentityAssist
from sec_person.service import PersonService
from sec_follow.turn import TurnProgress
from sec_follow import turn


class AssistTests(unittest.TestCase):
    def setUp(self):
        self.a=IdentityAssist()
        self.c=dict(id=1,box=[10,10,100,250],feature=[1.,0.])
        self.local=dict(state='searching',target_detection_id=None,scores=[])

    def update(self,t,c=None,binding='session',job=None,enabled=True):
        return self.a.update([self.c] if c is None else c,self.local,binding,t,job,enabled)

    def pending(self):
        for t in (0.,.3,.7): result,req=self.update(t)
        self.assertIsNotNone(req)
        self.a.submitted(dict(id='job'),{'frame_id':'old'},.7)

    def done(self,verdict='consistent'):
        return dict(id='job',state='done',result=dict(verdict=verdict,context={'frame_id':'old'}))

    def test_fresh_track_uses_current_detection_not_submitted_id(self):
        self.pending();self.c=dict(self.c,id=20)
        result,_=self.update(1.,job=self.done())
        self.assertEqual((result['state'],result['target_detection_id']),('matched',20))
        self.assertEqual(result['confirmed_by'],'qwen_local_track')

    def test_empty_frame_or_long_gap_invalidates_approval_in_flight(self):
        for lost in (True,False):
            self.setUp();self.pending()
            if lost:self.update(.9,c=[])
            r,_=self.update(1.1 if lost else 2.8,job=self.done())
            self.assertNotEqual(r['state'],'matched')

    def test_ambiguous_boxes_revoke_pending_approval(self):
        self.pending()
        r,_=self.update(1.,c=[self.c,dict(self.c,id=2)],job=self.done())
        self.assertNotEqual(r['state'],'matched')

    def test_feature_jump_withholds_fresh_onboard_permission(self):
        from .onboard_tracking import OnboardTracker
        t=OnboardTracker()
        person=dict(self.c,embedding=[1.,0.],distance_m=2.,bearing_deg=0.)
        boxes,_=t.update([person],1,0.,0.)
        self.assertTrue(t.approve(t.session,boxes[0]['track_token'],['target',1],.1))
        _,e=t.update([dict(person,embedding=[0.,1.])],2,.2,.2)
        self.assertLessEqual(e['valid_until'],.2)

    def test_rejected_wrong_or_expired_cloud_reply_cannot_accept(self):
        for kind in ('inconsistent','uncertain','wrong','late'):
            self.setUp();self.pending();j=self.done(kind)
            if kind=='wrong':j=self.done();j['result']['context']={'frame_id':'another'}
            if kind=='late':
                for n in range(1,68):self.update(.7+n*.3)
                j=self.done()
            r,_=self.update(21. if kind=='late' else 1.,job=j)
            self.assertNotEqual(r['state'],'matched')

    def test_disable_revokes_and_reenabled_retries_at_three_seconds(self):
        self.pending(); self.update(1.,job=self.done())
        r,req=self.update(1.2,enabled=False)
        self.assertNotEqual(r['state'],'matched'); self.assertIsNone(req)
        for n in range(8):self.assertIsNone(self.update(1.3+n*.3)[1])
        self.assertIsNotNone(self.update(3.71)[1])

    def test_continuous_visibility_holds_identity_but_loss_removes_match(self):
        self.pending();self.update(1.,job=self.done())
        for n in range(1,90):
            r,req=self.update(1+n*.3)
            self.assertEqual(r['state'],'matched');self.assertIsNone(req)
        self.assertNotEqual(self.update(27.8,c=[])[0]['state'],'matched')
        self.assertNotEqual(self.update(30.)[0]['state'],'matched')
        self.assertEqual(self.local['state'],'searching')

    def historical_loss_reentry_and_gap_invalidate_cloud_reply(self):
        for lost in (True,False):
            self.setUp();self.pending()
            if lost:self.update(.9,c=[])
            r,_=self.update(1.1 if lost else 2.,job=self.done())
            self.assertNotEqual(r['state'],'matched')

    def test_epoch_camera_target_config_session_change(self):
        self.pending();r,_=self.update(1.,binding='different',job=self.done())
        self.assertNotEqual(r['state'],'matched')

    def historical_crowd_and_feature_jump_revoke(self):
        for candidates in ([self.c,dict(self.c,id=2)], [dict(self.c,feature=[0.,1.])]):
            self.setUp();self.pending();r,_=self.update(1.,c=candidates,job=self.done())
            self.assertNotEqual(r['state'],'matched')

    def historical_negative_uncertain_wrong_context_or_late_cannot_accept(self):
        for kind in ('inconsistent','uncertain','wrong','late'):
            self.setUp();self.pending();j=self.done(kind)
            if kind=='wrong':j=self.done();j['result']['context']={'frame_id':'another'}
            if kind=='late':
                for n in range(1,45):self.update(.7+n*.3)
                j=self.done()
            r,_=self.update(14.3 if kind=='late' else 1.,job=j)
            self.assertNotEqual(r['state'],'matched')

    def historical_disable_revoke_and_no_repeated_per_frame_requests(self):
        self.pending();self.update(1.,job=self.done())
        r,req=self.update(1.2,enabled=False)
        self.assertNotEqual(r['state'],'matched');self.assertIsNone(req)
        for n in range(10):self.assertIsNone(self.update(1.3+n*.3)[1])

    def historical_lease_expires_and_does_not_modify_local_result(self):
        self.pending();self.update(1.,job=self.done())
        for n in range(1,90):r,_=self.update(1+n*.3)
        self.assertNotEqual(r['state'],'matched')
        self.assertEqual(self.local['state'],'searching')

    def test_no_implicit_motion_factory_or_turn_arming(self):
        with tempfile.TemporaryDirectory() as root:
            service=PersonService(None,Path(root))
            self.assertIsNone(service.turn_factory)
            self.assertFalse(service.turn_requested)
            self.assertFalse(service.status()['motion_enabled'])


class TurnTests(unittest.TestCase):
    def body(self,yaw,x=0):return dict(sport=dict(rpy=[0.,0.,yaw],position=[x,0.,0.]))

    def test_wraparound_and_yaw_only_bounded_completion(self):
        p=TurnProgress(.4)
        for n in range(32):
            angle=3.+n*.1
            value=p.step(self.body(math.atan2(math.sin(angle),math.cos(angle))))
            self.assertGreaterEqual(value,0);self.assertLessEqual(value,.4)
        self.assertEqual(value,0)
        self.assertAlmostEqual(p.total,3.1)

    def test_jump_drift_reverse_and_nan_fail(self):
        for body in (self.body(1.),self.body(.1,.31),self.body(-.2),self.body(float('nan'))):
            p=TurnProgress(.4);p.step(self.body(0.))
            with self.assertRaises(ValueError):p.step(body)

    def test_navigation_rate_respected_and_decelerates_near_goal(self):
        p=TurnProgress(1.)
        self.assertEqual(p.step(self.body(0.)),1.)
        for n in range(1,31):value=p.step(self.body(n*.1))
        self.assertEqual(value,.4)
        for invalid in (None,True,0.,.2,1.3,float('nan')):
            with self.assertRaises(ValueError):TurnProgress(invalid)

    def simulate(self, fault=None):
        """Robot-local supervisor with a fake gate, real command files, no SDK."""
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'turn';now=[10.];yaw=[0.];lease=[None];commands=[]
            gate=Mock();gate.poll.return_value=0 if fault=='occupied' else None
            class Thread:
                def __init__(self,target,**kw):
                    cells=dict(zip(target.__code__.co_freevars,[c.cell_contents for c in target.__closure__]))
                    lease[0]=cells['lease']
                def start(self):pass
            def sleep(dt):
                now[0]+=dt
                if fault!='lease' or now[0]<11:lease[0][0]=now[0]
                path=root/'drive.json'
                command=json.loads(path.read_text()) if path.exists() else {}
                if command.get('kind')=='move':
                    commands.append(command)
                    if fault!='stuck':yaw[0]+=command['velocity'][2]*dt
                if fault=='stale' and now[0]>11:return
                ready=not(fault=='remote' and now[0]>11)
                body=dict(wall_time=now[0],ready=ready,inhibit='遥控器已接管',blocked_runs=[],
                          sport=dict(rpy=[0.,0.,math.atan2(math.sin(yaw[0]),math.cos(yaw[0]))],
                                     position=[0.,0.,0.],velocity=[0.,0.,0.],yaw_speed=0.))
                (root/'body.json').write_text(json.dumps(body))
            out=io.StringIO()
            with patch('subprocess.Popen',return_value=gate),patch('threading.Thread',Thread),\
                 patch('time.monotonic',side_effect=lambda:now[0]),patch('time.sleep',side_effect=sleep),\
                 patch('signal.signal'),patch('sys.stdout',out):
                turn.main(root,angular_rps=.4)
            result=json.loads(out.getvalue().splitlines()[-1])
            self.assertTrue((root/'STOP_GATE').exists())
            self.assertEqual(json.loads((root/'drive.json').read_text())['kind'],'stop')
            for c in commands:
                self.assertEqual(c['velocity'][:2],[0.,0.]);self.assertLessEqual(c['velocity'][2],.4)
            return result,commands

    @unittest.skipUnless(os.name == 'posix', 'Robot supervisor uses Linux files and process APIs')
    def test_supervisor_stops_on_completion_and_has_no_translation(self):
        result,commands=self.simulate()
        self.assertEqual(result['state'],'done');self.assertTrue(commands)
        self.assertGreater(result['degrees'],176)

    @unittest.skipUnless(os.name == 'posix', 'Robot supervisor uses Linux files and process APIs')
    def test_supervisor_lease_remote_stale_timeout_and_lock_conflict(self):
        for fault in ('lease','remote','stale','stuck','occupied'):
            with self.subTest(fault=fault):
                result,commands=self.simulate(fault)
                self.assertEqual(result['state'],'failed')
                if fault=='occupied':self.assertFalse(commands)


if __name__=='__main__':unittest.main()
