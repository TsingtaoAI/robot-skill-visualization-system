import unittest
from .identity_assist import IdentityAssist
from .identity_diagnostics import assist_status


class FrontDwellTests(unittest.TestCase):
    def setUp(self):
        self.a=IdentityAssist()
        self.c=dict(id=1,box=[10,10,100,250],feature=[1.,0.])
        self.local=dict(state='matched',target_detection_id=1)

    def step(self,t,crop=True,**kw):
        return self.a.update([self.c] if crop else [],self.local,'front',t,
            enabled=True,require_review=True,observations=[self.c],**kw)

    def test_trigger_at_three_seconds_even_with_local_match(self):
        for t in (100.,100.5,101.,101.5,102.,102.5,102.99):
            result,request=self.step(t)
            self.assertIsNone(request)
            self.assertNotEqual(result['state'],'matched')
        self.assertEqual(self.step(103.)[1],self.c)

    def test_uncroppable_frame_restarts_continuous_crop_timer(self):
        for t in (100.,100.5,101.,101.5,102.):self.step(t)
        self.step(102.5,crop=False)
        for t in (103.,103.5,104.,104.5,105.,105.5):
            self.assertIsNone(self.step(t)[1])
        self.assertIsNotNone(self.step(106.)[1])

    def test_transport_gap_does_not_count_as_visible_time(self):
        self.step(100.);self.step(100.5)
        for t in (102.,102.5,103.,103.5,104.,104.5):
            self.assertIsNone(self.step(t)[1])
        self.assertIsNotNone(self.step(105.)[1])

    def test_retry_every_three_seconds_without_three_attempt_cap(self):
        pending=None;submissions=[]
        for n in range(35):
            t=100.+n*.5
            job=None if pending is None else dict(id=pending,state='done',result=dict(
                verdict='uncertain',context={'frame':pending}))
            result,request=self.step(t,job=job)
            self.assertNotEqual(result['state'],'matched')
            if request:
                pending='job-'+str(t);submissions.append(t)
                self.a.submitted(dict(id=pending),{'frame':pending},t)
        self.assertEqual(submissions,[103.,106.,109.,112.,115.])

    def test_pending_job_is_not_duplicated(self):
        for n in range(7):self.step(100.+n*.5)
        self.a.submitted(dict(id='pending'),{},103.)
        for n in range(1,15):
            self.assertIsNone(self.step(103.+n*.5,job=dict(id='pending',state='running'))[1])

    def test_new_candidate_has_no_old_ten_second_cooldown(self):
        self.a.next_request=120.
        for n in range(6):self.assertIsNone(self.step(100.+n*.5)[1])
        self.assertIsNotNone(self.step(103.)[1])

    def test_front_countdown_and_rear_retry_policy(self):
        identity,_=self.step(100.)
        reason=assist_status(self.a,{},self.local,identity,1,10,100.,True)['reason']
        self.assertIn('剩余 3.0 秒',reason)
        a=IdentityAssist();local=dict(state='searching')
        for t in (100.,100.3,100.7):_,request=a.update([self.c],local,'rear',t,enabled=True)
        self.assertIsNotNone(request)
        a.submitted(dict(id='rear'),{},100.7)
        self.assertEqual(a.next_request,103.7)


if __name__=='__main__':unittest.main()
