import unittest
from .identity_assist import IdentityAssist
from .identity_diagnostics import assist_status

class RearIntervalTests(unittest.TestCase):
    def test_three_second_retry_pending_and_existing_attempt_limit(self):
        a=IdentityAssist();c=dict(id=1,box=[10,10,100,250]);local=dict(state='searching')
        pending=None;times=[]
        for n in range(45):
            now=100.+n*.2
            job=None if pending is None else dict(id=pending,state='done',result=dict(verdict='uncertain',context={}))
            _,request=a.update([c],local,'rear',now,job,True)
            if request:
                pending=str(now);times.append(now);a.submitted(dict(id=pending),{},now)
        self.assertEqual(len(times),3)
        self.assertAlmostEqual(times[1]-times[0],3.)
        self.assertAlmostEqual(times[2]-times[1],3.)
        self.assertEqual(a.attempts,3)

    def test_pending_request_is_not_duplicated_after_three_seconds(self):
        a=IdentityAssist();c=dict(id=1,box=[10,10,100,250]);local=dict(state='searching')
        for now in (100.,100.3,100.7):_,request=a.update([c],local,'rear',now,enabled=True)
        self.assertIsNotNone(request);a.submitted(dict(id='pending'),{},100.7)
        for n in range(1,30):
            _,request=a.update([c],local,'rear',100.7+n*.2,dict(id='pending',state='running'),True)
            self.assertIsNone(request)
        reason=assist_status(a,dict(busy=True),local,local,1,20,106.,True)['reason']
        self.assertIn('等待',reason)

    def test_diagnostic_matches_three_second_interval(self):
        a=IdentityAssist();a.count=3;a.since=100.;a.next_request=103.7
        state=assist_status(a,dict(busy=False),dict(state='searching'),dict(state='searching'),1,20,102.,True)
        self.assertIn('3 秒',state['reason'])
