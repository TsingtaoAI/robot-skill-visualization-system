import json
import unittest
from types import SimpleNamespace
from .nav_recovery import ControllerRecovery
from .test_scene_recovery import completed,Handle

class RecoveryTimeBudgetTests(unittest.TestCase):
    def test_five_rejections_then_sixth_attempt_can_resume(self):
        calls=[];follow=[]
        def plan():
            calls.append('plan')
            if len(calls)<=5:return completed(SimpleNamespace(accepted=False))
            return completed(Handle(SimpleNamespace(status=4,result=SimpleNamespace(path='detour'))))
        r=ControllerRecovery(plan,lambda p:dict(path=p),lambda p:follow.append(p) or completed(Handle(None)))
        r.begin('blocked',100.,100.)
        outcome={}
        for n in range(1,100):
            outcome=r.step(100.+n*.2,100.+n*.2)
            self.assertNotIn('error',outcome)
            if outcome.get('resumed'):break
        self.assertTrue(outcome.get('resumed'))
        self.assertEqual(r.attempts,6)
        self.assertEqual(follow,['detour'])
        self.assertIsNone(json.loads(json.dumps(r.status(119.)))['max_attempts'])

    def test_repeated_failures_still_exhaust_twenty_second_budget(self):
        calls=[]
        r=ControllerRecovery(lambda:calls.append('plan') or completed(SimpleNamespace(accepted=False)),lambda p:p,lambda p:p)
        r.begin('blocked',100.,100.)
        for n in range(1,102):
            result=r.step(100.+n*.2,100.+n*.2)
            if result.get('error'):break
        self.assertGreater(r.attempts,3)
        self.assertIn('20 秒',result['error'])
        self.assertFalse(r.active)
        before=len(calls);self.assertEqual(r.step(121.,121.),{})
        self.assertEqual(len(calls),before)

    def test_begin_cannot_reset_accumulated_time_budget(self):
        r=ControllerRecovery(lambda:None,lambda p:p,lambda p:p)
        for n in range(10):self.assertNotIn('error',r.begin('retry',100.+n*2.,100.))
        self.assertIn('error',r.begin('retry',120.,120.))
        self.assertEqual(r.attempts,10)

    def test_cancel_after_many_retries_never_resumes(self):
        calls=[];r=ControllerRecovery(lambda:calls.append('plan'),lambda p:p,lambda p:p)
        for n in range(6):r.begin('retry',100.+n,100.+n)
        r.cancel()
        self.assertEqual(r.step(107.,107.),{})
        self.assertEqual(calls,[])

    def test_explicit_custom_limit_remains_supported(self):
        r=ControllerRecovery(lambda:None,lambda p:p,lambda p:p,max_attempts=2)
        r.begin('retry',100.,100.);r.begin('retry',101.,101.)
        self.assertIn('error',r.begin('retry',102.,102.))
