"""Controller recovery integration with scene-change tracking and live scans."""
import unittest
import ast
from pathlib import Path
from concurrent.futures import Future
from types import SimpleNamespace
from .test_scene_tracking import sample
from .localization_guard import TrackingMonitor, LocalizationPause
from .nav_recovery import ControllerRecovery


def completed(value):
    future = Future()
    future.set_result(value)
    return future


class Handle:
    accepted = True
    def __init__(self, result):
        self.result = result
        self.cancelled = False
    def get_result_async(self):
        return completed(self.result)
    def cancel_goal_async(self):
        self.cancelled = True


class SceneRecoveryTests(unittest.TestCase):
    def test_new_obstacle_can_replan_while_geometry_is_degraded(self):
        monitor = TrackingMonitor()
        monitor.evaluate(sample(), 0.)
        monitor.evaluate(sample(10.1,.01,False), .1)
        plan = Handle(SimpleNamespace(status=4, result=SimpleNamespace(path='detour')))
        follow = Handle(None)
        calls = []
        recovery = ControllerRecovery(lambda: completed(plan),
            lambda path: dict(path=path),
            lambda path: calls.append(path) or completed(follow))
        recovery.begin('new obstacle', .1, 10.)
        for now in (1.2,1.3,1.4,1.5):
            tracking = monitor.evaluate(sample(10.+now,.1,False),now)
            self.assertTrue(tracking['ready'])
            outcome = recovery.step(now,10.+now,allowed=tracking['ready'])
        self.assertTrue(outcome['resumed'])
        self.assertEqual(calls, ['detour'])

    def test_no_new_sensor_evidence_never_submits_a_replan(self):
        calls = []
        recovery = ControllerRecovery(lambda: calls.append('plan'),lambda p:p,lambda p:p)
        recovery.begin('blocked',0.,10.)
        for now in (1.,2.,3.):
            recovery.step(now,10.)
        self.assertEqual(calls,[])
        self.assertIn('error',recovery.step(20.,10.))

    def test_data_failure_prevents_pending_recovery_and_keeps_zero_hold(self):
        calls = []
        recovery = ControllerRecovery(lambda: calls.append('plan'),lambda p:p,lambda p:p)
        monitor = TrackingMonitor()
        pause = LocalizationPause()
        monitor.evaluate(sample(),0.)
        recovery.begin('blocked',0.,10.)
        local = sample(11.,0.,False)
        local['resume']['alignment']['sensor_ready'] = False
        tracking = monitor.evaluate(local,1.)
        decision = pause.update(tracking['reason'],11.,1.)
        self.assertTrue(decision['holding'])
        outcome = recovery.step(1.,11.,allowed=not decision['holding'])
        self.assertTrue(outcome['localization_wait'])
        self.assertEqual(calls,[])

    def test_late_controller_ack_after_stop_is_cancelled(self):
        pending = Future()
        plan = Handle(SimpleNamespace(status=4,result=SimpleNamespace(path='detour')))
        recovery = ControllerRecovery(lambda: completed(plan),lambda p:dict(path=p),lambda p:pending)
        recovery.begin('blocked',0.,10.)
        for now in (1.,1.1,1.2):
            recovery.step(now,11.)
        recovery.cancel()
        late = Handle(None)
        pending.set_result(late)
        self.assertTrue(late.cancelled)


if __name__ == '__main__':
    unittest.main()


class TerminalResultTests(unittest.TestCase):
    """Execute production FollowPath dispatch with fake IPC and action futures."""
    def run_terminal(self, mode, result_status=4, done=True):
        tree=ast.parse(Path(__file__).with_name('nav_runtime.py').read_text())
        branch=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
                    and ast.unparse(n.test)=='mission.result and mission.result.done()')
        branch.orelse=[]
        code=compile(ast.fix_missing_locations(ast.Module(body=[branch],type_ignores=[])),
                     'native_result_dispatch','exec')
        result=SimpleNamespace(done=lambda:done,result=lambda:SimpleNamespace(status=result_status))
        mission=SimpleNamespace(result=result,run_id='r',drive_path='drive',
             plan={'goal':{'name':'A'}},state=dict(tracking=dict(mode=mode)))
        calls=[];writes=[]
        transitions=SimpleNamespace(native_goal_reached=lambda m:calls.append('native'))
        exec(code,dict(mission=mission,now=5.,atomic=lambda *a:writes.append(a),
             mission_transitions=transitions,stop=lambda *a:calls.append('stop'),
             recoverable_controller_failure=lambda *a:False))
        return calls,writes

    def test_native_success_is_not_held_by_quality_diagnostics(self):
        for mode in ('normal','caution'):
            calls,writes=self.run_terminal(mode)
            self.assertEqual(calls,['native'])
            self.assertEqual(writes[0][1]['velocity'],[0.,0.,0.])

    def test_cancelled_or_pending_result_is_never_arrival(self):
        self.assertEqual(self.run_terminal('normal',5)[0],['stop'])
        self.assertEqual(self.run_terminal('normal',4,False)[0],[])


class LinkSuspensionTests(unittest.TestCase):
    def make_recovery(self):
        pending = Future()
        plan = Handle(SimpleNamespace(status=4, result=SimpleNamespace(path='detour')))
        recovery = ControllerRecovery(lambda: completed(plan), lambda p: dict(path=p), lambda p: pending)
        recovery.begin('blocked', 100., 10.)
        return recovery, pending

    def test_pending_follow_is_cancelled_and_completion_precedes_resume(self):
        recovery, pending = self.make_recovery()
        for now in (101., 101.1, 101.2): recovery.step(now, 11.)
        self.assertEqual(recovery.stage, 'follow_ack')
        settled = recovery.suspend_for_link(101.3)
        self.assertFalse(recovery.active)
        self.assertFalse(settled())
        result = Future()
        late = Handle(None)
        late.get_result_async = lambda: result
        pending.set_result(late)
        self.assertTrue(late.cancelled)
        self.assertFalse(settled())  # A cancellation request is not completion.
        result.set_result(SimpleNamespace(status=5))
        self.assertTrue(settled())

    def test_link_wait_preserves_spent_budget_without_double_charging_attempt(self):
        recovery, _ = self.make_recovery()
        self.assertTrue(recovery.suspend_for_link(100.5)())
        self.assertAlmostEqual(recovery.spent, .5)
        self.assertEqual(recovery.attempts, 0)
        recovery.suspend_for_link(110.)  # Repeated cancel cannot refund twice.
        self.assertAlmostEqual(recovery.spent, .5)
        recovery.begin('link restored', 140., 20.)
        self.assertEqual(recovery.attempts, 1)
        self.assertAlmostEqual(recovery.status(140.)['elapsed_s'], .5)
        self.assertIn('error', recovery.step(159.5, 21.))

    def test_plan_ack_and_result_are_cancelled_and_settled(self):
        for stage in ('plan_ack', 'plan_result'):
            with self.subTest(stage=stage):
                recovery, _ = self.make_recovery()
                recovery.step(101., 11.)
                if stage == 'plan_result': recovery.step(101.1, 11.)
                self.assertEqual(recovery.stage, stage)
                self.assertTrue(recovery.suspend_for_link(101.2)())
                self.assertFalse(recovery.active)

    def test_cancel_failure_does_not_declare_old_follow_finished(self):
        recovery, pending = self.make_recovery()
        for now in (101., 101.1, 101.2): recovery.step(now, 11.)
        settled = recovery.suspend_for_link(101.3)
        late = Handle(None)
        result = Future()
        late.get_result_async = lambda: result
        def failed_cancel(): raise RuntimeError('transport unavailable')
        late.cancel_goal_async = failed_cancel
        pending.set_result(late)
        self.assertFalse(settled())
