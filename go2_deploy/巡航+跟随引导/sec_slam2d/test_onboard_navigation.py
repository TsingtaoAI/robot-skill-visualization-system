"""Fault injection into the runtime checks, without ROS or motor clients."""
import ast
import time
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
from .nav_execution import execution_for, execution_heartbeat
from .nav_network_recovery import NetworkPause, update_network_pause


class OnboardNavigationTests(unittest.TestCase):
    def setUp(self):
        self.run = 'a'*32
        self.m = NS(run_id=self.run, state={'execution':execution_for(self.run),
            'state':'moving','motion_enabled':True}, root=Path('/unused'),
            body={'wall_time':time.time(),'ready':True,'blocked_runs':[]},
            network_pause=NetworkPause(), plan={'goal':{'name':'waypoint'}})
        self.lease = {'run_id':self.run,'monotonic':time.monotonic()-600,'ttl':3}
        self.quality = Mock(return_value=None)
        tree=ast.parse(Path(__file__).with_name('nav_runtime.py').read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='active_error')
        env=dict(mission=self.m,quality=self.quality,read=lambda _:self.lease,
                 execution_heartbeat=execution_heartbeat,time=time)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<runtime checks>','exec'),env)
        self.check=env['active_error']

    def test_expired_or_missing_remote_lease_never_pauses_local_run(self):
        for lease in [self.lease,{},[],dict(monotonic='invalid'),dict(run_id='old',monotonic=time.monotonic())]:
            self.lease=lease
            self.assertIsNone(self.check())
            self.assertFalse(self.m.state['heartbeat']['remote_link']['valid'])
            stop=Mock()
            self.assertFalse(update_network_pause(self.m,time.monotonic(),None,
                self.m.state['heartbeat'],True,None,stop))
            stop.assert_not_called();self.assertEqual(self.m.network_pause.count,0)
            self.assertEqual(self.m.run_id,self.run)

    def test_local_sensor_body_and_manual_takeover_still_stop(self):
        self.quality.return_value='雷达未更新'
        self.assertEqual(self.check(),'雷达未更新')
        self.quality.return_value=None
        self.m.body.update(ready=False,inhibit='遥控器接管')
        self.assertEqual(self.check(),'遥控器接管')
        self.m.body.update(ready=True,wall_time=time.time()-5)
        self.assertEqual(self.check(),'遥控器接管')
        self.m.body.update(wall_time=time.time(),blocked_runs=[self.run],last_stop={'reason':'速度指令超时'})
        self.assertIn('速度指令超时',self.check())

    def test_local_ownership_cannot_authorize_another_or_restarted_run(self):
        for run in [None,'b'*32]:
            self.assertFalse(execution_heartbeat(self.m.state['execution'],run,{})['valid'])
        self.assertFalse(execution_heartbeat(None,self.run,{})['valid'])

    def test_remote_guest_permit_is_not_disabled(self):
        guest=dict(run_id=self.run,guidance_id='c'*32,requires_guest=True)
        self.m.state['execution']=execution_for(self.run,guest)
        self.assertEqual(self.m.state['execution']['owner'],'remote_guest')
        self.assertIn('心跳',self.check())

    def test_waiting_turn_and_locally_observed_guest_have_local_ownership(self):
        for guest in [dict(run_id=self.run,requires_guest=False),
                      dict(run_id=self.run,requires_guest=True,onboard_guest={'session':'camera'})]:
            e=execution_for(self.run,guest)
            self.assertTrue(execution_heartbeat(e,self.run,{})['valid'])

    def test_remote_reconnect_does_not_start_or_replace_task(self):
        owner=self.m.state['execution'].copy()
        self.check()
        self.lease=dict(run_id=self.run,monotonic=time.monotonic(),ttl=3)
        self.assertIsNone(self.check())
        self.assertTrue(self.m.state['heartbeat']['remote_link']['valid'])
        self.assertEqual(self.m.state['execution'],owner)
        self.assertEqual(self.m.run_id,self.run)

    def test_explicit_stop_revokes_ownership_and_writes_local_stop(self):
        import json
        from .mission_context import MissionContext
        from .mission_transitions import stop
        with tempfile.TemporaryDirectory() as d:
            m=MissionContext(root=Path(d),drive_path=Path(d)/'drive.json',
                run_id=self.run,state={'execution':execution_for(self.run),'motion_enabled':True},
                local={},body={},event=Mock(),cancel_preview=Mock(),
                localization_pause=Mock(),tracking_monitor=Mock(),motion_progress=Mock(),
                endpoint_review=Mock(),correction_review=Mock())
            stop(m,'已停止导航')
            self.assertEqual(json.loads(m.drive_path.read_text())['kind'],'stop')
            self.assertFalse(m.state['motion_enabled']);self.assertIsNone(m.run_id)
            self.assertNotIn('execution',m.state)
            self.assertFalse(execution_heartbeat(m.state.get('execution'),self.run,{})['valid'])


if __name__=='__main__':unittest.main()
