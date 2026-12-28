"""Offline terminal-stage evidence regressions, including the captured failure."""
import ast
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .localization_guard import TerminalEvidenceMonitor, tracking_status
from .nav_arrival import ArrivalCheck
from .test_scene_tracking import sample
from sec_inspection import test_terminal_heading as fixtures


def local(t):
    value=sample(10.+t,0.,False)
    value['resume']['alignment']['tracking_structure']=dict(
        ready=True,retained_points=94,matched_points=90,ratio=90/94,
        support_sectors=4,minor_spread_m=1.279,median_m=0.)
    value['resume']['alignment']['translation_constraint']=fixtures.well_constrained_alignment()['translation_constraint']
    for direction in value['resume']['alignment']['translation_constraint']['directions']:
        direction['fit_loss']=.01
    return value


class TerminalEvidenceTests(unittest.TestCase):
    def test_heading_and_arrival_share_tracking_quality_without_score_wait(self):
        monitor=TerminalEvidenceMonitor()
        for t in (0.,.5,1.1,30.):
            value=local(t)
            value['resume']['alignment'].update(score_fresh=False,score_scan_stamp=1.,tracking_structure={'ready':False})
            before=copy.deepcopy(value)
            result=monitor.evaluate(value,t)
            self.assertTrue(result['ready'])
            self.assertEqual(result['ready'],tracking_status(value)['ready'])
            self.assertEqual(result['evidence_source'],'shared_tracking_quality')
            self.assertEqual(value,before)

    def test_sensor_and_amcl_failures_are_not_bypassed(self):
        for kind in ('sensor','amcl','nan'):
            value=local(1.)
            if kind=='sensor':value['resume']['alignment']['sensor_ready']=False
            if kind=='amcl':value['localization']['fresh']=False
            if kind=='particles':value['localization']['particles']['fraction']=.7
            if kind=='nan':value['map_pose'][2]=float('nan')
            self.assertFalse(TerminalEvidenceMonitor().evaluate(value,1.)['ready'],kind)

    def test_captured_terminal_geometry_failure_is_diagnostic_without_pose_rewrite(self):
        fixture=json.loads(Path(__file__).with_name('terminal_stop_fixture.json').read_text())
        value=dict(pose=fixture['odom_pose'],map_pose=fixture['map_pose'],
                   localization=fixture['localization'],resume=dict(alignment=fixture['alignment']))
        before=copy.deepcopy(value)
        result=TerminalEvidenceMonitor().evaluate(value,0.)
        self.assertTrue(result['ready'],result)
        self.assertEqual(value,before)

    def test_heading_correction_does_not_restart_spin(self):
        case=fixtures.TerminalHeadingChecks();task=case.setup_task();case.launch(task)
        case.local.update(map_pose=[.268645,0.,math.radians(-20)],pose=[0.,0.,math.radians(-10)])
        task.receive_velocity([0.,0.,-.4],1.)
        result=case.fresh_review_step(task,1.)
        self.assertNotIn('error',result)
        self.assertFalse(case.handle.cancelled)
        self.assertEqual(task.review_count,0)
        self.assertEqual(len(case.sent),1)

    def test_final_arrival_still_checks_heading_and_standstill(self):
        for heading,moving,expected in ((0.,False,True),(.6,False,False),(0.,True,False)):
            value=local(0.)
            with patch('time.time',return_value=100.),patch('time.monotonic',return_value=0.):
                arrival=ArrivalCheck(dict(x=0.,y=0.,yaw=0.,name='test'),value)
            result=None
            for t in (0.1,.6,1.2,1.8,2.4,3.,3.6,4.2):
                value=local(t);value.update(map_pose=[0.,0.,heading],wall_time=101.)
                quality=arrival.evidence_monitor.evaluate(value,t)
                body=dict(wall_time=100.,sport=dict(velocity=[.2 if moving else 0.,0.],yaw_speed=0.))
                with patch('time.time',return_value=100.):
                    result=arrival.update(value,body,quality['reason'],now=t)
                if result:break
            self.assertIsNotNone(result)
            self.assertEqual(result['arrived'],expected)

    def test_runtime_routes_both_terminal_stages_through_evidence(self):
        tree=ast.parse(Path(__file__).with_name('nav_runtime.py').read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)
               and isinstance(n.func,ast.Name) and n.func.id=='terminal_quality']
        self.assertEqual({n.args[1].value for n in calls},{'heading','arrival'})
        owners={ast.dump(n.args[0]) for n in calls}
        self.assertEqual(owners,{ast.dump(ast.parse(v,mode='eval').body) for v in
            ('mission.terminal_spin.evidence_monitor','mission.arrival.evidence_monitor')})


if __name__=='__main__':
    unittest.main()
