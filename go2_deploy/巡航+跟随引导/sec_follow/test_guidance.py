import copy
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from sec_follow.guidance import Guidance, evidence
from sec_slam2d.nav_guidance import permitted, gate_allowed, update

GID = 'a' * 32


class PermitTests(unittest.TestCase):
    def setUp(self):
        self.contract = dict(run_id='run', guidance_id=GID, created=100.)
        self.lease = dict(run_id='run', guidance_id=GID, guidance_until=100.3)

    def test_waiting_and_turn_use_normal_lease_without_guest_requirement(self):
        contract=dict(self.contract,requires_guest=False)
        self.assertTrue(permitted(contract,{},'run',100.))
        self.assertFalse(permitted(contract,{},'other',100.))
        self.assertFalse(permitted(dict(contract,guidance_id='invalid'),{},'run',100.))
        # Missing or non-boolean flags never disable guest proof.
        for flag in (None,0,'false',True):
            self.assertFalse(permitted(dict(self.contract,requires_guest=flag),{},'run',100.))

    def test_deadline_and_binding(self):
        self.assertTrue(permitted(self.contract, self.lease, 'run', 100.1))
        for change in [dict(run_id='old'), dict(guidance_id='b'*32), dict(guidance_until=100.),
                       dict(guidance_until=float('nan')), dict(guidance_until=True),
                       dict(guidance_until=110.)]:
            self.assertFalse(permitted(self.contract, dict(self.lease, **change), 'run', 100.))
        self.assertFalse(permitted(self.contract, self.lease, 'other', 100.))

    def test_gate_optional_but_fail_closed_for_guided_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            self.assertTrue(gate_allowed(p, 'ordinary', 100.))
            (p/'guidance_run.json').write_text(json.dumps(self.contract))
            self.assertTrue(gate_allowed(p, 'ordinary', 100.))
            self.assertFalse(gate_allowed(p, 'run', 100.))
            (p/'lease.json').write_text(json.dumps(self.lease))
            self.assertTrue(gate_allowed(p, 'run', 100.))
            self.assertFalse(gate_allowed(p, 'run', 100.31))
            (p/'lease.json').write_text('{')
            self.assertFalse(gate_allowed(p, 'run', 100.))
            (p/'guidance_run.json').write_text('{')
            self.assertFalse(gate_allowed(p, 'run', 100.))

    def test_robot_arms_without_motion_then_loss_uses_stop_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            m=SimpleNamespace(root=p,drive_path=p/'drive.json',run_id='run',
                              guidance_contract=self.contract,guidance_armed=False,
                              state=dict(motion_enabled=True))
            stop=Mock()
            self.assertTrue(update(m,100.1,stop))
            self.assertEqual(json.loads(m.drive_path.read_text())['kind'],'stop')
            stop.assert_not_called()
            (p/'lease.json').write_text(json.dumps(self.lease))
            self.assertFalse(update(m,100.2,stop))
            self.assertTrue(m.guidance_armed)
            self.assertTrue(update(m,100.31,stop))
            self.assertEqual(stop.call_args.args[1],'guidance_wait')

    def test_no_first_permit_never_moves(self):
        with tempfile.TemporaryDirectory() as tmp:
            m=SimpleNamespace(root=Path(tmp),drive_path=Path(tmp)/'drive.json',run_id='run',
                              guidance_contract=self.contract,guidance_armed=False,
                              state=dict(motion_enabled=True))
            stop=Mock();self.assertTrue(update(m,104.01,stop));stop.assert_called_once()

    def test_normal_navigation_and_manual_stop_are_untouched(self):
        stop=Mock()
        self.assertFalse(update(SimpleNamespace(state={'motion_enabled':True}),100.,stop))
        self.assertFalse(update(SimpleNamespace(state={'motion_enabled':False},guidance_contract=self.contract),100.,stop))
        stop.assert_not_called()


def person_state():
    return dict(source='depth',motion_enabled=False,
                escort_preview=dict(enabled=True,session_id='escort',handed_off=True,
                    phase='eligible',valid_for_ms=250.,destination=dict(map_id='map',waypoint_id='goal',revision=1)))


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.p = person_state()
        self.person = SimpleNamespace(status=lambda:copy.deepcopy(self.p), destinations=SimpleNamespace(resolve=lambda p:p))
        self.nav = dict(current=dict(id='session',active=True,map_id='map'),status_evidence=dict(freshness='fresh'),
                        motion_enabled=False,run_id=None,guidance_contract_revision='guest_permit_v1', reception_contract_revision='nav2_reception_v2',
                        speed_settings=dict(revision=1))
        self.calls=[]
        def console(path, body=None, timeout=2):
            self.calls.append((path,body))
            if path=='status':return copy.deepcopy(self.nav)
            if path=='plan':return dict(id='plan')
            if path=='start':return dict(run_id='run',session_id='session')
            return dict(ok=True)
        self.console=console
        self.g=Guidance(self.person,self.console)
        self.addCleanup(self.g.close)

    def test_next_destination_preserves_same_guest_supervision(self):
        from unittest.mock import patch
        destination=dict(map_id='map',waypoint_id='next',revision=1)
        owner=lambda:True
        with patch.object(self.g,'start_leg') as start:
            self.g.start(dict(rear_mount_confirmed=True),supervisor=owner,destination=destination)
        start.assert_called_once_with(destination,escort_id='escort',supervisor=owner)
        self.assertEqual(self.p['escort_preview']['session_id'],'escort')

    def test_background_owner_survives_page_expiry_but_not_stop_or_owner_loss(self):
        allowed=[True]
        self.g.start(dict(rear_mount_confirmed=True),supervisor=lambda:allowed[0])
        self.g.job.join(1);gid=self.g.id
        self.g.last_browser=-10000.
        self.assertTrue(self.g._valid(gid))
        allowed[0]=False;self.assertFalse(self.g._valid(gid))
        allowed[0]=True;self.g.stop();self.assertFalse(self.g._valid(gid))

    def launch(self):
        result=self.g.start(dict(rear_mount_confirmed=True))
        self.g.job.join(1)
        return result

    def test_evidence_identity_source_distance_and_expiry(self):
        self.assertTrue(evidence(self.p,'escort'))
        self.assertFalse(evidence(self.p,'previous'))
        for field,value in [('phase','waiting'),('enabled',False),('handed_off',False),('valid_for_ms',0),('valid_for_ms',1001)]:
            p=person_state();p['escort_preview'][field]=value;self.assertFalse(evidence(p,'escort'))
        self.assertFalse(evidence(dict(self.p,source='front_native'),'escort'))
        self.assertFalse(evidence(dict(self.p,motion_enabled=True),'escort'))

    def test_opening_never_starts(self):
        self.g.status();self.g.touch(dict(id='anything'))
        self.assertFalse(self.calls)

    def test_only_explicit_start_creates_one_run(self):
        self.launch()
        self.assertEqual([p for p,b in self.calls][:3],['status','plan','start'])
        with self.assertRaises(ValueError):self.g.start(dict(rear_mount_confirmed=True))
        self.assertEqual(len([p for p,b in self.calls if p=='start']),1)

    def test_no_localization_or_old_runtime_does_not_start(self):
        self.nav['guidance_contract_revision']='old'
        self.launch()
        self.assertEqual([p for p,b in self.calls],['status'])
        self.assertFalse(self.g.active)

    def test_wrong_map_does_not_plan(self):
        self.nav['current']['map_id']='other'
        self.launch();self.assertEqual([p for p,b in self.calls],['status'])

    def test_existing_navigation_not_stopped_or_replaced(self):
        self.nav['motion_enabled']=True
        self.launch();self.assertEqual([p for p,b in self.calls],['status'])

    def test_stop_during_plan_prevents_late_start(self):
        entered,release=threading.Event(),threading.Event()
        def held(path,body=None,timeout=2):
            if path=='plan':entered.set();release.wait(1)
            return self.console(path,body,timeout)
        self.g.console=held
        self.g.start(dict(rear_mount_confirmed=True));self.assertTrue(entered.wait(1))
        self.g.stop();release.set();self.g.job.join(1)
        self.assertNotIn('start',[p for p,b in self.calls])

    def test_stop_during_start_reclaims_only_its_own_run(self):
        entered,release=threading.Event(),threading.Event()
        def held(path,body=None,timeout=2):
            if path=='start':entered.set();release.wait(1)
            return self.console(path,body,timeout)
        self.g.console=held
        self.g.start(dict(rear_mount_confirmed=True));self.assertTrue(entered.wait(1))
        self.g.stop();release.set();self.g.job.join(1)
        stops=[b for p,b in self.calls if p=='guidance-stop']
        self.assertEqual(stops,[dict(run_id='run',session_id='session',guidance_id=self.g.id)])
        self.assertNotIn('heartbeat',[p for p,b in self.calls])

    def test_runtime_pause_never_auto_restarts(self):
        self.launch();self.nav.update(run_id='run',state='guidance_wait',message='等待客人',motion_enabled=False)
        time.sleep(.2)
        self.assertFalse(self.g.active)
        self.assertTrue(self.g.status()['guest_hold'])
        time.sleep(.15)
        self.assertEqual(len([p for p,b in self.calls if p=='start']),1)

    def test_robot_guest_wait_overrides_previously_good_camera_evidence(self):
        self.launch()
        self.g.value['guest_hold']=False
        self.nav.update(run_id='run',state='guidance_wait',motion_enabled=False)
        deadline=time.monotonic()+1
        while self.g.active and time.monotonic()<deadline:time.sleep(.01)
        self.assertFalse(self.g.active)
        self.assertTrue(self.g.status()['guest_hold'])
        self.assertEqual(self.g.status()['navigation_state'],'guidance_wait')

    def test_slow_navigation_status_does_not_block_guest_heartbeats(self):
        self.launch()
        self.nav.update(run_id='run',state='moving',motion_enabled=True)
        deadline=time.monotonic()+1
        while not any(p=='heartbeat' and b.get('view_fresh') for p,b in self.calls) and time.monotonic()<deadline:time.sleep(.01)
        entered,release=threading.Event(),threading.Event()
        def slow(path,body=None,timeout=2):
            if path=='status':entered.set();release.wait(.7)
            return self.console(path,body,timeout)
        self.g.console=slow
        try:
            self.assertTrue(entered.wait(1))
            before=len([p for p,b in self.calls if p=='heartbeat'])
            time.sleep(.27)
            after=len([p for p,b in self.calls if p=='heartbeat'])
            self.assertGreaterEqual(after-before,2)
        finally:release.set()

    def test_old_browser_cannot_renew_new_task(self):
        self.launch();self.g.last_browser=0
        self.g.touch(dict(id='previous'))
        self.assertEqual(self.g.last_browser,0)

    def test_internal_waiting_leg_uses_supervision_before_guest_is_present(self):
        self.p['escort_preview']['enabled']=False
        self.g.start_leg(dict(map_id='map',waypoint_id='waiting',revision=1))
        self.g.job.join(1)
        self.nav.update(run_id='run',motion_enabled=True,state='moving')
        time.sleep(.15)
        heartbeats=[b for p,b in self.calls if p=='heartbeat']
        self.assertTrue(heartbeats)
        self.assertEqual(heartbeats[-1]['guidance_until'],0.)
        start=[b for p,b in self.calls if p=='start'][-1]
        self.assertIs(start['guidance_requires_guest'],False)
        self.assertEqual(heartbeats[-1]['guidance_id'],self.g.id)
        self.g.stop()
        self.assertFalse(self.g.active)


if __name__=='__main__':unittest.main()
