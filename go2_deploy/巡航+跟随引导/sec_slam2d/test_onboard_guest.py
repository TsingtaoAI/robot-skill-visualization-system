import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
from .onboard_guest import update,check,validate_start,local_contract
from .nav_recovery import ControllerRecovery
from .mission_context import MissionContext
from .mission_transitions import stop


class PauseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.now=100.
        self.binding=dict(session='stream',target_key=['target',1])
        self.m=MissionContext(root=self.root,drive_path=self.root/'drive.json',run_id='run',
            state=dict(motion_enabled=True,run_id='run'),local=dict(obstacle_scan=dict(wall_time=1)),body={},
            event=Mock(),handle=Mock(),result=Mock(),last_cmd=[.3,0,0],last_cmd_time=100.,
            motion_progress=Mock(),endpoint_review=Mock(),correction_review=Mock(),
            localization_pause=Mock(),tracking_monitor=Mock(),network_pause=Mock(),cancel_preview=Mock(),
            plan=dict(goal=dict(name='original',x=2.,y=3.,yaw=0)))
        self.result=self.m.result;self.result.done.return_value=False
        self.m.recovery=ControllerRecovery(Mock(),Mock(),Mock())
        self.m.guidance_contract=dict(run_id='run',requires_guest=True,onboard_guest=self.binding)
        self.m.guidance_armed=False
        self.stop=Mock();self.write(False)

    def write(self,allowed):
        e=dict(self.binding,updated=self.now,valid_until=self.now+.9 if allowed else 0.,
               approved_track='track',camera_active=True,reason='test',distance_m=2.)
        (self.root/'guest_evidence.json').write_text(json.dumps(e))

    def tick(self):
        with patch('sec_slam2d.onboard_guest.time.monotonic',return_value=self.now):
            return update(self.m,self.now,self.stop,self.root)

    def test_pause_preserves_run_and_goal_then_waits_for_old_action_result(self):
        goal=self.m.plan['goal'];handle=self.m.handle
        self.assertTrue(self.tick());handle.cancel_goal_async.assert_called_once()
        self.assertEqual(self.m.run_id,'run');self.assertEqual(self.m.plan['goal'],goal)
        self.assertTrue(self.m.state['motion_enabled'])
        self.assertEqual(json.loads(self.m.drive_path.read_text())['velocity'],[0.,0.,0.])
        self.now=100.2;self.write(True);self.tick()
        self.assertIsNotNone(self.m.guest_pause);self.assertFalse(self.m.recovery.active)
        self.result.done.return_value=True;self.tick()
        self.assertIsNone(self.m.guest_pause);self.assertTrue(self.m.recovery.active)
        self.assertEqual(self.m.recovery_kind,'guest');self.stop.assert_not_called()

    def test_hold_does_not_repeatedly_cancel(self):
        handle=self.m.handle;self.tick()
        for _ in range(5):self.now+=.1;self.write(False);self.tick()
        handle.cancel_goal_async.assert_called_once()

    def test_valid_evidence_does_not_cancel_or_pause(self):
        self.write(True);self.assertFalse(self.tick())
        self.m.handle.cancel_goal_async.assert_not_called();self.assertTrue(self.m.guidance_armed)

    def test_failed_camera_or_invalid_file_stays_stopped(self):
        (self.root/'guest_evidence.json').write_text('{')
        self.tick();self.assertEqual(self.m.state['state'],'guest_wait')
        self.assertFalse(self.m.recovery.active)

    def test_pause_timeout_ends_run(self):
        self.tick();self.now+=120.1;self.tick();self.stop.assert_called_once()

    def test_manual_stop_clears_intent(self):
        self.tick();stop(self.m,'manual')
        self.assertIsNone(self.m.run_id);self.assertIsNone(self.m.guest_pause)
        self.assertFalse(self.m.state['motion_enabled'])
        from .nav_guidance import update as guided_update
        self.write(True);self.assertFalse(guided_update(self.m,self.now,Mock()))

    def test_late_recovery_ack_cannot_overlap_resumed_follow(self):
        f=Mock();f.done.return_value=False
        h=Mock(accepted=True);result=Mock();result.done.return_value=False
        h.get_result_async.return_value=result;f.result.return_value=h
        self.m.recovery.future=f;self.m.recovery.ack=True;self.m.recovery.active=True
        self.m.recovery.started=99.;self.result.done.return_value=True
        self.tick();self.write(True);self.tick();self.assertIsNotNone(self.m.guest_pause)
        f.done.return_value=True
        f.add_done_callback.call_args.args[0](f);h.cancel_goal_async.assert_called_once()
        self.tick();self.assertIsNotNone(self.m.guest_pause)
        result.done.return_value=True;self.tick();self.assertIsNone(self.m.guest_pause)

    def test_start_binds_guest_while_existing_supervisor_waits_for_visibility(self):
        self.assertEqual(validate_start(self.binding,self.now,self.root),self.binding)
        self.assertFalse(check(self.binding,json.loads((self.root/'guest_evidence.json').read_text()),self.now))
        self.tick();self.assertEqual(self.m.state['state'],'guest_wait')
        self.stop.assert_not_called()
        self.write(True);self.assertEqual(validate_start(self.binding,self.now,self.root),self.binding)
        with self.assertRaises(ValueError):validate_start(dict(self.binding,session='old'),self.now,self.root)
        self.assertFalse(local_contract(self.m.guidance_contract,'new-run'))

    def test_start_cannot_bind_another_or_explicitly_revoked_guest(self):
        with self.assertRaises(ValueError):validate_start(dict(self.binding,target_key=['other',1]),self.now,self.root)
        for value in ({},dict(self.binding,target_key=None),dict(self.binding,session='new-camera')):
            (self.root/'guest_evidence.json').write_text(json.dumps(value))
            with self.assertRaises(ValueError):validate_start(self.binding,self.now,self.root)

    def test_leave_during_start_and_return_keeps_same_task_and_motor_gate(self):
        from sec_person.onboard_tracking import OnboardTracker
        from sec_person.test_onboard_tracking import detection
        from .onboard_guest import local_permitted
        tracker=OnboardTracker('stream')
        boxes,_=tracker.update([detection()],1,99.9,100.)
        tracker.approve('stream',boxes[0]['track_token'],['target',1],100.)
        def frame(sequence,when,boxes):
            self.now=when
            _,e=tracker.update(boxes,sequence,when-.02,when)
            (self.root/'guest_evidence.json').write_text(json.dumps(dict(e,camera_active=True)))
        frame(2,100.1,[detection()])
        binding=validate_start(self.binding,self.now,self.root)
        frame(3,101.2,[])  # Guest leaves after PC confirmation, before start.
        self.assertEqual(validate_start(binding,self.now,self.root),binding)
        self.tick();self.assertEqual(self.m.state['state'],'guest_wait')
        with patch('sec_slam2d.onboard_guest.time.monotonic',return_value=self.now):
            self.assertFalse(local_permitted(self.m.guidance_contract,self.now,self.root))
        self.result.done.return_value=True
        frame(4,101.5,[detection()]);self.tick()
        self.assertIsNone(self.m.guest_pause)
        self.assertEqual(self.m.run_id,'run')
        self.assertEqual(self.m.plan['goal']['name'],'original')
        self.assertTrue(self.m.recovery.active);self.stop.assert_not_called()

    def test_cancel_lost_start_reply_only_matches_exact_guidance(self):
        from .nav_guidance import owns_stop
        gid='a'*32
        self.assertTrue(owns_stop(dict(guidance_id=gid,run_id=None),'run',gid))
        self.assertFalse(owns_stop(dict(guidance_id='b'*32,run_id=None),'run',gid))
        self.assertFalse(owns_stop(dict(guidance_id=gid,run_id='old'),'run',gid))
        self.assertFalse(owns_stop(dict(guidance_id=None,run_id=None),None,None))


if __name__=='__main__':unittest.main()
