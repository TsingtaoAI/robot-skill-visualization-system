import copy,time,unittest
from .test_guidance import CoordinatorTests


class OnboardCoordinatorTests(CoordinatorTests):
    # Base fixture only; legacy behavior has its own suite.
    def setUp(self):
        super().setUp()
        self.nav['onboard_guidance_available']=True
        self.p.update(fresh=True,target=dict(id='guest',updated_at=1),frame=dict(
            onboard_guest=dict(session='camera',target_key=['guest',1],approved_track='track',allowed=True)))
        old=self.g.console
        def console(path,body=None,timeout=2):
            result=old(path,body,timeout)
            if path=='start':self.nav.update(run_id='run',motion_enabled=True,state='moving')
            return result
        self.g.console=console

    def test_local_run_has_no_workstation_guest_heartbeats(self):
        self.launch();time.sleep(.25)
        self.assertTrue(self.g.active)
        self.assertEqual(self.g.run['execution_owner'],'onboard')
        self.assertFalse([p for p,b in self.calls if p=='heartbeat'])
        start=next(b for p,b in self.calls if p=='start')
        self.assertEqual(start['onboard_guest'],dict(session='camera',target_key=['guest',1]))

    def test_guest_loss_after_ready_does_not_repeat_workstation_start_gate(self):
        original=self.g._await_guest
        def leave_after_ready(*args):
            ready=original(*args)
            self.p['frame']['onboard_guest']['allowed']=False
            self.p['escort_preview']['valid_for_ms']=0
            return ready
        self.g._await_guest=leave_after_ready
        self.launch()
        self.assertTrue(self.g.active)
        self.assertEqual(self.g.run['execution_owner'],'onboard')
        self.assertEqual(len([p for p,b in self.calls if p=='start']),1)
        self.nav.update(state='guest_wait',guest_supervision=dict(allowed=False))
        time.sleep(.3);self.assertTrue(self.g.status()['guest_hold'])
        self.assertTrue(self.g.active)

    def test_stale_preview_and_console_do_not_end_local_run(self):
        self.launch();self.p['fresh']=False;self.p['escort_preview']['valid_for_ms']=0
        self.nav['status_evidence']['freshness']='stale';self.g.last_browser=0
        time.sleep(.4);self.assertTrue(self.g.active)
        self.assertNotIn('guidance-stop',[p for p,b in self.calls])

    def test_same_run_pause_resume_without_repeated_start(self):
        self.launch();self.nav.update(state='guest_wait',guest_supervision=dict(allowed=False))
        time.sleep(.4);self.assertTrue(self.g.active);self.assertTrue(self.g.status()['guest_hold'])
        self.nav.update(state='moving',guest_supervision=dict(allowed=True,distance_m=2.))
        time.sleep(.4);self.assertTrue(self.g.active);self.assertFalse(self.g.status()['guest_hold'])
        self.assertEqual(len([p for p,b in self.calls if p=='start']),1)

    def test_arrival_with_finished_run_is_recognized(self):
        self.launch();self.nav.update(state='arrived',motion_enabled=False,run_id=None,last_stop=dict(run_id='run'))
        time.sleep(.4);self.assertFalse(self.g.active);self.assertEqual(self.g.status()['phase'],'arrived')

    def test_another_run_is_never_adopted_or_stopped(self):
        self.launch();self.nav.update(run_id='someone_else')
        time.sleep(.4);self.assertFalse(self.g.active)
        self.assertNotIn('guidance-stop',[p for p,b in self.calls])

    def test_explicit_stop_retries_only_original_run_after_link_error(self):
        self.launch();old=self.g.console;stops=[]
        def unreliable(path,body=None,timeout=2):
            if path=='guidance-stop':
                stops.append(copy.deepcopy(body))
                if len(stops)==1:raise OSError('link')
            return old(path,body,timeout)
        self.g.console=unreliable;self.g.stop();time.sleep(.7)
        self.assertFalse(self.g.active);self.assertEqual(len(stops),2)
        self.assertTrue(all(b['run_id']=='run' for b in stops))

    def test_lost_start_reply_reclaims_exact_guidance_id(self):
        old=self.g.console
        def lost(path,body=None,timeout=2):
            result=old(path,body,timeout)
            if path=='start':raise TimeoutError('reply lost after robot accepted')
            return result
        self.g.console=lost;self.launch();time.sleep(.1)
        stops=[b for p,b in self.calls if p=='guidance-stop']
        self.assertTrue(stops);self.assertIsNone(stops[0]['run_id'])
        self.assertEqual(stops[0]['guidance_id'],self.g.id)

    def delayed_start(self):
        self.nav.update(run_id='previous-turn',state='arrived')
        old=self.g.console
        def delayed(path,body=None,timeout=2):
            result=old(path,body,timeout)
            if path=='start':
                # Actual start reply is newer than the cached telemetry.
                self.nav.update(run_id='previous-turn',motion_enabled=False,state='planned')
            return result
        self.g.console=delayed
        self.g.nav_observation=(copy.deepcopy(self.nav),time.monotonic())
        self.launch()

    def test_start_ack_before_new_telemetry_does_not_cancel_guidance(self):
        self.delayed_start();time.sleep(.4)
        self.assertTrue(self.g.active,'old turn snapshot must not terminate accepted guide run')
        self.assertNotIn('guidance-stop',[p for p,b in self.calls])
        self.nav.update(run_id='run',motion_enabled=True,state='moving',guest_supervision=dict(allowed=True))
        time.sleep(.4);self.assertTrue(self.g.active)
        self.assertEqual(len([p for p,b in self.calls if p=='start']),1)

    def test_reordered_predecessor_snapshot_does_not_cancel_observed_run(self):
        self.nav.update(run_id='previous-turn');self.launch();time.sleep(.4)
        self.assertTrue(self.g.active)
        self.nav.update(run_id='previous-turn',motion_enabled=False,state='arrived',last_stop=dict(run_id='previous-turn'))
        time.sleep(.4);self.assertTrue(self.g.active)

    def test_manual_stop_while_waiting_for_first_run_snapshot_still_wins(self):
        self.delayed_start();time.sleep(.2);self.g.stop();time.sleep(.1)
        stops=[b for p,b in self.calls if p=='guidance-stop']
        self.assertTrue(stops);self.assertEqual(stops[-1]['run_id'],'run')
        self.nav.update(run_id='run',motion_enabled=True,state='moving')
        time.sleep(.2);self.assertFalse(self.g.active)

    def test_stale_completion_is_not_current_robot_evidence(self):
        self.launch()
        self.nav.update(state='arrived',motion_enabled=False,last_stop=dict(run_id='run'),status_evidence=dict(freshness='stale'))
        time.sleep(.4);self.assertTrue(self.g.active)

    def test_waiting_point_and_turn_keep_running_without_workstation_heartbeats(self):
        self.nav.update(task_execution_policy='onboard_navigation_owner_20261030',
                        reception_contract_revision='nav2_reception_v2')
        self.g.start_leg(dict(map_id='map',waypoint_id='wait'),supervisor=lambda:True)
        self.g.job.join(1)
        self.assertEqual(self.g.run['execution_owner'],'onboard')
        self.nav['status_evidence']['freshness']='stale';self.g.last_browser=0
        time.sleep(.4)
        self.assertTrue(self.g.active)
        self.assertNotIn('heartbeat',[p for p,b in self.calls])
        self.assertNotIn('guidance-stop',[p for p,b in self.calls])
        self.assertEqual(len([p for p,b in self.calls if p=='start']),1)


# Do not inherit the base suite's assumptions about the legacy heartbeat mode.
for name in tuple(CoordinatorTests.__dict__):
    if name.startswith('test_') and name not in OnboardCoordinatorTests.__dict__:
        setattr(OnboardCoordinatorTests,name,None)
del CoordinatorTests

if __name__=='__main__':unittest.main()
