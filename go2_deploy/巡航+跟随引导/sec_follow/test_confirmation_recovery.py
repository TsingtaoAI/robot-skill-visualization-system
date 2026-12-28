import copy
import unittest
from unittest.mock import Mock
from sec_follow.test_escort import EscortTests
from sec_follow.test_reception_task import ReceptionTaskTests
from sec_person.test_escort_service import ServiceEscortTests


class ConfirmationTests(unittest.TestCase):
    def test_confirm_once_then_recover_without_dwell_after_each_invalid_observation(self):
        f=EscortTests();f.setUp();f.rear()
        self.assertEqual(f.tick()['phase'],'waiting')
        self.assertEqual(f.tick(3)['phase'],'eligible')
        good=copy.deepcopy(f.status)
        for failure in ('expired','depth','far','lost','ambiguous','reconnecting'):
            with self.subTest(failure=failure):
                f.status=copy.deepcopy(good)
                if failure=='expired':f.status['age_ms']=1000
                elif failure=='depth':f.status['frame']['detections'][0]['distance_m']=None
                elif failure=='far':f.status['frame']['detections'][0]['distance_m']=4.1
                elif failure=='reconnecting':f.status.update(phase='reconnecting',fresh=False)
                else:f.status['frame']['identity']['state']=failure
                self.assertEqual(f.tick()['valid_for_ms'],0)
                f.status=copy.deepcopy(good)
                self.assertEqual(f.tick()['phase'],'eligible')
                self.assertGreater(f.session.update(f.status)['valid_for_ms'],0)

    def test_new_task_must_confirm_again_and_stale_frames_stay_invalid(self):
        f=EscortTests();f.setUp();f.rear();f.tick(4)
        f.status['age_ms']=1000
        for _ in range(5):self.assertEqual(f.tick()['valid_for_ms'],0)
        f.session.cancel()
        f.status.update(source='front_native',age_ms=10)
        f.status['frame']['source']='front_native'
        f.rear()
        self.assertEqual(f.tick()['phase'],'waiting')
        self.assertEqual(f.tick(3)['phase'],'eligible')


class RecoveryTests(unittest.TestCase):
    def fixture(self):
        f=ReceptionTaskTests();f.setUp();f.arm()
        now=[100.];f.task.clock=lambda:now[0]
        f.guidance.run=dict(session_id='s',run_id='run')
        f.nav.update(state='guidance_wait',run_id='run')
        f.ps.update(source='depth',motion_enabled=False,frame=dict(frame_id='old'),
            escort_preview=dict(enabled=True,session_id='escort',handed_off=True,phase='eligible',valid_for_ms=200))
        return f,now

    def test_one_new_eligible_frame_resumes_without_second_confirmation(self):
        f,now=self.fixture()
        def tick(_):
            now[0]+=.1;f.ps['frame']['frame_id']='new'
        f.task.cancelled.wait=Mock(side_effect=tick)
        f.task._wait_guest_recovery(f.task.id,102.)
        self.assertEqual(f.task.cancelled.wait.call_count,1)
        self.assertAlmostEqual(now[0],100.1)

    def test_old_frame_or_expired_new_frame_cannot_resume(self):
        for new in (False,True):
            f,now=self.fixture()
            def tick(_):
                now[0]+=.1
                if new:
                    f.ps['frame']['frame_id']=str(now[0])
                    f.ps['escort_preview']['valid_for_ms']=0
            f.task.cancelled.wait=tick
            with self.assertRaisesRegex(ValueError,'120'):
                f.task._wait_guest_recovery(f.task.id,101.)

    def test_manual_stop_and_replaced_run_still_block_recovery(self):
        for change in (dict(state='stopped'),dict(run_id='replaced')):
            f,now=self.fixture()
            def tick(_):
                f.nav.update(change);f.ps['frame']['frame_id']='new';now[0]+=.1
            f.task.cancelled.wait=tick
            with self.assertRaisesRegex(ValueError,'禁止自动续行'):
                f.task._wait_guest_recovery(f.task.id,102.)


class FrontArrivalTests(unittest.TestCase):
    def fixture(self):
        f=ReceptionTaskTests();f.setUp();f.arm()
        now=[100.];f.task.clock=lambda:now[0]
        return f,now

    def test_arrival_camera_delay_preserves_same_task_and_continues_without_redeployment(self):
        f,now=self.fixture();original=f.person.escort_start;attempts=[]
        def arm(body,**kw):
            attempts.append(f.task.id)
            return original(body,**kw) if len(attempts)==4 else None
        f.person.escort_start=arm
        def wait(_):
            self.assertTrue(f.task.active)
            self.assertEqual(f.task.phase,'front')
            now[0]+=.2
        f.task.cancelled.wait=wait
        f.task._run(f.task.id)
        self.assertEqual(f.task.phase,'arrived')
        self.assertEqual(len(set(attempts)),1)
        self.assertEqual(f.calls.count('to_waiting'),1)
        self.assertEqual(f.calls.count('identity'),1)
        self.assertEqual(f.calls.count('guiding'),1)

    def test_camera_wait_cancel_timeout_and_terminal_error_do_not_continue(self):
        for mode in ('cancel','nav_stop','timeout','error'):
            f,now=self.fixture()
            def arm(*a,**kw):
                if mode=='error':raise ValueError('terminal camera error')
                return None
            f.person.escort_start=arm
            def wait(_):
                now[0]+=36 if mode=='timeout' else .1
                if mode=='cancel':f.task.stop()
                if mode=='nav_stop':f.nav['state']='stopped'
            f.task.cancelled.wait=wait
            f.task._run(f.task.id)
            self.assertEqual(f.task.phase,'stopped')
            self.assertNotIn('identity',f.calls)
            self.assertNotIn('guiding',f.calls)

    def test_service_waits_for_transient_camera_then_enables_identity_and_arms_once(self):
        f=ServiceEscortTests();f.setUp();self.addCleanup(f.doCleanups)
        s=f.service;s.identity_enabled=False;epoch=s.identity_epoch
        for phase in ('waiting','reconnecting','starting'):
            s.phase=phase
            self.assertIsNone(s.escort_start(dict(destination={}),prepare_identity=True))
            self.assertEqual(s.identity_epoch,epoch)
            self.assertFalse(s.escort.enabled)
        s.phase='running';s.frames[-1]['_received']=98.
        self.assertIsNone(s.escort_start(dict(destination={}),prepare_identity=True))
        s.frames[-1]['_received']=100.
        result=s.escort_start(dict(destination={}),prepare_identity=True)
        self.assertTrue(result['identity_matching']);self.assertTrue(result['escort_preview']['enabled'])
        self.assertFalse(result['escort_preview']['front_confirmed'])
        self.assertIsNone(result['frame'],'old detection before enabling cannot confirm the guest')
        with self.assertRaises(ValueError):s.escort_start(dict(destination={}),prepare_identity=True)

    def test_service_does_not_retry_manual_camera_stop_or_source_change(self):
        for phase,source in [('stopped','front_native'),('stopping','front_native'),('error','front_native'),('running','depth')]:
            f=ServiceEscortTests();f.setUp();self.addCleanup(f.doCleanups)
            s=f.service;s.phase=phase;s.source=source
            with self.assertRaises(ValueError):s.escort_start(dict(destination={}),prepare_identity=True)
            self.assertFalse(s.escort.enabled)
