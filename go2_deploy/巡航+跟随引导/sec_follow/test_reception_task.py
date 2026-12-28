import math
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from sec_follow.reception_task import ReceptionTask
from sec_slam2d.nav_reception import turn_plan


class TurnPlanTests(unittest.TestCase):
    def test_turn_keeps_xy_and_reverses_yaw_without_path_or_translation(self):
        for yaw in (-3., -1., 0., 1., 3.):
            p = turn_plan(dict(map_pose=[2., 3., yaw]), 7, 100.)
            self.assertEqual((p['goal']['x'], p['goal']['y']), (2., 3.))
            self.assertAlmostEqual(abs((p['goal']['yaw']-yaw+math.pi)%(2*math.pi)-math.pi), math.pi)
            self.assertTrue(p['turn_only']); self.assertIsNone(p['path'])

    def test_invalid_pose_or_revision_rejected(self):
        for pose, revision in [([0.,0.,float('nan')],1),([0.,0.],1),([0.,0.,0.],True)]:
            with self.assertRaises(ValueError): turn_plan(dict(map_pose=pose), revision, 100.)


class ReceptionTaskTests(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.saved=dict(version=2,plan=dict(map_id='m',revision=3,waiting_id='wait',stops=[dict(waypoint_id='end')]))
        self.ps=dict(target=dict(id='guest',updated_at=1.),fresh=True)
        self.person=NS(lock=threading.RLock(), touch=Mock(), status=lambda:self.ps,recognizer_factory=Mock(),
            stop=lambda:self.calls.append('camera_stop'),set_source=lambda x:self.calls.append(x),
            start=lambda:self.calls.append('camera_start'),set_identity=lambda x:self.calls.append('identity'),
            escort=Mock(),handoff_runner=None)
        self.person.reception=NS(load=lambda:self.saved,validate=lambda p:p,set_introductions=lambda x:self.calls.append('introductions'),voice_request=self.voice)
        self.person.destinations=NS(resolve=lambda p:dict(p,name=p['waypoint_id']))
        self.guidance=Mock(run={},escort_id='escort')
        self.guidance.status.return_value=dict(active=False,busy=False,id='g',phase='arrived')
        self.guidance.start_leg.side_effect=lambda d,turn=False,supervisor=None:self.calls.append('turn' if turn else 'to_waiting')
        def guide(b,supervisor=None,*,destination=None):
            self.calls.append('guiding')
            rid='leg-'+str(self.calls.count('guiding'))
            self.guidance.run=dict(run_id=rid,session_id='s')
            self.nav.update(run_id=rid)
        self.guidance.start.side_effect=guide
        self.nav=dict(current=dict(id='s',active=True,map_id='m'),motion_enabled=False,
            status_evidence=dict(freshness='fresh'),state='arrived',reception_contract_revision='nav2_reception_v2')
        self.task=ReceptionTask(self.person,self.guidance,lambda *_:self.nav,clock=lambda:100.)
        self.body=dict(reception_version=2,waypoint_id='end',rear_mount_confirmed=True)
        def escort_start(body, *, prepare_identity=False):
            if prepare_identity:self.person.set_identity(True)
            self.calls.append('front')
            self.person.handoff_runner(lambda:True,lambda s:self.calls.append(s['state']))
            self.ps.update(source='depth',motion_enabled=False,escort_preview=dict(enabled=True,
                session_id='escort',handed_off=True,phase='eligible',valid_for_ms=250))
            return self.ps
        self.person.escort_start=escort_start

    def voice(self, endpoint, body=None):
        if endpoint=='settings':self.calls.append('voice_enabled');self.assertEqual(body,dict(enabled=True,auto_navigation=True))
        if endpoint=='say':
            self.calls.append('greeting' if body['id'].startswith('reception-') else 'introduction')
            self.speech_id=body['id'];return dict(id=body['id'])
        return dict(settings=dict(enabled=True,auto_navigation=True),history=[dict(id=getattr(self,'speech_id',''),status='played')])

    def arm(self):
        with patch('sec_follow.reception_task.threading.Thread'):
            self.task.start(self.body)
        self.task.job=None

    def test_complete_flow_waiting_point_greeting_turn_rear_then_navigation(self):
        self.arm();self.task._run(self.task.id)
        self.assertEqual(self.task.status()['phase'],'arrived')
        self.assertFalse(self.task.active)
        expected=['voice_enabled','to_waiting','front','greeting','turn','guiding']
        self.assertEqual([s for s in self.calls if s in expected],expected)
        self.person.escort.cancel.assert_called()
        self.assertIsNone(self.person.handoff_runner)

    def test_stop_before_motion_cannot_arm_a_late_leg(self):
        self.arm();tid=self.task.id;self.task.stop()
        with self.assertRaises(ValueError): self.task._start_leg(tid, self.task.waiting)
        self.guidance.start_leg.assert_not_called()

    def test_changed_target_and_configuration_block_progress(self):
        for change in ('target','configuration'):
            with self.subTest(change=change):
                self.setUp();self.arm()
                if change=='target':self.ps['target']['updated_at']=2.
                if change=='configuration':self.saved['version']=3
                self.task._run(self.task.id)
                self.assertFalse(self.task.active)
                self.guidance.start_leg.assert_not_called()

    def test_manual_nav_stop_or_stale_status_does_not_allow_handoff(self):
        self.arm()
        for changes in (dict(state='stopped'),dict(motion_enabled=True),dict(status_evidence={'freshness':'stale'})):
            old=dict(self.nav);self.nav.update(changes)
            with self.assertRaises(ValueError):self.task._idle_nav_check()
            self.nav=old

    def test_transition_waits_for_fresh_same_run_without_replaying_start(self):
        self.arm();self.nav.update(run_id='leg')
        run=dict(run_id='leg',session_id='s')
        fresh=dict(self.nav);stale=dict(fresh,status_evidence={'freshness':'stale'})
        self.task.console=Mock(side_effect=[stale,stale,fresh])
        self.task.cancelled.wait=Mock()
        self.task._idle_nav_check(run,tid=self.task.id)
        self.assertEqual(self.task.cancelled.wait.call_count,2)
        self.guidance.start.assert_not_called();self.guidance.start_leg.assert_not_called()

    def test_manual_stop_wins_during_transition_disconnect(self):
        self.arm();self.nav['status_evidence']={'freshness':'stale'}
        self.task.cancelled.wait=Mock(side_effect=lambda _:self.task.stop())
        with self.assertRaises(ValueError):self.task._idle_nav_check(tid=self.task.id)
        self.guidance.start_leg.assert_not_called()

    def test_changed_run_after_reconnect_cannot_continue_route(self):
        self.arm();self.nav.update(run_id='replacement')
        with self.assertRaises(ValueError):
            self.task._idle_nav_check(dict(run_id='original'),tid=self.task.id)
        self.guidance.start_leg.assert_not_called()

    def test_transition_disconnect_budget_expires_without_start(self):
        self.arm();self.nav['status_evidence']={'freshness':'stale'}
        self.task.clock=Mock(side_effect=[100.,221.])
        with self.assertRaises(ValueError):self.task._idle_nav_check(tid=self.task.id)
        self.guidance.start_leg.assert_not_called()

    def test_start_requires_map_revision_voice_and_explicit_deployment(self):
        for changes in (dict(reception_version=1),dict(rear_mount_confirmed=False),dict(waypoint_id='unknown')):
            with self.assertRaises(ValueError):self.task.start(dict(self.body,**changes))
        self.nav['reception_contract_revision']='old'
        with self.assertRaises(ValueError):self.task.start(self.body)
        self.guidance.start_leg.assert_not_called()

    def test_guest_loss_is_distinct_from_manual_or_network_stop(self):
        self.arm()
        self.guidance.status.return_value=dict(active=False,busy=False,phase='stopped',
            guest_hold=True,navigation_state='guidance_wait',message='waiting')
        self.assertEqual(self.task._wait_leg(self.task.id,guest=True)['navigation_state'],'guidance_wait')
        for changes in (dict(guest_hold=False),dict(navigation_state='stopped')):
            saved=dict(self.guidance.status.return_value)
            self.guidance.status.return_value.update(changes)
            with self.assertRaises(ValueError):self.task._wait_leg(self.task.id,guest=True)
            self.guidance.status.return_value=saved

    def test_stale_task_heartbeat_cannot_renew_active_leg(self):
        self.arm();self.task.last_browser=96.
        self.task.touch(dict(id='old-task'))
        self.guidance.touch.assert_not_called()
        self.task._check(self.task.id)
        self.task.stop()
        with self.assertRaises(ValueError):self.task._check(self.task.id)


    def test_front_camera_starts_before_waiting_navigation_and_no_browser_is_needed(self):
        self.arm();self.task.clock=lambda:1000.
        self.task._run(self.task.id)
        self.assertEqual(self.task.phase,'arrived')
        self.assertLess(self.calls.index('front_native'),self.calls.index('camera_start'))
        self.assertLess(self.calls.index('camera_start'),self.calls.index('to_waiting'))
        self.assertLess(self.calls.index('to_waiting'),self.calls.index('identity'))
        callback=self.guidance.start_leg.call_args_list[0].kwargs['supervisor']
        self.assertFalse(callback(), 'completed task cannot renew a motion leg')

    def test_background_owner_validates_guest_and_manual_stop_without_page_heartbeats(self):
        self.arm();tid=self.task.id;self.task.clock=lambda:1000.
        self.assertTrue(self.task._owns(tid))
        self.person.touch.assert_called()
        self.assertFalse(self.task._owns('old-task'))
        self.ps['target']['updated_at']=4.
        self.assertFalse(self.task._owns(tid))
        self.ps['target']['updated_at']=1.
        self.task.stop()
        self.assertFalse(self.task._owns(tid))


class MultiDestinationTests(unittest.TestCase):
    voice=ReceptionTaskTests.voice
    arm=ReceptionTaskTests.arm

    def setUp(self):
        ReceptionTaskTests.setUp(self)
        self.saved['plan']['stops']=[dict(waypoint_id='a',introduction='这里是展厅。'),
                                   dict(waypoint_id='b',introduction='这里是会议室。'),
                                   dict(waypoint_id='c',introduction='')]
        self.body.pop('waypoint_id')
        self.body['waypoint_ids']=['b','a','c']

    def test_order_and_one_handoff_with_narration_before_next_leg(self):
        self.arm();self.task._run(self.task.id)
        self.assertEqual(self.task.phase,'arrived',self.task.message)
        self.assertEqual(self.task.completed_count,3)
        self.assertEqual([c.kwargs['destination']['waypoint_id'] for c in self.guidance.start.call_args_list],['b','a','c'])
        self.assertEqual(self.calls.count('front'),1)
        self.assertEqual(self.calls.count('turn'),1)
        self.assertEqual([c for c in self.calls if c in ('guiding','introduction')],['guiding','introduction']*3)
        self.assertEqual(self.person.escort.destination['waypoint_id'],'c')

    def test_invalid_routes_are_rejected_before_camera_or_motion(self):
        for ids in ([],None,'a',['unknown'],['a','a'],[{}],['a']*21):
            with self.subTest(ids=ids),self.assertRaises(ValueError):
                self.task.start(dict(self.body,waypoint_ids=ids))
        with self.assertRaises(ValueError):self.task.start(dict(self.body,waypoint_id='a'))
        self.guidance.start_leg.assert_not_called()
        self.assertEqual(self.calls,[])

    def test_stops_during_narration_prevent_all_remaining_legs(self):
        self.arm();voice=self.person.reception.voice_request
        def request(endpoint,body=None):
            if endpoint=='say' and body['id'].endswith(':done'):self.task.stop()
            return voice(endpoint,body)
        self.person.reception.voice_request=request
        self.task._run(self.task.id)
        self.assertEqual(self.task.phase,'stopped')
        self.assertEqual(self.guidance.start.call_count,1)
        self.assertEqual(self.task.completed_count,0)

    def test_voice_completion_is_required_and_arrival_id_deduplicates_observer(self):
        from sec_voice.phrases import NavigationEvents
        adapter=NavigationEvents()
        adapter.update(dict(current=dict(id='s'),run_id='leg-1',state='moving'))
        event=adapter.update(dict(current=dict(id='s'),run_id='leg-1',state='arrived'))[0]
        self.arm();voice=self.person.reception.voice_request;polls=[];spoken=[]
        def request(endpoint,body=None):
            if endpoint=='say':spoken.append(dict(body))
            if endpoint=='status' and getattr(self,'speech_id','')==event['id']:
                polls.append(self.guidance.start.call_count)
                if len(polls)<3:return dict(history=[dict(id=event['id'],status='queued')])
            return voice(endpoint,body)
        self.person.reception.voice_request=request
        self.task._run(self.task.id)
        self.assertEqual(polls,[1,1,1])
        self.assertEqual([p['id'] for p in spoken[1:]],['s:leg-1:done','s:leg-2:done','s:leg-3:done'])
        self.assertEqual([p['text'] for p in spoken[1:]],['这里是会议室。','这里是展厅。','已到达c。'])

    def test_failed_speech_or_changed_navigation_never_auto_continues(self):
        for reason in ('failed','replaced','manual_stop','map_changed','target_changed','config_changed'):
            with self.subTest(reason=reason):
                self.setUp();self.arm();voice=self.person.reception.voice_request
                def request(endpoint,body=None):
                    if endpoint=='status' and getattr(self,'speech_id','').endswith(':done'):
                        if reason=='failed':return dict(history=[dict(id=self.speech_id,status='failed')])
                        if reason=='replaced':self.nav['run_id']='manual-other'
                        if reason=='manual_stop':self.nav['state']='stopped'
                        if reason=='map_changed':self.nav['current']['id']='new-session'
                        if reason=='target_changed':self.ps['target']['updated_at']=2.
                        if reason=='config_changed':self.saved['version']=3
                    return voice(endpoint,body)
                self.person.reception.voice_request=request
                self.task._run(self.task.id)
                self.assertEqual(self.guidance.start.call_count,1)
                self.assertEqual(self.task.phase,'stopped')

