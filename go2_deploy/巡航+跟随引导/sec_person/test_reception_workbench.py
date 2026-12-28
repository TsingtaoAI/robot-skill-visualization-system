import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch
from PIL import Image
from sec_follow.reception import Reception
from sec_follow.destinations import Destinations
from sec_person.qwen_jobs import QwenJobs
from sec_person.qwen_review import Context
from sec_person.service import PersonService
from sec_voice.introductions import validate, select


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.doc=dict(revision=3,waypoints=[dict(id='wait',name='门口',x=0,y=1,yaw=0),dict(id='hall',name='展厅',x=2,y=2,yaw=0)])
        def get(path):
            if path.endswith('/waypoints'):return self.doc
            return dict(id='map1',name='场所')
        self.reception=Reception(self.root/'plan.json',Destinations('test',get), 'test')
        self.body=dict(version=0,map_id='map1',revision=3,waiting_id='wait',stops=[dict(waypoint_id='hall',introduction='欢迎来到展厅。')])

    def test_task_can_prepare_voice_through_real_adapter(self):
        response=MagicMock()
        response.__enter__.return_value.read.return_value=b'{"settings":{"enabled":true,"auto_navigation":true}}'
        opener=Mock();opener.open.return_value=response
        with patch('sec_follow.reception.build_opener',return_value=opener):
            result=self.reception.voice_request('settings',dict(enabled=True,auto_navigation=True))
        request=opener.open.call_args.args[0]
        self.assertEqual(request.full_url,'http://127.0.0.1:8904/api/settings')
        self.assertEqual(request.get_method(),'POST')
        self.assertEqual(json.loads(request.data),dict(enabled=True,auto_navigation=True))
        self.assertTrue(result['settings']['enabled'])
        with self.assertRaises(ValueError):self.reception.voice_request('unknown')

    def test_plan_persists_without_map_write_or_motion(self):
        saved=self.reception.save(self.body)
        self.assertEqual(saved['version'],1)
        self.assertEqual(self.reception.load(),saved)
        self.assertEqual(self.doc['revision'],3)

    def test_grid_has_independent_bound_and_rejects_escape(self):
        response=MagicMock()
        response.__enter__.return_value.read.return_value=b'{}'
        opener=Mock();opener.open.return_value=response
        with patch('sec_follow.destinations.build_opener',return_value=opener):
            client=Destinations('test')
            self.assertEqual(client.grid('map1'),{})
            response.__enter__.return_value.read.assert_called_with(4_000_001)
            with self.assertRaises(ValueError):client.grid('../map')
            response.__enter__.return_value.read.return_value=b'x'*4_000_001
            with self.assertRaises(ValueError):client.grid('map1')

    def test_stale_tabs_rejected(self):
        self.reception.save(self.body)
        with self.assertRaises(ValueError):self.reception.save(self.body)

    def test_invalid_map_wait_stop_revision_text(self):
        for changes in [dict(map_id='../map'),dict(waiting_id='other'),dict(revision=2),dict(stops=[]),
                        dict(stops=[dict(waypoint_id='else')]),dict(stops=[dict(waypoint_id='hall',introduction='字'*181)])]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.reception.save(dict(self.body,**changes))
        self.assertFalse(self.reception.path.exists())

    def test_introductions_explicit_enable_revalidates(self):
        self.reception.save(self.body);self.reception.voice=Mock(return_value={})
        self.reception.set_introductions(True)
        self.assertTrue(self.reception.voice.call_args.args[0]['enabled'])
        self.doc['revision']=4
        with self.assertRaises(ValueError):self.reception.set_introductions(True)
        self.reception.set_introductions(False)
        self.assertEqual(self.reception.voice.call_args.args[0],dict(enabled=False))

    def config_body(self):
        return dict(enabled=True,base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',model='qwen3-vl-plus',api_key='test-placeholder')

    def test_private_config_roundtrip_and_clear(self):
        jobs=QwenJobs(self.root/'private.json')
        status=jobs.configure(self.config_body())
        self.assertTrue(status['has_key']);self.assertNotIn('test-placeholder',json.dumps(status))
        if os.name!='nt':self.assertEqual(jobs.path.stat().st_mode&0o777,0o600)
        reopened=QwenJobs(jobs.path);self.assertTrue(reopened.status()['has_key'])
        reopened.configure(dict(self.config_body(),api_key=''))
        self.assertEqual(reopened.config.api_key,'test-placeholder')
        reopened.configure(dict(self.config_body(),api_key='',enabled=False,clear_key=True))
        self.assertFalse(reopened.status()['has_key'])

    def test_disabled_no_cloud(self):
        reviewer=Mock();jobs=QwenJobs(self.root/'q.json',reviewer)
        with self.assertRaises(ValueError):jobs.start('test')
        reviewer.assert_not_called()

    def test_async_single_request_and_changed_config_discards(self):
        entered,release=threading.Event(),threading.Event()
        def reviewer(*args):entered.set();release.wait(2);return dict(verdict='uncertain')
        jobs=QwenJobs(self.root/'q.json',reviewer);jobs.configure(self.config_body())
        result=jobs.start('test');self.assertTrue(entered.wait(1));self.assertTrue(result['busy'])
        with self.assertRaises(ValueError):jobs.start('test')
        jobs.configure(dict(self.config_body(),enabled=False));release.set()
        deadline=time.monotonic()+2
        while jobs.busy and time.monotonic()<deadline:time.sleep(.01)
        self.assertIsNone(jobs.status()['job'])

    def test_snapshot_binding_and_no_identity_change(self):
        now=100;service=PersonService(Mock(),self.root/'person',clock=lambda:now)
        image=io.BytesIO();Image.new('RGB',(640,480)).save(image,format='JPEG')
        service.phase='running'
        service.frames.append(dict(frame_id='f',request_ms=10,_received=100,_jpeg=image.getvalue(),detections=[dict(id=0,box=[30,30,160,320],confidence=.9)]))
        service.enroll(dict(frame_id='f',detection_id=0,view='front',label='客人'))
        service.frames.append(dict(frame_id='f2',request_ms=10,_received=100,_jpeg=image.getvalue(),detections=[dict(id=0,box=[30,30,160,320],confidence=.9)]))
        service.qwen.start=Mock(return_value={})
        service.qwen_review(dict(frame_id='f2',detection_id=0))
        args=service.qwen.start.call_args.args
        self.assertEqual(args[3].frame_id,'f2');self.assertEqual(len(args[1]),1)
        self.assertFalse(service.identity_enabled)
        jobs=QwenJobs(self.root/'binding.json');jobs.job=dict(id='j',kind='review',state='done',binding=args[4],result={'verdict':'consistent'})
        self.assertEqual(jobs.status(service.qwen_binding())['job']['state'],'done')
        service.identity_epoch+=1
        self.assertEqual(jobs.status(service.qwen_binding())['job']['state'],'discarded')
        self.assertNotIn('result',jobs.status(service.qwen_binding())['job'])

    def test_arrival_selection_scoped_and_no_start_text(self):
        config=validate(self.body)
        nav=dict(map_id='map1',plan={'goal':{'id':'hall'}})
        event=dict(kind='arrival')
        self.assertEqual(select(config,event,nav,self.doc,{}),'欢迎来到展厅。')
        self.assertIsNone(select(config,dict(kind='started'),nav,self.doc,{}))
        self.assertIsNone(select(config,event,dict(nav,map_id='map2'),self.doc,{}))
        self.assertIsNone(select(config,event,nav,dict(self.doc,revision=4),{}))
        self.assertIsNone(select(config,event,nav,self.doc,dict(waypoints_require_revalidation=True)))
        self.assertIsNone(select(config,dict(kind='arrival',waypoint_id='wait'),nav,self.doc,{}))
        self.assertEqual(select(config,dict(kind='completed'),nav,self.doc,{}),'欢迎来到展厅。')


if __name__=='__main__':unittest.main()
