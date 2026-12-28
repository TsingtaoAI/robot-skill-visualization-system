import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from . import service


class IntroductionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        patcher=patch.object(service,'ROOT',Path(self.temp.name));patcher.start();self.addCleanup(patcher.stop)
        self.voice=service.Voice({'console_port':8902},'test')
        self.voice.settings.update(enabled=True,auto_navigation=True)
        self.plan=dict(map_id='m',revision=4,stops=[dict(waypoint_id='p',introduction='这就是展厅。')])
        def cleanup():
            for handler in self.voice.log.handlers[:]:handler.close();self.voice.log.removeHandler(handler)
        self.addCleanup(cleanup)

    def test_default_off_and_enable_requires_voice(self):
        self.assertFalse(self.voice.introduction_info()['enabled'])
        self.voice.settings['enabled']=False
        with self.assertRaises(ValueError):self.voice.configure_introductions(dict(enabled=True,plan=self.plan))

    def test_disable_cancels_only_intro_queue_and_invalidates_inflight(self):
        self.voice.configure_introductions(dict(enabled=True,plan=self.plan))
        self.voice.enqueue('介绍','intro',source='introduction');item=self.voice.queue[-1]
        self.voice.enqueue('环拍','ring',source='external')
        self.assertTrue(self.voice.valid(item))
        self.voice.configure_introductions(dict(enabled=False))
        self.assertFalse(self.voice.valid(item))
        self.assertEqual([p['id'] for p in self.voice.queue],['ring'])
        self.assertTrue(self.voice.settings['enabled'])

    def run_observer(self,revision=4,stale=False):
        self.voice.configure_introductions(dict(enabled=True,plan=self.plan))
        common=dict(current=dict(id='s',active=True,map_id='m'),session_id='s',map_id='m',run_id='r',telemetry_age_s=0,plan={'goal':{'id':'p','name':'展厅'}})
        states=iter([dict(common,state='moving',motion_enabled=True),dict(common,state='arrived',motion_enabled=False,telemetry_age_s=99 if stale else 0),dict(common,state='arrived',motion_enabled=False)])
        self.voice.closed=Mock();self.voice.closed.wait.side_effect=[False,False,False,True]
        def fetch(url,*args):
            if url.endswith('/api/status'):return json.dumps({'navigation':next(states)}).encode()
            if url.endswith('/waypoints'):return json.dumps(dict(revision=revision,waypoints=[dict(id='p',name='展厅')])).encode()
            return json.dumps(dict(id='m')).encode()
        with patch.object(service,'fetch',side_effect=fetch):self.voice.observe()
        return list(self.voice.queue)

    def test_verified_arrival_uses_intro_once(self):
        queue=self.run_observer()
        self.assertEqual([p['text'] for p in queue],['这就是展厅。'])
        self.assertEqual(queue[0]['source'],'introduction')

    def test_changed_map_revision_preserves_original_arrival(self):
        queue=self.run_observer(revision=5)
        self.assertEqual([p['text'] for p in queue],['已到达展厅。'])
        self.assertEqual(queue[0]['source'],'navigation')

    def test_stale_arrival_not_replayed_on_reconnect(self):
        self.assertEqual(self.run_observer(stale=True),[])


if __name__=='__main__':unittest.main()
