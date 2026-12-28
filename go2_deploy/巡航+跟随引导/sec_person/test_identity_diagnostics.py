import json
import tempfile
import time
import unittest
from pathlib import Path
from .identity_diagnostics import IdentityDiagnostics,assist_status
from .identity_assist import IdentityAssist
from .qwen_jobs import QwenJobs
from .qwen_review import Config,Context


class DiagnosticsTests(unittest.TestCase):
    def test_camera_change_preserves_history_without_reusing_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            jobs=QwenJobs(Path(folder)/'config.json',reviewer=lambda *a:dict(verdict='consistent'))
            jobs.config=Config(True,'https://dashscope.aliyuncs.com/compatible-mode/v1','model','secret-test-key')
            context=Context('frame','target','rev','depth',1)
            binding=(1,'depth','target','rev','session',0)
            jobs.start('auto',[b'private-image'],b'private-image',context,binding)
            end=time.monotonic()+1
            while jobs.busy and time.monotonic()<end:time.sleep(.005)
            state=jobs.status((2,'front_native','target','rev','session',0))
            self.assertEqual(state['job']['state'],'discarded')
            self.assertEqual(state['job']['source'],'depth')
            self.assertNotIn('result',state['job'])
            self.assertEqual(state['job']['previous_result']['verdict'],'consistent')
            self.assertNotIn('binding',state['job'])
            text=(Path(folder)/'qwen_events.jsonl').read_text()
            self.assertNotIn('secret-test-key',text);self.assertNotIn('private-image',text)
            self.assertEqual([json.loads(x)['event'] for x in text.splitlines()],['submitted','completed'])

    def test_observation_budget_and_candidate_diagnostic(self):
        for count,ms,expected in [(0,100,'没有符合'),(2,100,'多个'),(1,1000,'有效期'),(1,400,'稳定')]:
            d=assist_status(IdentityAssist(),dict(job=None,busy=False),dict(state='searching'),
                           dict(state='searching'),count,ms,0,True)
            self.assertIn(expected,d['reason'])

    def historical_trigger_block_reasons(self):
        assist=IdentityAssist();local=dict(state='searching');identity=dict(state='searching')
        state=dict(job=None,busy=False)
        for count,ms,expected in [(0,100,'没有符合'),(2,100,'多个'),(1,400,'350 毫秒'),(1,100,'稳定')]:
            result=assist_status(assist,state,local,identity,count,ms,0,True)
            self.assertIn(expected,result['reason'])

    def test_logging_failure_cannot_break_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'not_a_directory';p.write_text('x')
            IdentityDiagnostics(p/'event.jsonl').record('frame',dict(state='searching'))


if __name__=='__main__':unittest.main()
