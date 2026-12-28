import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sec_console.runtime_logs import RuntimeLogs, events
from sec_console.storage import ApiError


class RuntimeLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.robot = SimpleNamespace(store=SimpleNamespace(root=Path(self.tmp.name)),
            host='unused', remote='/home/unitree/nav_thesis_sec/slam2d_ws',
            navigation=SimpleNamespace(current={'id':'nav_example'}))
        self.logs = RuntimeLogs(self.robot)
        self.folder = self.logs.root / 'nav_example'
        self.folder.mkdir()

    def test_task_filter_and_unfinished_json(self):
        a, b = 'a'*32, 'b'*32
        rows = [dict(event='planning_request',wall_time=1,goal={'name':'目标 A'}),
                dict(event='goal_task_policy',wall_time=2,run_id=a),
                dict(event='stop',wall_time=3,run_id=a,message='定位复核停车'),
                dict(event='goal_task_policy',wall_time=4,run_id=b),
                dict(event='stop',wall_time=5,run_id=b,message='已到达')]
        p=self.folder/'navigation_events.jsonl'
        p.write_text('\n'.join(json.dumps(r) for r in rows)+'\n{"event":')
        result=self.logs.query({'run_id':a})
        self.assertEqual(len(result['runs']),2)
        self.assertEqual(len(result['timeline']),2)
        self.assertTrue(all(e['run_id']==a for e in result['timeline']))
        self.assertIn('定位复核停车',result['timeline'][-1]['text'])
        self.assertEqual(len(events(p)),5)

    def test_reject_paths_and_commands(self):
        for body in [{'session_id':'../../config'}, {'run_id':'x;touch /tmp/no'},
                     {'source':'config.json'}, {'source':'$(whoami)'}]:
            with self.assertRaises(ApiError):self.logs.query(body)

    def test_cached_history_survives_restart(self):
        (self.logs.root/'index.json').write_text(json.dumps({'nav_example':{'id':'nav_example','modified':12}}))
        (self.folder/'controller_server.log').write_text('controller failure\n')
        replacement=RuntimeLogs(self.robot)
        self.assertEqual(replacement.query({'source':'controller_server.log'})['text'],'controller failure\n')
        self.assertEqual(replacement.query({})['sessions'][0]['id'],'nav_example')

    def test_read_only_collector_incremental_copy(self):
        # Simulate bounded SSH reads and a remote log truncation.
        class Transport:
            reset = False
            def run(inner, command, timeout):
                return json.dumps({'sessions':[], 'chunks':[{'session':'nav_example',
                    'file':'controller_server.log','offset':0,'reset':inner.reset,'size':6,'data':'aGVsbG8K'}]})
        self.logs.transport=Transport()
        self.logs.collect()
        self.assertEqual((self.folder/'controller_server.log').read_text(),'hello\n')
        self.assertEqual(self.logs.query({})['archive']['files']['controller_server.log']['total'],6)
        self.logs.transport.reset=True
        self.logs.collect()
        self.assertEqual((self.folder/'controller_server.log').read_text(),'hello\n')
        self.assertTrue((self.folder/'controller_server.log.previous').exists())


if __name__ == '__main__':
    unittest.main()
