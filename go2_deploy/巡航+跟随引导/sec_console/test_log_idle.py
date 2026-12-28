import json
from unittest.mock import Mock,patch
from .test_runtime_logs import RuntimeLogTests


class IdleLogTests(RuntimeLogTests):
    def test_idle_waits_but_viewing_active_tasks_and_new_sessions_resume(self):
        self.robot.navigation.current=None
        self.logs.transport=Mock(run=Mock(return_value=json.dumps(dict(sessions=[],chunks=[]))))
        with patch('sec_console.runtime_logs.time.monotonic',return_value=100):
            self.assertTrue(self.logs.collection_due());self.logs.collect()
        with patch('sec_console.runtime_logs.time.monotonic',return_value=103):
            self.assertFalse(self.logs.collection_due())
        with patch('sec_console.runtime_logs.time.monotonic',return_value=131):
            self.assertTrue(self.logs.collection_due());self.logs.collect()
        self.robot.navigation.current={'id':'nav_example','active':False}
        with patch('sec_console.runtime_logs.time.monotonic',return_value=132):
            self.assertTrue(self.logs.collection_due());self.logs.collect()
        with patch('sec_console.runtime_logs.time.monotonic',return_value=135):
            self.assertFalse(self.logs.collection_due())
            self.logs.query({});self.assertTrue(self.logs.collection_due())
        with patch('sec_console.runtime_logs.time.monotonic',return_value=151):
            self.assertFalse(self.logs.collection_due())
            self.robot.navigation.current['active']=True
            self.assertTrue(self.logs.collection_due())

    def test_unchanged_archive_is_not_rewritten_and_discovery_preserves_progress(self):
        payload=dict(sessions=[dict(id='nav_example',modified=10)],chunks=[
            dict(session='nav_example',file='controller_server.log',offset=0,reset=False,size=0,data='')])
        self.logs.transport=Mock(run=Mock(return_value=json.dumps(payload)))
        with patch('sec_console.runtime_logs.atomic') as writer:
            self.logs.collect();self.assertEqual(writer.call_count,1)
            self.logs.collect();self.assertEqual(writer.call_count,1)
        self.assertEqual(self.logs.index['nav_example']['files']['controller_server.log'],dict(copied=0,total=0))

if __name__=='__main__':
    import unittest
    unittest.main()
