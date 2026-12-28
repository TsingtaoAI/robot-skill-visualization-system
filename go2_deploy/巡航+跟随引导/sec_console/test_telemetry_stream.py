"""Real local subprocess transport tests; no SSH, robot, or motion."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from .telemetry_stream import TelemetryReader, worker_code, poll_delay


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.session=self.root/'nav_test'
        self.session.mkdir()
        self.file=self.session/'navigation_status.json'
        self.save(1)
        self.code=worker_code(str(self.root))
        popen=subprocess.Popen
        self.starts=[]
        def launch(argv,**kwargs):
            self.starts.append(argv)
            return popen([sys.executable,'-B','-u','-c',self.code],**kwargs)
        mock=patch('sec_console.telemetry_stream.subprocess.Popen',side_effect=launch)
        mock.start();self.addCleanup(mock.stop)
        self.reader=TelemetryReader('test')
        self.addCleanup(self.reader.close)

    def save(self,n):
        tmp=self.file.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(session_id='nav_test',n=n,xy=[0]*25000)))
        tmp.replace(self.file)

    def test_large_frames_reuse_process_and_read_latest_on_request(self):
        result = self.reader.read(self.session)
        self.assertEqual(result['snapshot']['n'],1)
        self.assertEqual(result['boot_id'], Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        self.save(3)
        self.assertEqual(self.reader.read(self.session)['snapshot']['n'],3)
        self.assertEqual(len(self.starts),1)
        self.assertIn('StrictHostKeyChecking=yes',self.starts[0])
        self.assertIn('none',self.starts[0])
        self.assertFalse((self.session/'lease.json').exists())

    def test_source_age_is_not_refreshed_by_polling(self):
        old=time.time()-10
        os.utime(self.file,(old,old))
        first=self.reader.read(self.session)['age_s']
        second=self.reader.read(self.session)['age_s']
        self.assertGreaterEqual(first,9.9)
        self.assertGreaterEqual(second,first)

    def test_reconnect_can_exceed_old_three_second_window(self):
        self.code='import time;time.sleep(3.1)\n'+worker_code(str(self.root))
        began=time.monotonic()
        self.assertEqual(self.reader.read(self.session)['snapshot']['n'],1)
        self.assertGreaterEqual(time.monotonic()-began,3.1)
        self.assertEqual(len(self.starts),1)
        self.assertGreaterEqual(self.reader.read(self.session)['age_s'],3.1)

    def test_timeout_discards_stream_and_reconnect_reads_new_snapshot(self):
        self.code='import time;time.sleep(5)'
        with self.assertRaises(TimeoutError):self.reader.read(self.session,timeout=.05)
        self.assertIsNone(self.reader.process)
        self.code=worker_code(str(self.root))
        self.save(2)
        self.assertEqual(self.reader.read(self.session)['snapshot']['n'],2)
        self.assertEqual(len(self.starts),2)

    def test_wrong_sequence_never_replaces_snapshot(self):
        self.code="import sys,json\nfor line in sys.stdin:print(json.dumps(dict(request_id=-1,result={})),flush=True)"
        with self.assertRaises(ValueError):self.reader.read(self.session)
        self.assertIsNone(self.reader.process)

    def test_wrong_session_and_path_escape_are_rejected(self):
        self.file.write_text(json.dumps(dict(session_id='other')))
        with self.assertRaisesRegex(RuntimeError,'identity'):self.reader.read(self.session)
        with self.assertRaisesRegex(RuntimeError,'invalid SEC'):self.reader.read(self.root.parent)

    def test_read_error_can_recover_without_stale_frame(self):
        self.file.write_text('broken')
        with self.assertRaises(RuntimeError):self.reader.read(self.session)
        self.save(7)
        self.assertEqual(self.reader.read(self.session)['snapshot']['n'],7)

    def test_cycle_scheduling_includes_read_time_and_backs_off_errors(self):
        self.assertAlmostEqual(poll_delay(1.,1.04),.16)
        self.assertEqual(poll_delay(1.,1.7),.02)
        self.assertAlmostEqual(poll_delay(1.,1.04,True),.96)
        self.assertEqual(poll_delay(1.,9.,True),.5)

    def test_light_read_never_requires_or_rewrites_control_snapshot(self):
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        display=self.session/'navigation_display.json'
        display.write_text(json.dumps(dict(session_id='nav_test',boot_id=boot,
                                           wall_time=time.time()-2,pose=[1,2,0])))
        self.file.write_text('bad control evidence')
        light=self.reader.read(self.session,display_only=True)
        self.assertNotIn('snapshot',light)
        self.assertGreaterEqual(light['display']['age_s'],2)
        self.assertEqual(self.file.read_text(),'bad control evidence')
        with self.assertRaises(RuntimeError):self.reader.read(self.session)
        self.save(5)
        full=self.reader.read(self.session)
        self.assertEqual(full['snapshot']['n'],5)
        self.assertGreater(full['display']['age_s'],light['display']['age_s'])

    def test_bad_or_old_boot_display_cannot_break_full_status(self):
        display=self.session/'navigation_display.json'
        for raw in ['broken','x'*64001,json.dumps(dict(session_id='nav_test',
                    boot_id='previous-boot',wall_time=time.time()))]:
            display.write_text(raw)
            result=self.reader.read(self.session)
            self.assertEqual(result['snapshot']['n'],1)
            self.assertIsNone(result['display'])
        self.assertEqual(len(self.starts),1)


if __name__=='__main__':unittest.main()
