import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from .log_window import EventWindow
from .runtime_logs import events, RuntimeLogs
from .test_runtime_logs import RuntimeLogTests


class WindowTests(unittest.TestCase):
    def test_append_partial_unicode_and_invalid_rows_match_full_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events'
            cache = EventWindow()
            chunks = [b'{"event":', '"停车"}\n'.encode(), b'[]\nbroken\n',
                      b'{"n":2}', b'\n{"n":', b'3}\n']
            for chunk in chunks:
                with path.open('ab') as stream: stream.write(chunk)
                self.assertEqual(cache.read(path), events(path))
            with patch.object(Path, 'open', side_effect=AssertionError('unchanged file read')):
                self.assertEqual(len(cache.read(path)), 3)

    def test_append_only_parses_new_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events'
            path.write_text('{"n":1}\n')
            cache = EventWindow(); cache.read(path)
            with path.open('a') as stream: stream.write('{"n":2}\n')
            with patch.object(cache, 'parse', wraps=cache.parse) as parse:
                self.assertEqual(cache.read(path), [{'n':1}, {'n':2}])
                self.assertEqual(parse.call_count, 1)

    def test_oversized_unfinished_line_is_bounded_and_does_not_invent_event(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'events'; path.write_bytes(b''); cache=EventWindow(limit=80)
            for part in [b'x'*60,b'x'*60,b'{"fake":1}',b'\n{"valid":2}\n']:
                with path.open('ab') as stream:stream.write(part)
                result=cache.read(path)
                self.assertLessEqual(len(cache.pending),80)
                self.assertNotIn({'fake':1},result)
            self.assertEqual(result,[{'valid':2}])

    def test_truncate_replace_same_size_rewrite_and_delete(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events'; cache = EventWindow()
            for content in ['{"n":100}\n', '{"n":2}\n', '{"n":3}\n']:
                previous = path.stat().st_mtime_ns if path.exists() else 0
                path.write_text(content)
                os.utime(path, ns=(previous + 1_000_000_000, previous + 1_000_000_000))
                self.assertEqual(cache.read(path), events(path))
            other=Path(folder)/'new'; other.write_text('{"n":4}\n'); other.replace(path)
            self.assertEqual(cache.read(path), [{'n':4}])
            path.unlink(); self.assertEqual(cache.read(path), [])

    def test_bounded_tail_matches_old_reader_at_every_byte_boundary(self):
        from .runtime_logs import tail
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'events'; path.write_bytes(b''); cache=EventWindow(limit=80)
            for i in range(100):
                chunk=json.dumps({'n':i, 'text':'墙'}).encode()+b'\n'
                for part in [chunk[:5],chunk[5:]]:
                    with path.open('ab') as stream:stream.write(part)
                    expected=[]
                    for line in tail(path,80).splitlines():
                        try:row=json.loads(line)
                        except ValueError:continue
                        if isinstance(row,dict):expected.append(row)
                    self.assertEqual(cache.read(path),expected)
                    self.assertLessEqual(len(cache.rows), 4)


class CompactLogTests(RuntimeLogTests):
    def test_compact_responses_keep_events_and_task_metadata(self):
        path=self.folder/'navigation_events.jsonl'
        path.write_text(json.dumps(dict(event='stop', wall_time=3, run_id='a'*32, message='停车原因'))+'\n')
        full=self.logs.query({})
        compact=self.logs.query({'compact':True})
        self.assertEqual(compact['timeline'][0]['text'],full['timeline'][0]['text'])
        self.assertNotIn('raw',compact['timeline'][0])
        (self.folder/'controller_server.log').write_text('controller output')
        raw=self.logs.query({'compact':True,'source':'controller_server.log'})
        self.assertEqual(raw['timeline'],[])
        self.assertEqual(raw['text'],'controller output')
        self.assertEqual(raw['runs'],full['runs'])

    def test_cache_has_bounded_session_count(self):
        for sid in ['nav_a','nav_b','nav_c']:self.logs.query({'session_id':sid})
        self.assertEqual(list(self.logs.event_windows),['nav_b','nav_c'])

if __name__=='__main__':unittest.main()
