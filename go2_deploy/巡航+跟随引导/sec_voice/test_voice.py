"""Focused offline checks: state transitions, mute race, deduplication, queue limits."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

from sec_voice.phrases import NavigationEvents, describe
import sec_voice.service as service

class VoiceChecks(unittest.TestCase):
    def snapshot(self, phase, moving, completed=None, lap=1):
        return dict(current={'id': 'session'}, run_id='run', state=phase, motion_enabled=moving,
                    plan={'goal': {'id': 'b', 'name': '终点'}},
                    patrol=dict(active=moving, lap=lap, completed=completed or [], waypoint_ids=['a', 'b']))

    def test_transitions_no_replay_or_false_completion(self):
        adapter = NavigationEvents()
        self.assertEqual(adapter.update(self.snapshot('arrived', False, ['a', 'b'])), [])
        adapter.update(self.snapshot('moving', True))
        events = adapter.update(self.snapshot('moving', True, ['a']))
        self.assertEqual([e['kind'] for e in events], ['arrival'])
        events = adapter.update(self.snapshot('arrived', False, ['a', 'b']))
        self.assertEqual([e['kind'] for e in events], ['completed'])
        self.assertEqual(adapter.update(self.snapshot('arrived', False, ['a', 'b'])), [])
        adapter.update(self.snapshot('moving', True))
        self.assertEqual(adapter.update(self.snapshot('error', False))[0]['kind'], 'interrupted')
        adapter.reset()
        self.assertEqual(adapter.update(self.snapshot('error', False)), [])

    def test_muting_during_synthesis_discards_result(self):
        old_root = service.ROOT
        with tempfile.TemporaryDirectory() as directory:
            service.ROOT = Path(directory)
            voice = service.Voice({}, 'test'); voice.configure({'enabled': True})
            started, release = threading.Event(), threading.Event(); played = []
            def synth(text): started.set(); release.wait(2); return b'audio'
            voice.synthesize = synth; voice.play = lambda *args: played.append(args)
            thread = threading.Thread(target=voice.worker); thread.start()
            voice.enqueue('待取消语音', 'cancel-test'); self.assertTrue(started.wait(1))
            voice.configure({'enabled': False}); release.set()
            deadline = time.monotonic() + 1
            while voice.current and time.monotonic() < deadline: time.sleep(.01)
            self.assertEqual(played, []); voice.close(); thread.join(1)
            for h in voice.log.handlers[:]: h.close(); voice.log.removeHandler(h)
        service.ROOT = old_root

    def test_limits_and_vlm_failure(self):
        old_root = service.ROOT
        with tempfile.TemporaryDirectory() as directory:
            service.ROOT = Path(directory)
            voice = service.Voice({}, 'test'); voice.configure({'enabled': True})
            for i in range(12): voice.enqueue('语音', str(i))
            self.assertEqual(len(voice.queue), 8)
            self.assertTrue(voice.enqueue('语音', '11')['duplicate'])
            voice.stop(); self.assertEqual(len(voice.queue), 0)
            for h in voice.log.handlers[:]: h.close(); voice.log.removeHandler(h)
        service.ROOT = old_root
        self.assertIn('无法判断', describe(dict(kind='inspection', name='观察点', success=False, analysis={})))

if __name__ == '__main__': unittest.main()
