"""Exercise the voice wire protocol and retry boundary without a speaker."""
import io
import math
import struct
import subprocess
import sys
import threading
import time
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import patch

from sec_voice import audio_transport, play_wav


def sample(frames=22050):
    buf = io.BytesIO()
    pcm = b''.join(struct.pack('<h', int(8000 * math.sin(i / 9))) for i in range(frames))
    with wave.open(buf, 'wb') as wav:
        wav.setparams((1, 2, 22050, 0, 'NONE', 'not compressed'))
        wav.writeframes(pcm)
    return buf.getvalue()


class AudioTransportTests(unittest.TestCase):
    def test_compressed_upload_retains_duration_and_gain(self):
        wav = sample()
        packet = audio_transport.audio_packet(wav)
        self.assertLess(len(packet), len(wav) * 0.26)
        with patch.object(play_wav.os, 'write') as write:
            received = play_wav.receive_audio(io.BytesIO(packet + play_wav.PLAY).read)
            write.assert_called_once_with(1, play_wav.READY)
        with wave.open(io.BytesIO(received)) as decoded:
            self.assertEqual((decoded.getnframes(), decoded.getframerate()), (22050, 22050))
        original = play_wav.attenuate_wav(wav, 0.5)[1]
        output = play_wav.attenuate_wav(received, 0.5)[1]
        self.assertAlmostEqual(output['output_rms'] / original['output_rms'], 1, delta=0.01)

    def test_legacy_and_odd_length_wav(self):
        wav = sample(101)
        legacy = struct.pack('<I', len(wav)) + wav
        with patch.object(play_wav.os, 'write') as write:
            self.assertEqual(play_wav.receive_audio(io.BytesIO(legacy).read), wav)
            write.assert_not_called()
            packet = audio_transport.audio_packet(wav)
            self.assertEqual(play_wav.receive_audio(io.BytesIO(packet + play_wav.PLAY).read), wav)
            with self.assertRaises(ValueError):
                play_wav.receive_audio(io.BytesIO(packet).read)

    def setUp(self):
        self.voice = SimpleNamespace(
            cfg={'robot': {'remote_root': '/unused', 'ssh_host': 'test'}},
            cv=threading.Condition(), valid=lambda item: time.monotonic() < item['expires'],
        )
        self.item = {'expires': time.monotonic() + 20}

    def run_with_receivers(self, *scripts):
        real_popen = subprocess.Popen
        scripts = iter(scripts)
        self.launches = 0

        def launch(command, **kwargs):
            self.launches += 1
            return real_popen([sys.executable, '-B', '-c', next(scripts)], **kwargs)

        with patch.object(audio_transport.subprocess, 'Popen', launch):
            return audio_transport.play_remote(self.voice, sample(), self.item)

    # Use actual pipes and the actual receiver up to, but excluding, ALSA.
    receive = (
        'from sec_voice.play_wav import receive_audio\n'
        'import sys\n'
        'receive_audio(sys.stdin.buffer.read)\n'
    )

    def test_disconnect_before_ready_can_retry_once(self):
        ok = self.receive + 'print("SEC_VOICE_PLAYED", flush=True)'
        self.assertTrue(self.run_with_receivers('raise SystemExit(1)', ok))
        self.assertEqual(self.launches, 2)
        self.assertIsNone(self.voice.proc)

    def test_lost_final_receipt_never_replays(self):
        with self.assertRaisesRegex(RuntimeError, '未确认播放完成'):
            self.run_with_receivers(self.receive + 'raise SystemExit(1)')
        self.assertEqual(self.launches, 1)

    def test_cancel_before_commit_does_not_send_play(self):
        self.voice.valid = unittest.mock.Mock(side_effect=[True, False])
        self.assertFalse(self.run_with_receivers(self.receive + 'print("SEC_VOICE_PLAYED")'))
        self.assertEqual(self.launches, 1)

    def test_stalled_writer_has_a_deadline(self):
        with subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(3)'],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                with self.assertRaises(TimeoutError):
                    audio_transport.prepare_playback(proc, bytes(3000000), time.monotonic() + 0.1)
            finally:
                proc.terminate()
