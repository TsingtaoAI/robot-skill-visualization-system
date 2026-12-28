"""SEC audio-only receiver for Python 3.8+. No robot control dependencies.

Legacy: uint32 length and WAV. V2: magic, payload length, ADPCM sample rate
(zero for WAV), payload. Wait for a commit before playing a V2 upload.
EOF after payload cancels playback. Disconnect and a 35s watchdog stop aplay.
"""
import fcntl
import io
import os
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave

MAGIC = b'SVC2'
READY = b'\x06'
PLAY = b'\x01'


def receive_audio(exact):
    prefix = exact(4)
    if prefix == MAGIC:
        size, rate = struct.unpack('<II', exact(8))
    else:
        size, = struct.unpack('<I', prefix)
        rate = 0
    if rate:
        # Each ADPCM byte encodes two mono, signed 16-bit samples.
        import audioop
        if not 0 < size <= (3000000 - 44) // 4 or size * 2 > 30 * rate:
            raise ValueError('invalid ADPCM duration or size')
        if not 8000 <= rate <= 48000:
            raise ValueError('invalid ADPCM sample rate')
        pcm, _ = audioop.adpcm2lin(exact(size), 2, None)
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as out:
            out.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
            out.writeframes(pcm)
        payload = buffer.getvalue()
    else:
        if not 44 <= size <= 3000000:
            raise ValueError('invalid audio size')
        payload = exact(size)
    with wave.open(io.BytesIO(payload)) as wav:
        if wav.getnframes() / wav.getframerate() > 30:
            raise ValueError('audio exceeds 30 seconds')
    if prefix == MAGIC:
        # An interrupted upload can safely be retried until the sender commits.
        os.write(1, READY)
        if exact(1) != PLAY:
            raise ValueError('playback not confirmed')
    return payload


def attenuate_wav(payload, gain):
    """Scale PCM samples before aplay; do not depend on USB mixer firmware."""
    import audioop
    import math
    if type(gain) not in (int, float) or not math.isfinite(gain) or not 0 <= gain <= 1:
        raise ValueError('invalid software audio gain')
    with wave.open(io.BytesIO(payload), 'rb') as source:
        params = source.getparams()
        width = source.getsampwidth()
        raw = source.readframes(source.getnframes())
    # WAV 8-bit PCM is unsigned; audioop expects signed samples.
    signed = audioop.bias(raw, 1, -128) if width == 1 else raw
    scaled = audioop.mul(signed, width, gain)
    level = dict(software_gain=gain, input_rms=audioop.rms(signed, width),
                 output_rms=audioop.rms(scaled, width))
    encoded = audioop.bias(scaled, 1, 128) if width == 1 else scaled
    result = io.BytesIO()
    with wave.open(result, 'wb') as output:
        output.setparams(params)
        output.writeframes(encoded)
    return result.getvalue(), level

def main():
    signal.signal(signal.SIGHUP, lambda *args: (_ for _ in ()).throw(SystemExit(1)))
    def exact(n):
        data = bytearray()
        while len(data) < n:
            if not select.select([0], [], [], 5)[0]:
                raise TimeoutError('audio upload timed out')
            part = os.read(0, n - len(data))
            if not part:
                raise EOFError('audio upload disconnected')
            data.extend(part)
        return bytes(data)
    payload = receive_audio(exact)
    lock = open('/tmp/sec_voice_playback.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    disconnected = threading.Event()
    def watch():
        try:
            os.read(0, 1)
        finally:
            disconnected.set()
    threading.Thread(target=watch, daemon=True).start()
    with tempfile.NamedTemporaryFile(prefix='sec_voice_', suffix='.wav') as f:
        # Apply saved gain once per boot/config change. Later playback must
        # preserve hardware/software volume adjustments instead of restoring 100%.
        from pathlib import Path
        import json
        settings = Path(__file__).with_name('volume.json')
        volume = json.loads(settings.read_text()) if settings.exists() else {'main_percent': 80}
        percent = volume.get('main_percent', 80)
        if type(percent) is not int or not 0 <= percent <= 100:
            raise ValueError('invalid playback volume')
        payload, level = attenuate_wav(payload, volume.get('software_gain', 0.2))
        f.write(payload); f.flush()
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        marker = Path(__file__).with_name('.volume_boot')
        applied = boot + ':' + str(percent)
        initial = not marker.exists() or marker.read_text() != applied
        controls = [('PCM,0', [str(percent)+'%', 'unmute']), ('PCM,1', ['100%'])] if initial else [('PCM,0', ['unmute'])]
        for control, values in controls:
            result = subprocess.run(['amixer', '-c', 'MCP01', 'sset', control] + values,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3)
            if result.returncode:
                raise RuntimeError('MCP01 playback volume setup failed: ' + result.stderr.decode(errors='replace')[-200:])
        if initial: marker.write_text(applied)
        if disconnected.is_set():
            raise RuntimeError('playback cancelled before audio started')
        proc = subprocess.Popen(['aplay', '-q', '-D', 'plughw:MCP01,0', f.name], stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 35
            while proc.poll() is None:
                if disconnected.wait(.05) or time.monotonic() > deadline:
                    raise RuntimeError('playback cancelled or timed out')
            if proc.returncode:
                raise RuntimeError('aplay failed: ' + str(proc.returncode))
            level.update(hardware_percent=percent, output_device='plughw:MCP01,0',
                         wall_time=time.time(), completed=True)
            # Metadata only: proves the actual receiver applied attenuation.
            diagnostic = Path(__file__).with_name('last_playback_gain.json')
            temp = diagnostic.with_suffix('.tmp')
            temp.write_text(json.dumps(level)); temp.replace(diagnostic)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=1)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    print('SEC_VOICE_PLAYED', flush=True)

if __name__ == '__main__':
    main()
