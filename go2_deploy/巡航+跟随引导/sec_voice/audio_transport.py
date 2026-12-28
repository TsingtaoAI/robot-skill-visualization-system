"""Cancellable robot audio transport; never sends navigation commands."""
import io
import os
import select
import shlex
import signal
import struct
import subprocess
import time
import wave

from .play_wav import MAGIC, PLAY, READY


def audio_packet(wav):
    """Compress Piper mono PCM without changing its rate or duration."""
    rate = 0
    payload = wav
    with wave.open(io.BytesIO(wav)) as audio:
        frames = audio.getnframes()
        if (audio.getnchannels() == 1 and audio.getsampwidth() == 2
                and 8000 <= audio.getframerate() <= 48000 and frames % 2 == 0):
            try:
                import audioop
            except ImportError:
                pass  # Python 3.13+ can send the original WAV.
            else:
                pcm = audio.readframes(frames)
                if len(pcm) != frames * 2:
                    raise ValueError('truncated audio')
                payload, _ = audioop.lin2adpcm(pcm, 2, None)
                rate = audio.getframerate()
    return struct.pack('<4sII', MAGIC, len(payload), rate) + payload


def prepare_playback(proc, packet, deadline):
    """Bound both the SSH pipe write and the wait for the receiver."""
    fd = proc.stdin.fileno()
    os.set_blocking(fd, False)
    pending = memoryview(packet)
    while pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
            raise TimeoutError('音频上传超时')
        pending = pending[os.write(fd, pending):]
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
        raise TimeoutError('等待机载接收确认超时')
    if proc.stdout.read(1) != READY:
        raise ConnectionError('音频上传连接中断')


def terminate(proc):
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

def play_remote(voice, wav, item):
    robot = voice.cfg['robot']
    remote = robot['remote_root'].rstrip('/') + '/sec_voice/play_wav.py'
    command = [
        'ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
        '-o', 'ServerAliveInterval=4', '-o', 'ServerAliveCountMax=3',
        robot['ssh_host'], 'exec python3 -B ' + shlex.quote(remote),
    ]
    packet = audio_packet(wav)
    for attempt in range(2):
        with voice.cv:
            if not voice.valid(item):
                return False
            proc = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0, start_new_session=True,
            )
            voice.proc = proc
        try:
            try:
                deadline = min(item['expires'], time.monotonic() + 9)
                prepare_playback(proc, packet, deadline)
            except OSError as error:
                if attempt == 0:
                    continue
                terminate(proc)
                detail = proc.stderr.read().decode(errors='replace').strip()
                raise RuntimeError('机器狗语音上传失败：' + (detail[-220:] or str(error))) from error

            # Never resend after this point, even if the final receipt is lost.
            with voice.cv:
                if not voice.valid(item):
                    return False
                if proc.stdin.write(PLAY) != 1:
                    raise RuntimeError('机器狗语音播放确认发送失败')
            try:
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError('机器狗音频播放超时') from error
            if proc.returncode or b'SEC_VOICE_PLAYED' not in proc.stdout.read():
                detail = proc.stderr.read().decode(errors='replace').strip()
                raise RuntimeError('机器狗语音未确认播放完成：' + (detail[-220:] or '连接中断'))
            return True
        finally:
            terminate(proc)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                pipe.close()
            with voice.cv:
                if voice.proc is proc:
                    voice.proc = None
