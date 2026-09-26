#!/usr/bin/env python3
"""48kHz→16kHz 重采样管道：stdin 读 48kHz S16LE mono，stdout 写 16kHz S16LE mono。
插在 arecord 48kHz | voice_agent.py 16kHz 之间。"""
import sys
import numpy as np
from scipy.signal import resample_poly

IN_RATE = 48000
OUT_RATE = 16000
CHUNK = 480  # 10ms @ 48kHz = 480 samples
BYTES_PER = 2  # int16

def main():
    buf = bytearray()
    while True:
        data = sys.stdin.buffer.read(CHUNK * BYTES_PER)
        if not data:
            break
        buf.extend(data)
        # 处理完整的 48kHz 帧
        while len(buf) >= CHUNK * BYTES_PER:
            chunk = bytes(buf[:CHUNK * BYTES_PER])
            del buf[:CHUNK * BYTES_PER]
            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
            # 48k→16k = 1:3 降采样
            out = resample_poly(samples, 1, 3)
            out = np.clip(out, -32768, 32767).astype(np.int16)
            try:
                sys.stdout.buffer.write(out.tobytes())
                sys.stdout.buffer.flush()
            except BrokenPipeError:
                return
    # flush remaining
    if len(buf) >= 2:
        samples = np.frombuffer(bytes(buf), dtype=np.int16).astype(np.float32)
        out = resample_poly(samples, 1, 3)
        out = np.clip(out, -32768, 32767).astype(np.int16)
        try:
            sys.stdout.buffer.write(out.tobytes())
            sys.stdout.buffer.flush()
        except BrokenPipeError:
            return

if __name__ == "__main__":
    main()
