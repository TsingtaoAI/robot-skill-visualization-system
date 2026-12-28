"""Acquire two fresh preview frames; task validity remains in Inspection."""

import time


def capture_frames(token, request, get_json):
    camera = "http://127.0.0.1:8903"
    state = get_json(camera + "/status", token)
    seq = state.get("frame_id", -1)
    image = None
    meta = None
    until = time.monotonic() + 9
    for _ in range(2):
        while time.monotonic() < until:
            raw, headers = request(
                camera + "/frame?after=" + str(seq) + "&quality=photo", token, timeout=3
            )
            if raw and raw.startswith(b"\xff\xd8"):
                seq = int(headers.get("X-SEC-Frame-Id", -1))
                image = raw
                meta = headers
                break
        else:
            raise RuntimeError("相机没有返回新鲜画面")
    return image, meta, seq
