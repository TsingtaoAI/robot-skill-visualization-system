"""Bounded observation HTTP requests, independent of robot motion."""

import json
import urllib.request


def request(url, token=None, body=None, timeout=4):
    headers = {"X-SEC-Token": token} if token else {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return res.read(6000000), dict(res.headers)


def get_json(url, token, body=None, timeout=4):
    return json.loads(request(url, token, body, timeout)[0])
