"""Bounded latest-cloud protocol shared by the passive source and viewer."""
import array
import json
import math
import struct
import sys
import uuid

MAX_POINTS = 6000
MAX_META = 4096
MAX_BODY = MAX_POINTS * 12
MAX_REQUEST = 2048
MAX_ID = 2 ** 53 - 1
SOURCES = {
    'raw': {'topic': '/utlidar/cloud', 'frame_id': 'utlidar_lidar'},
    'deskewed': {'topic': '/utlidar/cloud_deskewed', 'frame_id': 'odom'},
}


def integer(value, minimum=0, maximum=MAX_ID):
    return type(value) is int and minimum <= value <= maximum


def number(value, minimum=0, maximum=1e12):
    return type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum


def identifier(value):
    if not isinstance(value, str) or len(value) != 36:
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def parse_request(raw):
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= MAX_REQUEST:
        raise ValueError('Invalid lidar request size')
    value = json.loads(raw)
    if (not isinstance(value, dict) or set(value) != {'request_id', 'after'}
            or not integer(value.get('request_id')) or not integer(value.get('after'), -1)):
        raise ValueError('Invalid lidar request')
    return value


def validate(meta, body, request_id=None, after=None, stream_id=None, boot_id=None):
    """Validate bytes and optional receiver expectations before using a cloud."""
    if not isinstance(meta, dict) or meta.get('protocol') != 1 or type(meta.get('protocol')) is not int:
        raise ValueError('Invalid lidar protocol')
    if meta.get('kind') not in ('frame', 'waiting'):
        raise ValueError('Invalid lidar packet kind')
    if not integer(meta.get('request_id')) or not integer(meta.get('seq')):
        raise ValueError('Invalid lidar sequence')
    matched_source = any(meta.get('topic') == value['topic'] and meta.get('frame_id') == value['frame_id']
                         for value in SOURCES.values())
    if not identifier(meta.get('stream_id')) or not identifier(meta.get('boot_id')) or not matched_source:
        raise ValueError('Invalid lidar identity or frame')
    for expected, key in ((request_id, 'request_id'), (stream_id, 'stream_id'), (boot_id, 'boot_id')):
        if expected is not None and meta[key] != expected:
            raise ValueError('Lidar response identity mismatch')
    if (not isinstance(body, bytes) or len(body) > MAX_BODY
            or not number(meta.get('source_hz'), maximum=1000)
            or not number(meta.get('response_time_s'), maximum=10)
            or type(meta.get('sampled')) is not bool):
        raise ValueError('Invalid lidar timing or body')
    count = meta.get('points')
    if meta['kind'] == 'waiting':
        if (count != 0 or type(count) is not int or meta.get('source_points') != 0
                or type(meta.get('source_points')) is not int or body or meta.get('stamp') is not None
                or meta.get('source_age_s') is not None or meta['sampled']):
            raise ValueError('Waiting packet contains point evidence')
        return meta, body
    if (not integer(count, 1, MAX_POINTS) or not integer(meta.get('source_points'), count, 200000)
            or len(body) != count * 12 or not number(meta.get('stamp'), minimum=1e-9)
            or not number(meta.get('source_age_s'), maximum=10)
            or (after is not None and meta['seq'] <= after)):
        raise ValueError('Invalid lidar frame')
    points = array.array('f')
    points.frombytes(body)
    if sys.byteorder != 'little':
        points.byteswap()
    if not all(math.isfinite(value) for value in points):
        raise ValueError('Nonfinite lidar coordinates')
    return meta, body


def encode(meta, body=b''):
    validate(meta, body)
    header = json.dumps(meta, allow_nan=False, separators=(',', ':')).encode('utf-8')
    if len(header) > MAX_META:
        raise ValueError('Lidar header too large')
    return struct.pack('<II', len(header), len(body)) + header + body


def decode(meta_bytes, body):
    if not isinstance(meta_bytes, bytes) or not 1 <= len(meta_bytes) <= MAX_META:
        raise ValueError('Invalid lidar header size')
    return validate(json.loads(meta_bytes), body)
