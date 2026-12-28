"""Passive source/packet contracts without ROS, network or robot commands."""
import argparse
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import uuid

import numpy as np

from . import protocol
from .source import LatestCloud, duration_value, write_packet

BOOT = '60202678-1fbc-4c48-9b38-b479abc2fc37'
STREAM = '650cb7cb-9dbf-4e58-8d11-c093a9907f3a'


def message(count=3, sec=20, ns=0, endian='<', height=1, padding=0, frame_id='odom'):
    fields = [NS(name=name, datatype=7, count=1, offset=i*4) for i, name in enumerate(('x', 'y', 'z'))]
    width = count // height
    rows = []
    for row in range(height):
        values = [(float(i+1+row*width), .25, .5) for i in range(width)]
        rows.append(b''.join(struct.pack(endian+'fff', *p) for p in values)+b'x'*padding)
    return NS(header=NS(frame_id=frame_id, stamp=NS(sec=sec, nanosec=ns)), width=width,
              height=height, point_step=12, row_step=width*12+padding,
              data=b''.join(rows), fields=fields, is_bigendian=endian=='>')


def unpack(packet):
    a, b = struct.unpack('<II', packet[:8])
    assert len(packet) == 8+a+b
    return protocol.decode(packet[8:8+a], packet[8+a:])


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.source = LatestCloud(BOOT, STREAM, clock=lambda: self.now, source='deskewed')

    def reply(self, after=-1, wait=False):
        return self.source.reply(dict(request_id=2, after=after), self.now-.1, wait)

    def test_named_xyz_handles_big_endian_and_padded_rows(self):
        self.assertTrue(self.source.accept(message(6, endian='>', height=2, padding=8)))
        meta, raw = unpack(self.reply())
        points = np.frombuffer(raw, dtype='<f4').reshape(-1, 3)
        np.testing.assert_array_equal(points[:, 0], [1, 2, 3, 4, 5, 6])
        self.assertEqual(meta['frame_id'], 'odom')
        self.assertEqual(meta['topic'], '/utlidar/cloud_deskewed')
        self.assertFalse(meta['sampled'])

    def test_latest_only_sample_cap_preserves_source_count_and_uniform_extent(self):
        self.assertTrue(self.source.accept(message(10500)))
        self.now += .066
        self.assertTrue(self.source.accept(message(10600, ns=66000000)))
        meta, raw = unpack(self.reply())
        self.assertEqual((meta['seq'], meta['points'], meta['source_points']), (2, 6000, 10600))
        self.assertTrue(meta['sampled'])
        points = np.frombuffer(raw, dtype='<f4').reshape(-1, 3)
        np.testing.assert_array_equal(points[[0, -1], 0], [1, 10600])
        self.assertAlmostEqual(meta['source_hz'], 1/.066)

    def test_receipt_age_is_local_duration_not_source_epoch(self):
        self.source.accept(message(sec=1782345678))
        self.now += .12
        meta, _ = unpack(self.reply())
        self.assertAlmostEqual(meta['source_age_s'], .12)
        self.assertEqual(meta['stamp'], 1782345678)
        self.assertAlmostEqual(meta['response_time_s'], .1)

    def test_stale_or_already_delivered_frames_wait_without_point_evidence(self):
        self.source.accept(message())
        self.assertIsNone(self.reply(after=1))
        self.now += .5
        self.assertIsNone(self.reply())
        meta, raw = unpack(self.reply(wait=True))
        self.assertEqual((meta['kind'], meta['seq'], meta['points'], raw), ('waiting', 1, 0, b''))
        self.assertIsNone(meta['stamp'])
        self.assertIsNone(meta['source_age_s'])

    def test_regression_discards_previous_frame_and_does_not_restart_sequence(self):
        self.source.accept(message(sec=30))
        self.assertFalse(self.source.accept(message(sec=29)))
        self.assertIsNone(self.source.latest)
        self.assertIsNone(self.reply())
        self.assertFalse(self.source.accept(message(sec=30)))
        self.assertTrue(self.source.accept(message(sec=31)))
        meta, _ = unpack(self.reply())
        self.assertEqual(meta['seq'], 2)
        self.assertEqual(meta['stream_id'], STREAM)

    def test_invalid_layout_rejected_before_geometry_parser(self):
        bad = []
        for name, value in [('width', 1000000000), ('row_step', 1), ('height', 0),
                            ('point_step', 4096), ('data', b'bad')]:
            item = message();setattr(item, name, value);bad.append(item)
        item = message();item.fields[0].offset = 99;bad.append(item)
        item = message();item.fields.append(item.fields[0]);bad.append(item)
        item = message();item.header.frame_id = 'utlidar_lidar';bad.append(item)
        item = message();item.header.stamp.nanosec = 1000000000;bad.append(item)
        with patch('sec_slam2d.geometry.xyz', side_effect=AssertionError('must reject before decoding')):
            for item in bad:
                with self.subTest(item=item):
                    self.assertFalse(self.source.accept(item))
        self.assertEqual(self.source.seq, 0)

    def test_nonfinite_and_zero_points_filtered_without_inventing_measurements(self):
        cloud = message()
        cloud.data = struct.pack('<9f', float('nan'), 1, 1, 0, 0, 0, 2, .5, .2)
        self.assertTrue(self.source.accept(cloud))
        meta, raw = unpack(self.reply())
        self.assertEqual((meta['points'], meta['source_points']), (1, 3))
        self.assertEqual(len(raw), 12)

    def test_new_source_changes_stream_identity(self):
        a, b = LatestCloud(BOOT), LatestCloud(BOOT)
        self.assertNotEqual(a.stream_id, b.stream_id)
        self.assertEqual(str(uuid.UUID(a.stream_id)), a.stream_id)

    def test_default_raw_preserves_sensor_coordinates_without_accumulation(self):
        source = LatestCloud(BOOT, STREAM, clock=lambda: self.now)
        first = message(count=4100, frame_id='utlidar_lidar')
        self.assertTrue(source.accept(first))
        self.now += .07
        second = message(count=4150, ns=70000000, frame_id='utlidar_lidar')
        self.assertTrue(source.accept(second))
        meta, raw = unpack(source.reply(dict(request_id=1, after=-1), self.now-.01))
        self.assertEqual((meta['topic'], meta['frame_id']), ('/utlidar/cloud', 'utlidar_lidar'))
        self.assertEqual((meta['points'], meta['source_points']), (4150, 4150))
        self.assertFalse(meta['sampled'])
        np.testing.assert_array_equal(np.frombuffer(raw, dtype='<f4').reshape(-1, 3)[0], [1., .25, .5])

    def test_each_source_rejects_the_other_frame_and_unknown_source(self):
        raw = LatestCloud(BOOT)
        self.assertFalse(raw.accept(message(frame_id='odom')))
        self.assertFalse(self.source.accept(message(frame_id='utlidar_lidar')))
        with self.assertRaises(ValueError):
            LatestCloud(BOOT, source='map')


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(protocol=1, kind='frame', request_id=3, stream_id=STREAM,
                         boot_id=BOOT, frame_id='odom', topic='/utlidar/cloud_deskewed', seq=5, stamp=1234.2,
                         points=1, source_points=1, source_hz=15., source_age_s=.05,
                         response_time_s=.02, sampled=False)
        self.body = struct.pack('<fff', 1., 2., 3.)

    def test_little_endian_frame_round_trip_and_expected_identity(self):
        packet = protocol.encode(self.meta, self.body)
        meta, body = unpack(packet)
        self.assertEqual(meta, self.meta)
        self.assertEqual(body, self.body)
        protocol.validate(meta, body, request_id=3, after=4, stream_id=STREAM, boot_id=BOOT)
        for changed in [dict(request_id=4), dict(after=5), dict(stream_id=str(uuid.uuid4())), dict(boot_id=str(uuid.uuid4()))]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                protocol.validate(meta, body, **changed)

    def test_bad_metadata_and_nan_never_reach_renderer(self):
        cases = [('protocol', True), ('seq', True), ('points', 6001), ('points', 0),
                 ('source_points', 0), ('frame_id', 'map'), ('stream_id', ''),
                 ('stamp', float('nan')), ('source_hz', float('inf')),
                 ('source_age_s', -1), ('response_time_s', '0'), ('sampled', 0)]
        for key, value in cases:
            meta = dict(self.meta, **{key: value})
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                protocol.encode(meta, self.body)
        with self.assertRaises(ValueError):
            protocol.encode(self.meta, struct.pack('<fff', 1, float('nan'), 3))
        with self.assertRaises(ValueError):
            protocol.encode(self.meta, self.body+b'x')
        with self.assertRaises(ValueError):
            protocol.decode(b' '*4097, b'')

    def test_requests_are_small_objects_with_integer_identity(self):
        self.assertEqual(protocol.parse_request(b'{"request_id":1,"after":-1}'), dict(request_id=1, after=-1))
        for raw in [b'[]', b'{}', b'{"request_id":true,"after":-1}', b'{"request_id":1,"after":-2}',
                    b'{"request_id":1,"after":1,"extra":0}', b' '*2049]:
            with self.subTest(raw=raw[:80]), self.assertRaises(ValueError):
                protocol.parse_request(raw)

    def test_waiting_cannot_carry_stale_coordinates(self):
        meta = dict(self.meta, kind='waiting', points=0, source_points=0, stamp=None, source_age_s=None)
        protocol.encode(meta)
        for key, value in [('points', True), ('source_points', True), ('stamp', 12), ('source_age_s', .1), ('sampled', True)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                protocol.encode(dict(meta, **{key: value}))
        with self.assertRaises(ValueError):
            protocol.encode(meta, self.body)

    def test_topic_and_frame_are_an_exact_pair_for_both_sources(self):
        for source in protocol.SOURCES.values():
            changed = dict(self.meta, **source)
            parsed, _ = unpack(protocol.encode(changed, self.body))
            self.assertEqual((parsed['topic'], parsed['frame_id']), (source['topic'], source['frame_id']))
        for topic, frame in [('/utlidar/cloud', 'odom'), ('/utlidar/cloud_deskewed', 'utlidar_lidar'),
                             ('/utlidar/cloud_base', 'base_link'), ('/utlidar/cloud', 'map')]:
            with self.subTest(topic=topic, frame=frame), self.assertRaises(ValueError):
                protocol.encode(dict(self.meta, topic=topic, frame_id=frame), self.body)
        missing = dict(self.meta);missing.pop('topic')
        with self.assertRaises(ValueError):
            protocol.encode(missing, self.body)


class BoundedIoTests(unittest.TestCase):
    def test_partial_nonblocking_writes_and_timeout(self):
        with patch('sec_lidar.source.select.select', return_value=([], [8], [])), \
             patch('sec_lidar.source.os.write', side_effect=[2, BlockingIOError(), 2]) as write:
            write_packet(8, b'abcd')
        self.assertEqual(write.call_count, 3)
        with patch('sec_lidar.source.time.monotonic', side_effect=[10., 11.1]), self.assertRaises(TimeoutError):
            write_packet(8, b'x')

    def test_stop_interrupts_write_and_cli_duration_is_bounded(self):
        with self.assertRaises(InterruptedError):
            write_packet(8, b'x', stopped=lambda: True)
        self.assertEqual(duration_value('1200'), 1200)
        for value in ['nan', 'inf', '0', '1201']:
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                duration_value(value)


@unittest.skipUnless(os.name == 'posix', 'Source process requires Linux ROS pipe semantics')
class SourceProcessTests(unittest.TestCase):
    """Run the actual entrypoint against an in-process fake ROS reader."""
    FIXTURE = r'''
import sys,time,types,struct
from types import SimpleNamespace as NS
import sec_lidar.source as source
node=NS()
node.callback=None
counter=[0]
def subscribe(typ,topic,callback,qos):
 assert topic==EXPECTED_TOPIC and qos.depth==1
 node.callback=callback
def create(name,**kwargs):
 assert kwargs==dict(enable_rosout=False,start_parameter_services=False)
 return node
node.create_subscription=subscribe
node.destroy_node=lambda:None
def spin(node,timeout_sec):
 time.sleep(timeout_sec);counter[0]+=1
 fields=[NS(name=n,datatype=7,count=1,offset=i*4) for i,n in enumerate(('x','y','z'))]
 count=POINT_COUNT
 cloud=NS(header=NS(frame_id=EXPECTED_FRAME,stamp=NS(sec=20,nanosec=counter[0]*1000000)),
  width=count,height=1,point_step=12,row_step=count*12,data=struct.pack('<fff',1.,2.,3.)*count,
  fields=fields,is_bigendian=False)
 node.callback(cloud)
ros=types.ModuleType('rclpy')
ros.init=lambda **kwargs:print('ROS diagnostics fixture',flush=True)
ros.create_node=create;ros.spin_once=spin;ros.ok=lambda:True;ros.shutdown=lambda:None
qos=types.ModuleType('rclpy.qos')
qos.QoSProfile=lambda **kwargs:NS(**kwargs);qos.ReliabilityPolicy=NS(BEST_EFFORT='best_effort')
sys.modules['rclpy']=ros;sys.modules['rclpy.qos']=qos
sys.modules['sensor_msgs']=types.ModuleType('sensor_msgs')
msg=types.ModuleType('sensor_msgs.msg');msg.PointCloud2=object;sys.modules['sensor_msgs.msg']=msg
IDLE_CLOCK
source.main(ARGUMENTS)
'''

    def process(self, count=3, arguments=None, idle_clock=''):
        args = arguments or []
        source = args[args.index('--source')+1] if '--source' in args else 'raw'
        code = self.FIXTURE.replace('POINT_COUNT', str(count)).replace('ARGUMENTS', repr(args))
        code = code.replace('EXPECTED_TOPIC', repr(protocol.SOURCES[source]['topic']))
        code = code.replace('EXPECTED_FRAME', repr(protocol.SOURCES[source]['frame_id']))
        code = code.replace('IDLE_CLOCK', idle_clock)
        return subprocess.Popen([sys.executable, '-B', '-c', code], cwd=Path(__file__).resolve().parents[1],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def read_pipe(self, stream, size):
        data = bytearray();deadline = time.monotonic()+3
        while len(data) < size:
            left = deadline-time.monotonic()
            self.assertGreater(left, 0, 'Source reply deadline')
            self.assertTrue(select.select([stream], [], [], left)[0], 'Source reply deadline')
            chunk = os.read(stream.fileno(), size-len(data))
            self.assertTrue(chunk, 'Source closed before reply')
            data.extend(chunk)
        return bytes(data)

    def test_binary_stdout_and_eof_cleanup(self):
        p = self.process()
        stdout, stderr = p.communicate(b'{"request_id":1,"after":-1}\n', timeout=5)
        # communicate closes stdin immediately. A source can see EOF before a
        # sample arrives; use a live pipe below to require an actual reply.
        self.assertEqual(p.returncode, 0)
        self.assertIn(b'ROS diagnostics fixture', stderr)
        for args, name in [([], 'raw'), (['--source', 'deskewed'], 'deskewed')]:
            p = self.process(arguments=args)
            try:
                p.stdin.write(b'{"request_id":2,"after":-1}\n');p.stdin.flush()
                a, b = struct.unpack('<II', self.read_pipe(p.stdout, 8))
                meta, body = protocol.decode(self.read_pipe(p.stdout, a), self.read_pipe(p.stdout, b))
                self.assertEqual(meta['request_id'], 2)
                self.assertEqual(meta['topic'], protocol.SOURCES[name]['topic'])
                self.assertEqual(meta['frame_id'], protocol.SOURCES[name]['frame_id'])
                self.assertEqual(len(body), 36)
                p.stdin.close();p.wait(timeout=3)
                self.assertEqual(p.returncode, 0)
                self.assertIn(b'ROS diagnostics fixture', p.stderr.read())
            finally:
                if p.poll() is None:p.kill();p.wait(timeout=2)
                for stream in (p.stdin,p.stdout,p.stderr):stream.close()

    def test_no_requests_and_duration_both_terminate_without_eof(self):
        for kwargs in [dict(arguments=['--duration','.1']),
                       dict(idle_clock="tick=[100.];\ndef clock():tick[0]+=6;return tick[0]\nsource.time.monotonic=clock")]:
            p = self.process(**kwargs)
            try:
                p.wait(timeout=4)
                self.assertEqual(p.returncode, 0)
                self.assertEqual(p.stdout.read(), b'')
            finally:
                if p.poll() is None:p.kill();p.wait(timeout=2)
                for stream in (p.stdin,p.stdout,p.stderr):stream.close()

    def test_unread_output_has_a_deadline(self):
        p = self.process(count=6000)
        try:
            p.stdin.write(b'{"request_id":3,"after":-1}\n');p.stdin.flush()
            p.wait(timeout=4)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(b'Lidar output blocked', p.stderr.read())
        finally:
            if p.poll() is None:p.kill();p.wait(timeout=2)
            for stream in (p.stdin,p.stdout,p.stderr):stream.close()


if __name__ == '__main__':
    unittest.main()
