"""Offline front adapter contract tests. No robot, SSH or camera is opened."""
import io
import json
import struct
import sys
import time
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from .front_transport import FrontCameraTransport, FrontFrameUnavailable, MAX_JPEG, camera_age, image_shape


def jpeg(size=(640, 360)):
    result = io.BytesIO()
    Image.new('RGB', size, (48, 80, 112)).save(result, 'JPEG')
    return result.getvalue()


class Response:
    def __init__(self, body=None, seq=1, age_ms=100, wait_ms=0, status=200, declared=None):
        self.data = io.BytesIO(jpeg() if body is None else body)
        self.status = status
        self.headers = {'Content-Length': str(len(self.data.getvalue()) if declared is None else declared),
                        'X-SEC-Frame-Id': str(seq), 'X-SEC-Frame-Age-Ms': str(age_ms),
                        'X-SEC-Frame-Wait-Ms': str(wait_ms)}
    def read1(self, n): return self.data.read(n)
    def __enter__(self): return self
    def __exit__(self, *_): self.data.close()


def make(opener=None, clock=lambda: 10.):
    return FrontCameraTransport('unused', '/tmp/person', 'fixture', opener=opener or Mock(return_value=Response()), clock=clock)


def result_packet(**changes):
    data = dict(version=1, width=640, height=480, request_id=1, source_frame=1,
                source='front_native', depth_available=False, bearing_calibrated=False,
                detections=[dict(id=0, box=[20, 60, 100, 300], confidence=.8, bearing_deg=0, distance_m=None)])
    data.update(changes)
    header = json.dumps(data).encode()
    image = jpeg((640, 480))
    return io.BytesIO(struct.pack('<II', len(header), len(image)) + header + image)


class FrontTests(unittest.TestCase):
    def test_constructor_is_passive_and_reuses_inference_engine(self):
        opener = Mock()
        with patch('subprocess.Popen') as spawn:
            transport = make(opener)
        spawn.assert_not_called(); opener.assert_not_called()
        command = transport.argv[-1]
        self.assertIn('/image_worker', command)
        self.assertIn('/models/yolo26n_fp16.engine', command)
        self.assertNotIn('camera_sample', command)
        self.assertNotIn('capture.py', command)

    def test_http_auth_incrementing_sequence_and_complete_shape(self):
        opener = Mock(side_effect=[Response(seq=4), Response(seq=5)])
        transport = make(opener)
        first, image, age = transport._camera_frame()
        second, _, _ = transport._camera_frame()
        self.assertEqual((first, second, image_shape(image), age), (4, 5, (640, 360), .1))
        request = opener.call_args_list[1].args[0]
        self.assertEqual(request.full_url, 'http://127.0.0.1:8903/frame?after=4')
        self.assertEqual(request.get_header('X-sec-token'), 'fixture')
        self.assertEqual(request.get_method(), 'GET')
        self.assertEqual(opener.call_args.kwargs['timeout'], 1.5)

    def test_http_unavailable_stale_repeat_truncated_and_bounds_rejected(self):
        cases = [Response(status=204), Response(status=503), Response(age_ms=1500),
                 Response(seq=0), Response(body=jpeg()[:-2]), Response(declared=MAX_JPEG+1),
                 Response(declared=len(jpeg())+10), Response(body=jpeg((2000, 100))),
                 Response(age_ms='nan'), Response(wait_ms=1000)]
        for response in cases:
            with self.subTest(status=response.status, headers=response.headers):
                transport = make(Mock(return_value=response)); transport.after = 0
                with self.assertRaises((ValueError, RuntimeError, TimeoutError, EOFError)):
                    transport._camera_frame()

    def test_http_body_budget_does_not_wait_for_complete_trickle(self):
        response = Response()
        transport = make(Mock(return_value=response), clock=Mock(side_effect=[10., 11.6]))
        with self.assertRaises(TimeoutError): transport._camera_frame()

    def test_timing_subtracts_server_wait_without_resetting_source_age(self):
        headers = {'X-SEC-Frame-Age-Ms': '200', 'X-SEC-Frame-Wait-Ms': '400'}
        self.assertAlmostEqual(camera_age(headers, .6), .4)
        for bad in ['nan', 'inf', '-1', None]:
            with self.assertRaises(ValueError): camera_age(dict(headers, **{'X-SEC-Frame-Age-Ms': bad}), .6)
        with self.assertRaises(ValueError): camera_age({}, .1)
        with self.assertRaises(ValueError): camera_age(headers, .1)

    def test_worker_result_binds_request_source_depth_and_camera_sequence(self):
        transport = make(); transport.process = object()
        transport._camera_frame = Mock(return_value=(42, jpeg(), .3))
        packet = result_packet()
        transport._read = lambda n, deadline: packet.read(n)
        transport._write = Mock()
        with patch('sec_person.front_transport.time.monotonic', side_effect=[49.8, 50., 50.2]):
            meta, image, age = transport.pull()
        self.assertEqual(meta['source_frame'], 42)
        self.assertEqual(meta['source'], 'front_native')
        self.assertFalse(meta['depth_available']); self.assertFalse(meta['bearing_calibrated'])
        self.assertEqual(image_shape(image), (640, 480))
        self.assertAlmostEqual(age, .5)
        sent = transport._write.call_args.args[0]
        request, length = struct.unpack('<II', sent[:8])
        self.assertEqual((request, length), (1, len(jpeg())))
        self.assertEqual(sent[8:], jpeg())

    def test_inference_cannot_make_old_frame_fresh_or_fabricate_depth(self):
        for changes in [dict(request_id=2), dict(source='rear_depth'), dict(depth_available=True),
                        dict(bearing_calibrated=True), dict(detections=[dict(id=0, box=[20,60,100,300],
                          confidence=.8, bearing_deg=0, distance_m=2.)])]:
            transport = make(); transport.process = object()
            transport._camera_frame = Mock(return_value=(1, jpeg(), .1))
            packet = result_packet(**changes)
            transport._read = lambda n, deadline: packet.read(n)
            transport._write = Mock()
            with self.assertRaises(ValueError): transport.pull()
        transport = make(); transport.process = object()
        transport._camera_frame = Mock(return_value=(1, jpeg(), .5))
        packet = result_packet(); transport._read = lambda n, deadline: packet.read(n)
        transport._write = Mock()
        with patch('sec_person.front_transport.time.monotonic', side_effect=[49.8, 50., 51.1]):
            with self.assertRaises(FrontFrameUnavailable): transport.pull()

    def test_empty_http_then_frame_reuses_detector_but_partial_packet_does_not(self):
        transport=make(Mock(side_effect=[Response(status=204),Response(seq=10),Response(seq=11)]))
        transport.process=object();transport._write=Mock()
        with self.assertRaises(FrontFrameUnavailable):transport.pull()
        transport._write.assert_not_called()
        packet=result_packet()
        transport._read=lambda n,deadline:packet.read(n)
        self.assertEqual(transport.pull()[0]['source_frame'],10)
        transport._read=Mock(side_effect=TimeoutError('partial reply'))
        with self.assertRaises(TimeoutError) as exc:transport.pull()
        self.assertNotIsInstance(exc.exception,FrontFrameUnavailable)

    def test_only_explicit_startup_waits_for_shared_camera_cold_start(self):
        transport = make(); transport.process = object()
        transport._camera_frame = Mock(side_effect=[TimeoutError('waiting'), (1, jpeg(), .1)])
        packet = result_packet(); transport._read = lambda n, deadline: packet.read(n)
        transport._write = Mock()
        with patch('sec_person.front_transport.time.sleep'):
            meta, _, _ = transport.pull(startup=True)
        self.assertEqual(meta['source_frame'], 1)
        self.assertEqual(transport._camera_frame.call_count, 2)
        transport._camera_frame = Mock(side_effect=TimeoutError('waiting'))
        transport._write.reset_mock()
        with self.assertRaises(TimeoutError): transport.pull()
        transport._write.assert_not_called()
        with patch('sec_person.front_transport.time.monotonic', side_effect=[10., 23.]):
            with self.assertRaises(TimeoutError): transport.pull(startup=True)
        transport._write.assert_not_called()

    def test_write_partial_retry_and_deadline(self):
        transport = make(); transport.process = Mock(); stream = transport.process.stdin
        with patch('sec_person.front_transport.select.select', return_value=([], [stream], [])), \
             patch('sec_person.front_transport.os.write', side_effect=[BlockingIOError(), 2, 3]) as write:
            transport._write(b'abcde', time.monotonic()+1)
        self.assertEqual(write.call_count, 3)
        with patch('sec_person.front_transport.select.select', return_value=([], [], [])):
            with self.assertRaises(TimeoutError): transport._write(b'a', time.monotonic()+.01)


@unittest.skipIf(sys.platform == 'win32', 'select on subprocess pipes is the Linux deployed path')
class PipeLifecycleTests(unittest.TestCase):
    def test_real_local_pipe_binary_roundtrip_and_eof_cleanup(self):
        transport = make()
        output = result_packet().getvalue()
        code = ('import sys,struct\n'
                "sys.stderr.write('fixture\\n');sys.stderr.flush()\n"
                "sys.stdout.buffer.write(b'R26\\n');sys.stdout.buffer.flush()\n"
                'header=sys.stdin.buffer.read(8)\n'
                'request,size=struct.unpack("<II",header)\n'
                'assert request==1\n'
                'assert len(sys.stdin.buffer.read(size))==size\n'
                'sys.stdout.buffer.write('+repr(output)+');sys.stdout.buffer.flush()\n'
                'assert sys.stdin.buffer.read()==b""\n')
        transport.argv = [sys.executable, '-B', '-u', '-c', code]
        transport.start(); process = transport.process
        try:
            meta, image, age = transport.pull()
            self.assertEqual(meta['source_frame'], 1)
            self.assertEqual(image_shape(image), (640,480))
            self.assertLess(age, 1.5)
        finally:
            transport.close()
        self.assertIsNotNone(process.poll())
        self.assertFalse(transport.stderr_thread.is_alive())
        self.assertIsNone(transport.process)
        transport.close()


if __name__ == '__main__': unittest.main()
