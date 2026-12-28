"""Adapter contract tests: local doubles/pipes only, no robot or GI dependency."""
import subprocess
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import camera_capture as capture
from .camera_service import Camera


class BackendTests(unittest.TestCase):
    def test_native_source_starts_before_opencv_and_import_failure_cleans_up(self):
        original_import=__import__
        for backend in ('sdk_snapshot','unitree_udp'):
            calls=[];lock=Mock();native=Mock()
            def native_start(*args,**kwargs):
                calls.append('native')
                return native
            def importing(name,*args,**kwargs):
                if name=='cv2':
                    calls.append('opencv')
                    raise ImportError('fixture OpenCV failure')
                return original_import(name,*args,**kwargs)
            with self.subTest(backend=backend), \
                 patch.object(capture.sys,'argv',['capture.py','--pull-preview','--backend',backend]), \
                 patch('builtins.open',return_value=lock),patch.object(capture.fcntl,'flock'), \
                 patch.object(capture.signal,'signal'),patch('builtins.__import__',side_effect=importing), \
                 patch.object(capture.subprocess,'Popen',side_effect=native_start), \
                 patch.object(capture,'UnitreeUdpSource',side_effect=native_start):
                with self.assertRaisesRegex(ImportError,'OpenCV failure'):
                    capture.main()
            self.assertEqual(calls,['native','opencv'])
            lock.close.assert_called_once()
            if backend=='sdk_snapshot':
                native.terminate.assert_called_once()
                native.stdout.close.assert_called_once()
            else:native.close.assert_called_once()

    def test_default_and_explicit_settings_reject_pipeline_injection(self):
        self.assertEqual(capture.backend_settings(),('sdk_snapshot','eth0'))
        self.assertEqual(capture.backend_settings({'backend':'unitree_udp','interface':'enp2s0'}),
                         ('unitree_udp','enp2s0'))
        for settings in ([],{'backend':'auto'},{'backend':'rtsp'},
                         {'interface':'eth0 ! fakesink'},{'interface':'x'*16},{'interface':True}):
            with self.subTest(settings=settings),self.assertRaises(ValueError):
                capture.backend_settings(settings)
        with self.assertRaises(ValueError):
            Camera({'robot':{},'camera':{'backend':'auto'}},autostart=False)

    def test_queue_does_not_relabel_old_or_unknown_pts(self):
        none=2**64-1
        self.assertEqual(capture.receiver_age_ns(800000000,1000000000,none),200000000)
        self.assertEqual(capture.receiver_age_ns(1050000000,1000000000,none),0)
        for pts,running in ((none,1000000000),(0,None),(0,500000000),
                            (1000000000,0),(-1,0),(0,-1)):
            with self.subTest(pts=pts,running=running):
                self.assertIsNone(capture.receiver_age_ns(pts,running,none))

    @staticmethod
    def source_fixture():
        gst=Mock()
        gst.CLOCK_TIME_NONE=2**64-1
        source=capture.UnitreeUdpSource('eth0',gst=gst)
        source.pipeline.get_clock.return_value.get_time.return_value=2000000000
        source.pipeline.get_base_time.return_value=1000000000
        source.numpy=Mock()
        source.numpy.frombuffer.return_value.reshape.return_value.copy.return_value=b'new-pixels'
        sample=Mock()
        sample.get_segment.return_value.to_running_time.return_value=600000000
        buffer=sample.get_buffer.return_value
        buffer.pts=4600000000  # Segment must convert stream epoch to running time.
        buffer.map.return_value=(True,SimpleNamespace(data=bytes(1280*720*3)))
        sample.get_caps.return_value.get_structure.return_value.get_value.side_effect={
            'width':1280,'height':720,'format':'BGR'}.__getitem__
        return source,sample,buffer,gst

    def test_segment_age_survives_copy_and_duplicate_frames_are_rejected(self):
        source,sample,buffer,gst=self.source_fixture()
        with patch.object(capture.time,'monotonic',return_value=10.):
            source.accept_sample(sample)
            self.assertEqual(source.get(-1),(1,9.6,b'new-pixels'))
            source.accept_sample(sample)
        self.assertEqual(source.sequence,1)
        buffer.unmap.assert_called_once()
        sample.get_segment.return_value.to_running_time.assert_called_with(gst.Format.TIME,4600000000)
        with patch.object(capture.time,'monotonic',return_value=10.2):
            self.assertIsNone(source.get(-1,timeout=0))
        sample.get_segment.return_value.to_running_time.return_value=100000000
        source.accept_sample(sample)
        self.assertEqual(source.sequence,1)
        source.close()

    def test_unknown_pts_is_not_published_and_bad_format_unmaps(self):
        source,sample,buffer,gst=self.source_fixture()
        buffer.pts=gst.CLOCK_TIME_NONE
        source.accept_sample(sample)
        buffer.map.assert_not_called()
        self.assertEqual(source.sequence,0)
        buffer.pts=1
        buffer.map.return_value=(True,SimpleNamespace(data=b'bad-stride'))
        with self.assertRaisesRegex(ValueError,'stride'):
            source.accept_sample(sample)
        buffer.unmap.assert_called_once()
        self.assertEqual(source.sequence,0)
        source.close()

    def test_udp_reply_keeps_protocol_and_requested_photo_quality(self):
        source,sample,_,_=self.source_fixture()
        with patch.object(capture.time,'monotonic',return_value=10.):
            source.accept_sample(sample)
            encode=Mock(return_value=b'jpeg')
            meta,payload=capture.pull_reply(source,dict(request_id=7,width=960,quality=75),encode)
        self.assertEqual(payload,b'jpeg')
        self.assertEqual((meta['protocol'],meta['sequence'],meta['request_id']),(2,1,7))
        self.assertEqual(meta['backend'],'unitree_udp')
        self.assertEqual(meta['age_origin'],'gst_receiver_running_time')
        self.assertAlmostEqual(meta['source_age_s'],.4)
        encode.assert_called_once_with(b'new-pixels',960,75)
        source.close()

    def test_decoder_end_invalidates_latest_frame(self):
        source,_,_,gst=self.source_fixture()
        gst.MessageType.ERROR=1;gst.MessageType.EOS=2
        source.bus.pop_filtered.return_value=object()
        source.put(b'old')
        source.drain_udp()
        self.assertIsNone(source.latest)
        with self.assertRaises(EOFError):source.get(-1,timeout=0)
        source.close()

    def test_no_packets_can_be_cancelled_without_waiting_for_network(self):
        source,_,_,gst=self.source_fixture()
        gst.MessageType.ERROR=1;gst.MessageType.EOS=2
        source.bus.pop_filtered.return_value=None
        pulled=threading.Event()
        def try_pull(name,timeout):
            self.assertEqual((name,timeout),('try-pull-sample',100000000))
            pulled.set()
            time.sleep(.02)
            return None
        source.sink.emit.side_effect=try_pull
        source.start(Mock())
        self.assertTrue(pulled.wait(1))
        source.close()
        self.assertFalse(source.thread.is_alive())
        source.pipeline.set_state.assert_called_with(gst.State.NULL)
        self.assertIsNone(source.latest)

    def test_selected_udp_failure_never_launches_sdk_and_releases_lock(self):
        lock=Mock()
        with patch.object(capture.sys,'argv',['capture.py','--pull-preview','--backend','unitree_udp']), \
             patch('builtins.open',return_value=lock),patch.object(capture.fcntl,'flock'), \
             patch.object(capture.signal,'signal'),patch.object(capture.subprocess,'Popen') as popen, \
             patch.object(capture,'UnitreeUdpSource',side_effect=RuntimeError('missing decoder')):
            with self.assertRaisesRegex(RuntimeError,'missing decoder'):
                capture.main()
        popen.assert_not_called()
        lock.close.assert_called_once()


class CameraBackendPipeTests(unittest.TestCase):
    def test_default_command_stays_compatible_with_installed_sdk_capture(self):
        commands=[];attempted=threading.Event()
        def unavailable(command,**kwargs):
            commands.append(command)
            attempted.set()
            raise OSError('fixture transport unavailable')
        camera=Camera({'robot':{'ssh_host':'unused','remote_root':'/unused'}},autostart=False)
        with patch('sec_console.camera_service.subprocess.Popen',side_effect=unavailable):
            camera.start_workers();camera.touch()
            try:
                self.assertTrue(attempted.wait(1))
                self.assertTrue(commands[0][-1].endswith('capture.py --pull-preview'))
                self.assertNotIn('--backend',commands[0][-1])
                self.assertEqual(camera.info()['age_origin'],'sdk_receipt_plus_round_trip')
            finally:camera.close(timeout=4)

    def test_configured_udp_metadata_and_photo_contract_through_local_pipe(self):
        code='''import json,sys,struct
for seq,line in enumerate(sys.stdin,1):
 r=json.loads(line)
 m=dict(protocol=2,request_id=r['request_id'],sequence=seq,source_age_s=.1,width=r['width'],quality=r['quality'],backend='unitree_udp',age_origin='gst_receiver_running_time')
 h=json.dumps(m).encode();j=b'\\xff\\xd8'+b'x'*40+b'\\xff\\xd9'
 sys.stdout.buffer.write(struct.pack('<II',len(h),len(j))+h+j);sys.stdout.buffer.flush()
'''
        real_popen=subprocess.Popen
        commands=[]
        def launch(command,**kwargs):
            commands.append(command)
            return real_popen([sys.executable,'-u','-c',code],**kwargs)
        camera=Camera({'robot':{'ssh_host':'unused','remote_root':'/unused'},
                       'camera':{'backend':'unitree_udp','interface':'eth0'}},autostart=False)
        with patch('sec_console.camera_service.subprocess.Popen',side_effect=launch):
            camera.start_workers()
            try:
                first=camera.frame(-1)
                self.assertIsNotNone(first)
                second=camera.frame(first[1],photo=True)
                self.assertIsNotNone(second)
                self.assertGreater(second[1],first[1])
                self.assertEqual((camera.width,camera.quality),(960,75))
                self.assertEqual(camera.info()['age_origin'],'gst_receiver_running_time_plus_round_trip')
                self.assertEqual(camera.info()['backend'],'unitree_udp')
                self.assertIn('--backend unitree_udp --interface eth0',commands[0][-1])
            finally:self.assertFalse(camera.close(timeout=4))

    def test_wrong_backend_reply_is_rejected_without_fallback(self):
        code='''import json,sys,struct,time
r=json.loads(sys.stdin.readline())
m=dict(protocol=2,request_id=r['request_id'],sequence=1,source_age_s=0,width=r['width'],quality=r['quality'],backend='sdk_snapshot',age_origin='sdk_receipt')
h=json.dumps(m).encode();j=b'\\xff\\xd8'+b'x'*40+b'\\xff\\xd9'
sys.stdout.buffer.write(struct.pack('<II',len(h),len(j))+h+j);sys.stdout.buffer.flush()
time.sleep(5)
'''
        real_popen=subprocess.Popen
        commands=[]
        failed=threading.Event()
        def launch(command,**kwargs):
            commands.append(command)
            return real_popen([sys.executable,'-u','-c',code],**kwargs)
        camera=Camera({'robot':{'ssh_host':'unused','remote_root':'/unused'},
                       'camera':{'backend':'unitree_udp'}},autostart=False)
        def diagnostic(event,**fields):
            if event=='capture_error':failed.set()
        camera.diagnostic=diagnostic
        with patch('sec_console.camera_service.subprocess.Popen',side_effect=launch):
            camera.start_workers();camera.touch()
            try:
                self.assertTrue(failed.wait(3))
                self.assertIsNone(camera.jpeg)
                self.assertTrue(all('--backend unitree_udp' in command[-1] for command in commands))
            finally:camera.close(timeout=4)


if __name__=='__main__':unittest.main()
