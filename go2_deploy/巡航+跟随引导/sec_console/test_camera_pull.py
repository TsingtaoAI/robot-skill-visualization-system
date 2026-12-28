"""Bounded preview and photo quality tests; local pipes only, no camera SDK."""
import json
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch
from .camera_capture import LatestFrame,pull_reply
from .camera_service import Camera


class CameraPullTests(unittest.TestCase):
    def test_stderr_flood_is_drained_bounded_and_separate_from_frames(self):
        import logging,tempfile
        from pathlib import Path
        from logging.handlers import RotatingFileHandler
        code='''import json,sys,struct
sys.stderr.write('x'*100000+'\\n');sys.stderr.flush()
for seq,line in enumerate(sys.stdin,1):
 r=json.loads(line)
 m=dict(protocol=2,request_id=r['request_id'],sequence=seq,source_age_s=0,width=r['width'],quality=r['quality'])
 h=json.dumps(m).encode();j=b'\\xff\\xd8'+b'x'*40+b'\\xff\\xd9'
 sys.stdout.buffer.write(struct.pack('<II',len(h),len(j))+h+j);sys.stdout.buffer.flush()
'''
        popen=subprocess.Popen
        def launch(*args,**kwargs):return popen([sys.executable,'-u','-c',code],**kwargs)
        with tempfile.TemporaryDirectory() as folder:
            log=logging.Logger('fixture');handler=RotatingFileHandler(Path(folder)/'camera.jsonl',maxBytes=4096,backupCount=2)
            log.addHandler(handler)
            camera=Camera({'robot':{'ssh_host':'unused','remote_root':'/unused'}},autostart=False,diagnostic_logger=log)
            with patch('sec_console.camera_service.subprocess.Popen',side_effect=launch):
                camera.start_workers()
                try:
                    frame=camera.frame(-1);self.assertIsNotNone(frame)
                    for _ in range(100):camera.diagnostic('test',text='x'*100)
                finally:
                    self.assertFalse(camera.close(timeout=4));handler.close()
            files=list(Path(folder).glob('camera.jsonl*'))
            self.assertLessEqual(len(files),3)
            self.assertTrue(all(p.stat().st_size<4096 for p in files))
            events=[json.loads(line) for p in files for line in p.read_text().splitlines()]
            self.assertTrue(any(e['event']=='capture_exit' for e in events))
            self.assertFalse(any(t.name=='sec-camera-stderr' and t.is_alive() for t in threading.enumerate()))

    def test_new_frame_wait_is_not_counted_as_image_age(self):
        source=LatestFrame()
        with patch('sec_console.camera_capture.time.monotonic',side_effect=[10.,11.2]):
            with patch.object(source,'get',return_value=(4,11.1,b'new')):
                meta,_=pull_reply(source,dict(request_id=1),lambda *args:b'jpeg')
        self.assertAlmostEqual(meta['source_age_s'],.1)
        self.assertAlmostEqual(meta['response_time_s'],1.2)
        self.assertAlmostEqual(Camera.delivery_age(meta,1.4),.3)
        # Slow delivery of an old image must still fail the existing 1.5s gate.
        self.assertGreater(Camera.delivery_age(meta,3.),1.5)

    def test_legacy_timing_remains_conservative_and_bad_timing_is_rejected(self):
        self.assertAlmostEqual(Camera.delivery_age({'source_age_s':.2},.4),.6)
        for value in (-1,float('nan'),float('inf'),True,'1',None,2):
            with self.subTest(value=value),self.assertRaises(ValueError):
                Camera.delivery_age({'source_age_s':.1,'response_time_s':value},.4)

    def test_latest_slot_skips_backlog_and_uses_requested_photo_quality(self):
        source=LatestFrame();encoded=[]
        for i in range(300):source.put(str(i).encode())
        def encode(data,width,quality):encoded.append((data,width,quality));return b'jpeg'
        meta,data=pull_reply(source,dict(request_id=1,after=0,width=960,quality=75),encode)
        self.assertEqual(encoded,[(b'299',960,75)])
        self.assertEqual(meta['sequence'],300)
        self.assertEqual(meta['age_origin'],'sdk_receipt')
        self.assertEqual(data,b'jpeg')

    def test_stale_sdk_frame_is_not_replayed(self):
        source=LatestFrame();source.put(b'old')
        source.latest=(1,time.monotonic()-2,b'old')
        self.assertIsNone(source.get(0,timeout=.02))
        source.put(b'new')
        self.assertEqual(source.get(1)[2],b'new')

    def test_service_pull_round_trip_age_and_photo_wait(self):
        code='''import json,sys,struct,time
seq=0
for line in sys.stdin:
 r=json.loads(line);seq+=1;time.sleep(.06)
 m=dict(protocol=2,request_id=r['request_id'],sequence=seq,source_age_s=.02,width=r['width'],quality=r['quality'])
 header=json.dumps(m).encode();jpg=b'\\xff\\xd8'+b'x'*40+b'\\xff\\xd9'
 sys.stdout.buffer.write(struct.pack('<II',len(header),len(jpg))+header+jpg);sys.stdout.buffer.flush()
'''
        popen=subprocess.Popen
        def launch(*args,**kwargs):return popen([sys.executable,'-u','-c',code],**kwargs)
        camera=Camera({'robot':{'ssh_host':'unused','remote_root':'/unused'}},autostart=False)
        with patch('sec_console.camera_service.subprocess.Popen',side_effect=launch):
            camera.start_workers()
            try:
                first=camera.frame(-1)
                self.assertIsNotNone(first);self.assertGreaterEqual(first[2],.075)
                photo=camera.frame(first[1],photo=True)
                self.assertIsNotNone(photo)
                self.assertEqual((camera.width,camera.quality),(960,75))
                self.assertGreater(photo[1],first[1])
                camera.source_age=2
                self.assertFalse(camera.info()['connected'])
            finally:camera.close(timeout=4)

    def test_preview_does_not_upshift_after_fast_frames(self):
        code='''import json,sys,struct
for seq,line in enumerate(sys.stdin,1):
 r=json.loads(line)
 if r['width']!=640 or r['quality']!=55: sys.exit(3)
 m=dict(protocol=2,request_id=r['request_id'],sequence=seq,source_age_s=0,width=r['width'],quality=r['quality'])
 h=json.dumps(m).encode();j=b'\\xff\\xd8'+b'x'*40+b'\\xff\\xd9'
 sys.stdout.buffer.write(struct.pack('<II',len(h),len(j))+h+j);sys.stdout.buffer.flush()
'''
        popen=subprocess.Popen
        def launch(*args,**kwargs):return popen([sys.executable,'-u','-c',code],**kwargs)
        camera=Camera({'robot':{'ssh_host':'unused','remote_root':'/unused'}},autostart=False)
        with patch('sec_console.camera_service.subprocess.Popen',side_effect=launch):
            camera.start_workers()
            try:
                after=-1
                for _ in range(13):
                    frame=camera.frame(after)
                    self.assertIsNotNone(frame)
                    after=frame[1]
                    self.assertEqual((camera.width,camera.quality),(640,55))
            finally:camera.close(timeout=4)

    def test_capture_exit_reconnects_without_restarting_service(self):
        code='''import json,sys,struct
r=json.loads(sys.stdin.readline())
m=dict(protocol=2,request_id=r['request_id'],sequence=1,source_age_s=0,width=r['width'],quality=r['quality'])
h=json.dumps(m).encode();j=b'\\xff\\xd8'+b'x'*40+b'\\xff\\xd9'
sys.stdout.buffer.write(struct.pack('<II',len(h),len(j))+h+j);sys.stdout.buffer.flush()
'''
        popen=subprocess.Popen
        def launch(*args,**kwargs):return popen([sys.executable,'-u','-c',code],**kwargs)
        camera=Camera({'robot':{'ssh_host':'unused','remote_root':'/unused'}},autostart=False)
        with patch('sec_console.camera_service.subprocess.Popen',side_effect=launch) as launched:
            camera.start_workers()
            try:
                first=camera.frame(-1);self.assertIsNotNone(first)
                until=time.monotonic()+5
                while time.monotonic()<until:
                    frame=camera.frame(first[1])
                    if frame is not None:break
                self.assertIsNotNone(frame)
                self.assertGreater(frame[1],first[1])
                self.assertGreaterEqual(launched.call_count,2)
            finally:camera.close(timeout=4)


class CameraHttpTests(unittest.TestCase):
    def test_wait_header_is_exposed_and_photo_contract_is_preserved(self):
        from http.client import HTTPConnection
        from http.server import ThreadingHTTPServer
        from unittest.mock import Mock
        from .camera_http import make_handler
        camera=Mock()
        def frame(*args,**kwargs):
            time.sleep(.04)
            return b'jpeg',12,.1,8
        camera.frame.side_effect=frame
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(camera,'fixture',{'http://localhost:8902'}))
        thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.02});thread.start()
        connection=HTTPConnection('127.0.0.1',server.server_port,timeout=2)
        try:
            connection.request('GET','/frame?after=11&quality=photo',headers={'X-SEC-Token':'fixture','Origin':'http://localhost:8902'})
            response=connection.getresponse()
            self.assertEqual(response.status,200)
            self.assertEqual(response.read(),b'jpeg')
            self.assertGreaterEqual(int(response.getheader('X-SEC-Frame-Wait-Ms')),35)
            self.assertIn('X-SEC-Frame-Wait-Ms',response.getheader('Access-Control-Expose-Headers'))
            camera.frame.assert_called_once_with(11,photo=True)
            connection.request('GET','/frame')
            response=connection.getresponse();response.read()
            self.assertEqual(response.status,401)
            camera.frame.assert_called_once()
        finally:
            connection.close();server.shutdown();server.server_close();thread.join()
