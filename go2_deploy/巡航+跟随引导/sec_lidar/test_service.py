"""No robot/network use: actual local pipes, HTTP auth and service lifecycle."""
import json
import struct
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock,patch
from .service import LidarService
from .transport import LidarTransport
from .app import make_handler

BOOT='11111111-1111-4111-8111-111111111111'
STREAM='22222222-2222-4222-8222-222222222222'
BODY=struct.pack('<fff',1,2,3)
def meta(seq=1,stamp=10):
    return dict(protocol=1,kind='frame',request_id=seq,stream_id=STREAM,boot_id=BOOT,
                frame_id='utlidar_lidar',topic='/utlidar/cloud',seq=seq,stamp=stamp,points=1,source_points=1,
                source_hz=15.,source_age_s=.1,response_time_s=0.,sampled=False)


class LifecycleTests(unittest.TestCase):
    def test_source_selection_and_invalid_configuration(self):
        for source,frame in [('raw','utlidar_lidar'),('deskewed','odom')]:
            service=LidarService(Mock(),source)
            self.assertEqual(service.status()['frame_id'],frame)
            self.assertIsNone(service.demand)
            service.close()
        with self.assertRaises(ValueError):LidarService(Mock(),'unknown')
        with self.assertRaises(ValueError):LidarTransport({},'unknown')
    def test_no_viewer_does_not_connect_and_close_joins(self):
        factory=Mock()
        service=LidarService(factory);service.start()
        time.sleep(.04)
        self.assertEqual(service.status()['active'],False)
        factory.assert_not_called()
        self.assertFalse(service.close())

    def test_delivery_age_uses_local_duration_and_rejects_invalid(self):
        self.assertAlmostEqual(LidarService.delivered_age(dict(source_age_s=.2,response_time_s=.4),.6),.4)
        for bad in [True,-1,float('nan'),float('inf'),None]:
            with self.assertRaises((ValueError,TypeError)):
                LidarService.delivered_age(dict(source_age_s=bad,response_time_s=0),.2)
        with self.assertRaises(ValueError):
            LidarService.delivered_age(dict(source_age_s=.2,response_time_s=2),.2)

    def test_stale_frame_is_not_returned_and_status_does_not_touch_demand(self):
        service=LidarService(Mock())
        service.latest=(meta(),BODY);service.received=time.monotonic()-2;service.sequence=5
        self.assertFalse(service.status()['connected']);self.assertIsNone(service.demand)
        self.assertIsNone(service.frame(-1,timeout=0))
        service.close()

    def test_multiple_consumers_share_one_source_and_idle_releases(self):
        class Fake:
            def __init__(self):self.seq=0;self.closed=False
            def start(self):pass
            def pull(self):
                self.seq+=1
                return meta(self.seq,10+self.seq),BODY,.005
            def close(self):self.closed=True
        source=Fake();factory=Mock(return_value=source);service=LidarService(factory);service.start()
        try:
            first=service.frame(-1)
            self.assertIsNotNone(first)
            second=service.frame(-1)
            self.assertGreaterEqual(second[0]['display_sequence'],first[0]['display_sequence'])
            factory.assert_called_once()
            with service.cv:service.demand=time.monotonic()-9
            deadline=time.monotonic()+2
            while not source.closed and time.monotonic()<deadline:time.sleep(.02)
            self.assertTrue(source.closed)
        finally:self.assertFalse(service.close())

    def test_transport_error_invalidates_previous_frame(self):
        attempted=threading.Event()
        class Fake:
            def start(self):pass
            def pull(self):attempted.set();raise EOFError('fixture')
            def close(self):pass
        service=LidarService(Fake);service.start()
        try:
            service.frame(-1,timeout=.2)
            self.assertTrue(attempted.wait(1))
            self.assertFalse(service.status()['connected'])
            self.assertIsNone(service.latest)
        finally:self.assertFalse(service.close())


@unittest.skipIf(sys.platform=='win32','Unix pipe select is used by the Linux deployed transport')
class PipeTests(unittest.TestCase):
    def transport(self, code):
        t=LidarTransport(dict(ssh_host='unused',remote_root='/home/unitree/nav_thesis_sec/slam2d_ws'))
        t.argv=[sys.executable,'-B','-u','-c',code]
        t.start();self.addCleanup(t.close)
        return t

    def test_protocol_roundtrip_and_stdout_stderr_separation(self):
        code="import json,sys,struct\nfrom sec_lidar.protocol import encode\nsys.stderr.write('x'*100000+'\\n');sys.stderr.flush()\n"
        code+="for line in sys.stdin:\n r=json.loads(line);m="+repr(meta())+"\n m['request_id']=r['request_id'];m['seq']=r['after']+2;m['stamp']=10.+m['seq']\n sys.stdout.buffer.write(encode(m,"+repr(BODY)+"));sys.stdout.buffer.flush()\n"
        transport=self.transport(code)
        first,raw,rtt=transport.pull();second,_,_=transport.pull()
        self.assertEqual(raw,BODY);self.assertGreater(second['seq'],first['seq'])
        self.assertLess(rtt,8)

    def test_repeated_source_stamp_is_rejected(self):
        code="import json,sys\nfrom sec_lidar.protocol import encode\nfor line in sys.stdin:\n r=json.loads(line);m="+repr(meta())+"\n m['request_id']=r['request_id'];m['seq']=r['after']+2\n sys.stdout.buffer.write(encode(m,"+repr(BODY)+"));sys.stdout.buffer.flush()\n"
        transport=self.transport(code);transport.pull()
        with self.assertRaisesRegex(ValueError,'源时间'):transport.pull()

    def test_oversized_frame_rejected_before_body_read(self):
        t=self.transport("import sys,struct\nsys.stdin.readline()\nsys.stdout.buffer.write(struct.pack('<II',4097,0));sys.stdout.buffer.flush()\n")
        with self.assertRaises(ValueError):t.pull()

    def test_valid_but_unconfigured_source_rejected(self):
        m=dict(meta(),topic='/utlidar/cloud_deskewed',frame_id='odom')
        code="import sys\nfrom sec_lidar.protocol import encode\nsys.stdin.readline()\nsys.stdout.buffer.write(encode("+repr(m)+","+repr(BODY)+"));sys.stdout.buffer.flush()\n"
        with self.assertRaisesRegex(ValueError,'配置'):self.transport(code).pull()


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.service=Mock()
        self.service.status.return_value={'connected':False}
        self.service.frame.return_value=(dict(meta(),display_sequence=4),BODY)
        self.server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(self.service,'fixture',Path(__file__).parent/'web'))
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base='http://127.0.0.1:'+str(self.server.server_port)
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join(2)
    def get(self,path,token='fixture',method='GET'):
        return urllib.request.urlopen(urllib.request.Request(self.base+path,headers={'X-SEC-Token':token},method=method),timeout=2)
    def test_status_and_page_are_passive_auth_required(self):
        with self.assertRaises(urllib.error.HTTPError) as e:self.get('/status',token='bad')
        self.assertEqual(e.exception.code,401)
        with self.get('/status') as r:self.assertFalse(json.load(r)['connected'])
        with self.get('/') as r:self.assertIn('原生雷达'.encode(),r.read())
        self.service.frame.assert_not_called()
    def test_binary_frame_and_no_motion_write_endpoint(self):
        with self.get('/frame?after=1') as r:
            raw=r.read();a,b=struct.unpack('<II',raw[:8])
            self.assertEqual(b,12);self.assertEqual(raw[8+a:],BODY)
            self.assertEqual(r.headers['X-SEC-Frame-Id'],'4')
        with self.assertRaises(urllib.error.HTTPError) as e:self.get('/api/navigation/start',method='POST')
        self.assertEqual(e.exception.code,501)
        with self.assertRaises(urllib.error.HTTPError) as e:self.get('/frame?after=no')
        self.assertEqual(e.exception.code,400)


if __name__=='__main__':unittest.main()
