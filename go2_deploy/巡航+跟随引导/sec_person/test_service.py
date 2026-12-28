"""Offline contract checks; no camera, SSH, ROS or robot is opened."""
import ast
import io
import json
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import Mock, patch
from PIL import Image
from .service import PersonService, validate_packet
from .http import make_handler


class PersonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.now = 100.0
        self.factory = Mock()
        self.service = PersonService(self.factory, self.temp.name, clock=lambda:self.now)
        b = io.BytesIO(); Image.new('RGB', (640, 480), 'blue').save(b, format='JPEG')
        self.frame = dict(version=1, width=640, height=480, frame_id='frame1', source_frame=10,
                          request_ms=100, _received=100., _jpeg=b.getvalue(),
                          detections=[dict(id=0, box=[10, 10, 110, 210], confidence=.9,
                                           bearing_deg=-20., distance_m=2.)])
        self.service.frames.append(self.frame); self.service.phase='running'

    def body(self, **kw):
        return dict(dict(frame_id='frame1', detection_id=0, view='front', label='目标'), **kw)

    def test_constructor_and_status_do_not_start_camera(self):
        s=self.service.status(); self.factory.assert_not_called()
        self.assertFalse(s['motion_enabled']);self.assertFalse(s['identity_matching'])
        self.assertNotIn('_jpeg',s['frame'])

    def test_selection_uses_displayed_frame_not_latest_frame(self):
        newer=dict(self.frame,frame_id='frame2',detections=[dict(self.frame['detections'][0],box=[300,50,500,450])])
        self.service.frames.append(newer)
        target=self.service.enroll(self.body())
        self.assertEqual(target['views']['front']['box'],[10,10,110,210])
        with Image.open(io.BytesIO(self.service.enrollment.sample('front'))) as crop:self.assertEqual(crop.size,(100,200))

    def test_stale_or_missing_frame_cannot_enroll(self):
        self.now=101.5
        self.assertFalse(self.service.status()['fresh'])
        with self.assertRaises(ValueError):self.service.enroll(self.body())
        with self.assertRaises(ValueError):self.service.enroll(self.body(frame_id='unknown'))

    def test_explicit_three_views_and_clear(self):
        for view in ('front','side','back'):
            if not self.service.frames:self.service.frames.append(self.frame)
            self.service.enroll(self.body(view=view))
        self.assertEqual(len(self.service.status()['target']['views']),3)
        self.assertEqual(len(list(Path(self.temp.name).glob('*.json'))),1)
        self.service.clear();self.assertIsNone(self.service.status()['target'])
        self.assertEqual(list(Path(self.temp.name).iterdir()),[])

    def test_invalid_ids_views_and_tiny_crops_rejected(self):
        for body in [self.body(detection_id=99),self.body(detection_id=True),self.body(view='../escape'),self.body(label='')]:
            with self.assertRaises(ValueError):self.service.enroll(body)
        self.frame['detections'][0]['box']=[1,1,10,10]
        with self.assertRaises(ValueError):self.service.enroll(self.body())

    def test_protocol_rejects_nan_bounds_and_duplicate_ids(self):
        validate_packet(self.frame,self.frame['_jpeg'])
        for key,val in [('confidence',float('nan')),('box',[-1,0,20,30]),('distance_m',0)]:
            bad=dict(self.frame,detections=[dict(self.frame['detections'][0],**{key:val})])
            with self.assertRaises(ValueError):validate_packet(bad,self.frame['_jpeg'])
        with self.assertRaises(ValueError):validate_packet(dict(self.frame,detections=self.frame['detections']*2),self.frame['_jpeg'])

    def request(self,path,body=None,token='test',origin=None):
        h=object.__new__(make_handler(self.service,'test'));h.path=path;h.headers=Message()
        h.headers['Host']='localhost:8910';h.headers['X-SEC-Token']=token
        if origin:h.headers['Origin']=origin
        raw=json.dumps(body).encode();h.rfile=io.BytesIO(raw);h.headers['Content-Length']=str(len(raw))
        h.reply=Mock();h.handle_request(body is not None);return h.reply.call_args.args

    def test_http_authorization_origin_and_no_motion_endpoints(self):
        self.assertEqual(self.request('/api/status',token='wrong')[0],401)
        self.assertEqual(self.request('/api/enroll',self.body(),origin='http://evil.test')[0],403)
        self.assertEqual(self.request('/api/move',{})[0],404)
        self.assertEqual(self.request('/api/enroll',self.body())[0],200)
        self.assertEqual(self.request('/api/sample/../../x')[0],404)

    def test_preview_endpoint_is_explicit_authenticated_and_non_actuating(self):
        self.assertEqual(self.request('/api/follow-preview',{'enabled':True},token='wrong')[0],401)
        self.assertEqual(self.request('/api/follow-preview',{'enabled':True},origin='http://evil.test')[0],403)
        # The production profile exposes only the dedicated follow API.
        from unittest.mock import patch
        with patch.object(self.service,'set_preview') as preview:
            for enabled in (True, False):
                self.assertEqual(self.request('/api/follow-preview',{'enabled':enabled})[0],404)
            preview.assert_not_called()
        self.factory.assert_not_called()

    def test_module_has_no_navigation_or_motion_import(self):
        for path in Path(__file__).parent.glob('*.py'):
            if path.name.startswith('test_'):continue
            tree=ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module or ''] if isinstance(node,ast.ImportFrom) else []
                for name in names:
                    self.assertFalse(name.startswith(('sec_slam2d','sec_console','unitree_sdk','rclpy')), (path,name))

    def test_stop_invalidates_enrollment_frame(self):
        self.service.stop()
        with self.assertRaises(ValueError):self.service.enroll(self.body())

    def test_transport_factory_failure_is_reported_and_can_retry(self):
        self.factory.side_effect = RuntimeError('configuration unavailable')
        self.service.start()
        self.service.thread.join(timeout=2)
        self.assertFalse(self.service.thread.is_alive())
        self.assertEqual(self.service.status()['phase'], 'error')
        self.assertIn('configuration unavailable', self.service.status()['error'])
        self.assertIsNone(self.service.status()['frame'])
        self.service.stop()
        self.assertEqual(self.service.status()['phase'], 'stopped')

    def test_failed_commit_keeps_old_image_and_metadata(self):
        self.service.enroll(self.body())
        old=(Path(self.temp.name)/'target.json').read_bytes()
        self.service.frames.append(self.frame)
        with patch('sec_person.enrollment.os.replace',side_effect=OSError('disk error')):
            with self.assertRaises(OSError):self.service.enroll(self.body(view='side'))
        self.assertEqual((Path(self.temp.name)/'target.json').read_bytes(),old)
        self.assertNotIn('side',self.service.status()['target']['views'])


if __name__=='__main__':unittest.main()
