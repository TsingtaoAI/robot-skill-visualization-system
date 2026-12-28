import json,tempfile,threading,time,unittest
from pathlib import Path
from unittest.mock import patch
from .storage import Store,atomic,ApiError
from .robot import Robot

class RobotAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();base=Path(self.tmp.name);(base/'mapping_parameters.yaml').write_text('slam_toolbox: {}')
        with patch('sec_console.robot.threading.Thread.start'):
            self.r=Robot({'robot':{'remote_root':'/home/unitree/nav_thesis_sec/slam2d_ws','ssh_host':'unused'}},Store(base/'data'),base)
        self.calls=[]
        self.motion_probe=patch('sec_console.robot.check_motion_mode', return_value={'boot_id':'test-boot'})
        self.motion_probe.start();self.addCleanup(self.motion_probe.stop)
    def tearDown(self):self.tmp.cleanup()
    def wait(self):
        limit=time.monotonic()+2
        while self.r.operation['state']=='running' and time.monotonic()<limit:time.sleep(.01)
        self.assertNotEqual(self.r.operation['state'],'running');return self.r.operation
    def test_start_only_calls_sec_mapper(self):
        def remote(code,timeout=10):
            self.calls.append(code)
            return json.dumps({'state':'running'}).encode() if 'live.json' in code else b'123'
        self.r.python=remote;self.r.ssh=remote;self.r.put=lambda p,b:self.calls.append(p)
        self.r.start('测试');op=self.wait();self.assertEqual(op['state'],'succeeded');self.assertTrue(any('sec_slam2d.live_map' in c for c in self.calls));self.assertFalse(any('cmd_vel' in c or 'sport' in c for c in self.calls))
        with self.assertRaises(ApiError):self.r.start('重复')
    def test_stop_before_first_map_releases_console(self):
        self.r.current={'id':'test','session':self.r.remote+'/live_sessions/test','name':'test','phase':'mapping'}
        def fail(*args,**kwargs):raise RuntimeError('No actual OccupancyGrid to export')
        self.r.ssh=fail;self.r.python=lambda *a,**k:b'{"state":"stopped","map":null}'
        self.r.stop_save();op=self.wait();self.assertEqual(op['state'],'succeeded');self.assertEqual(self.r.current['phase'],'stopped_without_map');self.assertEqual(self.r.store.list(),[])
    def test_failed_stop_never_claims_saved(self):
        self.r.current={'id':'test','session':self.r.remote+'/live_sessions/test','name':'test','phase':'mapping'}
        def fail(*args,**kwargs):raise RuntimeError('SSH offline')
        self.r.ssh=fail;self.r.python=fail
        self.r.stop_save();op=self.wait();self.assertEqual(op['state'],'failed');self.assertNotEqual(self.r.current['phase'],'saved');self.assertEqual(self.r.store.list(),[])

if __name__=='__main__':unittest.main()
