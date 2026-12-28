"""Regression checks use disposable images, never existing observation photos."""
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from .photo_store import delete_photos,reconcile_interrupted
from .nav_inspection import spin_velocity,Observation

ID='obs_'+'a'*20

class PhotoManagementChecks(unittest.TestCase):
    def record(self,root):
        folder=Path(root)/ID;folder.mkdir()
        for name in ['view_00.jpg','view_01.jpg']:(folder/name).write_bytes(b'\xff\xd8test')
        m=dict(id=ID,session_id='session',status='completed',photos=[dict(file='view_00.jpg'),dict(file='view_01.jpg')],description='old analysis')
        (folder/'manifest.json').write_text(json.dumps(m));return folder,m

    def test_permanent_delete_updates_manifest_without_backup(self):
        with tempfile.TemporaryDirectory() as root:
            folder,_=self.record(root)
            result=delete_photos(root,ID,['view_00.jpg'])
            self.assertEqual(result['remaining'],1)
            self.assertFalse((folder/'view_00.jpg').exists())
            self.assertEqual({p.name for p in folder.iterdir()},{'view_01.jpg','manifest.json'})
            m=json.loads((folder/'manifest.json').read_text());self.assertNotIn('description',m)
            delete_photos(root,ID,['view_01.jpg'])
            self.assertEqual(json.loads((folder/'manifest.json').read_text())['status'],'photos_deleted')

    def test_invalid_paths_do_not_remove_photos(self):
        with tempfile.TemporaryDirectory() as root:
            folder,_=self.record(root)
            for identifier,names in [('../bad',['view_00.jpg']),(ID,['../view_00.jpg']),(ID,['view_05.jpg']),(ID,['view_00.jpg','view_00.jpg'])]:
                with self.assertRaises(ValueError):delete_photos(root,identifier,names)
            self.assertTrue((folder/'view_00.jpg').exists())

    def test_cancel_reconciliation_waits_for_worker(self):
        with tempfile.TemporaryDirectory() as root:
            folder,m=self.record(root);m['status']='capturing';(folder/'manifest.json').write_text(json.dumps(m))
            nav=dict(wall_time=time.time(),motion_enabled=False,current={'id':'session'},inspection=dict(id=ID,phase='cancelled',error='turn stalled'))
            self.assertFalse(reconcile_interrupted(root,nav,{ID}))
            self.assertEqual(reconcile_interrupted(root,nav),[ID])
            self.assertEqual(json.loads((folder/'manifest.json').read_text())['status'],'interrupted')

    def test_spin_profile_never_enters_observed_deadband(self):
        for deg in [3,8,17,60,120]:
            for direction in [-1,1]:
                rate=spin_velocity(math.radians(deg)*direction,.5)
                self.assertGreaterEqual(abs(rate),.4);self.assertLessEqual(abs(rate),.5)
                self.assertEqual(math.copysign(1,rate),direction)

    def test_photo_settling_hysteresis_does_not_change_nav_goal(self):
        with tempfile.TemporaryDirectory() as folder:
            local=dict(pose=[0,0,0],map_pose=[0,0,0],source_stamp=1)
            obs=Observation(folder,'run',{},local,{})
            body=dict(sport=dict(velocity=[0,0,0],yaw_speed=0))
            obs.step(local,body,None)
            self.assertTrue(obs.turn_reached)
            # A six-degree settling rebound stays stopped for photography.
            local.update(pose=[0,0,math.radians(6)],source_stamp=2)
            outcome=obs.step(local,body,None)
            self.assertEqual(outcome['velocity'],[0,0,0])

if __name__=='__main__':unittest.main()
