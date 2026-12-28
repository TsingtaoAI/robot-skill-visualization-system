"""Focused offline checks. No ROS, SSH, camera, paid API or physical motion."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from sec_slam2d.nav_inspection import Observation,load_settings,rotation_clear

class InspectionChecks(unittest.TestCase):
    def local(self,yaw=0):return dict(pose=[0.,0.,yaw],map_pose=[0.,0.,yaw],source_stamp=time.monotonic())
    def body(self):return dict(sport=dict(velocity=[0,0,0],yaw_speed=0))
    def grid(self):return dict(frame='sec_live_odom',wall_time=time.time(),origin=[-2,-2],origin_yaw=0.,resolution=.05,w=80,h=80,values=np.zeros((80,80),dtype=int))
    def test_disabled_does_not_require_worker(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(load_settings(d))
            p=Path(d)/'sec_inspection';p.mkdir();(p/'settings.json').write_text('{"enabled":false}')
            self.assertIsNone(load_settings(d))
            (p/'settings.json').write_text('{"enabled":true,"shots":6}')
            with self.assertRaises(RuntimeError):load_settings(d)
    def test_swept_footprint_obstacles_unknown_and_stale(self):
        g=self.grid();self.assertTrue(rotation_clear(g,self.local(),.35)[0])
        g['values'][40,44]=100;self.assertFalse(rotation_clear(g,self.local(),.35)[0])
        g['values'][40,44]=-1;self.assertFalse(rotation_clear(g,self.local(),.35)[0])
        g=self.grid();g['wall_time']-=2;self.assertFalse(rotation_clear(g,self.local(),.35)[0])
    def test_three_views_restore_and_stale_ack(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);(folder/'inspection').mkdir()
            obs=Observation(folder,'run',{'name':'测试','x':0,'y':0,'yaw':0},self.local(),{'shots':3})
            for index in range(3):
                yaw=math.radians(index*120);obs.last_pose=[0,0,yaw]
                for n in range(4):
                    local=self.local(yaw);local['source_stamp']=index*10+n
                    if n:obs.stable_since=time.monotonic()-1
                    result=obs.step(local,self.body(),self.grid())
                self.assertEqual(obs.phase,'capture');self.assertEqual(result['velocity'],[0,0,0])
                ack=dict(id=obs.id,run_id='old-run',view_index=index,ok=True,monotonic=time.monotonic())
                p=folder/'inspection'/('ack_'+obs.id+'_'+str(index)+'.json');p.write_text(json.dumps(ack))
                self.assertIsNone(obs.acknowledgement())
                ack['run_id']='run';p.write_text(json.dumps(ack));obs.step(self.local(yaw),self.body(),self.grid())
            self.assertEqual(obs.captured,3);self.assertEqual(obs.phase,'restore')
            obs.last_pose=[0,0,0]
            for n in range(4):
                local=self.local();local['source_stamp']=100+n
                if n:obs.stable_since=time.monotonic()-1
                obs.step(local,self.body(),self.grid())
            self.assertEqual(obs.phase,'analyze')
            ack=dict(id=obs.id,run_id='run',view_index=3,ok=False,error='API超时',monotonic=time.monotonic())
            (folder/'inspection'/('ack_'+obs.id+'_analysis.json')).write_text(json.dumps(ack))
            result=obs.step(self.local(),self.body(),self.grid())
            self.assertTrue(result['done']);self.assertIn('API超时',obs.warnings[-1])
    def test_drift_and_blocked_restore_stop(self):
        with tempfile.TemporaryDirectory() as d:
            o=Observation(d,'run',{},self.local(),{})
            moved=self.local();moved['pose']=[.26,0,0]
            self.assertIn('error',o.step(moved,self.body(),self.grid()))
            o.set_phase('restore');o.last_pose=[0,0,.5];g=self.grid();g['values'][40,44]=100
            self.assertIn('error',o.step(self.local(.5),self.body(),g))

if __name__=='__main__':unittest.main()
