"""Offline checks; these do not replace ROS / real robot validation."""
import ast,importlib.util,json,math,sys,types,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
from sec_slam2d.amcl_support import confidence,parameters as amcl_parameters
from sec_slam2d.nav_observations import ObstacleScan,direction
from sec_slam2d.nav_config import parameters

class FeedbackChecks(unittest.TestCase):
    def test_confidence_rejects_two_competing_corridors(self):
        covariance=np.zeros(36);covariance[0]=covariance[7]=.05**2;covariance[35]=.03**2
        particles=np.r_[np.zeros((500,3)),np.tile([4.,0.,0.],(500,1))]
        self.assertFalse(confidence(covariance,particles,[0,0,0])['ready'])
        self.assertTrue(confidence(covariance,np.zeros((500,3)),[0,0,0])['ready'])
        covariance[0]=.4**2
        self.assertFalse(confidence(covariance,np.zeros((500,3)),[0,0,0])['ready'])
    def test_heading_wrap_and_invalid_covariance(self):
        covariance=np.zeros(36);covariance[0]=covariance[7]=.01;covariance[35]=.005
        particles=np.tile([0.,0.,-math.pi+.01],(500,1))
        self.assertTrue(confidence(covariance,particles,[0,0,math.pi-.01])['ready'])
        covariance[0]=float('nan');self.assertFalse(confidence(covariance,particles,[0,0,0])['ready'])
    def test_old_obstacle_leaves_short_window_without_invented_clear_rays(self):
        scan=ObstacleScan();pose=[0,0,0,0]
        a,_=scan.update(1.,[[1,0,.3]],pose)
        b,_=scan.update(1.1,[[3,0,.3]],pose)
        c,details=scan.update(1.5,[[3,0,.3]],pose)
        self.assertAlmostEqual(min(a[np.isfinite(a)]),1)
        self.assertAlmostEqual(min(b[np.isfinite(b)]),1)
        self.assertAlmostEqual(min(c[np.isfinite(c)]),3)
        self.assertTrue(np.all(np.isneginf(c[~np.isfinite(c)])))
        self.assertEqual(details['frames'],1)
    def test_observations_transform_with_robot_and_keep_close_hits(self):
        scan=ObstacleScan();a,_=scan.update(1,[[2,0,.3],[0,0,.01]],[1,0,0,math.pi/2])
        j=np.flatnonzero(np.isfinite(a))[0]
        self.assertAlmostEqual(a[j],1.);self.assertAlmostEqual(scan.angle_min+j*scan.step,-math.pi/2,delta=.01)
        b,_=scan.update(2,[[.15,0,.3]],[0,0,0,0]);self.assertAlmostEqual(min(b[np.isfinite(b)]),.15)
    def test_no_clipping_to_one_turn_direction(self):
        self.assertEqual(direction(.5),'left');self.assertEqual(direction(-.5),'right')
        from sec_slam2d.nav_config import limit_path_velocity
        for value in [-1.,-.3,.3,1.]:
            got=limit_path_velocity([0.,0.,value],dict(angular_rps=.8,linear_mps=.6))
            self.assertEqual(got[:2],[0.,0.])
            self.assertAlmostEqual(got[2],max(-.8,min(.8,value)))
    def test_navigation_and_mapping_keep_distinct_scan_sources(self):
        cfg=parameters()
        for key in ['global_costmap','local_costmap']:
            scan=cfg[key][key]['ros__parameters']['obstacle_layer']['scan']
            self.assertEqual(scan['topic'],'/sec_nav/obstacles');self.assertFalse(scan['inf_is_valid'])
        self.assertEqual(amcl_parameters()['scan_topic'],'/sec_live/scan')
        self.assertEqual(amcl_parameters()['robot_model_type'],'omnidirectional')
    def test_readiness_battery_boundary_keeps_other_guards(self):
        tree=ast.parse((ROOT/'sec_slam2d/nav_gate.py').read_text(encoding='utf-8'))
        fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='readiness')
        namespace={'math':math};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<readiness>','exec'),namespace)
        s=dict(received=100.,mode=0,error_code=100,body_height=.32,rpy=[0,0,0])
        for soc in [5,18]:self.assertIsNone(namespace['readiness'](s,dict(received=100.,soc=soc),100.))
        self.assertIn('5%',namespace['readiness'](s,dict(received=100.,soc=4),100.))
        self.assertIn('中断',namespace['readiness'](s,dict(received=100.,soc=18),102.))

if __name__=='__main__':unittest.main()
