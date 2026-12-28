import unittest
import numpy as np
from opfollower.geometry import Intrinsics,body_dynamics,project_body
from opfollower.depth import estimate_depth
from opfollower.target import TargetSelection
from opfollower.avoidance import blend_avoidance,Obstacle

K=Intrinsics(500,500,320,240)

class GeometryTests(unittest.TestCase):
    def test_forward_and_yaw_match_pinhole_projection(self):
        p=np.array([2.5,.4]);state=project_body(p,K);dt=1e-6
        advanced=project_body(p-np.array([.4*dt,0]),K)
        np.testing.assert_allclose((advanced-state)/dt,body_dynamics(state,[.4,0],K),atol=1e-4)
        theta=.3*dt;c,s=np.cos(theta),np.sin(theta)
        turned=project_body(np.array([[c,s],[-s,c]])@p,K)
        self.assertAlmostEqual((turned[1]-state[1])/dt,body_dynamics(state,[0,.3],K)[1],places=3)
        self.assertLess(body_dynamics(state,[.4,0],K)[0],0)

class DepthTests(unittest.TestCase):
    def test_torso_depth_rejects_sparse_background_outliers(self):
        rng=np.random.default_rng(41)
        depth=1.+rng.normal(0,.004,(480,640))
        depth[rng.random(depth.shape)<.2]=3.
        result=estimate_depth(depth,[180,60,460,460],K)
        self.assertTrue(result['valid']);self.assertAlmostEqual(result['optical_depth_m'],1.,places=2)

    def test_invalid_or_unaligned_depth_is_not_a_distance(self):
        self.assertFalse(estimate_depth(np.zeros((480,640)),[100,50,500,450],K)['valid'])
        with self.assertRaises(ValueError):estimate_depth(np.ones((360,640)),[100,50,500,350],K)
        self.assertFalse(estimate_depth(np.full((480,640),np.nan),[100,50,500,450],K)['valid'])

    def test_depth_scale(self):
        r=estimate_depth(np.full((480,640),1500,dtype=np.uint16),[100,50,500,450],K,scale=.001)
        self.assertAlmostEqual(r['optical_depth_m'],1.5)

    def test_paper_person_depth_uses_torso_when_full_box_has_mixed_planes(self):
        from run_paper_follow import measure_tracks

        depth=np.full((480,640),4.4,dtype=np.float32)
        depth[:180,:]=3.2
        depth[260:,:]=2.6
        depth[130:310,240:400]=1.55
        box=[160,50,480,450]
        person=dict(id=7,observed=True,box=box,u_px=320)
        self.assertFalse(estimate_depth(depth,box,K,crop=(0.,1.,0.,1.))['valid'])
        measured=measure_tracks([person],[],depth,K,1.)
        self.assertEqual([item['id'] for item in measured],[7])
        self.assertAlmostEqual(measured[0]['depth_m'],1.55,places=5)

class IdentityTests(unittest.TestCase):
    def test_other_person_does_not_inherit_selected_id(self):
        a=dict(id=7,observed=True);b=dict(id=9,observed=True)
        s=TargetSelection();s.select(7,[a,b]);s.update([a,b],0,1)
        for seq,t in enumerate([.1,1.,2.1,8.],2):
            r=s.update([b],t,seq)
            self.assertEqual(r['id'],7);self.assertIsNone(r['measurement'])
        r=s.update([a,b],8.1,6)
        self.assertEqual(r['state'],'visible');self.assertEqual(r['measurement']['id'],7)

    def test_prediction_box_does_not_refresh_observation(self):
        s=TargetSelection();a=dict(id=7,observed=True)
        s.select(7,[a]);s.update([a],0,1)
        r=s.update([dict(id=7,observed=False)],1.,2)
        self.assertEqual(r['state'],'temporarily_missing');self.assertIsNone(r['measurement'])
        self.assertEqual(s.update([],2.1,3)['state'],'lost')
        with self.assertRaises(ValueError):s.select(7,[dict(id=7,observed=False)])

    def test_epoch_reset_forgets_numeric_id(self):
        s=TargetSelection();a=dict(id=1,observed=True)
        s.select(1,[a]);s.update([a],0,1);s.clear()
        self.assertEqual(s.update([a],3,2)['state'],'unselected')

class AvoidanceTests(unittest.TestCase):
    def test_clear_scene_preserves_attractive_command(self):
        np.testing.assert_equal(blend_avoidance([.5,0,.2],[])['command'],[.5,0,.2])

    def test_approaching_obstacle_brakes_and_steers_away(self):
        static=blend_avoidance([.8,0,0],[Obstacle((1.05,.1))])
        moving=blend_avoidance([.8,0,0],[Obstacle((1.05,.1),(-.5,0))])
        self.assertLess(moving['command'][0],static['command'][0])
        self.assertLess(moving['command'][1],0)
        self.assertTrue(np.all(np.abs(moving['command'])<=np.array([.8,.3,.8])))

    def test_singular_and_nonfinite_obstacles(self):
        np.testing.assert_equal(blend_avoidance([.8,0,0],[Obstacle((0,0))])['command'],[0,0,0])
        with self.assertRaises(ValueError):blend_avoidance([.8,0,0],[Obstacle((np.nan,0))])

if __name__=='__main__':unittest.main()
