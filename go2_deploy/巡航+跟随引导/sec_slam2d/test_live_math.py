import math,unittest
import numpy as np
from .live_math import interpolate_pose,world_to_local,relative_pose

class Coordinates(unittest.TestCase):
    def test_fixed_wall_survives_translation_and_turn(self):
        wall=np.array([[2.,1.,.4],[2.,2.,.4],[2.,3.,.4]])
        for pose in ([0,0,0,0],[.6,.3,0,math.pi/2],[1,-.2,0,-1.3]):
            local=world_to_local(wall,pose);c,s=math.cos(pose[3]),math.sin(pose[3]);reconstructed=local.copy();reconstructed[:,:2]=local[:,:2]@np.array([[c,s],[-s,c]])+pose[:2]
            np.testing.assert_allclose(reconstructed,wall,atol=1e-12)
    def test_wrap_interpolation(self):
        def row(t,y):return [t,0,0,0,0,0,math.sin(y/2),math.cos(y/2)]
        p=interpolate_pose(np.array([row(1,math.radians(179)),row(1.02,math.radians(-179))]),1.01)
        self.assertAlmostEqual(abs(p[3]),math.pi)
    def test_no_extrapolation_or_stale_odom(self):
        od=np.array([[1,0,0,0,0,0,0,1],[1.2,1,0,0,0,0,0,1]])
        for t in (.9,1.1,1.3):
            with self.assertRaises(ValueError):interpolate_pose(od,t)
    def test_rebase_after_ninety_degree_start(self):
        np.testing.assert_allclose(relative_pose([1,3,0,math.pi],[1,2,0,math.pi/2]),[1,0,math.pi/2],atol=1e-12)

if __name__=='__main__':unittest.main()
