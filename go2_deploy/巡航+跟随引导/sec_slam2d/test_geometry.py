import unittest,math
from types import SimpleNamespace as NS
import numpy as np
from .geometry import rotation,fit_floor,filter_obstacles,polar_scan,xyz

class GeometryTests(unittest.TestCase):
    def test_quaternion_validation_and_direction(self):
        r=rotation([0,0,math.sin(math.pi/4),math.cos(math.pi/4)])
        np.testing.assert_allclose(r@[1,0,0],[0,1,0],atol=1e-12)
        with self.assertRaises(ValueError):rotation([0,0,0,0])

    def test_floor_fit_heldout_and_wall_rejection(self):
        rng=np.random.RandomState(9);n=np.array([-.3,.1,1.]);n/=np.linalg.norm(n)
        xy=rng.uniform(-2,2,(2000,2));z=(-.4-xy@n[:2])/n[2]+rng.normal(0,.003,len(xy));p=np.c_[xy,z]
        result=fit_floor(p[:1000]);r=np.asarray(result['rotation']);corrected=p[1000:]@r.T
        self.assertLess(np.std(corrected[:,2]),.01)
        self.assertGreater(np.linalg.det(r),.999999)
        with self.assertRaises(ValueError):fit_floor(np.c_[np.ones(1000),rng.uniform(-2,2,1000),rng.uniform(-1.5,-.1,1000)])

    def test_floor_removed_near_wall_kept_and_self_masked(self):
        p=np.array([[1,0,-.4],[.4,0,0],[.1,0,0],[-.3,0,-.2],[9,0,0]])
        out,stats=filter_obstacles(p,-.4)
        np.testing.assert_allclose(out,[[.4,0,0]])
        self.assertEqual(stats['self_masked'],1);self.assertEqual(stats['near_rejected'],1)

    def test_unobserved_angles_are_not_fabricated_returns(self):
        ranges=polar_scan(np.array([[1,0,0],[2,0,0],[-1,0,0]]))
        self.assertEqual(np.isfinite(ranges).sum(),2)
        self.assertEqual(ranges[360],1.);self.assertEqual(ranges[0],1.)

    def test_cloud_row_padding_and_named_offsets(self):
        dtype=np.dtype(dict(names=['y','x','z'],formats=['<f4']*3,offsets=[0,4,8],itemsize=16))
        a=np.zeros(2,dtype=dtype);a['x']=[1,2];a['y']=[3,4];a['z']=[5,6]
        m=NS(fields=[NS(name=k,datatype=7,count=1,offset=v) for k,v in [('x',4),('y',0),('z',8)]],is_bigendian=False,point_step=16,width=1,height=2,row_step=24,data=a[:1].tobytes()+b'padding!'+a[1:].tobytes()+b'padding!')
        np.testing.assert_allclose(xyz(m),[[1,3,5],[2,4,6]])
        m.data=m.data[:-1]
        with self.assertRaises(ValueError):xyz(m)

if __name__=='__main__':unittest.main()
