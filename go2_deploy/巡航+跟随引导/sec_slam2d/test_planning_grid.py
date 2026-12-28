import unittest
import numpy as np
from scipy.ndimage import distance_transform_edt
from sec_slam2d.nav_planning_grid import planning_cells, check_path

class PlanningGridTests(unittest.TestCase):
    def test_forbidden_cells_seed_native_inflation_without_expanding_walls(self):
        source=np.array([[-1,0,19,20,64,65,100],[0,0,0,0,0,0,0]])
        original=source.copy()
        result=np.array(planning_cells(source)).reshape(source.shape)
        np.testing.assert_array_equal(result,[[100,0,0,100,100,100,100],[0,0,0,0,0,0,0]])
        np.testing.assert_array_equal(source,original)
        self.assertEqual(int((result==0).sum()),int(((source>=0)&(source<=19)).sum()))

    def fixture(self):
        data=np.zeros((60,60),dtype=int);data[[0,-1],:]=100;data[:,[0,-1]]=100
        data[30,30]=-1
        g=dict(w=60,h=60,origin=[0.,0.],resolution=.05,data=data.ravel().tolist())
        return g,distance_transform_edt((data>=0)&(data<=19))*.05

    def test_route_violation_identifies_middle_instead_of_goal(self):
        g,c=self.fixture()
        with self.assertRaisesRegex(RuntimeError,'沿途通道净空不足'):
            check_path(g,c,[[.5,1.4],[2.5,1.4]],.175)

    def test_endpoint_violations_are_identified(self):
        g,c=self.fixture()
        for path,label in [([[1.5,1.4],[2.5,1.4]],'起点附近'),([[.5,1.4],[1.5,1.4]],'目标点附近')]:
            with self.assertRaisesRegex(RuntimeError,label):check_path(g,c,path,.175)

    def test_clear_route_passes_with_same_clearance_limit(self):
        g,c=self.fixture();xy,margin=check_path(g,c,[[.5,1.],[2.5,1.]],.175)
        self.assertGreaterEqual(margin,.175);self.assertEqual(len(xy),2)

    def test_invalid_or_outside_paths_fail(self):
        g,c=self.fixture()
        for path in ([],[[1,1]],[[float('nan'),1],[2,2]],[[-1,1],[1,1]]):
            with self.assertRaises(RuntimeError):check_path(g,c,path,.175)

if __name__=='__main__':unittest.main()
