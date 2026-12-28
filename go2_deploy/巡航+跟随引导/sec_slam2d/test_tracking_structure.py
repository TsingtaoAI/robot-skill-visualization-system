import unittest
import numpy as np
from .nav_alignment import NavigationAlignment
from .test_alignment_performance import grid,cases

class StructureTests(unittest.TestCase):
    def test_large_foreground_preserves_fixed_structure_without_changing_startup_score(self):
        room=grid();cells=np.array(room['data']).reshape(81,81);cells[1:-1,1:-1]=0;room['data']=cells.ravel().tolist()
        nav=NavigationAlignment(room)
        walls,pose,_=next(cases())
        rng=np.random.default_rng(21)
        foreground=rng.uniform([-1.,-1.],[1.,1.],(1200,2))
        points=np.concatenate([walls,foreground]);original=points.copy()
        out=nav.evaluate(points,pose,True)
        self.assertLess(out['raw_ratio'],.45)
        self.assertFalse(out['ready'])
        self.assertTrue(out['tracking_structure']['ready'],out['tracking_structure'])
        np.testing.assert_equal(points,original)
        self.assertFalse(nav.evaluate(points,pose,False)['tracking_structure']['ready'])

    def test_unknown_regions_are_not_discarded_as_foreground(self):
        nav=NavigationAlignment(grid())
        walls,pose,_=next(cases())
        foreground=np.random.default_rng(21).uniform([-1.,-1.],[1.,1.],(1200,2))
        result=nav.evaluate(np.concatenate([walls,foreground]),pose,True)
        self.assertFalse(result['tracking_structure']['ready'])
        self.assertLess(result['tracking_structure']['ratio'],.8)

    def test_empty_sparse_single_wall_and_unexplained_returns_are_not_evidence(self):
        nav=NavigationAlignment(grid())
        for points in [np.empty((0,2)),np.zeros((20,2)),
                       np.column_stack([np.full(150,4.02),np.linspace(-3.,3.,150)]),
                       np.full((150,2),30.)]:
            self.assertFalse(nav.evaluate(points,[0,0,0],True)['tracking_structure']['ready'])

if __name__=='__main__':unittest.main()
