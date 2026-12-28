import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from .nav_alignment import NavigationAlignment
from .resume_support import Alignment


def grid():
    cells=np.zeros((81,81),dtype=int)
    cells[[0,-1],:]=100;cells[:,[0,-1]]=100
    cells[10:20,15:20]=-1;cells[25:32,20:28]=40
    return dict(w=81,h=81,resolution=.1,origin=[-4,-4],data=cells.ravel().tolist())


def cases():
    rng=np.random.default_rng(19)
    walls=np.concatenate([np.column_stack([np.full(80,x),rng.uniform(-3.8,3.8,80)]) for x in [-3.98,4.02]]+
                         [np.column_stack([rng.uniform(-3.8,3.8,80),np.full(80,y)]) for y in [-3.98,4.02]])
    foreground=rng.uniform([-2,-2],[2,2],(180,2))
    clouds=[walls,np.concatenate([walls,foreground]),foreground,
            np.array([[0,0],[20,20],[np.nan,1]]),np.empty((0,2))]
    for pose in [[0,0,0],[.1,-.2,.08]]:
        for xy in clouds:
            for allow in [False,True]:yield xy,pose,allow


class AlignmentPerformanceTests(unittest.TestCase):
    def test_scores_match_preoptimization_fixtures(self):
        expected=json.loads(Path(__file__).with_name('alignment_reference.json').read_text())
        base=Alignment(grid());nav=NavigationAlignment(grid())
        for index,(xy,pose,allow) in enumerate(cases()):
            for key,actual in [('base',base.evaluate(xy,pose)),('navigation',nav.evaluate(xy,pose,allow))]:
                reference=expected[index][key]
                self.assertEqual(set(actual)-{'tracking_structure','translation_constraint'},set(reference))
                for name,value in reference.items():
                    if isinstance(value,list) or type(value) is float:
                        np.testing.assert_allclose(actual[name],value,rtol=1e-12,atol=1e-12,err_msg=f'{index} {key} {name}')
                    else:self.assertEqual(actual[name],value,(index,key,name))

    def test_matched_wall_points_do_not_need_occlusion_raycasts_or_sorting(self):
        nav=NavigationAlignment(grid());xy,pose,_=next(cases())
        with patch.object(nav,'expected_ranges',wraps=nav.expected_ranges) as rays, patch('numpy.argsort',wraps=np.argsort) as sorting:
            result=nav.evaluate(xy,pose,True)
        self.assertTrue(result['ready'])
        self.assertEqual(rays.call_count,0)
        self.assertEqual(sorting.call_count,0)

    def test_mixed_scene_only_raycasts_eligible_returns(self):
        nav=NavigationAlignment(grid());clouds=list(cases());xy,pose,_=clouds[2]
        with patch.object(nav,'expected_ranges',wraps=nav.expected_ranges) as rays:
            result=nav.evaluate(xy,pose,True)
        self.assertTrue(result['occlusion_applied'])
        self.assertLess(len(rays.call_args[0][0]),len(xy))

if __name__=='__main__':unittest.main()
