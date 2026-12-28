import math
import unittest
from unittest.mock import patch
import numpy as np
from .nav_observations import ObstacleScan
from .live_math import world_to_local


class ObstacleBatchTests(unittest.TestCase):
    def test_batch_keeps_obstacle_seen_only_in_intermediate_frame(self):
        scan=ObstacleScan()
        scan.ingest(1,[[1,0,.3]])
        scan.ingest(1.1,[[0,1,.3]])
        scan.ingest(1.2,[])
        ranges,details=scan.project([0,0,0,0])
        self.assertEqual(details['points'],2)
        self.assertEqual(details['observed_bins'],2)
        np.testing.assert_allclose(ranges[np.isfinite(ranges)],[1,1])
        self.assertTrue(np.isneginf(ranges[~np.isfinite(ranges)]).all())

    def test_batch_projects_once_and_matches_sequential_output(self):
        rng=np.random.default_rng(42);seq=ObstacleScan();batch=ObstacleScan()
        for index in range(8):
            points=rng.uniform([-2,-2,.1],[2,2,.7],(300,3))
            expected=seq.update(1+index*.08,points,[.2,-.1,0,.7])
            batch.ingest(1+index*.08,points)
        with patch('sec_slam2d.nav_observations.world_to_local',wraps=world_to_local) as projection:
            actual=batch.project([.2,-.1,0,.7])
            self.assertEqual(projection.call_count,1)
        np.testing.assert_array_equal(actual[0],expected[0])
        self.assertEqual(actual[1],expected[1])

    def test_clock_and_window_validation_preserved_for_every_frame(self):
        scan=ObstacleScan(window=.35)
        scan.ingest(1,[[1,0,.3]])
        with self.assertRaises(ValueError):scan.ingest(1,[])
        with self.assertRaises(ValueError):scan.ingest(.9,[])
        scan.ingest(1.36,[[0,2,.3]])
        ranges,details=scan.project([0,0,0,0])
        self.assertEqual(details['frames'],1)
        np.testing.assert_allclose(ranges[np.isfinite(ranges)],[2])

    def test_filter_band_and_transform_do_not_mutate_history(self):
        scan=ObstacleScan()
        points=np.array([[2,1,.3],[1,0,.1],[1,0,.6],[np.nan,0,.3]])
        original=points.copy();scan.ingest(1,points)
        ranges,detail=scan.project([1,1,0,math.pi/2])
        self.assertEqual(detail['points'],1)
        index=int(math.floor((math.pi/2)/scan.step))
        self.assertAlmostEqual(ranges[index],1)
        np.testing.assert_array_equal(points,original)
        a,_=scan.project([0,0,0,0]);np.testing.assert_allclose(a[np.isfinite(a)],[math.sqrt(5)])

    def test_empty_scan_remains_unknown(self):
        scan=ObstacleScan()
        with self.assertRaises(ValueError):scan.project([0,0,0,0])
        ranges,detail=scan.update(1,[],[0,0,0,0])
        self.assertTrue(np.isneginf(ranges).all());self.assertEqual(detail['observed_bins'],0)

if __name__=='__main__':unittest.main()
