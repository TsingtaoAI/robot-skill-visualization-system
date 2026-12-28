"""RGB-D observations and the production policy, without a motion interface."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from opfollower.geometry import Intrinsics
from opfollower.target import TargetSelection
from run_paper_follow import (
    PaperMotionPolicy, PaperNativeSolver, measure_tracks, selected_range,
)


fx,cx,_ = json.loads((Path(__file__).parent/'native/paper_solver.json').read_text())['camera']
CAMERA = Intrinsics(fx, 603.8810424804688, cx, 249.08203125)


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.person = dict(id=0, observed=True, box=[265, 0, 381, 304], u_px=323)
        self.selection = TargetSelection()
        self.selection.select(0, [self.person])

    def measure(self, depth, index):
        tracks = [self.person]
        target = self.selection.update(tracks, index / 10, index)
        observations = measure_tracks(tracks, [], depth, CAMERA, .001)
        return selected_range(target, CAMERA), observations

    def test_cropped_nonplanar_torso_and_missing_depth(self):
        depth = np.full((480, 640), 4800, dtype=np.uint16)
        depth[50:190, 285:365] = np.linspace(2000, 2210, 80).astype(np.uint16)
        distance, observations = self.measure(depth, 1)
        self.assertTrue(distance['valid'])
        self.assertAlmostEqual(distance['optical_depth_m'], 2.1, delta=.03)
        self.assertEqual(distance['optical_depth_m'], observations[0]['depth_m'])
        distance, observations = self.measure(np.zeros_like(depth), 2)
        self.assertFalse(distance['valid'])
        self.assertIsNone(distance['optical_depth_m'])
        self.assertEqual(distance['reason'], 'sparse_depth')
        self.assertEqual(observations, [])

    def test_no_substitution_when_another_person_remains(self):
        self.measure(np.full((480, 640), 2300), 1)
        other = dict(self.person, id=2)
        target = self.selection.update([other], .2, 2)
        self.assertIsNone(selected_range(target, CAMERA))

    def test_color_depth_misalignment_and_out_of_range(self):
        with self.assertRaises(ValueError):
            measure_tracks([self.person], [], np.ones((240, 320)), CAMERA, .001)
        for index, mm in enumerate((400, 6200), start=1):
            distance, _ = self.measure(np.full((480, 640), mm), index)
            self.assertFalse(distance['valid'])
            self.assertEqual(distance['reason'], 'out_of_range')


@unittest.skipUnless((Path(__file__).parent/'native/libopf_paper.so').exists(),
                     'requires the Jetson ACADOS solver')
class NativePolicyTests(unittest.TestCase):
    def test_full_frame_and_distance_domain_and_loss(self):
        solver = PaperNativeSolver(CAMERA)
        self.addCleanup(solver.close)
        with tempfile.TemporaryDirectory() as temp:
            for distance, pixel in [(1., 320), (2., 30), (2., 610), (3.75, 320), (5.8, 320)]:
                policy = PaperMotionPolicy(solver, CAMERA, Path(temp), 'test', 0)
                frame = dict(capture_s=10., receipt_s=10.06, observations=[
                    dict(id=0, label='person', pixel=pixel, depth_m=distance)])
                state = dict(session='test', state='observing', controller='op_follower_paper',
                             target=dict(id=0, state='visible'), paper_frame=frame)
                forward, _, yaw = policy.command(json.loads(json.dumps(state)), 10.07)
                self.assertEqual(policy.reason, 'tracking')
                if distance > 3:
                    self.assertGreater(forward, .2)
                if distance < 2:
                    self.assertLess(forward, .01)
                if pixel != 320:
                    self.assertGreater((320 - pixel) * yaw, 0)
                self.assertEqual(policy.command(state, 10.7), [0., 0., 0.])
                state['target']['id'] = 2
                with self.assertRaisesRegex(ValueError, 'selected_target_changed'):
                    policy.command(state, 10.8)
