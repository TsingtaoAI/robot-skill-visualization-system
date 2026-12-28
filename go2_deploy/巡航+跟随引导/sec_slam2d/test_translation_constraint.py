import math
import unittest
from concurrent.futures import Future
from unittest.mock import patch
import numpy as np

from .nav_alignment import NavigationAlignment
from .nav_correction import CorrectionReview, localization_correction
from .nav_translation_constraint import correction_constraint
from .nav_state import AsyncAlignment


def scene(closed=False, angle=0.):
    # Two long parallel walls; optional perpendicular end walls.
    cells = np.zeros((401, 161), dtype=int)
    cells[:, [40, 120]] = 100
    yy = np.linspace(-3., 3., 160)
    points = np.concatenate([np.column_stack([np.full(len(yy), x), yy]) for x in (-2., 2.)])
    if closed:
        cells[[100, 300], 40:121] = 100
        xx = np.linspace(-1.9, 1.9, 160)
        points = np.concatenate([points]+[np.column_stack([xx, np.full(len(xx), y)]) for y in (-5., 5.)])
    grid = dict(w=161, h=401, resolution=.05, origin=[-4., -10.], data=cells.ravel().tolist())
    c, s = math.cos(angle), math.sin(angle)
    body = points @ np.array([[c, -s], [s, c]])
    result = NavigationAlignment(grid).evaluate(body, [0., 0., angle], True)
    result.update(score_fresh=True, sensor_ready=True)
    return result


def local(alignment, position=(0., .3, 0.), stamp=1.):
    return dict(map_pose=list(position), pose=[0., 0., 0.],
                localization=dict(pose_stamp=stamp), resume=dict(alignment=alignment))


ORIGIN = dict(map_pose=[0., 0., 0.], pose=[0., 0., 0.])
BODY = dict(wall_time=100., sport=dict(velocity=[0., 0., 0.], yaw_speed=0.))


class TranslationConstraintTests(unittest.TestCase):
    def test_parallel_walls_high_match_do_not_prove_longitudinal_position(self):
        a = scene()
        self.assertTrue(a['geometry_ready'])
        self.assertGreater(a['ratio'], .95)
        value = local(a)
        result = correction_constraint(value, localization_correction(ORIGIN, value))
        self.assertFalse(result['ready'])
        self.assertLess(result['fit_loss'], .04)

    def test_same_corridor_constrains_transverse_translation(self):
        value = local(scene(), (.3, 0., 0.))
        self.assertTrue(correction_constraint(value, localization_correction(ORIGIN, value))['ready'])

    def test_perpendicular_walls_provide_longitudinal_constraint(self):
        value = local(scene(True))
        self.assertTrue(correction_constraint(value, localization_correction(ORIGIN, value))['ready'])

    def test_profile_uses_map_axes_independent_of_body_heading(self):
        for angle in (0., .7, -2.1):
            value = local(scene(angle=angle))
            self.assertFalse(correction_constraint(value, localization_correction(ORIGIN, value))['ready'])

    def test_missing_stale_or_invalid_profile_fails_closed(self):
        for mode in ('missing', 'stale', 'sensor', 'nan'):
            a = scene(True)
            if mode == 'missing':
                a.pop('translation_constraint')
            if mode == 'stale':
                a['score_fresh'] = False
            if mode == 'sensor':
                a['sensor_ready'] = False
            if mode == 'nan':
                for d in a['translation_constraint']['directions']:
                    d['fit_loss'] = float('nan')
            value = local(a)
            self.assertFalse(correction_constraint(value, localization_correction(ORIGIN, value))['ready'])

    def test_ambiguous_translation_is_diagnostic_and_stable_review_resumes(self):
        a = scene()
        review = CorrectionReview()
        review.begin(ORIGIN, local(a), 0., require_translation_constraint=True)
        with patch('time.time', return_value=100.):
            for t in (2., 4., 6.):
                result = review.update(local(a, stamp=1.+t), BODY, t, True, True)
        self.assertTrue(result['completed'])
        self.assertFalse(result['translation_constraint']['ready'])
        self.assertFalse(result['translation_constraint']['enforced'])
        self.assertEqual(result['samples'], 3)

    def test_missing_or_stale_direction_profile_does_not_veto_quality(self):
        for a in ({}, dict(score_fresh=False, sensor_ready=False)):
            review=CorrectionReview()
            review.begin(ORIGIN,local(a),0.)
            with patch('time.time',return_value=100.):
                for t in (2.,4.,6.):
                    result=review.update(local(a,stamp=t+1.),BODY,t,True,True)
            self.assertTrue(result['completed'])

    def test_direction_diagnostic_error_cannot_interrupt_stable_review(self):
        review=CorrectionReview()
        review.begin(ORIGIN,local({}),0.)
        with patch('time.time',return_value=100.), patch('sec_slam2d.nav_correction.correction_constraint',side_effect=ValueError('diagnostic')):
            for t in (2.,4.,6.):
                result=review.update(local({},stamp=t+1.),BODY,t,True,True)
        self.assertTrue(result['completed'])
        self.assertFalse(result['translation_constraint']['enforced'])
        self.assertIn('诊断数据无效',result['translation_constraint']['reason'])

    def test_bad_localization_and_frozen_pose_still_cannot_resume(self):
        for quality in (True,False):
            review=CorrectionReview()
            value=local(scene(True))
            review.begin(ORIGIN,value,0.)
            with patch('time.time',return_value=100.):
                for t in (2.,4.,6.):
                    if not quality:value['localization']['pose_stamp']=1.+t
                    result=review.update(value,BODY,t,quality,True)
                    self.assertFalse(result.get('completed'))
                result=review.update(value,BODY,8.,quality,True)
            self.assertIn('8 秒',result['error'])
            self.assertNotIn('方向',result['error'])

    def test_well_constrained_review_completes_at_lower_stationary_rate(self):
        a = scene(True)
        review = CorrectionReview()
        review.begin(ORIGIN, local(a), 0.)
        with patch('time.time', return_value=100.):
            for t in (2., 4., 6.):
                result = review.update(local(a, stamp=1.+t), BODY, t, True, True)
        self.assertTrue(result['completed'])

    def test_yaw_only_review_does_not_require_translation_constraint(self):
        review = CorrectionReview()
        value = local({}, (0., 0., .2))
        review.begin(ORIGIN, value, 0.)
        with patch('time.time', return_value=100.):
            for t in (2., 4., 6.):
                value['localization']['pose_stamp'] = 1.+t
                result = review.update(value, BODY, t, True, True)
        self.assertTrue(result['completed'])

    def test_hard_translation_still_stops_with_perfect_geometry(self):
        a = scene(True)
        review = CorrectionReview()
        review.begin(ORIGIN, local(a), 0.)
        result = review.update(local(a, (0., .61, 0.), 2.), BODY, 1., True, True)
        self.assertIn('累计定位修正过大', result['error'])

    def test_nonterminal_review_policy_unchanged(self):
        review = CorrectionReview()
        review.begin(ORIGIN, local({}), 0.)
        with patch('time.time', return_value=100.):
            for t in (1., 1.5, 2.1):
                result = review.update(local({}, stamp=1.+t), BODY, t, True, True)
        self.assertTrue(result['completed'])

    def test_pose_shift_invalidates_profile_before_general_score_expires(self):
        worker = AsyncAlignment.__new__(AsyncAlignment)
        worker.future = Future()  # no thread, network or ROS in this test
        worker.result = dict(check=scene(True), scan_stamp=10., scan_odom=[0., 0., 0.],
                             scan_pose=[0., 0., 0.], map_tf_stamp=10.,
                             evaluated_wall_time=100., evaluation_ms=1.)
        worker.submitted = 0.
        with patch('time.time', return_value=100.1):
            check = worker.update(None, [.1, 0., 0.], 10.1, True, 10.1, now=.1)
        self.assertTrue(check['score_fresh'])
        self.assertFalse(check['translation_constraint']['valid'])
        self.assertTrue(worker.result['check']['translation_constraint']['valid'])


if __name__ == '__main__':
    unittest.main()
