import unittest
from .camera_age import CameraAge

class CameraAgeTests(unittest.TestCase):
    def test_asymmetric_outbound_delay_is_not_camera_age(self):
        c=CameraAge()
        c.bound(100.,100.1,1100.01) # true offset 1000; outbound .01
        age=c.bound(101.,101.9,1101.6) # outbound .6; true request age .3
        self.assertGreaterEqual(age,.3)
        self.assertLess(age,.34)

    def test_delayed_return_is_still_old(self):
        c=CameraAge();c.bound(100.,100.1,1100.01)
        age=c.bound(101.,102.2,1101.01)
        self.assertGreater(age,1.18)

    def test_expired_calibration_and_legacy_use_full_round_trip(self):
        c=CameraAge();c.bound(100.,100.1,1100.01)
        self.assertAlmostEqual(c.bound(112.,112.9,1112.6),.9)
        self.assertAlmostEqual(c.bound(113.,113.4,None),.4)

    def test_clock_reset_nonfinite_and_duplicate_fail_closed(self):
        for value in (float('nan'),float('inf'),0.,1100.01,1099.):
            c=CameraAge();c.bound(100.,100.1,1100.01)
            with self.assertRaises(RuntimeError):c.bound(101.,101.2,value)

    def test_bound_never_beats_true_age_for_varying_link_delays(self):
        import random
        rng=random.Random(22);c=CameraAge()
        for i in range(100):
            sent=100.+i*2.;up=rng.uniform(.005,.8);down=rng.uniform(.005,.8)
            age=c.bound(sent,sent+up+.04+down,sent+up+1000.)
            self.assertGreaterEqual(age+1e-9,.04+down)
            self.assertLessEqual(age,up+.04+down+1e-9)
