import unittest
import numpy as np
from cv_predictor import ConstantVelocityPredictor


class PredictorTests(unittest.TestCase):
    def make(self):
        # Synthetic-test choices, not values reported by OP-Follower.
        return ConstantVelocityPredictor([.01,.0001],[.1,.001],[1.,1.,100.,100.])

    def test_5hz_observations_project_at_50hz(self):
        p=self.make()
        for i in range(26):
            t=i*.2;p.observe(320+20*t,2+.1*t,t)
        for i in range(1,10):
            t=5+i*.02;r=p.predict(t)
            np.testing.assert_allclose(r['state'][:2],[320+20*t,2+.1*t],atol=.02)
        self.assertEqual(p.stamp,5.)

    def test_prediction_does_not_manufacture_a_new_observation(self):
        p=self.make();p.observe(320,2,1.)
        for i in range(1,101):p.predict(1+i*.02)
        r=p.predict(3.);self.assertEqual(r['last_observation_time'],1.)
        self.assertEqual(r['prediction_age_s'],2.)
        np.testing.assert_array_equal(p.mean,[320,2,0,0])

    def test_new_measurement_after_projection_updates_posterior_once(self):
        p=self.make();q=self.make()
        for predictor in [p,q]:predictor.observe(320,2,1.)
        for i in range(1,10):p.predict(1+i*.02)
        for predictor in [p,q]:predictor.observe(324,2.1,1.2)
        np.testing.assert_allclose(p.mean,q.mean)
        np.testing.assert_allclose(p.covariance,q.covariance)

    def test_covariance_stays_symmetric_positive_and_bad_data_is_rejected(self):
        p=self.make()
        with self.assertRaises(ValueError):p.predict(0.)
        p.observe(320,2,1.)
        for i in range(1,100):
            p.observe(320+np.sin(i),2+.1*np.cos(i),1+i*.2)
            self.assertGreater(np.linalg.eigvalsh(p.covariance).min(),0)
            np.testing.assert_allclose(p.covariance,p.covariance.T,atol=1e-12)
        for args in [(320,-1,22.),(float('nan'),2,22.),(320,2,.5)]:
            with self.assertRaises(ValueError):p.observe(*args)

if __name__=='__main__':unittest.main()
