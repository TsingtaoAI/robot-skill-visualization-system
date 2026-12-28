"""Pure command-level regression tests. Never instantiate SDK or ROS clients."""
import math
import unittest
from .nav_velocity import PathVelocityShaper, turn_target, LINEAR_ACCEL, ANGULAR_ACCEL


class VelocityShapingTests(unittest.TestCase):
    def test_full_speed_step_ramps_without_walking_deadband_lock(self):
        s=PathVelocityShaper();last=0.
        for i in range(40):
            out=s.shape([1.4,0.,0.],100.+i*.05,"run","path")
            self.assertLessEqual(out[0]-last,.04+1e-9);last=out[0]
            if i==5:self.assertGreater(out[0],.2)
        self.assertAlmostEqual(last,1.4)

    def test_reduced_planner_speed_is_forwarded_without_deceleration_tail(self):
        s=PathVelocityShaper()
        for i in range(40):s.shape([1.4,0,0],100.+i*.05,"run","path")
        self.assertAlmostEqual(s.previous[0],1.4)
        out=s.shape([.3,0,0],102.,"run","path")
        self.assertAlmostEqual(out[0],.3)
        self.assertLessEqual(s.shape([1.4,0,0],102.05,"run","path")[0],.34+1e-9)

    def test_reductions_on_both_axes_and_recorded_slowdown_are_never_overridden(self):
        for requested in ([.4666666666666666,0.,-.2],[.2,0.,-.05],[0.,0.,0.]):
            s=PathVelocityShaper()
            for i in range(40):s.shape([1.4,0.,-.4],100.+i*.05,'run','path')
            out=s.shape(requested,102.,'run','path')
            target,_=turn_target(requested)
            for value,goal in zip(out,target):
                self.assertLessEqual(abs(value),abs(goal)+1e-9)
                self.assertGreaterEqual(value*goal,0)

    def test_random_command_changes_never_exceed_current_target_and_acceleration_stays_bounded(self):
        import random
        rng=random.Random(29);s=PathVelocityShaper();before=[0.,0.,0.]
        for i in range(500):
            command=[rng.uniform(0,1.4),0.,rng.uniform(-1.2,1.2)]
            target,_=turn_target(command)
            out=s.shape(command,100.+i*.05,'run','path')
            for j,(value,goal) in enumerate(zip(out,target)):
                self.assertLessEqual(abs(value),abs(goal)+1e-9)
                self.assertGreaterEqual(value*goal,0)
                if value*before[j]>=0:
                    self.assertLessEqual(abs(value)-abs(before[j]),.04+1e-9)
            before=out

    def test_turn_target_preserves_curvature_and_mirrors_directions(self):
        left,factor=turn_target([1.4,0,1.]);right,_=turn_target([1.4,0,-1.])
        self.assertLess(factor,1.)
        self.assertAlmostEqual(left[2]/left[0],1./1.4)
        self.assertAlmostEqual(left[0],right[0]);self.assertAlmostEqual(left[2],-right[2])
        self.assertLessEqual(left[0]*abs(left[2]),.45+1e-9)

    def test_turn_floor_never_increases_slow_planner_request(self):
        for v in [.08,.15,.2,.23,.7]:
            out,_=turn_target([v,0,1.2])
            self.assertLessEqual(out[0],v);self.assertLessEqual(abs(out[2]),1.2)
            if v>=.2:self.assertGreaterEqual(out[0],.2-1e-9)

    def test_coupled_acceleration_and_turn_reversal(self):
        s=PathVelocityShaper();last=[0.,0.,0.]
        for i in range(30):
            out=s.shape([.7,0,.8],100.+i*.05,"run","path")
            self.assertLessEqual(out[0]-last[0],LINEAR_ACCEL*.05+1e-9)
            self.assertLessEqual(out[2]-last[2],ANGULAR_ACCEL*.05+1e-9)
            last=out
        reverse=s.shape([.7,0,-.8],101.5,"run","path")
        self.assertEqual(reverse[2],0.)
        self.assertLess(s.shape([.7,0,-.8],101.55,"run","path")[2],0.)

    def test_zero_and_stop_reset_are_immediate(self):
        s=PathVelocityShaper()
        for i in range(40):s.shape([1.4,0,.1],100.+i*.05,"run","path")
        self.assertEqual(s.shape([0.,0.,0.],102.,"run","path"),[0.,0.,0.])
        self.assertIsNone(s.run_id)
        self.assertLessEqual(s.shape([1.4,0,0],102.05,"run","path")[0],.04+1e-9)
        s.reset();self.assertEqual(s.previous,[0.,0.,0.])

    def test_pure_rotation_never_keeps_translation(self):
        s=PathVelocityShaper()
        for i in range(30):s.shape([1.4,0,0],100.+i*.05,"run","path")
        self.assertEqual(s.shape([0.,0.,1.],101.5,"run","path")[0],0.)
        self.assertEqual(s.shape([.4,0.,0.],101.55,"run","path")[2],0.)

    def test_new_task_and_scheduler_gap_do_not_inherit_speed(self):
        s=PathVelocityShaper()
        for i in range(40):s.shape([1.4,0,0],100.+i*.05,"run","path")
        self.assertLessEqual(s.shape([1.4,0,0],102.,"new","path")[0],.04+1e-9)
        self.assertLessEqual(s.shape([1.4,0,0],105.,"new","path")[0],.04+1e-9)

    def test_inspection_final_spin_and_protective_limits_pass_unchanged(self):
        for profile,command in [(None,[0.,0.,.45]),("protective",[.15,0.,.35])]:
            s=PathVelocityShaper()
            s.shape([1.4,0,0],100.,"run","path")
            self.assertEqual(s.shape(command,100.05,"run",profile),command)
            self.assertIsNone(s.run_id)

    def test_rejects_nonfinite_input(self):
        s=PathVelocityShaper()
        for command in [[float("nan"),0,0],[0,0,float("inf")],[1,0]]:
            with self.assertRaises(ValueError):s.shape(command,100.,"run","path")
            self.assertEqual(s.previous,[0.,0.,0.])


if __name__=="__main__":unittest.main()
