"""No ROS/SDK calls: lateral command and existing terminal-mode contracts."""
import ast, math, random, unittest
from pathlib import Path
from types import SimpleNamespace
from .nav_config import parameters, supported_velocity, limit_path_velocity, LATERAL_MAX_MPS
from .nav_velocity import PathVelocityShaper, turn_target
from .localization_guard import limit_tracking_velocity

class HolonomicTests(unittest.TestCase):
    def test_both_controllers_sample_left_and_right_with_total_speed_cap(self):
        for speed in [.2,.25,1.4]:
            p=parameters(dict(linear_mps=speed,angular_rps=.5))
            for name in ['FollowPath','TransitPath']:
                d=p['controller_server']['ros__parameters'][name]
                self.assertEqual((d['min_vel_y'],d['max_vel_y']),(-.2,.2))
                self.assertEqual(d['vy_samples'],5)
                self.assertGreater(d['acc_lim_y'],0);self.assertLess(d['decel_lim_y'],0)
                self.assertEqual(d['max_speed_xy'],speed)
                self.assertIn('ObstacleFootprint',d['critics'])
                self.assertIn('BaseObstacle',d['critics'])
            self.assertEqual(p['local_costmap']['local_costmap']['ros__parameters']['update_frequency'],20.)

    def test_pure_sideways_reaches_limit_in_both_directions(self):
        for sign in [-1,1]:
            s=PathVelocityShaper();last=0
            for i in range(20):
                out=s.shape([0,sign*.2,0],100+i*.05,'run','path')
                self.assertEqual(out[0],0);self.assertEqual(out[2],0)
                self.assertGreaterEqual(sign*out[1],0)
                self.assertLessEqual(abs(out[1])-abs(last),.02+1e-9);last=out[1]
            self.assertAlmostEqual(last,sign*.2)

    def test_diagonal_turn_scales_whole_twist(self):
        cmd=[.7,-.2,.9];out,scale=turn_target(cmd)
        for a,b in zip(out,cmd):self.assertAlmostEqual(a,b*scale)
        limited=limit_path_velocity(cmd,dict(linear_mps=.25,angular_rps=.5))
        self.assertLessEqual(math.hypot(*limited[:2]),.25+1e-9)
        self.assertAlmostEqual(limited[0]/cmd[0],limited[1]/cmd[1])
        self.assertAlmostEqual(limited[0]/cmd[0],limited[2]/cmd[2])

    def test_invalid_and_excess_motor_commands_are_rejected(self):
        for cmd in [[0,.21,0],[1.4,.2,0],[-.1,0,0],[0,0,1.21],[0,float('nan'),0],[True,0,0],[],None]:
            self.assertFalse(supported_velocity(cmd),cmd)
        for cmd in [[0,.2,0],[0,-.2,0],[.3,.2,.5],[0,0,.7]]:
            self.assertTrue(supported_velocity(cmd),cmd)
        self.assertFalse(supported_velocity([0,.2,0],lateral=False))

    def test_direction_reversal_does_not_send_old_side(self):
        s=PathVelocityShaper()
        for i in range(20):s.shape([0,.2,0],100+i*.05,'r','path')
        out=s.shape([0,-.2,0],101,'r','path')
        self.assertLessEqual(out[1],0)
        self.assertLess(s.shape([0,-.2,0],101.05,'r','path')[1],0)

    def test_stop_rotation_and_inspection_never_inherit_lateral_speed(self):
        for profile,cmd in [('path',[0,0,0]),('path',[0,0,.5]),(None,[0,0,.45])]:
            s=PathVelocityShaper()
            for i in range(20):s.shape([.2,.2,0],100+i*.05,'r','path')
            out=s.shape(cmd,101,'r',profile)
            self.assertEqual(out[0],0);self.assertEqual(out[1],0)
            if profile is None:self.assertEqual(out,cmd)

    def test_protective_limit_preserves_side_and_turn_ratio(self):
        out=limit_tracking_velocity([.3,-.2,.5],dict(mode='caution'))
        self.assertLessEqual(math.hypot(*out[:2]),.15+1e-9)
        self.assertLess(out[1],0)
        self.assertAlmostEqual(out[0]/.3,out[1]/-.2)
        self.assertAlmostEqual(out[0]/.3,out[2]/.5)

    def test_random_twists_respect_caps_signs_and_acceleration(self):
        rng=random.Random(20261102);s=PathVelocityShaper();prev=[0,0,0]
        for i in range(1000):
            cmd=limit_path_velocity([rng.uniform(0,1.3),rng.uniform(-.2,.2),rng.uniform(-1.2,1.2)],dict(linear_mps=.7,angular_rps=.8))
            target,_=turn_target(cmd);out=s.shape(cmd,100+i*.05,'r','path')
            self.assertTrue(supported_velocity(out))
            self.assertLessEqual(math.hypot(*out[:2]),.7+1e-9)
            for j,(v,t) in enumerate(zip(out,target)):
                self.assertGreaterEqual(v*t,0)
                self.assertLessEqual(abs(v),abs(t)+1e-9)
                if v*prev[j]>=0:self.assertLessEqual(abs(v)-abs(prev[j]),(.02 if j==1 else .04)+1e-9)
            prev=out

    def test_gate_actual_validation_expression_accepts_sideways_only_in_path_modes(self):
        tree=ast.parse(Path(__file__).with_name('nav_gate.py').read_text())
        stmt=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='valid' for t in n.targets))
        expr=compile(ast.Expression(stmt.value),'gate-validation','eval')
        env=dict(fresh=True,run='r',blocked=set(),error=None,values=[0,.2,0],supported_velocity=supported_velocity)
        for mode,expected in [('path',True),('protective',True),(None,False)]:
            env['cmd']=dict(kind='move',motion_profile=mode)
            self.assertEqual(bool(eval(expr,env)),expected)
        env['fresh']=False
        self.assertFalse(eval(expr,env))

    def test_runtime_actual_conversion_keeps_lateral_command(self):
        tree=ast.parse(Path(__file__).with_name('nav_runtime.py').read_text())
        stmt=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='limit_tracking_velocity')
        expr=compile(ast.Expression(stmt.value),'runtime-command','eval')
        mission=SimpleNamespace(last_cmd=[.1,-.2,.3],speeds=dict(linear_mps=.25,angular_rps=.5),state=dict(tracking=dict(mode='normal')))
        out=eval(expr,dict(mission=mission,limit_tracking_velocity=limit_tracking_velocity,limit_path_velocity=limit_path_velocity))
        self.assertEqual(out,mission.last_cmd)

if __name__=='__main__':unittest.main()
