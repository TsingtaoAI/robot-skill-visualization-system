"""Foxy Nav2 configuration and bounded operator speed settings."""
import math,json
from .nav_maps import PLANNING_MAP_TOPIC

SPEED_LIMITS=dict(linear_mps=[.20,1.40],angular_rps=[.40,1.20])
DEFAULT_SPEEDS=dict(linear_mps=.25,angular_rps=.50)
# Foxy DWB holonomic sampling. Provisional Go2 lateral limits: field test pending.
LATERAL_MAX_MPS=.20
LATERAL_ACCEL=.40
LATERAL_DECEL=.60
HOLONOMIC_REVISION='dwb_lateral_20261102'

def supported_velocity(values, lateral=True):
    """Actuator envelope; no clamping of invalid/nonfinite motor requests."""
    if not isinstance(values,(list,tuple)) or len(values)!=3:
        return False
    if not all(type(v) in (int,float) and math.isfinite(v) for v in values):
        return False
    vx,vy,w=values
    return (vx>=0 and abs(vy)<=(LATERAL_MAX_MPS+1e-5 if lateral else 1e-6)
            and math.hypot(vx,vy)<=SPEED_LIMITS['linear_mps'][1]+1e-5
            and abs(w)<=SPEED_LIMITS['angular_rps'][1]+1e-5)

def limit_path_velocity(values,speeds):
    """Scale the entire twist to task limits, preserving its instantaneous path."""
    if not supported_velocity(values):
        raise ValueError('Unsupported controller velocity')
    vx,vy,w=values
    scale=min(1.,speeds['linear_mps']/max(math.hypot(vx,vy),1e-9),
              speeds['angular_rps']/max(abs(w),1e-9),
              LATERAL_MAX_MPS/max(abs(vy),1e-9))
    return [float(v)*scale for v in values]

# Shared cap for native Spin configuration and terminal/path-start command clipping.
HEADING_MAX_RPS=.70
# Use the same accepted position window for terminal rotation and confirmation.
GOAL_XY_TOLERANCE=.30
ARRIVAL_XY_TOLERANCE=.30
ARRIVAL_SETTLED_XY_TOLERANCE=.40
# Native convergence target leaves measured Go2 settling margin before
# SEC's 12 degree stopped acceptance. No early outer-loop cancellation.
GOAL_YAW_TOLERANCE=math.radians(5)
ARRIVAL_YAW_TOLERANCE=math.radians(10)
# Stop inside 10 degrees; allow two degrees of settling/estimator fluctuation.
ARRIVAL_SETTLED_YAW_TOLERANCE=math.radians(12)
# Unitree Go2 standing envelope: 0.70 x 0.31 m (unitree.com/go2/).
# Keep the 70 x 31 cm body envelope; add 2 cm per side.
# Narrow-door trial, 2026-10-27: accessories confirmed within the body envelope.
ROBOT_LENGTH=.70
ROBOT_WIDTH=.31
FOOTPRINT_PADDING=.02
MIN_PATH_CLEARANCE=ROBOT_WIDTH/2+FOOTPRINT_PADDING
FOOTPRINT=[[ROBOT_LENGTH/2,ROBOT_WIDTH/2],[ROBOT_LENGTH/2,-ROBOT_WIDTH/2],[-ROBOT_LENGTH/2,-ROBOT_WIDTH/2],[-ROBOT_LENGTH/2,ROBOT_WIDTH/2]]

def speed_profile(value=None):
    value=DEFAULT_SPEEDS if value is None else value
    if not isinstance(value,dict):raise ValueError('速度设置必须是对象')
    result={}
    for key,(low,high) in SPEED_LIMITS.items():
        number=value.get(key)
        if isinstance(number,bool) or not isinstance(number,(float,int)) or not math.isfinite(number) or not low<=number<=high:
            raise ValueError(('前进速度' if key=='linear_mps' else '转向速度')+'范围为 %s–%s'%(low,high))
        result[key]=float(number)
    return result

def parameters(speeds=None):
    speeds=speed_profile(speeds)
    static=dict(plugin='nav2_costmap_2d::StaticLayer',map_topic=PLANNING_MAP_TOPIC,map_subscribe_transient_local=True)
    inflation=dict(plugin='nav2_costmap_2d::InflationLayer',inflation_radius=.60,cost_scaling_factor=3.)
    common=dict(use_sim_time=True,robot_base_frame='sec_live_base',resolution=.05,transform_tolerance=.5,footprint=json.dumps(FOOTPRINT),footprint_padding=FOOTPRINT_PADDING,always_send_full_costmap=True,track_unknown_space=True)
    globalmap=dict(common,global_frame='sec_live_map',update_frequency=2.,publish_frequency=1.,rolling_window=False,plugins=['static_layer','inflation_layer'],static_layer=static,inflation_layer=inflation)
    obstacle=dict(plugin='nav2_costmap_2d::ObstacleLayer',enabled=True,observation_sources='scan',scan=dict(topic='/sec_nav/obstacles',data_type='LaserScan',clearing=True,marking=True,max_obstacle_height=1.,obstacle_max_range=4.,raytrace_max_range=5.,obstacle_range=4.,raytrace_range=5.,observation_persistence=0.,expected_update_rate=.5,inf_is_valid=False))
    globalmap.update(plugins=['static_layer','obstacle_layer','inflation_layer'],obstacle_layer=obstacle)
    # Local collision checks follow continuous odometry and live lidar.
    # The saved map remains authoritative for global planning/localization.
    local=dict(common,global_frame='sec_live_odom',update_frequency=20.,publish_frequency=10.,rolling_window=True,width=6,height=6,track_unknown_space=False,plugins=['obstacle_layer','inflation_layer'],obstacle_layer=obstacle,inflation_layer=inflation)
    # Nonzero forward samples stay above Go2's observed walking deadband.
    follow=dict(plugin='dwb_core::DWBLocalPlanner',trajectory_generator_name='dwb_plugins::StandardTrajectoryGenerator',
        min_vel_x=0.,min_vel_y=-LATERAL_MAX_MPS,max_vel_x=speeds['linear_mps'],max_vel_y=LATERAL_MAX_MPS,max_vel_theta=speeds['angular_rps'],
        min_speed_xy=.20,max_speed_xy=speeds['linear_mps'],min_speed_theta=.40,
        acc_lim_x=.8,acc_lim_y=LATERAL_ACCEL,acc_lim_theta=.8,decel_lim_x=-1.,decel_lim_y=-LATERAL_DECEL,decel_lim_theta=-.8,
        vx_samples=max(2,int(speeds['linear_mps']/.20)+1),vy_samples=5,vtheta_samples=21,
        sim_time=1.5,linear_granularity=.025,angular_granularity=.05,transform_tolerance=.5,
        xy_goal_tolerance=GOAL_XY_TOLERANCE,trans_stopped_velocity=.05,prune_plan=True,prune_distance=1.,
        short_circuit_trajectory_evaluation=True,debug_trajectory_details=False,publish_evaluation=False,publish_trajectories=False,publish_local_plan=True,
        critics=['RotateToGoal','Oscillation','BaseObstacle','ObstacleFootprint','GoalAlign','PathAlign','PathDist','GoalDist'],
        # Score near-term yaw, but still collision-check the full 1.5 s trajectory.
        # End-of-trajectory scoring plus the 0.4 rad/s deadband can prefer zero
        # before the requested heading has actually been reached.
        RotateToGoal=dict(scale=32.,slowing_factor=5.,lookahead_time=.3),
        # Keep this critic nonzero: it must still reject lethal/unknown footprint
        # intersections. Its soft inflation score should not outweigh all progress.
        BaseObstacle=dict(scale=.04),ObstacleFootprint=dict(scale=.10),GoalAlign=dict(scale=10.,forward_point_distance=.2),
        PathAlign=dict(scale=24.,forward_point_distance=.2),PathDist=dict(scale=24.),GoalDist=dict(scale=32.))
    transit=dict(follow,critics=[v for v in follow['critics'] if v not in ('RotateToGoal','GoalAlign')])
    return {
      'planner_server':{'ros__parameters':dict(use_sim_time=True,expected_planner_frequency=1.,planner_plugins=['GridBased'],GridBased=dict(plugin='nav2_navfn_planner/NavfnPlanner',tolerance=.1,use_astar=True,allow_unknown=False))},
      'global_costmap':{'global_costmap':{'ros__parameters':globalmap}},
      # Runtime enforces a 15 s translation/heading progress watchdog. Foxy's
      # XY-only checker remains a secondary cap rather than interrupting turns.
      'controller_server':{'ros__parameters':dict(use_sim_time=True,controller_frequency=20.,odom_topic='/sec_nav/odom',min_x_velocity_threshold=.001,min_y_velocity_threshold=.001,min_theta_velocity_threshold=.001,progress_checker_plugin='progress_checker',goal_checker_plugin='goal_checker',controller_plugins=['FollowPath','TransitPath'],progress_checker=dict(plugin='nav2_controller::SimpleProgressChecker',required_movement_radius=.08,movement_time_allowance=60.),goal_checker=dict(plugin='nav2_controller::SimpleGoalChecker',xy_goal_tolerance=GOAL_XY_TOLERANCE,yaw_goal_tolerance=GOAL_YAW_TOLERANCE,stateful=True),FollowPath=follow,TransitPath=transit)},
      'sec_heading_server':{'ros__parameters':dict(use_sim_time=True,cycle_frequency=15.,
        recovery_plugins=['spin'],spin=dict(plugin='nav2_recoveries/Spin'),
        costmap_topic='/local_costmap/costmap_raw',footprint_topic='/local_costmap/published_footprint',
        global_frame='sec_live_odom',robot_base_frame='sec_live_base',transform_tolerance=.5,
        simulate_ahead_time=.8,max_rotational_vel=min(HEADING_MAX_RPS,speeds['angular_rps']),min_rotational_vel=.4,rotational_acc_lim=.8)},
      'local_costmap':{'local_costmap':{'ros__parameters':local}}
    }
