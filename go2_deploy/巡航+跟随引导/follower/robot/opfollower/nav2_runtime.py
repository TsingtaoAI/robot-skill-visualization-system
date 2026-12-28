"""Private-domain Nav2 planner/controller; output is a proposal, never Sport SDK."""
import json
import math
import os
from pathlib import Path
import subprocess
import time


def parameters(namespace, desired_speed=.35):
    footprint=json.dumps([[.43,.38],[.43,-.38],[-.43,-.38],[-.43,.38]])
    common=dict(use_sim_time=False,global_frame='opf_odom',robot_base_frame='opf_base',
        resolution=.1,transform_tolerance=.3,footprint=footprint,footprint_padding=0.,
        track_unknown_space=True,rolling_window=False,update_frequency=10.,publish_frequency=2.,
        plugins=['static_layer','inflation_layer'],
        static_layer=dict(plugin='nav2_costmap_2d::StaticLayer',map_topic='/'+namespace+'/map',
                          map_subscribe_transient_local=True,subscribe_to_updates=False),
        inflation_layer=dict(plugin='nav2_costmap_2d::InflationLayer',inflation_radius=.65,cost_scaling_factor=5.))
    nodes={
        'planner_server':dict(use_sim_time=False,planner_plugins=['GridBased'],
            GridBased=dict(plugin='nav2_navfn_planner/NavfnPlanner',tolerance=.1,use_astar=True,allow_unknown=False)),
        'controller_server':dict(use_sim_time=False,controller_frequency=20.,odom_topic='/'+namespace+'/odom',
            min_x_velocity_threshold=.001,min_y_velocity_threshold=.001,min_theta_velocity_threshold=.001,
            progress_checker_plugin='progress_checker',goal_checker_plugin='goal_checker',controller_plugins=['FollowPath'],
            progress_checker=dict(plugin='nav2_controller::SimpleProgressChecker',required_movement_radius=.08,movement_time_allowance=15.),
            goal_checker=dict(plugin='nav2_controller::SimpleGoalChecker',xy_goal_tolerance=.2,yaw_goal_tolerance=.12,stateful=True),
            FollowPath=dict(plugin='nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController',
                desired_linear_vel=desired_speed,max_linear_accel=5.,max_linear_decel=2.5,
                lookahead_dist=.55,min_lookahead_dist=.4,max_lookahead_dist=.8,
                use_velocity_scaled_lookahead_dist=True,lookahead_time=1.5,transform_tolerance=.3,
                use_rotate_to_heading=True,rotate_to_heading_min_angle=.45,rotate_to_heading_angular_vel=.45,
                max_angular_accel=.7,allow_reversing=False,min_approach_linear_velocity=.25,
                goal_dist_tol=.18,inflation_cost_scaling_factor=5.,
                use_regulated_linear_velocity_scaling=True,regulated_linear_scaling_min_radius=.9,
                regulated_linear_scaling_min_speed=.25,max_allowed_time_to_collision=1.2))}
    result={'/'+namespace+'/'+name:{'ros__parameters':params} for name,params in nodes.items()}
    for name in ('global_costmap','local_costmap'):
        result['/'+namespace+'/'+name+'/'+name]={'ros__parameters':dict(common)}
    return result


class Nav2Runtime:
    def __init__(self,run,namespace='opf_path',desired_speed=.35,maximum_speed=.45,maximum_yaw=.5):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import OccupancyGrid,Odometry
        from nav2_msgs.action import ComputePathToPose,FollowPath
        from tf2_ros import TransformBroadcaster
        import yaml
        self.rclpy=rclpy;self.namespace=namespace;self.run=Path(run);self.processes=[];self.logs=[]
        self.node=rclpy.create_node('path_bridge',namespace=namespace,enable_rosout=False)
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
        self.maps=self.node.create_publisher(OccupancyGrid,'map',qos)
        self.odoms=self.node.create_publisher(Odometry,'odom',10);self.tf=TransformBroadcaster(self.node)
        self.sub=self.node.create_subscription(Twist,'cmd_vel',self.on_command,1)
        self.planner=ActionClient(self.node,ComputePathToPose,'compute_path_to_pose')
        self.controller=ActionClient(self.node,FollowPath,'follow_path')
        self.generation=0;self.active=False;self.command=[0.,0.,0.];self.command_time=0.
        self.goal_handle=None;self.planning=False;self.error=None;self.path=[];self.old_pose=None
        self.latest_map=None;self.latest_pose=None;self.map_stamp=None;self.last_goal=None;self.last_yaw=None;self.input_provider=None
        self.measured_twist=(0.,0.)
        self.grid=None;self.grid_key=None;self.motion_reason=None
        self.maximum_speed=maximum_speed;self.maximum_yaw=maximum_yaw
        self.parameters=parameters(namespace,desired_speed)
        config=self.run/'nav2.yaml'
        # Foxy's parameter parser rejects YAML anchors/aliases.
        config.write_text(yaml.safe_dump(json.loads(json.dumps(self.parameters))))
        try:
            for package,name in (('nav2_planner','planner_server'),('nav2_controller','controller_server')):
                log=(self.run/(name+'.log')).open('wb');self.logs.append(log)
                argv=['/opt/ros/foxy/lib/'+package+'/'+name,'--ros-args','-r','__ns:=/'+namespace,
                      '-r','__node:='+name,'--params-file',str(config)]
                self.processes.append(subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL))
            self.timer=self.node.create_timer(.05,self.publish_inputs)
        except BaseException:self.close();raise

    def on_command(self,msg):
        if self.active:
            from .path_motion import feasible_twist,sweep_free
            command=feasible_twist([float(msg.linear.x),float(msg.linear.y),float(msg.angular.z)],
                                   self.maximum_speed,self.maximum_yaw)
            fresh=(self.latest_pose and time.monotonic()-self.latest_pose[1]<=.5 and
                   self.latest_map and time.monotonic()-self.latest_map['received_monotonic']<=.7)
            safe=fresh and self.grid and sweep_free(self.grid,self.latest_pose[0],command)
            self.command=command if safe else [0.,0.,0.]
            self.motion_reason=None if safe else 'path_footprint_blocked'
            self.command_time=time.monotonic()

    def inputs(self,snapshot,pose,stamp):
        self.latest_map=snapshot;self.latest_pose=(pose,stamp)
        key=(snapshot.get('epoch'),snapshot.get('received_monotonic'))
        if key!=self.grid_key:
            from .search_planner import LocalGrid
            self.grid=LocalGrid(snapshot);self.grid_key=key

    def publish_inputs(self):
        from geometry_msgs.msg import TransformStamped
        from nav_msgs.msg import OccupancyGrid,Odometry
        if self.input_provider:
            supplied=self.input_provider()
            if supplied:self.inputs(*supplied)
        if self.latest_pose is None:return
        pose,received=self.latest_pose
        if time.monotonic()-received>.5:return
        now=self.node.get_clock().now().to_msg();yaw=pose[3]
        tf=TransformStamped();tf.header.stamp=now;tf.header.frame_id='opf_odom';tf.child_frame_id='opf_base'
        tf.transform.translation.x=float(pose[0]);tf.transform.translation.y=float(pose[1]);tf.transform.rotation.z=math.sin(yaw/2);tf.transform.rotation.w=math.cos(yaw/2)
        self.tf.sendTransform(tf)
        odom=Odometry();odom.header=tf.header;odom.child_frame_id='opf_base';odom.pose.pose.position.x=float(pose[0]);odom.pose.pose.position.y=float(pose[1]);odom.pose.pose.orientation=tf.transform.rotation
        if self.old_pose and received>self.old_pose[1]:
            old,t=self.old_pose;dt=received-t
            self.measured_twist=(((pose[0]-old[0])*math.cos(yaw)+(pose[1]-old[1])*math.sin(yaw))/dt,
                math.atan2(math.sin(yaw-old[3]),math.cos(yaw-old[3]))/dt)
        odom.twist.twist.linear.x=float(self.measured_twist[0]);odom.twist.twist.angular.z=float(self.measured_twist[1])
        self.old_pose=(pose,received);self.odoms.publish(odom)
        snap=self.latest_map
        if snap and snap['received_monotonic']!=self.map_stamp:
            msg=OccupancyGrid();msg.header.stamp=now;msg.header.frame_id='opf_odom'
            msg.info.resolution=float(snap['resolution']);msg.info.width=snap['width'];msg.info.height=snap['height']
            msg.info.origin.position.x=float(snap['origin'][0]);msg.info.origin.position.y=float(snap['origin'][1]);msg.info.origin.orientation.w=1.
            msg.data=snap['data'];self.maps.publish(msg);self.map_stamp=snap['received_monotonic']

    def initialize(self):
        from lifecycle_msgs.srv import ChangeState
        from lifecycle_msgs.msg import Transition
        for name in ('planner_server','controller_server'):
            client=self.node.create_client(ChangeState,name+'/change_state')
            deadline=time.monotonic()+12
            while not client.wait_for_service(timeout_sec=.1):
                self.spin(.05)
                if time.monotonic()>deadline:raise RuntimeError('Nav2 lifecycle unavailable: '+name)
            for transition in (Transition.TRANSITION_CONFIGURE,Transition.TRANSITION_ACTIVATE):
                req=ChangeState.Request();req.transition.id=transition;future=client.call_async(req)
                while not future.done():
                    self.spin(.05)
                    if time.monotonic()>deadline:raise RuntimeError('Nav2 lifecycle timeout: '+name)
                if not future.result().success:raise RuntimeError('Nav2 lifecycle rejected: '+name)
        if not self.planner.wait_for_server(timeout_sec=3) or not self.controller.wait_for_server(timeout_sec=3):
            raise RuntimeError('Nav2 actions unavailable')
        from rcl_interfaces.srv import GetParameters
        client=self.node.create_client(GetParameters,'controller_server/get_parameters')
        expected={'FollowPath.'+k:v for k,v in self.parameters['/'+self.namespace+'/controller_server']['ros__parameters']['FollowPath'].items()
                  if k in ('desired_linear_vel','min_approach_linear_velocity','regulated_linear_scaling_min_speed',
                           'use_rotate_to_heading','max_linear_accel','goal_dist_tol','inflation_cost_scaling_factor')}
        req=GetParameters.Request();req.names=list(expected)
        future=client.call_async(req);deadline=time.monotonic()+3
        while not future.done():
            self.spin(.02)
            if time.monotonic()>deadline:raise RuntimeError('Nav2 parameter verification timed out')
        actual={name:(v.bool_value if v.type==1 else v.double_value) for name,v in zip(req.names,future.result().values)}
        (self.run/'controller_parameters.json').write_text(json.dumps(actual,indent=2))
        if any(abs(actual[k]-v)>1e-6 for k,v in expected.items()):
            raise RuntimeError('Private Nav2 configuration mismatch: '+str(actual))

    def spin(self,seconds=.001):
        for p in self.processes:
            if p.poll() is not None:raise RuntimeError('Private Nav2 process exited')
        self.rclpy.spin_once(self.node,timeout_sec=seconds)

    def cancel(self):
        self.active=False;self.command=[0.,0.,0.];self.command_time=0.;self.generation+=1;self.planning=False;self.last_goal=None
        if self.goal_handle:self.goal_handle.cancel_goal_async();self.goal_handle=None

    def navigate(self,goal,look_at=None):
        from nav2_msgs.action import ComputePathToPose
        from geometry_msgs.msg import PoseStamped
        if self.planning:return
        yaw=0.
        if look_at is not None:yaw=math.atan2(look_at[1]-goal[1],look_at[0]-goal[0])
        elif self.latest_pose:yaw=self.latest_pose[0][3]
        blocked=False
        if self.active and self.path and self.grid and self.latest_pose:
            nearest=min(range(len(self.path)),key=lambda i:math.dist(self.path[i],self.latest_pose[0][:2]))
            for p in self.path[nearest:]:
                x,y=self.grid.cell(p)
                if not self.grid.inside((x,y)) or not self.grid.walkable[y,x]:blocked=True;break
        if (self.active and not blocked and self.last_goal is not None and math.dist(goal,self.last_goal)<.25
                and self.last_yaw is not None and abs(math.atan2(math.sin(yaw-self.last_yaw),math.cos(yaw-self.last_yaw)))<.15):
            return
        # Goal hysteresis prevents restarting the action for every perception
        # frame. The controller still receives every local map update.
        self.generation+=1;generation=self.generation;self.planning=True;self.error=None
        pose=PoseStamped();pose.header.frame_id='opf_odom';pose.header.stamp=self.node.get_clock().now().to_msg()
        pose.pose.position.x=float(goal[0]);pose.pose.position.y=float(goal[1])
        pose.pose.orientation.z=math.sin(yaw/2);pose.pose.orientation.w=math.cos(yaw/2)
        request=ComputePathToPose.Goal();request.pose=pose;request.planner_id='GridBased'
        future=self.planner.send_goal_async(request)
        def planned_ack(f):
            handle=f.result()
            if generation!=self.generation:
                if handle.accepted:handle.cancel_goal_async()
                return
            if not handle.accepted:self.planning=False;self.error='path_rejected';self.cancel();return
            handle.get_result_async().add_done_callback(planned)
        def planned(f):
            if generation!=self.generation:return
            result=f.result()
            if result.status!=4 or not result.result.path.poses:
                self.error='path_unreachable';self.cancel();return
            path=result.result.path;self.path=[[p.pose.position.x,p.pose.position.y] for p in path.poses]
            self._submit_path(path,goal,yaw,generation)
        future.add_done_callback(planned_ack)

    def follow_reference(self, points):
        """Give Nav2 the recorded polyline directly, preserving its corners."""
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Path as NavPath
        path = NavPath()
        path.header.frame_id = 'opf_odom'
        path.header.stamp = self.node.get_clock().now().to_msg()
        for i, point in enumerate(points):
            a, b = (points[i-1], point) if i == len(points)-1 else (point, points[i+1])
            yaw = math.atan2(b[1]-a[1], b[0]-a[0])
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y = map(float, point)
            pose.pose.orientation.z = math.sin(yaw/2)
            pose.pose.orientation.w = math.cos(yaw/2)
            path.poses.append(pose)
        self.generation += 1
        self.planning = True
        self.error = None
        self.path = points
        self._submit_path(path,points[-1],yaw,self.generation)

    def _submit_path(self, path, goal, yaw, generation):
        from nav2_msgs.action import FollowPath
        def follow_ack(f):
            handle=f.result()
            if generation!=self.generation:
                if handle.accepted:handle.cancel_goal_async()
                return
            self.planning=False
            if not handle.accepted:self.error='controller_rejected';self.cancel();return
            self.goal_handle=handle;self.active=True;self.last_goal=list(goal);self.last_yaw=yaw
            handle.get_result_async().add_done_callback(finished)
        def finished(f):
            if generation!=self.generation:return
            self.active=False;self.command=[0.,0.,0.];self.goal_handle=None
            if f.result().status!=4:self.error='path_execution_failed'
        request = FollowPath.Goal()
        request.path = path
        request.controller_id = 'FollowPath'
        self.controller.send_goal_async(request).add_done_callback(follow_ack)

    def close(self):
        if getattr(self,'node',None):
            self.cancel()
            try:self.rclpy.spin_once(self.node,timeout_sec=.05)
            except Exception:pass
        for p in self.processes:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=3)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        for log in self.logs:log.close()
        if getattr(self,'node',None):
            self.planner.destroy();self.controller.destroy()
            self.node.destroy_node();self.node=None
