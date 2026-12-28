"""Real installed ROS components, recorded sensors only, isolated loopback domain."""
import argparse,json,math,os,signal,subprocess,time
from pathlib import Path
import numpy as np
from .geometry import LEGACY_R,LEGACY_T,rotation

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--variant',choices=['baseline','leveled','native_reference'],required=True);a=ap.parse_args()
    if os.environ.get('ROS_LOCALHOST_ONLY')!='1' or os.environ.get('ROS_DOMAIN_ID')!='163':raise RuntimeError('Replay requires loopback-only ROS domain 163')
    root=Path(a.data).resolve();root.relative_to(Path('/home/unitree/nav_thesis_sec').resolve());out=root/a.variant;out.mkdir(exist_ok=True)
    z=np.load(str(root/'decoded.npz'));ts=z['stamps'];od=z['odom'];offsets=z['offsets'];pts=z['xyz'];analysis=json.loads((root/'analysis.json').read_text());cal=analysis.get('calibration',{})
    native=a.variant=='native_reference'
    corr=np.asarray(cal['rotation']) if a.variant=='leveled' else np.eye(3);floor=cal['offset'] if a.variant=='leveled' else -.30
    # Near/far limits are identical. Rotation and floor-height reference are the
    # geometric differences. Live operation remains disabled pending calibration.
    prefix='/sec_replay';base='sec_scan_level';odomframe='sec_odom';mapframe='sec_map'
    converter={'/**':{'ros__parameters':dict(use_sim_time=True,target_frame="",transform_tolerance=.1,min_height=float(floor+.15),max_height=float(floor+1.5),angle_min=-math.pi,angle_max=math.pi,angle_increment=math.pi/360,scan_time=.5,range_min=.2,range_max=8.,use_inf=True,queue_size=5)}}
    slam={'/**':{'ros__parameters':dict(use_sim_time=True,solver_plugin='solver_plugins::CeresSolver',ceres_linear_solver='SPARSE_NORMAL_CHOLESKY',ceres_preconditioner='SCHUR_JACOBI',ceres_trust_strategy='LEVENBERG_MARQUARDT',ceres_dogleg_type='TRADITIONAL_DOGLEG',ceres_loss_function='None',odom_frame=odomframe,map_frame=mapframe,base_frame=base,scan_topic=prefix+'/scan',mode='mapping',debug_logging=False,throttle_scans=1,transform_publish_period=.02,map_update_interval=.5,resolution=.05,max_laser_range=8.,minimum_time_interval=.1,transform_timeout=.3,tf_buffer_duration=30.,stack_size_to_use=40000000,enable_interactive_mode=False,use_scan_matching=True,use_scan_barycenter=True,minimum_travel_distance=0.,minimum_travel_heading=0.,scan_buffer_size=10,scan_buffer_maximum_scan_distance=10.,link_match_minimum_response_fine=.1,link_scan_maximum_distance=1.5,loop_search_maximum_distance=3.,do_loop_closing=True,loop_match_minimum_chain_size=10,loop_match_maximum_variance_coarse=3.,loop_match_minimum_response_coarse=.35,loop_match_minimum_response_fine=.45,correlation_search_space_dimension=.5,correlation_search_space_resolution=.01,correlation_search_space_smear_deviation=.1,loop_search_space_dimension=8.,loop_search_space_resolution=.05,loop_search_space_smear_deviation=.03,distance_variance_penalty=.5,angle_variance_penalty=1.,fine_search_angle_offset=.00349,coarse_search_angle_offset=.349,coarse_angle_resolution=.0349,minimum_angle_penalty=.9,minimum_distance_penalty=.5,use_response_expansion=True)}}
    if native:
        import yaml
        cfg=yaml.safe_load((root/'upstream_slam.yaml').read_text())['slam_toolbox']['ros__parameters']
        cfg.update(use_sim_time=True,odom_frame=odomframe,map_frame=mapframe,base_frame=base,scan_topic=prefix+'/scan',enable_interactive_mode=False)
        slam={'/**':{'ros__parameters':cfg}}
        converter['/**']['ros__parameters'].update(min_height=.1,max_height=.5,angle_min=-3.14,angle_max=3.14,angle_increment=.0087,scan_time=.1,range_min=0.,range_max=10.)
    for name,value in [('converter',converter),('slam',slam)]:(out/(name+'.yaml')).write_text(json.dumps(value))
    import rclpy
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from sensor_msgs.msg import PointCloud2,PointField,LaserScan
    from nav_msgs.msg import OccupancyGrid
    from geometry_msgs.msg import TransformStamped,PoseWithCovarianceStamped
    from tf2_msgs.msg import TFMessage
    from rosgraph_msgs.msg import Clock
    from tf2_ros import TransformBroadcaster
    from rclpy.parameter import Parameter
    rclpy.init();node=rclpy.create_node('sec_recorded_sensor_player');node.set_parameters([Parameter('use_sim_time',value=True)])
    qos=QoSProfile(depth=50,reliability=ReliabilityPolicy.BEST_EFFORT);mq=QoSProfile(depth=20,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    clock=node.create_publisher(Clock,'/clock',10);cloud=node.create_publisher(PointCloud2,prefix+'/cloud',10);scanpub=node.create_publisher(LaserScan,prefix+'/scan',10);broadcaster=TransformBroadcaster(node)
    scans=[];maps=[];poses=[];seen_scans=set();delivery={'retries':0,'duplicate_scans':0};clock_t=[float(ts[0])];processes=[];logs=[];report={};started=time.monotonic()
    def nowstamp(header,t):header.stamp.sec=int(t);header.stamp.nanosec=int(round((t-int(t))*1e9))
    def onscan(m):
        stamp=(m.header.stamp.sec,m.header.stamp.nanosec)
        if stamp in seen_scans:
            delivery['duplicate_scans']+=1
            return
        seen_scans.add(stamp)
        ranges=np.asarray(m.ranges);ok=np.isfinite(ranges)&(ranges>=m.range_min)&(ranges<=m.range_max);angles=m.angle_min+np.arange(len(ranges))*m.angle_increment
        # Missing 3D samples are unknown, not rays proving free space to 8 m.
        # Karto ignores measurements below range_min. Preserve valid distances.
        m.ranges=np.where(ok,ranges,float('-inf')).astype(float).tolist();scanpub.publish(m)
        scans.append(dict(t=float(m.header.stamp.sec+m.header.stamp.nanosec*1e-9-ts[0]),count=int(ok.sum()),xy=np.stack([ranges[ok]*np.cos(angles[ok]),ranges[ok]*np.sin(angles[ok])],axis=1).round(4).tolist()))
    def onmap(m):
        maps.append(dict(t=float(clock_t[0]-ts[0]),w=m.info.width,h=m.info.height,resolution=m.info.resolution,origin=[m.info.origin.position.x,m.info.origin.position.y],data=list(m.data)))
    def onpose(m):
        p=m.pose.pose.position;q=m.pose.pose.orientation;poses.append(dict(t=float(clock_t[0]-ts[0]),p=[p.x,p.y,p.z],yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))))
    def ontf(m):
        # This Foxy build publishes map->odom TF but no pose topic. Measure the
        # composed map->base pose from the real SLAM transform and recorded odom.
        for tr in m.transforms:
            if tr.header.frame_id!=mapframe or tr.child_frame_id!=odomframe:continue
            xy,yaw=odpose(clock_t[0]);v=tr.transform.translation;q=tr.transform.rotation;rot=rotation([q.x,q.y,q.z,q.w]);p=rot@np.array([xy[0],xy[1],0.])+[v.x,v.y,v.z]
            poses.append(dict(t=float(clock_t[0]-ts[0]),p=p.tolist(),yaw=float(math.atan2(rot[1,0],rot[0,0])+yaw),source='slam_map_to_odom_tf_plus_recorded_odom'))
    subs=[node.create_subscription(LaserScan,prefix+'/scan_raw',onscan,qos),node.create_subscription(OccupancyGrid,prefix+'/map',onmap,mq),node.create_subscription(TFMessage,'/tf',ontf,qos)]
    def spin(seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=min(.02,max(0.,end-time.monotonic())))
    def launch(binary,config,remaps):
        log=open(out/(config+'.log'),'wb');logs.append(log);cmd=[binary,'--ros-args','--params-file',str(out/(config+'.yaml')),'-r','__node:=sec_'+config]
        for src,dst in remaps.items():cmd+=['-r',src+':='+dst]
        env=dict(os.environ,ROS_LOG_DIR=str(out/'ros_logs'));p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,start_new_session=True);processes.append((config,p));return p
    def publish_clock(t):
        c=Clock();c.clock.sec=int(t);c.clock.nanosec=int((t-int(t))*1e9);clock.publish(c);clock_t[0]=t
    def odpose(t):
        i=np.searchsorted(od[:,0],t);i=max(1,min(len(od)-1,i));lo,hi=od[i-1],od[i];alpha=float(np.clip((t-lo[0])/(hi[0]-lo[0]),0,1));pos=lo[1:4]*(1-alpha)+hi[1:4]*alpha
        # Native odometry is used only as a recorded planar prior, not truth.
        r0=rotation(od[0,4:8]);yaw0=math.atan2(r0[1,0],r0[0,0]);r=rotation(lo[4:8]);yaw=math.atan2(r[1,0],r[0,0])-yaw0
        c,s=math.cos(yaw0),math.sin(yaw0);xy=np.array([[c,s],[-s,c]])@(pos[:2]-od[0,1:3]);return xy,yaw
    def pubtf(t):
        xy,yaw=odpose(t);tr=TransformStamped();nowstamp(tr.header,t);tr.header.frame_id=odomframe;tr.child_frame_id=base;tr.transform.translation.x=float(xy[0]);tr.transform.translation.y=float(xy[1]);tr.transform.rotation.z=math.sin(yaw/2);tr.transform.rotation.w=math.cos(yaw/2);broadcaster.sendTransform(tr)
    try:
        launch('/opt/ros/foxy/lib/pointcloud_to_laserscan/pointcloud_to_laserscan_node','converter',{'cloud_in':prefix+'/cloud','scan':prefix+'/scan_raw'})
        launch('/opt/ros/foxy/lib/slam_toolbox/sync_slam_toolbox_node','slam',{'map':prefix+'/map','map_metadata':prefix+'/map_metadata','pose':prefix+'/pose'})
        for _ in range(25):publish_clock(float(ts[0]));pubtf(float(ts[0]));spin(.1)
        ready=all(p.poll() is None for _,p in processes)
        if not ready:raise RuntimeError('A ROS component failed at startup; inspect logs')
        deadline=time.monotonic()+5.
        while (cloud.get_subscription_count()==0 or scanpub.get_subscription_count()==0) and time.monotonic()<deadline:spin(.1)
        if cloud.get_subscription_count()==0 or scanpub.get_subscription_count()==0:raise RuntimeError('Replay consumers did not connect')
        pending=[];last_emit=ts[0];emits=0
        for i,t in enumerate(ts):
            if i:spin(float(t-ts[i-1]))
            publish_clock(float(t));pubtf(float(t));spin(.005)
            b=pts[offsets[i]:offsets[i+1]]
            if not native:
                b=b@LEGACY_R.T+LEGACY_T
                own=(b[:,0]>-.7)&(b[:,0]<-.1)&(np.abs(b[:,1])<.3)&(b[:,2]>-.65)&(b[:,2]<.05);b=b[~own]@corr.T
            # 0.5 s rolling frame accumulation with recorded planar motion
            # compensation. No invented returns for unobserved azimuths.
            xy,yaw=odpose(float(t));c,s=math.cos(yaw),math.sin(yaw);r=np.array([[c,-s],[s,c]])
            if native:
                # Input already advertises common odom coordinates. Rebase the
                # entire world once, never apply the raw-lidar mounting matrix.
                world=b[(b[:,2]>=.2)&(b[:,2]<=.8)].copy()
                r0=rotation(od[0,4:8]);y0=math.atan2(r0[1,0],r0[0,0]);c0,s0=math.cos(y0),math.sin(y0)
                world[:,:2]=(world[:,:2]-od[0,1:3])@np.array([[c0,-s0],[s0,c0]])
            else:
                world=b.copy();world[:,:2]=b[:,:2]@r.T+xy
            pending.append((float(t),world))
            pending=pending[-25:] if native else [v for v in pending if t-v[0]<=.5]
            # The reference SLAM travel gate will retain only the first scan
            # while stationary. Let its first scan have the full 25-frame input.
            if native and len(pending)<25:continue
            if not native and t-last_emit<.5 and i!=len(ts)-1:continue
            p=np.concatenate([v[1] for v in pending]);p[:,:2]=(p[:,:2]-xy)@r;p=p.astype('<f4');m=PointCloud2();nowstamp(m.header,float(t));m.header.frame_id=base;m.height=1;m.width=len(p);m.fields=[PointField(name=k,offset=j*4,datatype=7,count=1) for j,k in enumerate(('x','y','z'))];m.point_step=12;m.row_step=12*len(p);m.is_dense=True;m.data=p.tobytes();cloud.publish(m);last_emit=t;emits+=1;spin(.05)
            # Keep source timestamps unchanged, but allow offline processing to
            # catch up. A dropped conversion invalidates this comparison.
            for attempt in range(4):
                deadline=time.monotonic()+.5
                while len(scans)<emits and time.monotonic()<deadline:spin(.02)
                if len(scans)==emits:break
                # SensorDataQoS is best effort. Retry the identical recording
                # sample, deduplicating by source stamp before SLAM consumes it.
                if attempt<3:cloud.publish(m);delivery['retries']+=1
            if len(scans)!=emits:raise RuntimeError('Missing or duplicate converted scan: %d emitted, %d received' % (emits,len(scans)))
            (out/'progress.json').write_text(json.dumps(dict(state='replaying',frame=i+1,total=len(ts),elapsed_source_s=float(t-ts[0]),scan_count=len(scans),map_updates=len(maps))))
        for j in range(30):publish_clock(float(ts[-1]+(j+1)*.1));pubtf(float(ts[-1]+(j+1)*.1));spin(.1)
        report=dict(variant=a.variant,cloud_frames=len(ts),aggregate_clouds=emits,scans_received=len(scans),map_updates=len(maps),slam_poses=len(poses),scan_finite_bins_mean=float(np.mean([x['count'] for x in scans])) if scans else 0,domain=163,localhost_only=True,source_duration_s=float(ts[-1]-ts[0]),minimum_travel_distance_for_static_diagnostic=0.,accepted_for_live=False)
        if poses:
            p=np.array([v['p'] for v in poses]);report['slam_position_span_m']=np.ptp(p,axis=0).tolist();report['slam_yaw_span_deg']=float(np.ptp(np.unwrap([v['yaw'] for v in poses]))*180/np.pi)
        if maps:report['occupied_cells']=int(np.sum(np.asarray(maps[-1]['data'])>50))
        report['scan_delivery_complete']=len(scans)==emits
        report['offline_delivery']=delivery
        if native:
            report.update(input_topic='/utlidar/cloud_deskewed',input_frame='odom',accumulated_frames=25,startup_warmup_frames=25,minimum_travel_distance_for_static_diagnostic=None,upstream_minimum_travel_distance=.15,source_scan_rate_hz=float(1/np.median(np.diff(ts))),adaptations=['Foxy standard components','Private loopback ROS domain and source-time clock','Virtual planar scan origin follows native robot_odom base_link XY/yaw; no unverified 0.28945m offset','One unique scan per source cloud, no timer republishing stale frames','Wait for 25 source clouds before first scan','Unknown rays remain invalid'])
        report['pipeline_completed']=bool(scans and maps and report['scan_delivery_complete'])
        if not report['pipeline_completed']:report['error']='No scan or map output; do not claim successful mapping'
    except Exception as exc:report.update(pipeline_completed=False,error=str(exc))
    finally:
        for name,p in reversed(processes):
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGINT)
                try:p.wait(timeout=6)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=5)
        for log in logs:log.close()
        report['exit_codes']={name:p.returncode for name,p in processes};report['wall_seconds']=time.monotonic()-started
        (out/'report.json').write_text(json.dumps(report,indent=2));(out/'timeline.json').write_text(json.dumps(dict(scans=scans,maps=maps,poses=poses),separators=(',',':')));(out/'progress.json').write_text(json.dumps(dict(state='complete' if report.get('pipeline_completed') else 'failed',report=report)))
        node.destroy_node();rclpy.shutdown();print(json.dumps(report))
    if not report.get('pipeline_completed'):raise SystemExit(1)

if __name__=='__main__':run()
