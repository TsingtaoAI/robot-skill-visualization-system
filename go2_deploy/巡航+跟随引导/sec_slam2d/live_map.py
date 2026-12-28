"""Live experimental mapping in a private loopback ROS domain; no motion API."""
import argparse,collections,fcntl,json,math,os,pickle,shlex,signal,subprocess,time
from pathlib import Path
import numpy as np
import yaml
from .map_json import MapJson
from .live_math import relative_pose,world_to_local,wrap
from .resume_support import Alignment,compose,graph_config
from .nav_alignment import NavigationAlignment,occlusion_allowed
from .nav_state import AsyncAlignment
from .nav_display import DisplayPublisher
from .nav_scene_tracking import sensor_evidence
from .resume_localization import ResumeAmcl,publish_parent_map,valid_request

def atomic(path,value,encoder=None):
    raw=encoder.snapshot(value) if encoder is not None else json.dumps(value,separators=(',',':'))
    tmp=path.with_suffix('.tmp');tmp.write_text(raw);os.replace(tmp,path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--session',required=True);ap.add_argument('--duration',type=float,default=1200);a=ap.parse_args()
    if os.environ.get('ROS_DOMAIN_ID')!='164' or os.environ.get('ROS_LOCALHOST_ONLY')!='1':raise RuntimeError('Mapper requires private loopback ROS domain 164')
    root=Path(a.session).resolve();root.relative_to(Path('/home/unitree/nav_thesis_sec/slam2d_ws/live_sessions').resolve());root.mkdir(parents=True,exist_ok=True);(root/'spool').mkdir(exist_ok=True)
    resume=json.loads((root/'resume.json').read_text()) if (root/'resume.json').exists() else None
    parent=json.loads((root/'parent_map/occupancy_grid.json').read_text()) if resume else None
    resume_amcl=bool(resume and not resume.get('navigation_only') and resume.get('amcl_relocalization'))
    alignment=(NavigationAlignment(parent) if resume.get('navigation_only') or resume_amcl else Alignment(parent)) if resume else None
    lock=open(root.parent/'live.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    running=[True];signal.signal(signal.SIGTERM,lambda *_:running.__setitem__(0,False))
    import rclpy
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from sensor_msgs.msg import PointCloud2,PointField,LaserScan
    from nav_msgs.msg import OccupancyGrid,Odometry
    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage
    from rosgraph_msgs.msg import Clock
    from tf2_ros import TransformBroadcaster
    from rclpy.parameter import Parameter
    rclpy.init();node=rclpy.create_node('sec_live_map_reader');node.set_parameters([Parameter('use_sim_time',value=True)])
    q=QoSProfile(depth=100,reliability=ReliabilityPolicy.BEST_EFFORT);mq=QoSProfile(depth=5,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    clock=node.create_publisher(Clock,'/clock',10);cloud=node.create_publisher(PointCloud2,'/sec_live/cloud',10);scanpub=node.create_publisher(LaserScan,'/sec_live/scan',10);tf=TransformBroadcaster(node)
    nav_mode=bool(resume and resume.get('navigation_only'));odompub=node.create_publisher(Odometry,'/sec_nav/odom',10) if nav_mode else None;last_odom=None
    cfg=yaml.safe_load((root/'upstream_slam.yaml').read_text())['slam_toolbox']['ros__parameters']
    cfg.update(use_sim_time=True,odom_frame='sec_live_odom',map_frame='sec_live_map',base_frame='sec_live_base',scan_topic='/sec_live/scan',enable_interactive_mode=False)
    if not nav_mode:cfg['map_update_interval']=.2
    mapping_cfg=dict(cfg)
    amcl=None;obstacles=None;obstacle_pub=None;parent_map_pub=None
    if nav_mode or resume_amcl:
        from .amcl_support import AmclSession,parameters as amcl_parameters
        from .nav_observations import ObstacleScan
        seed=resume.get('initial_pose')
        if seed is None:
            cells=np.flatnonzero((np.asarray(parent['data'])>=0)&(np.asarray(parent['data'])<=19))
            if not len(cells):raise RuntimeError('地图没有可定位的已知空地')
            cell=int(cells[len(cells)//2]);seed=[parent['origin'][0]+(cell%parent['w']+.5)*parent['resolution'],parent['origin'][1]+(cell//parent['w']+.5)*parent['resolution'],0.]
        amcl=ResumeAmcl(node,seed) if resume_amcl else AmclSession(node,resume.get('localization_mode','manual'),seed)
        if resume_amcl:parent_map_pub=publish_parent_map(node,parent)
        (root/'amcl.yaml').write_text(json.dumps({'/**':{'ros__parameters':amcl_parameters()}}))
        if nav_mode:obstacles=ObstacleScan();obstacle_pub=node.create_publisher(LaserScan,'/sec_nav/obstacles',10)
    elif resume:cfg=graph_config(cfg,root/'parent_map',resume['initial_pose'],True)
    conv=dict(use_sim_time=True,target_frame='',queue_size=20,min_height=.1,max_height=.5,angle_min=-3.14,angle_max=3.14,angle_increment=.0087,scan_time=.1,range_min=0.,range_max=10.,use_inf=True)
    for name,params in [('slam',cfg),('converter',conv)]: (root/(name+'.yaml')).write_text(json.dumps({'/**':{'ros__parameters':params}}))
    state=dict(state='starting',session=str(root),scans=0,emitted=0,map_updates=0,source_frames=0,cloud_age_s=None,scan=None,map=None,pose=None,map_pose=None,experimental=True,navigation_started=False)
    if resume:state.update(map=parent,resume=dict(parent_map_id=resume['parent_map_id'],confirmed=False,graph_loaded=False,alignment=None,generation=resume.get('generation'),backend='AMCL' if resume_amcl else 'existing',initial_pose=resume.get('initial_pose')))
    parent_occupied=sum(v>=65 for v in parent['data']) if resume else 0
    processes=[];logs=[];origin=None;previous=None;pending=collections.deque(maxlen=25);pose_cache=collections.OrderedDict();maptf=None;maptf_stamp=0.;last_received=None;last_publish=0;started=time.monotonic();events=open(root/'events.jsonl','a');error=None;localizing=bool(resume);last_scan=None;alignment_good_since=None;resume_grace=0.
    map_json=MapJson()
    scorer=AsyncAlignment(alignment) if nav_mode else None;last_fast=0.;last_detail=0.
    display=DisplayPublisher(root,resume['parent_map_id']) if nav_mode else None
    def stamp(m,t):m.sec=int(t);m.nanosec=int((t-int(t))*1e9)
    def scan_cb(m):
        nonlocal last_scan
        key=(m.header.stamp.sec,m.header.stamp.nanosec)
        if key not in pose_cache:return
        p=pose_cache[key];ranges=np.asarray(m.ranges);valid=np.isfinite(ranges)&(ranges>m.range_min)&(ranges<=m.range_max);ang=m.angle_min+np.arange(len(ranges))*m.angle_increment
        xy=np.stack([ranges[valid]*np.cos(ang[valid]),ranges[valid]*np.sin(ang[valid])],axis=1);c,s=math.cos(p[2]),math.sin(p[2]);world=xy@np.array([[c,s],[-s,c]])+p[:2]
        if amcl and valid.any():amcl.observe_scan(m.header.stamp.sec+m.header.stamp.nanosec*1e-9,p)
        m.ranges=np.where(valid,ranges,float('-inf')).tolist();scanpub.publish(m);last_scan=m;state['scans']+=1;state['scan']=dict(stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9,count=int(valid.sum()),xy=xy.round(4).tolist(),world_xy=world.round(4).tolist(),odom_pose=p)
        events.write(json.dumps(dict(kind='scan',**state['scan']))+'\n')
    def map_cb(m):
        state['map_updates']+=1
        if localizing:
            if not (nav_mode and state['resume']['graph_loaded']):state['resume']['graph_loaded']=m.info.width>0 and sum(v>=65 for v in m.data)>=.7*parent_occupied
        else:state['map']=dict(w=m.info.width,h=m.info.height,resolution=m.info.resolution,origin=[m.info.origin.position.x,m.info.origin.position.y],data=list(m.data))
        # Navigation uses an immutable parent grid, already archived in this
        # session. Serializing it on every SLAM update wastes CPU and disk.
        if not nav_mode:events.write(map_json.event(dict(kind='map',source_stamp=state.get('source_stamp')),state['map'])+'\n')
    def tf_cb(m):
        nonlocal maptf,maptf_stamp
        if resume_amcl and localizing and (amcl is None or not amcl.initialized):return
        for tr in m.transforms:
            if tr.header.frame_id=='sec_live_map' and tr.child_frame_id=='sec_live_odom':
                v=tr.transform.translation;q=tr.transform.rotation;maptf=[v.x,v.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))];maptf_stamp=tr.header.stamp.sec+tr.header.stamp.nanosec*1e-9
                if amcl:amcl.observe_tf(maptf_stamp)
    subs=[node.create_subscription(LaserScan,'/sec_live/scan_raw',scan_cb,q),node.create_subscription(OccupancyGrid,'/sec_live/map',map_cb,mq),node.create_subscription(TFMessage,'/tf',tf_cb,q)]
    def launch(name,cmd,env=None):
        log=open(root/(name+'.log'),'wb');logs.append(log);p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,start_new_session=True);processes.append((name,p));return p
    def component(name,binary,remaps):
        cmd=[binary,'--ros-args','--params-file',str(root/(name+'.yaml')),'-r','__node:=sec_live_'+name]
        for src,dst in remaps.items():cmd+=['-r',src+':='+dst]
        env=dict(os.environ,ROS_LOG_DIR=str(root/'ros_logs'));launch(name,cmd,env)
    def navigation_snapshot(detailed=False):
        nonlocal alignment_good_since,last_detail
        state['cloud_age_s']=None if last_received is None else max(0.,time.time()-last_received)
        state['localization']=amcl.status()
        state['resume']['graph_loaded']=bool(amcl.initialized and amcl.pose)
        if maptf is not None and state['pose']:
            state['map_pose']=compose(maptf,state['pose']);state['map_to_odom']=list(maptf);state['map_tf_stamp']=maptf_stamp
        check=scorer.update(state.get('scan'),maptf,maptf_stamp,occlusion_allowed(state['localization']),state.get('source_stamp'))
        scan=state.get('scan')
        fresh=state['cloud_age_s'] is not None and state['cloud_age_s']<1.5 and scan and abs(maptf_stamp-scan['stamp'])<1.5
        check=sensor_evidence(check,fresh,state['resume']['graph_loaded'])
        good=check['scan_ready'] and state['localization']['ready']
        alignment_good_since=(alignment_good_since or time.monotonic()) if good else None
        check['tracking_ready']=bool(good);check['ready']=bool(good and time.monotonic()-alignment_good_since>=3.)
        state['resume']['alignment']=check
        if state['state'] not in ('stopped','resuming'):state['state']='awaiting_confirmation' if check['ready'] else 'localizing'
        from .session_duration import remaining
        state.update(elapsed_s=time.monotonic()-started,remaining_s=remaining(a.duration,time.monotonic()-started),wall_time=time.time(),status_policy='fast_pose_async_score_v1')
        # Pose and odometry are copied together. Scoring retains its own source
        # time; rewriting this file must never refresh old sensor evidence.
        atomic(root/'localization.json',{k:v for k,v in state.items() if k not in ('map','feed','scan')})
        if display:display.offer(state)
        if detailed or time.monotonic()-last_detail>=.5:
            last_detail=time.monotonic();atomic(root/'live.json',{k:v for k,v in state.items() if k not in ('map','feed')});events.flush()
    def snapshot():
        nonlocal alignment_good_since
        if nav_mode:navigation_snapshot(detailed=True);return
        state['cloud_age_s']=None if last_received is None else max(0.,time.time()-last_received)
        if amcl:
            state['localization']=amcl.status()
            state['resume']['graph_loaded']=bool(amcl.initialized and amcl.pose)
        if maptf is not None and state['pose']:
            p=state['pose'];c,s=math.cos(maptf[2]),math.sin(maptf[2]);state['map_pose']=[maptf[0]+c*p[0]-s*p[1],maptf[1]+s*p[0]+c*p[1],wrap(maptf[2]+p[2])]
            state['map_to_odom']=list(maptf);state['map_tf_stamp']=maptf_stamp
        if localizing and state['scan'] and maptf is not None:
            scan=state['scan'];scan_pose=compose(maptf,scan['odom_pose'])
            check=alignment.evaluate(scan['xy'],scan_pose,allow_occlusion=occlusion_allowed(state.get('localization'))) if nav_mode or resume_amcl else alignment.evaluate(scan['xy'],scan_pose)
            fresh=state['cloud_age_s'] is not None and state['cloud_age_s']<1.5 and abs(maptf_stamp-scan['stamp'])<1.5
            check['scan_ready']=bool(check['ready'] and fresh and state['resume']['graph_loaded'])
            good=check['scan_ready'] and (not amcl or state['localization']['ready'])
            alignment_good_since=(alignment_good_since or time.monotonic()) if good else None
            check['tracking_ready']=bool(good)
            check['ready']=bool(good and time.monotonic()-alignment_good_since>=(3. if amcl else 2.))
            state['resume']['alignment']=check
            if state['state'] not in ('stopped','resuming'):state['state']='awaiting_confirmation' if check['ready'] else 'localizing'
        if (root/'feed.json').exists():state['feed']=json.loads((root/'feed.json').read_text())
        from .session_duration import remaining
        state['elapsed_s']=time.monotonic()-started;state['remaining_s']=remaining(a.duration,state['elapsed_s']);state['wall_time']=time.time()
        saved={k:v for k,v in state.items() if k not in ('map','feed')} if nav_mode else state
        atomic(root/'live.json',saved,map_json);events.flush()
        if nav_mode:atomic(root/'localization.json',saved)
    try:
        snapshot();component('converter','/opt/ros/foxy/lib/pointcloud_to_laserscan/pointcloud_to_laserscan_node',{'cloud_in':'/sec_live/cloud','scan':'/sec_live/scan_raw'})
        if amcl:
            component('amcl','/opt/ros/foxy/lib/nav2_amcl/amcl',{'initialpose':'/sec_nav/initialpose','amcl_pose':'/sec_nav/amcl_pose','particlecloud':'/sec_nav/particlecloud','reinitialize_global_localization':'/sec_nav/reinitialize_global_localization','request_nomotion_update':'/sec_nav/request_nomotion_update'})
            amcl.activate()
        else:component('slam','/opt/ros/foxy/lib/slam_toolbox/'+('localization_slam_toolbox_node' if localizing else 'sync_slam_toolbox_node'),{'map':'/sec_live/map','map_metadata':'/sec_live/map_metadata'})
        deadline=time.monotonic()+8
        while (cloud.get_subscription_count()==0 or scanpub.get_subscription_count()==0) and time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.05)
        if cloud.get_subscription_count()==0 or scanpub.get_subscription_count()==0:raise RuntimeError('ROS consumers did not connect')
        dds='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0"/></Interfaces></General></Domain></CycloneDDS>'
        cmd='source /opt/ros/foxy/setup.bash && source /home/unitree/cyclonedds_ws/install/local_setup.bash && export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 CYCLONEDDS_URI='+shlex.quote(dds)+' RMW_IMPLEMENTATION=rmw_cyclonedds_cpp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 && cd /home/unitree/nav_thesis_sec/slam2d_ws && python3 -B -m sec_slam2d.live_feed --session '+shlex.quote(str(root))+' --duration '+str(a.duration)
        if nav_mode:cmd+=' --navigation-only'
        launch('feed',['bash','-c',cmd]);atomic(root/'pids.json',{name:p.pid for name,p in processes})
        state['state']='warming_up'
        from .session_duration import running as within_duration
        while running[0] and within_duration(a.duration,time.monotonic()-started) and not (root/'STOP').exists():
            if localizing and resume_amcl and (root/'RELOCALIZE_RESUME.json').exists():
                request=json.loads((root/'RELOCALIZE_RESUME.json').read_text());(root/'RELOCALIZE_RESUME.json').unlink()
                if not valid_request(request,root.name,state['resume']['generation'],time.time()):
                    state['resume']['relocalization_error']='重定位请求已过期，请重新选择位置'
                else:
                    amcl.reseed(request['initial_pose']);maptf=None;maptf_stamp=0.;alignment_good_since=None
                    state.update(state='localizing',map_pose=None,map_to_odom=None,map_tf_stamp=None)
                    state['resume'].update(generation=request['next_generation'],initial_pose=request['initial_pose'],alignment=None,graph_loaded=False)
                    state['resume'].pop('confirmation_error',None);state['resume'].pop('relocalization_error',None)
                    events.write(json.dumps(dict(kind='resume_relocalize',generation=request['next_generation'],seed=request['initial_pose'],wall_time=time.time()))+'\n')
                    snapshot()
            if localizing and not nav_mode and (root/'CONFIRM_RESUME.json').exists():
                request=json.loads((root/'CONFIRM_RESUME.json').read_text());(root/'CONFIRM_RESUME.json').unlink();snapshot()
                if not valid_request(request,root.name,state['resume'].get('generation'),time.time()) or not (state['resume'].get('alignment') or {}).get('ready'):
                    state['resume']['confirmation_error']='定位数据已变化，请重新检查对齐后确认'
                else:
                    state['state']='resuming';snapshot();seed_pose=compose(maptf,state['scan']['odom_pose']);seed_scan=last_scan
                    for name,proc in list(processes):
                        if name in ('slam','amcl'):
                            os.killpg(proc.pid,signal.SIGINT);proc.wait(timeout=5);processes.remove((name,proc))
                    if amcl:amcl.close();amcl=None
                    if (root/'slam.log').exists():(root/'slam.log').rename(root/'localization.log')
                    drain=time.monotonic()+.5
                    while time.monotonic()<drain:rclpy.spin_once(node,timeout_sec=.02)
                    cfg=graph_config(mapping_cfg,root/'parent_map',seed_pose,False)
                    (root/'slam.yaml').write_text(json.dumps({'/**':{'ros__parameters':cfg}}))
                    localizing=False;maptf=None;maptf_stamp=0.
                    before_maps=state['map_updates'];component('slam','/opt/ros/foxy/lib/slam_toolbox/sync_slam_toolbox_node',{'map':'/sec_live/map','map_metadata':'/sec_live/map_metadata'})
                    deadline=time.monotonic()+8
                    while (scanpub.get_subscription_count()==0 or state['map_updates']==before_maps) and time.monotonic()<deadline:
                        clock.publish(c);rclpy.spin_once(node,timeout_sec=.05)
                    if scanpub.get_subscription_count()==0 or state['map_updates']==before_maps:raise RuntimeError('Resumed mapper did not restore/connect')
                    # Use the same scan and odometry pose that produced seed_pose;
                    # new packets retain the same odometry origin across the handover.
                    if seed_scan is not None:scanpub.publish(seed_scan)
                    state['resume'].update(confirmed=True,confirmed_at=time.time(),handoff_pose=seed_pose);state.pop('localization',None);state['state']='running';resume_grace=time.monotonic()+8
                    atomic(root/'pids.json',{name:p.pid for name,p in processes})
            exited=[name for name,p in processes if p.poll() is not None]
            if exited:raise RuntimeError('Component exited: '+','.join(exited))
            rclpy.spin_once(node,timeout_sec=.002 if nav_mode else .01)
            if nav_mode:
                for _ in range(8):rclpy.spin_once(node,timeout_sec=0.)
            if nav_mode and amcl:
                from .nav_relocalization import consume
                result=consume(root,amcl,state)
                if result:
                    state['relocalization']=result;alignment_good_since=None
                    events.write(json.dumps(dict(kind='navigation_relocalize',**result))+'\n')
            if amcl:amcl.tick(state['scans']>0)
            # Navigation consumes a bounded batch, validates every odometry step,
            # and publishes only its newest view. Re-publishing each old dense
            # cloud can make a healthy sensor queue grow without bound.
            queued_paths=sorted((root/'spool').glob('*.pkl'))
            batch_paths=queued_paths[:32 if nav_mode else 4]
            if nav_mode:
                state['input_queue']=dict(policy='validated_batch_latest_v1',
                    queued=len(queued_paths),batch=len(batch_paths),
                    coalesced_total=state.get('input_queue',{}).get('coalesced_total',0))
            for packet_index,path in enumerate(batch_paths):
                with path.open('rb') as f:packet=pickle.load(f)
                path.unlink();p=packet['pose'];t=packet['stamp'];last_received=packet['received_wall'];state['source_frames']+=1
                newest_in_batch=packet_index==len(batch_paths)-1
                # Older packets still contribute geometry and continuity checks;
                # only the fresh final packet may be published. Do not refresh
                # its received_wall timestamp or relax the existing 2 s guard.
                if (not nav_mode or newest_in_batch) and time.time()-last_received>(8 if time.monotonic()<resume_grace else 2):raise RuntimeError('Input backlog exceeds limit; mapping stopped')
                if previous:
                    if t<=previous[0]:raise RuntimeError('Source clock reversed')
                    if np.linalg.norm(np.array(p[:2])-previous[1][:2])>.5 or abs(wrap(p[3]-previous[1][3]))>.7:raise RuntimeError('Native odometry jumped; mapping stopped without merging incompatible frames')
                previous=(t,p)
                if origin is None:origin=p
                rel=relative_pose(p,origin);state['pose']=rel;state['native_pose']=p;state['source_stamp']=t
                if nav_mode:
                    xyz=packet['xyz'];xyz=xyz[(xyz[:,2]>=.2)&(xyz[:,2]<=.8)];pending.append((t,xyz))
                    while pending and t-pending[0][0]>2.5:pending.popleft()
                    # Preserve all short-window obstacle returns, including a
                    # return visible only in an intermediate packet.
                    obstacles.ingest(t,packet['xyz'])
                    if not newest_in_batch:
                        last_odom=(t,rel)
                        state['input_queue']['coalesced_total']+=1
                        continue
                    ranges,details=obstacles.project(p)
                    state['input_queue'].update(packet_age_s=max(0.,time.time()-last_received),
                        newest_seq=packet.get('seq'),remaining=max(0,len(queued_paths)-len(batch_paths)))
                c=Clock();stamp(c.clock,t);clock.publish(c)
                tr=TransformStamped();stamp(tr.header.stamp,t);tr.header.frame_id='sec_live_odom';tr.child_frame_id='sec_live_base';tr.transform.translation.x=rel[0];tr.transform.translation.y=rel[1];tr.transform.rotation.z=math.sin(rel[2]/2);tr.transform.rotation.w=math.cos(rel[2]/2);tf.sendTransform(tr)
                if odompub is not None:
                    om=Odometry();om.header=tr.header;om.child_frame_id=tr.child_frame_id;om.pose.pose.position.x=rel[0];om.pose.pose.position.y=rel[1];om.pose.pose.orientation=tr.transform.rotation
                    if last_odom:
                        dt=t-last_odom[0];dx=(rel[0]-last_odom[1][0])/dt;dy=(rel[1]-last_odom[1][1])/dt;om.twist.twist.linear.x=math.cos(rel[2])*dx+math.sin(rel[2])*dy;om.twist.twist.linear.y=-math.sin(rel[2])*dx+math.cos(rel[2])*dy;om.twist.twist.angular.z=wrap(rel[2]-last_odom[1][2])/dt
                    odompub.publish(om);last_odom=(t,rel)
                if obstacles:
                    if not nav_mode:ranges,details=obstacles.update(t,packet['xyz'],p)
                    obs=LaserScan();stamp(obs.header.stamp,t);obs.header.frame_id='sec_live_base';obs.angle_min=obstacles.angle_min;obs.angle_increment=obstacles.step;obs.angle_max=obs.angle_min+(len(ranges)-1)*obs.angle_increment
                    obs.range_min=.05;obs.range_max=10.;obs.scan_time=.1;obs.ranges=ranges.tolist();obstacle_pub.publish(obs)
                    state['obstacle_scan']=dict(details,wall_time=time.time())
                if not nav_mode:
                    xyz=packet['xyz'];xyz=xyz[(xyz[:,2]>=.2)&(xyz[:,2]<=.8)];pending.append((t,xyz))
                    while pending and t-pending[0][0]>2.5:pending.popleft()
                if len(pending)<25:continue
                body=world_to_local(np.concatenate([v[1] for v in pending]),p).astype('<f4')
                m=PointCloud2();stamp(m.header.stamp,t);m.header.frame_id='sec_live_base';m.height=1;m.width=len(body);m.fields=[PointField(name=k,offset=i*4,datatype=7,count=1) for i,k in enumerate(('x','y','z'))];m.point_step=12;m.row_step=len(body)*12;m.is_dense=True;m.data=body.tobytes()
                pose_cache[(m.header.stamp.sec,m.header.stamp.nanosec)]=rel
                while len(pose_cache)>300:pose_cache.popitem(last=False)
                cloud.publish(m);state['emitted']+=1;state['state']='localizing' if localizing else 'running';rclpy.spin_once(node,timeout_sec=.001)
            if nav_mode:
                if time.monotonic()-last_fast>=.05:last_fast=time.monotonic();navigation_snapshot()
            elif time.monotonic()-last_publish>=.2:last_publish=time.monotonic();snapshot()
        state['state']='stopped'
    except (Exception,KeyboardInterrupt) as exc:
        error=str(exc) or 'Interrupted';state.update(state='stopped',error=error)
    finally:
        # Stop children together: sequential waits could outlast the parent
        # shutdown budget and leave a converter publishing duplicate scans.
        for sig,grace in ((signal.SIGINT,4.),(signal.SIGTERM,2.),(signal.SIGKILL,1.)):
            for name,p in processes:
                if p.poll() is None:
                    try:os.killpg(p.pid,signal.SIGTERM if name=='feed' and sig==signal.SIGINT else sig)
                    except ProcessLookupError:pass
            deadline=time.monotonic()+grace
            for name,p in processes:
                if p.poll() is None:
                    try:p.wait(timeout=max(0.,deadline-time.monotonic()))
                    except subprocess.TimeoutExpired:pass
        state['exit_codes']={name:p.returncode for name,p in processes};snapshot()
        for log in logs:log.close()
        if scorer:scorer.close()
        if display:display.close()
        events.close();node.destroy_node();rclpy.shutdown();lock.close()
    if error:raise SystemExit(error)

if __name__=='__main__':main()
