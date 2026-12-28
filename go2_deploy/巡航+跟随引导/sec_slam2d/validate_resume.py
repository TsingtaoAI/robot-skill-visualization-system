"""Recorded-scan continuation integration check, private domain 166, no live feed."""
import argparse,collections,hashlib,json,math,os,signal,subprocess,time
from pathlib import Path
import numpy as np
from .resume_support import Alignment,compose,graph_config

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    assert os.environ.get('ROS_DOMAIN_ID')=='166' and os.environ.get('ROS_LOCALHOST_ONLY')=='1'
    source=Path(a.source).resolve();out=Path(a.out).resolve()
    for p in (source,out):p.relative_to(Path('/home/unitree/nav_thesis_sec').resolve())
    out.mkdir(parents=True,exist_ok=True);saved=source/'saved_map'
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in saved.iterdir() if p.is_file()}
    samples=collections.deque(maxlen=160)
    for line in (source/'events.jsonl').open():
        item=json.loads(line)
        if item['kind']=='scan' and len(item['xy'])>=60:samples.append(item)
    samples=list(samples)[::4]
    def pose(scan):
        p=np.asarray(scan['xy']);w=np.asarray(scan['world_xy']);pc=p-p.mean(0);wc=w-w.mean(0)
        yaw=math.atan2(np.sum(pc[:,0]*wc[:,1]-pc[:,1]*wc[:,0]),np.sum(pc*wc));c,s=math.cos(yaw),math.sin(yaw)
        t=w.mean(0)-p.mean(0)@np.array([[c,s],[-s,c]])
        return [float(t[0]),float(t[1]),yaw]
    report=json.loads((saved/'save_report.json').read_text());end=report['final_pose_odom'];mapped=report['final_pose_map'];ang=mapped[2]-end[2]
    transform=[mapped[0]-math.cos(ang)*end[0]+math.sin(ang)*end[1],mapped[1]-math.sin(ang)*end[0]-math.cos(ang)*end[1],ang]
    grid=json.loads((saved/'occupancy_grid.json').read_text());align=Alignment(grid)
    cfg=json.loads((source/'slam.yaml').read_text())['/**']['ros__parameters']
    cfg.update(throttle_scans=1,minimum_time_interval=.05,minimum_travel_distance=0.)
    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import OccupancyGrid
    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage
    from tf2_ros import TransformBroadcaster
    from rosgraph_msgs.msg import Clock
    from slam_toolbox.srv import SerializePoseGraph
    rclpy.init();node=rclpy.create_node('sec_resume_recorded_check');node.set_parameters([Parameter('use_sim_time',value=True)])
    scanpub=node.create_publisher(LaserScan,'/sec_live/scan',10);clockpub=node.create_publisher(Clock,'/clock',10);tf=TransformBroadcaster(node)
    observed={'maps':0,'tf':None,'tf_stamp':0.};processes=[];logs=[];now=10000.
    def tfcb(m):
        for t in m.transforms:
            if t.header.frame_id=='sec_live_map' and t.child_frame_id=='sec_live_odom':
                q=t.transform.rotation;v=t.transform.translation;observed['tf']=[v.x,v.y,math.atan2(2*q.w*q.z,1-2*q.z*q.z)];observed['tf_stamp']=t.header.stamp.sec+t.header.stamp.nanosec*1e-9
    def mapcb(m):observed.update(maps=observed['maps']+1,occupied=sum(v>=65 for v in m.data),width=m.info.width,height=m.info.height)
    subs=[node.create_subscription(TFMessage,'/tf',tfcb,QoSProfile(depth=50,reliability=ReliabilityPolicy.BEST_EFFORT)),node.create_subscription(OccupancyGrid,'/sec_live/map',mapcb,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))]
    def stamp(t,value):t.sec=int(value);t.nanosec=int((value-int(value))*1e9)
    def spin(seconds):
        endtime=time.monotonic()+seconds
        while time.monotonic()<endtime:
            m=Clock();stamp(m.clock,now);clockpub.publish(m);rclpy.spin_once(node,timeout_sec=.02)
    def start(localize,seed):
        params=graph_config(cfg,saved,seed,localize);p=out/('localize.yaml' if localize else 'mapping.yaml');p.write_text(json.dumps({'/**':{'ros__parameters':params}}))
        log=(out/('localize.log' if localize else 'mapping.log')).open('wb');logs.append(log)
        proc=subprocess.Popen(['/opt/ros/foxy/lib/slam_toolbox/'+('localization_slam_toolbox_node' if localize else 'sync_slam_toolbox_node'),'--ros-args','--params-file',str(p),'-r','map:=/sec_live/map'],stdout=log,stderr=log,start_new_session=True,env=dict(os.environ,ROS_LOG_DIR=str(out/'ros_logs')));processes.append(proc)
        baseline=observed['maps'];deadline=time.monotonic()+12
        while (observed['maps']==baseline or scanpub.get_subscription_count()==0) and time.monotonic()<deadline:
            assert proc.poll() is None,'SLAM exited';spin(.1)
        assert observed['maps']>baseline,'Restored graph produced no map'
        assert observed['occupied']>=.85*sum(v>=65 for v in grid['data']),'Restored map lost substantial geometry'
        return proc
    def publish(sample):
        nonlocal now
        now+=.2;p=pose(sample);m=TransformStamped();stamp(m.header.stamp,now);m.header.frame_id='sec_live_odom';m.child_frame_id='sec_live_base';m.transform.translation.x=p[0];m.transform.translation.y=p[1];m.transform.rotation.z=math.sin(p[2]/2);m.transform.rotation.w=math.cos(p[2]/2);tf.sendTransform(m);spin(.05)
        scan=LaserScan();stamp(scan.header.stamp,now);scan.header.frame_id='sec_live_base';scan.angle_min=-3.14;scan.angle_max=3.14;scan.angle_increment=.0087;scan.range_min=0.;scan.range_max=10.;scan.scan_time=.1
        xy=np.asarray(sample['xy']);angles=np.arctan2(xy[:,1],xy[:,0]);ranges=np.full(int(math.ceil(6.28/.0087))+1,float('-inf'));bins=np.rint((angles+3.14)/.0087).astype(int);valid=(bins>=0)&(bins<len(ranges));ranges[bins[valid]]=np.linalg.norm(xy[valid],axis=1);scan.ranges=ranges.tolist();scanpub.publish(scan);spin(.15)
        return p
    result={'source':str(source),'domain':166,'uses_recordings_only':True}
    try:
        first=compose(transform,pose(samples[0]));proc=start(True,first)
        for sample in samples:p=publish(sample)
        assert observed['tf'] is not None and abs(observed['tf_stamp']-now)<1.,'No fresh localization transform'
        loc=compose(observed['tf'],p);score=align.evaluate(samples[-1]['xy'],loc);score.pop('xy');result['localization']=dict(pose=loc,**score);assert score['ready'],'Recorded localization did not align'
        os.killpg(proc.pid,signal.SIGINT);proc.wait(timeout=5);spin(.5)
        observed['tf']=None;proc=start(False,loc)
        # Repeat the final scan at a new source stamp, then append recorded tail.
        p=publish(samples[-1]);spin(.5)
        for sample in samples[-8:]:p=publish(sample)
        c=node.create_client(SerializePoseGraph,'/slam_toolbox/serialize_map');assert c.wait_for_service(timeout_sec=3)
        req=SerializePoseGraph.Request();req.filename=str(out/'child_graph');f=c.call_async(req);rclpy.spin_until_future_complete(node,f,timeout_sec=8);assert f.done() and f.result() is not None
        assert all((out/('child_graph'+suffix)).stat().st_size>0 for suffix in ('.data','.posegraph'))
        result.update(passed=True,map_updates=observed['maps'],restored_occupied=observed['occupied'],child_graph_saved=True)
    except Exception as e:result.update(passed=False,error=str(e))
    finally:
        for proc in processes:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGINT)
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
        result['parent_unchanged']=hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in saved.iterdir() if p.is_file()}
        result['passed']=result.get('passed',False) and result['parent_unchanged']
        (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));node.destroy_node();rclpy.shutdown()
        for log in logs:log.close()
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
