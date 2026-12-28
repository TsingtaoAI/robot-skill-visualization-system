"""Bounded, passive input inventory. No ROS publishers or service calls."""
import argparse, gzip, json, pickle, time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.serialization import serialize_message
from sensor_msgs.msg import PointCloud2, Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from tf2_msgs.msg import TFMessage

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--seconds',type=float,default=8.);a=ap.parse_args()
    out=Path(a.output).resolve();out.relative_to(Path('/home/unitree/nav_thesis_sec').resolve());out.mkdir(parents=True,exist_ok=False)
    rclpy.init();n=rclpy.create_node('sec_reproduction_input_probe')
    q=QoSProfile(depth=200,reliability=ReliabilityPolicy.BEST_EFFORT)
    tq=QoSProfile(depth=100,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    topics={'/utlidar/cloud':PointCloud2,'/utlidar/cloud_deskewed':PointCloud2,'/utlidar/robot_pose':PoseStamped,'/utlidar/robot_odom':Odometry,'/utlidar/imu':Imu,'/tf':TFMessage,'/tf_static':TFMessage}
    records=[];stats={};edges={};began=time.monotonic()
    def cb(m,topic):
        receipt=time.monotonic();records.append((topic,receipt,serialize_message(m)))
        s=stats.setdefault(topic,dict(count=0,frames=[],stamps=[],samples=[]));s['count']+=1
        if hasattr(m,'header'):
            h=m.header;t=h.stamp.sec+h.stamp.nanosec*1e-9;s['stamps'].append(t)
            if h.frame_id not in s['frames']:s['frames'].append(h.frame_id)
            if len(s['samples'])<3:
                x=dict(stamp=t,receipt_wall=time.time())
                if isinstance(m,PointCloud2):x.update(points=m.width*m.height,fields=[v.name for v in m.fields])
                elif isinstance(m,(PoseStamped,Odometry)):
                    p=m.pose if isinstance(m,PoseStamped) else m.pose.pose
                    x.update(position=[p.position.x,p.position.y,p.position.z],orientation=[p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w])
                    if isinstance(m,Odometry):x['child_frame_id']=m.child_frame_id
                s['samples'].append(x)
        if isinstance(m,TFMessage):
            for t in m.transforms:
                v=t.transform.translation;q=t.transform.rotation
                edges[t.header.frame_id+' -> '+t.child_frame_id]=dict(topic=topic,stamp=t.header.stamp.sec+t.header.stamp.nanosec*1e-9,xyz=[v.x,v.y,v.z],quaternion=[q.x,q.y,q.z,q.w])
    subs=[n.create_subscription(typ,t,lambda m,t=t:cb(m,t),tq if t=='/tf_static' else q) for t,typ in topics.items()]
    try:
        while time.monotonic()-began<a.seconds:rclpy.spin_once(n,timeout_sec=.01)
        graph=dict(n.get_topic_names_and_types())
        for t in topics:
            s=stats.setdefault(t,dict(count=0,frames=[],stamps=[],samples=[]));ts=np.asarray(s.pop('stamps'));dt=np.diff(ts)
            s['source_hz']=float(1/np.median(dt[dt>0])) if np.any(dt>0) else None
            s['source_range']=ts[[0,-1]].tolist() if len(ts) else []
            s['nonincreasing_stamps']=int(np.sum(dt<=0))
            s['publishers']=[dict(node=x.node_name,namespace=x.node_namespace,type=x.topic_type,gid=list(x.endpoint_gid)) for x in n.get_publishers_info_by_topic(t)]
        with gzip.open(str(out/'sensors.cdr.pkl.gz'),'wb') as f:pickle.dump(records,f,protocol=4)
        report=dict(duration_s=time.monotonic()-began,topics=stats,tf_edges=edges,graph=graph,passive_only=True,note='No operator stationarity assumption. Presence/header names do not prove coordinate semantics.')
        (out/'probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
    finally:n.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
