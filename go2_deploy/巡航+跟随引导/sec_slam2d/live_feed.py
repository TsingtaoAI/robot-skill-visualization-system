"""Passive native-domain recorder. Publishes no ROS topics or commands."""
import argparse,collections,gzip,json,os,pickle,signal,time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.qos import QoSProfile,ReliabilityPolicy
from rclpy.serialization import serialize_message
from sensor_msgs.msg import PointCloud2,Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from .geometry import xyz
from .live_math import interpolate_pose

def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value));os.replace(tmp,path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--session',required=True);ap.add_argument('--duration',type=float,default=1200);ap.add_argument('--navigation-only',action='store_true');a=ap.parse_args()
    root=Path(a.session).resolve();root.relative_to(Path('/home/unitree/nav_thesis_sec/slam2d_ws/live_sessions').resolve());spool=root/'spool';spool.mkdir(exist_ok=True)
    running=[True];signal.signal(signal.SIGTERM,lambda *_:running.__setitem__(0,False))
    rclpy.init();signal.signal(signal.SIGTERM,lambda *_:running.__setitem__(0,False));n=rclpy.create_node('sec_native_passive_feed');q=QoSProfile(depth=300,reliability=ReliabilityPolicy.BEST_EFFORT)
    odom=collections.deque(maxlen=1000);pending=collections.deque(maxlen=100);counts={};drops=collections.Counter();seq=0;last_cloud=None;last_receipt=None;started=time.monotonic();last_health=0
    topics={'/utlidar/cloud_deskewed':PointCloud2,'/utlidar/robot_odom':Odometry,'/utlidar/robot_pose':PoseStamped,'/utlidar/cloud':PointCloud2,'/utlidar/imu':Imu}
    if a.navigation_only:topics={k:v for k,v in topics.items() if k in ('/utlidar/cloud_deskewed','/utlidar/robot_odom')}
    record=None if a.navigation_only else gzip.open(str(root/'recorded_cdr_stream.pkl.gz'),'wb',compresslevel=1)
    def cb(m,topic):
        nonlocal last_cloud,last_receipt
        received=time.monotonic();counts[topic]=counts.get(topic,0)+1
        if record is not None:pickle.dump((topic,received,serialize_message(m)),record,protocol=4)
        if topic not in ('/utlidar/cloud_deskewed','/utlidar/robot_odom'):return
        t=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
        if m.header.frame_id!='odom':drops['unexpected_frame']+=1;return
        if isinstance(m,Odometry):
            if m.child_frame_id!='base_link':drops['unexpected_odom_child']+=1;return
            p=m.pose.pose.position;v=m.pose.pose.orientation
            if odom and t<=odom[-1][0]:drops['nonmonotonic_odom']+=1;return
            odom.append([t,p.x,p.y,p.z,v.x,v.y,v.z,v.w])
        else:
            if last_cloud is not None and t<=last_cloud:drops['nonmonotonic_cloud']+=1;return
            last_cloud=t;last_receipt=received;pending.append((t,received,m))
    subs=[n.create_subscription(typ,topic,lambda m,t=topic:cb(m,t),q) for topic,typ in topics.items()]
    try:
        from .session_duration import running as within_duration
        while running[0] and within_duration(a.duration,time.monotonic()-started) and not (root/'STOP').exists():
            rclpy.spin_once(n,timeout_sec=.005)
            while pending and len(odom)>1:
                t,received,m=pending[0]
                if t>odom[-1][0]:
                    if time.monotonic()-received>.5:pending.popleft();drops['no_future_odom']+=1;continue
                    break
                pending.popleft()
                if t<odom[0][0]:drops['no_earlier_odom']+=1;continue
                try:pose=interpolate_pose(np.asarray(odom),t)
                except ValueError:drops['odom_gap']+=1;continue
                if len(list(spool.glob('*.pkl')))>=200:raise RuntimeError('Mapper backlog exceeded 200 frames')
                seq+=1;packet=dict(seq=seq,stamp=t,received_wall=time.time()-(time.monotonic()-received),pose=pose,xyz=xyz(m))
                dest=spool/('%09d.pkl'%seq);tmp=dest.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(packet,protocol=4));os.replace(tmp,dest)
            if time.monotonic()-last_health>=1:
                last_health=time.monotonic()
                if record is not None:record.flush()
                atomic(root/'feed.json',dict(state='streaming' if a.navigation_only else 'recording',counts=counts,dropped=dict(drops),packets=seq,cloud_age_s=None if last_receipt is None else time.monotonic()-last_receipt,elapsed_s=time.monotonic()-started,source_stamp=last_cloud))
    finally:
        if record is not None:record.close()
        atomic(root/'feed.json',dict(state='stopped',counts=counts,dropped=dict(drops),packets=seq,elapsed_s=time.monotonic()-started));n.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
