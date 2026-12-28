"""AMCL-only preflight for graph continuation. Never commands movement."""
import time
from .amcl_support import AmclSession
from .amcl_support import new_update_policy

class ResumeAmcl(AmclSession):
    def __init__(self,node,seed):
        super().__init__(node,'manual',seed)
        self.minimum_stamp=0.
    def reseed(self,seed):
        super().reseed(seed)
    def accepts(self,msg):
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        return self.seed_time>0 and stamp>self.minimum_stamp
    def pose_cb(self,msg):
        if self.accepts(msg):super().pose_cb(msg)
    def cloud_cb(self,msg):
        if self.accepts(msg):super().cloud_cb(msg)
    def close(self):
        if self.pending:self.pending.cancel()
        for sub in self.subs:self.node.destroy_subscription(sub)
        self.node.destroy_publisher(self.publisher)
        self.node.destroy_client(self.global_client);self.node.destroy_client(self.update_client)

def publish_parent_map(node,grid):
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    pub=node.create_publisher(OccupancyGrid,'/sec_nav/map',QoSProfile(depth=1,
        reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    m=OccupancyGrid();m.header.frame_id='sec_live_map'
    m.info.resolution=float(grid['resolution']);m.info.width=grid['w'];m.info.height=grid['h']
    m.info.origin.position.x=float(grid['origin'][0]);m.info.origin.position.y=float(grid['origin'][1])
    m.info.origin.orientation.w=1.;m.data=grid['data'];pub.publish(m)
    return pub

def valid_request(request,session,generation,now):
    return (request.get('session_id')==session and request.get('generation')==generation
            and 0<=now-request.get('created_at',0)<=5)
