"""Separate raw localization evidence from the derived Nav2 planning map."""
from .nav_planning_grid import planning_cells

LOCALIZATION_MAP_TOPIC = '/sec_nav/map'
PLANNING_MAP_TOPIC = '/sec_nav/planning_map'
REVISION = 'separate_localization_planning_maps_20261030'

def publish_navigation_maps(node, grid):
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    publishers = []
    for topic, cells in ((LOCALIZATION_MAP_TOPIC, grid['data']),
                         (PLANNING_MAP_TOPIC, planning_cells(grid['data']))):
        pub = node.create_publisher(OccupancyGrid, topic, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        msg = OccupancyGrid()
        msg.header.frame_id = 'sec_live_map'
        msg.info.resolution = float(grid['resolution'])
        msg.info.width = grid['w']; msg.info.height = grid['h']
        msg.info.origin.position.x = float(grid['origin'][0])
        msg.info.origin.position.y = float(grid['origin'][1])
        msg.info.origin.orientation.w = 1.0
        msg.data = list(cells)
        pub.publish(msg)
        publishers.append(pub)
    return publishers
