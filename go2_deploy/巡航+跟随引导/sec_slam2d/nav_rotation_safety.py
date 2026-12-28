"""Shared live-lidar footprint guard for in-place turns; no motion or ROS I/O."""
import math
import time

def rotation_clear(grid, local, rate, length=.70, width=.31, padding=.05):
    """Swept physical rectangle against lethal and unknown cells, no double inflation."""
    if not grid or time.time() - grid.get('wall_time', 0) > 1:
        return False, '实时障碍图不新鲜'
    pose = local.get('pose') if grid.get('frame') == 'sec_live_odom' else local.get('map_pose')
    if not pose or grid.get('frame') not in ('sec_live_odom', 'sec_live_map'):
        return False, '缺少有效的转向坐标'
    resolution = grid['resolution']; origin = grid['origin']; values = grid['values']
    co, si = math.cos(grid['origin_yaw']), math.sin(grid['origin_yaw'])
    radius = math.hypot(length / 2 + padding, width / 2 + padding)
    dx, dy = pose[0] - origin[0], pose[1] - origin[1]
    cx, cy = co * dx + si * dy, -si * dx + co * dy
    halfcell = resolution * math.sqrt(2) / 2
    for step in range(7):
        yaw = pose[2] + rate * .8 * step / 6 - grid['origin_yaw']
        c, s = math.cos(yaw), math.sin(yaw)
        for row in range(math.floor((cy-radius)/resolution), math.ceil((cy+radius)/resolution)+1):
            for col in range(math.floor((cx-radius)/resolution), math.ceil((cx+radius)/resolution)+1):
                x, y = (col+.5)*resolution-cx, (row+.5)*resolution-cy
                bx, by = c*x+s*y, -s*x+c*y
                if abs(bx) > length/2+padding+halfcell or abs(by) > width/2+padding+halfcell: continue
                if not 0 <= row < grid['h'] or not 0 <= col < grid['w']:
                    return False, '原地转向超出实时障碍图'
                value = int(values[row, col])
                if value < 0 or value >= 100:
                    return False, '原地转向范围内有实时障碍或未知区域'
    return True, None
