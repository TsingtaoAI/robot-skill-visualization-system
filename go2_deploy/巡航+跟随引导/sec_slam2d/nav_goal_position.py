"""Stateful XY acceptance for the terminal heading/arrival stages.

Reference: Nav2 Foxy SimpleGoalChecker::isGoalReached / reset:
https://github.com/ros-navigation/navigation2/blob/foxy-devel/nav2_controller/plugins/simple_goal_checker.cpp
Once XY is accepted, minor map corrections do not reopen the XY goal check.
This adapter retains SEC's existing odometry-displacement and hard-correction
guards; those guards are SEC policy, not upstream SimpleGoalChecker behavior.
The object belongs to one goal and is discarded on new goals/cancellation.
"""
import math
from .nav_config import ARRIVAL_SETTLED_XY_TOLERANCE
from .nav_correction import localization_correction, correction_level

POLICY = 'nav2_stateful_xy_20261016'


class GoalPositionLatch:
    def __init__(self, goal, local):
        self.goal = tuple(goal.get(k) for k in ('id', 'x', 'y', 'yaw'))
        self.origin = {k: list(local[k]) for k in ('map_pose', 'pose')}
        self.origin['source_stamp'] = local.get('source_stamp')
        pose = self.origin['map_pose']
        self.entry_distance = math.hypot(pose[0]-goal['x'], pose[1]-goal['y'])
        self.accepted = (all(math.isfinite(v) for p in (pose, self.origin['pose']) for v in p)
                         and self.entry_distance <= ARRIVAL_SETTLED_XY_TOLERANCE)

    def error(self, goal, local, allow_correction_review=False):
        if tuple(goal.get(k) for k in ('id', 'x', 'y', 'yaw')) != self.goal:
            return '目标已改变，不能沿用上一个航点的位置确认'
        if not self.accepted:
            return '尚未进入到点范围，不能开始最终朝向确认'
        poses = [local.get('map_pose'), local.get('pose')]
        if any(not p or len(p) != 3 or not all(math.isfinite(v) for v in p) for p in poses):
            return '末端确认缺少有效定位'
        odom = poses[1]
        if math.hypot(odom[0]-self.origin['pose'][0], odom[1]-self.origin['pose'][1]) > .25:
            return '原地转向期间机身平移超过25厘米，已停车'
        delta = localization_correction(self.origin, local)
        if delta['translation_m'] > 2. or delta['rotation_rad'] > .7:
            return '末端转向定位累计修正过大（%.2f 米 / %.1f°），已停车；请重新定位' % (
                delta['translation_m'], math.degrees(delta['rotation_rad']))
        return None

    def status(self, local):
        pose = local.get('map_pose')
        return dict(policy=POLICY, accepted=self.accepted,
                    entry_distance_m=self.entry_distance,
                    current_map_distance_m=(math.hypot(pose[0]-self.goal[1], pose[1]-self.goal[2]) if pose else None))
