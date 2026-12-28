"""Nav2 message/service adapter with injected ROS clients and message types.

This adapter adds no retries, executor, cancellation or velocity publisher.
The coordinator retains ownership of futures, cancellation and task budgets.
"""

import math


class Nav2Actions:
    def __init__(self, node, pose_type, spinner, spin_type, change_state_type, wait):
        self.node = node
        self.pose_type = pose_type
        self.spinner = spinner
        self.spin_type = spin_type
        self.change_state_type = change_state_type
        self.wait = wait

    def send_spin(self, target):
        goal = self.spin_type.Goal()
        goal.target_yaw = float(target)
        return self.spinner.send_goal_async(goal)

    def transition(self, name, number):
        c = self.node.create_client(
            self.change_state_type, "/" + name + "/change_state"
        )
        if not c.wait_for_service(timeout_sec=10):
            raise RuntimeError(name + " lifecycle unavailable")
        req = self.change_state_type.Request()
        req.transition.id = number
        if not self.wait(c.call_async(req), 15).success:
            raise RuntimeError(
                name + " lifecycle transition " + str(number) + " failed"
            )
        self.node.destroy_client(c)

    def pose_msg(self, goal):
        p = self.pose_type()
        p.header.frame_id = "sec_live_map"
        p.header.stamp = self.node.get_clock().now().to_msg()
        p.pose.position.x = float(goal["x"])
        p.pose.position.y = float(goal["y"])
        p.pose.orientation.z = math.sin(goal["yaw"] / 2)
        p.pose.orientation.w = math.cos(goal["yaw"] / 2)
        return p
