#!/usr/bin/env python3
"""Command the UR5 end effector to a Cartesian pose and the Robotiq gripper to an angle.

Coordinates are in the MoveIt frame "world" = robot base, x/y/z in metres, z = 0 is the
table surface (the robot stands on it), z up.  Example: the red cube is at (0.45, 0.20, 0.025).

Orientation: by default the gripper points straight DOWN (top-down grasp).
`--yaw` rotates the gripper around the vertical axis (use it to line the fingers up with a cube).

CLI (after build + source):
  ros2 run ur5_gazebo_moveit arm_commander.py pose 0.45 0.20 0.20            # go above the cube
  ros2 run ur5_gazebo_moveit arm_commander.py pose 0.45 0.20 0.03 --linear   # straight down
  ros2 run ur5_gazebo_moveit arm_commander.py gripper 0.5                    # knuckle angle in rad
  ros2 run ur5_gazebo_moveit arm_commander.py open
  ros2 run ur5_gazebo_moveit arm_commander.py close
  ros2 run ur5_gazebo_moveit arm_commander.py home

Gripper angle: 0.0 = fully open, 0.804 = fully closed (limits of robotiq_85_left_knuckle_joint).
From Python:  from arm_commander import ArmCommander
"""
import argparse
import math
import sys

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter

from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (BoundingVolume, Constraints, JointConstraint, MoveItErrorCodes,
                             OrientationConstraint, PositionConstraint, RobotState)
from moveit_msgs.srv import GetCartesianPath
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectoryPoint

ARM_GROUP = "arm_planning_group"
BASE_FRAME = "world"
TIP_LINK = "robotiq_85_tcp"          # point between the fingertips, x axis = approach direction
GRIPPER_JOINT = "robotiq_85_left_knuckle_joint"
GRIPPER_ACTION = "/robotiq_85_gripper_planning_group_controller/follow_joint_trajectory"
GRIPPER_MIN, GRIPPER_MAX = 0.0, 0.804
ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
ARM_ACTION = "/arm_planning_group_controller/follow_joint_trajectory"
HOME = [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]


def quat_from_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)  # x, y, z, w


def make_pose(x, y, z, roll=0.0, pitch=math.pi / 2, yaw=0.0):
    """Default rpy = (0, 90 deg, 0): the TCP x axis (approach) points down (-z)."""
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = quat_from_rpy(roll, pitch, yaw)
    return p


class ArmCommander(Node):
    def __init__(self, speed=0.8):
        super().__init__("arm_commander",
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.speed = speed
        self._move = ActionClient(self, MoveGroup, "/move_action")
        self._exec = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")
        self._grip = ActionClient(self, FollowJointTrajectory, GRIPPER_ACTION)
        self._arm = ActionClient(self, FollowJointTrajectory, ARM_ACTION)
        self._cart = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self._active = None          # goal handle currently executing (see cancel())

    # ------------------------------------------------------------------ helpers
    def _wait(self, fut, timeout=60.0):
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        return fut.result()

    def _send(self, client, goal, name):
        if not client.wait_for_server(timeout_sec=15.0):
            self.get_logger().error(f"{name} action server not available")
            return None
        handle = self._wait(client.send_goal_async(goal), 15.0)
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{name}: goal rejected")
            return None
        self._active = handle
        try:
            return self._wait(handle.get_result_async(), 120.0)
        finally:
            self._active = None

    def cancel(self):
        """Cancel the motion that is currently executing (safe to call from another thread)."""
        h = self._active
        if h is not None:
            h.cancel_goal_async()

    # ------------------------------------------------------------------ arm
    def move_to_pose(self, x, y, z, roll=0.0, pitch=math.pi / 2, yaw=0.0, linear=False):
        """Move the TCP to (x, y, z) with the given orientation. linear=True: straight line."""
        pose = make_pose(x, y, z, roll, pitch, yaw)
        return self._linear(pose) if linear else self._plan_and_go(pose)

    def _plan_and_go(self, pose):
        goal = MoveGroup.Goal()
        r = goal.request
        r.group_name = ARM_GROUP
        r.num_planning_attempts = 10
        r.allowed_planning_time = 5.0
        r.max_velocity_scaling_factor = self.speed
        r.max_acceleration_scaling_factor = self.speed

        pc = PositionConstraint()
        pc.header.frame_id = BASE_FRAME
        pc.link_name = TIP_LINK
        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.002])
        pc.constraint_region = BoundingVolume(primitives=[sphere], primitive_poses=[pose])
        pc.weight = 1.0

        oc = OrientationConstraint()
        oc.header.frame_id = BASE_FRAME
        oc.link_name = TIP_LINK
        oc.orientation = pose.orientation
        oc.absolute_x_axis_tolerance = 0.02
        oc.absolute_y_axis_tolerance = 0.02
        oc.absolute_z_axis_tolerance = 0.02
        oc.weight = 1.0

        r.goal_constraints = [Constraints(position_constraints=[pc], orientation_constraints=[oc])]
        goal.planning_options.plan_only = False
        res = self._send(self._move, goal, "move_group")
        if res is None:
            return False
        ok = res.result.error_code.val == MoveItErrorCodes.SUCCESS
        if not ok:
            self.get_logger().error(f"planning/execution failed (MoveIt error {res.result.error_code.val})")
        return ok

    def move_to_joints(self, q):
        """Plan + execute to a joint configuration {joint_name: rad} (all 6 arm joints)."""
        goal = MoveGroup.Goal()
        r = goal.request
        r.group_name = ARM_GROUP
        r.num_planning_attempts = 10
        r.allowed_planning_time = 5.0
        r.max_velocity_scaling_factor = self.speed
        r.max_acceleration_scaling_factor = self.speed
        c = Constraints()
        for n in ARM_JOINTS:
            c.joint_constraints.append(JointConstraint(joint_name=n, position=float(q[n]),
                                                       tolerance_above=0.001, tolerance_below=0.001, weight=1.0))
        r.goal_constraints = [c]
        goal.planning_options.plan_only = False
        res = self._send(self._move, goal, "move_group")
        if res is None:
            return False
        ok = res.result.error_code.val == MoveItErrorCodes.SUCCESS
        if not ok:
            self.get_logger().error(f"joint-space planning/execution failed (MoveIt error {res.result.error_code.val})")
        return ok

    def _linear(self, pose):
        if not self._cart.wait_for_service(timeout_sec=15.0):
            self.get_logger().error("/compute_cartesian_path not available")
            return False
        req = GetCartesianPath.Request()
        req.header.frame_id = BASE_FRAME
        req.start_state = RobotState()
        req.start_state.is_diff = True          # start from the current state
        req.group_name = ARM_GROUP
        req.link_name = TIP_LINK
        req.waypoints = [pose]
        req.max_step = 0.005
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = min(self.speed, 0.2)
        req.max_acceleration_scaling_factor = min(self.speed, 0.2)
        res = self._wait(self._cart.call_async(req))
        if res is None or res.fraction < 0.99:
            frac = 0.0 if res is None else res.fraction
            self.get_logger().error(f"straight-line path only {frac * 100:.0f}% feasible (collision / out of reach?)")
            return False
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = res.solution
        out = self._send(self._exec, goal, "execute_trajectory")
        return out is not None and out.result.error_code.val == MoveItErrorCodes.SUCCESS

    def go_home(self):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        goal.trajectory.points = [JointTrajectoryPoint(positions=HOME, time_from_start=Duration(sec=6))]
        return self._send(self._arm, goal, "arm controller") is not None

    # ------------------------------------------------------------------ gripper
    def set_gripper(self, angle, seconds=1.5):
        """angle in rad: 0.0 open ... 0.804 closed (clamped)."""
        angle = max(GRIPPER_MIN, min(GRIPPER_MAX, float(angle)))
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [GRIPPER_JOINT]
        goal.trajectory.points = [JointTrajectoryPoint(
            positions=[angle], time_from_start=Duration(sec=int(seconds), nanosec=int((seconds % 1) * 1e9)))]
        res = self._send(self._grip, goal, "gripper")
        self.get_logger().info(f"gripper -> {angle:.3f} rad")
        return res is not None

    def open_gripper(self, angle=0.0):
        return self.set_gripper(angle)

    def close_gripper(self, angle=GRIPPER_MAX):
        return self.set_gripper(angle)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", type=float, default=0.3, help="velocity/accel scaling 0..1 (default 0.3)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pose", help="move the end effector (TCP) to x y z")
    p.add_argument("x", type=float); p.add_argument("y", type=float); p.add_argument("z", type=float)
    p.add_argument("--yaw", type=float, default=0.0, help="rotation around vertical axis, rad")
    p.add_argument("--rpy", type=float, nargs=3, metavar=("R", "P", "Y"),
                   help="full orientation in rad (default: pointing down = 0 1.5708 0)")
    p.add_argument("--linear", action="store_true", help="straight-line (Cartesian) motion")
    g = sub.add_parser("gripper", help="set the gripper knuckle angle (0 open ... 0.804 closed)")
    g.add_argument("angle", type=float)
    sub.add_parser("open"); sub.add_parser("close"); sub.add_parser("home")
    a = ap.parse_args(sys.argv[1:] if not sys.argv[1:2] == ["--ros-args"] else [])

    rclpy.init()
    node = ArmCommander(speed=a.speed)
    ok = True
    if a.cmd == "pose":
        r, pt, y = a.rpy if a.rpy else (0.0, math.pi / 2, a.yaw)
        ok = node.move_to_pose(a.x, a.y, a.z, r, pt, y, linear=a.linear)
    elif a.cmd == "gripper":
        ok = node.set_gripper(a.angle)
    elif a.cmd == "open":
        ok = node.open_gripper()
    elif a.cmd == "close":
        ok = node.close_gripper()
    elif a.cmd == "home":
        ok = node.go_home()
    node.get_logger().info("done" if ok else "FAILED")
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()