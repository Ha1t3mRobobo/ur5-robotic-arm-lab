#!/usr/bin/env python3
"""Add the table and the place tray of pick_place_world.sdf to the MoveIt planning scene.

MoveIt's frame "world" == robot base, which sits on the table top.
So Gazebo z  ->  MoveIt z - TABLE_H.  Keep these numbers in sync with the SDF.
(The graspable objects are intentionally NOT added: you attach/remove them yourself
 while picking.)
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive

TABLE_H = 0.75
EPS = 0.002  # keep table 2 mm below base_link so the robot base is not "in collision"


def box(frame, name, size, xyz):
    p = SolidPrimitive()
    p.type = SolidPrimitive.BOX
    p.dimensions = [float(s) for s in size]
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in xyz)
    pose.orientation.w = 1.0
    co = CollisionObject()
    co.header.frame_id = frame
    co.id = name
    co.primitives.append(p)
    co.primitive_poses.append(pose)
    co.operation = CollisionObject.ADD
    return co


def main():
    rclpy.init()
    node = Node("add_scene_objects", parameter_overrides=[
        rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
    cli = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    if not cli.wait_for_service(timeout_sec=60.0):
        node.get_logger().error("/apply_planning_scene not available (is move_group running?)")
        return

    frame = "world"
    objs = [
        # table top: 1.2 x 0.9 x 0.04, centre x=0.35, top face just under the robot base
        box(frame, "work_table", (1.2, 0.9, 0.04), (0.35, 0.0, -0.02 - EPS)),
    ]
    # place tray (floor + 4 walls), centre (0.45, -0.30), 0.22 x 0.22, wall 0.015, height 0.05
    cx, cy, w, d, t, h = 0.45, -0.30, 0.22, 0.22, 0.015, 0.05
    objs += [
        box(frame, "tray_floor", (w, d, 0.01), (cx, cy, 0.005)),
        box(frame, "tray_wall_n", (w, t, h), (cx, cy + d / 2 - t / 2, h / 2)),
        box(frame, "tray_wall_s", (w, t, h), (cx, cy - d / 2 + t / 2, h / 2)),
        box(frame, "tray_wall_e", (t, d, h), (cx + w / 2 - t / 2, cy, h / 2)),
        box(frame, "tray_wall_w", (t, d, h), (cx - w / 2 + t / 2, cy, h / 2)),
    ]

    # camera stand (post at the far table edge + arm + camera housing), see model camera_stand in the SDF
    objs += [
        box(frame, "camera_post", (0.04, 0.04, 0.75), (0.86, 0.0, 0.385)),
        box(frame, "camera_arm", (0.45, 0.04, 0.03), (0.655, 0.0, 0.745)),
        box(frame, "camera_housing", (0.05, 0.09, 0.03), (0.45, 0.0, 0.715)),
    ]

    scene = PlanningScene()
    scene.is_diff = True
    scene.world.collision_objects = objs
    req = ApplyPlanningScene.Request()
    req.scene = scene
    fut = cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=20.0)
    ok = fut.result() is not None and fut.result().success
    node.get_logger().info("table + tray + camera stand added to planning scene" if ok else "FAILED to add objects")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
