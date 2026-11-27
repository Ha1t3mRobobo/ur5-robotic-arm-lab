#!/usr/bin/env python3
"""Pick the red cube, drop it into the tray, and save plots of the run.

  ros2 run ur5_gazebo_moveit pick_place_demo.py
  ros2 run ur5_gazebo_moveit pick_place_demo.py --out ~/somewhere/else

Results go to  ~/robotic_arm/experiments/pickandplace_demo/run_<date>_<time>/
(plots of positions, velocities, accelerations, torques, TCP trajectory, gripper + CSV + summary).
Coordinates: MoveIt frame "world" = robot base, z = 0 is the table surface.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import rclpy
from arm_commander import ArmCommander
from experiment_logger import ExperimentRecorder

PICK = (0.45, 0.20)      # red cube x, y
CUBE_Z = 0.025           # cube centre height (5 cm cube) -> grasp here
PLACE = (0.45, -0.30)    # tray x, y
HOVER = 0.20             # safe height above objects
GRIP_CLOSED = 0.45       # rad, closes on a 5 cm cube (tune: bigger = tighter)
DEFAULT_OUT = "~/robotic_arm/experiments/pickandplace_demo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT, help="base folder for the run folders")
    ap.add_argument("--speed", type=float, default=0.3)
    args = ap.parse_args(sys.argv[1:] if sys.argv[1:2] != ["--ros-args"] else [])

    rclpy.init()
    rec = ExperimentRecorder()
    c = ArmCommander(speed=args.speed)
    steps = [
        ("open gripper",    lambda: c.set_gripper(0.0)),
        ("above cube",      lambda: c.move_to_pose(*PICK, HOVER)),
        ("down to cube",    lambda: c.move_to_pose(*PICK, CUBE_Z + 0.01, linear=True)),
        ("close gripper",   lambda: c.set_gripper(GRIP_CLOSED)),
        ("lift",            lambda: c.move_to_pose(*PICK, HOVER, linear=True)),
        ("above tray",      lambda: c.move_to_pose(*PLACE, HOVER)),
        ("lower into tray", lambda: c.move_to_pose(*PLACE, 0.09, linear=True)),
        ("open gripper",    lambda: c.set_gripper(0.0)),
        ("up",              lambda: c.move_to_pose(*PLACE, HOVER, linear=True)),
        ("home",            c.go_home),
    ]
    try:
        for name, fn in steps:
            c.get_logger().info(f"== {name}")
            rec.mark(name)
            if not fn():
                c.get_logger().error(f"step '{name}' failed, stopping")
                break
    finally:
        try:
            rec.save(args.out)          # plots are saved even if a step failed
        except Exception as e:           # noqa
            c.get_logger().error(f"could not save results: {e}")
        c.destroy_node()
        rec.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
