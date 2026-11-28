# UR5 + Robotiq 85 — Gazebo Harmonic & MoveIt 2 simulation (ROS 2 Jazzy)

A simulated **Universal Robots UR5** arm with a **Robotiq 2F-85** gripper, standing on a table in
**Gazebo Harmonic**, planned and controlled with **MoveIt 2** through `ros2_control`. It includes a
ready-made pick-and-place world, a small Python API / CLI to send the end effector to a coordinate and
the gripper to an angle, and a demo that records the run and saves plots (positions, velocities,
accelerations, torques, end-effector trajectory).

> **Status: work in progress.** The simulation, MoveIt control, the world, the commander scripts and the
> run logging are in place; further experiments are still being developed (see [Roadmap](#roadmap)).

| | |
|---|---|
| ROS 2 | Jazzy Jalisco |
| Simulator | Gazebo Harmonic |
| Motion planning | MoveIt 2 (KDL kinematics) |
| Control | `ros2_control` + `gz_ros2_control`, `joint_trajectory_controller` |
| Language | Python (scripts / launch), XML (URDF, SDF, SRDF), YAML |

---

## Table of contents
1. [Repository layout](#repository-layout)
2. [How it fits together](#how-it-fits-together)
3. [Requirements](#requirements)
4. [Build](#build)
5. [Run the simulation](#run-the-simulation)
6. [The pick-and-place world](#the-pick-and-place-world)
7. [Commanding the robot](#commanding-the-robot)
8. [Pick-and-place demo and experiment results](#pick-and-place-demo-and-experiment-results)
9. [Package reference](#package-reference)
10. [Conventions (frames, units, gripper)](#conventions-frames-units-gripper)
11. [Troubleshooting](#troubleshooting)
12. [Roadmap](#roadmap)
13. [Credits and licences](#credits-and-licences)

---

## Repository layout

The default workspace is ~/robotic_arm, and this folder corresponds to its src/ directory. If you use a different workspace folder name, update references ***robotic_arm*** in the files to match your folder name.
```
src/
├── ur5_gazebo_moveit/        ← MAIN PACKAGE: Gazebo + MoveIt launch, world, controllers, scripts
│   ├── launch/gazebo_moveit.launch.py
│   ├── urdf/                 ur5_gz.urdf.xacro, ur5_gz.ros2_control.xacro
│   ├── config/               ros2_controllers.yaml, moveit_controllers.yaml,
│   │                         joint_limits.yaml, initial_positions.yaml
│   ├── worlds/               pick_place_world.sdf   (+ picknplace_test_world.sdf, legacy)
│   ├── scripts/              arm_commander.py, pick_place_demo.py,
│   │                         experiment_logger.py, add_scene_objects.py
│   └── README.md             package-level notes
├── moveit_config/            MoveIt Setup Assistant output (SRDF, kinematics, RViz config, demo launch)
├── ur_description/           UR5 URDF + meshes (the expanded URDF includes the gripper and a TCP frame)
├── robotiq_85_gripper/       Robotiq 2F-85 URDF/xacro + meshes (own git repository)
└── .vscode/settings.json     editor settings
```

Rule of thumb: **`ur5_gazebo_moveit` is the only package you edit day to day.** The other three are
reused as they are; the simulation package builds its own Gazebo-flavoured URDF on top of them and does
not modify them.

---

## How it fits together

```
                       ┌──────────────────────── ur5_gazebo_moveit ─────────────────────────┐
 arm_commander.py      │                                                                    │
 pick_place_demo.py ───┼─► move_group (MoveIt 2) ──► FollowJointTrajectory action           │
   │                   │      ▲  uses ur5.srdf, kinematics (moveit_config)                  │
   │ gripper angle     │      │                                                             │
   └───────────────────┼──────┼──► gripper controller (FollowJointTrajectory)               │
                       │      │                                                             │
                       │  ros2_control controller_manager (inside Gazebo, 100 Hz)           │
                       │   ├─ joint_state_broadcaster ──► /joint_states ──► experiment_logger│
                       │   ├─ arm_planning_group_controller                                 │
                       │   └─ robotiq_85_gripper_planning_group_controller                  │
                       │          ▲                                                         │
                       │   gz_ros2_control plugin  ◄──►  Gazebo Harmonic (pick_place_world) │
                       └────────────────────────────────────────────────────────────────────┘
```

Startup order in `gazebo_moveit.launch.py` (each step waits for the previous one):

1. `robot_state_publisher`, Gazebo (with the world), `/clock` bridge
2. spawn the robot into Gazebo (default height `0.75` m = on the table)
3. `joint_state_broadcaster` → `arm_planning_group_controller` → `robotiq_85_gripper_planning_group_controller`
4. `move_group`, static TF, RViz, and `add_scene_objects.py` (table + tray into the MoveIt planning scene)

Everything uses simulation time (`use_sim_time`).

---

## Requirements

```bash
sudo apt install \
  ros-jazzy-ros-gz ros-jazzy-gz-ros2-control \
  ros-jazzy-ros2-control ros-jazzy-ros2-controllers \
  ros-jazzy-moveit ros-jazzy-moveit-configs-utils \
  ros-jazzy-xacro ros-jazzy-tf2-ros-py \
  python3-numpy python3-matplotlib
```

`python3-matplotlib` / `numpy` are only needed for the experiment plots.

---

## Build

```bash
cd ~/robotic_arm
colcon build --symlink-install
source install/setup.bash
```

---

## Run the simulation

```bash
ros2 launch ur5_gazebo_moveit gazebo_moveit.launch.py
```

| Argument | Default | Meaning |
|---|---|---|
| `world` | `<pkg>/worlds/pick_place_world.sdf` | Gazebo world (full path, or e.g. `empty.sdf`) |
| `spawn_z` | `0.75` | Height at which the robot is spawned (table top). Use `0.0` for `empty.sdf` |
| `use_rviz` | `true` | Start RViz with the MotionPlanning panel |
| `gui` | `true` | `false` = Gazebo server only, no 3D window (lighter) |
| `add_scene` | `true` | Add the table and tray to the MoveIt planning scene |

Empty world instead of the table setup:

```bash
ros2 launch ur5_gazebo_moveit gazebo_moveit.launch.py world:=empty.sdf spawn_z:=0.0
```

Quick health checks:

```bash
ros2 control list_controllers                 # 3 controllers "active"
ros2 topic echo /joint_states --once
ros2 action list | grep follow_joint_trajectory
```

In RViz you can also plan manually: planning group `arm_planning_group`, pick the `home` state or drag the
marker → **Plan & Execute**. The gripper group is `robotiq_85_gripper_plannig_group` (the typo comes from
the SRDF).

---

## The pick-and-place world
`ur5_gazebo_moveit/worlds/pick_place_world.sdf` is a **lightweight, self-contained** world built with simple box and cylinder geometries. More complex test environments will be added in the future.

- Work table: 1.2 × 0.9 m, top surface at **z = 0.75 m** (world frame); legs painted dark grey.
- The robot is spawned on the table at world `(0, 0, 0.75)`, roughly 25 cm in from the table's back edge.
- Physics: DART, 1 ms step. Objects have realistic masses (80–150 g) and friction 1.0.
- All graspable objects are narrower than 8.5 cm, so the Robotiq 85 can close on them.

Object positions in the **robot/MoveIt frame** (`world` = robot base, `z = 0` = table surface):

| Object | x [m] | y [m] | Size | Mass |
|---|---|---|---|---|
| `red_cube` | 0.45 | 0.20 | 5 cm cube | 100 g |
| `green_cube` | 0.55 | 0.05 | 5 cm cube | 100 g |
| `yellow_block` | 0.40 | −0.15 | 4 × 4 × 8 cm | 120 g |
| `blue_can` | 0.50 | 0.30 | r 3 cm, h 9 cm | 150 g |
| `orange_cyl` | 0.30 | 0.25 | r 2.5 cm, h 6 cm | 80 g |
| `place_tray` | 0.45 | −0.30 | 22 × 22 cm, walls 5 cm | static |

**What MoveIt knows about the scene.** Only the table and the tray are added to the planning scene
(`scripts/add_scene_objects.py`), so plans avoid them. The graspable objects are deliberately **not**
added: the robot is unaware of them, you tell it where to go. If you change the table height in the SDF,
update `TABLE_H` in `add_scene_objects.py` as well. The old `picknplace_test_world.sdf` (Fuel meshes with
absolute paths, tables overlapping the robot) is kept only for reference and is not used.

---

## Commanding the robot

`scripts/arm_commander.py` is both a command-line tool and an importable Python class (`ArmCommander`).
Coordinates are in the robot base frame, metres, `z = 0` on the table; the gripper points straight down
by default.

```bash
# move the gripper tip (TCP) to x y z
ros2 run ur5_gazebo_moveit arm_commander.py pose 0.45 0.20 0.20
ros2 run ur5_gazebo_moveit arm_commander.py pose 0.45 0.20 0.035 --linear    # straight-line motion

# gripper: knuckle angle in rad, 0.0 = open, 0.804 = fully closed (values are clamped)
ros2 run ur5_gazebo_moveit arm_commander.py gripper 0.45
ros2 run ur5_gazebo_moveit arm_commander.py open
ros2 run ur5_gazebo_moveit arm_commander.py close

ros2 run ur5_gazebo_moveit arm_commander.py home
```

> **Note:** Work is in progress on a simpler UI-based version of `arm_commander`.

| Option | Meaning |
|---|---|
| `--linear` | Cartesian straight line (use for the final descent / lift) |
| `--yaw 1.57` | Rotate the gripper about the vertical axis (align fingers with an object) |
| `--rpy R P Y` | Full orientation in rad (default `0 1.5708 0` = pointing down) |
| `--speed 0.1` | Velocity/acceleration scaling 0–1 (CLI default 0.8) |

How it works: free-space moves go through MoveIt's `MoveGroup` action (position + orientation goal on the
`robotiq_85_tcp` frame); `--linear` uses `/compute_cartesian_path` + `ExecuteTrajectory`; the gripper and
`home` talk directly to their `FollowJointTrajectory` controllers (so gripper motions are not
collision-checked). Every command returns success/failure; the CLI exits with code 1 on failure.

From Python:

```python
import rclpy
from arm_commander import ArmCommander

rclpy.init()
c = ArmCommander(speed=0.3)          # NB: the class default is 0.8, the CLI default is 0.3
c.set_gripper(0.0)                   # open
c.move_to_pose(0.45, 0.20, 0.20)     # above the red cube
c.move_to_pose(0.45, 0.20, 0.035, linear=True)
c.set_gripper(0.45)                  # close on a 5 cm cube (tune the angle)
```

---

## Pick-and-place demo and experiment results

```bash
ros2 run ur5_gazebo_moveit pick_place_demo.py            # needs the simulation running
ros2 run ur5_gazebo_moveit pick_place_demo.py --out ~/other/folder --speed 0.5
```

The demo opens the gripper, goes above the red cube, descends in a straight line, closes the gripper,
lifts, moves above the tray, lowers, releases, goes up and returns home. Edit the constants at the top of
`pick_place_demo.py` (`PICK`, `PLACE`, `HOVER`, `GRIP_CLOSED`, …) for your own task.

While it runs, `experiment_logger.py` records `/joint_states` and the TCP pose, and at the end (even if a
step failed) writes a new folder:

```
~/robotic_arm/experiments/pickandplace_demo/run_YYYY-MM-DD_HH-MM-SS/
├── 01_joint_positions.png
├── 02_joint_velocities.png
├── 03_joint_accelerations.png     (derivative of velocity, smoothed)
├── 04_joint_torques.png           (only if effort data is available)
├── 05_tcp_trajectory.png          (x/y/z, speed, top view, side view)
├── 06_gripper.png
├── joint_states.csv   tcp_pose.csv
└── summary.txt                    (peak velocity/acceleration/torque per joint, phase timestamps)
```

Plots carry dotted vertical lines labelled with the demo phases. Torque relies on the `effort` state
interface declared in `urdf/ur5_gz.ros2_control.xacro`; if Gazebo reports none, the torque plot is skipped
and `summary.txt` says so.

---

## Package reference

### `ur5_gazebo_moveit` (main package)

| File | Role |
|---|---|
| `launch/gazebo_moveit.launch.py` | Starts everything (see [How it fits together](#how-it-fits-together)). Builds the MoveIt config from `moveit_config` but with the Gazebo URDF and this package's controller/limit files |
| `urdf/ur5_gz.urdf.xacro` | Includes `ur_description/urdf/robot_description_expanded.urdf` (UR5 + Robotiq) and adds the `ros2_control` block, the `gz_ros2_control` plugin and finger-pad friction |
| `urdf/ur5_gz.ros2_control.xacro` | Hardware interface: position command + position/velocity/effort state for the 6 arm joints and the gripper knuckle; mimic joints get state interfaces only |
| `config/ros2_controllers.yaml` | `joint_state_broadcaster`, `arm_planning_group_controller` (6 joints), `robotiq_85_gripper_planning_group_controller` (1 joint), 100 Hz, sim time |
| `config/moveit_controllers.yaml` | MoveIt ↔ controller mapping (adds the missing `action_ns` of the gripper controller) |
| `config/joint_limits.yaml` | Original limits, gripper range widened by 0.02 rad so Gazebo rounding does not invalidate the start state |
| `config/initial_positions.yaml` | Start pose = the SRDF `home` state |
| `worlds/pick_place_world.sdf` | The pick-and-place world |
| `scripts/arm_commander.py` | CLI + Python API for end-effector poses and gripper angle |
| `scripts/pick_place_demo.py` | Example task + recording |
| `scripts/experiment_logger.py` | Records data, makes plots/CSV/summary |
| `scripts/add_scene_objects.py` | Adds table and tray to the MoveIt planning scene |

### `moveit_config`
Generated with the MoveIt Setup Assistant (from `ur_description/urdf/robot_description_expanded.urdf`).
Contains `ur5.srdf`, KDL kinematics (`kinematics.yaml`), the RViz configuration (`moveit.rviz`), Pilz limits,
and standard launch files. `launch/demo.launch.py` is the stock MoveIt demo with mock hardware (no
Gazebo) — useful to test planning alone.
SRDF summary: planning group `arm_planning_group` (chain `world` → `robotiq_85_base_link`), gripper group
`robotiq_85_gripper_plannig_group`, named states `home` and `pose_random1`, fixed virtual joint on `base_link`.
`sensors_3d.yaml` is the default Setup Assistant sensor template and is not used by the simulation.

### `ur_description`
UR5 meshes and URDFs. The one used by the whole project is `urdf/robot_description_expanded.urdf`: UR5 +
Robotiq 85 + a `world` link (fixed to `base_link`) + the `robotiq_85_tcp` frame. The other URDFs and the
`display*.launch.py` / `gazebo*.launch.py` files are earlier standalone launchers and are not used by the
main pipeline.

### `robotiq_85_gripper`
URDF/xacro and visual (`.dae`) / collision (`.stl`) meshes of the Robotiq 2F-85, with mimic joints for the
linkage. It is its own git repository (`origin`: Ha1t3mRobobo/robotiq_description, `upstream`:
LearnRoboticsWROS/robotiq_description), so commit changes there separately.

---

## Conventions (frames, units, gripper)

- **Frames.** The MoveIt frame `world` is fixed to `base_link`, i.e. the robot base. In Gazebo the base is
  at world height 0.75 m (table top). So **MoveIt z = Gazebo z − 0.75**.
- **TCP.** `robotiq_85_tcp`, 0.145 m from `robotiq_85_base_link` along its x axis, between the fingertips.
  x is the approach axis: orientation `rpy = (0, π/2, 0)` makes it point down.
- **Gripper.** One actuated joint, `robotiq_85_left_knuckle_joint`: `0.0` open … `0.804` closed. The other
  five linkage joints are mimic joints. Jazzy's `ros2_control` does not allow command interfaces on mimic
  joints, hence state interfaces only.
- **Units.** metres, radians, seconds (simulation time), N·m.
- **Naming.** Controller names follow the Setup Assistant (`arm_planning_group_controller`, …).

---

## Troubleshooting

| Symptom | Try |
|---|---|
| Robot invisible / mesh errors in Gazebo | `echo $GZ_SIM_RESOURCE_PATH` must contain your `install/*/share` (the launch file appends it); source `install/setup.bash` |
| Fingers do not follow the left knuckle | In `urdf/ur5_gz.urdf.xacro` set `mimic_in_ros2_control` to `false` |
| "Start state deviates from controller" | Raise `trajectory_execution.allowed_start_tolerance` in the launch file |
| Planning fails very close to the table | The table is a MoveIt obstacle: keep the TCP a few mm above the surface (e.g. z ≥ 0.03), or check the pose is within the UR5's 0.85 m reach |
| `--linear` says "only N % feasible" | Collision or reach limit on the straight path; add a waypoint or change the pose/orientation |
| Object slips out of the gripper | Increase the close angle (`GRIP_CLOSED`), lower the speed, check the finger-pad friction in `ur5_gz.urdf.xacro` |
| No torque plot | Gazebo reported no effort; the other plots are unaffected (see `summary.txt`) |
| `ModuleNotFoundError: matplotlib` | `sudo apt install python3-matplotlib` |
| Several Gazebo / RViz processes left over | `pkill -f "gz sim"; pkill -f rviz2` before relaunching |

---

## Roadmap

- [ ] Further experiments (comparison of speeds/trajectories, payload effects, repeated runs)
- [ ] Attach/detach the grasped object in the planning scene (optional, currently the robot is object-blind)
- [ ] Simulated camera and object detection instead of hard-coded coordinates
- [ ] Fill in the missing `package.xml` descriptions and licences (`ur_description`, `robotiq_85_gripper`)
- [ ] Clean up unused legacy files (`picknplace_test_world.sdf`, old launchers in `ur_description`)

---

## Credits and licences

- Robotiq 2F-85 description derived from LearnRoboticsWROS/robotiq_description (see the nested repository).
- UR5 meshes and kinematics from Universal Robots' public description.
- Package `ur5_gazebo_moveit` and `moveit_config`: BSD-3-Clause. `ur_description` and `robotiq_85_gripper`
  still have `TODO` licence fields in their `package.xml`; set them to match the upstream sources.
- Maintainer: Ha1t3mRobobo (h_hechaichi@ensta.edu.dz)
