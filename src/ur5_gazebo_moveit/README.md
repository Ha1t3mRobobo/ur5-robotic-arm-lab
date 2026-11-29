# ur5_gazebo_moveit

Gazebo simulation of your UR5 + Robotiq 85 controlled by MoveIt 2 (via `ros2_control`).
It reuses `ur_description`, `robotiq_85_gripper` and `moveit_config` **without modifying them**.

## Dependencies
```bash
# Jazzy (Gazebo Harmonic)
sudo apt install ros-jazzy-ros-gz ros-jazzy-gz-ros2-control ros-jazzy-ros2-control \
  ros-jazzy-ros2-controllers ros-jazzy-moveit
# Humble (Ignition Fortress): ros-humble-ros-gz ros-humble-ign-ros2-control (same other packages)
```

## Build & run
```bash
cd ~/robotic_arm
colcon build --symlink-install
source install/setup.bash
ros2 launch ur5_gazebo_moveit gazebo_moveit.launch.py
```
Launch args: `use_rviz:=false`, `gui:=false` (Gazebo without 3D window), `add_scene:=false`,
`world:=empty.sdf spawn_z:=0.0` (back to the empty world).

## Pick & place world (`worlds/pick_place_world.sdf`)
Self-contained (primitives only, no Fuel download, no absolute paths). Table top at z = 0.75 m,
the robot is spawned on it at the back edge (`spawn_z:=0.75`). In the robot/MoveIt frame (`world`,
origin = robot base, z up from the table surface):

| object | x | y | notes |
|---|---|---|---|
| red_cube (5 cm, 100 g) | 0.45 | 0.20 | |
| green_cube (5 cm, 100 g) | 0.55 | 0.05 | |
| yellow_block (4x4x8 cm) | 0.40 | -0.15 | |
| blue_can (r 3 cm, h 9 cm) | 0.50 | 0.30 | |
| orange_cyl (r 2.5 cm, h 6 cm) | 0.30 | 0.25 | |
| place_tray (22x22 cm) | 0.45 | -0.30 | place target |

All objects are < 8.5 cm wide so the Robotiq 85 can grip them. The table and the tray are also added
to the MoveIt planning scene by `scripts/add_scene_objects.py` (so plans avoid the table); the objects
are not, so you can attach/remove them yourself. Keep `TABLE_H` there in sync with the SDF.


In RViz: Planning Group `arm_planning_group` -> pick a goal / "home" -> **Plan & Execute**.
For the gripper use group `robotiq_85_gripper_plannig_group` (name typo is from your SRDF)
and set `robotiq_85_left_knuckle_joint` between 0.0 (open) and 0.804 (closed).

## Quick checks
```bash
ros2 control list_controllers          # 3 controllers "active"
ros2 control list_hardware_interfaces
ros2 topic echo /joint_states --once
ros2 action list | grep follow_joint_trajectory
```

## What it does
- `urdf/ur5_gz.urdf.xacro`: your URDF + `<ros2_control>` with the Gazebo plugin + Gazebo plugin tag
- `config/ros2_controllers.yaml`: joint_state_broadcaster + arm + gripper trajectory controllers (`use_sim_time`)
- `config/moveit_controllers.yaml`: same as yours, plus the missing `action_ns` of the gripper controller
- `config/joint_limits.yaml`: your limits, with the gripper range widened by 0.02 rad so tiny Gazebo rounding errors do not make MoveIt reject the start state
- `launch/gazebo_moveit.launch.py`: robot_state_publisher, Gazebo, /clock bridge, spawn,
  controllers, `move_group`, RViz (all with `use_sim_time`)

## If something goes wrong
- Fingers not following the left knuckle: in `urdf/ur5_gz.urdf.xacro` try `mimic_in_ros2_control` = `false`.
- Robot invisible / mesh errors in Gazebo: check `echo $GZ_SIM_RESOURCE_PATH` contains your `install/*/share`.
- "Start state deviates": raise `trajectory_execution.allowed_start_tolerance` in the launch file.

## Commanding the end effector and the gripper
`scripts/arm_commander.py` (CLI + Python class) and `scripts/pick_place_demo.py` (example).
Coordinates are in the `world` frame = robot base, z = 0 is the table surface, gripper points down by default.
```bash
ros2 run ur5_gazebo_moveit arm_commander.py pose 0.45 0.20 0.20            # go above the red cube
ros2 run ur5_gazebo_moveit arm_commander.py pose 0.45 0.20 0.035 --linear  # straight down
ros2 run ur5_gazebo_moveit arm_commander.py gripper 0.45                   # angle in rad: 0 open, 0.804 closed
ros2 run ur5_gazebo_moveit arm_commander.py open | close | home
ros2 run ur5_gazebo_moveit pick_place_demo.py
```
Options: `--yaw 1.57` (rotate gripper about vertical), `--rpy R P Y` (full orientation), `--speed 0.1`.

## Run logging / plots
`pick_place_demo.py` records `/joint_states` and the TCP pose (`experiment_logger.py`) and writes, at the end,
`~/robotic_arm/experiments/pickandplace_demo/run_<date>_<time>/` with PNG plots (positions, velocities,
accelerations, torques, TCP trajectory, gripper), CSV files and `summary.txt`. Needs `sudo apt install python3-matplotlib`.
Torque needs the `effort` state interface (added in `urdf/ur5_gz.ros2_control.xacro`).

## RGB-D camera + object detection
A fixed RGB-D camera (`camera_stand` model in `worlds/pick_place_world.sdf`, `rgbd_camera` sensor, 640x480, 10 Hz,
HFOV 1.2 rad) hangs 0.70 m above the table at robot-frame (0.45, 0, 0.70), looking straight down. Its stand (post at the far
table edge + arm) is also in the MoveIt planning scene. Image axes seen from above: **image-up = +x, image-left = +y**.
The world needs the `gz-sim-sensors-system` plugin (added) - without it no camera image is produced.

```bash
sudo apt install ros-jazzy-vision-msgs python3-opencv ros-jazzy-message-filters
colcon build --symlink-install && source install/setup.bash
ros2 launch ur5_gazebo_moveit gazebo_moveit.launch.py          # camera:=false / detect:=false to disable
ros2 topic hz /camera/color/image_raw
ros2 topic echo /detected_objects --once
ros2 run rqt_image_view rqt_image_view /camera/debug_image      # annotated image
```
| topic | type |
|---|---|
| `/camera/color/image_raw`, `/camera/color/camera_info` | RGB + intrinsics |
| `/camera/depth/image_raw` | depth, 32FC1, metres (z-depth) |
| `/camera/depth/points` | PointCloud2 |
| `/detected_objects` | `vision_msgs/Detection3DArray`, frame `world` - `id`/`class_id` = `<color>_<box|cylinder>`, `bbox.center` = object centre (z = height/2, yaw of the long side), `bbox.size` = footprint + height |
| `/detected_objects/markers` | RViz markers (add a MarkerArray display) |

Static TF `world -> camera_optical_frame` is published by the launch file (values must match the camera pose in the SDF).
Detector parameters: `config/perception.yaml`. Algorithm (`scripts/object_detection.py`, no ROS): depth -> 3D points in `world` ->
everything higher than 1.5 cm above the table inside the workspace ROI -> blobs (split along depth jumps) -> top face ->
centre / yaw / footprint, colour from the hue. The tray (too big) and the robot arm are rejected by the size filter.
Limits: move the arm out of the camera view before detecting (home pose is fine); objects touching each other merge into one blob.
`test/synth_detection_test.py` checks the detector offline on a synthetic render of the world (no ROS/Gazebo needed).

## Commander UI (point-and-click)
`scripts/commander_ui.py` — a Qt window with the robot in 3D, a translucent **workspace box** (the only region where goals
are accepted), the depth-camera cloud, the detected objects and the camera image. You set a goal by **touching a point**.
```bash
sudo apt install python3-pyqt5 python3-pyqtgraph python3-opengl
ros2 run ur5_gazebo_moveit commander_ui.py            # simulation running (gazebo_moveit.launch.py)
ros2 run ur5_gazebo_moveit commander_ui.py --demo     # no ROS: fake robot + synthetic camera
```
Left click in the 3D view (drag = rotate, wheel = zoom, middle/right drag = pan) or in the camera image. 3D view, *Surface*
mode: detected object under the cursor, else the depth-cloud point, else the table; *Plane* mode: where the ray crosses a
horizontal plane of the chosen height. Camera image: the pixel is back-projected with the depth image. Goal = picked point +
"height above point", gripper pointing down. Buttons: Move to goal (optionally straight line), Home, gripper angle / Open /
Close, speed slider, **STOP** (Esc). Box limits, colour and alpha are editable (`--ws x0 y0 z0 x1 y1 z1` or `WS_*` in the file).
Files: `commander_ui.py` (window), `ui_viewer3d.py` (3D + image widgets), `ui_robot_model.py` (URDF forward kinematics + STL),
`ui_geometry.py` (picking maths), `ui_ros_bridge.py` (ROS side), `ui_bridge.py` (interface + demo bridge).
