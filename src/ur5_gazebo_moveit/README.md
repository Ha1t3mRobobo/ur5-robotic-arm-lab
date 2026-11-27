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
Launch args: `use_rviz:=false`, `gui:=false` (Gazebo without 3D window), `world:=empty.sdf`.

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
