"""Gazebo + ros2_control + MoveIt 2 + RViz for the UR5 with Robotiq 85 gripper.

    ros2 launch ur5_gazebo_moveit gazebo_moveit.launch.py

Start order:
  robot_state_publisher + Gazebo + clock bridge -> spawn robot
  -> joint_state_broadcaster -> arm controller -> gripper controller
  -> move_group + static TF + RViz
"""
import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    RegisterEventHandler,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_static_virtual_joint_tfs_launch


def _gz_settings():
    """Plugin / message names differ between Humble (Ignition Fortress) and newer (Gazebo)."""
    if os.environ.get("ROS_DISTRO", "jazzy") == "humble":
        return {
            "hw_plugin": "ign_ros2_control/IgnitionSystem",
            "sim_plugin_filename": "ign_ros2_control-system",
            "sim_plugin_name": "ign_ros2_control::IgnitionROS2ControlPlugin",
            "clock_bridge": "/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock",
        }
    return {
        "hw_plugin": "gz_ros2_control/GazeboSimSystem",
        "sim_plugin_filename": "gz_ros2_control-system",
        "sim_plugin_name": "gz_ros2_control::GazeboSimROS2ControlPlugin",
        "clock_bridge": "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
    }


def generate_launch_description():
    pkg = "ur5_gazebo_moveit"
    pkg_share = get_package_share_directory(pkg)
    gz = _gz_settings()

    # ------------------------------------------------------------------ arguments
    world_arg = DeclareLaunchArgument(
        "world", default_value=os.path.join(pkg_share, "worlds", "pick_place_world.sdf"),
        description="Gazebo world file (full path, or e.g. empty.sdf)")
    # robot base height: the robot stands on the table (table top = 0.75 m in the world)
    spawn_z_arg = DeclareLaunchArgument("spawn_z", default_value="0.75",
                                        description="Height at which the robot is spawned (0.0 for empty.sdf)")
    scene_arg = DeclareLaunchArgument("add_scene", default_value="true",
                                      description="Add table/tray to the MoveIt planning scene")
    jog_arg = DeclareLaunchArgument("jog_ui", default_value="true",
                                    description="Start the end-effector jog panel (ee_jog_ui.py) once everything is up")
    rviz_arg = DeclareLaunchArgument("use_rviz", default_value="false")
    gui_arg = DeclareLaunchArgument("gui", default_value="true",
                                    description="false = run Gazebo server only (no 3D window, much lighter)")
    camera_arg = DeclareLaunchArgument("camera", default_value="true",
                                       description="Bridge the RGB-D camera of the world to ROS + publish its TF")
    detect_arg = DeclareLaunchArgument("detect", default_value="true",
                                       description="Run the object detector (needs camera:=true)")

    # ------------------------------------------------- gazebo must find the meshes
    # URDF uses package://ur_description/... and package://robotiq_85_gripper/...
    share_dirs = [
        os.path.join(get_package_prefix(p), "share")
        for p in ("ur_description", "robotiq_85_gripper", pkg)
    ]
    resource_path = os.pathsep.join(dict.fromkeys(share_dirs))
    set_gz_path = AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", resource_path)
    set_ign_path = AppendEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", resource_path)

    # --------------------------------------------------------------- moveit config
    # Same SRDF / kinematics / limits as your moveit_config package, but with the
    # Gazebo version of the URDF and controller files of this package.
    moveit_config = (
        MoveItConfigsBuilder("ur5", package_name="moveit_config")
        .robot_description(
            file_path=os.path.join(pkg_share, "urdf", "ur5_gz.urdf.xacro"),
            mappings={
                "hw_plugin": gz["hw_plugin"],
                "sim_plugin_filename": gz["sim_plugin_filename"],
                "sim_plugin_name": gz["sim_plugin_name"],
            },
        )
        .trajectory_execution(
            file_path=os.path.join(pkg_share, "config", "moveit_controllers.yaml"),
            moveit_manage_controllers=False,
        )
        .joint_limits(file_path=os.path.join(pkg_share, "config", "joint_limits.yaml"))
        .planning_scene_monitor(
            publish_robot_description=True,
            publish_robot_description_semantic=True,
        )
        .to_moveit_configs()
    )

    sim_time = {"use_sim_time": True}

    # ------------------------------------------------------------------ nodes
    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[moveit_config.robot_description, sim_time],
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
        ),
        launch_arguments={
            "gz_args": [
                "-r -v 2 ",
                PythonExpression(["'' if '", LaunchConfiguration("gui"), "' == 'true' else '-s '"]),
                LaunchConfiguration("world"),
            ],
            "on_exit_shutdown": "true",
        }.items(),
    )

    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=["-name", "ur5", "-topic", "robot_description",
                   "-z", LaunchConfiguration("spawn_z")],
        output="screen",
    )

    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[gz["clock_bridge"]],
        output="screen",
    )

    # ------------------------------------------------------------- RGB-D camera
    # The camera is the `rgbd_camera` sensor of the `camera_stand` model in the world file.
    # gz topics /camera/{image,depth_image,camera_info,points} -> ROS names below.
    # Static TF world -> camera_optical_frame: keep in sync with <pose> of camera_stand in the SDF
    # (camera at x=0.45, y=0, z=0.70 above the table, looking straight down;
    #  optical z = down, optical x = -y_world, optical y = -x_world  ->  quaternion (0.7071, -0.7071, 0, 0)).
    cam_cond = IfCondition(LaunchConfiguration("camera"))
    gzmsg = "gz.msgs" if gz["clock_bridge"].endswith("gz.msgs.Clock") else "ignition.msgs"
    camera_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="camera_bridge",
        arguments=[
            f"/camera/image@sensor_msgs/msg/Image[{gzmsg}.Image",
            f"/camera/depth_image@sensor_msgs/msg/Image[{gzmsg}.Image",
            f"/camera/camera_info@sensor_msgs/msg/CameraInfo[{gzmsg}.CameraInfo",
            f"/camera/points@sensor_msgs/msg/PointCloud2[{gzmsg}.PointCloudPacked",
        ],
        remappings=[
            ("/camera/image", "/camera/color/image_raw"),
            ("/camera/camera_info", "/camera/color/camera_info"),
            ("/camera/depth_image", "/camera/depth/image_raw"),
            ("/camera/points", "/camera/depth/points"),
        ],
        parameters=[sim_time],
        output="screen",
        condition=cam_cond,
    )
    camera_link_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="camera_link_static_tf",
        arguments=["--x", "0.85", "--y", "0.0", "--z", "0.65",
                "--qx", "-0.4349655", "--qy", "0.0", "--qz", "0.9004471", "--qw", "0.0",
                "--frame-id", "world", "--child-frame-id", "camera_link"],
        condition=cam_cond,
    )
    camera_optical_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="camera_optical_static_tf",
        arguments=["--qx", "-0.5", "--qy", "0.5", "--qz", "-0.5", "--qw", "0.5",
                "--frame-id", "camera_link", "--child-frame-id", "camera_optical_frame"],
        condition=cam_cond,
    )
    object_detector = Node(
        package=pkg,
        executable="object_detector.py",
        name="object_detector",
        output="screen",
        parameters=[os.path.join(pkg_share, "config", "perception.yaml"), sim_time],
        condition=IfCondition(PythonExpression(
            ["'", LaunchConfiguration("camera"), "' == 'true' and '", LaunchConfiguration("detect"), "' == 'true'"])),
    )

    def spawner(name):
        return Node(
            package="controller_manager",
            executable="spawner",
            arguments=[name, "--controller-manager", "/controller_manager",
                       "--controller-manager-timeout", "60"],
            parameters=[sim_time],
            output="screen",
        )

    jsb_spawner = spawner("joint_state_broadcaster")
    arm_spawner = spawner("arm_planning_group_controller")
    gripper_spawner = spawner("robotiq_85_gripper_planning_group_controller")

    # ------------------------------------------------------------------ move_group
    move_group_params = {
        "publish_robot_description_semantic": True,
        "allow_trajectory_execution": True,
        "capabilities": "",
        "disable_capabilities": "",
        "publish_planning_scene": True,
        "publish_geometry_updates": True,
        "publish_state_updates": True,
        "publish_transforms_updates": True,
        "monitor_dynamics": False,
        # Gazebo tracks the trajectory with a small error: be a little tolerant
        "trajectory_execution.allowed_start_tolerance": 0.05,
        "trajectory_execution.allowed_execution_duration_scaling": 2.0,
        "trajectory_execution.allowed_goal_duration_margin": 1.0,
    }
    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[moveit_config.to_dict(), move_group_params, sim_time],
    )

    scene_objects = Node(
        package=pkg,
        executable="add_scene_objects.py",
        output="screen",
        condition=IfCondition(LaunchConfiguration("add_scene")),
    )

    static_tf = generate_static_virtual_joint_tfs_launch(moveit_config)

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="log",
        condition=IfCondition(LaunchConfiguration("use_rviz")),
        arguments=["-d", os.path.join(get_package_share_directory("moveit_config"),
                                      "config", "moveit.rviz")],
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.planning_pipelines,
            moveit_config.joint_limits,
            sim_time,
        ],
    )

    # --------------------------------------------------------------- start order
    jog_ui = TimerAction(period=8.0, actions=[Node(          # give move_group / controllers a moment first
        package=pkg, executable="ee_jog_ui.py", output="screen",
        condition=IfCondition(LaunchConfiguration("jog_ui")))])
    after_spawn = RegisterEventHandler(
        OnProcessExit(target_action=spawn_robot, on_exit=[jsb_spawner]))
    after_jsb = RegisterEventHandler(
        OnProcessExit(target_action=jsb_spawner, on_exit=[arm_spawner]))
    after_arm = RegisterEventHandler(
        OnProcessExit(target_action=arm_spawner, on_exit=[gripper_spawner]))
    after_gripper = RegisterEventHandler(
        OnProcessExit(target_action=gripper_spawner, on_exit=[move_group, static_tf, rviz, scene_objects, jog_ui]))

    return LaunchDescription([
        world_arg,
        rviz_arg,
        gui_arg,
        camera_arg,
        detect_arg,
        spawn_z_arg,
        scene_arg,
        jog_arg,
        set_gz_path,
        set_ign_path,
        rsp,
        gazebo,
        clock_bridge,
        camera_bridge,
        camera_link_tf,
        camera_optical_tf,
        object_detector,
        spawn_robot,
        after_spawn,
        after_jsb,
        after_arm,
        after_gripper,
    ])