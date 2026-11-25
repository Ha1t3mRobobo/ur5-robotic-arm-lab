import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, AppendEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import xacro

def generate_launch_description():
    pkg_name = 'ur_description'
    pkg_share = get_package_share_directory(pkg_name)

    # Get the parent folder of the package share directory (i.e., .../install/ur_description/share)
    # This allows Gazebo Sim to find the folder named 'ur_description'
    pkg_share_parent = os.path.dirname(pkg_share)

    # Set the Gazebo resource path so it can resolve package://ur_description/...
    set_gz_resource_path = AppendEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=pkg_share_parent
    )

    # Path to your main xacro or urdf file
    xacro_file = os.path.join(pkg_share, 'urdf', 'robot_description.urdf')
    
    # Convert xacro to robot_description XML
    robot_description_config = xacro.process_file(xacro_file).toxml()

    # 1. Start robot_state_publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description_config}]
    )

    # 2. Start Gazebo Sim
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': '-r empty.sdf'}.items()
    )

    # 3. Spawn robot in Gazebo
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'roboboarm',
            '-topic', 'robot_description'
        ],
        output='screen'
    )

    return LaunchDescription([
        set_gz_resource_path,
        robot_state_publisher,
        gazebo,
        spawn_robot
    ])