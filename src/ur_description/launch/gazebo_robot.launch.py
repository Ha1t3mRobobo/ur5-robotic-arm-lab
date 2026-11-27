import os
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, AppendEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import xacro

def generate_launch_description():
    pkg_name = 'ur_description'
    pkg_share = get_package_share_directory(pkg_name)

    # 1. Obtenir les dossiers 'share' parents pour les deux packages
    # Cela donne : /home/haitem/robotic_arm/install/ur_description/share
    ur_share_parent = os.path.dirname(pkg_share)
    
    # Cela donne : /home/haitem/robotic_arm/install/robotiq_85_gripper/share
    robotiq_share_parent = os.path.join(get_package_prefix('robotiq_85_gripper'), 'share')

    # Combiner les chemins avec le séparateur standard ':'
    combined_resource_paths = f"{ur_share_parent}:{robotiq_share_parent}"

    # 2. Informer Gazebo (moderne et classique) des deux chemins
    set_gz_resource_path = AppendEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=combined_resource_paths
    )
    set_gazebo_model_path = AppendEnvironmentVariable(
        name='GAZEBO_MODEL_PATH',
        value=combined_resource_paths
    )

    # Chemin vers votre fichier urdf / xacro principal (celui qui inclut le robot + gripper)
    xacro_file = os.path.join(pkg_share, 'urdf', 'robot_description.urdf')
    robot_description_config = xacro.process_file(xacro_file).toxml()

    # 3. Start robot_state_publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description_config}]
    )

    # 4. Start Gazebo Sim
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': '-r empty.sdf'}.items()
    )

    # 5. Spawn robot in Gazebo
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
        set_gazebo_model_path,
        robot_state_publisher,
        gazebo,
        spawn_robot
    ])