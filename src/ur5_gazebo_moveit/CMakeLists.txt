cmake_minimum_required(VERSION 3.22)
project(ur5_gazebo_moveit)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch urdf worlds DESTINATION share/${PROJECT_NAME})
install(PROGRAMS
  scripts/add_scene_objects.py
  scripts/arm_commander.py
  scripts/pick_place_demo.py
  scripts/experiment_logger.py
  scripts/object_detection.py
  scripts/object_detector.py
  scripts/ee_jog_ui.py
  DESTINATION lib/${PROJECT_NAME})

ament_package()
