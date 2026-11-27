cmake_minimum_required(VERSION 3.22)
project(ur5_gazebo_moveit)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch urdf DESTINATION share/${PROJECT_NAME})

ament_package()
