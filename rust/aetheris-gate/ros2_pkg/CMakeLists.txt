cmake_minimum_required(VERSION 3.16)
project(aetheris_isaac_guard)
message(DEPRECATION "Legacy controller. Use ros2_ws/src/aetheris_safety_controller for all controller development.")

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

set(AETHERIS_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../include")
find_library(AETHERIS_GATE_LIB
  NAMES aetheris_gate
  HINTS
    "${CMAKE_CURRENT_SOURCE_DIR}/../target/release"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../aetheris_microbrains/_bin"
)
if(NOT AETHERIS_GATE_LIB)
  message(FATAL_ERROR "Could not locate libaetheris_gate; run cargo build --release --manifest-path rust/aetheris-gate/Cargo.toml first")
endif()

add_executable(aetheris_isaac_guard_node src/aetheris_isaac_guard_node.cpp)
target_include_directories(aetheris_isaac_guard_node PRIVATE "${AETHERIS_INCLUDE_DIR}")
ament_target_dependencies(aetheris_isaac_guard_node rclcpp sensor_msgs geometry_msgs)
target_link_libraries(aetheris_isaac_guard_node "${AETHERIS_GATE_LIB}")
target_compile_features(aetheris_isaac_guard_node PUBLIC cxx_std_17)

find_package(controller_interface QUIET)
find_package(hardware_interface QUIET)
if(controller_interface_FOUND AND hardware_interface_FOUND)
  add_library(aetheris_ros2_control_shield SHARED src/aetheris_ros2_control_shield.cpp)
  target_include_directories(aetheris_ros2_control_shield PRIVATE "${AETHERIS_INCLUDE_DIR}")
  ament_target_dependencies(aetheris_ros2_control_shield controller_interface hardware_interface rclcpp_lifecycle)
  target_link_libraries(aetheris_ros2_control_shield "${AETHERIS_GATE_LIB}")
  target_compile_features(aetheris_ros2_control_shield PUBLIC cxx_std_17)
  install(TARGETS aetheris_ros2_control_shield DESTINATION lib)
endif()

install(TARGETS aetheris_isaac_guard_node DESTINATION lib/${PROJECT_NAME})
ament_package()
