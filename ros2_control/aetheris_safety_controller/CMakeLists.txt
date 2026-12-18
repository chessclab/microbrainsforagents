cmake_minimum_required(VERSION 3.16)
project(aetheris_safety_controller LANGUAGES CXX)
message(DEPRECATION "Legacy controller. Use ros2_ws/src/aetheris_safety_controller for all controller development.")

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(controller_interface REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(std_msgs REQUIRED)

# Locate aetheris_rt_gate.h and libaetheris_gate (AETHERIS_GATE_PREFIX or ../../rust/aetheris-gate).
set(AETHERIS_GATE_PREFIX "" CACHE PATH "Path to aetheris-gate install prefix or crate root")
if(NOT AETHERIS_GATE_PREFIX AND DEFINED ENV{AETHERIS_GATE_PREFIX})
  set(AETHERIS_GATE_PREFIX "$ENV{AETHERIS_GATE_PREFIX}")
endif()

set(_aetheris_default_crate_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../rust/aetheris-gate")

find_path(AETHERIS_GATE_INCLUDE_DIR
  NAMES aetheris_rt_gate.h
  HINTS
    "${AETHERIS_GATE_PREFIX}/include"
    "${AETHERIS_GATE_PREFIX}"
    "${_aetheris_default_crate_dir}/include"
  PATH_SUFFIXES include
  NO_DEFAULT_PATH
)
if(NOT AETHERIS_GATE_INCLUDE_DIR)
  find_path(AETHERIS_GATE_INCLUDE_DIR NAMES aetheris_rt_gate.h)
endif()

find_library(AETHERIS_GATE_LIBRARY
  NAMES aetheris_gate
  HINTS
    "${AETHERIS_GATE_PREFIX}/lib"
    "${AETHERIS_GATE_PREFIX}/target/release"
    "${AETHERIS_GATE_PREFIX}/target/debug"
    "${_aetheris_default_crate_dir}/target/release"
    "${_aetheris_default_crate_dir}/target/debug"
  PATH_SUFFIXES lib target/release target/debug
  NO_DEFAULT_PATH
)
if(NOT AETHERIS_GATE_LIBRARY)
  find_library(AETHERIS_GATE_LIBRARY NAMES aetheris_gate)
endif()

if(NOT AETHERIS_GATE_INCLUDE_DIR)
  message(FATAL_ERROR
    "Could not find aetheris_rt_gate.h. Set -DAETHERIS_GATE_PREFIX=<path> "
    "or ensure rust/aetheris-gate/include/aetheris_rt_gate.h exists."
  )
endif()

if(NOT AETHERIS_GATE_LIBRARY)
  message(FATAL_ERROR
    "Could not find libaetheris_gate. Build rust/aetheris-gate with "
    "`cargo build --release` or set -DAETHERIS_GATE_PREFIX=<path>."
  )
endif()

add_library(aetheris_safety_controller SHARED
  src/aetheris_safety_controller.cpp
)

target_include_directories(aetheris_safety_controller
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${AETHERIS_GATE_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>
)

ament_target_dependencies(aetheris_safety_controller
  controller_interface
  hardware_interface
  pluginlib
  rclcpp
  rclcpp_lifecycle
  std_msgs
)

target_link_libraries(aetheris_safety_controller
  ${AETHERIS_GATE_LIBRARY}
  $<$<PLATFORM_ID:Linux>:pthread;dl;m>
)

pluginlib_export_plugin_description_file(
  controller_interface
  aetheris_safety_controller.xml
)

install(
  DIRECTORY include/
  DESTINATION include
)

install(
  FILES "${AETHERIS_GATE_INCLUDE_DIR}/aetheris_rt_gate.h"
  DESTINATION include
)

install(
  FILES aetheris_safety_controller.xml
  DESTINATION share/${PROJECT_NAME}
)

install(
  TARGETS aetheris_safety_controller
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(
  controller_interface
  hardware_interface
  pluginlib
  rclcpp
  rclcpp_lifecycle
  std_msgs
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
