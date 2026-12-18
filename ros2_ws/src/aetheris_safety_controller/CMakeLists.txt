cmake_minimum_required(VERSION 3.16)
project(aetheris_safety_controller LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(controller_interface REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)

set(AETHERIS_RT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../rust/aetheris-rt-core/include")
find_library(AETHERIS_GATE_LIB
  NAMES aetheris_gate
  PATHS
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../rust/aetheris-gate/target/release"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../aetheris_microbrains/_bin"
)

add_library(${PROJECT_NAME} SHARED
  src/aetheris_safety_controller.cpp
)

target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${AETHERIS_RT_INCLUDE_DIR}>
  $<INSTALL_INTERFACE:include>
)

ament_target_dependencies(${PROJECT_NAME}
  controller_interface
  hardware_interface
  pluginlib
  rclcpp
  rclcpp_lifecycle
)

if(AETHERIS_GATE_LIB)
  target_compile_definitions(${PROJECT_NAME} PRIVATE AETHERIS_HAVE_NATIVE_GATE=1)
  target_link_libraries(${PROJECT_NAME} ${AETHERIS_GATE_LIB})
endif()

pluginlib_export_plugin_description_file(controller_interface aetheris_safety_controller_plugins.xml)

install(
  TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY include/ DESTINATION include)
ament_export_include_directories(include)
if(BUILD_TESTING)
  enable_testing()
  add_executable(controller_mock_test test/ros_adapter_test.cpp)
  target_link_libraries(controller_mock_test ${PROJECT_NAME})
  ament_target_dependencies(controller_mock_test controller_interface hardware_interface rclcpp rclcpp_lifecycle)
  add_test(NAME controller_mock_test COMMAND controller_mock_test)
endif()

ament_package()
