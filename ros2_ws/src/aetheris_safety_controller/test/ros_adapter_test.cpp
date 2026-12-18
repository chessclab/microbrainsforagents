// Humble integration smoke: drive the real chainable update() with loaned mock hardware.
#include "aetheris_safety_controller/aetheris_safety_controller.hpp"
#include <chrono>
#include <stdexcept>
#include <thread>
#include "rclcpp/rclcpp.hpp"

namespace {
void require(bool ok) {
  if (!ok) throw std::runtime_error("controller mock interface check failed");
}
}

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  {
    double effort = 0, speed = 0;
    hardware_interface::CommandInterface output("joint", "effort", &effort);
    hardware_interface::StateInterface velocity("joint", "velocity", &speed);
    aetheris_safety_controller::AetherisSafetyController controller;
    using controller_interface::return_type;
    require(controller.init("safety_test") == return_type::OK);
    const auto node = controller.get_node();
    require(node->set_parameter(rclcpp::Parameter("joints", std::vector<std::string>{"joint"})).successful);
    require(node->set_parameter(rclcpp::Parameter("crossfade_steps", 0)).successful);
    require(node->set_parameter(rclcpp::Parameter("watchdog_ttl_ms", 100.0)).successful);
    controller.configure();
    auto refs = controller.export_reference_interfaces();
    require(refs.size()==4);
    std::vector<hardware_interface::LoanedCommandInterface> outputs;
    std::vector<hardware_interface::LoanedStateInterface> inputs;
    outputs.emplace_back(output);
    inputs.emplace_back(velocity);
    controller.assign_interfaces(std::move(outputs), std::move(inputs));
    auto tick = [&]() {
      require(controller.update(node->now(),rclcpp::Duration::from_seconds(.001))==return_type::OK);
    };
    auto sample = [&](double sequence) {
      using namespace std::chrono;
      refs[0].set_value(3.);
      refs[1].set_value(2.);
      refs[2].set_value(duration<double,std::milli>(steady_clock::now().time_since_epoch()).count());
      refs[3].set_value(sequence);
      tick();
    };
    node->activate();
    sample(1);
    require(effort==0);
    node->deactivate();
    require(controller.set_chained_mode(true));
    node->activate();
    tick();
    require(effort==0);
    sample(1);
    require(effort==0);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    sample(2);
    require(effort==3.);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    tick();
    require(effort==0);
    node->deactivate();
    controller.release_interfaces();
  }
  rclcpp::shutdown();
}
