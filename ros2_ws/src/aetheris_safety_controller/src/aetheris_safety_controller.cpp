#include "aetheris_safety_controller/aetheris_safety_controller.hpp"
#include <chrono>
#include <limits>

#include <algorithm>
#include <cmath>
#include "pluginlib/class_list_macros.hpp"

namespace aetheris_safety_controller
{

namespace {
double steady_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// Some ros2_control versions expose void setters and cannot report write failure.
template<class Interface>
bool set_command(Interface & interface, double value) {
  if constexpr (std::is_void_v<decltype(interface.set_value(value))>) {
    interface.set_value(value);
    return true;
  } else {
    return interface.set_value(value);
  }
}
}

bool AetherisSafetyController::clear_commands() {
  bool ok = true;
  for (auto & cmd : command_interfaces_) {
    if (!set_command(cmd, 0.0)) ok = false;
  }
  return ok;
}

controller_interface::CallbackReturn AetherisSafetyController::on_init()
{
  try {
    auto_declare<std::vector<std::string>>("joints", std::vector<std::string>{});
    auto_declare<double>("watchdog_ttl_ms", 50.0);
    auto_declare<double>("watchdog_ramp_ms", 20.0);
    auto_declare<std::string>("command_contract", "sequenced_stop_v2");
    auto_declare<double>("human_speed_mps", 1.6);
    auto_declare<double>("reaction_time_s", 0.05);
    auto_declare<double>("stop_time_s", 0.15);
    auto_declare<double>("max_brake_mps2", 5.0);
    auto_declare<double>("kd_damping", 2.0);
    auto_declare<int>("crossfade_steps", 20);
  } catch (const std::exception &) {
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn AetherisSafetyController::on_configure(const rclcpp_lifecycle::State &)
{
  joint_names_ = get_node()->get_parameter("joints").as_string_array();
  if (joint_names_.empty() || joint_names_.size() > kMaxJoints) {
    return controller_interface::CallbackReturn::ERROR;
  }
  const auto steps = get_node()->get_parameter("crossfade_steps").as_int();
  if (steps < 0 || steps > std::numeric_limits<std::uint32_t>::max() ||
      get_node()->get_parameter("command_contract").as_string() != "sequenced_stop_v2") {
    return controller_interface::CallbackReturn::ERROR;
  }
  config_ = {
    get_node()->get_parameter("watchdog_ttl_ms").as_double(),
    get_node()->get_parameter("watchdog_ramp_ms").as_double(),
    get_node()->get_parameter("human_speed_mps").as_double(),
    get_node()->get_parameter("reaction_time_s").as_double(),
    get_node()->get_parameter("stop_time_s").as_double(),
    get_node()->get_parameter("max_brake_mps2").as_double(),
    get_node()->get_parameter("kd_damping").as_double(),
    static_cast<std::uint32_t>(steps)
  };
  if (!config_.valid()) return controller_interface::CallbackReturn::ERROR;
  reference_interfaces_.assign(joint_names_.size() + 3, 0.0);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn AetherisSafetyController::on_activate(const rclcpp_lifecycle::State &)
{
  safety_.reset(steady_ms());
  chained_ = is_in_chained_mode();
  std::fill(reference_interfaces_.begin(), reference_interfaces_.end(), 0.0);
  if (!clear_commands() || command_interfaces_.size() != joint_names_.size() ||
      state_interfaces_.size() != joint_names_.size()) return controller_interface::CallbackReturn::ERROR;
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn AetherisSafetyController::on_deactivate(const rclcpp_lifecycle::State &)
{
  safety_.reset(steady_ms());
  return clear_commands() ? controller_interface::CallbackReturn::SUCCESS :
                            controller_interface::CallbackReturn::ERROR;
}

controller_interface::InterfaceConfiguration AetherisSafetyController::command_interface_configuration() const
{
  controller_interface::InterfaceConfiguration cfg;
  cfg.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & j : joint_names_) {
    cfg.names.push_back(j + "/effort");
  }
  return cfg;
}

controller_interface::InterfaceConfiguration AetherisSafetyController::state_interface_configuration() const
{
  controller_interface::InterfaceConfiguration cfg;
  cfg.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & j : joint_names_) {
    cfg.names.push_back(j + "/velocity");
  }
  return cfg;
}

std::vector<hardware_interface::CommandInterface> AetherisSafetyController::on_export_reference_interfaces()
{
  std::vector<hardware_interface::CommandInterface> interfaces;
  const std::string prefix = get_node()->get_name();
  for (std::size_t i = 0; i < joint_names_.size(); ++i) {
    interfaces.emplace_back(prefix, joint_names_[i] + "/effort", &reference_interfaces_[i]);
  }
  const auto n = joint_names_.size();
  interfaces.emplace_back(prefix, "sample/separation_m", &reference_interfaces_[n]);
  interfaces.emplace_back(prefix, "sample/steady_ms", &reference_interfaces_[n+1]);
  interfaces.emplace_back(prefix, "sample/sequence", &reference_interfaces_[n+2]);
  return interfaces;
}

bool AetherisSafetyController::on_set_chained_mode(bool chained)
{
  safety_.reset(steady_ms());
  std::fill(reference_interfaces_.begin(), reference_interfaces_.end(), 0.0);
  chained_ = chained;
  return true;
}

controller_interface::return_type AetherisSafetyController::update_reference_from_subscribers()
{
  // No standalone subscriber is configured. This callback cannot renew a sample.
  return controller_interface::return_type::OK;
}

controller_interface::return_type AetherisSafetyController::update_and_write_commands(
  const rclcpp::Time &,
  const rclcpp::Duration & period)
{
  const auto n = joint_names_.size();
  const double now = steady_ms();
  const bool chained = is_in_chained_mode();
  if (chained != chained_ || !chained || period.nanoseconds() <= 0 ||
      state_interfaces_.size() != n || command_interfaces_.size() != n ||
      reference_interfaces_.size() != n+3) {
    chained_ = chained;
    safety_.reset(now);
    std::fill(reference_interfaces_.begin(), reference_interfaces_.end(), 0.0);
    const bool cleared = clear_commands();
    return cleared && period.nanoseconds() > 0 && state_interfaces_.size() == n &&
        command_interfaces_.size() == n && reference_interfaces_.size() == n+3 ?
        controller_interface::return_type::OK : controller_interface::return_type::ERROR;
  }
  std::array<double, kMaxJoints> velocity{};
  for (std::size_t i = 0; i < n; ++i) velocity[i] = state_interfaces_[i].get_value();
  const auto status = safety_.tick(config_, now, reference_interfaces_[n+2],
    reference_interfaces_[n+1], reference_interfaces_[n], reference_interfaces_.data(),
    velocity.data(), n, [this](std::size_t i, double value) {
      return set_command(command_interfaces_[i], value);
    });
  if (status == safety::Status::write_failed || status == safety::Status::invalid)
    return controller_interface::return_type::ERROR;
  return controller_interface::return_type::OK;
}

}  // namespace aetheris_safety_controller

PLUGINLIB_EXPORT_CLASS(
  aetheris_safety_controller::AetherisSafetyController,
  controller_interface::ChainableControllerInterface)
