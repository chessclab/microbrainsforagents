#include "aetheris_safety_controller/aetheris_safety_controller.hpp"
#include "aetheris_rt_core.h"

#include <algorithm>
#include <cmath>
#include "pluginlib/class_list_macros.hpp"

namespace aetheris_safety_controller
{

#ifndef AETHERIS_HAVE_NATIVE_GATE
namespace
{
inline double fallback_watchdog_scale(double age_ms, double ttl_ms, double ramp_ms)
{
  if (!std::isfinite(age_ms) || !std::isfinite(ttl_ms) || !std::isfinite(ramp_ms) || ttl_ms <= 0.0) {
    return 0.0;
  }
  if (age_ms <= 0.0) {
    return 1.0;
  }
  if (age_ms >= ttl_ms) {
    return 0.0;
  }
  if (ramp_ms <= 0.0 || age_ms <= (ttl_ms - ramp_ms)) {
    return 1.0;
  }
  return std::clamp((ttl_ms - age_ms) / ramp_ms, 0.0, 1.0);
}

inline double fallback_ssm_speed(
  double sep_dist_m,
  double v_human_mps,
  double t_reaction_s,
  double t_stop_s,
  double a_max_brake_mps2)
{
  if (!std::isfinite(sep_dist_m) || !std::isfinite(v_human_mps) || a_max_brake_mps2 <= 0.0) {
    return 0.0;
  }
  const double margin = sep_dist_m - std::max(0.0, v_human_mps) * (t_reaction_s + t_stop_s);
  if (margin <= 0.0) {
    return 0.0;
  }
  const double atr = a_max_brake_mps2 * t_reaction_s;
  const double disc = atr * atr + 2.0 * a_max_brake_mps2 * margin;
  return std::max(0.0, std::sqrt(disc) - atr);
}

inline double fallback_crossfade_blend(std::uint32_t step, std::uint32_t total_steps)
{
  if (total_steps == 0 || step >= total_steps) {
    return 1.0;
  }
  constexpr double kPi = 3.14159265358979323846;
  return 0.5 * (1.0 - std::cos(kPi * static_cast<double>(step) / static_cast<double>(total_steps)));
}
}  // namespace
#endif

controller_interface::CallbackReturn AetherisSafetyController::on_init()
{
  try {
    auto_declare<std::vector<std::string>>("joints", std::vector<std::string>{});
    auto_declare<double>("watchdog_ttl_ms", 50.0);
    auto_declare<double>("watchdog_ramp_ms", 20.0);
    auto_declare<double>("human_separation_m", 2.0);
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
  watchdog_ttl_ms_ = get_node()->get_parameter("watchdog_ttl_ms").as_double();
  watchdog_ramp_ms_ = get_node()->get_parameter("watchdog_ramp_ms").as_double();
  human_separation_m_ = get_node()->get_parameter("human_separation_m").as_double();
  human_speed_mps_ = get_node()->get_parameter("human_speed_mps").as_double();
  reaction_time_s_ = get_node()->get_parameter("reaction_time_s").as_double();
  stop_time_s_ = get_node()->get_parameter("stop_time_s").as_double();
  max_brake_mps2_ = get_node()->get_parameter("max_brake_mps2").as_double();
  kd_damping_ = get_node()->get_parameter("kd_damping").as_double();
  crossfade_steps_ = static_cast<std::uint32_t>(std::max<int64_t>(0, get_node()->get_parameter("crossfade_steps").as_int()));
  reference_interfaces_.assign(joint_names_.size(), 0.0);
  prev_command_.fill(0.0);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn AetherisSafetyController::on_activate(const rclcpp_lifecycle::State &)
{
  crossfade_counter_ = 0;
  watchdog_age_ms_ = 0.0;
  std::fill(reference_interfaces_.begin(), reference_interfaces_.end(), 0.0);
  prev_command_.fill(0.0);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn AetherisSafetyController::on_deactivate(const rclcpp_lifecycle::State &)
{
  for (std::size_t i = 0; i < command_interfaces_.size(); ++i) {
    command_interfaces_[i].set_value(0.0);
  }
  return controller_interface::CallbackReturn::SUCCESS;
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
  return interfaces;
}

controller_interface::return_type AetherisSafetyController::update_reference_from_subscribers()
{
  watchdog_age_ms_ = 0.0;
  return controller_interface::return_type::OK;
}

controller_interface::return_type AetherisSafetyController::update_and_write_commands(
  const rclcpp::Time &,
  const rclcpp::Duration & period)
{
  // Strictly zero heap allocations inside this 1 kHz real-time update hook.
  watchdog_age_ms_ += period.seconds() * 1000.0;
#ifdef AETHERIS_HAVE_NATIVE_GATE
  const double w_scale = aetheris_rt_cbf_watchdog_scale(watchdog_age_ms_, watchdog_ttl_ms_, watchdog_ramp_ms_);
  const double v_max = aetheris_rt_iso15066_ssm_speed(
    human_separation_m_, human_speed_mps_, reaction_time_s_, stop_time_s_, max_brake_mps2_, 0.0, 0.0);
  const double blend = aetheris_rt_raised_cosine_blend(crossfade_counter_, crossfade_steps_);
#else
  const double w_scale = fallback_watchdog_scale(watchdog_age_ms_, watchdog_ttl_ms_, watchdog_ramp_ms_);
  const double v_max = fallback_ssm_speed(
    human_separation_m_, human_speed_mps_, reaction_time_s_, stop_time_s_, max_brake_mps2_);
  const double blend = fallback_crossfade_blend(crossfade_counter_, crossfade_steps_);
#endif
  if (crossfade_counter_ < crossfade_steps_) {
    ++crossfade_counter_;
  }

  const std::size_t n = std::min(joint_names_.size(), command_interfaces_.size());
  for (std::size_t i = 0; i < n; ++i) {
    const double dq = (i < state_interfaces_.size()) ? state_interfaces_[i].get_value() : 0.0;
    const double u_ref = (i < reference_interfaces_.size()) ? reference_interfaces_[i] : 0.0;
    if (!std::isfinite(dq) || !std::isfinite(u_ref) || !std::isfinite(w_scale) || !std::isfinite(v_max)) {
      command_interfaces_[i].set_value(0.0);
      prev_command_[i] = 0.0;
      continue;
    }
    const double damp_cmd = -kd_damping_ * dq;
    const double speed_cap = (v_max <= 1e-6) ? 0.0 : 1.0;
    const double blended = (1.0 - blend) * prev_command_[i] + blend * u_ref * speed_cap;
    const double safe_cmd = w_scale * blended + (1.0 - w_scale) * damp_cmd;
    command_interfaces_[i].set_value(safe_cmd);
    prev_command_[i] = safe_cmd;
  }
  return controller_interface::return_type::OK;
}

}  // namespace aetheris_safety_controller

PLUGINLIB_EXPORT_CLASS(
  aetheris_safety_controller::AetherisSafetyController,
  controller_interface::ChainableControllerInterface)
