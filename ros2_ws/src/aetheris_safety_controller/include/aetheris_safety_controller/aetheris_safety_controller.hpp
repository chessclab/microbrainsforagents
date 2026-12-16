#ifndef AETHERIS_SAFETY_CONTROLLER_HPP_
#define AETHERIS_SAFETY_CONTROLLER_HPP_

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "controller_interface/chainable_controller_interface.hpp"
#include "rclcpp_lifecycle/state.hpp"

namespace aetheris_safety_controller
{

static constexpr std::size_t kMaxJoints = 64;

class AetherisSafetyController : public controller_interface::ChainableControllerInterface
{
public:
  AetherisSafetyController() = default;
  ~AetherisSafetyController() override = default;

  controller_interface::CallbackReturn on_init() override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;

protected:
  std::vector<hardware_interface::CommandInterface> on_export_reference_interfaces() override;
  controller_interface::return_type update_reference_from_subscribers() override;
  controller_interface::return_type update_and_write_commands(
    const rclcpp::Time & time,
    const rclcpp::Duration & period) override;

private:
  std::vector<std::string> joint_names_;
  double watchdog_ttl_ms_{50.0};
  double watchdog_ramp_ms_{20.0};
  double human_separation_m_{2.0};
  double human_speed_mps_{1.6};
  double reaction_time_s_{0.05};
  double stop_time_s_{0.15};
  double max_brake_mps2_{5.0};
  double kd_damping_{2.0};
  std::uint32_t crossfade_steps_{20};
  std::uint32_t crossfade_counter_{0};
  double watchdog_age_ms_{0.0};
  std::array<double, kMaxJoints> prev_command_{};
};

}  // namespace aetheris_safety_controller

#endif  // AETHERIS_SAFETY_CONTROLLER_HPP_
