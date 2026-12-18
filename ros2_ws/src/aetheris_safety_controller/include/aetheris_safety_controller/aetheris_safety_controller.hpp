#ifndef AETHERIS_SAFETY_CONTROLLER_HPP_
#define AETHERIS_SAFETY_CONTROLLER_HPP_

#include "safety_core.hpp"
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
  bool on_set_chained_mode(bool) override;
  std::vector<hardware_interface::CommandInterface> on_export_reference_interfaces() override;
  controller_interface::return_type update_reference_from_subscribers() override;
  controller_interface::return_type update_and_write_commands(
    const rclcpp::Time & time,
    const rclcpp::Duration & period) override;

private:
  std::vector<std::string> joint_names_;
  safety::Config config_{};
  safety::Controller<kMaxJoints> safety_;
  bool chained_{false};
  bool clear_commands();
};

}  // namespace aetheris_safety_controller

#endif  // AETHERIS_SAFETY_CONTROLLER_HPP_
