#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#ifdef AETHERIS_HAVE_NATIVE_GATE
#include "aetheris_rt_core.h"
#endif

namespace aetheris_safety_controller::safety {

inline double watchdog(double age, double ttl, double ramp) noexcept {
  if (!std::isfinite(age) || !std::isfinite(ttl) || age < 0 || ttl < 0) return 0;
  if (age <= ttl) return 1;
  if (!std::isfinite(ramp) || ramp <= 0) return 0;
  return std::clamp(1.0 - (age - ttl) / ramp, 0.0, 1.0);
}

inline double separation_speed(double distance, double human, double reaction,
                               double stop, double brake) noexcept {
  if (!std::isfinite(distance) || !std::isfinite(human) || !std::isfinite(reaction) ||
      !std::isfinite(stop) || !std::isfinite(brake) || reaction < 0 || stop < 0 || brake <= 0)
    return 0;
  const double margin = distance - std::max(0.0, human) * (reaction + stop);
  if (!std::isfinite(margin) || margin <= 0) return 0;
  const double x = brake * reaction;
  const double disc = x*x + 2*brake*margin;
  return std::isfinite(disc) ? std::max(0.0, std::sqrt(disc)-x) : 0;
}

inline double blend(std::uint32_t step, std::uint32_t count) noexcept {
  if (step >= count) return 1;
  return 0.5 * (1 - std::cos(3.14159265358979323846 * step / count));
}

struct Config {
  double ttl_ms, ramp_ms, human_mps, reaction_s, stop_s, brake_mps2, damping;
  std::uint32_t fade_steps;

  bool valid() const noexcept {
    for (double v : {ttl_ms, ramp_ms, human_mps, reaction_s, stop_s, brake_mps2, damping})
      if (!std::isfinite(v) || v < 0) return false;
    return brake_mps2 > 0 && std::isfinite(ttl_ms + ramp_ms);
  }
};

enum class Status { waiting, recovering, tracking, decaying, expired, stop, invalid, write_failed };

template<std::size_t Max>
class Controller {
  std::array<double, Max> held_{}, previous_{};
  double activation_ = 0, last_ = 0, seq_ = 0, stamp_ = 0, distance_ = 0;
  std::uint32_t fade_ = 0;
  unsigned dwell_ = 0;
  bool active_ = false, usable_ = false;

  void inhibit() noexcept {
    previous_.fill(0);
    dwell_ = fade_ = 0;
    usable_ = false;
  }

public:
  void reset(double now_ms) noexcept {
    *this = Controller{};
    active_ = std::isfinite(now_ms) && now_ms >= 0;
    activation_ = last_ = now_ms;
  }

  // Serial producer writes efforts, separation and monotonic sample time before sequence.
  // Never consume a changed effort vector under an old generation.
  template<class Writer>
  Status tick(const Config& cfg, double now, double seq, double stamp, double separation,
              const double* effort, const double* velocity, std::size_t n, Writer write) noexcept {
    auto zero = [&](Status status) {
      inhibit();
      for (std::size_t i = 0; i < std::min(n, Max); ++i)
        if (!write(i, 0.0)) status = Status::write_failed;
      return status;
    };
    if (!active_ || !std::isfinite(now) || now < last_ || !cfg.valid() ||
        !n || n > Max || !effort || !velocity) {
      active_ = false;
      return zero(Status::invalid);
    }
    const double gap = now - last_;
    last_ = now;
    if (gap > cfg.ttl_ms) inhibit();
    if (seq == 0 && seq_ == 0) return zero(Status::waiting);
    if (!std::isfinite(seq) || seq < 1 || seq > 9007199254740991.0 ||
        seq != std::floor(seq) || seq < seq_ || !std::isfinite(stamp) ||
        stamp < activation_ || stamp > now || !std::isfinite(separation) || separation < 0)
      return zero(Status::invalid);
    const bool fresh = seq > seq_;
    if ((fresh && seq_ && stamp <= stamp_) ||
        (!fresh && (stamp != stamp_ || separation != distance_)))
      return zero(Status::invalid);
    for (std::size_t i = 0; i < n; ++i)
      if (!std::isfinite(effort[i]) || !std::isfinite(velocity[i]) ||
          (!fresh && effort[i] != held_[i])) return zero(Status::invalid);

    if (fresh) {
      if (seq_ && stamp - stamp_ > cfg.ttl_ms) inhibit();
      seq_ = seq;
      stamp_ = stamp;
      distance_ = separation;
      std::copy_n(effort, n, held_.begin());
      if (now - stamp > cfg.ttl_ms) return zero(Status::expired);
      usable_ = true;
      dwell_ = std::min(2u, dwell_ + 1);
    }
    const double age = now - stamp_;
    if (!usable_) return zero(Status::expired);
#ifdef AETHERIS_HAVE_NATIVE_GATE
    const double scale = aetheris_rt_cbf_watchdog_scale(age, cfg.ttl_ms, cfg.ramp_ms);
    const double limit = aetheris_rt_iso15066_ssm_speed(distance_, cfg.human_mps,
        cfg.reaction_s, cfg.stop_s, cfg.brake_mps2, 0, 0);
    const double weight = aetheris_rt_raised_cosine_blend(fade_, cfg.fade_steps);
#else
    const double scale = watchdog(age, cfg.ttl_ms, cfg.ramp_ms);
    const double limit = separation_speed(distance_, cfg.human_mps, cfg.reaction_s,
                                          cfg.stop_s, cfg.brake_mps2);
    const double weight = blend(fade_, cfg.fade_steps);
#endif
    if (!std::isfinite(limit) || !std::isfinite(scale) || !std::isfinite(weight) ||
        scale < 0 || scale > 1 || weight < 0 || weight > 1) return zero(Status::invalid);
    // Stop requests bypass crossfade. No Cartesian speed guarantee from effort-only feedback.
    if (limit <= 1e-6) return zero(Status::stop);
    if (dwell_ < 2) {
      if (age > cfg.ttl_ms) return zero(Status::expired);
      for (std::size_t i=0; i<n; ++i)
        if (!write(i, 0.0)) return zero(Status::write_failed);
      return Status::recovering;
    }
    std::array<double, Max> output{};
    for (std::size_t i = 0; i < n; ++i) {
      const double tracking = previous_[i]*(1-weight) + held_[i]*weight;
      output[i] = scale*tracking - (1-scale)*cfg.damping*velocity[i];
      if (!std::isfinite(output[i])) return zero(Status::invalid);
    }
    for (std::size_t i = 0; i < n; ++i)
      if (!write(i, output[i])) return zero(Status::write_failed);
    previous_ = output;
    if (fade_ < cfg.fade_steps) ++fade_;
    return scale == 0 ? Status::expired : scale < 1 ? Status::decaying : Status::tracking;
  }
};
}  // namespace aetheris_safety_controller::safety
