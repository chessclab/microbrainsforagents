# aetheris_safety_controller (`ros2_control`)

Zero-heap `ChainableControllerInterface` plugin for `ros2_control` that wraps
`aetheris-rt-core` (`rust/aetheris-rt-core/include/aetheris_rt_core.h`) in the 1 kHz real-time loop:

- Dead-man watchdog exponential/linear authority ramp (`aetheris_rt_cbf_watchdog_scale`)
- ISO/TS 15066 Speed & Separation Monitoring clamp (`aetheris_rt_iso15066_ssm_speed`)
- Raised-cosine mode crossfade (`aetheris_rt_raised_cosine_blend`) with fail-closed viscous damping (`-kd * dq`)

## Build

```bash
cargo build --release --manifest-path ../../rust/aetheris-gate/Cargo.toml
colcon build --packages-select aetheris_safety_controller
```
