# Aetheris safety controller

This is the canonical ROS 2 controller. The package targets the [Humble chainable interface](https://control.ros.org/humble/doc/api/classcontroller__interface_1_1ChainableControllerInterface.html). The historical controllers in ros2_control/ and rust/aetheris-gate/ros2_pkg/ are deprecated.

## Producer migration

The command contract is **sequenced_stop_v2**. This changes the reference layout. Configure the producer and consumer together before starting a simulation. The only supported producer is a synchronously scheduled controller in the same process, writing the following reference interfaces with the controller name as prefix.

| Reference | Meaning |
| --- | --- |
| each configured joint name followed by /effort | ordered effort vector in Nm |
| sample/separation_m | finite nonnegative separation in metres |
| sample/steady_ms | acquisition time of the oldest input in this coherent sample, in milliseconds since the local C++ steady_clock epoch |
| sample/sequence | strictly increasing integer from 1 to 9007199254740991, written last |

Complete the whole vector before the consumer update. Use a single writer. These double-valued interfaces require serialized scheduling. Concurrent writes are unsupported. Never restamp a cached observation. Supply velocity states in configured joint order in rad/s. A producer with only effort references cannot renew authority. The standalone subscriber callback has no source and standalone mode clears commands.

Activation and mode transitions clear references and invalidate the previous generation. Restart a sequence through reactivation before overflow. Two advancing fresh samples are required to start or resume after expiration. Equal efforts are allowed. A repeated generation cannot change the values, timestamp or separation. A duplicate with unchanged content ages normally. Future time, out-of-order input, invalid configuration, a nonfinite intermediate or a failed write inhibits tracking. On write failure the adapter attempts to clear every output and reports an error. Older void setters cannot report write failures. A partial write cannot be undone atomically.

The default TTL is 50 ms, followed by a 20 ms ramp toward viscous damping. A controller scheduling gap longer than TTL inhibits tracking immediately. The separation calculation issues a stop request at a nonpositive or near-zero speed limit. It bypasses crossfade and requests zero effort. **Zero effort does not guarantee braking or a stationary robot.** Positive limits grant the same authority. This interface cannot enforce a continuous Cartesian speed limit. Other command contracts are rejected during configuration. The simulation tests do not establish safe hardware behavior.

## Build and verification

Run from the repository root in an environment configured for ROS 2 Humble.

```sh
cargo build --locked --release --lib --manifest-path rust/aetheris-gate/Cargo.toml
colcon build --base-paths ros2_ws/src --packages-select aetheris_safety_controller --cmake-args -DBUILD_TESTING=ON
colcon test --packages-select aetheris_safety_controller
colcon test-result --verbose
```

The independent core test needs only C++17. It exercises command outputs, stamp and sequence validation, startup, recovery, stale bursts, invalid values, an injected write failure and a unit-inertia simulated plant.

```sh
src=ros2_ws/src/aetheris_safety_controller
g++ -std=c++17 -Wall -Wextra -Werror -I"$src/include" "$src/test/safety_core_test.cpp" -o /tmp/controller-test
/tmp/controller-test
```

The controller-core CI job repeats this with Clang and links the release Rust library for same-vector comparisons. The separate Humble job drives the real chainable callback using loaned mock interfaces. Timings are local test observations. Check deployment scheduling, controller ordering, hardware limits and physical stopping behavior independently.
