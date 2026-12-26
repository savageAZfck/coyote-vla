# Limits and claim boundary

`coyote-vla` is a deterministic control and verification stack with a real hardware output link. It is not a certified autopilot.

## What the proof shows

- One fixed 96x64 exact-integer policy graph is tiled across 16-drone squads. The default proof runs 256 drones (16 squads); the same engine accepts 16..65,520 drones (up to 4,095 squads).
- The ANE result, Metal GPU result, and exact integer CPU result agree over the tested vectors and all 1,024 live ticks.
- The live loop records zero Rust heap allocations with the installed counting allocator, including UDP hardware output in the tested run.
- A fixed 1,024-tick trajectory has zero obstacle collisions and zero geofence breaches across every simulated drone.
- 372 crafted bad frames are rejected, plus 27 jammed frames in the default run (399 total). Each rejection leaves the state unchanged under the undo check (`xor_diff == 0`).
- The action monitor checks 1,024 full actuator vectors, passes its startup self-test, and records zero live violations.
- The ledger hash chain, trace v2 state digests, and artifact SHA-256 bindings are internally consistent and tamper-evident.
- Node keys default to a fresh OS random seed on every run. An external key file is supported for persistent deployments, and public demo keys are used only when `--demo-keys` is given explicitly. The seed never appears in the certificate, ledger, or trace.
- Committed actuator frames are sent to real hardware over UDP or serial as `COYOTE-HW1` packets or standard MAVLink v2 frames. Rejected or jammed ticks send a held `COYOTE-HW1` packet with zero deltas, or suppress MAVLink actuator commands and keep only the heartbeat. Loopback tests decode UDP datagrams and serial byte streams, verify MAVLink CRCs against a published reference heartbeat frame, and confirm that rejected ticks send no MAVLink actuator commands.

## What the proof does not show

- **No physical aircraft in this environment.** The 256- and 1,024-drone proofs run the deterministic swarm model and send hardware packets to a UDP target or serial path. The host had no aircraft, autopilot, or radio attached, so physical flight behavior, timing, and airframe safety were not measured here. Field integration is your hardware setup's responsibility.
- **Not 256 independent physical flight controllers.** The default 256-drone scale is achieved by tiling one 16-drone exact policy over 16 squads in disjoint lanes. Every lane follows the same proven local trajectory. The same tiling extends to 65,520 nodes.
- **No general VLA model.** The policy is a small deterministic linear map over synthetic integer features. It is not a trained multimodal model and does not understand arbitrary language or images.
- **No general safety guarantee.** The action monitor checks a simple actuator bound; the geofence and obstacle audits apply only to the built-in layout, starting state, intent schedule, policy, and lane geometry. Other inputs, obstacles, or policies are untested.
- **Hardware link protocols.** `COYOTE-HW1` carries committed actuator deltas and state for one 16-drone squad per packet and needs a bridge. MAVLink v2 mode sends standard `HEARTBEAT` and `SET_ATTITUDE_TARGET` frames for PX4 or ArduPilot, with no MAVLink signing. On rejected or jammed MAVLink ticks, actuator commands are suppressed and the autopilot must hold or fail safe on its own; test the offboard timeout and failsafe on your aircraft. UDP is unencrypted; use a trusted link or tunnel. Serial line settings are set externally (for example with `stty`). MAVLink `target_system` is 8-bit; for more than 255 vehicles on one link, use a router or multiple links.
- **Protocol node field.** Frame v2 uses a 16-bit node id, so the node range is 16..65,520 in 16-drone squads. Trace, ledger, and hardware packet sizes grow linearly with drone count.
- **Single-gate Yao-style check.** The ciphertext gate is one fixed CNOT-style check that mirrors `enc_rev` behavior for this proof. It is not a general multi-party Yao protocol.
- **Simulated jamming.** `src/mesh.rs` uses three deterministic blackout windows and skips adversarial attack ticks. It is a reproducible fault model, not measured RF behavior.
- **Self-check, not independent audit.** The proof gate and offline verifier check internal consistency and artifact bindings. They are not formal verification, certification, or a third-party security audit.
- **Apple Silicon only.** The runtime uses private Apple Neural Engine interfaces. Those interfaces are undocumented and may change across macOS releases.
- **Film is a replay.** The video renders captured proof data. Its flight panel shows lane 1 of the formation, not a live 3D view or live hardware feed.

## Tested environment

- Apple M4 MacBook Air, 16 GB unified memory, arm64.
- macOS with the system Apple Neural Engine, IOSurface, Metal, and Foundation frameworks.
- Release build from this repository.
- Verified proofs: 256 drones (16 squads), 1,024 drones (64 squads), 256 drones with UDP `COYOTE-HW1` output (16,384 packets), 16 drones with serial-file `COYOTE-HW1` output (548,864 bytes), 16 drones with MAVLink v2 UDP output (10,011 frames, 399 suppressed ticks), 16 drones with MAVLink v2 serial output (510,231 bytes, 399 suppressed ticks), loopback framing tests for both protocols, and the PX4 SITL UDP smoke test (11 heartbeats and 10,000 `SET_ATTITUDE_TARGET` frames decoded over UDP). The `--launch` smoke mode starts headless PX4 SIH SITL, forwards those frames to PX4's offboard MAVLink port, and checks PX4's `GCS heartbeat valid` and `offboard_control_mode` topics. PX4 SITL is not installed on the development host, so the launch mode was checked only for its missing-PX4 error path.

Use real per-node keys, source authentication, rate limits, real sensor and actuator drivers, hardware-in-the-loop tests, and an independent safety review before any real flight use.
