# Research notes: hard limits turned into modules

These sources describe limits or "impossible" claims in edge AI, VLA safety, reversible computation, and drone swarms. Each item lists the source claim and the concrete feature added to `coyote-vla`.

## 1. Cloud-free swarm scale under jamming

- **Source:** DroneXL, "Palladyne AI Says SwarmOS Ran 300 Drones as One Team, in Simulation" (2026-11-30), https://dronexl.co/2026/11/30/palladyne-swarmos-300-drone-simulation
- **Reported claim:** SwarmOS coordinated 300 simulated drones as one team with no central controller, handing off targets under electronic warfare jamming.
- **Feature in this repo:** The 16-drone policy graph is tiled over 16-drone squads: the default run is 256 drones (16 squads), and the engine supports up to 65,520 nodes. `src/mesh.rs` injects deterministic jamming blackouts. Jammed frames are rejected without advancing replay state, and every rejected tick performs a bit-exact uncall rollback. Committed actuator frames go to real hardware over UDP or serial (`COYOTE-HW1`). The full run still records zero obstacle collisions and zero geofence breaches.
- **Boundary:** The jamming schedule and swarm dynamics are deterministic models; the hardware output path is tested on a loopback UDP socket and a serial file write. The MAVLink v2 path is tested with a local UDP frame decoder and, when PX4 is installed, `make px4-sitl-smoke` launches headless PX4 SIH SITL, forwards the validated frames to its offboard port, and checks PX4's `GCS heartbeat valid` status and `offboard_control_mode` topic. A multi-aircraft RF field test requires your airframes and radio setup.

## 2. The VLA success-safety gap

- **Source:** SafeVLA-Bench, "Success-Safety Gap in VLAs" (arXiv:2606.00773v2), https://arxiv.org/html/2606.00773v2
- **Reported claim:** 15 tabletop policies with over 90% mean task success still had 18-28% unsafe-episode rates; in RoboCasa-365, 38-56% of successful rollouts violated at least one safety clause.
- **Feature in this repo:** `src/safety.rs` is a fail-closed action monitor. Every full actuator vector is checked before commit against `MAX_ABS_DELTA = 64`. A self-test proves that in-range lanes pass and an out-of-range lane is blocked. The proof requires zero live safety violations.
- **Boundary:** The monitor checks a simple actuator bound; it is not a general safety specification or a formal proof for arbitrary VLA policies.

## 3. Finite-precision reversible computation loses information

- **Source:** "Reversible Recurrent Neural Networks" (NeurIPS 2018), https://proceedings.neurips.cc/paper_files/paper/2018/file/4ff6fa96179cdc2838e8d8ce64cd10a7-Paper.pdf
- **Reported claim:** Finite-precision hidden states cannot be perfectly reconstructed in general; fixed-point operations can discard low bits unless that information is retained.
- **Feature in this repo:** The swarm update uses exact integer arithmetic with explicit wrapping operations and checks forward-then-inverse restoration on every rejected or jammed tick. The certificate requires `xor_diff == 0` and zero stored checkpoints. The policy itself uses exact small-integer weights in the f16-exact range, so ANE, Metal, and CPU agree bit-for-bit.
- **Boundary:** Exact restoration applies to the implemented integer dynamics and the fixed policy graph; it is not a proof for arbitrary neural networks.

## 4. Local decisions in large UAV swarms

- **Source:** "Graphical Games for UAV Swarm Control Under Time-Varying Communication Networks" (arXiv:2205.02203), https://arxiv.org/html/2205.02203v1
- **Reported claim:** Onboard compute and communication limits hinder global state aggregation; limited neighborhood visibility can lead separate local games to different equilibria, and real-time simulations are often limited to small swarms.
- **Feature in this repo:** Squads run in disjoint lanes with lane-local feature normalisation, so every squad sees the same exact-integer local feature pattern and follows the same proven trajectory. The shared ledger records one auditable answer for all drones in the run. `src/config.rs` and `src/formation.rs` make the scale explicit and validated from 16 to 65,520 nodes.
- **Boundary:** This is a deterministic tiled policy with shared intent, not a general game-theoretic consensus solver.

## 5. ANE compatibility does not mean ANE execution

- **Sources:** Apple Developer, "Analyzing a Core ML model's performance in Xcode", https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode ; Orion, "Characterizing and Programming Apple's Neural Engine for LLM Training and Inference" (arXiv:2603.06728), https://arxiv.org/abs/2603.06728
- **Reported claim:** Core ML may schedule compatible operations on CPU or GPU; direct ANE programming bypasses Core ML through private `_ANEClient` / `_ANECompiler` interfaces.
- **Feature in this repo:** The existing bare HWX Mach-O path stays in place and is extended to 16 tiled policy passes per tick. The three-plane parity check (ANE HWX == Metal GPU == exact integer CPU) is still required to be bit-exact.
- **Boundary:** Private Apple interfaces are undocumented and may change across macOS releases.

## Source-use note

The sources above are cited for the problem statements. `coyote-vla` does not copy code or data from those projects. All implementations in this repository are original Rust and Coyote `.cy` code.
