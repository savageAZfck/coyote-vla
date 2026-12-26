# coyote-vla

Bare-Metal Apple Neural Engine Vision-Language-Action & Reversible Swarm Control Engine.

`coyote-vla` runs a typed `.cy` VLA policy on the Apple Neural Engine through bare HWX Mach-O emission. The default configuration scales one exact 96-in / 64-out policy graph across **16 squads of 16 drones = 256 drones**, and the same engine accepts **16..65,520 drones** in 16-drone squads (up to 4,095 squads). It uses frame v2 link authentication, a deterministic jamming mesh, a fail-closed action monitor, a geofence, bit-exact reversible rollback, and a real **COYOTE-HW1 hardware output link** over UDP or serial. The hot loop runs 1,024 live ticks with zero heap allocations.

100% native Rust and `.cy` on Apple Silicon. No Python, no Core ML runtime, no cloud.

## Quick start

Requirements:

- macOS on Apple Silicon (M-series).
- Rust 1.80 or newer and the Xcode Command Line Tools.
- Network access on the first build to download crates.io dependencies (or use `CARGO_NET_OFFLINE=true` with a warm cache).
- `ffmpeg` for `make film` (set `FFMPEG=/path/to/ffmpeg` if it is not on `PATH`).

```sh
make build           # release binaries
make test            # unit tests
make prove           # full hardware proof: 256 drones, jamming, safety, rollback
make px4-smoke       # PX4 SITL UDP capture smoke test: decode MAVLink frames
make px4-sitl-smoke  # launch PX4 SITL and confirm heartbeat + commands reach it
make verify          # re-verify the existing witness artifacts
make check           # format, clippy, unit tests, and full proof
make film       # render the 36-second 4K60 film
make package    # build a checksummed release tarball under dist/
make install    # install binaries under ~/.local and data under ~/.local/share/coyote-vla
make clean
```

`make prove` builds the release binaries and runs `tests/prove_vla_swarm.sh`. The script exits non-zero unless every gate passes, the certificate hashes match the artifacts on disk, the offline verifier accepts the witness set, and tampered copies are rejected.

### Production run options

```sh
# Default: 256 drones in 16 squads, fresh OS-random node keys
./target/release/coyote-vla prove

# Scale to any multiple of 16 from 16 to 65,520 drones
./target/release/coyote-vla prove --drones 1024

# Use persistent external per-node key material (32 raw bytes or 64 hex characters)
chmod 600 /path/to/vla-node-seed.hex
./target/release/coyote-vla prove --drones 1024 --key-seed-file /path/to/vla-node-seed.hex

# Stream COYOTE-HW1 packets to real hardware over UDP or serial
./target/release/coyote-vla prove --hardware udp:192.168.1.50:14550
./target/release/coyote-vla prove --hardware serial:/dev/cu.usbmodem1

# Send MAVLink v2 directly to PX4 or ArduPilot over UDP or serial
./target/release/coyote-vla prove --hardware mavlink:udp:192.168.1.50:14550
./target/release/coyote-vla prove --hardware mavlink:serial:/dev/cu.usbmodem1

# Explicit public demo keys for repeatable tests only
./target/release/coyote-vla prove --demo-keys

# Environment equivalents
COYOTE_VLA_DRONES=1024 COYOTE_VLA_KEY_SEED_FILE=/path/to/vla-node-seed.hex \
  COYOTE_VLA_HARDWARE=udp:192.168.1.50:14550 ./target/release/coyote-vla prove
```

`--drones` must be a multiple of 16 from 16 through 65,520. The default is 256. With no key option, each run generates a fresh seed from the OS CSPRNG (`key_mode: random`). `--key-seed-file` reads a 32-byte raw seed or 64 hex characters (`key_mode: external`); the seed is never written to the certificate. `--demo-keys` uses the public deterministic seed (`key_mode: demo`) and is never the default. The certificate records `key_root_sha256` over the derived node public keys. See [docs/PRODUCTION.md](docs/PRODUCTION.md) for the deployment guide and the `COYOTE-HW1` hardware packet format.

## Production modules

| Module | Responsibility |
| --- | --- |
| `src/config.rs` | Validated run configuration: 16..65,520 drone bounds, squad alignment, CLI and environment parsing, external key-file loading (raw or hex), random key default, and hardware target parsing. |
| `src/formation.rs` | Deterministic squad and lane geometry. 16-drone squads are tiled into disjoint lanes with a 2,600-unit spacing for any validated drone count; every squad sees the same local feature pattern. |
| `src/geofence.rs` | Local keep-in boundary for every drone. The proof records `geofence_breaches == 0` and the minimum geofence margin. |
| `src/safety.rs` | SafeVLA-style fail-closed action monitor. Every actuator lane is checked against `MAX_ABS_DELTA = 64` before commit; a self-test runs on startup and the proof requires zero live violations. |
| `src/mesh.rs` | Deterministic jamming model for the squad radio mesh. Three blackout windows drop selected squad frames at any swarm size; rejected frames do not advance replay state and trigger exact uncall rollback. |
| `src/hardware.rs` | Real hardware actuator output link. Sends `COYOTE-HW1` packets or MAVLink v2 `HEARTBEAT` plus `SET_ATTITUDE_TARGET` frames over UDP or serial. Rejected or jammed ticks send a held `COYOTE-HW1` packet with zero deltas, or suppress MAVLink actuator commands and keep the heartbeat. |
| `src/vr_operator.rs` | 160-byte frame v2 codec with 16-bit node ids, per-node Ed25519 keys, per-node replay windows, and the Yao-style ciphertext gate. |
| `src/swarm_loop.rs` | Fixed-capacity ring buffer, tiled 16-drone-squad ANE evaluation, reversible swarm dynamics, hardware output, per-phase nanosecond timings, SHA-256 hash-chained ledger, trace v2 and certificate v2 writers. |
| `src/witness.rs` | Offline verifier for certificate v2, dynamic drone/squad counts, ledger chain, rejection taxonomy, trace v2, hardware output counts, frame version, and artifact SHA-256 bindings. |
| `src/main.rs` | CLI: `prove`, `verify`, `doctor`, `version`, `help`. |
| `cy/vla_policy.cy` | Typed VLA policy. Consumes 96 integer lanes (64 depth/flow features, 16 local drone-state features, 16 operator-intent lanes) and emits 64 exact-integer drone deltas per squad. |
| `cy/vla_policy_weights.safetensors` | Deterministic `{-1, 0, +1}` policy weights. |

Supporting files:

- `src/ane_hwx_runner.rs` - compiles `cy/vla_policy.cy` to `build/hwx/policy_ane.macho`, binds wired IOSurface buffers, loads one retained `_ANERequest`, runs the NPU pass, and cross-checks the exact integer CPU evaluator.
- `tests/prove_vla_swarm.sh` - fail-closed end-to-end gate for `make prove`.
- `tests/px4_sitl_smoke.sh` and `tests/px4_sitl_smoke.rs` - PX4 SITL UDP smoke test. Default mode binds a local UDP endpoint, runs `coyote-vla prove` with MAVLink output, and decodes every heartbeat and `SET_ATTITUDE_TARGET` frame. `make px4-sitl-smoke` (`--launch`) finds a PX4 SITL binary, starts headless PX4 SIH, forwards each validated frame to its offboard port, and confirms through PX4 that `GCS heartbeat valid` and `offboard_control_mode` were reached. It exits with a clear error when PX4 is not installed.
- `scripts/package.sh` - checksummed release tarball.
- `film/render_vla.rs`, `film/audio_vla.rs`, `film/fonts/*.bin.gz` - pure-Rust 4K60 film pipeline. It reads trace v2 and shows lane 1 of the 16-squad formation as the live view.
- `vendor/coyote`, `vendor/mil_spec`, `third_party/coyote-apple`, `third_party/csp` - vendored upstream crate snapshots and licenses.
- `docs/PRODUCTION.md` - deployment, key handling, scale, proof gates, and release runbook.
- `docs/RESEARCH.md` - the reported hard limits and research sources behind the new modules.
- `LIMITS.md` - exact claim boundary and non-goals.
- `SECURITY.md` - threat model and reporting.
- `THIRD_PARTY_NOTICES.md` - upstream sources, commits, and licenses.
- `PROP_LICENSE.txt` - source-available proprietary license, Copyright 2026 Adam Clark.

## Proof results

Measured on an Apple M4 MacBook Air (16 GB, arm64) with the release build on 2026-12-26:

| Gate | Result |
| --- | --- |
| Live control ticks | 1,024 ticks across 256 drones in 16 squads |
| Hot-loop heap allocations | `hot_loop_allocs == 0` |
| Three-plane parity | ANE HWX == Metal GPU == exact integer CPU, `max|Δ| == 0.000000` over 24 vectors |
| Live ANE vs CPU parity | `0.000000` over all 1,024 ticks |
| Control tick latency | p50 `1.127 ms`, p99 `2.495 ms`, max `2.777 ms` (varies slightly per run) |
| Adversarial + jamming packets | 399 / 399 rejected: 93 spoofed, 93 replayed, 93 malformed, 93 Yao-garbled, 27 jammed |
| Reversible rollback | 399 rollbacks, `xor_diff == 0`, bit-exact restoration |
| Obstacle avoidance | 0 collisions across all 256 drones; minimum margin2 `44,829` |
| Geofence | 0 breaches; minimum margin `2,349` |
| Action monitor | 1,024 checks, 0 violations, self-test passed |
| HWX binary | `build/hwx/policy_ane.macho`, 65,536 bytes |
| Trace v2 | `witness/vla_trace.bin`, 8,396,824 bytes |
| Witness ledger | 1,024 hash-chained entries, `ledger_verified == true` |
| Node key source | `make prove` uses a temporary external seed (`key_mode: external`); plain CLI runs use OS-random keys; demo keys need `--demo-keys` |
| Hardware output | COYOTE-HW1: 256-drone UDP proof sent 16,384 packets, 0 errors, 0 hot-loop allocations; serial proof wrote 548,864 bytes. MAVLink v2: 16-drone UDP and serial proofs sent 10,011 frames each (10,000 committed commands plus 11 heartbeats), suppressed 399 rejected/jammed ticks, 0 errors, 0 hot-loop allocations; loopback tests verify that rejected ticks send no actuator commands |
| PX4 SITL smoke test | `make px4-smoke` decoded 11 heartbeats and 10,000 `SET_ATTITUDE_TARGET` frames over UDP, with valid CRCs, contiguous sequence bytes, and 625 commands per target system |
| PX4 SITL launch mode | `make px4-sitl-smoke` starts headless PX4 SIH when PX4 SITL is installed, forwards validated frames to UDP 14580, and checks `GCS heartbeat valid` and `offboard_control_mode`. The missing-PX4 error path was checked on this host; real PX4 is not installed here, so the launch path was not run against real PX4 |
| Certificate | `witness/vla_certificate.json`, schema `coyote-vla-certificate-v2`, `frame_version: 2`, verdict `pass` |
| Offline verifier | accepts the witness set and rejects tampered copies |

`make prove` ends with:

```text
ALL COYOTE-VLA PROOFS PASSED
```

## Architecture and scale

The ANE policy graph is a single 96-input / 64-output exact matmul with f16-safe integer values. Instead of recompiling a larger graph, `swarm_loop.rs` tiles the same graph over 16-drone squads for any validated drone count `N` from 16 to 65,520:

1. Each squad owns 16 contiguous drones in a flat reversible state: `x[N]`, `y[N]`, `vx[N]`, `vy[N]`. The default run has 16 squads = 256 drones; a verified run uses 64 squads = 1,024 drones.
2. Every tick, each squad builds the same 96-lane exact integer feature vector from its local state and the shared operator intent.
3. The ANE runs `N / 16` policy passes per tick. Each pass returns 64 exact-integer deltas (thrust, roll, pitch, yaw for 16 drones).
4. Squads fly identical obstacle courses in disjoint vertical lanes (`lane = squad * 2600`). The force and obstacle maths run in lane-local coordinates, so every lane reproduces the proven 16-drone trajectory.
5. Frames use v2 with a 16-bit node id. They are signed with Ed25519, checked against per-node replay windows and the Yao-style gate, and rejected if the deterministic mesh jamming window is active.
6. Every rejected or jammed tick runs a tentative forward step followed by the bit-exact inverse. State XOR difference must be zero.
7. A fail-closed action monitor checks all `4 * N` actuator lanes before commit; the geofence and obstacle margins are audited on the live state every tick.
8. Committed actuator frames go out on the real hardware link over UDP or serial. `COYOTE-HW1` sends one packet per squad per tick, with a held packet of zero deltas for rejected or jammed ticks. MAVLink v2 sends a GCS heartbeat every 100 ticks plus one `SET_ATTITUDE_TARGET` per drone per committed tick. Rejected or jammed ticks suppress MAVLink actuator commands and keep only the heartbeat, so the autopilot holds its last setpoint or uses its own failsafe.
9. State and deltas are captured in trace v2 and bound into the SHA-256 hash-chained ledger and certificate v2.

Trace v2 header: magic `VLATR1\0\0`, version `2`, ticks, record size, drones. Each record stores status, kind, intent, the full state vector, and the full delta vector. The ledger state digest covers both.

## Certificate and verifier

`witness/vla_certificate.json` (schema `coyote-vla-certificate-v2`) binds SHA-256 digests of:

- `cy/vla_policy.cy`
- `cy/vla_policy_weights.safetensors`
- `build/hwx/policy_ane.macho`
- `witness/vla_flight_ledger.jsonl`
- `witness/vla_trace.bin`
- the 1,024-entry ledger head hash

It also records deployment counts, key mode (`random`, `external`, or `demo`), key-root hash, frame version 2, hardware target, hardware packet, frame, suppressed, and error counts, phase timing percentiles, rejection taxonomy (including jammed frames), safety and geofence results, and the exact drone/squad counts. The offline verifier recomputes the ledger hash chain, cross-checks every trace state digest against the ledger, derives acceptance and rejection counts from the ledger instead of trusting the certificate, verifies the trace v2 header and record size, checks hardware target/packet consistency, and checks all artifact SHA-256 values.

Verify existing artifacts without re-running the engine:

```sh
./target/release/coyote-vla verify .
./target/release/coyote-vla doctor .
```

## Research-derived features

Some reported hard limits in edge AI and swarm robotics motivated the new modules. [docs/RESEARCH.md](docs/RESEARCH.md) lists the sources. In short:

- **Cloud-free swarm scale under jamming.** Reported 300-drone simulation work (Palladyne AI SwarmOS, 2026) keeps a swarm operating through jamming without a central controller. `coyote-vla` runs 256 drones by default and scales to 65,520 nodes, with a jamming model that rejects affected frames, rolls every state change back bit-exactly, and streams committed actuator packets to real hardware over UDP or serial.
- **The VLA success-safety gap.** SafeVLA-Bench reports VLA policies with over 90% task success but substantial unsafe-episode rates. `src/safety.rs` checks every actuator vector before it is committed and fails closed.
- **Finite-precision reversibility.** Reversible RNN work notes that finite-precision state loses information unless discarded bits are tracked. The loop proves exact restoration with `xor_diff == 0` and no stored checkpoints.
- **Local decisions in large swarms.** Graphical-games work on UAV swarms shows local views can disagree on global state. The tiled lane design keeps each squad's local feature vector identical and deterministic, with the shared policy and ledger giving one auditable answer.

## Film content

The 4K60 master is split-screen telemetry driven by `witness/vla_trace.bin` and `witness/vla_certificate.json`. The renderer reads trace v2; the flight panel shows lane 1 (squad 1 of 16) as the live view while the labels state the full 256-drone / 16-squad scope.

- Left: `256 DRONES FLYING IN 16 SQUAD LANES`, with a perspective 3D flight view of the squad, trails, and four obstacle pillars.
- Top right: `WHAT THE DRONE BRAIN DECIDES`, an 8x8 color grid over the 64 policy output values for one squad.
- Bottom right: `OPERATOR MESSAGES AND SAFE ROLLBACK`, with the operator choice, blocked bad messages, and safe-state match 0.
- Footer: proof cards for extra memory used, control step time, blocked bad messages, safe rollback check, and the proof record.

`make film` writes `build/film/coyote_vla_4k60.mp4`. To write the film to a different path:

```sh
make film OUT_MOVIE="$HOME/Desktop/coyote_vla_4k60.mp4"
```

## Vendored upstream snapshots

This repo is self-contained for builds. It does not read files from machine-specific paths. The snapshots were taken from the repos below without changing the upstream source trees:

| Path | Upstream | Commit | License |
| --- | --- | --- | --- |
| `vendor/coyote` | `savageAZfck/coyote` | `4e889b8fb6fcf657e27dcdd864d79446d631b894` | MIT |
| `vendor/mil_spec` | `savageAZfck/mil_spec` | `6afdc02c5e5d789a0b9e0a1458ef60749ba5caf4` | MIT OR Apache-2.0 |
| `third_party/coyote-apple` | `savageAZfck/coyote-apple` | `6662af6f8c40d016ffc29d535b4896a7d8dc06e7` | Source-available proprietary |
| `third_party/csp`, `film/fonts` | `savageAZfck/csp` | `44de315c373975e498c1dc8f83edea9a536858e5` | Source-available proprietary |

See `THIRD_PARTY_NOTICES.md` for details.

## License

Source-available proprietary license. Copyright 2026 Adam Clark.

Free for personal, research, educational, and security-audit use. Commercial use requires a written license. See `PROP_LICENSE.txt` and `THIRD_PARTY_NOTICES.md`.
