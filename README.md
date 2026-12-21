# coyote-vla

Bare-Metal Apple Neural Engine Vision-Language-Action & Reversible Swarm Control Engine.

`coyote-vla` runs a typed `.cy` VLA policy on the Apple Neural Engine through bare HWX Mach-O emission, gates every VR/radio frame with Ed25519 and a Yao-garbled `enc_rev` ciphertext check, and drives 16 reversible drones for 1,024 live control ticks with zero heap allocations inside the hot loop.

100% native Rust and `.cy` on Apple Silicon. Zero Python, zero CoreML runtime, zero cloud.

## Layout

- `Cargo.toml` - Rust workspace for `coyote-vla` and `render-vla`; links directly to the untouched local `mil_spec`, `coyote-apple`, and `csp` trees.
- `Makefile` - `make build`, `make prove`, `make film`, `make clean`.
- `cy/vla_policy.cy` - typed VLA perception + trajectory policy. Consumes 64 depth/optical-flow lanes, 16-drone kinematic state, and a 16-token operator one-hot, then emits 64 exact-integer thrust/roll/right/yaw deltas.
- `cy/vla_policy_weights.safetensors` - deterministic `{-1, 0, +1}` policy weights.
- `src/ane_hwx_runner.rs` - compiles `cy/vla_policy.cy` to `build/hwx/policy_ane.macho` at startup, binds wired IOSurface buffers, loads one retained `_ANERequest`, runs the NPU pass, and cross-checks the exact integer CPU evaluator. No `e5_compiler_compile` exists in the tick loop.
- `src/vr_operator.rs` - 160-byte frame codec, 16 deterministic Ed25519 node keys, replay window, Yao `enc_rev`-style CNOT ciphertext gate, and corrupt-frame helpers.
- `src/swarm_loop.rs` - fixed-capacity 64-slot ring buffer, 1,024-tick control loop, per-phase nanosecond timings, obstacle-avoidance dynamics, SHA-256 hash-chained ledger, trace and certificate writers.
- `src/main.rs` - proof CLI and direct `#[path]` links to upstream `alloc_count`, `gpu_emit`, `gpu_rt`, and `csp` modules.
- `tests/prove_vla_swarm.sh` - fail-closed end-to-end gate for `make prove`.
- `film/render_vla.rs` - pure-Rust 4K60 frame renderer and ffmpeg H.264 master pipeline.
- `film/audio_vla.rs` - pure-Rust 36-second procedural soundtrack generator.
- `PROP_LICENSE.txt` - source-available proprietary license, Copyright 2026 Adam Clark.

## Commands

```sh
cd /Users/adamclark/coyote-vla
make build
make prove
make film
make clean
```

`make prove` builds the release binaries and runs `tests/prove_vla_swarm.sh`. The script exits non-zero unless every gate below passes and the certificate hashes match the artifacts on disk.

`make film` ensures the proof artifacts exist, renders a 36-second 3840x2160 @ 60 fps H.264/MP4 master, and writes it to:

```text
/Users/adamclark/Desktop/coyote_vla_4k60.mp4
```

The film renderer finds `ffmpeg` from `FFMPEG` or the local imageio-ffmpeg install. Set `VLA_FONTS` to override the default font atlas directory `/Users/adamclark/csp/film/fonts`.

## Proof Results

Measured on an Apple M4 MacBook Air (16 GB, arm64) with the release build:

| Gate | Result |
| --- | --- |
| Live control ticks | 1,024 ticks across 16 drones |
| Hot-loop heap allocations | `hot_loop_allocs == 0` |
| Three-plane parity | ANE HWX == Metal GPU == exact integer CPU, `max|Δ| == 0.000000` |
| Live ANE vs CPU parity | `0.000000` over all 1,024 ticks |
| Control tick latency | p50 `0.090208 ms`, p99 `0.217875 ms`, max `0.278125 ms` |
| Adversarial packets | 372 / 372 rejected: 93 spoofed, 93 replayed, 93 malformed, 93 Yao-garbled |
| Reversible rollback | 372 rollbacks, `xor_diff == 0`, bit-exact restoration |
| Obstacle avoidance | 0 collisions across all 16 drones |
| HWX binary | `build/hwx/policy_ane.macho`, 65,536 bytes |
| Witness ledger | 1,024 hash-chained entries, `ledger_verified == true` |
| Certificate | `witness/vla_certificate.json`, verdict `pass` |

`make prove` ends with:

```text
ALL COYOTE-VLA PROOFS PASSED
```

## Certificate

`witness/vla_certificate.json` binds SHA-256 digests of:

- `cy/vla_policy.cy`
- `cy/vla_policy_weights.safetensors`
- `build/hwx/policy_ane.macho`
- `witness/vla_flight_ledger.jsonl`
- the 1,024-entry ledger head hash

It also records per-phase timing percentiles for `sensor_ingest`, `ane_hwx_eval`, `vr_verify_rollback`, and `actuator_outflow`.

## Film Content

The 4K60 master is split-screen telemetry driven by `witness/vla_trace.bin` and `witness/vla_certificate.json`. A short `WHAT YOU ARE WATCHING` intro card explains each panel in plain English, and the panel labels stay plain throughout:

- Left: `16 DRONES FLYING AROUND OBSTACLES`, with a perspective 3D flight view of the 16 drones, trails, and four obstacle pillars.
- Top right: `WHAT THE DRONE BRAIN DECIDES`, an 8x8 color grid over the 64 policy output values.
- Bottom right: `OPERATOR MESSAGES AND SAFE ROLLBACK`, with the operator choice, blocked bad messages, a calm red rollback alert for the 372 adversarial packets, and safe-state match 0.
- Footer: plain-English proof cards for extra memory used, control step time, bad messages blocked, safe rollback check, and the proof record.

## Upstream Links

The repository uses the local trees without modifying them:

- `/Users/adamclark/mil_spec` (`mil_infer` crate for HWX emission and ANE runtime inspection)
- `/Users/adamclark/coyote-apple` (`alloc_count`, `gpu_emit`, `gpu_rt`)
- `/Users/adamclark/csp` (`csp` reversible swarm engine, film graphics core, font atlases)

## License

Source-available proprietary license. Copyright 2026 Adam Clark.

Free for personal, research, educational, and security-audit use. Commercial use requires a written license. See `PROP_LICENSE.txt`.
