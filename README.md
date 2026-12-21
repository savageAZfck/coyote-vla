# coyote-vla

Bare-Metal Apple Neural Engine Vision-Language-Action & Reversible Swarm Control Engine.

`coyote-vla` runs a small typed `.cy` VLA policy on the Apple Neural Engine through bare HWX Mach-O emission. It checks every operator and radio frame with Ed25519 and a Yao-style `enc_rev` gate, and drives a deterministic 16-drone simulation for 1,024 control ticks with zero heap allocations in the live loop.

100% native Rust and `.cy` on Apple Silicon. No Python, no Core ML runtime, no cloud.

## Quick start

Requirements:

- macOS on Apple Silicon (M-series).
- Rust 1.80 or newer and the Xcode Command Line Tools.
- Network access on the first build to download crates.io dependencies.
- `ffmpeg` for `make film` (set `FFMPEG=/path/to/ffmpeg` if it is not on `PATH`).

```sh
make build      # release binaries
make test       # unit tests
make prove      # full hardware proof plus offline verification and tamper checks
make verify     # re-verify the existing witness artifacts
make check      # format, clippy, unit tests, and full proof
make film       # render the 36-second 4K60 film
make package    # build a checksummed release tarball under dist/
make install    # install binaries under ~/.local and data under ~/.local/share/coyote-vla
make clean
```

For a fully offline build on a machine that already has the crates cached:

```sh
CARGO_NET_OFFLINE=true make build
```

`make prove` builds the release binaries and runs `tests/prove_vla_swarm.sh`. The script exits non-zero unless every gate passes, the certificate hashes match the artifacts on disk, the offline verifier accepts the witness set, and tampered copies are rejected.

`make film` writes:

```text
build/film/coyote_vla_4k60.mp4
```

To write the film to a different path:

```sh
make film OUT_MOVIE="$HOME/Desktop/coyote_vla_4k60.mp4"
```

## Layout

- `Cargo.toml` - Rust package for `coyote-vla` and `render-vla`; all upstream dependencies are vendored in this repo.
- `Makefile` - build, test, proof, verify, check, film, package, install, and clean targets.
- `cy/vla_policy.cy` - typed VLA policy. Consumes 96 integer lanes (64 depth/flow features, 16 drone-state features, 16 operator-intent lanes) and emits 64 exact-integer drone deltas.
- `cy/vla_policy_weights.safetensors` - deterministic `{-1, 0, +1}` policy weights.
- `src/ane_hwx_runner.rs` - compiles `cy/vla_policy.cy` to `build/hwx/policy_ane.macho`, binds wired IOSurface buffers, loads one retained `_ANERequest`, runs the NPU pass, and cross-checks the exact integer CPU evaluator.
- `src/vr_operator.rs` - 160-byte frame codec, 16 deterministic Ed25519 node keys, replay window, Yao-style ciphertext gate, and corrupt-frame helpers.
- `src/swarm_loop.rs` - fixed-capacity ring buffer, 1,024-tick control loop, per-phase nanosecond timings, obstacle-avoidance dynamics, SHA-256 hash-chained ledger, trace and certificate writers.
- `src/witness.rs` - offline verifier for the certificate, ledger chain, and binary trace.
- `src/main.rs` - CLI: `prove`, `verify`, `doctor`, `version`, `help`.
- `tests/prove_vla_swarm.sh` - fail-closed end-to-end gate for `make prove`.
- `film/render_vla.rs` - pure-Rust 4K60 frame renderer and ffmpeg H.264 master pipeline.
- `film/audio_vla.rs` - pure-Rust 36-second procedural soundtrack generator.
- `film/fonts/*.bin.gz` - compressed font atlases used by the film renderer.
- `vendor/coyote`, `vendor/mil_spec` - vendored upstream crate snapshots.
- `third_party/coyote-apple`, `third_party/csp` - vendored upstream modules and licenses.
- `LIMITS.md` - exact claim boundary and non-goals.
- `SECURITY.md` - threat model and reporting.
- `THIRD_PARTY_NOTICES.md` - upstream sources, commits, and licenses.
- `PROP_LICENSE.txt` - source-available proprietary license, Copyright 2026 Adam Clark.

## Proof Results

Measured on an Apple M4 MacBook Air (16 GB, arm64) with the release build:

| Gate | Result |
| --- | --- |
| Live control ticks | 1,024 ticks across 16 drones |
| Hot-loop heap allocations | `hot_loop_allocs == 0` |
| Three-plane parity | ANE HWX == Metal GPU == exact integer CPU, `max|Δ| == 0.000000` over 24 vectors |
| Live ANE vs CPU parity | `0.000000` over all 1,024 ticks |
| Control tick latency | p50 `0.086917 ms`, p99 `0.186708 ms`, max `0.282959 ms` (varies slightly per run) |
| Adversarial packets | 372 / 372 rejected: 93 spoofed, 93 replayed, 93 malformed, 93 Yao-garbled |
| Reversible rollback | 372 rollbacks, `xor_diff == 0`, bit-exact restoration |
| Obstacle avoidance | 0 collisions across all 16 drones |
| HWX binary | `build/hwx/policy_ane.macho`, 65,536 bytes |
| Witness ledger | 1,024 hash-chained entries, `ledger_verified == true` |
| Certificate | `witness/vla_certificate.json`, verdict `pass` |
| Offline verifier | accepts the witness set and rejects tampered copies |

`make prove` ends with:

```text
ALL COYOTE-VLA PROOFS PASSED
```

## Certificate and verifier

`witness/vla_certificate.json` binds SHA-256 digests of:

- `cy/vla_policy.cy`
- `cy/vla_policy_weights.safetensors`
- `build/hwx/policy_ane.macho`
- `witness/vla_flight_ledger.jsonl`
- `witness/vla_trace.bin`
- the 1,024-entry ledger head hash

It also records per-phase timing percentiles for `sensor_ingest`, `ane_hwx_eval`, `vr_verify_rollback`, and `actuator_outflow`.

Verify existing artifacts without re-running the engine:

```sh
./target/release/coyote-vla verify .
./target/release/coyote-vla doctor .
```

The verifier recomputes the ledger hash chain, cross-checks every trace state digest against the ledger, and checks all artifact SHA-256 values.

## Film Content

The 4K60 master is split-screen telemetry driven by `witness/vla_trace.bin` and `witness/vla_certificate.json`. A short `WHAT YOU ARE WATCHING` intro card explains each panel, and the panel labels stay plain throughout:

- Left: `16 DRONES FLYING AROUND OBSTACLES`, with a perspective 3D flight view of the 16 drones, trails, and four obstacle pillars.
- Top right: `WHAT THE DRONE BRAIN DECIDES`, an 8x8 color grid over the 64 policy output values.
- Bottom right: `OPERATOR MESSAGES AND SAFE ROLLBACK`, with the operator choice, blocked bad messages, a calm red rollback alert for the 372 adversarial packets, and safe-state match 0.
- Footer: plain-English proof cards for extra memory used, control step time, bad messages blocked, safe rollback check, and the proof record.

## Vendored Upstream Snapshots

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
