# coyote-vla production guide

This guide covers running, configuring, verifying, and packaging `coyote-vla`.

## Production configuration

- **Scale:** 16..65,520 drones in 16-drone squads. The default is 256 drones (16 squads). `--drones` accepts any multiple of 16. The 1,024-drone (64-squad) proof is verified.
- **Control loop:** 1,024 ticks, zero Rust heap allocations in the live loop, exact three-plane parity across ANE HWX, Metal GPU, and the exact integer CPU.
- **Link layer:** frame v2 with 16-bit node ids, per-node Ed25519 signatures, replay windows, Yao-style ciphertext gate, and deterministic squad-link jamming windows. Rejected frames never advance replay state.
- **Keys:** fresh OS-random seed by default. `--key-seed-file` uses persistent external seed material. `--demo-keys` is an explicit test-only option.
- **Fail-closed behaviour:** rejected or jammed frames perform a forward step and bit-exact inverse; `xor_diff == 0` is required. The action monitor rejects any actuator lane outside +/-64.
- **Boundaries:** every drone is checked against the geofence and obstacle course each tick.
- **Hardware output:** committed actuator packets flow to real hardware over UDP or serial (`COYOTE-HW1`). Rejected or jammed ticks send held state with zero deltas and a non-committed flag.
- **Evidence:** trace v2, hash-chained flight ledger, certificate v2, and an offline verifier that recomputes counts and digests.

## CLI

```text
coyote-vla [prove [root] [--drones N] [--key-seed-file PATH] [--demo-keys] [--hardware TARGET] | verify [root] | doctor [root] | version | help]
```

### `prove`

Runs the full hardware proof, writes `build/hwx/policy_ane.macho`, `witness/vla_trace.bin`, `witness/vla_flight_ledger.jsonl`, and `witness/vla_certificate.json`. It exits non-zero if any gate fails.

Examples:

```sh
# Default run: 256 drones, 16 squads, fresh OS-random node keys
./target/release/coyote-vla prove

# 1,024 drones, 64 squads, external persistent keys
./target/release/coyote-vla prove --drones 1024 --key-seed-file /secure/vla-node-seed.hex

# Repeatable test run with public demo keys (never use on real hardware)
./target/release/coyote-vla prove --demo-keys

# Stream committed actuator packets to an autopilot bridge over UDP
./target/release/coyote-vla prove --hardware udp:192.168.1.50:14550

# Stream to a serial companion link (configure stty raw and baud first)
stty -f /dev/cu.usbmodem1 921600 raw
./target/release/coyote-vla prove --hardware serial:/dev/cu.usbmodem1
```

Environment variables:

| Variable | Purpose |
| --- | --- |
| `COYOTE_VLA_DRONES` | Default drone count when `--drones` is not given. |
| `COYOTE_VLA_KEY_SEED_FILE` | Default external key-seed file when `--key-seed-file` is not given. |
| `COYOTE_VLA_HARDWARE` | Default hardware target when `--hardware` is not given. |
| `FFMPEG` | Path to ffmpeg for `make film` and `doctor`. |

### `verify`

```sh
./target/release/coyote-vla verify .
```

Recomputes the ledger hash chain, acceptance and rejection counts, trace v2 state digests, trace size from the certified drone count, hardware target/packet consistency, and all artifact SHA-256 bindings. It does not run the ANE.

### `doctor`

```sh
./target/release/coyote-vla doctor .
```

Checks host architecture, policy sources, HWX artifact, witness verification, film fonts, and optional ffmpeg.

## Key handling

The default run creates a fresh 32-byte seed from the operating system CSPRNG. No public key material is used unless you ask for it.

For a persistent external deployment:

```sh
umask 077
openssl rand -hex 32 > /secure/vla-node-seed.hex
chmod 600 /secure/vla-node-seed.hex
./target/release/coyote-vla prove --drones 1024 --key-seed-file /secure/vla-node-seed.hex
```

- The seed file can contain 32 raw bytes or 64 hex characters; leading and trailing whitespace is ignored.
- The seed is read during setup, used to derive up to 65,520 Ed25519 node keys, and is not written to the certificate, ledger, trace, or stdout.
- The certificate records `deployment.key_mode` (`random`, `external`, or `demo`) and `deployment.key_root_sha256`, a SHA-256 over the derived public keys.
- `--demo-keys` selects the public deterministic seed for repeatable tests. Do not use it on real hardware.
- The seed file must be readable only by the service account. The proof engine does not enforce file permissions.

## Scale architecture

The ANE graph is fixed at 96 inputs and 64 outputs. The loop scales by tiling 16-drone squads:

- State: `x[N]`, `y[N]`, `vx[N]`, `vy[N]`, where `N = drones`.
- Squad `s` owns drones `[16*s .. 16*s+16)`.
- Lane offset: `s * 2600` on the Y axis. Lanes are disjoint and each has its own copy of the four-obstacle course.
- Features: 64 shared depth/flow lanes, 16 lane-local drone-state lanes, 16 operator-intent one-hot lanes.
- Per tick: `N / 16` ANE passes, one per squad.
- Frame v2: 16-bit node id, supporting 16..65,520 nodes in 16-drone squads.
- Trace v2 record size: `8 + 4 * (4N + 4N) = 8 + 32N` bytes. At `N = 256`, that is 8,200 bytes per tick and 8,396,824 bytes for 1,024 ticks. At `N = 1,024`, the trace is 33,562,648 bytes (`24 + 1024 * (8 + 32 * 1024)`).
- Measured 1,024-drone proof: 64 squads, zero allocs, zero parity error, p50 5.520 ms, p99 7.222 ms, max 10.954 ms on the development host.

## Hardware output link

`src/hardware.rs` sends one `COYOTE-HW1` packet per squad per tick:

| Field | Size | Meaning |
| --- | --- | --- |
| magic | 8 | `COYOTEHW` |
| version | 2 | `1` (little-endian) |
| flags | 1 | bit 0 set when the tick was committed |
| status | 1 | ledger status code (0 radio, 1 operator, 2..6 rejected/jammed) |
| tick | 4 | control tick |
| squad | 2 | squad index |
| total_squads | 2 | total squads in the run |
| drones_per_squad | 2 | 16 |
| payload_bytes | 2 | 512 |
| payload | 512 | 16 records of 8 i32: x, y, vx, vy, d0, d1, d2, d3 |

- **UDP:** `--hardware udp:HOST:PORT` sends one datagram per squad per tick. The loopback test receives and checks committed and held packets on a real UDP socket. A 256-drone proof sent 16,384 packets with zero errors, zero hot-loop allocations, and zero parity error; a 16-drone proof sent 1,024 packets with the same result.
- **Serial:** `--hardware serial:/dev/PATH` opens the device for writing and writes the same packets. Configure the line rate and raw mode before launch (for example `stty -f /dev/cu.usbmodem1 921600 raw`). A 16-drone serial-file proof wrote 548,864 bytes (1,024 frames of 536 bytes) with zero errors; the serial writer also has a file-backed unit test.
- **Bridge contract:** translate each packet to your autopilot's native protocol. When `flags & 1 == 0`, the tick was rejected or jammed: keep the previous output or hold safe state and do not apply the zero deltas.
- **Failure policy:** a send or write error stops the run and fails the proof.

## Jamming model

`src/mesh.rs` defines three deterministic blackout windows:

| Window (ticks) | Squad hint |
| --- | --- |
| 200..215 | 3 |
| 500..515 | 7 |
| 800..815 | 11 |

Attack ticks are excluded from jamming so the four adversarial classes stay balanced at 93 each. With the default 256-drone run, 27 valid frames fall inside the blackout windows; each is rejected as `Jammed` (status code 6), does not advance the node replay counter, and performs a bit-exact rollback. The proof gate requires at least one jammed frame and `rejected == 372 + jammed`.

## Safety monitor

`src/safety.rs` reviews the full actuator vector before commit:

- Accepts lanes in `[-64, 64]`.
- Rejects the tick if any lane is outside the range.
- Records `safety_checks` and `safety_violations`.
- Runs a startup self-test with one in-range and one out-of-range action.

The proof gate requires the self-test to pass and `safety_violations == 0`.

## Proof gates

`tests/prove_vla_swarm.sh` generates a temporary external key seed and requires:

- At least 256 drones and `squads == drones / 16`.
- `hot_loop_allocs == 0`.
- ANE/GPU/CPU parity max diff `0.000000`, zero mismatches.
- Latency `p50 < 0.5 + 0.25 * squads` ms and `p99 < 1.0 + 0.5 * squads` ms.
- 93 spoofed, 93 replayed, 93 malformed, 93 Yao-garbled, and `jammed > 0`.
- `rollbacks == rejected`.
- Zero obstacle collisions, zero geofence breaches, zero safety violations.
- Certificate v2 with matching SHA-256 values, ledger head, `key_mode: external`, `frame_version: 2`, and `hardware_errors: 0`.
- Offline verifier accepts a clean copy and rejects tampered trace and ledger copies.

`./target/release/coyote-vla prove` also enforces the same latency bounds and `hardware_packets == ticks * squads` when a hardware target is set.

## Release workflow

```sh
cargo fmt --check
cargo clippy --release --all-targets -- -D warnings
cargo test --release
make prove
make verify
make package
```

`make package` creates `dist/coyote-vla-<version>-<target>.tar.gz` with binaries, policy sources, fonts, docs, and `SHA256SUMS`.

`make install` installs binaries under `$PREFIX/bin` and data/docs under `$PREFIX/share/coyote-vla` (default `~/.local`).

## Operational notes

- The ANE runner uses private Apple interfaces (`_ANEClient`, `_ANEModel`, HWX Mach-O loading). It is tested on macOS arm64 with Apple Silicon and may need updates after OS changes.
- The engine opens no listening network port and makes no cloud calls.
- The hot loop is single-threaded and deterministic. Timing fields vary slightly per run; hashes and state digests are deterministic for a given drone count and key seed.
- Keep the source tree trusted. The `.cy` compiler is not a sandbox for untrusted code.
- Before flight: use external node keys, verify your bridge against `COYOTE-HW1`, test on a bench or hardware-in-the-loop setup, and complete an independent safety review.
