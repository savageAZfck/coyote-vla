# Security policy

## Scope

`coyote-vla` is a local control engine. It opens no listening network socket and makes no cloud calls. Its hardware output link sends UDP datagrams or writes to a serial device.

The security-relevant parts are:

- the 160-byte operator/radio frame v2 parser and signature/replay/Yao checks in `src/vr_operator.rs`;
- external, random, and demo key handling and run validation in `src/config.rs`;
- the jamming model in `src/mesh.rs`, and the safety and geofence checks in `src/safety.rs` and `src/geofence.rs`;
- the reversible state update and hash-chained ledger in `src/swarm_loop.rs`;
- the hardware output link in `src/hardware.rs`;
- the offline certificate, ledger, and trace v2 verifier in `src/witness.rs`;
- the local `.cy` parser and compiler in `vendor/coyote`.

## Key material

- With no key option, the engine generates a fresh 32-byte seed from the operating system CSPRNG for that run. This is the default (`key_mode: random`). The seed is held in memory, derives the node keys, and is not written to any artifact.
- `--key-seed-file` or `COYOTE_VLA_KEY_SEED_FILE` loads a 32-byte raw or 64-hex-character root seed, then derives up to 65,520 Ed25519 node keys (`key_mode: external`).
- `--demo-keys` selects the public deterministic demo seed (`key_mode: demo`). Use it only for repeatable tests. Never use demo keys on real hardware.
- The certificate records only `key_mode` and `key_root_sha256`. The seed and derived private keys are never written to the certificate, ledger, trace, or console output.
- Protect a key-seed file with restrictive permissions (for example mode 0600) and pass it only to a trusted process. The engine reads it during setup and does not enforce file permissions.
- Frame v2 uses a 16-bit node id, so one link supports 16..65,520 nodes in 16-drone squads.

## Hardware output link

- `--hardware udp:HOST:PORT` sends one `COYOTE-HW1` datagram per squad per tick.
- `--hardware serial:/dev/PATH` writes the same 536-byte packets to a serial device. Configure the line rate and raw mode before launch (for example with `stty`).
- `--hardware mavlink:udp:HOST:PORT` sends standard MAVLink v2 frames: a GCS `HEARTBEAT` at tick 0 and every 100 ticks, plus one `SET_ATTITUDE_TARGET` per drone per tick.
- `--hardware mavlink:serial:/dev/PATH` writes the same MAVLink v2 frame stream to a serial device. Aliases `mavlink-udp:` and `mavlink-serial:` are accepted.
- Rejected or jammed ticks send held state with zero actuator deltas in `COYOTE-HW1`. In MAVLink mode they send no `SET_ATTITUDE_TARGET` actuator commands and keep only the periodic GCS heartbeat. The autopilot must hold its last setpoint or use its own offboard timeout and failsafe. The certificate counts suppressed squad ticks in `hardware_suppressed`. The frames are not signed by MAVLink 2 message signing.
- UDP is unencrypted and unauthenticated. Send it only over a trusted local link or tunnel. Secure the serial device path.
- A failed hardware write or send stops the run and marks the proof failed (`hardware_errors > 0`, exit code 1).
- `make px4-smoke` uses `--demo-keys` only in a temporary root and sends to localhost; never use demo keys on real hardware. `make px4-sitl-smoke` launches a local PX4 SIH SITL process, forwards only the validated UDP frames to `127.0.0.1:14580`, and checks PX4's own `mavlink status` and `offboard_control_mode` topic. It is a smoke test, not a flight or arming test. Stop other local PX4 or GCS processes before running it on the default offboard ports.

## Jamming and fail-closed behavior

- Jammed frames are rejected as status code 6 without advancing the node replay counter.
- Every rejected or jammed tick performs a forward update and bit-exact inverse; the proof requires `xor_diff == 0`.
- Jammed and rejected frames never contribute to committed actuator output.
- `src/safety.rs` blocks any actuator lane outside `[-64, 64]`.
- The proof checks the geofence and obstacle margins after every committed tick.

## Important limits

- The Yao-style gate is a single fixed construction, not a general cryptographic proof system.
- The jamming model is a deterministic schedule, not measured RF or hardware behavior.
- The verifier checks internal consistency and SHA-256 bindings. It is not an independent audit or formal verification.
- The `.cy` compiler is not a sandbox for untrusted code. Run `coyote-vla prove` only on source you trust.
- The film renderer invokes `ffmpeg` from `FFMPEG` or `PATH`. Keep `PATH` and `FFMPEG` trusted.

## Reporting

Please use GitHub's private vulnerability reporting for this repository, or contact the repository owner directly. Do not open a public issue for a live vulnerability.

Include the affected file, a short reproduction, and the impact. Do not include secrets or private keys.

## Supported versions

Only the current `main` branch is supported.
