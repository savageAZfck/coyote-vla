# Limits and claim boundary

`coyote-vla` is a deterministic proof engine and research artifact. It is not a certified flight controller.

## What the proof shows

- One fixed 64x96 exact-integer policy runs on the Apple Neural Engine through a precompiled HWX Mach-O.
- The ANE result, Metal GPU result, and exact integer CPU result agree over the tested vectors and all 1,024 live ticks.
- The live loop records zero heap allocations with the installed counting allocator.
- A fixed 1,024-tick trajectory has zero obstacle collisions in the built-in simulation.
- 372 crafted bad frames are rejected, and each rejection leaves the state unchanged under the undo check.
- The ledger hash chain, trace state digests, and artifact SHA-256 bindings are internally consistent and tamper-evident.

## What the proof does not show

- **No real drones or radios.** The 16 drones and radio channel are a fixed-step local simulation. No aircraft, actuator, sensor, or radio hardware was tested.
- **No general VLA model.** The policy is a small deterministic linear map over synthetic integer features. It is not a trained multimodal model and does not understand arbitrary language or images.
- **No general safety guarantee.** Zero collisions applies only to the built-in obstacle layout, starting state, intent schedule, and policy. Other inputs or obstacles are untested.
- **Demo keys only.** The 16 Ed25519 node keys come from a public deterministic seed so the proof repeats. They are not secret and must not be used for real deployments.
- **Single-gate Yao-style check.** The ciphertext gate is one fixed CNOT-style check that mirrors `enc_rev` behavior for this proof. It is not a general multi-party Yao protocol or a production privacy system.
- **Self-check, not independent audit.** The proof gate and offline verifier check internal consistency and artifact bindings. They are not formal verification, certification, or a third-party security audit.
- **Apple Silicon only.** The runtime uses private Apple Neural Engine interfaces. Those interfaces are undocumented and may change across macOS releases.
- **Film is a replay.** The video renders captured proof data. It is not a live camera or live hardware feed.

## Tested environment

- Apple M4 MacBook Air, 16 GB unified memory, arm64.
- macOS with the system Apple Neural Engine, IOSurface, Metal, and Foundation frameworks.
- Release build from this repository.

Use real per-node keys, source authentication, rate limits, real sensor and actuator drivers, hardware-in-the-loop tests, and an independent safety review before any real flight use.
