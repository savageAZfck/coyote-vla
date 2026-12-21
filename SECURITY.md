# Security policy

## Scope

`coyote-vla` is a local, offline proof engine. It opens no network listener, sends no telemetry, and makes no cloud calls.

The security-relevant parts are:

- the 160-byte operator/radio frame parser and signature/replay/Yao checks in `src/vr_operator.rs`;
- the reversible state update and hash-chained ledger in `src/swarm_loop.rs`;
- the offline certificate and artifact verifier in `src/witness.rs`;
- the local `.cy` parser and compiler in `vendor/coyote`.

## Important limits

- The 16 Ed25519 node keys are derived from a public deterministic seed. They provide repeatable proof behavior only. They are not secret and do not protect a real deployment.
- The Yao-style gate is a single fixed construction, not a general cryptographic proof system.
- The verifier checks internal consistency and SHA-256 bindings. It is not an independent audit or formal verification.
- The `.cy` compiler is not a sandbox for untrusted code. Run `coyote-vla prove` only on source you trust.
- The film renderer invokes `ffmpeg` from `FFMPEG` or `PATH`. Keep `PATH` and `FFMPEG` trusted.

## Reporting

Please use GitHub's private vulnerability reporting for this repository, or contact the repository owner directly. Do not open a public issue for a live vulnerability.

Include the affected file, a short reproduction, and the impact. Do not include secrets or private keys.

## Supported versions

Only the current `main` branch is supported.
