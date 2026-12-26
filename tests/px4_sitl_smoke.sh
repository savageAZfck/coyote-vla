#!/usr/bin/env bash
# PX4 SITL UDP smoke test: runs coyote-vla MAVLink output against a local UDP
# endpoint and decodes HEARTBEAT and SET_ATTITUDE_TARGET frames.
set -euo pipefail

cd "$(dirname "$0")/.."

[ -x target/release/coyote-vla ] || cargo build --release --bin coyote-vla

cargo test --release --test px4_sitl_smoke -- --ignored --nocapture
