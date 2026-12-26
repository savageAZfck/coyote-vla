#!/usr/bin/env bash
# PX4 SITL UDP smoke test.
#
# Default mode (no PX4 required): binds a local UDP endpoint, runs
# coyote-vla MAVLink output, and decodes HEARTBEAT and SET_ATTITUDE_TARGET
# frames over UDP.
#
# --launch mode: finds a PX4 SITL binary, starts a headless SIH SITL instance,
# forwards the validated frames to its offboard MAVLink port, and confirms
# through PX4 that the GCS heartbeat and SET_ATTITUDE_TARGET frames arrived.
# Exits with a clear error when PX4 is not installed.
set -euo pipefail

cd "$(dirname "$0")/.."

usage() {
    echo "usage: $0 [--launch|--capture]" >&2
    echo "  default / --capture: local UDP capture mode (no PX4 needed)" >&2
    echo "  --launch:            start PX4 SITL and confirm frames reach it" >&2
}

launch=0
for arg in "$@"; do
    case "$arg" in
        --launch) launch=1 ;;
        --capture) launch=0 ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "unknown argument: $arg" >&2
            usage
            exit 2
            ;;
    esac
done
if [ "${PX4_SITL_LAUNCH:-0}" = "1" ]; then
    launch=1
fi

find_px4_sitl() {
    if [ -n "${PX4_SITL_BIN:-}" ]; then
        if [ -x "$PX4_SITL_BIN" ]; then
            printf '%s\n' "$PX4_SITL_BIN"
            return 0
        fi
        echo "PX4 SITL launch mode: PX4_SITL_BIN is not executable: $PX4_SITL_BIN" >&2
        return 1
    fi

    local candidates=()
    if [ -n "${PX4_DIR:-}" ]; then
        candidates+=("$PX4_DIR/build/px4_sitl_default/bin/px4")
        candidates+=("$PX4_DIR/build/px4_sitl_sih/bin/px4")
    fi
    candidates+=("$HOME/PX4-Autopilot/build/px4_sitl_default/bin/px4")
    candidates+=("$HOME/PX4-Autopilot/build/px4_sitl_sih/bin/px4")

    local candidate
    for candidate in "${candidates[@]}"; do
        if [ -x "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done

    if command -v px4 >/dev/null 2>&1; then
        command -v px4
        return 0
    fi

    echo "PX4 SITL launch mode: PX4 is not installed or was not found." >&2
    echo "Build PX4-Autopilot SITL (for example: make px4_sitl_sih sihsim_quadx)" >&2
    echo "or set PX4_SITL_BIN=/path/to/PX4-Autopilot/build/px4_sitl_default/bin/px4." >&2
    return 1
}

px4_bin=""
px4_bin_dir=""
mavlink_client=""
listener_client=""
px4_pid=""
px4_log=""
smoke_tmp=""

cleanup() {
    if [ -n "$px4_pid" ] && kill -0 "$px4_pid" 2>/dev/null; then
        kill "$px4_pid" 2>/dev/null || true
        wait "$px4_pid" 2>/dev/null || true
    fi
    if [ -n "$smoke_tmp" ]; then
        rm -rf "$smoke_tmp"
    fi
}
trap cleanup EXIT INT TERM

if [ "$launch" -eq 1 ]; then
    px4_bin="$(find_px4_sitl)"
    px4_bin_dir="$(cd "$(dirname "$px4_bin")" && pwd)"
    mavlink_client="$px4_bin_dir/px4-mavlink"
    listener_client="$px4_bin_dir/px4-listener"
    if [ ! -x "$mavlink_client" ] || [ ! -x "$listener_client" ]; then
        echo "PX4 SITL launch mode: PX4 client tools are missing beside $px4_bin." >&2
        echo "Expected executable symlinks px4-mavlink and px4-listener." >&2
        echo "Rebuild PX4 SITL (for example: make px4_sitl_sih sihsim_quadx)." >&2
        exit 1
    fi
fi

[ -x target/release/coyote-vla ] || cargo build --release --bin coyote-vla

px4_status_text() {
    "$mavlink_client" status 2>&1 || true
}

start_px4_sitl() {
    smoke_tmp="$(mktemp -d "${TMPDIR:-/tmp}/coyote-vla-px4-sitl.XXXXXX")"
    px4_log="$smoke_tmp/px4.log"

    local build_dir rootfs work_dir
    build_dir="$(cd "$px4_bin_dir/.." && pwd)"
    rootfs="$build_dir/etc"

    if [ -f "$rootfs/init.d-posix/rcS" ]; then
        work_dir="$build_dir/rootfs"
        mkdir -p "$work_dir"
        (
            cd "$work_dir" || exit 1
            unset PX4_SYS_AUTOSTART PX4_SIMULATOR
            PX4_SIM_MODEL=none exec "$px4_bin" "$rootfs" -s etc/init.d-posix/rcS -d
        ) >"$px4_log" 2>&1 &
    else
        (
            cd "$px4_bin_dir" || exit 1
            unset PX4_SYS_AUTOSTART PX4_SIMULATOR
            PX4_SIM_MODEL=none exec "$px4_bin" -d
        ) >"$px4_log" 2>&1 &
    fi
    px4_pid=$!
}

wait_for_px4_ready() {
    local deadline=$((SECONDS + 60))
    local status_out=""
    while [ "$SECONDS" -lt "$deadline" ]; do
        if ! kill -0 "$px4_pid" 2>/dev/null; then
            echo "PX4 SITL exited before its offboard MAVLink link became ready." >&2
            tail -n 60 "$px4_log" >&2 || true
            return 1
        fi
        status_out="$(px4_status_text)"
        if printf '%s\n' "$status_out" | grep -Fq "mode: Onboard" &&
            printf '%s\n' "$status_out" | grep -Fq "UDP (14580, remote port: 14540)"; then
            return 0
        fi
        sleep 1
    done
    echo "PX4 SITL did not open MAVLink offboard port 14580 within 60 seconds." >&2
    tail -n 60 "$px4_log" >&2 || true
    return 1
}

confirm_px4_received_frames() {
    local deadline status_out
    deadline=$((SECONDS + 5))
    status_out=""
    while [ "$SECONDS" -lt "$deadline" ]; do
        if ! kill -0 "$px4_pid" 2>/dev/null; then
            echo "PX4 SITL exited before confirming the heartbeat." >&2
            tail -n 60 "$px4_log" >&2 || true
            return 1
        fi
        status_out="$(px4_status_text)"
        if printf '%s\n' "$status_out" | grep -Fq "GCS heartbeat valid"; then
            break
        fi
        sleep 1
    done
    if ! printf '%s\n' "$status_out" | grep -Fq "GCS heartbeat valid"; then
        echo "PX4 SITL did not report 'GCS heartbeat valid' from coyote-vla." >&2
        printf '%s\n' "$status_out" >&2
        tail -n 60 "$px4_log" >&2 || true
        return 1
    fi
    echo "PX4 SITL confirmed coyote-vla GCS HEARTBEAT (GCS heartbeat valid)."

    local listener_out=""
    deadline=$((SECONDS + 5))
    while [ "$SECONDS" -lt "$deadline" ]; do
        if ! kill -0 "$px4_pid" 2>/dev/null; then
            echo "PX4 SITL exited before confirming SET_ATTITUDE_TARGET." >&2
            tail -n 60 "$px4_log" >&2 || true
            return 1
        fi
        listener_out="$("$listener_client" offboard_control_mode -n 1 2>&1 || true)"
        if printf '%s\n' "$listener_out" | grep -Fq "body_rate" &&
            ! printf '%s\n' "$listener_out" | grep -Eq "never published|Giving up|Waited for|not running"; then
            break
        fi
        sleep 1
    done
    if ! printf '%s\n' "$listener_out" | grep -Fq "body_rate" ||
        printf '%s\n' "$listener_out" | grep -Eq "never published|Giving up|Waited for|not running"; then
        echo "PX4 SITL did not publish offboard_control_mode from coyote-vla SET_ATTITUDE_TARGET frames." >&2
        printf '%s\n' "$listener_out" >&2
        tail -n 60 "$px4_log" >&2 || true
        return 1
    fi
    echo "PX4 SITL confirmed coyote-vla SET_ATTITUDE_TARGET (offboard_control_mode body_rate)."
}

if [ "$launch" -eq 1 ]; then
    start_px4_sitl
    wait_for_px4_ready
    export PX4_SITL_UDP="127.0.0.1:14580"
    cargo test --release --test px4_sitl_smoke -- --ignored --nocapture
    confirm_px4_received_frames
    echo "PX4 SITL launch smoke passed: heartbeat and SET_ATTITUDE_TARGET reached PX4 SITL."
else
    cargo test --release --test px4_sitl_smoke -- --ignored --nocapture
fi
