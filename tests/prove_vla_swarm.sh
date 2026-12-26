#!/usr/bin/env bash
# Fail-closed end-to-end verification gate for coyote-vla.
set -euo pipefail

cd "$(dirname "$0")/.."

BIN=./target/release/coyote-vla
CERT=witness/vla_certificate.json
LEDGER=witness/vla_flight_ledger.jsonl
TRACE=witness/vla_trace.bin

fail() {
  echo "PROVE GATE FAILED: $*" >&2
  exit 1
}

[ -x "$BIN" ] || fail "missing $BIN (run make build)"
[ -f cy/vla_policy.cy ] || fail "missing cy/vla_policy.cy"

LOG=$(mktemp)
VLOG=$(mktemp)
TMP=$(mktemp -d)
SEED=$(mktemp)
trap 'rm -rf "$TMP" "$LOG" "$VLOG" "$SEED"' EXIT
umask 077
head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$SEED"
chmod 600 "$SEED"

"$BIN" prove --key-seed-file "$SEED" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || fail "coyote-vla prove exited $rc"

field() {
  awk -v key="$1" '/^COYOTE_VLA_PROOF /{for(i=1;i<=NF;i++) if($i ~ ("^" key "=")){sub(key "=","",$i); print $i; exit}}' "$LOG"
}

DRONES=$(field drones)
SQUADS=$(field squads)
REJ=$(field rejected)
JAMMED=$(field jammed)
ROLLBACKS=$(field rollbacks)
P50=$(field p50_ms)
P99=$(field p99_ms)
[ -n "$DRONES" ] && [ -n "$SQUADS" ] && [ -n "$REJ" ] && [ -n "$JAMMED" ] || fail "missing proof fields"
[ "$DRONES" -ge 256 ] || fail "production gate needs at least 256 drones, got $DRONES"
[ "$SQUADS" -eq $((DRONES / 16)) ] || fail "squad count $SQUADS does not match drone count $DRONES"
[ "$JAMMED" -gt 0 ] || fail "jamming model did not exercise any frames"
[ "$REJ" -eq $((372 + JAMMED)) ] || fail "rejected=$REJ does not equal 372 attacks + $JAMMED jammed"
[ "$ROLLBACKS" -eq "$REJ" ] || fail "rollbacks=$ROLLBACKS does not equal rejected=$REJ"

# 1. Zero heap allocations in the live loop.
grep -q 'COYOTE_VLA_PROOF .*hot_loop_allocs=0 ' "$LOG" || fail "hot_loop_allocs != 0"

# 2. Three-plane bit-exact parity.
grep -q 'COYOTE_VLA_POLICY .*ane_hwx_macho=1' "$LOG" || fail "HWX Mach-O was not emitted"
grep -q 'COYOTE_VLA_PARITY .*mismatches=0 .*ane_hwx_vs_metal_vs_cpu_max_abs_diff=0.000000 .*ane_vs_cpu_live_max_abs_diff=0.000000' "$LOG" \
  || fail "three-plane parity max|delta| != 0"
grep -q 'COYOTE_VLA_PROOF .*parity_max_abs_diff=0.000000 ' "$LOG" || fail "live parity max|delta| != 0"

# 3. Deterministic latency scaled to the squad count.
[ -n "$P50" ] && [ -n "$P99" ] || fail "missing latency figures"
awk -v p50="$P50" -v p99="$P99" -v sq="$SQUADS" 'BEGIN { if (!((p50 + 0) < (0.5 + 0.25 * sq) && (p99 + 0) < (1.0 + 0.50 * sq))) exit 1 }' \
  || fail "latency gate: p50=$P50 ms p99=$P99 ms for $SQUADS squads"

# 4. Adversarial VR/radio attack gate plus jamming taxonomy.
grep -q "COYOTE_VLA_REJECTIONS spoofed=93 replayed=93 malformed=93 yao_garbled=93 jammed=$JAMMED total=$REJ" "$LOG" \
  || fail "rejection taxonomy is not 93/93/93/93 + $JAMMED jammed"
grep -q "COYOTE_VLA_PROOF .*rejected=$REJ jammed=$JAMMED rollbacks=$REJ xor_diff=0 obstacle_collisions=0 geofence_breaches=0 safety_violations=0 mesh_verified=true ledger_verified=true ledger_entries=1024 " "$LOG" \
  || fail "jamming / rollback / collision / geofence / safety / ledger gate failed"

# 5. Certificate, witness artifacts, and exact SHA-256 bindings.
[ -s "$CERT" ] || fail "missing $CERT"
[ -s "$LEDGER" ] || fail "missing $LEDGER"
[ -s "$TRACE" ] || fail "missing $TRACE"
[ "$(wc -l < "$LEDGER" | tr -d ' ')" = "1024" ] || fail "ledger does not have 1,024 entries"
TRACE_SIZE=$(awk -v d="$DRONES" 'BEGIN { print 24 + 1024 * (8 + 32 * d) }')
[ "$(wc -c < "$TRACE" | tr -d ' ')" = "$TRACE_SIZE" ] || fail "trace size mismatch"
grep -q '"schema": "coyote-vla-certificate-v2"' "$CERT" || fail "certificate schema is not v2"
grep -q '"verdict": "pass"' "$CERT" || fail "certificate verdict is not pass"
grep -q "\"drones\": $DRONES" "$CERT" || fail "certificate drone count mismatch"
grep -q "\"squads\": $SQUADS" "$CERT" || fail "certificate squad count mismatch"
grep -q '"hot_loop_allocs": 0' "$CERT" || fail "certificate alloc proof missing"
grep -q "\"rejected_packets\": $REJ" "$CERT" || fail "certificate rejection proof missing"
grep -q "\"jammed_packets\": $JAMMED" "$CERT" || fail "certificate jamming proof missing"
grep -q "\"rollbacks\": $REJ" "$CERT" || fail "certificate rollback proof missing"
grep -q '"xor_diff": 0' "$CERT" || fail "certificate xor proof missing"
grep -q '"obstacle_collisions": 0' "$CERT" || fail "certificate collision proof missing"
grep -q '"geofence_breaches": 0' "$CERT" || fail "certificate geofence proof missing"
grep -q '"safety_violations": 0' "$CERT" || fail "certificate safety proof missing"
grep -q '"safety_selftest": true' "$CERT" || fail "certificate safety self-test missing"
grep -q '"mesh_verified": true' "$CERT" || fail "certificate mesh proof missing"
grep -q '"ledger_verified": true' "$CERT" || fail "certificate ledger proof missing"
grep -q '"rejected_attacks": 372' "$CERT" || fail "certificate attack total missing"
grep -q '"trace_format": "v2"' "$CERT" || fail "certificate trace format missing"
grep -q '"key_mode": "external"' "$CERT" || fail "certificate key mode is not external"
grep -q '"frame_version": 2' "$CERT" || fail "certificate frame version missing"
grep -q '"hardware_errors": 0' "$CERT" || fail "certificate hardware errors present"
grep -q '"hardware_packets": 0' "$CERT" || fail "certificate unexpected hardware packets"
grep -q '"hardware_frames": 0' "$CERT" || fail "certificate unexpected hardware frames"
grep -q '"hardware_suppressed": 0' "$CERT" || fail "certificate unexpected suppressed hardware output"
grep -q '"hardware_target": "none"' "$CERT" || fail "certificate hardware target missing"
grep -q 'COYOTE_VLA_HARDWARE target=none packets=0 frames=0 suppressed=0 errors=0' "$LOG" || fail "hardware line missing"

CY_SHA=$(shasum -a 256 cy/vla_policy.cy | awk '{print $1}')
WEIGHTS_SHA=$(shasum -a 256 cy/vla_policy_weights.safetensors | awk '{print $1}')
HWX_SHA=$(shasum -a 256 build/hwx/policy_ane.macho | awk '{print $1}')
LEDGER_SHA=$(shasum -a 256 "$LEDGER" | awk '{print $1}')
TRACE_SHA=$(shasum -a 256 "$TRACE" | awk '{print $1}')
grep -q "\"cy_source_sha256\": \"$CY_SHA\"" "$CERT" || fail "certificate .cy SHA-256 mismatch"
grep -q "\"weights_sha256\": \"$WEIGHTS_SHA\"" "$CERT" || fail "certificate weights SHA-256 mismatch"
grep -q "\"hwx_binary_sha256\": \"$HWX_SHA\"" "$CERT" || fail "certificate HWX SHA-256 mismatch"
grep -q '"hwx_binary_bytes": 65536' "$CERT" || fail "certificate HWX size mismatch"
grep -q "\"ledger_sha256\": \"$LEDGER_SHA\"" "$CERT" || fail "certificate ledger SHA-256 mismatch"
grep -q "\"trace_sha256\": \"$TRACE_SHA\"" "$CERT" || fail "certificate trace SHA-256 mismatch"

# 6. Independent offline verifier, including tamper rejection.
"$BIN" verify . > "$VLOG" 2>&1 || fail "offline witness verifier rejected the artifacts"
grep -q '^COYOTE_VLA_VERIFY verdict=pass ' "$VLOG" || fail "offline verifier did not report pass"

mkdir -p "$TMP/cy" "$TMP/build/hwx" "$TMP/witness"
cp cy/vla_policy.cy cy/vla_policy_weights.safetensors "$TMP/cy/"
cp build/hwx/policy_ane.macho "$TMP/build/hwx/"
cp "$CERT" "$LEDGER" "$TRACE" "$TMP/witness/"
"$BIN" verify "$TMP" > /dev/null 2>&1 || fail "clean witness copy did not verify"

printf '\377' | dd of="$TMP/witness/vla_trace.bin" bs=1 seek=100 conv=notrunc 2>/dev/null
if "$BIN" verify "$TMP" > /dev/null 2>&1; then
  fail "tampered trace passed verification"
fi
cp "$TRACE" "$TMP/witness/vla_trace.bin"

printf '\n' >> "$TMP/witness/vla_flight_ledger.jsonl"
if "$BIN" verify "$TMP" > /dev/null 2>&1; then
  fail "tampered ledger passed verification"
fi

echo "ALL COYOTE-VLA PROOFS PASSED"
