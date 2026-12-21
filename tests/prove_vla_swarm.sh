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
trap 'rm -rf "$TMP" "$LOG" "$VLOG"' EXIT

"$BIN" prove 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || fail "coyote-vla prove exited $rc"

# 1. Zero heap allocations in the live loop.
grep -q 'COYOTE_VLA_PROOF .*hot_loop_allocs=0 ' "$LOG" || fail "hot_loop_allocs != 0"

# 2. Three-plane bit-exact parity.
grep -q 'COYOTE_VLA_POLICY .*ane_hwx_macho=1' "$LOG" || fail "HWX Mach-O was not emitted"
grep -q 'COYOTE_VLA_PARITY .*mismatches=0 .*ane_hwx_vs_metal_vs_cpu_max_abs_diff=0.000000 .*ane_vs_cpu_live_max_abs_diff=0.000000' "$LOG" \
  || fail "three-plane parity max|delta| != 0"
grep -q 'COYOTE_VLA_PROOF .*parity_max_abs_diff=0.000000 ' "$LOG" || fail "live parity max|delta| != 0"

# 3. Deterministic sub-millisecond latency.
P50=$(awk '/^COYOTE_VLA_PROOF /{for(i=1;i<=NF;i++) if($i ~ /^p50_ms=/){sub("p50_ms=","",$i); print $i; exit}}' "$LOG")
P99=$(awk '/^COYOTE_VLA_PROOF /{for(i=1;i<=NF;i++) if($i ~ /^p99_ms=/){sub("p99_ms=","",$i); print $i; exit}}' "$LOG")
[ -n "$P50" ] && [ -n "$P99" ] || fail "missing latency figures"
awk -v p50="$P50" -v p99="$P99" 'BEGIN { if (!((p50 + 0) < 0.50 && (p99 + 0) < 1.00)) exit 1 }' \
  || fail "latency gate: p50=$P50 ms p99=$P99 ms"

# 4. Adversarial VR/radio attack gate.
grep -q 'COYOTE_VLA_REJECTIONS spoofed=93 replayed=93 malformed=93 yao_garbled=93 total=372' "$LOG" \
  || fail "rejection taxonomy is not 93/93/93/93"
grep -q 'COYOTE_VLA_PROOF .*rejected=372 rollbacks=372 xor_diff=0 obstacle_collisions=0 .*ledger_verified=true ledger_entries=1024 ' "$LOG" \
  || fail "attack / rollback / collision / ledger gate failed"

# 5. Certificate, witness artifacts, and exact SHA-256 bindings.
[ -s "$CERT" ] || fail "missing $CERT"
[ -s "$LEDGER" ] || fail "missing $LEDGER"
[ -s "$TRACE" ] || fail "missing $TRACE"
[ "$(wc -l < "$LEDGER" | tr -d ' ')" = "1024" ] || fail "ledger does not have 1,024 entries"
[ "$(wc -c < "$TRACE" | tr -d ' ')" = "532504" ] || fail "trace size mismatch"
grep -q '"verdict": "pass"' "$CERT" || fail "certificate verdict is not pass"
grep -q '"hot_loop_allocs": 0' "$CERT" || fail "certificate alloc proof missing"
grep -q '"rejected_packets": 372' "$CERT" || fail "certificate rejection proof missing"
grep -q '"xor_diff": 0' "$CERT" || fail "certificate xor proof missing"
grep -q '"obstacle_collisions": 0' "$CERT" || fail "certificate collision proof missing"
grep -q '"ledger_verified": true' "$CERT" || fail "certificate ledger proof missing"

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
