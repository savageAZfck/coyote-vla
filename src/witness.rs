//! witness.rs — offline verifier for the coyote-vla proof certificate,
//! hash-chained flight ledger, and binary trace.
//!
//! This checks internal consistency and artifact bindings. It does not
//! re-run the Apple Neural Engine or replace an independent audit.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;

const TICKS: usize = 1024;
const DRONES: usize = 16;
const STATE_WORDS: usize = 64;
const TRACE_RECORD_SIZE: usize = 520;
const TRACE_BYTES: usize = 24 + TICKS * TRACE_RECORD_SIZE;

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex_encode(&h.finalize())
}

fn parse_hex32(s: &str) -> Result<[u8; 32], String> {
    if s.len() != 64 {
        return Err(format!("expected 64 hex chars, got {}", s.len()));
    }
    let mut out = [0u8; 32];
    let bytes = s.as_bytes();
    for i in 0..32 {
        let hi = (bytes[2 * i] as char)
            .to_digit(16)
            .ok_or_else(|| format!("bad hex in {s}"))?;
        let lo = (bytes[2 * i + 1] as char)
            .to_digit(16)
            .ok_or_else(|| format!("bad hex in {s}"))?;
        out[i] = ((hi << 4) | lo) as u8;
    }
    Ok(out)
}

fn safe_rel(path: &str) -> Result<&str, String> {
    let p = Path::new(path);
    if p.is_absolute() || path.contains("..") {
        return Err(format!("certificate path is not relative and safe: {path}"));
    }
    Ok(path)
}

fn read_bytes(root: &Path, rel: &str) -> Result<Vec<u8>, String> {
    let rel = safe_rel(rel)?;
    let path = root.join(rel);
    std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))
}

fn read_text(root: &Path, rel: &str) -> Result<String, String> {
    let bytes = read_bytes(root, rel)?;
    String::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 in {rel}: {e}"))
}

fn need_str<'a>(obj: &'a Value, key: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("certificate is missing string field {key}"))
}

fn need_u64(obj: &Value, key: &str) -> Result<u64, String> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("certificate is missing integer field {key}"))
}

fn need_i64(obj: &Value, key: &str) -> Result<i64, String> {
    obj.get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| format!("certificate is missing signed integer field {key}"))
}

fn need_f64(obj: &Value, key: &str) -> Result<f64, String> {
    obj.get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("certificate is missing number field {key}"))
}

fn need_bool(obj: &Value, key: &str) -> Result<bool, String> {
    obj.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| format!("certificate is missing boolean field {key}"))
}

fn rd_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn rd_i32(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Verify the witness artifacts under `root` and return a one-line summary.
pub fn verify(root: &Path) -> Result<String, String> {
    let cert_text = read_text(root, "witness/vla_certificate.json")?;
    let cert: Value =
        serde_json::from_str(&cert_text).map_err(|e| format!("parse certificate: {e}"))?;
    if need_str(&cert, "schema")? != "coyote-vla-certificate-v1" {
        return Err("certificate schema is not coyote-vla-certificate-v1".into());
    }
    if need_str(&cert, "engine")? != "coyote-vla" {
        return Err("certificate engine is not coyote-vla".into());
    }
    if need_str(&cert, "verdict")? != "pass" {
        return Err("certificate verdict is not pass".into());
    }

    let proofs = cert
        .get("proofs")
        .ok_or("certificate is missing proofs section")?;
    let source = cert
        .get("source")
        .ok_or("certificate is missing source section")?;
    let rejections = cert
        .get("rejections")
        .ok_or("certificate is missing rejections section")?;

    if need_u64(proofs, "ticks")? != TICKS as u64 {
        return Err("certificate tick count is not 1,024".into());
    }
    if need_u64(proofs, "drones")? != DRONES as u64 {
        return Err("certificate drone count is not 16".into());
    }
    if need_u64(proofs, "hot_loop_allocs")? != 0 {
        return Err("certificate hot-loop allocation count is not 0".into());
    }
    if need_u64(proofs, "three_plane_mismatches")? != 0 {
        return Err("certificate three-plane mismatch count is not 0".into());
    }
    if need_u64(proofs, "three_plane_vectors")? == 0 {
        return Err("certificate records no three-plane parity vectors".into());
    }
    if need_f64(proofs, "ane_hwx_vs_metal_vs_cpu_max_abs_diff")? != 0.0 {
        return Err("certificate three-plane max diff is not 0".into());
    }
    if need_f64(proofs, "ane_vs_cpu_live_max_abs_diff")? != 0.0 {
        return Err("certificate live ANE-vs-CPU max diff is not 0".into());
    }
    let rejected = need_u64(proofs, "rejected_packets")?;
    let rollbacks = need_u64(proofs, "rollbacks")?;
    if rejected != 372 || rollbacks != 372 {
        return Err(format!(
            "certificate rejection/rollback counts are not 372/372: {rejected}/{rollbacks}"
        ));
    }
    if need_i64(proofs, "xor_diff")? != 0 {
        return Err("certificate rollback xor_diff is not 0".into());
    }
    if need_u64(proofs, "obstacle_collisions")? != 0 {
        return Err("certificate obstacle collision count is not 0".into());
    }
    if need_u64(proofs, "ledger_entries")? != TICKS as u64 {
        return Err("certificate ledger entry count is not 1,024".into());
    }
    if !need_bool(proofs, "ledger_verified")? {
        return Err("certificate ledger_verified is not true".into());
    }
    if need_u64(rejections, "total")? != 372 {
        return Err("certificate rejection total is not 372".into());
    }
    for key in ["spoofed", "replayed", "malformed", "yao_garbled"] {
        if need_u64(rejections, key)? != 93 {
            return Err(format!("certificate rejection count {key} is not 93"));
        }
    }
    let accepted_operator = need_u64(proofs, "accepted_operator")?;
    let accepted_radio = need_u64(proofs, "accepted_radio")?;
    if accepted_operator + accepted_radio + rejected != TICKS as u64 {
        return Err("certificate accepted + rejected ticks do not equal 1,024".into());
    }

    let ledger_sha_expected = need_str(proofs, "ledger_sha256")?;
    let ledger_head_expected = need_str(proofs, "ledger_head_sha256")?;
    let trace_sha_expected = need_str(proofs, "trace_sha256")?;
    let ledger_text = read_text(root, "witness/vla_flight_ledger.jsonl")?;
    if sha256_hex(ledger_text.as_bytes()) != ledger_sha_expected {
        return Err("ledger file SHA-256 does not match the certificate".into());
    }

    let mut rows: Vec<(u8, u8, u8, [u8; 32])> = Vec::with_capacity(TICKS);
    let mut prev = [0u8; 32];
    for (tick, line) in ledger_text.lines().enumerate() {
        if line.trim().is_empty() {
            return Err(format!("ledger line {} is empty", tick + 1));
        }
        let v: Value = serde_json::from_str(line)
            .map_err(|e| format!("parse ledger line {}: {e}", tick + 1))?;
        if need_u64(&v, "tick")? != tick as u64 {
            return Err(format!("ledger tick mismatch at line {}", tick + 1));
        }
        let status = need_u64(&v, "status")? as u8;
        let kind = need_u64(&v, "kind")? as u8;
        let intent = need_u64(&v, "intent")? as u8;
        let e_prev = parse_hex32(need_str(&v, "prev")?)?;
        let e_state = parse_hex32(need_str(&v, "state")?)?;
        let e_hash = parse_hex32(need_str(&v, "hash")?)?;
        if e_prev != prev {
            return Err(format!("ledger prev hash mismatch at tick {tick}"));
        }
        let mut hc = Sha256::new();
        hc.update(e_prev);
        hc.update((tick as u32).to_le_bytes());
        hc.update([status, kind, intent]);
        hc.update(e_state);
        let mut calc_hash = [0u8; 32];
        calc_hash.copy_from_slice(&hc.finalize());
        if calc_hash != e_hash {
            return Err(format!("ledger entry hash mismatch at tick {tick}"));
        }
        prev = e_hash;
        rows.push((status, kind, intent, e_state));
    }
    if rows.len() != TICKS {
        return Err(format!("ledger has {} entries, expected 1,024", rows.len()));
    }
    if hex_encode(&prev) != ledger_head_expected {
        return Err("ledger head does not match the certificate".into());
    }

    let trace = read_bytes(root, "witness/vla_trace.bin")?;
    if trace.len() != TRACE_BYTES {
        return Err(format!(
            "trace is {} bytes, expected {TRACE_BYTES}",
            trace.len()
        ));
    }
    if &trace[0..8] != b"VLATR1\0\0" {
        return Err("trace magic is invalid".into());
    }
    if rd_u32(&trace, 8) != 1 || rd_u32(&trace, 12) != TICKS as u32 {
        return Err("trace header version or tick count is invalid".into());
    }
    if rd_u32(&trace, 16) as usize != TRACE_RECORD_SIZE {
        return Err("trace record size is invalid".into());
    }
    for tick in 0..TICKS {
        let off = 24 + tick * TRACE_RECORD_SIZE;
        let status = rd_u32(&trace, off) as u8;
        let kind = trace[off + 4];
        let intent = trace[off + 5];
        let (l_status, l_kind, l_intent, l_state) = rows[tick];
        if (status, kind, intent) != (l_status, l_kind, l_intent) {
            return Err(format!(
                "trace header fields mismatch ledger at tick {tick}"
            ));
        }
        let mut hsd = Sha256::new();
        for k in 0..STATE_WORDS {
            hsd.update((rd_i32(&trace, off + 8 + k * 4) as i64).to_le_bytes());
        }
        for j in 0..64usize {
            hsd.update(rd_i32(&trace, off + 264 + j * 4).to_le_bytes());
        }
        let mut state_digest = [0u8; 32];
        state_digest.copy_from_slice(&hsd.finalize());
        if state_digest != l_state {
            return Err(format!("trace state digest mismatch ledger at tick {tick}"));
        }
    }
    let trace_sha_actual = sha256_hex(&trace);
    if trace_sha_actual != trace_sha_expected {
        return Err("trace file SHA-256 does not match the certificate".into());
    }

    let cy_path = need_str(source, "cy_source")?;
    let weights_path = need_str(source, "weights")?;
    let hwx_path = need_str(source, "hwx_binary")?;
    let cy_sha = sha256_hex(&read_bytes(root, cy_path)?);
    let weights_bytes = read_bytes(root, weights_path)?;
    let weights_sha = sha256_hex(&weights_bytes);
    let hwx_bytes = read_bytes(root, hwx_path)?;
    let hwx_sha = sha256_hex(&hwx_bytes);
    if cy_sha != need_str(source, "cy_source_sha256")? {
        return Err("policy .cy SHA-256 does not match the certificate".into());
    }
    if weights_sha != need_str(source, "weights_sha256")? {
        return Err("weights SHA-256 does not match the certificate".into());
    }
    if hwx_sha != need_str(source, "hwx_binary_sha256")? {
        return Err("HWX binary SHA-256 does not match the certificate".into());
    }
    if hwx_bytes.len() as u64 != need_u64(source, "hwx_binary_bytes")? {
        return Err("HWX binary length does not match the certificate".into());
    }

    Ok(format!(
        "COYOTE_VLA_VERIFY verdict=pass ticks={TICKS} ledger_entries={} ledger_head={} trace_sha256={}",
        rows.len(),
        ledger_head_expected,
        trace_sha_expected
    ))
}
