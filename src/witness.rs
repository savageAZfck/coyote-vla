//! witness.rs — offline verifier for the coyote-vla certificate, hash-chained
//! flight ledger, and binary trace.
//!
//! This checks internal consistency and artifact bindings. It does not
//! re-run the Apple Neural Engine or replace an independent audit.

use crate::config::{MAX_DRONES, MIN_DRONES, SQUAD_SIZE};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;

const TICKS: usize = 1024;
const TRACE_HEADER: usize = 24;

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
    if need_str(&cert, "schema")? != "coyote-vla-certificate-v2" {
        return Err("certificate schema is not coyote-vla-certificate-v2".into());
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
    let deployment = cert
        .get("deployment")
        .ok_or("certificate is missing deployment section")?;

    let drones = need_u64(proofs, "drones")? as usize;
    if !(MIN_DRONES..=MAX_DRONES).contains(&drones) || drones % SQUAD_SIZE != 0 {
        return Err(format!("certificate drone count is invalid: {drones}"));
    }
    let squads = drones / SQUAD_SIZE;
    if need_u64(proofs, "squads")? as usize != squads {
        return Err("certificate squad count does not match drone count".into());
    }
    if need_u64(proofs, "ticks")? != TICKS as u64 {
        return Err("certificate tick count is not 1,024".into());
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
    for key in ["p50_ms", "p99_ms", "max_ms"] {
        if need_f64(proofs, key)? < 0.0 {
            return Err(format!("certificate {key} is negative"));
        }
    }
    if need_i64(proofs, "xor_diff")? != 0 {
        return Err("certificate rollback xor_diff is not 0".into());
    }
    if need_u64(proofs, "obstacle_collisions")? != 0 {
        return Err("certificate obstacle collision count is not 0".into());
    }
    if need_u64(proofs, "geofence_breaches")? != 0 {
        return Err("certificate geofence breach count is not 0".into());
    }
    if need_u64(proofs, "safety_violations")? != 0 {
        return Err("certificate safety violation count is not 0".into());
    }
    if need_u64(proofs, "safety_checks")? != TICKS as u64 {
        return Err("certificate safety check count is not 1,024".into());
    }
    if !need_bool(proofs, "safety_selftest")? {
        return Err("certificate safety monitor self-test did not pass".into());
    }
    if !need_bool(proofs, "mesh_verified")? {
        return Err("certificate mesh verification did not pass".into());
    }
    let _min_obstacle_margin = need_i64(proofs, "min_obstacle_margin2_q16")?;
    let _min_geofence_margin = need_i64(proofs, "min_geofence_margin_q16")?;
    let hardware_packets = need_u64(proofs, "hardware_packets")?;
    let hardware_frames = need_u64(proofs, "hardware_frames")?;
    let hardware_suppressed = need_u64(proofs, "hardware_suppressed")?;
    if need_u64(proofs, "hardware_errors")? != 0 {
        return Err("certificate records hardware output errors".into());
    }
    if need_u64(proofs, "ledger_entries")? != TICKS as u64 {
        return Err("certificate ledger entry count is not 1,024".into());
    }
    if !need_bool(proofs, "ledger_verified")? {
        return Err("certificate ledger_verified is not true".into());
    }
    if need_u64(proofs, "rejected_attacks")? != 372 {
        return Err("certificate rejected_attacks is not 372".into());
    }
    if need_str(proofs, "trace_format")? != "v2" {
        return Err("certificate trace_format is not v2".into());
    }

    // Deployment section: validate fields and key provenance shape.
    if need_u64(deployment, "drones")? as usize != drones
        || need_u64(deployment, "squads")? as usize != squads
        || need_u64(deployment, "ticks")? != TICKS as u64
    {
        return Err("certificate deployment counts do not match proofs".into());
    }
    let key_mode = need_str(deployment, "key_mode")?;
    if key_mode != "random" && key_mode != "external" && key_mode != "demo" {
        return Err(format!("unknown deployment key_mode: {key_mode}"));
    }
    let _key_root = parse_hex32(need_str(deployment, "key_root_sha256")?)?;
    if need_str(deployment, "mesh")? != "jamming_resilient_squad_mesh" {
        return Err("certificate deployment mesh label is unexpected".into());
    }
    if need_u64(deployment, "frame_version")? != 2 {
        return Err("certificate deployment frame_version is not 2".into());
    }
    let hardware_target = need_str(deployment, "hardware_target")?;
    if hardware_target.is_empty() {
        return Err("certificate deployment hardware_target is empty".into());
    }
    if hardware_target == "none"
        && (hardware_packets != 0 || hardware_frames != 0 || hardware_suppressed != 0)
    {
        return Err("certificate sent hardware output with target none".into());
    }
    if hardware_target != "none" && (hardware_packets == 0 || hardware_frames == 0) {
        return Err("certificate hardware target sent no output".into());
    }
    if hardware_target.starts_with("mavlink:") && hardware_suppressed == 0 {
        return Err("certificate MAVLink output did not suppress rejected commands".into());
    }
    if hardware_target != "none"
        && !hardware_target.starts_with("mavlink:")
        && hardware_suppressed != 0
    {
        return Err("certificate non-MAVLink output reports suppressed commands".into());
    }

    // Ledger verification: hash chain plus actual rejection taxonomy.
    let ledger_sha_expected = need_str(proofs, "ledger_sha256")?;
    let ledger_head_expected = need_str(proofs, "ledger_head_sha256")?;
    let trace_sha_expected = need_str(proofs, "trace_sha256")?;
    let ledger_text = read_text(root, "witness/vla_flight_ledger.jsonl")?;
    if sha256_hex(ledger_text.as_bytes()) != ledger_sha_expected {
        return Err("ledger file SHA-256 does not match the certificate".into());
    }

    let mut rows: Vec<(u8, u8, u8, [u8; 32])> = Vec::with_capacity(TICKS);
    let mut prev = [0u8; 32];
    let mut count_spoofed = 0u64;
    let mut count_replayed = 0u64;
    let mut count_malformed = 0u64;
    let mut count_yao = 0u64;
    let mut count_jammed = 0u64;
    let mut count_operator = 0u64;
    let mut count_radio = 0u64;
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
        match status {
            0 => {
                count_radio += 1;
                if kind != 2 {
                    return Err(format!(
                        "accepted radio frame has wrong kind at tick {tick}"
                    ));
                }
            }
            1 => {
                count_operator += 1;
                if kind != 1 {
                    return Err(format!(
                        "accepted operator frame has wrong kind at tick {tick}"
                    ));
                }
            }
            2 => count_spoofed += 1,
            3 => count_replayed += 1,
            4 => count_malformed += 1,
            5 => count_yao += 1,
            6 => count_jammed += 1,
            other => return Err(format!("unknown ledger status {other} at tick {tick}")),
        }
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
    let total_rejected =
        count_spoofed + count_replayed + count_malformed + count_yao + count_jammed;
    if count_operator + count_radio + total_rejected != TICKS as u64 {
        return Err("ledger accepted + rejected do not equal 1,024".into());
    }
    if count_spoofed != 93 || count_replayed != 93 || count_malformed != 93 || count_yao != 93 {
        return Err("ledger attack taxonomy is not 93/93/93/93".into());
    }
    if count_jammed == 0 {
        return Err("ledger records no jammed packets".into());
    }

    // Certificate counts must match the ledger exactly.
    if need_u64(proofs, "accepted_operator")? != count_operator
        || need_u64(proofs, "accepted_radio")? != count_radio
        || need_u64(proofs, "rejected_packets")? != total_rejected
        || need_u64(proofs, "jammed_packets")? != count_jammed
        || need_u64(proofs, "rollbacks")? != total_rejected
    {
        return Err("certificate acceptance/rejection/rollback counts do not match ledger".into());
    }
    if need_u64(rejections, "total")? != total_rejected
        || need_u64(rejections, "spoofed")? != count_spoofed
        || need_u64(rejections, "replayed")? != count_replayed
        || need_u64(rejections, "malformed")? != count_malformed
        || need_u64(rejections, "yao_garbled")? != count_yao
        || need_u64(rejections, "jammed")? != count_jammed
    {
        return Err("certificate rejection section does not match ledger".into());
    }

    // Binary trace verification: header, record size, ledger cross-check.
    let state_words = drones * 4;
    let delta_words = drones * 4;
    let record_size = 8 + 4 * (state_words + delta_words);
    let expected_trace_bytes = TRACE_HEADER + TICKS * record_size;
    let trace = read_bytes(root, "witness/vla_trace.bin")?;
    if trace.len() != expected_trace_bytes {
        return Err(format!(
            "trace is {} bytes, expected {expected_trace_bytes}",
            trace.len()
        ));
    }
    if &trace[0..8] != b"VLATR1\0\0" {
        return Err("trace magic is invalid".into());
    }
    if rd_u32(&trace, 8) != 2 {
        return Err("trace version is not 2".into());
    }
    if rd_u32(&trace, 12) != TICKS as u32 {
        return Err("trace tick count is invalid".into());
    }
    if rd_u32(&trace, 16) as usize != record_size {
        return Err("trace record size is invalid".into());
    }
    if rd_u32(&trace, 20) as usize != drones {
        return Err("trace drone count does not match the certificate".into());
    }
    for tick in 0..TICKS {
        let off = TRACE_HEADER + tick * record_size;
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
        for k in 0..state_words {
            hsd.update((rd_i32(&trace, off + 8 + k * 4) as i64).to_le_bytes());
        }
        let delta_off = off + 8 + 4 * state_words;
        for j in 0..delta_words {
            hsd.update(rd_i32(&trace, delta_off + j * 4).to_le_bytes());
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

    // Source bindings.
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
        "COYOTE_VLA_VERIFY verdict=pass drones={drones} squads={squads} ticks={TICKS} ledger_entries={} ledger_head={} trace_sha256={}",
        rows.len(),
        ledger_head_expected,
        trace_sha_expected
    ))
}
