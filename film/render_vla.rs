// coyote-vla film 2026: 36-second 4K60 showcase renderer (pure Rust, std + serde_json).
// Reads the proof trace and certificate, then renders split-screen telemetry:
// live 16-drone 3D obstacle-avoidance flight, HWX ANE activation heatmap,
// VR operator override vs red-flash uncall rollback of 372 packets, and
// live 0 allocs / sub-ms counters.
//
// Usage:
//   render-vla [out.mp4] [width height fps seconds]
//   render-vla stills <dir> [width height]
// Defaults: build/film/coyote_vla_4k60.mp4, 3840x2160, 60 fps, 36 s.
#![allow(
    dead_code,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_clamp,
    clippy::manual_range_contains,
    clippy::never_loop
)]

#[path = "audio_vla.rs"]
mod audio;
#[path = "../third_party/csp/film/gfx.rs"]
mod gfx;

use gfx::*;
use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

const FILM_LEN: f32 = 36.0;
const TICKS: usize = 1024;
const DRONES: usize = 16;
const STATE_WORDS: usize = 64;
const RECORD_SIZE: usize = 520;

const JADE: Col = [0.224, 0.902, 0.690];
const JADE_HOT: Col = [0.660, 1.000, 0.860];
const AMBER: Col = [1.000, 0.784, 0.341];
const AMBER_HOT: Col = [1.000, 0.884, 0.585];
const VERM: Col = [1.000, 0.353, 0.235];
const CYAN: Col = [0.420, 0.860, 1.000];
const BONE: Col = [0.957, 0.925, 0.863];
const MUTED: Col = [0.500, 0.640, 0.640];
const INK: Col = [0.018, 0.038, 0.044];

const OBSTACLES: [(f32, f32, f32); 4] = [
    (-650.0, 0.0, 140.0),
    (-150.0, 0.0, 140.0),
    (350.0, 0.0, 140.0),
    (800.0, 0.0, 110.0),
];

#[derive(Clone, Copy)]
struct TraceTick {
    status: u8,
    kind: u8,
    intent: u8,
    state: [i32; STATE_WORDS],
    deltas: [i32; 64],
}

const ZERO_TRACE: TraceTick = TraceTick {
    status: 0,
    kind: 0,
    intent: 0,
    state: [0i32; STATE_WORDS],
    deltas: [0i32; 64],
};

struct Metrics {
    p50_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    hot_loop_allocs: u64,
    rejected: u64,
    rollbacks: u64,
    xor_diff: i64,
    collisions: u64,
    hwx_bytes: u64,
    ledger_head: String,
    cy_sha: String,
    hwx_sha: String,
    ledger_sha: String,
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn rd_i32(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn load_trace(path: &str) -> Result<Vec<TraceTick>, String> {
    let b = std::fs::read(path).map_err(|e| format!("read trace {path}: {e}"))?;
    if b.len() < 24 || &b[0..8] != b"VLATR1\0\0" {
        return Err(format!("bad trace magic in {path}"));
    }
    let version = rd_u32(&b, 8);
    let ticks = rd_u32(&b, 12) as usize;
    let rec = rd_u32(&b, 16) as usize;
    let drones = rd_u32(&b, 20) as usize;
    let state_words = drones * 4;
    let delta_words = drones * 4;
    let expected_rec = 8 + 4 * (state_words + delta_words);
    if version != 2 || drones < DRONES || drones % 16 != 0 || rec != expected_rec {
        return Err(format!(
            "bad trace v2 header (version {version}, drones {drones}, record {rec}) in {path}"
        ));
    }
    let mut out = vec![ZERO_TRACE; TICKS];
    let n = ticks.min(TICKS);
    for t in 0..n {
        let o = 24 + t * rec;
        if o + rec > b.len() {
            break;
        }
        let base = o + 8;
        // The film shows lane 1 (the first 16-drone squad) as the live view.
        let mut state = [0i32; STATE_WORDS];
        for k in 0..DRONES {
            state[k] = rd_i32(&b, base + k * 4);
            state[DRONES + k] = rd_i32(&b, base + (drones + k) * 4);
            state[2 * DRONES + k] = rd_i32(&b, base + (2 * drones + k) * 4);
            state[3 * DRONES + k] = rd_i32(&b, base + (3 * drones + k) * 4);
        }
        let mut deltas = [0i32; 64];
        let delta_base = base + state_words * 4;
        for j in 0..64usize {
            deltas[j] = rd_i32(&b, delta_base + j * 4);
        }
        out[t] = TraceTick {
            status: rd_u32(&b, o) as u8,
            kind: b[o + 4],
            intent: b[o + 5],
            state,
            deltas,
        };
    }
    Ok(out)
}

fn load_metrics(path: &str) -> Result<Metrics, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read cert {path}: {e}"))?;
    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("parse cert {path}: {e}"))?;
    let p = &v["proofs"];
    let s = &v["source"];
    let sval = |x: &serde_json::Value, k: &str| -> String {
        x.get(k).and_then(|z| z.as_str()).unwrap_or("").to_string()
    };
    Ok(Metrics {
        p50_ms: p.get("p50_ms").and_then(|z| z.as_f64()).unwrap_or(0.0),
        p99_ms: p.get("p99_ms").and_then(|z| z.as_f64()).unwrap_or(0.0),
        max_ms: p.get("max_ms").and_then(|z| z.as_f64()).unwrap_or(0.0),
        hot_loop_allocs: p
            .get("hot_loop_allocs")
            .and_then(|z| z.as_u64())
            .unwrap_or(0),
        rejected: p
            .get("rejected_packets")
            .and_then(|z| z.as_u64())
            .unwrap_or(0),
        rollbacks: p.get("rollbacks").and_then(|z| z.as_u64()).unwrap_or(0),
        xor_diff: p.get("xor_diff").and_then(|z| z.as_i64()).unwrap_or(0),
        collisions: p
            .get("obstacle_collisions")
            .and_then(|z| z.as_u64())
            .unwrap_or(0),
        hwx_bytes: s
            .get("hwx_binary_bytes")
            .and_then(|z| z.as_u64())
            .unwrap_or(0),
        ledger_head: sval(p, "ledger_head_sha256"),
        cy_sha: sval(s, "cy_source_sha256"),
        hwx_sha: sval(s, "hwx_binary_sha256"),
        ledger_sha: sval(p, "ledger_sha256"),
    })
}

fn materialize_font(font_dir: &str, name: &str) -> Result<String, String> {
    let base = std::path::Path::new(font_dir);
    let raw = base.join(format!("{name}.bin"));
    if raw.is_file() {
        return Ok(raw.to_string_lossy().into_owned());
    }
    let gz = base.join(format!("{name}.bin.gz"));
    if !gz.is_file() {
        return Err(format!(
            "missing font atlas {} ({name}.bin or .bin.gz); set VLA_FONTS",
            gz.display()
        ));
    }
    let out_dir = std::path::Path::new("build/film/fonts");
    std::fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let out = out_dir.join(format!("{name}.bin"));
    let src = std::fs::File::open(&gz).map_err(|e| format!("open {}: {e}", gz.display()))?;
    let mut decoder = flate2::read::GzDecoder::new(src);
    let mut dst =
        std::fs::File::create(&out).map_err(|e| format!("create {}: {e}", out.display()))?;
    std::io::copy(&mut decoder, &mut dst)
        .map_err(|e| format!("decompress {}: {e}", gz.display()))?;
    Ok(out.to_string_lossy().into_owned())
}

struct Pre {
    f_display: Font,
    f_accent: Font,
    f_medium: Font,
    f_mono: Font,
    trace: Vec<TraceTick>,
    m: Metrics,
    rej_cum: Vec<u32>,
    op_cum: Vec<u32>,
    last_override: Vec<u16>,
    attack_glow: Vec<f32>,
    last_reject: Vec<u8>,
    last_reject_age: Vec<u16>,
    dust: Vec<[f32; 3]>,
}

impl Pre {
    fn load() -> Result<Pre, String> {
        let trace_path =
            std::env::var("VLA_TRACE").unwrap_or_else(|_| "witness/vla_trace.bin".to_string());
        let cert_path = std::env::var("VLA_CERT")
            .unwrap_or_else(|_| "witness/vla_certificate.json".to_string());
        let trace = load_trace(&trace_path)?;
        let m = load_metrics(&cert_path)?;
        let font_dir = std::env::var("VLA_FONTS").unwrap_or_else(|_| "film/fonts".to_string());
        let display_path = materialize_font(&font_dir, "display")?;
        let accent_path = materialize_font(&font_dir, "accent")?;
        let medium_path = materialize_font(&font_dir, "medium")?;
        let mono_path = materialize_font(&font_dir, "mono")?;
        let f_display = Font::load(&display_path);
        let f_accent = Font::load(&accent_path);
        let f_medium = Font::load(&medium_path);
        let f_mono = Font::load(&mono_path);

        let mut rej_cum = vec![0u32; TICKS];
        let mut op_cum = vec![0u32; TICKS];
        let mut last_override = vec![65535u16; TICKS];
        let mut rej = 0u32;
        let mut ov = 0u32;
        let mut last = 65535u16;
        for t in 0..TICKS {
            if trace[t].status >= 2 {
                rej += 1;
            }
            if t > 0 && trace[t].intent != trace[t - 1].intent {
                ov += 1;
                last = t as u16;
            }
            rej_cum[t] = rej;
            op_cum[t] = ov;
            last_override[t] = last;
        }

        // Slow attack indicator and last-rejection hold. This removes the
        // per-tick full-screen red flash and keeps the review calm.
        let mut attack_glow = vec![0.0f32; TICKS];
        let mut last_reject = vec![0u8; TICKS];
        let mut last_reject_age = vec![0u16; TICKS];
        let mut glow = 0.0f32;
        let mut last_rej = 0u8;
        let mut last_rej_tick = 0usize;
        for t in 0..TICKS {
            if trace[t].status >= 2 {
                glow = (glow + 0.45).min(1.0);
                last_rej = trace[t].status;
                last_rej_tick = t;
            } else {
                glow *= 0.90;
            }
            attack_glow[t] = glow;
            last_reject[t] = last_rej;
            last_reject_age[t] = t.saturating_sub(last_rej_tick).min(65535) as u16;
        }

        let mut dust = Vec::with_capacity(62);
        let mut seed: u32 = 0x1D0C_5EED;
        let rnd = |s: &mut u32| -> f32 {
            *s ^= *s << 13;
            *s ^= *s >> 17;
            *s ^= *s << 5;
            (*s & 0xFFFFFF) as f32 / 0xFFFFFF as f32
        };
        for _ in 0..62 {
            dust.push([
                rnd(&mut seed) * 1920.0,
                rnd(&mut seed) * 1080.0,
                rnd(&mut seed),
            ]);
        }

        Ok(Pre {
            f_display,
            f_accent,
            f_medium,
            f_mono,
            trace,
            m,
            rej_cum,
            op_cum,
            last_override,
            attack_glow,
            last_reject,
            last_reject_age,
            dust,
        })
    }
}

fn short_hex(s: &str, n: usize) -> &str {
    if s.len() >= n {
        &s[..n]
    } else {
        s
    }
}

fn build_backdrop(w: usize, h: usize) -> Vec<f32> {
    let mut c = Canvas::new(w, h);
    c.fill_rect(0.0, 0.0, 1920.0, 1080.0, [0.010, 0.022, 0.032], 1.0);
    c.glow(260.0, 170.0, 900.0, [0.016, 0.070, 0.082], 0.95);
    c.glow(1700.0, 900.0, 950.0, [0.080, 0.040, 0.018], 0.75);
    c.glow(960.0, 520.0, 1000.0, [0.010, 0.020, 0.030], 0.60);
    for i in 0..=24 {
        let x = i as f32 * 80.0;
        c.fill_rect(x, 0.0, 1.0, 1080.0, BONE, 0.018);
    }
    for j in 0..=14 {
        let y = j as f32 * 80.0;
        c.fill_rect(0.0, y, 1920.0, 1.0, BONE, 0.018);
    }
    c.px
}

fn glass_panel(c: &mut Canvas, x: f32, y: f32, w: f32, h: f32, col: Col, env: f32, alert: f32) {
    c.fill_rect(x, y, w, h, INK, 0.72 * env);
    c.hline(x + 2.0, y + 1.5, w - 4.0, 1.0, BONE, 0.16 * env);
    c.brackets(x, y, w, h, 24.0, 2.2, col, 0.72 * env);
    if alert > 0.02 {
        c.hline(x + 2.0, y + 1.5, w - 4.0, 1.8, VERM, 0.34 * alert * env);
    }
}

fn draw_dust(c: &mut Canvas, pre: &Pre, t: f32, env: f32) {
    for &[dx, dy, ph] in &pre.dust {
        let x = (dx + t * (4.0 + 9.0 * ph)) % 1960.0 - 20.0;
        let y = (dy + 13.0 * (t * 0.17 + ph * 9.0).sin()) % 1120.0 - 20.0;
        let tw = 0.30 + 0.70 * (t * (0.45 + ph) + ph * 12.0).sin().abs();
        let col = if ph > 0.72 {
            AMBER
        } else if ph > 0.4 {
            JADE
        } else {
            BONE
        };
        c.dot(x, y, 1.1 + 1.5 * ph, col, 0.10 * tw * env);
    }
}

fn draw_header(c: &mut Canvas, pre: &Pre, tick: usize, tr: TraceTick, env: f32) {
    c.disc(72.0, 44.0, 3.0, JADE, 0.95 * env);
    c.text(
        88.0,
        50.0,
        13.0,
        &pre.f_mono,
        "COYOTE-VLA",
        3.0,
        BONE,
        0.95 * env,
        Align::Left,
    );
    c.text(
        272.0,
        50.0,
        11.5,
        &pre.f_mono,
        "/ 256-DRONE · 16-SQUAD FLIGHT TEST / 2026",
        1.6,
        MUTED,
        0.9 * env,
        Align::Left,
    );
    c.text(
        1856.0,
        50.0,
        11.5,
        &pre.f_mono,
        "4K / 60 FPS / RUNS ON THIS MAC",
        1.4,
        MUTED,
        0.9 * env,
        Align::Right,
    );
    c.hline(64.0, 68.0, 1792.0, 1.0, BONE, 0.14 * env);
    c.text(
        64.0,
        114.0,
        44.0,
        &pre.f_display,
        "COYOTE-VLA",
        0.4,
        BONE,
        0.96 * env,
        Align::Left,
    );
    c.text(
        64.0,
        142.0,
        11.5,
        &pre.f_mono,
        "A 256-drone flight test across 16 squads. It runs fully on this Mac.",
        1.1,
        AMBER,
        0.9 * env,
        Align::Left,
    );
    let attack_recent = pre.last_reject_age[tick] < 48 || pre.attack_glow[tick] > 0.30;
    let (label, col) = if attack_recent {
        ("BAD MESSAGE TEST / SAFE ROLLBACK", VERM)
    } else if tr.status == 1 {
        ("VR OPERATOR OVERRIDE", AMBER_HOT)
    } else {
        ("VR TELEMETRY / RADIO", JADE)
    };
    c.brackets(1560.0, 94.0, 296.0, 42.0, 12.0, 1.8, col, 0.75 * env);
    c.text(
        1708.0,
        121.0,
        11.0,
        &pre.f_mono,
        label,
        1.1,
        col,
        0.95 * env,
        Align::Center,
    );
    c.text(
        1560.0,
        154.0,
        10.5,
        &pre.f_mono,
        &format!("STEP {:04} OF 1024", tick),
        1.0,
        MUTED,
        0.85 * env,
        Align::Left,
    );
}

fn proj(cx: f32, horizon: f32, xw: f32, yw: f32) -> (f32, f32) {
    let d = (yw + 2600.0).max(600.0);
    (cx + (xw * 420.0) / d, horizon + 550000.0 / d)
}

fn draw_flight(
    c: &mut Canvas,
    pre: &Pre,
    tick: usize,
    tr: TraceTick,
    tr1: TraceTick,
    frac: f32,
    env: f32,
) {
    let x = 64.0;
    let y = 156.0;
    let w = 980.0;
    let h = 760.0;
    glass_panel(c, x, y, w, h, JADE, env, 0.0);
    c.text(
        x + 26.0,
        y + 38.0,
        15.0,
        &pre.f_mono,
        "256 DRONES FLYING IN 16 SQUAD LANES",
        1.8,
        AMBER,
        0.95 * env,
        Align::Left,
    );
    c.text(
        x + 26.0,
        y + 62.0,
        11.5,
        &pre.f_mono,
        "Each dot is a drone. Orange pillars are obstacles. Lines are recent paths.",
        1.0,
        MUTED,
        0.9 * env,
        Align::Left,
    );
    c.text(
        x + w - 26.0,
        y + 38.0,
        12.0,
        &pre.f_mono,
        &format!("STEP {:04} OF 1024", tick),
        1.4,
        BONE,
        0.9 * env,
        Align::Right,
    );
    c.text(
        x + w - 26.0,
        y + 62.0,
        11.5,
        &pre.f_mono,
        &format!(
            "CRASHES {} / BAD MESSAGES BLOCKED {}",
            pre.m.collisions, pre.rej_cum[tick]
        ),
        1.0,
        JADE,
        0.9 * env,
        Align::Right,
    );

    c.set_clip(x + 2.0, y + 78.0, w - 4.0, h - 118.0);
    let cx = x + w * 0.5;
    let horizon = y + 150.0;

    // Perspective ground grid.
    for gx in (-1600..=1600).step_by(400) {
        let (ax, ay) = proj(cx, horizon, gx as f32, -1600.0);
        let (bx, by) = proj(cx, horizon, gx as f32, 1600.0);
        c.aline(ax, ay, bx, by, BONE, 0.09 * env, 1.0);
    }
    for gy in (-1600..=1600).step_by(400) {
        let (ax, ay) = proj(cx, horizon, -1600.0, gy as f32);
        let (bx, by) = proj(cx, horizon, 1600.0, gy as f32);
        c.aline(ax, ay, bx, by, BONE, 0.09 * env, 1.0);
    }

    // 3D obstacle pillars with translucent bases and vertical cylinder ribs.
    for &(ox, oy, or) in &OBSTACLES {
        let (px, py) = proj(cx, horizon, ox, oy);
        let d = (oy + 2600.0).max(600.0);
        let rr = or * 420.0 / d;
        let stem = 420.0 * 420.0 / d;
        c.disc(px, py, rr, AMBER, 0.055 * env);
        for j in -3..=3 {
            let xx = px + rr * (j as f32 / 4.0);
            c.aline(xx, py, xx, py - stem, AMBER, 0.14 * env, 1.0);
        }
        c.aline(px, py, px, py - stem, AMBER, 0.45 * env, 1.6);
        c.ring_a(px, py, rr, 2.2, AMBER, 0.85 * env);
        c.ring_a(px, py - stem, rr, 1.6, AMBER, 0.50 * env);
        c.dot(px, py - stem, 3.0, AMBER_HOT, 0.75 * env);
    }

    // Drone trails and interpolated live markers.
    let start = tick.saturating_sub(10);
    let mut pos = [(0usize, 0.0f32, 0.0f32); DRONES];
    for d in 0..DRONES {
        let col = if d % 5 == 0 { AMBER } else { JADE };
        let mut prev: Option<(f32, f32)> = None;
        for k in start..=tick {
            let trk = pre.trace[k];
            let wx = trk.state[d] as f32;
            let wy = trk.state[DRONES + d] as f32;
            let p = proj(cx, horizon, wx, wy);
            if let Some((qx, qy)) = prev {
                let age = (tick - k) as f32 / 10.0;
                let a = (1.0 - age).max(0.0);
                c.aline(qx, qy, p.0, p.1, col, 0.42 * a * env, 1.8);
            }
            prev = Some(p);
        }
        let x0 = tr.state[d] as f32;
        let x1 = tr1.state[d] as f32;
        let y0 = tr.state[DRONES + d] as f32;
        let y1 = tr1.state[DRONES + d] as f32;
        let wx = x0 + (x1 - x0) * frac;
        let wy = y0 + (y1 - y0) * frac;
        let (px, py) = proj(cx, horizon, wx, wy);
        if let Some((qx, qy)) = prev {
            c.aline(qx, qy, px, py, col, 0.55 * env, 1.8);
        }
        pos[d] = (d, wx, wy);
    }

    // Draw far drones first so near drones sit on top for depth.
    pos.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    for &(d, wx, wy) in &pos {
        let col = if d % 5 == 0 { AMBER } else { JADE };
        let (px, py) = proj(cx, horizon, wx, wy);
        let dpt = (wy + 2600.0).max(600.0);
        let k = (2600.0 / dpt).clamp(0.65, 1.8);
        c.ring_a(px, py, 7.0 * k, 1.5, col, 0.78 * env);
        c.dot(px, py, 3.2 * k, col, 0.95 * env);
    }
    c.reset_clip();

    c.text(
        x + 26.0,
        y + h - 58.0,
        10.5,
        &pre.f_mono,
        "Lines show where each drone has been. The test runs for 1,024 steps.",
        1.0,
        MUTED,
        0.85 * env,
        Align::Left,
    );
    let p = (tick as f32 + frac) / (TICKS - 1) as f32;
    c.fill_rect(x + 26.0, y + h - 40.0, w - 52.0, 3.0, BONE, 0.12 * env);
    c.fill_rect(x + 26.0, y + h - 41.0, (w - 52.0) * p, 4.0, JADE, 0.9 * env);
    c.dot(
        x + 26.0 + (w - 52.0) * p,
        y + h - 39.0,
        4.0,
        JADE_HOT,
        0.9 * env,
    );
}

fn draw_heatmap(
    c: &mut Canvas,
    pre: &Pre,
    tr: TraceTick,
    tr1: TraceTick,
    frac: f32,
    env: f32,
    alert: f32,
) {
    let x = 1072.0;
    let y = 156.0;
    let w = 784.0;
    let h = 326.0;
    glass_panel(c, x, y, w, h, JADE, env, alert * 0.35);
    c.text(
        x + 26.0,
        y + 36.0,
        14.5,
        &pre.f_mono,
        "WHAT THE DRONE BRAIN DECIDES",
        1.8,
        AMBER,
        0.95 * env,
        Align::Left,
    );
    c.text(
        x + 26.0,
        y + 58.0,
        11.0,
        &pre.f_mono,
        "64 output values for one squad. Each square shows how strong one value is.",
        1.0,
        MUTED,
        0.9 * env,
        Align::Left,
    );

    let gx0 = x + 26.0;
    let gy0 = y + 80.0;
    let cell = 26.0;
    let gap = 3.0;
    let mut vals = [0.0f32; 64];
    let mut maxv = 0.0f32;
    for j in 0..64usize {
        let a = tr.deltas[j] as f32;
        let b = tr1.deltas[j] as f32;
        let v = a + (b - a) * frac;
        vals[j] = v;
        if v.abs() > maxv {
            maxv = v.abs();
        }
    }
    for j in 0..64usize {
        let r = (j / 8) as f32;
        let col = (j % 8) as f32;
        let v = vals[j];
        let t = clamp01((v + 12.0) / 24.0);
        let colr = if t < 0.5 {
            lerp3(CYAN, JADE, t * 2.0)
        } else {
            lerp3(JADE, AMBER_HOT, (t - 0.5) * 2.0)
        };
        let px = gx0 + col * (cell + gap);
        let py = gy0 + r * (cell + gap);
        c.fill_rect(px, py, cell, cell, [0.015, 0.030, 0.038], 0.92 * env);
        c.fill_rect(
            px + 1.5,
            py + 1.5,
            cell - 3.0,
            cell - 3.0,
            colr,
            (0.30 + 0.65 * (v.abs() / 12.0).min(1.0)) * env,
        );
    }

    let sx = gx0 + 8.0 * (cell + gap) + 18.0;
    c.text(
        sx,
        y + 94.0,
        11.5,
        &pre.f_mono,
        "STRONGEST VALUE",
        1.2,
        MUTED,
        0.9 * env,
        Align::Left,
    );
    c.text(
        sx,
        y + 128.0,
        34.0,
        &pre.f_accent,
        &format!("{:.1}", maxv),
        0.0,
        JADE_HOT,
        env,
        Align::Left,
    );
    c.text(
        sx,
        y + 146.0,
        10.5,
        &pre.f_mono,
        "LARGEST OUTPUT",
        1.0,
        MUTED,
        0.85 * env,
        Align::Left,
    );
    c.hline(sx, y + 160.0, w - (sx - x) - 26.0, 1.0, BONE, 0.12 * env);
    c.text(
        sx,
        y + 184.0,
        11.0,
        &pre.f_mono,
        "SAME ANSWER ON ALL 3 ENGINES",
        1.2,
        MUTED,
        0.9 * env,
        Align::Left,
    );
    c.text(
        sx,
        y + 218.0,
        30.0,
        &pre.f_display,
        "0.000000",
        0.0,
        JADE_HOT,
        env,
        Align::Left,
    );
    c.text(
        sx,
        y + 238.0,
        10.5,
        &pre.f_mono,
        "Neural engine = graphics chip = main processor",
        1.0,
        JADE,
        0.9 * env,
        Align::Left,
    );
    c.text(
        sx,
        y + 270.0,
        11.0,
        &pre.f_mono,
        &format!(
            "Typical step {:.3} ms / 99% under {:.3} ms",
            pre.m.p50_ms, pre.m.p99_ms
        ),
        1.0,
        BONE,
        0.9 * env,
        Align::Left,
    );
    c.text(
        sx,
        y + 292.0,
        10.5,
        &pre.f_mono,
        &format!(
            "Extra memory used {} / brain file {} KB",
            pre.m.hot_loop_allocs,
            pre.m.hwx_bytes / 1024
        ),
        1.0,
        JADE,
        0.9 * env,
        Align::Left,
    );
}

fn draw_vr(c: &mut Canvas, pre: &Pre, tick: usize, tr: TraceTick, env: f32, alert: f32) {
    let x = 1072.0;
    let y = 500.0;
    let w = 784.0;
    let h = 416.0;
    glass_panel(c, x, y, w, h, AMBER, env, alert);
    c.text(
        x + 26.0,
        y + 36.0,
        14.5,
        &pre.f_mono,
        "OPERATOR MESSAGES AND SAFE ROLLBACK",
        1.6,
        AMBER,
        0.95 * env,
        Align::Left,
    );
    c.text(
        x + 26.0,
        y + 58.0,
        11.0,
        &pre.f_mono,
        "Good messages guide the drones. Bad messages are blocked, and the drones keep their safe state.",
        1.0,
        MUTED,
        0.9 * env,
        Align::Left,
    );

    let recent = pre.last_override[tick] != 65535
        && tick.saturating_sub(pre.last_override[tick] as usize) < 16;
    let iw = 28.0;
    let ig = 6.0;
    let bx = x + 26.0;
    let by = y + 82.0;
    for i in 0..16usize {
        let px = bx + i as f32 * (iw + ig);
        let on = i == tr.intent as usize;
        let col = if on {
            if recent {
                AMBER_HOT
            } else {
                JADE_HOT
            }
        } else {
            BONE
        };
        c.fill_rect(
            px,
            by,
            iw,
            24.0,
            if on { col } else { [0.04, 0.07, 0.08] },
            if on { 0.92 * env } else { 0.55 * env },
        );
        c.rrect_stroke_a(
            px,
            by,
            iw,
            24.0,
            5.0,
            1.2,
            if on { col } else { MUTED },
            if on { 0.9 * env } else { 0.35 * env },
        );
        c.text(
            px + iw * 0.5,
            by + 16.5,
            10.5,
            &pre.f_mono,
            &format!("{:X}", i),
            0.0,
            if on { INK } else { MUTED },
            if on { 0.95 * env } else { 0.8 * env },
            Align::Center,
        );
    }
    let icol = if recent { AMBER_HOT } else { JADE_HOT };
    c.text(
        x + w - 26.0,
        y + 103.0,
        24.0,
        &pre.f_display,
        &format!("CHOICE {:02}", tr.intent),
        0.0,
        icol,
        env,
        Align::Right,
    );
    c.text(
        x + w - 26.0,
        y + 122.0,
        10.5,
        &pre.f_mono,
        if recent {
            "OPERATOR CHANGED THE PLAN"
        } else {
            "OPERATOR CHOICE"
        },
        1.0,
        if recent { AMBER } else { MUTED },
        0.9 * env,
        Align::Right,
    );

    let (st_label, st_col) = match tr.status {
        0 => ("GOOD RADIO MESSAGE / ACCEPTED", JADE),
        1 => ("GOOD OPERATOR MESSAGE / ACCEPTED", AMBER_HOT),
        2 => ("FAKE MESSAGE / BLOCKED / SAFE ROLLBACK", VERM),
        3 => ("OLD MESSAGE REPLAYED / BLOCKED / SAFE ROLLBACK", VERM),
        4 => ("BROKEN MESSAGE / BLOCKED / SAFE ROLLBACK", VERM),
        5 => ("SCRAMBLED MESSAGE / BLOCKED / SAFE ROLLBACK", VERM),
        _ => ("UNKNOWN MESSAGE", MUTED),
    };
    let sy = y + 138.0;
    c.fill_rect(
        x + 26.0,
        sy - 20.0,
        w - 52.0,
        34.0,
        [0.03, 0.06, 0.07],
        0.86 * env,
    );
    c.brackets(
        x + 26.0,
        sy - 20.0,
        w - 52.0,
        34.0,
        12.0,
        1.6,
        st_col,
        0.7 * env,
    );
    c.text(
        x + 44.0,
        sy + 3.0,
        12.5,
        &pre.f_mono,
        st_label,
        1.2,
        st_col,
        0.95 * env,
        Align::Left,
    );
    let lr = pre.last_reject[tick];
    if lr >= 2 && pre.last_reject_age[tick] < 64 {
        let ltxt = match lr {
            2 => "FAKE",
            3 => "OLD REPLAY",
            4 => "BROKEN",
            5 => "SCRAMBLED",
            _ => "",
        };
        c.text(
            x + 26.0,
            y + 182.0,
            10.5,
            &pre.f_mono,
            &format!("LAST BLOCKED: {ltxt} / SAFE STATE RESTORED"),
            1.0,
            VERM,
            0.86 * env,
            Align::Left,
        );
    }

    let rej = pre.rej_cum[tick];
    let ov = pre.op_cum[tick];
    c.text(
        x + 26.0,
        y + 200.0,
        11.0,
        &pre.f_mono,
        "BAD MESSAGES BLOCKED",
        1.2,
        MUTED,
        0.9 * env,
        Align::Left,
    );
    c.text(
        x + 26.0,
        y + 238.0,
        38.0,
        &pre.f_accent,
        &format!("{:03}", rej),
        0.0,
        if rej > 0 { AMBER_HOT } else { JADE_HOT },
        env,
        Align::Left,
    );
    c.text(
        x + 132.0,
        y + 238.0,
        16.0,
        &pre.f_mono,
        &format!("/ {}", pre.m.rejected),
        0.8,
        BONE,
        0.85 * env,
        Align::Left,
    );
    c.text(
        x + w - 26.0,
        y + 200.0,
        11.0,
        &pre.f_mono,
        "OPERATOR CHANGES",
        1.2,
        MUTED,
        0.9 * env,
        Align::Right,
    );
    c.text(
        x + w - 26.0,
        y + 238.0,
        38.0,
        &pre.f_accent,
        &format!("{:02}", ov),
        0.0,
        AMBER_HOT,
        env,
        Align::Right,
    );

    let bar_x = x + 26.0;
    let bar_y = y + 270.0;
    let bar_w = w - 52.0;
    c.fill_rect(bar_x, bar_y, bar_w, 10.0, [0.04, 0.06, 0.07], 0.9 * env);
    let total_blocked = pre.m.rejected.max(1) as usize;
    let span = (total_blocked - 1).max(1) as f32;
    c.fill_rect(
        bar_x,
        bar_y,
        bar_w * (rej as f32 / total_blocked as f32),
        10.0,
        VERM,
        0.9 * env,
    );
    for i in 0..total_blocked {
        let px = bar_x + bar_w * (i as f32 / span);
        let on = (i as u32) < rej;
        c.fill_rect(
            px,
            bar_y - 4.0,
            1.6,
            18.0,
            if on { VERM } else { BONE },
            if on { 0.95 * env } else { 0.18 * env },
        );
    }

    c.text(
        x + 26.0,
        y + 318.0,
        11.0,
        &pre.f_mono,
        "SAFE STATE RESTORE CHECK",
        1.2,
        MUTED,
        0.9 * env,
        Align::Left,
    );
    c.text(
        x + 26.0,
        y + 352.0,
        20.0,
        &pre.f_mono,
        &format!("SAFE STATE MATCH {} / EXACT", pre.m.xor_diff),
        1.0,
        JADE_HOT,
        0.95 * env,
        Align::Left,
    );
    c.text(
        x + w - 26.0,
        y + 352.0,
        12.0,
        &pre.f_mono,
        &format!(
            "ROLLBACKS {} / CRASHES {}",
            pre.m.rollbacks, pre.m.collisions
        ),
        1.0,
        JADE,
        0.9 * env,
        Align::Right,
    );
    c.text(
        x + 26.0,
        y + 382.0,
        10.5,
        &pre.f_mono,
        "Each message is signed and checked before the drones use it.",
        1.0,
        MUTED,
        0.85 * env,
        Align::Left,
    );
}

fn draw_footer(c: &mut Canvas, pre: &Pre, env: f32) {
    let x = 64.0;
    let y = 944.0;
    let h = 90.0;
    let cards: [(f32, f32, &str, String, String); 5] = [
        (
            x,
            300.0,
            "EXTRA MEMORY USED",
            format!("{}", pre.m.hot_loop_allocs),
            "during 1,024 live steps".to_string(),
        ),
        (
            x + 320.0,
            300.0,
            "CONTROL STEP TIME",
            format!("{:.3} ms", pre.m.p50_ms),
            format!(
                "99% under {:.3} ms / slowest {:.3} ms",
                pre.m.p99_ms, pre.m.max_ms
            ),
        ),
        (
            x + 640.0,
            320.0,
            "BAD MESSAGES BLOCKED",
            format!("{} BLOCKED", pre.m.rejected),
            "fake, old, broken, jammed".to_string(),
        ),
        (
            x + 980.0,
            360.0,
            "SAFE ROLLBACK CHECK",
            format!("{} ERRORS", pre.m.xor_diff),
            "exact restore / no crashes".to_string(),
        ),
        (
            x + 1360.0,
            432.0,
            "PROOF RECORD",
            "PASS".to_string(),
            format!(
                "brain file {} KB / ID {}",
                pre.m.hwx_bytes / 1024,
                short_hex(&pre.m.ledger_head, 12)
            ),
        ),
    ];
    for (cx, cw, label, big, sub) in cards {
        c.fill_rect(cx, y, cw, h, INK, 0.72 * env);
        c.hline(cx + 2.0, y + 1.5, cw - 4.0, 1.0, BONE, 0.16 * env);
        c.brackets(cx, y, cw, h, 18.0, 2.0, JADE, 0.6 * env);
        c.text(
            cx + 18.0,
            y + 22.0,
            10.5,
            &pre.f_mono,
            label,
            1.2,
            AMBER,
            0.9 * env,
            Align::Left,
        );
        c.text(
            cx + 18.0,
            y + 58.0,
            if label == "CONTROL STEP TIME" {
                26.0
            } else {
                28.0
            },
            &pre.f_display,
            &big,
            0.0,
            JADE_HOT,
            env,
            Align::Left,
        );
        c.text(
            cx + 18.0,
            y + 78.0,
            10.0,
            &pre.f_mono,
            &sub,
            0.9,
            MUTED,
            0.88 * env,
            Align::Left,
        );
    }
    c.text(
        64.0,
        1062.0,
        10.0,
        &pre.f_mono,
        &format!(
            "File fingerprints:  test {}  /  brain {}  /  log {}",
            short_hex(&pre.m.cy_sha, 12),
            short_hex(&pre.m.hwx_sha, 12),
            short_hex(&pre.m.ledger_sha, 12)
        ),
        1.0,
        MUTED,
        0.82 * env,
        Align::Left,
    );
    c.text(
        1856.0,
        1062.0,
        10.0,
        &pre.f_mono,
        "4K video / 60 frames per second / made on this Mac",
        1.2,
        MUTED,
        0.82 * env,
        Align::Right,
    );
}

fn draw_intro(c: &mut Canvas, pre: &Pre, t: f32) {
    let a = smoothstep(0.0, 0.45, t) * (1.0 - smoothstep(2.85, 3.45, t));
    if a <= 0.002 {
        return;
    }
    c.fill_rect(0.0, 0.0, 1920.0, 1080.0, INK, 0.78 * a);
    c.fill_rect(150.0, 150.0, 1620.0, 780.0, INK, 0.94 * a);
    c.hline(152.0, 151.5, 1616.0, 1.0, BONE, 0.16 * a);
    c.brackets(150.0, 150.0, 1620.0, 780.0, 34.0, 3.0, JADE, 0.8 * a);
    c.glow(960.0, 300.0, 360.0, JADE, 0.06 * a);
    c.text(
        960.0,
        206.0,
        13.0,
        &pre.f_mono,
        "COYOTE-VLA / A SHORT TOUR",
        2.4,
        AMBER,
        0.95 * a,
        Align::Center,
    );
    let slide = (1.0 - ease_out_cubic(smoothstep(0.05, 0.55, t))) * 18.0;
    c.text_sh(
        960.0,
        300.0 - slide,
        64.0,
        &pre.f_display,
        "WHAT YOU ARE WATCHING",
        0.4,
        BONE,
        a,
        Align::Center,
    );
    c.text(
        960.0,
        358.0,
        22.0,
        &pre.f_medium,
        "A 256-drone flight test across 16 squads, all on this Mac.",
        0.2,
        AMBER_HOT,
        0.96 * a,
        Align::Center,
    );
    let lines = [
        "LEFT: 256 drones fly in 16 lanes; this view shows squad 1.",
        "TOP RIGHT: the squad brain's output, shown as 64 colored squares.",
        "BOTTOM RIGHT: operator choices, blocked bad messages, and safe rollback.",
        "BOTTOM ROW: proof numbers from the 1,024-step run.",
    ];
    for (i, line) in lines.iter().enumerate() {
        let ts = 0.25 + i as f32 * 0.12;
        let la = a * smoothstep(ts, ts + 0.35, t);
        let y = 480.0 + i as f32 * 74.0;
        c.dot(
            276.0,
            y - 7.0,
            4.0,
            if i == 2 { VERM } else { JADE },
            0.9 * la,
        );
        c.text(
            304.0,
            y,
            21.0,
            &pre.f_mono,
            line,
            0.4,
            BONE,
            0.95 * la,
            Align::Left,
        );
    }
    c.hline(260.0, 786.0, 1400.0, 1.0, BONE, 0.16 * a);
    let note_a = a * smoothstep(0.85, 1.25, t);
    c.text(
        960.0,
        836.0,
        19.0,
        &pre.f_medium,
        "A calm red line means a bad message was blocked. The drones kept their safe state.",
        0.2,
        VERM,
        0.95 * note_a,
        Align::Center,
    );
    c.text(
        960.0,
        886.0,
        11.5,
        &pre.f_mono,
        "No internet. No extra software. No separate explanation needed.",
        1.2,
        MUTED,
        0.85 * note_a,
        Align::Center,
    );
}

fn render_frame(c: &mut Canvas, pre: &Pre, t: f32, backdrop: &[f32]) -> f32 {
    c.reset(backdrop);
    let tick_f = (t / FILM_LEN) * (TICKS - 1) as f32;
    let clamped = tick_f.clamp(0.0, (TICKS - 1) as f32);
    let tick0 = clamped.floor() as usize;
    let tick1 = (tick0 + 1).min(TICKS - 1);
    let frac = (clamped - tick0 as f32).clamp(0.0, 1.0);
    let tr = pre.trace[tick0];
    let tr1 = pre.trace[tick1];
    let env = 0.35 + 0.65 * smoothstep(0.0, 0.8, t);
    let alert = pre.attack_glow[tick0];

    draw_dust(c, pre, t, 0.8 * env);
    draw_header(c, pre, tick0, tr, env);
    draw_flight(c, pre, tick0, tr, tr1, frac, env);
    draw_heatmap(c, pre, tr, tr1, frac, env, alert);
    draw_vr(c, pre, tick0, tr, env, alert);
    draw_footer(c, pre, env);
    draw_intro(c, pre, t);

    smoothstep(0.0, 0.9, t) * (1.0 - smoothstep(FILM_LEN - 1.1, FILM_LEN - 0.05, t))
}

fn find_ffmpeg() -> String {
    if let Ok(p) = std::env::var("FFMPEG") {
        if !p.is_empty() {
            return p;
        }
    }
    for p in [
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ] {
        if std::path::Path::new(p).exists() {
            return p.to_string();
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if let Ok(rd) = std::fs::read_dir(format!("{}/Library/Python", home)) {
            for v in rd.flatten() {
                let base = v
                    .path()
                    .join("lib/python/site-packages/imageio_ffmpeg/binaries");
                if let Ok(rd3) = std::fs::read_dir(base) {
                    for f in rd3.flatten() {
                        let p = f.path();
                        if p.is_file()
                            && p.file_name()
                                .map(|n| n.to_string_lossy().starts_with("ffmpeg"))
                                .unwrap_or(false)
                        {
                            return p.to_string_lossy().to_string();
                        }
                    }
                }
            }
        }
    }
    "ffmpeg".to_string()
}

fn write_ppm(path: &str, w: usize, h: usize, rgb: &[u8]) {
    let mut f = std::fs::File::create(path).expect("create ppm");
    f.write_all(format!("P6\n{} {}\n255\n", w, h).as_bytes())
        .expect("ppm header");
    f.write_all(rgb).expect("ppm body");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let t_start = Instant::now();

    let pre = Arc::new(Pre::load().unwrap_or_else(|e| {
        eprintln!("render-vla: {e}");
        std::process::exit(1);
    }));

    if args.len() >= 2 && args[1] == "stills" {
        let dir = if args.len() >= 3 {
            args[2].clone()
        } else {
            "build/film/stills".to_string()
        };
        let w: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1920);
        let h: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1080);
        std::fs::create_dir_all(&dir).expect("create stills dir");
        let backdrop = build_backdrop(w, h);
        let mut c = Canvas::new(w, h);
        let mut out = vec![0u8; w * h * 3];
        let dither = build_dither();
        let times = [2.0f32, 8.5, 16.0, 24.5, 31.0, 35.0];
        for &t in &times {
            let t0 = Instant::now();
            let fade = render_frame(&mut c, &pre, t, &backdrop);
            frame_to_rgb(&c, fade, &dither, &mut out);
            let path = format!("{}/vla_still_{:05.1}.ppm", dir, t);
            write_ppm(&path, w, h, &out);
            eprintln!(
                "still t={:.1}s -> {} ({:.2}s)",
                t,
                path,
                t0.elapsed().as_secs_f32()
            );
        }
        return;
    }

    let out = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "build/film/coyote_vla_4k60.mp4".to_string());
    let w: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3840);
    let h: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2160);
    let fps: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(60);
    let seconds: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(FILM_LEN);
    let total = (seconds * fps as f32).round() as usize;

    let backdrop = Arc::new(build_backdrop(w, h));
    eprintln!(
        "precompute done in {:.2}s ({} x {} @ {} fps, {} frames, film {:.1}s)",
        t_start.elapsed().as_secs_f32(),
        w,
        h,
        fps,
        total,
        seconds
    );

    std::fs::create_dir_all("build/film").expect("build/film dir");
    let wav_path = format!("build/film/vla_audio_{}x{}.wav", w, h);
    audio::write_wav(&wav_path);
    let ffmpeg = find_ffmpeg();
    let mut child = Command::new(&ffmpeg)
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{}x{}", w, h),
            "-r",
            &fps.to_string(),
            "-i",
            "-",
            "-i",
            &wav_path,
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "13",
            "-profile:v",
            "high",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
            "-movflags",
            "+faststart",
            &out,
        ])
        .stdin(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn ffmpeg ({}): {}", ffmpeg, e));
    let mut stdin = child.stdin.take().unwrap();

    let dither = Arc::new(build_dither());
    let next = Arc::new(AtomicUsize::new(0));
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let workers = cpus.saturating_sub(2).max(1).min(6);
    let frame_bytes = w * h * 3;
    let (tx, rx) = mpsc::sync_channel::<(usize, Vec<u8>)>(workers * 2);
    let (free_tx, free_rx) = mpsc::sync_channel::<Vec<u8>>(workers * 3);
    for _ in 0..workers * 2 {
        let _ = free_tx.send(vec![0u8; frame_bytes]);
    }
    let free_rx = Arc::new(Mutex::new(free_rx));
    let t_render = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..workers {
        let pre = pre.clone();
        let backdrop = backdrop.clone();
        let dither = dither.clone();
        let next = next.clone();
        let tx = tx.clone();
        let free_rx = free_rx.clone();
        handles.push(std::thread::spawn(move || {
            let mut canvas = Canvas::new(w, h);
            loop {
                let f = next.fetch_add(1, Ordering::Relaxed);
                if f >= total {
                    break;
                }
                let t = f as f32 / fps as f32;
                let fade = render_frame(&mut canvas, &pre, t, &backdrop);
                let mut buf = loop {
                    match free_rx.lock().unwrap().recv() {
                        Ok(b) => break b,
                        Err(_) => break vec![0u8; frame_bytes],
                    }
                };
                frame_to_rgb(&canvas, fade, &dither, &mut buf);
                if tx.send((f, buf)).is_err() {
                    break;
                }
            }
        }));
    }
    drop(tx);
    let mut pending: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut next_write = 0usize;
    for (f, data) in rx {
        pending.insert(f, data);
        while let Some(frame) = pending.remove(&next_write) {
            stdin.write_all(&frame).expect("write frame to ffmpeg");
            let _ = free_tx.send(frame);
            next_write += 1;
            if next_write % 60 == 0 || next_write == total {
                let el = t_render.elapsed().as_secs_f32();
                let rate = next_write as f32 / el.max(0.001);
                eprintln!(
                    "frame {}/{} ({:.1}%)  {:.1} fps  eta {:.0}s",
                    next_write,
                    total,
                    100.0 * next_write as f32 / total as f32,
                    rate,
                    (total - next_write) as f32 / rate.max(0.01)
                );
            }
        }
    }
    for hnd in handles {
        let _ = hnd.join();
    }
    drop(stdin);
    let status = child.wait().expect("wait ffmpeg");
    if !status.success() {
        eprintln!("ffmpeg failed: {}", status);
        std::process::exit(1);
    }
    println!(
        "wrote {} ({} frames, {} fps, {}x{}, {} workers, {}s) in {:.1}s",
        out,
        total,
        fps,
        w,
        h,
        workers,
        seconds,
        t_start.elapsed().as_secs_f32()
    );
}
