//! swarm_loop.rs — zero-allocation reversible swarm control loop.
//!
//! The 96-in / 64-out ANE policy graph is tiled over 16-drone squads.
//! With the default configuration (256 drones = 16 squads) or any validated
//! size up to 65,520 drones, every squad runs the same bit-exact policy in its
//! own vertical lane, for 1,024 ticks, with jamming windows, signed VR/radio
//! frames, fail-closed rollback, a geofence, a real hardware output link, and
//! a SHA-256 hash-chained flight ledger.

use std::fmt::Write as FmtWrite;
use std::io::{BufWriter, Write as IoWrite};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Instant;

use serde_json::json;
use sha2::{Digest, Sha256};

use crate::alloc_count::{ALLOC_COUNT, COUNTING};
use crate::ane_hwx_runner::{ParityResult, VlaPolicy};
use crate::config::{RunConfig, DEFAULT_TICKS, SQUAD_SIZE};
use crate::formation;
use crate::geofence::Geofence;
use crate::hardware::HardwareLink;
use crate::mesh::MeshModel;
use crate::safety::SafetyMonitor;
use crate::vr_operator::{RejectReason, Verdict, VrOperator, FRAME_LEN, KIND_OPERATOR, KIND_RADIO};

pub const TICKS: usize = DEFAULT_TICKS;
const RING_CAP: usize = 64;
const ATTACKS: usize = 372;
const OBST_INFLUENCE: i64 = 200;
const OBST_PSHIFT: i64 = 7;
const OBST_CSHIFT: i64 = 6;
const POLICY_SHIFT: i64 = 4;
const SLOT_K: i64 = 24;
const DRONE_RADIUS: i64 = 64;

#[derive(Clone, Copy)]
pub struct ScheduledFrame {
    pub bytes: [u8; FRAME_LEN],
    pub len: usize,
    pub jammed: bool,
}

#[derive(Clone)]
pub struct TraceTick {
    pub status: u8,
    pub kind: u8,
    pub intent: u8,
    pub state: Vec<i32>,
    pub deltas: Vec<i32>,
}

#[derive(Clone, Copy)]
pub struct LedgerEntry {
    pub prev: [u8; 32],
    pub hash: [u8; 32],
    pub state_digest: [u8; 32],
    pub tick: u32,
    pub status: u8,
    pub kind: u8,
    pub intent: u8,
}

const ZERO_LEDGER: LedgerEntry = LedgerEntry {
    prev: [0u8; 32],
    hash: [0u8; 32],
    state_digest: [0u8; 32],
    tick: 0,
    status: 0,
    kind: 0,
    intent: 0,
};

pub struct SwarmReport {
    pub drones: usize,
    pub squads: usize,
    pub ticks_run: usize,
    pub hot_loop_allocs: u64,
    pub live_ane_cpu_max_diff: f32,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub sensor_p50_ns: u64,
    pub sensor_p99_ns: u64,
    pub ane_p50_ns: u64,
    pub ane_p99_ns: u64,
    pub vr_p50_ns: u64,
    pub vr_p99_ns: u64,
    pub actuator_p50_ns: u64,
    pub actuator_p99_ns: u64,
    pub accepted_radio: u64,
    pub accepted_operator: u64,
    pub rejected: u64,
    pub rejected_spoofed: u64,
    pub rejected_replayed: u64,
    pub rejected_malformed: u64,
    pub rejected_yao: u64,
    pub rejected_jammed: u64,
    pub rollbacks: u64,
    pub xor_diff: i64,
    pub obstacle_collisions: u64,
    pub min_obstacle_margin2: i64,
    pub geofence_breaches: u64,
    pub min_geofence_margin: i64,
    pub safety_checks: u64,
    pub safety_violations: u64,
    pub safety_selftest: bool,
    pub hardware_packets: u64,
    pub hardware_frames: u64,
    pub hardware_suppressed: u64,
    pub hardware_errors: u64,
    pub intent_overrides: u64,
    pub actuator_abs_sum: u64,
    pub ledger_entries: usize,
    pub ledger_verified: bool,
    pub ledger_head: [u8; 32],
    pub trace: Vec<TraceTick>,
    pub ledger: Vec<LedgerEntry>,
    pub error_code: u32,
}

#[inline]
fn ashr8(x: i64) -> i64 {
    x >> 8
}

/// Build the 96-lane policy input for one 16-drone squad.
/// The local lane is measured relative to the squad lane offset, so every
/// squad sees the same exact-integer feature pattern as the proven 16-drone
/// course.
#[inline]
fn build_squad_features(
    tick: usize,
    squad: usize,
    drones: usize,
    state: &[i64],
    intent: u8,
    feat: &mut [i32; 96],
) {
    for k in 0..64usize {
        let depth = ((tick as i32 * 3 + k as i32 * 5 + ((k as i32) >> 3) * 7) % 9) - 4;
        let flow = ((tick as i32 * 7 + k as i32 * 3 + 2) % 9) - 4;
        feat[k] = (depth + flow) / 2;
    }
    let lane_y = formation::lane_offset_y(squad);
    let base = squad * SQUAD_SIZE;
    for local in 0..SQUAD_SIZE {
        let g = base + local;
        let y_local = state[drones + g] - lane_y;
        let v = ((state[g] >> 9)
            ^ (y_local >> 9)
            ^ (state[2 * drones + g] >> 7)
            ^ (state[3 * drones + g] >> 7)) as i32;
        feat[64 + local] = (v & 7) - 4;
    }
    for i in 0..16usize {
        feat[80 + i] = 0;
    }
    feat[80 + (intent as usize & 15)] = 1;
}

/// Add or subtract one tick's velocity update for every squad.
fn apply_velocity_update(
    state: &mut [i64],
    drones: usize,
    squads: usize,
    tick: u32,
    deltas: &[i32],
    forward: bool,
) {
    let center = formation::center_x(tick, TICKS);
    for s in 0..squads {
        let lane_y = formation::lane_offset_y(s);
        let base = s * SQUAD_SIZE;
        let mut sx = 0i64;
        let mut sy = 0i64;
        for local in 0..SQUAD_SIZE {
            let g = base + local;
            sx = sx.wrapping_add(state[g]);
            sy = sy.wrapping_add(state[drones + g].wrapping_sub(lane_y));
        }
        for local in 0..SQUAD_SIZE {
            let g = base + local;
            let x = state[g];
            let y_local = state[drones + g].wrapping_sub(lane_y);
            let target_x = center + formation::slot_qx(local);
            let spring_x = target_x / 3;
            let spring_y = formation::slot_qy(local) / 3;
            let mut fx = x
                .wrapping_shl(4)
                .wrapping_sub(sx)
                .wrapping_sub(SLOT_K.wrapping_mul(x.wrapping_sub(spring_x)));
            let mut fy = y_local
                .wrapping_shl(4)
                .wrapping_sub(sy)
                .wrapping_sub(SLOT_K.wrapping_mul(y_local.wrapping_sub(spring_y)));
            for o in &formation::BASE_OBSTACLES {
                let dx = x - o.0;
                let dy = y_local - o.1;
                let d2 = dx.wrapping_mul(dx).wrapping_add(dy.wrapping_mul(dy));
                let r = o.2 + OBST_INFLUENCE;
                let r2 = r * r;
                if d2 < r2 {
                    let push = (r2 - d2) >> OBST_PSHIFT;
                    fx = fx.wrapping_add((dx.wrapping_mul(push)) >> OBST_CSHIFT);
                    fy = fy.wrapping_add((dy.wrapping_mul(push)) >> OBST_CSHIFT);
                }
            }
            let roll = (deltas[4 * g + 1] as i64) >> POLICY_SHIFT;
            let pitch = (deltas[4 * g + 2] as i64) >> POLICY_SHIFT;
            let dvx = ashr8(fx).wrapping_add(roll);
            let dvy = ashr8(fy).wrapping_add(pitch);
            if forward {
                state[2 * drones + g] = state[2 * drones + g].wrapping_add(dvx);
                state[3 * drones + g] = state[3 * drones + g].wrapping_add(dvy);
            } else {
                state[2 * drones + g] = state[2 * drones + g].wrapping_sub(dvx);
                state[3 * drones + g] = state[3 * drones + g].wrapping_sub(dvy);
            }
        }
    }
}

#[inline]
fn step_forward(state: &mut [i64], drones: usize, squads: usize, tick: u32, deltas: &[i32]) {
    apply_velocity_update(state, drones, squads, tick, deltas, true);
    for d in 0..drones {
        state[d] = state[d].wrapping_add(state[2 * drones + d]);
        state[drones + d] = state[drones + d].wrapping_add(state[3 * drones + d]);
    }
}

#[inline]
fn step_inverse(state: &mut [i64], drones: usize, squads: usize, tick: u32, deltas: &[i32]) {
    for d in 0..drones {
        state[d] = state[d].wrapping_sub(state[2 * drones + d]);
        state[drones + d] = state[drones + d].wrapping_sub(state[3 * drones + d]);
    }
    apply_velocity_update(state, drones, squads, tick, deltas, false);
}

pub struct SwarmLoop {
    pub policy: VlaPolicy,
    pub vr: VrOperator,
    pub drones: usize,
    pub squads: usize,
    state: Vec<i64>,
    pre_state: Vec<i64>,
    intent: u8,
    hardware: Option<HardwareLink>,
    ring: Vec<ScheduledFrame>,
    ring_head: usize,
    ring_tail: usize,
    ring_len: usize,
    safety: SafetyMonitor,
    geofence: Geofence,
}

impl SwarmLoop {
    pub fn new(policy: VlaPolicy, vr: VrOperator, drones: usize) -> Self {
        let squads = drones / SQUAD_SIZE;
        SwarmLoop {
            policy,
            vr,
            drones,
            squads,
            state: formation::initial_state(drones, squads),
            pre_state: vec![0i64; drones * 4],
            intent: 0,
            hardware: None,
            ring: vec![
                ScheduledFrame {
                    bytes: [0u8; FRAME_LEN],
                    len: FRAME_LEN,
                    jammed: false,
                };
                RING_CAP
            ],
            ring_head: 0,
            ring_tail: 0,
            ring_len: 0,
            safety: SafetyMonitor::new(),
            geofence: Geofence::for_swarm(squads),
        }
    }

    pub fn with_hardware(mut self, hardware: Option<HardwareLink>) -> Self {
        self.hardware = hardware;
        self
    }

    #[inline]
    fn pop_frame(
        &mut self,
        schedule: &[ScheduledFrame],
        next_sched: &mut usize,
        out: &mut ScheduledFrame,
    ) {
        if self.ring_len == 0 {
            let batch = (TICKS - *next_sched).min(RING_CAP);
            for _ in 0..batch {
                let tail = self.ring_tail;
                self.ring[tail] = schedule[*next_sched];
                self.ring_tail = (tail + 1) % RING_CAP;
                self.ring_len += 1;
                *next_sched += 1;
            }
        }
        let head = self.ring_head;
        *out = self.ring[head];
        self.ring_head = (head + 1) % RING_CAP;
        self.ring_len -= 1;
    }

    pub fn run_hot_loop(&mut self, schedule: &[ScheduledFrame]) -> SwarmReport {
        let state_words = self.drones * 4;
        let delta_words = self.drones * 4;
        let mut trace: Vec<TraceTick> = (0..TICKS)
            .map(|_| TraceTick {
                status: 0,
                kind: 0,
                intent: 0,
                state: vec![0i32; state_words],
                deltas: vec![0i32; delta_words],
            })
            .collect();
        let mut ledger = vec![ZERO_LEDGER; TICKS];
        let mut total_ns = vec![0u64; TICKS];
        let mut sensor_ns = vec![0u64; TICKS];
        let mut ane_ns = vec![0u64; TICKS];
        let mut vr_ns = vec![0u64; TICKS];
        let mut act_ns = vec![0u64; TICKS];
        let mut deltas = vec![0i32; delta_words];
        let mut squad_deltas = [0i32; 64];
        let mut feat = [0i32; 96];

        let mut prev_hash = [0u8; 32];
        let mut next_sched = 0usize;
        let mut xor_acc = 0i64;
        let mut live_max = 0f32;
        let mut obstacle_collisions = 0u64;
        let mut min_margin2 = i64::MAX;
        let mut geofence_breaches = 0u64;
        let mut min_geofence_margin = i64::MAX;
        let mut accepted_radio = 0u64;
        let mut accepted_operator = 0u64;
        let mut rejected = 0u64;
        let mut rejected_spoofed = 0u64;
        let mut rejected_replayed = 0u64;
        let mut rejected_malformed = 0u64;
        let mut rejected_yao = 0u64;
        let mut rejected_jammed = 0u64;
        let mut rollbacks = 0u64;
        let mut intent_overrides = 0u64;
        let mut actuator_abs_sum = 0u64;
        let mut hardware_packets = 0u64;
        let mut hardware_frames = 0u64;
        let mut hardware_suppressed = 0u64;
        let mut hardware_errors = 0u64;
        let mut ticks_run = 0usize;
        let mut error_code = 0u32;

        COUNTING.store(true, Ordering::SeqCst);
        let alloc0 = ALLOC_COUNT.load(Ordering::Relaxed);
        for tick in 0..TICKS {
            let t_tick = Instant::now();

            // sensor_ingest
            let t_sensor = Instant::now();
            let mut frame = ScheduledFrame {
                bytes: [0u8; FRAME_LEN],
                len: FRAME_LEN,
                jammed: false,
            };
            self.pop_frame(schedule, &mut next_sched, &mut frame);
            let sensor_dt = t_sensor.elapsed().as_nanos() as u64;

            // ane_hwx_eval: one tiled policy pass per 16-drone squad
            let t_ane = Instant::now();
            let mut inference_failed = false;
            for squad in 0..self.squads {
                build_squad_features(
                    tick,
                    squad,
                    self.drones,
                    &self.state,
                    self.intent,
                    &mut feat,
                );
                match self.policy.infer_ane_and_cpu(&feat, &mut squad_deltas) {
                    Ok(d) => {
                        if d > live_max {
                            live_max = d;
                        }
                    }
                    Err(_) => {
                        error_code = 1;
                        inference_failed = true;
                        break;
                    }
                }
                let off = 4 * squad * SQUAD_SIZE;
                deltas[off..off + 64].copy_from_slice(&squad_deltas);
            }
            let ane_dt = t_ane.elapsed().as_nanos() as u64;
            if inference_failed {
                break;
            }

            // vr_verify_rollback
            let t_vr = Instant::now();
            let mut accepted = false;
            let status: u8;
            let mut kind = 0u8;
            if frame.jammed {
                rejected += 1;
                rejected_jammed += 1;
                status = RejectReason::Jammed.code();
            } else {
                match self.vr.verify(&frame.bytes, frame.len, tick as u32) {
                    Verdict::Accepted {
                        kind: k,
                        intent: it,
                    } => {
                        accepted = true;
                        kind = k;
                        if k == KIND_OPERATOR {
                            status = 1;
                            accepted_operator += 1;
                            let ni = it & 15;
                            if ni != self.intent {
                                self.intent = ni;
                                intent_overrides += 1;
                            }
                        } else {
                            status = 0;
                            accepted_radio += 1;
                        }
                    }
                    Verdict::Rejected { reason } => {
                        rejected += 1;
                        status = reason.code();
                        match reason {
                            RejectReason::Spoofed => rejected_spoofed += 1,
                            RejectReason::Replayed => rejected_replayed += 1,
                            RejectReason::Malformed => rejected_malformed += 1,
                            RejectReason::YaoGarbled => rejected_yao += 1,
                            RejectReason::Jammed => rejected_jammed += 1,
                        }
                    }
                }
            }
            let action_ok = self.safety.review(&deltas);
            let committed = accepted && action_ok;
            if !committed {
                // Tentative update followed by bit-exact uncall rollback.
                self.pre_state.copy_from_slice(&self.state);
                step_forward(
                    &mut self.state,
                    self.drones,
                    self.squads,
                    tick as u32,
                    &deltas,
                );
                step_inverse(
                    &mut self.state,
                    self.drones,
                    self.squads,
                    tick as u32,
                    &deltas,
                );
                let mut x = 0i64;
                for k in 0..state_words {
                    x |= self.state[k] ^ self.pre_state[k];
                }
                xor_acc |= x;
                rollbacks += 1;
            } else {
                step_forward(
                    &mut self.state,
                    self.drones,
                    self.squads,
                    tick as u32,
                    &deltas,
                );
                for j in 0..delta_words {
                    actuator_abs_sum =
                        actuator_abs_sum.wrapping_add(deltas[j].unsigned_abs() as u64);
                }
            }

            // Obstacle clearance and geofence audit on the live state.
            for s in 0..self.squads {
                let lane_y = formation::lane_offset_y(s);
                let base = s * SQUAD_SIZE;
                for local in 0..SQUAD_SIZE {
                    let g = base + local;
                    let x = self.state[g];
                    let y = self.state[self.drones + g];
                    let y_local = y.wrapping_sub(lane_y);
                    if !self.geofence.contains(x, y) {
                        geofence_breaches += 1;
                    }
                    let gm = self.geofence.margin(x, y);
                    if gm < min_geofence_margin {
                        min_geofence_margin = gm;
                    }
                    for o in &formation::BASE_OBSTACLES {
                        let dx = x - o.0;
                        let dy = y_local - o.1;
                        let rr = o.2 + DRONE_RADIUS;
                        let margin2 = dx * dx + dy * dy - rr * rr;
                        if margin2 < 0 {
                            obstacle_collisions += 1;
                        }
                        if margin2 < min_margin2 {
                            min_margin2 = margin2;
                        }
                    }
                }
            }
            let vr_dt = t_vr.elapsed().as_nanos() as u64;

            // Real hardware output link: one squad output per tick.
            if let Some(hw) = self.hardware.as_mut() {
                let state = &self.state;
                for squad in 0..self.squads {
                    match hw.emit_squad(
                        tick as u32,
                        status,
                        self.squads,
                        squad,
                        state,
                        self.drones,
                        &deltas,
                        committed,
                    ) {
                        Ok((n, suppressed)) => {
                            hardware_packets += 1;
                            hardware_frames += n;
                            hardware_suppressed += suppressed;
                        }
                        Err(_) => {
                            hardware_errors += 1;
                            error_code = 2;
                            break;
                        }
                    }
                }
                if hardware_errors > 0 {
                    break;
                }
            }

            // actuator_outflow + hash-chained witness entry
            let t_act = Instant::now();
            {
                let tr = &mut trace[tick];
                tr.status = status;
                tr.kind = kind;
                tr.intent = self.intent;
                for k in 0..state_words {
                    tr.state[k] = self.state[k] as i32;
                }
                tr.deltas.copy_from_slice(&deltas);
            }

            let mut hsd = Sha256::new();
            for k in 0..state_words {
                hsd.update(self.state[k].to_le_bytes());
            }
            for j in 0..delta_words {
                hsd.update(deltas[j].to_le_bytes());
            }
            let mut state_digest = [0u8; 32];
            state_digest.copy_from_slice(&hsd.finalize());

            let mut hc = Sha256::new();
            hc.update(prev_hash);
            hc.update((tick as u32).to_le_bytes());
            hc.update([status, kind, self.intent]);
            hc.update(state_digest);
            let mut hash = [0u8; 32];
            hash.copy_from_slice(&hc.finalize());

            ledger[tick] = LedgerEntry {
                prev: prev_hash,
                hash,
                state_digest,
                tick: tick as u32,
                status,
                kind,
                intent: self.intent,
            };
            prev_hash = hash;
            let act_dt = t_act.elapsed().as_nanos() as u64;

            total_ns[tick] = t_tick.elapsed().as_nanos() as u64;
            sensor_ns[tick] = sensor_dt;
            ane_ns[tick] = ane_dt;
            vr_ns[tick] = vr_dt;
            act_ns[tick] = act_dt;
            ticks_run = tick + 1;
        }
        let alloc1 = ALLOC_COUNT.load(Ordering::Relaxed);
        COUNTING.store(false, Ordering::SeqCst);
        let hot_loop_allocs = alloc1.saturating_sub(alloc0);

        // Chain verification over the captured trace + ledger.
        let mut ledger_verified = ticks_run == TICKS;
        let mut chain_prev = [0u8; 32];
        for i in 0..ticks_run {
            let e = ledger[i];
            if e.prev != chain_prev {
                ledger_verified = false;
            }
            let tr = &trace[i];
            if (tr.status, tr.kind, tr.intent) != (e.status, e.kind, e.intent) {
                ledger_verified = false;
            }
            let mut hsd = Sha256::new();
            for k in 0..state_words {
                hsd.update((tr.state[k] as i64).to_le_bytes());
            }
            for j in 0..delta_words {
                hsd.update(tr.deltas[j].to_le_bytes());
            }
            let mut sd = [0u8; 32];
            sd.copy_from_slice(&hsd.finalize());
            if sd != e.state_digest {
                ledger_verified = false;
            }
            let mut hc = Sha256::new();
            hc.update(e.prev);
            hc.update(e.tick.to_le_bytes());
            hc.update([e.status, e.kind, e.intent]);
            hc.update(e.state_digest);
            let mut hh = [0u8; 32];
            hh.copy_from_slice(&hc.finalize());
            if hh != e.hash {
                ledger_verified = false;
            }
            chain_prev = e.hash;
        }
        if ticks_run == 0 {
            ledger_verified = false;
        }

        let n = ticks_run;
        let pct = |v: &mut [u64], p: usize| -> u64 {
            if n == 0 {
                return 0;
            }
            v[..n].sort_unstable();
            v[(n - 1) * p / 100]
        };
        let max_ns = if n == 0 {
            0
        } else {
            let mut m = 0u64;
            for &v in &total_ns[..n] {
                if v > m {
                    m = v;
                }
            }
            m
        };
        let p50_ns = pct(&mut total_ns, 50);
        let p99_ns = pct(&mut total_ns, 99);
        let sensor_p50 = pct(&mut sensor_ns, 50);
        let sensor_p99 = pct(&mut sensor_ns, 99);
        let ane_p50 = pct(&mut ane_ns, 50);
        let ane_p99 = pct(&mut ane_ns, 99);
        let vr_p50 = pct(&mut vr_ns, 50);
        let vr_p99 = pct(&mut vr_ns, 99);
        let act_p50 = pct(&mut act_ns, 50);
        let act_p99 = pct(&mut act_ns, 99);

        SwarmReport {
            drones: self.drones,
            squads: self.squads,
            ticks_run,
            hot_loop_allocs,
            live_ane_cpu_max_diff: live_max,
            p50_ms: p50_ns as f64 / 1e6,
            p99_ms: p99_ns as f64 / 1e6,
            max_ms: max_ns as f64 / 1e6,
            sensor_p50_ns: sensor_p50,
            sensor_p99_ns: sensor_p99,
            ane_p50_ns: ane_p50,
            ane_p99_ns: ane_p99,
            vr_p50_ns: vr_p50,
            vr_p99_ns: vr_p99,
            actuator_p50_ns: act_p50,
            actuator_p99_ns: act_p99,
            accepted_radio,
            accepted_operator,
            rejected,
            rejected_spoofed,
            rejected_replayed,
            rejected_malformed,
            rejected_yao,
            rejected_jammed,
            rollbacks,
            xor_diff: xor_acc,
            obstacle_collisions,
            min_obstacle_margin2: min_margin2,
            geofence_breaches,
            min_geofence_margin,
            safety_checks: self.safety.checks,
            safety_violations: self.safety.violations,
            safety_selftest: self.safety.selftest,
            hardware_packets,
            hardware_frames,
            hardware_suppressed,
            hardware_errors,
            intent_overrides,
            actuator_abs_sum,
            ledger_entries: ticks_run,
            ledger_verified,
            ledger_head: chain_prev,
            trace,
            ledger,
            error_code,
        }
    }
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex_bytes(&h.finalize())
}

fn build_schedule(vr: &VrOperator, drones: usize, squads: usize) -> Vec<ScheduledFrame> {
    let zero = ScheduledFrame {
        bytes: [0u8; FRAME_LEN],
        len: FRAME_LEN,
        jammed: false,
    };
    let mut schedule = vec![zero; TICKS];
    let mut attack_mask = vec![false; TICKS];
    let mut attack_ticks = vec![0usize; ATTACKS];
    for (k, slot) in attack_ticks.iter_mut().enumerate() {
        *slot = 16 + (k * (TICKS - 32)) / ATTACKS;
        attack_mask[*slot] = true;
    }
    let mesh = MeshModel::new(squads);
    for t in 0..TICKS {
        let kind = if t % 3 == 0 {
            KIND_RADIO
        } else {
            KIND_OPERATOR
        };
        let intent = ((t / 64) % 16) as u8;
        let mut jammed = false;
        if !attack_mask[t] && mesh.jammed_squad(t).is_some() {
            jammed = true;
        }
        let node = (t * 17) % drones;
        schedule[t] = ScheduledFrame {
            bytes: vr.build_packet(node, kind, intent, t as u32, false),
            len: FRAME_LEN,
            jammed,
        };
    }
    for (k, &t) in attack_ticks.iter().enumerate() {
        let atype = (k % 4) as u8;
        let kind = if k % 2 == 0 {
            KIND_OPERATOR
        } else {
            KIND_RADIO
        };
        let intent = ((t / 64) % 16) as u8;
        let mut p = vr.build_packet(0, kind, intent, t as u32, atype == 3);
        let mut len = FRAME_LEN;
        match atype {
            0 => {
                if (k / 4) % 2 == 0 {
                    VrOperator::corrupt_signature(&mut p);
                } else {
                    VrOperator::corrupt_node(&mut p);
                }
            }
            1 => {
                // Valid signature from an earlier tick -> replay window rejects.
                p = vr.build_packet(0, KIND_OPERATOR, 0, 1, false);
            }
            2 => {
                VrOperator::corrupt_magic(&mut p);
                len = FRAME_LEN - 1;
            }
            3 => { /* built with corrupt_yao: signature valid, gate fails */ }
            _ => {}
        }
        schedule[t] = ScheduledFrame {
            bytes: p,
            len,
            jammed: false,
        };
    }
    schedule
}

fn write_trace(path: &Path, report: &SwarmReport, drones: usize) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    let state_words = drones * 4;
    let delta_words = drones * 4;
    let record_size = 8 + 4 * (state_words + delta_words);
    w.write_all(b"VLATR1\0\0").map_err(|e| e.to_string())?;
    w.write_all(&2u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(report.ticks_run as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(record_size as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(drones as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    for t in 0..report.ticks_run {
        let tr = &report.trace[t];
        w.write_all(&(tr.status as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&[tr.kind, tr.intent, 0, 0])
            .map_err(|e| e.to_string())?;
        for k in 0..state_words {
            w.write_all(&tr.state[k].to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        for j in 0..delta_words {
            w.write_all(&tr.deltas[j].to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn run_proof(config: &RunConfig) -> Result<(), String> {
    let root = &config.root;
    std::env::set_current_dir(root).map_err(|e| format!("chdir {}: {e}", root.display()))?;
    let build_root = "build";
    let cy_src = "cy/vla_policy.cy";
    let mut policy = VlaPolicy::build(cy_src, build_root)?;
    let parity: ParityResult = policy.run_parity(24)?;
    let cy_sha = policy.cy_sha256.clone();
    let hwx_sha = policy.hwx_sha256.clone();
    let weights_sha = policy.weights_sha256.clone();
    let hwx_path = policy.hwx_path.clone();
    let hwx_bytes = policy.hwx_bytes;
    let weights_path = policy.weights_path.clone();

    let drones = config.drones;
    let squads = config.squads();
    let key_mode = config.key_seed_mode;
    let vr = VrOperator::new_with_seed(drones, Some(config.key_seed))?;
    let key_root = vr.key_root;
    let schedule = build_schedule(&vr, drones, squads);
    let hardware = match config.hardware.as_ref() {
        Some(t) => Some(HardwareLink::open(t)?),
        None => None,
    };
    let mut swarm = SwarmLoop::new(policy, vr, drones).with_hardware(hardware);
    let report = swarm.run_hot_loop(&schedule);

    std::fs::create_dir_all("witness").map_err(|e| format!("witness dir: {e}"))?;
    let trace_path = Path::new("witness/vla_trace.bin");
    let ledger_path = Path::new("witness/vla_flight_ledger.jsonl");
    let cert_path = Path::new("witness/vla_certificate.json");
    write_trace(trace_path, &report, drones)?;
    let trace_bytes =
        std::fs::read(trace_path).map_err(|e| format!("read {}: {e}", trace_path.display()))?;
    let trace_sha = sha256_hex(&trace_bytes);

    let mut ledger_text = String::with_capacity(report.ticks_run * 210);
    for i in 0..report.ticks_run {
        let e = report.ledger[i];
        let _ = writeln!(
            &mut ledger_text,
            "{{\"tick\":{},\"status\":{},\"kind\":{},\"intent\":{},\"prev\":\"{}\",\"state\":\"{}\",\"hash\":\"{}\"}}",
            e.tick,
            e.status,
            e.kind,
            e.intent,
            hex_bytes(&e.prev),
            hex_bytes(&e.state_digest),
            hex_bytes(&e.hash)
        );
    }
    std::fs::write(ledger_path, ledger_text.as_bytes()).map_err(|e| e.to_string())?;
    let ledger_sha = sha256_hex(ledger_text.as_bytes());
    let ledger_head = hex_bytes(&report.ledger_head);

    let parity_ok = parity.mismatches == 0
        && parity.max_abs_diff_ane_gpu == 0.0
        && parity.max_abs_diff_ane_cpu == 0.0
        && parity.max_abs_diff_gpu_cpu == 0.0
        && report.live_ane_cpu_max_diff == 0.0;
    let alloc_ok = report.hot_loop_allocs == 0;
    let p50_limit = 0.5 + 0.25 * squads as f64;
    let p99_limit = 1.0 + 0.50 * squads as f64;
    let latency_ok =
        report.p50_ms < p50_limit && report.p99_ms < p99_limit && report.p50_ms <= report.p99_ms;
    let attack_total = ATTACKS as u64 + report.rejected_jammed;
    let attack_ok = report.rejected == attack_total
        && report.rollbacks == attack_total
        && report.xor_diff == 0
        && report.rejected_spoofed == 93
        && report.rejected_replayed == 93
        && report.rejected_malformed == 93
        && report.rejected_yao == 93
        && report.rejected_jammed > 0;
    let collision_ok = report.obstacle_collisions == 0 && report.geofence_breaches == 0;
    let safety_ok = report.safety_selftest
        && report.safety_violations == 0
        && report.safety_checks == TICKS as u64;
    let mesh_ok = report.rejected_jammed > 0;
    let ledger_ok = report.ledger_verified && report.ledger_entries == TICKS;
    let hardware_label = match config.hardware.as_ref() {
        Some(t) => t.label(),
        None => "none".to_string(),
    };
    let is_mavlink = hardware_label.starts_with("mavlink:");
    let hardware_ok = if config.hardware.is_none() {
        report.hardware_errors == 0
            && report.hardware_packets == 0
            && report.hardware_frames == 0
            && report.hardware_suppressed == 0
    } else {
        report.hardware_errors == 0
            && report.hardware_packets == (TICKS * squads) as u64
            && report.hardware_frames > 0
            && (!is_mavlink || report.hardware_suppressed > 0)
    };
    let run_ok = report.ticks_run == TICKS && report.error_code == 0;
    let all_ok = parity_ok
        && alloc_ok
        && latency_ok
        && attack_ok
        && collision_ok
        && safety_ok
        && mesh_ok
        && ledger_ok
        && hardware_ok
        && run_ok;

    let cert = json!({
        "schema": "coyote-vla-certificate-v2",
        "engine": "coyote-vla",
        "title": "Bare-Metal Apple Neural Engine Vision-Language-Action & Reversible Swarm Control Engine",
        "deployment": {
            "drones": drones,
            "squads": squads,
            "ticks": report.ticks_run,
            "key_mode": key_mode,
            "key_root_sha256": hex_bytes(&key_root),
            "mesh": "jamming_resilient_squad_mesh",
            "hardware_target": hardware_label,
            "frame_version": 2
        },
        "source": {
            "cy_source": cy_src,
            "cy_source_sha256": cy_sha,
            "weights": weights_path,
            "weights_sha256": weights_sha,
            "hwx_binary": hwx_path,
            "hwx_binary_sha256": hwx_sha,
            "hwx_binary_bytes": hwx_bytes
        },
        "proofs": {
            "ticks": report.ticks_run,
            "drones": drones,
            "squads": squads,
            "hot_loop_allocs": report.hot_loop_allocs,
            "three_plane_vectors": parity.vectors,
            "three_plane_mismatches": parity.mismatches,
            "ane_hwx_vs_metal_vs_cpu_max_abs_diff": parity.max_abs_diff_ane_gpu.max(parity.max_abs_diff_ane_cpu).max(parity.max_abs_diff_gpu_cpu),
            "ane_vs_cpu_live_max_abs_diff": report.live_ane_cpu_max_diff,
            "p50_ms": report.p50_ms,
            "p99_ms": report.p99_ms,
            "max_ms": report.max_ms,
            "rejected_packets": report.rejected,
            "rejected_attacks": ATTACKS,
            "jammed_packets": report.rejected_jammed,
            "rollbacks": report.rollbacks,
            "xor_diff": report.xor_diff,
            "obstacle_collisions": report.obstacle_collisions,
            "min_obstacle_margin2_q16": report.min_obstacle_margin2,
            "geofence_breaches": report.geofence_breaches,
            "min_geofence_margin_q16": report.min_geofence_margin,
            "safety_checks": report.safety_checks,
            "safety_violations": report.safety_violations,
            "safety_selftest": report.safety_selftest,
            "hardware_packets": report.hardware_packets,
            "hardware_frames": report.hardware_frames,
            "hardware_suppressed": report.hardware_suppressed,
            "hardware_errors": report.hardware_errors,
            "mesh_verified": mesh_ok,
            "intent_overrides": report.intent_overrides,
            "accepted_operator": report.accepted_operator,
            "accepted_radio": report.accepted_radio,
            "actuator_abs_sum": report.actuator_abs_sum,
            "ledger_entries": report.ledger_entries,
            "ledger_verified": report.ledger_verified,
            "ledger_head_sha256": ledger_head,
            "ledger_file": "witness/vla_flight_ledger.jsonl",
            "ledger_sha256": ledger_sha,
            "trace_file": "witness/vla_trace.bin",
            "trace_sha256": trace_sha,
            "trace_format": "v2"
        },
        "rejections": {
            "spoofed": report.rejected_spoofed,
            "replayed": report.rejected_replayed,
            "malformed": report.rejected_malformed,
            "yao_garbled": report.rejected_yao,
            "jammed": report.rejected_jammed,
            "total": report.rejected
        },
        "phase_ns": {
            "sensor_ingest_p50": report.sensor_p50_ns,
            "sensor_ingest_p99": report.sensor_p99_ns,
            "ane_hwx_eval_p50": report.ane_p50_ns,
            "ane_hwx_eval_p99": report.ane_p99_ns,
            "vr_verify_rollback_p50": report.vr_p50_ns,
            "vr_verify_rollback_p99": report.vr_p99_ns,
            "actuator_outflow_p50": report.actuator_p50_ns,
            "actuator_outflow_p99": report.actuator_p99_ns
        },
        "verdict": if all_ok { "pass" } else { "fail" }
    });
    let cert_text = serde_json::to_string_pretty(&cert).map_err(|e| e.to_string())?;
    std::fs::write(cert_path, cert_text.as_bytes()).map_err(|e| e.to_string())?;

    println!(
        "COYOTE_VLA_POLICY source={} hwx={} hwx_bytes={} ane_hwx_macho=1",
        cy_src, hwx_path, hwx_bytes
    );
    println!(
        "COYOTE_VLA_PARITY vectors={} mismatches={} ane_hwx_vs_metal_vs_cpu_max_abs_diff={:.6} ane_vs_cpu_live_max_abs_diff={:.6}",
        parity.vectors,
        parity.mismatches,
        parity
            .max_abs_diff_ane_gpu
            .max(parity.max_abs_diff_ane_cpu)
            .max(parity.max_abs_diff_gpu_cpu),
        parity.max_abs_diff_ane_cpu.max(report.live_ane_cpu_max_diff)
    );
    println!(
        "COYOTE_VLA_PROOF ticks={} drones={} squads={} hot_loop_allocs={} parity_max_abs_diff={:.6} p50_ms={:.6} p99_ms={:.6} max_ms={:.6} rejected={} jammed={} rollbacks={} xor_diff={} obstacle_collisions={} geofence_breaches={} safety_violations={} mesh_verified={} ledger_verified={} ledger_entries={} ledger_head={}",
        report.ticks_run,
        report.drones,
        report.squads,
        report.hot_loop_allocs,
        parity
            .max_abs_diff_ane_gpu
            .max(parity.max_abs_diff_ane_cpu)
            .max(parity.max_abs_diff_gpu_cpu)
            .max(report.live_ane_cpu_max_diff),
        report.p50_ms,
        report.p99_ms,
        report.max_ms,
        report.rejected,
        report.rejected_jammed,
        report.rollbacks,
        report.xor_diff,
        report.obstacle_collisions,
        report.geofence_breaches,
        report.safety_violations,
        mesh_ok,
        report.ledger_verified,
        report.ledger_entries,
        ledger_head
    );
    println!(
        "COYOTE_VLA_REJECTIONS spoofed={} replayed={} malformed={} yao_garbled={} jammed={} total={}",
        report.rejected_spoofed,
        report.rejected_replayed,
        report.rejected_malformed,
        report.rejected_yao,
        report.rejected_jammed,
        report.rejected
    );
    println!(
        "COYOTE_VLA_PHASES sensor_p50_ns={} ane_p50_ns={} vr_p50_ns={} actuator_p50_ns={} sensor_p99_ns={} ane_p99_ns={} vr_p99_ns={} actuator_p99_ns={}",
        report.sensor_p50_ns,
        report.ane_p50_ns,
        report.vr_p50_ns,
        report.actuator_p50_ns,
        report.sensor_p99_ns,
        report.ane_p99_ns,
        report.vr_p99_ns,
        report.actuator_p99_ns
    );
    println!(
        "COYOTE_VLA_HARDWARE target={} packets={} frames={} suppressed={} errors={}",
        hardware_label,
        report.hardware_packets,
        report.hardware_frames,
        report.hardware_suppressed,
        report.hardware_errors
    );
    println!("COYOTE_VLA_CERTIFICATE {}", cert_path.display());

    if !all_ok {
        let mut reasons: Vec<&str> = Vec::new();
        if !run_ok {
            reasons.push("run");
        }
        if !parity_ok {
            reasons.push("parity");
        }
        if !alloc_ok {
            reasons.push("allocs");
        }
        if !latency_ok {
            reasons.push("latency");
        }
        if !attack_ok {
            reasons.push("attack");
        }
        if !collision_ok {
            reasons.push("collision");
        }
        if !safety_ok {
            reasons.push("safety");
        }
        if !mesh_ok {
            reasons.push("mesh");
        }
        if !ledger_ok {
            reasons.push("ledger");
        }
        if !hardware_ok {
            reasons.push("hardware");
        }
        return Err(format!("proof gates failed: {}", reasons.join(",")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_then_inverse_is_bit_exact_for_256_drones() {
        let drones = 256usize;
        let squads = drones / SQUAD_SIZE;
        let mut state = formation::initial_state(drones, squads);
        for (i, word) in state.iter_mut().enumerate() {
            *word = word.wrapping_mul(3).wrapping_add(i as i64 * 17);
        }
        let original = state.clone();
        let deltas: Vec<i32> = (0..drones * 4)
            .map(|i| ((i as i32 * 37) % 23) - 11)
            .collect();
        for tick in 0..8u32 {
            step_forward(&mut state, drones, squads, tick, &deltas);
            step_inverse(&mut state, drones, squads, tick, &deltas);
            assert_eq!(state, original, "rollback differs at tick {tick}");
        }
    }

    #[test]
    fn squad_feature_intent_is_one_hot_and_matches_across_lanes() {
        let drones = 256usize;
        let squads = drones / SQUAD_SIZE;
        let state = formation::initial_state(drones, squads);
        let mut f0 = [0i32; 96];
        let mut f5 = [0i32; 96];
        build_squad_features(7, 0, drones, &state, 3, &mut f0);
        build_squad_features(7, 5, drones, &state, 3, &mut f5);
        assert_eq!(f0[80..96].iter().filter(|&&v| v == 1).count(), 1);
        assert_eq!(f0[83], 1);
        assert_eq!(f0, f5, "squad lanes must see identical local features");
    }
}
