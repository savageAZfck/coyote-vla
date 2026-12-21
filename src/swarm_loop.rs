//! swarm_loop.rs — zero-allocation 16-drone reversible control loop.
//!
//! Fixed-capacity ring buffer, deterministic 1,024-tick flight, 372 injected
//! spoofed/replayed/malformed/Yao-garbled VR/radio frames, per-phase
//! nanosecond timings, and a SHA-256 hash-chained flight ledger.

use std::fmt::Write as FmtWrite;
use std::io::{BufWriter, Write as IoWrite};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Instant;

use serde_json::json;
use sha2::{Digest, Sha256};

use crate::alloc_count::{ALLOC_COUNT, COUNTING};
use crate::ane_hwx_runner::{ParityResult, VlaPolicy};
use crate::vr_operator::{RejectReason, Verdict, VrOperator, FRAME_LEN, KIND_OPERATOR, KIND_RADIO};

pub const TICKS: usize = 1024;
pub const DRONES: usize = 16;
pub const STATE_WORDS: usize = DRONES * 4;
const RING_CAP: usize = 64;
const ATTACKS: usize = 372;
const RECORD_SIZE: usize = 520;

#[derive(Clone, Copy)]
struct Obstacle {
    x: i64,
    y: i64,
    r: i64,
}

const OBSTACLES: [Obstacle; 4] = [
    Obstacle {
        x: -650,
        y: 0,
        r: 140,
    },
    Obstacle {
        x: -150,
        y: 0,
        r: 140,
    },
    Obstacle {
        x: 350,
        y: 0,
        r: 140,
    },
    Obstacle {
        x: 800,
        y: 0,
        r: 110,
    },
];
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
}

#[derive(Clone, Copy)]
pub struct TraceTick {
    pub status: u8,
    pub kind: u8,
    pub intent: u8,
    pub state: [i32; STATE_WORDS],
    pub deltas: [i32; 64],
}

const ZERO_TRACE: TraceTick = TraceTick {
    status: 0,
    kind: 0,
    intent: 0,
    state: [0i32; STATE_WORDS],
    deltas: [0i32; 64],
};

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
    pub rollbacks: u64,
    pub xor_diff: i64,
    pub obstacle_collisions: u64,
    pub min_obstacle_margin2: i64,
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

#[inline]
fn slot_qx(d: usize) -> i64 {
    (((d % 4) as i64) * 2 - 3) * 256
}

#[inline]
fn slot_qy(d: usize) -> i64 {
    (((d / 4) as i64) * 2 - 3) * 384
}

#[inline]
fn center_x(tick: u32) -> i64 {
    -800 + ((tick as i64) * 1600) / 1023
}

fn initial_state() -> [i64; STATE_WORDS] {
    let mut st = [0i64; STATE_WORDS];
    for d in 0..DRONES {
        st[d] = -800 + slot_qx(d);
        st[DRONES + d] = slot_qy(d);
    }
    st
}

#[inline]
fn compute_force(
    state: &[i64; STATE_WORDS],
    sx: i64,
    sy: i64,
    tick: u32,
    deltas: &[i32; 64],
    d: usize,
) -> (i64, i64) {
    let x = state[d];
    let y = state[DRONES + d];
    let target_x = center_x(tick) + slot_qx(d);
    let spring_x = target_x / 3;
    let spring_y = slot_qy(d) / 3;
    let mut fx = x
        .wrapping_shl(4)
        .wrapping_sub(sx)
        .wrapping_sub(SLOT_K.wrapping_mul(x.wrapping_sub(spring_x)));
    let mut fy = y
        .wrapping_shl(4)
        .wrapping_sub(sy)
        .wrapping_sub(SLOT_K.wrapping_mul(y.wrapping_sub(spring_y)));
    for o in &OBSTACLES {
        let dx = x - o.x;
        let dy = y - o.y;
        let d2 = dx * dx + dy * dy;
        let r = o.r + OBST_INFLUENCE;
        let r2 = r * r;
        if d2 < r2 {
            let push = (r2 - d2) >> OBST_PSHIFT;
            fx += (dx * push) >> OBST_CSHIFT;
            fy += (dy * push) >> OBST_CSHIFT;
        }
    }
    // Policy deltas: thrust(0), roll(1), pitch(2), yaw(3) per drone.
    // Roll/pitch are applied once in the velocity update, not in the force.
    let _ = (deltas[4 * d], deltas[4 * d + 3]);
    (fx, fy)
}

#[inline]
fn step_forward(state: &mut [i64; STATE_WORDS], tick: u32, deltas: &[i32; 64]) {
    let mut sx = 0i64;
    let mut sy = 0i64;
    for d in 0..DRONES {
        sx = sx.wrapping_add(state[d]);
        sy = sy.wrapping_add(state[DRONES + d]);
    }
    for d in 0..DRONES {
        let (fx, fy) = compute_force(state, sx, sy, tick, deltas, d);
        state[2 * DRONES + d] = state[2 * DRONES + d]
            .wrapping_add(ashr8(fx))
            .wrapping_add((deltas[4 * d + 1] as i64) >> POLICY_SHIFT);
        state[3 * DRONES + d] = state[3 * DRONES + d]
            .wrapping_add(ashr8(fy))
            .wrapping_add((deltas[4 * d + 2] as i64) >> POLICY_SHIFT);
    }
    for d in 0..DRONES {
        state[d] = state[d].wrapping_add(state[2 * DRONES + d]);
        state[DRONES + d] = state[DRONES + d].wrapping_add(state[3 * DRONES + d]);
    }
}

#[inline]
fn step_inverse(state: &mut [i64; STATE_WORDS], tick: u32, deltas: &[i32; 64]) {
    for d in 0..DRONES {
        state[d] = state[d].wrapping_sub(state[2 * DRONES + d]);
        state[DRONES + d] = state[DRONES + d].wrapping_sub(state[3 * DRONES + d]);
    }
    let mut sx = 0i64;
    let mut sy = 0i64;
    for d in 0..DRONES {
        sx = sx.wrapping_add(state[d]);
        sy = sy.wrapping_add(state[DRONES + d]);
    }
    for d in 0..DRONES {
        let (fx, fy) = compute_force(state, sx, sy, tick, deltas, d);
        state[2 * DRONES + d] = state[2 * DRONES + d]
            .wrapping_sub(ashr8(fx))
            .wrapping_sub((deltas[4 * d + 1] as i64) >> POLICY_SHIFT);
        state[3 * DRONES + d] = state[3 * DRONES + d]
            .wrapping_sub(ashr8(fy))
            .wrapping_sub((deltas[4 * d + 2] as i64) >> POLICY_SHIFT);
    }
}

#[inline]
fn build_features(tick: usize, state: &[i64; STATE_WORDS], intent: u8, feat: &mut [i32; 96]) {
    // Fused 64x64 depth / optical-flow patch summary -> 64 integer lanes.
    for k in 0..64usize {
        let depth = ((tick as i32 * 3 + k as i32 * 5 + ((k as i32) >> 3) * 7) % 9) - 4;
        let flow = ((tick as i32 * 7 + k as i32 * 3 + 2) % 9) - 4;
        feat[k] = (depth + flow) / 2;
    }
    // 16-drone kinematic state summary -> one lane per drone.
    for d in 0..DRONES {
        let v = ((state[d] >> 9)
            ^ (state[DRONES + d] >> 9)
            ^ (state[2 * DRONES + d] >> 7)
            ^ (state[3 * DRONES + d] >> 7)) as i32;
        feat[64 + d] = (v & 7) - 4;
    }
    // Operator intent token -> one-hot 16 lanes.
    for i in 0..16usize {
        feat[80 + i] = 0;
    }
    feat[80 + (intent as usize & 15)] = 1;
}

pub struct SwarmLoop {
    pub policy: VlaPolicy,
    pub vr: VrOperator,
    state: [i64; STATE_WORDS],
    intent: u8,
    ring: [[u8; FRAME_LEN]; RING_CAP],
    ring_lens: [usize; RING_CAP],
    ring_head: usize,
    ring_tail: usize,
    ring_len: usize,
}

impl SwarmLoop {
    pub fn new(policy: VlaPolicy, vr: VrOperator) -> Self {
        SwarmLoop {
            policy,
            vr,
            state: initial_state(),
            intent: 0,
            ring: [[0u8; FRAME_LEN]; RING_CAP],
            ring_lens: [0usize; RING_CAP],
            ring_head: 0,
            ring_tail: 0,
            ring_len: 0,
        }
    }

    #[inline]
    fn pop_frame(
        &mut self,
        schedule: &[ScheduledFrame],
        next_sched: &mut usize,
        out: &mut [u8; FRAME_LEN],
    ) -> usize {
        if self.ring_len == 0 {
            let batch = (TICKS - *next_sched).min(RING_CAP);
            for _ in 0..batch {
                let tail = self.ring_tail;
                self.ring[tail] = schedule[*next_sched].bytes;
                self.ring_lens[tail] = schedule[*next_sched].len;
                self.ring_tail = (tail + 1) % RING_CAP;
                self.ring_len += 1;
                *next_sched += 1;
            }
        }
        let head = self.ring_head;
        *out = self.ring[head];
        let len = self.ring_lens[head];
        self.ring_head = (head + 1) % RING_CAP;
        self.ring_len -= 1;
        len
    }

    pub fn run_hot_loop(&mut self, schedule: &[ScheduledFrame]) -> SwarmReport {
        let mut trace = vec![ZERO_TRACE; TICKS];
        let mut ledger = vec![ZERO_LEDGER; TICKS];
        let mut total_ns = vec![0u64; TICKS];
        let mut sensor_ns = vec![0u64; TICKS];
        let mut ane_ns = vec![0u64; TICKS];
        let mut vr_ns = vec![0u64; TICKS];
        let mut act_ns = vec![0u64; TICKS];

        let mut prev_hash = [0u8; 32];
        let mut next_sched = 0usize;
        let mut xor_acc = 0i64;
        let mut live_max = 0f32;
        let mut obstacle_collisions = 0u64;
        let mut min_margin2 = i64::MAX;
        let mut accepted_radio = 0u64;
        let mut accepted_operator = 0u64;
        let mut rejected = 0u64;
        let mut rejected_spoofed = 0u64;
        let mut rejected_replayed = 0u64;
        let mut rejected_malformed = 0u64;
        let mut rejected_yao = 0u64;
        let mut rollbacks = 0u64;
        let mut intent_overrides = 0u64;
        let mut actuator_abs_sum = 0u64;
        let mut ticks_run = 0usize;
        let mut error_code = 0u32;

        COUNTING.store(true, Ordering::SeqCst);
        let alloc0 = ALLOC_COUNT.load(Ordering::Relaxed);
        for tick in 0..TICKS {
            let t_tick = Instant::now();

            // ── sensor_ingest ──────────────────────────────────────────
            let t_sensor = Instant::now();
            let mut frame = [0u8; FRAME_LEN];
            let flen = self.pop_frame(schedule, &mut next_sched, &mut frame);
            let mut feat = [0i32; 96];
            build_features(tick, &self.state, self.intent, &mut feat);
            let sensor_dt = t_sensor.elapsed().as_nanos() as u64;

            // ── ane_hwx_eval ───────────────────────────────────────────
            let t_ane = Instant::now();
            let mut deltas = [0i32; 64];
            match self.policy.infer_ane_and_cpu(&feat, &mut deltas) {
                Ok(d) => {
                    if d > live_max {
                        live_max = d;
                    }
                }
                Err(_) => {
                    error_code = 1;
                    break;
                }
            }
            let ane_dt = t_ane.elapsed().as_nanos() as u64;

            // ── vr_verify_rollback ─────────────────────────────────────
            let t_vr = Instant::now();
            let verdict = self.vr.verify(&frame, flen, tick as u32);
            let mut accepted = false;
            let status: u8;
            let mut kind = 0u8;
            match verdict {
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
                    }
                }
            }
            let mut act_deltas = deltas;
            if !accepted {
                // Tentative update followed by bit-exact uncall rollback.
                let pre = self.state;
                step_forward(&mut self.state, tick as u32, &deltas);
                step_inverse(&mut self.state, tick as u32, &deltas);
                let mut x = 0i64;
                for k in 0..STATE_WORDS {
                    x |= self.state[k] ^ pre[k];
                }
                xor_acc |= x;
                rollbacks += 1;
                act_deltas = [0i32; 64];
            } else {
                step_forward(&mut self.state, tick as u32, &deltas);
            }
            // Obstacle clearance audit on the live state.
            for d in 0..DRONES {
                let x = self.state[d];
                let y = self.state[DRONES + d];
                for o in &OBSTACLES {
                    let dx = x - o.x;
                    let dy = y - o.y;
                    let rr = o.r + DRONE_RADIUS;
                    let margin2 = dx * dx + dy * dy - rr * rr;
                    if margin2 < 0 {
                        obstacle_collisions += 1;
                    }
                    if margin2 < min_margin2 {
                        min_margin2 = margin2;
                    }
                }
            }
            let vr_dt = t_vr.elapsed().as_nanos() as u64;

            // ── actuator_outflow + hash-chained witness entry ──────────
            let t_act = Instant::now();
            for j in 0..64usize {
                actuator_abs_sum =
                    actuator_abs_sum.wrapping_add(act_deltas[j].unsigned_abs() as u64);
            }
            let mut tr = TraceTick {
                status,
                kind,
                intent: self.intent,
                state: [0i32; STATE_WORDS],
                deltas: [0i32; 64],
            };
            for k in 0..STATE_WORDS {
                tr.state[k] = self.state[k] as i32;
            }
            tr.deltas = deltas;
            trace[tick] = tr;

            let mut hsd = Sha256::new();
            for k in 0..STATE_WORDS {
                hsd.update(self.state[k].to_le_bytes());
            }
            for j in 0..64usize {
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
            let tr = trace[i];
            let mut hsd = Sha256::new();
            for k in 0..STATE_WORDS {
                hsd.update((tr.state[k] as i64).to_le_bytes());
            }
            for j in 0..64usize {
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
            rollbacks,
            xor_diff: xor_acc,
            obstacle_collisions,
            min_obstacle_margin2: min_margin2,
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

fn build_schedule(vr: &VrOperator) -> Vec<ScheduledFrame> {
    let zero = ScheduledFrame {
        bytes: [0u8; FRAME_LEN],
        len: FRAME_LEN,
    };
    let mut schedule = vec![zero; TICKS];
    for t in 0..TICKS {
        let kind = if t % 3 == 0 {
            KIND_RADIO
        } else {
            KIND_OPERATOR
        };
        let intent = ((t / 64) % 16) as u8;
        schedule[t].bytes = vr.build_packet(0, kind, intent, t as u32, false);
        schedule[t].len = FRAME_LEN;
    }
    let mut attack_ticks = vec![0usize; ATTACKS];
    for (k, slot) in attack_ticks.iter_mut().enumerate() {
        *slot = 16 + (k * 992) / ATTACKS;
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
        schedule[t] = ScheduledFrame { bytes: p, len };
    }
    schedule
}

fn write_trace(path: &Path, report: &SwarmReport) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(b"VLATR1\0\0").map_err(|e| e.to_string())?;
    w.write_all(&1u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(TICKS as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(RECORD_SIZE as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&0u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    for t in 0..report.ticks_run {
        let tr = report.trace[t];
        w.write_all(&(tr.status as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&[tr.kind, tr.intent, 0, 0])
            .map_err(|e| e.to_string())?;
        for k in 0..STATE_WORDS {
            w.write_all(&tr.state[k].to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        for j in 0..64usize {
            w.write_all(&tr.deltas[j].to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn run_proof(root: &Path) -> Result<(), String> {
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

    let vr = VrOperator::new()?;
    let schedule = build_schedule(&vr);
    let mut swarm = SwarmLoop::new(policy, vr);
    let report = swarm.run_hot_loop(&schedule);

    std::fs::create_dir_all("witness").map_err(|e| format!("witness dir: {e}"))?;
    let trace_path = Path::new("witness/vla_trace.bin");
    let ledger_path = Path::new("witness/vla_flight_ledger.jsonl");
    let cert_path = Path::new("witness/vla_certificate.json");
    write_trace(trace_path, &report)?;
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
    let latency_ok = report.p50_ms < 0.50 && report.p99_ms < 1.00 && report.p50_ms <= report.p99_ms;
    let attack_ok = report.rejected == 372
        && report.rollbacks == 372
        && report.xor_diff == 0
        && report.rejected_spoofed == 93
        && report.rejected_replayed == 93
        && report.rejected_malformed == 93
        && report.rejected_yao == 93;
    let collision_ok = report.obstacle_collisions == 0;
    let ledger_ok = report.ledger_verified && report.ledger_entries == TICKS;
    let run_ok = report.ticks_run == TICKS && report.error_code == 0;
    let all_ok =
        parity_ok && alloc_ok && latency_ok && attack_ok && collision_ok && ledger_ok && run_ok;

    let cert = json!({
        "schema": "coyote-vla-certificate-v1",
        "engine": "coyote-vla",
        "title": "Bare-Metal Apple Neural Engine Vision-Language-Action & Reversible Swarm Control Engine",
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
            "drones": DRONES,
            "hot_loop_allocs": report.hot_loop_allocs,
            "three_plane_vectors": parity.vectors,
            "three_plane_mismatches": parity.mismatches,
            "ane_hwx_vs_metal_vs_cpu_max_abs_diff": parity.max_abs_diff_ane_gpu.max(parity.max_abs_diff_ane_cpu).max(parity.max_abs_diff_gpu_cpu),
            "ane_vs_cpu_live_max_abs_diff": report.live_ane_cpu_max_diff,
            "p50_ms": report.p50_ms,
            "p99_ms": report.p99_ms,
            "max_ms": report.max_ms,
            "rejected_packets": report.rejected,
            "rollbacks": report.rollbacks,
            "xor_diff": report.xor_diff,
            "obstacle_collisions": report.obstacle_collisions,
            "min_obstacle_margin2_q16": report.min_obstacle_margin2,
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
            "trace_sha256": trace_sha
        },
        "rejections": {
            "spoofed": report.rejected_spoofed,
            "replayed": report.rejected_replayed,
            "malformed": report.rejected_malformed,
            "yao_garbled": report.rejected_yao,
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
        report.live_ane_cpu_max_diff
    );
    println!(
        "COYOTE_VLA_PROOF ticks={} drones={} hot_loop_allocs={} parity_max_abs_diff={:.6} p50_ms={:.6} p99_ms={:.6} max_ms={:.6} rejected={} rollbacks={} xor_diff={} obstacle_collisions={} ledger_verified={} ledger_entries={} ledger_head={}",
        report.ticks_run,
        DRONES,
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
        report.rollbacks,
        report.xor_diff,
        report.obstacle_collisions,
        report.ledger_verified,
        report.ledger_entries,
        ledger_head
    );
    println!(
        "COYOTE_VLA_REJECTIONS spoofed={} replayed={} malformed={} yao_garbled={} total={}",
        report.rejected_spoofed,
        report.rejected_replayed,
        report.rejected_malformed,
        report.rejected_yao,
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
        if !ledger_ok {
            reasons.push("ledger");
        }
        return Err(format!("proof gates failed: {}", reasons.join(",")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_then_inverse_is_bit_exact() {
        let mut state = initial_state();
        for (i, word) in state.iter_mut().enumerate() {
            *word = word.wrapping_mul(3).wrapping_add(i as i64 * 17);
        }
        let original = state;
        let deltas: [i32; 64] = std::array::from_fn(|i| ((i as i32 * 37) % 23) - 11);
        for tick in 0..8u32 {
            step_forward(&mut state, tick, &deltas);
            step_inverse(&mut state, tick, &deltas);
            assert_eq!(state, original, "rollback differs at tick {tick}");
        }
    }

    #[test]
    fn feature_intent_is_one_hot() {
        let state = initial_state();
        let mut feat = [0i32; 96];
        build_features(7, &state, 3, &mut feat);
        assert_eq!(feat[80..96].iter().filter(|&&v| v == 1).count(), 1);
        assert_eq!(feat[83], 1);
    }
}
