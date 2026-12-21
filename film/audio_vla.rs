// coyote-vla film 2026: procedural soundtrack (pure Rust, std only).
// 36 s, 48 kHz stereo 16-bit WAV. Dark driving electronica with a live pulse:
// sub drone, heartbeat kick, evolving pads, glassy arpeggio, packet ticks,
// rewind sweeps, and a resolving final chord.
use std::f32::consts::TAU;
use std::fs::File;
use std::io::Write;

pub const SR: usize = 48000;
pub const DUR: f32 = 36.0;

fn midi(m: f32) -> f32 {
    440.0 * 2.0f32.powf((m - 69.0) / 12.0)
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).max(0.0).min(1.0);
    t * t * (3.0 - 2.0 * t)
}

struct Buf {
    l: Vec<f32>,
    r: Vec<f32>,
    seed: u32,
}

impl Buf {
    fn new() -> Buf {
        let n = (SR as f32 * DUR) as usize + 9600;
        Buf {
            l: vec![0.0; n],
            r: vec![0.0; n],
            seed: 0x51C3_7A19,
        }
    }
    fn noise(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        ((self.seed & 0xFFFFFF) as f32 / 0xFFFFFF as f32) * 2.0 - 1.0
    }
    #[inline]
    fn pan(&mut self, i: usize, v: f32, pan: f32) {
        if i >= self.l.len() {
            return;
        }
        let p = pan.max(-1.0).min(1.0);
        self.l[i] += v * (0.5 - 0.5 * p).sqrt();
        self.r[i] += v * (0.5 + 0.5 * p).sqrt();
    }
}

fn env_at(t: f32, t0: f32, dur: f32, atk: f32, rel: f32) -> f32 {
    if t < t0 || t > t0 + dur {
        return 0.0;
    }
    smoothstep(t0, t0 + atk, t) * (1.0 - smoothstep(t0 + dur - rel, t0 + dur, t))
}

fn add_drone(buf: &mut Buf, m: f32, t0: f32, dur: f32, amp: f32) {
    let f = midi(m);
    let i0 = (t0.max(0.0) * SR as f32) as usize;
    let i1 = (((t0 + dur).min(DUR) * SR as f32) as usize).min(buf.l.len());
    for i in i0..i1 {
        let t = i as f32 / SR as f32;
        let e = env_at(t, t0, dur, 1.6, 2.0) * amp;
        if e <= 0.0 {
            continue;
        }
        let beat = 1.0 + 0.055 * (TAU * 0.17 * t).sin();
        let ph = TAU * f * beat * t;
        let v = (ph.sin() + 0.35 * (2.0 * ph).sin() + 0.12 * (3.0 * ph).sin()) * e;
        buf.pan(i, v, 0.10 * (t * 0.11).sin());
    }
}

fn add_pad(buf: &mut Buf, notes: &[f32], t0: f32, dur: f32, amp: f32) {
    let i0 = (t0.max(0.0) * SR as f32) as usize;
    let i1 = (((t0 + dur).min(DUR) * SR as f32) as usize).min(buf.l.len());
    for (ni, &m) in notes.iter().enumerate() {
        let f = midi(m);
        let pan = if ni % 2 == 0 { -0.48 } else { 0.48 };
        for det in 0..3 {
            let df = match det {
                0 => 0.9982,
                1 => 1.0,
                _ => 1.0019,
            };
            let pn = match det {
                0 => -pan,
                1 => pan,
                _ => pan * 0.25,
            };
            for i in i0..i1 {
                let t = i as f32 / SR as f32;
                let e = env_at(t, t0, dur, 1.1, 1.7) * amp * if det == 1 { 1.0 } else { 0.55 };
                if e <= 0.0 {
                    continue;
                }
                let vib = 1.0 + 0.0035 * (t * 0.16 + ni as f32 * 1.3).sin();
                let ph = TAU * f * df * vib * t;
                let v = (ph.sin()
                    + 0.26 * (2.0 * ph).sin()
                    + 0.075 * (3.01 * ph).sin()
                    + 0.035 * (4.99 * ph).sin())
                    * e;
                buf.pan(i, v, pn);
            }
        }
    }
}

fn add_kick(buf: &mut Buf, t0: f32, amp: f32) {
    let i0 = (t0 * SR as f32) as usize;
    if i0 >= buf.l.len() {
        return;
    }
    for k in 0..(SR / 4) {
        if i0 + k >= buf.l.len() {
            break;
        }
        let dt = k as f32 / SR as f32;
        let e = (-dt / 0.13).exp() * smoothstep(0.0, 0.004, dt);
        let sweep = 64.0 * (-dt * 7.0).exp() + 42.0;
        let v = (TAU * sweep * dt).sin() * e * amp;
        buf.l[i0 + k] += v * 0.62;
        buf.r[i0 + k] += v * 0.62;
    }
}

fn add_pluck(buf: &mut Buf, m: f32, t0: f32, amp: f32, pan: f32, decay: f32) {
    let f = midi(m);
    let i0 = (t0 * SR as f32) as usize;
    if i0 >= buf.l.len() {
        return;
    }
    let i1 = (((t0 + 1.6) * SR as f32) as usize).min(buf.l.len());
    for i in i0..i1 {
        let dt = i as f32 / SR as f32 - t0;
        let att = smoothstep(0.0, 0.004, dt);
        let e = (-dt / decay).exp() * att;
        let ph = TAU * f * dt;
        let v = (ph.sin()
            + 0.36 * (2.01 * ph).sin() * (-dt / (decay * 0.5)).exp()
            + 0.14 * (3.99 * ph).sin() * (-dt / (decay * 0.26)).exp())
            * e
            * amp;
        buf.pan(i, v, pan);
    }
}

fn add_tick(buf: &mut Buf, t0: f32, amp: f32, pan: f32, freq: f32) {
    let i0 = (t0 * SR as f32) as usize;
    if i0 >= buf.l.len() {
        return;
    }
    let n = (SR / 90).min(buf.l.len() - i0);
    for k in 0..n {
        let dt = k as f32 / SR as f32;
        let e = (-dt / 0.012).exp() * smoothstep(0.0, 0.0015, dt);
        let v = (TAU * freq * dt).sin() * e * amp + buf.noise() * e * amp * 0.25;
        buf.pan(i0 + k, v, pan);
    }
}

fn add_whoosh(buf: &mut Buf, t0: f32, dur: f32, amp: f32, reverse: bool) {
    let i0 = (t0 * SR as f32) as usize;
    let n = ((dur * SR as f32) as usize).min(buf.l.len().saturating_sub(i0));
    let mut last = 0.0f32;
    for k in 0..n {
        let u = k as f32 / n as f32;
        let e = (u * std::f32::consts::PI).sin().powi(2) * amp;
        let nz = buf.noise();
        let cutoff = if reverse {
            0.02 + 0.24 * u
        } else {
            0.26 - 0.24 * u
        };
        last += cutoff * (nz - last);
        let pan = if reverse {
            -0.6 + 1.2 * u
        } else {
            0.6 - 1.2 * u
        };
        buf.pan(i0 + k, last * e, pan);
    }
}

fn add_riser(buf: &mut Buf, t0: f32, dur: f32, amp: f32) {
    let i0 = (t0 * SR as f32) as usize;
    let n = ((dur * SR as f32) as usize).min(buf.l.len().saturating_sub(i0));
    for k in 0..n {
        let u = k as f32 / n as f32;
        let e = u * u * amp;
        let f = 180.0 + 900.0 * u * u;
        let v = (TAU * f * (k as f32 / SR as f32)).sin() * e;
        buf.pan(i0 + k, v, 0.35 * (u * 8.0).sin());
    }
}

pub fn write_wav(path: &str) {
    let mut buf = Buf::new();

    // Sub drone in D.
    add_drone(&mut buf, 38.0, 0.0, DUR, 0.14);
    add_drone(&mut buf, 45.0, 0.0, DUR, 0.07);
    add_drone(&mut buf, 50.0, 12.0, DUR - 12.0, 0.05);

    // Pad progression.
    let chords: [(&[f32], f32, f32); 6] = [
        (&[50.0, 57.0, 62.0, 65.0], 0.0, 8.0),
        (&[46.0, 53.0, 58.0, 62.0], 6.0, 8.0),
        (&[53.0, 60.0, 65.0, 69.0], 12.0, 8.0),
        (&[48.0, 55.0, 60.0, 64.0], 18.0, 8.0),
        (&[50.0, 57.0, 62.0, 65.0, 69.0], 24.0, 8.0),
        (&[50.0, 57.0, 62.0, 66.0, 69.0], 30.0, 6.0),
    ];
    for &(notes, t0, dur) in chords.iter() {
        add_pad(&mut buf, notes, t0, dur, 0.035);
    }

    // Heartbeat kick and arpeggio.
    let scale = [62.0f32, 65.0, 69.0, 72.0, 74.0, 77.0, 81.0, 74.0];
    for i in 0..64 {
        let t = 4.0 + i as f32 * 0.5;
        if t < 31.0 {
            add_kick(&mut buf, t, 0.30);
            if i % 4 == 2 {
                add_kick(&mut buf, t + 0.25, 0.18);
            }
        }
    }
    for i in 0..96 {
        let t = 6.0 + i as f32 * 0.25;
        if t < 32.0 {
            let m = scale[i % scale.len()];
            let pan = if i % 2 == 0 { -0.38 } else { 0.38 };
            add_pluck(&mut buf, m, t, 0.040, pan, 0.26);
        }
    }

    // Packet ticks, slews, and the final resolve.
    for i in 0..72 {
        let t = 1.0 + i as f32 * 0.42;
        add_tick(
            &mut buf,
            t,
            0.030,
            if i % 2 == 0 { -0.7 } else { 0.7 },
            2200.0 + (i % 6) as f32 * 240.0,
        );
    }
    add_whoosh(&mut buf, 11.0, 1.25, 0.20, true);
    add_whoosh(&mut buf, 23.0, 1.35, 0.20, true);
    add_whoosh(&mut buf, 32.0, 1.6, 0.10, false);
    add_riser(&mut buf, 29.8, 1.2, 0.07);
    add_pad(
        &mut buf,
        &[50.0, 57.0, 62.0, 66.0, 69.0, 74.0],
        31.0,
        5.0,
        0.060,
    );

    // Stereo feedback delay.
    let n = buf.l.len();
    let mut dl = vec![0.0f32; n];
    let mut dr = vec![0.0f32; n];
    let taps: [(usize, f32); 4] = [(6247, 0.22), (9239, 0.13), (13297, 0.08), (17713, 0.04)];
    for i in 0..n {
        let mut sl = 0.0;
        let mut sr = 0.0;
        for &(d, g) in taps.iter() {
            if i >= d {
                sl += buf.r[i - d] * g;
                sr += buf.l[i - d] * g;
            }
        }
        dl[i] = sl;
        dr[i] = sr;
    }

    let total = (SR as f32 * DUR) as usize;
    let mut out = Vec::with_capacity(total * 4 + 44);
    for i in 0..total {
        let t = i as f32 / SR as f32;
        let l = buf.l[i] + dl[i];
        let r = buf.r[i] + dr[i];
        let g_in = smoothstep(0.0, 0.35, t);
        let g_out = 1.0 - smoothstep(DUR - 1.6, DUR - 0.08, t);
        let mut vl = (l * g_in * g_out * 1.24).tanh() * 0.94;
        let mut vr = (r * g_in * g_out * 1.24).tanh() * 0.94;
        if !vl.is_finite() {
            vl = 0.0;
        }
        if !vr.is_finite() {
            vr = 0.0;
        }
        let il = (vl.max(-1.0).min(1.0) * 32767.0) as i16;
        let ir = (vr.max(-1.0).min(1.0) * 32767.0) as i16;
        out.extend_from_slice(&il.to_le_bytes());
        out.extend_from_slice(&ir.to_le_bytes());
    }
    let data_len = out.len() as u32;
    let mut wav = Vec::with_capacity(44 + out.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&(SR as u32).to_le_bytes());
    wav.extend_from_slice(&((SR as u32) * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(&out);
    let mut f = File::create(path).unwrap_or_else(|e| panic!("create {}: {}", path, e));
    f.write_all(&wav).expect("write wav");
}
