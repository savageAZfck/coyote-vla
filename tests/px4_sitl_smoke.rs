//! PX4 SITL UDP smoke test.
//!
//! This test binds a local UDP socket that stands in for PX4 SITL's MAVLink
//! endpoint, runs the real `coyote-vla prove` path with 16 drones and
//! `--hardware mavlink:udp:127.0.0.1:PORT`, and decodes every datagram.
//! It checks:
//!   - all frames are MAVLink v2 with valid CRC-16/MCRF4XX and CRC_EXTRA
//!   - 11 GCS HEARTBEAT frames (tick 0 and every 100 ticks)
//!   - 10,000 SET_ATTITUDE_TARGET frames (625 accepted ticks x 16 drones)
//!   - rejected/jammed ticks send no actuator commands (per-target count 625)
//!   - sequence bytes are contiguous and sender ids are sysid 255 / compid 190
//!   - the proof certificate/output reports 10,011 frames, 399 suppressed ticks
//!
//! Run in local UDP capture mode with `make px4-smoke` or:
//!   cargo test --release --test px4_sitl_smoke -- --ignored --nocapture
//!
//! For real PX4 SITL launch mode run `make px4-sitl-smoke` (or
//! `tests/px4_sitl_smoke.sh --launch`). The runner starts headless PX4 SITL
//! and sets `PX4_SITL_UDP=127.0.0.1:14580`, so every frame validated here is
//! forwarded to PX4. The runner then confirms PX4 parsed the GCS heartbeat
//! and SET_ATTITUDE_TARGET frames.

use std::fs::{self, File};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAVLINK_STX: u8 = 0xFD;
const MAV_MSG_HEARTBEAT: u32 = 0;
const MAV_MSG_SET_ATTITUDE_TARGET: u32 = 82;
const MAV_SYSID_GCS: u8 = 255;
const MAV_COMPID_MISSIONPLANNER: u8 = 190;
const MAV_TARGET_COMPONENT_AUTOPILOT1: u8 = 1;
const MAV_TYPE_MASK_ATTITUDE_IGNORE: u8 = 0x80;

struct TempRoot {
    path: PathBuf,
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn crc_accumulate(crc: u16, byte: u8) -> u16 {
    let mut tmp = byte ^ (crc as u8);
    tmp ^= tmp << 4;
    (crc >> 8) ^ ((tmp as u16) << 8) ^ ((tmp as u16) << 3) ^ ((tmp as u16) >> 4)
}

fn mavlink_crc(bytes: &[u8], crc_extra: u8) -> u16 {
    let mut crc = 0xFFFFu16;
    for &b in bytes {
        crc = crc_accumulate(crc, b);
    }
    crc_accumulate(crc, crc_extra)
}

struct Frame {
    seq: u8,
    sysid: u8,
    compid: u8,
    msgid: u32,
    payload: Vec<u8>,
}

fn parse_frame(frame: &[u8]) -> Result<Frame, String> {
    if frame.len() < 12 || frame[0] != MAVLINK_STX {
        return Err(format!(
            "bad start marker or short frame ({} bytes)",
            frame.len()
        ));
    }
    let len = frame[1] as usize;
    let total = 10 + len + 2;
    if frame.len() != total {
        return Err(format!(
            "length {} does not match header {}",
            frame.len(),
            total
        ));
    }
    if frame[2] != 0 || frame[3] != 0 {
        return Err("unexpected MAVLink incompat/compat flags".into());
    }
    let msgid = frame[7] as u32 | ((frame[8] as u32) << 8) | ((frame[9] as u32) << 16);
    let extra = match msgid {
        MAV_MSG_HEARTBEAT => 50u8,
        MAV_MSG_SET_ATTITUDE_TARGET => 49u8,
        other => return Err(format!("unexpected MAVLink msgid {other}")),
    };
    let calc = mavlink_crc(&frame[1..10 + len], extra);
    let got = u16::from_le_bytes([frame[10 + len], frame[11 + len]]);
    if calc != got {
        return Err(format!(
            "CRC mismatch for msgid {msgid}: {calc:04x} != {got:04x}"
        ));
    }
    Ok(Frame {
        seq: frame[4],
        sysid: frame[5],
        compid: frame[6],
        msgid,
        payload: frame[10..10 + len].to_vec(),
    })
}

fn f32_at(payload: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([
        payload[off],
        payload[off + 1],
        payload[off + 2],
        payload[off + 3],
    ])
}

#[test]
#[ignore = "runs the ANE proof and UDP capture; use `make px4-smoke`"]
fn px4_sitl_smoke_checks_heartbeat_and_set_attitude_target_over_udp() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp = TempRoot {
        path: std::env::temp_dir().join(format!(
            "coyote-vla-px4-sitl-{}-{stamp}",
            std::process::id()
        )),
    };
    fs::create_dir_all(temp.path.join("cy")).expect("create temp cy directory");
    for rel in ["cy/vla_policy.cy", "cy/vla_policy_weights.safetensors"] {
        fs::copy(repo.join(rel), temp.path.join(rel)).unwrap_or_else(|e| panic!("copy {rel}: {e}"));
    }

    let bin = std::env::var("CARGO_BIN_EXE_coyote-vla")
        .map(PathBuf::from)
        .unwrap_or_else(|_| repo.join("target/release/coyote-vla"));
    assert!(
        bin.is_file(),
        "missing coyote-vla binary at {} (run `cargo build --release --bin coyote-vla`)",
        bin.display()
    );

    // Optional: forward each validated frame to a running PX4 SITL MAVLink port.
    let forward_target = std::env::var("PX4_SITL_UDP")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let forward = forward_target.as_ref().map(|addr| {
        let sock = UdpSocket::bind("127.0.0.1:0").expect("bind PX4 SITL forward socket");
        sock.connect(addr.as_str())
            .unwrap_or_else(|e| panic!("connect PX4 SITL forward target {addr}: {e}"));
        eprintln!("PX4 SITL smoke: forwarding validated frames to {addr}");
        sock
    });

    // Stand-in for PX4 SITL's MAVLink UDP receiver.
    let rx = UdpSocket::bind("127.0.0.1:0").expect("bind PX4 SITL UDP endpoint");
    rx.set_read_timeout(Some(Duration::from_millis(50)))
        .expect("set UDP timeout");
    let addr = rx.local_addr().expect("local addr");

    let stdout_path = temp.path.join("prove.stdout");
    let stderr_path = temp.path.join("prove.stderr");
    let stdout = File::create(&stdout_path).expect("create stdout file");
    let stderr = File::create(&stderr_path).expect("create stderr file");

    let mut child = Command::new(&bin)
        .arg("prove")
        .arg(&temp.path)
        .args(["--drones", "16", "--demo-keys", "--hardware"])
        .arg(format!("mavlink:udp:{addr}"))
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .spawn()
        .expect("spawn coyote-vla");

    let start = Instant::now();
    let mut frames: Vec<Frame> = Vec::new();
    let mut buf = [0u8; 1024];
    let mut status = None;
    let mut run_error: Option<String> = None;
    loop {
        match rx.recv_from(&mut buf) {
            Ok((n, _)) => {
                let frame = match parse_frame(&buf[..n]) {
                    Ok(frame) => frame,
                    Err(e) => {
                        run_error = Some(format!("bad MAVLink UDP frame: {e}"));
                        let _ = child.kill();
                        break;
                    }
                };
                if let Some(ref fwd) = forward {
                    if let Err(e) = fwd.send(&buf[..n]) {
                        run_error = Some(format!("forward to PX4 SITL failed: {e}"));
                        let _ = child.kill();
                        break;
                    }
                }
                frames.push(frame);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                if status.is_none() {
                    status = child.try_wait().expect("try_wait");
                }
                if status.is_some() {
                    break;
                }
                if start.elapsed() > Duration::from_secs(60) {
                    run_error = Some("coyote-vla timed out".into());
                    let _ = child.kill();
                    break;
                }
            }
            Err(e) => {
                run_error = Some(format!("UDP receive failed: {e}"));
                let _ = child.kill();
                break;
            }
        }
    }

    let status = match status {
        Some(status) => status,
        None => child.wait().expect("wait coyote-vla"),
    };
    if let Some(error) = run_error {
        let out = fs::read_to_string(&stdout_path).unwrap_or_default();
        let err = fs::read_to_string(&stderr_path).unwrap_or_default();
        panic!("{error}\nstdout:\n{out}\nstderr:\n{err}");
    }
    if !status.success() {
        let out = fs::read_to_string(&stdout_path).unwrap_or_default();
        let err = fs::read_to_string(&stderr_path).unwrap_or_default();
        panic!("coyote-vla prove failed: {status}\nstdout:\n{out}\nstderr:\n{err}");
    }
    let stdout_text = fs::read_to_string(&stdout_path).expect("read stdout");
    assert!(
        stdout_text.contains("COYOTE_VLA_HARDWARE target=mavlink:udp:")
            && stdout_text.contains("packets=1024 frames=10011 suppressed=399 errors=0"),
        "unexpected prove output:\n{stdout_text}"
    );

    let mut heartbeats = 0usize;
    let mut commands = 0usize;
    let mut per_target = [0u32; 16];
    for (i, f) in frames.iter().enumerate() {
        assert_eq!(f.seq, (i % 256) as u8, "sequence gap at frame {i}");
        assert_eq!(f.sysid, MAV_SYSID_GCS);
        assert_eq!(f.compid, MAV_COMPID_MISSIONPLANNER);
        match f.msgid {
            MAV_MSG_HEARTBEAT => {
                heartbeats += 1;
                assert_eq!(f.payload.len(), 9, "heartbeat payload length");
                let custom =
                    u32::from_le_bytes([f.payload[0], f.payload[1], f.payload[2], f.payload[3]]);
                assert_eq!(custom, 0, "heartbeat custom_mode");
                assert_eq!(f.payload[4], 6, "heartbeat type = GCS");
                assert_eq!(f.payload[5], 8, "heartbeat autopilot = invalid");
                assert_eq!(f.payload[6], 0, "heartbeat base_mode");
                assert_eq!(f.payload[7], 4, "heartbeat system_status = active");
                assert_eq!(f.payload[8], 3, "heartbeat mavlink_version");
            }
            MAV_MSG_SET_ATTITUDE_TARGET => {
                commands += 1;
                assert_eq!(f.payload.len(), 39, "SET_ATTITUDE_TARGET payload length");
                assert_eq!(f.payload[37], MAV_TARGET_COMPONENT_AUTOPILOT1);
                assert_eq!(f.payload[38], MAV_TYPE_MASK_ATTITUDE_IGNORE);
                let target = f.payload[36];
                assert!((1..=16).contains(&target), "target_system {target}");
                per_target[(target - 1) as usize] += 1;
                assert!((f32_at(&f.payload, 4) - 1.0).abs() < 1e-6, "q.w");
                let thrust = f32_at(&f.payload, 32);
                assert!((0.0..=1.0).contains(&thrust), "thrust {thrust}");
                for off in [20, 24, 28] {
                    let rate = f32_at(&f.payload, off);
                    assert!((-1.0..=1.0).contains(&rate), "body rate {rate}");
                }
            }
            other => panic!("unexpected msgid {other}"),
        }
    }

    assert_eq!(heartbeats, 11, "expected heartbeat at ticks 0,100,...,1000");
    assert_eq!(commands, 10_000, "expected 625 accepted ticks x 16 drones");
    assert_eq!(frames.len(), 10_011, "total MAVLink frames");
    assert_eq!(per_target, [625u32; 16], "commands per target system");
    assert_eq!(
        frames
            .iter()
            .filter(|f| f.msgid == MAV_MSG_SET_ATTITUDE_TARGET)
            .count(),
        10_000,
        "rejected/jammed ticks must not send actuator commands"
    );
}
