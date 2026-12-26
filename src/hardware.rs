//! hardware.rs — real hardware actuator output link for coyote-vla.
//!
//! Two output protocols are supported over UDP or serial:
//!
//! 1. `COYOTE-HW1`: one fixed-size 536-byte packet per 16-drone squad and
//!    tick. A rejected or jammed tick sends held state with zero deltas.
//!
//! 2. `MAVLink v2`: standard MAVLink frames for PX4 and ArduPilot. A GCS
//!    HEARTBEAT is sent from sysid 255 / compid 190 at tick 0 and every 100
//!    ticks. Each drone receives one SET_ATTITUDE_TARGET message per committed
//!    tick from the same sender. Rejected or jammed ticks suppress actuator
//!    commands; only the periodic GCS heartbeat can be sent. The autopilot
//!    keeps its last setpoint or uses its own offboard timeout and failsafe.
//!
//! COYOTE-HW1 packet layout (little-endian, 536 bytes):
//!   magic[8] = "COYOTEHW"
//!   version u16 = 1
//!   flags u8 (bit 0 = committed)
//!   status u8 (ledger status code)
//!   tick u32
//!   squad u16
//!   total_squads u16
//!   drones_per_squad u16 = 16
//!   payload_bytes u16 = 512
//!   repeated 16 times (32 bytes): x, y, vx, vy, d0, d1, d2, d3 as i32
//!
//! MAVLink v2 mapping for SET_ATTITUDE_TARGET (msgid 82, CRC_EXTRA 49):
//!   time_boot_ms = tick
//!   target_system = (global drone index % 255) + 1
//!   target_component = 1 (autopilot)
//!   type_mask = 0x80 (ignore attitude quaternion, use body rates + thrust)
//!   q = (1, 0, 0, 0), ignored
//!   body_roll_rate  = d1 / 64.0 rad/s
//!   body_pitch_rate = d2 / 64.0 rad/s
//!   body_yaw_rate   = d3 / 64.0 rad/s
//!   thrust          = clamp(0.5 + d0 / 128.0, 0.0, 1.0)
//!
//! HEARTBEAT (msgid 0, CRC_EXTRA 50): type 6 (GCS), autopilot 8 (invalid),
//! base_mode 0, custom_mode 0, system_status 4 (active), mavlink_version 3.
//!
//! Serial writes the packet or MAVLink frame stream to a preconfigured device
//! (`stty` sets the line rate and raw mode).

use crate::config::SQUAD_SIZE;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};

pub const HW_MAGIC: &[u8; 8] = b"COYOTEHW";
pub const HW_VERSION: u16 = 1;
pub const HW_HEADER_LEN: usize = 24;
pub const HW_PAYLOAD_PER_DRONE: usize = 32;
pub const HW_PACKET_LEN: usize = HW_HEADER_LEN + SQUAD_SIZE * HW_PAYLOAD_PER_DRONE;

pub const MAVLINK_STX: u8 = 0xFD;
pub const MAVLINK_HEADER_LEN: usize = 10;
pub const MAVLINK_FRAME_LEN_MAX: usize = 280;
pub const MAV_MSG_HEARTBEAT: u32 = 0;
pub const MAV_MSG_SET_ATTITUDE_TARGET: u32 = 82;
pub const MAV_CRC_EXTRA_HEARTBEAT: u8 = 50;
pub const MAV_CRC_EXTRA_SET_ATTITUDE_TARGET: u8 = 49;
pub const MAV_SYSID_GCS: u8 = 255;
pub const MAV_COMPID_MISSIONPLANNER: u8 = 190;
pub const MAV_TARGET_COMPONENT_AUTOPILOT1: u8 = 1;
pub const MAV_TYPE_GCS: u8 = 6;
pub const MAV_AUTOPILOT_INVALID: u8 = 8;
pub const MAV_STATE_ACTIVE: u8 = 4;
pub const MAV_TYPE_MASK_ATTITUDE_IGNORE: u8 = 0x80;
pub const MAV_HEARTBEAT_INTERVAL: u32 = 100;

#[derive(Clone)]
pub enum HardwareTarget {
    Udp(String),
    Serial(String),
    MavlinkUdp(String),
    MavlinkSerial(String),
}

impl HardwareTarget {
    pub fn label(&self) -> String {
        match self {
            HardwareTarget::Udp(addr) => format!("udp:{addr}"),
            HardwareTarget::Serial(path) => format!("serial:{path}"),
            HardwareTarget::MavlinkUdp(addr) => format!("mavlink:udp:{addr}"),
            HardwareTarget::MavlinkSerial(path) => format!("mavlink:serial:{path}"),
        }
    }
}

fn parse_udp_rest(rest: &str) -> Result<String, String> {
    if rest.is_empty() {
        return Err("udp hardware target needs host:port".into());
    }
    Ok(rest.to_string())
}

fn parse_serial_rest(rest: &str) -> Result<String, String> {
    if rest.is_empty() {
        return Err("serial hardware target needs a device path".into());
    }
    Ok(rest.to_string())
}

fn strip_udp(raw: &str) -> Option<&str> {
    raw.strip_prefix("udp://")
        .or_else(|| raw.strip_prefix("udp:"))
}

fn strip_serial(raw: &str) -> Option<&str> {
    raw.strip_prefix("serial:")
}

pub fn parse_target(raw: &str) -> Result<HardwareTarget, String> {
    let s = raw.trim();
    if let Some(rest) = s
        .strip_prefix("mavlink:")
        .or_else(|| s.strip_prefix("mavlink://"))
    {
        if let Some(addr) = strip_udp(rest) {
            return Ok(HardwareTarget::MavlinkUdp(parse_udp_rest(addr)?));
        }
        if let Some(path) = strip_serial(rest) {
            return Ok(HardwareTarget::MavlinkSerial(parse_serial_rest(path)?));
        }
        return Err(
            "mavlink target must be mavlink:udp:HOST:PORT or mavlink:serial:/dev/PATH".into(),
        );
    }
    if let Some(rest) = s.strip_prefix("mavlink-udp:") {
        return Ok(HardwareTarget::MavlinkUdp(parse_udp_rest(rest)?));
    }
    if let Some(rest) = s.strip_prefix("mavlink-serial:") {
        return Ok(HardwareTarget::MavlinkSerial(parse_serial_rest(rest)?));
    }
    if let Some(rest) = strip_udp(s) {
        return Ok(HardwareTarget::Udp(parse_udp_rest(rest)?));
    }
    if let Some(rest) = strip_serial(s) {
        return Ok(HardwareTarget::Serial(parse_serial_rest(rest)?));
    }
    Err(
        "hardware target must be udp:HOST:PORT, serial:/dev/PATH, mavlink:udp:HOST:PORT, or mavlink:serial:/dev/PATH"
            .into(),
    )
}

pub enum HardwareLink {
    Udp {
        sock: UdpSocket,
        addr: SocketAddr,
    },
    Serial {
        file: File,
        path: String,
    },
    MavlinkUdp {
        sock: UdpSocket,
        addr: SocketAddr,
        seq: u8,
    },
    MavlinkSerial {
        file: File,
        path: String,
        seq: u8,
    },
}

fn open_udp(raw: &str) -> Result<(UdpSocket, SocketAddr), String> {
    let addr = raw
        .to_socket_addrs()
        .map_err(|e| format!("resolve hardware udp target {raw}: {e}"))?
        .next()
        .ok_or_else(|| format!("hardware udp target {raw} resolved to no address"))?;
    let sock =
        UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("bind hardware udp socket: {e}"))?;
    Ok((sock, addr))
}

fn open_serial(path: &str) -> Result<File, String> {
    OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| format!("open hardware serial device {path}: {e}"))
}

impl HardwareLink {
    pub fn open(target: &HardwareTarget) -> Result<Self, String> {
        match target {
            HardwareTarget::Udp(raw) => {
                let (sock, addr) = open_udp(raw)?;
                Ok(HardwareLink::Udp { sock, addr })
            }
            HardwareTarget::Serial(path) => {
                let file = open_serial(path)?;
                Ok(HardwareLink::Serial {
                    file,
                    path: path.clone(),
                })
            }
            HardwareTarget::MavlinkUdp(raw) => {
                let (sock, addr) = open_udp(raw)?;
                Ok(HardwareLink::MavlinkUdp { sock, addr, seq: 0 })
            }
            HardwareTarget::MavlinkSerial(path) => {
                let file = open_serial(path)?;
                Ok(HardwareLink::MavlinkSerial {
                    file,
                    path: path.clone(),
                    seq: 0,
                })
            }
        }
    }

    fn is_mavlink(&self) -> bool {
        matches!(
            self,
            HardwareLink::MavlinkUdp { .. } | HardwareLink::MavlinkSerial { .. }
        )
    }

    fn next_seq(&mut self) -> u8 {
        match self {
            HardwareLink::MavlinkUdp { seq, .. } | HardwareLink::MavlinkSerial { seq, .. } => {
                let s = *seq;
                *seq = seq.wrapping_add(1);
                s
            }
            _ => 0,
        }
    }

    fn transmit(&mut self, bytes: &[u8]) -> Result<(), String> {
        match self {
            HardwareLink::Udp { sock, addr } | HardwareLink::MavlinkUdp { sock, addr, .. } => sock
                .send_to(bytes, *addr)
                .map(|_| ())
                .map_err(|e| format!("hardware udp send: {e}")),
            HardwareLink::Serial { file, path }
            | HardwareLink::MavlinkSerial { file, path, .. } => file
                .write_all(bytes)
                .map_err(|e| format!("hardware serial write {path}: {e}")),
        }
    }

    /// Send one squad output. Returns `(frames written, suppressed squads)`.
    /// A suppressed MAVLink squad tick sent no actuator commands.
    /// No Rust heap allocation on the success path.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_squad(
        &mut self,
        tick: u32,
        status: u8,
        total_squads: usize,
        squad: usize,
        state: &[i64],
        drones: usize,
        deltas: &[i32],
        committed: bool,
    ) -> Result<(u64, u64), String> {
        if self.is_mavlink() {
            return self.emit_mavlink_squad(tick, squad, deltas, committed);
        }
        let pkt = build_coyote_hw_packet(
            tick,
            status,
            total_squads,
            squad,
            state,
            drones,
            deltas,
            committed,
        );
        self.transmit(&pkt)?;
        Ok((1, 0))
    }

    fn emit_mavlink_squad(
        &mut self,
        tick: u32,
        squad: usize,
        deltas: &[i32],
        committed: bool,
    ) -> Result<(u64, u64), String> {
        let mut buf = [0u8; MAVLINK_FRAME_LEN_MAX];
        let mut frames = 0u64;

        // The GCS heartbeat is a link keepalive, not an actuator command.
        if squad == 0 && tick % MAV_HEARTBEAT_INTERVAL == 0 {
            let seq = self.next_seq();
            let len = encode_gcs_heartbeat(&mut buf, seq);
            self.transmit(&buf[..len])?;
            frames += 1;
        }

        if !committed {
            // Never send attitude or thrust commands for rejected or jammed ticks.
            // The autopilot keeps its last setpoint or enters its own failsafe.
            return Ok((frames, 1));
        }

        let base = squad * SQUAD_SIZE;
        for local in 0..SQUAD_SIZE {
            let g = base + local;
            let d = [
                deltas[4 * g],
                deltas[4 * g + 1],
                deltas[4 * g + 2],
                deltas[4 * g + 3],
            ];
            let seq = self.next_seq();
            let len = encode_set_attitude_target(&mut buf, seq, tick, g, d);
            self.transmit(&buf[..len])?;
            frames += 1;
        }
        Ok((frames, 0))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_coyote_hw_packet(
    tick: u32,
    status: u8,
    total_squads: usize,
    squad: usize,
    state: &[i64],
    drones: usize,
    deltas: &[i32],
    committed: bool,
) -> [u8; HW_PACKET_LEN] {
    let mut pkt = [0u8; HW_PACKET_LEN];
    pkt[0..8].copy_from_slice(HW_MAGIC);
    pkt[8..10].copy_from_slice(&HW_VERSION.to_le_bytes());
    pkt[10] = u8::from(committed);
    pkt[11] = status;
    pkt[12..16].copy_from_slice(&tick.to_le_bytes());
    pkt[16..18].copy_from_slice(&(squad as u16).to_le_bytes());
    pkt[18..20].copy_from_slice(&(total_squads as u16).to_le_bytes());
    pkt[20..22].copy_from_slice(&(SQUAD_SIZE as u16).to_le_bytes());
    pkt[22..24].copy_from_slice(&((SQUAD_SIZE * HW_PAYLOAD_PER_DRONE) as u16).to_le_bytes());

    let base = squad * SQUAD_SIZE;
    for local in 0..SQUAD_SIZE {
        let g = base + local;
        let v = [
            state[g] as i32,
            state[drones + g] as i32,
            state[2 * drones + g] as i32,
            state[3 * drones + g] as i32,
            if committed { deltas[4 * g] } else { 0 },
            if committed { deltas[4 * g + 1] } else { 0 },
            if committed { deltas[4 * g + 2] } else { 0 },
            if committed { deltas[4 * g + 3] } else { 0 },
        ];
        let off = HW_HEADER_LEN + local * HW_PAYLOAD_PER_DRONE;
        for k in 0..8usize {
            pkt[off + 4 * k..off + 4 * k + 4].copy_from_slice(&v[k].to_le_bytes());
        }
    }
    pkt
}

/// CRC-16/MCRF4XX accumulate step used by MAVLink.
pub fn mavlink_crc_accumulate(crc: u16, byte: u8) -> u16 {
    let mut tmp = byte ^ (crc as u8);
    tmp ^= tmp << 4;
    (crc >> 8) ^ ((tmp as u16) << 8) ^ ((tmp as u16) << 3) ^ ((tmp as u16) >> 4)
}

pub fn mavlink_crc(bytes: &[u8], crc_extra: u8) -> u16 {
    let mut crc = 0xFFFFu16;
    for &b in bytes {
        crc = mavlink_crc_accumulate(crc, b);
    }
    mavlink_crc_accumulate(crc, crc_extra)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_mavlink_v2(
    buf: &mut [u8; MAVLINK_FRAME_LEN_MAX],
    seq: u8,
    sysid: u8,
    compid: u8,
    msgid: u32,
    payload: &[u8],
    crc_extra: u8,
) -> usize {
    let mut len = payload.len();
    while len > 1 && payload[len - 1] == 0 {
        len -= 1;
    }
    buf[0] = MAVLINK_STX;
    buf[1] = len as u8;
    buf[2] = 0;
    buf[3] = 0;
    buf[4] = seq;
    buf[5] = sysid;
    buf[6] = compid;
    buf[7] = (msgid & 0xFF) as u8;
    buf[8] = ((msgid >> 8) & 0xFF) as u8;
    buf[9] = ((msgid >> 16) & 0xFF) as u8;
    buf[MAVLINK_HEADER_LEN..MAVLINK_HEADER_LEN + len].copy_from_slice(&payload[..len]);
    let crc = mavlink_crc(&buf[1..MAVLINK_HEADER_LEN + len], crc_extra);
    buf[MAVLINK_HEADER_LEN + len..MAVLINK_HEADER_LEN + len + 2].copy_from_slice(&crc.to_le_bytes());
    MAVLINK_HEADER_LEN + len + 2
}

fn encode_gcs_heartbeat(buf: &mut [u8; MAVLINK_FRAME_LEN_MAX], seq: u8) -> usize {
    let mut payload = [0u8; 9];
    // custom_mode = 0 at 0..4
    payload[4] = MAV_TYPE_GCS;
    payload[5] = MAV_AUTOPILOT_INVALID;
    payload[6] = 0;
    payload[7] = MAV_STATE_ACTIVE;
    payload[8] = 3; // mavlink_version
    encode_mavlink_v2(
        buf,
        seq,
        MAV_SYSID_GCS,
        MAV_COMPID_MISSIONPLANNER,
        MAV_MSG_HEARTBEAT,
        &payload,
        MAV_CRC_EXTRA_HEARTBEAT,
    )
}

#[inline]
fn mavlink_target_system(global_drone: usize) -> u8 {
    ((global_drone % 255) + 1) as u8
}

fn encode_set_attitude_target(
    buf: &mut [u8; MAVLINK_FRAME_LEN_MAX],
    seq: u8,
    tick: u32,
    global_drone: usize,
    d: [i32; 4],
) -> usize {
    let mut payload = [0u8; 39];
    payload[0..4].copy_from_slice(&tick.to_le_bytes());
    payload[4..8].copy_from_slice(&1.0f32.to_le_bytes()); // q = (1,0,0,0), ignored
    let roll = (d[1] as f32 / 64.0).clamp(-1.0, 1.0);
    let pitch = (d[2] as f32 / 64.0).clamp(-1.0, 1.0);
    let yaw = (d[3] as f32 / 64.0).clamp(-1.0, 1.0);
    let thrust = (0.5 + d[0] as f32 / 128.0).clamp(0.0, 1.0);
    payload[20..24].copy_from_slice(&roll.to_le_bytes());
    payload[24..28].copy_from_slice(&pitch.to_le_bytes());
    payload[28..32].copy_from_slice(&yaw.to_le_bytes());
    payload[32..36].copy_from_slice(&thrust.to_le_bytes());
    payload[36] = mavlink_target_system(global_drone);
    payload[37] = MAV_TARGET_COMPONENT_AUTOPILOT1;
    payload[38] = MAV_TYPE_MASK_ATTITUDE_IGNORE;
    encode_mavlink_v2(
        buf,
        seq,
        MAV_SYSID_GCS,
        MAV_COMPID_MISSIONPLANNER,
        MAV_MSG_SET_ATTITUDE_TARGET,
        &payload,
        MAV_CRC_EXTRA_SET_ATTITUDE_TARGET,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formation;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    struct ParsedFrame {
        seq: u8,
        sysid: u8,
        compid: u8,
        msgid: u32,
        payload: Vec<u8>,
    }

    fn mavlink_extra(msgid: u32) -> Option<u8> {
        match msgid {
            MAV_MSG_HEARTBEAT => Some(MAV_CRC_EXTRA_HEARTBEAT),
            MAV_MSG_SET_ATTITUDE_TARGET => Some(MAV_CRC_EXTRA_SET_ATTITUDE_TARGET),
            _ => None,
        }
    }

    fn parse_mavlink_frame(frame: &[u8]) -> Result<ParsedFrame, String> {
        if frame.len() < MAVLINK_HEADER_LEN + 2 || frame[0] != MAVLINK_STX {
            return Err("bad MAVLink v2 start marker or length".into());
        }
        let len = frame[1] as usize;
        let total = MAVLINK_HEADER_LEN + len + 2;
        if frame.len() != total {
            return Err(format!(
                "MAVLink frame length {} does not match header {}",
                frame.len(),
                total
            ));
        }
        if frame[2] != 0 || frame[3] != 0 {
            return Err("unexpected MAVLink incompat/compat flags".into());
        }
        let msgid = frame[7] as u32 | ((frame[8] as u32) << 8) | ((frame[9] as u32) << 16);
        let extra = mavlink_extra(msgid).ok_or_else(|| format!("unknown msgid {msgid}"))?;
        let calc = mavlink_crc(&frame[1..MAVLINK_HEADER_LEN + len], extra);
        let got = u16::from_le_bytes([
            frame[MAVLINK_HEADER_LEN + len],
            frame[MAVLINK_HEADER_LEN + len + 1],
        ]);
        if calc != got {
            return Err(format!(
                "CRC mismatch for msgid {msgid}: calc {calc:04x} got {got:04x}"
            ));
        }
        Ok(ParsedFrame {
            seq: frame[4],
            sysid: frame[5],
            compid: frame[6],
            msgid,
            payload: frame[MAVLINK_HEADER_LEN..MAVLINK_HEADER_LEN + len].to_vec(),
        })
    }

    fn parse_stream(bytes: &[u8]) -> Vec<ParsedFrame> {
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < bytes.len() {
            if bytes[off] != MAVLINK_STX || off + 2 > bytes.len() {
                panic!("bad stream start at {off}");
            }
            let len = bytes[off + 1] as usize;
            let total = MAVLINK_HEADER_LEN + len + 2;
            if off + total > bytes.len() {
                panic!("truncated stream frame at {off}");
            }
            out.push(parse_mavlink_frame(&bytes[off..off + total]).expect("valid frame"));
            off += total;
        }
        out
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
    fn parses_coyote_and_mavlink_targets() {
        assert!(matches!(
            parse_target("udp:127.0.0.1:14550"),
            Ok(HardwareTarget::Udp(_))
        ));
        assert!(matches!(
            parse_target("udp://127.0.0.1:14550"),
            Ok(HardwareTarget::Udp(_))
        ));
        assert!(matches!(
            parse_target("serial:/dev/cu.usbmodem1"),
            Ok(HardwareTarget::Serial(_))
        ));
        assert!(matches!(
            parse_target("mavlink:udp:127.0.0.1:14550"),
            Ok(HardwareTarget::MavlinkUdp(_))
        ));
        assert!(matches!(
            parse_target("mavlink:udp://127.0.0.1:14550"),
            Ok(HardwareTarget::MavlinkUdp(_))
        ));
        assert!(matches!(
            parse_target("mavlink:serial:/dev/cu.usbmodem1"),
            Ok(HardwareTarget::MavlinkSerial(_))
        ));
        assert!(matches!(
            parse_target("mavlink-udp:127.0.0.1:14550"),
            Ok(HardwareTarget::MavlinkUdp(_))
        ));
        assert!(parse_target("mavlink:tcp:127.0.0.1:1").is_err());
        assert!(parse_target("mavlink:udp:").is_err());
        assert!(parse_target("mavlink:serial:").is_err());
        assert!(parse_target("tcp:127.0.0.1:1").is_err());
        assert!(parse_target("udp:").is_err());
        assert!(parse_target("serial:").is_err());
    }

    #[test]
    fn mavlink_crc_matches_reference_heartbeat_vector() {
        let payload = [0u8, 0, 0, 0, 1, 0, 128, 4, 3];
        let mut buf = [0u8; MAVLINK_FRAME_LEN_MAX];
        let n = encode_mavlink_v2(
            &mut buf,
            0,
            1,
            1,
            MAV_MSG_HEARTBEAT,
            &payload,
            MAV_CRC_EXTRA_HEARTBEAT,
        );
        let expected = [
            0xfdu8, 0x09, 0x00, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x01, 0x00, 0x80, 0x04, 0x03, 0x95, 0xeb,
        ];
        assert_eq!(&buf[..n], &expected);
    }

    #[test]
    fn mavlink_udp_loopback_decodes_heartbeat_and_suppresses_rejected_commands() {
        let rx = UdpSocket::bind("127.0.0.1:0").expect("bind rx");
        rx.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let addr = rx.local_addr().expect("addr");
        let target = parse_target(&format!("mavlink:udp:{addr}")).expect("target");
        let mut link = HardwareLink::open(&target).expect("open link");

        let drones = 16usize;
        let state = formation::initial_state(drones, 1);
        let deltas: Vec<i32> = (0..64).map(|i| i - 20).collect();
        let (frames, suppressed) = link
            .emit_squad(7, 1, 1, 0, &state, drones, &deltas, true)
            .expect("emit committed");
        assert_eq!(frames, 16);
        assert_eq!(suppressed, 0);

        let mut buf = [0u8; 1024];
        for i in 0..16u8 {
            let (n, _) = rx.recv_from(&mut buf).expect("recv command");
            let f = parse_mavlink_frame(&buf[..n]).expect("valid MAVLink command frame");
            assert_eq!(f.msgid, MAV_MSG_SET_ATTITUDE_TARGET);
            assert_eq!(f.seq, i);
            assert_eq!(f.sysid, MAV_SYSID_GCS);
            assert_eq!(f.compid, MAV_COMPID_MISSIONPLANNER);
            assert_eq!(f.payload.len(), 39, "base SET_ATTITUDE_TARGET payload");
            let target_system = f.payload[36];
            let target_component = f.payload[37];
            assert_eq!(target_system, i + 1);
            assert_eq!(target_component, MAV_TARGET_COMPONENT_AUTOPILOT1);
            assert_eq!(f.payload[38], MAV_TYPE_MASK_ATTITUDE_IGNORE);
            let w = f32_at(&f.payload, 4);
            assert!((w - 1.0).abs() < 1e-6);
            let g = i as usize;
            let roll = (deltas[4 * g + 1] as f32 / 64.0).clamp(-1.0, 1.0);
            let pitch = (deltas[4 * g + 2] as f32 / 64.0).clamp(-1.0, 1.0);
            let yaw = (deltas[4 * g + 3] as f32 / 64.0).clamp(-1.0, 1.0);
            let thrust = (0.5 + deltas[4 * g] as f32 / 128.0).clamp(0.0, 1.0);
            assert!((f32_at(&f.payload, 20) - roll).abs() < 1e-6);
            assert!((f32_at(&f.payload, 24) - pitch).abs() < 1e-6);
            assert!((f32_at(&f.payload, 28) - yaw).abs() < 1e-6);
            assert!((f32_at(&f.payload, 32) - thrust).abs() < 1e-6);
            let tick = u32::from_le_bytes([f.payload[0], f.payload[1], f.payload[2], f.payload[3]]);
            assert_eq!(tick, 7);
        }

        let (frames, suppressed) = link
            .emit_squad(100, 6, 1, 0, &state, drones, &deltas, false)
            .expect("emit rejected heartbeat tick");
        assert_eq!(frames, 1, "only the heartbeat is sent on a rejected tick");
        assert_eq!(suppressed, 1);
        let (n, _) = rx.recv_from(&mut buf).expect("recv heartbeat");
        let hb = parse_mavlink_frame(&buf[..n]).expect("valid heartbeat");
        assert_eq!(hb.msgid, MAV_MSG_HEARTBEAT);
        assert_eq!(hb.seq, 16);
        assert_eq!(hb.sysid, MAV_SYSID_GCS);
        assert_eq!(hb.compid, MAV_COMPID_MISSIONPLANNER);
        assert_eq!(hb.payload.len(), 9);
        assert_eq!(hb.payload[4], MAV_TYPE_GCS);
        assert_eq!(hb.payload[5], MAV_AUTOPILOT_INVALID);
        assert_eq!(hb.payload[6], 0);
        assert_eq!(hb.payload[7], MAV_STATE_ACTIVE);
        assert_eq!(hb.payload[8], 3);

        rx.set_read_timeout(Some(Duration::from_millis(100)))
            .expect("short timeout");
        assert!(
            rx.recv_from(&mut buf).is_err(),
            "rejected tick must not send SET_ATTITUDE_TARGET commands"
        );

        let (frames, suppressed) = link
            .emit_squad(101, 6, 1, 0, &state, drones, &deltas, false)
            .expect("emit rejected non-heartbeat tick");
        assert_eq!(frames, 0, "no frames on a rejected non-heartbeat tick");
        assert_eq!(suppressed, 1);
        assert!(
            rx.recv_from(&mut buf).is_err(),
            "rejected non-heartbeat tick must not send any frame"
        );
    }

    #[test]
    fn mavlink_serial_loopback_parses_frame_stream() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "coyote-vla-mavlink-{}-{stamp}.bin",
            std::process::id()
        ));
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("create serial test file");
        let target =
            parse_target(&format!("mavlink:serial:{}", path.to_string_lossy())).expect("target");
        let mut link = HardwareLink::open(&target).expect("open link");
        let drones = 16usize;
        let state = formation::initial_state(drones, 1);
        let deltas = vec![0i32; drones * 4];
        let (frames, suppressed) = link
            .emit_squad(0, 0, 1, 0, &state, drones, &deltas, true)
            .expect("emit stream");
        assert_eq!(frames, 17);
        assert_eq!(suppressed, 0);
        let (frames, suppressed) = link
            .emit_squad(1, 6, 1, 0, &state, drones, &deltas, false)
            .expect("emit rejected serial tick");
        assert_eq!(frames, 0, "serial rejected tick writes no actuator frame");
        assert_eq!(suppressed, 1);
        let bytes = std::fs::read(&path).expect("read serial file");
        let _ = std::fs::remove_file(&path);
        assert_eq!(bytes.len(), 21 + 16 * 51);
        let parsed = parse_stream(&bytes);
        assert_eq!(parsed.len(), 17);
        assert_eq!(parsed[0].msgid, MAV_MSG_HEARTBEAT);
        assert_eq!(parsed[0].seq, 0);
        for (i, f) in parsed.iter().skip(1).enumerate() {
            assert_eq!(f.msgid, MAV_MSG_SET_ATTITUDE_TARGET);
            assert_eq!(f.seq as usize, i + 1);
            assert_eq!(f.payload[36] as usize, i + 1);
        }
        let mut corrupt = bytes.clone();
        corrupt[25] ^= 0x01;
        assert!(parse_mavlink_frame(&corrupt[21..21 + 51]).is_err());
    }

    #[test]
    fn coyote_udp_loopback_delivers_committed_and_hold_frames() {
        let rx = UdpSocket::bind("127.0.0.1:0").expect("bind rx");
        rx.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let addr = rx.local_addr().expect("addr");
        let target = parse_target(&format!("udp:{addr}")).expect("target");
        let mut link = HardwareLink::open(&target).expect("open link");

        let drones = 16usize;
        let state = formation::initial_state(drones, 1);
        let deltas: Vec<i32> = (0..64).map(|i| i - 20).collect();
        let (frames, suppressed) = link
            .emit_squad(7, 1, 1, 0, &state, drones, &deltas, true)
            .expect("emit committed");
        assert_eq!(frames, 1);
        assert_eq!(suppressed, 0);

        let mut buf = [0u8; 1024];
        let (n, _) = rx.recv_from(&mut buf).expect("recv committed");
        assert_eq!(n, HW_PACKET_LEN);
        assert_eq!(&buf[0..8], HW_MAGIC);
        assert_eq!(u16::from_le_bytes([buf[8], buf[9]]), HW_VERSION);
        assert_eq!(buf[10], 1, "committed flag");
        assert_eq!(buf[11], 1, "status");
        assert_eq!(u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]), 7);
        assert_eq!(u16::from_le_bytes([buf[16], buf[17]]), 0);
        assert_eq!(u16::from_le_bytes([buf[18], buf[19]]), 1);
        assert_eq!(u16::from_le_bytes([buf[20], buf[21]]), 16);
        assert_eq!(u16::from_le_bytes([buf[22], buf[23]]), 512);
        let x0 = i32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);
        assert_eq!(x0 as i64, state[0]);
        let d0 = i32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]);
        assert_eq!(d0, deltas[0]);

        let (frames, suppressed) = link
            .emit_squad(8, 6, 1, 0, &state, drones, &deltas, false)
            .expect("emit hold");
        assert_eq!(frames, 1);
        assert_eq!(suppressed, 0);
        let (n, _) = rx.recv_from(&mut buf).expect("recv hold");
        assert_eq!(n, HW_PACKET_LEN);
        assert_eq!(buf[10], 0, "hold flag");
        assert_eq!(buf[11], 6, "jammed status");
        let d0 = i32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]);
        assert_eq!(d0, 0, "held actuator delta must be zero");
    }

    #[test]
    fn coyote_serial_writes_one_frame() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path =
            std::env::temp_dir().join(format!("coyote-vla-hw-{}-{stamp}.bin", std::process::id()));
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("create serial test file");
        let target = HardwareTarget::Serial(path.to_string_lossy().into_owned());
        let mut link = HardwareLink::open(&target).expect("open serial file");
        let drones = 16usize;
        let state = formation::initial_state(drones, 1);
        let deltas = vec![5i32; drones * 4];
        let (frames, suppressed) = link
            .emit_squad(3, 0, 1, 0, &state, drones, &deltas, true)
            .expect("emit serial");
        assert_eq!(frames, 1);
        assert_eq!(suppressed, 0);
        let bytes = std::fs::read(&path).expect("read serial file");
        let _ = std::fs::remove_file(&path);
        assert_eq!(bytes.len(), HW_PACKET_LEN);
        assert_eq!(&bytes[0..8], HW_MAGIC);
        assert_eq!(bytes[11], 0);
    }
}
