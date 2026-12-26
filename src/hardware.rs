//! hardware.rs — real hardware actuator output link for coyote-vla.
//!
//! Committed actuator frames are sent over UDP or a serial device as
//! fixed-size `COYOTE-HW1` packets, one packet per 16-drone squad. A rejected
//! or jammed tick sends the held state with zero actuator deltas.
//!
//! Packet layout (little-endian, 536 bytes):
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
//! The host uses this packet to drive an autopilot bridge or companion
//! computer. UDP sends one datagram per squad per tick. Serial writes the
//! same packet bytes in order to a preconfigured device (`stty` sets the
//! line rate and raw mode).

use crate::config::SQUAD_SIZE;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};

pub const HW_MAGIC: &[u8; 8] = b"COYOTEHW";
pub const HW_VERSION: u16 = 1;
pub const HW_HEADER_LEN: usize = 24;
pub const HW_PAYLOAD_PER_DRONE: usize = 32;
pub const HW_PACKET_LEN: usize = HW_HEADER_LEN + SQUAD_SIZE * HW_PAYLOAD_PER_DRONE;

#[derive(Clone)]
pub enum HardwareTarget {
    Udp(String),
    Serial(String),
}

impl HardwareTarget {
    pub fn label(&self) -> String {
        match self {
            HardwareTarget::Udp(addr) => format!("udp:{addr}"),
            HardwareTarget::Serial(path) => format!("serial:{path}"),
        }
    }
}

pub fn parse_target(raw: &str) -> Result<HardwareTarget, String> {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix("udp://").or_else(|| s.strip_prefix("udp:")) {
        if rest.is_empty() {
            return Err("udp hardware target needs host:port".into());
        }
        return Ok(HardwareTarget::Udp(rest.to_string()));
    }
    if let Some(rest) = s.strip_prefix("serial:") {
        if rest.is_empty() {
            return Err("serial hardware target needs a device path".into());
        }
        return Ok(HardwareTarget::Serial(rest.to_string()));
    }
    Err("hardware target must be udp:HOST:PORT or serial:/dev/PATH".into())
}

pub enum HardwareLink {
    Udp { sock: UdpSocket, addr: SocketAddr },
    Serial { file: File, path: String },
}

impl HardwareLink {
    pub fn open(target: &HardwareTarget) -> Result<Self, String> {
        match target {
            HardwareTarget::Udp(raw) => {
                let addr = raw
                    .to_socket_addrs()
                    .map_err(|e| format!("resolve hardware udp target {raw}: {e}"))?
                    .next()
                    .ok_or_else(|| format!("hardware udp target {raw} resolved to no address"))?;
                let sock = UdpSocket::bind("0.0.0.0:0")
                    .map_err(|e| format!("bind hardware udp socket: {e}"))?;
                Ok(HardwareLink::Udp { sock, addr })
            }
            HardwareTarget::Serial(path) => {
                let file = OpenOptions::new()
                    .write(true)
                    .open(path)
                    .map_err(|e| format!("open hardware serial device {path}: {e}"))?;
                Ok(HardwareLink::Serial {
                    file,
                    path: path.clone(),
                })
            }
        }
    }

    /// Send one squad frame. No Rust heap allocation on the success path.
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
    ) -> Result<(), String> {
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

        match self {
            HardwareLink::Udp { sock, addr } => {
                sock.send_to(&pkt, *addr)
                    .map_err(|e| format!("hardware udp send: {e}"))?;
            }
            HardwareLink::Serial { file, path } => {
                file.write_all(&pkt)
                    .map_err(|e| format!("hardware serial write {path}: {e}"))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formation;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[test]
    fn parses_udp_and_serial_targets() {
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
        assert!(parse_target("tcp:127.0.0.1:1").is_err());
        assert!(parse_target("udp:").is_err());
        assert!(parse_target("serial:").is_err());
    }

    #[test]
    fn udp_emit_delivers_committed_and_hold_frames() {
        let rx = UdpSocket::bind("127.0.0.1:0").expect("bind rx");
        rx.set_read_timeout(Some(Duration::from_secs(2)))
            .expect("timeout");
        let addr = rx.local_addr().expect("addr");
        let target = parse_target(&format!("udp:{addr}")).expect("target");
        let mut link = HardwareLink::open(&target).expect("open link");

        let drones = 16usize;
        let state = formation::initial_state(drones, 1);
        let deltas: Vec<i32> = (0..64).map(|i| i - 20).collect();
        link.emit_squad(7, 1, 1, 0, &state, drones, &deltas, true)
            .expect("emit committed");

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

        link.emit_squad(8, 6, 1, 0, &state, drones, &deltas, false)
            .expect("emit hold");
        let (n, _) = rx.recv_from(&mut buf).expect("recv hold");
        assert_eq!(n, HW_PACKET_LEN);
        assert_eq!(buf[10], 0, "hold flag");
        assert_eq!(buf[11], 6, "jammed status");
        let d0 = i32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]);
        assert_eq!(d0, 0, "held actuator delta must be zero");
    }

    #[test]
    fn serial_emit_writes_one_frame() {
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
        link.emit_squad(3, 0, 1, 0, &state, drones, &deltas, true)
            .expect("emit serial");
        let bytes = std::fs::read(&path).expect("read serial file");
        let _ = std::fs::remove_file(&path);
        assert_eq!(bytes.len(), HW_PACKET_LEN);
        assert_eq!(&bytes[0..8], HW_MAGIC);
        assert_eq!(bytes[11], 0);
    }
}
