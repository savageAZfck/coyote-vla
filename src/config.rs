//! config.rs — validated deployment configuration and CLI parsing for coyote-vla.

use crate::hardware::{self, HardwareTarget};
use crate::vr_operator::DEMO_ROOT_SEED;
use ring::rand::{SecureRandom, SystemRandom};
use std::path::PathBuf;

pub const SQUAD_SIZE: usize = 16;
pub const MIN_DRONES: usize = 16;
/// Maximum node count for frame v2: 16-bit node ids, aligned to 16-drone squads.
pub const MAX_DRONES: usize = (u16::MAX as usize / SQUAD_SIZE) * SQUAD_SIZE;
pub const DEFAULT_DRONES: usize = 256;
pub const DEFAULT_TICKS: usize = 1024;

/// Deployment configuration for one deterministic proof run.
#[derive(Clone)]
pub struct RunConfig {
    pub root: PathBuf,
    pub drones: usize,
    pub key_seed: [u8; 32],
    pub key_seed_mode: &'static str,
    pub hardware: Option<HardwareTarget>,
}

impl RunConfig {
    pub fn squads(&self) -> usize {
        self.drones / SQUAD_SIZE
    }
}

pub fn validate_drones(drones: usize) -> Result<(), String> {
    if !(MIN_DRONES..=MAX_DRONES).contains(&drones) {
        return Err(format!(
            "drones must be between {MIN_DRONES} and {MAX_DRONES}, got {drones}"
        ));
    }
    if drones % SQUAD_SIZE != 0 {
        return Err(format!(
            "drones must be a multiple of {SQUAD_SIZE}, got {drones}"
        ));
    }
    Ok(())
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Accept a 32-byte raw seed or a 64-character hex seed.
pub fn parse_key_seed_bytes(bytes: &[u8]) -> Result<[u8; 32], String> {
    let trimmed = bytes
        .iter()
        .copied()
        .skip_while(|b| b.is_ascii_whitespace())
        .collect::<Vec<u8>>();
    let end = trimmed
        .iter()
        .rposition(|b| !b.is_ascii_whitespace())
        .map(|i| i + 1)
        .unwrap_or(0);
    let t = &trimmed[..end];
    if t.len() == 64 {
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi =
                hex_val(t[2 * i]).ok_or_else(|| "key seed hex has a non-hex byte".to_string())?;
            let lo = hex_val(t[2 * i + 1])
                .ok_or_else(|| "key seed hex has a non-hex byte".to_string())?;
            out[i] = (hi << 4) | lo;
        }
        return Ok(out);
    }
    if t.len() == 32 {
        let mut out = [0u8; 32];
        out.copy_from_slice(t);
        return Ok(out);
    }
    Err(format!(
        "key seed must be 32 raw bytes or 64 hex characters, got {} bytes",
        t.len()
    ))
}

fn read_key_seed_file(path: &str) -> Result<[u8; 32], String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read key seed file {path}: {e}"))?;
    parse_key_seed_bytes(&bytes).map_err(|e| format!("key seed file {path}: {e}"))
}

pub fn random_key_seed() -> Result<[u8; 32], String> {
    let mut seed = [0u8; 32];
    SystemRandom::new()
        .fill(&mut seed)
        .map_err(|_| "system random key seed failed".to_string())?;
    Ok(seed)
}

/// Parse `prove [root] [--drones N] [--key-seed-file PATH] [--demo-keys] [--hardware TARGET]`.
/// Hardware targets: `udp:HOST:PORT`, `serial:/dev/PATH`, `mavlink:udp:HOST:PORT`,
/// or `mavlink:serial:/dev/PATH`.
pub fn parse_prove_args(args: &[String]) -> Result<RunConfig, String> {
    let mut root: Option<PathBuf> = None;
    let mut drones = match std::env::var("COYOTE_VLA_DRONES") {
        Ok(v) if !v.trim().is_empty() => v
            .trim()
            .parse::<usize>()
            .map_err(|e| format!("COYOTE_VLA_DRONES: {e}"))?,
        _ => DEFAULT_DRONES,
    };
    let mut key_seed_file = std::env::var("COYOTE_VLA_KEY_SEED_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut demo_keys = false;
    let mut hardware_raw = std::env::var("COYOTE_VLA_HARDWARE")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--drones" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "--drones needs a value".to_string())?;
                drones = raw
                    .parse::<usize>()
                    .map_err(|e| format!("--drones value {raw}: {e}"))?;
            }
            "--key-seed-file" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "--key-seed-file needs a path".to_string())?;
                key_seed_file = Some(raw.clone());
            }
            "--demo-keys" => {
                demo_keys = true;
            }
            "--hardware" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "--hardware needs a target".to_string())?;
                hardware_raw = Some(raw.clone());
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown prove option: {other}"));
            }
            other => {
                if root.is_some() {
                    return Err(format!("unexpected extra argument: {other}"));
                }
                root = Some(PathBuf::from(other));
            }
        }
        i += 1;
    }
    validate_drones(drones)?;
    if demo_keys && key_seed_file.is_some() {
        return Err("use either --demo-keys or --key-seed-file, not both".into());
    }
    let (key_seed, key_seed_mode) = match key_seed_file.as_deref() {
        Some(path) => (read_key_seed_file(path)?, "external"),
        None if demo_keys => (DEMO_ROOT_SEED, "demo"),
        None => (random_key_seed()?, "random"),
    };
    let hardware = match hardware_raw.as_deref() {
        Some(raw) => Some(hardware::parse_target(raw)?),
        None => None,
    };
    Ok(RunConfig {
        root: root.unwrap_or(std::env::current_dir().map_err(|e| format!("current dir: {e}"))?),
        drones,
        key_seed,
        key_seed_mode,
        hardware,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drone_counts_are_bounded_and_squad_aligned() {
        assert!(validate_drones(16).is_ok());
        assert!(validate_drones(256).is_ok());
        assert!(validate_drones(272).is_ok());
        assert!(validate_drones(128).is_ok());
        assert!(validate_drones(1024).is_ok());
        assert!(validate_drones(MAX_DRONES).is_ok());
        assert!(validate_drones(0).is_err());
        assert!(validate_drones(15).is_err());
        assert!(validate_drones(24).is_err());
        assert!(validate_drones(MAX_DRONES + 16).is_err());
    }

    #[test]
    fn key_seed_accepts_hex_and_raw() {
        let hex = b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n";
        let a = parse_key_seed_bytes(hex).expect("hex seed");
        assert_eq!(a[0], 0x01);
        assert_eq!(a[31], 0xef);
        let raw = [7u8; 32];
        let b = parse_key_seed_bytes(&raw).expect("raw seed");
        assert_eq!(b, raw);
        assert!(parse_key_seed_bytes(b"short").is_err());
        assert!(parse_key_seed_bytes(&[b'z'; 64]).is_err());
    }

    #[test]
    fn random_key_seed_is_not_the_demo_seed() {
        let a = random_key_seed().expect("random seed a");
        let b = random_key_seed().expect("random seed b");
        assert_ne!(a, b);
        assert_ne!(a, DEMO_ROOT_SEED);
    }
}
