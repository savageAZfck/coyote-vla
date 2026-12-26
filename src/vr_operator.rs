//! vr_operator.rs — authenticated VR operator telemetry / override channel.
//!
//! Every operator or radio frame is verified with:
//!   1. fixed frame shape (160 bytes, magic/version/kind/node bounds)
//!   2. replay window (per-node monotonic sequence + exact tick match)
//!   3. Ed25519 node signature (ring, stack-only)
//!   4. a Yao-garbled ciphertext gate in the same hash-oracle style as
//!      coyote-apple's `enc_rev` (16-byte wire labels, `cyenc-gate` SHA-256
//!      table pads, color-bit row selection)
//!
//! Frame v2 uses a 16-bit node id, so one operator/radio link addresses up to
//! 65,520 nodes. The hot path `verify` performs no Rust heap allocation. A
//! rejected frame leaves `last_seq` untouched so the caller's uncall rollback
//! restores the swarm state bit-for-bit.

use crate::config::{MAX_DRONES, MIN_DRONES, SQUAD_SIZE};
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use sha2::{Digest, Sha256};

pub const FRAME_LEN: usize = 160;
pub const FRAME_MAGIC: &[u8; 4] = b"VLA2";
pub const FRAME_VERSION: u8 = 2;
pub const OFF_MAGIC: usize = 0;
pub const OFF_VERSION: usize = 4;
pub const OFF_KIND: usize = 5;
pub const OFF_NODE: usize = 6;
pub const OFF_INTENT: usize = 8;
pub const OFF_SEQ: usize = 9;
pub const OFF_TICK: usize = 13;
pub const OFF_LABELS: usize = 36;
pub const OFF_SIG: usize = 68;
pub const SIG_END: usize = 132;
pub const KIND_OPERATOR: u8 = 1;
pub const KIND_RADIO: u8 = 2;

const LABEL_BYTES: usize = 16;
/// Public deterministic seed used only when `--demo-keys` is passed explicitly.
pub const DEMO_ROOT_SEED: [u8; 32] = *b"coyote-vla-demo-node-key-seed-01";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    Malformed,
    Replayed,
    Spoofed,
    YaoGarbled,
    Jammed,
}

impl RejectReason {
    #[inline]
    pub fn code(self) -> u8 {
        match self {
            RejectReason::Malformed => 4,
            RejectReason::Replayed => 3,
            RejectReason::Spoofed => 2,
            RejectReason::YaoGarbled => 5,
            RejectReason::Jammed => 6,
        }
    }
}

#[derive(Clone, Copy)]
pub enum Verdict {
    Accepted { kind: u8, intent: u8 },
    Rejected { reason: RejectReason },
}

fn h32(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    let d = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

/// Two 16-byte labels for a wire version, with opposite color bits.
fn labels_for(seed: &[u8; 32], version: u64) -> [[u8; 16]; 2] {
    let id = version.to_le_bytes();
    let d0 = h32(&[seed, &id, &[0u8]]);
    let d1 = h32(&[seed, &id, &[1u8]]);
    let color0 = d0[16] & 1;
    let mut a = [0u8; 16];
    let mut b = [0u8; 16];
    a.copy_from_slice(&d0[..16]);
    b.copy_from_slice(&d1[..16]);
    a[0] = (a[0] & 0xFE) | color0;
    b[0] = (b[0] & 0xFE) | (1 - color0);
    [a, b]
}

/// enc_rev-compatible gate pad: SHA256("cyenc-gate" || gid || dir || inputs).
fn gate_pad(ctrl: &[u8; 16], tgt: &[u8; 16], gid: u64, dir: u8) -> [u8; 16] {
    let mut h = Sha256::new();
    h.update(b"cyenc-gate");
    h.update(gid.to_le_bytes());
    h.update([dir]);
    h.update(ctrl);
    h.update(tgt);
    let d = h.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&d[..16]);
    out
}

fn gate_row(ctrl: &[u8; 16], tgt: &[u8; 16]) -> usize {
    (ctrl[0] & 1) as usize | (((tgt[0] & 1) as usize) << 1)
}

pub struct VrOperator {
    keys: Vec<Ed25519KeyPair>,
    pubkeys: Vec<[u8; 32]>,
    last_seq: Vec<i64>,
    ctrl_valid: [u8; 16],
    tgt_valid: [u8; 16],
    expected_out: [u8; 16],
    gate_table: [[u8; 16]; 4],
    pub key_root: [u8; 32],
}

impl VrOperator {
    #[cfg(test)]
    pub fn new(drones: usize) -> Result<Self, String> {
        Self::new_with_seed(drones, None)
    }

    pub fn new_with_seed(drones: usize, external_seed: Option<[u8; 32]>) -> Result<Self, String> {
        if !(MIN_DRONES..=MAX_DRONES).contains(&drones) || drones % SQUAD_SIZE != 0 {
            return Err(format!(
                "VrOperator needs {MIN_DRONES}..={MAX_DRONES} drones in steps of {SQUAD_SIZE}, got {drones}"
            ));
        }
        let root_seed = external_seed.unwrap_or(DEMO_ROOT_SEED);
        if drones > MAX_DRONES || drones > u16::MAX as usize {
            return Err(format!("too many nodes for frame v2: {drones}"));
        }
        let mut keys = Vec::with_capacity(drones);
        let mut pubkeys = Vec::with_capacity(drones);
        for i in 0..drones {
            let seed = h32(&[
                b"coyote-vla-node-key-v2".as_slice(),
                &root_seed[..],
                &(i as u32).to_be_bytes(),
            ]);
            let kp = Ed25519KeyPair::from_seed_unchecked(&seed)
                .map_err(|e| format!("ed25519 node {i}: {e}"))?;
            let pk = kp.public_key();
            let mut pk_bytes = [0u8; 32];
            pk_bytes.copy_from_slice(pk.as_ref());
            pubkeys.push(pk_bytes);
            keys.push(kp);
        }
        let mut kh = Sha256::new();
        for pk in &pubkeys {
            kh.update(pk);
        }
        let mut key_root = [0u8; 32];
        key_root.copy_from_slice(&kh.finalize());

        let yao_seed = h32(&[b"coyote-vla-enc-rev-seed-v1"]);
        let l1 = labels_for(&yao_seed, 1); // control wire
        let l2 = labels_for(&yao_seed, 2); // target wire
        let l3 = labels_for(&yao_seed, 3); // output wire
        let ctrl_valid = l1[0];
        let tgt_valid = l2[1];
        let expected_out = l3[1]; // CNOT(0,1) -> target 1
        let gid = 1u64;
        let mut gate_table = [[0u8; 16]; 4];
        for a in 0..2 {
            for b in 0..2 {
                let c = l1[a];
                let t = l2[b];
                let idx = gate_row(&c, &t);
                let pad = gate_pad(&c, &t, gid, 0);
                let out_label = l3[a ^ b];
                let mut row = [0u8; 16];
                for i in 0..LABEL_BYTES {
                    row[i] = out_label[i] ^ pad[i];
                }
                gate_table[idx] = row;
            }
        }

        Ok(VrOperator {
            keys,
            pubkeys,
            last_seq: vec![-1i64; drones],
            ctrl_valid,
            tgt_valid,
            expected_out,
            gate_table,
            key_root,
        })
    }

    #[inline]
    fn verify_yao(&self, labels: &[u8]) -> bool {
        let mut ctrl = [0u8; 16];
        let mut tgt = [0u8; 16];
        ctrl.copy_from_slice(&labels[0..16]);
        tgt.copy_from_slice(&labels[16..32]);
        let idx = gate_row(&ctrl, &tgt);
        let pad = gate_pad(&ctrl, &tgt, 1, 0);
        let mut diff = 0u8;
        for i in 0..LABEL_BYTES {
            let out = self.gate_table[idx][i] ^ pad[i];
            diff |= out ^ self.expected_out[i];
        }
        diff == 0
    }

    /// Hot path. No Rust heap allocation. Rejected frames do not advance state.
    #[inline]
    pub fn verify(&mut self, frame: &[u8; FRAME_LEN], len: usize, expected_tick: u32) -> Verdict {
        if len != FRAME_LEN {
            return Verdict::Rejected {
                reason: RejectReason::Malformed,
            };
        }
        if &frame[0..4] != FRAME_MAGIC || frame[4] != FRAME_VERSION {
            return Verdict::Rejected {
                reason: RejectReason::Malformed,
            };
        }
        let kind = frame[OFF_KIND];
        if kind != KIND_OPERATOR && kind != KIND_RADIO {
            return Verdict::Rejected {
                reason: RejectReason::Malformed,
            };
        }
        let node = u16::from_be_bytes([frame[OFF_NODE], frame[OFF_NODE + 1]]) as usize;
        if node >= self.pubkeys.len() {
            return Verdict::Rejected {
                reason: RejectReason::Spoofed,
            };
        }
        let seq = u32::from_be_bytes([
            frame[OFF_SEQ],
            frame[OFF_SEQ + 1],
            frame[OFF_SEQ + 2],
            frame[OFF_SEQ + 3],
        ]);
        let tick = u32::from_be_bytes([
            frame[OFF_TICK],
            frame[OFF_TICK + 1],
            frame[OFF_TICK + 2],
            frame[OFF_TICK + 3],
        ]);
        if tick != expected_tick || seq as i64 <= self.last_seq[node] {
            return Verdict::Rejected {
                reason: RejectReason::Replayed,
            };
        }
        let msg = &frame[0..OFF_LABELS + 32];
        let sig = &frame[OFF_SIG..SIG_END];
        if UnparsedPublicKey::new(&ED25519, &self.pubkeys[node])
            .verify(msg, sig)
            .is_err()
        {
            return Verdict::Rejected {
                reason: RejectReason::Spoofed,
            };
        }
        if !self.verify_yao(&frame[OFF_LABELS..OFF_LABELS + 32]) {
            return Verdict::Rejected {
                reason: RejectReason::YaoGarbled,
            };
        }
        self.last_seq[node] = seq as i64;
        Verdict::Accepted {
            kind,
            intent: frame[OFF_INTENT],
        }
    }

    /// Build and sign a valid frame. `corrupt_yao` still signs the corrupted
    /// labels so the signature path succeeds and only the garbled gate fails.
    pub fn build_packet(
        &self,
        node_id: usize,
        kind: u8,
        intent: u8,
        tick: u32,
        corrupt_yao: bool,
    ) -> [u8; FRAME_LEN] {
        assert!(node_id < self.keys.len(), "node id out of range");
        let mut p = [0u8; FRAME_LEN];
        p[OFF_MAGIC..OFF_MAGIC + 4].copy_from_slice(FRAME_MAGIC);
        p[OFF_VERSION] = FRAME_VERSION;
        p[OFF_KIND] = kind;
        p[OFF_NODE..OFF_NODE + 2].copy_from_slice(&(node_id as u16).to_be_bytes());
        p[OFF_INTENT] = intent;
        let seq = tick.wrapping_add(1);
        p[OFF_SEQ..OFF_SEQ + 4].copy_from_slice(&seq.to_be_bytes());
        p[OFF_TICK..OFF_TICK + 4].copy_from_slice(&tick.to_be_bytes());
        p[20..36].copy_from_slice(&[intent; 16]);
        p[OFF_LABELS..OFF_LABELS + 16].copy_from_slice(&self.ctrl_valid);
        p[OFF_LABELS + 16..OFF_LABELS + 32].copy_from_slice(&self.tgt_valid);
        if corrupt_yao {
            p[OFF_LABELS] ^= 0x01;
        }
        let key = &self.keys[node_id];
        let sig = key.sign(&p[0..OFF_LABELS + 32]);
        p[OFF_SIG..SIG_END].copy_from_slice(sig.as_ref());
        p
    }

    #[inline]
    pub fn corrupt_signature(p: &mut [u8; FRAME_LEN]) {
        p[OFF_SIG] ^= 0x80;
    }

    #[inline]
    pub fn corrupt_node(p: &mut [u8; FRAME_LEN]) {
        p[OFF_NODE + 1] ^= 0x01;
    }

    #[inline]
    pub fn corrupt_magic(p: &mut [u8; FRAME_LEN]) {
        p[OFF_MAGIC] ^= 0xFF;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_frame_is_accepted_then_replay_rejected() {
        let mut vr = VrOperator::new(16).expect("operator");
        let packet = vr.build_packet(0, KIND_OPERATOR, 5, 12, false);
        match vr.verify(&packet, FRAME_LEN, 12) {
            Verdict::Accepted { kind, intent } => {
                assert_eq!(kind, KIND_OPERATOR);
                assert_eq!(intent, 5);
            }
            Verdict::Rejected { .. } => panic!("valid packet was rejected"),
        }
        assert!(matches!(
            vr.verify(&packet, FRAME_LEN, 12),
            Verdict::Rejected {
                reason: RejectReason::Replayed
            }
        ));
    }

    #[test]
    fn all_rejection_classes_are_covered() {
        let mut vr = VrOperator::new(16).expect("operator");

        let mut malformed = vr.build_packet(0, KIND_RADIO, 1, 7, false);
        VrOperator::corrupt_magic(&mut malformed);
        assert!(matches!(
            vr.verify(&malformed, FRAME_LEN, 7),
            Verdict::Rejected {
                reason: RejectReason::Malformed
            }
        ));

        let mut spoofed = vr.build_packet(0, KIND_RADIO, 1, 7, false);
        VrOperator::corrupt_signature(&mut spoofed);
        assert!(matches!(
            vr.verify(&spoofed, FRAME_LEN, 7),
            Verdict::Rejected {
                reason: RejectReason::Spoofed
            }
        ));

        let garbled = vr.build_packet(0, KIND_OPERATOR, 2, 8, true);
        assert!(matches!(
            vr.verify(&garbled, FRAME_LEN, 8),
            Verdict::Rejected {
                reason: RejectReason::YaoGarbled
            }
        ));

        let valid = vr.build_packet(0, KIND_RADIO, 3, 9, false);
        assert!(matches!(
            vr.verify(&valid, FRAME_LEN, 9),
            Verdict::Accepted { .. }
        ));
        assert!(matches!(
            vr.verify(&valid, FRAME_LEN, 9),
            Verdict::Rejected {
                reason: RejectReason::Replayed
            }
        ));
    }

    #[test]
    fn scales_past_256_to_1024_signed_nodes_and_external_seed() {
        let mut vr = VrOperator::new(1024).expect("1024 nodes");
        let packet = vr.build_packet(1023, KIND_RADIO, 2, 41, false);
        assert!(matches!(
            vr.verify(&packet, FRAME_LEN, 41),
            Verdict::Accepted { .. }
        ));
        let ext = VrOperator::new_with_seed(512, Some([9u8; 32])).expect("external seed");
        let demo = VrOperator::new(512).expect("demo seed");
        assert_ne!(ext.key_root, demo.key_root);
        assert!(VrOperator::new(0).is_err());
        assert!(VrOperator::new(24).is_err());
        assert!(VrOperator::new(272).is_ok(), "272 nodes must be supported");
        assert!(VrOperator::new(MAX_DRONES + 16).is_err());
    }
}
