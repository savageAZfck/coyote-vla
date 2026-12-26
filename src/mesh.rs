//! mesh.rs — deterministic jamming model for the scalable squad radio mesh.
//!
//! Large cloud-free swarms are expected to keep operating while radio links
//! are jammed. This module schedules short jamming windows on selected squad
//! links at any swarm size. Jammed frames are rejected without advancing
//! replay state, so the callers perform the same bit-exact uncall rollback as
//! for any bad packet.

/// (start tick inclusive, end tick exclusive, squad index hint).
pub const JAM_WINDOWS: [(usize, usize, usize); 3] = [(200, 215, 3), (500, 515, 7), (800, 815, 11)];

pub struct MeshModel {
    squads: usize,
}

impl MeshModel {
    pub fn new(squads: usize) -> Self {
        MeshModel {
            squads: squads.max(1),
        }
    }

    /// Return the jammed squad for this tick, if any.
    #[inline]
    pub fn jammed_squad(&self, tick: usize) -> Option<usize> {
        let mut i = 0usize;
        while i < JAM_WINDOWS.len() {
            let (start, end, squad) = JAM_WINDOWS[i];
            if tick >= start && tick < end {
                return Some(squad % self.squads);
            }
            i += 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jamming_windows_are_bounded_and_deterministic() {
        let m = MeshModel::new(16);
        assert!(m.jammed_squad(199).is_none());
        assert_eq!(m.jammed_squad(200), Some(3));
        assert_eq!(m.jammed_squad(214), Some(3));
        assert!(m.jammed_squad(215).is_none());
        assert_eq!(m.jammed_squad(500), Some(7));
        assert_eq!(m.jammed_squad(800), Some(11));
        let small = MeshModel::new(1);
        assert_eq!(small.jammed_squad(200), Some(0));
    }
}
