//! safety.rs — SafeVLA-style action monitor.
//!
//! Recent VLA evaluations show high task success can hide unsafe actions.
//! This monitor checks every actuator vector before it is committed and
//! fails closed when any lane exceeds MAX_ABS_DELTA. The proof gate records
//! a self-test and requires zero live violations.

pub const MAX_ABS_DELTA: i32 = 64;

#[inline]
pub fn action_is_safe(deltas: &[i32]) -> bool {
    let mut i = 0usize;
    while i < deltas.len() {
        let d = deltas[i];
        if !(-MAX_ABS_DELTA..=MAX_ABS_DELTA).contains(&d) {
            return false;
        }
        i += 1;
    }
    true
}

pub struct SafetyMonitor {
    pub checks: u64,
    pub violations: u64,
    pub selftest: bool,
}

impl SafetyMonitor {
    pub fn new() -> Self {
        let mut ok = [0i32; 64];
        ok[0] = MAX_ABS_DELTA;
        ok[63] = -MAX_ABS_DELTA;
        let mut bad = ok;
        bad[17] = MAX_ABS_DELTA + 1;
        let selftest = action_is_safe(&ok) && !action_is_safe(&bad);
        SafetyMonitor {
            checks: 0,
            violations: 0,
            selftest,
        }
    }

    /// Check one tick's full actuator vector. No heap allocation.
    #[inline]
    pub fn review(&mut self, deltas: &[i32]) -> bool {
        self.checks = self.checks.wrapping_add(1);
        if action_is_safe(deltas) {
            true
        } else {
            self.violations = self.violations.wrapping_add(1);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monitor_accepts_bounded_actions_and_blocks_oversize() {
        let mut m = SafetyMonitor::new();
        assert!(m.selftest);
        assert!(m.review(&[0, 4, -64, 64]));
        assert!(!m.review(&[0, 65, 0]));
        assert_eq!(m.checks, 2);
        assert_eq!(m.violations, 1);
    }
}
