//! formation.rs — deterministic 16-drone squad geometry tiled to any swarm size.
//!
//! Each squad of 16 drones flies the original obstacle-avoidance course in
//! its own vertical lane. Squads are separated by LANE_SPACING, so one
//! 96-in / 64-out ANE policy graph drives 16..=65,520 drones (up to 4,095
//! squads) with the same bit-exact behaviour per lane.

pub const LANE_SPACING: i64 = 2600;
pub const GEOFENCE_X_HALF: i64 = 4000;
pub const GEOFENCE_Y_PAD: i64 = 5000;

/// Base obstacle course in one squad lane: (x, y, radius).
pub const BASE_OBSTACLES: [(i64, i64, i64); 4] =
    [(-650, 0, 140), (-150, 0, 140), (350, 0, 140), (800, 0, 110)];

#[inline]
pub fn lane_offset_y(squad: usize) -> i64 {
    squad as i64 * LANE_SPACING
}

#[inline]
pub fn geofence_y_bounds(squads: usize) -> (i64, i64) {
    let last = squads.max(1).saturating_sub(1) as i64;
    (-GEOFENCE_Y_PAD, last * LANE_SPACING + GEOFENCE_Y_PAD)
}

#[inline]
pub fn slot_qx(local: usize) -> i64 {
    (((local % 4) as i64) * 2 - 3) * 256
}

#[inline]
pub fn slot_qy(local: usize) -> i64 {
    (((local / 4) as i64) * 2 - 3) * 384
}

#[inline]
pub fn center_x(tick: u32, ticks: usize) -> i64 {
    let denom = ticks.saturating_sub(1).max(1) as i64;
    -800 + (tick as i64) * 1600 / denom
}

/// Flat reversible state: x[drones], y[drones], vx[drones], vy[drones].
pub fn initial_state(drones: usize, squads: usize) -> Vec<i64> {
    let mut st = vec![0i64; drones * 4];
    for s in 0..squads {
        let base = s * 16;
        let lane_y = lane_offset_y(s);
        for local in 0..16usize {
            let d = base + local;
            st[d] = -800 + slot_qx(local);
            st[drones + d] = lane_y + slot_qy(local);
        }
    }
    st
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_are_disjoint_and_inside_geofence() {
        let squads = 16;
        let st = initial_state(256, squads);
        let (ymin, ymax) = geofence_y_bounds(squads);
        for s in 0..squads {
            for local in 0..16 {
                let d = s * 16 + local;
                assert!(st[d].abs() <= GEOFENCE_X_HALF);
                assert!(st[256 + d] >= ymin && st[256 + d] <= ymax);
            }
        }
        assert!(lane_offset_y(1) - lane_offset_y(0) >= 2500);
        assert!(ymin < 0 && ymax > 40000);
    }

    #[test]
    fn center_moves_from_minus_800_to_plus_800() {
        assert_eq!(center_x(0, 1024), -800);
        assert_eq!(center_x(1023, 1024), 800);
    }
}
