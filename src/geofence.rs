//! geofence.rs — local keep-in boundary checks for every drone.

use crate::formation;

pub struct Geofence {
    pub x_half: i64,
    pub y_min: i64,
    pub y_max: i64,
}

impl Geofence {
    pub fn for_swarm(squads: usize) -> Self {
        let (y_min, y_max) = formation::geofence_y_bounds(squads);
        Geofence {
            x_half: formation::GEOFENCE_X_HALF,
            y_min,
            y_max,
        }
    }

    #[inline]
    pub fn contains(&self, x: i64, y: i64) -> bool {
        x >= -self.x_half && x <= self.x_half && y >= self.y_min && y <= self.y_max
    }

    /// Worst signed distance to a boundary. Positive means inside.
    #[inline]
    pub fn margin(&self, x: i64, y: i64) -> i64 {
        (self.x_half - x.abs())
            .min(y - self.y_min)
            .min(self.y_max - y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geofence_rejects_outside_points_and_keeps_margin() {
        let g = Geofence::for_swarm(16);
        assert!(g.contains(0, 0));
        assert!(g.contains(3999, 43999));
        assert!(!g.contains(4001, 0));
        assert!(!g.contains(0, -5001));
        assert!(!g.contains(0, 44001));
        assert!(g.margin(0, 0) > 0);
        assert!(g.margin(3999, 0) == 1);
    }
}
