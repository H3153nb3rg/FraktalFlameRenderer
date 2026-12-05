//! Variationen: nichtlineare Funktionen der Ebene.
//!
//! Formeln und Namen folgen „The Fractal Flame Algorithm“ (Draves, Reckase),
//! damit importierte .flame-Dateien gleich aussehen. Weitere Variationen
//! kommen in Phase 0 und Phase 5 dazu.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::Point;

/// Kleinster Wert für r², um Division durch null zu vermeiden.
const EPS: f64 = 1e-12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Variation {
    Linear,
    Sinusoidal,
    Spherical,
    Swirl,
    Horseshoe,
    Polar,
}

impl Variation {
    /// Name wie im flam3-XML-Format.
    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Sinusoidal => "sinusoidal",
            Self::Spherical => "spherical",
            Self::Swirl => "swirl",
            Self::Horseshoe => "horseshoe",
            Self::Polar => "polar",
        }
    }

    /// Alle Variationen, die dieser Renderer bereits kann.
    pub const ALL: [Self; 6] = [
        Self::Linear,
        Self::Sinusoidal,
        Self::Spherical,
        Self::Swirl,
        Self::Horseshoe,
        Self::Polar,
    ];

    /// Sucht eine unterstützte Variation über ihren flam3-Namen.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.name() == name)
    }

    pub fn apply(self, p: Point) -> Point {
        let (x, y) = (p.x, p.y);
        match self {
            Self::Linear => p,
            Self::Sinusoidal => Point::new(x.sin(), y.sin()),
            Self::Spherical => p * (1.0 / (p.norm_sqr() + EPS)),
            Self::Swirl => {
                let r2 = p.norm_sqr();
                let (s, c) = r2.sin_cos();
                Point::new(x * s - y * c, x * c + y * s)
            }
            Self::Horseshoe => {
                let r = p.norm() + EPS;
                Point::new((x - y) * (x + y) / r, 2.0 * x * y / r)
            }
            Self::Polar => {
                // flam3 definiert θ als atan2(x, y), nicht atan2(y, x).
                let theta = x.atan2(y);
                Point::new(theta / PI, p.norm() - 1.0)
            }
        }
    }
}

/// Eine Variation mit ihrem Gewicht innerhalb einer Transformation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WeightedVariation {
    pub kind: Variation,
    pub weight: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Point, b: Point) -> bool {
        (a.x - b.x).abs() < 1e-9 && (a.y - b.y).abs() < 1e-9
    }

    #[test]
    fn linear_is_identity() {
        let p = Point::new(0.25, -0.75);
        assert_eq!(Variation::Linear.apply(p), p);
    }

    #[test]
    fn spherical_inverts_radius() {
        let q = Variation::Spherical.apply(Point::new(2.0, 0.0));
        assert!(close(q, Point::new(0.5, 0.0)));
    }

    #[test]
    fn spherical_stays_finite_at_origin() {
        assert!(Variation::Spherical.apply(Point::ORIGIN).is_finite());
    }

    #[test]
    fn swirl_keeps_radius() {
        let p = Point::new(0.6, 0.8);
        let q = Variation::Swirl.apply(p);
        assert!((q.norm() - p.norm()).abs() < 1e-9);
    }

    #[test]
    fn polar_on_positive_y_axis() {
        let q = Variation::Polar.apply(Point::new(0.0, 2.0));
        assert!(close(q, Point::new(0.0, 1.0)));
    }

    #[test]
    fn serde_uses_flam3_names() {
        let json = serde_json::to_string(&Variation::Spherical).unwrap();
        assert_eq!(json, "\"spherical\"");
        assert_eq!(Variation::Spherical.name(), "spherical");
    }

    #[test]
    fn from_name_round_trip() {
        for v in Variation::ALL {
            assert_eq!(Variation::from_name(v.name()), Some(v));
        }
        assert_eq!(Variation::from_name("julian"), None);
    }
}
