//! Variationen: nichtlineare Funktionen der Ebene.
//!
//! Formeln und Namen folgen „The Fractal Flame Algorithm“ (Draves, Reckase)
//! und flam3 (`variations.c`), damit importierte .flame-Dateien gleich
//! aussehen. Hier stehen die Variationen ohne eigene Parameter und ohne
//! Zufall; die Nummer im Kommentar ist die aus flam3.
//!
//! Viele Formeln benutzen dieselben Größen, wie in flam3 vorab berechnet:
//!
//! ```text
//! r = √(x² + y²)            Abstand vom Ursprung
//! θ = atan2(x, y)           Winkel, in flam3 von der y-Achse aus gemessen
//! sin θ = x / r, cos θ = y / r
//! ```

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
    Handkerchief,
    Heart,
    Disc,
    Spiral,
    Hyperbolic,
    Diamond,
    Ex,
    Bent,
    Fisheye,
    Exponential,
    Power,
    Cosine,
    Eyefish,
    Bubble,
    Cylinder,
    Tangent,
    Cross,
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
            Self::Handkerchief => "handkerchief",
            Self::Heart => "heart",
            Self::Disc => "disc",
            Self::Spiral => "spiral",
            Self::Hyperbolic => "hyperbolic",
            Self::Diamond => "diamond",
            Self::Ex => "ex",
            Self::Bent => "bent",
            Self::Fisheye => "fisheye",
            Self::Exponential => "exponential",
            Self::Power => "power",
            Self::Cosine => "cosine",
            Self::Eyefish => "eyefish",
            Self::Bubble => "bubble",
            Self::Cylinder => "cylinder",
            Self::Tangent => "tangent",
            Self::Cross => "cross",
        }
    }

    /// Alle Variationen, die dieser Renderer bereits kann.
    pub const ALL: [Self; 23] = [
        Self::Linear,
        Self::Sinusoidal,
        Self::Spherical,
        Self::Swirl,
        Self::Horseshoe,
        Self::Polar,
        Self::Handkerchief,
        Self::Heart,
        Self::Disc,
        Self::Spiral,
        Self::Hyperbolic,
        Self::Diamond,
        Self::Ex,
        Self::Bent,
        Self::Fisheye,
        Self::Exponential,
        Self::Power,
        Self::Cosine,
        Self::Eyefish,
        Self::Bubble,
        Self::Cylinder,
        Self::Tangent,
        Self::Cross,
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
            // 6
            Self::Handkerchief => {
                let (r, theta) = (p.norm(), x.atan2(y));
                Point::new((theta + r).sin(), (theta - r).cos()) * r
            }
            // 7
            Self::Heart => {
                let (r, theta) = (p.norm(), x.atan2(y));
                let (s, c) = (theta * r).sin_cos();
                Point::new(s, -c) * r
            }
            // 8
            Self::Disc => {
                let (r, theta) = (p.norm(), x.atan2(y));
                let (s, c) = (PI * r).sin_cos();
                Point::new(s, c) * (theta / PI)
            }
            // 9
            Self::Spiral => {
                let r = p.norm() + EPS;
                let (sin_t, cos_t) = (x / r, y / r);
                let (s, c) = r.sin_cos();
                Point::new(cos_t + s, sin_t - c) * (1.0 / r)
            }
            // 10
            Self::Hyperbolic => {
                let r = p.norm() + EPS;
                let (sin_t, cos_t) = (x / r, y / r);
                Point::new(sin_t / r, cos_t * r)
            }
            // 11
            Self::Diamond => {
                let r = p.norm() + EPS;
                let (sin_t, cos_t) = (x / r, y / r);
                let (s, c) = r.sin_cos();
                Point::new(sin_t * c, cos_t * s)
            }
            // 12
            Self::Ex => {
                let (r, theta) = (p.norm(), x.atan2(y));
                let n0 = (theta + r).sin();
                let n1 = (theta - r).cos();
                let (m0, m1) = (n0.powi(3) * r, n1.powi(3) * r);
                Point::new(m0 + m1, m0 - m1)
            }
            // 14: links doppelt so weit, unten halb so weit.
            Self::Bent => {
                let nx = if x < 0.0 { 2.0 * x } else { x };
                let ny = if y < 0.0 { 0.5 * y } else { y };
                Point::new(nx, ny)
            }
            // 16: Achtung, flam3 vertauscht hier x und y (anders als Eyefish).
            Self::Fisheye => {
                let r = 2.0 / (p.norm() + 1.0);
                Point::new(r * y, r * x)
            }
            // 18
            Self::Exponential => {
                let d = (x - 1.0).exp();
                let (s, c) = (PI * y).sin_cos();
                Point::new(c, s) * d
            }
            // 19
            Self::Power => {
                let r = p.norm() + EPS;
                let (sin_t, cos_t) = (x / r, y / r);
                Point::new(cos_t, sin_t) * r.powf(sin_t)
            }
            // 20
            Self::Cosine => {
                let (s, c) = (PI * x).sin_cos();
                Point::new(c * y.cosh(), -s * y.sinh())
            }
            // 27: wie Fisheye, aber ohne Tausch.
            Self::Eyefish => p * (2.0 / (p.norm() + 1.0)),
            // 28
            Self::Bubble => p * (4.0 / (p.norm_sqr() + 4.0)),
            // 29
            Self::Cylinder => Point::new(x.sin(), y),
            // 42
            Self::Tangent => Point::new(x.sin() / y.cos(), y.tan()),
            // 48
            Self::Cross => {
                let s = x * x - y * y;
                p * (1.0 / (s * s + EPS)).sqrt()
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

    /// Werte für den Punkt (0,3; 0,4), unabhängig in Python mit den Formeln
    /// aus flam3 `variations.c` ausgerechnet (r = 0,5, θ = atan2(0,3; 0,4)).
    #[test]
    fn values_match_flam3() {
        let p = Point::new(0.3, 0.4);
        let cases = [
            (Variation::Handkerchief, 0.4550450, 0.4948607),
            (Variation::Heart, 0.1581139, -0.4743416),
            (Variation::Disc, 0.2048328, 0.0000000),
            (Variation::Spiral, 2.5588511, -0.5551651),
            (Variation::Hyperbolic, 1.2000000, 0.4000000),
            (Variation::Diamond, 0.5265495, 0.3835404),
            (Variation::Ex, 0.8616373, -0.1078427),
            (Variation::Fisheye, 0.5333333, 0.4000000),
            (Variation::Exponential, 0.1534533, 0.4722807),
            (Variation::Power, 0.5278032, 0.3958524),
            (Variation::Cosine, 0.6354384, -0.3323056),
            (Variation::Eyefish, 0.4000000, 0.5333333),
            (Variation::Bubble, 0.2823529, 0.3764706),
            (Variation::Cylinder, 0.2955202, 0.4000000),
            (Variation::Tangent, 0.3208476, 0.4227932),
            (Variation::Cross, 4.2857143, 5.7142857),
        ];
        for (v, x, y) in cases {
            let q = v.apply(p);
            assert!(
                (q.x - x).abs() < 1e-6 && (q.y - y).abs() < 1e-6,
                "{}: ({}, {}) statt ({x}, {y})",
                v.name(),
                q.x,
                q.y
            );
        }
    }

    #[test]
    fn bent_only_changes_negative_sides() {
        assert_eq!(
            Variation::Bent.apply(Point::new(1.0, 1.0)),
            Point::new(1.0, 1.0)
        );
        assert_eq!(
            Variation::Bent.apply(Point::new(-1.0, -1.0)),
            Point::new(-2.0, -0.5)
        );
    }

    #[test]
    fn all_stay_finite_near_the_origin() {
        // Kleine, aber nicht exakt null: dort teilen viele Formeln durch r.
        for v in Variation::ALL {
            let q = v.apply(Point::new(1e-9, -1e-9));
            assert!(q.is_finite(), "{}: {q:?}", v.name());
        }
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
