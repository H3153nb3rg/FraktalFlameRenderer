//! Variationen: nichtlineare Funktionen der Ebene.
//!
//! Formeln und Namen folgen „The Fractal Flame Algorithm“ (Draves, Reckase)
//! und flam3 (`variations.c`), damit importierte .flame-Dateien gleich
//! aussehen. Die Nummer im Kommentar ist die aus flam3.
//!
//! Neben dem Punkt bekommt eine Variation drei weitere Eingaben, siehe
//! [`Variation::apply`]: ihr Gewicht, die affine Abbildung ihrer
//! Transformation (einige wie `waves` lesen daraus Werte) und einen
//! Zufallsgenerator (für `julia`, `blur` und andere). Variationen mit eigenen
//! Parametern (z. B. `blob`, `julian`) fehlen noch.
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
use crate::affine::Affine;
use crate::rng::Rng;

/// Kleinster Wert für r², um Division durch null zu vermeiden.
const EPS: f64 = 1e-12;

/// Das EPS aus flam3. Wo es in eine Formel eingeht und nicht nur eine
/// Division schützt (z. B. `rings`: Ringbreite c² + EPS), nehmen wir genau
/// diesen Wert.
const FLAM3_EPS: f64 = 1e-10;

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
    Julia,
    Waves,
    Popcorn,
    Rings,
    Fan,
    Noise,
    Blur,
    GaussianBlur,
    Arch,
    Square,
    Rays,
    Blade,
    Secant2,
    Twintrian,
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
            Self::Julia => "julia",
            Self::Waves => "waves",
            Self::Popcorn => "popcorn",
            Self::Rings => "rings",
            Self::Fan => "fan",
            Self::Noise => "noise",
            Self::Blur => "blur",
            Self::GaussianBlur => "gaussian_blur",
            Self::Arch => "arch",
            Self::Square => "square",
            Self::Rays => "rays",
            Self::Blade => "blade",
            Self::Secant2 => "secant2",
            Self::Twintrian => "twintrian",
        }
    }

    /// Alle Variationen, die dieser Renderer bereits kann.
    pub const ALL: [Self; 37] = [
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
        Self::Julia,
        Self::Waves,
        Self::Popcorn,
        Self::Rings,
        Self::Fan,
        Self::Noise,
        Self::Blur,
        Self::GaussianBlur,
        Self::Arch,
        Self::Square,
        Self::Rays,
        Self::Blade,
        Self::Secant2,
        Self::Twintrian,
    ];

    /// Sucht eine unterstützte Variation über ihren flam3-Namen.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.name() == name)
    }

    /// Wendet die Variation auf `p` an und liefert ihren Beitrag, schon mit
    /// `weight` multipliziert.
    ///
    /// - `pre`: die affine Abbildung der Transformation, aus der `p` gerade
    ///   kommt. `waves`, `popcorn`, `rings` und `fan` lesen daraus ihre
    ///   Stärke, so wie in flam3.
    /// - `rng`: Zufall für Variationen wie `julia` oder `blur`. `&mut`, weil
    ///   jede gezogene Zahl den Zustand des Generators weiterschiebt.
    ///
    /// Fast alle Variationen werden einfach mit dem Gewicht multipliziert.
    /// Ein paar ältere aus Apophysis (arch, rays, blade, secant2,
    /// twintrian) benutzen das Gewicht aber auch *in* der Formel; die geben
    /// ihr Ergebnis mit `return` direkt zurück, statt in die Multiplikation
    /// am Ende zu laufen.
    pub fn apply(self, p: Point, weight: f64, pre: &Affine, rng: &mut Rng) -> Point {
        let (x, y) = (p.x, p.y);
        let w = weight;
        let unweighted = match self {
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
            // 13: eine der beiden Quadratwurzeln der komplexen Zahl, per
            // Zufall gewählt. So entstehen zwei gespiegelte Hälften.
            Self::Julia => {
                let mut a = 0.5 * x.atan2(y);
                if rng.next_u64() & 1 == 1 {
                    a += PI;
                }
                let (s, c) = a.sin_cos();
                Point::new(c, s) * p.norm().sqrt()
            }
            // 15: Wellen. Höhe aus b und e, Wellenlänge aus den
            // Verschiebungen c und f der affinen Abbildung.
            Self::Waves => {
                let dx2 = 1.0 / (pre.c * pre.c + FLAM3_EPS);
                let dy2 = 1.0 / (pre.f * pre.f + FLAM3_EPS);
                Point::new(x + pre.b * (y * dx2).sin(), y + pre.e * (x * dy2).sin())
            }
            // 17
            Self::Popcorn => Point::new(
                x + pre.c * (3.0 * y).tan().sin(),
                y + pre.f * (3.0 * x).tan().sin(),
            ),
            // 21: Ringe der Breite c². `%` auf f64 rechnet wie `fmod` in C:
            // Das Ergebnis hat das Vorzeichen der linken Seite.
            Self::Rings => {
                let r = p.norm() + EPS;
                let dx = pre.c * pre.c + FLAM3_EPS;
                let nr = (r + dx) % (2.0 * dx) - dx + r * (1.0 - dx);
                Point::new(y / r, x / r) * nr
            }
            // 22: Fächer. Der Kreis wird in Stücke der Breite π·c² geteilt,
            // jedes zweite um eine halbe Breite gedreht; f verschiebt die
            // Einteilung.
            Self::Fan => {
                let dx = PI * (pre.c * pre.c + FLAM3_EPS);
                let half = 0.5 * dx;
                let mut a = x.atan2(y);
                a += if (a + pre.f) % dx > half { -half } else { half };
                let (s, c) = a.sin_cos();
                Point::new(c, s) * p.norm()
            }
            // 31: Punkt zufällig stauchen und verdrehen.
            Self::Noise => {
                let (s, c) = (2.0 * PI * rng.next_f64()).sin_cos();
                let r = rng.next_f64();
                Point::new(x * c, y * s) * r
            }
            // 34: ein zufälliger Punkt in der Einheitskreisscheibe (nicht
            // gleichmäßig verteilt, zur Mitte hin dichter, wie in flam3).
            // Hängt gar nicht von p ab.
            Self::Blur => {
                let (s, c) = (2.0 * PI * rng.next_f64()).sin_cos();
                Point::new(c, s) * rng.next_f64()
            }
            // 35: Summe von vier Zufallszahlen, eine grobe Glockenkurve.
            Self::GaussianBlur => {
                let (s, c) = (2.0 * PI * rng.next_f64()).sin_cos();
                let r: f64 = (0..4).map(|_| rng.next_f64()).sum::<f64>() - 2.0;
                Point::new(c, s) * r
            }
            // 43: gleichmäßig im Quadrat [-0,5; 0,5]².
            Self::Square => Point::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),

            // Ab hier steckt das Gewicht in der Formel (siehe oben).
            // 41
            Self::Arch => {
                let (s, c) = (rng.next_f64() * w * PI).sin_cos();
                return Point::new(s, s * s / c) * w;
            }
            // 44
            Self::Rays => {
                let ang = w * rng.next_f64() * PI;
                let r = w / (p.norm_sqr() + FLAM3_EPS);
                let tanr = w * ang.tan() * r;
                return Point::new(x.cos(), y.sin()) * tanr;
            }
            // 45
            Self::Blade => {
                let (s, c) = (rng.next_f64() * w * p.norm()).sin_cos();
                return Point::new(c + s, c - s) * (w * x);
            }
            // 46
            Self::Secant2 => {
                let cr = (w * p.norm()).cos();
                let icr = 1.0 / cr;
                let ny = if cr < 0.0 { icr + 1.0 } else { icr - 1.0 };
                return Point::new(x, ny) * w;
            }
            // 47: log10(sin²) wird bei sin = 0 zu -∞; flam3 setzt dann -30.
            Self::Twintrian => {
                let (s, c) = (rng.next_f64() * w * p.norm()).sin_cos();
                let mut diff = (s * s).log10() + c;
                if !diff.is_finite() {
                    diff = -30.0;
                }
                return Point::new(diff, diff - s * PI) * (w * x);
            }
        };
        unweighted * w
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

    /// Variation mit Gewicht 1, ohne affine Abbildung, mit festem Zufall.
    fn at(v: Variation, p: Point) -> Point {
        v.apply(p, 1.0, &Affine::IDENTITY, &mut Rng::new(1))
    }

    fn close(a: Point, b: Point) -> bool {
        (a.x - b.x).abs() < 1e-9 && (a.y - b.y).abs() < 1e-9
    }

    #[test]
    fn linear_is_identity() {
        let p = Point::new(0.25, -0.75);
        assert_eq!(at(Variation::Linear, p), p);
    }

    #[test]
    fn spherical_inverts_radius() {
        let q = at(Variation::Spherical, Point::new(2.0, 0.0));
        assert!(close(q, Point::new(0.5, 0.0)));
    }

    #[test]
    fn spherical_stays_finite_at_origin() {
        assert!(at(Variation::Spherical, Point::ORIGIN).is_finite());
    }

    #[test]
    fn swirl_keeps_radius() {
        let p = Point::new(0.6, 0.8);
        let q = at(Variation::Swirl, p);
        assert!((q.norm() - p.norm()).abs() < 1e-9);
    }

    #[test]
    fn polar_on_positive_y_axis() {
        let q = at(Variation::Polar, Point::new(0.0, 2.0));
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
            let q = at(v, p);
            assert!(
                (q.x - x).abs() < 1e-6 && (q.y - y).abs() < 1e-6,
                "{}: ({}, {}) statt ({x}, {y})",
                v.name(),
                q.x,
                q.y
            );
        }
    }

    /// Wie oben, für Variationen, die Werte aus der affinen Abbildung lesen
    /// oder ihr Gewicht in der Formel benutzen. Ebenfalls in Python
    /// nachgerechnet.
    #[test]
    fn values_with_affine_and_weight_match_flam3() {
        let p = Point::new(0.3, 0.4);
        let pre = Affine {
            a: 0.9,
            b: 0.5,
            c: 0.3,
            d: -0.1,
            e: 0.7,
            f: -0.3,
        };
        let cases = [
            (Variation::Waves, 1.0, -0.1821586, 0.2666024),
            (Variation::Popcorn, 1.0, 0.4617484, 0.1143584),
            (Variation::Rings, 1.0, 0.3320000, 0.2490000),
            (Variation::Fan, 1.0, 0.3537391, 0.3533676),
            (Variation::Secant2, 0.8, 0.2400000, 0.0685635),
            // Großes Gewicht: cos(w·r) < 0, der andere Zweig.
            (Variation::Secant2, 3.5, 1.0500000, -16.1357781),
        ];
        for (v, w, x, y) in cases {
            let q = v.apply(p, w, &pre, &mut Rng::new(1));
            assert!(
                (q.x - x).abs() < 1e-6 && (q.y - y).abs() < 1e-6,
                "{} (Gewicht {w}): ({}, {}) statt ({x}, {y})",
                v.name(),
                q.x,
                q.y
            );
        }
    }

    /// `julia` liefert eine Quadratwurzel: Zum Quadrat genommen (als
    /// komplexe Zahl) kommt der Punkt zurück, wegen flam3s Winkel aber mit
    /// vertauschten Koordinaten. Beide Wurzeln kommen vor.
    #[test]
    fn julia_is_a_square_root() {
        let p = Point::new(0.3, 0.4);
        let mut rng = Rng::new(7);
        let mut signs = [false; 2];
        for _ in 0..100 {
            let q = Variation::Julia.apply(p, 1.0, &Affine::IDENTITY, &mut rng);
            let square = Point::new(q.x * q.x - q.y * q.y, 2.0 * q.x * q.y);
            assert!(close(square, Point::new(p.y, p.x)), "{q:?}");
            signs[usize::from(q.x > 0.0)] = true;
        }
        assert_eq!(signs, [true, true]);
    }

    /// Zufällige Variationen: Jedes Ergebnis muss in seinem Bereich liegen.
    #[test]
    fn random_variations_stay_in_range() {
        let p = Point::new(0.3, -0.4);
        let w = 0.7;
        let mut rng = Rng::new(3);
        for _ in 0..1000 {
            let mut run = |v: Variation| v.apply(p, w, &Affine::IDENTITY, &mut rng);
            assert!(run(Variation::Blur).norm() <= w);
            assert!(run(Variation::GaussianBlur).norm() <= 2.0 * w);
            let q = run(Variation::Square);
            assert!(q.x.abs() <= 0.5 * w && q.y.abs() <= 0.5 * w);
            let q = run(Variation::Noise);
            assert!((q.x / p.x).powi(2) + (q.y / p.y).powi(2) <= w * w + 1e-12);
            assert!(run(Variation::Arch).x.abs() <= w);
            // blade: (c + s)² + (c - s)² = 2, also |q| = √2 · w · |x|.
            let q = run(Variation::Blade);
            assert!((q.norm() - 2f64.sqrt() * w * p.x.abs()).abs() < 1e-12);
            assert!(run(Variation::Rays).is_finite());
            assert!(run(Variation::Twintrian).is_finite());
        }
    }

    #[test]
    fn bent_only_changes_negative_sides() {
        assert_eq!(
            at(Variation::Bent, Point::new(1.0, 1.0)),
            Point::new(1.0, 1.0)
        );
        assert_eq!(
            at(Variation::Bent, Point::new(-1.0, -1.0)),
            Point::new(-2.0, -0.5)
        );
    }

    #[test]
    fn all_stay_finite_near_the_origin() {
        // Kleine, aber nicht exakt null: dort teilen viele Formeln durch r.
        for v in Variation::ALL {
            let q = at(v, Point::new(1e-9, -1e-9));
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
        assert_eq!(
            Variation::from_name("gaussian_blur"),
            Some(Variation::GaussianBlur)
        );
    }
}
