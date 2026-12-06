//! Variationen: nichtlineare Funktionen der Ebene.
//!
//! Formeln und Namen folgen „The Fractal Flame Algorithm“ (Draves, Reckase)
//! und flam3 (`variations.c`), damit importierte .flame-Dateien gleich
//! aussehen. Die Nummer im Kommentar ist die aus flam3.
//!
//! Neben dem Punkt bekommt eine Variation drei weitere Eingaben, siehe
//! [`WeightedVariation::apply`]: ihr Gewicht, die affine Abbildung ihrer
//! Transformation (einige wie `waves` lesen daraus Werte) und einen
//! Zufallsgenerator (für `julia`, `blur` und andere). Manche haben außerdem
//! eigene Parameter (z. B. `julian`: `power` und `dist`), siehe
//! [`Variation::params`] und [`WeightedVariation`].
//!
//! Viele Formeln benutzen dieselben Größen, wie in flam3 vorab berechnet:
//!
//! ```text
//! r = √(x² + y²)            Abstand vom Ursprung
//! θ = atan2(x, y)           Winkel, in flam3 von der y-Achse aus gemessen
//! sin θ = x / r, cos θ = y / r
//! ```

use std::collections::BTreeMap;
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

/// Höchstens so viele Parameter hat eine Variation (`ngon`, `pdj`).
pub const MAX_PARAMS: usize = 4;

/// Ein Parameter einer Variation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Param {
    pub name: &'static str,
    pub default: f64,
}

/// `PartialOrd`/`Ord`: Variationen lassen sich sortieren (in der Reihenfolge
/// der Aufzählung), z. B. für eine `BTreeSet` in [`crate::genome::learn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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
    Blob,
    Pdj,
    Fan2,
    Rings2,
    Perspective,
    Julian,
    Juliascope,
    Ngon,
    Curl,
    Rectangles,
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
            Self::Blob => "blob",
            Self::Pdj => "pdj",
            Self::Fan2 => "fan2",
            Self::Rings2 => "rings2",
            Self::Perspective => "perspective",
            Self::Julian => "julian",
            Self::Juliascope => "juliascope",
            Self::Ngon => "ngon",
            Self::Curl => "curl",
            Self::Rectangles => "rectangles",
        }
    }

    /// Alle Variationen, die dieser Renderer bereits kann.
    pub const ALL: [Self; 47] = [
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
        Self::Blob,
        Self::Pdj,
        Self::Fan2,
        Self::Rings2,
        Self::Perspective,
        Self::Julian,
        Self::Juliascope,
        Self::Ngon,
        Self::Curl,
        Self::Rectangles,
    ];

    /// Die eigenen Parameter der Variation, meist keine. Namen wie in flam3
    /// ohne Präfix: `julian_power` heißt hier `power`. Standardwerte wie in
    /// flam3; nur `perspective` bekommt `dist` = 1 statt 0, weil 0 durch
    /// null teilt (Dateien aus flam3 enthalten den Wert immer).
    pub fn params(self) -> &'static [Param] {
        // `const fn` und `const { … }` bauen die Tabellen schon beim
        // Kompilieren. Nur dadurch darf die Funktion eine Referenz darauf
        // zurückgeben: Die Tabellen liegen fest im Programm (`'static`).
        const fn p(name: &'static str, default: f64) -> Param {
            Param { name, default }
        }
        match self {
            Self::Blob => const { &[p("low", 0.0), p("high", 1.0), p("waves", 1.0)] },
            Self::Pdj => const { &[p("a", 0.0), p("b", 0.0), p("c", 0.0), p("d", 0.0)] },
            Self::Fan2 => const { &[p("x", 0.0), p("y", 0.0)] },
            Self::Rings2 => const { &[p("val", 0.0)] },
            Self::Perspective => const { &[p("angle", 0.0), p("dist", 1.0)] },
            Self::Julian | Self::Juliascope => const { &[p("power", 1.0), p("dist", 1.0)] },
            Self::Ngon => {
                const {
                    &[
                        p("sides", 5.0),
                        p("power", 3.0),
                        p("circle", 1.0),
                        p("corners", 2.0),
                    ]
                }
            }
            Self::Curl => const { &[p("c1", 1.0), p("c2", 0.0)] },
            Self::Rectangles => const { &[p("x", 1.0), p("y", 1.0)] },
            _ => &[],
        }
    }

    /// Sucht eine unterstützte Variation über ihren flam3-Namen.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.name() == name)
    }
}

/// Eine Variation mit Gewicht und Parametern innerhalb einer Transformation.
///
/// In JSON stehen die Parameter mit Namen, z. B.
/// `{"kind": "julian", "weight": 0.5, "params": {"power": 3, "dist": 1}}`.
/// Fehlende Parameter bekommen ihren Standardwert. Die Umwandlung erledigen
/// `serde(try_from, into)` und die Hilfsstruktur [`StoredVariation`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "StoredVariation", into = "StoredVariation")]
pub struct WeightedVariation {
    pub kind: Variation,
    pub weight: f64,
    /// Werte in der Reihenfolge von [`Variation::params`]; nicht benutzte
    /// Plätze bleiben 0. Ein festes Array statt `Vec`: kein Speicher auf dem
    /// Heap, und der Typ bleibt `Copy`.
    pub params: [f64; MAX_PARAMS],
}

impl WeightedVariation {
    /// Variation mit den Standardwerten ihrer Parameter.
    pub fn new(kind: Variation, weight: f64) -> Self {
        let mut params = [0.0; MAX_PARAMS];
        for (value, param) in params.iter_mut().zip(kind.params()) {
            *value = param.default;
        }
        Self {
            kind,
            weight,
            params,
        }
    }

    /// Wendet die Variation auf `p` an und liefert ihren Beitrag, schon mit
    /// dem Gewicht multipliziert.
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
    pub fn apply(&self, p: Point, pre: &Affine, rng: &mut Rng) -> Point {
        let (x, y) = (p.x, p.y);
        let w = self.weight;
        let unweighted = match self.kind {
            Variation::Linear => p,
            Variation::Sinusoidal => Point::new(x.sin(), y.sin()),
            Variation::Spherical => p * (1.0 / (p.norm_sqr() + EPS)),
            Variation::Swirl => {
                let r2 = p.norm_sqr();
                let (s, c) = r2.sin_cos();
                Point::new(x * s - y * c, x * c + y * s)
            }
            Variation::Horseshoe => {
                let r = p.norm() + EPS;
                Point::new((x - y) * (x + y) / r, 2.0 * x * y / r)
            }
            Variation::Polar => {
                // flam3 definiert θ als atan2(x, y), nicht atan2(y, x).
                let theta = x.atan2(y);
                Point::new(theta / PI, p.norm() - 1.0)
            }
            // 6
            Variation::Handkerchief => {
                let (r, theta) = (p.norm(), x.atan2(y));
                Point::new((theta + r).sin(), (theta - r).cos()) * r
            }
            // 7
            Variation::Heart => {
                let (r, theta) = (p.norm(), x.atan2(y));
                let (s, c) = (theta * r).sin_cos();
                Point::new(s, -c) * r
            }
            // 8
            Variation::Disc => {
                let (r, theta) = (p.norm(), x.atan2(y));
                let (s, c) = (PI * r).sin_cos();
                Point::new(s, c) * (theta / PI)
            }
            // 9
            Variation::Spiral => {
                let r = p.norm() + EPS;
                let (sin_t, cos_t) = (x / r, y / r);
                let (s, c) = r.sin_cos();
                Point::new(cos_t + s, sin_t - c) * (1.0 / r)
            }
            // 10
            Variation::Hyperbolic => {
                let r = p.norm() + EPS;
                let (sin_t, cos_t) = (x / r, y / r);
                Point::new(sin_t / r, cos_t * r)
            }
            // 11
            Variation::Diamond => {
                let r = p.norm() + EPS;
                let (sin_t, cos_t) = (x / r, y / r);
                let (s, c) = r.sin_cos();
                Point::new(sin_t * c, cos_t * s)
            }
            // 12
            Variation::Ex => {
                let (r, theta) = (p.norm(), x.atan2(y));
                let n0 = (theta + r).sin();
                let n1 = (theta - r).cos();
                let (m0, m1) = (n0.powi(3) * r, n1.powi(3) * r);
                Point::new(m0 + m1, m0 - m1)
            }
            // 14: links doppelt so weit, unten halb so weit.
            Variation::Bent => {
                let nx = if x < 0.0 { 2.0 * x } else { x };
                let ny = if y < 0.0 { 0.5 * y } else { y };
                Point::new(nx, ny)
            }
            // 16: Achtung, flam3 vertauscht hier x und y (anders als Eyefish).
            Variation::Fisheye => {
                let r = 2.0 / (p.norm() + 1.0);
                Point::new(r * y, r * x)
            }
            // 18
            Variation::Exponential => {
                let d = (x - 1.0).exp();
                let (s, c) = (PI * y).sin_cos();
                Point::new(c, s) * d
            }
            // 19
            Variation::Power => {
                let r = p.norm() + EPS;
                let (sin_t, cos_t) = (x / r, y / r);
                Point::new(cos_t, sin_t) * r.powf(sin_t)
            }
            // 20
            Variation::Cosine => {
                let (s, c) = (PI * x).sin_cos();
                Point::new(c * y.cosh(), -s * y.sinh())
            }
            // 27: wie Fisheye, aber ohne Tausch.
            Variation::Eyefish => p * (2.0 / (p.norm() + 1.0)),
            // 28
            Variation::Bubble => p * (4.0 / (p.norm_sqr() + 4.0)),
            // 29
            Variation::Cylinder => Point::new(x.sin(), y),
            // 42
            Variation::Tangent => Point::new(x.sin() / y.cos(), y.tan()),
            // 48
            Variation::Cross => {
                let s = x * x - y * y;
                p * (1.0 / (s * s + EPS)).sqrt()
            }
            // 13: eine der beiden Quadratwurzeln der komplexen Zahl, per
            // Zufall gewählt. So entstehen zwei gespiegelte Hälften.
            Variation::Julia => {
                let mut a = 0.5 * x.atan2(y);
                if rng.next_u64() & 1 == 1 {
                    a += PI;
                }
                let (s, c) = a.sin_cos();
                Point::new(c, s) * p.norm().sqrt()
            }
            // 15: Wellen. Höhe aus b und e, Wellenlänge aus den
            // Verschiebungen c und f der affinen Abbildung.
            Variation::Waves => {
                let dx2 = 1.0 / (pre.c * pre.c + FLAM3_EPS);
                let dy2 = 1.0 / (pre.f * pre.f + FLAM3_EPS);
                Point::new(x + pre.b * (y * dx2).sin(), y + pre.e * (x * dy2).sin())
            }
            // 17
            Variation::Popcorn => Point::new(
                x + pre.c * (3.0 * y).tan().sin(),
                y + pre.f * (3.0 * x).tan().sin(),
            ),
            // 21: Ringe der Breite c². `%` auf f64 rechnet wie `fmod` in C:
            // Das Ergebnis hat das Vorzeichen der linken Seite.
            Variation::Rings => {
                let r = p.norm() + EPS;
                let dx = pre.c * pre.c + FLAM3_EPS;
                let nr = (r + dx) % (2.0 * dx) - dx + r * (1.0 - dx);
                Point::new(y / r, x / r) * nr
            }
            // 22: Fächer. Der Kreis wird in Stücke der Breite π·c² geteilt,
            // jedes zweite um eine halbe Breite gedreht; f verschiebt die
            // Einteilung.
            Variation::Fan => {
                let dx = PI * (pre.c * pre.c + FLAM3_EPS);
                let half = 0.5 * dx;
                let mut a = x.atan2(y);
                a += if (a + pre.f) % dx > half { -half } else { half };
                let (s, c) = a.sin_cos();
                Point::new(c, s) * p.norm()
            }
            // 31: Punkt zufällig stauchen und verdrehen.
            Variation::Noise => {
                let (s, c) = (2.0 * PI * rng.next_f64()).sin_cos();
                let r = rng.next_f64();
                Point::new(x * c, y * s) * r
            }
            // 34: ein zufälliger Punkt in der Einheitskreisscheibe (nicht
            // gleichmäßig verteilt, zur Mitte hin dichter, wie in flam3).
            // Hängt gar nicht von p ab.
            Variation::Blur => {
                let (s, c) = (2.0 * PI * rng.next_f64()).sin_cos();
                Point::new(c, s) * rng.next_f64()
            }
            // 35: Summe von vier Zufallszahlen, eine grobe Glockenkurve.
            Variation::GaussianBlur => {
                let (s, c) = (2.0 * PI * rng.next_f64()).sin_cos();
                let r: f64 = (0..4).map(|_| rng.next_f64()).sum::<f64>() - 2.0;
                Point::new(c, s) * r
            }
            // 43: gleichmäßig im Quadrat [-0,5; 0,5]².
            Variation::Square => Point::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),

            // Ab hier Variationen mit eigenen Parametern. Die Zerlegung
            // `let [a, b, ..] = self.params` gibt den Einträgen Namen, in der
            // Reihenfolge von `Variation::params`.

            // 23: Kreis mit Beulen. `waves` Beulen, Radius zwischen `low`
            // und `high` mal r.
            Variation::Blob => {
                let [low, high, waves, _] = self.params;
                let a = x.atan2(y);
                p * (low + (high - low) * (0.5 + 0.5 * (waves * a).sin()))
            }
            // 24: Peter de Jong.
            Variation::Pdj => {
                let [a, b, c, d] = self.params;
                Point::new((a * y).sin() - (b * x).cos(), (c * x).sin() - (d * y).cos())
            }
            // 25: wie `fan`, aber mit eigenen Werten statt aus der Affinen.
            // `x` ist hier der Parameter, nicht die Koordinate.
            Variation::Fan2 => {
                let [fx, fy, _, _] = self.params;
                let dx = PI * (fx * fx + FLAM3_EPS);
                let half = 0.5 * dx;
                let mut a = x.atan2(y);
                // (a + fy) % dx, nur in flam3 mit einem `(int)` geschrieben.
                a += if (a + fy) % dx > half { -half } else { half };
                let (s, c) = a.sin_cos();
                Point::new(s, c) * p.norm()
            }
            // 26: wie `rings`, mit eigener Ringbreite. Die Formel weicht
            // leicht von `rings` ab; sie folgt dem flam3-Code, nicht dessen
            // Kommentar.
            Variation::Rings2 => {
                let [val, _, _, _] = self.params;
                let r = p.norm() + EPS;
                let dx = val * val + FLAM3_EPS;
                let nr = r - 2.0 * dx * ((r + dx) / (2.0 * dx)).trunc() + r * (1.0 - dx);
                Point::new(x / r, y / r) * nr
            }
            // 30: die Ebene gekippt (`angle` in Vierteldrehungen) und aus
            // Abstand `dist` betrachtet.
            Variation::Perspective => {
                let [angle, dist, _, _] = self.params;
                let (vsin, vcos) = (angle * PI / 2.0).sin_cos();
                let t = 1.0 / (dist - y * vsin);
                Point::new(dist * x * t, dist * vcos * y * t)
            }
            // 32: allgemeine Julia-Menge: eine von |power| Wurzeln, per
            // Zufall. Hier ist der Winkel atan2(y, x), wie in flam3.
            Variation::Julian => {
                let [power, dist, _, _] = self.params;
                let n = whole_power(power);
                let k = (n.abs() * rng.next_f64()).trunc();
                let a = (y.atan2(x) + 2.0 * PI * k) / n;
                let (s, c) = a.sin_cos();
                Point::new(c, s) * p.norm_sqr().powf(dist / n / 2.0)
            }
            // 33: wie `julian`, aber jede zweite Wurzel gespiegelt.
            Variation::Juliascope => {
                let [power, dist, _, _] = self.params;
                let n = whole_power(power);
                let k = (n.abs() * rng.next_f64()).trunc();
                let theta = y.atan2(x);
                let a = if k % 2.0 == 0.0 {
                    2.0 * PI * k + theta
                } else {
                    2.0 * PI * k - theta
                } / n;
                let (s, c) = a.sin_cos();
                Point::new(c, s) * p.norm_sqr().powf(dist / n / 2.0)
            }
            // 38: Vieleck mit `sides` Seiten.
            Variation::Ngon => {
                let [sides, power, circle, corners] = self.params;
                let r_factor = p.norm_sqr().powf(power / 2.0);
                let theta = y.atan2(x);
                let b = 2.0 * PI / sides;
                let mut phi = theta - b * (theta / b).floor();
                if phi > b / 2.0 {
                    phi -= b;
                }
                let amp = corners * (1.0 / (phi.cos() + FLAM3_EPS) - 1.0) + circle;
                p * (amp / (r_factor + FLAM3_EPS))
            }
            // 39: komplexe Division z / (1 + c1·z + c2·z²).
            Variation::Curl => {
                let [c1, c2, _, _] = self.params;
                let re = 1.0 + c1 * x + c2 * (x * x - y * y);
                let im = c1 * y + 2.0 * c2 * x * y;
                let r = 1.0 / (re * re + im * im);
                Point::new(x * re + y * im, y * re - x * im) * r
            }
            // 40: spiegelt jede Koordinate in einem Raster der Breite rx, ry.
            Variation::Rectangles => {
                let [rx, ry, _, _] = self.params;
                let fold = |v: f64, size: f64| {
                    if size == 0.0 {
                        v
                    } else {
                        (2.0 * (v / size).floor() + 1.0) * size - v
                    }
                };
                Point::new(fold(x, rx), fold(y, ry))
            }

            // Ab hier steckt das Gewicht in der Formel (siehe oben).
            // 41
            Variation::Arch => {
                let (s, c) = (rng.next_f64() * w * PI).sin_cos();
                return Point::new(s, s * s / c) * w;
            }
            // 44
            Variation::Rays => {
                let ang = w * rng.next_f64() * PI;
                let r = w / (p.norm_sqr() + FLAM3_EPS);
                let tanr = w * ang.tan() * r;
                return Point::new(x.cos(), y.sin()) * tanr;
            }
            // 45
            Variation::Blade => {
                let (s, c) = (rng.next_f64() * w * p.norm()).sin_cos();
                return Point::new(c + s, c - s) * (w * x);
            }
            // 46
            Variation::Secant2 => {
                let cr = (w * p.norm()).cos();
                let icr = 1.0 / cr;
                let ny = if cr < 0.0 { icr + 1.0 } else { icr - 1.0 };
                return Point::new(x, ny) * w;
            }
            // 47: log10(sin²) wird bei sin = 0 zu -∞; flam3 setzt dann -30.
            Variation::Twintrian => {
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

/// So steht eine [`WeightedVariation`] in JSON.
#[derive(Serialize, Deserialize)]
struct StoredVariation {
    kind: Variation,
    weight: f64,
    // `BTreeMap` statt `HashMap`: sortiert, damit die Datei immer gleich
    // aussieht.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    params: BTreeMap<String, f64>,
}

impl From<WeightedVariation> for StoredVariation {
    fn from(v: WeightedVariation) -> Self {
        let params = v
            .kind
            .params()
            .iter()
            .zip(v.params)
            .map(|(param, value)| (param.name.to_string(), value))
            .collect();
        Self {
            kind: v.kind,
            weight: v.weight,
            params,
        }
    }
}

/// `TryFrom` statt `From`, weil das schiefgehen kann: Ein unbekannter
/// Parametername ist vermutlich ein Tippfehler und soll nicht still
/// verschwinden.
impl TryFrom<StoredVariation> for WeightedVariation {
    type Error = String;

    fn try_from(stored: StoredVariation) -> Result<Self, String> {
        let mut v = Self::new(stored.kind, stored.weight);
        for (name, value) in stored.params {
            let index = v
                .kind
                .params()
                .iter()
                .position(|p| p.name == name)
                .ok_or_else(|| format!("{} hat keinen Parameter {name}", v.kind.name()))?;
            v.params[index] = value;
        }
        Ok(v)
    }
}

/// Potenz für `julian` und `juliascope`: in flam3 eine ganze Zahl. 0 ergäbe
/// eine Division durch null, deshalb wird daraus 1.
fn whole_power(power: f64) -> f64 {
    let n = power.round();
    if n == 0.0 { 1.0 } else { n }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Variation mit Gewicht 1, ohne affine Abbildung, mit festem Zufall.
    fn at(v: Variation, p: Point) -> Point {
        WeightedVariation::new(v, 1.0).apply(p, &Affine::IDENTITY, &mut Rng::new(1))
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
            let q = WeightedVariation::new(v, w).apply(p, &pre, &mut Rng::new(1));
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
            let q =
                WeightedVariation::new(Variation::Julia, 1.0).apply(p, &Affine::IDENTITY, &mut rng);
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
            let mut run =
                |v: Variation| WeightedVariation::new(v, w).apply(p, &Affine::IDENTITY, &mut rng);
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

    /// Variation mit Gewicht 1 und den angegebenen Parametern.
    fn with_params(kind: Variation, params: &[f64]) -> WeightedVariation {
        let mut v = WeightedVariation::new(kind, 1.0);
        v.params[..params.len()].copy_from_slice(params);
        v
    }

    /// Variationen mit eigenen Parametern, Werte wieder in Python mit den
    /// flam3-Formeln nachgerechnet.
    #[test]
    fn values_with_params_match_flam3() {
        let p = Point::new(0.3, 0.4);
        let cases = [
            (Variation::Blob, &[0.2, 1.5, 3.0][..], 0.4375200, 0.5833600),
            (
                Variation::Pdj,
                &[1.1, -0.7, 2.3, 0.4],
                -0.5520914,
                -0.3506901,
            ),
            (Variation::Fan2, &[0.5, 0.2], 0.4302372, 0.2547468),
            // Anderes y: der andere Zweig.
            (Variation::Fan2, &[0.5, 0.9], 0.1240905, 0.4843568),
            (Variation::Rings2, &[0.3], 0.2490000, 0.3320000),
            (Variation::Perspective, &[0.4, 2.0], 0.3399653, 0.3667170),
            (Variation::Ngon, &[5.0, 3.0, 1.0, 2.0], 2.6726262, 3.5635016),
            (Variation::Curl, &[0.6, 0.3], 0.3279826, 0.2568330),
            (Variation::Rectangles, &[0.25, 0.15], 0.4500000, 0.3500000),
        ];
        for (kind, params, x, y) in cases {
            let q = with_params(kind, params).apply(p, &Affine::IDENTITY, &mut Rng::new(1));
            assert!(
                (q.x - x).abs() < 1e-6 && (q.y - y).abs() < 1e-6,
                "{} {params:?}: ({}, {}) statt ({x}, {y})",
                kind.name(),
                q.x,
                q.y
            );
        }
    }

    /// Komplexe Potenz z^n durch wiederholtes Multiplizieren (n > 0) bzw.
    /// Kehrwert davon (n < 0).
    fn complex_power(z: Point, n: i32) -> Point {
        let mul = |a: Point, b: Point| Point::new(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
        let mut out = Point::new(1.0, 0.0);
        for _ in 0..n.abs() {
            out = mul(out, z);
        }
        if n < 0 {
            out = Point::new(out.x, -out.y) * (1.0 / out.norm_sqr());
        }
        out
    }

    /// `julian` mit dist = 1 liefert eine n-te Wurzel: hoch n genommen kommt
    /// der Punkt zurück. `juliascope` spiegelt jede zweite Wurzel, dann
    /// kommt der gespiegelte Punkt zurück.
    #[test]
    fn julian_and_juliascope_are_roots() {
        let p = Point::new(0.3, 0.4);
        let mirrored = Point::new(p.x, -p.y);
        let mut rng = Rng::new(5);
        for n in [1, 3, -2] {
            let julian = with_params(Variation::Julian, &[f64::from(n), 1.0]);
            let scope = with_params(Variation::Juliascope, &[f64::from(n), 1.0]);
            for _ in 0..50 {
                let q = complex_power(julian.apply(p, &Affine::IDENTITY, &mut rng), n);
                assert!(close(q, p), "julian {n}: {q:?}");
                let q = complex_power(scope.apply(p, &Affine::IDENTITY, &mut rng), n);
                assert!(close(q, p) || close(q, mirrored), "juliascope {n}: {q:?}");
            }
        }
    }

    #[test]
    fn params_round_trip_through_json() {
        let v = with_params(Variation::Julian, &[3.0, 0.5]);
        let json = serde_json::to_string(&v).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"julian","weight":1.0,"params":{"dist":0.5,"power":3.0}}"#
        );
        assert_eq!(serde_json::from_str::<WeightedVariation>(&json).unwrap(), v);

        // Ohne Parameter: kein leeres "params" in der Datei.
        let plain = WeightedVariation::new(Variation::Swirl, 0.5);
        let json = serde_json::to_string(&plain).unwrap();
        assert_eq!(json, r#"{"kind":"swirl","weight":0.5}"#);
    }

    #[test]
    fn missing_params_get_defaults_and_unknown_ones_fail() {
        let v: WeightedVariation =
            serde_json::from_str(r#"{"kind":"ngon","weight":1,"params":{"sides":6}}"#).unwrap();
        assert_eq!(v.params, [6.0, 3.0, 1.0, 2.0]);
        let err = serde_json::from_str::<WeightedVariation>(
            r#"{"kind":"ngon","weight":1,"params":{"side":6}}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("side"), "{err}");
    }

    #[test]
    fn param_tables_fit() {
        for v in Variation::ALL {
            assert!(v.params().len() <= MAX_PARAMS, "{}", v.name());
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
        assert_eq!(Variation::from_name("super_shape"), None);
        assert_eq!(
            Variation::from_name("gaussian_blur"),
            Some(Variation::GaussianBlur)
        );
    }
}
