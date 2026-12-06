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

/// Höchstens so viele Parameter hat eine Variation (`super_shape` hat
/// sechs, `lazysusan` fünf). 8 lässt Platz für `mobius` und die GPU liest
/// zwei vec4 auf einmal.
pub const MAX_PARAMS: usize = 8;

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
    // Ab hier die zweite Runde aus flam3 (Nummern 36, 37 und 49 bis 66
    // in `variations.c`, dazu 81).
    RadialBlur,
    Pie,
    Disc2,
    SuperShape,
    Flower,
    Conic,
    Parabola,
    Bent2,
    Bipolar,
    Boarders,
    Butterfly,
    Cell,
    Cpow,
    Curve,
    Edisc,
    Elliptic,
    Escher,
    Foci,
    Lazysusan,
    Loonie,
    Waves2,
    // Die dritte Runde: der Rest aus flam3 (Nummern 67 bis 98).
    PreBlur,
    Modulus,
    Oscilloscope,
    Polar2,
    Popcorn2,
    Scry,
    Separation,
    Split,
    Splits,
    Stripes,
    Wedge,
    WedgeJulia,
    WedgeSph,
    Whorl,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Sec,
    Csc,
    Cot,
    Sinh,
    Cosh,
    Tanh,
    Sech,
    Csch,
    Coth,
    Auger,
    Flux,
    Mobius,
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
            Self::RadialBlur => "radial_blur",
            Self::Pie => "pie",
            Self::Disc2 => "disc2",
            Self::SuperShape => "super_shape",
            Self::Flower => "flower",
            Self::Conic => "conic",
            Self::Parabola => "parabola",
            Self::Bent2 => "bent2",
            Self::Bipolar => "bipolar",
            Self::Boarders => "boarders",
            Self::Butterfly => "butterfly",
            Self::Cell => "cell",
            Self::Cpow => "cpow",
            Self::Curve => "curve",
            Self::Edisc => "edisc",
            Self::Elliptic => "elliptic",
            Self::Escher => "escher",
            Self::Foci => "foci",
            Self::Lazysusan => "lazysusan",
            Self::Loonie => "loonie",
            Self::Waves2 => "waves2",
            Self::PreBlur => "pre_blur",
            Self::Modulus => "modulus",
            Self::Oscilloscope => "oscilloscope",
            Self::Polar2 => "polar2",
            Self::Popcorn2 => "popcorn2",
            Self::Scry => "scry",
            Self::Separation => "separation",
            Self::Split => "split",
            Self::Splits => "splits",
            Self::Stripes => "stripes",
            Self::Wedge => "wedge",
            Self::WedgeJulia => "wedge_julia",
            Self::WedgeSph => "wedge_sph",
            Self::Whorl => "whorl",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Sec => "sec",
            Self::Csc => "csc",
            Self::Cot => "cot",
            Self::Sinh => "sinh",
            Self::Cosh => "cosh",
            Self::Tanh => "tanh",
            Self::Sech => "sech",
            Self::Csch => "csch",
            Self::Coth => "coth",
            Self::Auger => "auger",
            Self::Flux => "flux",
            Self::Mobius => "mobius",
        }
    }

    /// Alle Variationen, die dieser Renderer bereits kann.
    pub const ALL: [Self; 99] = [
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
        Self::RadialBlur,
        Self::Pie,
        Self::Disc2,
        Self::SuperShape,
        Self::Flower,
        Self::Conic,
        Self::Parabola,
        Self::Bent2,
        Self::Bipolar,
        Self::Boarders,
        Self::Butterfly,
        Self::Cell,
        Self::Cpow,
        Self::Curve,
        Self::Edisc,
        Self::Elliptic,
        Self::Escher,
        Self::Foci,
        Self::Lazysusan,
        Self::Loonie,
        Self::Waves2,
        Self::PreBlur,
        Self::Modulus,
        Self::Oscilloscope,
        Self::Polar2,
        Self::Popcorn2,
        Self::Scry,
        Self::Separation,
        Self::Split,
        Self::Splits,
        Self::Stripes,
        Self::Wedge,
        Self::WedgeJulia,
        Self::WedgeSph,
        Self::Whorl,
        Self::Exp,
        Self::Log,
        Self::Sin,
        Self::Cos,
        Self::Tan,
        Self::Sec,
        Self::Csc,
        Self::Cot,
        Self::Sinh,
        Self::Cosh,
        Self::Tanh,
        Self::Sech,
        Self::Csch,
        Self::Coth,
        Self::Auger,
        Self::Flux,
        Self::Mobius,
    ];

    /// Die eigenen Parameter der Variation, meist keine. Namen wie in flam3
    /// ohne Präfix: `julian_power` heißt hier `power`. Standardwerte wie in
    /// flam3, mit ein paar Ausnahmen, deren flam3-Standard nichts
    /// Sinnvolles zeigt (Dateien aus flam3 enthalten die Werte ohnehin):
    /// `perspective` bekommt `dist` = 1 statt 0, weil 0 durch null teilt;
    /// `modulus` x = y = 1 und `mobius` a = d = 1 statt 0, damit beide im
    /// Editor erst einmal wie `linear` aussehen; `wedge_julia` `dist` = 1
    /// wie bei `julian`.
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
            Self::RadialBlur => const { &[p("angle", 0.0)] },
            Self::Pie => const { &[p("slices", 6.0), p("rotation", 0.0), p("thickness", 0.5)] },
            Self::Disc2 => const { &[p("rot", 0.0), p("twist", 0.0)] },
            Self::SuperShape => {
                const {
                    &[
                        p("rnd", 0.0),
                        p("m", 0.0),
                        p("n1", 1.0),
                        p("n2", 1.0),
                        p("n3", 1.0),
                        p("holes", 0.0),
                    ]
                }
            }
            Self::Flower => const { &[p("petals", 0.0), p("holes", 0.0)] },
            Self::Conic => const { &[p("eccentricity", 1.0), p("holes", 0.0)] },
            Self::Parabola => const { &[p("height", 0.0), p("width", 0.0)] },
            Self::Bent2 => const { &[p("x", 1.0), p("y", 1.0)] },
            Self::Bipolar => const { &[p("shift", 0.0)] },
            Self::Cell => const { &[p("size", 1.0)] },
            Self::Cpow => const { &[p("r", 1.0), p("i", 0.0), p("power", 1.0)] },
            Self::Curve => {
                const {
                    &[
                        p("xamp", 0.0),
                        p("yamp", 0.0),
                        p("xlength", 1.0),
                        p("ylength", 1.0),
                    ]
                }
            }
            Self::Escher => const { &[p("beta", 0.0)] },
            Self::Lazysusan => {
                const {
                    &[
                        p("spin", 0.0),
                        p("space", 0.0),
                        p("twist", 0.0),
                        p("x", 0.0),
                        p("y", 0.0),
                    ]
                }
            }
            Self::Waves2 => {
                const {
                    &[
                        p("freqx", 0.0),
                        p("scalex", 0.0),
                        p("freqy", 0.0),
                        p("scaley", 0.0),
                    ]
                }
            }
            Self::Modulus => const { &[p("x", 1.0), p("y", 1.0)] },
            Self::Oscilloscope => {
                const {
                    &[
                        p("separation", 1.0),
                        p("frequency", PI),
                        p("amplitude", 1.0),
                        p("damping", 0.0),
                    ]
                }
            }
            Self::Popcorn2 => const { &[p("x", 0.0), p("y", 0.0), p("c", 0.0)] },
            Self::Separation => {
                const {
                    &[
                        p("x", 0.0),
                        p("xinside", 0.0),
                        p("y", 0.0),
                        p("yinside", 0.0),
                    ]
                }
            }
            Self::Split => const { &[p("xsize", 0.0), p("ysize", 0.0)] },
            Self::Splits => const { &[p("x", 0.0), p("y", 0.0)] },
            Self::Stripes => const { &[p("space", 0.0), p("warp", 0.0)] },
            Self::Wedge | Self::WedgeSph => {
                const {
                    &[
                        p("angle", 0.0),
                        p("hole", 0.0),
                        p("count", 1.0),
                        p("swirl", 0.0),
                    ]
                }
            }
            Self::WedgeJulia => {
                const {
                    &[
                        p("angle", 0.0),
                        p("count", 1.0),
                        p("power", 1.0),
                        p("dist", 1.0),
                    ]
                }
            }
            Self::Whorl => const { &[p("inside", 0.0), p("outside", 0.0)] },
            Self::Auger => {
                const {
                    &[
                        p("freq", 1.0),
                        p("weight", 0.5),
                        p("sym", 0.0),
                        p("scale", 1.0),
                    ]
                }
            }
            Self::Flux => const { &[p("spread", 0.0)] },
            Self::Mobius => {
                const {
                    &[
                        p("re_a", 1.0),
                        p("im_a", 0.0),
                        p("re_b", 0.0),
                        p("im_b", 0.0),
                        p("re_c", 0.0),
                        p("im_c", 0.0),
                        p("re_d", 1.0),
                        p("im_d", 0.0),
                    ]
                }
            }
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
                let [low, high, waves, ..] = self.params;
                let a = x.atan2(y);
                p * (low + (high - low) * (0.5 + 0.5 * (waves * a).sin()))
            }
            // 24: Peter de Jong.
            Variation::Pdj => {
                let [a, b, c, d, ..] = self.params;
                Point::new((a * y).sin() - (b * x).cos(), (c * x).sin() - (d * y).cos())
            }
            // 25: wie `fan`, aber mit eigenen Werten statt aus der Affinen.
            // `x` ist hier der Parameter, nicht die Koordinate.
            Variation::Fan2 => {
                let [fx, fy, ..] = self.params;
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
                let [val, _, ..] = self.params;
                let r = p.norm() + EPS;
                let dx = val * val + FLAM3_EPS;
                let nr = r - 2.0 * dx * ((r + dx) / (2.0 * dx)).trunc() + r * (1.0 - dx);
                Point::new(x / r, y / r) * nr
            }
            // 30: die Ebene gekippt (`angle` in Vierteldrehungen) und aus
            // Abstand `dist` betrachtet.
            Variation::Perspective => {
                let [angle, dist, ..] = self.params;
                let (vsin, vcos) = (angle * PI / 2.0).sin_cos();
                let t = 1.0 / (dist - y * vsin);
                Point::new(dist * x * t, dist * vcos * y * t)
            }
            // 32: allgemeine Julia-Menge: eine von |power| Wurzeln, per
            // Zufall. Hier ist der Winkel atan2(y, x), wie in flam3.
            Variation::Julian => {
                let [power, dist, ..] = self.params;
                let n = whole_power(power);
                let k = (n.abs() * rng.next_f64()).trunc();
                let a = (y.atan2(x) + 2.0 * PI * k) / n;
                let (s, c) = a.sin_cos();
                Point::new(c, s) * p.norm_sqr().powf(dist / n / 2.0)
            }
            // 33: wie `julian`, aber jede zweite Wurzel gespiegelt.
            Variation::Juliascope => {
                let [power, dist, ..] = self.params;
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
                let [sides, power, circle, corners, ..] = self.params;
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
                let [c1, c2, ..] = self.params;
                let re = 1.0 + c1 * x + c2 * (x * x - y * y);
                let im = c1 * y + 2.0 * c2 * x * y;
                let r = 1.0 / (re * re + im * im);
                Point::new(x * re + y * im, y * re - x * im) * r
            }
            // 40: spiegelt jede Koordinate in einem Raster der Breite rx, ry.
            Variation::Rectangles => {
                let [rx, ry, ..] = self.params;
                let fold = |v: f64, size: f64| {
                    if size == 0.0 {
                        v
                    } else {
                        (2.0 * (v / size).floor() + 1.0) * size - v
                    }
                };
                Point::new(fold(x, rx), fold(y, ry))
            }
            // 37: Zufallspunkt in einem von `slices` Tortenstücken.
            Variation::Pie => {
                let [slices, rotation, thickness, ..] = self.params;
                // `as i64` schneidet ab wie `(int)` in C.
                let slice = (rng.next_f64() * slices + 0.5) as i64 as f64;
                let a = rotation + 2.0 * PI * (slice + rng.next_f64() * thickness) / slices;
                let (s, c) = a.sin_cos();
                Point::new(c, s) * rng.next_f64()
            }
            // 49: wie `disc`, aber verdreht. flam3 rechnet die Hilfswerte
            // vorab (`disc2_precalc`); hier bei jedem Aufruf, das kostet wenig.
            Variation::Disc2 => {
                let [rot, twist, ..] = self.params;
                let (mut sin_add, mut cos_add) = twist.sin_cos();
                cos_add -= 1.0;
                let k = if twist > 2.0 * PI {
                    1.0 + twist - 2.0 * PI
                } else if twist < -2.0 * PI {
                    1.0 + twist + 2.0 * PI
                } else {
                    1.0
                };
                sin_add *= k;
                cos_add *= k;
                let (s, c) = (rot * PI * (x + y)).sin_cos();
                let r = x.atan2(y) / PI;
                Point::new(s + cos_add, c + sin_add) * r
            }
            // 50: die „Superformel“ von Johan Gielis: Sterne, Blüten,
            // Vielecke mit runden oder spitzen Ecken.
            Variation::SuperShape => {
                let [rnd, m, n1, n2, n3, holes, ..] = self.params;
                let r = p.norm();
                let theta = m / 4.0 * y.atan2(x) + PI / 4.0;
                let (st, ct) = theta.sin_cos();
                let t = ct.abs().powf(n2) + st.abs().powf(n3);
                let random = rng.next_f64();
                let f = ((rnd * random + (1.0 - rnd) * r) - holes) * t.powf(-1.0 / n1) / r;
                p * f
            }
            // 51: Blütenblätter mit Zufall im Radius.
            Variation::Flower => {
                let [petals, holes, ..] = self.params;
                let theta = y.atan2(x);
                p * ((rng.next_f64() - holes) * (petals * theta).cos() / p.norm())
            }
            // 52: Kegelschnitt (Ellipse, Parabel, Hyperbel je nach Exzentrizität).
            Variation::Conic => {
                let [ecc, holes, ..] = self.params;
                let r = p.norm();
                let ct = x / r;
                p * ((rng.next_f64() - holes) * ecc / (1.0 + ecc * ct) / r)
            }
            // 53
            Variation::Parabola => {
                let [height, width, ..] = self.params;
                let (s, c) = p.norm().sin_cos();
                let px = height * s * s * rng.next_f64();
                let py = width * c * rng.next_f64();
                Point::new(px, py)
            }
            // 54: wie `bent`, aber mit einstellbaren Faktoren.
            Variation::Bent2 => {
                let [bx, by, ..] = self.params;
                Point::new(
                    if x < 0.0 { x * bx } else { x },
                    if y < 0.0 { y * by } else { y },
                )
            }
            // 55: bipolare Koordinaten. `%` ist bei f64 der Rest wie `fmod`.
            Variation::Bipolar => {
                let [shift, ..] = self.params;
                let r2 = p.norm_sqr();
                let t = r2 + 1.0;
                let x2 = 2.0 * x;
                let half = PI / 2.0;
                let mut ny = 0.5 * (2.0 * y).atan2(r2 - 1.0) - half * shift;
                if ny > half {
                    ny = -half + (ny + half) % PI;
                } else if ny < -half {
                    ny = half - (half - ny) % PI;
                }
                Point::new(
                    0.25 * (2.0 / PI) * ((t + x2) / (t - x2)).ln(),
                    (2.0 / PI) * ny,
                )
            }
            // 56: Kacheln mit Rand. `round_ties_even` rundet wie `rint` in C
            // (x,5 zur geraden Zahl).
            Variation::Boarders => {
                let (rx, ry) = (x.round_ties_even(), y.round_ties_even());
                let (ox, oy) = (x - rx, y - ry);
                let (bx, by) = (ox * 0.5 + rx, oy * 0.5 + ry);
                if rng.next_f64() >= 0.75 {
                    Point::new(bx, by)
                } else if ox.abs() >= oy.abs() {
                    let s = if ox >= 0.0 { 0.25 } else { -0.25 };
                    Point::new(bx + s, by + s * oy / ox)
                } else {
                    let s = if oy >= 0.0 { 0.25 } else { -0.25 };
                    Point::new(bx + s * ox / oy, by + s)
                }
            }
            // 57: Faktor 4 / √(3π).
            Variation::Butterfly => {
                let y2 = 2.0 * y;
                let r = 1.302_940_031_741_119_8
                    * ((y * x).abs() / (FLAM3_EPS + x * x + y2 * y2)).sqrt();
                Point::new(r * x, r * y2)
            }
            // 58: verschiebt Rasterzellen so, dass negative und positive
            // Zellen sich abwechseln (verzahnt).
            Variation::Cell => {
                let [size, ..] = self.params;
                let cx = (x / size).floor();
                let cy = (y / size).floor();
                let (dx, dy) = (x - cx * size, y - cy * size);
                let interleave = |c: f64| if c >= 0.0 { 2.0 * c } else { -(2.0 * c + 1.0) };
                Point::new(dx + interleave(cx) * size, -(dy + interleave(cy) * size))
            }
            // 59: komplexe Potenz z^(r + i·i) / power, mit Zufallszweig.
            Variation::Cpow => {
                let [cr, ci, power, ..] = self.params;
                let a = y.atan2(x);
                let lnr = 0.5 * p.norm_sqr().ln();
                let (vc, vd) = (cr / power, ci / power);
                let branch = (power * rng.next_f64()).floor();
                let ang = vc * a + vd * lnr + 2.0 * PI / power * branch;
                let (s, c) = ang.sin_cos();
                Point::new(c, s) * (vc * lnr - vd * a).exp()
            }
            // 60: Gaußsche Beule, in x abhängig von y und umgekehrt.
            Variation::Curve => {
                let [xamp, yamp, xlen, ylen, ..] = self.params;
                let px = (xlen * xlen).max(1e-20);
                let py = (ylen * ylen).max(1e-20);
                Point::new(
                    x + xamp * (-y * y / px).exp(),
                    y + yamp * (-x * x / py).exp(),
                )
            }
            // 61: elliptische Scheibe. `max(0)` und `clamp` fangen Rundungs-
            // fehler ab, die flam3 als NaN durchlässt.
            Variation::Edisc => {
                let tmp = p.norm_sqr() + 1.0;
                let tmp2 = 2.0 * x;
                let xmax = ((tmp + tmp2).sqrt() + (tmp - tmp2).sqrt()) * 0.5;
                let a1 = (xmax + (xmax - 1.0).max(0.0).sqrt()).ln();
                let a2 = -(x / xmax).clamp(-1.0, 1.0).acos();
                let (mut snv, csv) = a1.sin_cos();
                if y > 0.0 {
                    snv = -snv;
                }
                Point::new(a2.cosh() * csv, a2.sinh() * snv) * (1.0 / 11.570_346_32)
            }
            // 62: elliptische Koordinaten.
            Variation::Elliptic => {
                let tmp = p.norm_sqr() + 1.0;
                let x2 = 2.0 * x;
                let xmax = 0.5 * ((tmp + x2).sqrt() + (tmp - x2).sqrt());
                let a = x / xmax;
                let b = (1.0 - a * a).max(0.0).sqrt();
                let ssx = (xmax - 1.0).max(0.0).sqrt();
                let ny = (xmax + ssx).ln();
                Point::new(a.atan2(b), if y > 0.0 { ny } else { -ny }) * (2.0 / PI)
            }
            // 63: Escher-artige Spirale (komplexe Potenz mit Winkel beta).
            Variation::Escher => {
                let [beta, ..] = self.params;
                let a = y.atan2(x);
                let lnr = 0.5 * p.norm_sqr().ln();
                let (seb, ceb) = beta.sin_cos();
                let vc = 0.5 * (1.0 + ceb);
                let vd = 0.5 * seb;
                let (s, c) = (vc * a + vd * lnr).sin_cos();
                Point::new(c, s) * (vc * lnr - vd * a).exp()
            }
            // 64: Brennpunkte (bipolare Kurven). `+ EPS` nur gegen die
            // Division durch null genau im Ursprung.
            Variation::Foci => {
                let ex = x.exp() * 0.5;
                let enx = 0.25 / ex;
                let (s, c) = y.sin_cos();
                Point::new(ex - enx, s) * (1.0 / (ex + enx - c + EPS))
            }
            // 81: Wellen, deren Stärke man einstellt (`waves` nimmt sie aus der Affine).
            Variation::Waves2 => {
                let [freqx, scalex, freqy, scaley, ..] = self.params;
                Point::new(
                    x + scalex * (y * freqx).sin(),
                    y + scaley * (x * freqy).sin(),
                )
            }

            // Die dritte Runde. pre_blur verschiebt den Punkt *vor* allen
            // Variationen, siehe `pre_blur` unten; hier trägt sie nichts bei.
            // 67
            Variation::PreBlur => return Point::ORIGIN,
            // 68: faltet die Ebene in das Rechteck [-x, x] × [-y, y] zurück.
            Variation::Modulus => {
                let [mx, my, ..] = self.params;
                Point::new(modulus(x, mx), modulus(y, my))
            }
            // 69: spiegelt y innerhalb einer (gedämpften) Kosinuswelle.
            Variation::Oscilloscope => {
                let [separation, frequency, amplitude, damping, ..] = self.params;
                let wave = (2.0 * PI * frequency * x).cos();
                let envelope = if damping == 0.0 {
                    amplitude
                } else {
                    amplitude * (-x.abs() * damping).exp()
                };
                let t = envelope * wave + separation;
                if y.abs() <= t { Point::new(x, -y) } else { p }
            }
            // 70: polar mit logarithmischem Abstand. θ wie in flam3 als
            // atan2(x, y).
            Variation::Polar2 => {
                Point::new(x.atan2(y), 0.5 * (p.norm_sqr() + EPS).ln()) * (1.0 / PI)
            }
            // 71: popcorn mit eigenen Parametern statt Werten aus der Affine.
            Variation::Popcorn2 => {
                let [px, py, c, ..] = self.params;
                Point::new(x + px * (y * c).tan().sin(), y + py * (x * c).tan().sin())
            }
            // 73: schiebt die Halbebenen auseinander.
            Variation::Separation => {
                let [sx, sxi, sy, syi, ..] = self.params;
                let part = |t: f64, s: f64, inside: f64| {
                    let h = (t * t + s * s).sqrt();
                    if t > 0.0 {
                        h - t * inside
                    } else {
                        -(h + t * inside)
                    }
                };
                Point::new(part(x, sx, sxi), part(y, sy, syi))
            }
            // 74: spiegelt in Streifen, je nach Vorzeichen eines Kosinus.
            Variation::Split => {
                let [xsize, ysize, ..] = self.params;
                let nx = if (y * ysize * PI).cos() >= 0.0 { x } else { -x };
                let ny = if (x * xsize * PI).cos() >= 0.0 { y } else { -y };
                Point::new(nx, ny)
            }
            // 75: schiebt die vier Quadranten auseinander.
            Variation::Splits => {
                let [sx, sy, ..] = self.params;
                let apart = |t: f64, s: f64| if t >= 0.0 { t + s } else { t - s };
                Point::new(apart(x, sx), apart(y, sy))
            }
            // 76: Streifen: x rückt zur nächsten ganzen Zahl, y biegt sich.
            Variation::Stripes => {
                let [space, warp, ..] = self.params;
                let round = (x + 0.5).floor();
                let offset = x - round;
                Point::new(offset * (1.0 - space) + round, y + offset * offset * warp)
            }
            // 77 und 79: schneidet die Ebene in Keile und schiebt sie
            // auseinander; wedge_sph mit 1/r statt r (wie spherical).
            Variation::Wedge | Variation::WedgeSph => {
                let [angle, hole, count, swirl, ..] = self.params;
                let r = if self.kind == Variation::Wedge {
                    p.norm()
                } else {
                    1.0 / (p.norm() + FLAM3_EPS)
                };
                let a = y.atan2(x) + swirl * r;
                let c = ((count * a + PI) / (2.0 * PI)).floor();
                let comp = 1.0 - angle * count / (2.0 * PI);
                let (s, co) = (a * comp + c * angle).sin_cos();
                Point::new(co, s) * (r + hole)
            }
            // 78: julian, deren Äste zusätzlich in Keile geschnitten werden.
            Variation::WedgeJulia => {
                let [angle, count, power, dist, ..] = self.params;
                let power = if power == 0.0 { 1.0 } else { power };
                let r = p.norm_sqr().powf(dist / power / 2.0);
                // Ein zufälliger Ast: ganze Zahl in [0, |power|).
                let branch = (power.abs() * rng.next_f64()).floor();
                let a = (y.atan2(x) + 2.0 * PI * branch) / power;
                let c = ((count * a + PI) / (2.0 * PI)).floor();
                let cf = 1.0 - angle * count / (2.0 * PI);
                let (s, co) = (a * cf + c * angle).sin_cos();
                Point::new(co, s) * r
            }
            // 82 bis 95: komplexe Funktionen von z = x + iy (von cothe). Wo
            // flam3 durch null teilen kann (csc, cot, csch, coth im
            // Ursprung), steht `+ EPS` im Nenner.
            Variation::Exp => {
                let (s, c) = y.sin_cos();
                Point::new(c, s) * x.exp()
            }
            Variation::Log => Point::new(0.5 * (p.norm_sqr() + EPS).ln(), y.atan2(x)),
            Variation::Sin => Point::new(x.sin() * y.cosh(), x.cos() * y.sinh()),
            Variation::Cos => Point::new(x.cos() * y.cosh(), -x.sin() * y.sinh()),
            Variation::Tan => {
                let den = 1.0 / ((2.0 * x).cos() + (2.0 * y).cosh());
                Point::new((2.0 * x).sin(), (2.0 * y).sinh()) * den
            }
            Variation::Sec => {
                let den = 2.0 / ((2.0 * x).cos() + (2.0 * y).cosh());
                Point::new(x.cos() * y.cosh(), x.sin() * y.sinh()) * den
            }
            Variation::Csc => {
                let den = 2.0 / ((2.0 * y).cosh() - (2.0 * x).cos() + EPS);
                Point::new(x.sin() * y.cosh(), -x.cos() * y.sinh()) * den
            }
            Variation::Cot => {
                let den = 1.0 / ((2.0 * y).cosh() - (2.0 * x).cos() + EPS);
                Point::new((2.0 * x).sin(), -(2.0 * y).sinh()) * den
            }
            Variation::Sinh => Point::new(x.sinh() * y.cos(), x.cosh() * y.sin()),
            Variation::Cosh => Point::new(x.cosh() * y.cos(), x.sinh() * y.sin()),
            Variation::Tanh => {
                let den = 1.0 / ((2.0 * y).cos() + (2.0 * x).cosh());
                Point::new((2.0 * x).sinh(), (2.0 * y).sin()) * den
            }
            Variation::Sech => {
                let den = 2.0 / ((2.0 * y).cos() + (2.0 * x).cosh());
                Point::new(y.cos() * x.cosh(), -y.sin() * x.sinh()) * den
            }
            Variation::Csch => {
                let den = 2.0 / ((2.0 * x).cosh() - (2.0 * y).cos() + EPS);
                Point::new(x.sinh() * y.cos(), -x.cosh() * y.sin()) * den
            }
            Variation::Coth => {
                let den = 1.0 / ((2.0 * x).cosh() - (2.0 * y).cos() + EPS);
                Point::new((2.0 * x).sinh(), (2.0 * y).sin()) * den
            }
            // 96: Bohrer-Wellen (von Xyrus01).
            Variation::Auger => {
                let [freq, aw, sym, scale, ..] = self.params;
                let s = (freq * x).sin();
                let t = (freq * y).sin();
                let dy = y + aw * (scale * s / 2.0 + y.abs() * s);
                let dx = x + aw * (scale * t / 2.0 + x.abs() * t);
                Point::new(x + sym * (dx - x), dy)
            }
            // 98: Möbius-Transformation (a·z + b) / (c·z + d) mit komplexen
            // a, b, c, d (von eralex).
            Variation::Mobius => {
                let [re_a, im_a, re_b, im_b, re_c, im_c, re_d, im_d] = self.params;
                let u = Point::new(re_a * x - im_a * y + re_b, re_a * y + im_a * x + im_b);
                let v = Point::new(re_c * x - im_c * y + re_d, re_c * y + im_c * x + im_d);
                let rad = 1.0 / (v.norm_sqr() + EPS);
                Point::new(u.x * v.x + u.y * v.y, u.y * v.x - u.x * v.y) * rad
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
            // 36: Unschärfe entlang Kreisen (Drehung) und Strahlen (Zoom).
            // Nur der Zufallsanteil hängt vom Gewicht ab.
            Variation::RadialBlur => {
                let [angle, ..] = self.params;
                let (spin, zoom) = (angle * PI / 2.0).sin_cos();
                let g: f64 = (0..4).map(|_| rng.next_f64()).sum::<f64>() - 2.0;
                let g = w * g;
                let a = y.atan2(x) + spin * g;
                let rz = zoom * g - 1.0;
                let (s, c) = a.sin_cos();
                return Point::new(c, s) * p.norm() + p * rz;
            }
            // 65: dreht eine Scheibe vom Radius w um (x, -y), außen Abstand.
            Variation::Lazysusan => {
                let [spin, space, twist, lx, ly, ..] = self.params;
                let q = Point::new(x - lx, y + ly);
                let r = q.norm();
                let shifted = |v: Point| Point::new(v.x + lx, v.y - ly);
                if r < w {
                    let a = q.y.atan2(q.x) + spin + twist * (w - r);
                    let (s, c) = a.sin_cos();
                    return shifted(Point::new(c, s) * (w * r));
                }
                return shifted(q * (w * (1.0 + space / r)));
            }
            // 66: innerhalb des Kreises mit Radius w nach außen gestülpt.
            Variation::Loonie => {
                let r2 = p.norm_sqr();
                let w2 = w * w;
                if r2 < w2 {
                    return p * (w * (w2 / r2 - 1.0).sqrt());
                }
                return p * w;
            }
            // 72: wie spherical, aber mit 1/w statt 1 im Nenner; flam3
            // multipliziert das Ergebnis nicht mit w. `+ EPS` nur für den
            // Ursprung.
            Variation::Scry => {
                let t = p.norm_sqr();
                let r = 1.0 / (t.sqrt() * (t + 1.0 / (w + FLAM3_EPS)) + EPS);
                return p * r;
            }
            // 80: Wirbel, der zum Kreis mit Radius w hin immer stärker dreht.
            Variation::Whorl => {
                let [inside, outside, ..] = self.params;
                let r = p.norm();
                let twist = if r < w { inside } else { outside };
                let (s, c) = (y.atan2(x) + twist / (w - r)).sin_cos();
                return Point::new(c, s) * (w * r);
            }
            // 97: Feldlinien zwischen zwei Polen bei x = ±w (von meckie).
            Variation::Flux => {
                let [spread, ..] = self.params;
                let xpw = x + w;
                let xmw = x - w;
                let ratio = (y * y + xpw * xpw).sqrt() / ((y * y + xmw * xmw).sqrt() + EPS);
                let avgr = w * (2.0 + spread) * ratio.sqrt();
                let avga = (y.atan2(xmw) - y.atan2(xpw)) * 0.5;
                let (s, c) = avga.sin_cos();
                return Point::new(c, s) * avgr;
            }
        };
        unweighted * w
    }
}

impl WeightedVariation {
    /// 67, `pre_blur`: eine zufällige Verschiebung des Punkts, bevor die
    /// Variationen der Transformation ihn sehen (siehe
    /// [`crate::Transform::apply`]). Abstand ungefähr normalverteilt (Summe
    /// von vier Zufallszahlen) mit Breite w, Richtung gleichverteilt.
    pub fn pre_blur(&self, rng: &mut Rng) -> Point {
        let g: f64 = (0..4).map(|_| rng.next_f64()).sum::<f64>() - 2.0;
        let (s, c) = (rng.next_f64() * 2.0 * PI).sin_cos();
        Point::new(c, s) * (self.weight * g)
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

/// Eine Koordinate von `modulus`: faltet `t` in [-m, m] zurück. `%` auf
/// f64 rechnet wie `fmod` in C (Rest mit dem Vorzeichen von `t`). m = 0
/// ergäbe in flam3 NaN; der Grenzwert für m → 0 ist 0.
fn modulus(t: f64, m: f64) -> f64 {
    if m == 0.0 {
        0.0
    } else if t > m {
        -m + (t + m) % (2.0 * m)
    } else if t < -m {
        m - (m - t) % (2.0 * m)
    } else {
        t
    }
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

    /// Die zweite Runde aus flam3, an (0,3; 0,4) bzw. am angegebenen Punkt.
    /// Werte wieder unabhängig in Python mit den Formeln aus `variations.c`
    /// nachgerechnet. Variationen mit Zufall stehen weiter unten.
    #[test]
    fn second_batch_matches_flam3() {
        // Variation, Parameter, Startpunkt, erwartetes x und y
        type Case = (Variation, &'static [f64], (f64, f64), f64, f64);
        let cases: [Case; 18] = [
            (
                Variation::Disc2,
                &[0.7, 1.3],
                (0.3, 0.4),
                0.0546915,
                0.2038022,
            ),
            // twist > 2π: der Sonderfall in `disc2_precalc`
            (
                Variation::Disc2,
                &[0.4, 7.0],
                (0.3, 0.4),
                0.0712836,
                0.3616012,
            ),
            // rnd = 0: ohne Zufall
            (
                Variation::SuperShape,
                &[0.0, 5.0, 2.0, 1.5, 0.8, 0.1],
                (0.3, 0.4),
                0.2223578,
                0.2964771,
            ),
            (Variation::Bent2, &[-0.5, 2.0], (-0.3, 0.4), 0.15, 0.4),
            (Variation::Bipolar, &[0.3], (0.3, 0.4), 0.1664711, 0.4397355),
            (Variation::Butterfly, &[], (0.3, 0.4), 0.1584802, 0.4226137),
            (Variation::Cell, &[0.25], (0.3, 0.4), 0.55, -0.65),
            (Variation::Cell, &[0.25], (-0.7, -0.2), 1.3, -0.3),
            // power = 1: nur ein Zweig, kein Zufall
            (
                Variation::Cpow,
                &[1.3, 0.4, 1.0],
                (0.3, 0.4),
                0.1679522,
                0.2243705,
            ),
            (
                Variation::Curve,
                &[0.5, -0.3, 0.8, 1.2],
                (0.3, 0.4),
                0.6894004,
                0.1181761,
            ),
            (Variation::Edisc, &[], (0.3, 0.4), 0.1605443, 0.0450960),
            (Variation::Elliptic, &[], (0.3, 0.4), 0.1786543, 0.2011610),
            (Variation::Elliptic, &[], (0.3, -0.4), 0.1786543, -0.2011610),
            (Variation::Escher, &[0.9], (0.3, 0.4), 0.3515841, 0.1832062),
            (Variation::Foci, &[], (0.3, 0.4), 2.4503248, 3.1334576),
            (
                Variation::Waves2,
                &[2.0, 0.3, 3.0, 0.2],
                (0.3, 0.4),
                0.5152068,
                0.5566654,
            ),
            // Gewicht 1: Punkt liegt innerhalb der Scheibe bzw. des Kreises
            (
                Variation::Lazysusan,
                &[0.5, 0.3, 0.7, 0.1, -0.2],
                (0.3, 0.4),
                0.0392109,
                0.4762330,
            ),
            (Variation::Loonie, &[], (0.3, 0.4), 0.5196152, 0.6928203),
        ];
        for (kind, params, (px, py), x, y) in cases {
            let q = with_params(kind, params).apply(
                Point::new(px, py),
                &Affine::IDENTITY,
                &mut Rng::new(1),
            );
            assert!(
                (q.x - x).abs() < 1e-6 && (q.y - y).abs() < 1e-6,
                "{} {params:?}: ({}, {}) statt ({x}, {y})",
                kind.name(),
                q.x,
                q.y
            );
        }
        // Gewicht nicht 1: lazysusan außerhalb der Scheibe, loonie außerhalb
        // des Kreises.
        let outside = |kind: Variation, params: &[f64], w: f64| {
            let mut v = with_params(kind, params);
            v.weight = w;
            v.apply(Point::new(0.3, 0.4), &Affine::IDENTITY, &mut Rng::new(1))
        };
        let q = outside(Variation::Lazysusan, &[0.5, 0.3, 0.7, 0.1, -0.2], 0.3);
        assert!(
            (q.x - 0.1229099).abs() < 1e-6 && (q.y - 0.2817015).abs() < 1e-6,
            "{q:?}"
        );
        let q = outside(Variation::Loonie, &[], 0.4);
        assert!(
            (q.x - 0.12).abs() < 1e-9 && (q.y - 0.16).abs() < 1e-9,
            "{q:?}"
        );
    }

    /// Die dritte Runde aus flam3 (modulus bis mobius), Werte wieder
    /// unabhängig in Python mit den Formeln aus `variations.c` nachgerechnet.
    /// wedge_julia mit power 1 hat nur einen Ast und damit keinen Zufall.
    #[test]
    fn third_batch_matches_flam3() {
        type Case = (Variation, &'static [f64], (f64, f64), f64, f64);
        let cases: [Case; 28] = [
            (
                Variation::Modulus,
                &[0.25, 0.6],
                (0.7, -0.9),
                0.2000000,
                0.3000000,
            ),
            (
                Variation::Oscilloscope,
                &[1.0, 1.0, 1.2, 0.4],
                (0.3, 0.4),
                0.3000000,
                -0.4000000,
            ),
            (
                Variation::Oscilloscope,
                &[0.1, 1.0, 0.2, 0.0],
                (0.3, 0.4),
                0.3000000,
                0.4000000,
            ),
            (Variation::Polar2, &[], (0.3, 0.4), 0.2048328, -0.2206356),
            (
                Variation::Popcorn2,
                &[0.1, 0.15, 2.0],
                (0.3, 0.4),
                0.3857113,
                0.4948006,
            ),
            (
                Variation::Separation,
                &[0.3, 0.2, 0.4, -0.3],
                (0.3, -0.4),
                0.3642641,
                -0.6856854,
            ),
            (
                Variation::Split,
                &[0.6, -0.4],
                (0.9, 0.4),
                0.9000000,
                -0.4000000,
            ),
            (
                Variation::Splits,
                &[0.2, -0.3],
                (0.3, -0.4),
                0.5000000,
                -0.1000000,
            ),
            (
                Variation::Stripes,
                &[0.4, 2.0],
                (1.3, 0.4),
                1.1800000,
                0.5800000,
            ),
            (
                Variation::Wedge,
                &[0.6, 0.1, 3.0, 0.3],
                (0.3, 0.4),
                0.1204500,
                0.5877855,
            ),
            (
                Variation::WedgeSph,
                &[0.6, 0.1, 3.0, 0.3],
                (0.3, 0.4),
                -0.2492294,
                2.0851582,
            ),
            (
                Variation::WedgeJulia,
                &[0.5, 2.0, 1.0, 1.0],
                (0.3, 0.4),
                0.3555582,
                0.3515372,
            ),
            (Variation::Exp, &[], (0.3, 0.4), 1.2433023, 0.5256598),
            // ln(0,5) = -ln 2, weil |z|² = 0,25
            (
                Variation::Log,
                &[],
                (0.3, 0.4),
                -std::f64::consts::LN_2,
                0.9272952,
            ),
            (Variation::Sin, &[], (0.3, 0.4), 0.3194787, 0.3924067),
            (Variation::Cos, &[], (0.3, 0.4), 1.0327879, -0.1213856),
            (Variation::Tan, &[], (0.3, 0.4), 0.2610737, 0.4106335),
            (Variation::Sec, &[], (0.3, 0.4), 0.9550601, 0.1122501),
            (Variation::Csc, &[], (0.3, 0.4), 1.2477217, -1.5325413),
            (Variation::Cot, &[], (0.3, 0.4), 1.1026034, -1.7342455),
            (Variation::Sinh, &[], (0.3, 0.4), 0.2804818, 0.4070740),
            (Variation::Cosh, &[], (0.3, 0.4), 0.9628205, 0.1185858),
            (Variation::Tanh, &[], (0.3, 0.4), 0.3382547, 0.3811321),
            (Variation::Sech, &[], (0.3, 0.4), 1.0230952, -0.1260095),
            (Variation::Csch, &[], (0.3, 0.4), 1.1477315, -1.6657469),
            (Variation::Coth, &[], (0.3, 0.4), 1.3025933, 1.4677107),
            (
                Variation::Auger,
                &[3.0, 0.7, 0.5, 0.6],
                (0.3, -0.4),
                0.1042718,
                -0.0161698,
            ),
            (
                Variation::Mobius,
                &[0.8, 0.2, 0.1, -0.3, 0.3, 0.1, 1.0, 0.2],
                (0.3, 0.4),
                0.2457143,
                -0.0057143,
            ),
        ];
        for (kind, params, (px, py), x, y) in cases {
            let q = with_params(kind, params).apply(
                Point::new(px, py),
                &Affine::IDENTITY,
                &mut Rng::new(1),
            );
            assert!(
                (q.x - x).abs() < 1e-6 && (q.y - y).abs() < 1e-6,
                "{} {params:?}: ({}, {}) statt ({x}, {y})",
                kind.name(),
                q.x,
                q.y
            );
        }
        // Variationen mit dem Gewicht in der Formel, an (0,3; 0,4).
        let weighted = |kind: Variation, params: &[f64], w: f64| {
            let mut v = with_params(kind, params);
            v.weight = w;
            v.apply(Point::new(0.3, 0.4), &Affine::IDENTITY, &mut Rng::new(1))
        };
        let close = |q: Point, x: f64, y: f64| (q.x - x).abs() < 1e-6 && (q.y - y).abs() < 1e-6;
        let q = weighted(Variation::Scry, &[], 0.5);
        assert!(close(q, 0.2666667, 0.3555556), "scry {q:?}");
        // whorl innerhalb (r = 0,5 < w) und außerhalb des Kreises
        let q = weighted(Variation::Whorl, &[0.4, 0.2], 0.7);
        assert!(close(q, -0.3419941, 0.0744313), "whorl innen {q:?}");
        let q = weighted(Variation::Whorl, &[0.4, 0.2], 0.3);
        assert!(close(q, 0.1496037, -0.0108961), "whorl außen {q:?}");
        let q = weighted(Variation::Flux, &[0.7], 0.6);
        assert!(close(q, 1.4168155, 1.7782301), "flux {q:?}");
    }

    /// pre_blur trägt selbst nichts bei, verschiebt aber den Eingang der
    /// anderen Variationen, im Mittel um nichts und höchstens um 2·w.
    #[test]
    fn pre_blur_moves_the_input() {
        let v = WeightedVariation::new(Variation::PreBlur, 0.3);
        let mut rng = Rng::new(3);
        let p = Point::new(0.3, 0.4);
        assert_eq!(v.apply(p, &Affine::IDENTITY, &mut rng), Point::ORIGIN);
        let mut sum = Point::ORIGIN;
        for _ in 0..10_000 {
            let d = v.pre_blur(&mut rng);
            assert!(d.norm() <= 2.0 * 0.3);
            sum = sum + d;
        }
        assert!((sum * 1e-4).norm() < 0.01, "{sum:?}");
        // In einer Transformation: linear allein gibt den verwackelten Punkt.
        let t = crate::Transform {
            weight: 1.0,
            color: 0.0,
            color_speed: 0.5,
            opacity: 1.0,
            pre: Affine::IDENTITY,
            variations: vec![v, WeightedVariation::new(Variation::Linear, 1.0)],
            post: None,
        };
        let q = t.apply(p, &mut Rng::new(3));
        let moved = Point::new(q.x - p.x, q.y - p.y).norm();
        assert!(moved > 0.0 && moved <= 0.6, "{q:?}");
    }

    /// Variationen der zweiten Runde mit Zufall: Statt fester Werte gelten
    /// Grenzen, die aus den Formeln folgen.
    #[test]
    fn second_batch_random_ones_stay_in_shape() {
        let p = Point::new(0.3, 0.4);
        let mut rng = Rng::new(5);
        for _ in 0..1000 {
            let mut run = |kind: Variation, params: &[f64]| {
                with_params(kind, params).apply(p, &Affine::IDENTITY, &mut rng)
            };
            // pie: Punkt in der Einheitsscheibe
            assert!(run(Variation::Pie, &[6.0, 0.3, 0.5]).norm() <= 1.0);
            // flower und conic: auf der Geraden durch den Ursprung und p
            let q = run(Variation::Flower, &[5.0, 0.1]);
            assert!((q.x * p.y - q.y * p.x).abs() < 1e-12);
            let q = run(Variation::Conic, &[0.7, 0.1]);
            assert!((q.x * p.y - q.y * p.x).abs() < 1e-12);
            // parabola: x in [0, height·sin²r], y in [0, width·cos r]
            let q = run(Variation::Parabola, &[1.0, 1.0]);
            let r = p.norm();
            assert!((0.0..=r.sin().powi(2)).contains(&q.x) && (0.0..=r.cos()).contains(&q.y));
            // cpow mit power 3: einer der drei Zweige, alle gleich lang
            let q = run(Variation::Cpow, &[1.0, 0.0, 3.0]);
            assert!((q.norm() - r.powf(1.0 / 3.0)).abs() < 1e-9);
            // radial_blur mit Gewicht 1 und Winkel 0 (reiner Zoom): auf dem Strahl
            let q = run(Variation::RadialBlur, &[0.0]);
            assert!((q.x * p.y - q.y * p.x).abs() < 1e-12);
            // boarders: höchstens eine halbe Kachel plus ¼ vom Raster entfernt
            let q = run(Variation::Boarders, &[]);
            assert!(q.x.abs() <= 0.5 && q.y.abs() <= 0.5, "{q:?}");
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
        assert_eq!(v.params[..4], [6.0, 3.0, 1.0, 2.0]);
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
        // Eine Plugin-Variation aus Apophysis, die flam3 nicht kennt.
        assert_eq!(Variation::from_name("hypertile"), None);
        assert_eq!(
            Variation::from_name("gaussian_blur"),
            Some(Variation::GaussianBlur)
        );
    }
}
