//! Geschmack: welche Variationen und Werte das Genom bevorzugt.
//!
//! Rein gleichverteilter Zufall ergibt oft Nebel oder Striche. Erfahrene
//! Programme wie Apophysis und Fractorium würfeln deshalb nicht blind,
//! sondern innerhalb von Bereichen, die erfahrungsgemäß Bilder mit Form
//! ergeben. Hier stehen diese Erfahrungswerte an einer Stelle:
//!
//! - [`variation_weight`]: wie oft eine Variation gewählt wird. Rauschende
//!   Variationen wie `blur` oder `noise` sind selten, formgebende wie
//!   `julian` oder `spherical` häufig.
//! - [`ranges`]: in welchem Bereich ihre Parameter gewürfelt werden.
//! - [`random_affine`]: Affinen meist als Drehung plus Verkleinerung, das
//!   ergibt eher einen Attraktor als ganz freie Zahlen.
//!
//! Die Zahlen sind Geschmackssache und dürfen gern angepasst werden.

use std::f64::consts::PI;

use super::learn::Bias;
use crate::rng::Rng;
use crate::variation::MAX_PARAMS;
use crate::{Affine, Variation, WeightedVariation};

/// Wie oft eine Variation gewählt wird, relativ zu den anderen.
///
/// Absichtlich ein `match` ohne `_`-Zweig: Kommt eine neue Variation dazu,
/// meldet der Compiler hier einen Fehler, bis jemand ihr ein Gewicht gibt.
pub fn variation_weight(v: Variation) -> f64 {
    use Variation as V;
    match v {
        // Formgebend, ergeben meist schöne Bilder.
        V::Spherical
        | V::Swirl
        | V::Julia
        | V::Julian
        | V::Juliascope
        | V::Spiral
        | V::Polar
        | V::Sinusoidal
        | V::Horseshoe
        | V::Curl
        | V::Ngon
        | V::Pdj
        | V::Bubble
        | V::Eyefish
        | V::Disc
        | V::Heart
        | V::Handkerchief => 3.0,
        // Gerade Linien, gut als Mischpartner.
        V::Linear => 2.0,
        // Brauchbar, aber eigenwilliger.
        V::Ex
        | V::Fisheye
        | V::Hyperbolic
        | V::Diamond
        | V::Power
        | V::Cosine
        | V::Exponential
        | V::Waves
        | V::Popcorn
        | V::Rings
        | V::Rings2
        | V::Fan
        | V::Fan2
        | V::Perspective
        | V::Cylinder
        | V::Bent
        | V::Blob
        | V::Rectangles
        | V::Tangent
        | V::Cross
        | V::Disc2
        | V::SuperShape
        | V::Bent2
        | V::Bipolar
        | V::Boarders
        | V::Butterfly
        | V::Cell
        | V::Cpow
        | V::Curve
        | V::Edisc
        | V::Elliptic
        | V::Escher
        | V::Foci
        | V::Lazysusan
        | V::Waves2
        | V::Modulus
        | V::Oscilloscope
        | V::Polar2
        | V::Popcorn2
        | V::Separation
        | V::Split
        | V::Splits
        | V::Stripes
        | V::Wedge
        | V::WedgeJulia
        | V::WedgeSph
        | V::Whorl
        | V::Exp
        | V::Log
        | V::Sin
        | V::Cos
        | V::Tan
        | V::Sinh
        | V::Cosh
        | V::Tanh
        | V::Auger
        | V::Flux
        | V::Mobius => 1.5,
        // Zufall oder harte Striche: ergeben meist Nebel. Selten, aber nicht
        // nie, als Würze.
        V::Noise
        | V::Blur
        | V::GaussianBlur
        | V::Square
        | V::Arch
        | V::Rays
        | V::Blade
        | V::Twintrian
        | V::Secant2
        | V::RadialBlur
        | V::Pie
        | V::Flower
        | V::Conic
        | V::Parabola
        | V::Loonie
        | V::Scry
        // Die Kehrwerte unter den komplexen Funktionen werfen Punkte nahe
        // ihrer Pole weit hinaus.
        | V::Sec
        | V::Csc
        | V::Cot
        | V::Sech
        | V::Csch
        | V::Coth => 0.3,
        // Verwackelt nur den Eingang und trägt selbst nichts bei: allein in
        // einer Transformation fiele alles auf den Ursprung. Nur von Hand.
        V::PreBlur => 0.0,
    }
}

/// Bereich, in dem ein Parameter gewürfelt wird.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Range {
    pub lo: f64,
    pub hi: f64,
    /// Nur ganze Zahlen (z. B. Anzahl Ecken bei `ngon`).
    pub whole: bool,
}

/// Bereiche für die Parameter einer Variation, in derselben Reihenfolge wie
/// [`Variation::params`]. Grob nach Apophysis und Fractorium.
pub fn ranges(v: Variation) -> &'static [Range] {
    const fn r(lo: f64, hi: f64) -> Range {
        Range {
            lo,
            hi,
            whole: false,
        }
    }
    const fn whole(lo: f64, hi: f64) -> Range {
        Range {
            lo,
            hi,
            whole: true,
        }
    }
    // `const { … }` wie in `Variation::params`: Die Tabellen entstehen beim
    // Kompilieren und dürfen deshalb als `&'static` zurückgegeben werden.
    match v {
        Variation::Blob => const { &[r(0.2, 0.7), r(0.8, 1.5), whole(2.0, 8.0)] },
        Variation::Pdj => const { &[r(-3.0, 3.0), r(-3.0, 3.0), r(-3.0, 3.0), r(-3.0, 3.0)] },
        Variation::Fan2 => const { &[r(-1.0, 1.0), r(-1.0, 1.0)] },
        Variation::Rings2 => const { &[r(0.1, 1.0)] },
        Variation::Perspective => const { &[r(0.0, 1.0), r(1.0, 3.0)] },
        // Potenz -6 bis 7 (0 wird zu 1), Abstand um ±1.
        Variation::Julian | Variation::Juliascope => const { &[whole(-6.0, 7.0), r(-1.5, 1.5)] },
        Variation::Ngon => const { &[whole(3.0, 9.0), r(1.0, 4.0), r(0.0, 1.5), r(0.0, 1.5)] },
        Variation::Curl => const { &[r(-1.0, 1.0), r(-0.5, 0.5)] },
        Variation::Rectangles => const { &[r(0.1, 1.0), r(0.1, 1.0)] },
        Variation::RadialBlur => const { &[r(-1.0, 1.0)] },
        Variation::Pie => const { &[whole(3.0, 12.0), r(0.0, 2.0 * PI), r(0.2, 0.9)] },
        Variation::Disc2 => const { &[r(-2.0, 2.0), r(-3.0, 3.0)] },
        Variation::SuperShape => {
            const {
                &[
                    r(0.0, 0.3),
                    whole(2.0, 10.0),
                    r(0.5, 5.0),
                    r(0.5, 5.0),
                    r(0.5, 5.0),
                    r(0.0, 0.3),
                ]
            }
        }
        Variation::Flower => const { &[whole(2.0, 12.0), r(0.0, 0.5)] },
        Variation::Conic => const { &[r(0.2, 1.0), r(0.0, 0.5)] },
        Variation::Parabola => const { &[r(0.5, 1.5), r(0.5, 1.5)] },
        Variation::Bent2 => const { &[r(-2.0, 2.0), r(-2.0, 2.0)] },
        Variation::Bipolar => const { &[r(-1.0, 1.0)] },
        Variation::Cell => const { &[r(0.2, 2.0)] },
        Variation::Cpow => const { &[r(0.5, 2.0), r(-1.0, 1.0), whole(1.0, 6.0)] },
        Variation::Curve => const { &[r(-1.0, 1.0), r(-1.0, 1.0), r(0.5, 2.0), r(0.5, 2.0)] },
        Variation::Escher => const { &[r(-PI, PI)] },
        Variation::Lazysusan => {
            const {
                &[
                    r(-PI, PI),
                    r(-1.0, 1.0),
                    r(-1.0, 1.0),
                    r(-0.5, 0.5),
                    r(-0.5, 0.5),
                ]
            }
        }
        Variation::Waves2 => const { &[r(1.0, 6.0), r(0.1, 0.5), r(1.0, 6.0), r(0.1, 0.5)] },
        // Die dritte Runde, grob nach flam3 `flam3_random`.
        Variation::Modulus => const { &[r(0.5, 2.0), r(0.5, 2.0)] },
        Variation::Oscilloscope => const { &[r(0.0, 2.0), r(-PI, PI), r(1.0, 3.0), r(0.0, 1.0)] },
        Variation::Popcorn2 => const { &[r(0.0, 0.2), r(0.0, 0.2), r(0.0, 5.0)] },
        Variation::Separation => const { &[r(0.0, 2.0), r(-1.0, 1.0), r(0.0, 2.0), r(-1.0, 1.0)] },
        Variation::Split | Variation::Splits => const { &[r(-1.0, 1.0), r(-1.0, 1.0)] },
        Variation::Stripes => const { &[r(0.0, 1.0), r(0.0, 5.0)] },
        Variation::Wedge | Variation::WedgeSph => {
            const { &[r(0.0, PI), r(-0.5, 0.5), whole(1.0, 5.0), r(0.0, 1.0)] }
        }
        Variation::WedgeJulia => {
            const { &[r(0.0, PI), whole(1.0, 3.0), whole(2.0, 6.0), r(0.5, 1.5)] }
        }
        Variation::Whorl => const { &[r(0.0, 1.0), r(0.0, 1.0)] },
        Variation::Auger => const { &[whole(1.0, 5.0), r(0.5, 1.0), r(0.0, 1.0), r(0.0, 1.0)] },
        Variation::Flux => const { &[r(0.5, 1.0)] },
        Variation::Mobius => {
            const {
                &[
                    r(-1.0, 1.0),
                    r(-1.0, 1.0),
                    r(-1.0, 1.0),
                    r(-1.0, 1.0),
                    r(-1.0, 1.0),
                    r(-1.0, 1.0),
                    r(-1.0, 1.0),
                    r(-1.0, 1.0),
                ]
            }
        }
        _ => &[],
    }
}

/// Eine Variation nach [`variation_weight`], aber nicht `exclude`. Der
/// [`Bias`] verschiebt die Gewichte nach dem, was bisher gefiel
/// (siehe [`super::learn`]); [`Bias::NEUTRAL`] lässt sie, wie sie sind.
pub fn pick_variation(rng: &mut Rng, exclude: Option<Variation>, bias: &Bias) -> Variation {
    let weight = |v: Variation| {
        if Some(v) == exclude {
            0.0
        } else {
            variation_weight(v) * bias.factor(v)
        }
    };
    let total: f64 = Variation::ALL.into_iter().map(weight).sum();
    // Wie beim Auswählen der Transformationen im Chaos Game: eine Zahl in
    // [0, Summe) ziehen und schauen, in welchen Abschnitt sie fällt.
    let mut r = rng.next_f64() * total;
    for v in Variation::ALL {
        r -= weight(v);
        if r < 0.0 {
            return v;
        }
    }
    // Nur bei Rundungsfehlern ganz am Ende.
    Variation::Linear
}

/// Eine Variation mit gewürfelten Parametern.
pub fn random_variation(
    rng: &mut Rng,
    weight: f64,
    exclude: Option<Variation>,
    bias: &Bias,
) -> WeightedVariation {
    let kind = pick_variation(rng, exclude, bias);
    let mut v = WeightedVariation::new(kind, weight);
    v.params = random_params(kind, rng);
    v
}

/// Parameter einer Variation, gleichverteilt in ihren [`ranges`].
pub fn random_params(kind: Variation, rng: &mut Rng) -> [f64; MAX_PARAMS] {
    let mut params = WeightedVariation::new(kind, 1.0).params;
    for (value, range) in params.iter_mut().zip(ranges(kind)) {
        *value = round_if_whole(range.lo + (range.hi - range.lo) * rng.next_f64(), range);
    }
    params
}

/// Verschiebt jeden Parameter um bis zu 15 % seines Bereichs, damit das Bild
/// verwandt bleibt. `false`, wenn die Variation keine Parameter hat.
pub fn nudge_params(v: &mut WeightedVariation, rng: &mut Rng) -> bool {
    let ranges = ranges(v.kind);
    for (value, range) in v.params.iter_mut().zip(ranges) {
        let step = 0.15 * (range.hi - range.lo) * rng.next_signed();
        let moved = (*value + step).clamp(range.lo, range.hi);
        let moved = round_if_whole(moved, range);
        // Ganze Zahlen sollen sich auch wirklich ändern können.
        *value = if range.whole && moved == *value {
            (moved + if step < 0.0 { -1.0 } else { 1.0 }).clamp(range.lo, range.hi)
        } else {
            moved
        };
    }
    !ranges.is_empty()
}

fn round_if_whole(value: f64, range: &Range) -> f64 {
    if range.whole { value.round() } else { value }
}

/// Eine zufällige affine Abbildung.
///
/// Meist (70 %) als Drehung, Streckung und leichte Scherung mit Faktoren
/// unter 1: Solche Abbildungen ziehen die Punkte zusammen, und das Chaos
/// Game findet einen Attraktor mit Form. Der Rest ganz frei mit Werten in
/// [-1, 1], damit auch Überraschendes vorkommt.
pub fn random_affine(rng: &mut Rng) -> Affine {
    if rng.next_f64() < 0.3 {
        return Affine {
            a: rng.next_signed(),
            b: rng.next_signed(),
            c: rng.next_signed(),
            d: rng.next_signed(),
            e: rng.next_signed(),
            f: rng.next_signed(),
        };
    }
    let (sin, cos) = (2.0 * PI * rng.next_f64()).sin_cos();
    let sx = 0.3 + 0.6 * rng.next_f64();
    // Gelegentlich gespiegelt.
    let flip = if rng.next_f64() < 0.25 { -1.0 } else { 1.0 };
    let sy = flip * sx * (0.6 + 0.8 * rng.next_f64());
    let shear = 0.3 * rng.next_signed();
    // Drehung · [[sx, shear], [0, sy]] ausmultipliziert.
    Affine {
        a: cos * sx,
        b: cos * shear - sin * sy,
        c: rng.next_signed(),
        d: sin * sx,
        e: sin * shear + cos * sy,
        f: rng.next_signed(),
    }
}

/// Variationen, die als Final Transform das ganze Bild schön umformen.
pub const FINAL_SHAPES: [Variation; 9] = [
    Variation::Julian,
    Variation::Juliascope,
    Variation::Spherical,
    Variation::Swirl,
    Variation::Polar,
    Variation::Disc,
    Variation::Bubble,
    Variation::Ngon,
    Variation::Curl,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_fit_the_params() {
        for v in Variation::ALL {
            assert_eq!(ranges(v).len(), v.params().len(), "{}", v.name());
            for r in ranges(v) {
                assert!(r.lo < r.hi, "{}", v.name());
            }
        }
    }

    #[test]
    fn random_params_stay_in_range() {
        let mut rng = Rng::new(1);
        for v in Variation::ALL {
            for _ in 0..100 {
                let p = random_params(v, &mut rng);
                for (value, r) in p.iter().zip(ranges(v)) {
                    assert!((r.lo..=r.hi).contains(value), "{} {value}", v.name());
                    assert!(!r.whole || value.fract() == 0.0, "{} {value}", v.name());
                }
            }
        }
    }

    #[test]
    fn nudge_changes_but_stays_in_range() {
        let mut rng = Rng::new(2);
        let mut v = WeightedVariation::new(Variation::Ngon, 1.0);
        v.params = random_params(Variation::Ngon, &mut rng);
        for _ in 0..100 {
            let before = v.params;
            assert!(nudge_params(&mut v, &mut rng));
            assert_ne!(v.params, before);
            for (value, r) in v.params.iter().zip(ranges(Variation::Ngon)) {
                assert!((r.lo..=r.hi).contains(value), "{value}");
            }
        }
        let mut plain = WeightedVariation::new(Variation::Swirl, 1.0);
        assert!(!nudge_params(&mut plain, &mut rng));
    }

    #[test]
    fn favourites_come_up_more_often_than_noise() {
        let mut rng = Rng::new(3);
        let mut julian = 0;
        let mut blur = 0;
        for _ in 0..20_000 {
            match pick_variation(&mut rng, None, &Bias::NEUTRAL) {
                Variation::Julian => julian += 1,
                Variation::Blur => blur += 1,
                _ => {}
            }
        }
        // Gewichte 3 und 0,3: etwa zehnmal so oft.
        assert!(julian > 5 * blur, "julian {julian}, blur {blur}");
        assert!(blur > 0, "selten, aber nicht nie");
    }

    #[test]
    fn exclude_is_never_picked() {
        let mut rng = Rng::new(4);
        for _ in 0..2000 {
            assert_ne!(
                pick_variation(&mut rng, Some(Variation::Linear), &Bias::NEUTRAL),
                Variation::Linear
            );
        }
    }

    #[test]
    fn most_affines_shrink() {
        // Die Determinante misst, wie stark eine Abbildung Flächen ändert.
        let mut rng = Rng::new(5);
        let shrinking = (0..1000)
            .map(|_| random_affine(&mut rng))
            .filter(|m| (m.a * m.e - m.b * m.d).abs() < 1.0)
            .count();
        assert!(shrinking > 800, "{shrinking}");
    }
}
