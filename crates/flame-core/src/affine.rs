use serde::{Deserialize, Serialize};

use crate::Point;

/// Affine Abbildung der Ebene:
///
/// ```text
/// x' = a·x + b·y + c
/// y' = d·x + e·y + f
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Affine {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Affine {
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 1.0,
        f: 0.0,
    };

    /// Gleichmäßige Skalierung um den Ursprung, danach Verschiebung.
    pub const fn scale_translate(s: f64, tx: f64, ty: f64) -> Self {
        Self {
            a: s,
            b: 0.0,
            c: tx,
            d: 0.0,
            e: s,
            f: ty,
        }
    }

    /// Übernimmt die sechs Werte eines flam3-Attributs `coefs` oder `post`.
    ///
    /// flam3 speichert `coefs="a b c d e f"` spaltenweise und rechnet
    /// `x' = a·x + c·y + e`, `y' = b·x + d·y + f`
    /// (flam3 `parser.c`, `parse_xform_xml`, und `variations.c`, `apply_xform`).
    /// Die Werte b und c landen deshalb über Kreuz in unserer Darstellung.
    pub const fn from_flam3(coefs: [f64; 6]) -> Self {
        let [a, b, c, d, e, f] = coefs;
        Self {
            a,
            b: c,
            c: e,
            d: b,
            e: d,
            f,
        }
    }

    /// Drehung um den Ursprung, Winkel im Bogenmaß gegen den Uhrzeigersinn.
    pub fn rotation(angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        Self {
            a: c,
            b: -s,
            c: 0.0,
            d: s,
            e: c,
            f: 0.0,
        }
    }

    pub fn apply(&self, p: Point) -> Point {
        Point::new(
            self.a * p.x + self.b * p.y + self.c,
            self.d * p.x + self.e * p.y + self.f,
        )
    }
}

impl Default for Affine {
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_keeps_point() {
        let p = Point::new(0.3, -1.7);
        assert_eq!(Affine::IDENTITY.apply(p), p);
    }

    #[test]
    fn flam3_coefs_are_column_major() {
        // coefs="a b c d e f" = "1 2 3 4 5 6": x' = 1x + 3y + 5, y' = 2x + 4y + 6
        let m = Affine::from_flam3([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(m.apply(Point::new(1.0, 0.0)), Point::new(6.0, 8.0));
        assert_eq!(m.apply(Point::new(0.0, 1.0)), Point::new(8.0, 10.0));
    }

    #[test]
    fn rotation_quarter_turn() {
        let q = Affine::rotation(std::f64::consts::FRAC_PI_2).apply(Point::new(1.0, 0.0));
        assert!(q.x.abs() < 1e-12 && (q.y - 1.0).abs() < 1e-12);
    }

    #[test]
    fn scale_translate() {
        let m = Affine::scale_translate(0.5, 1.0, -1.0);
        assert_eq!(m.apply(Point::new(2.0, 4.0)), Point::new(2.0, 1.0));
    }
}
