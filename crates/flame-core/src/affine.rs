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
    fn scale_translate() {
        let m = Affine::scale_translate(0.5, 1.0, -1.0);
        assert_eq!(m.apply(Point::new(2.0, 4.0)), Point::new(2.0, 1.0));
    }
}
