//! Auflösungsunabhängiges Szenenmodell.
//!
//! Eine Szene beschreibt nur Mathematik und Kamera in Weltkoordinaten.
//! Bildgröße, dpi und Qualität gehören zum Render-Auftrag, nicht zur Szene,
//! damit Vorschau und A2-Druck denselben Ausschnitt zeigen.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::rng::Rng;
use crate::{Affine, Point, Variation, WeightedVariation};

/// Aktuelle Version des JSON-Szenenformats.
pub const FORMAT_VERSION: u32 = 1;

/// Eine Transformation (in flam3 „xform“): Pre-Affine, gewichtete Summe
/// von Variationen, optionale Post-Affine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    /// Auswahlwahrscheinlichkeit im Chaos Game (relativ, ≥ 0; 0 heißt: wird
    /// nur über Xaos oder gar nicht gewählt, wie in flam3).
    pub weight: f64,
    /// Farbkoordinate in [0, 1] auf der Palette.
    pub color: f64,
    /// Wie stark die Farbe des Punkts zur `color` dieser Transformation wandert.
    pub color_speed: f64,
    /// Deckkraft beim Eintrag ins Histogramm, [0, 1].
    pub opacity: f64,
    #[serde(default)]
    pub pre: Affine,
    pub variations: Vec<WeightedVariation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post: Option<Affine>,
}

impl Transform {
    /// Wendet die Transformation auf einen Punkt an. `rng` brauchen nur
    /// Variationen mit Zufall (z. B. `julia`, `blur`).
    pub fn apply(&self, p: Point, rng: &mut Rng) -> Point {
        let mut q = self.pre.apply(p);
        // `pre_blur` ist keine gewöhnliche Variation: Wie in flam3 verwackelt
        // sie den Punkt, bevor die anderen Variationen ihn sehen.
        for v in &self.variations {
            if v.kind == Variation::PreBlur {
                q = q + v.pre_blur(rng);
            }
        }
        // Die Summe aller Variationen. `fold` geht die Liste durch und trägt
        // dabei einen Wert (hier die Summe) von Element zu Element weiter.
        let sum = self
            .variations
            .iter()
            .fold(Point::ORIGIN, |acc, v| acc + v.apply(q, &self.pre, rng));
        match &self.post {
            Some(post) => post.apply(sum),
            None => sum,
        }
    }
}

/// Kamera in Weltkoordinaten.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    /// Bildmitte in Weltkoordinaten.
    pub center: Point,
    /// Sichtbare Breite in Welteinheiten (unabhängig von der Pixelzahl).
    pub width: f64,
    /// Drehung in Grad.
    #[serde(default)]
    pub rotation: f64,
}

/// Tonemapping-Parameter; wirken nach dem Rendern auf das Histogramm.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ToneMap {
    pub brightness: f64,
    pub gamma: f64,
    pub gamma_threshold: f64,
    pub vibrancy: f64,
    #[serde(default)]
    pub background: [f64; 3],
}

impl Default for ToneMap {
    fn default() -> Self {
        Self {
            brightness: 4.0,
            gamma: 4.0,
            gamma_threshold: 0.01,
            vibrancy: 1.0,
            background: [0.0; 3],
        }
    }
}

/// Filter-Parameter: Dichteschätzung und Rekonstruktionsfilter.
/// Namen und Standardwerte wie in flam3.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Filter {
    /// Radius des Rekonstruktionsfilters in Ausgabepixeln (flam3: `filter`).
    /// Größer heißt weicher; 0 ergibt einen reinen Mittelwert.
    pub spatial_radius: f64,
    /// Größter Radius der Dichteschätzung in Ausgabepixeln, benutzt für
    /// Zellen mit nur einem Treffer. 0 schaltet die Dichteschätzung ab.
    pub estimator_radius: f64,
    /// Kleinster Radius, auf den dichte Bereiche schrumpfen.
    pub estimator_minimum: f64,
    /// Wie schnell der Radius mit der Dichte schrumpft:
    /// `radius = estimator_radius / treffer^curve`.
    pub estimator_curve: f64,
}

impl Default for Filter {
    fn default() -> Self {
        Self {
            spatial_radius: 0.5,
            estimator_radius: 9.0,
            estimator_minimum: 0.0,
            estimator_curve: 0.4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    pub format_version: u32,
    #[serde(default)]
    pub name: String,
    pub camera: Camera,
    pub transforms: Vec<Transform>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_transform: Option<Transform>,
    /// Xaos-Matrix: `xaos[i][j]` skaliert das Gewicht von Transformation j,
    /// wenn zuletzt Transformation i angewendet wurde. Fehlt sie, gilt 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xaos: Option<Vec<Vec<f64>>>,
    /// Symmetrie wie in flam3: 0 oder 1 = keine, n > 1 = n-fache Drehung,
    /// n < 0 = Spiegelung plus |n|-fache Drehung. Wird erst beim Rendern
    /// mit [`symmetry_transforms`] aufgefaltet, damit sie beim Speichern erhalten bleibt.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub symmetry: i32,
    /// Palette als lineare RGB-Werte in [0, 1]; mindestens ein Eintrag.
    pub palette: Vec<[f64; 3]>,
    #[serde(default)]
    pub tone_map: ToneMap,
    #[serde(default)]
    pub filter: Filter,
    /// Vorgesehene Bildgröße in Pixeln (Breite, Höhe). Bestimmt vor allem das
    /// Seitenverhältnis: Der Editor zeigt die Vorschau in diesem Format, die
    /// CLI nimmt es, wenn keine Höhe angegeben ist. Fehlt sie, ist das Bild
    /// quadratisch. Ein optionales Feld, alte Dateien bleiben gültig.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<[u32; 2]>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SceneError {
    UnsupportedVersion(u32),
    NoTransforms,
    InvalidWeight { index: usize },
    ZeroTotalWeight,
    XaosShape { expected: usize },
    EmptyPalette,
    InvalidCamera,
    InvalidFilter,
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion(v) => write!(
                f,
                "Szenenformat Version {v} wird nicht unterstützt (erwartet {FORMAT_VERSION})"
            ),
            Self::NoTransforms => write!(f, "Szene enthält keine Transformationen"),
            Self::InvalidWeight { index } => {
                write!(
                    f,
                    "Transformation {index} hat ein negatives oder ungültiges Gewicht"
                )
            }
            Self::ZeroTotalWeight => write!(f, "Alle Transformationen haben Gewicht 0"),
            Self::XaosShape { expected } => {
                write!(f, "Xaos-Matrix muss {expected}×{expected} groß sein")
            }
            Self::EmptyPalette => write!(f, "Palette ist leer"),
            Self::InvalidCamera => write!(f, "Kamerabreite muss positiv und endlich sein"),
            Self::InvalidFilter => write!(
                f,
                "Filter: Radien müssen ≥ 0 sein, Minimum ≤ Radius und Kurve > 0"
            ),
        }
    }
}

impl std::error::Error for SceneError {}

impl Scene {
    /// Prüft die Szene auf Fehler, die das Rendern unmöglich machen.
    pub fn validate(&self) -> Result<(), SceneError> {
        if self.format_version != FORMAT_VERSION {
            return Err(SceneError::UnsupportedVersion(self.format_version));
        }
        if self.transforms.is_empty() {
            return Err(SceneError::NoTransforms);
        }
        if let Some(index) = self
            .transforms
            .iter()
            .position(|t| !(t.weight.is_finite() && t.weight >= 0.0))
        {
            return Err(SceneError::InvalidWeight { index });
        }
        if self.transforms.iter().all(|t| t.weight == 0.0) {
            return Err(SceneError::ZeroTotalWeight);
        }
        if let Some(xaos) = &self.xaos {
            let n = self.transforms.len();
            if xaos.len() != n || xaos.iter().any(|row| row.len() != n) {
                return Err(SceneError::XaosShape { expected: n });
            }
        }
        if self.palette.is_empty() {
            return Err(SceneError::EmptyPalette);
        }
        if !(self.camera.width.is_finite() && self.camera.width > 0.0) {
            return Err(SceneError::InvalidCamera);
        }
        let fl = &self.filter;
        // `(0.0..=50.0).contains(&x)` liest sich wie „x liegt zwischen 0 und 50“
        // und ist für NaN automatisch falsch.
        let radius_ok = |r: f64| (0.0..=50.0).contains(&r);
        if !(radius_ok(fl.spatial_radius)
            && radius_ok(fl.estimator_radius)
            && radius_ok(fl.estimator_minimum)
            && fl.estimator_minimum <= fl.estimator_radius
            && fl.estimator_curve > 0.0
            && fl.estimator_curve.is_finite())
        {
            return Err(SceneError::InvalidFilter);
        }
        Ok(())
    }
}

fn is_zero(v: &i32) -> bool {
    *v == 0
}

/// Erzeugt die zusätzlichen Transformationen einer Symmetrie, so wie flam3
/// sie in `flam3_add_symmetry` (flam3.c) anhängt: lineare Abbildungen mit
/// Gewicht 1, Farbgeschwindigkeit 0 und voller Deckkraft.
///
/// Diese Transformationen haben keine eigene Xaos-Zeile; beim Rendern gilt
/// für sie und zu ihnen der Xaos-Faktor 1.
pub fn symmetry_transforms(symmetry: i32) -> Vec<Transform> {
    let symmetric = |pre: Affine, color: f64| Transform {
        weight: 1.0,
        color,
        color_speed: 0.0,
        opacity: 1.0,
        pre,
        variations: vec![WeightedVariation::new(crate::Variation::Linear, 1.0)],
        post: None,
    };

    if symmetry == 0 || symmetry == 1 {
        return Vec::new();
    }
    let mut out = Vec::new();
    if symmetry < 0 {
        // Spiegelung an der y-Achse: x' = -x
        let mirror = Affine {
            a: -1.0,
            ..Affine::IDENTITY
        };
        out.push(symmetric(mirror, 1.0));
    }
    let order = symmetry.unsigned_abs();
    let step = 2.0 * std::f64::consts::PI / f64::from(order);
    for k in 1..order {
        let color = if order < 3 {
            0.0
        } else {
            (f64::from(k) - 1.0) / (f64::from(order) - 2.0)
        };
        out.push(symmetric(Affine::rotation(step * f64::from(k)), color));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIERPINSKI: &str = include_str!("../../../examples/sierpinski.json");

    fn example() -> Scene {
        serde_json::from_str(SIERPINSKI).expect("Beispielszene muss gültig sein")
    }

    #[test]
    fn example_scene_is_valid() {
        let scene = example();
        assert_eq!(scene.transforms.len(), 3);
        scene.validate().unwrap();
    }

    #[test]
    fn json_round_trip() {
        let scene = example();
        let json = serde_json::to_string_pretty(&scene).unwrap();
        let back: Scene = serde_json::from_str(&json).unwrap();
        assert_eq!(scene, back);
    }

    #[test]
    fn transform_halves_towards_corner() {
        let scene = example();
        let p = scene.transforms[1].apply(Point::new(1.0, 1.0), &mut Rng::new(1));
        assert_eq!(p, Point::new(1.0, 0.5));
    }

    #[test]
    fn zero_weight_is_allowed_but_not_all() {
        let mut scene = example();
        scene.transforms[0].weight = 0.0;
        scene.validate().unwrap();
        for t in &mut scene.transforms {
            t.weight = 0.0;
        }
        assert_eq!(scene.validate(), Err(SceneError::ZeroTotalWeight));
    }

    #[test]
    fn symmetry_counts_match_flam3() {
        assert!(symmetry_transforms(0).is_empty());
        assert!(symmetry_transforms(1).is_empty());
        assert_eq!(symmetry_transforms(4).len(), 3);
        // Spiegelung plus 2 Drehungen
        assert_eq!(symmetry_transforms(-3).len(), 3);
    }

    #[test]
    fn symmetry_rotates_counter_clockwise() {
        let quarter = &symmetry_transforms(4)[0];
        let q = quarter.apply(Point::new(1.0, 0.0), &mut Rng::new(1));
        assert!(q.x.abs() < 1e-12 && (q.y - 1.0).abs() < 1e-12);
        assert_eq!(quarter.opacity, 1.0);
    }

    #[test]
    fn wrong_xaos_shape_is_rejected() {
        let mut scene = example();
        scene.xaos = Some(vec![vec![1.0; 3]; 2]);
        assert_eq!(scene.validate(), Err(SceneError::XaosShape { expected: 3 }));
    }
}
