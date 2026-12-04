//! Auflösungsunabhängiges Szenenmodell.
//!
//! Eine Szene beschreibt nur Mathematik und Kamera in Weltkoordinaten.
//! Bildgröße, dpi und Qualität gehören zum Render-Auftrag, nicht zur Szene,
//! damit Vorschau und A2-Druck denselben Ausschnitt zeigen.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{Affine, Point, WeightedVariation};

/// Aktuelle Version des JSON-Szenenformats.
pub const FORMAT_VERSION: u32 = 1;

/// Eine Transformation (in flam3 „xform“): Pre-Affine, gewichtete Summe
/// von Variationen, optionale Post-Affine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    /// Auswahlwahrscheinlichkeit im Chaos Game (relativ, muss > 0 sein).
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
    /// Wendet die Transformation auf einen Punkt an.
    pub fn apply(&self, p: Point) -> Point {
        let q = self.pre.apply(p);
        let sum = self
            .variations
            .iter()
            .fold(Point::ORIGIN, |acc, v| acc + v.kind.apply(q) * v.weight);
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
    /// Palette als lineare RGB-Werte in [0, 1]; mindestens ein Eintrag.
    pub palette: Vec<[f64; 3]>,
    #[serde(default)]
    pub tone_map: ToneMap,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SceneError {
    UnsupportedVersion(u32),
    NoTransforms,
    NonPositiveWeight { index: usize },
    XaosShape { expected: usize },
    EmptyPalette,
    InvalidCamera,
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion(v) => write!(
                f,
                "Szenenformat Version {v} wird nicht unterstützt (erwartet {FORMAT_VERSION})"
            ),
            Self::NoTransforms => write!(f, "Szene enthält keine Transformationen"),
            Self::NonPositiveWeight { index } => {
                write!(f, "Transformation {index} hat kein positives Gewicht")
            }
            Self::XaosShape { expected } => {
                write!(f, "Xaos-Matrix muss {expected}×{expected} groß sein")
            }
            Self::EmptyPalette => write!(f, "Palette ist leer"),
            Self::InvalidCamera => write!(f, "Kamerabreite muss positiv und endlich sein"),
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
        if let Some(index) = self.transforms.iter().position(|t| t.weight <= 0.0) {
            return Err(SceneError::NonPositiveWeight { index });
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
        Ok(())
    }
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
        let p = scene.transforms[1].apply(Point::new(1.0, 1.0));
        assert_eq!(p, Point::new(1.0, 0.5));
    }

    #[test]
    fn wrong_xaos_shape_is_rejected() {
        let mut scene = example();
        scene.xaos = Some(vec![vec![1.0; 3]; 2]);
        assert_eq!(scene.validate(), Err(SceneError::XaosShape { expected: 3 }));
    }
}
