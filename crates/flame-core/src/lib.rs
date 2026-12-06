//! Kern des Fraktal-Flame-Renderers.
//!
//! Enthält das auflösungsunabhängige Szenenmodell, die Variationen und
//! (ab Phase 0) den CPU-Referenz-Renderer. Alles hier ist bewusst frei von
//! GPU- und UI-Abhängigkeiten, damit es überall gebaut und getestet werden kann.

pub mod affine;
pub mod animation;
pub mod checkpoint;
pub mod compare;
pub mod density;
pub mod export;
pub mod filter;
pub mod genome;
pub mod icc;
pub mod import;
pub mod palette;
pub mod point;
pub mod progress;
pub mod render;
pub mod rng;
pub mod scene;
pub mod tonemap;
pub mod variation;
pub mod video;

pub use affine::Affine;
pub use point::Point;
pub use scene::{Scene, SceneError, Transform};
pub use variation::{Variation, WeightedVariation};
