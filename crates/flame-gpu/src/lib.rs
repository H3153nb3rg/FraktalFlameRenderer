//! GPU-Backend des Fraktal-Flame-Renderers.
//!
//! Wird in Phase 1 und 2 gefüllt: wgpu-Compute-Shader in WGSL, die pro Szene
//! aus den benutzten Variationen erzeugt werden, ein u32-Festkomma-Histogramm
//! auf der GPU mit regelmäßigem Übertrag in ein float-Histogramm im RAM sowie
//! Dichteschätzung und Tonemapping als Compute-Pässe.
//!
//! Bis dahin ist diese Crate absichtlich leer, damit der Workspace ohne
//! GPU-Abhängigkeiten baut.
