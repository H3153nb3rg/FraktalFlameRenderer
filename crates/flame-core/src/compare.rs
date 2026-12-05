//! Bilder vergleichen, mit Toleranz für das Zufallsrauschen.
//!
//! Das Chaos Game ist zufällig und chaotisch: Schon winzige Rechenunterschiede
//! (anderer Prozessor, CPU gegen GPU, f64 gegen f32) führen zu anderen
//! Punktfolgen. Deshalb wird nicht Pixel für Pixel verglichen, sondern nach
//! einer Mittelung über Blöcke von [`BLOCK`] × [`BLOCK`] Pixeln.
//!
//! Benutzt von den Referenzbild-Tests in `flame-core` und vom Vergleich
//! GPU gegen CPU in `flame-gpu`.

use crate::render::RenderSettings;
use crate::tonemap::Image;

/// Kantenlänge der Blöcke für den Vergleich.
pub const BLOCK: usize = 4;
/// Erlaubte mittlere Abweichung (0..1) über alle Blöcke und Kanäle.
pub const MAX_MEAN_DIFF: f64 = 0.01;
/// Erlaubte Abweichung eines einzelnen Blocks.
pub const MAX_BLOCK_DIFF: f64 = 0.08;

/// Eine Szene der Referenzbild-Sammlung.
pub struct ReferenceCase {
    /// Name, zugleich Dateiname des Referenzbildes (`<name>.png`).
    pub name: &'static str,
    /// Szene, Pfad relativ zum Workspace.
    pub scene: &'static str,
}

/// Die Referenzbilder liegen in `crates/flame-core/tests/reference/`.
pub const REFERENCE_CASES: &[ReferenceCase] = &[
    // Nur linear, ohne Filterbesonderheiten: das einfachste IFS.
    ReferenceCase {
        name: "sierpinski",
        scene: "examples/sierpinski.json",
    },
    // Sechs Variationen, Dichteschätzung, Palette mit Verlauf.
    ReferenceCase {
        name: "spiral",
        scene: "examples/spiral.flame",
    },
    // Symmetrie, Final Transform, Post-Affine, Kameradrehung, Xaos, Opacity,
    // Vibrancy < 1.
    ReferenceCase {
        name: "symmetrie",
        scene: "crates/flame-core/tests/reference/symmetrie.flame",
    },
];

/// Einstellungen, mit denen die Referenzbilder gerendert werden.
pub fn reference_settings() -> RenderSettings {
    RenderSettings {
        width: 160,
        height: 120,
        oversample: 2,
        quality: 400.0,
        seed: 1,
        ..RenderSettings::default()
    }
}

/// Ergebnis eines Vergleichs: mittlere und größte Abweichung der Blöcke.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Comparison {
    pub mean: f64,
    pub max: f64,
}

impl Comparison {
    pub fn within_tolerance(&self) -> bool {
        self.mean <= MAX_MEAN_DIFF && self.max <= MAX_BLOCK_DIFF
    }
}

/// Vergleicht zwei gleich große Bilder blockweise.
pub fn compare(a: &Image, b: &Image) -> Comparison {
    assert_eq!((a.width, a.height), (b.width, b.height), "Bildgröße");
    let (ba, bb) = (block_means(a), block_means(b));
    let diffs: Vec<f64> = ba
        .iter()
        .zip(&bb)
        .flat_map(|(x, y)| (0..3).map(move |k| (x[k] - y[k]).abs()))
        .collect();
    Comparison {
        mean: diffs.iter().sum::<f64>() / diffs.len() as f64,
        max: diffs.iter().copied().fold(0.0, f64::max),
    }
}

/// Differenzbild, 8-fach verstärkt, damit kleine Abweichungen sichtbar werden.
pub fn difference(a: &Image, b: &Image) -> Image {
    Image {
        width: a.width,
        height: a.height,
        pixels: a
            .pixels
            .iter()
            .zip(&b.pixels)
            .map(|(p, q)| std::array::from_fn(|k| ((p[k] - q[k]).abs() * 8.0).min(1.0)))
            .collect(),
    }
}

/// Mittelwerte über BLOCK × BLOCK Pixel, je Kanal.
fn block_means(image: &Image) -> Vec<[f64; 3]> {
    let (w, h) = (image.width as usize, image.height as usize);
    let (bw, bh) = (w / BLOCK, h / BLOCK);
    let mut out = vec![[0.0; 3]; bw * bh];
    for y in 0..bh * BLOCK {
        for x in 0..bw * BLOCK {
            let p = image.pixels[y * w + x];
            let block = &mut out[(y / BLOCK) * bw + x / BLOCK];
            for k in 0..3 {
                block[k] += f64::from(p[k]) / (BLOCK * BLOCK) as f64;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(v: f32) -> Image {
        Image {
            width: 8,
            height: 8,
            pixels: vec![[v; 3]; 64],
        }
    }

    #[test]
    fn identical_images_have_no_difference() {
        let c = compare(&flat(0.3), &flat(0.3));
        assert_eq!(
            c,
            Comparison {
                mean: 0.0,
                max: 0.0
            }
        );
        assert!(c.within_tolerance());
    }

    #[test]
    fn noise_within_a_block_cancels_out() {
        // Schachbrett gegen glatte Fläche: gleiche Mittelwerte je 4×4-Block.
        let mut checker = flat(0.0);
        for (i, p) in checker.pixels.iter_mut().enumerate() {
            *p = [((i % 8 + i / 8) % 2) as f32; 3];
        }
        let c = compare(&checker, &flat(0.5));
        assert!(c.max < 1e-9, "{c:?}");
    }
}
