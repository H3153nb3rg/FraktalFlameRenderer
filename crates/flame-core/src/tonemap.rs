//! Tone Mapping: vom Histogramm (Trefferzahlen) zum fertigen Bild.
//!
//! Ein Histogramm hat oft Zellen mit einer Million Treffer neben Zellen mit
//! einem einzigen. Linear skaliert wäre fast alles schwarz. Deshalb wird
//! logarithmisch skaliert, danach Gamma angewendet. Die Formeln folgen flam3
//! (`rect.c`, `palettes.c`), umgerechnet auf Werte von 0 bis 1:
//!
//! 1. Pro Histogramm-Zelle mit `a` Treffern und Farbsumme `rgb`:
//!    `ls = k1 · ln(1 + a·k2) / a`, damit werden `rgb` und `a` multipliziert.
//!    `k2` normiert auf die Iterationen pro Fläche, `k1` ist die Helligkeit.
//!    Gleichzeitig verteilt die Dichteschätzung ([`crate::density`]) dünn
//!    besetzte Zellen auf ihre Nachbarn.
//! 2. Ein Gauß-Filter ([`SpatialFilter`]) fasst je `os × os` Zellen (plus
//!    etwas Rand) zu einem Ausgabepixel zusammen.
//! 3. Gamma: Die Dichte `a` wird zu `alpha = a^(1/gamma)`, unterhalb von
//!    `gamma_threshold` linear angenähert, damit dunkle Bereiche nicht rauschen.
//! 4. Vibrancy mischt zwei Arten, Gamma auf Farbe anzuwenden: gemeinsam über
//!    die Dichte (satte Farben) oder je Kanal (wie ein normales Gamma).
//! 5. Wo `alpha < 1` ist, scheint der Hintergrund durch.
//!
//! Nicht übernommen: flam3s „highlight power“ (Standard dort: aus), andere
//! Filterformen als Gauß und der Modus „early clip“.

use rayon::prelude::*;

use crate::Scene;
use crate::density::{self, LogScale};
use crate::filter::{DensityKernels, SpatialFilter};
use crate::progress::{Counter, Progress, Stage};
use crate::render::{Geometry, Histogram, RenderSettings};

/// Fertiges Bild mit linearen Werten von 0 bis 1, Zeile für Zeile.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 3]>,
}

/// Wendet Dichteschätzung, Filter und Tone Mapping der Szene auf ein
/// Histogramm an.
pub fn tone_map(hist: &Histogram, scene: &Scene, settings: &RenderSettings) -> Image {
    tone_map_with_progress(hist, scene, settings, &())
}

/// Wie [`tone_map`], meldet aber den Fortschritt: erst die Zeilen des
/// Histogramms (Dichteschätzung), dann die Zeilen des Bildes (Filter).
pub fn tone_map_with_progress(
    hist: &Histogram,
    scene: &Scene,
    settings: &RenderSettings,
    progress: &dyn Progress,
) -> Image {
    let geo = Geometry::new(scene, settings);
    assert_eq!((hist.width, hist.height), geo.histogram_size());
    let os = geo.oversample;
    let (width, height) = (geo.width, geo.height);
    let tm = &scene.tone_map;

    // Schritt 1: log-skalieren und Dichteschätzung.
    let scale = log_scale(scene, settings);
    let kernels = DensityKernels::new(&scene.filter, os);
    let counter = Counter::new(progress, Stage::ToneMapping, (hist.height + height) as u64);
    let accum = density::estimate(hist, kernels.as_ref(), os, scale, &counter);

    // Schritt 2: Rekonstruktionsfilter.
    let filter = SpatialFilter::new(scene.filter.spatial_radius, os);
    let offset = filter_offset(&geo, &filter);

    let g = 1.0 / tm.gamma;
    let mut pixels = vec![[0.0f32; 3]; width * height];

    // `par_chunks_mut` gibt jedem Thread eigene Bildzeilen zum Beschreiben.
    // So braucht es keine Sperren, weil sich die Bereiche nicht überlappen.
    pixels
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.iter_mut().enumerate() {
                let mut acc = [0.0f64; 4];
                for fy in 0..filter.size {
                    let start = (offset + y * os + fy) * accum.width + offset + x * os;
                    let cells = &accum.cells[start..start + filter.size];
                    let coefs = &filter.coefs[fy * filter.size..(fy + 1) * filter.size];
                    for (cell, &k) in cells.iter().zip(coefs) {
                        for c in 0..4 {
                            acc[c] += k * f64::from(cell[c]);
                        }
                    }
                }
                *pixel = finish_pixel(acc, g, tm.gamma_threshold, tm.vibrancy, tm.background);
            }
            counter.add(1);
        });

    Image {
        width: settings.width,
        height: settings.height,
        pixels,
    }
}

/// Konstanten der Log-Skalierung (Schritt 1) für Szene und Einstellungen.
pub fn log_scale(scene: &Scene, settings: &RenderSettings) -> LogScale {
    let os = f64::from(settings.oversample);
    // Fläche des Bildausschnitts in Welteinheiten² (ohne Rand).
    let area = scene.camera.width * scene.camera.width * f64::from(settings.height)
        / f64::from(settings.width);
    LogScale {
        k1: scene.tone_map.brightness * 268.0 / 256.0,
        k2: os * os / (area * settings.quality),
    }
}

/// Der Rekonstruktionsfilter für Pixel (x, y) beginnt bei Zelle
/// `(offset + x·os, offset + y·os)`, so liegt er mittig über dessen Zellen.
pub fn filter_offset(geo: &Geometry, filter: &SpatialFilter) -> usize {
    geo.gutter - (filter.size - geo.oversample) / 2
}

/// Schritte 3 bis 5 für einen Pixel. `acc` ist [R, G, B, Dichte].
fn finish_pixel(
    acc: [f64; 4],
    g: f64,
    threshold: f64,
    vibrancy: f64,
    background: [f64; 3],
) -> [f32; 3] {
    let density = acc[3];
    let (alpha, ls) = if density > 0.0 {
        let alpha = calc_alpha(density, g, threshold);
        (alpha.clamp(0.0, 1.0), vibrancy * alpha / density)
    } else {
        (0.0, 0.0)
    };

    // `std::array::from_fn` baut das Array [R, G, B] Kanal für Kanal.
    std::array::from_fn(|k| {
        let c = acc[k];
        let v = ls * c + (1.0 - vibrancy) * c.max(0.0).powf(g) + (1.0 - alpha) * background[k];
        v.clamp(0.0, 1.0) as f32
    })
}

/// Gamma auf die Dichte, mit linearem Übergang unterhalb von `linrange`
/// (flam3 `flam3_calc_alpha`). Ohne diesen Übergang würde `x^(1/4)` kleine,
/// verrauschte Werte stark aufhellen.
fn calc_alpha(density: f64, g: f64, linrange: f64) -> f64 {
    if density <= 0.0 {
        0.0
    } else if density < linrange {
        let frac = density / linrange;
        let linear = density * linrange.powf(g) / linrange;
        (1.0 - frac) * linear + frac * density.powf(g)
    } else {
        density.powf(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> Scene {
        serde_json::from_str(include_str!("../../../examples/sierpinski.json")).unwrap()
    }

    fn settings() -> RenderSettings {
        RenderSettings {
            width: 4,
            height: 2,
            oversample: 2,
            ..RenderSettings::default()
        }
    }

    #[test]
    fn empty_histogram_shows_background() {
        let mut scene = scene();
        scene.tone_map.background = [0.25, 0.5, 1.0];
        let s = settings();
        let (w, h) = Geometry::new(&scene, &s).histogram_size();
        let image = tone_map(&Histogram::new(w, h), &scene, &s);
        assert_eq!(image.pixels.len(), 8);
        assert!(image.pixels.iter().all(|p| *p == [0.25, 0.5, 1.0]));
    }

    #[test]
    fn more_hits_are_brighter_but_saturate() {
        // Ohne Filter, damit jeder Pixel nur seine eigenen Zellen sieht.
        let mut scene = scene();
        scene.filter.spatial_radius = 0.0;
        scene.filter.estimator_radius = 0.0;
        let s = settings();
        let geo = Geometry::new(&scene, &s);
        assert_eq!(geo.gutter, 0);
        let (w, h) = geo.histogram_size();
        let mut hist = Histogram::new(w, h);
        // Pixel (0,0): ein weißer Treffer, Pixel (1,0): zwei, Pixel (2,0):
        // sehr viele. Jeweils nur in der linken oberen Oversampling-Zelle.
        for (x, hits) in [(0usize, 1.0f32), (1, 2.0), (2, 1e9)] {
            hist.cells[x * 2] = [hits, hits, hits, hits];
        }
        let image = tone_map(&hist, &scene, &s);
        let v: Vec<f32> = image.pixels[..3].iter().map(|p| p[0]).collect();
        assert!(0.0 < v[0] && v[0] < v[1] && v[1] <= v[2], "{v:?}");
        assert_eq!(v[2], 1.0, "sehr viele Treffer sind voll gesättigt");
    }

    #[test]
    fn uniform_histogram_gives_uniform_image() {
        // Mit Standardfiltern: Dank Rand ist auch der Bildrand nicht dunkler.
        let scene = scene();
        let s = RenderSettings {
            width: 12,
            height: 8,
            ..settings()
        };
        let (w, h) = Geometry::new(&scene, &s).histogram_size();
        let mut hist = Histogram::new(w, h);
        hist.cells.fill([3.0, 3.0, 3.0, 3.0]);
        let image = tone_map(&hist, &scene, &s);
        let first = image.pixels[0][0];
        assert!(first > 0.0);
        for p in &image.pixels {
            assert!((p[0] - first).abs() < 1e-4, "{} vs {first}", p[0]);
        }
    }

    #[test]
    fn calc_alpha_is_continuous_at_threshold() {
        let g = 1.0 / 4.0;
        let below = calc_alpha(0.01 - 1e-9, g, 0.01);
        let above = calc_alpha(0.01, g, 0.01);
        assert!((below - above).abs() < 1e-6);
    }
}
