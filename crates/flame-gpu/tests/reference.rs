//! Die GPU muss dieselben Bilder liefern wie der CPU-Renderer: Sie rendert
//! die Referenzszenen und wird mit denselben Referenzbildern und Toleranzen
//! verglichen wie die CPU (siehe `flame_core::compare`).
//!
//! Ohne Grafikkarte (z. B. auf CI-Rechnern) wird der Test übersprungen. Unter
//! Linux genügt der Software-Treiber lavapipe (`mesa-vulkan-drivers`).

use std::path::{Path, PathBuf};

use flame_core::Scene;
use flame_core::compare::{REFERENCE_CASES, compare, difference, reference_settings};
use flame_core::export::{read_png16, write_png16};
use flame_core::import::flam3::parse_flam3;
use flame_core::tonemap::tone_map;
use flame_gpu::GpuRenderer;

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load_scene(path: &Path) -> Scene {
    let text = std::fs::read_to_string(path).unwrap();
    if path.extension().is_some_and(|e| e == "json") {
        serde_json::from_str(&text).unwrap()
    } else {
        parse_flam3(&text).unwrap().remove(0).scene
    }
}

#[test]
fn gpu_matches_cpu_references() {
    let gpu = match GpuRenderer::new() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("Übersprungen: {e}");
            return;
        }
    };
    println!("GPU: {}", gpu.adapter_name);

    let settings = reference_settings();
    let out_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("gpu-reference");
    let mut failures = Vec::new();

    for case in REFERENCE_CASES {
        let scene = load_scene(&workspace().join(case.scene));
        let out = gpu.render(&scene, &settings).unwrap();
        let image = tone_map(&out.histogram, &scene, &settings);

        let reference = workspace()
            .join("crates/flame-core/tests/reference")
            .join(format!("{}.png", case.name));
        let expected = read_png16(&reference).unwrap();
        let c = compare(&image, &expected);
        println!(
            "{}: mittlere Abweichung {:.5}, größte {:.4}",
            case.name, c.mean, c.max
        );
        if !c.within_tolerance() {
            std::fs::create_dir_all(&out_dir).unwrap();
            for (suffix, img) in [("", &image), ("-diff", &difference(&image, &expected))] {
                let path = out_dir.join(format!("{}{suffix}.png", case.name));
                let file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
                write_png16(img, file, None).unwrap();
            }
            failures.push(format!("{}: {c:?}", case.name));
        }
    }
    assert!(
        failures.is_empty(),
        "GPU weicht von den Referenzbildern ab (Bilder in {}):\n{}",
        out_dir.display(),
        failures.join("\n")
    );
}

/// Liegt das ganze Fraktal im Bild, muss jede Iteration genau einen Treffer
/// ergeben. Das fängt Fehler, bei denen ein Teil der GPU-Threads nichts tut,
/// etwa weil ein Struct in WGSL anders groß ist als in Rust.
#[test]
fn every_iteration_lands_in_the_histogram() {
    let Ok(gpu) = GpuRenderer::new() else {
        eprintln!("Übersprungen: keine Grafikkarte");
        return;
    };
    let scene = load_scene(&workspace().join("examples/sierpinski.json"));
    // Krumme Zahlen, damit auch die letzte, unvollständige Runde zählt;
    // 23 Mio. Iterationen sind drei Runden mit `flush` dazwischen.
    let settings = flame_core::render::RenderSettings {
        width: 101,
        height: 77,
        oversample: 1,
        quality: 3000.0,
        ..reference_settings()
    };
    let out = gpu.render(&scene, &settings).unwrap();
    let hits: f64 = out.histogram.cells.iter().map(|c| f64::from(c[3])).sum();
    assert_eq!(out.iterations, settings.total_iterations());
    assert_eq!(hits as u64, out.iterations);
}

/// Aufgeteilt in Bänder muss exakt dasselbe Histogramm herauskommen: Die
/// Zufallszahlen hängen nur von Seed und Thread ab, und Ganzzahl-Atomics
/// ergeben unabhängig von der Reihenfolge dieselbe Summe.
#[test]
fn bands_give_the_same_histogram() {
    let Ok(mut gpu) = GpuRenderer::new() else {
        eprintln!("Übersprungen: keine Grafikkarte");
        return;
    };
    let scene = load_scene(&workspace().join("examples/spiral.flame"));
    let settings = reference_settings();
    let whole = gpu.render(&scene, &settings).unwrap();

    // Bänder so klein machen, dass genau drei nötig sind.
    let (w, h) = whole.geometry.histogram_size();
    let band_bytes = (h.div_ceil(3) * w * 16) as u64;
    gpu.set_max_band_bytes(band_bytes);
    assert_eq!(
        flame_gpu::bands::Bands::plan(w, h, band_bytes)
            .unwrap()
            .count,
        3
    );
    let split = gpu.render(&scene, &settings).unwrap();

    assert!(
        whole.histogram == split.histogram,
        "Bänder verändern das Bild"
    );
}
