//! Die GPU muss dieselben Bilder liefern wie der CPU-Renderer: Sie rendert
//! die Referenzszenen komplett (Chaos Game, Dichteschätzung, Tone Mapping)
//! und wird mit denselben Referenzbildern und Toleranzen verglichen wie die
//! CPU (siehe `flame_core::compare`).
//!
//! Ohne Grafikkarte (z. B. auf CI-Rechnern) wird der Test übersprungen. Unter
//! Linux genügt der Software-Treiber lavapipe (`mesa-vulkan-drivers`).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use flame_core::Scene;
use flame_core::compare::{REFERENCE_CASES, compare, difference, reference_settings};
use flame_core::export::{read_png16, write_png16};
use flame_core::import::flam3::parse_flam3;
use flame_core::tonemap::{Image, tone_map};
use flame_gpu::GpuRenderer;

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Nur ein Test zur Zeit darf die GPU benutzen.
///
/// `cargo test` startet die Tests eines Programms parallel in mehreren
/// Threads, und jeder Test baut sich sein eigenes wgpu-Gerät. Der
/// Software-Treiber lavapipe auf CI stürzt dabei gelegentlich mit SIGSEGV
/// ab, wenn mehrere Geräte gleichzeitig entstehen und arbeiten. Eine echte
/// Grafikkarte hat damit kein Problem, aber die Tests werden so einfach
/// nacheinander ausgeführt.
///
/// Das Ergebnis ist ein „Guard“: Solange die Variable lebt, ist das Schloss
/// zu; am Ende des Tests gibt Rust es automatisch wieder frei. Ist ein
/// anderer Test mit gehaltenem Schloss gescheitert, gilt der Mutex als
/// „vergiftet“; `into_inner` nimmt ihn trotzdem, damit nicht alle folgenden
/// Tests mitscheitern.
fn exclusive_gpu() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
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
    let _gpu_lock = exclusive_gpu();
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
        let image = gpu.render_image(&scene, &settings, &()).unwrap().image;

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
                write_png16(img, file, None, None).unwrap();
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
    let _gpu_lock = exclusive_gpu();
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
    let _gpu_lock = exclusive_gpu();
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

/// Größte Abweichung zweier Bilder in einem Kanal, und die mittlere.
fn pixel_difference(a: &Image, b: &Image) -> (f32, f32) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let diffs: Vec<f32> = a
        .pixels
        .iter()
        .zip(&b.pixels)
        .flat_map(|(p, q)| (0..3).map(move |k| (p[k] - q[k]).abs()))
        .collect();
    let max = diffs.iter().copied().fold(0.0, f32::max);
    (max, diffs.iter().sum::<f32>() / diffs.len() as f32)
}

/// Dichteschätzung und Tone Mapping für sich: Aus demselben Histogramm
/// müssen CPU (f64) und GPU (f32) fast dasselbe Bild machen. Das ist viel
/// strenger als der Vergleich mit den Referenzbildern, weil hier kein
/// Rauschen dazwischenkommt.
#[test]
fn gpu_tone_mapping_matches_cpu() {
    let _gpu_lock = exclusive_gpu();
    let Ok(gpu) = GpuRenderer::new() else {
        eprintln!("Übersprungen: keine Grafikkarte");
        return;
    };
    let settings = reference_settings();
    for case in REFERENCE_CASES {
        let mut scene = load_scene(&workspace().join(case.scene));
        // Einmal mit und einmal ohne Dichteschätzung.
        for radius in [scene.filter.estimator_radius, 0.0] {
            scene.filter.estimator_radius = radius;
            scene.filter.estimator_minimum = scene.filter.estimator_minimum.min(radius);
            let hist = gpu.render(&scene, &settings).unwrap().histogram;
            let cpu = tone_map(&hist, &scene, &settings);
            let image = gpu.render_image(&scene, &settings, &()).unwrap().image;
            let (max, mean) = pixel_difference(&cpu, &image);
            println!(
                "{} (Radius {radius}): größte {max:e}, Mittel {mean:e}",
                case.name
            );
            // Die GPU liefert schon gerundete 16-Bit-Werte, die CPU noch f32.
            // Eine 16-Bit-Stufe ist 1,5 · 10⁻⁵; Runden allein macht also bis
            // zu einer halben Stufe aus, im Mittel eine viertel (≈ 3,8 · 10⁻⁶).
            // Mehr als eine Stufe darf f32 statt f64 nicht kosten.
            assert!(max < 1.6e-5 && mean < 6e-6, "{}: {max} / {mean}", case.name);
        }
    }
}

/// Auch die Dichteschätzung muss über Bandgrenzen hinweg bitgleich sein.
#[test]
fn bands_give_the_same_image() {
    let _gpu_lock = exclusive_gpu();
    let Ok(mut gpu) = GpuRenderer::new() else {
        eprintln!("Übersprungen: keine Grafikkarte");
        return;
    };
    let scene = load_scene(&workspace().join("examples/spiral.flame"));
    let settings = reference_settings();
    let whole = gpu.render_image(&scene, &settings, &()).unwrap().image;

    let (w, h) = flame_core::render::Geometry::new(&scene, &settings).histogram_size();
    gpu.set_max_band_bytes((h.div_ceil(3) * w * 16) as u64);
    let split = gpu.render_image(&scene, &settings, &()).unwrap().image;
    assert!(whole == split, "Bänder verändern das Bild");
}

/// Der Fortschritt steigt nur und endet bei 100 %, für beide Abschnitte.
#[test]
fn progress_reaches_the_end() {
    use flame_core::progress::Stage;

    let _gpu_lock = exclusive_gpu();
    let Ok(gpu) = GpuRenderer::new() else {
        eprintln!("Übersprungen: keine Grafikkarte");
        return;
    };
    let scene = load_scene(&workspace().join("examples/sierpinski.json"));
    let settings = flame_core::render::RenderSettings {
        quality: 3000.0, // mehrere Runden
        ..reference_settings()
    };
    let reports = Mutex::new(Vec::new());
    let progress = |stage: Stage, done: u64, total: u64| {
        reports.lock().unwrap().push((stage, done, total));
    };
    gpu.render_image(&scene, &settings, &progress).unwrap();

    // `into_inner` holt den Inhalt aus dem Mutex, wenn ihn keiner mehr braucht.
    let reports = reports.into_inner().unwrap();
    for stage in [Stage::ChaosGame, Stage::ToneMapping] {
        let seen: Vec<_> = reports.iter().filter(|r| r.0 == stage).collect();
        assert!(seen.len() > 2, "{stage:?}: {seen:?}");
        assert!(seen.windows(2).all(|w| w[0].1 <= w[1].1), "{seen:?}");
        let last = seen.last().unwrap();
        assert_eq!(last.1, last.2, "{stage:?} endet nicht bei 100 %");
    }
    let chaos_total = reports.iter().find(|r| r.0 == Stage::ChaosGame).unwrap().2;
    assert_eq!(chaos_total, settings.total_iterations());
}

/// In Stücken mit Checkpoint gerechnet, zählt jede Iteration genau einmal,
/// und das Bild entspricht einem Render in einem Stück (bis aufs Rauschen).
#[test]
fn checkpoint_in_pieces() {
    use flame_core::checkpoint::Checkpoint;

    let _gpu_lock = exclusive_gpu();
    let Ok(gpu) = GpuRenderer::new() else {
        eprintln!("Übersprungen: keine Grafikkarte");
        return;
    };
    let scene = load_scene(&workspace().join("examples/sierpinski.json"));
    let settings = flame_core::render::RenderSettings {
        quality: 3000.0, // mehrere Runden
        ..reference_settings()
    };
    let mut cp = Checkpoint::new(&scene, &settings);
    let total = cp.total();
    gpu.advance(&mut cp, total / 3, &()).unwrap();
    assert_eq!(cp.iterations, total / 3);
    // Zwischendurch speichern und laden, wie nach einem Neustart.
    let path = std::env::temp_dir().join("flame-gpu-checkpoint-test.ckpt");
    cp.save(&path).unwrap();
    let mut cp = Checkpoint::load(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    gpu.advance(&mut cp, u64::MAX, &()).unwrap();
    assert!(cp.is_complete());
    let hits: f64 = cp.histogram.cells.iter().map(|c| f64::from(c[3])).sum();
    assert_eq!(hits as u64, total);

    let pieces = gpu.image_from(&cp, &()).unwrap().image;
    let whole = gpu.render_image(&scene, &settings, &()).unwrap().image;
    let c = compare(&pieces, &whole);
    assert!(c.within_tolerance(), "{c:?}");
}

/// Bewegungsunschärfe auf der GPU: Mit nur einem Zeitpunkt genau das
/// normale Bild, mit mehreren dasselbe wie auf der CPU (bis aufs Rauschen).
#[test]
fn motion_blur_matches_the_cpu() {
    use flame_core::animation::{MotionBlur, Sequence};

    let _gpu_lock = exclusive_gpu();
    let Ok(gpu) = GpuRenderer::new() else {
        eprintln!("Übersprungen: keine Grafikkarte");
        return;
    };
    let keys = [load_scene(&workspace().join("examples/spiral.flame"))];
    let settings = flame_core::render::RenderSettings {
        quality: 1000.0,
        ..reference_settings()
    };
    let sequence = Sequence {
        loop_frames: 24,
        transition_frames: 0,
        closed: true,
        curve: flame_core::animation::Curve::Smooth,
    };
    let scene = sequence.frame(&keys, 5);

    let single = sequence.blurred(&keys, 5, MotionBlur::default());
    let blurred_once = gpu
        .render_image_blurred(&scene, &single, &settings, &())
        .unwrap()
        .image;
    let plain = gpu.render_image(&scene, &settings, &()).unwrap().image;
    assert!(blurred_once == plain, "ein Zeitpunkt ändert das Bild");

    let blur = MotionBlur {
        samples: 6,
        shutter: 1.0,
    };
    let samples = sequence.blurred(&keys, 5, blur);
    let image = gpu
        .render_image_blurred(&scene, &samples, &settings, &())
        .unwrap()
        .image;
    let out = flame_core::render::render_blurred(&samples, &settings, &());
    let cpu = flame_core::tonemap::tone_map(&out.histogram, &scene, &settings);
    let c = compare(&image, &cpu);
    assert!(c.within_tolerance(), "{c:?}");
    // Und die Unschärfe ist wirklich zu sehen.
    let sharp = compare(&image, &plain);
    assert!(!sharp.within_tolerance(), "keine Unschärfe: {sharp:?}");
}

/// Abbrechen liefert `Cancelled`, beim Checkpoint bleibt der Teil erhalten.
#[test]
fn cancel_on_the_gpu() {
    use flame_core::checkpoint::Checkpoint;
    use flame_core::progress::{Progress, Stage};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct StopAfterFirst(AtomicBool);
    impl Progress for StopAfterFirst {
        fn report(&self, stage: Stage, done: u64, _: u64) {
            if stage == Stage::ChaosGame && done > 0 {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        fn cancelled(&self) -> bool {
            self.0.load(Ordering::Relaxed)
        }
    }

    let _gpu_lock = exclusive_gpu();
    let Ok(gpu) = GpuRenderer::new() else {
        eprintln!("Übersprungen: keine Grafikkarte");
        return;
    };
    let scene = load_scene(&workspace().join("examples/sierpinski.json"));
    let settings = flame_core::render::RenderSettings {
        quality: 10_000.0,
        ..reference_settings()
    };
    let stop = StopAfterFirst(AtomicBool::new(false));
    let err = gpu.render_image(&scene, &settings, &stop).err();
    assert!(
        matches!(err, Some(flame_gpu::GpuError::Cancelled)),
        "{err:?}"
    );

    let stop = StopAfterFirst(AtomicBool::new(false));
    let mut cp = Checkpoint::new(&scene, &settings);
    gpu.advance(&mut cp, u64::MAX, &stop).unwrap();
    assert!(cp.iterations > 0 && !cp.is_complete(), "{}", cp.iterations);
    let hits: f64 = cp.histogram.cells.iter().map(|c| f64::from(c[3])).sum();
    assert_eq!(hits as u64, cp.iterations);
}

/// Jede Variation muss auf der GPU dasselbe Bild ergeben wie auf der CPU.
/// Dafür bekommt jede eine kleine Szene: drei verkleinernde Transformationen
/// (wie beim Sierpinski-Dreieck), je halb linear, halb die Variation. So
/// bleibt das Fraktal beisammen, und die Variation prägt trotzdem das Bild.
#[test]
fn every_variation_matches_the_cpu() {
    use flame_core::genome::fit_camera;
    use flame_core::{Affine, Variation, WeightedVariation};

    let _gpu_lock = exclusive_gpu();
    let gpu = match GpuRenderer::new() {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("Übersprungen: {e}");
            return;
        }
    };
    let settings = flame_core::render::RenderSettings {
        width: 80,
        height: 60,
        quality: 400.0,
        ..reference_settings()
    };
    let mut failures = Vec::new();
    for v in Variation::ALL {
        let mut scene = load_scene(&workspace().join("examples/sierpinski.json"));
        scene.size = Some([4, 3]);
        for (i, t) in scene.transforms.iter_mut().enumerate() {
            // Etwas Drehung, damit auch die Winkel-Variationen etwas zu tun haben.
            let angle = 0.3 * i as f64;
            let (s, c) = angle.sin_cos();
            t.pre = Affine {
                a: 0.5 * c,
                b: -0.5 * s,
                d: 0.5 * s,
                e: 0.5 * c,
                // Keine Verschiebung 0: `waves` teilt durch c² und f². Bei
                // 0 wird daraus sin(y · 10¹⁰), reines Rauschen, und f32 und
                // f64 liefern völlig verschiedene Werte.
                c: t.pre.c + 0.2,
                f: t.pre.f + 0.3,
            };
            t.variations = vec![
                WeightedVariation::new(Variation::Linear, 0.5),
                WeightedVariation {
                    params: test_params(v),
                    ..WeightedVariation::new(v, 0.5)
                },
            ];
        }
        assert!(fit_camera(&mut scene), "{}", v.name());
        let cpu = {
            let out = flame_core::render::render(&scene, &settings);
            tone_map(&out.histogram, &scene, &settings)
        };
        let image = gpu.render_image(&scene, &settings, &()).unwrap().image;
        let c = compare(&image, &cpu);
        println!(
            "{:13} mittlere Abweichung {:.5}, größte {:.4}",
            v.name(),
            c.mean,
            c.max
        );
        if !c.within_tolerance() {
            failures.push(format!("{}: {c:?}", v.name()));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Parameter für `every_variation_matches_the_cpu`. Die Standardwerte von
/// flam3 sind teils langweilig (pdj mit lauter Nullen ergibt einen festen
/// Punkt), deshalb hier Werte, bei denen etwas zu sehen ist.
fn test_params(v: flame_core::Variation) -> [f64; flame_core::variation::MAX_PARAMS] {
    use flame_core::Variation as V;
    let set: &[f64] = match v {
        V::Blob => &[0.2, 1.5, 3.0],
        V::Pdj => &[1.1, -0.7, 2.3, 0.4],
        V::Fan2 => &[0.5, 0.2],
        V::Rings2 => &[0.3],
        V::Perspective => &[0.4, 2.0],
        V::Julian | V::Juliascope => &[3.0, 1.0],
        V::Curl => &[0.6, 0.3],
        V::Rectangles => &[0.25, 0.15],
        V::RadialBlur => &[0.4],
        V::Pie => &[6.0, 0.3, 0.5],
        V::Disc2 => &[0.7, 1.3],
        V::SuperShape => &[0.1, 5.0, 2.0, 1.5, 0.8, 0.1],
        V::Flower => &[5.0, 0.1],
        V::Conic => &[0.7, 0.1],
        V::Parabola => &[1.0, 1.0],
        V::Bent2 => &[-0.5, 2.0],
        V::Bipolar => &[0.3],
        V::Cell => &[0.3],
        V::Cpow => &[1.3, 0.4, 3.0],
        V::Curve => &[0.5, -0.3, 0.8, 1.2],
        V::Escher => &[0.9],
        V::Lazysusan => &[0.5, 0.3, 0.7, 0.1, -0.2],
        V::Waves2 => &[2.0, 0.3, 3.0, 0.2],
        V::Modulus => &[0.6, 0.8],
        V::Oscilloscope => &[0.5, 1.5, 1.2, 0.4],
        V::Popcorn2 => &[0.1, 0.15, 2.0],
        V::Separation => &[0.3, 0.2, 0.4, -0.3],
        V::Split => &[0.6, -0.4],
        V::Splits => &[0.2, -0.3],
        V::Stripes => &[0.4, 2.0],
        V::Wedge | V::WedgeSph => &[0.6, 0.1, 3.0, 0.3],
        V::WedgeJulia => &[0.5, 2.0, 3.0, 1.0],
        V::Whorl => &[0.4, 0.2],
        V::Auger => &[3.0, 0.7, 0.5, 0.6],
        V::Flux => &[0.7],
        V::Mobius => &[0.8, 0.2, 0.1, -0.3, 0.3, 0.1, 1.0, 0.2],
        _ => &[],
    };
    let mut params = flame_core::WeightedVariation::new(v, 1.0).params;
    params[..set.len()].copy_from_slice(set);
    params
}
