//! Referenzbilder: Jede Szene wird klein gerendert und mit einem gespeicherten
//! Bild verglichen. So fällt auf, wenn eine Änderung am Renderer das Ergebnis
//! sichtbar verändert, auch wenn alle Einzeltests noch grün sind.
//!
//! Das Chaos Game ist zufällig und chaotisch: Schon winzige Rechenunterschiede
//! (anderer Prozessor, andere Mathe-Bibliothek) führen zu anderen Punktfolgen.
//! Deshalb wird nicht Pixel für Pixel verglichen, sondern nach einer
//! Mittelung über Blöcke von 4 × 4 Pixeln, mit Toleranz.
//!
//! Referenzen neu erzeugen, nachdem eine Änderung bewusst das Bild verändert:
//!
//! ```sh
//! FLAME_UPDATE_REFERENCES=1 cargo test -p flame-core --test reference
//! ```
//!
//! Schlägt ein Vergleich fehl, liegen das neue Bild und ein Differenzbild in
//! `target/tmp/reference/`.

use std::path::{Path, PathBuf};

use flame_core::Scene;
use flame_core::export::write_png16;
use flame_core::import::flam3::parse_flam3;
use flame_core::render::{RenderSettings, render};
use flame_core::tonemap::{Image, tone_map};

/// Kantenlänge der Blöcke für den Vergleich.
const BLOCK: usize = 4;
/// Erlaubte mittlere Abweichung (0..1) über alle Blöcke und Kanäle.
const MAX_MEAN_DIFF: f64 = 0.01;
/// Erlaubte Abweichung eines einzelnen Blocks.
const MAX_BLOCK_DIFF: f64 = 0.08;

struct Case {
    name: &'static str,
    /// Pfad relativ zum Workspace.
    scene: &'static str,
}

const CASES: &[Case] = &[
    // Nur linear, ohne Filterbesonderheiten: das einfachste IFS.
    Case {
        name: "sierpinski",
        scene: "examples/sierpinski.json",
    },
    // Sechs Variationen, Dichteschätzung, Palette mit Verlauf.
    Case {
        name: "spiral",
        scene: "examples/spiral.flame",
    },
    // Symmetrie, Final Transform, Post-Affine, Kameradrehung, Xaos, Opacity,
    // Vibrancy < 1.
    Case {
        name: "symmetrie",
        scene: "crates/flame-core/tests/reference/symmetrie.flame",
    },
];

fn settings() -> RenderSettings {
    RenderSettings {
        width: 160,
        height: 120,
        oversample: 2,
        quality: 400.0,
        seed: 1,
        ..RenderSettings::default()
    }
}

/// Wurzel des Workspace; Tests laufen im Ordner des Crates.
fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn reference_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/reference")
        .join(format!("{name}.png"))
}

fn load_scene(path: &Path) -> Scene {
    let text = std::fs::read_to_string(path).unwrap();
    if path.extension().is_some_and(|e| e == "json") {
        serde_json::from_str(&text).unwrap()
    } else {
        parse_flam3(&text).unwrap().remove(0).scene
    }
}

fn render_case(case: &Case) -> Image {
    let scene = load_scene(&workspace().join(case.scene));
    let settings = settings();
    let out = render(&scene, &settings);
    tone_map(&out.histogram, &scene, &settings)
}

fn save(image: &Image, path: &Path) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let file = std::fs::File::create(path).unwrap();
    write_png16(image, std::io::BufWriter::new(file), None).unwrap();
}

/// Liest ein 16-Bit-RGB-PNG zurück in ein [`Image`].
fn load_png(path: &Path) -> Image {
    let file = std::fs::File::open(path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}\nReferenz fehlt? Mit FLAME_UPDATE_REFERENCES=1 erzeugen.",
            path.display()
        )
    });
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
    // Je zwei Bytes (big endian) ergeben einen Wert, je drei Werte ein Pixel.
    let values: Vec<f32> = buf[..info.buffer_size()]
        .chunks_exact(2)
        .map(|b| f32::from(u16::from_be_bytes([b[0], b[1]])) / 65535.0)
        .collect();
    Image {
        width: info.width,
        height: info.height,
        pixels: values.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect(),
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

struct Comparison {
    mean: f64,
    max: f64,
}

fn compare(a: &Image, b: &Image) -> Comparison {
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
fn difference(a: &Image, b: &Image) -> Image {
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

#[test]
fn reference_images() {
    let update = std::env::var_os("FLAME_UPDATE_REFERENCES").is_some();
    let out_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("reference");
    let mut failures = Vec::new();

    for case in CASES {
        let image = render_case(case);
        let reference = reference_path(case.name);
        if update {
            save(&image, &reference);
            println!("{}: Referenz geschrieben", case.name);
            continue;
        }
        let expected = load_png(&reference);
        let c = compare(&image, &expected);
        println!(
            "{}: mittlere Abweichung {:.5}, größte {:.4}",
            case.name, c.mean, c.max
        );
        if c.mean > MAX_MEAN_DIFF || c.max > MAX_BLOCK_DIFF {
            save(&image, &out_dir.join(format!("{}.png", case.name)));
            save(
                &difference(&image, &expected),
                &out_dir.join(format!("{}-diff.png", case.name)),
            );
            failures.push(format!(
                "{}: mittel {:.5} (erlaubt {MAX_MEAN_DIFF}), Block {:.4} (erlaubt {MAX_BLOCK_DIFF})",
                case.name, c.mean, c.max
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "Abweichung von den Referenzbildern (neue Bilder in {}):\n{}",
        out_dir.display(),
        failures.join("\n")
    );
}

/// Prüft die Toleranzen selbst: Andere Seeds erzeugen anderes Rauschen,
/// müssen aber als „gleich“ durchgehen, mit Reserve. Eine kleine echte
/// Änderung muss dagegen auffallen: Transformation 0 um 2 % der Bildbreite
/// verschoben.
#[test]
fn tolerances_separate_noise_from_changes() {
    let render_with = |scene: &Scene, seed| {
        let s = RenderSettings { seed, ..settings() };
        tone_map(&render(scene, &s).histogram, scene, &s)
    };
    for case in CASES {
        let scene = load_scene(&workspace().join(case.scene));
        let a = render_with(&scene, 1);
        for seed in [2, 3] {
            let noise = compare(&a, &render_with(&scene, seed));
            println!(
                "{} Seed {seed}: Rauschen {:.5} / {:.4}",
                case.name, noise.mean, noise.max
            );
            assert!(
                noise.mean < MAX_MEAN_DIFF / 2.0,
                "{}: {:.5}",
                case.name,
                noise.mean
            );
            assert!(
                noise.max < MAX_BLOCK_DIFF / 2.0,
                "{}: {:.4}",
                case.name,
                noise.max
            );
        }

        let mut changed = scene.clone();
        changed.transforms[0].pre.c += 0.02 * scene.camera.width;
        let change = compare(&a, &render_with(&changed, 1));
        println!("{}: Änderung {:.5}", case.name, change.mean);
        assert!(
            change.mean > MAX_MEAN_DIFF,
            "{}: {:.5}",
            case.name,
            change.mean
        );
    }
}
