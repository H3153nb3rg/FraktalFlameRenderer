//! Referenzbilder: Jede Szene wird klein gerendert und mit einem gespeicherten
//! Bild verglichen. So fällt auf, wenn eine Änderung am Renderer das Ergebnis
//! sichtbar verändert, auch wenn alle Einzeltests noch grün sind.
//!
//! Verglichen wird mit [`flame_core::compare`]: gemittelt über Blöcke von
//! 4 × 4 Pixeln, mit Toleranz für das Zufallsrauschen.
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
use flame_core::compare::{
    MAX_BLOCK_DIFF, MAX_MEAN_DIFF, REFERENCE_CASES, ReferenceCase, compare, difference,
    reference_settings as settings,
};
use flame_core::export::{read_png16, write_png16};
use flame_core::import::flam3::parse_flam3;
use flame_core::render::{RenderSettings, render};
use flame_core::tonemap::{Image, tone_map};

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

fn render_case(case: &ReferenceCase) -> Image {
    let scene = load_scene(&workspace().join(case.scene));
    let settings = settings();
    let out = render(&scene, &settings);
    tone_map(&out.histogram, &scene, &settings)
}

fn save(image: &Image, path: &Path) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let file = std::fs::File::create(path).unwrap();
    write_png16(image, std::io::BufWriter::new(file), None, None).unwrap();
}

#[test]
fn reference_images() {
    let update = std::env::var_os("FLAME_UPDATE_REFERENCES").is_some();
    let out_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("reference");
    let mut failures = Vec::new();

    for case in REFERENCE_CASES {
        let image = render_case(case);
        let reference = reference_path(case.name);
        if update {
            save(&image, &reference);
            println!("{}: Referenz geschrieben", case.name);
            continue;
        }
        let expected = read_png16(&reference).unwrap_or_else(|e| {
            panic!(
                "{}: {e}\nReferenz fehlt? Mit FLAME_UPDATE_REFERENCES=1 erzeugen.",
                reference.display()
            )
        });
        let c = compare(&image, &expected);
        println!(
            "{}: mittlere Abweichung {:.5}, größte {:.4}",
            case.name, c.mean, c.max
        );
        if !c.within_tolerance() {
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
    for case in REFERENCE_CASES {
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
