//! Kommandozeilen-Renderer. Im Moment liest er eine Szene (JSON oder
//! flam3-XML), prüft sie und gibt eine Zusammenfassung aus; das Rendern kommt
//! in Phase 0 dazu.

use std::{env, fs, path::Path, process::ExitCode};

use flame_core::{Scene, import::flam3};

fn main() -> ExitCode {
    let Some(path) = env::args().nth(1) else {
        eprintln!("Aufruf: flame-cli <szene.json | datei.flame>");
        return ExitCode::from(2);
    };

    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("{path}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let is_flam3 = Path::new(&path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("flame") || e.eq_ignore_ascii_case("flam3"));

    if is_flam3 {
        match flam3::parse_flam3(&text) {
            Ok(flames) => {
                for flame in flames {
                    print_scene(&flame.scene);
                    print_report(&flame.report);
                    println!();
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("{path}: {err}");
                ExitCode::FAILURE
            }
        }
    } else {
        let scene: Scene = match serde_json::from_str(&text) {
            Ok(scene) => scene,
            Err(err) => {
                eprintln!("{path}: ungültiges JSON: {err}");
                return ExitCode::FAILURE;
            }
        };
        if let Err(err) = scene.validate() {
            eprintln!("{path}: {err}");
            return ExitCode::FAILURE;
        }
        print_scene(&scene);
        ExitCode::SUCCESS
    }
}

fn print_scene(scene: &Scene) {
    println!("Szene: {}", scene.name);
    println!("Transformationen: {}", scene.transforms.len());
    for (i, t) in scene.transforms.iter().enumerate() {
        let names: Vec<&str> = t.variations.iter().map(|v| v.kind.name()).collect();
        println!(
            "  {i}: Gewicht {:.3}, Variationen: {}",
            t.weight,
            names.join(", ")
        );
    }
    println!(
        "Final Transform: {}",
        if scene.final_transform.is_some() {
            "ja"
        } else {
            "nein"
        }
    );
    if scene.symmetry != 0 {
        println!("Symmetrie: {}", scene.symmetry);
    }
}

fn print_report(report: &flam3::ImportReport) {
    if report.is_lossless() {
        println!("Import: vollständig");
        return;
    }
    if !report.unsupported_variations.is_empty() {
        let list: Vec<String> = report
            .unsupported_variations
            .iter()
            .map(|(name, count)| format!("{name} ({count}×)"))
            .collect();
        println!("Nicht unterstützte Variationen: {}", list.join(", "));
    }
    if !report.unknown.is_empty() {
        let list: Vec<&str> = report.unknown.iter().map(String::as_str).collect();
        println!("Unbekannt: {}", list.join(", "));
    }
    for note in &report.notes {
        println!("Hinweis: {note}");
    }
}
