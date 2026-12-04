//! Kommandozeilen-Renderer. Im Moment liest er eine Szene, prüft sie und gibt
//! eine Zusammenfassung aus; das Rendern kommt in Phase 0 dazu.

use std::{env, fs, process::ExitCode};

use flame_core::Scene;

fn main() -> ExitCode {
    let Some(path) = env::args().nth(1) else {
        eprintln!("Aufruf: flame-cli <szene.json>");
        return ExitCode::from(2);
    };

    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("{path}: {err}");
            return ExitCode::FAILURE;
        }
    };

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
    ExitCode::SUCCESS
}
