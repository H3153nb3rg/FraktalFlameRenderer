//! Editor des Fraktal-Flame-Renderers (egui).
//!
//! ```text
//! flame-app [datei]      optional eine Szene (.json), .flame-Datei oder Animation öffnen
//! ```
//!
//! Aufbau:
//! - [`app`]: das Fenster, Menü, Vorschaubild und Maussteuerung,
//! - [`panels`]: die Regler für die Szene,
//! - [`history`]: Rückgängig und Wiederholen,
//! - [`export`]: „Bild rendern …“ in voller Größe im Hintergrund,
//! - [`preview`]: rendert im Hintergrund, grob zuerst, dann immer feiner,
//! - [`timeline`]: Schlüsselbilder, Abspielen und Video der Animation,
//! - [`view`]: Kamera verschieben und zoomen (reine Mathematik).
//!
//! Die Oberfläche benutzt eframe mit OpenGL (`glow`), der Renderer wgpu. Beide
//! sind unabhängig; das Vorschaubild wird als Textur übergeben.

mod app;
mod export;
mod history;
mod palette_editor;
mod panels;
mod preview;
mod timeline;
mod variants;
mod view;

use std::path::PathBuf;

fn main() -> eframe::Result {
    // `std::env::args` liefert die Kommandozeile; das erste Element ist der
    // Programmname, `nth(1)` also das erste echte Argument.
    let path = std::env::args().nth(1).map(PathBuf::from);

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_title("Fraktal-Flame-Editor"),
        ..Default::default()
    };
    // Die Closure baut die App, sobald das Fenster steht. `Box<dyn …>`, weil
    // eframe jede beliebige App annehmen soll.
    eframe::run_native(
        "flame-app",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(&cc.egui_ctx, path)))),
    )
}
