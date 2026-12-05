//! Das Hauptfenster: Menü, Regler links, Vorschau in der Mitte, Statuszeile.

use std::path::{Path, PathBuf};

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
use flame_core::Scene;
use flame_core::import::flam3;
use flame_core::tonemap::Image;

use crate::panels;
use crate::preview::{Frame, Job, Preview, QUALITY_STEPS};
use crate::view;

/// Die Vorschau rendert höchstens so breit (in Pixeln); größere Fenster
/// werden hochskaliert. Das hält sie auch auf der CPU flüssig.
const MAX_PREVIEW_WIDTH: f32 = 1200.0;

/// Szene beim Start ohne Datei.
const START_SCENE: &str = include_str!("../../../examples/spiral.flame");

pub struct App {
    scene: Scene,
    path: Option<PathBuf>,
    preview: Preview,
    /// Zähler für Aufträge an die Vorschau.
    generation: u64,
    /// Was zuletzt an die Vorschau ging; nur bei Änderungen neu rendern.
    requested: Option<(Scene, u32, u32)>,
    texture: Option<TextureHandle>,
    /// Infos zum angezeigten Bild für die Statuszeile.
    shown: Option<(f64, f64, bool)>,
    message: Option<String>,
}

impl App {
    pub fn new(ctx: &egui::Context, path: Option<PathBuf>) -> Self {
        // Der Worker soll nach jedem Bild ein Neuzeichnen auslösen. Dafür
        // bekommt er eine eigene Kopie des Kontexts (`clone` ist hier billig,
        // intern ist es nur ein Zeiger).
        let ctx = ctx.clone();
        let preview = Preview::start(move || ctx.request_repaint());

        let start = flam3::parse_flam3(START_SCENE)
            .expect("Startszene ist gültig")
            .remove(0)
            .scene;
        let mut app = Self {
            scene: start,
            path: None,
            preview,
            generation: 0,
            requested: None,
            texture: None,
            shown: None,
            message: None,
        };
        if let Some(path) = path {
            app.open(&path);
        }
        app
    }

    fn open(&mut self, path: &Path) {
        match load(path) {
            Ok(scene) => {
                self.scene = scene;
                self.path = Some(path.to_path_buf());
                self.message = None;
            }
            Err(e) => self.message = Some(e),
        }
    }

    fn save(&mut self, path: &Path) {
        let result = serde_json::to_string_pretty(&self.scene)
            .map_err(|e| e.to_string())
            .and_then(|text| std::fs::write(path, text).map_err(|e| e.to_string()));
        self.message = Some(match result {
            Ok(()) => {
                self.path = Some(path.to_path_buf());
                format!("Gespeichert: {}", path.display())
            }
            Err(e) => format!("Speichern fehlgeschlagen: {e}"),
        });
    }

    fn menu(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("Datei", |ui| {
                if ui.button("Öffnen …").clicked() {
                    // rfd zeigt den Dateidialog des Betriebssystems.
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Szenen", &["json", "flame", "flam3"])
                        .pick_file()
                    {
                        self.open(&path);
                    }
                }
                if ui.button("Speichern als …").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("Szene (JSON)", &["json"])
                        .set_file_name(format!("{}.json", self.scene.name))
                        .save_file()
                {
                    self.save(&path);
                }
            });
        });
    }

    /// Schickt einen neuen Auftrag, wenn sich Szene oder Größe geändert haben.
    fn request_preview(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        // Ungültige Szenen (z. B. alle Gewichte 0) nicht rendern.
        if let Err(e) = self.scene.validate() {
            self.message = Some(format!("Szene ungültig: {e}"));
            return;
        }
        // `matches!` prüft ein Muster; hier: Ist das genau der letzte Auftrag?
        if matches!(&self.requested, Some((s, w, h)) if *s == self.scene && *w == width && *h == height)
        {
            return;
        }
        self.generation += 1;
        self.requested = Some((self.scene.clone(), width, height));
        self.preview.request(Job {
            generation: self.generation,
            scene: self.scene.clone(),
            width,
            height,
        });
    }

    /// Holt ein fertiges Bild ab und lädt es als Textur auf die Grafikkarte.
    fn receive(&mut self, ctx: &egui::Context) {
        let Some(Frame {
            generation,
            quality,
            image,
            seconds,
            finished,
        }) = self.preview.latest()
        else {
            return;
        };
        // Veraltete Bilder trotzdem zeigen: besser als ein leeres Fenster,
        // während das neue noch rechnet.
        let _ = generation;
        let color = to_color_image(&image);
        match &mut self.texture {
            Some(t) => t.set(color, TextureOptions::LINEAR),
            None => {
                self.texture = Some(ctx.load_texture("preview", color, TextureOptions::LINEAR));
            }
        }
        self.shown = Some((quality, seconds, finished));
    }

    fn status(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(&self.preview.backend);
            if let Some((quality, seconds, finished)) = self.shown {
                let step = QUALITY_STEPS
                    .iter()
                    .position(|&q| q == quality)
                    .unwrap_or(0)
                    + 1;
                ui.separator();
                ui.label(format!(
                    "Stufe {step}/{} ({quality} Iterationen/Pixel, {seconds:.2} s){}",
                    QUALITY_STEPS.len(),
                    if finished { "" } else { " …" }
                ));
            }
            if let Some(path) = &self.path {
                ui.separator();
                ui.label(path.display().to_string());
            }
            if let Some(msg) = &self.message {
                ui.separator();
                ui.colored_label(egui::Color32::YELLOW, msg);
            }
        });
    }

    /// Das Vorschaubild mit Maussteuerung.
    fn canvas(&mut self, ui: &mut egui::Ui) {
        let size = ui.available_size();
        // Ganze Fläche für Maus-Eingaben reservieren.
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::drag());

        // Render-Auflösung: physische Pixel, aber höchstens MAX_PREVIEW_WIDTH.
        let ppp = ui.ctx().pixels_per_point();
        let scale = (MAX_PREVIEW_WIDTH / (size.x * ppp)).min(1.0) * ppp;
        let (w, h) = ((size.x * scale) as u32, (size.y * scale) as u32);
        self.request_preview(w, h);

        if let Some(texture) = &self.texture {
            let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
            ui.painter()
                .image(texture.id(), rect, uv, egui::Color32::WHITE);
        }

        // Ziehen verschiebt, Mausrad zoomt. Gerechnet wird in Bildschirm-
        // punkten; `rect.width()` ist die angezeigte Bildbreite.
        if response.dragged() {
            let d = response.drag_delta();
            view::pan(&mut self.scene.camera, rect.width(), d.x, d.y);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0
                && let Some(pos) = response.hover_pos()
            {
                let o = pos - rect.center();
                let factor = (-f64::from(scroll) * 0.002).exp();
                view::zoom(&mut self.scene.camera, rect.width(), factor, o.x, o.y);
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.receive(&ctx);

        egui::Panel::top("menu").show(ui, |ui| self.menu(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status(ui));
        egui::Panel::left("scene")
            .resizable(true)
            .default_size(320.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Name");
                        ui.text_edit_singleline(&mut self.scene.name);
                    });
                    if panels::scene_editor(ui, &mut self.scene) {
                        self.message = None;
                    }
                });
            });
        egui::CentralPanel::default().show(ui, |ui| self.canvas(ui));
    }
}

/// Lädt eine Szene: JSON im eigenen Format oder die erste Flame einer
/// flam3-Datei.
fn load(path: &Path) -> Result<Scene, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let is_json = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let scene: Scene = if is_json {
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?
    } else {
        flam3::parse_flam3(&text)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .into_iter()
            .next()
            .ok_or_else(|| format!("{}: keine Flame in der Datei", path.display()))?
            .scene
    };
    scene
        .validate()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(scene)
}

/// Unser Bild (f32, 0 bis 1) als 8-Bit-Farbbild für egui.
fn to_color_image(image: &Image) -> ColorImage {
    let bytes: Vec<u8> = image
        .pixels
        .iter()
        .flat_map(|p| p.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8))
        .collect();
    ColorImage::from_rgb([image.width as usize, image.height as usize], &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_scene_and_examples_load() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        for name in ["sierpinski.json", "spiral.flame"] {
            load(&root.join(name)).unwrap();
        }
    }

    #[test]
    fn color_image_has_the_right_size() {
        let image = Image {
            width: 3,
            height: 2,
            pixels: vec![[1.0, 0.5, 0.0]; 6],
        };
        let c = to_color_image(&image);
        assert_eq!(c.resolution(), [3, 2]);
        assert_eq!(c.pixels()[0], egui::Color32::from_rgb(255, 128, 0));
    }
}
