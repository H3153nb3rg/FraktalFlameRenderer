//! Das Hauptfenster: Menü, Regler links, Vorschau in der Mitte, Statuszeile.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui::{
    self, ColorImage, Key, KeyboardShortcut, Modifiers, TextureHandle, TextureOptions,
};
use flame_core::Scene;
use flame_core::import::flam3;
use flame_core::render::RenderSettings;
use flame_core::tonemap::Image;

use crate::export::{self, Status};
use crate::history::History;
use crate::palette_editor::PaletteEditor;
use crate::panels;
use crate::preview::{Frame, Job, Preview, QUALITY_STEPS};
use crate::timeline::{self, Action, Timeline};
use crate::variants::Variants;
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
    /// Auftragsnummer des angezeigten Bildes. Gleich `generation` heißt:
    /// Die Vorschau zeigt den neuesten Stand (wichtig fürs Abspielen).
    shown_generation: u64,
    /// Infos zum angezeigten Bild für die Statuszeile.
    shown: Option<(f64, f64, bool)>,
    message: Option<String>,
    history: History,
    export: ExportDialog,
    variants: Variants,
    palette: PaletteEditor,
    timeline: Timeline,
}

/// Einstellungen und Zustand des Fensters „Bild rendern“.
struct ExportDialog {
    open: bool,
    width: u32,
    ppi: f64,
    quality: f64,
    oversample: u32,
    /// Läuft gerade ein Render, steht hier sein Status.
    running: Option<Arc<Status>>,
    /// Ergebnis des letzten Renders.
    result: Option<Result<String, String>>,
}

impl Default for ExportDialog {
    fn default() -> Self {
        Self {
            open: false,
            width: 2000,
            ppi: 360.0,
            quality: 1000.0,
            oversample: 2,
            running: None,
            result: None,
        }
    }
}

const UNDO: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Z);
const REDO: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Y);
const REDO_SHIFT: KeyboardShortcut =
    KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::Z);

impl App {
    pub fn new(ctx: &egui::Context, path: Option<PathBuf>) -> Self {
        // Der Worker soll nach jedem Bild ein Neuzeichnen auslösen. Dafür
        // bekommt er eine eigene Kopie des Kontexts (`clone` ist hier billig,
        // intern ist es nur ein Zeiger).
        let variants = Variants::new(ctx);
        let ctx = ctx.clone();
        let preview = Preview::start(move || ctx.request_repaint());

        let start = flam3::parse_flam3(START_SCENE)
            .expect("Startszene ist gültig")
            .remove(0)
            .scene;
        let mut app = Self {
            history: History::new(&start),
            export: ExportDialog::default(),
            variants,
            palette: PaletteEditor::new(),
            timeline: Timeline::new(),
            scene: start,
            path: None,
            preview,
            generation: 0,
            requested: None,
            texture: None,
            shown_generation: 0,
            shown: None,
            message: None,
        };
        if let Some(path) = path {
            app.open(&path);
        }
        app
    }

    fn open(&mut self, path: &Path) {
        // Eine gespeicherte Animation geht in die Zeitleiste.
        if let Ok(animation) = timeline::load_animation(path) {
            self.timeline.set_animation(animation, path);
            return;
        }
        match load(path) {
            Ok(scene) => {
                self.history.reset(&scene);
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
                        .add_filter("Szenen und Animationen", &["json", "flame", "flam3"])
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
                ui.separator();
                if ui.button("Bild rendern …").clicked() {
                    self.export.open = true;
                    if let Some([w, _]) = self.scene.size {
                        self.export.width = w;
                    }
                }
            });
            ui.menu_button("Animation", |ui| {
                ui.checkbox(&mut self.timeline.open, "Zeitleiste");
            });
            ui.menu_button("Bearbeiten", |ui| {
                if ui.button("Varianten …").clicked() {
                    self.variants.open = true;
                }
                ui.separator();
                let undo =
                    egui::Button::new("Rückgängig").shortcut_text(ui.ctx().format_shortcut(&UNDO));
                if ui
                    .add_enabled(self.history.can_undo(&self.scene), undo)
                    .clicked()
                {
                    self.history.undo(&mut self.scene);
                }
                let redo =
                    egui::Button::new("Wiederholen").shortcut_text(ui.ctx().format_shortcut(&REDO));
                if ui.add_enabled(self.history.can_redo(), redo).clicked() {
                    self.history.redo(&mut self.scene);
                }
            });
        });
    }

    /// Tastenkürzel. `consume_shortcut` „verbraucht“ die Taste, damit sie
    /// nicht noch woanders wirkt. Strg+Umschalt+Z zuerst prüfen, sonst
    /// fängt Strg+Z es ab.
    fn shortcuts(&mut self, ctx: &egui::Context) {
        let (redo, undo) = ctx.input_mut(|i| {
            let redo = i.consume_shortcut(&REDO_SHIFT) || i.consume_shortcut(&REDO);
            (redo, i.consume_shortcut(&UNDO))
        });
        if redo {
            self.history.redo(&mut self.scene);
        } else if undo {
            self.history.undo(&mut self.scene);
        }
    }

    /// Seitenverhältnis Höhe / Breite aus der Szene (quadratisch ohne Angabe).
    fn aspect(&self) -> f32 {
        aspect_of(&self.scene)
    }

    /// Das Fenster „Bild rendern“.
    fn export_window(&mut self, ctx: &egui::Context) {
        let mut open = self.export.open;
        let aspect = f64::from(self.aspect());
        egui::Window::new("Bild rendern")
            .open(&mut open)
            .resizable(false)
            .show(ctx, |ui| {
                let d = &mut self.export;
                let busy = d.running.is_some();
                let height = (f64::from(d.width) * aspect).round() as u32;
                ui.add_enabled_ui(!busy, |ui| {
                    egui::Grid::new("export").num_columns(2).show(ui, |ui| {
                        ui.label("Breite px");
                        ui.add(egui::DragValue::new(&mut d.width).range(16..=100_000));
                        ui.end_row();
                        ui.label("Höhe px");
                        ui.label(format!("{height} (aus dem Format)"));
                        ui.end_row();
                        ui.label("ppi");
                        ui.add(egui::DragValue::new(&mut d.ppi).range(72.0..=1440.0));
                        ui.end_row();
                        ui.label("Druckgröße");
                        let mm = |px: u32| f64::from(px) / d.ppi * 25.4;
                        ui.label(format!("{:.0} × {:.0} mm", mm(d.width), mm(height)));
                        ui.end_row();
                        ui.label("Iterationen/Pixel");
                        ui.add(
                            egui::DragValue::new(&mut d.quality)
                                .range(10.0..=1_000_000.0)
                                .speed(10.0),
                        );
                        ui.end_row();
                        ui.label("Oversampling");
                        ui.add(egui::Slider::new(&mut d.oversample, 1..=4));
                        ui.end_row();
                    });
                });
                let settings = RenderSettings {
                    width: d.width,
                    height,
                    oversample: d.oversample,
                    quality: d.quality,
                    ..RenderSettings::default()
                };
                ui.small(format!(
                    "{:.0} Mio. Iterationen, etwa {:.1} GB Grafikspeicher",
                    settings.total_iterations() as f64 / 1e6,
                    export::gpu_memory(&self.scene, &settings) as f64 / 1e9
                ));

                if let Some(status) = &d.running {
                    let (stage, fraction) = status.progress();
                    let text = stage.map_or("Startet …", |s| s.name());
                    ui.add(
                        egui::ProgressBar::new(fraction)
                            .text(text)
                            .show_percentage(),
                    );
                    ui.horizontal(|ui| {
                        ui.small(format!("{:.0} s", status.seconds()));
                        if status.is_cancelling() {
                            ui.small("Bricht ab …");
                        } else if ui.button("Abbrechen").clicked() {
                            status.cancel();
                        }
                    });
                    if let Some(result) = status.take_result() {
                        d.result = Some(result);
                        d.running = None;
                    }
                } else if ui.button("Rendern und speichern …").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("TIFF (16 Bit, Druck)", &["tif", "tiff"])
                        .add_filter("PNG (16 Bit)", &["png"])
                        .set_file_name(format!("{}.tif", self.scene.name))
                        .save_file()
                {
                    d.result = None;
                    d.running = Some(export::start(
                        self.scene.clone(),
                        settings,
                        d.ppi,
                        path,
                        ui.ctx().clone(),
                    ));
                }
                match &d.result {
                    Some(Ok(msg)) => {
                        ui.label(msg);
                    }
                    Some(Err(e)) => {
                        ui.colored_label(egui::Color32::LIGHT_RED, e);
                    }
                    None => {}
                }
            });
        self.export.open = open;
    }

    /// Schickt einen neuen Auftrag, wenn sich Szene oder Größe geändert haben.
    fn request_preview(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        // Entweder ein Bild der Animation oder die Szene im Editor.
        // `unwrap_or_else` rechnet die Alternative nur aus, wenn sie gebraucht wird.
        let scene = self
            .timeline
            .shown_scene()
            .unwrap_or_else(|| self.scene.clone());
        // Ungültige Szenen (z. B. alle Gewichte 0) nicht rendern.
        if let Err(e) = scene.validate() {
            self.message = Some(format!("Szene ungültig: {e}"));
            return;
        }
        // `matches!` prüft ein Muster; hier: Ist das genau der letzte Auftrag?
        if matches!(&self.requested, Some((s, w, h)) if *s == scene && *w == width && *h == height)
        {
            return;
        }
        self.generation += 1;
        self.requested = Some((scene.clone(), width, height));
        self.preview.request(Job {
            generation: self.generation,
            scene,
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
        self.shown_generation = generation;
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
        // Die größte Fläche im Seitenverhältnis der Szene, mittig.
        let space = ui.available_rect_before_wrap();
        // Zeigt die Vorschau die Animation, gilt deren Format.
        let aspect = self
            .timeline
            .shown_scene()
            .map_or_else(|| self.aspect(), |s| aspect_of(&s));
        let width = space.width().min(space.height() / aspect);
        let size = egui::vec2(width, width * aspect);
        let rect = egui::Rect::from_center_size(space.center(), size);
        // Diese Fläche für Maus-Eingaben reservieren.
        let response = ui.allocate_rect(rect, egui::Sense::drag());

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

        // Zeigt die Vorschau die Animation, gibt es nichts zu verschieben:
        // Die Kamera gehört dann den Schlüsselbildern.
        if self.timeline.shown_scene().is_some() {
            return;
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
        self.shortcuts(&ctx);

        egui::Panel::top("menu").show(ui, |ui| self.menu(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status(ui));
        if self.timeline.open {
            // Nach der Statuszeile angelegt, also direkt darüber.
            egui::Panel::bottom("timeline").show(ui, |ui| {
                if let Some(Action::Edit(scene)) = self.timeline.show(ui, &self.scene) {
                    // Wie eine Änderung von Hand: Strg+Z holt die vorige Szene zurück.
                    self.scene = scene;
                    self.message = None;
                }
            });
        }
        egui::Panel::left("scene")
            .resizable(true)
            .default_size(320.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Name");
                        ui.text_edit_singleline(&mut self.scene.name);
                    });
                    if panels::scene_editor(ui, &mut self.scene, &mut self.palette) {
                        self.message = None;
                        // Wer an der Szene dreht, will sie auch sehen.
                        self.timeline.active = false;
                        self.timeline.playing = false;
                    }
                });
            });
        egui::CentralPanel::default().show(ui, |ui| self.canvas(ui));
        self.export_window(&ctx);
        self.timeline.video_window(&ctx);
        let now = ctx.input(|i| i.time);
        self.timeline
            .tick(now, self.shown_generation == self.generation);
        if self.timeline.playing {
            // Beim Abspielen ohne Mausbewegung weiterzeichnen.
            ctx.request_repaint();
        }
        if let Some(chosen) = self.variants.show(&ctx, &self.scene) {
            // Wie jede andere Änderung: Der Verlauf schreibt sie fest, und
            // Strg+Z holt die vorige Szene zurück.
            self.scene = chosen;
            self.message = None;
        }

        // Nach allen Änderungen dieses Bildes: Verlauf nachführen.
        let (busy, now) = ctx.input(|i| (i.pointer.any_down(), i.time));
        self.history.update(&self.scene, busy, now);
        if self.history.is_pending() {
            // Ohne Eingaben zeichnet egui nicht neu; damit die Änderung nach
            // der Ruhezeit trotzdem festgeschrieben wird, kurz darauf erneut.
            ctx.request_repaint_after(std::time::Duration::from_millis(500));
        }
    }
}

/// Lädt eine Szene: JSON im eigenen Format oder die erste Flame einer
/// flam3-Datei.
pub fn load(path: &Path) -> Result<Scene, String> {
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

/// Seitenverhältnis Höhe / Breite einer Szene (quadratisch ohne Angabe).
fn aspect_of(scene: &Scene) -> f32 {
    match scene.size {
        Some([w, h]) if w > 0 => h as f32 / w as f32,
        _ => 1.0,
    }
}

/// Unser Bild (f32, 0 bis 1) als 8-Bit-Farbbild für egui.
pub fn to_color_image(image: &Image) -> ColorImage {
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
