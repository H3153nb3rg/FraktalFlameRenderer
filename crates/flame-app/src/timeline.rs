//! Die Zeitleiste: Schlüsselbilder sammeln, die Animation abspielen und als
//! Video rendern.
//!
//! Die Animation selbst rechnet [`flame_core::animation`]; hier geht es nur
//! um die Bedienung. Der Editor bearbeitet weiterhin genau eine Szene. Die
//! Zeitleiste hält eine Liste von Kopien (die Schlüsselbilder) und kann
//!
//! - die Szene im Editor als neues Schlüsselbild anhängen oder ein
//!   vorhandenes damit ersetzen,
//! - ein Schlüsselbild zurück in den Editor holen, um es zu bearbeiten,
//! - statt der Editor-Szene ein Bild der Animation in der Vorschau zeigen
//!   (Schieberegler oder Abspielen).
//!
//! Das Video entsteht wie in `flame-cli animate` in einem eigenen Thread;
//! die Oberfläche fragt nur dessen [`VideoStatus`] ab.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eframe::egui::{self, Ui};
use flame_core::Scene;
use flame_core::animation::{Animation, Curve};
use flame_core::render::{RenderSettings, render_blurred};
use flame_core::tonemap::tone_map;
use flame_core::video::{VideoSettings, VideoWriter};
use flame_gpu::GpuRenderer;

/// Was die Zeitleiste vom Hauptfenster will.
pub enum Action {
    /// Diese Szene in den Editor laden (ein Schlüsselbild bearbeiten).
    Edit(Scene),
}

pub struct Timeline {
    /// Ist die Zeitleiste eingeblendet?
    pub open: bool,
    pub animation: Animation,
    /// Datei, aus der die Animation geladen oder in die sie gespeichert wurde.
    path: Option<PathBuf>,
    /// Aktuelles Bild der Animation (ab 0).
    pub frame: u32,
    /// Zeigt die Vorschau gerade die Animation statt der Editor-Szene?
    pub active: bool,
    pub playing: bool,
    /// Zeitpunkt (Sekunden seit Start von egui), zu dem zuletzt
    /// weitergeschaltet wurde.
    last_step: f64,
    /// Welches Schlüsselbild gerade im Editor liegt, damit „Übernehmen“
    /// weiß, wohin.
    editing: Option<usize>,
    pub message: Option<String>,
    video: VideoDialog,
}

/// Einstellungen und Zustand des Fensters „Video rendern“.
struct VideoDialog {
    open: bool,
    width: u32,
    quality: f64,
    crf: u32,
    running: Option<Arc<VideoStatus>>,
    result: Option<Result<String, String>>,
}

impl Timeline {
    pub fn new() -> Self {
        Self {
            open: false,
            animation: Animation::default(),
            path: None,
            frame: 0,
            active: false,
            playing: false,
            last_step: 0.0,
            editing: None,
            message: None,
            video: VideoDialog {
                open: false,
                width: 1280,
                quality: 200.0,
                crf: 18,
                running: None,
                result: None,
            },
        }
    }

    /// Die Szene, die die Vorschau zeigen soll, solange die Zeitleiste
    /// aktiv ist; sonst `None` (dann zeigt sie die Editor-Szene).
    pub fn shown_scene(&self) -> Option<Scene> {
        let keys = &self.animation.keys;
        if !self.open || !self.active || keys.is_empty() {
            return None;
        }
        Some(self.animation.sequence().frame(keys, self.frame))
    }

    /// Beim Abspielen ein Bild weiterschalten, aber nur wenn die Vorschau
    /// das aktuelle Bild schon gezeigt hat (`ready`) und die Bildrate es
    /// erlaubt. So läuft die Animation höchstens so schnell, wie sie
    /// gerendert wird, und lässt kein Bild aus.
    pub fn tick(&mut self, now: f64, ready: bool) {
        let total = self.animation.frame_count();
        if !self.playing || total == 0 {
            return;
        }
        if ready && now - self.last_step >= 1.0 / self.animation.fps {
            self.frame = (self.frame + 1) % total;
            self.last_step = now;
        }
    }

    /// Erstes Bild, in dem Schlüsselbild `i` ungedreht zu sehen ist.
    fn key_start(&self, i: usize) -> u32 {
        i as u32 * (self.animation.loop_frames + self.animation.transition_frames)
    }

    /// Die Zeitleiste im unteren Bereich. `scene` ist die Szene im Editor.
    pub fn show(&mut self, ui: &mut Ui, scene: &Scene) -> Option<Action> {
        let mut action = None;
        let total = self.animation.frame_count();
        self.frame = self.frame.min(total.saturating_sub(1));

        ui.horizontal(|ui| {
            let enabled = total > 0;
            let label = if self.playing { "Pause" } else { "Abspielen" };
            if ui
                .add_enabled(enabled, egui::Button::new(label))
                .on_hover_text("Spielt in der schnellsten Vorschaustufe ab")
                .clicked()
            {
                self.playing = !self.playing;
                self.active |= self.playing;
            }
            let max = total.saturating_sub(1);
            // Der Schieberegler bekommt den Platz, den die anderen übrig
            // lassen. `spacing_mut` gilt nur innerhalb dieser Zeile.
            ui.spacing_mut().slider_width = (ui.available_width() - 360.0).max(150.0);
            let slider = ui.add_enabled(
                enabled,
                egui::Slider::new(&mut self.frame, 0..=max).text("Bild"),
            );
            if slider.changed() {
                self.active = true;
            }
            let fps = self.animation.fps;
            ui.label(format!(
                "{:.1} / {:.1} s",
                f64::from(self.frame) / fps,
                self.animation.seconds()
            ));
            ui.separator();
            ui.checkbox(&mut self.active, "Vorschau zeigt Animation")
                .on_hover_text("Aus: Die Vorschau zeigt die Szene im Editor");
        });

        ui.horizontal_wrapped(|ui| {
            ui.label("Schlüsselbilder:");
            action = self.keys(ui, scene);
            if ui
                .button("+ Szene anhängen")
                .on_hover_text("Die Szene im Editor als neues Schlüsselbild ans Ende")
                .clicked()
            {
                self.animation.keys.push(scene.clone());
                self.editing = Some(self.animation.keys.len() - 1);
            }
        });

        ui.horizontal_wrapped(|ui| {
            let a = &mut self.animation;
            ui.label("Drehung");
            ui.add(egui::DragValue::new(&mut a.loop_frames).range(0..=10_000))
                .on_hover_text("Bilder für eine volle Drehung jedes Schlüsselbilds (0 = keine)");
            ui.label("Übergang");
            ui.add(egui::DragValue::new(&mut a.transition_frames).range(0..=10_000))
                .on_hover_text("Bilder für den Übergang zum nächsten Schlüsselbild");
            ui.checkbox(&mut a.closed, "Endlosschleife");
            ui.label("Verlauf");
            // `selectable_value` setzt `a.curve` beim Klick auf den
            // jeweiligen Wert und zeigt den gewählten hervorgehoben.
            ui.selectable_value(&mut a.curve, Curve::Smooth, "weich je Paar")
                .on_hover_text("Je zwei Schlüsselbilder, hält bei jedem kurz an");
            ui.selectable_value(&mut a.curve, Curve::CatmullRom, "Spline")
                .on_hover_text("Catmull-Rom: läuft ohne Knick und Halt durch alle Schlüsselbilder");
            ui.label("Bilder/s");
            ui.add(
                egui::DragValue::new(&mut a.fps)
                    .range(1.0..=240.0)
                    .speed(0.1),
            );
            ui.label("Bewegungsunschärfe");
            ui.add(egui::DragValue::new(&mut a.motion_blur).range(1..=64))
                .on_hover_text("Zeitpunkte pro Bild, 1 = aus (wirkt nur im Video)");
            ui.label("Verschluss");
            ui.add(
                egui::DragValue::new(&mut a.shutter)
                    .range(0.0..=1.0)
                    .speed(0.01),
            );
            ui.separator();
            if ui.button("Öffnen …").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("Animation (JSON)", &["json"])
                    .pick_file()
            {
                self.open_file(&path);
            }
            if ui.button("Speichern …").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("Animation (JSON)", &["json"])
                    .set_file_name("animation.json")
                    .save_file()
            {
                self.save_file(&path);
            }
            if ui
                .add_enabled(total > 0, egui::Button::new("Video rendern …"))
                .clicked()
            {
                self.video.open = true;
                self.playing = false;
            }
        });
        if let Some(msg) = &self.message {
            ui.colored_label(egui::Color32::YELLOW, msg);
        }
        action
    }

    /// Ein Knopf je Schlüsselbild, mit Menü für die Aktionen.
    fn keys(&mut self, ui: &mut Ui, scene: &Scene) -> Option<Action> {
        let mut action = None;
        // Änderungen an der Liste erst nach der Schleife, damit wir nicht
        // über einen Vektor laufen, den wir gleichzeitig ändern. Das würde
        // der Borrow-Checker auch gar nicht zulassen.
        let mut remove = None;
        let mut swap = None;
        let count = self.animation.keys.len();
        for i in 0..count {
            let name = &self.animation.keys[i].name;
            let marker = if self.editing == Some(i) {
                " (im Editor)"
            } else {
                ""
            };
            let text = format!("{} {name}{marker}", i + 1);
            let start = self.key_start(i);
            // `menu_button` öffnet beim Klick ein kleines Menü.
            ui.menu_button(text, |ui| {
                if ui.button("Hierhin springen").clicked() {
                    self.frame = start;
                    self.active = true;
                    self.playing = false;
                }
                if ui
                    .button("Im Editor bearbeiten")
                    .on_hover_text("Ersetzt die Szene im Editor (Strg+Z holt sie zurück)")
                    .clicked()
                {
                    action = Some(Action::Edit(self.animation.keys[i].clone()));
                    self.editing = Some(i);
                    self.active = false;
                    self.playing = false;
                }
                if ui
                    .button("Mit Editor-Szene ersetzen")
                    .on_hover_text("Übernimmt die Änderungen aus dem Editor")
                    .clicked()
                {
                    self.animation.keys[i] = scene.clone();
                    self.editing = Some(i);
                }
                ui.separator();
                if ui
                    .add_enabled(i > 0, egui::Button::new("Nach vorn"))
                    .clicked()
                {
                    swap = Some((i - 1, i));
                }
                if ui
                    .add_enabled(i + 1 < count, egui::Button::new("Nach hinten"))
                    .clicked()
                {
                    swap = Some((i, i + 1));
                }
                if ui.button("Entfernen").clicked() {
                    remove = Some(i);
                }
            });
        }
        if let Some((a, b)) = swap {
            self.animation.keys.swap(a, b);
            // Das bearbeitete Schlüsselbild wandert mit.
            self.editing = self.editing.map(|e| match e {
                e if e == a => b,
                e if e == b => a,
                e => e,
            });
        }
        if let Some(i) = remove {
            self.animation.keys.remove(i);
            self.editing = match self.editing {
                Some(e) if e == i => None,
                Some(e) if e > i => Some(e - 1),
                e => e,
            };
        }
        action
    }

    fn open_file(&mut self, path: &Path) {
        match load_animation(path) {
            Ok(animation) => self.set_animation(animation, path),
            Err(e) => self.message = Some(e),
        }
    }

    /// Übernimmt eine geladene Animation und zeigt sie gleich in der Vorschau.
    pub fn set_animation(&mut self, animation: Animation, path: &Path) {
        self.animation = animation;
        self.path = Some(path.to_path_buf());
        self.open = true;
        self.frame = 0;
        self.editing = None;
        self.active = true;
        self.playing = false;
        self.message = None;
    }

    fn save_file(&mut self, path: &Path) {
        let result = serde_json::to_string_pretty(&self.animation)
            .map_err(|e| e.to_string())
            .and_then(|text| std::fs::write(path, text).map_err(|e| e.to_string()));
        self.message = Some(match result {
            Ok(()) => {
                self.path = Some(path.to_path_buf());
                format!("Animation gespeichert: {}", path.display())
            }
            Err(e) => format!("Speichern fehlgeschlagen: {e}"),
        });
    }

    /// Das Fenster „Video rendern“.
    pub fn video_window(&mut self, ctx: &egui::Context) {
        let mut open = self.video.open;
        let animation = &self.animation;
        egui::Window::new("Video rendern")
            .open(&mut open)
            .resizable(false)
            .show(ctx, |ui| {
                let d = &mut self.video;
                let busy = d.running.is_some();
                let height = video_height(animation, d.width);
                ui.add_enabled_ui(!busy, |ui| {
                    egui::Grid::new("video").num_columns(2).show(ui, |ui| {
                        ui.label("Breite px");
                        ui.add(egui::DragValue::new(&mut d.width).range(16..=8192));
                        ui.end_row();
                        ui.label("Höhe px");
                        ui.label(format!("{height} (aus dem ersten Schlüsselbild)"));
                        ui.end_row();
                        ui.label("Iterationen/Pixel");
                        ui.add(
                            egui::DragValue::new(&mut d.quality)
                                .range(10.0..=100_000.0)
                                .speed(10.0),
                        );
                        ui.end_row();
                        ui.label("Qualität (CRF)");
                        ui.add(egui::Slider::new(&mut d.crf, 0..=40))
                            .on_hover_text("Nur für MP4/MKV: kleiner = besser und größer");
                        ui.end_row();
                    });
                });
                ui.small(format!(
                    "{} Bilder, {:.1} s; braucht ffmpeg",
                    animation.frame_count(),
                    animation.seconds()
                ));

                if let Some(status) = &d.running {
                    let (done, total) = status.progress();
                    ui.add(
                        egui::ProgressBar::new(done as f32 / total.max(1) as f32)
                            .text(format!("Bild {done}/{total}")),
                    );
                    ui.horizontal(|ui| {
                        ui.small(format!("{:.0} s", status.started.elapsed().as_secs_f64()));
                        if status.cancel.load(Ordering::Relaxed) {
                            ui.small("Bricht ab …");
                        } else if ui.button("Abbrechen").clicked() {
                            status.cancel.store(true, Ordering::Relaxed);
                        }
                    });
                    if let Some(result) = status.take_result() {
                        d.result = Some(result);
                        d.running = None;
                    }
                } else if ui.button("Rendern und speichern …").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("MP4 (H.264)", &["mp4"])
                        .add_filter("MOV (ProRes, für den Schnitt)", &["mov"])
                        .add_filter("MKV (H.264)", &["mkv"])
                        .set_file_name("animation.mp4")
                        .save_file()
                {
                    let settings = RenderSettings {
                        width: d.width,
                        height,
                        oversample: 1,
                        quality: d.quality,
                        ..RenderSettings::default()
                    };
                    d.result = None;
                    d.running = Some(start_video(
                        animation.clone(),
                        settings,
                        d.crf,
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
        self.video.open = open;
    }
}

/// Lädt eine gespeicherte Animation und prüft sie.
pub fn load_animation(path: &Path) -> Result<Animation, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let animation: Animation =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    animation
        .validate()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(animation)
}

/// Videohöhe aus dem Seitenverhältnis des ersten Schlüsselbilds, gerade
/// gerundet (H.264 verlangt gerade Maße; so muss ffmpeg nichts auffüllen).
fn video_height(animation: &Animation, width: u32) -> u32 {
    let aspect = match animation.keys.first().and_then(|k| k.size) {
        Some([w, h]) if w > 0 => f64::from(h) / f64::from(w),
        _ => 1.0,
    };
    let h = (f64::from(width) * aspect / 2.0).round() as u32 * 2;
    h.max(2)
}

/// Was der Video-Thread meldet. Wie `export::Status`, aber gezählt wird in
/// Bildern statt in Iterationen.
pub struct VideoStatus {
    done: AtomicU32,
    total: u32,
    started: Instant,
    cancel: AtomicBool,
    result: Mutex<Option<Result<String, String>>>,
}

impl VideoStatus {
    fn progress(&self) -> (u32, u32) {
        (self.done.load(Ordering::Relaxed), self.total)
    }

    fn take_result(&self) -> Option<Result<String, String>> {
        self.result.lock().ok().and_then(|mut r| r.take())
    }
}

/// Startet den Video-Thread.
fn start_video(
    animation: Animation,
    settings: RenderSettings,
    crf: u32,
    path: PathBuf,
    ctx: egui::Context,
) -> Arc<VideoStatus> {
    let status = Arc::new(VideoStatus {
        done: AtomicU32::new(0),
        total: animation.frame_count(),
        started: Instant::now(),
        cancel: AtomicBool::new(false),
        result: Mutex::new(None),
    });
    let shared = Arc::clone(&status);
    std::thread::spawn(move || {
        // Auf der Grafikkarte, wenn es eine gibt. Der Editor hat zwar schon
        // eine für die Vorschau, aber die gehört deren Thread; eine zweite zu
        // öffnen ist einfacher, als sie zu teilen.
        let gpu = GpuRenderer::new().ok();
        let repaint = || ctx.request_repaint();
        let result = render_video(
            &animation,
            &settings,
            crf,
            &path,
            gpu.as_ref(),
            &shared,
            &repaint,
        );
        if result.is_err() {
            // Ein halbes Video nützt niemandem.
            let _ = std::fs::remove_file(&path);
        }
        if let Ok(mut r) = shared.result.lock() {
            *r = Some(result);
        }
        ctx.request_repaint();
    });
    status
}

/// Rendert alle Bilder und schickt sie an ffmpeg; ohne `gpu` auf der CPU.
fn render_video(
    animation: &Animation,
    settings: &RenderSettings,
    crf: u32,
    path: &Path,
    gpu: Option<&GpuRenderer>,
    status: &VideoStatus,
    repaint: &dyn Fn(),
) -> Result<String, String> {
    let video_settings = VideoSettings {
        width: settings.width,
        height: settings.height,
        fps: animation.fps,
        crf,
    };
    let mut video = VideoWriter::start(path, video_settings).map_err(|e| e.to_string())?;
    let (keys, sequence, blur) = (&animation.keys, animation.sequence(), animation.blur());
    for frame in 0..animation.frame_count() {
        if status.cancel.load(Ordering::Relaxed) {
            return Err("Abgebrochen".into());
        }
        let scene = sequence.frame(keys, frame);
        let samples = sequence.blurred(keys, frame, blur);
        let image = match gpu {
            Some(gpu) => {
                gpu.render_image_blurred(&scene, &samples, settings, &())
                    .map_err(|e| e.to_string())?
                    .image
            }
            None => {
                let out = render_blurred(&samples, settings, &());
                tone_map(&out.histogram, &scene, settings)
            }
        };
        video.push(&image).map_err(|e| e.to_string())?;
        status.done.store(frame + 1, Ordering::Relaxed);
        repaint();
    }
    video.finish().map_err(|e| e.to_string())?;
    Ok(format!(
        "Gespeichert: {} ({:.0} s)",
        path.display(),
        status.started.elapsed().as_secs_f64()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> Scene {
        serde_json::from_str(include_str!("../../../examples/sierpinski.json")).unwrap()
    }

    fn timeline(keys: usize) -> Timeline {
        let mut t = Timeline::new();
        t.open = true;
        t.animation.keys = vec![scene(); keys];
        t.animation.loop_frames = 4;
        t.animation.transition_frames = 2;
        t
    }

    #[test]
    fn preview_shows_the_animation_only_when_active() {
        let mut t = timeline(2);
        assert!(t.shown_scene().is_none());
        t.active = true;
        assert!(t.shown_scene().is_some());
        t.animation.keys.clear();
        assert!(t.shown_scene().is_none());
    }

    #[test]
    fn playing_waits_for_the_preview_and_wraps() {
        let mut t = timeline(2);
        t.playing = true;
        t.animation.fps = 10.0;
        // Vorschau noch nicht fertig: bleibt stehen.
        t.tick(1.0, false);
        assert_eq!(t.frame, 0);
        t.tick(1.0, true);
        assert_eq!(t.frame, 1);
        // Zu früh für das nächste Bild (10 Bilder/s = alle 0,1 s).
        t.tick(1.05, true);
        assert_eq!(t.frame, 1);
        t.frame = t.animation.frame_count() - 1;
        t.tick(2.0, true);
        assert_eq!(t.frame, 0, "am Ende von vorn");
    }

    #[test]
    fn key_start_is_the_unrotated_key() {
        let t = timeline(3);
        let seq = t.animation.sequence();
        for i in 0..3 {
            let s = seq.frame(&t.animation.keys, t.key_start(i));
            assert_eq!(s.transforms, t.animation.keys[i].transforms);
        }
    }

    #[test]
    fn video_height_is_even_and_follows_the_format() {
        let mut a = Animation {
            keys: vec![scene()],
            ..Animation::default()
        };
        assert_eq!(video_height(&a, 1280), 1280);
        a.keys[0].size = Some([4961, 7016]);
        let h = video_height(&a, 1281);
        assert_eq!(h % 2, 0);
        assert!((f64::from(h) - 1281.0 * 7016.0 / 4961.0).abs() <= 1.0);
    }

    #[test]
    fn renders_a_small_video() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            eprintln!("Übersprungen: kein ffmpeg");
            return;
        }
        let mut t = timeline(2);
        t.animation.loop_frames = 2;
        t.animation.transition_frames = 1;
        t.animation.motion_blur = 2;
        let settings = RenderSettings {
            width: 32,
            height: 32,
            oversample: 1,
            quality: 5.0,
            ..RenderSettings::default()
        };
        let status = VideoStatus {
            done: AtomicU32::new(0),
            total: t.animation.frame_count(),
            started: Instant::now(),
            cancel: AtomicBool::new(false),
            result: Mutex::new(None),
        };
        let path = std::env::temp_dir().join("flame-app-timeline-test.mp4");
        render_video(&t.animation, &settings, 30, &path, None, &status, &|| {}).unwrap();
        assert_eq!(status.progress(), (6, 6));
        assert!(std::fs::metadata(&path).unwrap().len() > 0);
        std::fs::remove_file(&path).unwrap();

        // Abgebrochen: Fehler, und der Aufrufer löscht die Datei.
        status.cancel.store(true, Ordering::Relaxed);
        assert!(render_video(&t.animation, &settings, 30, &path, None, &status, &|| {}).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn saved_animation_loads_again() {
        let mut t = timeline(2);
        t.animation.motion_blur = 6;
        let path = std::env::temp_dir().join("flame-app-timeline-test.json");
        t.save_file(&path);
        let back = load_animation(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(back, t.animation);
    }
}
