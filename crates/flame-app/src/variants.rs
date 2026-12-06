//! Das Fenster „Varianten“: neun neue Szenen auf einen Blick, ein Klick
//! übernimmt eine davon in den Editor.
//!
//! Die Varianten kommen aus [`flame_core::genome`]: ganz neu ausgewürfelt,
//! aus der aktuellen Szene abgewandelt oder mit einer zweiten Szene
//! gekreuzt. Erzeugen und Rendern der kleinen Bilder dauert etwas, deshalb
//! läuft beides in einem eigenen Thread, genau wie die Vorschau
//! ([`crate::preview`]). Jedes fertige Bild kommt einzeln zurück, damit sich
//! das Raster nach und nach füllt.
//!
//! Jeder Klick ist auch ein Urteil: [`Preferences`] merkt sich, welche
//! Variationen in der gewählten Szene steckten und welche in den anderen,
//! und künftige Varianten werden danach gewürfelt. Gegen den Tunnelblick
//! kommen die letzten Plätze im Raster aus dem „Neuland“: Dort wird
//! bevorzugt, was bisher selten zu sehen war. Gespeichert wird das in
//! einer kleinen Datei im Konfigurationsordner ([`preferences_path`]).

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::thread;

use eframe::egui::{self, TextureHandle, TextureOptions};
use flame_core::Scene;
use flame_core::genome::{self, learn::Bias, learn::Preferences};
use flame_core::render::{RenderSettings, render};
use flame_core::rng::Rng;
use flame_core::tonemap::{Image, tone_map};

/// Neun Varianten, als 3 × 3 angezeigt.
pub const COUNT: usize = 9;
const COLUMNS: usize = 3;

/// Breite der kleinen Bilder in Pixeln.
const THUMB_WIDTH: u32 = 160;

/// Woraus die Varianten entstehen.
#[derive(Clone)]
pub enum Kind {
    /// Ganz neue Zufallsszenen.
    Random,
    /// Abwandlungen der aktuellen Szene.
    Mutate,
    /// Kinder der aktuellen Szene mit dieser zweiten.
    /// `Box` legt die (große) Szene auf den Heap, so bleibt das enum klein.
    Cross(Box<Scene>),
}

/// Ein Auftrag an den Thread.
struct Request {
    generation: u64,
    kind: Kind,
    /// Die aktuelle Szene im Editor.
    base: Scene,
    seed: u64,
    /// Nach den gelernten Vorlieben würfeln …
    bias: Bias,
    /// … außer auf den letzten `explore` Plätzen, dort nach diesem.
    explore_bias: Bias,
    explore: usize,
}

/// Eine fertige Variante.
struct Candidate {
    generation: u64,
    index: usize,
    scene: Scene,
    /// Was daran neu ist, für den Tooltip.
    label: String,
    /// Aus dem „Neuland“ gewürfelt?
    explore: bool,
    image: Image,
}

/// Eine angezeigte Variante.
struct Cell {
    scene: Scene,
    label: String,
    explore: bool,
    texture: TextureHandle,
}

pub struct Variants {
    pub open: bool,
    requests: Sender<Request>,
    results: Receiver<Candidate>,
    generation: u64,
    /// Startwert für den nächsten Auftrag; jedes Mal ein anderer.
    seed: u64,
    cells: Vec<Option<Cell>>,
    /// Name des zweiten Elternteils beim Kreuzen (nur zur Anzeige).
    partner: Option<String>,
    message: Option<String>,
    /// Was bisher gewählt wurde, und wo es gespeichert wird.
    preferences: Preferences,
    preferences_path: Option<PathBuf>,
    /// Aus der Wahl lernen? Abschaltbar, z. B. zum Herumprobieren.
    learn: bool,
    /// So viele der neun Plätze kommen aus dem Neuland.
    explore: usize,
}

impl Variants {
    pub fn new(ctx: &egui::Context) -> Self {
        let (requests, request_rx) = channel::<Request>();
        let (result_tx, results) = channel::<Candidate>();
        let ctx = ctx.clone();
        thread::spawn(move || worker(&request_rx, &result_tx, &|| ctx.request_repaint()));
        // Die Uhrzeit als Startwert, damit jeder Programmstart andere
        // Varianten bringt. `unwrap_or_default`: Steht die Uhr vor 1970,
        // nehmen wir eben 0.
        let preferences_path = preferences_path();
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        Self {
            open: false,
            requests,
            results,
            generation: 0,
            seed,
            cells: (0..COUNT).map(|_| None).collect(),
            partner: None,
            message: None,
            // Fehlt die Datei (erster Start), fangen wir eben bei null an.
            preferences: preferences_path
                .as_deref()
                .and_then(|p| Preferences::load(p).ok())
                .unwrap_or_default(),
            preferences_path,
            learn: true,
            explore: 2,
        }
    }

    /// Neue Varianten bestellen; die alten verschwinden.
    fn start(&mut self, kind: Kind, base: &Scene) {
        self.generation += 1;
        self.seed = self.seed.wrapping_add(1);
        for cell in &mut self.cells {
            *cell = None;
        }
        let _ = self.requests.send(Request {
            generation: self.generation,
            kind,
            base: base.clone(),
            seed: self.seed,
            bias: self.preferences.bias(),
            explore_bias: self.preferences.explore(),
            explore: self.explore,
        });
    }

    /// Fertige Bilder abholen und als Texturen hochladen.
    fn receive(&mut self, ctx: &egui::Context) {
        for c in self.results.try_iter() {
            // Bilder zu einem älteren Auftrag sind nicht mehr gefragt.
            if c.generation != self.generation {
                continue;
            }
            let texture = ctx.load_texture(
                format!("variant-{}", c.index),
                crate::app::to_color_image(&c.image),
                TextureOptions::LINEAR,
            );
            self.cells[c.index] = Some(Cell {
                scene: c.scene,
                label: c.label,
                explore: c.explore,
                texture,
            });
        }
    }

    /// Zeigt das Fenster. Gibt die angeklickte Szene zurück, falls eine
    /// gewählt wurde.
    pub fn show(&mut self, ctx: &egui::Context, scene: &Scene) -> Option<Scene> {
        self.receive(ctx);
        let mut open = self.open;
        let mut chosen = None;
        egui::Window::new("Varianten")
            .open(&mut open)
            .resizable(false)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .button("Zufall")
                        .on_hover_text("Neun ganz neue Szenen")
                        .clicked()
                    {
                        self.start(Kind::Random, scene);
                    }
                    if ui
                        .button("Mutieren")
                        .on_hover_text("Die aktuelle Szene an je einer Stelle verändern")
                        .clicked()
                    {
                        self.start(Kind::Mutate, scene);
                    }
                    if ui
                        .button("Kreuzen mit …")
                        .on_hover_text(
                            "Die aktuelle Szene mit einer zweiten aus einer Datei mischen",
                        )
                        .clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("Szenen", &["json", "flame", "flam3"])
                            .pick_file()
                    {
                        self.cross_with(&path, scene);
                    }
                });
                if let Some(partner) = &self.partner {
                    ui.small(format!("Gekreuzt mit „{partner}“"));
                }
                if let Some(msg) = &self.message {
                    ui.colored_label(egui::Color32::YELLOW, msg);
                }
                if self.generation == 0 {
                    ui.small("„Zufall“, „Mutieren“ oder „Kreuzen“ füllt das Raster.");
                } else {
                    ui.small("Klick übernimmt eine Variante, Strg+Z macht es rückgängig.");
                }

                let aspect = match scene.size {
                    Some([w, h]) if w > 0 => h as f32 / w as f32,
                    _ => 1.0,
                };
                let size = egui::vec2(THUMB_WIDTH as f32, THUMB_WIDTH as f32 * aspect);
                let busy = self.generation > 0 && self.cells.iter().any(Option::is_none);
                egui::Grid::new("variants")
                    .spacing([4.0, 4.0])
                    .show(ui, |ui| {
                        for (i, cell) in self.cells.iter().enumerate() {
                            match cell {
                                Some(cell) => {
                                    let image = egui::Image::new(egui::load::SizedTexture::new(
                                        cell.texture.id(),
                                        size,
                                    ));
                                    let response = ui
                                        .add(egui::Button::image(image))
                                        .on_hover_text(&cell.label);
                                    if cell.explore {
                                        // Kleines Schild oben links im Bild.
                                        ui.painter().text(
                                            response.rect.left_top() + egui::vec2(6.0, 5.0),
                                            egui::Align2::LEFT_TOP,
                                            "Neuland",
                                            egui::FontId::proportional(11.0),
                                            egui::Color32::from_rgb(255, 210, 120),
                                        );
                                    }
                                    if response.clicked() {
                                        chosen = Some(i);
                                    }
                                }
                                None => {
                                    // Platzhalter in derselben Größe, damit das
                                    // Raster nicht springt.
                                    let (rect, _) = ui.allocate_exact_size(
                                        size + egui::vec2(8.0, 8.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().rect_filled(
                                        rect,
                                        2.0,
                                        egui::Color32::from_gray(20),
                                    );
                                    if busy {
                                        egui::Spinner::new().paint_at(
                                            ui,
                                            egui::Rect::from_center_size(
                                                rect.center(),
                                                egui::vec2(20.0, 20.0),
                                            ),
                                        );
                                    }
                                }
                            }
                            if (i + 1) % COLUMNS == 0 {
                                ui.end_row();
                            }
                        }
                    });
                self.learned(ui);
            });
        self.open = open;
        // Erst nach dem Fenster merken, dann ist `self.cells` nicht mehr
        // ausgeliehen.
        let index = chosen?;
        self.remember(index);
        self.cells[index].as_ref().map(|c| c.scene.clone())
    }

    /// Merkt sich eine Wahl und speichert die Vorlieben.
    fn remember(&mut self, chosen: usize) {
        if !self.learn {
            return;
        }
        // Nur die Plätze, die schon ein Bild hatten. `filter_map` lässt die
        // leeren weg; die Nummer der gewählten zählt dann unter den gefüllten.
        let shown: Vec<(usize, &Scene)> = self
            .cells
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.as_ref().map(|c| (i, &c.scene)))
            .collect();
        let Some(position) = shown.iter().position(|(i, _)| *i == chosen) else {
            return;
        };
        let scenes: Vec<&Scene> = shown.iter().map(|(_, s)| *s).collect();
        self.preferences.record(&scenes, position);
        if let Some(path) = &self.preferences_path
            && let Err(e) = self.preferences.save(path)
        {
            self.message = Some(format!("Vorlieben nicht gespeichert: {e}"));
        }
    }

    /// Der aufklappbare Abschnitt „Gelernt“.
    fn learned(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Gelernt").show(ui, |ui| {
            ui.checkbox(&mut self.learn, "Aus meiner Wahl lernen");
            ui.horizontal(|ui| {
                ui.label("Neuland");
                ui.add(egui::Slider::new(&mut self.explore, 0..=COUNT / 2))
                    .on_hover_text("So viele Plätze bevorzugen, was bisher selten zu sehen war");
            });
            let p = &self.preferences;
            ui.small(format!("{:.0} Wahlen (ältere zählen weniger)", p.rounds));
            let (top, bottom) = p.extremes(5);
            let list = |items: &[(flame_core::Variation, f64)]| {
                items
                    .iter()
                    .map(|(v, f)| format!("{} ×{f:.1}", v.name()))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            if !top.is_empty() {
                ui.label(format!("Gefällt: {}", list(&top)));
            }
            if !bottom.is_empty() {
                ui.label(format!("Seltener: {}", list(&bottom)));
            }
            if ui
                .button("Vergessen")
                .on_hover_text("Alle gelernten Vorlieben löschen")
                .clicked()
            {
                self.preferences = Preferences::default();
                if let Some(path) = &self.preferences_path {
                    let _ = std::fs::remove_file(path);
                }
            }
        });
    }

    fn cross_with(&mut self, path: &Path, scene: &Scene) {
        match crate::app::load(path) {
            Ok(partner) => {
                self.partner = Some(partner.name.clone());
                self.message = None;
                self.start(Kind::Cross(Box::new(partner)), scene);
            }
            Err(e) => self.message = Some(e),
        }
    }
}

/// Die Schleife des Threads: Auftrag holen, neun Varianten erzeugen und
/// rendern. Kommt währenddessen ein neuer Auftrag, wird der alte verworfen.
fn worker(requests: &Receiver<Request>, results: &Sender<Candidate>, repaint: &dyn Fn()) {
    let mut next = requests.recv().ok();
    'requests: while let Some(request) = next.take() {
        let mut rng = Rng::new(request.seed);
        for index in 0..COUNT {
            match newest(requests) {
                Ok(Some(newer)) => {
                    next = Some(newer);
                    continue 'requests;
                }
                Ok(None) => {}
                Err(()) => return,
            }
            let explore = index + request.explore >= COUNT;
            let (scene, label) = make(&request, &mut rng, explore);
            let image = thumbnail(&scene);
            let candidate = Candidate {
                generation: request.generation,
                index,
                scene,
                label: if explore {
                    format!("Neuland · {label}")
                } else {
                    label
                },
                explore,
                image,
            };
            if results.send(candidate).is_err() {
                return;
            }
            repaint();
        }
        next = requests.recv().ok();
    }
}

/// Eine Variante und ihre Beschreibung. `explore`: aus dem Neuland.
fn make(request: &Request, rng: &mut Rng, explore: bool) -> (Scene, String) {
    let base = &request.base;
    let bias = if explore {
        &request.explore_bias
    } else {
        &request.bias
    };
    let mut scene = match &request.kind {
        Kind::Random => genome::random_biased(rng, base.size, bias),
        Kind::Mutate => {
            let (scene, what) = genome::mutate_biased(base, rng, bias);
            return (scene, format!("Verändert: {}", what.name()));
        }
        Kind::Cross(partner) => genome::crossover(base, partner, rng),
    };
    // Tone Mapping und Filter vom Editor übernehmen, damit Helligkeit und
    // Schärfe zur aktuellen Arbeit passen.
    scene.tone_map = base.tone_map;
    scene.filter = base.filter;
    let label = match &request.kind {
        Kind::Random => "Zufall".to_string(),
        _ => format!("{} Transformationen", scene.transforms.len()),
    };
    (scene, label)
}

/// Das kleine Bild einer Variante, auf der CPU (die Grafikkarte gehört der
/// Vorschau).
fn thumbnail(scene: &Scene) -> Image {
    let aspect = match scene.size {
        Some([w, h]) if w > 0 => f64::from(h) / f64::from(w),
        _ => 1.0,
    };
    let settings = RenderSettings {
        width: THUMB_WIDTH,
        height: ((f64::from(THUMB_WIDTH) * aspect).round() as u32).max(1),
        oversample: 1,
        quality: 100.0,
        ..RenderSettings::default()
    };
    let out = render(scene, &settings);
    tone_map(&out.histogram, scene, &settings)
}

/// Wo die gelernten Vorlieben liegen: im üblichen Ordner für
/// Einstellungen. Windows: `%APPDATA%`, macOS: `~/Library/Application
/// Support`, sonst `$XDG_CONFIG_HOME` oder `~/.config`. `None`, wenn keiner
/// davon bekannt ist; dann lernt der Editor nur bis zum Schließen.
pub fn preferences_path() -> Option<PathBuf> {
    // `std::env::var_os` liest eine Umgebungsvariable; `filter` verwirft
    // eine leere.
    let var = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(windows) {
        var("APPDATA")?
    } else if cfg!(target_os = "macos") {
        var("HOME")?.join("Library/Application Support")
    } else {
        var("XDG_CONFIG_HOME").or_else(|| var("HOME").map(|h| h.join(".config")))?
    };
    Some(base.join("fraktal-flame").join("vorlieben.json"))
}

/// Der neueste wartende Auftrag, ohne zu blockieren.
fn newest(requests: &Receiver<Request>) -> Result<Option<Request>, ()> {
    let mut latest = None;
    loop {
        match requests.try_recv() {
            Ok(r) => latest = Some(r),
            Err(TryRecvError::Empty) => return Ok(latest),
            Err(TryRecvError::Disconnected) => return Err(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> Scene {
        serde_json::from_str(include_str!("../../../examples/sierpinski.json")).unwrap()
    }

    #[test]
    fn worker_delivers_nine_variants() {
        let (tx, rx) = channel();
        let (result_tx, results) = channel();
        let mut base = scene();
        base.size = Some([4, 3]);
        tx.send(Request {
            generation: 1,
            kind: Kind::Mutate,
            base,
            seed: 1,
            bias: Bias::NEUTRAL,
            explore_bias: Bias::NEUTRAL,
            explore: 2,
        })
        .unwrap();
        // Der Worker läuft in einem eigenen Thread, wie im Editor.
        let handle = thread::spawn(move || worker(&rx, &result_tx, &|| {}));
        let got: Vec<Candidate> = results.iter().take(COUNT).collect();
        // Sender schließen: Der Worker wartet nicht mehr und endet.
        drop(tx);
        handle.join().unwrap();
        assert_eq!(got.len(), COUNT);
        assert!(got.iter().all(|c| c.label.contains("Verändert")));
        // Die letzten beiden Plätze kommen aus dem Neuland.
        let explored: Vec<bool> = got.iter().map(|c| c.explore).collect();
        assert_eq!(explored.iter().filter(|&&e| e).count(), 2);
        assert!(got.iter().all(|c| c.explore == (c.index >= COUNT - 2)));
        // Das Format der Szene bestimmt das Format der Bilder.
        assert_eq!((got[0].image.width, got[0].image.height), (160, 120));
    }

    #[test]
    fn a_choice_is_remembered() {
        let ctx = egui::Context::default();
        let mut v = Variants::new(&ctx);
        // Nichts auf die Platte schreiben und mit leeren Vorlieben beginnen.
        v.preferences_path = None;
        v.preferences = Preferences::default();
        let texture = ctx.load_texture("t", egui::ColorImage::example(), TextureOptions::LINEAR);
        let mut liked = scene();
        for t in &mut liked.transforms {
            t.variations = vec![flame_core::WeightedVariation::new(
                flame_core::Variation::Julian,
                1.0,
            )];
        }
        // Platz 3 bleibt leer, Platz 5 wird gewählt.
        for (i, cell) in v.cells.iter_mut().enumerate() {
            if i != 3 {
                *cell = Some(Cell {
                    scene: if i == 5 { liked.clone() } else { scene() },
                    label: String::new(),
                    explore: false,
                    texture: texture.clone(),
                });
            }
        }
        v.remember(5);
        assert_eq!(v.preferences.total.shown, 8.0);
        assert!(v.preferences.liking(flame_core::Variation::Julian) > 1.0);

        // Abgeschaltet: nichts dazulernen.
        v.learn = false;
        v.remember(5);
        assert_eq!(v.preferences.total.shown, 8.0);
    }

    #[test]
    fn random_variants_keep_the_tone_map() {
        let mut base = scene();
        base.tone_map.brightness = 9.0;
        let request = Request {
            generation: 1,
            kind: Kind::Random,
            base,
            seed: 2,
            bias: Bias::NEUTRAL,
            explore_bias: Bias::NEUTRAL,
            explore: 0,
        };
        let (s, _) = make(&request, &mut Rng::new(2), false);
        assert_eq!(s.tone_map.brightness, 9.0);
    }
}
