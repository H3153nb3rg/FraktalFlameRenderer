//! Das Fenster „Varianten“: neun neue Szenen auf einen Blick, ein Klick
//! übernimmt eine davon in den Editor.
//!
//! Die Varianten kommen aus [`flame_core::genome`]: ganz neu ausgewürfelt,
//! aus der aktuellen Szene abgewandelt oder mit einer zweiten Szene
//! gekreuzt. Erzeugen und Rendern der kleinen Bilder dauert etwas, deshalb
//! läuft beides in einem eigenen Thread, genau wie die Vorschau
//! ([`crate::preview`]). Jedes fertige Bild kommt einzeln zurück, damit sich
//! das Raster nach und nach füllt.

use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::thread;

use eframe::egui::{self, TextureHandle, TextureOptions};
use flame_core::Scene;
use flame_core::genome;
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
}

/// Eine fertige Variante.
struct Candidate {
    generation: u64,
    index: usize,
    scene: Scene,
    /// Was daran neu ist, für den Tooltip.
    label: String,
    image: Image,
}

/// Eine angezeigte Variante.
struct Cell {
    scene: Scene,
    label: String,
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
                                    if ui
                                        .add(egui::Button::image(image))
                                        .on_hover_text(&cell.label)
                                        .clicked()
                                    {
                                        chosen = Some(cell.scene.clone());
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
            });
        self.open = open;
        chosen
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
            let (scene, label) = make(&request, &mut rng);
            let image = thumbnail(&scene);
            let candidate = Candidate {
                generation: request.generation,
                index,
                scene,
                label,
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

/// Eine Variante und ihre Beschreibung.
fn make(request: &Request, rng: &mut Rng) -> (Scene, String) {
    let base = &request.base;
    let mut scene = match &request.kind {
        Kind::Random => genome::random(rng, base.size),
        Kind::Mutate => {
            let (scene, what) = genome::mutate(base, rng);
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
        })
        .unwrap();
        // Der Worker läuft in einem eigenen Thread, wie im Editor.
        let handle = thread::spawn(move || worker(&rx, &result_tx, &|| {}));
        let got: Vec<Candidate> = results.iter().take(COUNT).collect();
        // Sender schließen: Der Worker wartet nicht mehr und endet.
        drop(tx);
        handle.join().unwrap();
        assert_eq!(got.len(), COUNT);
        assert!(got.iter().all(|c| c.label.starts_with("Verändert")));
        // Das Format der Szene bestimmt das Format der Bilder.
        assert_eq!((got[0].image.width, got[0].image.height), (160, 120));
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
        };
        let (s, _) = make(&request, &mut Rng::new(2));
        assert_eq!(s.tone_map.brightness, 9.0);
    }
}
