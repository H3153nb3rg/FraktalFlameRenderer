//! Der Paletten-Editor: ein Farbverlauf mit verschiebbaren Stützpunkten.
//!
//! ```text
//!   ┌──────────────────────────────────────┐
//!   │  Verlauf (Doppelklick: Punkt dazu)   │
//!   └──────────────────────────────────────┘
//!      ▲         ▲              ▲       ▲     ← Stützpunkte, ziehbar
//! ```
//!
//! Die Szene kennt nur die fertige Palette (256 Farben). Der Editor hält
//! deshalb einen eigenen [`Gradient`] mit wenigen Stützpunkten und schreibt
//! nach jeder Änderung die daraus berechnete Palette in die Szene. Ändert
//! sich die Palette der Szene von außen (Datei geöffnet, Rückgängig,
//! Variante übernommen), sucht er neue Stützpunkte, die sie nachbilden.
//!
//! Farbton, Sättigung und Helligkeit wirken als Regler auf den ganzen
//! Verlauf. Damit ein Regler beliebig hin und her geschoben werden kann,
//! ohne dass sich die Änderungen aufschaukeln, wirkt er immer auf den
//! Grundverlauf `base`. Erst wenn ein Stützpunkt bearbeitet wird, wird das
//! Ergebnis zum neuen Grundverlauf und die Regler springen zurück („backen“).

use eframe::egui::{self, Color32, ComboBox, DragValue, Sense, Slider, Ui, ecolor};
use flame_core::Scene;
use flame_core::palette::{Adjust, Gradient, PALETTE_SIZE, presets};
use flame_core::rng::Rng;

/// Höhe des Verlaufs und der Leiste mit den Stützpunkten (in Punkten).
const BAR_HEIGHT: f32 = 24.0;
const MARKER_HEIGHT: f32 = 14.0;
/// So nah (in Punkten) muss man einen Stützpunkt treffen.
const GRAB: f32 = 8.0;

/// Wie genau eine importierte Palette nachgebildet wird: höchstens 2/255
/// Abweichung je Kanal, mit höchstens 32 Stützpunkten.
const TOLERANCE: f64 = 2.0 / 255.0;
const MAX_STOPS: usize = 32;

pub struct PaletteEditor {
    /// Der Verlauf ohne die Regler.
    base: Gradient,
    adjust: Adjust,
    /// Die Palette, die zuletzt geschrieben oder nachgebildet wurde. Weicht
    /// die Szene davon ab, kam die Änderung von außen.
    synced: Vec<[f64; 3]>,
    selected: Option<usize>,
    /// Der Stützpunkt, der gerade gezogen wird.
    dragging: Option<usize>,
    rng: Rng,
}

impl PaletteEditor {
    pub fn new() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        Self {
            base: Gradient::new(Vec::new()),
            adjust: Adjust::default(),
            synced: Vec::new(),
            selected: None,
            dragging: None,
            rng: Rng::new(seed),
        }
    }

    /// Hat sich die Palette der Szene von außen geändert? Dann neu ableiten.
    fn sync(&mut self, palette: &[[f64; 3]]) {
        if palette == self.synced.as_slice() {
            return;
        }
        self.base = Gradient::approximate(palette, TOLERANCE, MAX_STOPS);
        self.adjust = Adjust::default();
        self.selected = None;
        self.dragging = None;
        self.synced = palette.to_vec();
    }

    /// Der Verlauf, wie er gerade aussieht (mit Reglern).
    fn current(&self) -> Gradient {
        self.base.adjusted(self.adjust)
    }

    /// Die Regler in den Grundverlauf übernehmen und zurücksetzen.
    fn bake(&mut self) {
        if self.adjust != Adjust::default() {
            self.base = self.current();
            self.adjust = Adjust::default();
        }
    }

    /// Den Verlauf als Palette in die Szene schreiben.
    fn write(&mut self, scene: &mut Scene) {
        scene.palette = self.current().sample(PALETTE_SIZE);
        self.synced.clone_from(&scene.palette);
    }

    /// Zeichnet den Editor. Gibt `true` zurück, wenn sich die Palette
    /// geändert hat.
    pub fn show(&mut self, ui: &mut Ui, scene: &mut Scene) -> bool {
        self.sync(&scene.palette);
        let mut changed = false;

        // Der Verlauf selbst. `Sense::click()`: Er soll Klicks melden.
        let width = ui.available_width();
        let (bar, response) = ui.allocate_exact_size(egui::vec2(width, BAR_HEIGHT), Sense::click());
        // Links und rechts eine halbe Markenbreite Platz lassen, damit die
        // Marken an den Enden ganz zu sehen sind und genau unter dem Verlauf
        // stehen.
        let bar = inset(bar);
        paint_palette(ui, bar, &scene.palette);
        if response.double_clicked()
            && let Some(p) = response.interact_pointer_pos()
        {
            self.bake();
            let at = self.base.insert(to_pos(bar, p.x));
            self.selected = Some(at);
            changed = true;
        }

        // Die Leiste mit den Stützpunkten darunter.
        let (strip, response) =
            ui.allocate_exact_size(egui::vec2(width, MARKER_HEIGHT), Sense::click_and_drag());
        let strip = inset(strip);
        let current = self.current();
        let near = |x: f32| nearest(&current, strip, x);
        if response.drag_started() {
            // Ein Ziehen beginnt erst, wenn sich die Maus ein Stück bewegt
            // hat. Deshalb zählt, wo die Taste gedrückt wurde, nicht wo die
            // Maus jetzt ist.
            let origin = ui.input(|i| i.pointer.press_origin());
            self.dragging = origin.and_then(|p| near(p.x));
            self.selected = self.dragging.or(self.selected);
        }
        if response.dragged()
            && let (Some(i), Some(p)) = (self.dragging, response.interact_pointer_pos())
        {
            self.bake();
            let i = self.base.move_stop(i, to_pos(strip, p.x));
            self.dragging = Some(i);
            self.selected = Some(i);
            changed = true;
        }
        if response.drag_stopped() {
            self.dragging = None;
        }
        if response.clicked() {
            self.selected = response.interact_pointer_pos().and_then(|p| near(p.x));
        }
        // Nach dem Ziehen neu holen, damit die Marken an der neuen Stelle stehen.
        paint_markers(ui, strip, &self.current(), self.selected);

        changed |= self.selected_stop(ui);
        changed |= self.tools(ui);
        changed |= self.sliders(ui);
        ui.small(format!(
            "{} Stützpunkte. Doppelklick in den Verlauf fügt einen hinzu, \
             ziehen verschiebt, Klick wählt aus.",
            self.base.stops().len()
        ));

        if changed {
            self.write(scene);
        }
        changed
    }

    /// Farbe, Position und „Entfernen“ für den gewählten Stützpunkt.
    fn selected_stop(&mut self, ui: &mut Ui) -> bool {
        let mut changed = false;
        let Some(i) = self.selected.filter(|&i| i < self.base.stops().len()) else {
            return false;
        };
        let stop = self.current().stops()[i];
        ui.horizontal(|ui| {
            // Die Palette enthält Werte, wie sie angezeigt werden (Gamma).
            // egui will lineare Werte; hin- und zurückrechnen.
            let mut rgb = stop.color.map(|c| ecolor::linear_from_gamma(c as f32));
            if ui.color_edit_button_rgb(&mut rgb).changed() {
                self.bake();
                let color = rgb.map(|c| f64::from(ecolor::gamma_from_linear(c)));
                self.base.set_color(i, color);
                changed = true;
            }
            let mut pos = stop.pos;
            ui.label("Position");
            if ui
                .add(
                    DragValue::new(&mut pos)
                        .range(0.0..=1.0)
                        .speed(0.002)
                        .fixed_decimals(3),
                )
                .changed()
            {
                self.bake();
                self.selected = Some(self.base.move_stop(i, pos));
                changed = true;
            }
            if self.base.stops().len() > 2 && ui.button("Entfernen").clicked() {
                self.bake();
                self.base.remove(i);
                self.selected = None;
                changed = true;
            }
        });
        changed
    }

    /// Vorlagen, Zufall, Umkehren.
    fn tools(&mut self, ui: &mut Ui) -> bool {
        let mut changed = false;
        ui.horizontal(|ui| {
            ComboBox::from_id_salt("palette-preset")
                .selected_text("Vorlage …")
                .show_ui(ui, |ui| {
                    for (name, gradient) in presets() {
                        if ui.button(name).clicked() {
                            self.base = gradient;
                            self.adjust = Adjust::default();
                            self.selected = None;
                            changed = true;
                        }
                    }
                });
            if ui.button("Zufall").clicked() {
                self.base = Gradient::random(&mut self.rng);
                self.adjust = Adjust::default();
                self.selected = None;
                changed = true;
            }
            if ui.button("Umkehren").clicked() {
                self.bake();
                self.base.reverse();
                self.selected = None;
                changed = true;
            }
        });
        changed
    }

    /// Farbton, Sättigung und Helligkeit für den ganzen Verlauf.
    fn sliders(&mut self, ui: &mut Ui) -> bool {
        let mut changed = false;
        egui::Grid::new("palette-adjust")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("Farbton °");
                // Im Regler Grad, intern Umdrehungen.
                let mut degrees = self.adjust.hue * 360.0;
                if ui.add(Slider::new(&mut degrees, -180.0..=180.0)).changed() {
                    self.adjust.hue = degrees / 360.0;
                    changed = true;
                }
                ui.end_row();
                ui.label("Sättigung");
                changed |= ui
                    .add(Slider::new(&mut self.adjust.saturation, 0.0..=2.0))
                    .changed();
                ui.end_row();
                ui.label("Helligkeit");
                changed |= ui
                    .add(Slider::new(&mut self.adjust.brightness, 0.0..=2.0))
                    .changed();
                ui.end_row();
            });
        changed
    }
}

fn inset(rect: egui::Rect) -> egui::Rect {
    rect.shrink2(egui::vec2(MARKER_HEIGHT * 0.5, 0.0))
}

/// Position 0 bis 1 aus einer x-Koordinate im Rechteck.
fn to_pos(rect: egui::Rect, x: f32) -> f64 {
    f64::from(((x - rect.left()) / rect.width()).clamp(0.0, 1.0))
}

/// x-Koordinate eines Stützpunkts.
fn to_x(rect: egui::Rect, pos: f64) -> f32 {
    rect.left() + pos as f32 * rect.width()
}

/// Der Stützpunkt, der `x` am nächsten liegt, falls nah genug.
fn nearest(gradient: &Gradient, rect: egui::Rect, x: f32) -> Option<usize> {
    gradient
        .stops()
        .iter()
        .enumerate()
        .map(|(i, s)| (i, (to_x(rect, s.pos) - x).abs()))
        .filter(|&(_, d)| d <= GRAB)
        // `min_by` mit `total_cmp`, weil f32 kein `Ord` hat.
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

fn color32(c: [f64; 3]) -> Color32 {
    let [r, g, b] = c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
    Color32::from_rgb(r, g, b)
}

/// Die Palette als Farbstreifen.
fn paint_palette(ui: &Ui, rect: egui::Rect, palette: &[[f64; 3]]) {
    let painter = ui.painter_at(rect);
    let n = palette.len().max(1);
    let w = rect.width() / n as f32;
    for (i, &c) in palette.iter().enumerate() {
        let x = rect.left() + i as f32 * w;
        // Etwas breiter als nötig, damit keine Lücken durch Rundung entstehen.
        let cell = egui::Rect::from_min_size(
            egui::pos2(x, rect.top()),
            egui::vec2(w + 1.0, rect.height()),
        );
        painter.rect_filled(cell, 0.0, color32(c));
    }
}

/// Ein Dreieck je Stützpunkt, in dessen Farbe; der gewählte hell umrandet.
fn paint_markers(ui: &Ui, rect: egui::Rect, gradient: &Gradient, selected: Option<usize>) {
    let painter = ui.painter_at(rect.expand2(egui::vec2(MARKER_HEIGHT * 0.5 + 2.0, 2.0)));
    for (i, s) in gradient.stops().iter().enumerate() {
        let x = to_x(rect, s.pos);
        let half = rect.height() * 0.5;
        let points = vec![
            egui::pos2(x, rect.top()),
            egui::pos2(x - half, rect.bottom()),
            egui::pos2(x + half, rect.bottom()),
        ];
        let outline = if Some(i) == selected {
            egui::Stroke::new(2.0, Color32::WHITE)
        } else {
            egui::Stroke::new(1.0, Color32::from_gray(110))
        };
        painter.add(egui::Shape::convex_polygon(
            points,
            color32(s.color),
            outline,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> Scene {
        serde_json::from_str(include_str!("../../../examples/sierpinski.json")).unwrap()
    }

    #[test]
    fn an_untouched_palette_stays_as_it_is() {
        let s = scene();
        let mut e = PaletteEditor::new();
        e.sync(&s.palette);
        // Nur ableiten, nicht schreiben: Die Szene bleibt bitgleich.
        assert_eq!(e.synced, s.palette);
        assert_eq!(e.base.stops().len(), 3);
    }

    #[test]
    fn sliders_do_not_add_up() {
        let mut s = scene();
        let mut e = PaletteEditor::new();
        e.sync(&s.palette);
        // Zweimal denselben Reglerwert setzen ergibt dasselbe wie einmal.
        e.adjust.hue = 0.25;
        e.write(&mut s);
        let once = s.palette.clone();
        e.adjust.hue = 0.25;
        e.write(&mut s);
        assert_eq!(s.palette, once);
    }

    #[test]
    fn a_change_from_outside_is_picked_up() {
        let mut s = scene();
        let mut e = PaletteEditor::new();
        e.sync(&s.palette);
        e.adjust.brightness = 0.5;
        // z. B. Rückgängig: Die Szene hat plötzlich eine andere Palette.
        s.palette = vec![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        e.sync(&s.palette);
        assert_eq!(e.adjust, Adjust::default());
        assert_eq!(e.base.stops().len(), 2);
    }

    #[test]
    fn baking_keeps_the_look() {
        let s = scene();
        let mut e = PaletteEditor::new();
        e.sync(&s.palette);
        e.adjust.saturation = 0.3;
        let before = e.current().sample(32);
        e.bake();
        assert_eq!(e.adjust, Adjust::default());
        assert_eq!(e.current().sample(32), before);
    }
}
