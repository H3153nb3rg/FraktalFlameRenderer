//! Die Bedienelemente für die Szene: Kamera, Tone Mapping, Filter,
//! Palette (in [`crate::palette_editor`]), Transformationen.
//!
//! egui ist ein „Immediate Mode“-GUI: Es gibt keine Widget-Objekte, die man
//! einmal anlegt. Stattdessen beschreibt man die Oberfläche bei *jedem*
//! Bild neu, z. B. `ui.add(Slider::new(&mut wert, 0.0..=1.0))`. Der Slider
//! verändert `wert` direkt und gibt eine `Response` zurück; `.changed()`
//! sagt, ob der Benutzer gerade etwas verstellt hat.
//!
//! Jede Funktion hier gibt `true` zurück, wenn sich die Szene geändert hat.
//! Dann rendert die Vorschau neu.

use eframe::egui::{self, ComboBox, DragValue, Grid, Slider, Ui};
use flame_core::scene::{Camera, Filter, ToneMap};
use flame_core::{Affine, Scene, Transform, Variation, WeightedVariation};

use crate::export::{PAPERS, pixels};
use crate::palette_editor::PaletteEditor;

/// Alle Bereiche untereinander.
pub fn scene_editor(ui: &mut Ui, scene: &mut Scene, palette: &mut PaletteEditor) -> bool {
    let mut changed = false;
    // `|=` heißt `changed = changed | …`; anders als `||` wird die rechte
    // Seite immer ausgewertet, sonst würden spätere Bereiche nicht gezeichnet.
    egui::CollapsingHeader::new("Format")
        .default_open(true)
        .show(ui, |ui| changed |= format(ui, &mut scene.size));
    egui::CollapsingHeader::new("Kamera")
        .default_open(true)
        .show(ui, |ui| changed |= camera(ui, &mut scene.camera));
    egui::CollapsingHeader::new("Tone Mapping")
        .default_open(true)
        .show(ui, |ui| changed |= tone_map(ui, &mut scene.tone_map));
    egui::CollapsingHeader::new("Filter").show(ui, |ui| changed |= filter(ui, &mut scene.filter));
    egui::CollapsingHeader::new("Palette").show(ui, |ui| changed |= palette.show(ui, scene));
    egui::CollapsingHeader::new(format!("Transformationen ({})", scene.transforms.len()))
        .default_open(true)
        .show(ui, |ui| changed |= transforms(ui, scene));
    changed
}

/// Bildgröße in Pixeln; bestimmt das Seitenverhältnis der Vorschau.
fn format(ui: &mut Ui, size: &mut Option<[u32; 2]>) -> bool {
    let mut changed = false;
    // `unwrap_or` liefert den Inhalt oder, bei `None`, den Ersatzwert.
    let [mut w, mut h] = size.unwrap_or([2000, 2000]);
    Grid::new("format").num_columns(2).show(ui, |ui| {
        ui.label("Breite px");
        changed |= ui.add(DragValue::new(&mut w).range(16..=100_000)).changed();
        ui.end_row();
        ui.label("Höhe px");
        changed |= ui.add(DragValue::new(&mut h).range(16..=100_000)).changed();
        ui.end_row();
    });
    ComboBox::from_id_salt("paper")
        .selected_text("Vorlage …")
        .show_ui(ui, |ui| {
            for paper in &PAPERS {
                let [pw, ph] = paper.mm.map(|mm| pixels(mm, 360.0));
                if ui.button(format!("{} hoch, 360 ppi", paper.name)).clicked() {
                    (w, h) = (pw, ph);
                    changed = true;
                }
                if ui.button(format!("{} quer, 360 ppi", paper.name)).clicked() {
                    (w, h) = (ph, pw);
                    changed = true;
                }
            }
            if ui.button("Quadrat").clicked() {
                (w, h) = (w.max(h), w.max(h));
                changed = true;
            }
            if ui.button("16:9 (3840 × 2160)").clicked() {
                (w, h) = (3840, 2160);
                changed = true;
            }
        });
    if changed {
        *size = Some([w, h]);
    }
    changed
}

fn camera(ui: &mut Ui, camera: &mut Camera) -> bool {
    let mut changed = false;
    Grid::new("camera").num_columns(2).show(ui, |ui| {
        ui.label("Mitte x");
        changed |= ui
            .add(DragValue::new(&mut camera.center.x).speed(0.01))
            .changed();
        ui.end_row();
        ui.label("Mitte y");
        changed |= ui
            .add(DragValue::new(&mut camera.center.y).speed(0.01))
            .changed();
        ui.end_row();
        ui.label("Breite");
        changed |= ui
            .add(
                DragValue::new(&mut camera.width)
                    .speed(0.01)
                    .range(1e-6..=1e6),
            )
            .changed();
        ui.end_row();
        ui.label("Drehung °");
        changed |= ui
            .add(Slider::new(&mut camera.rotation, -180.0..=180.0))
            .changed();
        ui.end_row();
    });
    ui.small("Im Bild: ziehen verschiebt, Mausrad zoomt.");
    changed
}

fn tone_map(ui: &mut Ui, tm: &mut ToneMap) -> bool {
    let mut changed = false;
    Grid::new("tone_map").num_columns(2).show(ui, |ui| {
        ui.label("Helligkeit");
        changed |= ui
            .add(Slider::new(&mut tm.brightness, 0.1..=50.0).logarithmic(true))
            .changed();
        ui.end_row();
        ui.label("Gamma");
        changed |= ui.add(Slider::new(&mut tm.gamma, 1.0..=8.0)).changed();
        ui.end_row();
        ui.label("Gamma-Schwelle");
        changed |= ui
            .add(Slider::new(&mut tm.gamma_threshold, 0.0..=0.2))
            .changed();
        ui.end_row();
        ui.label("Vibrancy");
        changed |= ui.add(Slider::new(&mut tm.vibrancy, 0.0..=1.0)).changed();
        ui.end_row();
        ui.label("Hintergrund");
        // Der Farbwähler arbeitet mit f32, die Szene mit f64: hin- und
        // zurückwandeln.
        let mut rgb = tm.background.map(|c| c as f32);
        if ui.color_edit_button_rgb(&mut rgb).changed() {
            tm.background = rgb.map(f64::from);
            changed = true;
        }
        ui.end_row();
    });
    changed
}

fn filter(ui: &mut Ui, f: &mut Filter) -> bool {
    let mut changed = false;
    Grid::new("filter").num_columns(2).show(ui, |ui| {
        ui.label("Rekonstruktion");
        changed |= ui
            .add(Slider::new(&mut f.spatial_radius, 0.0..=3.0))
            .changed();
        ui.end_row();
        ui.label("Dichteschätzung");
        if ui
            .add(Slider::new(&mut f.estimator_radius, 0.0..=20.0))
            .changed()
        {
            // Das Minimum darf nicht größer als der Radius sein.
            f.estimator_minimum = f.estimator_minimum.min(f.estimator_radius);
            changed = true;
        }
        ui.end_row();
        ui.label("Kurve");
        changed |= ui
            .add(Slider::new(&mut f.estimator_curve, 0.1..=1.0))
            .changed();
        ui.end_row();
    });
    changed
}

fn transforms(ui: &mut Ui, scene: &mut Scene) -> bool {
    let mut changed = false;
    let mut remove = None;
    let count = scene.transforms.len();
    for (i, t) in scene.transforms.iter_mut().enumerate() {
        // `push_id` gibt jedem Block eigene IDs; sonst hielte egui die
        // gleichnamigen Regler verschiedener Transformationen für dieselben.
        ui.push_id(i, |ui| {
            egui::CollapsingHeader::new(format!("Transformation {}", i + 1)).show(ui, |ui| {
                changed |= transform(ui, t);
                if count > 1 && ui.button("Entfernen").clicked() {
                    remove = Some(i);
                }
            });
        });
    }
    if let Some(i) = remove {
        scene.transforms.remove(i);
        // Xaos ist eine Matrix über alle Transformationen: Zeile und Spalte
        // der entfernten Transformation müssen mit weg.
        if let Some(xaos) = &mut scene.xaos {
            xaos.remove(i);
            xaos.iter_mut().for_each(|row| {
                row.remove(i);
            });
        }
        changed = true;
    }
    if ui.button("Transformation hinzufügen").clicked() {
        scene.transforms.push(new_transform());
        if let Some(xaos) = &mut scene.xaos {
            xaos.iter_mut().for_each(|row| row.push(1.0));
            xaos.push(vec![1.0; scene.transforms.len()]);
        }
        changed = true;
    }
    if let Some(t) = &mut scene.final_transform {
        egui::CollapsingHeader::new("Final Transform").show(ui, |ui| {
            ui.push_id("final", |ui| changed |= transform(ui, t));
        });
    }
    changed
}

fn new_transform() -> Transform {
    Transform {
        weight: 0.5,
        color: 0.5,
        color_speed: 0.5,
        opacity: 1.0,
        pre: Affine {
            a: 0.5,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 0.5,
            f: 0.0,
        },
        variations: vec![WeightedVariation::new(Variation::Linear, 1.0)],
        post: None,
    }
}

fn transform(ui: &mut Ui, t: &mut Transform) -> bool {
    let mut changed = false;
    Grid::new("weights").num_columns(2).show(ui, |ui| {
        ui.label("Gewicht");
        changed |= ui
            .add(DragValue::new(&mut t.weight).speed(0.01).range(0.0..=100.0))
            .changed();
        ui.end_row();
        ui.label("Farbe");
        changed |= ui.add(Slider::new(&mut t.color, 0.0..=1.0)).changed();
        ui.end_row();
        ui.label("Farbtempo");
        changed |= ui.add(Slider::new(&mut t.color_speed, 0.0..=1.0)).changed();
        ui.end_row();
        ui.label("Deckkraft");
        changed |= ui.add(Slider::new(&mut t.opacity, 0.0..=1.0)).changed();
        ui.end_row();
    });

    ui.label("Affin (vor den Variationen)");
    changed |= affine(ui, "pre", &mut t.pre);

    let mut has_post = t.post.is_some();
    if ui.checkbox(&mut has_post, "Post-Affin").changed() {
        t.post = has_post.then_some(Affine::IDENTITY);
        changed = true;
    }
    if let Some(post) = &mut t.post {
        changed |= affine(ui, "post", post);
    }

    ui.label("Variationen");
    let mut remove = None;
    for (k, v) in t.variations.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ComboBox::from_id_salt(("variation", k))
                .selected_text(v.kind.name())
                .show_ui(ui, |ui| {
                    for kind in Variation::ALL {
                        if ui
                            .selectable_value(&mut v.kind, kind, kind.name())
                            .changed()
                        {
                            // Neue Variation: Parameter auf ihre Standardwerte.
                            *v = WeightedVariation::new(kind, v.weight);
                            changed = true;
                        }
                    }
                });
            changed |= ui.add(DragValue::new(&mut v.weight).speed(0.01)).changed();
            if ui
                .small_button("x")
                .on_hover_text("Variation entfernen")
                .clicked()
            {
                remove = Some(k);
            }
        });
        // Eigene Parameter, eingerückt unter ihrer Variation. `zip` läuft
        // über Werte und Beschreibungen gleichzeitig und hört beim kürzeren
        // auf, also nach den Parametern, die die Variation wirklich hat.
        let params = v.kind.params();
        if !params.is_empty() {
            ui.indent(("params", k), |ui| {
                for (value, param) in v.params.iter_mut().zip(params) {
                    ui.horizontal(|ui| {
                        changed |= ui.add(DragValue::new(value).speed(0.01)).changed();
                        ui.label(param.name);
                    });
                }
            });
        }
    }
    if let Some(k) = remove {
        t.variations.remove(k);
        changed = true;
    }
    if ui.button("Variation hinzufügen").clicked() {
        t.variations
            .push(WeightedVariation::new(Variation::Linear, 0.5));
        changed = true;
    }
    changed
}

/// Die sechs Koeffizienten als 2×3-Gitter, wie sie in der Formel stehen:
/// `x' = a·x + b·y + c`, `y' = d·x + e·y + f`.
fn affine(ui: &mut Ui, id: &str, a: &mut Affine) -> bool {
    let mut changed = false;
    Grid::new(id).num_columns(3).show(ui, |ui| {
        for row in [
            [&mut a.a, &mut a.b, &mut a.c],
            [&mut a.d, &mut a.e, &mut a.f],
        ] {
            for v in row {
                changed |= ui.add(DragValue::new(v).speed(0.005)).changed();
            }
            ui.end_row();
        }
    });
    changed
}
