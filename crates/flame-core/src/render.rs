//! CPU-Referenz-Renderer: Chaos Game und Histogramm.
//!
//! Ablauf (nach „The Fractal Flame Algorithm“ und flam3 `rect.c`):
//!
//! 1. Ein zufälliger Startpunkt wird einige Iterationen „eingeschwungen“.
//! 2. In jeder Iteration wählt der [`Selector`] eine Transformation (mit Xaos
//!    abhängig von der vorherigen), der Punkt wird transformiert und seine
//!    Farbkoordinate wandert Richtung Farbe der Transformation.
//! 3. Optional wird der Final Transform angewendet (nur für die Ausgabe).
//! 4. Die Kamera rechnet Welt- in Pixelkoordinaten um, der Treffer landet im
//!    [`Histogram`].
//!
//! Parallelisierung: Jeder Worker-Thread hat ein eigenes Histogramm, am Ende
//! werden sie addiert. Das braucht pro Worker den vollen Speicher; deshalb
//! begrenzt [`RenderSettings::memory_budget`] die Zahl der Worker. Für große
//! Druckformate ist das der falsche Weg, dort übernimmt später die GPU.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::filter::{DensityKernels, SpatialFilter};
use crate::progress::{Counter, Progress, Stage};
use crate::rng::Rng;
use crate::scene::symmetry_transforms;
use crate::{Point, Scene, Transform};

/// Wie viele Iterationen ein neuer Punkt läuft, bevor er gezeichnet wird.
/// flam3 nutzt denselben Wert (`FUSE`).
const FUSE: u32 = 20;

/// In so viele Pakete mit eigenem Seed wird ein Render-Lauf geteilt.
const CHUNKS: u64 = 64;

/// Nach so vielen Iterationen meldet ein Worker seinen Fortschritt.
const PROGRESS_BLOCK: u64 = 1 << 20;

/// Punkte, die so weit draußen liegen, gelten als „entlaufen“ und werden neu
/// gestartet. Verhindert, dass NaN oder Unendlich die Kette vergiften.
const ESCAPE_RADIUS_SQR: f64 = 1e20;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderSettings {
    /// Ausgabegröße in Pixeln.
    pub width: u32,
    pub height: u32,
    /// Oversampling je Achse: 2 heißt 2×2 Histogramm-Zellen pro Ausgabepixel.
    pub oversample: u32,
    /// Iterationen pro Ausgabepixel („quality“ in flam3).
    pub quality: f64,
    /// Startwert der Zufallszahlen; gleicher Seed ergibt bei gleicher
    /// Thread-Zahl dasselbe Bild.
    pub seed: u64,
    /// Obergrenze für den Speicher aller Histogramme zusammen in Byte.
    pub memory_budget: u64,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            width: 800,
            height: 600,
            oversample: 2,
            quality: 100.0,
            seed: 1,
            memory_budget: 4 << 30, // 4 GiB
        }
    }
}

impl RenderSettings {
    pub fn total_iterations(&self) -> u64 {
        (self.quality * f64::from(self.width) * f64::from(self.height)) as u64
    }
}

/// Lage des Histogramms: Bild in Oversampling-Auflösung plus ein Rand
/// („gutter“) ringsum. Der Rand fängt Punkte knapp außerhalb des Bildes auf,
/// damit Dichteschätzung und Filter am Bildrand dieselben Daten sehen wie in
/// der Mitte. Ohne ihn würden die Ränder dunkler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// Ausgabegröße in Pixeln.
    pub width: usize,
    pub height: usize,
    pub oversample: usize,
    /// Breite des Randes in Histogramm-Zellen, auf jeder Seite.
    pub gutter: usize,
}

impl Geometry {
    /// Randbreite wie flam3: so viel, wie der breiteste Filter über den
    /// Bildrand hinausgreift.
    pub fn new(scene: &Scene, settings: &RenderSettings) -> Self {
        let os = settings.oversample as usize;
        let spatial = (SpatialFilter::size_for(scene.filter.spatial_radius, os) - os) / 2;
        let density = match DensityKernels::new(&scene.filter, os) {
            // `+ os - 1` für die Zählung der Nachbarschaft am Rand.
            Some(k) => k.max_half() + os - 1,
            None => 0,
        };
        Self {
            width: settings.width as usize,
            height: settings.height as usize,
            oversample: os,
            gutter: spatial.max(density),
        }
    }

    /// Größe des Histogramms in Zellen (Breite, Höhe).
    pub fn histogram_size(&self) -> (usize, usize) {
        (
            self.width * self.oversample + 2 * self.gutter,
            self.height * self.oversample + 2 * self.gutter,
        )
    }
}

/// Eine Histogrammzelle: Summe der Farben (R, G, B) und der Treffer (A),
/// jeweils mit der Deckkraft gewichtet.
pub type Cell = [f32; 4];

/// Das Histogramm in Oversampling-Auflösung, Zeile für Zeile gespeichert.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    pub width: usize,
    pub height: usize,
    pub cells: Vec<Cell>,
}

impl Histogram {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            cells: vec![[0.0; 4]; width * height],
        }
    }

    pub fn bytes(width: usize, height: usize) -> u64 {
        (width * height * std::mem::size_of::<Cell>()) as u64
    }

    /// Addiert ein zweites Histogramm gleicher Größe.
    pub fn add(&mut self, other: &Histogram) {
        assert_eq!((self.width, self.height), (other.width, other.height));
        // `zip` läuft über beide Vektoren gleichzeitig.
        for (a, b) in self.cells.iter_mut().zip(&other.cells) {
            for k in 0..4 {
                a[k] += b[k];
            }
        }
    }

    /// Summe aller Treffer (Kanal A), z. B. für Tests.
    pub fn total_hits(&self) -> f64 {
        self.cells.iter().map(|c| f64::from(c[3])).sum()
    }
}

/// Ergebnis eines Render-Laufs.
#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub histogram: Histogram,
    pub geometry: Geometry,
    pub iterations: u64,
    /// Neu gestartete Punkte, weil sie entlaufen oder ungültig waren.
    pub restarts: u64,
    /// Anzahl paralleler Worker, die tatsächlich benutzt wurden.
    pub workers: usize,
}

/// Rendert das Histogramm einer Szene. Die Szene sollte vorher mit
/// [`Scene::validate`] geprüft sein.
pub fn render(scene: &Scene, settings: &RenderSettings) -> RenderOutput {
    render_with_progress(scene, settings, &())
}

/// Wie [`render`], meldet aber laufend den Fortschritt.
///
/// `&dyn Progress` ist ein Verweis auf „irgendetwas, das Progress kann“.
/// Welcher Typ genau, entscheidet sich erst zur Laufzeit (`dyn` = dynamisch).
///
/// Meldet `progress` einen Abbruch, kommt ein unvollständiges Histogramm
/// zurück; `iterations` sagt dann, wie viele Iterationen drin sind.
pub fn render_with_progress(
    scene: &Scene,
    settings: &RenderSettings,
    progress: &dyn Progress,
) -> RenderOutput {
    let part = render_part(scene, settings, 0, settings.total_iterations(), progress);
    RenderOutput {
        histogram: part.histogram,
        geometry: Geometry::new(scene, settings),
        iterations: part.iterations,
        restarts: part.restarts,
        workers: part.workers,
    }
}

/// Rendert ein Bild aus mehreren Szenen in *ein* Histogramm, z. B. die
/// Zeitpunkte einer Bewegungsunschärfe
/// ([`crate::animation::Sequence::blurred`]).
///
/// Die Iterationen des Bildes werden gleichmäßig auf die Szenen verteilt:
/// Szene k rechnet den k-ten Abschnitt. Zusammen sind es genau so viele wie
/// bei [`render`], das Bild wird also nicht heller und dauert nicht länger.
/// Weil jeder Abschnitt über [`segment_seed`] eigene Zufallszahlen hat,
/// zählt kein Punkt doppelt.
///
/// Alle Szenen müssen dasselbe Histogramm ergeben, also denselben Filter
/// haben. Getönt wird danach mit der Szene des Bildes selbst.
pub fn render_blurred(
    scenes: &[Scene],
    settings: &RenderSettings,
    progress: &dyn Progress,
) -> RenderOutput {
    assert!(!scenes.is_empty(), "mindestens eine Szene");
    let geometry = Geometry::new(&scenes[0], settings);
    let total = settings.total_iterations();
    let n = scenes.len() as u64;
    let (hw, hh) = geometry.histogram_size();
    let mut out = RenderOutput {
        histogram: Histogram::new(hw, hh),
        geometry,
        iterations: 0,
        restarts: 0,
        workers: 0,
    };
    // `enumerate` liefert zu jedem Element seine Nummer k.
    for (k, scene) in scenes.iter().enumerate() {
        assert_eq!(
            Geometry::new(scene, settings),
            geometry,
            "alle Szenen brauchen denselben Filter"
        );
        let k = k as u64;
        let part = render_part(
            scene,
            settings,
            total * k / n,
            total * (k + 1) / n,
            progress,
        );
        out.histogram.add(&part.histogram);
        out.iterations += part.iterations;
        out.restarts += part.restarts;
        out.workers = out.workers.max(part.workers);
        if progress.cancelled() {
            break;
        }
    }
    out
}

/// Punkte des Attraktors in Weltkoordinaten (nach dem Final Transform),
/// ohne Kamera und Histogramm. Dient z. B. dazu, die Kamera auf ein neu
/// erzeugtes Fraktal auszurichten ([`crate::genome`]).
pub fn sample_points(scene: &Scene, count: usize, seed: u64) -> Vec<Point> {
    // Die Kamera ist hier egal, `Plan` braucht aber eine Geometrie.
    let geometry = Geometry::new(
        scene,
        &RenderSettings {
            width: 1,
            height: 1,
            ..RenderSettings::default()
        },
    );
    let plan = Plan::new(scene, &geometry);
    let mut rng = Rng::new(seed);
    let mut state = plan.fresh_state(&mut rng);
    let mut points = Vec::with_capacity(count);
    // Höchstens 4 × so viele Schritte, damit eine Szene, deren Punkte
    // ständig entlaufen, nicht ewig rechnet.
    for _ in 0..count * 4 {
        if points.len() == count {
            break;
        }
        let i = plan.selector.pick(state.last, &mut rng);
        state.p = plan.transform(i).apply(state.p, &mut rng);
        state.last = Some(i);
        if !state.p.is_finite() || state.p.norm_sqr() > ESCAPE_RADIUS_SQR {
            state = plan.fresh_state(&mut rng);
            continue;
        }
        let p = plan
            .final_transform
            .map_or(state.p, |f| f.apply(state.p, &mut rng));
        if p.is_finite() {
            points.push(p);
        }
    }
    points
}

/// Ergebnis von [`render_part`].
pub struct Part {
    pub histogram: Histogram,
    /// Tatsächlich gerechnete Iterationen (weniger, wenn abgebrochen).
    pub iterations: u64,
    pub restarts: u64,
    pub workers: usize,
}

/// Startwert für ein Teilstück, das nach `done` Iterationen beginnt.
///
/// Wird ein Render fortgesetzt, darf er nicht dieselben Zufallszahlen wie
/// beim ersten Mal benutzen, sonst würden dieselben Punkte doppelt gezählt.
/// Für `done = 0` bleibt der Seed unverändert, damit ein Render in einem
/// Stück genau dieselben Bilder liefert wie bisher.
pub fn segment_seed(seed: u64, done: u64) -> u64 {
    if done == 0 {
        seed
    } else {
        seed ^ done.wrapping_mul(0xD1B5_4A32_D192_ED03).rotate_left(29)
    }
}

/// Rechnet die Iterationen `done..until` eines Renders in ein neues
/// Histogramm. So lässt sich ein langer Render in Stücken rechnen,
/// unterbrechen und fortsetzen (siehe [`crate::checkpoint`]).
pub fn render_part(
    scene: &Scene,
    settings: &RenderSettings,
    done: u64,
    until: u64,
    progress: &dyn Progress,
) -> Part {
    let geometry = Geometry::new(scene, settings);
    let (hw, hh) = geometry.histogram_size();
    let workers = worker_count(settings, hw, hh);
    let count = until.saturating_sub(done);
    let seed = segment_seed(settings.seed, done);

    // Die Arbeit wird in eine feste Zahl von Paketen geteilt, jedes mit
    // eigenem Seed. Welcher Worker welches Paket rechnet, ändert am Bild
    // fast nichts (nur die Reihenfolge beim Addieren). So ergibt derselbe
    // Seed auf jedem Rechner dieselben Punktfolgen, egal wie viele Kerne er hat.
    let chunks = CHUNKS.min(count.max(1));
    let per_chunk = count / chunks;
    let remainder = count % chunks;

    let plan = Plan::new(scene, &geometry);
    let counter = Counter::starting_at(
        progress,
        Stage::ChaosGame,
        done,
        settings.total_iterations(),
    );

    // `into_par_iter` verteilt die Worker-Nummern auf die Threads von rayon.
    // Worker w rechnet die Pakete w, w + workers, w + 2·workers, … in sein
    // eigenes Histogramm. `collect` sammelt die Histogramme in fester Reihenfolge.
    let parts: Vec<(Histogram, u64, u64)> = (0..workers)
        .into_par_iter()
        .map(|w| {
            let mut hist = Histogram::new(hw, hh);
            let mut restarts = 0;
            let mut iterations = 0;
            // `step_by` nimmt nur jedes `workers`-te Element.
            for chunk in (w as u64..chunks).step_by(workers) {
                if counter.cancelled() {
                    break;
                }
                let n = per_chunk + u64::from(chunk < remainder);
                let chunk_seed = seed ^ (chunk + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let (r, i) = plan.run(n, chunk_seed, &mut hist, &counter);
                restarts += r;
                iterations += i;
            }
            (hist, restarts, iterations)
        })
        .collect();

    let mut parts = parts.into_iter();
    let (mut histogram, mut restarts, mut iterations) =
        parts.next().expect("mindestens ein Worker");
    for (h, r, i) in parts {
        histogram.add(&h);
        restarts += r;
        iterations += i;
    }

    Part {
        histogram,
        iterations,
        restarts,
        workers,
    }
}

fn worker_count(settings: &RenderSettings, hw: usize, hh: usize) -> usize {
    let by_memory = (settings.memory_budget / Histogram::bytes(hw, hh).max(1)) as usize;
    rayon::current_num_threads().min(by_memory).max(1)
}

/// Alles, was pro Render-Lauf einmal vorberechnet wird und dann von allen
/// Workern nur gelesen wird.
struct Plan<'a> {
    /// Normale Transformationen, danach die aus der Symmetrie.
    transforms: Vec<&'a Transform>,
    symmetry: Vec<Transform>,
    final_transform: Option<&'a Transform>,
    selector: Selector,
    palette: &'a [[f64; 3]],
    camera: CameraMap,
}

impl<'a> Plan<'a> {
    fn new(scene: &'a Scene, geometry: &Geometry) -> Self {
        let symmetry = symmetry_transforms(scene.symmetry);
        Self {
            transforms: scene.transforms.iter().collect(),
            selector: Selector::new(scene, symmetry.len()),
            symmetry,
            final_transform: scene.final_transform.as_ref(),
            palette: &scene.palette,
            camera: CameraMap::new(scene, geometry),
        }
    }

    fn transform(&self, index: usize) -> &Transform {
        match self.transforms.get(index) {
            Some(t) => t,
            None => &self.symmetry[index - self.transforms.len()],
        }
    }

    /// Ein Paket: `iterations` Schritte des Chaos Game in das Histogramm des
    /// Workers. Gibt die Zahl der Neustarts und der tatsächlich gerechneten
    /// Iterationen zurück (weniger bei Abbruch).
    fn run(
        &self,
        iterations: u64,
        seed: u64,
        hist: &mut Histogram,
        counter: &Counter,
    ) -> (u64, u64) {
        let mut rng = Rng::new(seed);
        let mut restarts = 0;

        let mut state = self.fresh_state(&mut rng);
        // In Blöcken rechnen und nach jedem Block den Fortschritt melden.
        // Eine Meldung pro Iteration wäre viel zu teuer.
        let mut left = iterations;
        while left > 0 {
            // Zwischen zwei Blöcken nachsehen, ob abgebrochen werden soll.
            if counter.cancelled() {
                break;
            }
            let block = left.min(PROGRESS_BLOCK);
            left -= block;
            restarts += self.run_block(block, &mut state, &mut rng, hist);
            counter.add(block);
        }
        (restarts, iterations - left)
    }

    /// `iterations` Schritte ab `state`; `&mut` erlaubt, den Zustand für den
    /// nächsten Block fortzuschreiben.
    fn run_block(
        &self,
        iterations: u64,
        state: &mut ChainState,
        rng: &mut Rng,
        hist: &mut Histogram,
    ) -> u64 {
        let mut restarts = 0;
        for _ in 0..iterations {
            let i = self.selector.pick(state.last, rng);
            let t = self.transform(i);
            state.p = t.apply(state.p, rng);
            state.color = mix(state.color, t.color, t.color_speed);
            state.last = Some(i);

            if !state.p.is_finite() || state.p.norm_sqr() > ESCAPE_RADIUS_SQR {
                restarts += 1;
                *state = self.fresh_state(rng);
                continue;
            }
            if t.opacity <= 0.0 {
                continue;
            }

            // Der Final Transform wirkt nur auf die Ausgabe, nicht auf die Kette.
            let (p, color, opacity) = match self.final_transform {
                Some(f) => (
                    f.apply(state.p, rng),
                    mix(state.color, f.color, f.color_speed),
                    t.opacity * f.opacity,
                ),
                None => (state.p, state.color, t.opacity),
            };

            if let Some(index) = self.camera.cell_index(p) {
                let rgb = palette_lookup(self.palette, color);
                let w = opacity as f32;
                let cell = &mut hist.cells[index];
                cell[0] += rgb[0] as f32 * w;
                cell[1] += rgb[1] as f32 * w;
                cell[2] += rgb[2] as f32 * w;
                cell[3] += w;
            }
        }
        restarts
    }

    /// Neuer Zufallspunkt in [-1, 1]², eingeschwungen über [`FUSE`] Schritte.
    fn fresh_state(&self, rng: &mut Rng) -> ChainState {
        let mut s = ChainState {
            p: Point::new(rng.next_signed(), rng.next_signed()),
            color: rng.next_f64(),
            last: None,
        };
        for _ in 0..FUSE {
            let i = self.selector.pick(s.last, rng);
            let t = self.transform(i);
            s.p = t.apply(s.p, rng);
            s.color = mix(s.color, t.color, t.color_speed);
            s.last = Some(i);
            if !s.p.is_finite() || s.p.norm_sqr() > ESCAPE_RADIUS_SQR {
                s.p = Point::new(rng.next_signed(), rng.next_signed());
            }
        }
        s
    }
}

/// Zustand einer Iterationskette.
struct ChainState {
    p: Point,
    color: f64,
    /// Zuletzt angewendete Transformation (für Xaos).
    last: Option<usize>,
}

/// Farbkoordinate Richtung Ziel verschieben (flam3: `s·color + (1-s)·c`).
fn mix(current: f64, target: f64, speed: f64) -> f64 {
    current * (1.0 - speed) + target * speed
}

/// Palettenfarbe zur Farbkoordinate c ∈ [0, 1]; wie flam3 ohne Interpolation.
fn palette_lookup(palette: &[[f64; 3]], c: f64) -> [f64; 3] {
    let last = palette.len() - 1;
    let i = (c.clamp(0.0, 1.0) * palette.len() as f64) as usize;
    palette[i.min(last)]
}

/// Wählt die nächste Transformation nach Gewicht, mit Xaos je nach Vorgänger.
///
/// Gespeichert werden kumulierte Gewichte: Für die Gewichte 1, 3, 2 sind das
/// 1, 4, 6. Eine Zufallszahl r ∈ [0, 6) fällt dann per binärer Suche in genau
/// einen Abschnitt.
pub struct Selector {
    /// Tabelle ohne Vorgänger (Start der Kette).
    base: Vec<f64>,
    /// Eine Tabelle je Vorgänger, nur wenn die Szene Xaos hat.
    by_previous: Option<Vec<Vec<f64>>>,
}

impl Selector {
    pub fn new(scene: &Scene, extra_symmetry: usize) -> Self {
        let n = scene.transforms.len();
        // Symmetrie-Transformationen haben Gewicht 1 und Xaos-Faktor 1.
        let weights: Vec<f64> = scene
            .transforms
            .iter()
            .map(|t| t.weight)
            .chain(std::iter::repeat_n(1.0, extra_symmetry))
            .collect();

        let by_previous = scene.xaos.as_ref().map(|xaos| {
            (0..weights.len())
                .map(|from| {
                    let row: Vec<f64> = weights
                        .iter()
                        .enumerate()
                        .map(|(to, w)| {
                            let factor = if from < n && to < n {
                                xaos[from][to]
                            } else {
                                1.0
                            };
                            w * factor
                        })
                        .collect();
                    // Eine Zeile nur aus Nullen würde die Kette anhalten;
                    // dann gelten wie am Start die normalen Gewichte.
                    if row.iter().sum::<f64>() > 0.0 {
                        cumulative(&row)
                    } else {
                        cumulative(&weights)
                    }
                })
                .collect()
        });

        Self {
            base: cumulative(&weights),
            by_previous,
        }
    }

    /// Die kumulierten Tabellen: zuerst die ohne Vorgänger, dann eine je
    /// Vorgänger (ohne Xaos alle gleich). Die GPU bekommt sie so als Liste.
    pub fn tables(&self) -> Vec<&[f64]> {
        let n = self.base.len();
        let mut out = vec![self.base.as_slice()];
        for i in 0..n {
            out.push(match &self.by_previous {
                Some(rows) => rows[i].as_slice(),
                None => self.base.as_slice(),
            });
        }
        out
    }

    fn pick(&self, previous: Option<usize>, rng: &mut Rng) -> usize {
        let table = match (previous, &self.by_previous) {
            (Some(p), Some(rows)) => &rows[p],
            _ => &self.base,
        };
        let total = *table.last().expect("mindestens eine Transformation");
        let r = rng.next_f64() * total;
        // Erste Stelle, an der die kumulierte Summe größer als r ist.
        table.partition_point(|&c| c <= r).min(table.len() - 1)
    }
}

fn cumulative(weights: &[f64]) -> Vec<f64> {
    // `scan` ist wie `fold`, gibt aber jeden Zwischenstand aus.
    weights
        .iter()
        .scan(0.0, |sum, w| {
            *sum += w;
            Some(*sum)
        })
        .collect()
}

/// Rechnet Weltkoordinaten in Histogramm-Zellen um, wie flam3: Drehung um die
/// Bildmitte gegen den Uhrzeigersinn, y wächst nach unten (Bildzeilen).
pub struct CameraMap {
    pub center: Point,
    pub cos: f64,
    pub sin: f64,
    /// Linke obere Ecke in Weltkoordinaten (nach der Drehung).
    pub corner: Point,
    /// Histogramm-Zellen pro Welteinheit.
    pub cells_per_unit: f64,
    pub width: usize,
    pub height: usize,
}

impl CameraMap {
    pub fn new(scene: &Scene, geometry: &Geometry) -> Self {
        let (width, height) = geometry.histogram_size();
        // Maßstab aus der Bildbreite ohne Rand; der Rand liegt außerhalb.
        let cells_per_unit = (geometry.width * geometry.oversample) as f64 / scene.camera.width;
        let center = scene.camera.center;
        let (sin, cos) = scene.camera.rotation.to_radians().sin_cos();
        Self {
            center,
            cos,
            sin,
            corner: Point::new(
                center.x - width as f64 / cells_per_unit / 2.0,
                center.y - height as f64 / cells_per_unit / 2.0,
            ),
            cells_per_unit,
            width,
            height,
        }
    }

    pub fn cell_index(&self, p: Point) -> Option<usize> {
        let dx = p.x - self.center.x;
        let dy = p.y - self.center.y;
        let x = dx * self.cos - dy * self.sin + self.center.x;
        let y = dx * self.sin + dy * self.cos + self.center.y;
        let col = ((x - self.corner.x) * self.cells_per_unit).floor();
        let row = ((y - self.corner.y) * self.cells_per_unit).floor();
        // Negative Werte und NaN fallen hier heraus, bevor wir nach usize wandeln.
        if col >= 0.0 && row >= 0.0 && col < self.width as f64 && row < self.height as f64 {
            Some(row as usize * self.width + col as usize)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sierpinski() -> Scene {
        serde_json::from_str(include_str!("../../../examples/sierpinski.json")).unwrap()
    }

    /// Ohne Filter, damit das Histogramm keinen Rand hat und Zellen leicht
    /// nachzurechnen sind.
    fn unfiltered(mut scene: Scene) -> Scene {
        scene.filter.spatial_radius = 0.0;
        scene.filter.estimator_radius = 0.0;
        scene
    }

    fn small() -> RenderSettings {
        RenderSettings {
            width: 64,
            height: 64,
            oversample: 1,
            quality: 20.0,
            ..RenderSettings::default()
        }
    }

    #[test]
    fn blur_splits_the_iterations() {
        let scene = sierpinski();
        let settings = small();
        // Eine einzige Szene: genau dasselbe wie ein normaler Render.
        let plain = render(&scene, &settings);
        let once = render_blurred(std::slice::from_ref(&scene), &settings, &());
        assert_eq!(once.histogram, plain.histogram);

        // Drei Szenen: zusammen genau so viele Iterationen, alle im Bild.
        let moved = crate::animation::rotated(&scene, 0.3);
        let three = render_blurred(&[scene.clone(), moved.clone(), scene], &settings, &());
        assert_eq!(three.iterations, settings.total_iterations());
        assert_eq!(three.histogram.total_hits() as u64, three.iterations);
        assert_ne!(three.histogram, plain.histogram);
    }

    #[test]
    fn every_iteration_hits_for_sierpinski() {
        // Das Dreieck liegt ganz im Bild, also landet jeder Punkt im Histogramm.
        let out = render(&sierpinski(), &small());
        assert_eq!(out.restarts, 0);
        assert_eq!(out.histogram.total_hits() as u64, out.iterations);
    }

    #[test]
    fn progress_counts_every_iteration() {
        use std::sync::atomic::{AtomicU64, Ordering};
        // Mehr als ein PROGRESS_BLOCK pro Paket, damit auch Zwischenstände kommen.
        let settings = RenderSettings {
            quality: 20_000.0,
            ..small()
        };
        let calls = AtomicU64::new(0);
        let last = AtomicU64::new(0);
        let progress = |stage: Stage, done: u64, total: u64| {
            assert_eq!(stage, Stage::ChaosGame);
            assert_eq!(total, settings.total_iterations());
            calls.fetch_add(1, Ordering::Relaxed);
            last.fetch_max(done, Ordering::Relaxed);
        };
        render_with_progress(&sierpinski(), &settings, &progress);
        assert_eq!(last.into_inner(), settings.total_iterations());
        assert!(calls.into_inner() > CHUNKS);
    }

    #[test]
    fn same_seed_same_histogram() {
        let a = render(&sierpinski(), &small());
        let b = render(&sierpinski(), &small());
        assert_eq!(a.histogram, b.histogram);
    }

    #[test]
    fn thread_count_does_not_change_the_image() {
        // Eigene Thread-Pools mit 1 und 3 Threads; `install` führt die
        // Closure darin aus, so dass `render` nur so viele Threads sieht.
        let with_threads = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| render(&sierpinski(), &small()))
        };
        let (a, b) = (with_threads(1), with_threads(3));
        assert_eq!((a.workers, b.workers), (1, 3));
        for (ca, cb) in a.histogram.cells.iter().zip(&b.histogram.cells) {
            // Treffer sind ganze Zahlen, die Summe ist exakt; Farben können
            // sich in der letzten Stelle unterscheiden (Reihenfolge der Addition).
            assert_eq!(ca[3], cb[3]);
            for k in 0..3 {
                assert!((ca[k] - cb[k]).abs() <= 1e-4 * ca[3].max(1.0));
            }
        }
    }

    #[test]
    fn upper_right_half_stays_empty() {
        // Das Sierpinski-Dreieck mit Ecken (0,0), (1,0), (0,1) liegt unterhalb
        // der Diagonale x + y = 1. Zellen klar darüber bleiben leer.
        let scene = unfiltered(sierpinski());
        let out = render(&scene, &small());
        let map = CameraMap::new(&scene, &out.geometry);
        let empty = map.cell_index(Point::new(0.9, 0.9)).unwrap();
        let full = map.cell_index(Point::new(0.02, 0.02)).unwrap();
        assert_eq!(out.histogram.cells[empty][3], 0.0);
        assert!(out.histogram.cells[full][3] > 0.0);
    }

    #[test]
    fn gutter_surrounds_the_image() {
        let scene = sierpinski(); // Standardfilter: Radius 9, os 1
        let g = Geometry::new(&scene, &small());
        assert_eq!(g.gutter, 9);
        assert_eq!(g.histogram_size(), (64 + 18, 64 + 18));
        // Die Bildmitte bleibt die Mitte des Histogramms.
        let map = CameraMap::new(&scene, &g);
        let i = map.cell_index(scene.camera.center).unwrap();
        assert_eq!((i % 82, i / 82), (41, 41));
    }

    #[test]
    fn xaos_zero_blocks_transition() {
        // Xaos verbietet 0 → 0 und 1 → 1, also wechseln sich die beiden
        // Transformationen ab. Mit Selector direkt geprüft.
        let mut scene = sierpinski();
        scene.transforms.truncate(2);
        scene.xaos = Some(vec![vec![0.0, 1.0], vec![1.0, 0.0]]);
        let selector = Selector::new(&scene, 0);
        let mut rng = Rng::new(3);
        for _ in 0..1000 {
            assert_eq!(selector.pick(Some(0), &mut rng), 1);
            assert_eq!(selector.pick(Some(1), &mut rng), 0);
        }
    }

    #[test]
    fn selector_follows_weights() {
        let mut scene = sierpinski();
        scene.transforms[0].weight = 3.0; // 3 : 1 : 1
        let selector = Selector::new(&scene, 0);
        let mut rng = Rng::new(9);
        let n = 50_000;
        let first = (0..n)
            .filter(|_| selector.pick(None, &mut rng) == 0)
            .count();
        let share = first as f64 / f64::from(n);
        assert!((share - 0.6).abs() < 0.02, "Anteil {share}");
    }

    #[test]
    fn camera_rotation_is_counter_clockwise() {
        let mut scene = unfiltered(sierpinski());
        scene.camera.center = Point::ORIGIN;
        scene.camera.width = 2.0;
        scene.camera.rotation = 90.0;
        let settings = RenderSettings {
            width: 100,
            height: 100,
            oversample: 1,
            ..RenderSettings::default()
        };
        let map = CameraMap::new(&scene, &Geometry::new(&scene, &settings));
        // (0.5, 0) wird um 90° zu (0, 0.5) gedreht: Spalte Mitte, Zeile unten.
        let i = map.cell_index(Point::new(0.5, 0.0)).unwrap();
        assert_eq!((i % 100, i / 100), (50, 75));
    }
}
