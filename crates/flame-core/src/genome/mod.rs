//! Genome: neue Flames erzeugen, abwandeln und kreuzen, ähnlich wie
//! `flam3-genome`.
//!
//! Die Szene ist hier das „Erbgut“ (Genom) eines Bildes. Drei Wege führen
//! zu neuen Bildern:
//!
//! - [`random`]: eine ganz neue Szene aus Zufallszahlen,
//! - [`mutate`]: die aktuelle Szene an einer Stelle verändern,
//! - [`crossover`]: zwei Szenen zu einem „Kind“ mischen.
//!
//! Dreierlei sorgt dafür, dass dabei möglichst oft etwas Schönes
//! herauskommt:
//!
//! 1. Gewürfelt wird nicht blind, sondern mit Erfahrungswerten: welche
//!    Variationen, welche Parameter, welche Affinen (Modul [`taste`]).
//! 2. [`score`] rendert jede Kandidatin winzig klein und misst sie. Zuerst,
//!    ob sie überhaupt taugt (nicht nur ein Punkt, kein Nebel, nicht neben
//!    dem Bild). Unter den tauglichen gewinnt die mit dem höchsten
//!    [`Score::appeal`]: Kontrast, Detail auf zwei Größen, Farbvielfalt und
//!    ein Schwerpunkt. Ein Maß für „schön“ ist das nicht, aber es sortiert
//!    Langweiliges zuverlässig nach hinten.
//!
//! 3. Was im Editor gewählt wird, lernt [`learn::Preferences`] mit. Die
//!    Varianten `random_biased` und `mutate_biased` würfeln danach,
//!    begrenzt und mit Platz für Neuland.
//!
//! Alle Funktionen nehmen den Zufallsgenerator als `&mut Rng`. Gleicher Seed
//! heißt gleiches Ergebnis, das macht die Tests reproduzierbar.

use crate::palette::{Gradient, PALETTE_SIZE};
use crate::render::{RenderSettings, render, sample_points};
use crate::rng::Rng;
use crate::scene::{Camera, FORMAT_VERSION, Filter, ToneMap};
use crate::{Affine, Point, Scene, Transform, WeightedVariation};

pub mod learn;
pub mod taste;

use learn::Bias;

/// So viele Kandidatinnen werden höchstens ausprobiert.
pub const TRIES: usize = 30;

/// Unter so vielen tauglichen Kandidatinnen wird die reizvollste gewählt.
/// Mehr wäre gründlicher, kostet aber Zeit: Jede Kandidatin wird einmal
/// klein gerendert.
const CHOOSE_FROM: usize = 4;

/// Höchstens so viele Transformationen erzeugt [`mutate`].
const MAX_TRANSFORMS: usize = 6;

/// Breiter (in Welteinheiten) darf ein Fraktal nicht sein. Zufällige
/// Affinen mit Werten in [-1, 1] ergeben Bilder der Größe 1 bis 10. Ist es
/// viel größer, laufen die Punkte auseinander statt einen Attraktor zu
/// bilden; das Bild wäre fast schwarz, weil sich die Treffer auf eine
/// riesige Fläche verteilen.
const MAX_WIDTH: f64 = 100.0;

/// Symmetrien, aus denen gewürfelt wird (siehe [`Scene::symmetry`]).
const SYMMETRIES: [i32; 7] = [2, 3, 4, 5, 6, -2, -3];

/// Wie brauchbar ein Bild ist, gemessen an einer kleinen Vorschau.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Score {
    /// Anteil der Pixel, die mindestens einmal getroffen werden (0 bis 1).
    pub coverage: f64,
    /// Anteil der Punkte, die im Bild landen und nicht daneben.
    pub inside: f64,
    /// Wie stark sich benachbarte Pixel unterscheiden, im Verhältnis zur
    /// Helligkeit (auf der logarithmischen Skala, wie beim Tone Mapping).
    /// Feine Linien und Kanten ergeben hohe Werte; weicher Nebel ohne
    /// Zeichnung liegt um 0,03.
    pub structure: f64,
    /// Abstand zwischen dunklen und hellen Stellen: helles 90-%-Quantil
    /// minus dunkles 10-%-Quantil der Helligkeit, 0 bis 1.
    pub contrast: f64,
    /// Wie [`structure`](Self::structure), aber auf einem halb so großen
    /// Bild. Fraktale haben Zeichnung auf allen Größen; Rauschen nur im
    /// Kleinen, es verschwindet beim Verkleinern.
    pub coarse_structure: f64,
    /// Wie viele verschiedene Farbtöne vorkommen, 0 (einfarbig) bis 1.
    pub colorfulness: f64,
    /// Anteil der Helligkeit in den hellsten 25 % der Pixel. Gleichmäßiger
    /// Nebel liegt nahe 0,25, ein Bild mit klarem Schwerpunkt deutlich
    /// darüber.
    pub focus: f64,
}

impl Score {
    /// Weniger: nur ein Punkt oder eine dünne Linie.
    const MIN_COVERAGE: f64 = 0.05;
    /// Weniger: Nebel ohne Zeichnung. Viele gute Flames füllen das ganze
    /// Bild, aber mit feinen Linien; deshalb zählt nicht die Bedeckung,
    /// sondern die Struktur.
    const MIN_STRUCTURE: f64 = 0.04;
    /// Weniger: Das Fraktal liegt überwiegend außerhalb der Kamera.
    const MIN_INSIDE: f64 = 0.3;

    /// 0 heißt brauchbar; je größer, desto weiter daneben.
    pub fn badness(&self) -> f64 {
        let thin = (Self::MIN_COVERAGE - self.coverage).max(0.0);
        let mush = (Self::MIN_STRUCTURE - self.structure).max(0.0);
        let outside = (Self::MIN_INSIDE - self.inside).max(0.0);
        thin + mush + outside
    }

    pub fn is_good(&self) -> bool {
        self.badness() == 0.0
    }

    /// Wie reizvoll das Bild vermutlich ist, 0 bis 1. Nur zum Vergleich
    /// tauglicher Kandidatinnen untereinander gedacht.
    pub fn appeal(&self) -> f64 {
        // Jeder Teil wird auf 0 bis 1 gebracht. `clamp` begrenzt auf einen
        // Bereich.
        let detail = (self.structure.min(self.coarse_structure) / 0.15).clamp(0.0, 1.0);
        // Schwerpunkt: ab 0,6 voll. Über 0,9 steckt fast alles in wenigen
        // Pixeln, das Bild ist eher karg; dann wieder etwas weniger.
        let focus = ((self.focus - 0.3) / 0.3).clamp(0.0, 1.0)
            - 0.5 * ((self.focus - 0.9) / 0.1).clamp(0.0, 1.0);
        // Farbe zählt halb: Auch einfarbige Flames können schön sein.
        (self.contrast + detail + focus + 0.5 * self.colorfulness) / 3.5
    }
}

/// Rendert die Szene sehr klein (64 Pixel breit, ohne Filter) und misst, wie
/// viel vom Bild sie bedeckt und wie viel Zeichnung es hat.
pub fn score(scene: &Scene) -> Score {
    let mut probe = scene.clone();
    // Ohne Filter gibt es keinen Rand im Histogramm, und ein getroffenes
    // Pixel ist wirklich ein getroffenes Pixel (nicht nur weichgezeichnet).
    // `..probe.filter` übernimmt die übrigen Felder („struct update syntax“).
    probe.filter = Filter {
        spatial_radius: 0.0,
        estimator_radius: 0.0,
        estimator_minimum: 0.0,
        ..probe.filter
    };
    let width = 64;
    let height = match scene.size {
        Some([w, h]) if w > 0 => (f64::from(width) * f64::from(h) / f64::from(w))
            .round()
            .clamp(16.0, 256.0) as u32,
        _ => width,
    };
    let settings = RenderSettings {
        width,
        height,
        oversample: 1,
        // Viele Iterationen je Pixel, damit das Rauschen der Zufallspunkte
        // nicht wie Struktur aussieht. Bei 64 Pixeln sind das trotzdem nur
        // 1,6 Mio. Iterationen.
        quality: 400.0,
        seed: 7,
        ..RenderSettings::default()
    };
    let out = render(&probe, &settings);
    let hist = &out.histogram;
    let g = out.geometry.gutter;
    // Nur das Bild selbst zählen, nicht einen eventuellen Rand.
    let (w, h) = (hist.width - 2 * g, hist.height - 2 * g);
    let cell = |x: usize, y: usize| hist.cells[(y + g) * hist.width + x + g];
    // Treffer je Pixel auf der Log-Skala, `ln(1 + n)`, wie beim Tone Mapping.
    let levels: Vec<f64> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .map(|(y, x)| (1.0 + f64::from(cell(x, y)[3])).ln())
        .collect();
    let hit = levels.iter().filter(|&&l| l > 0.0).count();
    let (half, hw, hh) = downsample(&levels, w, h);
    Score {
        coverage: hit as f64 / (w * h).max(1) as f64,
        inside: hist.total_hits() / out.iterations.max(1) as f64,
        structure: structure(&levels, w, h),
        contrast: contrast(&levels),
        coarse_structure: structure(&half, hw, hh),
        colorfulness: colorfulness(&hist.cells, hist.width, g, w, h),
        focus: focus(&levels),
    }
}

/// Mittlerer Unterschied zum rechten und unteren Nachbarn, geteilt durch
/// die mittlere Helligkeit.
fn structure(levels: &[f64], w: usize, h: usize) -> f64 {
    let at = |x: usize, y: usize| levels[y * w + x];
    let (mut diff, mut sum) = (0.0, 0.0);
    for y in 0..h.saturating_sub(1) {
        for x in 0..w.saturating_sub(1) {
            let l = at(x, y);
            diff += (l - at(x + 1, y)).abs() + (l - at(x, y + 1)).abs();
            sum += 2.0 * l;
        }
    }
    if sum > 0.0 { diff / sum } else { 0.0 }
}

/// Halbe Größe: je 2 × 2 Pixel gemittelt.
fn downsample(levels: &[f64], w: usize, h: usize) -> (Vec<f64>, usize, usize) {
    let (hw, hh) = (w / 2, h / 2);
    let mut out = Vec::with_capacity(hw * hh);
    for y in 0..hh {
        for x in 0..hw {
            let at = |dx: usize, dy: usize| levels[(2 * y + dy) * w + 2 * x + dx];
            out.push((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.0);
        }
    }
    (out, hw, hh)
}

/// 90-%- minus 10-%-Quantil der Helligkeit, relativ zum hellsten Pixel.
fn contrast(levels: &[f64]) -> f64 {
    let max = levels.iter().copied().fold(0.0, f64::max);
    if max <= 0.0 {
        return 0.0;
    }
    let mut sorted: Vec<f64> = levels.iter().map(|l| l / max).collect();
    sorted.sort_by(f64::total_cmp);
    let at = |f: f64| sorted[((sorted.len() - 1) as f64 * f) as usize];
    at(0.9) - at(0.1)
}

/// Anteil der Helligkeit in den hellsten 25 % der Pixel.
fn focus(levels: &[f64]) -> f64 {
    let total: f64 = levels.iter().sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut sorted = levels.to_vec();
    // Absteigend: `b` mit `a` vergleichen statt umgekehrt.
    sorted.sort_by(|a, b| b.total_cmp(a));
    let top = sorted.len().div_ceil(4);
    sorted[..top].iter().sum::<f64>() / total
}

/// Farbvielfalt: Entropie der Farbtöne (12 Abschnitte des Farbkreises),
/// jedes Pixel gewichtet mit seiner Helligkeit. Graue Pixel zählen nicht.
/// Entropie misst, wie gleichmäßig sich etwas verteilt: 0, wenn alles in
/// einem Abschnitt liegt, 1 (nach Teilen durch ln 12), wenn in allen gleich
/// viel.
fn colorfulness(cells: &[[f32; 4]], stride: usize, g: usize, w: usize, h: usize) -> f64 {
    const BINS: usize = 12;
    let mut bins = [0.0; BINS];
    for y in 0..h {
        for x in 0..w {
            let [r, gr, b, n] = cells[(y + g) * stride + x + g].map(f64::from);
            if n <= 0.0 {
                continue;
            }
            let [hue, sat, _] = crate::palette::rgb_to_hsv([r / n, gr / n, b / n]);
            if sat < 0.15 {
                continue;
            }
            let bin = ((hue * BINS as f64) as usize).min(BINS - 1);
            bins[bin] += (1.0 + n).ln();
        }
    }
    let total: f64 = bins.iter().sum();
    if total <= 0.0 {
        return 0.0;
    }
    let entropy: f64 = bins
        .iter()
        .filter(|&&b| b > 0.0)
        .map(|&b| {
            let p = b / total;
            -p * p.ln()
        })
        .sum();
    entropy / (BINS as f64).ln()
}

/// Richtet die Kamera so aus, dass das Fraktal das Bild füllt. Gibt `false`
/// zurück, wenn es keine brauchbaren Punkte gibt oder sie über eine viel zu
/// große Fläche verstreut sind ([`MAX_WIDTH`]).
pub fn fit_camera(scene: &mut Scene) -> bool {
    let points = sample_points(scene, 20_000, 11);
    if points.len() < 1000 {
        return false;
    }
    // Von den äußersten 2 % auf jeder Seite absehen: Einzelne Ausreißer
    // sollen das Bild nicht winzig machen.
    let (x0, x1) = spread(points.iter().map(|p| p.x).collect());
    let (y0, y1) = spread(points.iter().map(|p| p.y).collect());
    let aspect = match scene.size {
        Some([w, h]) if h > 0 => f64::from(w) / f64::from(h),
        _ => 1.0,
    };
    // Die Kamera kennt nur die Breite; die Höhe ergibt sich aus dem Format.
    let width = (x1 - x0).max((y1 - y0) * aspect) * 1.2;
    if !(width.is_finite() && width > 1e-9 && width <= MAX_WIDTH) {
        return false;
    }
    scene.camera = Camera {
        center: Point::new((x0 + x1) / 2.0, (y0 + y1) / 2.0),
        width,
        rotation: 0.0,
    };
    true
}

/// Das 2-%- und das 98-%-Quantil.
fn spread(mut values: Vec<f64>) -> (f64, f64) {
    // `total_cmp` ordnet auch f64 vollständig (f64 hat wegen NaN kein `Ord`).
    values.sort_by(f64::total_cmp);
    let at = |f: f64| values[((values.len() - 1) as f64 * f) as usize];
    (at(0.02), at(0.98))
}

/// Eine ganz neue Szene. `size` ist das gewünschte Bildformat (wie
/// [`Scene::size`]); es bestimmt, wie die Kamera ausgerichtet wird.
pub fn random(rng: &mut Rng, size: Option<[u32; 2]>) -> Scene {
    random_biased(rng, size, &Bias::NEUTRAL)
}

/// Wie [`random`], aber die Variationen nach `bias` gewürfelt, z. B. nach
/// dem, was im Editor bisher gewählt wurde ([`learn::Preferences`]).
pub fn random_biased(rng: &mut Rng, size: Option<[u32; 2]>, bias: &Bias) -> Scene {
    best_of(rng, |rng| {
        let mut scene = random_scene(rng, bias);
        scene.size = size;
        fit_camera(&mut scene).then_some((scene, ()))
    })
    .map(|(scene, ())| scene)
    // Kam gar nichts heraus, ist eben auch eine schlechte Szene recht; die
    // nächste Runde im Editor bringt neue.
    .unwrap_or_else(|| {
        let mut scene = random_scene(rng, bias);
        scene.size = size;
        scene
    })
}

/// Was [`mutate`] an einer Szene ändern kann.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mutation {
    /// Die Affine einer Transformation leicht verschieben.
    Shape,
    /// Eine Variation durch eine andere ersetzen.
    Variation,
    /// Die Parameter einer Variation leicht verschieben.
    Params,
    AddTransform,
    RemoveTransform,
    /// Die Farben der Transformationen neu würfeln.
    Colors,
    Palette,
    Symmetry,
    Weights,
}

impl Mutation {
    pub const ALL: [Self; 9] = [
        Self::Shape,
        Self::Variation,
        Self::Params,
        Self::AddTransform,
        Self::RemoveTransform,
        Self::Colors,
        Self::Palette,
        Self::Symmetry,
        Self::Weights,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Shape => "Form",
            Self::Variation => "Variation",
            Self::Params => "Parameter",
            Self::AddTransform => "Transformation dazu",
            Self::RemoveTransform => "Transformation weg",
            Self::Colors => "Farben",
            Self::Palette => "Palette",
            Self::Symmetry => "Symmetrie",
            Self::Weights => "Gewichte",
        }
    }
}

/// Verändert die Szene an einer zufälligen Stelle. Die Kamera bleibt, wie
/// sie ist, damit der gewählte Ausschnitt erhalten bleibt.
pub fn mutate(scene: &Scene, rng: &mut Rng) -> (Scene, Mutation) {
    mutate_biased(scene, rng, &Bias::NEUTRAL)
}

/// Wie [`mutate`]; eine neue Variation wird nach `bias` gewürfelt.
pub fn mutate_biased(scene: &Scene, rng: &mut Rng, bias: &Bias) -> (Scene, Mutation) {
    best_of(rng, |rng| {
        let kind = pick(rng, &Mutation::ALL);
        // `?` beendet die Closure mit `None`, wenn die Veränderung nicht geht.
        Some((mutate_with_bias(scene, kind, rng, bias)?, kind))
    })
    .unwrap_or_else(|| (scene.clone(), Mutation::Shape))
}

/// Wendet genau eine bestimmte Veränderung an. `None`, wenn sie hier nicht
/// geht (z. B. eine Transformation entfernen, wenn es nur zwei gibt).
pub fn mutate_with(scene: &Scene, kind: Mutation, rng: &mut Rng) -> Option<Scene> {
    mutate_with_bias(scene, kind, rng, &Bias::NEUTRAL)
}

fn mutate_with_bias(scene: &Scene, kind: Mutation, rng: &mut Rng, bias: &Bias) -> Option<Scene> {
    let mut s = scene.clone();
    let n = s.transforms.len();
    let i = below(rng, n);
    match kind {
        Mutation::Shape => {
            let a = &mut s.transforms[i].pre;
            // `for x in [&mut a.a, …]` geht über veränderliche Verweise auf
            // die sechs Felder.
            for x in [&mut a.a, &mut a.b, &mut a.c, &mut a.d, &mut a.e, &mut a.f] {
                *x += 0.25 * rng.next_signed();
            }
        }
        Mutation::Variation => {
            let t = &mut s.transforms[i];
            let j = below(rng, t.variations.len().max(1));
            let old = t.variations.get(j).copied();
            let weight = old.map_or(1.0, |v| v.weight);
            let new = taste::random_variation(rng, weight, old.map(|v| v.kind), bias);
            match t.variations.get_mut(j) {
                Some(v) => *v = new,
                None => t.variations.push(new),
            }
        }
        Mutation::Params => {
            // Alle Variationen mit Parametern, über alle Transformationen.
            // `iter_mut().flat_map(…)` macht aus der Liste von Listen eine
            // einzige Folge.
            let mut with_params: Vec<&mut WeightedVariation> = s
                .transforms
                .iter_mut()
                .flat_map(|t| t.variations.iter_mut())
                .filter(|v| !v.kind.params().is_empty())
                .collect();
            if with_params.is_empty() {
                return None;
            }
            let k = below(rng, with_params.len());
            taste::nudge_params(with_params[k], rng);
        }
        Mutation::AddTransform => {
            if n >= MAX_TRANSFORMS {
                return None;
            }
            let mut t = random_transform(rng, None, bias);
            t.color = rng.next_f64();
            s.transforms.push(t);
            // Die Xaos-Matrix muss mitwachsen: eine neue Spalte in jeder
            // Zeile und eine neue Zeile, alles 1 (= keine Änderung).
            if let Some(xaos) = &mut s.xaos {
                for row in xaos.iter_mut() {
                    row.push(1.0);
                }
                xaos.push(vec![1.0; n + 1]);
            }
        }
        Mutation::RemoveTransform => {
            if n <= 2 {
                return None;
            }
            s.transforms.remove(i);
            if let Some(xaos) = &mut s.xaos {
                xaos.remove(i);
                for row in xaos.iter_mut() {
                    row.remove(i);
                }
            }
        }
        Mutation::Colors => {
            for t in &mut s.transforms {
                t.color = rng.next_f64();
            }
        }
        Mutation::Palette => s.palette = random_palette(rng),
        Mutation::Symmetry => {
            let others: Vec<i32> = std::iter::once(0)
                .chain(SYMMETRIES)
                .filter(|&k| k != s.symmetry)
                .collect();
            s.symmetry = pick(rng, &others);
        }
        Mutation::Weights => {
            for t in &mut s.transforms {
                // Mal 2^r mit r in [-1, 1): halbieren bis verdoppeln.
                t.weight *= rng.next_signed().exp2();
            }
        }
    }
    Some(s)
}

/// Ein „Kind“ zweier Szenen: die ersten Transformationen von `a`, die
/// letzten von `b`. Palette, Symmetrie und Final Transform kommen zufällig
/// von einem der beiden. Die Kamera wird neu ausgerichtet.
pub fn crossover(a: &Scene, b: &Scene, rng: &mut Rng) -> Scene {
    let child = best_of(rng, |rng| {
        let mut s = a.clone();
        // Mindestens eine Transformation von jedem Elternteil.
        let from_a = 1 + below(rng, a.transforms.len());
        let from_b = below(rng, b.transforms.len());
        s.transforms = a.transforms[..from_a]
            .iter()
            .chain(&b.transforms[from_b..])
            .cloned()
            .collect();
        // Xaos bezieht sich auf die Transformationen der Eltern und passt
        // nicht mehr zu der neuen Mischung.
        s.xaos = None;
        let other = |rng: &mut Rng| rng.next_f64() < 0.5;
        if other(rng) {
            s.palette.clone_from(&b.palette);
        }
        if other(rng) {
            s.symmetry = b.symmetry;
        }
        if other(rng) {
            s.final_transform.clone_from(&b.final_transform);
        }
        fit_camera(&mut s).then_some((s, ()))
    });
    let mut child = child.map_or_else(|| a.clone(), |(scene, ())| scene);
    child.name = format!("{} × {}", a.name, b.name);
    child
}

/// Probiert bis zu [`TRIES`] Kandidatinnen. Sobald [`CHOOSE_FROM`]
/// taugliche beisammen sind, gewinnt die reizvollste ([`Score::appeal`]).
/// Gibt es gar keine taugliche, gewinnt die am wenigsten schlechte. `make`
/// liefert eine Szene plus eine Beschreibung `T` (z. B. welche [`Mutation`])
/// oder `None`, wenn ein Versuch nichts ergibt.
///
/// `<T>` macht die Funktion generisch: Sie funktioniert für jeden Typ `T`.
/// `impl FnMut(…)` ist eine Closure, die bei jedem Aufruf etwas verändern
/// darf (`FnMut`), hier den Zufallsgenerator.
fn best_of<T>(
    rng: &mut Rng,
    mut make: impl FnMut(&mut Rng) -> Option<(Scene, T)>,
) -> Option<(Scene, T)> {
    // Die beste taugliche (nach Reiz) und die beste untaugliche (nach
    // Schlechtigkeit), jeweils mit ihrer Wertung.
    let mut best_good: Option<(f64, (Scene, T))> = None;
    let mut best_bad: Option<(f64, (Scene, T))> = None;
    let mut good = 0;
    for _ in 0..TRIES {
        let Some(candidate) = make(rng) else {
            continue;
        };
        if candidate.0.validate().is_err() {
            continue;
        }
        let score = score(&candidate.0);
        if score.is_good() {
            good += 1;
            let appeal = score.appeal();
            if best_good.as_ref().is_none_or(|(a, _)| appeal > *a) {
                best_good = Some((appeal, candidate));
            }
            if good == CHOOSE_FROM {
                break;
            }
        } else {
            let badness = score.badness();
            if best_bad.as_ref().is_none_or(|(b, _)| badness < *b) {
                best_bad = Some((badness, candidate));
            }
        }
    }
    // `or` nimmt die zweite Möglichkeit nur, wenn die erste `None` ist.
    best_good.or(best_bad).map(|(_, candidate)| candidate)
}

/// Eine zufällige Szene, Kamera noch nicht ausgerichtet.
fn random_scene(rng: &mut Rng, bias: &Bias) -> Scene {
    let n = 2 + below(rng, 4); // 2 bis 5 Transformationen
    // Wie flam3-genome: oft dieselbe Variation (mit denselben Parametern)
    // für alle Transformationen, das ergibt einheitlichere Bilder.
    let shared = (rng.next_f64() < 0.5).then(|| taste::random_variation(rng, 1.0, None, bias));
    let transforms = (0..n)
        .map(|i| {
            let mut t = random_transform(rng, shared, bias);
            // Farben gleichmäßig über die Palette verteilen.
            t.color = i as f64 / (n - 1) as f64;
            t
        })
        .collect();
    let symmetry = if rng.next_f64() < 0.25 {
        pick(rng, &SYMMETRIES)
    } else {
        0
    };
    // Manchmal ein Final Transform, der das ganze Bild umformt (z. B. zu
    // einer Rosette mit `julian`). Er ändert die Farbe nicht.
    let final_transform = (rng.next_f64() < 0.15).then(|| {
        let kind = pick(rng, &taste::FINAL_SHAPES);
        let mut v = WeightedVariation::new(kind, 1.0);
        v.params = taste::random_params(kind, rng);
        Transform {
            weight: 1.0,
            color: 0.0,
            color_speed: 0.0,
            opacity: 1.0,
            pre: Affine::IDENTITY,
            variations: vec![v],
            post: None,
        }
    });
    Scene {
        format_version: FORMAT_VERSION,
        name: "Zufall".into(),
        camera: Camera {
            center: Point::ORIGIN,
            width: 4.0,
            rotation: 0.0,
        },
        transforms,
        final_transform,
        xaos: None,
        symmetry,
        palette: random_palette(rng),
        tone_map: ToneMap::default(),
        filter: Filter::default(),
        size: None,
    }
}

/// Eine Transformation mit zufälliger Affine und einer oder zwei
/// Variationen (oder genau `shared`, falls angegeben). Gewürfelt wird nach
/// den Erfahrungswerten in [`taste`].
fn random_transform(rng: &mut Rng, shared: Option<WeightedVariation>, bias: &Bias) -> Transform {
    let variations = match shared {
        Some(v) => vec![v],
        None => {
            let first = taste::random_variation(rng, 1.0, None, bias);
            if rng.next_f64() < 0.5 {
                vec![first]
            } else {
                let w = 0.2 + 0.6 * rng.next_f64();
                let second = taste::random_variation(rng, 1.0 - w, Some(first.kind), bias);
                vec![WeightedVariation { weight: w, ..first }, second]
            }
        }
    };
    Transform {
        weight: 0.25 + 0.75 * rng.next_f64(),
        color: 0.0,
        color_speed: 0.5,
        opacity: 1.0,
        pre: taste::random_affine(rng),
        variations,
        post: None,
    }
}

/// Eine zufällige Palette (siehe [`Gradient::random`]).
fn random_palette(rng: &mut Rng) -> Vec<[f64; 3]> {
    Gradient::random(rng).sample(PALETTE_SIZE)
}

/// Zufälliger Index in `0..n` (`n` > 0).
fn below(rng: &mut Rng, n: usize) -> usize {
    ((rng.next_f64() * n as f64) as usize).min(n - 1)
}

/// Ein zufälliges Element. `T: Copy` heißt: Es lässt sich einfach kopieren.
fn pick<T: Copy>(rng: &mut Rng, items: &[T]) -> T {
    items[below(rng, items.len())]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Variation;

    fn sierpinski() -> Scene {
        serde_json::from_str(include_str!("../../../../examples/sierpinski.json")).unwrap()
    }

    #[test]
    fn sierpinski_is_good() {
        let s = score(&sierpinski());
        assert!(s.is_good(), "{s:?}");
        assert!(s.inside > 0.99, "{s:?}");
    }

    #[test]
    fn spiral_fills_the_image_and_is_good() {
        let scene =
            crate::import::flam3::parse_flam3(include_str!("../../../../examples/spiral.flame"))
                .unwrap()
                .remove(0)
                .scene;
        let s = score(&scene);
        assert!(s.coverage > 0.85 && s.is_good(), "{s:?}");
    }

    #[test]
    fn fog_is_rejected() {
        // Eine Zufallsszene, die das Bild als weicher Nebel ohne Zeichnung füllt.
        let scene: Scene = serde_json::from_str(include_str!("../../testdata/nebel.json")).unwrap();
        let s = score(&scene);
        assert!(s.structure < Score::MIN_STRUCTURE, "{s:?}");
        assert!(!s.is_good());
    }

    #[test]
    fn a_single_point_is_rejected() {
        // Eine Transformation, die alles halbiert: Alle Punkte laufen in den
        // Ursprung.
        let mut scene = sierpinski();
        scene.transforms.truncate(1);
        scene.camera.center = Point::ORIGIN;
        let s = score(&scene);
        assert!(s.coverage < Score::MIN_COVERAGE, "{s:?}");
        assert!(!s.is_good());
    }

    #[test]
    fn fit_camera_finds_the_triangle() {
        let mut scene = sierpinski();
        scene.camera.center = Point::new(10.0, -3.0);
        assert!(fit_camera(&mut scene));
        let c = scene.camera.center;
        assert!(
            (c.x - 0.5).abs() < 0.05 && (c.y - 0.5).abs() < 0.05,
            "{c:?}"
        );
        assert!(scene.camera.width > 1.0 && scene.camera.width < 1.4);
    }

    #[test]
    fn scattered_points_are_rejected() {
        // Verdoppeln statt halbieren: Die Punkte laufen nach außen.
        let mut scene = sierpinski();
        for t in &mut scene.transforms {
            t.pre.a = 2.0;
            t.pre.e = 2.0;
        }
        assert!(!fit_camera(&mut scene));
    }

    #[test]
    fn random_scenes_are_valid_and_mostly_good() {
        let mut rng = Rng::new(1);
        let scenes: Vec<Scene> = (0..6).map(|_| random(&mut rng, Some([3, 2]))).collect();
        for s in &scenes {
            s.validate().unwrap();
            assert_eq!(s.size, Some([3, 2]));
            assert_eq!(s.palette.len(), PALETTE_SIZE);
        }
        let good = scenes.iter().filter(|s| score(s).is_good()).count();
        assert!(good >= 5, "nur {good} von 6 brauchbar");
    }

    #[test]
    fn same_seed_same_scene() {
        let a = random(&mut Rng::new(42), None);
        let b = random(&mut Rng::new(42), None);
        assert_eq!(a, b);
    }

    #[test]
    fn every_mutation_keeps_the_scene_valid() {
        let mut scene = sierpinski();
        // Eine Variation mit Parametern, damit `Params` etwas zu tun hat.
        scene.transforms[0]
            .variations
            .push(WeightedVariation::new(Variation::Julian, 0.2));
        // Mit Xaos, damit auch das Mitwachsen der Matrix geprüft wird.
        scene.xaos = Some(vec![vec![1.0; 3]; 3]);
        let mut rng = Rng::new(3);
        for kind in Mutation::ALL {
            let child =
                mutate_with(&scene, kind, &mut rng).expect("bei 3 Transformationen geht alles");
            child.validate().unwrap();
            assert_ne!(child, scene, "{kind:?} hat nichts verändert");
        }
    }

    #[test]
    fn params_need_a_variation_with_params() {
        assert!(mutate_with(&sierpinski(), Mutation::Params, &mut Rng::new(1)).is_none());
    }

    #[test]
    fn fog_has_less_appeal_than_real_flames() {
        let fog: Scene = serde_json::from_str(include_str!("../../testdata/nebel.json")).unwrap();
        let fog = score(&fog);
        let spiral =
            crate::import::flam3::parse_flam3(include_str!("../../../../examples/spiral.flame"))
                .unwrap()
                .remove(0)
                .scene;
        let spiral = score(&spiral);
        let sierpinski = score(&sierpinski());
        assert!(fog.appeal() < spiral.appeal(), "{fog:?} {spiral:?}");
        assert!(fog.appeal() < sierpinski.appeal(), "{fog:?} {sierpinski:?}");
    }

    #[test]
    fn single_colour_has_no_colorfulness() {
        let mut scene = sierpinski();
        scene.palette = vec![[1.0, 0.2, 0.2]; PALETTE_SIZE];
        assert!(score(&scene).colorfulness < 0.05);
        scene.palette = random_palette(&mut Rng::new(8));
        for (i, t) in scene.transforms.iter_mut().enumerate() {
            t.color = i as f64 / 2.0;
        }
        assert!(score(&scene).colorfulness > 0.1, "{:?}", score(&scene));
    }

    #[test]
    fn remove_needs_more_than_two_transforms() {
        let mut scene = sierpinski();
        scene.transforms.truncate(2);
        assert!(mutate_with(&scene, Mutation::RemoveTransform, &mut Rng::new(1)).is_none());
    }

    #[test]
    fn mutate_keeps_the_camera() {
        let scene = sierpinski();
        let (child, _) = mutate(&scene, &mut Rng::new(5));
        assert_eq!(child.camera, scene.camera);
    }

    #[test]
    fn crossover_takes_from_both_parents() {
        let a = sierpinski();
        let b = random(&mut Rng::new(9), None);
        let child = crossover(&a, &b, &mut Rng::new(2));
        child.validate().unwrap();
        assert_eq!(child.transforms[0], a.transforms[0]);
        assert_eq!(child.transforms.last(), b.transforms.last());
        assert!(child.xaos.is_none());
    }

    #[test]
    fn palette_stays_in_range() {
        let p = random_palette(&mut Rng::new(4));
        assert!(p.iter().flatten().all(|&c| (0.0..=1.0).contains(&c)));
    }
}
