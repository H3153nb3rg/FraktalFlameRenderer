//! Animation: Szenen ineinander überblenden und im Kreis drehen.
//!
//! Eine Animation besteht aus Schlüsselbildern (fertigen Szenen). Die Bilder
//! dazwischen entstehen, indem jede Zahl der Szene von einem Schlüsselbild
//! zum nächsten wandert ([`interpolate`]). Zusätzlich kann jedes
//! Schlüsselbild eine volle Drehung machen ([`rotated`]): Die Affinen
//! drehen sich einmal um 360°, danach sieht die Szene wieder genau gleich
//! aus. So entsteht eine nahtlose Schleife, wie bei flam3 und Electric
//! Sheep.
//!
//! Vorbild ist flam3 (`interpolation.c`). Wichtigste Idee daraus: Affinen
//! nicht Zahl für Zahl überblenden, sondern als Drehung und Streckung
//! (siehe [`interpolate_affine`]). Sonst schrumpft eine Transformation, die
//! sich von 0° auf 180° dreht, auf halbem Weg auf null zusammen.
//!
//! Damit zwei Szenen überhaupt ineinander übergehen können, müssen sie
//! gleich aufgebaut sein: gleich viele Transformationen, in jeder dieselben
//! Variationen. [`align`] sorgt dafür, indem es Fehlendes mit Gewicht 0
//! ergänzt; das wird dann sanft ein- oder ausgeblendet.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::scene::{Camera, Filter, ToneMap, symmetry_transforms};
use crate::variation::MAX_PARAMS;
use crate::{Affine, Point, Scene, Transform, Variation, WeightedVariation};

/// Wie die Bilder einer Animation aus den Schlüsselbildern entstehen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sequence {
    /// Bilder für eine volle Drehung jedes Schlüsselbilds (0 = keine).
    pub loop_frames: u32,
    /// Bilder für den Übergang von einem Schlüsselbild zum nächsten.
    pub transition_frames: u32,
    /// Am Ende zurück zum ersten Schlüsselbild, für eine Endlosschleife.
    pub closed: bool,
}

impl Sequence {
    /// Anzahl der Bilder für `keys` Schlüsselbilder.
    pub fn frame_count(&self, keys: usize) -> u32 {
        let keys = keys as u32;
        let transitions = if self.closed && keys > 1 {
            keys
        } else {
            keys.saturating_sub(1)
        };
        let mut n = keys * self.loop_frames + transitions * self.transition_frames;
        // Ohne Drehung und ohne Schleife käme das letzte Schlüsselbild sonst
        // nie genau vor.
        if !self.closed && self.loop_frames == 0 && keys > 0 {
            n += 1;
        }
        n
    }

    /// Die Szene für Bild Nummer `frame` (ab 0).
    pub fn frame(&self, keys: &[Scene], frame: u32) -> Scene {
        self.scene_at(keys, f64::from(frame))
    }

    /// Die Szene zu einem beliebigen Zeitpunkt, gemessen in Bildern: 2,5
    /// liegt genau zwischen Bild 2 und Bild 3. Gebraucht wird das für die
    /// Bewegungsunschärfe ([`MotionBlur`]), die auch Zeitpunkte zwischen
    /// den Bildern rendert.
    ///
    /// Reihenfolge: Drehung von Schlüsselbild 0, Übergang 0 → 1, Drehung
    /// von 1, Übergang 1 → 2 … Eine Drehung endet kurz vor 360°, der
    /// Übergang beginnt genau beim Schlüsselbild; so kommt kein Bild doppelt
    /// vor.
    ///
    /// Zeitpunkte außerhalb der Animation: Bei einer Endlosschleife
    /// (`closed`) geht es von vorn weiter, sonst bleibt sie am Anfang
    /// bzw. am Ende stehen.
    pub fn scene_at(&self, keys: &[Scene], time: f64) -> Scene {
        assert!(!keys.is_empty(), "eine Animation braucht Schlüsselbilder");
        let total = f64::from(self.frame_count(keys.len()));
        let mut f = if self.closed && total > 0.0 {
            // `rem_euclid` ist der Rest, der auch bei negativen Zahlen in
            // [0, total) liegt: −0,25 wird zu total − 0,25.
            time.rem_euclid(total)
        } else {
            time.clamp(0.0, total)
        };
        let loop_frames = f64::from(self.loop_frames);
        let transition_frames = f64::from(self.transition_frames);
        for (i, key) in keys.iter().enumerate() {
            if f < loop_frames {
                return rotated(key, 2.0 * PI * f / loop_frames);
            }
            f -= loop_frames;
            let next = if i + 1 < keys.len() {
                Some(&keys[i + 1])
            } else if self.closed && keys.len() > 1 {
                Some(&keys[0])
            } else {
                None
            };
            if let Some(next) = next {
                if f < transition_frames {
                    return interpolate(key, next, smooth(f / transition_frames));
                }
                f -= transition_frames;
            }
        }
        // Nur das zusätzliche letzte Bild (siehe `frame_count`) oder ein
        // Zeitpunkt am Ende.
        keys[keys.len() - 1].clone()
    }

    /// Die Szenen, die zusammen ein Bild mit Bewegungsunschärfe ergeben.
    ///
    /// Alle bekommen Filter und Tone Mapping des Bildes selbst: Ein
    /// Verschluss sammelt nur Licht über die Zeit, er ändert nicht, wie das
    /// Bild entwickelt wird. Außerdem müssen so alle Teile dasselbe
    /// Histogramm benutzen können (der Filter bestimmt dessen Rand).
    pub fn blurred(&self, keys: &[Scene], frame: u32, blur: MotionBlur) -> Vec<Scene> {
        let center = self.frame(keys, frame);
        blur.times(frame)
            .into_iter()
            .map(|time| Scene {
                filter: center.filter,
                tone_map: center.tone_map,
                ..self.scene_at(keys, time)
            })
            .collect()
    }
}

/// Bewegungsunschärfe wie bei einer Kamera mit offenem Verschluss.
///
/// Statt eines einzigen Zeitpunkts pro Bild werden mehrere Zeitpunkte rund
/// um das Bild gerendert und in *dasselbe* Histogramm gezählt. Teile, die
/// sich schnell bewegen, verschmieren dabei zu Schlieren, ruhige bleiben
/// scharf. Im Video wirkt die Bewegung dadurch flüssiger und weniger
/// ruckelig, wie bei einem echten Film.
///
/// Es kostet keine zusätzliche Rechenzeit: Die Iterationen eines Bildes
/// werden nur auf die Zeitpunkte aufgeteilt (siehe
/// [`crate::render::render_blurred`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionBlur {
    /// Zahl der Zeitpunkte pro Bild; 1 = keine Unschärfe.
    pub samples: u32,
    /// Wie lange der Verschluss offen ist, als Anteil eines Bildes. 0,5
    /// entspricht dem „180°-Verschluss“ beim Film, 1 verschmiert über die
    /// ganze Zeit bis zum nächsten Bild.
    pub shutter: f64,
}

impl Default for MotionBlur {
    fn default() -> Self {
        Self {
            samples: 1,
            shutter: 0.5,
        }
    }
}

impl MotionBlur {
    /// Die Zeitpunkte für Bild `frame`, gleichmäßig verteilt über die
    /// Verschlusszeit und mittig um das Bild herum. Jeder Zeitpunkt steht
    /// für die Mitte seines Abschnitts; bei einem einzigen Zeitpunkt ist es
    /// genau das Bild.
    pub fn times(&self, frame: u32) -> Vec<f64> {
        let n = self.samples.max(1);
        (0..n)
            .map(|k| {
                let offset = (f64::from(k) + 0.5) / f64::from(n) - 0.5;
                f64::from(frame) + self.shutter * offset
            })
            .collect()
    }
}

/// Eine ganze Animation zum Speichern: Schlüsselbilder plus Einstellungen.
/// So speichert der Editor sie als JSON-Datei.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Animation {
    pub format_version: u32,
    pub keys: Vec<Scene>,
    pub loop_frames: u32,
    pub transition_frames: u32,
    #[serde(default)]
    pub closed: bool,
    /// Bilder pro Sekunde im Video.
    pub fps: f64,
    /// Zeitpunkte pro Bild für die Bewegungsunschärfe (1 = aus).
    #[serde(default = "one")]
    pub motion_blur: u32,
    #[serde(default = "half")]
    pub shutter: f64,
}

// serde braucht für `default = "…"` eine Funktion, keinen Wert.
fn one() -> u32 {
    1
}

fn half() -> f64 {
    0.5
}

impl Default for Animation {
    fn default() -> Self {
        Self {
            format_version: crate::scene::FORMAT_VERSION,
            keys: Vec::new(),
            loop_frames: 120,
            transition_frames: 60,
            closed: true,
            fps: 30.0,
            motion_blur: 1,
            shutter: 0.5,
        }
    }
}

impl Animation {
    pub fn sequence(&self) -> Sequence {
        Sequence {
            loop_frames: self.loop_frames,
            transition_frames: self.transition_frames,
            closed: self.closed,
        }
    }

    pub fn blur(&self) -> MotionBlur {
        MotionBlur {
            samples: self.motion_blur.max(1),
            shutter: self.shutter,
        }
    }

    pub fn frame_count(&self) -> u32 {
        self.sequence().frame_count(self.keys.len())
    }

    /// Dauer in Sekunden.
    pub fn seconds(&self) -> f64 {
        f64::from(self.frame_count()) / self.fps
    }

    /// Prüft Version, Einstellungen und jedes Schlüsselbild.
    pub fn validate(&self) -> Result<(), String> {
        if self.format_version != crate::scene::FORMAT_VERSION {
            return Err(format!(
                "Animationsformat Version {} wird nicht unterstützt",
                self.format_version
            ));
        }
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err("Bilder pro Sekunde müssen größer als 0 sein".into());
        }
        if !(0.0..=1.0).contains(&self.shutter) {
            return Err("Verschluss muss zwischen 0 und 1 liegen".into());
        }
        for (i, key) in self.keys.iter().enumerate() {
            key.validate()
                .map_err(|e| format!("Schlüsselbild {}: {e}", i + 1))?;
        }
        Ok(())
    }
}

/// Weicher Anfang und weiches Ende: 3t² − 2t³. Die Bewegung beschleunigt
/// am Anfang und bremst am Ende, statt ruckartig zu starten und zu stoppen.
pub fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Dreht jede Transformation um `angle` (Bogenmaß). Gedreht wird nur der
/// lineare Teil der Pre-Affine, nicht die Verschiebung, wie in flam3. Bei
/// 2π ist die Szene wieder dieselbe. Final Transform und Symmetrie bleiben,
/// wie sie sind.
pub fn rotated(scene: &Scene, angle: f64) -> Scene {
    let mut out = scene.clone();
    let (s, c) = angle.sin_cos();
    for t in &mut out.transforms {
        let m = t.pre;
        // Matrix mal Drehung: Erst wird der Punkt gedreht, dann abgebildet.
        // (Wer die Formel nachrechnen will: [a b; d e] · [c −s; s c].)
        t.pre = Affine {
            a: m.a * c + m.b * s,
            b: -m.a * s + m.b * c,
            d: m.d * c + m.e * s,
            e: -m.d * s + m.e * c,
            ..m
        };
    }
    out
}

/// Die Szene auf dem Weg von `a` (t = 0) nach `b` (t = 1).
pub fn interpolate(a: &Scene, b: &Scene, t: f64) -> Scene {
    let (a, b) = align(a, b);
    let transforms = a
        .transforms
        .iter()
        .zip(&b.transforms)
        .map(|(x, y)| interpolate_transform(x, y, t))
        .collect();
    let final_transform = match (&a.final_transform, &b.final_transform) {
        (Some(x), Some(y)) => Some(interpolate_transform(x, y, t)),
        _ => None,
    };
    let xaos = match (&a.xaos, &b.xaos) {
        (Some(x), Some(y)) => Some(
            x.iter()
                .zip(y)
                .map(|(rx, ry)| rx.iter().zip(ry).map(|(&p, &q)| lerp(p, q, t)).collect())
                .collect(),
        ),
        _ => None,
    };
    Scene {
        format_version: a.format_version,
        name: a.name.clone(),
        camera: interpolate_camera(&a.camera, &b.camera, t),
        transforms,
        final_transform,
        xaos,
        symmetry: a.symmetry,
        palette: interpolate_palette(&a.palette, &b.palette, t),
        tone_map: ToneMap {
            brightness: lerp(a.tone_map.brightness, b.tone_map.brightness, t),
            gamma: lerp(a.tone_map.gamma, b.tone_map.gamma, t),
            gamma_threshold: lerp(a.tone_map.gamma_threshold, b.tone_map.gamma_threshold, t),
            vibrancy: lerp(a.tone_map.vibrancy, b.tone_map.vibrancy, t),
            background: lerp3(a.tone_map.background, b.tone_map.background, t),
        },
        filter: Filter {
            spatial_radius: lerp(a.filter.spatial_radius, b.filter.spatial_radius, t),
            estimator_radius: lerp(a.filter.estimator_radius, b.filter.estimator_radius, t),
            estimator_minimum: lerp(a.filter.estimator_minimum, b.filter.estimator_minimum, t),
            estimator_curve: lerp(a.filter.estimator_curve, b.filter.estimator_curve, t),
        },
        size: a.size,
    }
}

/// Bringt zwei Szenen auf denselben Aufbau, ohne ihr Aussehen zu ändern:
///
/// - Verschiedene Symmetrie: Die Symmetrie wird als gewöhnliche
///   Transformationen ausgeschrieben (wie `render` es intern macht).
/// - Verschieden viele Transformationen: Die kürzere Liste bekommt Kopien
///   der Gegenstücke mit Gewicht 0. Gewicht 0 heißt: wird nie gewählt.
///   Beim Überblenden wächst das Gewicht dann langsam.
/// - Nur eine Szene hat einen Final Transform: Die andere bekommt einen,
///   der nichts tut (`linear` mit Gewicht 1).
/// - Xaos: Fehlt es auf einer Seite, gilt dort überall 1.
/// - In jedem Transformationspaar dieselben Variationen in derselben
///   Reihenfolge, fehlende mit Gewicht 0 (Parameter vom Gegenstück).
pub fn align(a: &Scene, b: &Scene) -> (Scene, Scene) {
    let (mut a, mut b) = (a.clone(), b.clone());
    if a.symmetry != b.symmetry {
        expand_symmetry(&mut a);
        expand_symmetry(&mut b);
    }

    let n = a.transforms.len().max(b.transforms.len());
    let had_xaos = a.xaos.is_some() || b.xaos.is_some();
    pad_transforms(&mut a, &b, n);
    pad_transforms(&mut b, &a, n);
    if had_xaos {
        a.xaos = Some(padded_xaos(a.xaos.take(), n));
        b.xaos = Some(padded_xaos(b.xaos.take(), n));
    }

    match (&mut a.final_transform, &mut b.final_transform) {
        (Some(_), None) => b.final_transform = Some(identity_transform()),
        (None, Some(_)) => a.final_transform = Some(identity_transform()),
        _ => {}
    }
    if let (Some(x), Some(y)) = (&mut a.final_transform, &mut b.final_transform) {
        align_variations(x, y);
    }
    for (x, y) in a.transforms.iter_mut().zip(&mut b.transforms) {
        align_variations(x, y);
    }
    (a, b)
}

/// Schreibt die Symmetrie als Transformationen aus; danach ist
/// `symmetry` = 0 und die Szene sieht gleich aus.
fn expand_symmetry(scene: &mut Scene) {
    let extra = symmetry_transforms(scene.symmetry);
    if extra.is_empty() {
        return;
    }
    let n = scene.transforms.len();
    let total = n + extra.len();
    // Symmetrie-Transformationen haben Xaos-Faktor 1 (siehe `Selector`).
    if let Some(xaos) = &mut scene.xaos {
        for row in xaos.iter_mut() {
            row.resize(total, 1.0);
        }
        xaos.resize(total, vec![1.0; total]);
    }
    scene.transforms.extend(extra);
    scene.symmetry = 0;
}

/// Füllt `scene.transforms` mit Kopien aus `other` (Gewicht 0) auf `n` auf.
fn pad_transforms(scene: &mut Scene, other: &Scene, n: usize) {
    // `skip` überspringt die Transformationen, die `scene` schon hat. Mehr
    // als `n` hat `other` nie, also bleiben genau die fehlenden übrig.
    debug_assert!(other.transforms.len() <= n);
    let missing = other.transforms.iter().skip(scene.transforms.len());
    let padding: Vec<Transform> = missing
        .map(|t| Transform {
            weight: 0.0,
            ..t.clone()
        })
        .collect();
    scene.transforms.extend(padding);
}

/// Xaos-Matrix auf n × n, Fehlendes mit 1.
fn padded_xaos(xaos: Option<Vec<Vec<f64>>>, n: usize) -> Vec<Vec<f64>> {
    let mut m = xaos.unwrap_or_default();
    for row in m.iter_mut() {
        row.resize(n, 1.0);
    }
    m.resize(n, vec![1.0; n]);
    m
}

/// Ein Final Transform, der nichts verändert.
fn identity_transform() -> Transform {
    Transform {
        weight: 1.0,
        color: 0.0,
        color_speed: 0.0,
        opacity: 1.0,
        pre: Affine::IDENTITY,
        variations: vec![WeightedVariation::new(Variation::Linear, 1.0)],
        post: None,
    }
}

/// Gleicht die Variationslisten zweier Transformationen an.
///
/// Jede Variation von `x` sucht ihr Gegenstück gleicher Art in `y`. Gibt es
/// keins, bekommt `y` eine Kopie mit Gewicht 0, und umgekehrt. Danach sind
/// beide Listen gleich lang und paarweise von gleicher Art.
fn align_variations(x: &mut Transform, y: &mut Transform) {
    let mut left = Vec::new();
    let mut right = Vec::new();
    // `Option`s, damit eine schon vergebene Variation nicht zweimal passt.
    let mut unused: Vec<Option<WeightedVariation>> =
        y.variations.iter().copied().map(Some).collect();
    for v in &x.variations {
        let partner = unused
            .iter_mut()
            .find(|u| u.is_some_and(|u| u.kind == v.kind))
            // `take` holt den Wert heraus und lässt `None` zurück.
            .and_then(Option::take);
        left.push(*v);
        right.push(partner.unwrap_or(WeightedVariation { weight: 0.0, ..*v }));
    }
    for v in unused.into_iter().flatten() {
        left.push(WeightedVariation { weight: 0.0, ..v });
        right.push(v);
    }
    x.variations = left;
    y.variations = right;
    // Eine Post-Affine auf nur einer Seite: Die andere bekommt die neutrale.
    match (&x.post, &y.post) {
        (Some(_), None) => y.post = Some(Affine::IDENTITY),
        (None, Some(_)) => x.post = Some(Affine::IDENTITY),
        _ => {}
    }
}

/// Zwei gleich aufgebaute Transformationen (siehe [`align`]) überblenden.
fn interpolate_transform(x: &Transform, y: &Transform, t: f64) -> Transform {
    Transform {
        weight: lerp(x.weight, y.weight, t),
        color: lerp(x.color, y.color, t),
        color_speed: lerp(x.color_speed, y.color_speed, t),
        opacity: lerp(x.opacity, y.opacity, t),
        pre: interpolate_affine(&x.pre, &y.pre, t),
        variations: x
            .variations
            .iter()
            .zip(&y.variations)
            .map(|(v, w)| {
                let mut params = [0.0; MAX_PARAMS];
                for (k, p) in params.iter_mut().enumerate() {
                    *p = lerp(v.params[k], w.params[k], t);
                }
                WeightedVariation {
                    kind: v.kind,
                    weight: lerp(v.weight, w.weight, t),
                    params,
                }
            })
            .collect(),
        post: match (&x.post, &y.post) {
            (Some(p), Some(q)) => Some(interpolate_affine(p, q, t)),
            _ => None,
        },
    }
}

/// Affinen als Drehung und Streckung überblenden, wie flam3.
///
/// Die Spalten der Matrix, (a, d) und (b, e), sind die Bilder der beiden
/// Achsen. Jede Spalte wird als Winkel und Länge beschrieben. Der Winkel
/// wandert auf dem kürzeren Weg, die Länge geometrisch (über den
/// Logarithmus; so liegt zwischen 0,5 und 2 die 1, nicht 1,25). Die
/// Verschiebung (c, f) wandert geradlinig.
pub fn interpolate_affine(x: &Affine, y: &Affine, t: f64) -> Affine {
    let (a, d) = interpolate_column((x.a, x.d), (y.a, y.d), t);
    let (b, e) = interpolate_column((x.b, x.e), (y.b, y.e), t);
    Affine {
        a,
        b,
        c: lerp(x.c, y.c, t),
        d,
        e,
        f: lerp(x.f, y.f, t),
    }
}

fn interpolate_column(p: (f64, f64), q: (f64, f64), t: f64) -> (f64, f64) {
    let (lp, lq) = (p.0.hypot(p.1), q.0.hypot(q.1));
    // Ist eine Spalte (fast) null, hat sie keinen sinnvollen Winkel, und ihr
    // Logarithmus wäre -∞. Dann geradlinig, wie flam3 es auch macht.
    if lp < 1e-4 || lq < 1e-4 {
        return (lerp(p.0, q.0, t), lerp(p.1, q.1, t));
    }
    let wp = p.1.atan2(p.0);
    let mut wq = q.1.atan2(q.0);
    // Kürzerer Weg um den Kreis: Unterschied auf (−π, π] bringen.
    if wq - wp > PI {
        wq -= 2.0 * PI;
    } else if wq - wp <= -PI {
        wq += 2.0 * PI;
    }
    let angle = lerp(wp, wq, t);
    let length = lerp(lp.ln(), lq.ln(), t).exp();
    (length * angle.cos(), length * angle.sin())
}

/// Kamera: Mitte geradlinig, Breite geometrisch (Zoomen fühlt sich so
/// gleichmäßig an), Drehung auf dem kürzeren Weg.
fn interpolate_camera(a: &Camera, b: &Camera, t: f64) -> Camera {
    let mut rb = b.rotation;
    while rb - a.rotation > 180.0 {
        rb -= 360.0;
    }
    while rb - a.rotation < -180.0 {
        rb += 360.0;
    }
    Camera {
        center: Point::new(
            lerp(a.center.x, b.center.x, t),
            lerp(a.center.y, b.center.y, t),
        ),
        width: lerp(a.width.ln(), b.width.ln(), t).exp(),
        rotation: lerp(a.rotation, rb, t),
    }
}

/// Paletten Farbe für Farbe überblenden (in RGB; flam3 nimmt meist HSV,
/// das erzeugt aber unterwegs leicht fremde Farbtöne). Sind sie verschieden
/// lang, wird die von `b` auf die Länge von `a` umgerechnet.
fn interpolate_palette(a: &[[f64; 3]], b: &[[f64; 3]], t: f64) -> Vec<[f64; 3]> {
    a.iter()
        .enumerate()
        .map(|(i, &ca)| {
            let x = if a.len() > 1 {
                i as f64 / (a.len() - 1) as f64
            } else {
                0.0
            };
            lerp3(ca, palette_at(b, x), t)
        })
        .collect()
}

/// Farbe an Stelle `x` in [0, 1], zwischen zwei Einträgen geradlinig.
fn palette_at(p: &[[f64; 3]], x: f64) -> [f64; 3] {
    if p.len() == 1 {
        return p[0];
    }
    let pos = x * (p.len() - 1) as f64;
    let i = (pos.floor() as usize).min(p.len() - 2);
    lerp3(p[i], p[i + 1], pos - i as f64)
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sierpinski() -> Scene {
        serde_json::from_str(include_str!("../../../examples/sierpinski.json")).unwrap()
    }

    fn spiral() -> Scene {
        crate::import::flam3::parse_flam3(include_str!("../../../examples/spiral.flame"))
            .unwrap()
            .remove(0)
            .scene
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn affine_close(x: &Affine, y: &Affine) -> bool {
        [
            (x.a, y.a),
            (x.b, y.b),
            (x.c, y.c),
            (x.d, y.d),
            (x.e, y.e),
            (x.f, y.f),
        ]
        .iter()
        .all(|&(p, q)| close(p, q))
    }

    /// Szenen gleich bis auf Rundungsfehler, über JSON verglichen.
    fn same_look(a: &Scene, b: &Scene) {
        let (a, b) = align(a, b);
        assert_eq!(a.transforms.len(), b.transforms.len());
        for (x, y) in a.transforms.iter().zip(&b.transforms) {
            assert!(affine_close(&x.pre, &y.pre), "{:?} {:?}", x.pre, y.pre);
            assert!(close(x.weight, y.weight));
        }
    }

    #[test]
    fn ends_are_the_keyframes() {
        let (a, b) = (sierpinski(), spiral());
        let start = interpolate(&a, &b, 0.0);
        let end = interpolate(&a, &b, 1.0);
        // Gleich aufgebaut wie die ausgerichteten Schlüsselbilder.
        let (aa, bb) = align(&a, &b);
        for (x, y) in start.transforms.iter().zip(&aa.transforms) {
            assert!(affine_close(&x.pre, &y.pre));
            assert_eq!(x.variations, y.variations);
        }
        for (x, y) in end.transforms.iter().zip(&bb.transforms) {
            assert!(affine_close(&x.pre, &y.pre), "{:?} {:?}", x.pre, y.pre);
        }
        assert!(close(end.camera.width, b.camera.width));
        assert_eq!(end.palette.len(), a.palette.len());
    }

    #[test]
    fn affine_turns_instead_of_shrinking() {
        // Halbe Drehung von 0° nach 180°: Auf halbem Weg 90°, nicht null.
        let x = Affine::IDENTITY;
        let y = Affine::rotation(PI);
        let mid = interpolate_affine(&x, &y, 0.5);
        let length = mid.a.hypot(mid.d);
        assert!(close(length, 1.0), "{mid:?}");
    }

    #[test]
    fn affine_scales_geometrically() {
        let x = Affine::scale_translate(0.5, 0.0, 0.0);
        let y = Affine::scale_translate(2.0, 0.0, 0.0);
        let mid = interpolate_affine(&x, &y, 0.5);
        assert!(close(mid.a, 1.0) && close(mid.e, 1.0), "{mid:?}");
    }

    #[test]
    fn full_turn_gives_the_same_scene() {
        let s = sierpinski();
        same_look(&rotated(&s, 2.0 * PI), &s);
        // Eine halbe Drehung dagegen nicht.
        let half = rotated(&s, PI);
        assert!(!affine_close(&half.transforms[0].pre, &s.transforms[0].pre));
    }

    #[test]
    fn missing_transforms_and_variations_get_weight_zero() {
        let a = sierpinski();
        let mut b = sierpinski();
        b.transforms.truncate(2);
        b.transforms[0].variations = vec![WeightedVariation::new(Variation::Julian, 1.0)];
        let (aa, bb) = align(&a, &b);
        assert_eq!(bb.transforms.len(), 3);
        assert_eq!(bb.transforms[2].weight, 0.0);
        // Transformation 0: linear (nur in a) und julian (nur in b).
        let kinds = |t: &Transform| t.variations.iter().map(|v| v.kind).collect::<Vec<_>>();
        assert_eq!(kinds(&aa.transforms[0]), kinds(&bb.transforms[0]));
        assert_eq!(aa.transforms[0].variations.len(), 2);
        let julian_in_a = aa.transforms[0].variations[1];
        assert_eq!(
            (julian_in_a.kind, julian_in_a.weight),
            (Variation::Julian, 0.0)
        );
    }

    #[test]
    fn different_symmetry_is_written_out() {
        let a = sierpinski();
        let mut b = sierpinski();
        b.symmetry = 3;
        let (aa, bb) = align(&a, &b);
        assert_eq!((aa.symmetry, bb.symmetry), (0, 0));
        // 3 eigene + 2 Drehungen.
        assert_eq!(bb.transforms.len(), 5);
        assert_eq!(aa.transforms.len(), 5);
        assert_eq!(aa.transforms[4].weight, 0.0);
    }

    #[test]
    fn final_transform_appears_from_nothing() {
        let a = sierpinski();
        let mut b = sierpinski();
        b.final_transform = Some(Transform {
            variations: vec![WeightedVariation::new(Variation::Spherical, 1.0)],
            ..identity_transform()
        });
        let mid = interpolate(&a, &b, 0.5);
        let f = mid
            .final_transform
            .as_ref()
            .expect("Final Transform auf halbem Weg");
        let weights: Vec<(Variation, f64)> =
            f.variations.iter().map(|v| (v.kind, v.weight)).collect();
        assert_eq!(
            weights,
            [(Variation::Linear, 0.5), (Variation::Spherical, 0.5)]
        );
        mid.validate().unwrap();
    }

    #[test]
    fn camera_zooms_geometrically() {
        let mut a = sierpinski();
        let mut b = sierpinski();
        a.camera.width = 1.0;
        b.camera.width = 4.0;
        a.camera.rotation = 170.0;
        b.camera.rotation = -170.0;
        let mid = interpolate(&a, &b, 0.5);
        assert!(close(mid.camera.width, 2.0));
        // Über 180°, nicht zurück über 0°.
        assert!(close(mid.camera.rotation, 180.0), "{}", mid.camera.rotation);
    }

    #[test]
    fn sequence_counts_and_order() {
        let keys = [sierpinski(), spiral()];
        let seq = Sequence {
            loop_frames: 4,
            transition_frames: 3,
            closed: false,
        };
        assert_eq!(seq.frame_count(2), 4 + 3 + 4);
        // Bild 0: erstes Schlüsselbild ungedreht.
        same_look(&seq.frame(&keys, 0), &keys[0]);
        // Bild 4: Beginn des Übergangs, also wieder das erste.
        same_look(&seq.frame(&keys, 4), &keys[0]);
        // Bild 7: zweites Schlüsselbild ungedreht.
        same_look(&seq.frame(&keys, 7), &keys[1]);

        let closed = Sequence {
            closed: true,
            ..seq
        };
        assert_eq!(closed.frame_count(2), 2 * (4 + 3));
        // Der letzte Übergang führt zurück zum ersten Schlüsselbild.
        let last = closed.frame(&keys, 13);
        assert_eq!(
            last.transforms.len(),
            align(&keys[1], &keys[0]).0.transforms.len()
        );

        let only_transitions = Sequence {
            loop_frames: 0,
            transition_frames: 5,
            closed: false,
        };
        assert_eq!(only_transitions.frame_count(3), 2 * 5 + 1);
        same_look(&only_transitions.frame(&keys, 5), &keys[1]);
    }

    #[test]
    fn every_frame_is_valid() {
        let keys = [sierpinski(), spiral()];
        let seq = Sequence {
            loop_frames: 3,
            transition_frames: 5,
            closed: true,
        };
        for f in 0..seq.frame_count(keys.len()) {
            seq.frame(&keys, f).validate().unwrap();
        }
    }

    #[test]
    fn time_between_frames() {
        let keys = [sierpinski(), spiral()];
        let seq = Sequence {
            loop_frames: 4,
            transition_frames: 4,
            closed: true,
        };
        // Ganze Zahlen sind die Bilder selbst.
        same_look(&seq.scene_at(&keys, 3.0), &seq.frame(&keys, 3));
        // In der Drehung: halbes Bild = halber Winkel (90° pro Bild).
        same_look(
            &seq.scene_at(&keys, 1.5),
            &rotated(&keys[0], 1.5 * PI / 2.0),
        );
        // Endlosschleife: vor dem Anfang geht es am Ende weiter.
        same_look(&seq.scene_at(&keys, -0.5), &seq.scene_at(&keys, 15.5));
        same_look(&seq.scene_at(&keys, 16.0), &seq.frame(&keys, 0));

        // Ohne Schleife bleibt die Zeit am Anfang stehen.
        let open = Sequence {
            closed: false,
            ..seq
        };
        same_look(&open.scene_at(&keys, -0.5), &keys[0]);
    }

    #[test]
    fn blur_times_are_centred_on_the_frame() {
        assert_eq!(MotionBlur::default().times(7), vec![7.0]);
        let blur = MotionBlur {
            samples: 4,
            shutter: 0.5,
        };
        let times = blur.times(7);
        assert_eq!(times.len(), 4);
        // Gleiche Abstände, Mitte genau beim Bild, Spanne kürzer als der
        // Verschluss (jeder Zeitpunkt steht für die Mitte seines Abschnitts).
        assert!(close(times.iter().sum::<f64>() / 4.0, 7.0));
        assert!(close(times[1] - times[0], 0.125));
        assert!(close(times[3] - times[0], 0.375));
    }

    #[test]
    fn blurred_scenes_share_filter_and_tone_map() {
        let mut keys = [sierpinski(), spiral()];
        keys[1].tone_map.brightness *= 3.0;
        keys[1].filter.spatial_radius *= 2.0;
        let seq = Sequence {
            loop_frames: 0,
            transition_frames: 2,
            closed: false,
        };
        let blur = MotionBlur {
            samples: 5,
            shutter: 1.0,
        };
        let center = seq.frame(&keys, 1);
        let samples = seq.blurred(&keys, 1, blur);
        assert_eq!(samples.len(), 5);
        for s in &samples {
            assert_eq!(s.filter, center.filter);
            assert_eq!(s.tone_map, center.tone_map);
        }
        // Die Bewegung selbst ist aber verschieden.
        assert_ne!(samples[0].transforms, samples[4].transforms);
    }

    #[test]
    fn animation_file_round_trip() {
        let anim = Animation {
            keys: vec![sierpinski(), spiral()],
            motion_blur: 4,
            ..Animation::default()
        };
        anim.validate().unwrap();
        let text = serde_json::to_string(&anim).unwrap();
        let back: Animation = serde_json::from_str(&text).unwrap();
        assert_eq!(back, anim);
        assert_eq!(anim.frame_count(), 2 * (120 + 60));
        assert!(close(anim.seconds(), 12.0));

        // Fehlen die optionalen Felder, gelten die Standardwerte.
        let minimal =
            r#"{"format_version":1,"keys":[],"loop_frames":10,"transition_frames":5,"fps":25}"#;
        let m: Animation = serde_json::from_str(minimal).unwrap();
        assert_eq!((m.closed, m.motion_blur, m.shutter), (false, 1, 0.5));

        let bad = Animation { fps: 0.0, ..anim };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn smooth_starts_and_stops_gently() {
        assert_eq!(smooth(0.0), 0.0);
        assert_eq!(smooth(1.0), 1.0);
        assert!(close(smooth(0.5), 0.5));
        // Am Anfang langsamer als geradlinig.
        assert!(smooth(0.1) < 0.1);
    }
}
