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

/// Wie die Übergänge zwischen den Schlüsselbildern verlaufen.
///
/// `#[default]` markiert die Variante, die `Default` (und damit serde bei
/// fehlendem Feld) liefert: Ältere Animationsdateien behalten so ihr
/// Aussehen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Curve {
    /// Je zwei Schlüsselbilder, weich angefahren und abgebremst
    /// ([`smooth`]). Die Bewegung hält bei jedem Schlüsselbild kurz an und
    /// ändert dort oft abrupt die Richtung.
    #[default]
    Smooth,
    /// Catmull-Rom-Spline über die Nachbarn hinweg ([`catmull_rom`]): Die
    /// Bewegung läuft ohne Knick und mit gleichmäßigem Tempo durch die
    /// Schlüsselbilder hindurch. Drehen sich die Schlüsselbilder
    /// (`loop_frames` > 0), steht die Form währenddessen still; dann wird
    /// der Übergang trotzdem weich angefahren, damit es beim Wechsel
    /// zwischen Drehung und Übergang nicht ruckt.
    CatmullRom,
}

/// Wie die Bilder einer Animation aus den Schlüsselbildern entstehen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sequence {
    /// Bilder für eine volle Drehung jedes Schlüsselbilds (0 = keine).
    pub loop_frames: u32,
    /// Bilder für den Übergang von einem Schlüsselbild zum nächsten.
    pub transition_frames: u32,
    /// Am Ende zurück zum ersten Schlüsselbild, für eine Endlosschleife.
    pub closed: bool,
    /// Verlauf der Übergänge.
    pub curve: Curve,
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
                    let t = f / transition_frames;
                    return match self.curve {
                        Curve::Smooth => interpolate(key, next, smooth(t)),
                        Curve::CatmullRom => {
                            let [p0, p3] = self.neighbours(keys, i);
                            let t = if self.loop_frames > 0 { smooth(t) } else { t };
                            blend(&[p0, key, next, p3], &catmull_rom(t))
                        }
                    };
                }
                f -= transition_frames;
            }
        }
        // Nur das zusätzliche letzte Bild (siehe `frame_count`) oder ein
        // Zeitpunkt am Ende.
        keys[keys.len() - 1].clone()
    }

    /// Für den Übergang von Schlüsselbild `i` zum nächsten: das davor und
    /// das übernächste. Am Rand einer offenen Animation fehlen sie; dann
    /// steht das Randbild selbst dort (wie in flam3), und der Spline läuft
    /// dort sanft aus.
    fn neighbours<'a>(&self, keys: &'a [Scene], i: usize) -> [&'a Scene; 2] {
        let n = keys.len();
        let at = |k: usize| &keys[k % n];
        if self.closed {
            // `+ n` vor dem `- 1`, damit bei i = 0 nichts unter null fällt.
            [at(i + n - 1), at(i + 2)]
        } else {
            [&keys[i.saturating_sub(1)], &keys[(i + 2).min(n - 1)]]
        }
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
    /// Verlauf der Übergänge; fehlt das Feld (ältere Dateien), wie bisher.
    #[serde(default)]
    pub curve: Curve,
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
            curve: Curve::default(),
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
            curve: self.curve,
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
    blend(&[a, b], &[1.0 - t, t])
}

/// Mischt mehrere Szenen mit Gewichten, die zusammen 1 ergeben. Mit zwei
/// Szenen ist das ein gewöhnliches Überblenden ([`interpolate`]), mit vier
/// ein Catmull-Rom-Spline ([`catmull_rom`]).
///
/// Jede Zahl der Szene wird zur gewichteten Summe Σ cᵢ·xᵢ. Ausnahmen wie
/// beim Überblenden: Affinen und Kamerabreite über Winkel und Logarithmus
/// (siehe [`interpolate_affine`]). Weil Catmull-Rom-Gewichte auch negativ
/// sein können, schießt eine Zahl kurz über ihre Schlüsselbilder hinaus;
/// Werte mit festen Grenzen (Farben, Deckkraft, Gewicht ≥ 0) werden darum
/// in ihre Grenzen zurückgeholt.
///
/// Name und Bildgröße kommen von der Szene mit dem größten Gewicht.
pub fn blend(scenes: &[&Scene], weights: &[f64]) -> Scene {
    assert!(!scenes.is_empty() && scenes.len() == weights.len());
    let s = align_all(scenes);
    let c = weights;
    // Die Szene mit dem größten Gewicht. `max_by` braucht einen Vergleich;
    // `total_cmp` vergleicht f64 auch dann, wenn NaN vorkommen könnte.
    let main = (0..c.len())
        .max_by(|&i, &j| c[i].total_cmp(&c[j]))
        .unwrap_or(0);
    let mix = |f: &dyn Fn(&Scene) -> f64| -> f64 { s.iter().zip(c).map(|(x, w)| w * f(x)).sum() };

    let transforms = (0..s[0].transforms.len())
        .map(|k| {
            let ts: Vec<&Transform> = s.iter().map(|x| &x.transforms[k]).collect();
            blend_transform(&ts, c)
        })
        .collect();
    let final_transform = if s[0].final_transform.is_some() {
        let ts: Vec<&Transform> = s
            .iter()
            .filter_map(|x| x.final_transform.as_ref())
            .collect();
        Some(blend_transform(&ts, c))
    } else {
        None
    };
    let xaos = s[0].xaos.as_ref().map(|first| {
        let n = first.len();
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| mix(&|x| x.xaos.as_ref().map_or(1.0, |m| m[i][j])).max(0.0))
                    .collect()
            })
            .collect()
    });
    Scene {
        format_version: s[0].format_version,
        name: s[main].name.clone(),
        camera: blend_camera(&s, c),
        transforms,
        final_transform,
        xaos,
        symmetry: s[0].symmetry,
        palette: blend_palette(&s, c),
        tone_map: ToneMap {
            brightness: mix(&|x| x.tone_map.brightness).max(0.0),
            gamma: mix(&|x| x.tone_map.gamma).max(0.01),
            gamma_threshold: mix(&|x| x.tone_map.gamma_threshold).max(0.0),
            vibrancy: mix(&|x| x.tone_map.vibrancy).clamp(0.0, 1.0),
            background: [0, 1, 2].map(|i| mix(&|x| x.tone_map.background[i]).clamp(0.0, 1.0)),
        },
        filter: Filter {
            spatial_radius: mix(&|x| x.filter.spatial_radius).max(0.0),
            estimator_radius: mix(&|x| x.filter.estimator_radius).max(0.0),
            estimator_minimum: mix(&|x| x.filter.estimator_minimum).max(0.0),
            estimator_curve: mix(&|x| x.filter.estimator_curve).max(0.0),
        },
        size: s[main].size,
    }
}

/// Gewichte für einen Catmull-Rom-Spline durch vier Schlüsselbilder
/// p₀ … p₃ an der Stelle `t` zwischen p₁ (t = 0) und p₂ (t = 1).
///
/// Der Spline läuft genau durch p₁ und p₂. Seine Richtung dort hängt auch
/// von den Nachbarn ab: In p₁ zeigt er von p₀ nach p₂. Darum geht die
/// Bewegung ohne Knick und ohne Halt von einem Abschnitt in den nächsten
/// über. Die Gewichte ergeben zusammen immer 1; p₀ und p₃ bekommen
/// zwischendurch leicht negative.
pub fn catmull_rom(t: f64) -> [f64; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        0.5 * (-t + 2.0 * t2 - t3),
        0.5 * (2.0 - 5.0 * t2 + 3.0 * t3),
        0.5 * (t + 4.0 * t2 - 3.0 * t3),
        0.5 * (-t2 + t3),
    ]
}

/// Bringt zwei Szenen auf denselben Aufbau, ohne ihr Aussehen zu ändern,
/// siehe [`align_all`].
pub fn align(a: &Scene, b: &Scene) -> (Scene, Scene) {
    let mut v = align_all(&[a, b]);
    let b = v.pop().expect("zwei Szenen");
    let a = v.pop().expect("zwei Szenen");
    (a, b)
}

/// Bringt mehrere Szenen auf denselben Aufbau, ohne ihr Aussehen zu ändern:
///
/// - Verschiedene Symmetrie: Die Symmetrie wird als gewöhnliche
///   Transformationen ausgeschrieben (wie `render` es intern macht).
/// - Verschieden viele Transformationen: Kürzere Listen bekommen Kopien
///   der Gegenstücke (aus der ersten Szene, die eins hat) mit Gewicht 0.
///   Gewicht 0 heißt: wird nie gewählt. Beim Überblenden wächst das
///   Gewicht dann langsam.
/// - Nicht alle Szenen haben einen Final Transform: Die anderen bekommen
///   einen, der nichts tut (`linear` mit Gewicht 1).
/// - Xaos: Fehlt es irgendwo, gilt dort überall 1.
/// - In jeder Transformation dieselben Variationen in derselben
///   Reihenfolge, fehlende mit Gewicht 0 (Parameter vom Gegenstück).
pub fn align_all(scenes: &[&Scene]) -> Vec<Scene> {
    let mut s: Vec<Scene> = scenes.iter().map(|&x| x.clone()).collect();
    // `windows(2)` liefert alle Paare benachbarter Einträge.
    if s.windows(2).any(|w| w[0].symmetry != w[1].symmetry) {
        s.iter_mut().for_each(expand_symmetry);
    }

    let n = s.iter().map(|x| x.transforms.len()).max().unwrap_or(0);
    let had_xaos = s.iter().any(|x| x.xaos.is_some());
    // Vorlage für jede Stelle: die Transformation aus der ersten Szene,
    // die an dieser Stelle eine hat.
    let template: Vec<Transform> = (0..n)
        .map(|k| {
            s.iter()
                .find_map(|x| x.transforms.get(k))
                .cloned()
                .expect("eine Szene hat n Transformationen")
        })
        .collect();
    for x in &mut s {
        let have = x.transforms.len();
        x.transforms
            .extend(template[have..].iter().map(|t| Transform {
                weight: 0.0,
                ..t.clone()
            }));
        if had_xaos {
            x.xaos = Some(padded_xaos(x.xaos.take(), n));
        }
    }

    if s.iter().any(|x| x.final_transform.is_some()) {
        for x in &mut s {
            x.final_transform.get_or_insert_with(identity_transform);
        }
        let mut finals: Vec<&mut Transform> = s
            .iter_mut()
            .filter_map(|x| x.final_transform.as_mut())
            .collect();
        align_variations(&mut finals);
    }
    for k in 0..n {
        let mut ts: Vec<&mut Transform> = s.iter_mut().map(|x| &mut x.transforms[k]).collect();
        align_variations(&mut ts);
    }
    s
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

/// Gleicht die Variationslisten mehrerer Transformationen an.
///
/// Zuerst entsteht eine gemeinsame Liste von Plätzen: die Variationen der
/// ersten Transformation, dann die der nächsten, die noch keinen Platz
/// gleicher Art haben, usw. Danach bekommt jede Transformation genau diese
/// Liste; ihre eigenen Variationen landen auf den passenden Plätzen, die
/// übrigen werden Kopien mit Gewicht 0.
fn align_variations(ts: &mut [&mut Transform]) {
    // Die Plätze, jeweils mit der ersten Variation, die ihn belegt hat.
    let mut slots: Vec<WeightedVariation> = Vec::new();
    // Für jede Transformation: welcher eigene Eintrag auf welchem Platz.
    let mut placed: Vec<Vec<Option<WeightedVariation>>> = Vec::new();
    for t in ts.iter() {
        let mut mine: Vec<Option<WeightedVariation>> = vec![None; slots.len()];
        for v in &t.variations {
            // Ein freier Platz gleicher Art, sonst ein neuer.
            match (0..slots.len()).find(|&i| slots[i].kind == v.kind && mine[i].is_none()) {
                Some(i) => mine[i] = Some(*v),
                None => {
                    slots.push(*v);
                    mine.push(Some(*v));
                }
            }
        }
        placed.push(mine);
    }
    for (t, mine) in ts.iter_mut().zip(placed) {
        t.variations = slots
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                // `flatten` macht aus `Option<Option<_>>` ein `Option<_>`:
                // Plätze hinter dem Ende von `mine` sind ebenfalls frei.
                mine.get(i).copied().flatten().unwrap_or(WeightedVariation {
                    weight: 0.0,
                    ..*slot
                })
            })
            .collect();
    }
    // Eine Post-Affine nur auf manchen Seiten: Die anderen bekommen die
    // neutrale.
    if ts.iter().any(|t| t.post.is_some()) {
        for t in ts.iter_mut() {
            t.post.get_or_insert(Affine::IDENTITY);
        }
    }
}

/// Gleich aufgebaute Transformationen (siehe [`align_all`]) mischen.
fn blend_transform(ts: &[&Transform], c: &[f64]) -> Transform {
    let mix =
        |f: &dyn Fn(&Transform) -> f64| -> f64 { ts.iter().zip(c).map(|(t, w)| w * f(t)).sum() };
    let pres: Vec<&Affine> = ts.iter().map(|t| &t.pre).collect();
    Transform {
        weight: mix(&|t| t.weight).max(0.0),
        color: mix(&|t| t.color).clamp(0.0, 1.0),
        color_speed: mix(&|t| t.color_speed).clamp(0.0, 1.0),
        opacity: mix(&|t| t.opacity).clamp(0.0, 1.0),
        pre: blend_affine(&pres, c),
        variations: (0..ts[0].variations.len())
            .map(|k| {
                let mut params = [0.0; MAX_PARAMS];
                for (i, p) in params.iter_mut().enumerate() {
                    *p = mix(&|t| t.variations[k].params[i]);
                }
                WeightedVariation {
                    kind: ts[0].variations[k].kind,
                    weight: mix(&|t| t.variations[k].weight),
                    params,
                }
            })
            .collect(),
        post: if ts[0].post.is_some() {
            let posts: Vec<&Affine> = ts.iter().filter_map(|t| t.post.as_ref()).collect();
            Some(blend_affine(&posts, c))
        } else {
            None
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
    blend_affine(&[x, y], &[1.0 - t, t])
}

/// Wie [`interpolate_affine`], für beliebig viele Affinen mit Gewichten.
fn blend_affine(xs: &[&Affine], c: &[f64]) -> Affine {
    let first: Vec<(f64, f64)> = xs.iter().map(|x| (x.a, x.d)).collect();
    let second: Vec<(f64, f64)> = xs.iter().map(|x| (x.b, x.e)).collect();
    let (a, d) = blend_column(&first, c);
    let (b, e) = blend_column(&second, c);
    Affine {
        a,
        b,
        c: xs.iter().zip(c).map(|(x, w)| w * x.c).sum(),
        d,
        e,
        f: xs.iter().zip(c).map(|(x, w)| w * x.f).sum(),
    }
}

fn blend_column(cols: &[(f64, f64)], c: &[f64]) -> (f64, f64) {
    // Ist eine Spalte (fast) null, hat sie keinen sinnvollen Winkel, und ihr
    // Logarithmus wäre -∞. Dann geradlinig, wie flam3 es auch macht.
    if cols.iter().any(|p| p.0.hypot(p.1) < 1e-4) {
        let x = cols.iter().zip(c).map(|(p, w)| w * p.0).sum();
        let y = cols.iter().zip(c).map(|(p, w)| w * p.1).sum();
        return (x, y);
    }
    // Winkel nacheinander „abwickeln“: jeder liegt höchstens π vom
    // vorigen entfernt, also immer der kürzere Weg um den Kreis.
    let mut angles = Vec::with_capacity(cols.len());
    for p in cols {
        let mut w = p.1.atan2(p.0);
        if let Some(&prev) = angles.last() {
            if w - prev > PI {
                w -= 2.0 * PI;
            } else if w - prev <= -PI {
                w += 2.0 * PI;
            }
        }
        angles.push(w);
    }
    let angle: f64 = angles.iter().zip(c).map(|(a, w)| w * a).sum();
    let log_length: f64 = cols
        .iter()
        .zip(c)
        .map(|(p, w)| w * p.0.hypot(p.1).ln())
        .sum();
    let length = log_length.exp();
    (length * angle.cos(), length * angle.sin())
}

/// Kamera: Mitte geradlinig, Breite geometrisch (Zoomen fühlt sich so
/// gleichmäßig an), Drehung auf dem kürzeren Weg.
fn blend_camera(s: &[Scene], c: &[f64]) -> Camera {
    let mut rotations: Vec<f64> = Vec::with_capacity(s.len());
    for x in s {
        let mut r = x.camera.rotation;
        if let Some(&prev) = rotations.last() {
            while r - prev > 180.0 {
                r -= 360.0;
            }
            while r - prev < -180.0 {
                r += 360.0;
            }
        }
        rotations.push(r);
    }
    let mix = |f: &dyn Fn(&Scene) -> f64| -> f64 { s.iter().zip(c).map(|(x, w)| w * f(x)).sum() };
    Camera {
        center: Point::new(mix(&|x| x.camera.center.x), mix(&|x| x.camera.center.y)),
        width: mix(&|x| x.camera.width.ln()).exp(),
        rotation: rotations.iter().zip(c).map(|(r, w)| w * r).sum(),
    }
}

/// Paletten Farbe für Farbe mischen (in RGB; flam3 nimmt meist HSV, das
/// erzeugt aber unterwegs leicht fremde Farbtöne). Sind sie verschieden
/// lang, werden alle auf die Länge der ersten umgerechnet.
fn blend_palette(s: &[Scene], c: &[f64]) -> Vec<[f64; 3]> {
    let n = s[0].palette.len();
    (0..n)
        .map(|i| {
            let x = if n > 1 {
                i as f64 / (n - 1) as f64
            } else {
                0.0
            };
            let mut rgb = [0.0; 3];
            for (scene, w) in s.iter().zip(c) {
                let col = palette_at(&scene.palette, x);
                for k in 0..3 {
                    rgb[k] += w * col[k];
                }
            }
            rgb.map(|v| v.clamp(0.0, 1.0))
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
    fn catmull_rom_weights() {
        assert_eq!(catmull_rom(0.0), [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(catmull_rom(1.0), [0.0, 0.0, 1.0, 0.0]);
        for i in 0..=10 {
            let c = catmull_rom(f64::from(i) / 10.0);
            assert!(close(c.iter().sum(), 1.0), "{c:?}");
        }
    }

    /// Vier Schlüsselbilder, deren Kamera gleichmäßig nach rechts wandert.
    fn walking(curve: Curve) -> (Vec<Scene>, Sequence) {
        let keys = (0..4)
            .map(|i| {
                let mut s = sierpinski();
                s.camera.center = Point::new(f64::from(i), 0.0);
                s
            })
            .collect();
        let sequence = Sequence {
            loop_frames: 0,
            transition_frames: 10,
            closed: false,
            curve,
        };
        (keys, sequence)
    }

    #[test]
    fn spline_runs_through_the_keys_without_stopping() {
        let (keys, sequence) = walking(Curve::CatmullRom);
        let x = |time: f64| sequence.scene_at(&keys, time).camera.center.x;
        // Durch die Schlüsselbilder hindurch …
        for (i, key) in keys.iter().enumerate() {
            same_look(&sequence.frame(&keys, 10 * i as u32), key);
            assert!(close(x(10.0 * i as f64), i as f64));
        }
        // … und im mittleren Abschnitt (Nachbarn auf beiden Seiten) mit
        // gleichmäßigem Tempo: Catmull-Rom gibt gleich verteilte Punkte auf
        // einer Geraden exakt wieder.
        for f in 10..=20 {
            let f = f64::from(f);
            assert!(close(x(f), f / 10.0), "Bild {f}: {}", x(f));
        }
        // Am Schlüsselbild 1 vorbei ohne Halt: Tempo kurz davor und kurz
        // danach gleich, 0,1 pro Bild wie mitten im Abschnitt.
        let speed = (x(10.01) - x(9.99)) / 0.02;
        assert!((speed - 0.1).abs() < 1e-3, "{speed}");

        // Zum Vergleich der weiche Übergang je Paar: dort steht die Kamera
        // am Schlüsselbild fast still.
        let (keys, smooth) = walking(Curve::Smooth);
        let x = |time: f64| smooth.scene_at(&keys, time).camera.center.x;
        assert!((x(10.01) - x(9.99)) / 0.02 < 1e-3);
    }

    #[test]
    fn spline_in_a_closed_loop_and_overshoot_stays_valid() {
        // Drei sehr verschiedene Schlüsselbilder im Kreis: Unterwegs schießt
        // der Spline über, die Szene muss trotzdem gültig bleiben.
        let mut b = spiral();
        b.tone_map.gamma = 0.5;
        b.palette = vec![[1.0, 1.0, 1.0]; 256];
        let mut c = sierpinski();
        c.palette = vec![[0.0, 0.0, 0.0]; 256];
        let keys = vec![sierpinski(), b, c];
        let sequence = Sequence {
            loop_frames: 0,
            transition_frames: 8,
            closed: true,
            curve: Curve::CatmullRom,
        };
        let n = sequence.frame_count(keys.len());
        assert_eq!(n, 24);
        for f in 0..n {
            let s = sequence.frame(&keys, f);
            s.validate().unwrap();
            assert!(s.palette.iter().flatten().all(|v| (0.0..=1.0).contains(v)));
        }
        // Am Ende wieder beim ersten Schlüsselbild.
        same_look(&sequence.scene_at(&keys, f64::from(n)), &keys[0]);
    }

    #[test]
    fn older_animation_files_keep_the_smooth_curve() {
        let mut json = serde_json::to_value(Animation::default()).unwrap();
        json.as_object_mut().unwrap().remove("curve");
        let a: Animation = serde_json::from_value(json).unwrap();
        assert_eq!(a.curve, Curve::Smooth);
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
            curve: Curve::Smooth,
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
            curve: Curve::Smooth,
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
            curve: Curve::Smooth,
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
            curve: Curve::Smooth,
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
            curve: Curve::Smooth,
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
            curve: Curve::Smooth,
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
            curve: Curve::Smooth,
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
