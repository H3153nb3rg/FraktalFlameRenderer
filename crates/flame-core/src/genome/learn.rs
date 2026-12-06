//! Lernen aus der Auswahl: Welche Variationen gefallen, welche nicht.
//!
//! Im Editor zeigt das Fenster „Varianten“ neun Bilder, und man klickt das
//! schönste an. Jede solche Wahl ist ein kleines Urteil: Die gewählte Szene
//! hat gewonnen, die anderen acht nicht. [`Preferences`] zählt mit, wie oft
//! eine Variation gezeigt und wie oft sie gewählt wurde, und macht daraus
//! einen [`Bias`]: einen Faktor je Variation, mit dem [`super::taste`] ihr
//! Gewicht beim Würfeln multipliziert.
//!
//! Zwei Dinge halten den Tunnelblick in Schach:
//!
//! 1. Die Faktoren sind begrenzt (¼ bis 4). Nichts verschwindet ganz,
//!    nichts verdrängt alles andere.
//! 2. [`Preferences::explore`] liefert einen zweiten Bias für „Neuland“:
//!    Er bevorzugt, was bisher *selten gezeigt* wurde, egal ob es gefiel.
//!    Der Editor würfelt damit ein paar der neun Varianten.
//!
//! Außerdem verblasst Altes: Vor jeder neuen Wahl werden alle Zählungen
//! mit [`DECAY`] multipliziert. Was vor hundert Runden gefiel, zählt dann
//! kaum noch; der Geschmack darf sich ändern.
//!
//! Die Rechnung im Einzelnen, für eine Variation v:
//!
//! - `shown`: wie viele gezeigte Szenen v enthielten,
//! - `chosen`: wie viele davon gewählt wurden,
//! - `p`: wie oft überhaupt eine gezeigte Szene gewählt wird (etwa 1/9).
//!
//! Gefiele v nicht besser als der Durchschnitt, würden etwa `shown · p`
//! davon gewählt. Das Verhältnis `chosen / (shown · p)` heißt hier
//! „Vorliebe“: 1 ist neutral, 2 heißt doppelt so oft gewählt wie erwartet.
//! Damit drei Klicks nicht gleich alles umwerfen, kommt eine Vorannahme
//! dazu: [`PRIOR`] gedachte Szenen, die genau durchschnittlich abschnitten.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Scene, Variation};

/// Vor jeder neuen Wahl werden alle Zählungen damit multipliziert. Nach
/// etwa 23 Runden zählt eine Wahl noch halb so viel (0,97²³ ≈ 0,5).
pub const DECAY: f64 = 0.97;

/// Gedachte durchschnittliche Szenen je Variation, damit wenige Klicks noch
/// nicht viel bewirken. Eine Runde hat neun Szenen.
pub const PRIOR: f64 = 9.0;

/// Grenzen für den Faktor, mit dem eine Variation öfter oder seltener kommt.
pub const MIN_FACTOR: f64 = 0.25;
pub const MAX_FACTOR: f64 = 4.0;

const N: usize = Variation::ALL.len();

/// Ein Faktor je Variation fürs Würfeln, in der Reihenfolge von
/// [`Variation::ALL`]. `Copy`, weil es nur 47 Zahlen sind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bias {
    factors: [f64; N],
}

impl Bias {
    /// Alle Faktoren 1: würfeln wie ohne Lernen.
    pub const NEUTRAL: Bias = Bias { factors: [1.0; N] };

    pub fn factor(&self, v: Variation) -> f64 {
        self.factors[index(v)]
    }
}

impl Default for Bias {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

/// Position in [`Variation::ALL`].
fn index(v: Variation) -> usize {
    Variation::ALL
        .iter()
        .position(|&x| x == v)
        .expect("jede Variation steht in ALL")
}

/// Eine Variation und ihre Vorliebe (siehe [`Preferences::liking`]).
pub type Liking = (Variation, f64);

/// Zählung für eine Variation (Kommazahlen wegen [`DECAY`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Tally {
    pub shown: f64,
    pub chosen: f64,
}

/// Was das Genom aus den bisherigen Wahlen gelernt hat. Wird als JSON
/// gespeichert; die Variationen stehen dort mit Namen, damit die Datei auch
/// nach dem Hinzufügen neuer Variationen passt.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Preferences {
    /// Anzahl der Wahlen (verblasst mit).
    pub rounds: f64,
    /// Alle gezeigten Szenen zusammen.
    pub total: Tally,
    pub variations: BTreeMap<String, Tally>,
}

impl Preferences {
    /// Merkt sich eine Wahl: `shown` sind alle gezeigten Szenen, `chosen`
    /// die Nummer der gewählten darin.
    pub fn record(&mut self, shown: &[&Scene], chosen: usize) {
        self.fade();
        self.rounds += 1.0;
        for (i, scene) in shown.iter().enumerate() {
            let won = f64::from(u8::from(i == chosen));
            self.total.shown += 1.0;
            self.total.chosen += won;
            for v in features(scene) {
                let t = self.variations.entry(v.name().to_string()).or_default();
                t.shown += 1.0;
                t.chosen += won;
            }
        }
    }

    /// Alle Zählungen ein wenig verblassen lassen.
    fn fade(&mut self) {
        self.rounds *= DECAY;
        for t in std::iter::once(&mut self.total).chain(self.variations.values_mut()) {
            t.shown *= DECAY;
            t.chosen *= DECAY;
        }
    }

    fn tally(&self, v: Variation) -> Tally {
        self.variations.get(v.name()).copied().unwrap_or_default()
    }

    /// Wie oft überhaupt eine gezeigte Szene gewählt wird.
    fn pick_rate(&self) -> f64 {
        if self.total.shown > 0.0 {
            self.total.chosen / self.total.shown
        } else {
            1.0 / 9.0
        }
    }

    /// Vorliebe für `v`: 1 neutral, größer heißt beliebter (siehe oben).
    pub fn liking(&self, v: Variation) -> f64 {
        let t = self.tally(v);
        let p = self.pick_rate();
        (t.chosen + PRIOR * p) / (p * (t.shown + PRIOR))
    }

    /// Bias aus den Vorlieben, begrenzt auf [`MIN_FACTOR`] bis [`MAX_FACTOR`].
    pub fn bias(&self) -> Bias {
        let mut factors = [1.0; N];
        for (f, v) in factors.iter_mut().zip(Variation::ALL) {
            *f = self.liking(v).clamp(MIN_FACTOR, MAX_FACTOR);
        }
        Bias { factors }
    }

    /// Bias für „Neuland“: Was selten gezeigt wurde, kommt öfter. Ob es
    /// gefiel, spielt hier keine Rolle. Nie Gezeigtes hat Faktor 1, nach
    /// einer Runde mit v in jeder Szene (9-mal gezeigt) nur noch ½.
    pub fn explore(&self) -> Bias {
        let mut factors = [1.0; N];
        for (f, v) in factors.iter_mut().zip(Variation::ALL) {
            *f = PRIOR / (PRIOR + self.tally(v).shown);
        }
        Bias { factors }
    }

    /// Die `n` beliebtesten und die `n` unbeliebtesten Variationen unter
    /// denen, die schon mindestens eine Runde lang zu sehen waren.
    pub fn extremes(&self, n: usize) -> (Vec<Liking>, Vec<Liking>) {
        let mut seen: Vec<(Variation, f64)> = Variation::ALL
            .into_iter()
            .filter(|&v| self.tally(v).shown >= 3.0)
            .map(|v| (v, self.liking(v)))
            .collect();
        seen.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top = seen.iter().take(n).copied().filter(|x| x.1 > 1.0).collect();
        let bottom = seen
            .iter()
            .rev()
            .take(n)
            .copied()
            .filter(|x| x.1 < 1.0)
            .collect();
        (top, bottom)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Die Variationen, die in einer Szene tatsächlich wirken (Gewicht nicht 0),
/// jede nur einmal. Ein `BTreeSet` ist eine sortierte Menge ohne Doppelte.
pub fn features(scene: &Scene) -> BTreeSet<Variation> {
    scene
        .transforms
        .iter()
        .chain(scene.final_transform.as_ref())
        .flat_map(|t| &t.variations)
        .filter(|v| v.weight != 0.0)
        .map(|v| v.kind)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WeightedVariation;

    /// Eine Szene mit genau diesen Variationen.
    fn with(kinds: &[Variation]) -> Scene {
        let mut s: Scene =
            serde_json::from_str(include_str!("../../../../examples/sierpinski.json")).unwrap();
        s.transforms[0].variations = kinds
            .iter()
            .map(|&k| WeightedVariation::new(k, 1.0))
            .collect();
        for t in &mut s.transforms[1..] {
            t.variations = vec![WeightedVariation::new(kinds[0], 1.0)];
        }
        s
    }

    /// Eine Runde: neun Szenen, `win` enthält `liked`, die anderen nicht.
    fn round(p: &mut Preferences, liked: Variation, other: Variation) {
        let winner = with(&[liked]);
        let losers: Vec<Scene> = (0..8).map(|_| with(&[other])).collect();
        let mut shown: Vec<&Scene> = losers.iter().collect();
        shown.insert(4, &winner);
        p.record(&shown, 4);
    }

    #[test]
    fn nothing_learned_is_neutral() {
        let p = Preferences::default();
        assert_eq!(p.bias(), Bias::NEUTRAL);
        assert_eq!(p.explore(), Bias::NEUTRAL);
        assert!((p.liking(Variation::Julian) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn chosen_variations_rise_and_others_fall() {
        let mut p = Preferences::default();
        for _ in 0..10 {
            round(&mut p, Variation::Julian, Variation::Blur);
        }
        let bias = p.bias();
        assert!(bias.factor(Variation::Julian) > 2.0, "{bias:?}");
        assert!(bias.factor(Variation::Blur) < 1.0);
        // Nie gezeigt: unverändert.
        assert!((bias.factor(Variation::Swirl) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn factors_stay_within_limits() {
        let mut p = Preferences::default();
        for _ in 0..500 {
            round(&mut p, Variation::Julian, Variation::Blur);
        }
        let bias = p.bias();
        assert_eq!(bias.factor(Variation::Julian), MAX_FACTOR);
        assert!(bias.factor(Variation::Blur) >= MIN_FACTOR);
    }

    #[test]
    fn a_single_click_changes_little() {
        let mut p = Preferences::default();
        round(&mut p, Variation::Julian, Variation::Blur);
        let f = p.bias().factor(Variation::Julian);
        assert!(f > 1.0 && f < 2.0, "{f}");
    }

    #[test]
    fn explore_favours_the_unseen() {
        let mut p = Preferences::default();
        for _ in 0..5 {
            round(&mut p, Variation::Julian, Variation::Blur);
        }
        let e = p.explore();
        // Blur wurde ständig gezeigt, Julian einmal je Runde, Swirl nie.
        assert!(e.factor(Variation::Swirl) > e.factor(Variation::Julian));
        assert!(e.factor(Variation::Julian) > e.factor(Variation::Blur));
    }

    #[test]
    fn old_choices_fade() {
        let mut p = Preferences::default();
        for _ in 0..20 {
            round(&mut p, Variation::Julian, Variation::Blur);
        }
        let before = p.liking(Variation::Julian);
        // Danach gefällt nur noch Blur.
        for _ in 0..100 {
            round(&mut p, Variation::Blur, Variation::Julian);
        }
        assert!(p.liking(Variation::Julian) < 1.0 && before > 1.0);
        assert!(p.rounds < 40.0, "{}", p.rounds);
    }

    #[test]
    fn learned_bias_shows_up_in_new_scenes() {
        use crate::rng::Rng;
        let mut p = Preferences::default();
        for _ in 0..30 {
            round(&mut p, Variation::Julian, Variation::Linear);
        }
        // Bei 68 Variationen kommt julian auch mit Vorliebe nicht in jeder
        // Szene vor; erst über viele Szenen zeigt sich der Unterschied sicher.
        // Deshalb hier `random_scene` direkt, ohne die Probe-Renders von
        // `best_of`, die `random_biased` noch obendrauf macht.
        let count = |bias: &Bias| {
            let mut rng = Rng::new(7);
            (0..200)
                .filter(|_| {
                    let s = super::super::random_scene(&mut rng, bias);
                    features(&s).contains(&Variation::Julian)
                })
                .count()
        };
        let neutral = count(&Bias::NEUTRAL);
        let learned = count(&p.bias());
        assert!(
            learned > 2 * neutral,
            "gelernt {learned}, neutral {neutral}"
        );
    }

    #[test]
    fn features_skip_zero_weights_and_duplicates() {
        let mut s = with(&[Variation::Julian, Variation::Swirl]);
        s.transforms[0].variations[1].weight = 0.0;
        let f = features(&s);
        assert_eq!(f.into_iter().collect::<Vec<_>>(), vec![Variation::Julian]);
    }

    #[test]
    fn extremes_and_round_trip() {
        let mut p = Preferences::default();
        for _ in 0..10 {
            round(&mut p, Variation::Julian, Variation::Blur);
        }
        let (top, bottom) = p.extremes(3);
        assert_eq!(top[0].0, Variation::Julian);
        assert_eq!(bottom[0].0, Variation::Blur);

        let path = std::env::temp_dir().join("flame-core-preferences-test/vorlieben.json");
        p.save(&path).unwrap();
        assert_eq!(Preferences::load(&path).unwrap(), p);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
