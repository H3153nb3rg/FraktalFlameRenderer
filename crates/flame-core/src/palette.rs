//! Farbverläufe für die Palette.
//!
//! Die Szene speichert ihre Palette als Liste von Farben (meist 256, wie in
//! flam3), und genau so benutzt sie der Renderer. Zum Bearbeiten ist das
//! unhandlich: Niemand will 256 Farben einzeln einstellen. Ein [`Gradient`]
//! beschreibt deshalb einen Verlauf durch wenige Stützpunkte („Stops“), aus
//! dem dann die 256 Farben berechnet werden ([`Gradient::sample`]).
//!
//! Der umgekehrte Weg geht auch: [`Gradient::approximate`] sucht zu einer
//! fertigen Palette (z. B. aus einer .flame-Datei) wenige Stützpunkte, die
//! sie fast genau nachbilden. So lässt sich auch eine importierte Palette
//! bearbeiten.
//!
//! Farben sind wie in der Szene RGB-Werte von 0 bis 1.

use serde::{Deserialize, Serialize};

use crate::rng::Rng;

/// So viele Farben hat eine Palette, die aus einem Verlauf entsteht.
pub const PALETTE_SIZE: usize = 256;

/// Ein Stützpunkt des Verlaufs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Stop {
    /// Position auf der Palette, 0 (links) bis 1 (rechts).
    pub pos: f64,
    pub color: [f64; 3],
}

/// Ein Farbverlauf durch mindestens einen Stützpunkt, nach Position sortiert.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gradient {
    stops: Vec<Stop>,
}

/// Änderungen, die auf alle Farben auf einmal wirken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Adjust {
    /// Farbton drehen, in Umdrehungen (0,5 = halber Farbkreis).
    pub hue: f64,
    /// Sättigung mal diesen Faktor (1 = unverändert).
    pub saturation: f64,
    /// Helligkeit mal diesen Faktor (1 = unverändert).
    pub brightness: f64,
}

impl Default for Adjust {
    fn default() -> Self {
        Self {
            hue: 0.0,
            saturation: 1.0,
            brightness: 1.0,
        }
    }
}

impl Gradient {
    /// Ein Verlauf aus beliebigen Stützpunkten; sie werden sortiert. Ohne
    /// Stützpunkte gibt es einen Verlauf von Schwarz nach Weiß.
    pub fn new(mut stops: Vec<Stop>) -> Self {
        if stops.is_empty() {
            stops = vec![
                Stop {
                    pos: 0.0,
                    color: [0.0; 3],
                },
                Stop {
                    pos: 1.0,
                    color: [1.0; 3],
                },
            ];
        }
        for s in &mut stops {
            s.pos = s.pos.clamp(0.0, 1.0);
        }
        stops.sort_by(|a, b| a.pos.total_cmp(&b.pos));
        Self { stops }
    }

    /// Gleichmäßig verteilte Farben, die erste links, die letzte rechts.
    pub fn even(colors: &[[f64; 3]]) -> Self {
        let last = colors.len().saturating_sub(1).max(1) as f64;
        Self::new(
            colors
                .iter()
                .enumerate()
                .map(|(i, &color)| Stop {
                    pos: i as f64 / last,
                    color,
                })
                .collect(),
        )
    }

    pub fn stops(&self) -> &[Stop] {
        &self.stops
    }

    /// Die Farbe an Position `t` (0 bis 1), linear zwischen den Nachbarn.
    pub fn color_at(&self, t: f64) -> [f64; 3] {
        // Erster Stützpunkt rechts von t; `partition_point` sucht binär.
        let i = self.stops.partition_point(|s| s.pos <= t);
        if i == 0 {
            return self.stops[0].color;
        }
        if i == self.stops.len() {
            return self.stops[i - 1].color;
        }
        let (a, b) = (self.stops[i - 1], self.stops[i]);
        let f = if b.pos > a.pos {
            (t - a.pos) / (b.pos - a.pos)
        } else {
            0.0
        };
        mix(a.color, b.color, f)
    }

    /// Die Palette mit `n` Farben, wie die Szene sie braucht.
    pub fn sample(&self, n: usize) -> Vec<[f64; 3]> {
        let last = n.saturating_sub(1).max(1) as f64;
        (0..n).map(|i| self.color_at(i as f64 / last)).collect()
    }

    /// Sucht wenige Stützpunkte, die `palette` nachbilden: Keine Farbe
    /// weicht um mehr als `tolerance` (je Kanal) ab, es sei denn, es wären
    /// mehr als `max_stops` Stützpunkte nötig.
    ///
    /// Vorgehen (ähnlich wie Douglas-Peucker für Linienzüge): Anfang und
    /// Ende sind immer Stützpunkte. Dann wird die Farbe gesucht, die am
    /// weitesten vom bisherigen Verlauf abweicht, und als neuer Stützpunkt
    /// aufgenommen, bis alles nah genug ist.
    pub fn approximate(palette: &[[f64; 3]], tolerance: f64, max_stops: usize) -> Self {
        let n = palette.len();
        if n < 2 {
            return Self::even(&[palette.first().copied().unwrap_or([0.0; 3]); 2]);
        }
        let pos = |i: usize| i as f64 / (n - 1) as f64;
        // Indizes der Stützpunkte, sortiert.
        let mut chosen = vec![0, n - 1];
        while chosen.len() < max_stops.max(2) {
            let gradient = Self::new(
                chosen
                    .iter()
                    .map(|&i| Stop {
                        pos: pos(i),
                        color: palette[i],
                    })
                    .collect(),
            );
            // Die schlechteste Stelle: größte Abweichung in einem Kanal.
            let (worst, error) = palette
                .iter()
                .enumerate()
                .map(|(i, &c)| (i, distance(c, gradient.color_at(pos(i)))))
                .fold((0, 0.0), |best, x| if x.1 > best.1 { x } else { best });
            if error <= tolerance {
                break;
            }
            // `binary_search` liefert bei einem fehlenden Wert die Stelle,
            // an der er einsortiert werden muss (`Err(stelle)`).
            if let Err(at) = chosen.binary_search(&worst) {
                chosen.insert(at, worst);
            }
        }
        Self::new(
            chosen
                .into_iter()
                .map(|i| Stop {
                    pos: pos(i),
                    color: palette[i],
                })
                .collect(),
        )
    }

    /// Fügt einen Stützpunkt bei `pos` ein, mit der Farbe, die der Verlauf
    /// dort ohnehin hat. Gibt seinen Index zurück.
    pub fn insert(&mut self, pos: f64) -> usize {
        let pos = pos.clamp(0.0, 1.0);
        let stop = Stop {
            pos,
            color: self.color_at(pos),
        };
        let at = self.stops.partition_point(|s| s.pos <= pos);
        self.stops.insert(at, stop);
        at
    }

    /// Entfernt einen Stützpunkt; der letzte bleibt immer stehen.
    pub fn remove(&mut self, index: usize) {
        if self.stops.len() > 1 && index < self.stops.len() {
            self.stops.remove(index);
        }
    }

    /// Verschiebt einen Stützpunkt. Weil die Liste sortiert bleiben muss,
    /// kann er dabei seinen Index wechseln; der neue wird zurückgegeben.
    pub fn move_stop(&mut self, index: usize, pos: f64) -> usize {
        let mut stop = self.stops.remove(index);
        stop.pos = pos.clamp(0.0, 1.0);
        let at = self.stops.partition_point(|s| s.pos <= stop.pos);
        self.stops.insert(at, stop);
        at
    }

    pub fn set_color(&mut self, index: usize, color: [f64; 3]) {
        if let Some(s) = self.stops.get_mut(index) {
            s.color = color.map(|c| c.clamp(0.0, 1.0));
        }
    }

    /// Spiegelt den Verlauf: links wird rechts.
    pub fn reverse(&mut self) {
        for s in &mut self.stops {
            s.pos = 1.0 - s.pos;
        }
        self.stops.reverse();
    }

    /// Ein neuer Verlauf mit veränderten Farbtönen, Sättigung und Helligkeit.
    pub fn adjusted(&self, adjust: Adjust) -> Self {
        let stops = self
            .stops
            .iter()
            .map(|s| {
                let [h, sat, v] = rgb_to_hsv(s.color);
                Stop {
                    pos: s.pos,
                    color: hsv_to_rgb(
                        h + adjust.hue,
                        (sat * adjust.saturation).clamp(0.0, 1.0),
                        (v * adjust.brightness).clamp(0.0, 1.0),
                    ),
                }
            })
            .collect();
        Self { stops }
    }

    /// Ein zufälliger Verlauf durch 3 bis 5 Farben mit ähnlichem Farbton.
    pub fn random(rng: &mut Rng) -> Self {
        let stops = 3 + ((rng.next_f64() * 3.0) as usize).min(2);
        let hue = rng.next_f64();
        // Wie weit sich der Farbton über die Palette dreht (bis zu einer
        // halben Runde im Farbkreis).
        let turn = 0.5 * rng.next_signed();
        let colors: Vec<[f64; 3]> = (0..stops)
            .map(|k| {
                let h = hue + turn * k as f64 / (stops - 1) as f64;
                let s = 0.5 + 0.5 * rng.next_f64();
                let v = 0.3 + 0.7 * rng.next_f64();
                hsv_to_rgb(h, s, v)
            })
            .collect();
        Self::even(&colors)
    }
}

/// Fertige Verläufe zum Auswählen.
pub fn presets() -> Vec<(&'static str, Gradient)> {
    let g = Gradient::even;
    vec![
        (
            "Feuer",
            g(&[
                [0.0, 0.0, 0.0],
                [0.5, 0.05, 0.0],
                [0.95, 0.35, 0.0],
                [1.0, 0.8, 0.2],
                [1.0, 1.0, 0.85],
            ]),
        ),
        (
            "Eis",
            g(&[
                [0.0, 0.02, 0.1],
                [0.05, 0.25, 0.55],
                [0.3, 0.65, 0.9],
                [0.85, 0.95, 1.0],
            ]),
        ),
        (
            "Gold",
            g(&[
                [0.15, 0.08, 0.0],
                [0.6, 0.4, 0.1],
                [0.95, 0.8, 0.4],
                [1.0, 0.95, 0.8],
            ]),
        ),
        (
            "Regenbogen",
            Gradient::new(
                (0..7)
                    .map(|k| Stop {
                        pos: f64::from(k) / 6.0,
                        color: hsv_to_rgb(f64::from(k) / 7.0, 0.9, 1.0),
                    })
                    .collect(),
            ),
        ),
        (
            "Violett",
            g(&[
                [0.05, 0.0, 0.15],
                [0.4, 0.1, 0.6],
                [0.9, 0.4, 0.8],
                [1.0, 0.85, 0.95],
            ]),
        ),
        ("Graustufen", g(&[[0.05; 3], [1.0; 3]])),
    ]
}

/// Linear zwischen zwei Farben mischen, `f` von 0 (nur `a`) bis 1 (nur `b`).
fn mix(a: [f64; 3], b: [f64; 3], f: f64) -> [f64; 3] {
    std::array::from_fn(|c| a[c] + (b[c] - a[c]) * f)
}

/// Größte Abweichung in einem Kanal.
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f64::max)
}

/// Farbton `h` (in Umdrehungen, beliebig groß), Sättigung und Helligkeit in
/// [0, 1] nach RGB.
pub fn hsv_to_rgb(h: f64, s: f64, v: f64) -> [f64; 3] {
    let h = h.rem_euclid(1.0) * 6.0;
    let sector = h as u32;
    let f = h - f64::from(sector);
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    match sector {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// RGB nach Farbton (in Umdrehungen, 0 bis 1), Sättigung und Helligkeit.
pub fn rgb_to_hsv([r, g, b]: [f64; 3]) -> [f64; 3] {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let hue = if delta <= 0.0 {
        0.0 // Grau: Der Farbton ist egal.
    } else if max == r {
        ((g - b) / delta).rem_euclid(6.0)
    } else if max == g {
        (b - r) / delta + 2.0
    } else {
        (r - g) / delta + 4.0
    };
    let saturation = if max > 0.0 { delta / max } else { 0.0 };
    [hue / 6.0, saturation, max]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f64; 3], b: [f64; 3]) -> bool {
        distance(a, b) < 1e-9
    }

    #[test]
    fn sample_hits_the_stops() {
        let g = Gradient::even(&[[0.0; 3], [1.0, 0.0, 0.0], [1.0; 3]]);
        let p = g.sample(5);
        assert!(close(p[0], [0.0; 3]));
        assert!(close(p[1], [0.5, 0.0, 0.0]));
        assert!(close(p[2], [1.0, 0.0, 0.0]));
        assert!(close(p[4], [1.0; 3]));
    }

    #[test]
    fn outside_the_stops_the_color_is_held() {
        let g = Gradient::new(vec![Stop {
            pos: 0.5,
            color: [0.2, 0.4, 0.6],
        }]);
        assert!(close(g.color_at(0.0), [0.2, 0.4, 0.6]));
        assert!(close(g.color_at(1.0), [0.2, 0.4, 0.6]));
    }

    #[test]
    fn approximate_a_smooth_palette_with_few_stops() {
        let original = Gradient::even(&[[0.0; 3], [0.9, 0.1, 0.0], [0.2, 0.3, 1.0]]);
        let palette = original.sample(PALETTE_SIZE);
        let g = Gradient::approximate(&palette, 0.01, 32);
        assert!(g.stops().len() <= 4, "{} Stützpunkte", g.stops().len());
        let again = g.sample(PALETTE_SIZE);
        assert!(
            palette
                .iter()
                .zip(&again)
                .all(|(a, b)| distance(*a, *b) <= 0.01)
        );
    }

    #[test]
    fn approximate_respects_max_stops() {
        // Zufällige Farben lassen sich nicht vereinfachen.
        let mut rng = Rng::new(1);
        let noise: Vec<[f64; 3]> = (0..256)
            .map(|_| [rng.next_f64(), rng.next_f64(), rng.next_f64()])
            .collect();
        assert_eq!(Gradient::approximate(&noise, 0.01, 16).stops().len(), 16);
    }

    #[test]
    fn insert_keeps_the_look() {
        let mut g = Gradient::even(&[[0.0; 3], [1.0; 3]]);
        let before = g.sample(64);
        let i = g.insert(0.3);
        assert_eq!(i, 1);
        assert!(before.iter().zip(&g.sample(64)).all(|(a, b)| close(*a, *b)));
    }

    #[test]
    fn moving_past_a_neighbor_reorders() {
        let mut g = Gradient::even(&[[0.0; 3], [0.5; 3], [1.0; 3]]);
        let i = g.move_stop(0, 0.9);
        assert_eq!(i, 1);
        assert!(g.stops().windows(2).all(|w| w[0].pos <= w[1].pos));
    }

    #[test]
    fn reverse_twice_is_the_same() {
        let g = Gradient::even(&[[0.1, 0.2, 0.3], [0.9, 0.5, 0.0], [0.0, 0.0, 1.0]]);
        let mut r = g.clone();
        r.reverse();
        assert!(close(r.color_at(0.0), [0.0, 0.0, 1.0]));
        r.reverse();
        assert_eq!(r, g);
    }

    #[test]
    fn hsv_round_trip() {
        for c in [[0.9, 0.2, 0.1], [0.1, 0.8, 0.3], [0.2, 0.3, 0.95], [0.5; 3]] {
            let [h, s, v] = rgb_to_hsv(c);
            assert!(close(hsv_to_rgb(h, s, v), c), "{c:?}");
        }
    }

    #[test]
    fn hue_turn_by_a_third_makes_red_green() {
        let g = Gradient::even(&[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        let a = g.adjusted(Adjust {
            hue: 1.0 / 3.0,
            ..Adjust::default()
        });
        assert!(close(a.color_at(0.5), [0.0, 1.0, 0.0]));
        // Neutral ändert nichts.
        assert!(close(
            g.adjusted(Adjust::default()).color_at(0.5),
            [1.0, 0.0, 0.0]
        ));
    }

    #[test]
    fn presets_are_valid() {
        for (name, g) in presets() {
            let p = g.sample(PALETTE_SIZE);
            assert!(
                p.iter().flatten().all(|c| (0.0..=1.0).contains(c)),
                "{name}"
            );
        }
    }
}
