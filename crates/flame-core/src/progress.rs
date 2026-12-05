//! Fortschrittsmeldungen während des Renderns.
//!
//! Ein A2-Druck rechnet Minuten bis Stunden. Damit die Kommandozeile (und
//! später der Editor) anzeigen kann, wie weit es ist, melden CPU- und
//! GPU-Renderer ihren Stand über das Trait [`Progress`].
//!
//! Ein Trait ist eine Schnittstelle: Es beschreibt, welche Methoden ein Typ
//! haben muss. Der Renderer kennt nur das Trait, nicht die Anzeige dahinter.
//! So kann die CLI einen Textbalken zeigen und der Editor eine Leiste, ohne
//! dass der Renderer davon etwas weiß.

use std::sync::atomic::{AtomicU64, Ordering};

/// Abschnitt des Renderns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Chaos Game: `done` und `total` zählen Iterationen.
    ChaosGame,
    /// Dichteschätzung und Tone Mapping: `done` und `total` zählen
    /// Arbeitsschritte (Streifen auf der CPU, Dispatches auf der GPU).
    ToneMapping,
}

impl Stage {
    pub fn name(self) -> &'static str {
        match self {
            Stage::ChaosGame => "Chaos Game",
            Stage::ToneMapping => "Dichteschätzung und Tone Mapping",
        }
    }
}

/// Empfänger für Fortschrittsmeldungen.
///
/// `Sync` heißt: Ein `&Progress` darf von mehreren Threads gleichzeitig
/// benutzt werden. Das ist nötig, weil beim CPU-Renderer jeder Worker selbst
/// meldet. Eine Anzeige, die sich etwas merken will (z. B. wann sie zuletzt
/// gezeichnet hat), braucht dafür einen `Mutex` oder Atomics.
pub trait Progress: Sync {
    /// `done` von `total` ist erledigt. Wird oft aufgerufen (viele Male pro
    /// Sekunde, auch von mehreren Threads), sollte also schnell sein.
    fn report(&self, stage: Stage, done: u64, total: u64);

    /// Soll das Rendern abbrechen? Die Renderer fragen das regelmäßig und
    /// hören dann auf; was bis dahin gerechnet ist, bleibt erhalten (siehe
    /// [`crate::checkpoint`]). Ein Trait darf Methoden mit fertigem Rumpf
    /// haben („default method“); wer nichts abbrechen will, muss sie nicht
    /// schreiben.
    fn cancelled(&self) -> bool {
        false
    }
}

/// `()` ist der „leere“ Typ; als Progress bedeutet er: keine Anzeige.
impl Progress for () {
    fn report(&self, _stage: Stage, _done: u64, _total: u64) {}
}

/// Jede passende Closure ist auch ein Progress, z. B.
/// `&|stage, done, total| println!("{done}/{total}")`.
/// `impl<F> … for F where …` heißt: für alle Typen F, die diese Bedingung
/// erfüllen („blanket implementation“).
impl<F> Progress for F
where
    F: Fn(Stage, u64, u64) + Sync,
{
    fn report(&self, stage: Stage, done: u64, total: u64) {
        self(stage, done, total)
    }
}

/// Zählt erledigte Arbeit über mehrere Threads hinweg und meldet sie weiter.
pub struct Counter<'a> {
    progress: &'a dyn Progress,
    stage: Stage,
    total: u64,
    /// `AtomicU64` lässt sich ohne Sperre von vielen Threads erhöhen.
    done: AtomicU64,
}

impl<'a> Counter<'a> {
    pub fn new(progress: &'a dyn Progress, stage: Stage, total: u64) -> Self {
        Self::starting_at(progress, stage, 0, total)
    }

    /// Wie `new`, aber `done` Einheiten sind schon erledigt (beim Fortsetzen).
    pub fn starting_at(progress: &'a dyn Progress, stage: Stage, done: u64, total: u64) -> Self {
        progress.report(stage, done, total);
        Self {
            progress,
            stage,
            total,
            done: AtomicU64::new(done),
        }
    }

    pub fn cancelled(&self) -> bool {
        self.progress.cancelled()
    }

    /// `n` weitere Einheiten sind fertig.
    pub fn add(&self, n: u64) {
        // `fetch_add` gibt den alten Wert zurück. `Relaxed` genügt, weil der
        // Zähler nichts anderes absichert, er zählt nur.
        let done = self.done.fetch_add(n, Ordering::Relaxed) + n;
        self.progress.report(self.stage, done, self.total);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn counter_adds_up_across_threads() {
        let last = Mutex::new(0);
        let progress = |_stage: Stage, done: u64, total: u64| {
            assert_eq!(total, 400);
            let mut last = last.lock().unwrap();
            *last = (*last).max(done);
        };
        let counter = Counter::new(&progress, Stage::ChaosGame, 400);
        // `std::thread::scope` erlaubt Threads, die lokale Variablen ausleihen.
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| (0..100).for_each(|_| counter.add(1)));
            }
        });
        assert_eq!(*last.lock().unwrap(), 400);
    }
}
