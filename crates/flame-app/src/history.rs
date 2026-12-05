//! Rückgängig und Wiederholen.
//!
//! Gespeichert werden ganze Szenen. Eine Szene ist klein (ein paar KB), so
//! ist das einfacher und sicherer als einzelne Änderungen mitzuschreiben.
//!
//! Die Schwierigkeit: Zieht man an einem Regler, ändert sich die Szene in
//! jedem Bild ein wenig. Jeder dieser Zwischenstände wäre ein eigener
//! Rückgängig-Schritt, und man müsste hundertmal Strg+Z drücken. Deshalb
//! wird eine Änderung erst „festgeschrieben“, wenn die Maustaste losgelassen
//! ist und kurz nichts mehr passiert ist (z. B. beim Zoomen mit dem Mausrad).

use flame_core::Scene;

/// So lange muss nach der letzten Änderung Ruhe sein (in Sekunden).
const SETTLE: f64 = 0.4;

/// Höchstens so viele Schritte zurück.
const MAX_STEPS: usize = 200;

pub struct History {
    /// Frühere Stände, der jüngste zuletzt.
    undo: Vec<Scene>,
    /// Rückgängig gemachte Stände für „Wiederholen“.
    redo: Vec<Scene>,
    /// Der zuletzt festgeschriebene Stand.
    committed: Scene,
    /// Zeitpunkt der letzten noch nicht festgeschriebenen Änderung.
    pending_since: Option<f64>,
}

impl History {
    pub fn new(scene: &Scene) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            committed: scene.clone(),
            pending_since: None,
        }
    }

    /// Einmal pro Bild aufrufen. `busy`: Die Maus hält gerade etwas fest.
    /// `now`: Zeit in Sekunden (egui liefert sie mit `input.time`).
    pub fn update(&mut self, scene: &Scene, busy: bool, now: f64) {
        if *scene == self.committed {
            self.pending_since = None;
            return;
        }
        if busy {
            self.pending_since = Some(now);
            return;
        }
        // `get_or_insert` setzt den Wert, falls noch keiner da ist, und gibt
        // ihn in jedem Fall zurück.
        let since = *self.pending_since.get_or_insert(now);
        if now - since >= SETTLE {
            self.commit(scene);
        }
    }

    /// Schreibt den aktuellen Stand sofort fest.
    fn commit(&mut self, scene: &Scene) {
        if *scene == self.committed {
            return;
        }
        // `std::mem::replace` setzt den neuen Wert ein und gibt den alten
        // heraus, ohne ihn zu kopieren.
        let previous = std::mem::replace(&mut self.committed, scene.clone());
        self.undo.push(previous);
        if self.undo.len() > MAX_STEPS {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.pending_since = None;
    }

    /// Eine Szene von außen (z. B. aus einer Datei) ersetzt alles.
    pub fn reset(&mut self, scene: &Scene) {
        *self = Self::new(scene);
    }

    pub fn can_undo(&self, scene: &Scene) -> bool {
        !self.undo.is_empty() || *scene != self.committed
    }

    /// Gibt es eine Änderung, die noch auf das Festschreiben wartet?
    pub fn is_pending(&self) -> bool {
        self.pending_since.is_some()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Setzt `scene` auf den vorigen Stand zurück.
    pub fn undo(&mut self, scene: &mut Scene) {
        // Eine noch laufende Änderung zählt als eigener Schritt.
        self.commit(scene);
        if let Some(previous) = self.undo.pop() {
            let current = std::mem::replace(&mut self.committed, previous);
            self.redo.push(current);
            scene.clone_from(&self.committed);
        }
    }

    pub fn redo(&mut self, scene: &mut Scene) {
        self.commit(scene);
        if let Some(next) = self.redo.pop() {
            let current = std::mem::replace(&mut self.committed, next);
            self.undo.push(current);
            scene.clone_from(&self.committed);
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
    fn dragging_a_slider_is_one_step() {
        let mut s = scene();
        let original = s.clone();
        let mut h = History::new(&s);
        // 30 Bilder lang am Regler ziehen …
        for frame in 0..30 {
            s.tone_map.brightness += 0.1;
            h.update(&s, true, f64::from(frame) / 60.0);
        }
        // … loslassen und kurz warten.
        h.update(&s, false, 1.0);
        h.update(&s, false, 1.5);
        h.undo(&mut s);
        assert_eq!(s, original);
        assert!(!h.can_undo(&s));
    }

    #[test]
    fn undo_then_redo() {
        let mut s = scene();
        let mut h = History::new(&s);
        s.camera.width = 3.0;
        h.update(&s, false, 0.0);
        h.update(&s, false, 1.0);
        s.camera.width = 5.0;
        h.update(&s, false, 2.0);
        h.update(&s, false, 3.0);

        h.undo(&mut s);
        assert_eq!(s.camera.width, 3.0);
        h.undo(&mut s);
        assert_ne!(s.camera.width, 3.0);
        h.redo(&mut s);
        h.redo(&mut s);
        assert_eq!(s.camera.width, 5.0);
        assert!(!h.can_redo());
    }

    #[test]
    fn undo_includes_a_change_that_has_not_settled() {
        let mut s = scene();
        let original = s.clone();
        let mut h = History::new(&s);
        s.symmetry = 3;
        h.update(&s, false, 0.0); // noch nicht festgeschrieben
        h.undo(&mut s);
        assert_eq!(s, original);
        h.redo(&mut s);
        assert_eq!(s.symmetry, 3);
    }

    #[test]
    fn a_new_change_clears_redo() {
        let mut s = scene();
        let mut h = History::new(&s);
        s.symmetry = 2;
        h.undo(&mut s);
        assert!(h.can_redo());
        s.symmetry = 4;
        h.update(&s, false, 0.0);
        h.update(&s, false, 1.0);
        assert!(!h.can_redo());
    }
}
