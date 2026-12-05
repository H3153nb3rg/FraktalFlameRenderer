//! Fortschrittsbalken für das Terminal.
//!
//! ```text
//!   Chaos Game  [###########---------------]  42 %  noch 0:12
//! ```
//!
//! Der Balken steht immer in derselben Zeile: `\r` springt an den
//! Zeilenanfang, `\x1b[2K` (eine ANSI-Steuersequenz) löscht die Zeile. Er wird
//! auf stderr geschrieben, damit stdout frei für die eigentliche Ausgabe
//! bleibt, und nur, wenn stderr wirklich ein Terminal ist (nicht etwa eine
//! Logdatei).

use std::io::{IsTerminal, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use flame_core::progress::{Progress, Stage};

/// So oft wird der Balken höchstens neu gezeichnet.
const REDRAW: Duration = Duration::from_millis(100);
const WIDTH: usize = 28;

pub struct Bar {
    /// `Mutex`: Mehrere Worker-Threads melden gleichzeitig, aber nur einer
    /// darf zur Zeit zeichnen und den Zustand ändern.
    state: Mutex<State>,
    enabled: bool,
    /// Wird dieser Schalter gesetzt (Strg+C), hört der Renderer auf.
    /// `&'static` heißt: Der Schalter lebt so lange wie das Programm, typisch
    /// für eine `static`-Variable, auf die auch ein Signal-Handler zugreift.
    stop: Option<&'static AtomicBool>,
}

struct State {
    stage: Option<Stage>,
    started: Instant,
    drawn: Option<Instant>,
}

impl Bar {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(State {
                stage: None,
                started: Instant::now(),
                drawn: None,
            }),
            enabled: std::io::stderr().is_terminal(),
            stop: None,
        }
    }

    /// Der Balken meldet „abbrechen“, sobald `stop` gesetzt ist.
    /// Nimmt `self` und gibt es zurück („Builder“-Stil):
    /// `Bar::new().stopped_by(&FLAG)`.
    pub fn stopped_by(mut self, stop: &'static AtomicBool) -> Self {
        self.stop = Some(stop);
        self
    }
}

impl Progress for Bar {
    fn report(&self, stage: Stage, done: u64, total: u64) {
        if !self.enabled {
            return;
        }
        // `lock` wartet, bis kein anderer Thread den Zustand hält. Das
        // Ergebnis ist ein „Guard“: Solange er lebt, gehört uns der Zustand,
        // danach wird er automatisch wieder freigegeben.
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        let now = Instant::now();
        if state.stage != Some(stage) {
            state.stage = Some(stage);
            state.started = now;
            state.drawn = None;
        }
        let finished = done >= total;
        let due = state.drawn.is_none_or(|t| now - t >= REDRAW);
        if !finished && !due {
            return;
        }
        state.drawn = Some(now);

        let mut err = std::io::stderr().lock();
        if finished {
            // Fertig: Zeile löschen, damit die Zeitangabe danach sauber steht.
            let _ = write!(err, "\r\x1b[2K");
        } else {
            let line = format_line(stage, done, total, now - state.started);
            let _ = write!(err, "\r\x1b[2K{line}");
        }
        let _ = err.flush();
    }

    fn cancelled(&self) -> bool {
        self.stop.is_some_and(|s| s.load(Ordering::Relaxed))
    }
}

/// Eine Zeile des Balkens, ohne Steuerzeichen (so lässt sie sich testen).
fn format_line(stage: Stage, done: u64, total: u64, elapsed: Duration) -> String {
    let fraction = if total == 0 {
        1.0
    } else {
        done as f64 / total as f64
    };
    let filled = ((fraction * WIDTH as f64) as usize).min(WIDTH);
    let bar = format!("{}{}", "#".repeat(filled), "-".repeat(WIDTH - filled));
    let mut line = format!("  {}  [{bar}]  {:>3.0} %", stage.name(), fraction * 100.0);
    // Restzeit erst schätzen, wenn genug gemessen ist.
    if fraction > 0.0 && elapsed >= Duration::from_millis(500) {
        let rest = elapsed.as_secs_f64() * (1.0 - fraction) / fraction;
        line += &format!("  noch {}", format_duration(rest));
    }
    line
}

/// 75 → „1:15“, 3725 → „1:02:05“.
fn format_duration(seconds: f64) -> String {
    let s = seconds.round() as u64;
    let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_shows_bar_percent_and_rest() {
        let line = format_line(Stage::ChaosGame, 1, 4, Duration::from_secs(10));
        assert_eq!(
            line,
            "  Chaos Game  [#######---------------------]   25 %  noch 0:30"
        );
    }

    #[test]
    fn no_estimate_right_at_the_start() {
        let line = format_line(Stage::ToneMapping, 0, 10, Duration::ZERO);
        assert!(line.ends_with("  0 %"), "{line}");
    }

    #[test]
    fn durations() {
        assert_eq!(format_duration(0.4), "0:00");
        assert_eq!(format_duration(75.0), "1:15");
        assert_eq!(format_duration(3725.0), "1:02:05");
    }
}
