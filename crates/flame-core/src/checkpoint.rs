//! Checkpoints: einen langen Render unterbrechen und später fortsetzen.
//!
//! Ein Druck in A2 kann Stunden rechnen. Stürzt der Rechner ab oder braucht
//! man ihn zwischendurch, soll nicht alles verloren sein. Ein [`Checkpoint`]
//! hält deshalb fest, was bisher gerechnet ist: Szene, Einstellungen, Zahl
//! der Iterationen und das Histogramm. Dieser Zustand lässt sich speichern,
//! wieder laden und weiterrechnen, bis alle Iterationen erreicht sind.
//!
//! Beim Weiterrechnen werden andere Zufallszahlen benutzt
//! ([`segment_seed`]). Das Bild ist deshalb nicht bitgleich mit einem Render
//! in einem Stück, aber statistisch gleichwertig: Es sind einfach mehr
//! unabhängige Punkte desselben Fraktals.
//!
//! Dateiformat (alle Zahlen little-endian):
//!
//! ```text
//! "FLAMECKP"            8 Byte Kennung
//! Version               u32 (1)
//! Länge des Kopfes      u64
//! Kopf                  JSON: Szene, Einstellungen, Iterationen, Größe
//! Histogramm            f32 × 4 je Zelle, Zeile für Zeile
//! ```

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::Scene;
use crate::progress::Progress;
use crate::render::{Geometry, Histogram, RenderSettings, render_part};

/// So beginnt jede Checkpoint-Datei.
const MAGIC: &[u8; 8] = b"FLAMECKP";
const VERSION: u32 = 1;

/// Ein angefangener Render.
#[derive(Debug, Clone, PartialEq)]
pub struct Checkpoint {
    pub scene: Scene,
    pub settings: RenderSettings,
    /// Iterationen, die schon im Histogramm stecken.
    pub iterations: u64,
    pub histogram: Histogram,
}

/// Der JSON-Kopf der Datei. `Serialize`/`Deserialize` lassen serde den
/// Code zum Schreiben und Lesen erzeugen.
#[derive(Serialize, Deserialize)]
struct Header {
    scene: Scene,
    settings: RenderSettings,
    iterations: u64,
    width: usize,
    height: usize,
}

#[derive(Debug)]
pub enum CheckpointError {
    Io(io::Error),
    /// Keine Checkpoint-Datei oder eine aus einer anderen Version.
    Format(String),
}

impl std::fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Format(e) => write!(f, "keine gültige Checkpoint-Datei: {e}"),
        }
    }
}

impl std::error::Error for CheckpointError {}

/// Damit `?` einen `io::Error` automatisch in einen `CheckpointError` wandelt.
impl From<io::Error> for CheckpointError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl Checkpoint {
    /// Ein leerer Anfang: noch keine Iteration gerechnet.
    pub fn new(scene: &Scene, settings: &RenderSettings) -> Self {
        let (w, h) = Geometry::new(scene, settings).histogram_size();
        Self {
            scene: scene.clone(),
            settings: settings.clone(),
            iterations: 0,
            histogram: Histogram::new(w, h),
        }
    }

    /// Iterationen, die am Ende im Histogramm stecken sollen.
    pub fn total(&self) -> u64 {
        self.settings.total_iterations()
    }

    pub fn is_complete(&self) -> bool {
        self.iterations >= self.total()
    }

    /// Gehört dieser Checkpoint zu genau dieser Szene und diesen Einstellungen?
    pub fn matches(&self, scene: &Scene, settings: &RenderSettings) -> bool {
        self.scene == *scene && self.settings == *settings
    }

    /// Rechnet auf der CPU weiter, bis `until` Iterationen erreicht sind
    /// (höchstens bis zum Ende). Bei einem Abbruch über `progress` bleibt der
    /// bis dahin gerechnete Teil erhalten.
    pub fn render_cpu(&mut self, until: u64, progress: &dyn Progress) {
        let until = until.min(self.total());
        let part = render_part(
            &self.scene,
            &self.settings,
            self.iterations,
            until,
            progress,
        );
        self.histogram.add(&part.histogram);
        self.iterations += part.iterations;
    }

    /// Speichert den Checkpoint. Erst in eine temporäre Datei, dann
    /// umbenennen: So bleibt beim Absturz mitten im Schreiben der alte
    /// Checkpoint heil.
    pub fn save(&self, path: &Path) -> Result<(), CheckpointError> {
        let header = serde_json::to_vec(&Header {
            scene: self.scene.clone(),
            settings: self.settings.clone(),
            iterations: self.iterations,
            width: self.histogram.width,
            height: self.histogram.height,
        })
        .map_err(|e| CheckpointError::Format(e.to_string()))?;

        let tmp = path.with_extension("tmp");
        {
            let mut out = BufWriter::new(File::create(&tmp)?);
            out.write_all(MAGIC)?;
            out.write_all(&VERSION.to_le_bytes())?;
            out.write_all(&(header.len() as u64).to_le_bytes())?;
            out.write_all(&header)?;
            // Zeilenweise in einen Puffer umwandeln statt Wert für Wert zu
            // schreiben; das ist bei Gigabytes deutlich schneller.
            let mut buf = Vec::with_capacity(self.histogram.width * 16);
            for row in self.histogram.cells.chunks(self.histogram.width.max(1)) {
                buf.clear();
                buf.extend(row.iter().flatten().flat_map(|v| v.to_le_bytes()));
                out.write_all(&buf)?;
            }
            out.flush()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, CheckpointError> {
        let mut input = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        input.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(CheckpointError::Format("falsche Kennung".into()));
        }
        let version = u32::from_le_bytes(read_array(&mut input)?);
        if version != VERSION {
            return Err(CheckpointError::Format(format!("Version {version}")));
        }
        let len = u64::from_le_bytes(read_array(&mut input)?) as usize;
        let mut header = vec![0u8; len];
        input.read_exact(&mut header)?;
        let header: Header =
            serde_json::from_slice(&header).map_err(|e| CheckpointError::Format(e.to_string()))?;

        let expected = Geometry::new(&header.scene, &header.settings).histogram_size();
        if expected != (header.width, header.height) {
            return Err(CheckpointError::Format(
                "Histogrammgröße passt nicht".into(),
            ));
        }
        let mut histogram = Histogram::new(header.width, header.height);
        let mut buf = vec![0u8; header.width * 16];
        for row in histogram.cells.chunks_mut(header.width.max(1)) {
            input.read_exact(&mut buf)?;
            for (cell, bytes) in row.iter_mut().zip(buf.chunks_exact(16)) {
                for (k, v) in cell.iter_mut().enumerate() {
                    *v = f32::from_le_bytes(bytes[4 * k..4 * k + 4].try_into().expect("4 Byte"));
                }
            }
        }
        Ok(Self {
            scene: header.scene,
            settings: header.settings,
            iterations: header.iterations,
            histogram,
        })
    }
}

/// Liest genau `N` Bytes. `const N: usize` macht die Länge zu einem Teil
/// des Typs, so passt das Ergebnis direkt zu `u32::from_le_bytes` usw.
fn read_array<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut buf = [0u8; N];
    input.read_exact(&mut buf)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::Stage;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn scene() -> Scene {
        serde_json::from_str(include_str!("../../../examples/sierpinski.json")).unwrap()
    }

    fn settings() -> RenderSettings {
        RenderSettings {
            width: 40,
            height: 30,
            quality: 2000.0,
            ..RenderSettings::default()
        }
    }

    #[test]
    fn in_pieces_every_iteration_counts() {
        let mut cp = Checkpoint::new(&scene(), &settings());
        let total = cp.total();
        cp.render_cpu(total / 3, &());
        assert_eq!(cp.iterations, total / 3);
        cp.render_cpu(u64::MAX, &());
        assert!(cp.is_complete());
        assert_eq!(cp.iterations, total);
        // Sierpinski liegt ganz im Bild: jede Iteration ist ein Treffer.
        assert_eq!(cp.histogram.total_hits() as u64, total);
    }

    #[test]
    fn continuing_uses_new_random_numbers() {
        // Zwei Hälften dürfen nicht dieselben Punkte liefern.
        let s = settings();
        let a = render_part(&scene(), &s, 0, 1000, &());
        let b = render_part(&scene(), &s, 1000, 2000, &());
        assert_ne!(a.histogram, b.histogram);
    }

    #[test]
    fn cancel_keeps_what_was_done() {
        // Nach der ersten Fortschrittsmeldung mit Fortschritt abbrechen.
        struct StopEarly(AtomicBool);
        impl Progress for StopEarly {
            fn report(&self, _: Stage, done: u64, _: u64) {
                if done > 0 {
                    self.0.store(true, Ordering::Relaxed);
                }
            }
            fn cancelled(&self) -> bool {
                self.0.load(Ordering::Relaxed)
            }
        }
        let big = RenderSettings {
            quality: 200_000.0, // 240 Mio. Iterationen, viel mehr als ein Block
            ..settings()
        };
        let mut cp = Checkpoint::new(&scene(), &big);
        cp.render_cpu(u64::MAX, &StopEarly(AtomicBool::new(false)));
        assert!(cp.iterations > 0 && !cp.is_complete(), "{}", cp.iterations);
        assert_eq!(cp.histogram.total_hits() as u64, cp.iterations);
    }

    #[test]
    fn save_and_load_round_trip() {
        // Zahlen, die sich im Dezimalsystem nicht kurz schreiben lassen: Sie
        // müssen nach dem Laden bitgleich sein, sonst passt `matches` nicht
        // mehr (dafür braucht serde_json das Feature `float_roundtrip`).
        let mut s = scene();
        s.camera.width = 0.1 + 0.2;
        s.transforms[0].weight = 1.0 / 3.0;
        let mut cp = Checkpoint::new(&s, &settings());
        cp.render_cpu(5000, &());
        let path = std::env::temp_dir().join("flame-core-checkpoint-test.ckpt");
        cp.save(&path).unwrap();
        let loaded = Checkpoint::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(loaded, cp);
        assert!(loaded.matches(&s, &settings()));
    }

    #[test]
    fn other_files_are_rejected() {
        let path = std::env::temp_dir().join("flame-core-checkpoint-bad.ckpt");
        std::fs::write(&path, b"kein Checkpoint, nur Text").unwrap();
        let err = Checkpoint::load(&path).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(err, CheckpointError::Format(_)), "{err}");
    }
}
