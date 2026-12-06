//! „Bild rendern …“: die Szene in voller Größe rendern und als TIFF/PNG
//! speichern, im Hintergrund und mit Fortschrittsanzeige.
//!
//! Der Render-Thread und die Oberfläche teilen sich einen [`Status`] über
//! ein `Arc` („atomic reference counted“): einen Zeiger, den mehrere Threads
//! gleichzeitig halten dürfen. Der Status wird erst freigegeben, wenn der
//! letzte `Arc` verschwindet.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eframe::egui;
use flame_core::Scene;
use flame_core::export::save_image;
use flame_core::icc::srgb_profile;
use flame_core::progress::{Progress, Stage};
use flame_core::render::{Geometry, RenderSettings, render_with_progress};
use flame_core::tonemap::tone_map_with_progress;
use flame_gpu::GpuRenderer;

/// Ein Druckformat: Name und Größe in Millimetern (Hochformat).
pub struct Paper {
    pub name: &'static str,
    pub mm: [f64; 2],
}

pub const PAPERS: [Paper; 3] = [
    Paper {
        name: "A2",
        mm: [420.0, 594.0],
    },
    Paper {
        name: "A3",
        mm: [297.0, 420.0],
    },
    Paper {
        name: "A4",
        mm: [210.0, 297.0],
    },
];

/// Pixel für eine Länge in Millimetern bei `ppi` Pixeln pro Zoll (25,4 mm).
pub fn pixels(mm: f64, ppi: f64) -> u32 {
    (mm / 25.4 * ppi).round() as u32
}

/// Was der Render-Thread meldet und die Oberfläche anzeigt.
pub struct Status {
    stage: Mutex<Option<Stage>>,
    done: AtomicU64,
    total: AtomicU64,
    started: Instant,
    /// Vom Knopf „Abbrechen“ gesetzt, vom Renderer abgefragt.
    cancel: AtomicBool,
    /// `None`, solange es läuft; dann Erfolg (Meldung) oder Fehler.
    result: Mutex<Option<Result<String, String>>>,
    ctx: egui::Context,
}

impl Progress for Status {
    fn report(&self, stage: Stage, done: u64, total: u64) {
        if let Ok(mut s) = self.stage.lock() {
            *s = Some(stage);
        }
        self.done.store(done, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
        // Die Oberfläche soll den Balken nachziehen, auch ohne Mausbewegung.
        self.ctx.request_repaint();
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

impl Status {
    /// Abschnitt und Anteil 0 bis 1.
    pub fn progress(&self) -> (Option<Stage>, f32) {
        let stage = self.stage.lock().ok().and_then(|s| *s);
        let total = self.total.load(Ordering::Relaxed).max(1);
        let done = self.done.load(Ordering::Relaxed);
        (stage, (done as f64 / total as f64) as f32)
    }

    /// Bittet den Render-Thread aufzuhören. Er merkt es beim nächsten
    /// Nachfragen (spätestens nach einem Block bzw. einer GPU-Runde).
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelling(&self) -> bool {
        self.cancelled()
    }

    pub fn seconds(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    /// Das Ergebnis, sobald es da ist (wird dabei herausgenommen).
    pub fn take_result(&self) -> Option<Result<String, String>> {
        self.result.lock().ok().and_then(|mut r| r.take())
    }
}

/// Startet den Render-Thread und gibt den gemeinsamen Status zurück.
pub fn start(
    scene: Scene,
    settings: RenderSettings,
    dpi: f64,
    path: PathBuf,
    ctx: egui::Context,
) -> Arc<Status> {
    let status = Arc::new(Status {
        stage: Mutex::new(None),
        done: AtomicU64::new(0),
        total: AtomicU64::new(1),
        started: Instant::now(),
        cancel: AtomicBool::new(false),
        result: Mutex::new(None),
        ctx,
    });
    // Eine zweite Kopie des `Arc` für den Thread; beide zeigen auf denselben Status.
    let shared = Arc::clone(&status);
    std::thread::spawn(move || {
        let result = run(&scene, &settings, dpi, &path, &*shared);
        if let Ok(mut r) = shared.result.lock() {
            *r = Some(result);
        }
        shared.ctx.request_repaint();
    });
    status
}

fn run(
    scene: &Scene,
    settings: &RenderSettings,
    dpi: f64,
    path: &std::path::Path,
    progress: &dyn Progress,
) -> Result<String, String> {
    let start = Instant::now();
    // Die GPU, wenn es eine gibt; sonst die CPU.
    let image = match GpuRenderer::new() {
        Ok(gpu) => {
            gpu.render_image(scene, settings, progress)
                .map_err(|e| e.to_string())?
                .image
        }
        Err(_) => {
            let out = render_with_progress(scene, settings, progress);
            // Die CPU liefert bei einem Abbruch das halbe Histogramm; ein
            // halbes Bild wollen wir aber nicht speichern.
            if progress.cancelled() {
                return Err("abgebrochen".into());
            }
            tone_map_with_progress(&out.histogram, scene, settings, progress)
        }
    };
    // Immer mit sRGB-Profil, damit der Druckertreiber die Farben richtig
    // umrechnet.
    let icc = srgb_profile();
    save_image(&image, path, Some(dpi), Some(&icc)).map_err(|e| e.to_string())?;
    Ok(format!(
        "{} gespeichert ({} × {} px, {:.0} s)",
        path.display(),
        settings.width,
        settings.height,
        start.elapsed().as_secs_f64()
    ))
}

/// Grafikspeicher für einen GPU-Render in Bytes: zwei Histogramme (u32 zum
/// Sammeln, f32 zum Aufsummieren), je 16 Byte pro Zelle.
pub fn gpu_memory(scene: &Scene, settings: &RenderSettings) -> u64 {
    let (w, h) = Geometry::new(scene, settings).histogram_size();
    2 * 16 * w as u64 * h as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    /// `run` nimmt die GPU, wenn es eine gibt. In der CI ist das lavapipe
    /// (Vulkan in Software), und das stürzt gelegentlich mit SIGSEGV ab, wenn
    /// zwei Tests gleichzeitig ein eigenes Gerät anlegen. Cargo startet Tests
    /// parallel in Threads, deshalb nimmt jeder GPU-Test vorher dieses
    /// Schloss. Ist ein Test mit gehaltenem Schloss gescheitert, gilt der
    /// Mutex als „vergiftet“; `into_inner` holt die Sperre trotzdem, denn
    /// geschützt wird hier kein Wert, nur die Reihenfolge.
    fn exclusive_gpu() -> MutexGuard<'static, ()> {
        static GPU: Mutex<()> = Mutex::new(());
        GPU.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[test]
    fn render_writes_the_image() {
        let _gpu_lock = exclusive_gpu();
        let scene: Scene =
            serde_json::from_str(include_str!("../../../examples/sierpinski.json")).unwrap();
        let settings = RenderSettings {
            width: 64,
            height: 48,
            quality: 50.0,
            ..RenderSettings::default()
        };
        // PNG, weil flame-core dafür auch einen Leser hat.
        let path = std::env::temp_dir().join("flame-app-export-test.png");
        let message = run(&scene, &settings, 360.0, &path, &()).unwrap();
        assert!(message.contains("64 × 48"), "{message}");
        let image = flame_core::export::read_png16(&path).unwrap();
        assert_eq!((image.width, image.height), (64, 48));
        assert!(image.pixels.iter().any(|p| p[0] > 0.0), "Bild ist schwarz");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn cancelled_render_saves_nothing() {
        let _gpu_lock = exclusive_gpu();
        let scene: Scene =
            serde_json::from_str(include_str!("../../../examples/sierpinski.json")).unwrap();
        let settings = RenderSettings {
            width: 64,
            height: 48,
            ..RenderSettings::default()
        };
        // Schon vor dem Start abgebrochen.
        struct Stop;
        impl Progress for Stop {
            fn report(&self, _: Stage, _: u64, _: u64) {}
            fn cancelled(&self) -> bool {
                true
            }
        }
        let path = std::env::temp_dir().join("flame-app-export-cancel.png");
        let _ = std::fs::remove_file(&path);
        let err = run(&scene, &settings, 360.0, &path, &Stop).unwrap_err();
        assert_eq!(err, "abgebrochen");
        assert!(!path.exists());
    }

    #[test]
    fn a2_at_360_ppi() {
        let a2 = &PAPERS[0];
        assert_eq!(
            [pixels(a2.mm[0], 360.0), pixels(a2.mm[1], 360.0)],
            [5953, 8419]
        );
    }
}
