//! Vorschau, die im Hintergrund rendert.
//!
//! Die Oberfläche muss 60-mal pro Sekunde neu gezeichnet werden können. Ein
//! Render dauert aber länger. Deshalb läuft das Rendern in einem eigenen
//! Thread (dem „Worker“). Oberfläche und Worker reden über zwei Kanäle
//! (`std::sync::mpsc`, „multi producer, single consumer“):
//!
//! - Aufträge ([`Job`]) gehen von der Oberfläche zum Worker,
//! - fertige Bilder ([`Frame`]) gehen zurück.
//!
//! Jede Vorschau wird in mehreren Stufen gerendert, erst grob und schnell,
//! dann immer feiner. Kommt währenddessen ein neuer Auftrag (weil jemand an
//! einem Regler zieht), verwirft der Worker den alten und fängt neu an. So
//! reagiert die Vorschau sofort und wird trotzdem sauber, sobald man loslässt.

use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::thread;
use std::time::Instant;

use flame_core::Scene;
use flame_core::render::{RenderSettings, render};
use flame_core::tonemap::{Image, tone_map};
use flame_gpu::GpuRenderer;

/// Iterationen pro Pixel der einzelnen Stufen.
pub const QUALITY_STEPS: [f64; 3] = [10.0, 100.0, 1000.0];

/// Ein Auftrag an den Worker.
pub struct Job {
    /// Fortlaufende Nummer; so erkennt die Oberfläche veraltete Bilder.
    pub generation: u64,
    pub scene: Scene,
    pub width: u32,
    pub height: u32,
}

/// Ein fertiges Vorschaubild.
pub struct Frame {
    pub generation: u64,
    pub quality: f64,
    pub image: Image,
    pub seconds: f64,
    /// Letzte Stufe erreicht?
    pub finished: bool,
}

/// Die Seite der Oberfläche: Aufträge abschicken, Bilder abholen.
pub struct Preview {
    jobs: Sender<Job>,
    frames: Receiver<Frame>,
    /// Womit gerendert wird, z. B. der Name der Grafikkarte.
    pub backend: String,
}

impl Preview {
    /// Startet den Worker. `repaint` wird nach jedem fertigen Bild
    /// aufgerufen, damit die Oberfläche es auch ohne Mausbewegung anzeigt.
    ///
    /// `impl Fn() + Send + 'static`: eine Funktion ohne Argumente, die man an
    /// einen anderen Thread geben darf (`Send`) und die keine geliehenen
    /// Daten enthält (`'static`), weil der Thread beliebig lange läuft.
    pub fn start(repaint: impl Fn() + Send + 'static) -> Self {
        let (jobs, job_rx) = channel::<Job>();
        let (frame_tx, frames) = channel::<Frame>();

        // Die Grafikkarte im Hauptthread öffnen, um den Namen zu kennen;
        // danach wandert der Renderer mit `move` in den Worker-Thread.
        let gpu = GpuRenderer::new().ok();
        let backend = match &gpu {
            Some(g) => format!("GPU: {}", g.adapter_name),
            None => "CPU (keine Grafikkarte gefunden)".to_string(),
        };

        thread::spawn(move || worker(gpu, &job_rx, &frame_tx, &repaint));
        Self {
            jobs,
            frames,
            backend,
        }
    }

    pub fn request(&self, job: Job) {
        // Schlägt nur fehl, wenn der Worker abgestürzt ist; dann gibt es eben
        // keine Vorschau mehr.
        let _ = self.jobs.send(job);
    }

    /// Das neueste fertige Bild, falls seit dem letzten Aufruf eins kam.
    pub fn latest(&self) -> Option<Frame> {
        // `try_iter` holt alles ab, was schon da ist, ohne zu warten;
        // `last` behält nur das neueste.
        self.frames.try_iter().last()
    }
}

/// Die Schleife des Worker-Threads. Endet, wenn die Oberfläche geschlossen
/// wird (dann ist der Kanal zu und `recv` liefert einen Fehler).
fn worker(
    gpu: Option<GpuRenderer>,
    jobs: &Receiver<Job>,
    frames: &Sender<Frame>,
    repaint: &dyn Fn(),
) {
    let mut next = jobs.recv().ok();
    // `while let` läuft, solange das Muster passt, hier: solange es einen
    // Auftrag gibt.
    'jobs: while let Some(job) = next.take() {
        for (step, &quality) in QUALITY_STEPS.iter().enumerate() {
            // Gibt es schon einen neueren Auftrag? Dann diesen abbrechen.
            match newest(jobs) {
                Ok(Some(newer)) => {
                    next = Some(newer);
                    continue 'jobs;
                }
                Ok(None) => {}
                Err(()) => return,
            }

            let start = Instant::now();
            let Some(image) = render_step(gpu.as_ref(), &job, quality) else {
                break;
            };
            let frame = Frame {
                generation: job.generation,
                quality,
                image,
                seconds: start.elapsed().as_secs_f64(),
                finished: step + 1 == QUALITY_STEPS.len(),
            };
            if frames.send(frame).is_err() {
                return;
            }
            repaint();
        }
        // Alle Stufen fertig: warten, bis wieder etwas zu tun ist.
        next = jobs.recv().ok();
    }
}

/// Der neueste wartende Auftrag, ohne zu blockieren. `Err`, wenn die
/// Oberfläche weg ist.
fn newest(jobs: &Receiver<Job>) -> Result<Option<Job>, ()> {
    let mut latest = None;
    loop {
        match jobs.try_recv() {
            Ok(job) => latest = Some(job),
            Err(TryRecvError::Empty) => return Ok(latest),
            Err(TryRecvError::Disconnected) => return Err(()),
        }
    }
}

fn render_step(gpu: Option<&GpuRenderer>, job: &Job, quality: f64) -> Option<Image> {
    let settings = RenderSettings {
        width: job.width,
        height: job.height,
        // Für die Vorschau reicht einfaches Sampling; das spart viel Zeit.
        oversample: 1,
        quality,
        ..RenderSettings::default()
    };
    match gpu {
        // `.ok()` macht aus einem Fehler `None`: Die Vorschau bleibt dann
        // einfach stehen, statt das Programm zu beenden.
        Some(gpu) => gpu
            .render_image(&job.scene, &settings, &())
            .ok()
            .map(|out| out.image),
        None => {
            let out = render(&job.scene, &settings);
            Some(tone_map(&out.histogram, &job.scene, &settings))
        }
    }
}
