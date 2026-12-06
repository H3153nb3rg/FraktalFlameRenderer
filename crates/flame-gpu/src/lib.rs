//! GPU-Backend des Fraktal-Flame-Renderers: das Chaos Game auf der Grafikkarte.
//!
//! Der Ablauf in Kurzform:
//!
//! 1. [`GpuRenderer::new`] sucht eine Grafikkarte (über wgpu: Vulkan, DirectX 12
//!    oder Metal) und übersetzt den Shader `chaos.wgsl`.
//! 2. [`GpuRenderer::render`] lädt die Szene als Puffer hoch
//!    ([`buffers::SceneBuffers`]) und startet den Shader in Runden („Batches“).
//!    Jede Runde rechnet [`THREADS`] Ketten mit je bis zu
//!    [`MAX_ITERATIONS_PER_THREAD`] Schritten. Von Zeit zu Zeit überträgt
//!    `flush` das Festkomma-Histogramm ins f32-Histogramm.
//!    Große Histogramme werden dabei in bis zu vier Bänder geteilt
//!    ([`bands`]), weil ein einzelner Puffer nicht beliebig groß sein darf.
//! 3. Danach gibt es zwei Wege:
//!    - [`GpuRenderer::render_image`] rechnet auch Dichteschätzung und Tone
//!      Mapping auf der GPU (`post.wgsl`, siehe [`post`]) und kopiert nur das
//!      fertige Bild in den Arbeitsspeicher. Das ist der schnelle Weg.
//!    - [`GpuRenderer::render`] kopiert das f32-Histogramm in den
//!      Arbeitsspeicher. Es hat dasselbe Format wie beim CPU-Renderer; so
//!      lassen sich CPU und GPU in Tests vergleichen.
//!
//! Noch nicht drin: ein Shader pro Szene mit nur den benutzten Variationen.
//!
//! Wichtig zum Verständnis von wgpu: Fast alles passiert asynchron. Befehle
//! werden in einen `CommandEncoder` geschrieben, mit `queue.submit` an die
//! GPU geschickt und laufen dann im Hintergrund. Erst `device.poll` mit
//! Warten sorgt dafür, dass die CPU auf das Ergebnis wartet.

pub mod bands;
pub mod buffers;
pub mod post;

use std::fmt;
use std::time::Instant;

use flame_core::Scene;
use flame_core::checkpoint::Checkpoint;
use flame_core::progress::{Progress, Stage};
use flame_core::render::{Geometry, Histogram, RenderOutput, RenderSettings, segment_seed};
use flame_core::tonemap::Image;
use wgpu::util::DeviceExt;

use bands::{Bands, CELL_BYTES, MAX_BANDS};
use buffers::{Round, SceneBuffers, ThreadState};
use post::PostData;

/// Anzahl GPU-Threads, also gleichzeitiger Ketten. Ein Vielfaches der
/// Arbeitsgruppengröße 64 aus dem Shader.
pub const THREADS: u32 = 64 * 1024;

/// Schritte pro Thread und Runde. Zusammen mit [`THREADS`] ergibt das höchstens
/// 2²³ Treffer pro Runde. Selbst wenn alle in derselben Zelle landen, bleibt
/// der Festkommawert (Treffer · 256) unter 2³², also läuft nichts über.
pub const MAX_ITERATIONS_PER_THREAD: u32 = 128;

/// Arbeitsgruppengrößen, wie im Shader (`@workgroup_size`).
const CHAOS_GROUP: u32 = 64;
const FLUSH_GROUP: u32 = 256;
const DENSITY_GROUP: u32 = 8;
const TONEMAP_GROUP: u32 = 16;

/// Größe der Stücke, in denen große Puffer zurückgelesen werden. So braucht
/// es keinen Zwischenpuffer von der Größe des ganzen Bildes.
const READ_CHUNK: u64 = 64 << 20;

#[derive(Debug)]
pub enum GpuError {
    /// Keine passende Grafikkarte oder kein Treiber gefunden.
    NoAdapter(String),
    Device(String),
    /// Das Histogramm ist größer, als die Karte in einem Puffer erlaubt.
    HistogramTooLarge {
        bytes: u64,
        limit: u64,
    },
    /// Das fertige Bild ist größer, als die Karte in einem Puffer erlaubt.
    ImageTooLarge {
        bytes: u64,
        limit: u64,
    },
    /// Die Grafikkarte hat nicht genug Speicher.
    OutOfMemory(String),
    Readback(String),
    /// Abgebrochen (über `Progress::cancelled`).
    Cancelled,
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(e) => write!(f, "keine Grafikkarte gefunden: {e}"),
            Self::Device(e) => write!(f, "Grafikkarte lässt sich nicht öffnen: {e}"),
            Self::HistogramTooLarge { bytes, limit } => write!(
                f,
                "Histogramm mit {:.1} GB ist größer als möglich ({:.1} GB); \
                 kleiner rendern oder weniger Oversampling",
                *bytes as f64 / 1e9,
                *limit as f64 / 1e9
            ),
            Self::ImageTooLarge { bytes, limit } => write!(
                f,
                "Bild mit {:.1} GB passt nicht in einen GPU-Puffer ({:.1} GB)",
                *bytes as f64 / 1e9,
                *limit as f64 / 1e9
            ),
            Self::OutOfMemory(e) => write!(f, "zu wenig Grafikspeicher: {e}"),
            Self::Readback(e) => write!(f, "Ergebnis lässt sich nicht lesen: {e}"),
            Self::Cancelled => write!(f, "abgebrochen"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Eine geöffnete Grafikkarte mit fertig übersetztem Shader. Einmal anlegen
/// und für mehrere Bilder benutzen; das Öffnen dauert spürbar.
pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    chaos: wgpu::ComputePipeline,
    flush: wgpu::ComputePipeline,
    post_layout: wgpu::BindGroupLayout,
    density: wgpu::ComputePipeline,
    tonemap: wgpu::ComputePipeline,
    /// So groß darf ein Puffer laut Karte höchstens sein.
    max_buffer_bytes: u64,
    /// Größe eines Histogramm-Bandes in Bytes, höchstens `max_buffer_bytes`.
    max_band_bytes: u64,
    /// Name der Karte und des Backends, z. B. für die Ausgabe der CLI.
    pub adapter_name: String,
}

impl GpuRenderer {
    /// Öffnet die leistungsstärkste Grafikkarte.
    ///
    /// `pollster::block_on` wartet auf ein `async`-Ergebnis. wgpu ist async,
    /// weil es auch im Browser läuft; in einem Kommandozeilenprogramm wollen
    /// wir einfach warten.
    pub fn new() -> Result<Self, GpuError> {
        // Nur die „primären“ Schnittstellen (Vulkan, DirectX 12, Metal), nicht
        // OpenGL: Über OpenGL laufen Compute-Shader nur eingeschränkt, und es
        // verträgt sich nicht mit einem Fenster, das selbst schon OpenGL
        // benutzt (wie der Editor). `with_env` lässt die Umgebungsvariable
        // WGPU_BACKEND trotzdem eine andere Wahl treffen.
        let instance = wgpu::Instance::new(
            wgpu::InstanceDescriptor {
                backends: wgpu::Backends::PRIMARY,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            }
            .with_env(),
        );
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| GpuError::NoAdapter(e.to_string()))?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);

        // Wir verlangen die Grenzen, die die Karte kann, nicht die
        // vorsichtigen Standardwerte (z. B. nur 128 MB pro Speicherpuffer).
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("flame-gpu"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| GpuError::Device(e.to_string()))?;

        // Zwei Shader mit je zwei Einstiegspunkten. Bindungen in chaos.wgsl:
        // 0 Uniform, 1–4 nur lesen, 5–14 auch schreiben. In post.wgsl:
        // 0 Uniform, 1–7 nur lesen, 8–12 auch schreiben.
        let layout = bind_group_layout(&device, 1..=4, 5..=14);
        let post_layout = bind_group_layout(&device, 1..=7, 8..=12);
        let [chaos, flush] = pipelines(
            &device,
            &layout,
            "chaos.wgsl",
            include_str!("chaos.wgsl"),
            ["chaos", "flush"],
        );
        let [density, tonemap] = pipelines(
            &device,
            &post_layout,
            "post.wgsl",
            include_str!("post.wgsl"),
            ["density", "tonemap"],
        );

        let limits = device.limits();
        let max_buffer_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);

        Ok(Self {
            device,
            queue,
            layout,
            chaos,
            flush,
            post_layout,
            density,
            tonemap,
            max_buffer_bytes,
            max_band_bytes: max_buffer_bytes,
            adapter_name,
        })
    }

    /// Größte Bandgröße in Bytes (für Tests kleiner stellbar, damit die
    /// Aufteilung in Bänder auch mit kleinen Bildern geprüft wird).
    pub fn max_band_bytes(&self) -> u64 {
        self.max_band_bytes
    }

    pub fn set_max_band_bytes(&mut self, bytes: u64) {
        self.max_band_bytes = bytes.min(self.max_band_bytes);
    }

    /// Rendert das Histogramm einer Szene; Gegenstück zu
    /// [`flame_core::render::render`] mit demselben Ergebnistyp.
    pub fn render(
        &self,
        scene: &Scene,
        settings: &RenderSettings,
    ) -> Result<RenderOutput, GpuError> {
        let run = self.chaos_game(scene, settings, None, 0, settings.total_iterations(), &())?;
        let cells = self.read_histogram(&run.gpu, &run.bands)?;
        Ok(RenderOutput {
            histogram: Histogram {
                width: run.bands.width,
                height: run.bands.height,
                cells,
            },
            geometry: run.geometry,
            iterations: run.iterations,
            // Der Shader zählt Neustarts nicht mit; dafür bräuchte es noch
            // einen Zähler-Puffer. Bisher nicht nötig.
            restarts: 0,
            // Bei der GPU steht hier die Zahl der Übertragungen statt Threads.
            workers: run.flushes,
        })
    }

    /// Rendert das fertige Bild komplett auf der GPU: Chaos Game,
    /// Dichteschätzung und Tone Mapping. Gegenstück zu `render` plus
    /// [`flame_core::tonemap::tone_map`].
    ///
    /// `progress` bekommt laufend den Stand; `&()` heißt: keine Anzeige.
    pub fn render_image(
        &self,
        scene: &Scene,
        settings: &RenderSettings,
        progress: &dyn Progress,
    ) -> Result<GpuImage, GpuError> {
        // Vorher prüfen, damit nicht erst nach dem Chaos Game ein Fehler kommt.
        let image_bytes = self.image_bytes(settings)?;

        let start = Instant::now();
        let total = settings.total_iterations();
        let run = self.chaos_game(scene, settings, None, 0, total, progress)?;
        if run.iterations < total {
            return Err(GpuError::Cancelled);
        }
        let chaos_seconds = start.elapsed().as_secs_f64();
        self.finish(scene, settings, run, chaos_seconds, image_bytes, progress)
    }

    /// Wie [`Self::render_image`], aber aus mehreren Szenen in ein
    /// Histogramm, z. B. für Bewegungsunschärfe. Gegenstück zu
    /// [`flame_core::render::render_blurred`]; die Iterationen werden genauso
    /// aufgeteilt.
    ///
    /// `scene` ist das Bild selbst, mit ihm wird getönt. Zwischen zwei
    /// Szenen wandert das Histogramm einmal zurück in den Hauptspeicher und
    /// wieder auf die Karte, weil `chaos_game` für jede Szene neue Puffer
    /// anlegt. Bei Videogrößen kostet das wenig.
    pub fn render_image_blurred(
        &self,
        scene: &Scene,
        samples: &[Scene],
        settings: &RenderSettings,
        progress: &dyn Progress,
    ) -> Result<GpuImage, GpuError> {
        let Some((last, earlier)) = samples.split_last() else {
            return self.render_image(scene, settings, progress);
        };
        let geometry = Geometry::new(scene, settings);
        assert!(
            samples
                .iter()
                .all(|s| Geometry::new(s, settings) == geometry),
            "alle Szenen brauchen denselben Filter"
        );
        let image_bytes = self.image_bytes(settings)?;
        let start = Instant::now();
        let total = settings.total_iterations();
        let n = samples.len() as u64;
        let until = |k: u64| total * k / n;
        // `Option<Histogram>`: vor der ersten Szene gibt es noch keins.
        let mut histogram: Option<Histogram> = None;
        let mut iterations = 0;
        for (k, sample) in earlier.iter().enumerate() {
            let k = k as u64;
            let run = self.chaos_game(
                sample,
                settings,
                histogram.as_ref(),
                until(k),
                until(k + 1),
                progress,
            )?;
            iterations += run.iterations;
            let cells = self.read_histogram(&run.gpu, &run.bands)?;
            histogram = Some(Histogram {
                width: run.bands.width,
                height: run.bands.height,
                cells,
            });
        }
        // Die letzte Szene bleibt auf der Karte und geht direkt weiter in die
        // Nachbearbeitung.
        let mut run = self.chaos_game(
            last,
            settings,
            histogram.as_ref(),
            until(n - 1),
            total,
            progress,
        )?;
        run.iterations += iterations;
        if run.iterations < total {
            return Err(GpuError::Cancelled);
        }
        let chaos_seconds = start.elapsed().as_secs_f64();
        self.finish(scene, settings, run, chaos_seconds, image_bytes, progress)
    }

    /// Rechnet einen Checkpoint auf der GPU weiter, bis `until` Iterationen
    /// erreicht sind (oder abgebrochen wird), und liest das Histogramm zurück.
    pub fn advance(
        &self,
        checkpoint: &mut Checkpoint,
        until: u64,
        progress: &dyn Progress,
    ) -> Result<(), GpuError> {
        let until = until.min(checkpoint.total());
        let run = self.chaos_game(
            &checkpoint.scene,
            &checkpoint.settings,
            Some(&checkpoint.histogram),
            checkpoint.iterations,
            until,
            progress,
        )?;
        checkpoint.histogram.cells = self.read_histogram(&run.gpu, &run.bands)?;
        checkpoint.iterations += run.iterations;
        Ok(())
    }

    /// Dichteschätzung und Tone Mapping für das Histogramm eines Checkpoints.
    pub fn image_from(
        &self,
        checkpoint: &Checkpoint,
        progress: &dyn Progress,
    ) -> Result<GpuImage, GpuError> {
        let (scene, settings) = (&checkpoint.scene, &checkpoint.settings);
        let image_bytes = self.image_bytes(settings)?;
        let done = checkpoint.iterations;
        // Null Iterationen: lädt nur das Histogramm auf die Karte.
        let run = self.chaos_game(
            scene,
            settings,
            Some(&checkpoint.histogram),
            done,
            done,
            progress,
        )?;
        self.finish(scene, settings, run, 0.0, image_bytes, progress)
    }

    /// Größe des fertigen Bildes auf der Karte, mit Prüfung der Grenze.
    fn image_bytes(&self, settings: &RenderSettings) -> Result<u64, GpuError> {
        let bytes = u64::from(settings.width) * u64::from(settings.height) * 8;
        if bytes > self.max_buffer_bytes {
            return Err(GpuError::ImageTooLarge {
                bytes,
                limit: self.max_buffer_bytes,
            });
        }
        Ok(bytes)
    }

    /// Nachbearbeitung nach dem Chaos Game.
    fn finish(
        &self,
        scene: &Scene,
        settings: &RenderSettings,
        run: ChaosRun,
        chaos_seconds: f64,
        image_bytes: u64,
        progress: &dyn Progress,
    ) -> Result<GpuImage, GpuError> {
        let start = Instant::now();
        let data = PostData::new(scene, settings, &run.geometry, run.bands.rows);
        let image = self.post_process(&run.gpu, &data, image_bytes, progress)?;
        Ok(GpuImage {
            image,
            iterations: run.iterations,
            flushes: run.flushes,
            chaos_seconds,
            post_seconds: start.elapsed().as_secs_f64(),
        })
    }

    /// Das Chaos Game für die Iterationen `done..until`, aufbauend auf dem
    /// Histogramm `start` (falls vorhanden). Das Ergebnis bleibt auf der
    /// Grafikkarte; `ChaosRun::iterations` zählt nur die neu gerechneten.
    fn chaos_game(
        &self,
        scene: &Scene,
        settings: &RenderSettings,
        start: Option<&Histogram>,
        done: u64,
        until: u64,
        progress: &dyn Progress,
    ) -> Result<ChaosRun, GpuError> {
        let geometry = Geometry::new(scene, settings);
        let (hw, hh) = geometry.histogram_size();
        let bands =
            Bands::plan(hw, hh, self.max_band_bytes).ok_or(GpuError::HistogramTooLarge {
                bytes: hw as u64 * hh as u64 * CELL_BYTES,
                limit: self.max_band_bytes * MAX_BANDS as u64,
            })?;
        // Der Shader zählt Werte mit u32; mehr als 2³² Werte gehen nicht.
        let values = hw as u64 * hh as u64 * 4;
        if values > u64::from(u32::MAX) {
            return Err(GpuError::HistogramTooLarge {
                bytes: bands.total_bytes(),
                limit: u64::from(u32::MAX) * 4,
            });
        }

        let data = SceneBuffers::new(scene);
        let gpu = self.upload(&data, &bands)?;
        if let Some(start) = start {
            // Den bisherigen Stand Band für Band ins f32-Histogramm laden.
            // `cast_slice` sieht die Zellen ([f32; 4]) einfach als Bytes an.
            for (k, accum) in gpu.accum.iter().take(bands.count).enumerate() {
                let rows = bands.row_range(k);
                let cells = &start.cells[rows.start * hw..rows.end * hw];
                let bytes: &[u8] = bytemuck::cast_slice(cells);
                // In Stücken, damit wgpu keinen Zwischenpuffer von Gigabytes
                // anlegen muss; nach jedem Stück abschicken gibt ihn frei.
                for (i, chunk) in bytes.chunks(READ_CHUNK as usize).enumerate() {
                    self.queue.write_buffer(accum, i as u64 * READ_CHUNK, chunk);
                    self.queue.submit([]);
                }
            }
        }

        // Runden planen: volle Runden, solange genug übrig ist; in der letzten
        // bekommt jeder Thread `remaining / THREADS` Schritte und die ersten
        // `remaining % THREADS` Threads einen mehr. So stimmt die Summe genau.
        let total = until.saturating_sub(done);
        let seed = segment_seed(settings.seed, done);
        let threads = u64::from(THREADS);
        let per_round = threads * u64::from(MAX_ITERATIONS_PER_THREAD);
        let rounds = total.div_ceil(per_round);

        // `flush` liest und schreibt das ganze Histogramm; bei A2 sind das
        // Gigabytes. Deshalb nicht nach jeder Runde, sondern so selten wie
        // möglich, aber oft genug, dass kein u32 überläuft (siehe `next_interval`).
        let mut interval = 1;
        let mut since_flush = 0;
        let mut flushes = 0;

        // Der Fortschritt zählt über den ganzen Render, auch beim Fortsetzen.
        let mut tracker = Tracker::new(
            &self.device,
            progress,
            Stage::ChaosGame,
            done,
            settings.total_iterations(),
        );
        let mut computed = 0;
        for round in 0..rounds {
            // Abbruch nur zwischen den Runden; die laufende wird fertig gerechnet.
            if progress.cancelled() {
                break;
            }
            let remaining = total - round * per_round;
            let (per_thread, extra) = if remaining >= per_round {
                (MAX_ITERATIONS_PER_THREAD, 0)
            } else {
                ((remaining / threads) as u32, (remaining % threads) as u32)
            };
            let params = data.params(
                scene,
                &geometry,
                seed,
                bands.rows as u32,
                Round {
                    iterations_per_thread: per_thread,
                    extra_threads: extra,
                    first: round == 0,
                },
            );
            self.queue
                .write_buffer(&gpu.params, 0, bytemuck::bytes_of(&params));

            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                // Der Block begrenzt die Lebensdauer von `pass`: Erst wenn er
                // endet, ist der Pass abgeschlossen und `encoder` wieder frei.
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &gpu.bind_group, &[]);
                pass.set_pipeline(&self.chaos);
                pass.dispatch_workgroups(THREADS / CHAOS_GROUP, 1, 1);
            }
            let index = self.queue.submit([encoder.finish()]);
            computed = total.min((round + 1) * per_round);
            tracker.submitted(index, done + computed)?;
            since_flush += 1;

            if since_flush >= interval || round + 1 == rounds {
                let max_value = self.flush(&gpu, values)?;
                interval = next_interval(max_value, since_flush);
                since_flush = 0;
                flushes += 1;
                // `flush` hat auf die GPU gewartet, alles bisher ist fertig.
                tracker.finished(done + computed);
            }
        }
        // Nach einem Abbruch steckt der Rest noch im u32-Histogramm.
        if since_flush > 0 {
            self.flush(&gpu, values)?;
            flushes += 1;
        }

        Ok(ChaosRun {
            gpu,
            bands,
            geometry,
            iterations: computed,
            flushes,
        })
    }

    /// Dichteschätzung und Tone Mapping auf dem Histogramm, das
    /// `chaos_game` auf der Karte hinterlassen hat.
    fn post_process(
        &self,
        gpu: &GpuBuffers,
        data: &PostData,
        image_bytes: u64,
        progress: &dyn Progress,
    ) -> Result<Image, GpuError> {
        use wgpu::BufferUsages as U;

        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let init = |label: &str, contents: &[u8], usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                })
        };
        let params = init(
            "post_params",
            bytemuck::bytes_of(&data.params),
            U::UNIFORM | U::COPY_DST,
        );
        let kernels = init("kernels", bytemuck::cast_slice(&data.kernels), U::STORAGE);
        let coefs = init("coefs", bytemuck::cast_slice(&data.coefs), U::STORAGE);
        let spatial = init("spatial", bytemuck::cast_slice(&data.spatial), U::STORAGE);
        let image = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("image"),
            size: image_bytes,
            usage: U::STORAGE | U::COPY_SRC,
            mapped_at_creation: false,
        });

        // Reihenfolge = Bindungsnummer in post.wgsl. `hist` wird hier zum
        // Ergebnis der Dichteschätzung (`out0`…`out3`).
        let mut bound = vec![&params, &kernels, &coefs, &spatial];
        bound.extend(&gpu.accum);
        bound.extend(&gpu.hist);
        bound.push(&image);
        let bind_group = self.bind_group(&self.post_layout, &bound);
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(GpuError::OutOfMemory(error.to_string()));
        }

        // Dichteschätzung: viele kleine Dispatches, jeder mit eigenen
        // Parametern (Schachbrettfarbe, erste Kachelzeile). Jeder wird
        // einzeln abgeschickt, weil `write_buffer` erst beim nächsten
        // `submit` wirkt.
        let dispatches = data.dispatches();
        // Jeder Dispatch der Dichteschätzung ist ein Schritt, Tone Mapping der letzte.
        let steps = dispatches.len() as u64 + 1;
        let mut tracker = Tracker::new(&self.device, progress, Stage::ToneMapping, 0, steps);
        for (i, d) in dispatches.iter().enumerate() {
            let p = data.density_params(d);
            self.queue.write_buffer(&params, 0, bytemuck::bytes_of(&p));
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &bind_group, &[]);
                pass.set_pipeline(&self.density);
                pass.dispatch_workgroups(
                    d.cols.div_ceil(DENSITY_GROUP),
                    d.rows.div_ceil(DENSITY_GROUP),
                    1,
                );
            }
            let index = self.queue.submit([encoder.finish()]);
            tracker.submitted(index, i as u64 + 1)?;
        }

        // Tone Mapping: ein Thread je Bildpixel.
        let (width, height) = (data.params.width, data.params.height);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_pipeline(&self.tonemap);
            pass.dispatch_workgroups(
                width.div_ceil(TONEMAP_GROUP),
                height.div_ceil(TONEMAP_GROUP),
                1,
            );
        }
        let index = self.queue.submit([encoder.finish()]);
        tracker.submitted(index, steps)?;
        tracker.wait()?;

        // Je Pixel zwei u32 mit vier 16-Bit-Werten (R, G, B, unbenutzt).
        let mut pixels = Vec::with_capacity(width as usize * height as usize);
        self.read_chunks(&image, image_bytes, |bytes| {
            let words: &[u16] = bytemuck::cast_slice(bytes);
            pixels.extend(
                words
                    .chunks_exact(4)
                    .map(|p| [p[0], p[1], p[2]].map(|v| f32::from(v) / 65535.0)),
            );
        })?;
        Ok(Image {
            width,
            height,
            pixels,
        })
    }

    /// Startet `flush` und wartet auf das Ergebnis: den größten u32-Wert, der
    /// seit dem letzten Mal im Histogramm stand.
    fn flush(&self, gpu: &GpuBuffers, values: u64) -> Result<u32, GpuError> {
        self.queue.write_buffer(&gpu.stats, 0, &[0; 4]);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &gpu.bind_group, &[]);
            pass.set_pipeline(&self.flush);
            let (x, y) = flush_groups(values);
            pass.dispatch_workgroups(x, y, 1);
        }
        encoder.copy_buffer_to_buffer(&gpu.stats, 0, &gpu.stats_staging, 0, 4);
        self.queue.submit([encoder.finish()]);

        let max_value = {
            let bytes = self.read_staging(&gpu.stats_staging)?;
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        };
        // Erst wenn die Ansicht (`bytes`) weg ist, darf der Puffer wieder an
        // die GPU zurück; sonst schlägt das nächste Kopieren fehl.
        gpu.stats_staging.unmap();
        Ok(max_value)
    }

    /// Legt alle Puffer an und verbindet sie zu einer „Bind Group“, der
    /// Zuordnung von Puffer zu `@binding(n)` im Shader.
    fn upload(&self, data: &SceneBuffers, bands: &Bands) -> Result<GpuBuffers, GpuError> {
        use wgpu::BufferUsages as U;

        // Fängt „Speicher voll“ ab, statt das Programm abstürzen zu lassen.
        // Alle Fehler zwischen `push_error_scope` und `pop` landen hier.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        let init = |label: &str, contents: &[u8], usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                })
        };
        let empty = |label: &str, size: u64, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                // Neue Puffer sind bei wgpu immer mit Nullen gefüllt.
                mapped_at_creation: false,
            })
        };

        let params = empty(
            "params",
            std::mem::size_of::<buffers::Params>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let xforms = init("xforms", bytemuck::cast_slice(&data.xforms), U::STORAGE);
        let variations = init(
            "variations",
            bytemuck::cast_slice(&data.variations),
            U::STORAGE,
        );
        let selector = init("selector", bytemuck::cast_slice(&data.selector), U::STORAGE);
        let palette = init("palette", bytemuck::cast_slice(&data.palette), U::STORAGE);
        let states = empty(
            "states",
            u64::from(THREADS) * std::mem::size_of::<ThreadState>() as u64,
            U::STORAGE,
        );
        // Je Band ein u32- und ein f32-Puffer. Unbenutzte Bänder bekommen
        // einen Platzhalter mit 16 Byte, weil jede Bindung belegt sein muss.
        let band_buffer = |label: &str, k: usize, usage| {
            let size = if k < bands.count {
                bands.band_bytes(k)
            } else {
                CELL_BYTES
            };
            empty(&format!("{label}{k}"), size, usage)
        };
        let hist: Vec<wgpu::Buffer> = (0..MAX_BANDS)
            .map(|k| band_buffer("hist", k, U::STORAGE))
            .collect();
        let accum: Vec<wgpu::Buffer> = (0..MAX_BANDS)
            .map(|k| band_buffer("accum", k, U::STORAGE | U::COPY_SRC | U::COPY_DST))
            .collect();
        let stats = empty("stats", 4, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let stats_staging = empty("stats_staging", 4, U::MAP_READ | U::COPY_DST);

        // Reihenfolge = Bindungsnummer im Shader.
        let mut bound = vec![&params, &xforms, &variations, &selector, &palette, &states];
        bound.extend(&hist);
        bound.extend(&accum);
        bound.push(&stats);
        let bind_group = self.bind_group(&self.layout, &bound);

        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(GpuError::OutOfMemory(error.to_string()));
        }

        Ok(GpuBuffers {
            params,
            hist,
            accum,
            stats,
            stats_staging,
            bind_group,
        })
    }

    /// Liest das f32-Histogramm Band für Band in den Arbeitsspeicher.
    fn read_histogram(&self, gpu: &GpuBuffers, bands: &Bands) -> Result<Vec<[f32; 4]>, GpuError> {
        let mut cells = Vec::with_capacity(bands.width * bands.height);
        // `take` nimmt nur die benutzten Bänder; die übrigen Puffer sind
        // Platzhalter, weil der Shader immer vier Bindungen erwartet.
        // `enumerate` liefert zu jedem Element seine Nummer `k` mit.
        for (k, accum) in gpu.accum.iter().take(bands.count).enumerate() {
            self.read_chunks(accum, bands.band_bytes(k), |bytes| {
                // Die Bytes als f32 lesen und je 4 zu einer Zelle zusammenfassen.
                let floats: &[f32] = bytemuck::cast_slice(bytes);
                cells.extend(floats.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]));
            })?;
        }
        Ok(cells)
    }

    /// Liest die ersten `size` Bytes eines Puffers in Stücken von höchstens
    /// [`READ_CHUNK`] Bytes und gibt jedes Stück an `f`.
    ///
    /// `impl FnMut(&[u8])` heißt: irgendeine Funktion oder Closure, die ein
    /// Stück Bytes bekommt und dabei Variablen von außen verändern darf
    /// (`Mut`), hier z. B. einen `Vec` mit Ergebnissen.
    fn read_chunks(
        &self,
        buffer: &wgpu::Buffer,
        size: u64,
        mut f: impl FnMut(&[u8]),
    ) -> Result<(), GpuError> {
        // Ein Puffer, den die CPU lesen darf („staging“). Die GPU kopiert
        // Stück für Stück hinein, die CPU liest es danach aus.
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: size.min(READ_CHUNK),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut offset = 0;
        while offset < size {
            let len = (size - offset).min(READ_CHUNK);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, len);
            self.queue.submit([encoder.finish()]);
            {
                let view = self.read_staging(&staging)?;
                f(&view[..len as usize]);
            }
            staging.unmap();
            offset += len;
        }
        Ok(())
    }

    /// Verbindet Puffer mit den Bindungen 0, 1, 2, … eines Layouts.
    fn bind_group(
        &self,
        layout: &wgpu::BindGroupLayout,
        bound: &[&wgpu::Buffer],
    ) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = bound
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &entries,
        })
    }

    /// Wartet, bis die GPU fertig ist, und gibt den Inhalt eines
    /// `MAP_READ`-Puffers zurück.
    fn read_staging(&self, staging: &wgpu::Buffer) -> Result<wgpu::BufferView, GpuError> {
        // `map_async` meldet sich über einen Callback. Ein Kanal (`channel`)
        // reicht das Ergebnis aus dem Callback zurück zu uns.
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        rx.recv()
            .map_err(|e| GpuError::Readback(e.to_string()))?
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        staging
            .get_mapped_range(..)
            .map_err(|e| GpuError::Readback(e.to_string()))
    }
}

/// Meldet den Fortschritt der GPU erst, wenn die Arbeit wirklich fertig ist.
///
/// `queue.submit` kehrt sofort zurück, die GPU rechnet im Hintergrund. Würde
/// man gleich nach dem Abschicken melden, liefe die Anzeige der GPU davon.
/// Deshalb wartet der Tracker nach jedem Abschicken auf den *vorherigen*
/// Auftrag. So hat die GPU immer einen Auftrag in der Warteschlange und
/// läuft nie leer, und die Anzeige hinkt höchstens einen Auftrag hinterher.
///
/// `'a` ist eine Lebensdauer: Der Tracker leiht sich `device` und `progress`
/// und darf deshalb nicht länger leben als diese.
struct Tracker<'a> {
    device: &'a wgpu::Device,
    progress: &'a dyn Progress,
    stage: Stage,
    total: u64,
    /// Zuletzt abgeschickter Auftrag und der Stand, wenn er fertig ist.
    pending: Option<(Option<wgpu::SubmissionIndex>, u64)>,
}

impl<'a> Tracker<'a> {
    fn new(
        device: &'a wgpu::Device,
        progress: &'a dyn Progress,
        stage: Stage,
        done: u64,
        total: u64,
    ) -> Self {
        progress.report(stage, done, total);
        Self {
            device,
            progress,
            stage,
            total,
            pending: None,
        }
    }

    /// Ein Auftrag ist abgeschickt; ist er fertig, ist `done` erreicht.
    /// `submit` liefert die Nummer des Auftrags als `Option`; ohne Nummer
    /// wird einfach auf alles gewartet.
    fn submitted(
        &mut self,
        index: Option<wgpu::SubmissionIndex>,
        done: u64,
    ) -> Result<(), GpuError> {
        // `replace` legt den neuen Auftrag ab und gibt den alten heraus.
        if let Some((previous, done)) = self.pending.replace((index, done)) {
            self.wait_for(previous)?;
            self.progress.report(self.stage, done, self.total);
        }
        Ok(())
    }

    /// Alles bis `done` ist bekanntermaßen fertig (die GPU hat gewartet).
    fn finished(&mut self, done: u64) {
        self.pending = None;
        self.progress.report(self.stage, done, self.total);
    }

    /// Wartet auf den letzten Auftrag.
    fn wait(&mut self) -> Result<(), GpuError> {
        if let Some((index, done)) = self.pending.take() {
            self.wait_for(index)?;
            self.progress.report(self.stage, done, self.total);
        }
        Ok(())
    }

    fn wait_for(&self, index: Option<wgpu::SubmissionIndex>) -> Result<(), GpuError> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: index,
                timeout: None,
            })
            .map(|_| ())
            .map_err(|e| GpuError::Readback(e.to_string()))
    }
}

/// Ergebnis von [`GpuRenderer::render_image`].
pub struct GpuImage {
    pub image: Image,
    pub iterations: u64,
    /// Wie oft das u32-Histogramm ins f32-Histogramm übertragen wurde.
    pub flushes: usize,
    pub chaos_seconds: f64,
    /// Dichteschätzung, Tone Mapping und Zurücklesen des Bildes.
    pub post_seconds: f64,
}

/// Was das Chaos Game auf der Karte hinterlässt.
struct ChaosRun {
    gpu: GpuBuffers,
    bands: Bands,
    geometry: Geometry,
    iterations: u64,
    flushes: usize,
}

/// Die Puffer, die nach dem Hochladen noch gebraucht werden.
struct GpuBuffers {
    params: wgpu::Buffer,
    /// u32-Histogramm; nach dem Chaos Game leer und frei für die
    /// Dichteschätzung.
    hist: Vec<wgpu::Buffer>,
    accum: Vec<wgpu::Buffer>,
    stats: wgpu::Buffer,
    stats_staging: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Größter u32-Wert, der zwischen zwei `flush` erreicht werden darf. Ein
/// Viertel von 2³² als Sicherheitsabstand, weil eine Zelle in späteren
/// Runden mehr abbekommen kann als in den gemessenen.
const SAFE_VALUE: u64 = (u32::MAX / 4) as u64;

/// Höchstens so viele Runden zwischen zwei `flush`.
const MAX_INTERVAL: u64 = 64;

/// Wie viele Runden bis zum nächsten `flush`? Aus dem gemessenen Maximum
/// nach `rounds` Runden wird der Zuwachs pro Runde geschätzt.
fn next_interval(max_value: u32, rounds: u64) -> u64 {
    let per_round = (u64::from(max_value) / rounds.max(1)).max(1);
    (SAFE_VALUE / per_round).clamp(1, MAX_INTERVAL)
}

/// Arbeitsgruppen für `flush`: ein Thread je Wert, auf x und y verteilt,
/// weil eine Dimension höchstens 65 535 Gruppen haben darf.
fn flush_groups(values: u64) -> (u32, u32) {
    let groups = values.div_ceil(u64::from(FLUSH_GROUP));
    let x = groups.min(65_535);
    let y = groups.div_ceil(x);
    (x as u32, y as u32)
}

/// Übersetzt einen Shader und legt für jeden Einstiegspunkt eine Pipeline an.
///
/// `[&str; N]` mit `const N: usize` ist ein Array fester Länge, dessen Länge
/// der Aufrufer bestimmt; zurück kommen genauso viele Pipelines, die man mit
/// `let [a, b] = …` direkt auspacken kann.
fn pipelines<const N: usize>(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    source: &str,
    entries: [&str; N],
) -> [wgpu::ComputePipeline; N] {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    entries.map(|entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    })
}

/// Beschreibt die Bindungen eines Shaders: 0 ist ein Uniform-Puffer, die
/// Nummern in `read` werden nur gelesen, die in `write` auch beschrieben.
fn bind_group_layout(
    device: &wgpu::Device,
    read: std::ops::RangeInclusive<u32>,
    write: std::ops::RangeInclusive<u32>,
) -> wgpu::BindGroupLayout {
    let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let read_only = wgpu::BufferBindingType::Storage { read_only: true };
    let read_write = wgpu::BufferBindingType::Storage { read_only: false };
    let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform)];
    entries.extend(read.map(|b| entry(b, read_only)));
    entries.extend(write.map(|b| entry(b, read_write)));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("flame"),
        entries: &entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flush_covers_every_value() {
        for values in [
            1,
            255,
            256,
            257,
            65_535 * 256,
            65_535 * 256 + 1,
            100_000_000,
        ] {
            let (x, y) = flush_groups(values);
            assert!(x <= 65_535 && y <= 65_535);
            assert!(u64::from(x) * u64::from(y) * 256 >= values, "{values}");
        }
    }

    #[test]
    fn flush_interval_adapts_to_density() {
        // Dünn besetzt: lange warten, aber höchstens MAX_INTERVAL.
        assert_eq!(next_interval(1000, 1), MAX_INTERVAL);
        // Eine sehr dichte Zelle: nach jeder Runde übertragen.
        assert_eq!(next_interval(u32::MAX / 2, 1), 1);
        // Dazwischen: Zuwachs pro Runde 10⁷, Grenze ≈ 1,07 · 10⁹ → 107 Runden,
        // begrenzt auf 64; bei 4 · 10⁷ pro Runde → 26 Runden.
        assert_eq!(next_interval(40_000_000, 1), 26);
        assert_eq!(next_interval(80_000_000, 2), 26);
    }

    #[test]
    fn one_round_cannot_overflow_a_cell() {
        let max_hits = u64::from(THREADS) * u64::from(MAX_ITERATIONS_PER_THREAD);
        // Farbe und Deckkraft sind höchstens 1, also höchstens 256 je Treffer.
        assert!(max_hits * 256 <= u64::from(u32::MAX));
    }
}
