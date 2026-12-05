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
//! 3. Am Ende wird das f32-Histogramm in den Arbeitsspeicher kopiert. Es hat
//!    dasselbe Format wie beim CPU-Renderer, deshalb funktionieren
//!    Dichteschätzung, Tone Mapping und Export unverändert.
//!
//! Noch nicht drin: Dichteschätzung und Tone Mapping auf der GPU, ein Shader
//! pro Szene mit nur den benutzten Variationen.
//!
//! Wichtig zum Verständnis von wgpu: Fast alles passiert asynchron. Befehle
//! werden in einen `CommandEncoder` geschrieben, mit `queue.submit` an die
//! GPU geschickt und laufen dann im Hintergrund. Erst `device.poll` mit
//! Warten sorgt dafür, dass die CPU auf das Ergebnis wartet.

pub mod bands;
pub mod buffers;

use std::fmt;

use flame_core::Scene;
use flame_core::render::{Geometry, Histogram, RenderOutput, RenderSettings};
use wgpu::util::DeviceExt;

use bands::{Bands, CELL_BYTES, MAX_BANDS};
use buffers::{Round, SceneBuffers, ThreadState};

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
    /// Die Grafikkarte hat nicht genug Speicher.
    OutOfMemory(String),
    Readback(String),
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
            Self::OutOfMemory(e) => write!(f, "zu wenig Grafikspeicher: {e}"),
            Self::Readback(e) => write!(f, "Ergebnis lässt sich nicht lesen: {e}"),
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
    /// Größe eines Histogramm-Bandes in Bytes, höchstens so viel wie die
    /// Karte pro Puffer erlaubt.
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
        let instance = wgpu::Instance::default();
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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("chaos.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("chaos.wgsl").into()),
        });

        let layout = bind_group_layout(&device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flame"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // Zwei Pipelines aus demselben Shader, je ein Einstiegspunkt.
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let chaos = pipeline("chaos");
        let flush = pipeline("flush");

        let limits = device.limits();
        let max_band_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);

        Ok(Self {
            device,
            queue,
            layout,
            chaos,
            flush,
            max_band_bytes,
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

        // Runden planen: volle Runden, solange genug übrig ist; in der letzten
        // bekommt jeder Thread `remaining / THREADS` Schritte und die ersten
        // `remaining % THREADS` Threads einen mehr. So stimmt die Summe genau.
        let total = settings.total_iterations();
        let threads = u64::from(THREADS);
        let per_round = threads * u64::from(MAX_ITERATIONS_PER_THREAD);
        let rounds = total.div_ceil(per_round).max(1);

        // `flush` liest und schreibt das ganze Histogramm; bei A2 sind das
        // Gigabytes. Deshalb nicht nach jeder Runde, sondern so selten wie
        // möglich, aber oft genug, dass kein u32 überläuft (siehe `next_interval`).
        let mut interval = 1;
        let mut since_flush = 0;
        let mut flushes = 0;

        for round in 0..rounds {
            let remaining = total - round * per_round;
            let (per_thread, extra) = if remaining >= per_round {
                (MAX_ITERATIONS_PER_THREAD, 0)
            } else {
                ((remaining / threads) as u32, (remaining % threads) as u32)
            };
            let params = data.params(
                scene,
                &geometry,
                settings.seed,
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
            self.queue.submit([encoder.finish()]);
            since_flush += 1;

            if since_flush >= interval || round + 1 == rounds {
                let max_value = self.flush(&gpu, values)?;
                interval = next_interval(max_value, since_flush);
                since_flush = 0;
                flushes += 1;
            }
        }

        let cells = self.read_histogram(&gpu, &bands)?;
        Ok(RenderOutput {
            histogram: Histogram {
                width: hw,
                height: hh,
                cells,
            },
            geometry,
            iterations: total,
            // Der Shader zählt Neustarts nicht mit; dafür bräuchte es noch
            // einen Zähler-Puffer. Bisher nicht nötig.
            restarts: 0,
            // Bei der GPU steht hier die Zahl der Übertragungen statt Threads.
            workers: flushes,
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
            .map(|k| band_buffer("accum", k, U::STORAGE | U::COPY_SRC))
            .collect();
        let stats = empty("stats", 4, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let stats_staging = empty("stats_staging", 4, U::MAP_READ | U::COPY_DST);

        // Reihenfolge = Bindungsnummer im Shader.
        let mut bound = vec![&params, &xforms, &variations, &selector, &palette, &states];
        bound.extend(&hist);
        bound.extend(&accum);
        bound.push(&stats);
        let entries: Vec<wgpu::BindGroupEntry> = bound
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flame"),
            layout: &self.layout,
            entries: &entries,
        });

        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(GpuError::OutOfMemory(error.to_string()));
        }

        Ok(GpuBuffers {
            params,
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
            let bytes = bands.band_bytes(k);
            // Ein Puffer, den die CPU lesen darf („staging“). Nur für dieses
            // Band, damit nicht das ganze Histogramm doppelt im Speicher liegt.
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(accum, 0, &staging, 0, bytes);
            self.queue.submit([encoder.finish()]);

            let view = self.read_staging(&staging)?;
            // Die Bytes als f32 lesen und je 4 zu einer Zelle zusammenfassen.
            let floats: &[f32] = bytemuck::cast_slice(&view);
            cells.extend(floats.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]));
        }
        Ok(cells)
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

/// Die Puffer, die nach dem Hochladen noch gebraucht werden.
struct GpuBuffers {
    params: wgpu::Buffer,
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

/// Beschreibt die Bindungen aus `chaos.wgsl`: 0 ist ein Uniform-Puffer,
/// 1 bis 4 werden nur gelesen, ab 5 auch beschrieben (Zustände, vier
/// u32-Bänder, vier f32-Bänder, Statistik).
fn bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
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
    let read = wgpu::BufferBindingType::Storage { read_only: true };
    let write = wgpu::BufferBindingType::Storage { read_only: false };
    let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform)];
    entries.extend((1..=4).map(|b| entry(b, read)));
    entries.extend((5..=14).map(|b| entry(b, write)));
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
