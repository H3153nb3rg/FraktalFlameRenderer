//! GPU-Backend des Fraktal-Flame-Renderers (Phase 1: Chaos Game).
//!
//! Der Ablauf in Kurzform:
//!
//! 1. [`GpuRenderer::new`] sucht eine Grafikkarte (über wgpu: Vulkan, DirectX 12
//!    oder Metal) und übersetzt den Shader `chaos.wgsl`.
//! 2. [`GpuRenderer::render`] lädt die Szene als Puffer hoch
//!    ([`buffers::SceneBuffers`]) und startet den Shader in Runden („Batches“).
//!    Jede Runde rechnet [`THREADS`] Ketten mit je bis zu
//!    [`MAX_ITERATIONS_PER_THREAD`] Schritten und überträgt danach das
//!    Festkomma-Histogramm ins f32-Histogramm.
//! 3. Am Ende wird das f32-Histogramm in den Arbeitsspeicher kopiert. Es hat
//!    dasselbe Format wie beim CPU-Renderer, deshalb funktionieren
//!    Dichteschätzung, Tone Mapping und Export unverändert.
//!
//! Noch nicht in Phase 1: Histogramme über 4 GB (auf mehrere Puffer
//! verteilen), Dichteschätzung und Tone Mapping auf der GPU, ein Shader pro
//! Szene mit nur den benutzten Variationen.
//!
//! Wichtig zum Verständnis von wgpu: Fast alles passiert asynchron. Befehle
//! werden in einen `CommandEncoder` geschrieben, mit `queue.submit` an die
//! GPU geschickt und laufen dann im Hintergrund. Erst `device.poll` mit
//! Warten sorgt dafür, dass die CPU auf das Ergebnis wartet.

pub mod buffers;

use std::fmt;

use flame_core::Scene;
use flame_core::render::{Geometry, Histogram, RenderOutput, RenderSettings};
use wgpu::util::DeviceExt;

use buffers::{SceneBuffers, ThreadState};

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
    Readback(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(e) => write!(f, "keine Grafikkarte gefunden: {e}"),
            Self::Device(e) => write!(f, "Grafikkarte lässt sich nicht öffnen: {e}"),
            Self::HistogramTooLarge { bytes, limit } => write!(
                f,
                "Histogramm mit {:.1} MB ist größer als die Grenze der Karte ({:.1} MB); \
                 kleiner rendern oder auf Phase 2 warten",
                *bytes as f64 / 1e6,
                *limit as f64 / 1e6
            ),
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

        Ok(Self {
            device,
            queue,
            layout,
            chaos,
            flush,
            adapter_name,
        })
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
        let values = (hw * hh * 4) as u64; // R, G, B, Treffer
        let hist_bytes = values * 4;
        let limit = self.device.limits().max_storage_buffer_binding_size;
        if hist_bytes > limit {
            return Err(GpuError::HistogramTooLarge {
                bytes: hist_bytes,
                limit,
            });
        }

        let data = SceneBuffers::new(scene);
        let gpu = self.upload(&data, hist_bytes);

        // Runden planen: volle Runden, solange genug übrig ist; in der letzten
        // bekommt jeder Thread `remaining / THREADS` Schritte und die ersten
        // `remaining % THREADS` Threads einen mehr. So stimmt die Summe genau.
        let total = settings.total_iterations();
        let threads = u64::from(THREADS);
        let per_round = threads * u64::from(MAX_ITERATIONS_PER_THREAD);
        let rounds = total.div_ceil(per_round).max(1);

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
                per_thread,
                extra,
                round == 0,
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
                pass.set_pipeline(&self.flush);
                let (x, y) = flush_groups(values);
                pass.dispatch_workgroups(x, y, 1);
            }
            self.queue.submit([encoder.finish()]);
        }

        let cells = self.read_histogram(&gpu.accum, hist_bytes)?;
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
            workers: THREADS as usize,
        })
    }

    /// Legt alle Puffer an und verbindet sie zu einer „Bind Group“, der
    /// Zuordnung von Puffer zu `@binding(n)` im Shader.
    fn upload(&self, data: &SceneBuffers, hist_bytes: u64) -> GpuBuffers {
        use wgpu::BufferUsages as U;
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
        let hist = empty("hist", hist_bytes, U::STORAGE);
        let accum = empty("accum", hist_bytes, U::STORAGE | U::COPY_SRC);

        let buffers = [
            &params,
            &xforms,
            &variations,
            &selector,
            &palette,
            &states,
            &hist,
            &accum,
        ];
        let entries: Vec<wgpu::BindGroupEntry> = buffers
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

        GpuBuffers {
            params,
            accum,
            bind_group,
        }
    }

    /// Kopiert das f32-Histogramm in einen Puffer, den die CPU lesen darf
    /// („staging“), wartet auf die GPU und liest ihn aus.
    fn read_histogram(&self, accum: &wgpu::Buffer, bytes: u64) -> Result<Vec<[f32; 4]>, GpuError> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(accum, 0, &staging, 0, bytes);
        self.queue.submit([encoder.finish()]);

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

        let view = staging
            .get_mapped_range(..)
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        // Die Bytes als f32 lesen und je 4 zu einer Zelle zusammenfassen.
        let floats: &[f32] = bytemuck::cast_slice(&view);
        let cells = floats
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect();
        Ok(cells)
    }
}

/// Die Puffer, die nach dem Hochladen noch gebraucht werden.
struct GpuBuffers {
    params: wgpu::Buffer,
    accum: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Arbeitsgruppen für `flush`: ein Thread je Wert, auf x und y verteilt,
/// weil eine Dimension höchstens 65 535 Gruppen haben darf.
fn flush_groups(values: u64) -> (u32, u32) {
    let groups = values.div_ceil(u64::from(FLUSH_GROUP));
    let x = groups.min(65_535);
    let y = groups.div_ceil(x);
    (x as u32, y as u32)
}

/// Beschreibt die acht Bindungen aus `chaos.wgsl`: 0 ist ein Uniform-Puffer,
/// 1 bis 4 werden nur gelesen, 5 bis 7 auch beschrieben.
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
    let entries = [
        entry(0, wgpu::BufferBindingType::Uniform),
        entry(1, read),
        entry(2, read),
        entry(3, read),
        entry(4, read),
        entry(5, write),
        entry(6, write),
        entry(7, write),
    ];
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
    fn one_round_cannot_overflow_a_cell() {
        let max_hits = u64::from(THREADS) * u64::from(MAX_ITERATIONS_PER_THREAD);
        // Farbe und Deckkraft sind höchstens 1, also höchstens 256 je Treffer.
        assert!(max_hits * 256 <= u64::from(u32::MAX));
    }
}
