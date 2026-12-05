//! Daten und Planung für `post.wgsl`: Dichteschätzung und Tone Mapping.
//!
//! Hier steht alles, was sich ohne Grafikkarte ausrechnen lässt: die
//! Filterkerne als flache Listen, die Parameter für den Shader und die
//! Aufteilung der Dichteschätzung in Kacheln. Die Kerne selbst kommen aus
//! flame-core, damit CPU und GPU garantiert dieselben Gewichte benutzen.

use bytemuck::{Pod, Zeroable};
use flame_core::Scene;
use flame_core::filter::{DensityKernels, SpatialFilter};
use flame_core::render::{Geometry, RenderSettings};
use flame_core::tonemap::{filter_offset, log_scale};

/// Gegenstück zu `PostParams` in `post.wgsl` (112 Byte).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PostParams {
    pub hist_width: u32,
    pub hist_height: u32,
    pub band_rows: u32,
    pub kernel_count: u32,
    pub ss: u32,
    pub even_factor: f32,
    pub curve: f32,
    pub k1: f32,
    pub k2: f32,
    pub tile: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub color_x: u32,
    pub color_y: u32,
    pub tile_row0: u32,
    pub _pad0: u32,
    pub width: u32,
    pub height: u32,
    pub filter_size: u32,
    pub filter_offset: u32,
    pub os: u32,
    pub gamma_inv: f32,
    pub threshold: f32,
    pub vibrancy: f32,
    pub background: [f32; 3],
    pub _pad1: f32,
}

/// Gegenstück zu `Kernel` in `post.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuKernel {
    /// Erstes Gewicht in der gemeinsamen Liste `coefs`.
    pub start: u32,
    pub half: u32,
}

/// Mindestgröße einer Kachel. Bei kleinen Kernen wären Kacheln sonst winzig
/// und jeder Thread hätte kaum etwas zu tun.
const MIN_TILE: usize = 16;

/// Ziel für die Anzahl Threads je Dispatch der Dichteschätzung. Genug, um
/// die Karte auszulasten, aber nicht so viele, dass ein einzelner Dispatch
/// lange läuft (Windows bricht GPU-Aufgaben nach etwa 2 s ab).
const THREADS_PER_DISPATCH: usize = 16 * 1024;

/// Alles für die Nachbearbeitung, fertig zum Hochladen.
pub struct PostData {
    pub kernels: Vec<GpuKernel>,
    pub coefs: Vec<f32>,
    pub spatial: Vec<f32>,
    /// Parameter ohne Kachelfarbe und -zeile; die setzt [`Self::density_params`].
    pub params: PostParams,
}

impl PostData {
    pub fn new(
        scene: &Scene,
        settings: &RenderSettings,
        geometry: &Geometry,
        band_rows: usize,
    ) -> Self {
        let os = geometry.oversample;
        let (hw, hh) = geometry.histogram_size();

        // Ohne Dichteschätzung: ein einziger Kern, der nur die Zelle selbst
        // trifft. Dann braucht der Shader keinen Sonderfall.
        let (kernels, coefs, curve, reach) = match DensityKernels::new(&scene.filter, os) {
            Some(k) => {
                let (kernels, coefs) = flatten(&k);
                (kernels, coefs, k.curve(), k.max_half())
            }
            None => (vec![GpuKernel { start: 0, half: 0 }], vec![1.0], 0.0, 0),
        };

        let filter = SpatialFilter::new(scene.filter.spatial_radius, os);
        let scale = log_scale(scene, settings);
        let tm = &scene.tone_map;
        let tile = tile_size(reach);
        let even_factor = if os % 2 == 0 {
            let f = os as f64 / (os as f64 + 1.0);
            f * f
        } else {
            1.0
        };

        let params = PostParams {
            hist_width: hw as u32,
            hist_height: hh as u32,
            band_rows: band_rows as u32,
            kernel_count: kernels.len() as u32,
            ss: (os / 2) as u32,
            even_factor: even_factor as f32,
            curve: curve as f32,
            k1: scale.k1 as f32,
            k2: scale.k2 as f32,
            tile: tile as u32,
            tiles_x: hw.div_ceil(tile) as u32,
            tiles_y: hh.div_ceil(tile) as u32,
            color_x: 0,
            color_y: 0,
            tile_row0: 0,
            _pad0: 0,
            width: geometry.width as u32,
            height: geometry.height as u32,
            filter_size: filter.size as u32,
            filter_offset: filter_offset(geometry, &filter) as u32,
            os: os as u32,
            gamma_inv: (1.0 / tm.gamma) as f32,
            threshold: tm.gamma_threshold as f32,
            vibrancy: tm.vibrancy as f32,
            background: tm.background.map(|c| c as f32),
            _pad1: 0.0,
        };

        Self {
            kernels,
            coefs,
            spatial: filter.coefs.iter().map(|&c| c as f32).collect(),
            params,
        }
    }

    /// Parameter für einen Dispatch der Dichteschätzung.
    pub fn density_params(&self, d: &Dispatch) -> PostParams {
        PostParams {
            color_x: d.color_x,
            color_y: d.color_y,
            tile_row0: d.row0,
            ..self.params
        }
    }

    /// Alle Dispatches der Dichteschätzung, siehe [`plan_dispatches`].
    pub fn dispatches(&self) -> Vec<Dispatch> {
        plan_dispatches(self.params.tiles_x, self.params.tiles_y)
    }
}

/// Alle Kerne hintereinander in eine Liste, dazu je Kern Anfang und Radius.
fn flatten(k: &DensityKernels) -> (Vec<GpuKernel>, Vec<f32>) {
    let mut kernels = Vec::new();
    let mut coefs = Vec::new();
    for kernel in k.kernels() {
        kernels.push(GpuKernel {
            start: coefs.len() as u32,
            half: kernel.half as u32,
        });
        coefs.extend(kernel.coefs.iter().map(|&c| c as f32));
    }
    (kernels, coefs)
}

/// Kachelgröße: mindestens doppelt so groß wie der größte Kernradius, damit
/// sich gleichfarbige Kacheln beim Verteilen nicht in die Quere kommen.
///
/// Warum doppelt? Kachel A deckt die Zellen `a .. a+T` ab und schreibt bis
/// `reach` darüber hinaus, also bis `a+T-1+reach`. Die nächste gleichfarbige
/// Kachel beginnt bei `a+2T` und schreibt ab `a+2T-reach`. Getrennt sind sie,
/// wenn `a+T-1+reach < a+2T-reach`, also `T ≥ 2·reach`.
pub fn tile_size(reach: usize) -> usize {
    (2 * reach).max(MIN_TILE)
}

/// Ein Dispatch der Dichteschätzung: eine Schachbrettfarbe, ab Kachelzeile
/// `row0` (gezählt nur in dieser Farbe) `rows` Zeilen mit je `cols` Kacheln.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dispatch {
    pub color_x: u32,
    pub color_y: u32,
    pub row0: u32,
    pub rows: u32,
    pub cols: u32,
}

/// Plant die Dispatches: vier Farben nacheinander, jede in Stücke von etwa
/// [`THREADS_PER_DISPATCH`] Kacheln. Die Reihenfolge ist fest, deshalb ist
/// das Ergebnis immer bitgleich.
pub fn plan_dispatches(tiles_x: u32, tiles_y: u32) -> Vec<Dispatch> {
    let mut out = Vec::new();
    for (color_x, color_y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        // Kacheln dieser Farbe je Zeile bzw. Spalte: jede zweite ab color_x.
        let cols = tiles_x.saturating_sub(color_x).div_ceil(2);
        let rows = tiles_y.saturating_sub(color_y).div_ceil(2);
        if cols == 0 || rows == 0 {
            continue;
        }
        let step = (THREADS_PER_DISPATCH as u32 / cols).max(1);
        let mut row0 = 0;
        while row0 < rows {
            let n = step.min(rows - row0);
            out.push(Dispatch {
                color_x,
                color_y,
                row0,
                rows: n,
                cols,
            });
            row0 += n;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_match_the_shader() {
        assert_eq!(std::mem::size_of::<PostParams>(), 112);
        // `background` muss auf 16 Byte ausgerichtet sein (vec3 in WGSL).
        assert_eq!(std::mem::offset_of!(PostParams, background), 96);
        assert_eq!(std::mem::size_of::<GpuKernel>(), 8);
    }

    #[test]
    fn every_tile_is_processed_exactly_once() {
        for (tx, ty) in [(1, 1), (2, 3), (7, 5), (40_000, 3), (3, 40_000)] {
            let mut seen = vec![0u8; (tx * ty) as usize];
            for d in plan_dispatches(tx, ty) {
                for r in d.row0..d.row0 + d.rows {
                    for c in 0..d.cols {
                        let (x, y) = (2 * c + d.color_x, 2 * r + d.color_y);
                        assert!(x < tx && y < ty);
                        seen[(y * tx + x) as usize] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "{tx} × {ty}");
        }
    }

    #[test]
    fn same_coloured_tiles_never_overlap() {
        // Schreibbereich einer Kachel: [a - reach, a + T - 1 + reach].
        for reach in [0, 1, 7, 8, 9, 18, 40] {
            let t = tile_size(reach);
            let end_a = t - 1 + reach;
            let start_b = 2 * t - reach;
            assert!(end_a < start_b, "reach {reach}");
        }
    }

    #[test]
    fn kernels_are_flattened_in_order() {
        let filter = flame_core::scene::Filter::default();
        let k = DensityKernels::new(&filter, 2).unwrap();
        let (kernels, coefs) = flatten(&k);
        assert_eq!(kernels.len(), k.kernels().len());
        assert_eq!(kernels[0], GpuKernel { start: 0, half: 18 });
        let side = 2 * 18 + 1;
        assert_eq!(kernels[1].start as usize, side * side);
        let last = kernels.last().unwrap();
        let side = 2 * last.half as usize + 1;
        assert_eq!(last.start as usize + side * side, coefs.len());
    }
}
