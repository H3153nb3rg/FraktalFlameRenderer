//! Log-Skalierung und Dichteschätzung (flam3 `rect.c`, `de_thread`).
//!
//! Die Idee: Wo das Histogramm nur vereinzelte Treffer hat, ist jede Zelle
//! eher Zufall als Struktur, das Bild rauscht. Statt viel länger zu rendern,
//! verschmiert man solche Treffer mit einem breiten Gauß-Kern über die
//! Nachbarschaft. Dichte Bereiche bekommen einen schmalen Kern und bleiben
//! scharf. Welcher Kern passt, entscheidet die Trefferzahl in der direkten
//! Umgebung der Zelle (siehe [`DensityKernels::select`]).
//!
//! Gleichzeitig wird logarithmisch skaliert: Jede Zelle wird mit
//! `ls = k1 · ln(1 + a·k2) / a` multipliziert, bevor sie verteilt wird.

use rayon::prelude::*;

use crate::filter::{DensityKernel, DensityKernels};
use crate::progress::Counter;
use crate::render::{Cell, Histogram};

/// So viele Histogramm-Zeilen bearbeitet ein Thread am Stück.
const STRIP_ROWS: usize = 64;

/// Konstanten der Log-Skalierung, siehe [`crate::tonemap`].
#[derive(Debug, Clone, Copy)]
pub struct LogScale {
    pub k1: f64,
    pub k2: f64,
}

impl LogScale {
    /// Skaliert eine Zelle; leere Zellen bleiben leer.
    pub fn apply(&self, cell: Cell) -> Cell {
        let a = f64::from(cell[3]);
        if a <= 0.0 {
            return [0.0; 4];
        }
        let ls = (self.k1 * (a * self.k2).ln_1p() / a) as f32;
        cell.map(|c| c * ls)
    }
}

/// Liefert ein neues Histogramm gleicher Größe mit log-skalierten und (falls
/// `kernels` gesetzt ist) dichte-geschätzten Werten. Meldet über `counter`
/// jede fertige Histogrammzeile.
pub fn estimate(
    hist: &Histogram,
    kernels: Option<&DensityKernels>,
    oversample: usize,
    scale: LogScale,
    counter: &Counter,
) -> Histogram {
    let Some(kernels) = kernels else {
        // Ohne Dichteschätzung: nur jede Zelle für sich skalieren.
        let out = Histogram {
            width: hist.width,
            height: hist.height,
            cells: hist.cells.par_iter().map(|&c| scale.apply(c)).collect(),
        };
        counter.add(hist.height as u64);
        return out;
    };

    let (w, h) = (hist.width, hist.height);
    let reach = kernels.max_half();

    // Verteilen („scatter“) heißt: Eine Zelle schreibt in viele Nachbarn.
    // Zwei Threads dürfen aber nicht gleichzeitig dieselbe Zelle beschreiben.
    // Darum bekommt jeder Streifen von Zeilen einen eigenen Puffer, der oben
    // und unten um die Kernreichweite übersteht. Am Ende werden die Puffer
    // nacheinander addiert.
    let strips: Vec<(usize, Vec<Cell>)> = (0..h.div_ceil(STRIP_ROWS))
        .into_par_iter()
        .map(|s| {
            let y0 = s * STRIP_ROWS;
            let y1 = (y0 + STRIP_ROWS).min(h);
            let mut strip = Strip::new(w, y0.saturating_sub(reach), (y1 + reach).min(h));

            for y in y0..y1 {
                for x in 0..w {
                    let cell = hist.cells[y * w + x];
                    if cell[3] <= 0.0 {
                        continue;
                    }
                    let density = neighbourhood_hits(hist, x, y, oversample);
                    let kernel = kernels.select(density);
                    let value = scale.apply(cell);
                    strip.scatter(x, y, kernel, value);
                }
            }
            counter.add((y1 - y0) as u64);
            (strip.top, strip.cells)
        })
        .collect();

    let mut out = Histogram::new(w, h);
    for (top, buf) in strips {
        let start = top * w;
        // Der Puffer deckt genau die Zeilen top..bottom ab, also einen
        // zusammenhängenden Bereich von `out.cells`.
        for (dst, src) in out.cells[start..start + buf.len()].iter_mut().zip(&buf) {
            for k in 0..4 {
                dst[k] += src[k];
            }
        }
    }
    out
}

/// Treffer in der `(2·ss + 1)²`-Umgebung mit `ss = os / 2`, damit die Dichte
/// unabhängig vom Oversampling ungefähr „Treffer pro Ausgabepixel“ bedeutet.
fn neighbourhood_hits(hist: &Histogram, x: usize, y: usize, os: usize) -> f64 {
    let ss = os / 2;
    let x0 = x.saturating_sub(ss);
    let x1 = (x + ss).min(hist.width - 1);
    let y0 = y.saturating_sub(ss);
    let y1 = (y + ss).min(hist.height - 1);
    let mut sum = 0.0;
    for yy in y0..=y1 {
        for c in &hist.cells[yy * hist.width + x0..=yy * hist.width + x1] {
            sum += f64::from(c[3]);
        }
    }
    // Bei geradem os ist die Umgebung (os+1)² statt os² Zellen groß.
    if os % 2 == 0 {
        let f = os as f64 / (os as f64 + 1.0);
        sum *= f * f;
    }
    sum
}

/// Ein Ausschnitt des Histogramms: die Zeilen `top..bottom` in voller Breite.
struct Strip {
    width: usize,
    top: usize,
    bottom: usize,
    cells: Vec<Cell>,
}

impl Strip {
    fn new(width: usize, top: usize, bottom: usize) -> Self {
        Self {
            width,
            top,
            bottom,
            cells: vec![[0.0; 4]; (bottom - top) * width],
        }
    }

    /// Verteilt `value` mit den Gewichten des Kerns um die Zelle (x, y).
    /// Ziele außerhalb des Ausschnitts werden übersprungen.
    fn scatter(&mut self, x: usize, y: usize, kernel: &DensityKernel, value: Cell) {
        let half = kernel.half as isize;
        let side = kernel.side();
        for (k, &coef) in kernel.coefs.iter().enumerate() {
            if coef == 0.0 {
                continue;
            }
            // `isize`, weil Ziele links oder oberhalb negativ werden können.
            let tx = x as isize + (k % side) as isize - half;
            let ty = y as isize + (k / side) as isize - half;
            if tx < 0
                || tx >= self.width as isize
                || ty < self.top as isize
                || ty >= self.bottom as isize
            {
                continue;
            }
            let dst = &mut self.cells[(ty as usize - self.top) * self.width + tx as usize];
            let coef = coef as f32;
            for c in 0..4 {
                dst[c] += value[c] * coef;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::Stage;
    use crate::scene::Filter;

    fn estimate(
        hist: &Histogram,
        kernels: Option<&DensityKernels>,
        os: usize,
        scale: LogScale,
    ) -> Histogram {
        let counter = Counter::new(&(), Stage::ToneMapping, hist.height as u64);
        super::estimate(hist, kernels, os, scale, &counter)
    }

    const SCALE: LogScale = LogScale { k1: 1.0, k2: 1.0 };

    fn single_hit(w: usize, h: usize, x: usize, y: usize, hits: f32) -> Histogram {
        let mut hist = Histogram::new(w, h);
        hist.cells[y * w + x] = [hits, 0.0, 0.0, hits];
        hist
    }

    #[test]
    fn estimation_keeps_total_energy() {
        // Ein Treffer in der Mitte wird verteilt, die Summe bleibt gleich.
        let kernels = DensityKernels::new(&Filter::default(), 1).unwrap();
        let hist = single_hit(41, 41, 20, 20, 1.0);
        let out = estimate(&hist, Some(&kernels), 1, SCALE);
        let expected = SCALE.apply(hist.cells[20 * 41 + 20])[3];
        let total: f32 = out.cells.iter().map(|c| c[3]).sum();
        assert!((total - expected).abs() < 1e-5, "{total} vs {expected}");
        // Und er ist tatsächlich verteilt: der Nachbar hat etwas abbekommen.
        assert!(out.cells[20 * 41 + 25][3] > 0.0);
    }

    #[test]
    fn dense_cells_stay_sharp() {
        let kernels = DensityKernels::new(&Filter::default(), 1).unwrap();
        let hist = single_hit(41, 41, 20, 20, 1e7);
        let out = estimate(&hist, Some(&kernels), 1, SCALE);
        assert_eq!(out.cells[20 * 41 + 21][3], 0.0);
        assert!(out.cells[20 * 41 + 20][3] > 0.0);
    }

    #[test]
    fn strips_do_not_change_the_result() {
        // Treffer genau an einer Streifengrenze: Er muss in beide Streifen
        // hineinwirken und darf nicht doppelt gezählt werden.
        let kernels = DensityKernels::new(&Filter::default(), 1).unwrap();
        let hist = single_hit(30, 3 * STRIP_ROWS, 15, STRIP_ROWS, 1.0);
        let out = estimate(&hist, Some(&kernels), 1, SCALE);
        let above = out.cells[(STRIP_ROWS - 3) * 30 + 15][3];
        let below = out.cells[(STRIP_ROWS + 3) * 30 + 15][3];
        assert!(above > 0.0);
        assert!((above - below).abs() < 1e-7, "{above} vs {below}");
    }

    #[test]
    fn without_kernels_only_log_scale() {
        let hist = single_hit(5, 5, 2, 2, 4.0);
        let out = estimate(&hist, None, 1, SCALE);
        assert_eq!(out.cells[12], SCALE.apply(hist.cells[12]));
        assert_eq!(out.cells[13], [0.0; 4]);
    }
}
