//! Filterkerne für Dichteschätzung und Rekonstruktion.
//!
//! Beide benutzen dieselbe Gauß-Glocke wie flam3 (`filters.c`):
//! `g(x) = e^(-2x²) · √(2/π)`, abgeschnitten bei |x| = 1,5.
//!
//! - [`SpatialFilter`]: fester Kern, der `os × os` Histogramm-Zellen (plus Rand)
//!   zu einem Ausgabepixel zusammenfasst. Er ersetzt den einfachen Mittelwert
//!   und glättet Treppenstufen an Kanten.
//! - [`DensityKernels`]: eine Reihe immer kleinerer Kerne für die
//!   Dichteschätzung. Wenig getroffene Zellen werden breit verschmiert (das
//!   nimmt das Rauschen), dichte Zellen kaum (das hält Details scharf).

use crate::scene::Filter;

/// Bis wohin die Gauß-Glocke ausgewertet wird.
const GAUSS_SUPPORT: f64 = 1.5;

/// Bis zu dieser Trefferzahl bekommt jede ganze Zahl einen eigenen Kern,
/// darüber werden die Stufen gröber (flam3 `DE_THRESH`).
const DE_THRESH: f64 = 100.0;

fn gaussian(x: f64) -> f64 {
    (-2.0 * x * x).exp() * (2.0 / std::f64::consts::PI).sqrt()
}

/// Quadratischer Kern, Zeile für Zeile, Summe 1.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialFilter {
    /// Kantenlänge in Histogramm-Zellen.
    pub size: usize,
    pub coefs: Vec<f64>,
}

impl SpatialFilter {
    /// Kantenlänge des Kerns für einen Radius (in Ausgabepixeln) und ein
    /// Oversampling. Sie hat immer dieselbe Parität wie `os`, damit der Kern
    /// symmetrisch über den `os × os` Zellen eines Pixels liegt.
    pub fn size_for(radius: f64, os: usize) -> usize {
        let fw = 2.0 * GAUSS_SUPPORT * os as f64 * radius;
        let mut size = fw as usize + 1;
        if (size ^ os) & 1 == 1 {
            size += 1;
        }
        size
    }

    pub fn new(radius: f64, os: usize) -> Self {
        let size = Self::size_for(radius, os);
        let fw = 2.0 * GAUSS_SUPPORT * os as f64 * radius;
        // Streckt die Glocke so, dass sie genau den Kern füllt.
        let adjust = if fw > 0.0 {
            GAUSS_SUPPORT * size as f64 / fw
        } else {
            1.0
        };
        // Position der Zellmitte i im Bereich [-1, 1], dann gestreckt.
        let pos = |i: usize| ((2 * i + 1) as f64 / size as f64 - 1.0) * adjust;

        let mut coefs: Vec<f64> = (0..size * size)
            .map(|k| gaussian(pos(k % size)) * gaussian(pos(k / size)))
            .collect();
        normalize(&mut coefs);
        Self { size, coefs }
    }
}

/// Ein Kern der Dichteschätzung: `(2·half + 1)²` Gewichte, Summe 1.
#[derive(Debug, Clone, PartialEq)]
pub struct DensityKernel {
    pub half: usize,
    pub coefs: Vec<f64>,
}

impl DensityKernel {
    /// Kreisförmiger Gauß-Kern mit Radius `h` (in Histogramm-Zellen).
    fn new(h: f64) -> Self {
        // Nur Zellen, die ganz sicher innerhalb des Radius liegen (wie flam3).
        let half = (h.ceil() as usize).saturating_sub(1);
        let side = 2 * half + 1;
        let mut coefs: Vec<f64> = (0..side * side)
            .map(|k| {
                let dx = (k % side) as f64 - half as f64;
                let dy = (k / side) as f64 - half as f64;
                let d = (dx * dx + dy * dy).sqrt() / h;
                if d <= 1.0 {
                    gaussian(GAUSS_SUPPORT * d)
                } else {
                    0.0
                }
            })
            .collect();
        normalize(&mut coefs);
        Self { half, coefs }
    }

    pub fn side(&self) -> usize {
        2 * self.half + 1
    }
}

/// Alle Kerne der Dichteschätzung, vom breitesten (1 Treffer) zum schmalsten.
#[derive(Debug, Clone)]
pub struct DensityKernels {
    kernels: Vec<DensityKernel>,
    curve: f64,
}

impl DensityKernels {
    /// `None`, wenn die Dichteschätzung abgeschaltet ist (Radius 0).
    pub fn new(filter: &Filter, os: usize) -> Option<Self> {
        if filter.estimator_radius <= 0.0 {
            return None;
        }
        let curve = filter.estimator_curve;
        // „+ 1“ wie in flam3: Abstand zur ersten Nachbarzelle.
        let max_r = filter.estimator_radius * os as f64 + 1.0;
        let min_r = filter.estimator_minimum * os as f64 + 1.0;

        let mut kernels = Vec::new();
        for index in 0.. {
            let h = max_r / Self::hits_for_index(index, curve).powf(curve);
            if h <= min_r {
                kernels.push(DensityKernel::new(min_r));
                break;
            }
            kernels.push(DensityKernel::new(h));
        }
        Some(Self { kernels, curve })
    }

    /// Welche Trefferzahl ein Kern-Index darstellt: bis 100 jeder ganze Wert,
    /// darüber in Stufen, die mit `curve` wachsen.
    fn hits_for_index(index: usize, curve: f64) -> f64 {
        let i = index as f64;
        if i < DE_THRESH {
            i + 1.0
        } else {
            (i - DE_THRESH).powf(1.0 / curve) + DE_THRESH + 1.0
        }
    }

    /// Der passende Kern für eine Dichte (Treffer in der Umgebung einer Zelle).
    pub fn select(&self, density: f64) -> &DensityKernel {
        &self.kernels[self.index_for(density)]
    }

    /// Nummer des Kerns für eine Dichte. Der GPU-Shader rechnet genau so
    /// (`kernel_index` in `post.wgsl`).
    pub fn index_for(&self, density: f64) -> usize {
        let index = if density <= DE_THRESH {
            (density.ceil() as usize).saturating_sub(1)
        } else {
            DE_THRESH as usize + (density - DE_THRESH).powf(self.curve) as usize
        };
        index.min(self.kernels.len() - 1)
    }

    /// Alle Kerne, vom breitesten zum schmalsten (für die GPU).
    pub fn kernels(&self) -> &[DensityKernel] {
        &self.kernels
    }

    pub fn curve(&self) -> f64 {
        self.curve
    }

    /// Größter Kernradius in Zellen; so breit muss der Rand des Histogramms sein.
    pub fn max_half(&self) -> usize {
        self.kernels[0].half
    }
}

fn normalize(v: &mut [f64]) {
    let sum: f64 = v.iter().sum();
    if sum > 0.0 {
        v.iter_mut().for_each(|c| *c /= sum);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(v: &[f64]) -> f64 {
        v.iter().sum()
    }

    #[test]
    fn spatial_filter_matches_parity_and_sums_to_one() {
        for os in 1..=4 {
            for radius in [0.0, 0.5, 1.0, 2.3] {
                let f = SpatialFilter::new(radius, os);
                assert_eq!(f.size % 2, os % 2, "os {os}, Radius {radius}");
                assert!((sum(&f.coefs) - 1.0).abs() < 1e-12);
            }
        }
        // flam3-Standard: Radius 0,5 bei os 1 ergibt einen 3×3-Kern.
        assert_eq!(SpatialFilter::new(0.5, 1).size, 3);
    }

    #[test]
    fn density_kernels_shrink_with_hits() {
        let k = DensityKernels::new(&Filter::default(), 2).unwrap();
        // Radius 9 bei os 2: 9·2 + 1 = 19 Zellen, also 18 Zellen um die Mitte.
        assert_eq!(k.max_half(), 18);
        assert_eq!(k.select(1.0).half, 18);
        let halves: Vec<usize> = [1.0, 2.0, 10.0, 100.0, 1e6]
            .iter()
            .map(|&d| k.select(d).half)
            .collect();
        assert!(halves.windows(2).all(|w| w[0] >= w[1]), "{halves:?}");
        // Sehr dicht: nur noch die Zelle selbst.
        assert_eq!(k.select(1e6).half, 0);
        assert_eq!(k.select(1e6).coefs, vec![1.0]);
    }

    #[test]
    fn density_kernels_sum_to_one_and_are_round() {
        let k = DensityKernels::new(&Filter::default(), 1).unwrap();
        let kernel = k.select(1.0);
        assert!((sum(&kernel.coefs) - 1.0).abs() < 1e-12);
        // Ecke außerhalb des Kreises bleibt 0, die Mitte ist am größten.
        let side = kernel.side();
        let center = kernel.coefs[kernel.half * side + kernel.half];
        assert_eq!(kernel.coefs[0], 0.0);
        assert!(kernel.coefs.iter().all(|&c| c <= center));
    }

    #[test]
    fn zero_radius_disables_estimation() {
        let filter = Filter {
            estimator_radius: 0.0,
            ..Filter::default()
        };
        assert!(DensityKernels::new(&filter, 2).is_none());
    }
}
