//! Aufteilung des Histogramms in Bänder.
//!
//! Eine Grafikkarte erlaubt pro Puffer nur eine bestimmte Größe
//! (`max_storage_buffer_binding_size`, oft 2 oder 4 GB). Ein A2-Druck bei
//! 360 ppi mit 2×2 Oversampling braucht aber rund 3,3 GB pro Histogramm, bei
//! 720 ppi deutlich mehr. Deshalb wird das Histogramm nach Bildzeilen in bis
//! zu [`MAX_BANDS`] Bänder geteilt, jedes in eigenen Puffern.
//!
//! Das ist reine Rechnerei ohne GPU und deshalb gut zu testen.

/// So viele Bänder kennt der Shader (`hist0` … `hist3`).
pub const MAX_BANDS: usize = 4;

/// Bytes pro Histogrammzelle: vier Werte (R, G, B, Treffer) zu je 4 Byte.
pub const CELL_BYTES: u64 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bands {
    /// Histogrammbreite in Zellen.
    pub width: usize,
    /// Histogrammhöhe in Zellen.
    pub height: usize,
    /// Zeilen pro Band; das letzte Band kann kürzer sein.
    pub rows: usize,
    /// Anzahl benutzter Bänder (1 bis [`MAX_BANDS`]).
    pub count: usize,
}

impl Bands {
    /// Teilt ein Histogramm `width × height` so auf, dass kein Band größer
    /// als `max_bytes` wird. `None`, wenn dafür mehr als [`MAX_BANDS`] Bänder
    /// nötig wären.
    pub fn plan(width: usize, height: usize, max_bytes: u64) -> Option<Self> {
        let row_bytes = width as u64 * CELL_BYTES;
        let max_rows = (max_bytes / row_bytes.max(1)) as usize;
        if max_rows == 0 {
            return None;
        }
        let count = height.div_ceil(max_rows).max(1);
        if count > MAX_BANDS {
            return None;
        }
        // Gleichmäßig verteilen statt „volle Bänder plus kleiner Rest“.
        let rows = height.div_ceil(count);
        Some(Self {
            width,
            height,
            rows,
            count,
        })
    }

    /// Zeilenbereich von Band `k`. Ein `Range` wie `10..20` enthält 10 bis 19.
    pub fn row_range(&self, k: usize) -> std::ops::Range<usize> {
        let start = (k * self.rows).min(self.height);
        let end = ((k + 1) * self.rows).min(self.height);
        start..end
    }

    /// Größe von Band `k` in Bytes.
    pub fn band_bytes(&self, k: usize) -> u64 {
        self.row_range(k).len() as u64 * self.width as u64 * CELL_BYTES
    }

    /// Größe des ganzen Histogramms in Bytes.
    pub fn total_bytes(&self) -> u64 {
        self.width as u64 * self.height as u64 * CELL_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_histogram_needs_one_band() {
        let b = Bands::plan(100, 50, 1 << 30).unwrap();
        assert_eq!((b.count, b.rows), (1, 50));
        assert_eq!(b.band_bytes(0), b.total_bytes());
    }

    #[test]
    fn bands_cover_all_rows_and_respect_the_limit() {
        // 10 Zeilen à 1600 Byte, höchstens 3 Zeilen pro Band → 4 Bänder.
        let b = Bands::plan(100, 10, 3 * 1600).unwrap();
        assert_eq!(b.count, 4);
        let rows: usize = (0..b.count).map(|k| b.row_range(k).len()).sum();
        assert_eq!(rows, 10);
        assert!((0..b.count).all(|k| b.band_bytes(k) <= 3 * 1600));
        assert_eq!(b.row_range(3), 9..10);
    }

    #[test]
    fn too_large_is_rejected() {
        assert_eq!(Bands::plan(100, 10, 2 * 1600), None); // bräuchte 5 Bänder
        assert_eq!(Bands::plan(100, 10, 100), None); // nicht einmal eine Zeile
    }

    #[test]
    fn a2_print_fits_into_four_gigabyte_bands() {
        // A2 bei 360 ppi, Oversampling 2, plus Rand: etwa 11 900 × 16 900 Zellen.
        let b = Bands::plan(11_906 + 40, 16_838 + 40, 4 << 30).unwrap();
        assert_eq!(b.count, 1);
        let b = Bands::plan(11_906 + 40, 16_838 + 40, 2 << 30).unwrap();
        assert_eq!(b.count, 2);
    }
}
