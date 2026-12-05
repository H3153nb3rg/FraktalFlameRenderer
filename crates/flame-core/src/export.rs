//! Bild speichern: 16-Bit-PNG.
//!
//! 16 Bit pro Kanal (65 536 Stufen statt 256) vermeiden Streifen in weichen
//! Verläufen, gerade bei großen Drucken. TIFF folgt später; PNG reicht, um
//! den Renderer zu prüfen, und jedes Bildprogramm öffnet es.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::tonemap::Image;

/// Fehler beim Schreiben; `From` erlaubt den `?`-Operator für beide Arten.
#[derive(Debug)]
pub enum ExportError {
    Io(std::io::Error),
    Png(png::EncodingError),
}

impl std::fmt::Display for ExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "Datei: {e}"),
            Self::Png(e) => write!(f, "PNG: {e}"),
        }
    }
}

impl std::error::Error for ExportError {}

impl From<std::io::Error> for ExportError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<png::EncodingError> for ExportError {
    fn from(e: png::EncodingError) -> Self {
        Self::Png(e)
    }
}

/// Speichert das Bild als 16-Bit-RGB-PNG. Mit `dpi` wird die Auflösung in die
/// Datei geschrieben, damit Druckprogramme die richtige Größe vorschlagen.
pub fn save_png16(image: &Image, path: &Path, dpi: Option<f64>) -> Result<(), ExportError> {
    let file = BufWriter::new(File::create(path)?);
    write_png16(image, file, dpi)
}

/// Wie [`save_png16`], schreibt aber in einen beliebigen `Write`
/// (z. B. einen `Vec<u8>` in Tests).
pub fn write_png16<W: Write>(image: &Image, out: W, dpi: Option<f64>) -> Result<(), ExportError> {
    let mut encoder = png::Encoder::new(out, image.width, image.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Sixteen);
    if let Some(dpi) = dpi {
        // PNG kennt nur Pixel pro Meter: 1 Zoll = 0,0254 m.
        let ppm = (dpi / 0.0254).round() as u32;
        encoder.set_pixel_dims(Some(png::PixelDimensions {
            xppu: ppm,
            yppu: ppm,
            unit: png::Unit::Meter,
        }));
    }
    let mut writer = encoder.write_header()?;

    // PNG speichert 16-Bit-Werte „big endian“: höherwertiges Byte zuerst.
    let mut data = Vec::with_capacity(image.pixels.len() * 6);
    for pixel in &image.pixels {
        for &v in pixel {
            let v16 = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
            data.extend_from_slice(&v16.to_be_bytes());
        }
    }
    writer.write_image_data(&data)?;
    writer.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_through_decoder() {
        let image = Image {
            width: 2,
            height: 1,
            pixels: vec![[0.0, 0.5, 1.0], [1.0, 0.0, 0.25]],
        };
        let mut bytes = Vec::new();
        write_png16(&image, &mut bytes, Some(360.0)).unwrap();

        let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut reader = decoder.read_info().unwrap();
        let info = reader.info();
        assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
        assert_eq!(info.pixel_dims.unwrap().xppu, 14173); // 360 dpi
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut buf).unwrap();
        assert_eq!(&buf[..6], &[0, 0, 0x80, 0x00, 0xFF, 0xFF]);
    }
}
