//! Bild speichern: 16-Bit-PNG oder 16-Bit-TIFF.
//!
//! 16 Bit pro Kanal (65 536 Stufen statt 256) vermeiden Streifen in weichen
//! Verläufen, gerade bei großen Drucken. TIFF ist das übliche Format für den
//! Druck; es wird mit LZW verlustfrei komprimiert, das können alle gängigen
//! Programme lesen. PNG ist praktisch zum schnellen Ansehen.
//!
//! Beide Formate können ein ICC-Farbprofil mitnehmen (siehe [`crate::icc`]),
//! damit Druckprogramme wissen, welche Farben gemeint sind.

use std::borrow::Cow;
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::path::Path;

use tiff::encoder::TiffValue;
use tiff::encoder::{Compression, Predictor, Rational, TiffEncoder, colortype};
use tiff::tags::{ResolutionUnit, Tag, Type};

use crate::tonemap::Image;

/// Fehler beim Schreiben; `From` erlaubt den `?`-Operator für alle Arten.
#[derive(Debug)]
pub enum ExportError {
    Io(std::io::Error),
    Png(png::EncodingError),
    PngRead(png::DecodingError),
    Tiff(tiff::TiffError),
    /// Ein gelesenes PNG ist nicht 16 Bit RGB.
    NotRgb16,
    /// Dateiendung, zu der es kein Format gibt.
    UnknownFormat(String),
}

impl std::fmt::Display for ExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "Datei: {e}"),
            Self::Png(e) => write!(f, "PNG: {e}"),
            Self::PngRead(e) => write!(f, "PNG lesen: {e}"),
            Self::NotRgb16 => write!(f, "PNG ist nicht 16 Bit RGB"),
            Self::Tiff(e) => write!(f, "TIFF: {e}"),
            Self::UnknownFormat(ext) => {
                write!(
                    f,
                    "unbekanntes Bildformat „{ext}“ (möglich: .png, .tif, .tiff)"
                )
            }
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

impl From<png::DecodingError> for ExportError {
    fn from(e: png::DecodingError) -> Self {
        Self::PngRead(e)
    }
}

impl From<tiff::TiffError> for ExportError {
    fn from(e: tiff::TiffError) -> Self {
        Self::Tiff(e)
    }
}

/// Bildformat zum Speichern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Png,
    Tiff,
}

impl Format {
    /// Format aus der Dateiendung, ohne Rücksicht auf Groß-/Kleinschreibung.
    pub fn from_path(path: &Path) -> Result<Self, ExportError> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "png" => Ok(Self::Png),
            "tif" | "tiff" => Ok(Self::Tiff),
            _ => Err(ExportError::UnknownFormat(ext)),
        }
    }
}

/// Speichert das Bild im Format, das die Dateiendung vorgibt. Mit `dpi` wird
/// die Auflösung in die Datei geschrieben, damit Druckprogramme die richtige
/// Größe vorschlagen; `icc` ist ein Farbprofil zum Einbetten (meist
/// [`crate::icc::srgb_profile`]).
pub fn save_image(
    image: &Image,
    path: &Path,
    dpi: Option<f64>,
    icc: Option<&[u8]>,
) -> Result<(), ExportError> {
    // Erst das Format prüfen, damit bei einem Tippfehler keine leere Datei entsteht.
    let format = Format::from_path(path)?;
    let file = BufWriter::new(File::create(path)?);
    match format {
        Format::Png => write_png16(image, file, dpi, icc),
        Format::Tiff => write_tiff16(image, file, dpi, icc),
    }
}

/// Wandelt die Werte 0..1 in 16-Bit-Ganzzahlen 0..65535, R G B hintereinander.
pub(crate) fn to_u16(image: &Image) -> Vec<u16> {
    image
        .pixels
        .iter()
        .flatten()
        .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
        .collect()
}

/// Schreibt ein 16-Bit-RGB-PNG in einen beliebigen `Write`
/// (eine Datei oder z. B. einen `Vec<u8>` in Tests).
pub fn write_png16<W: Write>(
    image: &Image,
    out: W,
    dpi: Option<f64>,
    icc: Option<&[u8]>,
) -> Result<(), ExportError> {
    // Für das Profil gibt es keine eigene Methode am Encoder; es steht in
    // den `Info`-Daten des Bildes, die wir deshalb selbst füllen.
    let mut info = png::Info::with_size(image.width, image.height);
    info.color_type = png::ColorType::Rgb;
    info.bit_depth = png::BitDepth::Sixteen;
    info.icc_profile = icc.map(Cow::Borrowed);
    if let Some(dpi) = dpi {
        // PNG kennt nur Pixel pro Meter: 1 Zoll = 0,0254 m.
        let ppm = (dpi / 0.0254).round() as u32;
        info.pixel_dims = Some(png::PixelDimensions {
            xppu: ppm,
            yppu: ppm,
            unit: png::Unit::Meter,
        });
    }
    let mut writer = png::Encoder::with_info(out, info)?.write_header()?;

    // PNG speichert 16-Bit-Werte „big endian“: höherwertiges Byte zuerst.
    // `flat_map` macht aus jedem u16 zwei Bytes.
    let data: Vec<u8> = to_u16(image)
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect();
    writer.write_image_data(&data)?;
    writer.finish()?;
    Ok(())
}

/// Schreibt ein 16-Bit-RGB-TIFF, LZW-komprimiert mit horizontalem Prädiktor
/// (speichert Differenzen zum Nachbarpixel, das komprimiert Verläufe viel
/// besser). TIFF braucht `Seek`, weil am Ende Verweise nach vorne
/// eingetragen werden.
pub fn write_tiff16<W: Write + Seek>(
    image: &Image,
    out: W,
    dpi: Option<f64>,
    icc: Option<&[u8]>,
) -> Result<(), ExportError> {
    let mut encoder = TiffEncoder::new(out)?
        .with_compression(Compression::Lzw)
        .with_predictor(Predictor::Horizontal);
    let mut tiff = encoder.new_image::<colortype::RGB16>(image.width, image.height)?;
    if let Some(dpi) = dpi {
        // TIFF speichert die Auflösung als Bruch; zwei Nachkommastellen reichen.
        let value = Rational {
            n: (dpi * 100.0).round() as u32,
            d: 100,
        };
        tiff.resolution(ResolutionUnit::Inch, value);
    }
    if let Some(icc) = icc {
        tiff.encoder().write_tag(Tag::IccProfile, Undefined(icc))?;
    }
    tiff.write_data(&to_u16(image))?;
    Ok(())
}

/// Bytes mit dem TIFF-Typ UNDEFINED. Das ICC-Tag verlangt diesen Typ; für
/// `&[u8]` würde der tiff-Crate BYTE eintragen, was manche Programme
/// ablehnen. Dafür implementieren wir das Trait `TiffValue` selbst: Es sagt
/// dem Encoder, welchen Typ und welche Bytes ein Wert hat.
struct Undefined<'a>(&'a [u8]);

impl TiffValue for Undefined<'_> {
    const BYTE_LEN: u8 = 1;
    const FIELD_TYPE: Type = Type::UNDEFINED;

    fn count(&self) -> usize {
        self.0.len()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(self.0)
    }
}

/// Liest ein 16-Bit-RGB-PNG zurück in ein [`Image`], z. B. Referenzbilder.
pub fn read_png16(path: &Path) -> Result<Image, ExportError> {
    let file = std::io::BufReader::new(File::open(path)?);
    let mut reader = png::Decoder::new(file).read_info()?;
    let size = reader.output_buffer_size().unwrap_or(0);
    let mut buf = vec![0; size];
    let info = reader.next_frame(&mut buf)?;
    if info.bit_depth != png::BitDepth::Sixteen || info.color_type != png::ColorType::Rgb {
        return Err(ExportError::NotRgb16);
    }
    // Je zwei Bytes (big endian) ergeben einen Wert, je drei Werte ein Pixel.
    let values: Vec<f32> = buf[..info.buffer_size()]
        .chunks_exact(2)
        .map(|b| f32::from(u16::from_be_bytes([b[0], b[1]])) / 65535.0)
        .collect();
    Ok(Image {
        width: info.width,
        height: info.height,
        pixels: values.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect(),
    })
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
        let icc = crate::icc::srgb_profile();
        write_png16(&image, &mut bytes, Some(360.0), Some(&icc)).unwrap();

        let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut reader = decoder.read_info().unwrap();
        let info = reader.info();
        assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
        assert_eq!(info.icc_profile.as_deref(), Some(icc.as_slice()));
        assert_eq!(info.pixel_dims.unwrap().xppu, 14173); // 360 dpi
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut buf).unwrap();
        assert_eq!(&buf[..6], &[0, 0, 0x80, 0x00, 0xFF, 0xFF]);
    }

    #[test]
    fn tiff_round_trip_with_resolution() {
        let image = Image {
            width: 3,
            height: 2,
            pixels: vec![
                [0.0, 0.5, 1.0],
                [1.0, 0.0, 0.25],
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
                [0.7, 0.8, 0.9],
                [1.0, 1.0, 1.0],
            ],
        };
        // `Cursor` macht aus einem Vec etwas, das `Write + Seek` kann.
        let mut file = std::io::Cursor::new(Vec::new());
        let icc = crate::icc::srgb_profile();
        write_tiff16(&image, &mut file, Some(360.0), Some(&icc)).unwrap();

        file.set_position(0);
        let mut decoder = tiff::decoder::Decoder::new(file).unwrap();
        assert_eq!(decoder.dimensions().unwrap(), (3, 2));
        assert_eq!(decoder.colortype().unwrap(), tiff::ColorType::RGB(16));
        // Die Auflösung steht als Bruch drin: 36000/100 = 360 dpi.
        let x_res = decoder.get_tag(tiff::tags::Tag::XResolution).unwrap();
        assert_eq!(x_res, tiff::decoder::ifd::Value::Rational(36000, 100));
        // Das Profil steckt unverändert im Tag 34675.
        let profile = decoder.get_tag_u8_vec(Tag::IccProfile).unwrap();
        assert_eq!(profile, icc);
        match decoder.read_image().unwrap() {
            tiff::decoder::DecodingResult::U16(data) => assert_eq!(data, to_u16(&image)),
            _ => panic!("16 Bit erwartet"),
        }
    }

    #[test]
    fn format_follows_extension() {
        assert_eq!(Format::from_path(Path::new("a.PNG")).unwrap(), Format::Png);
        assert_eq!(Format::from_path(Path::new("b.tif")).unwrap(), Format::Tiff);
        assert_eq!(
            Format::from_path(Path::new("c.TIFF")).unwrap(),
            Format::Tiff
        );
        assert!(Format::from_path(Path::new("d.jpg")).is_err());
    }
}
