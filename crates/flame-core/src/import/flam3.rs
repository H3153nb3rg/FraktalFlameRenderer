//! Import von flam3-XML-Dateien (`.flame`, `.flam3`).
//!
//! Das Format stammt aus flam3 und wird von Apophysis, JWildfire und
//! Fractorium geschrieben. Verhalten und Standardwerte folgen dem flam3-Parser
//! (`parser.c`, Funktionen `parse_flame_element` und `parse_xform_xml`) und
//! `flam3.c` (`flam3_add_symmetry`), beide GPL-3.0.
//!
//! Der Import arbeitet in zwei Schritten:
//!
//! 1. XML in eine kleine Zwischenstruktur lesen, die nah am Dateiformat bleibt
//!    ([`Flam3Xform`]).
//! 2. Diese in unser auflösungsunabhängiges [`Scene`]-Modell umwandeln.
//!
//! Was wir (noch) nicht darstellen können, wird nicht still verworfen, sondern
//! im [`ImportReport`] gemeldet. Die Liste der nicht unterstützten Variationen
//! zeigt, was als Nächstes portiert werden sollte.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use roxmltree::{Document, Node};

use crate::scene::{Camera, FORMAT_VERSION, Filter, ToneMap};
use crate::{Affine, Point, Scene, SceneError, Transform, Variation, WeightedVariation};

/// Eine importierte Flame: die Szene plus Bericht über alles, was dabei
/// verloren ging.
#[derive(Debug, Clone)]
pub struct ImportedFlame {
    pub scene: Scene,
    /// Bildgröße aus der Datei in Pixeln. Unsere Szene speichert nur die
    /// Kamera in Weltkoordinaten; die Größe liefert das Seitenverhältnis.
    pub size: (u32, u32),
    pub report: ImportReport,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImportReport {
    /// Variationen, die flam3 kennt, dieser Renderer aber noch nicht,
    /// mit der Anzahl der Transformationen, die sie benutzen.
    pub unsupported_variations: BTreeMap<String, usize>,
    /// Attribute und Elemente, die weder Variation noch bekannter Parameter sind.
    pub unknown: BTreeSet<String>,
    /// Sonstige Hinweise, z. B. ignorierte Funktionen.
    pub notes: Vec<String>,
}

impl ImportReport {
    /// `true`, wenn die Szene ohne Verluste übernommen wurde.
    pub fn is_lossless(&self) -> bool {
        self.unsupported_variations.is_empty() && self.unknown.is_empty() && self.notes.is_empty()
    }

    fn note(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !self.notes.contains(&text) {
            self.notes.push(text);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ImportError {
    Xml(String),
    NoFlame,
    InvalidNumber {
        element: String,
        attribute: String,
        value: String,
    },
    InvalidPalette(String),
    InvalidScene {
        flame: String,
        error: SceneError,
    },
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Xml(e) => write!(f, "XML-Fehler: {e}"),
            Self::NoFlame => write!(f, "Die Datei enthält kein <flame>-Element"),
            Self::InvalidNumber {
                element,
                attribute,
                value,
            } => write!(
                f,
                "<{element}> Attribut {attribute}: ungültiger Zahlenwert \"{value}\""
            ),
            Self::InvalidPalette(e) => write!(f, "Palette: {e}"),
            Self::InvalidScene { flame, error } => write!(f, "Flame \"{flame}\": {error}"),
        }
    }
}

impl std::error::Error for ImportError {}

impl From<roxmltree::Error> for ImportError {
    fn from(e: roxmltree::Error) -> Self {
        Self::Xml(e.to_string())
    }
}

/// Liest alle `<flame>`-Elemente einer Datei.
pub fn parse_flam3(xml: &str) -> Result<Vec<ImportedFlame>, ImportError> {
    let doc = Document::parse(xml)?;
    let flames = doc
        .descendants()
        .filter(|n| n.has_tag_name("flame"))
        .map(parse_flame)
        .collect::<Result<Vec<_>, _>>()?;
    if flames.is_empty() {
        return Err(ImportError::NoFlame);
    }
    Ok(flames)
}

// ---------------------------------------------------------------------------
// Schritt 1: XML lesen
// ---------------------------------------------------------------------------

/// Eine Transformation, so wie sie in der Datei steht.
#[derive(Debug, Clone)]
struct Flam3Xform {
    weight: f64,
    color: f64,
    color_speed: f64,
    opacity: f64,
    /// `coefs="a b c d e f"` in Dateireihenfolge, siehe [`Affine::from_flam3`].
    coefs: [f64; 6],
    post: Option<[f64; 6]>,
    /// Xaos-Faktoren zu den folgenden Transformationen; fehlende gelten als 1.
    chaos: Vec<f64>,
    /// Variationsname und Gewicht, nur Einträge ≠ 0, in Dateireihenfolge.
    variations: Vec<(String, f64)>,
    /// Parameter parametrischer Variationen (z. B. `julian_power`).
    params: HashMap<String, f64>,
}

fn parse_flame(node: Node) -> Result<ImportedFlame, ImportError> {
    let mut report = ImportReport::default();
    let name = node.attribute("name").unwrap_or("unbenannt").to_string();

    // Standardwerte wie flam3 `clear_cp`.
    let size = match node.attribute("size") {
        Some(s) => {
            let [w, h] = parse_numbers::<2>(s, "flame", "size")?;
            (w as u32, h as u32)
        }
        None => (100, 100),
    };
    let center = match node.attribute("center") {
        Some(s) => parse_numbers::<2>(s, "flame", "center")?,
        None => [0.0, 0.0],
    };
    let scale = attr_f64(node, "scale")?.unwrap_or(50.0);
    // Korrektur: flam3 rechnet mit scale · 2^zoom Pixeln pro Welteinheit.
    let zoom = attr_f64(node, "zoom")?.unwrap_or(0.0);
    let rotate = attr_f64(node, "rotate")?.unwrap_or(0.0);

    let defaults = ToneMap::default();
    let tone_map = ToneMap {
        brightness: attr_f64(node, "brightness")?.unwrap_or(defaults.brightness),
        gamma: attr_f64(node, "gamma")?.unwrap_or(defaults.gamma),
        gamma_threshold: attr_f64(node, "gamma_threshold")?.unwrap_or(defaults.gamma_threshold),
        vibrancy: attr_f64(node, "vibrancy")?.unwrap_or(defaults.vibrancy),
        background: match node.attribute("background") {
            Some(s) => parse_numbers::<3>(s, "flame", "background")?,
            None => defaults.background,
        },
    };
    let fd = Filter::default();
    let filter = Filter {
        spatial_radius: attr_f64(node, "filter")?.unwrap_or(fd.spatial_radius),
        estimator_radius: attr_f64(node, "estimator_radius")?.unwrap_or(fd.estimator_radius),
        estimator_minimum: attr_f64(node, "estimator_minimum")?.unwrap_or(fd.estimator_minimum),
        estimator_curve: attr_f64(node, "estimator_curve")?.unwrap_or(fd.estimator_curve),
    };
    if node
        .attribute("filter_shape")
        .is_some_and(|v| v != "gaussian")
    {
        report.note("Nur der Gauß-Filter wird unterstützt, filter_shape wird ignoriert");
    }
    if node.attribute("highlight_power").is_some() {
        report.note("highlight_power wird noch nicht unterstützt und ignoriert");
    }
    if node.attribute("palette").is_some() {
        report.note(
            "Eingebaute flam3-Paletten (Attribut palette=\"Nummer\") werden nicht unterstützt",
        );
    }

    let mut xforms = Vec::new();
    let mut final_xform = None;
    let mut symmetry = 0;
    let mut palette: Vec<Option<[f64; 3]>> = Vec::new();

    for child in node.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "xform" => xforms.push(parse_xform(child, xforms.len(), &mut report)?),
            "finalxform" => final_xform = Some(parse_xform(child, 0, &mut report)?),
            // Korrektur: Symmetrie steht in flam3 nur im Element <symmetry kind="n"/>,
            // nicht als Attribut von <flame>.
            "symmetry" => symmetry = attr_f64(child, "kind")?.unwrap_or(0.0) as i32,
            "color" => parse_color_element(child, &mut palette)?,
            "palette" => parse_palette_element(child, &mut palette, &mut report)?,
            "colors" => {
                // Ältere Form: <colors count="256" data="00RRGGBB..."/>
                let count = attr_f64(child, "count")?.unwrap_or(256.0) as usize;
                let data = child.attribute("data").unwrap_or("");
                palette = parse_hex_palette(data, count, HexFormat::ZeroRgb)?
                    .into_iter()
                    .map(Some)
                    .collect();
            }
            "motion" => report.note("<motion>-Elemente (flam3-Animation) werden ignoriert"),
            "edit" => {} // Bearbeitungshistorie, für das Bild ohne Bedeutung
            other => {
                report.unknown.insert(format!("<{other}>"));
            }
        }
    }

    let palette = finish_palette(palette, &mut report);
    let mut scene = to_scene(
        &name,
        Camera {
            center: Point::new(center[0], center[1]),
            width: f64::from(size.0) / (scale * zoom.exp2()),
            rotation: rotate,
        },
        &xforms,
        final_xform.as_ref(),
        symmetry,
        palette,
        tone_map,
        &mut report,
    );
    scene.filter = filter;
    scene.size = Some([size.0, size.1]);
    scene
        .validate()
        .map_err(|error| ImportError::InvalidScene {
            flame: name.clone(),
            error,
        })?;

    Ok(ImportedFlame {
        scene,
        size,
        report,
    })
}

fn parse_xform(
    node: Node,
    index: usize,
    report: &mut ImportReport,
) -> Result<Flam3Xform, ImportError> {
    let element = node.tag_name().name();
    // Standardwerte wie flam3 `initialize_xforms`: Gewicht 0, Farbe abwechselnd 0/1.
    let mut xf = Flam3Xform {
        weight: 0.0,
        color: (index & 1) as f64,
        color_speed: 0.5,
        opacity: 1.0,
        coefs: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        post: None,
        chaos: Vec::new(),
        variations: Vec::new(),
        params: HashMap::new(),
    };

    // Attribute in Dateireihenfolge, damit wie in flam3 der letzte Wert gewinnt
    // (wichtig, wenn symmetry und color_speed beide vorkommen).
    for attr in node.attributes() {
        let (key, value) = (attr.name(), attr.value());
        match key {
            "weight" => xf.weight = number(value, element, key)?,
            "color" => {
                // flam3 erlaubt auch zwei Werte ("c1 c2"); verwendet wird der erste.
                let first = value.split_whitespace().next().unwrap_or("");
                xf.color = number(first, element, key)?;
            }
            "color_speed" => xf.color_speed = number(value, element, key)?,
            // Korrektur: Das veraltete Attribut symmetry ist nicht direkt die
            // Farbgeschwindigkeit, flam3 rechnet color_speed = (1 - symmetry) / 2.
            "symmetry" => xf.color_speed = (1.0 - number(value, element, key)?) / 2.0,
            "opacity" => xf.opacity = number(value, element, key)?,
            "plotmode" => {
                if value == "off" {
                    xf.opacity = 0.0;
                }
            }
            "coefs" => xf.coefs = parse_numbers::<6>(value, element, key)?,
            "post" => xf.post = Some(parse_numbers::<6>(value, element, key)?),
            "chaos" => {
                xf.chaos = value
                    .split_whitespace()
                    .map(|v| number(v, element, key))
                    .collect::<Result<_, _>>()?;
            }
            "animate" | "name" | "var_color" => {}
            "var" | "var1" => {
                report.note("Veraltete Attribute var/var1 werden nicht unterstützt");
            }
            _ if is_flam3_variation(key) => {
                let w = number(value, element, key)?;
                if w != 0.0 {
                    xf.variations.push((key.to_string(), w));
                }
            }
            // Apophysis und Chaotica schreiben `linear3D`. Im flachen Bild
            // ist das genau `linear` (die z-Koordinate fällt weg).
            "linear3D" => {
                let w = number(value, element, key)?;
                if w != 0.0 {
                    xf.variations.push(("linear".to_string(), w));
                }
                report.note("linear3D als linear übernommen (z fällt weg)");
            }
            _ if is_variation_parameter(key) => {
                xf.params
                    .insert(parameter_name(key), number(value, element, key)?);
            }
            _ => {
                report.unknown.insert(format!("<{element}> {key}"));
            }
        }
    }
    Ok(xf)
}

fn parse_color_element(node: Node, palette: &mut Vec<Option<[f64; 3]>>) -> Result<(), ImportError> {
    // Korrektur: Der Index bestimmt den Platz in der Palette, nicht die Reihenfolge.
    let index = attr_f64(node, "index")?
        .ok_or_else(|| ImportError::InvalidPalette("<color> ohne index".into()))?;
    if !(0.0..=255.0).contains(&index) || index.fract() != 0.0 {
        return Err(ImportError::InvalidPalette(format!(
            "<color> mit ungültigem index {index}"
        )));
    }
    let rgb = match (node.attribute("rgb"), node.attribute("rgba")) {
        (Some(s), _) => parse_numbers::<3>(s, "color", "rgb")?,
        (None, Some(s)) => {
            let [r, g, b, _alpha] = parse_numbers::<4>(s, "color", "rgba")?;
            [r, g, b]
        }
        (None, None) => {
            return Err(ImportError::InvalidPalette("<color> ohne rgb".into()));
        }
    };
    let index = index as usize;
    if palette.len() <= index {
        palette.resize(index + 1, None);
    }
    palette[index] = Some(rgb.map(|c| c / 255.0));
    Ok(())
}

fn parse_palette_element(
    node: Node,
    palette: &mut Vec<Option<[f64; 3]>>,
    report: &mut ImportReport,
) -> Result<(), ImportError> {
    if node.attribute("index0").is_some() || node.attribute("hue0").is_some() {
        report.note("Alte Palettenform (index0/hue0) wird nicht unterstützt");
        return Ok(());
    }
    let count = attr_f64(node, "count")?.unwrap_or(256.0) as usize;
    let format = match node.attribute("format").unwrap_or("RGB") {
        "RGB" => HexFormat::Rgb,
        "RGBA" => HexFormat::Rgba,
        other => {
            return Err(ImportError::InvalidPalette(format!(
                "unbekanntes Format \"{other}\""
            )));
        }
    };
    let text = node.text().unwrap_or("");
    *palette = parse_hex_palette(text, count, format)?
        .into_iter()
        .map(Some)
        .collect();
    Ok(())
}

#[derive(Clone, Copy)]
enum HexFormat {
    /// 6 Hex-Zeichen RRGGBB pro Farbe (`<palette format="RGB">`)
    Rgb,
    /// 8 Hex-Zeichen RRGGBBAA, Alpha wird ignoriert
    Rgba,
    /// 8 Hex-Zeichen 00RRGGBB (`<colors data="…">`)
    ZeroRgb,
}

/// Liest eine Hex-Palette. Leerraum zwischen den Werten ist erlaubt.
fn parse_hex_palette(
    text: &str,
    count: usize,
    format: HexFormat,
) -> Result<Vec<[f64; 3]>, ImportError> {
    let digits: Vec<u8> = text.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let width = match format {
        HexFormat::Rgb => 6,
        HexFormat::Rgba | HexFormat::ZeroRgb => 8,
    };
    if digits.len() != count * width {
        return Err(ImportError::InvalidPalette(format!(
            "{count} Farben erwartet ({} Hex-Zeichen), gefunden {}",
            count * width,
            digits.len()
        )));
    }
    let byte = |pair: &[u8]| -> Result<f64, ImportError> {
        std::str::from_utf8(pair)
            .ok()
            .and_then(|s| u8::from_str_radix(s, 16).ok())
            .map(|v| f64::from(v) / 255.0)
            .ok_or_else(|| ImportError::InvalidPalette("ungültige Hex-Ziffer".into()))
    };
    digits
        .chunks(width)
        .map(|c| {
            let rgb = match format {
                HexFormat::Rgb | HexFormat::Rgba => &c[0..6],
                HexFormat::ZeroRgb => &c[2..8],
            };
            Ok([byte(&rgb[0..2])?, byte(&rgb[2..4])?, byte(&rgb[4..6])?])
        })
        .collect()
}

fn finish_palette(palette: Vec<Option<[f64; 3]>>, report: &mut ImportReport) -> Vec<[f64; 3]> {
    if palette.is_empty() {
        report.note("Keine Palette gefunden, Graustufen verwendet");
        return (0..256).map(|i| [f64::from(i) / 255.0; 3]).collect();
    }
    if palette.iter().any(Option::is_none) {
        report.note("Palette hat Lücken, fehlende Einträge sind schwarz");
    }
    palette.into_iter().map(|c| c.unwrap_or([0.0; 3])).collect()
}

// ---------------------------------------------------------------------------
// Schritt 2: In unser Szenenmodell umwandeln
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn to_scene(
    name: &str,
    camera: Camera,
    xforms: &[Flam3Xform],
    final_xform: Option<&Flam3Xform>,
    symmetry: i32,
    palette: Vec<[f64; 3]>,
    tone_map: ToneMap,
    report: &mut ImportReport,
) -> Scene {
    let transforms: Vec<Transform> = xforms.iter().map(|x| to_transform(x, report)).collect();

    // Korrektur: Xaos immer als vollständige n×n-Matrix. Fehlende Einträge
    // sind in flam3 1.0, überzählige werden ignoriert.
    let n = xforms.len();
    let xaos = xforms.iter().any(|x| !x.chaos.is_empty()).then(|| {
        xforms
            .iter()
            .map(|x| {
                if x.chaos.len() > n {
                    report.note(
                        "Xaos-Zeile länger als die Zahl der Transformationen, Rest ignoriert",
                    );
                }
                (0..n)
                    .map(|j| x.chaos.get(j).copied().unwrap_or(1.0))
                    .collect()
            })
            .collect()
    });

    Scene {
        format_version: FORMAT_VERSION,
        name: name.to_string(),
        camera,
        transforms,
        final_transform: final_xform.map(|x| {
            let mut t = to_transform(x, report);
            t.weight = 1.0; // Gewicht hat beim Final Transform keine Bedeutung
            t
        }),
        xaos,
        // Korrektur: Symmetrie bleibt ein Feld der Szene und wird erst beim
        // Rendern aufgefaltet (scene::symmetry_transforms).
        symmetry,
        palette,
        tone_map,
        // Werden vom Aufrufer gesetzt, siehe `parse_flame`.
        filter: Filter::default(),
        size: None,
    }
}

fn to_transform(x: &Flam3Xform, report: &mut ImportReport) -> Transform {
    let mut variations = Vec::new();
    for (name, weight) in &x.variations {
        match Variation::from_name(name) {
            Some(kind) => {
                // Parameter stehen in flam3 als `<variation>_<name>`, z. B.
                // `julian_power`. Fehlt einer, gilt der Standardwert.
                let mut v = WeightedVariation::new(kind, *weight);
                for (value, param) in v.params.iter_mut().zip(kind.params()) {
                    if let Some(&found) = x.params.get(&format!("{name}_{}", param.name)) {
                        *value = found;
                    }
                }
                variations.push(v);
            }
            // Korrektur: nicht still verwerfen, sondern melden.
            None => {
                *report
                    .unsupported_variations
                    .entry(name.clone())
                    .or_default() += 1
            }
        }
    }
    Transform {
        weight: x.weight,
        color: x.color,
        color_speed: x.color_speed,
        opacity: x.opacity,
        pre: Affine::from_flam3(x.coefs),
        variations,
        post: x.post.map(Affine::from_flam3),
    }
}

// ---------------------------------------------------------------------------
// Hilfsfunktionen
// ---------------------------------------------------------------------------

/// Alle Variationsnamen von flam3 3.x (`flam3_variation_names` in variations.c).
const FLAM3_VARIATIONS: &[&str] = &[
    "linear",
    "sinusoidal",
    "spherical",
    "swirl",
    "horseshoe",
    "polar",
    "handkerchief",
    "heart",
    "disc",
    "spiral",
    "hyperbolic",
    "diamond",
    "ex",
    "julia",
    "bent",
    "waves",
    "fisheye",
    "popcorn",
    "exponential",
    "power",
    "cosine",
    "rings",
    "fan",
    "blob",
    "pdj",
    "fan2",
    "rings2",
    "eyefish",
    "bubble",
    "cylinder",
    "perspective",
    "noise",
    "julian",
    "juliascope",
    "blur",
    "gaussian_blur",
    "radial_blur",
    "pie",
    "ngon",
    "curl",
    "rectangles",
    "arch",
    "tangent",
    "square",
    "rays",
    "blade",
    "secant2",
    "twintrian",
    "cross",
    "disc2",
    "super_shape",
    "flower",
    "conic",
    "parabola",
    "bent2",
    "bipolar",
    "boarders",
    "butterfly",
    "cell",
    "cpow",
    "curve",
    "edisc",
    "elliptic",
    "escher",
    "foci",
    "lazysusan",
    "loonie",
    "pre_blur",
    "modulus",
    "oscilloscope",
    "polar2",
    "popcorn2",
    "scry",
    "separation",
    "split",
    "splits",
    "stripes",
    "wedge",
    "wedge_julia",
    "wedge_sph",
    "whorl",
    "waves2",
    "exp",
    "log",
    "sin",
    "cos",
    "tan",
    "sec",
    "csc",
    "cot",
    "sinh",
    "cosh",
    "tanh",
    "sech",
    "csch",
    "coth",
    "auger",
    "flux",
    "mobius",
];

fn is_flam3_variation(name: &str) -> bool {
    FLAM3_VARIATIONS.contains(&name)
}

/// Parameter heißen `<variation>_<name>`, z. B. `julian_power`. Ausnahme sind
/// ältere Namen, die flam3 ebenfalls liest, siehe [`parameter_name`].
fn is_variation_parameter(name: &str) -> bool {
    if name.starts_with("Re_") || name.starts_with("Im_") || name.starts_with("oscope_") {
        return true;
    }
    FLAM3_VARIATIONS.iter().any(|v| {
        name.strip_prefix(v)
            .is_some_and(|rest| rest.starts_with('_'))
    })
}

/// Der heutige Name eines Parameters. flam3 liest auch zwei ältere
/// Schreibweisen: `oscope_frequency` für `oscilloscope_frequency` und
/// `Re_A` … `Im_D` für `mobius_re_a` … `mobius_im_d`.
fn parameter_name(key: &str) -> String {
    if let Some(rest) = key.strip_prefix("oscope_") {
        return format!("oscilloscope_{rest}");
    }
    for (old, new) in [("Re_", "re"), ("Im_", "im")] {
        if let Some(letter) = key.strip_prefix(old) {
            return format!("mobius_{new}_{}", letter.to_lowercase());
        }
    }
    key.to_string()
}

fn number(value: &str, element: &str, attribute: &str) -> Result<f64, ImportError> {
    value
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| ImportError::InvalidNumber {
            element: element.to_string(),
            attribute: attribute.to_string(),
            value: value.to_string(),
        })
}

fn attr_f64(node: Node, attribute: &str) -> Result<Option<f64>, ImportError> {
    node.attribute(attribute)
        .map(|v| number(v, node.tag_name().name(), attribute))
        .transpose()
}

/// Liest genau `N` Zahlen. Korrektur: zu wenige, zu viele oder ungültige Werte
/// sind ein Fehler statt still auf Standardwerte zurückzufallen.
fn parse_numbers<const N: usize>(
    text: &str,
    element: &str,
    attribute: &str,
) -> Result<[f64; N], ImportError> {
    let invalid = || ImportError::InvalidNumber {
        element: element.to_string(),
        attribute: attribute.to_string(),
        value: text.to_string(),
    };
    let values: Vec<f64> = text
        .split_whitespace()
        .map(|v| number(v, element, attribute))
        .collect::<Result<_, _>>()
        .map_err(|_| invalid())?;
    values.try_into().map_err(|_| invalid())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASIC: &str = include_str!("../../tests/data/basic.flame");
    const FEATURES: &str = include_str!("../../tests/data/features.flame");

    fn close(a: Point, b: Point) -> bool {
        (a.x - b.x).abs() < 1e-9 && (a.y - b.y).abs() < 1e-9
    }

    #[test]
    fn basic_flame_is_lossless() {
        let flames = parse_flam3(BASIC).unwrap();
        assert_eq!(flames.len(), 1);
        let f = &flames[0];
        assert!(f.report.is_lossless(), "{:?}", f.report);
        assert_eq!(f.scene.name, "sierpinski");
        assert_eq!(f.scene.size, Some([800, 600]));
        assert_eq!(f.scene.transforms.len(), 3);
        assert_eq!(f.size, (800, 600));
        // 800 px / (200 px pro Einheit · 2^1) = 2 Einheiten
        assert!((f.scene.camera.width - 2.0).abs() < 1e-12);
    }

    #[test]
    fn filter_attributes_are_read_with_flam3_defaults() {
        let xml = r#"<flame filter="1.5" estimator_radius="5" estimator_curve="0.6">
            <xform weight="1" linear="1" coefs="1 0 0 1 0 0"/>
            <color index="0" rgb="255 255 255"/></flame>"#;
        let f = &parse_flam3(xml).unwrap()[0];
        assert_eq!(
            f.scene.filter,
            Filter {
                spatial_radius: 1.5,
                estimator_radius: 5.0,
                estimator_minimum: 0.0,
                estimator_curve: 0.6,
            }
        );
        // Ohne Attribute gelten die flam3-Standardwerte.
        assert_eq!(
            parse_flam3(BASIC).unwrap()[0].scene.filter,
            Filter::default()
        );
    }

    #[test]
    fn coefs_b_and_c_are_not_swapped() {
        // Transformation 0 hat coefs="0 1 -1 0 0 0": eine Vierteldrehung.
        let f = &parse_flam3(BASIC).unwrap()[0];
        let q = f.scene.transforms[0].pre.apply(Point::new(1.0, 0.0));
        assert!(close(q, Point::new(0.0, 1.0)), "{q:?}");
    }

    #[test]
    fn palette_hex_is_read() {
        let f = &parse_flam3(BASIC).unwrap()[0];
        assert_eq!(f.scene.palette.len(), 4);
        assert_eq!(f.scene.palette[0], [1.0, 0.0, 0.0]);
        assert_eq!(f.scene.palette[3], [1.0, 1.0, 1.0]);
    }

    #[test]
    fn linear3d_becomes_linear() {
        let text = r#"<flame size="10 10"><xform weight="1" linear3D="0.7" curl="0.3"
            curl_c1="0.25" coefs="1 0 0 1 0 0"/></flame>"#;
        let f = &parse_flam3(text).unwrap()[0];
        let vars = &f.scene.transforms[0].variations;
        assert_eq!(vars.len(), 2);
        assert!(
            vars.iter()
                .any(|v| v.kind == Variation::Linear && v.weight == 0.7)
        );
        assert!(f.report.unknown.is_empty(), "{:?}", f.report.unknown);
        assert!(f.report.notes.iter().any(|n| n.contains("linear3D")));
    }

    #[test]
    fn new_variation_parameters_are_read() {
        let text = r#"<flame size="10 10"><xform weight="1" waves2="0.65"
            waves2_freqx="3.5" waves2_scalex="0.25" waves2_freqy="2" waves2_scaley="0.1"
            super_shape="1" super_shape_m="5" super_shape_n1="2" super_shape_holes="0.1"
            coefs="1 0 0 1 0 0"/></flame>"#;
        let f = &parse_flam3(text).unwrap()[0];
        // Nur die fehlende Palette wird bemängelt.
        assert!(f.report.unsupported_variations.is_empty() && f.report.unknown.is_empty());
        let vars = &f.scene.transforms[0].variations;
        let waves2 = vars.iter().find(|v| v.kind == Variation::Waves2).unwrap();
        assert_eq!(waves2.params[..4], [3.5, 0.25, 2.0, 0.1]);
        let shape = vars
            .iter()
            .find(|v| v.kind == Variation::SuperShape)
            .unwrap();
        // rnd, m, n1, n2 (Standard 1), n3 (Standard 1), holes
        assert_eq!(shape.params[..6], [0.0, 5.0, 2.0, 1.0, 1.0, 0.1]);
    }

    #[test]
    fn every_flam3_variation_is_supported() {
        // Seit der dritten Runde kann der Renderer alle Variationen aus
        // flam3; `unsupported_variations` bleibt für künftige Namen.
        for name in FLAM3_VARIATIONS {
            assert!(Variation::from_name(name).is_some(), "{name}");
        }
        let f = &parse_flam3(FEATURES).unwrap()[0];
        assert!(f.report.unsupported_variations.is_empty());
        let wedge = f.scene.transforms[1].variations[2];
        assert_eq!(wedge.kind, Variation::Wedge);
        // angle, hole, count (Standard 1), swirl
        assert_eq!(wedge.params[..4], [4.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn old_parameter_names_are_understood() {
        // Ältere Dateien schreiben oscope_… statt oscilloscope_… und
        // Re_A … Im_D statt mobius_re_a … mobius_im_d.
        let text = r#"<flame size="10 10"><xform weight="1" oscilloscope="1"
            oscope_frequency="2" mobius="1" Re_A="0.5" Im_D="-0.25"
            coefs="1 0 0 1 0 0"/></flame>"#;
        let f = &parse_flam3(text).unwrap()[0];
        assert!(f.report.unknown.is_empty(), "{:?}", f.report.unknown);
        let vars = &f.scene.transforms[0].variations;
        assert_eq!(vars[0].kind, Variation::Oscilloscope);
        assert_eq!(vars[0].params[1], 2.0);
        assert_eq!(vars[1].kind, Variation::Mobius);
        assert_eq!(vars[1].params[0], 0.5);
        assert_eq!(vars[1].params[7], -0.25);
    }

    #[test]
    fn variation_parameters_are_read() {
        let f = &parse_flam3(FEATURES).unwrap()[0];
        let julian = f.scene.transforms[1].variations[1];
        assert_eq!(julian.kind, Variation::Julian);
        assert_eq!(julian.weight, 0.5);
        assert_eq!(julian.params[..4], [3.0, 0.5, 0.0, 0.0]);
    }

    #[test]
    fn unknown_attributes_are_reported() {
        let f = &parse_flam3(FEATURES).unwrap()[0];
        assert!(f.report.unknown.contains("<xform> frobnicate"));
    }

    #[test]
    fn xaos_is_padded_with_ones() {
        let f = &parse_flam3(FEATURES).unwrap()[0];
        let xaos = f.scene.xaos.as_ref().unwrap();
        assert_eq!(xaos, &vec![vec![0.0, 2.0], vec![1.0, 1.0]]);
    }

    #[test]
    fn legacy_symmetry_attribute_sets_color_speed() {
        let f = &parse_flam3(FEATURES).unwrap()[0];
        // symmetry="0.5" -> color_speed = (1 - 0.5) / 2
        assert!((f.scene.transforms[0].color_speed - 0.25).abs() < 1e-12);
    }

    #[test]
    fn symmetry_element_and_final_xform() {
        let f = &parse_flam3(FEATURES).unwrap()[0];
        assert_eq!(f.scene.symmetry, -3);
        assert!(f.scene.final_transform.is_some());
    }

    #[test]
    fn color_index_places_entry() {
        let f = &parse_flam3(FEATURES).unwrap()[0];
        assert_eq!(f.scene.palette.len(), 3);
        assert_eq!(f.scene.palette[2], [0.0, 0.0, 1.0]);
        // Index 1 fehlt -> schwarz und Hinweis im Bericht
        assert_eq!(f.scene.palette[1], [0.0, 0.0, 0.0]);
        assert!(f.report.notes.iter().any(|n| n.contains("Lücken")));
    }

    #[test]
    fn invalid_number_is_an_error() {
        let xml = r#"<flame><xform weight="abc" linear="1"/></flame>"#;
        assert!(matches!(
            parse_flam3(xml),
            Err(ImportError::InvalidNumber { .. })
        ));
    }

    #[test]
    fn no_flame_is_an_error() {
        assert_eq!(parse_flam3("<flames/>").unwrap_err(), ImportError::NoFlame);
    }
}
