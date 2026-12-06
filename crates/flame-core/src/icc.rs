//! Ein ICC-Farbprofil für sRGB, selbst erzeugt.
//!
//! Ein Bild ist zunächst nur eine Liste von Zahlen. Welche Farbe „rot =
//! 0,8“ genau meint, sagt erst ein Farbprofil. Ohne Profil raten
//! Druckprogramme, und je nach Programm sieht der Druck anders aus. Unsere
//! Bilder sind für Bildschirme in sRGB gedacht: Das Tone Mapping liefert
//! Werte, wie ein sRGB-Monitor sie anzeigt. Deshalb bekommt jede Datei ein
//! sRGB-Profil mit, und der Druckertreiber (z. B. für die Epson SC-P900)
//! kann die Farben richtig in seinen Farbraum umrechnen.
//!
//! Das Profil erzeugen wir selbst statt eine Datei mitzuliefern. Das sind
//! nur ein paar hundert Zeilen Byte-Schieberei, die Lizenzfrage entfällt,
//! und man sieht, was in einem Profil steckt. Aufbau nach ICC.1:2001-04
//! (Profilversion 2.1, die alle Programme lesen):
//!
//! ```text
//! Kopf          128 Byte: Größe, Klasse „mntr“, Farbraum „RGB “, …
//! Tag-Tabelle   Anzahl, dann je Tag: Kennung, Position, Länge
//! Tags          desc  Name des Profils
//!               cprt  Urheberrecht
//!               wtpt  Weißpunkt
//!               rXYZ, gXYZ, bXYZ  die drei Grundfarben in XYZ
//!               rTRC, gTRC, bTRC  Kennlinie (Wert → Lichtmenge), alle gleich
//! ```
//!
//! Alle Zahlen stehen „big endian“ (höchstwertiges Byte zuerst).

/// Name des Profils, wie Programme ihn anzeigen.
const DESCRIPTION: &str = "sRGB (FraktalFlameRenderer)";
const COPYRIGHT: &str = "No copyright, use freely";

/// Stützstellen der Kennlinie. 1024 sind genauer, als 16 Bit es brauchen.
const CURVE_POINTS: usize = 1024;

/// Weißpunkt der Profilverbindung (PCS): Normlicht D50, wie ICC es vorgibt.
const D50: [f64; 3] = [0.9642, 1.0, 0.8249];

/// Die sRGB-Grundfarben, nach D50 umgerechnet (Bradford-Anpassung). Das sind
/// die Werte aus dem offiziellen sRGB-Profil der ICC; die drei Spalten
/// ergeben zusammen den Weißpunkt D50.
const RED: [f64; 3] = [0.436_074_7, 0.222_504_5, 0.013_932_2];
const GREEN: [f64; 3] = [0.385_064_9, 0.716_878_6, 0.097_104_5];
const BLUE: [f64; 3] = [0.143_080_4, 0.060_616_9, 0.714_173_3];

/// Das sRGB-Profil als Bytes, bereit zum Einbetten in TIFF oder PNG.
pub fn srgb_profile() -> Vec<u8> {
    let curve = curve_tag();
    // (Kennung, Inhalt). Gleicher Inhalt darf sich eine Stelle teilen; die
    // drei Kennlinien zeigen deshalb auf dieselben Bytes.
    let tags: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"desc", desc_tag(DESCRIPTION)),
        (b"cprt", text_tag(COPYRIGHT)),
        (b"wtpt", xyz_tag(D50)),
        (b"rXYZ", xyz_tag(RED)),
        (b"gXYZ", xyz_tag(GREEN)),
        (b"bXYZ", xyz_tag(BLUE)),
        (b"rTRC", curve.clone()),
        (b"gTRC", curve.clone()),
        (b"bTRC", curve),
    ];

    // Erst die Daten hintereinanderlegen und dabei die Positionen merken.
    // Jedes Element muss an einer durch 4 teilbaren Stelle beginnen.
    let table_len = 4 + 12 * tags.len();
    let mut data: Vec<u8> = Vec::new();
    let mut table: Vec<u8> = Vec::new();
    table.extend(be32(tags.len() as u32));
    // Schon geschriebene Inhalte, um Doppelte nur einmal abzulegen.
    let mut written: Vec<(usize, &[u8])> = Vec::new();
    for (sig, bytes) in &tags {
        let offset = match written.iter().find(|(_, b)| *b == bytes.as_slice()) {
            Some(&(offset, _)) => offset,
            None => {
                let offset = 128 + table_len + data.len();
                data.extend(bytes);
                pad4(&mut data);
                written.push((offset, bytes));
                offset
            }
        };
        table.extend(*sig);
        table.extend(be32(offset as u32));
        table.extend(be32(bytes.len() as u32));
    }

    let size = 128 + table.len() + data.len();
    let mut profile = header(size as u32);
    profile.extend(table);
    profile.extend(data);
    profile
}

/// Der 128 Byte lange Kopf.
fn header(size: u32) -> Vec<u8> {
    let mut h = Vec::with_capacity(128);
    h.extend(be32(size));
    h.extend([0; 4]); // bevorzugtes Farbmanagement-Modul: keins
    h.extend([0x02, 0x10, 0, 0]); // Version 2.1
    h.extend(b"mntr"); // Klasse: Bildschirm (so sind sRGB-Profile üblich)
    h.extend(b"RGB "); // Farbraum der Daten
    h.extend(b"XYZ "); // Verbindungsfarbraum (PCS)
    // Erstellungsdatum, fest, damit das Profil immer gleich aussieht.
    for v in [2026u16, 12, 5, 0, 0, 0] {
        h.extend(v.to_be_bytes());
    }
    h.extend(b"acsp"); // Kennung jeder ICC-Datei
    h.extend([0; 4]); // Plattform
    h.extend([0; 4]); // Flags
    h.extend([0; 4]); // Hersteller
    h.extend([0; 4]); // Modell
    h.extend([0; 8]); // Eigenschaften
    h.extend(be32(0)); // Rendering Intent: perzeptiv
    for v in D50 {
        h.extend(s15_16(v)); // Beleuchtung der PCS
    }
    h.extend([0; 4]); // Ersteller
    h.resize(128, 0); // Profil-ID (erst ab Version 4) und Reserve
    h
}

/// `textDescriptionType` (nur in Version 2): ASCII-Text plus leere
/// Unicode- und ScriptCode-Fassung.
fn desc_tag(text: &str) -> Vec<u8> {
    let mut t = Vec::new();
    t.extend(b"desc");
    t.extend([0; 4]);
    t.extend(be32(text.len() as u32 + 1)); // Länge mit Null am Ende
    t.extend(text.as_bytes());
    t.push(0);
    t.extend([0; 4]); // Unicode-Sprache
    t.extend([0; 4]); // Unicode-Länge
    t.extend([0; 2]); // ScriptCode
    t.push(0); // ScriptCode-Länge
    t.extend([0; 67]); // ScriptCode-Text, fest 67 Byte
    t
}

/// `textType`: ASCII-Text mit Null am Ende.
fn text_tag(text: &str) -> Vec<u8> {
    let mut t = Vec::new();
    t.extend(b"text");
    t.extend([0; 4]);
    t.extend(text.as_bytes());
    t.push(0);
    t
}

/// `XYZType`: ein Farbort.
fn xyz_tag(xyz: [f64; 3]) -> Vec<u8> {
    let mut t = Vec::new();
    t.extend(b"XYZ ");
    t.extend([0; 4]);
    for v in xyz {
        t.extend(s15_16(v));
    }
    t
}

/// `curveType`: die sRGB-Kennlinie als Tabelle.
fn curve_tag() -> Vec<u8> {
    let mut t = Vec::new();
    t.extend(b"curv");
    t.extend([0; 4]);
    t.extend(be32(CURVE_POINTS as u32));
    for i in 0..CURVE_POINTS {
        let x = i as f64 / (CURVE_POINTS - 1) as f64;
        let y = (srgb_to_linear(x) * 65535.0).round() as u16;
        t.extend(y.to_be_bytes());
    }
    t
}

/// Die sRGB-Kennlinie (IEC 61966-2-1): vom gespeicherten Wert zur
/// Lichtmenge. Unten ein kurzes gerades Stück, sonst eine Potenz mit 2,4.
pub fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Festkommazahl s15Fixed16: 16 Bit vor und 16 Bit nach dem Komma.
fn s15_16(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

fn be32(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

/// Mit Nullen auf ein Vielfaches von 4 auffüllen.
fn pad4(data: &mut Vec<u8>) {
    while data.len() % 4 != 0 {
        data.push(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u32_at(p: &[u8], at: usize) -> u32 {
        u32::from_be_bytes(p[at..at + 4].try_into().unwrap())
    }

    /// Alle Tags als (Kennung, Position, Länge).
    fn tags(p: &[u8]) -> Vec<([u8; 4], usize, usize)> {
        let n = u32_at(p, 128) as usize;
        (0..n)
            .map(|i| {
                let at = 132 + 12 * i;
                (
                    p[at..at + 4].try_into().unwrap(),
                    u32_at(p, at + 4) as usize,
                    u32_at(p, at + 8) as usize,
                )
            })
            .collect()
    }

    #[test]
    fn header_is_valid() {
        let p = srgb_profile();
        assert_eq!(u32_at(&p, 0) as usize, p.len());
        assert_eq!(&p[12..16], b"mntr");
        assert_eq!(&p[16..20], b"RGB ");
        assert_eq!(&p[36..40], b"acsp");
        assert_eq!(p.len() % 4, 0);
    }

    #[test]
    fn tags_are_aligned_and_inside() {
        let p = srgb_profile();
        let t = tags(&p);
        assert_eq!(t.len(), 9);
        for (sig, offset, len) in t {
            assert_eq!(offset % 4, 0, "{}", String::from_utf8_lossy(&sig));
            assert!(offset + len <= p.len());
        }
    }

    #[test]
    fn the_three_curves_share_their_data() {
        let p = srgb_profile();
        let t = tags(&p);
        let offset = |s: &[u8; 4]| t.iter().find(|x| &x.0 == s).unwrap().1;
        assert_eq!(offset(b"rTRC"), offset(b"gTRC"));
        assert_eq!(offset(b"rTRC"), offset(b"bTRC"));
    }

    #[test]
    fn primaries_add_up_to_white() {
        for c in 0..3 {
            let sum = RED[c] + GREEN[c] + BLUE[c];
            assert!((sum - D50[c]).abs() < 1e-3, "{c}: {sum}");
        }
    }

    #[test]
    fn curve_matches_srgb() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-12);
        // Mittelgrau 0,5 entspricht gut 21 % der Lichtmenge.
        assert!((srgb_to_linear(0.5) - 0.214).abs() < 1e-3);
        // Beide Stücke treffen sich ohne Sprung.
        let (a, b) = (srgb_to_linear(0.040_45), srgb_to_linear(0.040_46));
        assert!((b - a).abs() < 1e-5);
    }
}
