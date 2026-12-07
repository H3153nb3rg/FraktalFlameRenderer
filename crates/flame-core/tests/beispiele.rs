//! Die Beispiel-Flames in `examples/chaotica-nachbau/` müssen sich ohne
//! Verluste importieren lassen und ein gefülltes Bild ergeben. Sie benutzen
//! Funktionen, die sonst kaum ein Test zusammen braucht: Xaos (`chaos`),
//! unsichtbare Transformationen (`opacity="0"`), Final Transform, `modulus`,
//! `eyefish` und `<symmetry>`.

use std::path::Path;

use flame_core::import::flam3::parse_flam3;
use flame_core::render::{RenderSettings, render};

const BEISPIELE: [&str; 3] = ["pfauenboegen", "kachelringe", "blasenspirale"];

#[test]
fn beispiele_importieren_verlustfrei_und_fuellen_das_bild() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/chaotica-nachbau");
    for name in BEISPIELE {
        let text = std::fs::read_to_string(dir.join(format!("{name}.flame"))).unwrap();
        // `remove(0)` nimmt die erste (und einzige) Flame aus dem Vec.
        let flame = parse_flam3(&text).unwrap().remove(0);
        assert!(
            flame.report.is_lossless(),
            "{name}: Import nicht vollständig: {:?}",
            flame.report
        );

        // Klein und mit wenig Iterationen rendern: Es geht nur darum, dass
        // die Punkte im Bild landen und nicht an einer Stelle hängen bleiben.
        let (w, h) = flame.size;
        let settings = RenderSettings {
            width: 96,
            height: (96 * h / w).max(1),
            quality: 100.0,
            ..RenderSettings::default()
        };
        let out = render(&flame.scene, &settings);
        let hist = &out.histogram;
        // Index 3 einer Zelle ist die Anzahl der Treffer. Die Löcher der
        // Kachelringe und der Rand (gutter) bleiben leer, daher nur 30 %.
        let filled = hist.cells.iter().filter(|c| c[3] > 0.0).count();
        let share = filled as f64 / hist.cells.len() as f64;
        assert!(
            share > 0.3,
            "{name}: nur {:.0} % des Bildes getroffen",
            share * 100.0
        );
    }
}
