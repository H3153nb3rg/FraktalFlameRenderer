//! Übersetzt eine Szene in die Datenstrukturen, die der Shader liest.
//!
//! Die GPU kennt keine Rust-Typen wie `Vec<Transform>` oder `Option`. Sie
//! bekommt Puffer voller Bytes und liest sie nach dem Bauplan der Structs in
//! `chaos.wgsl`. Deshalb gibt es hier Gegenstücke mit `#[repr(C)]` (Felder in
//! genau dieser Reihenfolge, ohne Umordnen durch den Compiler) und nur mit
//! `f32`/`u32`. `bytemuck::Pod` bestätigt, dass man so ein Struct gefahrlos
//! als Bytes ansehen darf; `bytemuck::cast_slice` macht daraus `&[u8]`.

use bytemuck::{Pod, Zeroable};
use flame_core::render::{CameraMap, Geometry, Selector};
use flame_core::scene::symmetry_transforms;
use flame_core::variation::MAX_PARAMS;
use flame_core::{Affine, Scene, Transform, Variation};

/// Gegenstück zu `Params` im Shader. Muss ein Vielfaches von 16 Byte groß
/// sein, weil es als Uniform-Puffer gebunden wird (hier 80 Byte).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub hist_width: u32,
    pub hist_height: u32,
    pub xform_count: u32,
    pub has_final: u32,
    pub palette_len: u32,
    pub iterations_per_thread: u32,
    pub seed: u32,
    pub first_batch: u32,
    pub center: [f32; 2],
    pub cos_sin: [f32; 2],
    pub corner: [f32; 2],
    pub cells_per_unit: f32,
    pub extra_threads: u32,
    pub band_rows: u32,
    pub _pad: [u32; 3],
}

/// Gegenstück zu `XForm` im Shader.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuXForm {
    pub pre: [f32; 6],
    pub post: [f32; 6],
    pub has_post: u32,
    pub color: f32,
    pub color_speed: f32,
    pub opacity: f32,
    pub var_start: u32,
    pub var_count: u32,
}

/// Gegenstück zu `Variation` im Shader.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuVariation {
    pub kind: u32,
    pub weight: f32,
    pub params: [f32; MAX_PARAMS],
}

/// Gegenstück zu `ThreadState` im Shader; 48 Byte, weil `vec4<u32>` auf
/// 16 Byte ausgerichtet wird.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ThreadState {
    pub pos: [f32; 2],
    pub color: f32,
    pub last: u32,
    pub rng: [u32; 4],
    pub fuse: u32,
    pub _pad: [u32; 3],
}

/// Was sich von Runde zu Runde ändert.
#[derive(Debug, Clone, Copy)]
pub struct Round {
    pub iterations_per_thread: u32,
    /// So viele Threads (die ersten) rechnen einen Schritt mehr.
    pub extra_threads: u32,
    /// Erste Runde: Ketten neu starten.
    pub first: bool,
}

/// Alle Szenendaten für die GPU, fertig zum Hochladen.
pub struct SceneBuffers {
    /// Normale Transformationen, dann Symmetrie, zuletzt ggf. Final Transform.
    pub xforms: Vec<GpuXForm>,
    pub variations: Vec<GpuVariation>,
    /// `(n + 1) · n` kumulierte Gewichte, siehe [`Selector::tables`].
    pub selector: Vec<f32>,
    pub palette: Vec<[f32; 4]>,
    /// Ohne Final Transform.
    pub xform_count: u32,
    pub has_final: bool,
}

/// Nummer der Variation im Shader (Konstanten `LINEAR`, `SINUSOIDAL`, …).
pub fn kind_index(v: Variation) -> u32 {
    // `match` statt `as u32`: So fällt sofort auf, wenn eine neue Variation
    // dazukommt und im Shader noch fehlt.
    match v {
        Variation::Linear => 0,
        Variation::Sinusoidal => 1,
        Variation::Spherical => 2,
        Variation::Swirl => 3,
        Variation::Horseshoe => 4,
        Variation::Polar => 5,
        Variation::Handkerchief => 6,
        Variation::Heart => 7,
        Variation::Disc => 8,
        Variation::Spiral => 9,
        Variation::Hyperbolic => 10,
        Variation::Diamond => 11,
        Variation::Ex => 12,
        Variation::Bent => 13,
        Variation::Fisheye => 14,
        Variation::Exponential => 15,
        Variation::Power => 16,
        Variation::Cosine => 17,
        Variation::Eyefish => 18,
        Variation::Bubble => 19,
        Variation::Cylinder => 20,
        Variation::Tangent => 21,
        Variation::Cross => 22,
        Variation::Julia => 23,
        Variation::Waves => 24,
        Variation::Popcorn => 25,
        Variation::Rings => 26,
        Variation::Fan => 27,
        Variation::Noise => 28,
        Variation::Blur => 29,
        Variation::GaussianBlur => 30,
        Variation::Arch => 31,
        Variation::Square => 32,
        Variation::Rays => 33,
        Variation::Blade => 34,
        Variation::Secant2 => 35,
        Variation::Twintrian => 36,
        Variation::Blob => 37,
        Variation::Pdj => 38,
        Variation::Fan2 => 39,
        Variation::Rings2 => 40,
        Variation::Perspective => 41,
        Variation::Julian => 42,
        Variation::Juliascope => 43,
        Variation::Ngon => 44,
        Variation::Curl => 45,
        Variation::Rectangles => 46,
        Variation::RadialBlur => 47,
        Variation::Pie => 48,
        Variation::Disc2 => 49,
        Variation::SuperShape => 50,
        Variation::Flower => 51,
        Variation::Conic => 52,
        Variation::Parabola => 53,
        Variation::Bent2 => 54,
        Variation::Bipolar => 55,
        Variation::Boarders => 56,
        Variation::Butterfly => 57,
        Variation::Cell => 58,
        Variation::Cpow => 59,
        Variation::Curve => 60,
        Variation::Edisc => 61,
        Variation::Elliptic => 62,
        Variation::Escher => 63,
        Variation::Foci => 64,
        Variation::Lazysusan => 65,
        Variation::Loonie => 66,
        Variation::Waves2 => 67,
        Variation::PreBlur => 68,
        Variation::Modulus => 69,
        Variation::Oscilloscope => 70,
        Variation::Polar2 => 71,
        Variation::Popcorn2 => 72,
        Variation::Scry => 73,
        Variation::Separation => 74,
        Variation::Split => 75,
        Variation::Splits => 76,
        Variation::Stripes => 77,
        Variation::Wedge => 78,
        Variation::WedgeJulia => 79,
        Variation::WedgeSph => 80,
        Variation::Whorl => 81,
        Variation::Exp => 82,
        Variation::Log => 83,
        Variation::Sin => 84,
        Variation::Cos => 85,
        Variation::Tan => 86,
        Variation::Sec => 87,
        Variation::Csc => 88,
        Variation::Cot => 89,
        Variation::Sinh => 90,
        Variation::Cosh => 91,
        Variation::Tanh => 92,
        Variation::Sech => 93,
        Variation::Csch => 94,
        Variation::Coth => 95,
        Variation::Auger => 96,
        Variation::Flux => 97,
        Variation::Mobius => 98,
    }
}

fn affine(a: &Affine) -> [f32; 6] {
    [a.a, a.b, a.c, a.d, a.e, a.f].map(|v| v as f32)
}

impl SceneBuffers {
    pub fn new(scene: &Scene) -> Self {
        let symmetry = symmetry_transforms(scene.symmetry);
        let mut out = Self {
            xforms: Vec::new(),
            variations: Vec::new(),
            selector: Vec::new(),
            palette: scene
                .palette
                .iter()
                .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, 1.0])
                .collect(),
            xform_count: (scene.transforms.len() + symmetry.len()) as u32,
            has_final: scene.final_transform.is_some(),
        };

        // `chain` hängt Iteratoren aneinander: erst die Szene, dann Symmetrie,
        // dann der Final Transform (ein `Option` ist ein Iterator mit 0 oder 1
        // Element).
        for t in scene
            .transforms
            .iter()
            .chain(&symmetry)
            .chain(&scene.final_transform)
        {
            out.push_xform(t);
        }

        let selector = Selector::new(scene, symmetry.len());
        out.selector = selector
            .tables()
            .iter()
            .flat_map(|row| row.iter().map(|&w| w as f32))
            .collect();
        out
    }

    fn push_xform(&mut self, t: &Transform) {
        let var_start = self.variations.len() as u32;
        self.variations
            .extend(t.variations.iter().map(|v| GpuVariation {
                kind: kind_index(v.kind),
                weight: v.weight as f32,
                // `map` wendet die Umwandlung auf jedes Element an und
                // liefert wieder ein Array derselben Länge.
                params: v.params.map(|p| p as f32),
            }));
        self.xforms.push(GpuXForm {
            pre: affine(&t.pre),
            post: affine(t.post.as_ref().unwrap_or(&Affine::IDENTITY)),
            has_post: u32::from(t.post.is_some()),
            color: t.color as f32,
            color_speed: t.color_speed as f32,
            opacity: t.opacity as f32,
            var_start,
            var_count: t.variations.len() as u32,
        });
    }

    /// Parameter für einen Dispatch.
    pub fn params(
        &self,
        scene: &Scene,
        geometry: &Geometry,
        seed: u64,
        band_rows: u32,
        round: Round,
    ) -> Params {
        let cam = CameraMap::new(scene, geometry);
        Params {
            hist_width: cam.width as u32,
            hist_height: cam.height as u32,
            xform_count: self.xform_count,
            has_final: u32::from(self.has_final),
            palette_len: self.palette.len() as u32,
            iterations_per_thread: round.iterations_per_thread,
            // Beide Hälften des 64-Bit-Seeds sollen zählen.
            seed: (seed ^ (seed >> 32)) as u32,
            first_batch: u32::from(round.first),
            center: [cam.center.x as f32, cam.center.y as f32],
            cos_sin: [cam.cos as f32, cam.sin as f32],
            corner: [cam.corner.x as f32, cam.corner.y as f32],
            cells_per_unit: cam.cells_per_unit as f32,
            extra_threads: round.extra_threads,
            band_rows,
            _pad: [0; 3],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> Scene {
        let text = include_str!("../../flame-core/tests/reference/symmetrie.flame");
        flame_core::import::flam3::parse_flam3(text)
            .unwrap()
            .remove(0)
            .scene
    }

    #[test]
    fn struct_sizes_match_the_shader() {
        // Diese Größen ergeben sich aus den WGSL-Regeln; stimmen sie nicht,
        // liest der Shader Unsinn.
        assert_eq!(std::mem::size_of::<Params>(), 80);
        assert_eq!(std::mem::size_of::<GpuXForm>(), 72);
        assert_eq!(std::mem::size_of::<GpuVariation>(), 40);
        assert_eq!(std::mem::size_of::<ThreadState>(), 48);
    }

    #[test]
    fn symmetry_and_final_are_appended() {
        let s = scene();
        let b = SceneBuffers::new(&s);
        // 3 eigene + 4 Drehungen (Symmetrie 5) + Final Transform.
        assert_eq!(b.xform_count, 7);
        assert!(b.has_final);
        assert_eq!(b.xforms.len(), 8);
        let n = b.xform_count as usize;
        assert_eq!(b.selector.len(), (n + 1) * n);
        // Xaos: Nach Transformation 1 ist Transformation 1 verboten (chaos="1 0 1"),
        // ihr kumuliertes Gewicht steigt also nicht.
        let row = &b.selector[2 * n..3 * n];
        assert_eq!(row[1], row[0]);
    }

    #[test]
    fn variations_point_into_the_shared_list() {
        let b = SceneBuffers::new(&scene());
        let last = b.xforms.last().unwrap();
        assert_eq!(
            (last.var_start + last.var_count) as usize,
            b.variations.len()
        );
        assert_eq!(b.xforms[0].var_start, 0);
        assert_eq!(b.xforms[1].var_start, b.xforms[0].var_count);
    }
}
