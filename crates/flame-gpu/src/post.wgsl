// Nachbearbeitung auf der GPU: Dichteschätzung und Tone Mapping (WGSL).
//
// Gegenstück zu flame-core/src/density.rs und tonemap.rs, nur mit f32 statt
// f64. Zwei Einstiegspunkte:
//
// 1. `density`: log-skaliert jede Histogrammzelle und verteilt sie mit einem
//    Gauß-Kern auf ihre Nachbarn („scatter“). Ergebnis in `out0`…`out3`.
// 2. `tonemap`: fasst je os × os Zellen mit dem Rekonstruktionsfilter zu
//    einem Pixel zusammen, wendet Gamma und Vibrancy an und schreibt das
//    fertige Bild als 16-Bit-Werte.
//
// Das Knifflige an der Dichteschätzung auf der GPU: Beim Verteilen schreiben
// viele Zellen in dieselben Nachbarn. Für f32 gibt es kein `atomicAdd`. Die
// Lösung (wie in Fractorium): Das Histogramm wird in Kacheln geteilt, und
// ein Thread bearbeitet eine ganze Kachel. Die Kacheln werden schachbrettartig
// in vier Durchgängen gestartet (Farbe 0,0 / 1,0 / 0,1 / 1,1). Zwischen zwei
// gleichfarbigen Kacheln liegt immer eine andere Kachel; ist eine Kachel
// mindestens doppelt so breit wie der größte Kernradius, überschneiden sich
// die Bereiche, in die zwei gleichzeitig laufende Threads schreiben, nie.
// So geht es ohne Atomics, und das Ergebnis ist bei jedem Lauf bitgleich.

// Muss zu `PostParams` in post.rs passen: nur u32/f32, 112 Byte.
struct PostParams {
    hist_width: u32,
    hist_height: u32,
    band_rows: u32,
    kernel_count: u32,
    // Nachbarschaft für die Dichte: (2·ss + 1)² Zellen, ss = os / 2.
    ss: u32,
    // Ausgleich für gerades os, siehe `neighbourhood_hits`.
    even_factor: f32,
    curve: f32,
    k1: f32,
    k2: f32,
    // Kantenlänge einer Kachel in Zellen und Anzahl Kacheln.
    tile: u32,
    tiles_x: u32,
    tiles_y: u32,
    // Welche Schachbrettfarbe gerade läuft, und ab welcher Kachelzeile.
    color_x: u32,
    color_y: u32,
    tile_row0: u32,
    _pad0: u32,
    // Bildgröße in Pixeln und Rekonstruktionsfilter.
    width: u32,
    height: u32,
    filter_size: u32,
    filter_offset: u32,
    os: u32,
    gamma_inv: f32,
    threshold: f32,
    vibrancy: f32,
    background: vec3<f32>,
    _pad1: f32,
}

// Ein Kern der Dichteschätzung: (2·half + 1)² Gewichte ab `start` in `coefs`.
struct Kernel {
    start: u32,
    half: u32,
}

@group(0) @binding(0) var<uniform> params: PostParams;
@group(0) @binding(1) var<storage, read> kernels: array<Kernel>;
@group(0) @binding(2) var<storage, read> coefs: array<f32>;
@group(0) @binding(3) var<storage, read> spatial: array<f32>;
// Das f32-Histogramm aus dem Chaos Game, in Bändern wie dort. Hier als
// vec4 gelesen: dieselben Bytes, nur je Zelle (R, G, B, Treffer) am Stück.
@group(0) @binding(4) var<storage, read> accum0: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> accum1: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> accum2: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> accum3: array<vec4<f32>>;
// Ergebnis der Dichteschätzung. Das sind die Puffer, in denen das Chaos Game
// seine u32-Werte gesammelt hat: Nach dem letzten `flush` sind sie leer
// (alles 0) und werden nicht mehr gebraucht. So spart man ein drittes
// Histogramm im Grafikspeicher.
@group(0) @binding(8) var<storage, read_write> out0: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> out1: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> out2: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> out3: array<vec4<f32>>;
// Fertiges Bild: je Pixel zwei u32 = vier 16-Bit-Werte (R, G, B, unbenutzt).
@group(0) @binding(12) var<storage, read_write> image: array<vec2<u32>>;

const DE_THRESH: f32 = 100.0;

// Band und Index innerhalb des Bandes für die Zelle (x, y).
fn slot(x: u32, y: u32) -> vec2<u32> {
    let band = y / params.band_rows;
    let row = y - band * params.band_rows;
    return vec2(band, row * params.hist_width + x);
}

// WGSL kann (ohne Erweiterung) keine Zeiger auf Speicherpuffer an Funktionen
// übergeben. Deshalb wählt ein `switch` den Puffer des Bandes aus.
fn load_accum(x: u32, y: u32) -> vec4<f32> {
    let s = slot(x, y);
    switch s.x {
        case 0u: { return accum0[s.y]; }
        case 1u: { return accum1[s.y]; }
        case 2u: { return accum2[s.y]; }
        default: { return accum3[s.y]; }
    }
}

fn load_out(x: u32, y: u32) -> vec4<f32> {
    let s = slot(x, y);
    switch s.x {
        case 0u: { return out0[s.y]; }
        case 1u: { return out1[s.y]; }
        case 2u: { return out2[s.y]; }
        default: { return out3[s.y]; }
    }
}

// Ohne Atomics: sicher, weil nie zwei Threads gleichzeitig dieselbe Zelle
// beschreiben (siehe Kacheln oben).
fn add_out(x: u32, y: u32, v: vec4<f32>) {
    let s = slot(x, y);
    switch s.x {
        case 0u: { out0[s.y] += v; }
        case 1u: { out1[s.y] += v; }
        case 2u: { out2[s.y] += v; }
        default: { out3[s.y] += v; }
    }
}

// ln(1 + x), genau auch für sehr kleine x. `log(1.0 + x)` wäre bei
// x = 10⁻⁵ in f32 schon um etwa 1 % falsch, weil 1 + x gerundet wird. Der
// Trick: Man rechnet mit dem tatsächlich gerundeten u = 1 + x weiter und
// korrigiert mit x / (u - 1).
fn log1p(x: f32) -> f32 {
    let u = 1.0 + x;
    if u == 1.0 {
        return x;
    }
    return log(u) * x / (u - 1.0);
}

// Log-Skalierung einer Zelle, wie `LogScale::apply`.
fn log_scale(cell: vec4<f32>) -> vec4<f32> {
    let a = cell.w;
    let ls = params.k1 * log1p(a * params.k2) / a;
    return cell * ls;
}

// Treffer in der Umgebung, wie `neighbourhood_hits` im CPU-Renderer.
fn neighbourhood_hits(x: u32, y: u32) -> f32 {
    let ss = params.ss;
    // `select(a, b, bedingung)` ist WGSLs `bedingung ? b : a`.
    let x0 = select(0u, x - ss, x >= ss);
    let y0 = select(0u, y - ss, y >= ss);
    let x1 = min(x + ss, params.hist_width - 1u);
    let y1 = min(y + ss, params.hist_height - 1u);
    var sum = 0.0;
    for (var yy = y0; yy <= y1; yy++) {
        for (var xx = x0; xx <= x1; xx++) {
            sum += load_accum(xx, yy).w;
        }
    }
    return sum * params.even_factor;
}

// Wie `DensityKernels::index_for`.
fn kernel_index(density: f32) -> u32 {
    var i: u32;
    if density <= DE_THRESH {
        i = u32(max(ceil(density) - 1.0, 0.0));
    } else {
        i = u32(DE_THRESH) + u32(pow(density - DE_THRESH, params.curve));
    }
    return min(i, params.kernel_count - 1u);
}

// Verteilt `value` mit dem Kern `k` um die Zelle (x, y).
fn scatter(x: u32, y: u32, k: Kernel, value: vec4<f32>) {
    let half = i32(k.half);
    let side = 2 * half + 1;
    let w = i32(params.hist_width);
    let h = i32(params.hist_height);
    for (var dy = -half; dy <= half; dy++) {
        let ty = i32(y) + dy;
        if ty < 0 || ty >= h {
            continue;
        }
        for (var dx = -half; dx <= half; dx++) {
            let tx = i32(x) + dx;
            let coef = coefs[k.start + u32((dy + half) * side + dx + half)];
            if coef == 0.0 || tx < 0 || tx >= w {
                continue;
            }
            add_out(u32(tx), u32(ty), value * coef);
        }
    }
}

// Ein Thread je Kachel der aktuellen Schachbrettfarbe. id.x zählt die
// Kacheln dieser Farbe in einer Zeile, id.y die Zeilen ab `tile_row0`.
@compute @workgroup_size(8, 8)
fn density(@builtin(global_invocation_id) id: vec3<u32>) {
    let tx = 2u * id.x + params.color_x;
    let ty = 2u * (id.y + params.tile_row0) + params.color_y;
    if tx >= params.tiles_x || ty >= params.tiles_y {
        return;
    }
    let x0 = tx * params.tile;
    let y0 = ty * params.tile;
    let x1 = min(x0 + params.tile, params.hist_width);
    let y1 = min(y0 + params.tile, params.hist_height);
    for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
            let cell = load_accum(x, y);
            if cell.w <= 0.0 {
                continue;
            }
            let k = kernels[kernel_index(neighbourhood_hits(x, y))];
            scatter(x, y, k, log_scale(cell));
        }
    }
}

// Gamma auf die Dichte mit linearem Übergang, wie `calc_alpha`.
fn calc_alpha(density: f32) -> f32 {
    let g = params.gamma_inv;
    let linrange = params.threshold;
    if density <= 0.0 {
        return 0.0;
    }
    if density < linrange {
        let frac = density / linrange;
        let linear = density * pow(linrange, g) / linrange;
        return (1.0 - frac) * linear + frac * pow(density, g);
    }
    return pow(density, g);
}

// c^(1/gamma) für einen Farbkanal. `pow` ist in WGSL für 0 und negative
// Werte nicht festgelegt (manche Treiber liefern NaN), deshalb vorher prüfen.
fn gamma(c: f32) -> f32 {
    if c <= 0.0 {
        return 0.0;
    }
    return pow(c, params.gamma_inv);
}

// Ein Thread je Bildpixel: Rekonstruktionsfilter und `finish_pixel`.
@compute @workgroup_size(16, 16)
fn tonemap(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.width || id.y >= params.height {
        return;
    }
    let size = params.filter_size;
    let cx = params.filter_offset + id.x * params.os;
    let cy = params.filter_offset + id.y * params.os;
    var acc = vec4(0.0);
    for (var fy = 0u; fy < size; fy++) {
        for (var fx = 0u; fx < size; fx++) {
            acc += spatial[fy * size + fx] * load_out(cx + fx, cy + fy);
        }
    }

    let density = acc.w;
    var alpha = 0.0;
    var ls = 0.0;
    if density > 0.0 {
        let a = calc_alpha(density);
        alpha = clamp(a, 0.0, 1.0);
        ls = params.vibrancy * a / density;
    }
    let rgb = acc.rgb;
    let gamma_rgb = vec3(gamma(rgb.r), gamma(rgb.g), gamma(rgb.b));
    let v = ls * rgb + (1.0 - params.vibrancy) * gamma_rgb + (1.0 - alpha) * params.background;
    // pack2x16unorm: zwei Werte 0..1 → zwei 16-Bit-Zahlen in einem u32,
    // mit Begrenzen und Runden, genau wie der Export.
    image[id.y * params.width + id.x] = vec2(
        pack2x16unorm(v.rg),
        pack2x16unorm(vec2(v.b, 0.0)),
    );
}
