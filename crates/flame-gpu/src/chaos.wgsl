// Chaos Game auf der GPU (WGSL).
//
// Jeder GPU-Thread ist eine eigene Iterationskette, genau wie ein Worker im
// CPU-Renderer, nur dass es hier zehntausende gleichzeitig sind. Ein Thread
// rechnet pro Aufruf (Dispatch) `iterations_per_thread` Schritte und merkt
// sich seinen Zustand (Punkt, Farbe, Zufallsgenerator) für den nächsten.
//
// Treffer landen per `atomicAdd` in einem u32-Histogramm. Atomics sind nötig,
// weil viele Threads gleichzeitig dieselbe Zelle treffen können. Weil es auf
// der GPU kein atomares Addieren von Fließkommazahlen gibt, werden die Werte
// als Festkommazahl gespeichert: Wert · FIXED_SCALE, gerundet. Der zweite
// Einstiegspunkt `flush` addiert das u32-Histogramm danach in ein
// f32-Histogramm und setzt es auf 0 zurück, bevor es überlaufen kann.
//
// Die Formeln entsprechen dem CPU-Renderer in flame-core/src/render.rs und
// variation.rs, nur mit f32 statt f64.

// ---------------------------------------------------------------------------
// Datenstrukturen. Reihenfolge und Größe der Felder müssen exakt zu den
// `#[repr(C)]`-Structs in buffers.rs passen.
// ---------------------------------------------------------------------------

struct Params {
    hist_width: u32,
    hist_height: u32,
    // Anzahl Transformationen inklusive Symmetrie, ohne Final Transform.
    xform_count: u32,
    // 1, wenn der letzte Eintrag in `xforms` ein Final Transform ist.
    has_final: u32,
    palette_len: u32,
    iterations_per_thread: u32,
    seed: u32,
    // 1 beim ersten Dispatch: Threads starten ihre Kette neu.
    first_batch: u32,
    // Kamera (siehe CameraMap im CPU-Renderer).
    center: vec2<f32>,
    cos_sin: vec2<f32>,
    corner: vec2<f32>,
    cells_per_unit: f32,
    // Die ersten `extra_threads` Threads rechnen einen Schritt mehr, damit
    // die Gesamtzahl der Iterationen genau stimmt.
    extra_threads: u32,
    // Histogramm-Zeilen pro Band (siehe unten), und Füllwerte auf 80 Byte.
    band_rows: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct XForm {
    // Affine Abbildung vor den Variationen: x' = a x + b y + c, y' = d x + e y + f
    pre_a: f32, pre_b: f32, pre_c: f32, pre_d: f32, pre_e: f32, pre_f: f32,
    post_a: f32, post_b: f32, post_c: f32, post_d: f32, post_e: f32, post_f: f32,
    has_post: u32,
    color: f32,
    color_speed: f32,
    opacity: f32,
    // Bereich in `variations`, der zu dieser Transformation gehört.
    var_start: u32,
    var_count: u32,
}

struct Variation {
    kind: u32,
    weight: f32,
}

struct ThreadState {
    pos: vec2<f32>,
    color: f32,
    // Zuletzt angewendete Transformation, NO_XFORM am Kettenanfang.
    last: u32,
    rng: vec4<u32>,
    // Wie viele Schritte noch nicht gezeichnet werden (Einschwingen).
    fuse: u32,
    // Auffüllen auf 48 Byte. Bewusst drei einzelne u32 statt vec3<u32>:
    // Ein vec3 wird auf 16 Byte ausgerichtet und würde das Struct auf 64 Byte
    // aufblähen, dann passte es nicht mehr zum Rust-Gegenstück.
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> xforms: array<XForm>;
@group(0) @binding(2) var<storage, read> variations: array<Variation>;
// Kumulierte Gewichte: Zeile 0 ohne Vorgänger, Zeile i + 1 nach Transformation i.
@group(0) @binding(3) var<storage, read> selector: array<f32>;
@group(0) @binding(4) var<storage, read> palette: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> states: array<ThreadState>;
// Das Histogramm ist nach Bildzeilen in bis zu vier Bänder geteilt, jedes
// in eigenen Puffern. Grund: Ein einzelner Puffer darf nicht beliebig groß
// sein (oft höchstens 2 oder 4 GB), ein A2-Druck braucht aber mehr.
// Band k enthält die Zeilen k · band_rows bis (k + 1) · band_rows - 1.
// Nicht benutzte Bänder sind winzige Platzhalter-Puffer.
//
// hist: 4 Werte je Zelle (R, G, B, Treffer), jeweils · FIXED_SCALE.
@group(0) @binding(6) var<storage, read_write> hist0: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> hist1: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> hist2: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> hist3: array<atomic<u32>>;
// accum: dasselbe als f32, wird von `flush` aufsummiert.
@group(0) @binding(10) var<storage, read_write> accum0: array<f32>;
@group(0) @binding(11) var<storage, read_write> accum1: array<f32>;
@group(0) @binding(12) var<storage, read_write> accum2: array<f32>;
@group(0) @binding(13) var<storage, read_write> accum3: array<f32>;
// stats[0]: größter u32-Wert, den `flush` gesehen hat. Daraus berechnet die
// Rust-Seite, wie lange sie bis zum nächsten `flush` warten darf.
@group(0) @binding(14) var<storage, read_write> stats: array<atomic<u32>>;

// Für `flush`: Maximum innerhalb einer Arbeitsgruppe. `var<workgroup>` teilen
// sich alle Threads einer Gruppe; das ist viel schneller als wenn alle
// Threads auf dieselbe Stelle im globalen Speicher zugreifen.
var<workgroup> group_max: atomic<u32>;

const FIXED_SCALE: f32 = 256.0;
const FUSE: u32 = 20u;
const NO_XFORM: u32 = 0xffffffffu;
const EPS: f32 = 1e-12;
const PI: f32 = 3.14159265358979;
// Etwa die Wurzel aus dem ESCAPE_RADIUS_SQR des CPU-Renderers, passend zu f32.
const ESCAPE: f32 = 1e10;

// Variationen, Nummern wie `kind_index` in buffers.rs.
const LINEAR: u32 = 0u;
const SINUSOIDAL: u32 = 1u;
const SPHERICAL: u32 = 2u;
const SWIRL: u32 = 3u;
const HORSESHOE: u32 = 4u;
const POLAR: u32 = 5u;

// ---------------------------------------------------------------------------
// Zufallszahlen: xoshiro128**, die 32-Bit-Schwester des CPU-Generators.
// `ptr<function, ...>` ist ein Zeiger auf eine lokale Variable; so kann die
// Funktion den Zustand verändern (wie `&mut` in Rust).
// ---------------------------------------------------------------------------

fn rotl(x: u32, k: u32) -> u32 {
    return (x << k) | (x >> (32u - k));
}

fn next_u32(s: ptr<function, vec4<u32>>) -> u32 {
    let result = rotl((*s).y * 5u, 7u) * 9u;
    let t = (*s).y << 9u;
    (*s).z ^= (*s).x;
    (*s).w ^= (*s).y;
    (*s).y ^= (*s).z;
    (*s).x ^= (*s).w;
    (*s).z ^= t;
    (*s).w = rotl((*s).w, 11u);
    return result;
}

// Gleichverteilt in [0, 1): die oberen 24 Bit, so viel Mantisse hat ein f32.
fn next_f32(s: ptr<function, vec4<u32>>) -> f32 {
    return f32(next_u32(s) >> 8u) * (1.0 / 16777216.0);
}

fn next_signed(s: ptr<function, vec4<u32>>) -> f32 {
    return 2.0 * next_f32(s) - 1.0;
}

// Mischt Bits gründlich durch (PCG-Hash). Erzeugt aus Seed und Thread-Nummer
// einen guten Startzustand, auch wenn sich die Eingaben nur um 1 unterscheiden.
fn hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// ---------------------------------------------------------------------------
// Transformationen
// ---------------------------------------------------------------------------

fn apply_variation(v: Variation, p: vec2<f32>) -> vec2<f32> {
    let x = p.x;
    let y = p.y;
    switch v.kind {
        case SINUSOIDAL: {
            return vec2(sin(x), sin(y));
        }
        case SPHERICAL: {
            return p / (dot(p, p) + EPS);
        }
        case SWIRL: {
            let r2 = dot(p, p);
            let s = sin(r2);
            let c = cos(r2);
            return vec2(x * s - y * c, x * c + y * s);
        }
        case HORSESHOE: {
            let r = length(p) + EPS;
            return vec2((x - y) * (x + y) / r, 2.0 * x * y / r);
        }
        case POLAR: {
            // Wie flam3: θ = atan2(x, y), nicht atan2(y, x).
            return vec2(atan2(x, y) / PI, length(p) - 1.0);
        }
        default: {
            // LINEAR
            return p;
        }
    }
}

fn apply_xform(t: XForm, p: vec2<f32>) -> vec2<f32> {
    let q = vec2(
        t.pre_a * p.x + t.pre_b * p.y + t.pre_c,
        t.pre_d * p.x + t.pre_e * p.y + t.pre_f,
    );
    var sum = vec2(0.0);
    for (var i = 0u; i < t.var_count; i++) {
        let v = variations[t.var_start + i];
        sum += apply_variation(v, q) * v.weight;
    }
    if t.has_post == 1u {
        return vec2(
            t.post_a * sum.x + t.post_b * sum.y + t.post_c,
            t.post_d * sum.x + t.post_e * sum.y + t.post_f,
        );
    }
    return sum;
}

// Wählt die nächste Transformation nach (Xaos-)Gewicht. Für die paar
// Transformationen einer Szene ist lineares Suchen schnell genug.
fn pick(last: u32, rng: ptr<function, vec4<u32>>) -> u32 {
    let n = params.xform_count;
    var row = 0u;
    if last != NO_XFORM {
        row = last + 1u;
    }
    let base = row * n;
    let r = next_f32(rng) * selector[base + n - 1u];
    for (var i = 0u; i < n - 1u; i++) {
        if selector[base + i] > r {
            return i;
        }
    }
    return n - 1u;
}

fn is_bad(p: vec2<f32>) -> bool {
    // NaN ist die einzige Zahl, die ungleich sich selbst ist.
    return p.x != p.x || p.y != p.y || abs(p.x) > ESCAPE || abs(p.y) > ESCAPE;
}

// Welt → Histogramm-Zelle als (Spalte, Zeile); NO_CELL, wenn außerhalb.
const NO_CELL: vec2<u32> = vec2(0xffffffffu, 0xffffffffu);

fn cell_of(p: vec2<f32>) -> vec2<u32> {
    let d = p - params.center;
    let c = params.cos_sin.x;
    let s = params.cos_sin.y;
    let rotated = vec2(d.x * c - d.y * s, d.x * s + d.y * c) + params.center;
    let cell = floor((rotated - params.corner) * params.cells_per_unit);
    if cell.x < 0.0 || cell.y < 0.0
        || cell.x >= f32(params.hist_width) || cell.y >= f32(params.hist_height) {
        return NO_CELL;
    }
    return vec2<u32>(cell);
}

fn fixed(value: f32) -> u32 {
    return u32(value * FIXED_SCALE + 0.5);
}

// Addiert einen Treffer (Farbe schon mit Deckkraft gewichtet) in das Band,
// zu dem die Zeile gehört. WGSL kann Puffer nicht in ein Array stecken und
// per Index wählen, deshalb das `switch` mit je einem Fall pro Band.
fn plot(cell: vec2<u32>, rgb: vec3<f32>, opacity: f32) {
    let band = cell.y / params.band_rows;
    let row = cell.y - band * params.band_rows;
    let i = (row * params.hist_width + cell.x) * 4u;
    let v = vec4(fixed(rgb.r), fixed(rgb.g), fixed(rgb.b), fixed(opacity));
    switch band {
        case 0u: {
            atomicAdd(&hist0[i], v.x);
            atomicAdd(&hist0[i + 1u], v.y);
            atomicAdd(&hist0[i + 2u], v.z);
            atomicAdd(&hist0[i + 3u], v.w);
        }
        case 1u: {
            atomicAdd(&hist1[i], v.x);
            atomicAdd(&hist1[i + 1u], v.y);
            atomicAdd(&hist1[i + 2u], v.z);
            atomicAdd(&hist1[i + 3u], v.w);
        }
        case 2u: {
            atomicAdd(&hist2[i], v.x);
            atomicAdd(&hist2[i + 1u], v.y);
            atomicAdd(&hist2[i + 2u], v.z);
            atomicAdd(&hist2[i + 3u], v.w);
        }
        default: {
            atomicAdd(&hist3[i], v.x);
            atomicAdd(&hist3[i + 1u], v.y);
            atomicAdd(&hist3[i + 2u], v.z);
            atomicAdd(&hist3[i + 3u], v.w);
        }
    }
}

// ---------------------------------------------------------------------------
// Einstiegspunkte
// ---------------------------------------------------------------------------

// 64 Threads pro Arbeitsgruppe; die Rust-Seite startet so viele Gruppen,
// dass es `states` Threads gibt.
@compute @workgroup_size(64)
fn chaos(@builtin(global_invocation_id) id: vec3<u32>) {
    let thread = id.x;
    if thread >= arrayLength(&states) {
        return;
    }

    // In lokale Variablen kopieren: schneller als ständig in den Puffer.
    var st = states[thread];
    var rng = st.rng;

    if params.first_batch == 1u {
        rng = vec4(
            hash(params.seed ^ hash(thread * 4u)),
            hash(params.seed ^ hash(thread * 4u + 1u)),
            hash(params.seed ^ hash(thread * 4u + 2u)),
            hash(params.seed ^ hash(thread * 4u + 3u)) | 1u, // nie alles 0
        );
        st.pos = vec2(next_signed(&rng), next_signed(&rng));
        st.color = next_f32(&rng);
        st.last = NO_XFORM;
        st.fuse = 0u;
        // Einschwingen zusätzlich zu den gezählten Iterationen, wie auf der
        // CPU. Sonst fehlten bei kleinen Bildern spürbar viele Treffer.
        for (var k = 0u; k < FUSE; k++) {
            let i = pick(st.last, &rng);
            let t = xforms[i];
            st.pos = apply_xform(t, st.pos);
            st.color = mix(st.color, t.color, t.color_speed);
            st.last = i;
            if is_bad(st.pos) {
                st.pos = vec2(next_signed(&rng), next_signed(&rng));
                st.last = NO_XFORM;
            }
        }
    }

    var iterations = params.iterations_per_thread;
    if thread < params.extra_threads {
        iterations += 1u;
    }
    for (var it = 0u; it < iterations; it++) {
        let i = pick(st.last, &rng);
        let t = xforms[i];
        st.pos = apply_xform(t, st.pos);
        st.color = mix(st.color, t.color, t.color_speed);
        st.last = i;

        if is_bad(st.pos) {
            // Entlaufen: neu starten und die nächsten Schritte nicht zeichnen.
            st.pos = vec2(next_signed(&rng), next_signed(&rng));
            st.last = NO_XFORM;
            st.fuse = FUSE;
            continue;
        }
        if st.fuse > 0u {
            st.fuse -= 1u;
            continue;
        }
        if t.opacity <= 0.0 {
            continue;
        }

        // Der Final Transform wirkt nur auf die Ausgabe, nicht auf die Kette.
        var p = st.pos;
        var color = st.color;
        var opacity = t.opacity;
        if params.has_final == 1u {
            let f = xforms[params.xform_count];
            p = apply_xform(f, p);
            color = mix(color, f.color, f.color_speed);
            opacity *= f.opacity;
        }

        let cell = cell_of(p);
        if cell.x == NO_CELL.x {
            continue;
        }
        let pi = min(u32(clamp(color, 0.0, 1.0) * f32(params.palette_len)), params.palette_len - 1u);
        plot(cell, palette[pi].rgb * opacity, opacity);
    }

    st.rng = rng;
    states[thread] = st;
}

// Liest einen Wert aus dem passenden Band und setzt ihn dort auf 0.
fn take(band: u32, j: u32) -> u32 {
    switch band {
        case 0u: { return atomicExchange(&hist0[j], 0u); }
        case 1u: { return atomicExchange(&hist1[j], 0u); }
        case 2u: { return atomicExchange(&hist2[j], 0u); }
        default: { return atomicExchange(&hist3[j], 0u); }
    }
}

fn add_accum(band: u32, j: u32, value: f32) {
    switch band {
        case 0u: { accum0[j] += value; }
        case 1u: { accum1[j] += value; }
        case 2u: { accum2[j] += value; }
        default: { accum3[j] += value; }
    }
}

// Überträgt das u32-Histogramm in das f32-Histogramm und leert es.
// Ein Thread je Wert über alle Bänder hinweg; zweidimensional gestartet,
// weil eine Dimension höchstens 65 535 Arbeitsgruppen haben darf.
@compute @workgroup_size(256)
fn flush(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let i = id.x + id.y * groups.x * 256u;
    let values_per_band = params.band_rows * params.hist_width * 4u;
    var v = 0u;
    if i < params.hist_height * params.hist_width * 4u {
        let band = i / values_per_band;
        let j = i - band * values_per_band;
        v = take(band, j);
        // Leere Werte nicht schreiben: spart bei großen Bildern viel Bandbreite.
        if v != 0u {
            add_accum(band, j, f32(v) / FIXED_SCALE);
        }
    }

    // Maximum bestimmen: erst in der Gruppe, dann ein Thread pro Gruppe global.
    // `workgroupBarrier` wartet, bis alle Threads der Gruppe hier angekommen
    // sind; deshalb darf vorher kein Thread mit `return` aussteigen.
    if local == 0u {
        atomicStore(&group_max, 0u);
    }
    workgroupBarrier();
    atomicMax(&group_max, v);
    workgroupBarrier();
    if local == 0u {
        atomicMax(&stats[0], atomicLoad(&group_max));
    }
}
