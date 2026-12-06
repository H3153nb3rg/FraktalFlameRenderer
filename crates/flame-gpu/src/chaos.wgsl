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
    // Eigene Parameter in der Reihenfolge von `Variation::params` in Rust.
    // Ein Array aus f32 statt vec4: Ein vec4 müsste auf 16 Byte ausgerichtet
    // werden, das Struct würde 48 statt 40 Byte groß.
    params: array<f32, 8>,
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
// Einschwingen beim allerersten Start eines Threads. Länger als FUSE, weil
// die GPU sehr viele kurze Ketten rechnet (64 Ki Threads): Bei kleinen
// Bildern macht ein Thread insgesamt oft nur einige Dutzend Schritte, und
// langsam einschwingende Szenen (z. B. mit `spiral`) zeichneten sonst einen
// Schleier aus Punkten, die noch gar nicht auf dem Fraktal liegen. Bei 64 Ki
// Threads kostet das 6,5 Mio. Schritte, bei großen Bildern nichts Spürbares.
const START_FUSE: u32 = 100u;
const NO_XFORM: u32 = 0xffffffffu;
const EPS: f32 = 1e-12;
// Das EPS aus flam3, wo es in die Formel eingeht (siehe variation.rs).
const FLAM3_EPS: f32 = 1e-10;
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
const HANDKERCHIEF: u32 = 6u;
const HEART: u32 = 7u;
const DISC: u32 = 8u;
const SPIRAL: u32 = 9u;
const HYPERBOLIC: u32 = 10u;
const DIAMOND: u32 = 11u;
const EX: u32 = 12u;
const BENT: u32 = 13u;
const FISHEYE: u32 = 14u;
const EXPONENTIAL: u32 = 15u;
const POWER: u32 = 16u;
const COSINE: u32 = 17u;
const EYEFISH: u32 = 18u;
const BUBBLE: u32 = 19u;
const CYLINDER: u32 = 20u;
const TANGENT: u32 = 21u;
const CROSS: u32 = 22u;
const JULIA: u32 = 23u;
const WAVES: u32 = 24u;
const POPCORN: u32 = 25u;
const RINGS: u32 = 26u;
const FAN: u32 = 27u;
const NOISE: u32 = 28u;
const BLUR: u32 = 29u;
const GAUSSIAN_BLUR: u32 = 30u;
const ARCH: u32 = 31u;
const SQUARE: u32 = 32u;
const RAYS: u32 = 33u;
const BLADE: u32 = 34u;
const SECANT2: u32 = 35u;
const TWINTRIAN: u32 = 36u;
const BLOB: u32 = 37u;
const PDJ: u32 = 38u;
const FAN2: u32 = 39u;
const RINGS2: u32 = 40u;
const PERSPECTIVE: u32 = 41u;
const JULIAN: u32 = 42u;
const JULIASCOPE: u32 = 43u;
const NGON: u32 = 44u;
const CURL: u32 = 45u;
const RECTANGLES: u32 = 46u;
const RADIAL_BLUR: u32 = 47u;
const PIE: u32 = 48u;
const DISC2: u32 = 49u;
const SUPER_SHAPE: u32 = 50u;
const FLOWER: u32 = 51u;
const CONIC: u32 = 52u;
const PARABOLA: u32 = 53u;
const BENT2: u32 = 54u;
const BIPOLAR: u32 = 55u;
const BOARDERS: u32 = 56u;
const BUTTERFLY: u32 = 57u;
const CELL: u32 = 58u;
const CPOW: u32 = 59u;
const CURVE: u32 = 60u;
const EDISC: u32 = 61u;
const ELLIPTIC: u32 = 62u;
const ESCHER: u32 = 63u;
const FOCI: u32 = 64u;
const LAZYSUSAN: u32 = 65u;
const LOONIE: u32 = 66u;
const WAVES2: u32 = 67u;
const PRE_BLUR: u32 = 68u;
const MODULUS: u32 = 69u;
const OSCILLOSCOPE: u32 = 70u;
const POLAR2: u32 = 71u;
const POPCORN2: u32 = 72u;
const SCRY: u32 = 73u;
const SEPARATION: u32 = 74u;
const SPLIT: u32 = 75u;
const SPLITS: u32 = 76u;
const STRIPES: u32 = 77u;
const WEDGE: u32 = 78u;
const WEDGE_JULIA: u32 = 79u;
const WEDGE_SPH: u32 = 80u;
const WHORL: u32 = 81u;
const EXP: u32 = 82u;
const LOG: u32 = 83u;
const SIN: u32 = 84u;
const COS: u32 = 85u;
const TAN: u32 = 86u;
const SEC: u32 = 87u;
const CSC: u32 = 88u;
const COT: u32 = 89u;
const SINH: u32 = 90u;
const COSH: u32 = 91u;
const TANH: u32 = 92u;
const SECH: u32 = 93u;
const CSCH: u32 = 94u;
const COTH: u32 = 95u;
const AUGER: u32 = 96u;
const FLUX: u32 = 97u;
const MOBIUS: u32 = 98u;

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

// Beitrag einer Variation, schon mit ihrem Gewicht multipliziert. Wie auf
// der CPU benutzen ein paar Variationen das Gewicht in der Formel; alle
// anderen rechnet `unweighted`.
//
// `rng` ist ein Zeiger (`ptr<function, …>`) auf den Zufallszustand des
// Threads: Jede gezogene Zahl muss ihn weiterschieben, eine Kopie reicht
// dafür nicht.
fn apply_variation(v: Variation, p: vec2<f32>, t: XForm, rng: ptr<function, vec4<u32>>) -> vec2<f32> {
    let x = p.x;
    let y = p.y;
    let w = v.weight;
    switch v.kind {
        case ARCH: {
            let a = next_f32(rng) * w * PI;
            let s = sin(a);
            return w * vec2(s, s * s / cos(a));
        }
        case RAYS: {
            let a = w * next_f32(rng) * PI;
            let r = w / (dot(p, p) + FLAM3_EPS);
            return (w * tan(a) * r) * vec2(cos(x), sin(y));
        }
        case BLADE: {
            let a = next_f32(rng) * w * length(p);
            let s = sin(a);
            let c = cos(a);
            return (w * x) * vec2(c + s, c - s);
        }
        case SECANT2: {
            let icr = 1.0 / cos(w * length(p));
            return w * vec2(x, select(icr - 1.0, icr + 1.0, icr < 0.0));
        }
        case TWINTRIAN: {
            let a = next_f32(rng) * w * length(p);
            let s = sin(a);
            // WGSL kennt kein log10 und keinen Test auf -∞. Untergrenze
            // 1e-30 statt flam3s „bei -∞ nimm -30“: dasselbe Ergebnis.
            let diff = log2(max(s * s, 1e-30)) * 0.30103 + cos(a);
            return (w * x) * vec2(diff, diff - s * PI);
        }
        case RADIAL_BLUR: {
            let spin = sin(v.params[0] * PI / 2.0);
            let zoom = cos(v.params[0] * PI / 2.0);
            let g = w * (next_f32(rng) + next_f32(rng) + next_f32(rng) + next_f32(rng) - 2.0);
            let a = atan2(y, x) + spin * g;
            return length(p) * vec2(cos(a), sin(a)) + (zoom * g - 1.0) * p;
        }
        case LAZYSUSAN: {
            let k = v.params;
            let q = vec2(x - k[3], y + k[4]);
            let r = length(q);
            let shift = vec2(k[3], -k[4]);
            if r < w {
                let a = atan2(q.y, q.x) + k[0] + k[2] * (w - r);
                return (w * r) * vec2(cos(a), sin(a)) + shift;
            }
            return (w * (1.0 + k[1] / r)) * q + shift;
        }
        case LOONIE: {
            let r2 = dot(p, p);
            let w2 = w * w;
            if r2 < w2 {
                return (w * sqrt(w2 / r2 - 1.0)) * p;
            }
            return w * p;
        }
        case PRE_BLUR: {
            // Verschiebt den Punkt schon vorher, siehe `apply_xform`.
            return vec2(0.0);
        }
        case SCRY: {
            let t = dot(p, p);
            return p / (sqrt(t) * (t + 1.0 / (w + FLAM3_EPS)) + EPS);
        }
        case WHORL: {
            let r = length(p);
            let twist = select(v.params[1], v.params[0], r < w);
            let a = atan2(y, x) + twist / (w - r);
            return (w * r) * vec2(cos(a), sin(a));
        }
        case FLUX: {
            let xpw = x + w;
            let xmw = x - w;
            let ratio = sqrt(y * y + xpw * xpw) / (sqrt(y * y + xmw * xmw) + EPS);
            let avgr = w * (2.0 + v.params[0]) * sqrt(ratio);
            let avga = (atan2(y, xmw) - atan2(y, xpw)) * 0.5;
            return avgr * vec2(cos(avga), sin(avga));
        }
        default: {
            // Eine Variable statt `if … { return }` mit zweitem `return`:
            // Der DirectX-Compiler (FXC) hält Letzteres sonst für einen Weg
            // ohne Rückgabewert und bricht ab.
            var q: vec2<f32>;
            if v.kind >= MODULUS {
                q = unweighted_rest(v, p, rng);
            } else {
                q = unweighted(v, p, t, rng);
            }
            return w * q;
        }
    }
}

fn unweighted(v: Variation, p: vec2<f32>, t: XForm, rng: ptr<function, vec4<u32>>) -> vec2<f32> {
    let x = p.x;
    let y = p.y;
    let k = v.params;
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
        // Die übrigen wie in flame-core/src/variation.rs, dort mit Erklärung.
        case HANDKERCHIEF: {
            let r = length(p);
            let t = atan2(x, y);
            return r * vec2(sin(t + r), cos(t - r));
        }
        case HEART: {
            let r = length(p);
            let t = atan2(x, y) * r;
            return r * vec2(sin(t), -cos(t));
        }
        case DISC: {
            let r = length(p);
            return (atan2(x, y) / PI) * vec2(sin(PI * r), cos(PI * r));
        }
        case SPIRAL: {
            let r = length(p) + EPS;
            return vec2(y / r + sin(r), x / r - cos(r)) / r;
        }
        case HYPERBOLIC: {
            let r = length(p) + EPS;
            return vec2(x / (r * r), y);
        }
        case DIAMOND: {
            let r = length(p) + EPS;
            return vec2(x / r * cos(r), y / r * sin(r));
        }
        case EX: {
            let r = length(p);
            let t = atan2(x, y);
            let n0 = sin(t + r);
            let n1 = cos(t - r);
            let m0 = n0 * n0 * n0 * r;
            let m1 = n1 * n1 * n1 * r;
            return vec2(m0 + m1, m0 - m1);
        }
        case BENT: {
            // `select(sonst, dann, bedingung)` ist das `if` für Werte.
            return vec2(select(x, 2.0 * x, x < 0.0), select(y, 0.5 * y, y < 0.0));
        }
        case FISHEYE: {
            let r = 2.0 / (length(p) + 1.0);
            return r * vec2(y, x);
        }
        case EXPONENTIAL: {
            let d = exp(x - 1.0);
            return d * vec2(cos(PI * y), sin(PI * y));
        }
        case POWER: {
            let r = length(p) + EPS;
            return pow(r, x / r) * vec2(y / r, x / r);
        }
        case COSINE: {
            return vec2(cos(PI * x) * cosh(y), -sin(PI * x) * sinh(y));
        }
        case EYEFISH: {
            return p * (2.0 / (length(p) + 1.0));
        }
        case BUBBLE: {
            return p * (4.0 / (dot(p, p) + 4.0));
        }
        case CYLINDER: {
            return vec2(sin(x), y);
        }
        case TANGENT: {
            return vec2(sin(x) / cos(y), tan(y));
        }
        case CROSS: {
            let s = x * x - y * y;
            return p * sqrt(1.0 / (s * s + EPS));
        }
        case JULIA: {
            var a = 0.5 * atan2(x, y);
            if (next_u32(rng) & 1u) == 1u {
                a += PI;
            }
            return sqrt(length(p)) * vec2(cos(a), sin(a));
        }
        case WAVES: {
            let dx2 = 1.0 / (t.pre_c * t.pre_c + FLAM3_EPS);
            let dy2 = 1.0 / (t.pre_f * t.pre_f + FLAM3_EPS);
            return vec2(x + t.pre_b * sin(y * dx2), y + t.pre_e * sin(x * dy2));
        }
        case POPCORN: {
            return vec2(x + t.pre_c * sin(tan(3.0 * y)), y + t.pre_f * sin(tan(3.0 * x)));
        }
        case RINGS: {
            // `%` auf f32 rechnet in WGSL wie `fmod` in C (Vorzeichen links).
            let r = length(p) + EPS;
            let dx = t.pre_c * t.pre_c + FLAM3_EPS;
            let nr = (r + dx) % (2.0 * dx) - dx + r * (1.0 - dx);
            return (nr / r) * vec2(y, x);
        }
        case FAN: {
            let dx = PI * (t.pre_c * t.pre_c + FLAM3_EPS);
            let half = 0.5 * dx;
            var a = atan2(x, y);
            a += select(half, -half, (a + t.pre_f) % dx > half);
            return length(p) * vec2(cos(a), sin(a));
        }
        case NOISE: {
            let a = 2.0 * PI * next_f32(rng);
            return next_f32(rng) * vec2(x * cos(a), y * sin(a));
        }
        case BLUR: {
            let a = 2.0 * PI * next_f32(rng);
            return next_f32(rng) * vec2(cos(a), sin(a));
        }
        case GAUSSIAN_BLUR: {
            let a = 2.0 * PI * next_f32(rng);
            let r = next_f32(rng) + next_f32(rng) + next_f32(rng) + next_f32(rng) - 2.0;
            return r * vec2(cos(a), sin(a));
        }
        case SQUARE: {
            let sx = next_f32(rng) - 0.5;
            return vec2(sx, next_f32(rng) - 0.5);
        }
        // Mit eigenen Parametern, k[0] … k[3] wie in variation.rs benannt.
        case BLOB: {
            let low = k[0];
            let high = k[1];
            return p * (low + (high - low) * (0.5 + 0.5 * sin(k[2] * atan2(x, y))));
        }
        case PDJ: {
            return vec2(sin(k[0] * y) - cos(k[1] * x), sin(k[2] * x) - cos(k[3] * y));
        }
        case FAN2: {
            let dx = PI * (k[0] * k[0] + FLAM3_EPS);
            let half = 0.5 * dx;
            var a = atan2(x, y);
            a += select(half, -half, (a + k[1]) % dx > half);
            return length(p) * vec2(sin(a), cos(a));
        }
        case RINGS2: {
            let r = length(p) + EPS;
            let dx = k[0] * k[0] + FLAM3_EPS;
            let nr = r - 2.0 * dx * trunc((r + dx) / (2.0 * dx)) + r * (1.0 - dx);
            return (nr / r) * p;
        }
        case PERSPECTIVE: {
            let ang = k[0] * PI / 2.0;
            let dist = k[1];
            let t = 1.0 / (dist - y * sin(ang));
            return vec2(dist * x * t, dist * cos(ang) * y * t);
        }
        case JULIAN, JULIASCOPE: {
            let n = whole_power(k[0]);
            let root = trunc(abs(n) * next_f32(rng));
            var theta = atan2(y, x);
            if v.kind == JULIASCOPE && root % 2.0 != 0.0 {
                theta = -theta;
            }
            let a = (theta + 2.0 * PI * root) / n;
            // pow ist in WGSL für Basis 0 nicht festgelegt, daher max.
            return pow(max(dot(p, p), 1e-30), k[1] / n / 2.0) * vec2(cos(a), sin(a));
        }
        case NGON: {
            let r_factor = pow(max(dot(p, p), 1e-30), k[1] / 2.0);
            let b = 2.0 * PI / k[0];
            let theta = atan2(y, x);
            var phi = theta - b * floor(theta / b);
            if phi > b / 2.0 {
                phi -= b;
            }
            let amp = k[3] * (1.0 / (cos(phi) + FLAM3_EPS) - 1.0) + k[2];
            return p * (amp / (r_factor + FLAM3_EPS));
        }
        case CURL: {
            let re = 1.0 + k[0] * x + k[1] * (x * x - y * y);
            let im = k[0] * y + 2.0 * k[1] * x * y;
            return vec2(x * re + y * im, y * re - x * im) / (re * re + im * im);
        }
        case RECTANGLES: {
            let fx = (2.0 * floor(x / k[0]) + 1.0) * k[0] - x;
            let fy = (2.0 * floor(y / k[1]) + 1.0) * k[1] - y;
            return vec2(select(fx, x, k[0] == 0.0), select(fy, y, k[1] == 0.0));
        }
        case PIE: {
            let slice = trunc(next_f32(rng) * k[0] + 0.5);
            let a = k[1] + 2.0 * PI * (slice + next_f32(rng) * k[2]) / k[0];
            return next_f32(rng) * vec2(cos(a), sin(a));
        }
        case DISC2: {
            var sin_add = sin(k[1]);
            var cos_add = cos(k[1]) - 1.0;
            var f = 1.0;
            if k[1] > 2.0 * PI {
                f = 1.0 + k[1] - 2.0 * PI;
            } else if k[1] < -2.0 * PI {
                f = 1.0 + k[1] + 2.0 * PI;
            }
            sin_add *= f;
            cos_add *= f;
            let tt = k[0] * PI * (x + y);
            return (atan2(x, y) / PI) * vec2(sin(tt) + cos_add, cos(tt) + sin_add);
        }
        case SUPER_SHAPE: {
            let r = length(p);
            let theta = k[1] / 4.0 * atan2(y, x) + PI / 4.0;
            // pow ist für Basis 0 nicht festgelegt, daher max.
            let s = pow(max(abs(cos(theta)), 1e-30), k[3]) + pow(max(abs(sin(theta)), 1e-30), k[4]);
            let random = next_f32(rng);
            return p * (((k[0] * random + (1.0 - k[0]) * r) - k[5]) * pow(s, -1.0 / k[2]) / r);
        }
        case FLOWER: {
            let theta = atan2(y, x);
            return p * ((next_f32(rng) - k[1]) * cos(k[0] * theta) / length(p));
        }
        case CONIC: {
            let r = length(p);
            return p * ((next_f32(rng) - k[1]) * k[0] / (1.0 + k[0] * x / r) / r);
        }
        case PARABOLA: {
            let r = length(p);
            let s = sin(r);
            let px = k[0] * s * s * next_f32(rng);
            return vec2(px, k[1] * cos(r) * next_f32(rng));
        }
        case BENT2: {
            return vec2(select(x, x * k[0], x < 0.0), select(y, y * k[1], y < 0.0));
        }
        case BIPOLAR: {
            let r2 = dot(p, p);
            let tt = r2 + 1.0;
            let x2 = 2.0 * x;
            let half = PI / 2.0;
            var ny = 0.5 * atan2(2.0 * y, r2 - 1.0) - half * k[0];
            if ny > half {
                ny = -half + (ny + half) % PI;
            } else if ny < -half {
                ny = half - (half - ny) % PI;
            }
            return vec2(0.25 * (2.0 / PI) * log((tt + x2) / (tt - x2)), (2.0 / PI) * ny);
        }
        case BOARDERS: {
            // WGSLs `round` rundet x,5 zur geraden Zahl, genau wie `rint`.
            let rp = round(p);
            let o = p - rp;
            let b = 0.5 * o + rp;
            if next_f32(rng) >= 0.75 {
                return b;
            }
            if abs(o.x) >= abs(o.y) {
                let s = select(-0.25, 0.25, o.x >= 0.0);
                return b + vec2(s, s * o.y / o.x);
            }
            let s = select(-0.25, 0.25, o.y >= 0.0);
            return b + vec2(s * o.x / o.y, s);
        }
        case BUTTERFLY: {
            let y2 = 2.0 * y;
            let r = 1.3029400317 * sqrt(abs(y * x) / (FLAM3_EPS + x * x + y2 * y2));
            return r * vec2(x, y2);
        }
        case CELL: {
            let size = k[0];
            let c = floor(p / size);
            let d = p - c * size;
            let n = select(-(2.0 * c + 1.0), 2.0 * c, c >= vec2(0.0));
            return vec2(d.x + n.x * size, -(d.y + n.y * size));
        }
        case CPOW: {
            let a = atan2(y, x);
            let lnr = 0.5 * log(dot(p, p));
            let vc = k[0] / k[2];
            let vd = k[1] / k[2];
            let ang = vc * a + vd * lnr + 2.0 * PI / k[2] * floor(k[2] * next_f32(rng));
            return exp(vc * lnr - vd * a) * vec2(cos(ang), sin(ang));
        }
        case CURVE: {
            let px = max(k[2] * k[2], 1e-20);
            let py = max(k[3] * k[3], 1e-20);
            return vec2(x + k[0] * exp(-y * y / px), y + k[1] * exp(-x * x / py));
        }
        case EDISC: {
            let tmp = dot(p, p) + 1.0;
            let tmp2 = 2.0 * x;
            let xmax = (sqrt(tmp + tmp2) + sqrt(tmp - tmp2)) * 0.5;
            let a1 = log(xmax + sqrt(max(xmax - 1.0, 0.0)));
            let a2 = -acos(clamp(x / xmax, -1.0, 1.0));
            let snv = select(sin(a1), -sin(a1), y > 0.0);
            return vec2(cosh(a2) * cos(a1), sinh(a2) * snv) / 11.57034632;
        }
        case ELLIPTIC: {
            let tmp = dot(p, p) + 1.0;
            let x2 = 2.0 * x;
            let xmax = 0.5 * (sqrt(tmp + x2) + sqrt(tmp - x2));
            let a = x / xmax;
            let b = sqrt(max(1.0 - a * a, 0.0));
            let ny = log(xmax + sqrt(max(xmax - 1.0, 0.0)));
            return (2.0 / PI) * vec2(atan2(a, b), select(-ny, ny, y > 0.0));
        }
        case ESCHER: {
            let a = atan2(y, x);
            let lnr = 0.5 * log(dot(p, p));
            let vc = 0.5 * (1.0 + cos(k[0]));
            let vd = 0.5 * sin(k[0]);
            let n = vc * a + vd * lnr;
            return exp(vc * lnr - vd * a) * vec2(cos(n), sin(n));
        }
        case FOCI: {
            let ex = exp(x) * 0.5;
            let enx = 0.25 / ex;
            return vec2(ex - enx, sin(y)) / (ex + enx - cos(y) + EPS);
        }
        case WAVES2: {
            return vec2(x + k[1] * sin(y * k[0]), y + k[3] * sin(x * k[2]));
        }
        default: {
            // LINEAR
            return p;
        }
    }
}

// Die dritte Runde aus flam3 (modulus bis mobius) in einer eigenen Funktion.
// Grund: lavapipe (Vulkan in Software, mit dem die Tests laufen) rechnet in
// einem `switch` mit mehr als etwa 75 Fällen die hinteren falsch. Zwei
// kleinere `switch` umgehen das.
fn unweighted_rest(v: Variation, p: vec2<f32>, rng: ptr<function, vec4<u32>>) -> vec2<f32> {
    let x = p.x;
    let y = p.y;
    let k = v.params;
    switch v.kind {
        case MODULUS: {
            return vec2(modulus(x, k[0]), modulus(y, k[1]));
        }
        case OSCILLOSCOPE: {
            let wave = cos(2.0 * PI * k[1] * x);
            let envelope = select(k[2] * exp(-abs(x) * k[3]), k[2], k[3] == 0.0);
            let tt = envelope * wave + k[0];
            return select(p, vec2(x, -y), abs(y) <= tt);
        }
        case POLAR2: {
            return vec2(atan2(x, y), 0.5 * log(dot(p, p) + EPS)) / PI;
        }
        case POPCORN2: {
            return vec2(x + k[0] * sin(tan(y * k[2])), y + k[1] * sin(tan(x * k[2])));
        }
        case SEPARATION: {
            let h = sqrt(p * p + vec2(k[0] * k[0], k[2] * k[2]));
            let inside = vec2(k[1], k[3]);
            return select(-(h + p * inside), h - p * inside, p > vec2(0.0));
        }
        case SPLIT: {
            let nx = select(-x, x, cos(y * k[1] * PI) >= 0.0);
            let ny = select(-y, y, cos(x * k[0] * PI) >= 0.0);
            return vec2(nx, ny);
        }
        case SPLITS: {
            let s = vec2(k[0], k[1]);
            return select(p - s, p + s, p >= vec2(0.0));
        }
        case STRIPES: {
            let rx = floor(x + 0.5);
            let o = x - rx;
            return vec2(o * (1.0 - k[0]) + rx, y + o * o * k[1]);
        }
        case WEDGE, WEDGE_SPH: {
            let r = select(1.0 / (length(p) + FLAM3_EPS), length(p), v.kind == WEDGE);
            let a = atan2(y, x) + k[3] * r;
            let c = floor((k[2] * a + PI) / (2.0 * PI));
            let comp = 1.0 - k[0] * k[2] / (2.0 * PI);
            let b = a * comp + c * k[0];
            return (r + k[1]) * vec2(cos(b), sin(b));
        }
        case WEDGE_JULIA: {
            let power = select(k[2], 1.0, k[2] == 0.0);
            let r = pow(dot(p, p), k[3] / power / 2.0);
            let branch = floor(abs(power) * next_f32(rng));
            let a = (atan2(y, x) + 2.0 * PI * branch) / power;
            let c = floor((k[1] * a + PI) / (2.0 * PI));
            let cf = 1.0 - k[0] * k[1] / (2.0 * PI);
            let b = a * cf + c * k[0];
            return r * vec2(cos(b), sin(b));
        }
        case EXP: {
            return exp(x) * vec2(cos(y), sin(y));
        }
        case LOG: {
            return vec2(0.5 * log(dot(p, p) + EPS), atan2(y, x));
        }
        case SIN: {
            return vec2(sin(x) * cosh(y), cos(x) * sinh(y));
        }
        case COS: {
            return vec2(cos(x) * cosh(y), -sin(x) * sinh(y));
        }
        case TAN: {
            return vec2(sin(2.0 * x), sinh(2.0 * y)) / (cos(2.0 * x) + cosh(2.0 * y));
        }
        case SEC: {
            let den = 2.0 / (cos(2.0 * x) + cosh(2.0 * y));
            return den * vec2(cos(x) * cosh(y), sin(x) * sinh(y));
        }
        case CSC: {
            let den = 2.0 / (cosh(2.0 * y) - cos(2.0 * x) + EPS);
            return den * vec2(sin(x) * cosh(y), -cos(x) * sinh(y));
        }
        case COT: {
            return vec2(sin(2.0 * x), -sinh(2.0 * y)) / (cosh(2.0 * y) - cos(2.0 * x) + EPS);
        }
        case SINH: {
            return vec2(sinh(x) * cos(y), cosh(x) * sin(y));
        }
        case COSH: {
            return vec2(cosh(x) * cos(y), sinh(x) * sin(y));
        }
        case TANH: {
            return vec2(sinh(2.0 * x), sin(2.0 * y)) / (cos(2.0 * y) + cosh(2.0 * x));
        }
        case SECH: {
            let den = 2.0 / (cos(2.0 * y) + cosh(2.0 * x));
            return den * vec2(cos(y) * cosh(x), -sin(y) * sinh(x));
        }
        case CSCH: {
            let den = 2.0 / (cosh(2.0 * x) - cos(2.0 * y) + EPS);
            return den * vec2(sinh(x) * cos(y), -cosh(x) * sin(y));
        }
        case COTH: {
            return vec2(sinh(2.0 * x), sin(2.0 * y)) / (cosh(2.0 * x) - cos(2.0 * y) + EPS);
        }
        case AUGER: {
            let s = sin(k[0] * x);
            let tt = sin(k[0] * y);
            let dy = y + k[1] * (k[3] * s / 2.0 + abs(y) * s);
            let dx = x + k[1] * (k[3] * tt / 2.0 + abs(x) * tt);
            return vec2(x + k[2] * (dx - x), dy);
        }
        case MOBIUS: {
            let u = vec2(k[0] * x - k[1] * y + k[2], k[0] * y + k[1] * x + k[3]);
            let d = vec2(k[4] * x - k[5] * y + k[6], k[4] * y + k[5] * x + k[7]);
            return vec2(u.x * d.x + u.y * d.y, u.y * d.x - u.x * d.y) / (dot(d, d) + EPS);
        }
        default: {
            return p;
        }
    }
}

// Eine Koordinate von `modulus` (siehe variation.rs). `%` rechnet in WGSL
// wie `fmod` in C: Rest mit dem Vorzeichen des Dividenden.
fn modulus(t: f32, m: f32) -> f32 {
    if m == 0.0 {
        return 0.0;
    }
    if t > m {
        return -m + (t + m) % (2.0 * m);
    }
    if t < -m {
        return m - (m - t) % (2.0 * m);
    }
    return t;
}

// Potenz für julian/juliascope: ganzzahlig gerundet wie `f64::round` in
// Rust (WGSLs `round` rundet x,5 zur geraden Zahl), 0 wird zu 1.
fn whole_power(power: f32) -> f32 {
    let n = sign(power) * floor(abs(power) + 0.5);
    return select(n, 1.0, n == 0.0);
}

fn apply_xform(t: XForm, p: vec2<f32>, rng: ptr<function, vec4<u32>>) -> vec2<f32> {
    var q = vec2(
        t.pre_a * p.x + t.pre_b * p.y + t.pre_c,
        t.pre_d * p.x + t.pre_e * p.y + t.pre_f,
    );
    // pre_blur verwackelt den Punkt, bevor die Variationen ihn sehen (wie
    // `Transform::apply` auf der CPU).
    for (var i = 0u; i < t.var_count; i++) {
        let v = variations[t.var_start + i];
        if v.kind == PRE_BLUR {
            let g = v.weight * (next_f32(rng) + next_f32(rng) + next_f32(rng) + next_f32(rng) - 2.0);
            let a = next_f32(rng) * 2.0 * PI;
            q += g * vec2(cos(a), sin(a));
        }
    }
    var sum = vec2(0.0);
    for (var i = 0u; i < t.var_count; i++) {
        let v = variations[t.var_start + i];
        sum += apply_variation(v, q, t, rng);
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
        // START_FUSE statt FUSE: siehe oben.
        for (var k = 0u; k < START_FUSE; k++) {
            let i = pick(st.last, &rng);
            let t = xforms[i];
            st.pos = apply_xform(t, st.pos, &rng);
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
        st.pos = apply_xform(t, st.pos, &rng);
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
            p = apply_xform(f, p, &rng);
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
