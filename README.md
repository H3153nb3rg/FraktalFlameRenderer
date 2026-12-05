# FraktalFlameRenderer

Ein eigener Renderer für Fractal Flames (iterierte Funktionensysteme mit
nichtlinearen Variationen), gebaut für **großformatige Drucke** bis A2 bei
360 oder 720 ppi in 16 Bit und später für **Animationen als MP4**.

Geschrieben in **Rust**, gerendert auf der GPU über **wgpu**
(DirectX 12, Vulkan, Metal), Oberfläche mit **egui**. Lizenz: GPL-3.0.

> Status: Phase 0. Es gibt das Szenenmodell, den .flame-Import, die ersten
> Variationen und einen CPU-Renderer mit 16-Bit-PNG-Ausgabe über die Kommandozeile.

![Beispiel: examples/spiral.flame](examples/spiral.png)

## Aufbau

| Crate | Inhalt | Ab Phase |
| --- | --- | --- |
| `flame-core` | Szenenmodell (JSON), Variationen, CPU-Referenz-Renderer, Export | 0 |
| `flame-gpu` | wgpu-Backend: WGSL-Erzeugung, Histogramm, Dichteschätzung, Tonemapping | 1 |
| `flame-app` | Editor mit egui und progressiver Vorschau | 3 |
| `flame-cli` | Renderer ohne Oberfläche für lange Druck-Renderings | 0 |

Mehr zu Architektur und Entscheidungen in [docs/ARCHITEKTUR.md](docs/ARCHITEKTUR.md).

## Bauen und testen

Voraussetzung ist eine aktuelle stabile Rust-Toolchain (`rustup`).

```sh
cargo build --workspace
cargo test --workspace
cargo run -p flame-cli -- info crates/flame-core/tests/data/features.flame
```

Rendern (immer mit `--release`, sonst ist es um ein Vielfaches langsamer):

```sh
cargo run --release -p flame-cli -- render examples/spiral.flame -o spiral.png --width 1600 -q 500
cargo run --release -p flame-cli -- render --help
```

`-q` (Iterationen pro Pixel) bestimmt das Rauschen: 100 für eine Vorschau,
1000 und mehr für ein sauberes Bild. Der CPU-Renderer ist die Referenz zum
Lernen und Vergleichen; für A2-Drucke ist später die GPU zuständig.

Die Dichteschätzung (wie in flam3) glättet dünn besetzte Bereiche, sodass
schon wenige Iterationen ein ruhiges Bild ergeben. Radius und Filter stehen
in der Szene (`filter`) bzw. in der .flame-Datei und lassen sich mit
`--estimator-radius` (0 = aus) und `--filter-radius` überschreiben.

![Ohne (links) und mit Dichteschätzung (rechts), oben 20, unten 500 Iterationen pro Pixel](examples/dichteschaetzung-vergleich.png)

Vor einem Pull Request bitte zusätzlich:

```sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
```

## Roadmap

0. Rust lernen am CPU-Renderer, .flame-Import, 16-Bit-PNG, Testsammlung mit Referenzbildern
1. Erste Schritte mit wgpu: Chaos Game als Compute-Shader
2. Vollständiger GPU-Kern mit großem Histogramm, Dichteschätzung, Tonemapping
3. Editor mit egui
4. Druck: 360/720 ppi, 16-Bit-TIFF mit ICC, Checkpoints
5. Ausbau der Variationen (Portierung aus Fractorium und flam3)
6. Animation und MP4-Export

## Lizenz

GPL-3.0-or-later, siehe [LICENSE](LICENSE). Code, der aus Fractorium oder
flam3 übernommen oder übersetzt wird, nennt seine Quelle im Kommentar.
