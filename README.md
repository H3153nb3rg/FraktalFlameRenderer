# FraktalFlameRenderer

Ein eigener Renderer für Fractal Flames (iterierte Funktionensysteme mit
nichtlinearen Variationen), gebaut für **großformatige Drucke** bis A2 bei
360 oder 720 ppi in 16 Bit und später für **Animationen als MP4**.

Geschrieben in **Rust**, gerendert auf der GPU über **wgpu**
(DirectX 12, Vulkan, Metal), Oberfläche mit **egui**. Lizenz: GPL-3.0.

> Status: Phase 0 hat begonnen. Es gibt das Szenenmodell, den .flame-Import, die ersten
> Variationen und einen Kommandozeilen-Prüfer; gerendert wird noch nicht.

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
cargo run -p flame-cli -- examples/sierpinski.json
cargo run -p flame-cli -- crates/flame-core/tests/data/features.flame
```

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
