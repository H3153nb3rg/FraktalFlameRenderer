# Architektur und Entscheidungen

Kurzfassung des Konzepts vom 4.12.2026.

## Ziele

- Druck bis A2 (420 × 594 mm) bei 360 ppi (≈ 51 MP mit 3 mm Beschnitt) oder
  720 ppi (≈ 205 MP), 16 Bit RGB als TIFF/PNG mit ICC-Profil, für einen
  Epson SC-P900. Hauptmotivation: feinere Details als bisherige Werkzeuge.
- Animation als MP4 ist „nice to have“ und kommt zuletzt.
- Nur 2D.

## Entscheidungen

| Thema | Entscheidung | Grund |
| --- | --- | --- |
| Sprache | Rust | Lernziel, Sicherheit, gutes Tooling |
| GPU | wgpu mit WGSL-Compute-Shadern | plattformunabhängig (DX12, Vulkan, Metal) |
| Oberfläche | egui/eframe | gleiche wgpu-Instanz wie der Renderer |
| Szenenformat | eigenes JSON, versioniert; Import von flam3-XML (.flame) | lesbar, diff-bar; .flame-Dateien als Testfälle |
| Lizenz | GPL-3.0-or-later | erlaubt die Portierung von Fractorium/flam3-Variationen |

## Render-Pipeline

1. **Szene** in Weltkoordinaten (Kamera, Transformationen, Xaos, Final Transform, Palette).
2. **Chaos Game** auf CPU (Referenz) oder GPU erzeugt Punkte und schreibt sie ins Histogramm.
3. **Histogramm**: auf der GPU als u32-Festkomma mit `atomicAdd`, regelmäßig
   in ein float-Histogramm im RAM übertragen. Große Histogramme werden nach
   Bildzeilen auf mehrere Puffer verteilt (eine Bindung bleibt unter 4 GB).
4. **Dichteschätzung, Tonemapping, Downsampling** im Float.
5. **Export** als 16-Bit-TIFF/PNG, später Bildsequenz und ffmpeg für Video.

## GPU-Chaos-Game (Phase 1, `flame-gpu`)

- 65 536 GPU-Threads, jeder eine eigene Kette mit xoshiro128**-Zufallszahlen;
  der Zustand bleibt zwischen den Runden im Puffer `states`.
- Treffer per `atomicAdd` in ein u32-Histogramm als Festkomma (Wert · 256).
  Eine Runde hat höchstens 2²³ Iterationen, damit selbst eine einzelne Zelle
  nicht überlaufen kann. Danach addiert der Pass `flush` alles in ein
  f32-Histogramm und leert das u32-Histogramm.
- Das f32-Histogramm wird am Ende in den RAM kopiert; Dichteschätzung und Tone
  Mapping sind dieselben wie beim CPU-Renderer.
- Die GPU wird gegen dieselben Referenzbilder getestet wie die CPU; in der CI
  unter Linux mit dem Software-Treiber lavapipe.

## Speicherbedarf (Histogramm, 16 Byte pro Pixel)

| Stufe | Pixel | Histogramm |
| --- | --- | --- |
| 360 ppi, 3×3 Oversampling | 51 MP | 7,4 GB |
| 720 ppi, 1× | 205 MP | 3,3 GB |
| 720 ppi, 2×2 Oversampling | 205 MP | 13,1 GB |

Zielgrafikkarte ist eine RTX 5060 Ti mit 16 GB.
