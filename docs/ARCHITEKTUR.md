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
- Phase 2: Das Histogramm liegt nach Bildzeilen in bis zu vier Bändern
  (`hist0`…`hist3`, `accum0`…`accum3`), weil ein Puffer höchstens
  `max_storage_buffer_binding_size` groß sein darf (DX12/Vulkan: knapp 2 GB).
  Die Aufteilung rechnet `bands.rs` ohne GPU aus.
- `flush` läuft nicht mehr nach jeder Runde, sondern adaptiv: Der Pass meldet
  den größten u32-Wert, daraus schätzt `next_interval`, wie viele Runden bis
  zu einem Viertel von `u32::MAX` noch Platz ist (höchstens 64).
- Dichteschätzung und Tone Mapping laufen in `post.wgsl` mit denselben
  Filterkernen wie auf der CPU (aus `flame_core::filter`). Für das Verteilen
  der Dichteschätzung ohne f32-Atomics wird das Histogramm in Kacheln von
  mindestens 2 × Kernradius geteilt und schachbrettartig in vier Durchgängen
  bearbeitet; gleichzeitig laufende Kacheln schreiben nie in dieselben
  Zellen, das Ergebnis ist bitgleich reproduzierbar. Als Ziel dienen die
  u32-Puffer des Chaos Games, die nach dem letzten `flush` leer sind; so
  bleibt es bei zwei Histogrammen im Grafikspeicher.
- Zurückgelesen wird nur das fertige Bild (8 Byte pro Pixel, 16 Bit je
  Kanal), in Stücken von 64 MB. Für Tests kann der Renderer auch das
  f32-Histogramm liefern; aus demselben Histogramm weichen CPU und GPU um
  höchstens eine 16-Bit-Stufe ab.
- Die GPU wird gegen dieselben Referenzbilder getestet wie die CPU; in der CI
  unter Linux mit dem Software-Treiber lavapipe.

## Variationen

- Jede Variation steht zweimal: in Rust (`flame-core/src/variation.rs`, mit
  Erklärung) und in WGSL (`flame-gpu/src/chaos.wgsl`). `kind_index` in
  `buffers.rs` verbindet beide über eine Nummer.
- Formeln wie flam3 `variations.c`, auch die Eigenheiten: θ = atan2(x, y),
  `fisheye` vertauscht x und y.
- `Variation::apply` bekommt außer dem Punkt das Gewicht, die affine
  Abbildung der Transformation (`waves`, `popcorn`, `rings`, `fan` lesen
  daraus c, f usw.) und den Zufallsgenerator der Kette (`julia`, `blur`,
  `noise`, …). Ergebnis ist der fertig gewichtete Beitrag, weil arch, rays,
  blade, secant2 und twintrian das Gewicht wie in flam3 in der Formel
  benutzen; ebenso radial_blur, lazysusan, loonie, scry, whorl und flux.
- `pre_blur` ist keine gewöhnliche Variation: `Transform::apply` (und
  `apply_xform` im Shader) verschiebt damit den Punkt nach der Pre-Affine,
  bevor die anderen Variationen ihn sehen; ihr eigener Beitrag ist 0.
- Eigene Parameter (z. B. `julian`: power, dist) stehen in
  `WeightedVariation::params`, einem festen Array mit `MAX_PARAMS` = 8
  Plätzen (super_shape braucht 6, mobius 8); Namen und Standardwerte liefert `Variation::params`. In JSON
  stehen sie mit Namen (`"params": {"power": 3}`), beim flam3-Import kommen
  sie aus Attributen wie `julian_power`. Auf der GPU hat jede Variation
  dafür acht f32 (40 Byte je Eintrag).
- Test `values_match_flam3`: Werte für einen Punkt, unabhängig in Python
  nachgerechnet. Test `every_variation_matches_the_cpu`: jede Variation in
  einer kleinen Szene auf GPU und CPU, Vergleich wie bei den Referenzbildern.
- Im Shader stehen die Variationen in mehreren `switch`-Blöcken
  (`apply_variation`, `unweighted`, `unweighted_rest`). lavapipe, mit dem die
  Tests laufen, rechnet in einem `switch` mit mehr als etwa 75 Fällen die
  hinteren falsch; neue Variationen kommen deshalb in einen kleineren Block.
- Unter Windows mit DirectX 12 übersetzt wgpu den Shader nach HLSL. Der
  alte Compiler FXC braucht für den großen Shader viele Minuten (die
  Windows-CI lief damit über zwei Stunden). `flame-gpu` schaltet darum das
  wgpu-Feature `static-dxc` ein: Der schnelle DXC ist fest eingebaut, wgpu
  nimmt ihn automatisch.
- Die GPU schwingt jeden Thread beim ersten Start 100 statt 20 Schritte ein.
  Bei 64 Ki Threads macht ein Thread in kleinen Bildern nur wenige Dutzend
  Schritte; langsam einschwingende Szenen (z. B. `spiral`) bekamen sonst
  einen Schleier aus Punkten neben dem Fraktal.

## Fortschritt

CPU- und GPU-Renderer melden ihren Stand über das Trait
`flame_core::progress::Progress` (Abschnitt, erledigt, gesamt). Die CLI zeigt
daraus einen Balken, später nutzt der Editor dieselbe Schnittstelle. Die CPU
meldet je 2²⁰ Iterationen und Worker; die GPU meldet erst, wenn ein Auftrag
wirklich fertig ist, wartet dafür aber immer nur auf den vorletzten, damit
die Karte nie leerläuft.

## Abbrechen und Checkpoints (Phase 4)

- `Progress::cancelled()` fragt, ob aufgehört werden soll. Die CPU prüft es
  je Block (2²⁰ Iterationen), die GPU vor jeder Runde. Was bis dahin
  gerechnet ist, bleibt im Histogramm.
- `flame_core::checkpoint::Checkpoint` hält Szene, Einstellungen, erledigte
  Iterationen und das f32-Histogramm. Datei: Kennung, Version, JSON-Kopf,
  dann die Zellen als f32 (little-endian). Gespeichert wird erst in eine
  temporäre Datei, dann umbenannt.
- Fortsetzen nimmt neue Zufallszahlen (`segment_seed(seed, erledigt)`). Bei
  0 erledigten Iterationen bleibt der Seed gleich, deshalb ändern sich die
  Referenzbilder nicht.
- Auf der GPU lädt `advance` das Histogramm in die f32-Puffer, rechnet weiter
  und liest es zurück; `image_from` macht daraus das Bild.
- serde_json braucht das Feature `float_roundtrip`, sonst kann eine geladene
  Szene im letzten Bit abweichen und passt nicht mehr zum Checkpoint.

## Editor (Phase 3, `flame-app`)

- eframe/egui mit OpenGL (`glow`) für die Oberfläche. Der Renderer hat seine
  eigene wgpu-Instanz (nur Vulkan/DX12/Metal); das Vorschaubild wird als
  Textur übergeben. egui 0.38 baut auf wgpu 30 auf, der Renderer auf wgpu 31.
  Mit `glow` muss nicht zweimal wgpu kompiliert werden. Eine gemeinsame
  Instanz lohnt sich, sobald beide dieselbe Version benutzen.
- Die Vorschau rendert in einem eigenen Thread, verbunden über zwei Kanäle
  (Aufträge hin, Bilder zurück). Jede Stufe prüft vorher, ob ein neuerer
  Auftrag wartet, und verwirft dann den alten.

## Genome (`flame_core::genome`)

- `random`, `mutate`, `crossover` erzeugen Szenen aus einem eigenen
  `Rng`; gleicher Seed, gleiches Ergebnis.
- Qualitätsfilter `score`: 64 Pixel breit mit 400 Iterationen je Pixel
  rendern, ohne Filter. Gemessen wird, welcher Anteil der Pixel getroffen
  ist (mindestens 5 %, sonst Punkt oder Linie), welcher Anteil der Punkte im
  Bild landet (mindestens 30 %) und wie viel Zeichnung es hat: mittlerer
  Unterschied benachbarter Pixel auf der Log-Skala geteilt durch die
  mittlere Helligkeit (mindestens 0,04, sonst Nebel). Die Bedeckung allein
  taugt nicht gegen Nebel, weil auch gute Flames wie `spiral` das ganze Bild
  füllen. Bis zu 30 Versuche, sonst gewinnt die beste Kandidatin.
- Unter tauglichen Kandidatinnen entscheidet `Score::appeal` (es werden
  bis zu 4 taugliche gesammelt): Kontrast (90-%- minus 10-%-Quantil der
  Helligkeit), Detail auf voller und halber Größe (das Kleinere zählt,
  Rauschen verschwindet beim Verkleinern), Farbvielfalt (Entropie der
  Farbtöne, zählt halb) und Schwerpunkt (Anteil der Helligkeit in den
  hellsten 25 % der Pixel; ganz karge Bilder bekommen wieder Abzug).
- `genome::taste` enthält die Erfahrungswerte: Gewichte für die Wahl der
  Variationen (rauschende wie `blur` selten), Bereiche für ihre Parameter,
  Affinen meist als Drehung mit Verkleinerung, Final Transforms aus einer
  kleinen Liste formgebender Variationen. Die Mutation „Parameter“
  verschiebt Parameter um bis zu 15 % ihres Bereichs.
- `fit_camera` richtet die Kamera an den 2-%/98-%-Quantilen der Punkte aus
  (`render::sample_points`). Breiter als 100 Welteinheiten heißt: Die
  Punkte laufen auseinander, die Szene wird verworfen.
- `mutate` lässt die Kamera stehen, `random` und `crossover` richten sie
  neu aus. Beim Kreuzen fällt Xaos weg, weil die Matrix nicht mehr passt.
- Im Editor erzeugt ein eigener Thread die neun Varianten und rendert sie
  klein auf der CPU; die Grafikkarte bleibt der Vorschau.
- `genome::learn::Preferences` lernt aus der Wahl im Editor. Je Variation
  wird gezählt, wie oft sie gezeigt (`shown`) und gewählt (`chosen`) wurde.
  Vorliebe = (chosen + 9·p) / (p · (shown + 9)), p = Anteil gewählter an
  allen gezeigten Szenen; die 9 ist eine Vorannahme von einer Runde
  durchschnittlicher Szenen. Vor jeder Wahl verblasst alles mit 0,97.
- Daraus wird ein `Bias` (Faktor je Variation, auf ¼ bis 4 begrenzt), mit
  dem `taste::pick_variation` die Gewichte multipliziert.
  `random_biased`/`mutate_biased` reichen ihn durch; `random`/`mutate`
  nehmen `Bias::NEUTRAL` und verhalten sich wie bisher.
- „Neuland“ gegen den Tunnelblick: `Preferences::explore` gibt Faktor
  9 / (9 + shown), bevorzugt also Seltenes, ohne auf Gefallen zu achten. Die
  letzten Plätze im Raster nutzen ihn.
- Gespeichert als JSON mit Variationsnamen im Konfigurationsordner
  (`variants::preferences_path`), damit neue Variationen die Datei nicht
  ungültig machen.

## Paletten (`flame_core::palette`, `flame-app/palette_editor.rs`)

- Die Szene speichert weiter nur die fertige Palette (meist 256 Farben);
  Renderer und Dateiformat bleiben unverändert.
- `Gradient` beschreibt einen Verlauf durch Stützpunkte. `approximate`
  bildet eine fertige Palette nach (größte Abweichung je Kanal höchstens
  2/255, höchstens 32 Stützpunkte): Anfang und Ende, dann immer die Stelle
  mit dem größten Fehler dazu.
- Der Editor merkt sich die zuletzt geschriebene Palette. Weicht die Szene
  davon ab (Öffnen, Rückgängig, Variante), leitet er die Stützpunkte neu ab.
- Farbton/Sättigung/Helligkeit wirken auf den Grundverlauf, nicht
  schrittweise; erst beim Bearbeiten eines Stützpunkts wird das Ergebnis
  übernommen („gebacken“) und die Regler springen zurück.
- Farbwerte der Palette sind Anzeigewerte (Gamma). Der Farbwähler von egui
  arbeitet linear, deshalb wird hin- und zurückgerechnet.

## Farbprofil (`flame_core::icc`)

- Das Tone Mapping liefert Anzeigewerte für einen sRGB-Bildschirm. TIFF
  (Tag 34675, Typ UNDEFINED) und PNG (`iCCP`) bekommen deshalb ein
  sRGB-Profil eingebettet.
- Das Profil (ICC Version 2.1, rund 2,5 KB) wird im Code erzeugt: Kopf,
  `desc`, `cprt`, Weißpunkt D50, die drei Grundfarben (Bradford-angepasst
  nach D50) und die sRGB-Kennlinie als Tabelle mit 1024 Punkten. So gibt es
  keine fremde Profildatei und keine Lizenzfrage.
- Gegengeprüft mit LittleCMS (über Pillow): Umrechnung nach dem eingebauten
  sRGB und nach Lab ergibt für Testfarben dieselben Werte.

## Animation (`flame_core::animation`)

- Schlüsselbilder sind gewöhnliche Szenen. `Sequence` legt fest, wie viele
  Bilder eine Drehung (`loop_frames`) und ein Übergang
  (`transition_frames`) bekommen; `closed` führt zurück zum Anfang.
- Drehung wie flam3: Der lineare Teil jeder Pre-Affine wird mit einer
  Drehung multipliziert, die Verschiebung bleibt. Nach 360° ist die Szene
  wieder dieselbe, die Schleife nahtlos.
- `align_all` (für zwei Szenen `align`) bringt Szenen auf denselben Aufbau: fehlende Transformationen
  als Kopie mit Gewicht 0, fehlende Variationen mit Gewicht 0 (Parameter
  vom Gegenstück), verschiedene Symmetrie als ausgeschriebene
  Transformationen, ein fehlender Final Transform als `linear`, Xaos mit 1.
- `interpolate`: Affinen spaltenweise als Winkel (kürzerer Weg) und Länge
  (geometrisch), Verschiebung geradlinig; Kamerabreite geometrisch;
  Paletten in RGB (flam3 nimmt meist HSV); alles andere geradlinig. Der
  Übergang läuft mit 3t² − 2t³ weich an und aus.
- `blend` mischt beliebig viele Szenen mit Gewichten (Σ = 1) nach denselben
  Regeln; Winkel werden dafür nacheinander „abgewickelt“ (jeder höchstens π
  vom vorigen). `interpolate` ist `blend` mit [1 − t, t]. `Curve::CatmullRom`
  nimmt für den Übergang i → i+1 auch i−1 und i+2 dazu, mit den Gewichten
  aus `catmull_rom(t)`, dieselben wie in flam3 (`interpolate_catmull_rom`
  in `interpolation.c`). Am Rand einer offenen Animation steht das
  Randbild doppelt. Negative Gewichte lassen Werte kurz überschießen; was
  Grenzen hat (Farbe, Deckkraft, Gewicht ≥ 0), wird zurückgeholt. Mit
  Drehung (`loop_frames` > 0) läuft der Spline-Übergang weiter mit
  3t² − 2t³, sonst ruckte es an der Grenze zwischen stehender Form und
  Übergang.
- Videos (`flame_core::video`): ffmpeg läuft als eigener Prozess und
  bekommt die Bilder als rohes 16-Bit-RGB (`rgb48le`) über seine
  Standardeingabe. Umrechnung nach BT.709, ungerade Größen werden um eine
  Pixelreihe aufgefüllt. .mp4/.mkv: H.264 mit `-crf`; .mov: ProRes 422 HQ.
  Einen eigenen Encoder einzubauen lohnt nicht, ffmpeg ist überall zu
  haben und besser.
- Bewegungsunschärfe wie flam3 (`temporal_samples`): `Sequence::scene_at`
  liefert die Szene auch zwischen zwei Bildern, `MotionBlur::times`
  verteilt Zeitpunkte gleichmäßig über die Verschlusszeit um das Bild.
  `render::render_blurred` (CPU) und `GpuRenderer::render_image_blurred`
  rechnen Szene k den k-ten Abschnitt der Iterationen ins gemeinsame
  Histogramm; `segment_seed` sorgt für eigene Zufallszahlen je Abschnitt.
  Filter und Tone Mapping kommen vom Bild selbst, damit alle Teile
  dasselbe Histogramm haben. Auf der GPU wandert das Histogramm zwischen
  zwei Zeitpunkten einmal in den Hauptspeicher; für Videogrößen billig.
- `Animation` ist die Datei dazu: Schlüsselbilder plus `loop_frames`,
  `transition_frames`, `closed`, `curve`, `fps`, `motion_blur`, `shutter`
  als JSON. Fehlt `curve` (ältere Dateien), gilt `smooth`.
  Der Editor speichert sie, `flame-cli animate` erkennt sie am Feld `keys`.
- Zeitleiste im Editor (`flame-app/src/timeline.rs`): Der Editor bearbeitet
  weiter genau eine Szene, die Zeitleiste hält Kopien als Schlüsselbilder.
  Ist sie aktiv, bekommt die Vorschau statt der Editor-Szene
  `Sequence::frame` des aktuellen Bildes. Beim Abspielen geht es erst
  weiter, wenn die Vorschau das aktuelle Bild gezeigt hat; das Video
  rendert ein eigener Thread mit eigener GPU.

## Speicherbedarf (Histogramm, 16 Byte pro Pixel)

| Stufe | Pixel | Histogramm |
| --- | --- | --- |
| 360 ppi, 3×3 Oversampling | 51 MP | 7,4 GB |
| 720 ppi, 1× | 205 MP | 3,3 GB |
| 720 ppi, 2×2 Oversampling | 205 MP | 13,1 GB |

Zielgrafikkarte ist eine RTX 5060 Ti mit 16 GB. Auf der GPU liegt das
Histogramm doppelt (u32 zum Sammeln, f32 zum Aufsummieren): 360 ppi mit 2×2
Oversampling braucht also etwa 6,4 GB, 720 ppi mit 2×2 passt so noch nicht.
