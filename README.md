# FraktalFlameRenderer

Ein eigener Renderer für Fractal Flames (iterierte Funktionensysteme mit
nichtlinearen Variationen), gebaut für **großformatige Drucke** bis A2 bei
360 oder 720 ppi in 16 Bit und später für **Animationen als MP4**.

Geschrieben in **Rust**, gerendert auf der GPU über **wgpu**
(DirectX 12, Vulkan, Metal), Oberfläche mit **egui**. Lizenz: GPL-3.0.

> Status: Phase 1. CPU-Referenz-Renderer mit Dichteschätzung, 16-Bit-TIFF/PNG,
> .flame-Import und Referenzbildern; das Chaos Game läuft auch auf der GPU (`--gpu`).

![Beispiel: examples/spiral.flame](examples/spiral.png)

Weitere Beispiele: [Nachbauten der Chaotica-Beispielbilder](examples/chaotica-nachbau/README.md).

## Aufbau

| Crate | Inhalt | Ab Phase |
| --- | --- | --- |
| `flame-core` | Szenenmodell (JSON), Variationen, CPU-Referenz-Renderer, Export | 0 |
| `flame-gpu` | wgpu-Backend: WGSL-Erzeugung, Histogramm, Dichteschätzung, Tonemapping | 1 |
| `flame-app` | Editor mit egui und progressiver Vorschau | 3 |
| `flame-cli` | Renderer ohne Oberfläche für lange Druck-Renderings | 0 |

Mehr zu Architektur und Entscheidungen in [docs/ARCHITEKTUR.md](docs/ARCHITEKTUR.md).

Hintergrundinformation findet sich hier: https://flam3.com/flame_draves.pdf


## Bauen und testen

Voraussetzung ist eine aktuelle stabile Rust-Toolchain (`rustup`).

**Windows:** Zusätzlich braucht es die Visual Studio Build Tools 2022
(ab 17.11) mit der Arbeitslast „Desktopentwicklung mit C++“ **und** der
Einzelkomponente „C++ ATL für aktuelle v143-Buildtools (x86 und x64)“.
Der fest eingebaute Shader-Compiler DXC (wgpu-Feature `static-dxc`, siehe
`crates/flame-gpu/Cargo.toml`) ist eine vorkompilierte Bibliothek, die
`atls.lib` aus ATL verlangt; fehlt die Komponente, bricht der Linker mit
„LNK1104: Datei "atls.lib" kann nicht geöffnet werden“ ab. Nachinstallieren
geht im Visual Studio Installer (Ändern → Einzelne Komponenten → „ATL“
suchen) oder in einer Konsole mit Administratorrechten:

```powershell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.ATL --includeRecommended"
```

Ist Visual Studio schon installiert, statt `winget` im Installer unter
„Ändern“ nur die ATL-Komponente ergänzen und danach einfach neu bauen.

```sh
cargo build --workspace
cargo test --workspace
cargo run -p flame-cli -- info crates/flame-core/tests/data/features.flame
```

Rendern (immer mit `--release`, sonst ist es um ein Vielfaches langsamer):

```sh
cargo run --release -p flame-cli -- render examples/spiral.flame -o spiral.png --width 1600 -q 500
cargo run --release -p flame-cli -- render examples/spiral.flame -o spiral.tif --width 8419 -q 1000 --dpi 360
cargo run --release -p flame-cli -- render examples/spiral.flame -o spiral.png --width 1600 -q 2000 --gpu
cargo run --release -p flame-cli -- render --help
```

Die Dateiendung bestimmt das Format: `.tif` (16 Bit, LZW, für den Druck)
oder `.png`. `--dpi` schreibt die Druckauflösung in die Datei; 8419 Pixel
bei 360 dpi sind die lange Seite von A2. Jedes Bild bekommt ein
sRGB-Farbprofil (ICC) mit, damit Druckertreiber und Bildprogramme die Farben
richtig umrechnen; `--no-icc` lässt es weg.

`-q` (Iterationen pro Pixel) bestimmt das Rauschen: 100 für eine Vorschau,
1000 und mehr für ein sauberes Bild. Der CPU-Renderer ist die Referenz zum
Lernen und Vergleichen. Mit `--gpu` rechnet die Grafikkarte alles
(wgpu: Vulkan, DirectX 12 oder Metal): Chaos Game, Dichteschätzung und Tone
Mapping. Große Histogramme teilt der GPU-Renderer nach Bildzeilen in bis zu
vier Bänder (je höchstens so groß, wie der Treiber pro Puffer erlaubt, meist
2 GB). A2 bei 360 ppi mit 2×2 Oversampling braucht so zwei Bänder und rund
6,4 GB Grafikspeicher.

Während des Renderns zeigt ein Balken im Terminal den Fortschritt und die
geschätzte Restzeit.

Lange Renders lassen sich unterbrechen und später fortsetzen:

```sh
cargo run --release -p flame-cli -- render spiral.flame -o spiral.tif --width 8419 -q 2000 --gpu --checkpoint spiral.ckpt
```

Mit `--checkpoint` wird der Zwischenstand alle 10 % in die Datei geschrieben.
Strg+C speichert ihn und beendet das Programm (ein zweites Strg+C beendet
sofort). Derselbe Befehl noch einmal setzt dort fort; passen Szene oder
Einstellungen nicht zur Datei, bricht er mit einer Meldung ab. Ist das Bild
gespeichert, wird der Checkpoint gelöscht. Er ist so groß wie das Histogramm
(16 Byte pro Pixel mit Oversampling, bei A2 und 360 ppi rund 3,2 GB).

Die Dichteschätzung (wie in flam3) glättet dünn besetzte Bereiche, sodass
schon wenige Iterationen ein ruhiges Bild ergeben. Radius und Filter stehen
in der Szene (`filter`) bzw. in der .flame-Datei und lassen sich mit
`--estimator-radius` (0 = aus) und `--filter-radius` überschreiben.

Unterstützt werden alle 99 Variationen aus flam3: linear, sinusoidal,
spherical, swirl, horseshoe, polar, handkerchief, heart, disc, spiral,
hyperbolic, diamond, ex, julia, bent, waves, fisheye, popcorn, exponential,
power, cosine, rings, fan, eyefish, bubble, cylinder, noise, blur,
gaussian_blur, arch, tangent, square, rays, blade, secant2, twintrian, cross
und mit eigenen Parametern blob, pdj, fan2, rings2, perspective, julian,
juliascope, ngon, curl, rectangles, radial_blur, pie, disc2, super_shape,
flower, conic, parabola, bent2, bipolar, butterfly, cell, cpow, curve, escher,
lazysusan, waves2, modulus, oscilloscope, popcorn2, separation, split, splits,
stripes, wedge, wedge_julia, wedge_sph, whorl, auger, flux, mobius sowie ohne
Parameter boarders, edisc, elliptic, foci, loonie, polar2, scry, pre_blur und
die komplexen Funktionen exp, log, sin, cos, tan, sec, csc, cot, sinh, cosh,
tanh, sech, csch, coth. `pre_blur` verwackelt wie in flam3 den Punkt, bevor
die übrigen Variationen der Transformation ihn sehen.
`linear3D` aus Chaotica/Apophysis wird als linear übernommen (z fällt weg).
Unbekannte Attribute (z. B. Plugin-Variationen aus Apophysis) meldet der Import (`flame-cli info`).

![Ohne (links) und mit Dichteschätzung (rechts), oben 20, unten 500 Iterationen pro Pixel](examples/dichteschaetzung-vergleich.png)

### Editor

```sh
cargo run --release -p flame-app                       # mit Beispielszene
cargo run --release -p flame-app -- examples/spiral.flame
```

Links stehen die Regler für Kamera, Tone Mapping, Filter und
Transformationen, rechts die Vorschau. Sie rendert im Hintergrund in drei
Stufen (10, 100, 1000 Iterationen pro Pixel), erst grob, dann fein, und
fängt bei jeder Änderung neu an. Im Bild verschiebt Ziehen die Kamera, das
Mausrad zoomt. Strg+Z/Strg+Y macht Änderungen rückgängig bzw. wiederholt
sie. Unter „Format“ steht die Bildgröße (mit Vorlagen für A2 bis A4 bei
360 ppi); sie bestimmt das Seitenverhältnis der Vorschau und wird mit der
Szene gespeichert.

„Datei → Bild rendern …“ rendert in Druckgröße als 16-Bit-TIFF oder -PNG,
im Hintergrund, mit Fortschrittsbalken und Knopf zum Abbrechen. „Datei → Speichern als …“
schreibt die Szene als JSON, die `flame-cli` ebenso rendern kann.

![Der Editor](docs/editor.jpg)

Unter „Palette“ lässt sich der Farbverlauf bearbeiten: Doppelklick in den
Verlauf setzt einen Stützpunkt, die Dreiecke darunter lassen sich ziehen,
ein Klick wählt einen aus (dann mit Farbwähler, Position und „Entfernen“).
Dazu Vorlagen (Feuer, Eis, Gold …), „Zufall“, „Umkehren“ und Regler für
Farbton, Sättigung und Helligkeit des ganzen Verlaufs. Importierte Paletten
(256 Farben aus der .flame-Datei) werden dafür durch wenige Stützpunkte
nachgebildet; solange man nichts verändert, bleibt die Palette unangetastet.

![Paletten-Editor](docs/palette.jpg)

„Bearbeiten → Varianten …“ zeigt neun neue Szenen auf einmal, ähnlich wie
`flam3-genome`: „Zufall“ würfelt ganz neue, „Mutieren“ verändert die
aktuelle Szene an je einer Stelle (Form, Variation, Farben, Palette,
Symmetrie …), „Kreuzen mit …“ mischt sie mit einer zweiten aus einer Datei.
Ein Klick übernimmt eine Variante, Strg+Z holt die vorige Szene zurück.
Langweilige Ergebnisse (ein Punkt, eine dünne Linie, grauer Brei) werden
vorher aussortiert. Gewürfelt wird nach Erfahrungswerten (welche
Variationen, welche Parameter, eher zusammenziehende Affinen), und unter
mehreren brauchbaren Kandidatinnen gewinnt die mit mehr Kontrast, Detail,
Farbe und Schwerpunkt. Vorher (links) und nachher (rechts), je 16
Zufallsszenen mit denselben Seeds:

![Zufallsszenen vorher und nachher](docs/genom-vorher-nachher.jpg)

![Varianten der Spirale](docs/varianten.jpg)

**Lernen aus der Wahl:** Jeder Klick im Varianten-Fenster ist ein Urteil.
Der Editor merkt sich, welche Variationen in der gewählten Szene steckten
und welche in den anderen, und würfelt künftig öfter, was gefiel, und
seltener, was immer liegen blieb. Damit kein Tunnelblick entsteht:

- Kein Faktor wird kleiner als ¼ oder größer als 4, nichts verschwindet ganz.
- Die letzten Plätze im Raster (Regler „Neuland“, Standard 2) bevorzugen,
  was bisher selten zu sehen war, egal ob es gefiel. Sie tragen ein Schild.
- Ältere Wahlen verblassen; nach gut 20 Runden zählt eine nur noch halb.

Unter „Gelernt“ steht, was das Genom bisher mag. Dort lässt sich das Lernen
auch abschalten oder alles vergessen. Gespeichert wird es in
`vorlieben.json` im Konfigurationsordner (Windows `%APPDATA%\fraktal-flame`,
Linux `~/.config/fraktal-flame`, macOS `~/Library/Application Support/fraktal-flame`).

![Varianten mit Neuland-Plätzen und dem Abschnitt „Gelernt“](docs/varianten-gelernt.jpg)

Dasselbe auf der Kommandozeile, mit `--seed` reproduzierbar:

```sh
cargo run --release -p flame-cli -- genome random -o neu.json --size 4961x7016
cargo run --release -p flame-cli -- genome mutate neu.json -o neu2.json --seed 7
cargo run --release -p flame-cli -- genome cross neu.json examples/spiral.flame -o kind.json
```

Unter Linux braucht der Editor die Pakete `libxkbcommon-x11-0` und
`libgl1` (bzw. die Wayland-Gegenstücke).

### Animation

`flame-cli animate` rendert eine Animation als Video oder Bildfolge. Jedes
Schlüsselbild dreht sich einmal im Kreis (die Affinen drehen sich um 360°,
danach sieht die Szene wieder gleich aus) und blendet dann ins nächste über.
Mit `--closed` geht es am Ende zurück zum ersten, für eine Endlosschleife.

```sh
cargo run --release -p flame-cli -- animate a.json b.json c.flame -o film.mp4 \
    --loop-frames 120 --transition-frames 60 --closed --width 1920 --gpu
```

Endet `-o` auf `.mp4` oder `.mkv`, entsteht ein H.264-Video (Qualität mit
`--crf`, Standard 18), bei `.mov` ProRes 422 HQ für den Schnitt; `--fps`
setzt die Bildrate. Dafür muss [ffmpeg](https://ffmpeg.org) installiert
sein (Windows: `winget install ffmpeg`). Sonst ist `-o` ein Ordner für
16-Bit-Einzelbilder; dort setzt ein abgebrochener Lauf mit
`--skip-existing` fort. `--start`/`--end` teilen die Arbeit auf. Jedes Bild nutzt denselben Zufallsstartwert, damit
das Rauschen weniger flimmert.

![Ausschnitt einer Animation: Drehung, Übergang, Drehung](docs/animation.jpg)

**Verlauf der Übergänge:** Standard ist `--curve smooth`: Jeder Übergang
blendet zwei Schlüsselbilder ineinander, fährt weich an und bremst weich
ab. Die Bewegung hält dabei an jedem Schlüsselbild kurz an. Mit
`--curve catmull-rom` läuft sie stattdessen als Spline über die Nachbarn
hinweg ohne Knick und Halt durch alle Schlüsselbilder, am besten mit
`--loop-frames 0`. Im Editor heißt die Wahl „Verlauf“.

![Eine Zahl der Szene über die Zeit: der Spline läuft gleichmäßig durch die Schlüsselbilder, der bisherige Übergang macht Treppenstufen](docs/kurven.png)

**Bewegungsunschärfe:** `--motion-blur 8` rendert pro Bild acht Zeitpunkte
in dasselbe Histogramm, wie eine Kamera mit offenem Verschluss. Schnelle
Teile verschmieren, die Bewegung wirkt im Video flüssiger. Das kostet keine
Zeit, die Iterationen werden nur auf die Zeitpunkte verteilt. `--shutter`
(Standard 0,5) ist die Verschlusszeit als Anteil eines Bildes. Bei sehr
schneller Bewegung sieht man einzelne Kopien; dann helfen mehr Zeitpunkte.

![Links ohne, rechts mit Bewegungsunschärfe (12 Zeitpunkte, Verschluss 1)](docs/bewegungsunschaerfe.jpg)

**Im Editor:** *Animation → Zeitleiste* blendet unten eine Zeitleiste ein.
„+ Szene anhängen“ nimmt die Szene im Editor als Schlüsselbild auf; ein
Klick auf ein Schlüsselbild springt dorthin, holt es zum Bearbeiten in den
Editor oder ersetzt es durch die bearbeitete Fassung. Mit dem
Schieberegler oder „Abspielen“ zeigt die Vorschau die Animation (beim
Abspielen in der schnellsten Vorschaustufe). „Speichern …“ legt die ganze
Animation als JSON ab; die Datei lässt sich im Editor wieder öffnen und
auch direkt an `flame-cli animate` geben, etwa für einen langen Lauf über
Nacht. Ihre Einstellungen gelten dort, soweit auf der Kommandozeile nichts
anderes steht. „Video rendern …“ erzeugt das Video aus dem Editor heraus.

![Editor mit Zeitleiste: drei Schlüsselbilder, Bild 164 in der Vorschau](docs/zeitleiste.jpg)

### Referenzbilder

`cargo test` rendert die Szenen in `crates/flame-core/tests/reference.rs`
klein und vergleicht sie mit gespeicherten Bildern (gemittelt über 4×4-Blöcke,
mit Toleranz für das Zufallsrauschen). Ändert sich das Bild absichtlich,
werden die Referenzen so neu geschrieben:

```sh
FLAME_UPDATE_REFERENCES=1 cargo test -p flame-core --test reference
```

Bei einer Abweichung liegen das neue Bild und ein verstärktes Differenzbild
in `target/tmp/reference/`.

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
4. Druck: 360/720 ppi, 16-Bit-TIFF mit ICC-Profil, Checkpoints (fertig)
5. Ausbau der Variationen (Portierung aus Fractorium und flam3); alle 99 aus flam3 sind da
6. Animation und MP4-Export: Überblenden und Drehen als Bildfolge ist da, ebenso Videos direkt über ffmpeg, Bewegungsunschärfe, eine Zeitleiste im Editor und Catmull-Rom-Kurven über mehrere Schlüsselbilder

## Lizenz

GPL-3.0-or-later, siehe [LICENSE](LICENSE). Code, der aus Fractorium oder
flam3 übernommen oder übersetzt wird, nennt seine Quelle im Kommentar.
