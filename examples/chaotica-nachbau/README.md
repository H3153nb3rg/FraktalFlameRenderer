# Nachbauten der Chaotica-Beispielbilder

Drei `.flame`-Dateien, die die Bauart und Stimmung der Chaotica-Beispielbilder
nachempfinden, als Ausgangspunkt zum Weiterarbeiten im Editor. Es sind keine
exakten Kopien: Die Originalparameter sind nicht bekannt, die Szenen sind von
Hand aus dem Bild erschlossen. Jede Transformation ist in der Datei
kommentiert. Die Originalbilder liegen bewusst nicht im Repo (fremde Urheberrechte).

| Datei | Original | Idee |
| --- | --- | --- |
| `pfauenboegen.flame` | Querformat, blaugraue Bögen, oben orange | Kreisspiegelung `z → -1/z` plus Verschiebungen um ±1 (Modulgruppe) ergibt Reihen von Bögen; eine `julia`-Transformation füllt sie mit Federmustern, ein Final Transform streckt sie in die Höhe. Eine winzige `bubble`-Kugel auf dem Einheitskreis wird von der Spiegelung zu Perlenketten entlang der Bögen vervielfältigt. |
| `kachelringe.flame` | Hochformat, Kacheln in Ringen, Pastell | Ein Sierpinski-Teppich wird als Streifen gekachelt und vom Final Transform `exponential` zu Ringen aufgewickelt. Der Teppich hat eine grobe und eine feine Ebene (je 8 Transformationen) plus eine Füll-Transformation fürs Mittelloch: Große und mittlere Löcher bleiben dunkel, feinere werden orange und blau getönte Kachelfelder. |
| `blasenspirale.flame` | Strudel aus Blasen mit türkisen Rändern | Ein Wirbelmuster (fünfarmig durch eine 72°-Drehung, mit türkisen `swirl`-Locken und `waves`-Wellenlinien) wird mit `eyefish` in eine leicht eiförmige Blase gelegt (Inneres und Rand getrennt gefärbt), die Blasen werden gekachelt und mit `exponential` zu einer Doyle-Spirale aufgewickelt. |

![Pfauenbögen](pfauenboegen.jpg)
![Kachelringe](kachelringe.jpg)
![Blasenspirale](blasenspirale.jpg)

## Was (noch) fehlt

- Kachelringe: Das Original hat mehrere Ringzentren, die sich überlagern. Ein Versuch mit `mobius` nach dem Aufwickeln (über Xaos statt Final Transform) lief, die zusätzlichen Ringe wurden aber viel zu blass; deshalb ist er nicht drin.
- Pfauenbögen: Die gestreiften Bänder und die runden statt spitzen Bögen fehlen.
- Blasenspirale: Die Blasen überdecken sich im Original wie undurchsichtige Tropfen; Flames addieren Licht, so dass Überlappungen durchscheinen.

## Rendern

```sh
cargo run --release -p flame-cli -- render examples/chaotica-nachbau/pfauenboegen.flame -o pfauenboegen.png --width 1920 -q 800
cargo run --release -p flame-cli -- render examples/chaotica-nachbau/kachelringe.flame -o kachelringe.png --width 1200 -q 800
cargo run --release -p flame-cli -- render examples/chaotica-nachbau/blasenspirale.flame -o blasenspirale.png --width 1600 -q 800
```

## Der Trick hinter Kachelringen und Blasenspirale

Ein Final Transform wie `exponential` macht aus einem gekachelten Streifen
Ringe: Die x-Richtung wird zum Radius, die y-Richtung zum Winkel. Zwei Dinge
sind dabei nicht selbstverständlich:

1. **Kacheln ohne Verschmieren.** Würde man Teppich und Verschiebungen einfach
   mischen, schrumpft der nächste Teppich-Schritt jede Verschiebung auf ein
   Drittel, und die Löcher laufen zu. Deshalb steuert Xaos (`chaos`) die
   Reihenfolge: Teppich → Verschiebungen → `modulus` (holt den Punkt in die
   Grundzelle zurück) → Teppich. Gezeichnet werden nur die verschobenen
   Punkte (`opacity="0"` bei allen anderen).
2. **Gleichmäßige Helligkeit.** Innen werden die Ringe kleiner, die Punkte
   drängen sich dort. Das Gewicht der Verschiebung „einen Ring nach innen“
   (Xaos-Eintrag `w`) ist so gewählt, dass die Zahl der Punkte pro Ring im
   gleichen Maß abnimmt wie seine Fläche: `w / (w + 1) ≈ e^(−4π/n)` bei `n`
   Kacheln pro Umlauf. Größeres `w` macht die Mitte heller, kleineres dunkler.

Die Kachelzahl pro Umlauf steckt im Final Transform: Bei `n` Kacheln ist
`coefs="-π/n 0 0 1/n 1 0"`; der Faktor π in x hält die Kacheln quadratisch.
