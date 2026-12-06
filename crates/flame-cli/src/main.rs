//! Kommandozeilen-Renderer.
//!
//! ```text
//! flame-cli info   <datei>                 Szene prüfen und beschreiben
//! flame-cli render <datei> -o bild.tif     Szene rendern, .tif oder .png (--gpu)
//! flame-cli genome random -o neu.json      neue Zufallsszene
//! flame-cli genome mutate <datei> -o …     Szene an einer Stelle verändern
//! flame-cli genome cross <a> <b> -o …      zwei Szenen kreuzen
//! flame-cli animate <a> <b> … -o film.mp4  Animation als Video oder Bildfolge
//! ```
//!
//! Lange Renders mit `--checkpoint render.ckpt`: Der Stand wird alle 10 %
//! gespeichert, Strg+C speichert und beendet. Derselbe Befehl noch einmal
//! setzt dort fort.
//!
//! `<datei>` ist eine Szene im eigenen JSON-Format oder eine flam3-Datei
//! (`.flame`/`.flam3`). Die Argumente beschreibt `clap` über die Structs unten:
//! Jedes Feld wird zu einer Option, der Doc-Kommentar zum Hilfetext.

mod bar;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use flame_core::Scene;
use flame_core::animation::{Animation, Curve, MotionBlur, Sequence};
use flame_core::checkpoint::Checkpoint;
use flame_core::export::{Format, save_image};
use flame_core::genome;
use flame_core::icc::srgb_profile;
use flame_core::import::flam3::{self, ImportReport};
use flame_core::render::{RenderSettings, render_with_progress};
use flame_core::rng::Rng;
use flame_core::tonemap::{Image, tone_map_with_progress};
use flame_core::video::{VideoSettings, VideoWriter, is_video_path};
use flame_gpu::GpuRenderer;

/// In so vielen Abschnitten rechnet ein Render mit Checkpoint; nach jedem
/// wird gespeichert.
const SEGMENTS: u64 = 10;

/// Wird bei Strg+C gesetzt. Eine `static`-Variable gibt es genau einmal im
/// Programm; ein Atomic darf man ohne `unsafe` und ohne Sperre von jedem
/// Thread aus lesen und schreiben, auch aus dem Signal-Handler.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

#[derive(Parser)]
#[command(version, about = "Fractal-Flame-Renderer (CPU-Referenz)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Szene laden, prüfen und zusammenfassen.
    Info {
        /// Szene (.json) oder flam3-Datei (.flame/.flam3).
        file: PathBuf,
    },
    /// Szene rendern und als 16-Bit-TIFF oder -PNG speichern.
    Render(RenderArgs),
    /// Neue Szenen erzeugen (wie flam3-genome); Ausgabe als JSON-Szene.
    Genome {
        #[command(subcommand)]
        action: GenomeAction,
        /// Ausgabedatei (.json).
        #[arg(short, long, global = true)]
        output: Option<PathBuf>,
        /// Startwert für den Zufall; gleicher Wert, gleiche Szene.
        #[arg(long, global = true, default_value_t = 1)]
        seed: u64,
    },
    /// Animation als Bildfolge rendern: jedes Schlüsselbild einmal im Kreis
    /// drehen, dann ins nächste überblenden.
    Animate(AnimateArgs),
}

#[derive(Args)]
struct AnimateArgs {
    /// Schlüsselbilder: Szenen (.json) oder flam3-Dateien. Enthält eine
    /// flam3-Datei mehrere Flames, werden alle der Reihe nach verwendet.
    /// Auch eine im Editor gespeicherte Animation (.json) geht; deren
    /// Einstellungen gelten dann, soweit unten nichts anderes angegeben ist.
    #[arg(required = true)]
    files: Vec<PathBuf>,
    /// Videodatei (.mp4, .mkv oder .mov, braucht ffmpeg) oder ein Ordner
    /// für die einzelnen Bilder (bild_00000.png, bild_00001.png, …).
    #[arg(short, long)]
    output: PathBuf,
    /// Bilder pro Sekunde (nur für Videos) [Standard: 30].
    #[arg(long)]
    fps: Option<f64>,
    /// Qualität für .mp4/.mkv: kleiner ist besser und größer, 18 sieht aus
    /// wie das Original.
    #[arg(long, default_value_t = 18)]
    crf: u32,
    /// Dateiformat der Einzelbilder: png oder tif.
    #[arg(long, default_value = "png")]
    format: String,
    /// Bilder für eine volle Drehung je Schlüsselbild (0 = nicht drehen)
    /// [Standard: 120].
    #[arg(long)]
    loop_frames: Option<u32>,
    /// Bilder für den Übergang zum nächsten Schlüsselbild [Standard: 60].
    #[arg(long)]
    transition_frames: Option<u32>,
    /// Am Ende zurück zum ersten Schlüsselbild (Endlosschleife).
    #[arg(long)]
    closed: bool,
    /// Verlauf der Übergänge: smooth (je zwei Schlüsselbilder, hält bei
    /// jedem kurz an) oder catmull-rom (läuft ohne Knick durch alle
    /// hindurch) [Standard: smooth].
    #[arg(long)]
    curve: Option<String>,
    /// Breite in Pixeln.
    #[arg(long, default_value_t = 1280)]
    width: u32,
    /// Höhe in Pixeln. Ohne Angabe: Seitenverhältnis des ersten
    /// Schlüsselbilds, sonst quadratisch.
    #[arg(long)]
    height: Option<u32>,
    /// Iterationen pro Pixel.
    #[arg(short, long, default_value_t = 100.0)]
    quality: f64,
    /// Oversampling je Achse.
    #[arg(long, default_value_t = 1)]
    oversample: u32,
    /// Startwert für den Zufall, für jedes Bild derselbe. Dadurch flimmert
    /// das Rauschen weniger von Bild zu Bild.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Nur ab diesem Bild rendern (zum Aufteilen auf mehrere Läufe).
    #[arg(long, default_value_t = 0)]
    start: u32,
    /// Nur bis vor dieses Bild rendern.
    #[arg(long)]
    end: Option<u32>,
    /// Bilder überspringen, die es im Ordner schon gibt. So setzt ein
    /// abgebrochener Lauf einfach fort. Nur für Einzelbilder.
    #[arg(long)]
    skip_existing: bool,
    /// Bewegungsunschärfe: so viele Zeitpunkte pro Bild (1 = aus). Kostet
    /// keine Zeit, die Iterationen werden nur aufgeteilt; ab etwa 8 wirkt
    /// die Bewegung flüssig [Standard: 1].
    #[arg(long)]
    motion_blur: Option<u32>,
    /// Verschlusszeit für die Bewegungsunschärfe als Anteil eines Bildes
    /// (0,5 wie beim Film, 1 = bis zum nächsten Bild) [Standard: 0,5].
    #[arg(long)]
    shutter: Option<f64>,
    /// Auf der Grafikkarte rendern (wgpu) statt auf der CPU.
    #[arg(long)]
    gpu: bool,
}

#[derive(Subcommand)]
enum GenomeAction {
    /// Eine ganz neue Zufallsszene.
    Random {
        /// Seitenverhältnis als Bildgröße, z. B. `--size 4961x7016`.
        #[arg(long, value_parser = parse_size)]
        size: Option<[u32; 2]>,
    },
    /// Eine Szene an einer zufälligen Stelle verändern.
    Mutate {
        /// Szene (.json) oder flam3-Datei.
        file: PathBuf,
    },
    /// Zwei Szenen kreuzen: Anfang von `a`, Ende von `b`.
    Cross { a: PathBuf, b: PathBuf },
}

/// „4961x7016“ → [4961, 7016]. clap ruft das für `--size` auf.
fn parse_size(text: &str) -> Result<[u32; 2], String> {
    let (w, h) = text
        .split_once(['x', 'X', '×'])
        .ok_or("Format: BREITExHÖHE, z. B. 1600x1200")?;
    let w: u32 = w.trim().parse().map_err(|_| "Breite ist keine Zahl")?;
    let h: u32 = h.trim().parse().map_err(|_| "Höhe ist keine Zahl")?;
    if w == 0 || h == 0 {
        return Err("Breite und Höhe müssen größer als 0 sein".into());
    }
    Ok([w, h])
}

#[derive(Args)]
struct RenderArgs {
    /// Szene (.json) oder flam3-Datei (.flame/.flam3).
    file: PathBuf,
    /// Ausgabedatei: .tif/.tiff (für den Druck) oder .png, je 16 Bit pro Kanal.
    #[arg(short, long)]
    output: PathBuf,
    /// Breite in Pixeln.
    #[arg(long, default_value_t = 1200)]
    width: u32,
    /// Höhe in Pixeln. Ohne Angabe: Seitenverhältnis aus der Szene (`size`),
    /// sonst quadratisch.
    #[arg(long)]
    height: Option<u32>,
    /// Iterationen pro Pixel. Mehr heißt weniger Rauschen und längere Laufzeit.
    #[arg(short, long, default_value_t = 200.0)]
    quality: f64,
    /// Oversampling je Achse (1 bis 4 sind üblich).
    #[arg(long, default_value_t = 2)]
    oversample: u32,
    /// Startwert für den Zufallsgenerator.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Auflösung für den Druck, wird nur in die Datei geschrieben.
    #[arg(long)]
    dpi: Option<f64>,
    /// Kein sRGB-Farbprofil (ICC) in die Datei schreiben.
    #[arg(long)]
    no_icc: bool,
    /// Welche Flame aus einer flam3-Datei mit mehreren (ab 0).
    #[arg(long, default_value_t = 0)]
    index: usize,
    /// Radius der Dichteschätzung in Pixeln (überschreibt die Szene; 0 = aus).
    #[arg(long)]
    estimator_radius: Option<f64>,
    /// Radius des Rekonstruktionsfilters in Pixeln (überschreibt die Szene).
    #[arg(long)]
    filter_radius: Option<f64>,
    /// Speicher für Histogramme in GiB; begrenzt die Zahl paralleler Threads.
    #[arg(long, default_value_t = 4.0)]
    memory_gib: f64,
    /// Auf der Grafikkarte rendern (wgpu) statt auf der CPU.
    #[arg(long)]
    gpu: bool,
    /// Zwischenstand in diese Datei schreiben (alle 10 % und bei Strg+C).
    /// Gibt es sie schon, wird dort fortgesetzt. Nach dem fertigen Bild wird
    /// sie gelöscht.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    // Alle Fehler landen als Text hier; `Box<dyn Error>` wäre die Alternative,
    // aber für eine CLI reicht eine lesbare Meldung.
    let result = match cli.command {
        Command::Info { file } => info(&file),
        Command::Render(args) => render_command(&args),
        Command::Genome {
            action,
            output,
            seed,
        } => genome_command(&action, output.as_deref(), seed),
        Command::Animate(args) => animate_command(&args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("Fehler: {msg}");
            ExitCode::FAILURE
        }
    }
}

/// Eine geladene Szene plus das, was nur flam3-Dateien mitbringen.
struct Loaded {
    scene: Scene,
    report: Option<ImportReport>,
}

/// Lädt alle Szenen einer Datei (JSON enthält genau eine).
/// Eine im Editor gespeicherte Animation, falls `path` eine ist; `None` bei
/// allem anderen (Szene, flam3-Datei). Erkannt am Feld `keys`.
fn load_animation(path: &Path) -> Option<Result<Animation, String>> {
    let is_json = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if !is_json {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    // Erst nur nachsehen, ob es `keys` gibt; `serde_json::Value` ist JSON
    // ohne festen Aufbau.
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    value.get("keys")?;
    let animation = serde_json::from_value::<Animation>(value)
        .map_err(|e| format!("{}: {e}", path.display()))
        .and_then(|a| {
            a.validate()
                .map(|()| a)
                .map_err(|e| format!("{}: {e}", path.display()))
        });
    Some(animation)
}

fn load(path: &Path) -> Result<Vec<Loaded>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let is_flam3 = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("flame") || e.eq_ignore_ascii_case("flam3"));

    let loaded = if is_flam3 {
        flam3::parse_flam3(&text)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .into_iter()
            .map(|f| Loaded {
                scene: f.scene,
                report: Some(f.report),
            })
            .collect()
    } else {
        let scene: Scene = serde_json::from_str(&text)
            .map_err(|e| format!("{}: ungültiges JSON: {e}", path.display()))?;
        vec![Loaded {
            scene,
            report: None,
        }]
    };

    for l in &loaded {
        l.scene
            .validate()
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(loaded)
}

fn info(path: &Path) -> Result<(), String> {
    for (i, l) in load(path)?.iter().enumerate() {
        println!("[{i}]");
        print_scene(&l.scene);
        if let Some([w, h]) = l.scene.size {
            println!("Bildgröße in der Datei: {w} × {h}");
        }
        if let Some(report) = &l.report {
            print_report(report);
        }
        println!();
    }
    Ok(())
}

fn genome_command(action: &GenomeAction, output: Option<&Path>, seed: u64) -> Result<(), String> {
    let output = output.ok_or("bitte mit -o angeben, wohin die Szene soll")?;
    let mut rng = Rng::new(seed);
    // Die erste Flame einer Datei; `into_iter().next()` nimmt sie heraus.
    let first = |path: &Path| -> Result<Scene, String> {
        load(path)?
            .into_iter()
            .next()
            .map(|l| l.scene)
            .ok_or_else(|| format!("{}: keine Flame gefunden", path.display()))
    };
    let scene = match action {
        GenomeAction::Random { size } => genome::random(&mut rng, *size),
        GenomeAction::Mutate { file } => {
            let (scene, what) = genome::mutate(&first(file)?, &mut rng);
            println!("Verändert: {}", what.name());
            scene
        }
        GenomeAction::Cross { a, b } => genome::crossover(&first(a)?, &first(b)?, &mut rng),
    };
    let score = genome::score(&scene);
    println!(
        "Bedeckung {:.0} %, im Bild {:.0} %, Struktur {:.3}{}",
        score.coverage * 100.0,
        score.inside * 100.0,
        score.structure,
        if score.is_good() {
            ""
        } else {
            " (nichts Besseres gefunden)"
        }
    );
    let json = serde_json::to_string_pretty(&scene).map_err(|e| e.to_string())?;
    std::fs::write(output, json).map_err(|e| format!("{}: {e}", output.display()))?;
    println!("Gespeichert: {}", output.display());
    Ok(())
}

fn animate_command(args: &AnimateArgs) -> Result<(), String> {
    let extension = match args.format.to_ascii_lowercase().as_str() {
        "png" => "png",
        "tif" | "tiff" => "tif",
        other => return Err(format!("--format {other}: bitte png oder tif")),
    };
    // Alle Schlüsselbilder aller Dateien, in Reihenfolge. Die erste
    // gespeicherte Animation liefert die Einstellungen, sonst die Standardwerte.
    let mut keys: Vec<Scene> = Vec::new();
    let mut base: Option<Animation> = None;
    for path in &args.files {
        match load_animation(path) {
            Some(animation) => {
                let animation = animation?;
                keys.extend(animation.keys.iter().cloned());
                // `get_or_insert` setzt nur, wenn noch nichts drin ist.
                base.get_or_insert(animation);
            }
            None => keys.extend(load(path)?.into_iter().map(|l| l.scene)),
        }
    }
    let base = base.unwrap_or(Animation {
        closed: false,
        ..Animation::default()
    });
    // Angaben auf der Kommandozeile gewinnen. `Option::unwrap_or` nimmt den
    // Wert aus der Animation, wenn die Option fehlt.
    let sequence = Sequence {
        loop_frames: args.loop_frames.unwrap_or(base.loop_frames),
        transition_frames: args.transition_frames.unwrap_or(base.transition_frames),
        closed: args.closed || base.closed,
        curve: match args.curve.as_deref() {
            None => base.curve,
            Some("smooth") => Curve::Smooth,
            Some("catmull-rom") => Curve::CatmullRom,
            Some(other) => {
                return Err(format!("--curve: smooth oder catmull-rom, nicht „{other}“"));
            }
        },
    };
    let fps = args.fps.unwrap_or(base.fps);
    let blur = MotionBlur {
        samples: args.motion_blur.unwrap_or(base.motion_blur),
        shutter: args.shutter.unwrap_or(base.shutter),
    };
    if blur.samples == 0 || !(0.0..=1.0).contains(&blur.shutter) {
        return Err("--motion-blur muss mindestens 1 sein, --shutter zwischen 0 und 1".into());
    }
    if keys.is_empty() {
        return Err("keine Schlüsselbilder".into());
    }
    let total = sequence.frame_count(keys.len());
    if total == 0 {
        return Err("keine Bilder: --loop-frames und --transition-frames sind 0".into());
    }
    let end = args.end.unwrap_or(total).min(total);

    let height = args.height.unwrap_or_else(|| match keys[0].size {
        Some([w, h]) => (f64::from(args.width) * f64::from(h) / f64::from(w)).round() as u32,
        None => args.width,
    });
    if args.width == 0 || height == 0 || args.oversample == 0 {
        return Err("Breite, Höhe und Oversampling müssen größer als 0 sein".into());
    }
    let settings = RenderSettings {
        width: args.width,
        height,
        oversample: args.oversample,
        quality: args.quality,
        seed: args.seed,
        ..RenderSettings::default()
    };
    // Entweder ein Video oder ein Ordner voller Einzelbilder.
    let mut video = if is_video_path(&args.output) {
        if args.skip_existing {
            return Err("--skip-existing geht nur mit Einzelbildern, nicht mit einem Video".into());
        }
        if !fps.is_finite() || fps <= 0.0 {
            return Err("--fps muss größer als 0 sein".into());
        }
        let video_settings = VideoSettings {
            width: settings.width,
            height: settings.height,
            fps,
            crf: args.crf,
        };
        // Schon vor dem ersten Bild starten: Fehlt ffmpeg, merkt man das
        // sofort und nicht erst nach dem Rendern.
        Some(VideoWriter::start(&args.output, video_settings).map_err(|e| e.to_string())?)
    } else {
        std::fs::create_dir_all(&args.output)
            .map_err(|e| format!("{}: {e}", args.output.display()))?;
        None
    };
    let gpu = if args.gpu {
        let gpu = GpuRenderer::new().map_err(|e| e.to_string())?;
        println!("Grafikkarte: {}", gpu.adapter_name);
        Some(gpu)
    } else {
        None
    };
    println!(
        "{} Schlüsselbild(er), {total} Bilder, {} × {} px; rendere {}–{}",
        keys.len(),
        settings.width,
        settings.height,
        args.start,
        end.saturating_sub(1)
    );

    let start_all = Instant::now();
    for frame in args.start..end {
        let path = args.output.join(format!("bild_{frame:05}.{extension}"));
        if video.is_none() && args.skip_existing && path.exists() {
            continue;
        }
        let start = Instant::now();
        let scene = sequence.frame(&keys, frame);
        // Ohne Bewegungsunschärfe ist das genau eine Szene, das Bild selbst.
        let samples = sequence.blurred(&keys, frame, blur);
        let image = match &gpu {
            Some(gpu) => {
                gpu.render_image_blurred(&scene, &samples, &settings, &())
                    .map_err(|e| e.to_string())?
                    .image
            }
            None => {
                let out = flame_core::render::render_blurred(&samples, &settings, &());
                flame_core::tonemap::tone_map(&out.histogram, &scene, &settings)
            }
        };
        match &mut video {
            Some(video) => video.push(&image).map_err(|e| e.to_string())?,
            // Kein Farbprofil: Schnittprogramme nehmen ohnehin sRGB an.
            None => save_image(&image, &path, None, None).map_err(|e| e.to_string())?,
        }
        println!(
            "  Bild {frame}/{} ({:.2} s)",
            total - 1,
            start.elapsed().as_secs_f64()
        );
    }
    let seconds = start_all.elapsed().as_secs_f64();
    if let Some(video) = video {
        let frames = video.frames();
        video.finish().map_err(|e| e.to_string())?;
        println!(
            "Fertig in {seconds:.1} s: {} ({frames} Bilder, {:.1} s Video)",
            args.output.display(),
            frames as f64 / fps
        );
        return Ok(());
    }
    println!("Fertig in {seconds:.1} s. Ein Video daraus, z. B. mit ffmpeg:");
    println!(
        "  ffmpeg -framerate 30 -i {}/bild_%05d.{extension} -c:v libx264 -pix_fmt yuv420p -crf 18 animation.mp4",
        args.output.display()
    );
    Ok(())
}

fn render_command(args: &RenderArgs) -> Result<(), String> {
    // Format früh prüfen, damit ein Tippfehler nicht erst nach dem Rendern auffällt.
    Format::from_path(&args.output).map_err(|e| e.to_string())?;
    let mut all = load(&args.file)?;
    let count = all.len();
    if args.index >= count {
        return Err(format!(
            "--index {} gibt es nicht, die Datei hat {count} Flame(s)",
            args.index
        ));
    }
    // `swap_remove` holt das Element heraus, ohne es zu kopieren.
    let mut loaded = all.swap_remove(args.index);

    // Überschreibungen von der Kommandozeile; `if let` greift nur, wenn die
    // Option angegeben wurde.
    if let Some(r) = args.estimator_radius {
        loaded.scene.filter.estimator_radius = r;
        loaded.scene.filter.estimator_minimum = loaded.scene.filter.estimator_minimum.min(r);
    }
    if let Some(r) = args.filter_radius {
        loaded.scene.filter.spatial_radius = r;
    }
    loaded.scene.validate().map_err(|e| e.to_string())?;

    if let Some(report) = &loaded.report
        && !report.is_lossless()
    {
        println!("Achtung, Import unvollständig:");
        print_report(report);
    }

    let height = args.height.unwrap_or_else(|| match loaded.scene.size {
        Some([w, h]) => (f64::from(args.width) * f64::from(h) / f64::from(w)).round() as u32,
        None => args.width,
    });
    if args.width == 0 || height == 0 || args.oversample == 0 {
        return Err("Breite, Höhe und Oversampling müssen größer als 0 sein".into());
    }

    let settings = RenderSettings {
        width: args.width,
        height,
        oversample: args.oversample,
        quality: args.quality,
        seed: args.seed,
        memory_budget: (args.memory_gib * (1u64 << 30) as f64) as u64,
    };

    let scene = &loaded.scene;
    println!(
        "Rendere „{}“: {} × {} px, Oversampling {}, {:.1} Mio. Iterationen",
        scene.name,
        settings.width,
        settings.height,
        settings.oversample,
        settings.total_iterations() as f64 / 1e6
    );

    let gpu = if args.gpu {
        let gpu = GpuRenderer::new().map_err(|e| e.to_string())?;
        println!("  Grafikkarte: {}", gpu.adapter_name);
        Some(gpu)
    } else {
        None
    };

    let image = match &args.checkpoint {
        Some(path) => {
            // `?` gibt einen Fehler weiter, `let … else` beendet bei `None`
            // (abgebrochen) die Funktion ohne Bild.
            let Some(image) = render_with_checkpoint(scene, &settings, gpu.as_ref(), path)? else {
                return Ok(());
            };
            image
        }
        None => render_at_once(scene, &settings, gpu.as_ref())?,
    };

    let start = Instant::now();
    // Ohne `--no-icc` bekommt das Bild ein sRGB-Profil mit.
    let icc = (!args.no_icc).then(srgb_profile);
    save_image(&image, &args.output, args.dpi, icc.as_deref()).map_err(|e| e.to_string())?;
    println!(
        "  Gespeichert: {} ({:.2} s)",
        args.output.display(),
        start.elapsed().as_secs_f64()
    );
    if let Some(path) = &args.checkpoint {
        // Das Bild ist sicher gespeichert, der (große) Checkpoint wird nicht
        // mehr gebraucht.
        std::fs::remove_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

/// Rendern in einem Stück, ohne Checkpoint.
fn render_at_once(
    scene: &Scene,
    settings: &RenderSettings,
    gpu: Option<&GpuRenderer>,
) -> Result<Image, String> {
    let bar = bar::Bar::new();
    if let Some(gpu) = gpu {
        let out = gpu
            .render_image(scene, settings, &bar)
            .map_err(|e| e.to_string())?;
        println!(
            "  Chaos Game (GPU): {:.2} s, {} Übertragung(en)",
            out.chaos_seconds, out.flushes
        );
        println!(
            "  Dichteschätzung und Tone Mapping (GPU): {:.2} s",
            out.post_seconds
        );
        return Ok(out.image);
    }
    let start = Instant::now();
    let out = render_with_progress(scene, settings, &bar);
    println!(
        "  Chaos Game: {:.2} s mit {} Thread(s), {} Neustarts",
        start.elapsed().as_secs_f64(),
        out.workers,
        out.restarts
    );
    let start = Instant::now();
    let image = tone_map_with_progress(&out.histogram, scene, settings, &bar);
    println!(
        "  Dichteschätzung und Tone Mapping: {:.2} s",
        start.elapsed().as_secs_f64()
    );
    Ok(image)
}

/// Rendern in Abschnitten mit Checkpoint. `Ok(None)`: mit Strg+C
/// abgebrochen, der Stand ist gespeichert.
fn render_with_checkpoint(
    scene: &Scene,
    settings: &RenderSettings,
    gpu: Option<&GpuRenderer>,
    path: &Path,
) -> Result<Option<Image>, String> {
    let mut checkpoint = if path.exists() {
        let cp = Checkpoint::load(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !cp.matches(scene, settings) {
            return Err(format!(
                "{} gehört zu einer anderen Szene oder anderen Einstellungen; \
                 bitte löschen oder einen anderen Namen wählen",
                path.display()
            ));
        }
        println!(
            "  Setze fort bei {:.0} % ({})",
            percent(&cp),
            path.display()
        );
        cp
    } else {
        Checkpoint::new(scene, settings)
    };

    // Strg+C: Beim ersten Mal nur den Schalter setzen, damit der Renderer
    // sauber aufhört und gespeichert wird. Beim zweiten Mal sofort beenden
    // (130 ist der übliche Exit-Code nach Strg+C).
    ctrlc::set_handler(|| {
        if INTERRUPTED.swap(true, Ordering::Relaxed) {
            std::process::exit(130);
        }
        eprintln!("\nStrg+C: speichere den Zwischenstand … (noch einmal: sofort beenden)");
    })
    .map_err(|e| e.to_string())?;
    let bar = bar::Bar::new().stopped_by(&INTERRUPTED);

    let start = Instant::now();
    let step = checkpoint.total().div_ceil(SEGMENTS).max(1);
    while !checkpoint.is_complete() {
        // Bis zur nächsten vollen Zehntelgrenze, auch nach einem Abbruch
        // mittendrin.
        let until = (checkpoint.iterations / step + 1) * step;
        match gpu {
            Some(gpu) => gpu
                .advance(&mut checkpoint, until, &bar)
                .map_err(|e| e.to_string())?,
            None => checkpoint.render_cpu(until, &bar),
        }
        checkpoint
            .save(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if INTERRUPTED.load(Ordering::Relaxed) {
            println!(
                "  Abgebrochen bei {:.0} %, gespeichert in {}. \
                 Derselbe Befehl setzt dort fort.",
                percent(&checkpoint),
                path.display()
            );
            return Ok(None);
        }
    }
    println!(
        "  Chaos Game{}: {:.2} s",
        if gpu.is_some() { " (GPU)" } else { "" },
        start.elapsed().as_secs_f64()
    );

    let start = Instant::now();
    let image = match gpu {
        Some(gpu) => {
            gpu.image_from(&checkpoint, &bar)
                .map_err(|e| e.to_string())?
                .image
        }
        None => tone_map_with_progress(&checkpoint.histogram, scene, settings, &bar),
    };
    println!(
        "  Dichteschätzung und Tone Mapping: {:.2} s",
        start.elapsed().as_secs_f64()
    );
    Ok(Some(image))
}

fn percent(checkpoint: &Checkpoint) -> f64 {
    100.0 * checkpoint.iterations as f64 / checkpoint.total().max(1) as f64
}

fn print_scene(scene: &Scene) {
    println!("Szene: {}", scene.name);
    println!("Transformationen: {}", scene.transforms.len());
    for (i, t) in scene.transforms.iter().enumerate() {
        let names: Vec<&str> = t.variations.iter().map(|v| v.kind.name()).collect();
        println!(
            "  {i}: Gewicht {:.3}, Variationen: {}",
            t.weight,
            names.join(", ")
        );
    }
    let has_final = if scene.final_transform.is_some() {
        "ja"
    } else {
        "nein"
    };
    println!("Final Transform: {has_final}");
    if scene.symmetry != 0 {
        println!("Symmetrie: {}", scene.symmetry);
    }
}

fn print_report(report: &ImportReport) {
    if report.is_lossless() {
        println!("Import: vollständig");
        return;
    }
    if !report.unsupported_variations.is_empty() {
        let list: Vec<String> = report
            .unsupported_variations
            .iter()
            .map(|(name, count)| format!("{name} ({count}×)"))
            .collect();
        println!("Nicht unterstützte Variationen: {}", list.join(", "));
    }
    if !report.unknown.is_empty() {
        let list: Vec<&str> = report.unknown.iter().map(String::as_str).collect();
        println!("Unbekannt: {}", list.join(", "));
    }
    for note in &report.notes {
        println!("Hinweis: {note}");
    }
}
