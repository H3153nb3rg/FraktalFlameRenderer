//! Videos schreiben, mit ffmpeg.
//!
//! Ein Video-Encoder ist ein großes Stück Software (H.264 allein sind
//! zehntausende Zeilen). Statt selbst einen einzubauen, starten wir das
//! Programm ffmpeg als eigenen Prozess und schieben ihm die fertigen Bilder
//! über eine Pipe zu: ffmpeg liest von seiner Standardeingabe, so als
//! tippte jemand die Bilddaten ein. Das Ergebnis ist ein Video in der
//! Qualität, die auch Schnittprogramme liefern.
//!
//! Die Bilder gehen als rohe 16-Bit-RGB-Werte hinüber (`rgb48le`), ohne
//! Umweg über PNG. ffmpeg rechnet sie in das Format des Videos um.
//!
//! Formate nach Dateiendung:
//!
//! | Endung       | Codec            | wofür                                   |
//! |--------------|------------------|-----------------------------------------|
//! | .mp4, .mkv   | H.264 (libx264)  | zum Anschauen und Weitergeben            |
//! | .mov         | ProRes 422 HQ    | zum Weiterverarbeiten im Schnittprogramm |

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};

use crate::export::to_u16;
use crate::tonemap::Image;

/// Einstellungen für ein Video.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoSettings {
    pub width: u32,
    pub height: u32,
    /// Bilder pro Sekunde.
    pub fps: f64,
    /// Qualität für H.264 („constant rate factor“): kleiner ist besser und
    /// größer. 18 sieht praktisch aus wie das Original, 23 ist ffmpegs
    /// Standard. Für ProRes ohne Bedeutung.
    pub crf: u32,
}

#[derive(Debug)]
pub enum VideoError {
    /// ffmpeg ist nicht installiert oder nicht im Suchpfad.
    FfmpegMissing,
    /// Dateiendung, zu der es kein Videoformat gibt.
    UnknownFormat(String),
    Io(std::io::Error),
    /// ffmpeg hat mit Fehler aufgehört; dabei seine Meldung.
    Ffmpeg(String),
    /// Ein Bild hat nicht die Größe des Videos.
    WrongSize {
        expected: (u32, u32),
        got: (u32, u32),
    },
}

impl std::fmt::Display for VideoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FfmpegMissing => write!(
                f,
                "ffmpeg wurde nicht gefunden. Bitte installieren (Windows: \
                 `winget install ffmpeg`, macOS: `brew install ffmpeg`, \
                 Linux: Paket `ffmpeg`) oder eine Bildfolge in einen Ordner \
                 rendern"
            ),
            Self::UnknownFormat(ext) => {
                write!(
                    f,
                    "Videoformat „{ext}“ unbekannt; bitte .mp4, .mkv oder .mov"
                )
            }
            Self::Io(e) => write!(f, "{e}"),
            Self::Ffmpeg(msg) => write!(f, "ffmpeg meldet einen Fehler: {msg}"),
            Self::WrongSize { expected, got } => write!(
                f,
                "Bild ist {} × {} statt {} × {}",
                got.0, got.1, expected.0, expected.1
            ),
        }
    }
}

impl std::error::Error for VideoError {}

impl From<std::io::Error> for VideoError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Ist `path` eine Videodatei (statt eines Ordners für eine Bildfolge)?
pub fn is_video_path(path: &Path) -> bool {
    codec_args(path).is_ok()
}

/// Codec-Einstellungen passend zur Dateiendung.
fn codec_args(path: &Path) -> Result<Vec<String>, VideoError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    // `map(String::from)` macht aus den festen Texten (`&str`) eigene
    // `String`s, die der Vektor besitzt.
    let args: &[&str] = match ext.as_str() {
        "mp4" | "mkv" => &[
            "-c:v", "libx264", "-preset", "slow", // 4:2:0 spielt jedes Gerät ab.
            "-pix_fmt", "yuv420p",
        ],
        "mov" => &[
            "-c:v",
            "prores_ks",
            // Profil 3 = ProRes 422 HQ, 10 Bit.
            "-profile:v",
            "3",
            "-pix_fmt",
            "yuv422p10le",
        ],
        other => return Err(VideoError::UnknownFormat(other.to_string())),
    };
    Ok(args.iter().copied().map(String::from).collect())
}

/// Die komplette Kommandozeile für ffmpeg (ohne „ffmpeg“ selbst).
fn ffmpeg_args(path: &Path, settings: &VideoSettings) -> Result<Vec<String>, VideoError> {
    let mut args: Vec<String> = [
        "-hide_banner",
        "-loglevel",
        "error",
        // Eine vorhandene Datei überschreiben, ohne nachzufragen (es gibt ja
        // niemanden, der antworten könnte).
        "-y",
        // Eingabe: rohe Bilder von der Standardeingabe.
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
    ]
    .iter()
    .copied()
    .map(String::from)
    .collect();
    args.extend([
        "-s".into(),
        format!("{}x{}", settings.width, settings.height),
        "-r".into(),
        settings.fps.to_string(),
        "-i".into(),
        "-".into(),
        // Videos brauchen gerade Breite und Höhe (wegen 4:2:0): notfalls
        // eine Pixelreihe schwarz anfügen. Danach von RGB in die
        // Farbdarstellung für HD-Video (BT.709) umrechnen.
        "-vf".into(),
        "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv".into(),
        "-colorspace".into(),
        "bt709".into(),
        "-color_primaries".into(),
        "bt709".into(),
        "-color_trc".into(),
        "bt709".into(),
    ]);
    args.extend(codec_args(path)?);
    if !path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
    {
        args.extend(["-crf".into(), settings.crf.to_string()]);
    }
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
    {
        // Inhaltsverzeichnis an den Anfang: Das Video startet im Browser,
        // bevor es ganz geladen ist.
        args.extend(["-movflags".into(), "+faststart".into()]);
    }
    args.push(path.to_string_lossy().into_owned());
    Ok(args)
}

/// Ein laufendes ffmpeg, das Bild für Bild ein Video schreibt.
pub struct VideoWriter {
    child: Child,
    // `Option`, damit `finish` die Pipe schließen kann: Erst wenn sie zu
    // ist, weiß ffmpeg, dass keine Bilder mehr kommen.
    stdin: Option<ChildStdin>,
    settings: VideoSettings,
    frames: u64,
}

impl VideoWriter {
    /// Startet ffmpeg. Schlägt sofort fehl, wenn ffmpeg fehlt oder die
    /// Endung kein Videoformat ist.
    pub fn start(path: &Path, settings: VideoSettings) -> Result<Self, VideoError> {
        let args = ffmpeg_args(path, &settings)?;
        let mut child = Command::new("ffmpeg")
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound => VideoError::FfmpegMissing,
                _ => VideoError::Io(e),
            })?;
        let stdin = child.stdin.take();
        Ok(Self {
            child,
            stdin,
            settings,
            frames: 0,
        })
    }

    /// Hängt ein Bild an.
    pub fn push(&mut self, image: &Image) -> Result<(), VideoError> {
        let expected = (self.settings.width, self.settings.height);
        let got = (image.width, image.height);
        if expected != got {
            return Err(VideoError::WrongSize { expected, got });
        }
        // `le` = „little endian“: niederwertiges Byte zuerst, wie
        // `rgb48le` es verlangt.
        let bytes: Vec<u8> = to_u16(image).iter().flat_map(|v| v.to_le_bytes()).collect();
        let stdin = self.stdin.as_mut().expect("nach finish keine Bilder mehr");
        if let Err(e) = stdin.write_all(&bytes) {
            // Bricht ffmpeg ab, schließt sich die Pipe. Die eigentliche
            // Ursache steht dann in seiner Fehlermeldung.
            return Err(self.failure().unwrap_or(VideoError::Io(e)));
        }
        self.frames += 1;
        Ok(())
    }

    /// Anzahl der bisher angehängten Bilder.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Schließt das Video ab und wartet, bis ffmpeg fertig ist.
    pub fn finish(mut self) -> Result<(), VideoError> {
        // `take` + `drop` schließt die Pipe.
        drop(self.stdin.take());
        match self.failure() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Wartet auf das Ende von ffmpeg; `Some` mit seiner Meldung, wenn es
    /// nicht erfolgreich war.
    fn failure(&mut self) -> Option<VideoError> {
        drop(self.stdin.take());
        let status = match self.child.wait() {
            Ok(status) => status,
            Err(e) => return Some(VideoError::Io(e)),
        };
        if status.success() {
            return None;
        }
        let mut message = String::new();
        if let Some(stderr) = self.child.stderr.as_mut() {
            let _ = stderr.read_to_string(&mut message);
        }
        Some(VideoError::Ffmpeg(message.trim().to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> VideoSettings {
        VideoSettings {
            width: 33,
            height: 20,
            fps: 30.0,
            crf: 18,
        }
    }

    #[test]
    fn video_paths_by_extension() {
        assert!(is_video_path(Path::new("a.mp4")));
        assert!(is_video_path(Path::new("a.MOV")));
        assert!(is_video_path(Path::new("a.mkv")));
        assert!(!is_video_path(Path::new("bilder")));
        assert!(!is_video_path(Path::new("bild.png")));
    }

    #[test]
    fn mp4_uses_h264_with_crf() {
        let args = ffmpeg_args(Path::new("out.mp4"), &settings()).unwrap();
        let joined = args.join(" ");
        assert!(joined.contains("-s 33x20"), "{joined}");
        assert!(joined.contains("-c:v libx264"), "{joined}");
        assert!(joined.contains("-crf 18"), "{joined}");
        assert!(joined.contains("+faststart"), "{joined}");
        assert_eq!(args.last().unwrap(), "out.mp4");
    }

    #[test]
    fn mov_uses_prores_without_crf() {
        let joined = ffmpeg_args(Path::new("out.mov"), &settings())
            .unwrap()
            .join(" ");
        assert!(joined.contains("prores_ks"), "{joined}");
        assert!(!joined.contains("-crf"), "{joined}");
    }

    /// Schreibt wirklich ein kleines Video, wenn ffmpeg installiert ist
    /// (sonst übersprungen). Ungerade Breite, damit das Auffüllen greift.
    #[test]
    fn writes_a_small_video_if_ffmpeg_is_there() {
        let dir = std::env::temp_dir().join(format!("flame-video-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.mp4");
        let mut writer = match VideoWriter::start(&path, settings()) {
            Ok(w) => w,
            Err(VideoError::FfmpegMissing) => {
                eprintln!("Übersprungen: ffmpeg fehlt");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        for i in 0..5 {
            let v = i as f32 / 4.0;
            let image = Image {
                width: 33,
                height: 20,
                pixels: vec![[v, 0.5, 1.0 - v]; 33 * 20],
            };
            writer.push(&image).unwrap();
        }
        assert_eq!(writer.frames(), 5);
        writer.finish().unwrap();
        assert!(std::fs::metadata(&path).unwrap().len() > 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn wrong_size_is_an_error() {
        let dir = std::env::temp_dir().join(format!("flame-video-size-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let Ok(mut writer) = VideoWriter::start(&dir.join("x.mp4"), settings()) else {
            return;
        };
        let image = Image {
            width: 2,
            height: 2,
            pixels: vec![[0.0; 3]; 4],
        };
        assert!(matches!(
            writer.push(&image),
            Err(VideoError::WrongSize { .. })
        ));
        // ffmpeg ohne ein einziges Bild meldet einen Fehler; das ist hier egal.
        let _ = writer.finish();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
