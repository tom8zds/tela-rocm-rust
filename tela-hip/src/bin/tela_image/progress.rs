//! Interactive progress on stderr, line-oriented updates when redirected.
use std::fmt::Write as _;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub(super) fn live() -> bool {
    if !io::stderr().is_terminal() || std::env::var("TERM").as_deref() == Ok("dumb") {
        return false;
    }
    #[cfg(windows)]
    return crossterm::ansi_support::supports_ansi();
    #[cfg(not(windows))]
    true
}

pub(super) struct Meter {
    name: String,
    start: Instant,
    last: Duration,
    live: bool,
    cols: usize,
}

impl Meter {
    pub fn new(name: impl Into<String>) -> Self {
        let live = live();
        let cols = if live {
            crossterm::terminal::size()
                .map(|s| s.0 as usize)
                .unwrap_or(80)
        } else {
            120
        };
        Self {
            name: name.into(),
            start: Instant::now(),
            last: Duration::ZERO,
            live,
            cols,
        }
    }

    pub fn update(&mut self, done: usize, total: usize, bytes: usize) {
        if total == 0 {
            return;
        }
        let elapsed = self.start.elapsed();
        let finished = done == total;
        // Never print hundreds of carriage returns to a log file.
        if !finished
            && done > 0
            && (if self.live {
                elapsed.saturating_sub(self.last) < Duration::from_millis(120)
            } else {
                done * 4 / total == (done - 1) * 4 / total
            })
        {
            return;
        }
        self.last = elapsed;
        let mut line = format!("{}  ", self.name);
        if self.cols >= 96 {
            let fill = done * 14 / total;
            let _ = write!(line, "[{}{}] ", "=".repeat(fill), " ".repeat(14 - fill));
        }
        let sec = elapsed.as_secs_f64();
        let _ = write!(line, "{done}/{total} {:3}%  {sec:.1}s", done * 100 / total);
        if sec > 0. && done > 0 {
            if bytes > 0 {
                let _ = write!(line, "  {:.1} MiB/s", bytes as f64 / 1048576. / sec);
            } else {
                let _ = write!(line, "  {:.1}/s", done as f64 / sec);
            }
            if !finished {
                let _ = write!(
                    line,
                    "  ETA {:.1}s",
                    sec * (total - done) as f64 / done as f64
                );
            }
        }
        let mut out = io::stderr().lock();
        if self.live {
            line.truncate(self.cols.saturating_sub(1).min(line.len()));
            let _ = write!(out, "\r\x1b[2K{line}");
        } else {
            let _ = write!(out, "{line}");
        }
        if finished || !self.live {
            let _ = writeln!(out);
        }
        let _ = out.flush();
    }
}

pub(super) struct Preview {
    mode: Mode,
    studio: bool,
    dir: Option<PathBuf>,
    w: usize,
    h: usize,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    Ansi,
    Ascii,
}

/// Resolve the CLI `--preview` value independently of the current process fds.
/// `on` forces ANSI even through a pipe or `TERM=dumb`; `auto` keeps the
/// historical terminal/redirect/NO_COLOR behaviour for both images and video.
pub(super) fn resolve_mode(
    mode: &str,
    is_terminal: bool,
    live_output: bool,
    no_color: bool,
) -> Result<Mode, String> {
    Ok(match mode {
        "auto" if !is_terminal => Mode::Off,
        "auto" if !live_output || no_color => Mode::Ascii,
        "auto" | "ansi" | "on" => Mode::Ansi,
        "ascii" => Mode::Ascii,
        "off" => Mode::Off,
        _ => return Err("--preview expects auto, ansi, ascii, on or off".into()),
    })
}

#[derive(Clone, Debug, Default)]
pub(super) struct PreviewOptions {
    pub mode: Option<String>,
    pub dir: Option<PathBuf>,
}
impl PreviewOptions {
    pub fn from_args(args: &[String]) -> Result<Self, String> {
        let option = |name: &str| -> Result<Option<&str>, String> {
            args.iter()
                .position(|s| s == name)
                .map(|i| {
                    args.get(i + 1)
                        .filter(|v| !v.starts_with("--") && !v.is_empty())
                        .map(String::as_str)
                        .ok_or_else(|| format!("{name} requires a value"))
                })
                .transpose()
        };
        Ok(Self {
            mode: option("--preview")?.map(str::to_owned),
            dir: option("--preview-dir")?.map(PathBuf::from),
        })
    }
    pub fn validate(&self) -> Result<(), String> {
        self.mode().map(|_| ())
    }
    pub(super) fn mode(&self) -> Result<Mode, String> {
        resolve_mode(
            self.mode.as_deref().unwrap_or("auto"),
            io::stderr().is_terminal(),
            live(),
            std::env::var_os("NO_COLOR").is_some(),
        )
    }
    fn resolve(&self) -> Result<Mode, String> {
        self.mode()
    }
}
#[path = "video_hud.rs"]
pub(crate) mod video_hud;

impl Preview {
    pub fn new(args: &[String], w: usize, h: usize) -> Result<Self, String> {
        Self::open(&PreviewOptions::from_args(args)?, w, h)
    }
    pub fn open(opts: &PreviewOptions, w: usize, h: usize) -> Result<Self, String> {
        let mode = opts.resolve()?;
        let dir = opts.dir.clone();
        if let Some(path) = &dir {
            std::fs::create_dir_all(path).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(Self {
            mode,
            studio: opts.mode.as_deref() == Some("on"),
            dir,
            w,
            h,
        })
    }

    pub fn wants_pixels(&self) -> bool {
        self.mode != Mode::Off || self.dir.is_some()
    }

    /// Track a changed latent stage grid (latent-upscaler stage 2).
    pub(super) fn set_grid(&mut self, w: usize, h: usize) {
        if w > 0 && h > 0 {
            self.w = w;
            self.h = h;
        }
    }

    /// ANSI terminal HUD is active for `on`, `ansi`, and interactive `auto`.
    pub(super) fn wants_hud(&self) -> bool {
        self.mode == Mode::Ansi
    }

    pub(super) fn has_dir(&self) -> bool {
        self.dir.is_some()
    }

    /// Write `--preview-dir` frames without touching stderr. Used while the
    /// HUD owns the terminal and legacy line output must stay suppressed.
    pub(super) fn write_step_dir(&mut self, step: usize, x0: &[f32]) {
        let Some(dir) = &self.dir else { return };
        let rgb = project(x0);
        let path = dir.join(format!("step-{step:02}.png"));
        if let Err(e) = write_preview(&path, self.w, self.h, &rgb) {
            eprintln!("preview {} failed: {e}", path.display());
            self.dir = None;
        } else {
            eprintln!("  preview {}", path.display());
        }
    }

    pub fn step(
        &mut self,
        step: usize,
        steps: usize,
        sigma: f32,
        x0: &[f32],
        elapsed: Duration,
        total: Duration,
    ) {
        let remaining = total.as_secs_f64() * (steps - step) as f64 / step as f64;
        eprintln!("  Step {step}/{steps}   sigma {sigma:.4}   {:.2}s   {:.2} steps/s   ETA {remaining:.1}s", elapsed.as_secs_f64(), step as f64 / total.as_secs_f64().max(1e-6));
        if !self.wants_pixels() {
            return;
        }
        let rgb = project(x0);
        if self.mode != Mode::Off {
            let (cols, rows) = crossterm::terminal::size().unwrap_or((80, 30));
            let image = thumbnail(
                &rgb,
                self.w,
                self.h,
                cols as usize,
                rows as usize,
                self.mode,
            );
            if self.studio {
                eprint!("\x1b[?25lStep {step}/{steps}  sigma {sigma:.4}\n{image}\x1b[?25h\n");
            } else {
                let _ = io::stderr().write_all(image.as_bytes());
            }
        }
        if let Some(dir) = &self.dir {
            let path = dir.join(format!("step-{step:02}.png"));
            if let Err(e) = write_preview(&path, self.w, self.h, &rgb) {
                eprintln!("preview {} failed: {e}", path.display());
                self.dir = None;
            } else {
                eprintln!("  preview {}", path.display());
            }
        }
    }
}

pub(super) fn write_preview(
    path: &Path,
    w: usize,
    h: usize,
    rgb: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    let file = std::fs::File::create(path)?;
    let mut encoder = png::Encoder::new(file, w as u32, h as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgb)?;
    writer.finish()?;
    Ok(())
}

// Each cell is about twice as tall as it is wide. Sample at pixel centers.
pub(super) fn thumbnail(
    rgb: &[u8],
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    mode: Mode,
) -> String {
    let max_w = cols.saturating_sub(2).clamp(1, 64);
    let max_h = rows.saturating_sub(6).clamp(1, 18);
    let width = max_w.min((2 * max_h * w / h).max(1));
    let height = ((h * width + w) / (2 * w)).clamp(1, max_h);
    let mut out = String::new();
    for y in 0..height {
        for x in 0..width {
            let sample = |sy: usize| {
                let i = ((2 * sy + 1) * h / (4 * height)) * w + (2 * x + 1) * w / (2 * width);
                &rgb[3 * i..3 * i + 3]
            };
            let (a, b) = (sample(2 * y), sample(2 * y + 1));
            if mode == Mode::Ansi {
                let _ = write!(
                    out,
                    "\x1b[38;2;{};{};{};48;2;{};{};{}m▀",
                    a[0], a[1], a[2], b[0], b[1], b[2]
                );
            } else {
                let luma = |c: &[u8]| 3 * c[0] as usize + 6 * c[1] as usize + c[2] as usize;
                out.push(b" .:-=+*#%@"[(luma(a) + luma(b)) / 512] as char);
            }
        }
        if mode == Mode::Ansi {
            out.push_str("\x1b[0m");
        }
        out.push('\n');
    }
    out
}

// MiniMaxH3Image uses the MiniMaxH3Video latent format. Preview calibration
// from patientx-cfz/comfyui-rocm 2df27575, comfy/latent_formats.py.
pub(super) fn project(x0: &[f32]) -> Vec<u8> {
    const RGB: [[f32; 3]; 24] = [
        [-0.018555, 0.024344, -0.017536],
        [0.150164, 0.137244, 0.129221],
        [0.027367, -0.050369, -0.208606],
        [-0.000793, -0.164622, -0.323161],
        [-0.048556, 0.01397, -0.074286],
        [0.01174, 0.014172, -0.006906],
        [0.061517, 0.061212, 0.110025],
        [0.035321, 0.086879, 0.110059],
        [-0.017426, 0.002997, 0.035356],
        [0.531539, 0.548819, 0.624404],
        [-0.024968, -0.040234, -0.034302],
        [-0.032549, -0.029096, -0.017221],
        [0.022609, 0.020286, 0.050661],
        [-0.084001, -0.038131, -0.020805],
        [-0.01883, 0.010412, 0.06112],
        [0.020777, 0.011196, -0.030994],
        [-0.00839, -0.012201, -0.025687],
        [-0.013281, -0.002924, 0.006331],
        [0.00026, 0.001833, -0.011038],
        [0.105471, 0.100482, 0.132106],
        [0.016529, 0.015213, 0.009999],
        [-0.014015, -0.017438, -0.019134],
        [-0.033787, -0.009984, -0.019725],
        [0.004224, 0.017284, 0.027196],
    ];
    const BIAS: [f32; 3] = [0.057426, -0.022078, -0.071449];
    let area = x0.len() / 24;
    let mut rgb = Vec::with_capacity(3 * area);
    for i in 0..area {
        let mut color = BIAS;
        for (ch, weights) in RGB.iter().enumerate() {
            for k in 0..3 {
                color[k] += weights[k] * x0[ch * area + i];
            }
        }
        rgb.extend(color.map(|v| ((v + 1.) * 127.5).clamp(0., 255.).round() as u8));
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_projection_and_terminal_bounds() {
        let mut latent = vec![0.; 24 * 4];
        latent[9 * 4 + 1] = 10.;
        latent[9 * 4 + 2] = -10.;
        let rgb = project(&latent);
        assert_eq!(&rgb[..3], &[135, 125, 118]);
        assert_eq!(&rgb[3..9], &[255, 255, 255, 0, 0, 0]);
        for (w, h) in [(1, 4), (2, 2), (4, 1)] {
            let ascii = thumbnail(&rgb, w, h, 20, 10, Mode::Ascii);
            assert!(ascii.lines().count() <= 4 && !ascii.contains('\x1b'));
            assert!(ascii.lines().all(|line| line.len() <= 18));
            let ansi = thumbnail(&rgb, w, h, 1, 1, Mode::Ansi);
            assert!(ansi.contains('▀') && ansi.ends_with("\x1b[0m\n"));
        }
    }

    #[test]
    fn preview_pixels_needed_only_for_display_or_file() {
        let off = ["--preview".into(), "off".into()];
        assert!(!Preview::new(&off, 8, 8).unwrap().wants_pixels());
        let mut saving = Preview::new(&off, 8, 8).unwrap();
        saving.dir = Some("previews".into());
        assert!(saving.wants_pixels());
        assert!(Preview::new(&["--preview".into(), "on".into()], 8, 8)
            .unwrap()
            .wants_pixels());
    }
    #[test]
    fn preview_rejects_unknown_modes() {
        assert!(Preview::new(&["--preview".into(), "bad".into()], 32, 32).is_err());
        assert!(Preview::new(&["--preview-dir".into()], 32, 32).is_err());
    }

    #[test]
    fn preview_mode_resolution_covers_tty_pipe_and_forced_modes() {
        assert_eq!(resolve_mode("auto", true, true, false).unwrap(), Mode::Ansi);
        assert_eq!(resolve_mode("auto", false, true, false).unwrap(), Mode::Off);
        assert_eq!(
            resolve_mode("auto", true, false, false).unwrap(),
            Mode::Ascii
        );
        assert_eq!(resolve_mode("auto", true, true, true).unwrap(), Mode::Ascii);
        assert_eq!(resolve_mode("on", false, false, true).unwrap(), Mode::Ansi);
        assert_eq!(
            resolve_mode("ansi", false, true, false).unwrap(),
            Mode::Ansi
        );
        assert_eq!(
            resolve_mode("ascii", true, true, false).unwrap(),
            Mode::Ascii
        );
        assert_eq!(resolve_mode("off", true, true, false).unwrap(), Mode::Off);
        let err = resolve_mode("bogus", true, true, false).unwrap_err();
        assert!(err.contains("on") && err.contains("off"), "{err}");
    }

    #[test]
    fn preview_on_requests_hud_and_off_drops_preview_work() {
        let legacy = Preview::new(&[], 16, 16).unwrap();
        assert!(legacy.wants_pixels() || !legacy.wants_hud());
        let on = Preview::new(&["--preview".into(), "on".into()], 16, 16).unwrap();
        assert!(on.wants_hud() && on.wants_pixels());
        let ansi = Preview::new(&["--preview".into(), "ansi".into()], 16, 16).unwrap();
        assert!(ansi.wants_hud() && ansi.wants_pixels());
        let ascii = Preview::new(&["--preview".into(), "ascii".into()], 16, 16).unwrap();
        assert!(!ascii.wants_hud() && ascii.wants_pixels());
        let off = Preview::new(&["--preview".into(), "off".into()], 16, 16).unwrap();
        assert!(!off.wants_hud() && !off.wants_pixels());
        let opts = PreviewOptions::from_args(&["--preview".into(), "on".into()]).unwrap();
        assert_eq!(opts.mode().unwrap(), Mode::Ansi);
    }
}
