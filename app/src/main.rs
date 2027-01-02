#![cfg_attr(windows, windows_subsystem = "windows")]

use eframe::egui;

mod compare_ui;
mod letgo;
mod plate;
mod vram;
use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, TextureHandle, Vec2};
use fitstack_core::align::AlignResult;
use fitstack_core::cache::FrameCache;
use fitstack_core::cfa::Cfa;
use fitstack_core::i18n::tr;
use fitstack_core::pipeline::*;
use fitstack_core::trf;
use fitstack_core::{cfa, fits, stretch};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Copy, PartialEq, Eq)]
enum Manual {
    Auto,
    Include,
    Exclude,
}

struct FrameEntry {
    path: PathBuf,
    name: String,
    info: Option<Arc<FrameInfo>>,
    err: Option<String>,
    /// shared with the worker that re-stretches the thumbnails
    thumb: Arc<Vec<f32>>,
    tw: usize,
    th: usize,
    tex: Option<TextureHandle>,
    /// `tex` is still to be made from `thumb` (when the thumbnail comes into view)
    restretch: bool,
    /// mid-exposure time (`frame_time` of `info`)
    time: Option<f64>,
    align: Option<AlignResult>,
    verdict: Verdict,
    manual: Manual,
    /// excluded automatically as a duplicate (stacked file of the same subs); survives "全て自動判定"
    dup: bool,
    note: Option<String>,
    /// excluded as a stacked file of the same night as its subs (thumbnail tag "stacked")
    note_stacked: bool,
    /// a lone sub excluded next to a much deeper stacked file of its night
    note_single: bool,
    dist: Option<Arc<fitstack_core::distortion::Distortion>>,
}

impl FrameEntry {
    fn included(&self) -> bool {
        if self.align.is_none() || self.info.is_none() {
            return false;
        }
        match self.manual {
            Manual::Include => true,
            Manual::Exclude => false,
            Manual::Auto => self.verdict.ok,
        }
    }
}

/// Inputs of a stack of the included frames (the stack and the strictness comparison).
#[derive(Clone)]
struct StackJob {
    frames: Vec<StackFrame>,
    /// info, alignment and gain of each frame for the level solve and local background matching
    /// (empty: neither, e.g. comet mode)
    level_in: Vec<(Arc<FrameInfo>, fitstack_core::align::Affine, f32)>,
    /// index of the reference frame in `frames` (level solve anchor)
    anchor: usize,
    /// filter of each frame, the filters (reference first), and whether they are mixed
    filt: Vec<Option<String>>,
    filters: Vec<Option<String>>,
    mixed: bool,
}

/// Milliseconds spent in native dialogs (file pickers, message boxes). They run inside a UI frame
/// while the user picks a file; the UI watchdog leaves that time out (Windows logged 5-19 s
/// "stalls" that were the user choosing a folder).
static DIALOG_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Run a native dialog, counting its time (see `DIALOG_MS`).
#[cfg_attr(not(windows), allow(dead_code))]
fn in_dialog<T>(f: impl FnOnce() -> T) -> T {
    let t = std::time::Instant::now();
    let r = f();
    DIALOG_MS.fetch_add(t.elapsed().as_millis() as u64, Ordering::Relaxed);
    r
}

/// Bytes of these files on the disk (what keeping them in RAM takes).
pub fn files_bytes<'a>(paths: impl Iterator<Item = &'a std::path::Path>) -> u64 {
    paths.filter_map(|p| std::fs::metadata(p).ok()).map(|m| m.len()).sum()
}

/// Before a job: what to do if the free VRAM is short of what a GPU stack needs (`vram::make_room`:
/// the programs holding it are asked to let go when `take` is on, and named).
fn set_gpu_hook(use_gpu: bool, take: bool, cancel: &Arc<AtomicBool>) {
    // the other GPU work (background level solve) follows the same setting
    fitstack_core::gpu::set_wanted(use_gpu);
    if use_gpu {
        let cancel = cancel.clone();
        fitstack_core::gpu::set_vram_hook(Some(Arc::new(move |_need, _free| vram::make_room(take, &cancel))));
        // the VRAM other programs hold (the driver's budget may not show it)
        fitstack_core::gpu::set_vram_probe(Some(Arc::new(vram::others_dedicated)));
    } else {
        fitstack_core::gpu::set_vram_hook(None);
        fitstack_core::gpu::set_vram_probe(None);
    }
}

/// While it lives (a stack on the GPU): this program's GPU work comes first, and who else uses the
/// GPU is looked at.
struct GpuWatch {
    stop: Option<Arc<AtomicBool>>,
    _mark: Option<StackMark>,
}

/// A file that is there, and locked, while a stack runs on the GPU. Found without a lock at the
/// start, the program (or the PC) went down in the middle of one: this version then uses the GPU and
/// the RAM cautiously from there on, without anybody having to send a log.
struct StackMark(Option<std::fs::File>);

fn stack_mark_path() -> PathBuf {
    settings_path().with_file_name("stacking.tmp")
}

fn careful_path() -> PathBuf {
    settings_path().with_file_name("careful.txt")
}

impl StackMark {
    fn set() -> StackMark {
        let f = std::fs::File::create(stack_mark_path()).ok();
        StackMark(f.filter(|f| f.try_lock().is_ok()))
    }

    /// At the start of the program: was the last stack cut short? Sets the cautious way.
    fn look() -> bool {
        let down = match std::fs::File::open(stack_mark_path()) {
            // (locked: another window of the program is stacking)
            Ok(f) => f.try_lock().is_ok(),
            Err(_) => false,
        };
        if down {
            let _ = std::fs::write(careful_path(), VERSION);
            // its log is the one before this start's; kept under a name of its own, since two more
            // starts would have written over it
            let log = |n: &str| settings_path().with_file_name(format!("{APP_DIR}{n}.log"));
            let _ = std::fs::copy(log("_prev"), log("_crash"));
            let _ = std::fs::remove_file(stack_mark_path());
        }
        let careful = std::fs::read_to_string(careful_path()).is_ok_and(|v| v.trim() == VERSION);
        fitstack_core::gpu::set_careful(careful);
        if careful {
            fitstack_core::gpu::log("a GPU stack of this version did not end properly before: GPU and RAM are used cautiously");
        }
        down
    }
}

impl Drop for StackMark {
    fn drop(&mut self) {
        if self.0.take().is_some() {
            let _ = std::fs::remove_file(stack_mark_path());
        }
    }
}

impl GpuWatch {
    fn start(on: bool) -> GpuWatch {
        if !on {
            return GpuWatch { stop: None, _mark: None };
        }
        let stop = Arc::new(AtomicBool::new(false));
        vram::ahead(true);
        let s = stop.clone();
        std::thread::spawn(move || vram::watch(&s));
        GpuWatch { stop: Some(stop), _mark: Some(StackMark::set()) }
    }
}

impl Drop for GpuWatch {
    fn drop(&mut self) {
        if let Some(s) = &self.stop {
            s.store(true, Ordering::Relaxed);
            vram::ahead(false);
        }
    }
}

/// Level solve (mosaic), local background matching, the stack (per filter and merged when the
/// filters are mixed) and background neutralization. `send`: progress (0..1, text).
fn run_stack_job(
    job: StackJob,
    opts: StackOpts,
    do_levels: bool,
    neutral: bool,
    send: &(dyn Fn(f32, String) + Sync),
    cancel: &AtomicBool,
) -> Result<StackResult, String> {
    let StackJob { mut frames, level_in, anchor, filt, filters, mixed } = job;
    apply_levels(&mut frames, &level_in, anchor, do_levels, send, cancel)?;
    stack_job_frames(frames, filt, filters, mixed, opts, neutral, send, cancel)
}

/// Level solve (mosaic, `do_levels`) and local background matching of the frames (nothing when
/// `level_in` is empty). The strictness comparison does this once per choice for its two stacks.
fn apply_levels(
    frames: &mut [StackFrame],
    level_in: &[(Arc<FrameInfo>, fitstack_core::align::Affine, f32)],
    anchor: usize,
    do_levels: bool,
    send: &(dyn Fn(f32, String) + Sync),
    cancel: &AtomicBool,
) -> Result<(), String> {
    if !level_in.is_empty() {
        // the level solve and local background matching run over all filters together:
        // tried per filter (0.6.19 review), the merged M42 IRCUT+LP sky came out less flat
        let items: Vec<LevelInput> = level_in
            .iter()
            .map(|(i, t, g)| LevelInput {
                info: i,
                t: *t,
                gain: *g,
            })
            .collect();
        if do_levels {
            let lv = solve_levels(
                &items,
                anchor,
                &|p, m| {
                    send(p * 0.05, m.to_string());
                },
                &|| cancel.load(Ordering::Relaxed),
            );
            if cancel.load(Ordering::Relaxed) {
                return Err(fitstack_core::i18n::cancelled());
            }
            for (f, l) in frames.iter_mut().zip(lv) {
                f.level = l;
            }
        }
        if items.len() == frames.len() {
            let lvs: Vec<[[f32; 7]; 3]> = frames.iter().map(|f| f.level).collect();
            let wts: Vec<f32> = frames.iter().map(|f| f.weight).collect();
            let t0 = std::time::Instant::now();
            let corr =
                fitstack_core::pipeline::local_normalize(&items, &lvs, &wts, &|p, m| {
                    send(0.05 + p * 0.01, m.to_string());
                });
            let mut mx = 0f32;
            for (f, c) in frames.iter_mut().zip(corr) {
                if let Some(c) = &c {
                    for ch in 0..3 {
                        mx = c.v[ch].iter().fold(mx, |a, &b| a.max(b.abs()));
                    }
                }
                f.bgcorr = c.map(Arc::new);
            }
            fitstack_core::gpu::log(&format!(
                "local background matching {:.2}s, max correction {:.2e}",
                t0.elapsed().as_secs_f64(),
                mx
            ));
        }
    }
    Ok(())
}

/// The stack of frames whose levels are set (per filter and merged when the filters are mixed) and
/// background neutralization.
#[allow(clippy::too_many_arguments)]
fn stack_job_frames(
    frames: Vec<StackFrame>,
    filt: Vec<Option<String>>,
    filters: Vec<Option<String>>,
    mixed: bool,
    opts: StackOpts,
    neutral: bool,
    send: &(dyn Fn(f32, String) + Sync),
    cancel: &AtomicBool,
) -> Result<StackResult, String> {
    // mixed filters (IRCUT + LP): each filter is stacked on its own onto one canvas and the
    // stacks are combined (nebula from all, stars from the reference filter)
    let res = if mixed {
        let (cw, ch, c2r) = fitstack_core::pipeline::canvas_for(&frames, &opts);
        let o2 = StackOpts {
            canvas: Some((cw, ch, c2r)),
            ..opts
        };
        let nf = filters.len() as f32;
        let mut parts: Vec<(StackResult, f32)> = Vec::new();
        let mut err = None;
        for (k, key) in filters.iter().enumerate() {
            let sub: Vec<StackFrame> = frames
                .iter()
                .zip(&filt)
                .filter(|(_, f)| *f == key)
                .map(|(f, _)| f.clone())
                .collect();
            let wsum: f32 = sub.iter().map(|f| f.weight).sum();
            let name = key
                .clone()
                .unwrap_or_else(|| tr("フィルターなし", "No filter").into());
            match stack(
                &sub,
                &o2,
                &|p, m| {
                    send(
                        (k as f32 + p) / nf * 0.97,
                        format!("{name} {m}"),
                    );
                },
                cancel,
            ) {
                Ok(r) => parts.push((r, wsum)),
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        match err {
            Some(e) => Err(e),
            None => {
                send(
                    0.98,
                    tr(
                        "フィルター別スタックを合成中…",
                        "Merging the per-filter stacks…",
                    )
                    .into(),
                );
                let mut it = parts.into_iter();
                let (p0, w0) = it.next().unwrap();
                let n_all = frames.len();
                let mut r =
                    fitstack_core::pipeline::merge_filter_stacks(p0, w0, it.collect());
                r.n_frames = n_all;
                fitstack_core::gpu::log(&format!(
                    "mixed filters: {} per-filter stacks merged",
                    filters.len()
                ));
                Ok(r)
            }
        }
    } else {
        stack(
            &frames,
            &opts,
            &|p, m| {
                send(p, trf!("スタック中 {m}", "Stacking {m}"));
            },
            cancel,
        )
    };
    // background neutralization here, not on the UI thread
    res.map(|mut r| {
        if neutral {
            let sky = fitstack_core::pipeline::neutralize_background(&mut r);
            fitstack_core::gpu::log(&format!("background neutralized: sky {sky:?}"));
        }
        r
    })
}

/// Screen preview of a stack result: downsampled to <= 4096 px, auto-stretched, RGBA8.
fn stack_preview(res: &StackResult) -> Pic {
    let (d, dw, dh) = stretch::downsample(&res.data, res.w, res.h, res.planes, 4096);
    let stf = stretch::auto_stf(&d, dw * dh, res.planes, false, 0.22);
    pic(&stretch::to_rgba8(&d, dw, dh, res.planes, &stf), dw, dh)
}

/// A picture ready for the screen, made in the worker threads: the texture, the reduced copy and the
/// app share it (tens of MB) instead of copying it on the UI thread.
type Pic = Arc<egui::ColorImage>;

fn pic(rgba: &[u8], w: usize, h: usize) -> Pic {
    Arc::new(egui::ColorImage::from_rgba_unmultiplied([w, h], rgba))
}

/// A frame's thumbnail texture, made when it is missing or its stretch changed.
fn make_thumb(f: &mut FrameEntry, i: usize, individual: bool, filter_stf: &std::collections::HashMap<Option<String>, stretch::Stf>, shared: Option<stretch::Stf>, ctx: &egui::Context) {
    if !f.restretch || f.thumb.is_empty() {
        return;
    }
    let stf = if individual {
        Some(stretch::auto_stf(&f.thumb, f.tw * f.th, 3, false, 0.22))
    } else {
        // its filter's own, else the shared one
        f.info.as_ref().and_then(|x| filter_stf.get(&x.filter).copied()).or(shared)
    };
    if let Some(stf) = stf {
        f.restretch = false;
        let img = egui::ColorImage::from_rgba_unmultiplied([f.tw, f.th], &stretch::to_rgba8(&f.thumb, f.tw, f.th, 3, &stf));
        f.tex = Some(ctx.load_texture(format!("thumb{i}"), img, egui::TextureOptions::LINEAR));
    }
}

/// A live image on its way to the window: the next one is made once this is dropped.
struct Unseen(Arc<std::sync::atomic::AtomicBool>);

impl Drop for Unseen {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Release);
    }
}

enum Msg {
    Progress(f32, String),
    /// frame index, result, whether it came from the analysis cache
    Analyzed(usize, Box<Result<FrameInfo, String>>, bool),
    AnalyzeDone,
    /// alignments, distortion models, distortion note, verdicts (worked out in the same thread)
    Aligned(
        Vec<Option<AlignResult>>,
        Vec<Option<Arc<fitstack_core::distortion::Distortion>>>,
        Option<String>,
        Vec<Verdict>,
        /// mirrored frames analysed again with another Bayer pattern
        Vec<(usize, FrameInfo, Option<AlignResult>)>,
    ),
    /// background re-evaluation finished (request number, verdicts)
    Evaluated(u64, Vec<Verdict>),
    /// result, preview and crop, all prepared in the worker
    StackDone(Box<Result<(StackResult, Pic, [f32; 4]), String>>),
    /// strictness comparison: the verdicts of the five choices (None: cancelled)
    CompareVerdicts(Option<Vec<Vec<Verdict>>>),
    /// strictness comparison finished
    CompareDone(Box<Result<compare_ui::CmpOut, String>>),
    Preview(usize, PathBuf, Pic),
    /// live view: the frame being added / the image so far, with a label
    LiveFrame(PathBuf),
    LiveImage(Pic, String, Unseen),
    Saved(Result<String, String>),
    /// something done in the background, for the status line
    Note(String),
    /// the alignment on its way is on the star catalogue: reference frame -> sky, the catalogue
    /// (None: it could not be used), and a line on how it went
    Sky(Option<Arc<(fitstack_core::wcs::Wcs, Vec<fitstack_core::wcs::CatStar>)>>, String),
    Solved(Result<fitstack_core::wcs::Wcs, String>),
    SearchProgress(usize, usize),
    Found(Vec<FoundFits>),
    CometMark(usize, PathBuf, Option<(f64, f64)>, (f64, f64)),
    /// both results, their previews and the crop for both
    CometDone(Result<([StackResult; 2], [Pic; 2], [f32; 4]), String>),
}

#[derive(PartialEq, Clone, Copy)]
enum View {
    Stack,
    Frame,
}

#[derive(PartialEq, Clone, Copy, Debug)]
enum Job {
    None,
    Analyze,
    Align,
    Stack,
    Save,
    Search,
    Compare,
    /// plate solving, before the save it was asked for
    Solve,
}

#[derive(PartialEq, Clone, Copy)]
enum CfaSel {
    Auto,
    Mono,
    RGGB,
    BGGR,
    GRBG,
    GBRG,
}

impl CfaSel {
    fn key(self) -> &'static str {
        match self {
            CfaSel::Auto => "auto",
            CfaSel::Mono => "mono",
            CfaSel::RGGB => "RGGB",
            CfaSel::BGGR => "BGGR",
            CfaSel::GRBG => "GRBG",
            CfaSel::GBRG => "GBRG",
        }
    }
    fn from_key(s: &str) -> CfaSel {
        [
            CfaSel::Auto,
            CfaSel::Mono,
            CfaSel::RGGB,
            CfaSel::BGGR,
            CfaSel::GRBG,
            CfaSel::GBRG,
        ]
        .into_iter()
        .find(|c| c.key() == s)
        .unwrap_or(CfaSel::Auto)
    }
    fn choice(self) -> CfaChoice {
        match self {
            CfaSel::Auto => CfaChoice::Auto,
            CfaSel::Mono => CfaChoice::Mono,
            CfaSel::RGGB => CfaChoice::Force(Cfa::RGGB),
            CfaSel::BGGR => CfaChoice::Force(Cfa::BGGR),
            CfaSel::GRBG => CfaChoice::Force(Cfa::GRBG),
            CfaSel::GBRG => CfaChoice::Force(Cfa::GBRG),
        }
    }
    fn label(self) -> &'static str {
        match self {
            CfaSel::Auto => tr("自動(ヘッダー)", "Auto (header)"),
            CfaSel::Mono => tr("モノクロ", "Mono"),
            CfaSel::RGGB => "RGGB",
            CfaSel::BGGR => "BGGR",
            CfaSel::GRBG => "GRBG",
            CfaSel::GBRG => "GBRG",
        }
    }
}

/// Live view while stacking: off, the image so far about once a second, or after every frame.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LiveMode {
    Off,
    Sec1,
    Every,
}

/// Stack result and selected frame: side by side or one at a time (Auto: by the image shape).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Auto,
    Split,
    Single,
}

struct ImageView {
    tex: Option<TextureHandle>,
    w: usize,
    h: usize,
    zoom: f32,
    pan: Vec2,
    /// full-resolution size of the image behind the (downsampled) texture
    full_w: usize,
    full_h: usize,
    /// crop rectangle in full-resolution pixels [x0, y0, x1, y1]
    crop: Option<[f32; 4]>,
    crop_edit: bool,
    drag_mask: u8,
    /// last click position in full-res image coordinates (consumed by the caller)
    clicked: Option<(f64, f64)>,
    /// circles to draw: (x, y, radius px full-res, colour)
    marks: Vec<(f64, f64, f32, Color32)>,
    /// the picture behind `tex`, kept to make the reduced texture below
    src: Pic,
    /// area-averaged copy at the size shown on screen (used when the image is reduced).
    /// Bilinear sampling of a larger texture lets the noise strength beat with the
    /// screen grid, which shows up as a faint lattice on noisy frames.
    disp: Option<(TextureHandle, usize, usize)>,
    /// time of the last wheel zoom (the reduced copy is made once zooming pauses)
    zoom_t: f64,
    /// counts zoom/pan resets made by `set` (a new image of another size, or on request)
    resets: u32,
}

impl ImageView {
    fn new() -> Self {
        ImageView {
            tex: None,
            w: 0,
            h: 0,
            zoom: 1.0,
            pan: Vec2::ZERO,
            full_w: 0,
            full_h: 0,
            crop: None,
            crop_edit: false,
            drag_mask: 0,
            clicked: None,
            marks: Vec::new(),
            src: Arc::default(),
            disp: None,
            zoom_t: 0.0,
            resets: 0,
        }
    }
    fn clear(&mut self) {
        self.tex = None;
        self.disp = None;
        self.src = Arc::default();
    }
    /// Texture to draw at `scale` (points per texel): when reduced on screen, an
    /// area-averaged copy at the screen size, otherwise the texture itself.
    fn display_texture(&mut self, ui: &egui::Ui, full: egui::TextureId, scale: f32) -> egui::TextureId {
        let sp = scale * ui.ctx().pixels_per_point(); // screen pixels per texel
        if sp >= 1.0 || self.src.pixels.len() != self.w * self.h {
            return full;
        }
        let ow = ((self.w as f32 * sp).round() as usize).max(1);
        let oh = ((self.h as f32 * sp).round() as usize).max(1);
        if let Some((t, dw, dh)) = &self.disp {
            if (*dw, *dh) == (ow, oh) {
                return t.id();
            }
        }
        let now = ui.input(|i| i.time);
        let wait = 0.15 - (now - self.zoom_t);
        if wait > 0.0 {
            // still zooming: keep what we have, make the copy when it pauses
            ui.ctx().request_repaint_after(std::time::Duration::from_secs_f64(wait + 0.01));
            return self.disp.as_ref().map_or(full, |d| d.0.id());
        }
        let px = area_resample(self.src.as_raw(), self.w, self.h, ow, oh);
        let img = egui::ColorImage::from_rgba_unmultiplied([ow, oh], &px);
        let t = ui.ctx().load_texture("view_reduced", img, egui::TextureOptions::LINEAR);
        let id = t.id();
        self.disp = Some((t, ow, oh));
        id
    }
    fn set(
        &mut self,
        ctx: &egui::Context,
        name: &str,
        img: Pic,
        reset: bool,
    ) {
        let [w, h] = img.size;
        match &mut self.tex {
            // (the texture in place: a live view comes every second)
            Some(t) => t.set(img.clone(), egui::TextureOptions::LINEAR),
            None => self.tex = Some(ctx.load_texture(name, img.clone(), egui::TextureOptions::LINEAR)),
        }
        self.src = img;
        self.disp = None;
        if reset || self.w != w || self.h != h {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
            self.resets = self.resets.wrapping_add(1);
        }
        self.w = w;
        self.h = h;
    }
    fn show(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter().with_clip_rect(rect);
        painter.rect_filled(rect, 8.0, pal::VIEW);
        let Some(tex) = &self.tex else {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                tr("画像なし", "No image"),
                FontId::proportional(16.0),
                Color32::GRAY,
            );
            return;
        };
        if self.w == 0 || self.h == 0 || rect.width() < 1.0 || rect.height() < 1.0 {
            return;
        }
        let fit = (rect.width() / self.w as f32).min(rect.height() / self.h as f32);
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta().y);
            if scroll != 0.0 {
                self.zoom_t = ui.input(|i| i.time);
                let old = fit * self.zoom;
                self.zoom = (self.zoom * (scroll * 0.002).exp()).clamp(0.2, 64.0);
                let new = fit * self.zoom;
                if let Some(c) = resp.hover_pos() {
                    let p_img = (c - rect.center() - self.pan) / old;
                    self.pan = c - rect.center() - p_img * new;
                }
            }
        }
        let scale = fit * self.zoom;
        let r = Rect::from_center_size(
            rect.center() + self.pan,
            Vec2::new(self.w as f32 * scale, self.h as f32 * scale),
        );
        // full-res pixel -> screen
        let (fw, fh) = (
            self.full_w.max(self.w) as f32,
            self.full_h.max(self.h) as f32,
        );
        let k = r.width() / fw;
        let crop_screen = self.crop.map(|c| {
            Rect::from_min_max(
                r.min + Vec2::new(c[0] * k, c[1] * k),
                r.min + Vec2::new(c[2] * k, c[3] * k),
            )
        });
        // crop edge hit-testing
        let hit = |p: Pos2, cr: Rect| -> u8 {
            let m = 8.0;
            let inside_y = p.y > cr.top() - m && p.y < cr.bottom() + m;
            let inside_x = p.x > cr.left() - m && p.x < cr.right() + m;
            let mut mask = 0u8;
            if inside_y && (p.x - cr.left()).abs() < m {
                mask |= 1;
            }
            if inside_y && (p.x - cr.right()).abs() < m {
                mask |= 2;
            }
            if inside_x && (p.y - cr.top()).abs() < m {
                mask |= 4;
            }
            if inside_x && (p.y - cr.bottom()).abs() < m {
                mask |= 8;
            }
            if mask == 0 && cr.contains(p) && ui.input(|i| i.modifiers.ctrl) {
                mask = 16; // Ctrl+drag inside: move the rectangle
            }
            mask
        };
        if self.crop_edit {
            if let (Some(cr), Some(p)) = (crop_screen, resp.hover_pos()) {
                let m = hit(p, cr);
                let icon = match m {
                    1 | 2 => Some(egui::CursorIcon::ResizeHorizontal),
                    4 | 8 => Some(egui::CursorIcon::ResizeVertical),
                    5 | 10 => Some(egui::CursorIcon::ResizeNwSe),
                    6 | 9 => Some(egui::CursorIcon::ResizeNeSw),
                    16 => Some(egui::CursorIcon::Move),
                    _ => None,
                };
                if let Some(i) = icon {
                    ui.ctx().set_cursor_icon(i);
                }
            }
            if resp.drag_started() {
                self.drag_mask = match (
                    crop_screen,
                    ui.input(|i| i.pointer.press_origin())
                        .or(resp.interact_pointer_pos()),
                ) {
                    (Some(cr), Some(p)) => hit(p, cr),
                    _ => 0,
                };
            }
        }
        if resp.dragged() {
            let d = resp.drag_delta();
            if self.crop_edit && self.drag_mask != 0 {
                if let Some(c) = self.crop.as_mut() {
                    let (dx, dy) = (d.x / k, d.y / k);
                    let m = self.drag_mask;
                    // clamp bounds are kept ordered (a crop narrower than 16 px or an image smaller
                    // than the crop must not panic)
                    let cl = |v: f32, lo: f32, hi: f32| v.clamp(lo.min(hi), hi.max(lo));
                    if m == 16 {
                        let (w, h) = (c[2] - c[0], c[3] - c[1]);
                        c[0] = cl(c[0] + dx, 0.0, fw - w);
                        c[1] = cl(c[1] + dy, 0.0, fh - h);
                        c[2] = c[0] + w;
                        c[3] = c[1] + h;
                    } else {
                        if m & 1 != 0 {
                            c[0] = cl(c[0] + dx, 0.0, c[2] - 16.0);
                        }
                        if m & 2 != 0 {
                            c[2] = cl(c[2] + dx, c[0] + 16.0, fw);
                        }
                        if m & 4 != 0 {
                            c[1] = cl(c[1] + dy, 0.0, c[3] - 16.0);
                        }
                        if m & 8 != 0 {
                            c[3] = cl(c[3] + dy, c[1] + 16.0, fh);
                        }
                    }
                }
            } else {
                self.pan += d;
            }
        }
        if resp.drag_stopped() {
            self.drag_mask = 0;
        }
        if resp.double_clicked() {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        } else if resp.clicked() && !self.crop_edit {
            if let Some(p) = resp.interact_pointer_pos() {
                let q = (p - r.min) / k;
                if q.x >= 0.0 && q.y >= 0.0 && q.x < fw && q.y < fh {
                    self.clicked = Some((q.x as f64, q.y as f64));
                }
            }
        }
        let scale = fit * self.zoom;
        let r = Rect::from_center_size(
            rect.center() + self.pan,
            Vec2::new(self.w as f32 * scale, self.h as f32 * scale),
        );
        let tex_id = self.display_texture(ui, tex.id(), scale);
        painter.image(
            tex_id,
            r,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        let k = r.width() / fw;
        for &(mx, my, mr, col) in &self.marks {
            let c = r.min + Vec2::new(mx as f32 * k, my as f32 * k);
            painter.circle_stroke(c, (mr * k).max(6.0), Stroke::new(2.0, col));
            painter.line_segment(
                [c - Vec2::new(4.0, 0.0), c + Vec2::new(4.0, 0.0)],
                Stroke::new(1.0, col),
            );
            painter.line_segment(
                [c - Vec2::new(0.0, 4.0), c + Vec2::new(0.0, 4.0)],
                Stroke::new(1.0, col),
            );
        }
        if let Some(c) = self.crop {
            let cr = Rect::from_min_max(
                r.min + Vec2::new(c[0] * k, c[1] * k),
                r.min + Vec2::new(c[2] * k, c[3] * k),
            );
            let shade = Color32::from_black_alpha(150);
            painter.rect_filled(
                Rect::from_min_max(r.min, Pos2::new(r.max.x, cr.min.y)),
                0.0,
                shade,
            );
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(r.min.x, cr.max.y), r.max),
                0.0,
                shade,
            );
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(r.min.x, cr.min.y), Pos2::new(cr.min.x, cr.max.y)),
                0.0,
                shade,
            );
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(cr.max.x, cr.min.y), Pos2::new(r.max.x, cr.max.y)),
                0.0,
                shade,
            );
            let col = if self.crop_edit {
                Color32::from_rgb(255, 200, 40)
            } else {
                Color32::from_rgba_unmultiplied(255, 200, 40, 120)
            };
            painter.rect_stroke(
                cr,
                0.0,
                Stroke::new(if self.crop_edit { 2.0 } else { 1.0 }, col),
                StrokeKind::Outside,
            );
            if self.crop_edit {
                for p in [
                    cr.left_top(),
                    cr.right_top(),
                    cr.left_bottom(),
                    cr.right_bottom(),
                ] {
                    painter.rect_filled(Rect::from_center_size(p, Vec2::splat(9.0)), 1.0, col);
                }
            }
        }
        painter.text(
            rect.left_bottom() + Vec2::new(6.0, -6.0),
            Align2::LEFT_BOTTOM,
            if rect.width() >= 900.0 {
                trf!("{:.0}%  (ホイール:ズーム / ドラッグ・Shift+矢印:移動 / ダブルクリック:全体 / ←→:前後のフレーム / Space:採用・除外)", "{:.0}%  (wheel: zoom / drag or Shift+arrows: pan / double-click: fit / ←→: prev/next frame / Space: include/exclude)", self.zoom * 100.0)
            } else {
                // narrow pane (side by side): short form
                trf!("{:.0}%  (ホイール:ズーム / ダブルクリック:全体)", "{:.0}%  (wheel: zoom / double-click: fit)", self.zoom * 100.0)
            },
            FontId::proportional(12.0),
            Color32::from_gray(160),
        );
    }
}

/// The alignment the frames carry: what it was made with and where it put them on the sky.
#[derive(Clone)]
struct AlignedAs {
    reference: usize,
    mosaic: bool,
    used: Vec<bool>,
    sky: Option<Arc<(fitstack_core::wcs::Wcs, Vec<fitstack_core::wcs::CatStar>)>>,
    sky_note: Option<String>,
}

struct App {
    folder_text: String,
    /// files to open once the analysis/alignment being cancelled has stopped
    pending_open: Option<Vec<PathBuf>>,
    frames: Vec<FrameEntry>,
    ref_idx: Option<usize>,
    selected: Option<usize>,
    th: Thresholds,
    mosaic: bool,
    debayer: DebayerMode,
    kappa: f32,
    sigma_clip: bool,
    cfa_sel: CfaSel,
    detect_sigma: f32,
    hot_fix: bool,
    distortion_on: bool,
    low_memory: bool,
    stack_geo: Vec<fitstack_core::pipeline::GeoFrame>,
    /// frames that shaped the current alignment (not excluded by hand when it was made)
    align_used: Vec<bool>,
    /// the reference was picked by hand (kept while its frame is used)
    ref_manual: bool,
    /// stack once the re-alignment for a changed frame selection is done
    stack_after_align: bool,
    /// the next alignment goes on the star catalogue (asked for by [Stack] only: opening a folder
    /// needs no network), the alignment just done was for the stack, and how the matching went
    sky_next: bool,
    stack_aligned: bool,
    /// how the frames were aligned. None: they are not, or it was cancelled (then the next stack
    /// aligns first)
    aligned_as: Option<AlignedAs>,
    sky_note: Option<String>,
    /// nights switched during a job: align again after it
    night_switched: bool,
    /// since when the window is in the background with nothing running (the files kept in RAM
    /// are let go after a while)
    away_since: Option<std::time::Instant>,
    /// what is said at the start when the last stack was cut short
    ended_badly: String,
    /// the files being read ahead of the stack: (which, stop, how many are there, how many wanted)
    ahead: Option<(u64, Arc<AtomicBool>, Arc<std::sync::atomic::AtomicUsize>, usize)>,
    use_gpu: bool,
    /// when VRAM is short for a GPU stack: a command that makes other programs let go of it, and
    /// whether to take RAM from idle programs when short (`vram::take_ram`)
    unload_ai: bool,
    gpu_name: Arc<std::sync::OnceLock<Option<String>>>,
    /// zoom and pan both views had after the last sync in the side-by-side view
    split_last: (f32, Vec2),
    /// stack_view.resets at the last sync
    split_resets: u32,
    dist_info: Option<String>,
    flatten: bool,
    normalize: bool,
    view: View,
    stack_view: ImageView,
    layout: Layout,
    live_mode: LiveMode,
    /// while the live image is shown: its label (pass, frames)
    live_label: Option<String>,
    /// the frame view was on screen at the last drawing
    frame_shown: bool,
    /// the frame followed while it was not: its preview is still to be read
    preview_late: bool,
    /// when the preview being read was asked for
    preview_at: Option<std::time::Instant>,
    frame_view: ImageView,
    stack: Option<Arc<StackResult>>,
    stack_info: String,
    job: Job,
    status: String,
    progress: f32,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    cancel: Arc<AtomicBool>,
    thumb_size: f32,
    thumb_stf: Option<stretch::Stf>,
    /// shared stretch per filter (frames through another filter than the reference, e.g. LP vs IRCUT)
    filter_stf: std::collections::HashMap<Option<String>, stretch::Stf>,
    hot_map: Arc<Vec<u32>>,
    show_only_rejected: bool,
    analyzed: usize,
    /// frames of the current analysis taken from the cache
    cache_hits: usize,
    /// when the last frame was drawn (a long gap while working = the UI thread was blocked)
    last_frame: std::time::Instant,
    /// `DIALOG_MS` when the last frame began
    last_dialog_ms: u64,
    /// background re-evaluation: request number, one running, settings changed meanwhile
    eval_gen: u64,
    eval_running: bool,
    eval_dirty: bool,
    /// thumbnail re-stretch request number (results of older requests are dropped)
    /// for workers started from code without a context at hand (repaint when done)
    ctx: egui::Context,
    /// keep analysis results on disk (re-opening a folder skips the analysis)
    use_cache: bool,
    save_name: String,
    mosaic_auto_checked: bool,
    scroll_to_sel: bool,
    /// thumbnail to bring to the top of the list (night jump buttons)
    scroll_to_top: Option<usize>,
    stack_exp: f64,
    stack_subs: u64,
    /// combination method of the current result (FITS STACKMTH)
    stack_method: String,
    /// filters of the frames that went into the stack (reference filter first), recorded at its start
    stack_filters: Vec<String>,
    /// the stack was a drizzle (recorded at its start: the checkbox may change afterwards)
    stack_drizzle: bool,
    /// strictness of the stack (FITS SFSSTRCT) and a one-line note of how it was made (HISTORY)
    stack_strict: &'static str,
    stack_note: String,
    /// reference pixel -> sky, fitted from the header pointings at the start of the stack (None:
    /// frames not spread enough to know the orientation; the reference pointing is written)
    stack_sky: Option<SkyFit>,
    /// align the frames on the star catalogue (plate solving), whether the user agreed to fetch it
    /// from the network, and the question on screen
    plate_solve: bool,
    net_ok: bool,
    net_ask: bool,
    /// the solution of the current result (its whole canvas)
    wcs: Option<fitstack_core::wcs::Wcs>,
    /// the current alignment is on the star catalogue: reference frame -> sky, and the catalogue
    sky: Option<Arc<(fitstack_core::wcs::Wcs, Vec<fitstack_core::wcs::CatStar>)>>,
    individual_stretch: bool,
    /// one-touch: no automatic rejection (every aligned frame is used)
    accept_all: bool,
    /// add "<subs>_<total exposure>" to the default file name (e.g. SFStacker_M 101_20261213_60_1h00min)
    name_counts: bool,
    /// shift R/B so the sky is neutral grey in the result (offsets only)
    neutral_bg: bool,
    thumb_cols: usize,
    snr_weight: bool,
    drizzle: bool,
    last_settings: String,
    /// overlap-search results grouped by folder: (folder, files, checked)
    found: Option<Vec<(PathBuf, Vec<FoundFits>, bool)>>,
    /// strictness comparison: window open, its region, the result and the reference it was made for
    cmp_open: bool,
    cmp_rect: Option<compare_ui::CmpRect>,
    cmp: Option<compare_ui::CmpView>,
    cmp_ref: Option<PathBuf>,
    /// horizontal scroll of the comparison crops to apply on the next frame (dragging a crop)
    cmp_scroll: Option<f32>,
    append_mode: bool,
    comet_mode: bool,
    comet_marks: std::collections::BTreeMap<usize, (f64, f64)>,
    comet_results: Option<[Arc<StackResult>; 2]>,
    /// their previews, and the preview of `stack`
    comet_pics: Option<[Pic; 2]>,
    stack_pic: Option<Pic>,
    /// the automatic crop of the result shown (comet mode: of both)
    crop_auto: Option<[f32; 4]>,
    comet_view: usize,
    /// requests to the single preview worker (holding an arrow key must not start a thread and a
    /// full-resolution read per key repeat; the worker always takes the newest request)
    preview_tx: Option<Sender<PreviewJob>>,
    settings_checked: std::time::Instant,
}

struct PreviewJob {
    i: usize,
    path: PathBuf,
    choice: CfaChoice,
    stf: Option<stretch::Stf>,
}

/// Persisted user settings (%APPDATA%\\SmartFITSStacker\\settings.json)
#[derive(serde::Serialize, serde::Deserialize, Default)]
#[serde(default)]
struct Settings {
    min_star_ratio: Option<f32>,
    max_fwhm_ratio: Option<f32>,
    min_transparency: Option<f32>,
    max_bg_rise: Option<f32>,
    max_ell: Option<f32>,
    max_cloud: Option<f32>,
    max_haze: Option<f32>,
    max_noise: Option<f32>,
    min_local_tr: Option<f32>,
    superpixel: Option<bool>,
    kappa: Option<f32>,
    sigma_clip: Option<bool>,
    cfa: Option<String>,
    detect_sigma: Option<f32>,
    hot_fix: Option<bool>,
    analysis_cache: Option<bool>,
    distortion: Option<bool>,
    low_memory: Option<bool>,
    gpu: Option<bool>,
    unload_ai: Option<bool>,
    /// since 0.8.3 (on by default): take RAM and VRAM from idle programs when short
    take_memory: Option<bool>,
    flatten: Option<bool>,
    normalize: Option<bool>,
    thumb_size: Option<f32>,
    snr_weight: Option<bool>,
    accept_all: Option<bool>,
    name_counts: Option<bool>,
    neutral_bg: Option<bool>,
    plate_solve: Option<bool>,
    net_ok: Option<bool>,
    drizzle: Option<bool>,
    last_folder: Option<String>,
    /// UI language: "ja" / "en" (absent: follow the OS language)
    lang: Option<String>,
    /// stack/frame layout: "auto" / "split" / "single"
    layout: Option<String>,
    /// live view while stacking: "off" / "1s" / "all"
    live: Option<String>,
}

/// Product name shown to the user (window title, version label, CREATOR keyword).
const APP_NAME: &str = "Smart FITS Stacker";
/// Folder name under %APPDATA% (and the exe name).
const APP_DIR: &str = "SmartFITSStacker";

fn config_base() -> PathBuf {
    std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Stacked files excluded as duplicates of the subs are not analysed (no star data): they cannot be
/// included by hand. Said instead of silently ignoring the click.
fn dup_note(single: bool) -> String {
    if single {
        return tr(
            "この単独フレームは同じ夜のずっと多い枚数のスタック済みファイルと重なるため、解析しておらず採用できません。使う場合は、スタック済みファイルを含まないフォルダで開いてください",
            "This single frame overlaps a much deeper stacked file of the same night and was not analysed, so it cannot be included. To use it, open a folder without the stacked file",
        )
        .into();
    }
    tr(
        "このファイルはサブフレームと重複するスタック済みファイルのため、解析しておらず採用できません。使う場合は、元のサブフレームを含まないフォルダで開いてください",
        "This stacked file duplicates the subs and was not analysed, so it cannot be included. To use it, open a folder without its subs",
    )
    .into()
}

fn settings_path() -> PathBuf {
    config_base().join(APP_DIR).join("settings.json")
}

/// Folder of the analysis cache: %LOCALAPPDATA%\\SmartFITSStacker\\cache (not roamed), else
/// $XDG_CACHE_HOME or ~/.cache.
fn cache_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(config_base)
        .join(APP_DIR)
        .join("cache")
}

/// Analysis cache limit; the least recently used entries are deleted beyond it.
const CACHE_MAX_BYTES: u64 = 4 << 30;

/// Entries are valid only for this build of the analysis code (version + hash of core/src).
fn frame_cache() -> FrameCache {
    // the tag is the analysis version, not the app's: an update keeps the saved results unless the
    // analysis itself changed. The tags of 0.8.1 and 0.8.2-pre (app version and core hash) hold the
    // same analysis (checked byte for byte) and are read too, as is version 1 (except stacked and
    // mono frames, whose valid area changed: see cache::older_entry_stale).
    FrameCache::new(cache_dir(), &format!("analysis-{}", fitstack_core::cache::ANALYSIS_VERSION))
        .with_aliases(&["analysis-1", "0.8.1-8c908c601ced0acb", "0.8.2-pre-31d5b0c0db060fd5"])
}

/// The app was called FitStack up to 0.6.26: carry its settings over once (the old folder is kept).
fn migrate_old_settings() {
    let new = settings_path();
    if new.exists() {
        return;
    }
    let old = config_base().join("FitStack").join("settings.json");
    if old.is_file() {
        if let Some(d) = new.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::copy(&old, &new);
    }
}

/// Colours shared with the author's other astronomy tools (navy night sky, amber accent).
mod pal {
    use eframe::egui::Color32;
    pub const BG: Color32 = Color32::from_rgb(0x0b, 0x10, 0x20);
    pub const SIDE: Color32 = Color32::from_rgb(0x0e, 0x15, 0x28);
    pub const PANEL: Color32 = Color32::from_rgb(0x11, 0x1a, 0x2e);
    pub const PANEL2: Color32 = Color32::from_rgb(0x17, 0x21, 0x3a);
    pub const HOVER: Color32 = Color32::from_rgb(0x1d, 0x2a, 0x48);
    pub const ACTIVE: Color32 = Color32::from_rgb(0x22, 0x30, 0x5a);
    pub const LINE: Color32 = Color32::from_rgb(0x27, 0x31, 0x4e);
    pub const LINE2: Color32 = Color32::from_rgb(0x3a, 0x4a, 0x75);
    pub const VIEW: Color32 = Color32::from_rgb(0x07, 0x0b, 0x16);
    pub const FG: Color32 = Color32::from_rgb(0xe3, 0xe8, 0xf4);
    pub const FG2: Color32 = Color32::from_rgb(0xc3, 0xca, 0xdb);
    pub const MUTED: Color32 = Color32::from_rgb(0x8e, 0x98, 0xb3);
    pub const AMBER: Color32 = Color32::from_rgb(0xf2, 0xb5, 0x4a);
    pub const AMBER_INK: Color32 = Color32::from_rgb(0x1b, 0x14, 0x05);
    pub const SKY: Color32 = Color32::from_rgb(0x7a, 0xb6, 0xea);
    pub const OK: Color32 = Color32::from_rgb(0x6c, 0xd3, 0x9b);
    pub const OK_DIM: Color32 = Color32::from_rgb(0x3b, 0x8f, 0x68);
    pub const OK_BG: Color32 = Color32::from_rgb(0x15, 0x34, 0x2a);
    pub const WARN: Color32 = Color32::from_rgb(0xef, 0x8a, 0x62);
    pub const WARN_DIM: Color32 = Color32::from_rgb(0xa8, 0x5a, 0x3c);
    pub const WARN_BG: Color32 = Color32::from_rgb(0x3a, 0x22, 0x19);
    pub const REF_BG: Color32 = Color32::from_rgb(0x3a, 0x2c, 0x10);
    pub const REF_FG: Color32 = Color32::from_rgb(0xf3, 0xdc, 0x7a);
}

/// Dark navy theme (always dark: the app is used at night).
fn apply_theme(ctx: &egui::Context) {
    use egui::{CornerRadius, Stroke};
    ctx.set_theme(egui::ThemePreference::Dark);
    let mut v = egui::Visuals::dark();
    v.panel_fill = pal::BG;
    v.window_fill = pal::PANEL;
    v.window_stroke = Stroke::new(1.0, pal::LINE);
    v.window_corner_radius = CornerRadius::same(10);
    v.extreme_bg_color = pal::VIEW;
    v.text_edit_bg_color = Some(pal::BG);
    v.faint_bg_color = pal::PANEL2;
    v.code_bg_color = pal::PANEL2;
    v.hyperlink_color = pal::SKY;
    v.warn_fg_color = pal::AMBER;
    v.error_fg_color = pal::WARN;
    v.selection.bg_fill = pal::ACTIVE;
    v.selection.stroke = Stroke::new(1.0, pal::SKY);
    let r = CornerRadius::same(6);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = pal::PANEL;
    w.noninteractive.weak_bg_fill = pal::PANEL;
    w.noninteractive.bg_stroke = Stroke::new(1.0, pal::LINE);
    w.noninteractive.fg_stroke = Stroke::new(1.0, pal::FG2);
    w.noninteractive.corner_radius = r;
    w.inactive.bg_fill = pal::LINE;
    w.inactive.weak_bg_fill = pal::PANEL2;
    w.inactive.bg_stroke = Stroke::new(1.0, pal::LINE);
    w.inactive.fg_stroke = Stroke::new(1.0, pal::FG);
    w.inactive.corner_radius = r;
    w.hovered.bg_fill = pal::LINE2;
    w.hovered.weak_bg_fill = pal::HOVER;
    w.hovered.bg_stroke = Stroke::new(1.0, pal::LINE2);
    w.hovered.fg_stroke = Stroke::new(1.5, pal::FG);
    w.hovered.corner_radius = r;
    w.active.bg_fill = pal::SKY;
    w.active.weak_bg_fill = pal::ACTIVE;
    w.active.bg_stroke = Stroke::new(1.0, pal::SKY);
    w.active.fg_stroke = Stroke::new(1.5, pal::FG);
    w.active.corner_radius = r;
    w.open.weak_bg_fill = pal::ACTIVE;
    w.open.bg_fill = pal::ACTIVE;
    w.open.bg_stroke = Stroke::new(1.0, pal::LINE2);
    w.open.fg_stroke = Stroke::new(1.0, pal::FG);
    w.open.corner_radius = r;
    ctx.set_visuals_of(egui::Theme::Dark, v);
    ctx.style_mut_of(egui::Theme::Dark, |st| {
        st.spacing.item_spacing = egui::vec2(8.0, 6.0);
        st.spacing.button_padding = egui::vec2(10.0, 4.0);
        st.spacing.interact_size.y = 24.0;
    });
}

/// Small rounded label ("chip").
/// Area-averaging resize of RGBA8 (each output pixel = mean over its footprint).
fn area_resample(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    // weights of the source pixels covering each output pixel along one axis
    fn taps(n: usize, on: usize) -> Vec<Vec<(usize, f32)>> {
        let f = n as f64 / on as f64;
        (0..on)
            .map(|o| {
                let (a, b) = (o as f64 * f, ((o + 1) as f64 * f).min(n as f64));
                let mut v = Vec::new();
                let mut i = a.floor() as usize;
                while (i as f64) < b && i < n {
                    let wgt = ((i + 1) as f64).min(b) - (i as f64).max(a);
                    if wgt > 0.0 {
                        v.push((i, (wgt / (b - a)) as f32));
                    }
                    i += 1;
                }
                v
            })
            .collect()
    }
    let tx = taps(w, ow);
    let ty = taps(h, oh);
    // on threads of its own: this runs on the UI thread, and the shared thread pool may be busy with
    // a CPU stack, which left the window waiting a second at a time for its turn
    fn rows<T: Send>(v: &mut [T], len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
        let per = (v.len() / len.max(1)).div_ceil(n).max(1);
        std::thread::scope(|s| {
            for (k, part) in v.chunks_mut(per * len.max(1)).enumerate() {
                let f = &f;
                s.spawn(move || part.chunks_mut(len.max(1)).enumerate().for_each(|(i, row)| f(k * per + i, row)));
            }
        });
    }
    // horizontal pass
    let mut mid = vec![0f32; ow * h * 4];
    rows(&mut mid, ow * 4, |y, row| {
        let s = &src[y * w * 4..(y + 1) * w * 4];
        for (ox, t) in tx.iter().enumerate() {
            let mut acc = [0f32; 4];
            for &(i, wgt) in t {
                for c in 0..4 {
                    acc[c] += s[i * 4 + c] as f32 * wgt;
                }
            }
            row[ox * 4..ox * 4 + 4].copy_from_slice(&acc);
        }
    });
    // vertical pass
    let mut out = vec![0u8; ow * oh * 4];
    rows(&mut out, ow * 4, |oy, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut acc = 0f32;
            for &(i, wgt) in &ty[oy] {
                acc += mid[i * ow * 4 + x] * wgt;
            }
            *o = acc.round().clamp(0.0, 255.0) as u8;
        }
    });
    out
}

fn chip(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) -> egui::Response {
    // one widget of known size, so horizontal_wrapped moves it to the next line whole
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), FontId::proportional(12.0), fg);
    let size = galley.size() + egui::vec2(16.0, 4.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    ui.painter().rect_filled(rect, 10.0, bg);
    ui.painter()
        .galley(rect.min + egui::vec2(8.0, 2.0), galley, fg);
    resp
}

/// A rounded panel ("card") grouping related controls.
fn card<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::new()
        .fill(pal::PANEL)
        .stroke(Stroke::new(1.0, pal::LINE))
        .corner_radius(10)
        .inner_margin(10)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// Filled primary button (amber) / outlined secondary action button.
fn primary_button(text: &str) -> egui::Button<'static> {
    egui::Button::new(
        egui::RichText::new(text.to_string())
            .color(pal::AMBER_INK)
            .strong(),
    )
    .fill(pal::AMBER)
    .min_size(egui::vec2(0.0, 28.0))
}
/// Sky-blue filled button (secondary action that should stand out, e.g. the strictness comparison).
fn accent_button(text: &str) -> egui::Button<'static> {
    egui::Button::new(egui::RichText::new(text.to_string()).color(pal::BG).strong()).fill(pal::SKY)
}
fn outline_button(text: &str) -> egui::Button<'static> {
    egui::Button::new(
        egui::RichText::new(text.to_string())
            .color(pal::AMBER)
            .strong(),
    )
    .fill(Color32::TRANSPARENT)
    .stroke(Stroke::new(1.0, pal::AMBER))
    .min_size(egui::vec2(0.0, 28.0))
}

fn setup_fonts(ctx: &egui::Context) {
    // (path, face index in .ttc). UI faces first; the Japanese font is used as the PRIMARY font so that
    // Latin digits and kana share one set of metrics (mixing fonts shifts the baseline).
    let candidates: [(&str, u32); 7] = [
        ("C:\\Windows\\Fonts\\meiryo.ttc", 2),  // Meiryo UI
        ("C:\\Windows\\Fonts\\YuGothR.ttc", 1), // Yu Gothic UI
        ("C:\\Windows\\Fonts\\YuGothM.ttc", 0),
        ("C:\\Windows\\Fonts\\BIZ-UDGothicR.ttc", 0),
        ("C:\\Windows\\Fonts\\msgothic.ttc", 0),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
        ("/usr/share/fonts/truetype/fonts-japanese-gothic.ttf", 0),
    ];
    for (p, idx) in candidates {
        if let Ok(bytes) = std::fs::read(p) {
            let mut fonts = egui::FontDefinitions::default();
            // clamp the face index to the number of faces in a .ttc (header "ttcf", count at offset 8)
            let faces = if bytes.len() > 12 && &bytes[0..4] == b"ttcf" {
                u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]])
            } else {
                1
            };
            let mut fd = egui::FontData::from_owned(bytes);
            fd.index = if idx < faces { idx } else { 0 };
            fonts.font_data.insert("jp".into(), Arc::new(fd));
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "jp".into());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("jp".into());
            ctx.set_fonts(fonts);
            return;
        }
    }
}

fn list_fits(dir: &Path) -> Vec<PathBuf> {
    let scan = |d: &Path| -> Vec<PathBuf> {
        std::fs::read_dir(d)
            .map(|rd| {
                // the type comes with the listing: asking for each file again took seconds for a
                // big folder on a network drive (only links are looked up)
                rd.flatten()
                    .filter(|e| fitstack_core::pipeline::is_fits_file(&e.path()))
                    .filter(|e| e.file_type().is_ok_and(|t| t.is_file() || (t.is_symlink() && e.path().is_file())))
                    .map(|e| e.path())
                    .collect()
            })
            .unwrap_or_default()
    };
    let mut v = scan(dir);
    // DWARF (DRACO) session folders keep the subs in "light/"
    let light = dir.join("light");
    if light.is_dir() {
        v.extend(scan(&light));
    }
    v.sort();
    v
}

impl App {
    /// Side-by-side view: whichever view moved away from the last synced zoom/pan leads.
    fn sync_split_views(&mut self) {
        let st = (self.stack_view.zoom, self.stack_view.pan);
        let fr = (self.frame_view.zoom, self.frame_view.pan);
        // a new stack result shown at fit takes the frame view with it
        let reset = self.stack_view.resets != self.split_resets;
        self.split_resets = self.stack_view.resets;
        let lead = if reset || st != self.split_last { st } else { fr };
        (self.stack_view.zoom, self.stack_view.pan) = lead;
        (self.frame_view.zoom, self.frame_view.pan) = lead;
        self.split_last = lead;
    }
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        setup_fonts(&cc.egui_ctx);
        apply_theme(&cc.egui_ctx);
        let (tx, rx) = channel();
        let folder_text = std::env::args().nth(1).unwrap_or_default();
        let mut app = App {
            folder_text,
            pending_open: None,
            frames: Vec::new(),
            ref_idx: None,
            selected: None,
            th: Thresholds::default(),
            mosaic: false,
            debayer: DebayerMode::Bilinear,
            kappa: 2.5,
            sigma_clip: true,
            cfa_sel: CfaSel::Auto,
            detect_sigma: 5.0,
            hot_fix: true,
            distortion_on: true,
            low_memory: true,
            stack_geo: Vec::new(),
            align_used: Vec::new(),
            ref_manual: false,
            stack_after_align: false,
            sky_next: false,
            stack_aligned: false,
            aligned_as: None,
            sky_note: None,
            night_switched: false,
            away_since: None,
            ended_badly: String::new(),
            ahead: None,
            use_gpu: true,
            unload_ai: true,
            gpu_name: Arc::new(std::sync::OnceLock::new()),
            split_last: (1.0, Vec2::ZERO),
            split_resets: 0,
            dist_info: None,
            flatten: false,
            normalize: true,
            view: View::Stack,
            stack_view: ImageView::new(),
            layout: Layout::Auto,
            live_mode: LiveMode::Off,
            live_label: None,
            frame_shown: false,
            preview_late: false,
            preview_at: None,
            frame_view: ImageView::new(),
            stack: None,
            stack_info: String::new(),
            job: Job::None,
            status: tr(
                "フォルダを開いてください（ウィンドウへのドラッグ＆ドロップも可）",
                "Open a folder (or drop it onto the window)",
            )
            .into(),
            progress: 0.0,
            tx,
            rx,
            cancel: Arc::new(AtomicBool::new(false)),
            thumb_size: 120.0,
            thumb_stf: None,
            filter_stf: std::collections::HashMap::new(),
            hot_map: Arc::new(Vec::new()),
            show_only_rejected: false,
            analyzed: 0,
            cache_hits: 0,
            last_frame: std::time::Instant::now(),
            last_dialog_ms: 0,
            eval_gen: 0,
            eval_running: false,
            eval_dirty: false,
            ctx: cc.egui_ctx.clone(),
            use_cache: true,
            save_name: String::new(),
            mosaic_auto_checked: false,
            scroll_to_sel: false,
            scroll_to_top: None,
            stack_exp: 0.0,
            stack_subs: 0,
            stack_method: String::new(),
            stack_filters: Vec::new(),
            stack_drizzle: false,
            stack_strict: "",
            stack_note: String::new(),
            stack_sky: None,
            plate_solve: false,
            net_ok: false,
            net_ask: false,
            wcs: None,
            sky: None,
            individual_stretch: false,
            accept_all: false,
            name_counts: false,
            neutral_bg: true,
            thumb_cols: 1,
            snr_weight: true,
            drizzle: false,
            last_settings: String::new(),
            found: None,
            cmp_open: false,
            cmp_rect: None,
            cmp: None,
            cmp_ref: None,
            cmp_scroll: None,
            append_mode: false,
            comet_mode: false,
            comet_marks: Default::default(),
            comet_results: None,
            comet_pics: None,
            stack_pic: None,
            crop_auto: None,
            comet_view: 1,
            preview_tx: None,
            settings_checked: std::time::Instant::now(),
        };
        app.load_settings();
        {
            let log = settings_path().with_file_name("SmartFITSStacker.log");
            if let Some(f) = fitstack_core::gpu::set_log_file(&log) {
                let _ = CRASH_LOG.set(f);
            }
            fitstack_core::gpu::log(&format!("{APP_NAME} {} start", env!("CARGO_PKG_VERSION")));
            let down = StackMark::look();
            if down {
                app.ended_badly = tr(
                    "前回のスタックが途中で終わったため、GPU とメモリを控えめに使います（結果は同じです）",
                    "The last stack ended unexpectedly: GPU and memory are now used cautiously (the result is the same)",
                )
                .into();
            }
            // a panic aborts the process (panic = "abort"): write where it happened first
            std::panic::set_hook(Box::new(|info| {
                let th = std::thread::current();
                fitstack_core::gpu::log(&format!("PANIC in thread {}: {info}", th.name().unwrap_or("?")));
            }));
            let gn = app.gpu_name.clone();
            let ctx = cc.egui_ctx.clone();
            std::thread::spawn(move || {
                let _ = gn.set(fitstack_core::gpu::info());
                ctx.request_repaint();
            });
        }
        if !app.ended_badly.is_empty() && std::env::args().nth(1).is_none() {
            app.status = app.ended_badly.clone();
        } else if !app.folder_text.is_empty() && std::env::args().nth(1).is_none() {
            // last folder from the settings: only put it in the path box (a big folder takes a
            // while to analyse; "Reload" opens it)
            app.status = trf!(
                "前回のフォルダ: {}（［再読込］で開きます）",
                "Last folder: {} (press [Reload] to open it)",
                app.folder_text
            );
        } else if !app.folder_text.is_empty() {
            // a folder (or file) given on the command line
            let p = PathBuf::from(&app.folder_text);
            if p.is_dir() {
                app.open_paths(list_fits(&p), &cc.egui_ctx);
            } else if p.is_file() {
                app.open_paths(vec![p], &cc.egui_ctx);
            } else {
                app.status = trf!(
                    "前回のフォルダが見つかりません: {}",
                    "Last folder not found: {}",
                    app.folder_text
                );
            }
        }
        app
    }

    fn snapshot_settings(&self) -> Settings {
        Settings {
            min_star_ratio: Some(self.th.min_star_ratio),
            max_fwhm_ratio: Some(self.th.max_fwhm_ratio),
            min_transparency: Some(self.th.min_transparency),
            max_bg_rise: Some(self.th.max_bg_rise),
            max_ell: Some(self.th.max_ell),
            max_cloud: Some(self.th.max_cloud),
            max_haze: Some(self.th.max_haze),
            max_noise: Some(self.th.max_noise),
            min_local_tr: Some(self.th.min_local_tr),
            superpixel: Some(self.debayer == DebayerMode::SuperPixel),
            kappa: Some(self.kappa),
            sigma_clip: Some(self.sigma_clip),
            cfa: Some(self.cfa_sel.key().into()),
            detect_sigma: Some(self.detect_sigma),
            hot_fix: Some(self.hot_fix),
            analysis_cache: Some(self.use_cache),
            distortion: Some(self.distortion_on),
            low_memory: Some(self.low_memory),
            gpu: Some(self.use_gpu),
            unload_ai: Some(self.unload_ai),
            take_memory: Some(self.unload_ai),
            flatten: Some(self.flatten),
            normalize: Some(self.normalize),
            thumb_size: Some(self.thumb_size),
            snr_weight: Some(self.snr_weight),
            accept_all: Some(self.accept_all),
            name_counts: Some(self.name_counts),
            neutral_bg: Some(self.neutral_bg),
            plate_solve: Some(self.plate_solve),
            net_ok: Some(self.net_ok),
            drizzle: Some(self.drizzle),
            last_folder: (!self.folder_text.is_empty()).then(|| self.folder_text.clone()),
            lang: Some(
                if fitstack_core::i18n::english() {
                    "en"
                } else {
                    "ja"
                }
                .into(),
            ),
            layout: Some(
                match self.layout {
                    Layout::Auto => "auto",
                    Layout::Split => "split",
                    Layout::Single => "single",
                }
                .into(),
            ),
            live: Some(
                match self.live_mode {
                    LiveMode::Off => "off",
                    LiveMode::Sec1 => "1s",
                    LiveMode::Every => "all",
                }
                .into(),
            ),
        }
    }

    fn load_settings(&mut self) {
        let Ok(txt) = std::fs::read_to_string(settings_path()) else {
            return;
        };
        let st = match serde_json::from_str::<Settings>(&txt) {
            Ok(st) => st,
            Err(e) => {
                // keep the broken file for the user, then continue with the defaults
                let bad = settings_path().with_extension("json.bad");
                let _ = std::fs::copy(settings_path(), &bad);
                fitstack_core::gpu::log(&format!("settings.json unreadable ({e}), kept as {}", bad.display()));
                self.status = trf!(
                    "設定ファイルが読めないため既定値で起動しました（元のファイルは {} に保存）",
                    "Settings could not be read, using defaults (the file was kept as {})",
                    bad.display()
                );
                return;
            }
        };
        let d = Thresholds::default();
        self.th = Thresholds {
            min_star_ratio: st.min_star_ratio.unwrap_or(d.min_star_ratio),
            max_fwhm_ratio: st.max_fwhm_ratio.unwrap_or(d.max_fwhm_ratio),
            min_transparency: st.min_transparency.unwrap_or(d.min_transparency),
            max_bg_rise: st.max_bg_rise.unwrap_or(d.max_bg_rise),
            max_ell: st.max_ell.unwrap_or(d.max_ell),
            max_cloud: st.max_cloud.unwrap_or(d.max_cloud),
            max_haze: st.max_haze.unwrap_or(d.max_haze),
            max_noise: st.max_noise.unwrap_or(d.max_noise),
            min_local_tr: st.min_local_tr.unwrap_or(d.min_local_tr),
        };
        let migrated = self.th.clone().migrate_haze();
        if (migrated.max_haze - self.th.max_haze).abs() > 1e-6 {
            fitstack_core::gpu::log(&format!(
                "settings: strictness preset saved with the old haze limit {:.2}, now {:.2} (0.7.8)",
                self.th.max_haze, migrated.max_haze
            ));
        }
        self.th = migrated;
        // a hand-edited or damaged file must not get past the slider ranges (or be NaN)
        let fit = |v: &mut f32, lo: f32, hi: f32, def: f32| *v = if v.is_finite() { v.clamp(lo, hi) } else { def };
        fit(&mut self.th.min_star_ratio, 0.1, 1.0, d.min_star_ratio);
        fit(&mut self.th.max_fwhm_ratio, 1.0, 3.0, d.max_fwhm_ratio);
        fit(&mut self.th.max_cloud, 0.1, 5.0, d.max_cloud);
        fit(&mut self.th.max_haze, 0.2, 10.0, d.max_haze);
        fit(&mut self.th.max_noise, 1.1, 5.0, d.max_noise);
        fit(&mut self.th.min_transparency, 0.1, 1.0, d.min_transparency);
        fit(&mut self.th.min_local_tr, 0.1, 1.0, d.min_local_tr);
        fit(&mut self.th.max_bg_rise, 1.0, 200.0, d.max_bg_rise);
        fit(&mut self.th.max_ell, 1.1, 3.0, d.max_ell);
        if let Some(v) = st.superpixel {
            self.debayer = if v {
                DebayerMode::SuperPixel
            } else {
                DebayerMode::Bilinear
            };
        }
        if let Some(v) = st.kappa.filter(|v| v.is_finite()) {
            self.kappa = v.clamp(1.5, 5.0);
        }
        if let Some(v) = &st.live {
            self.live_mode = match v.as_str() {
                "1s" => LiveMode::Sec1,
                "all" => LiveMode::Every,
                _ => LiveMode::Off,
            };
        }
        if let Some(v) = &st.layout {
            self.layout = match v.as_str() {
                "split" => Layout::Split,
                "single" => Layout::Single,
                _ => Layout::Auto,
            };
        }
        if let Some(v) = st.sigma_clip {
            self.sigma_clip = v;
        }
        if let Some(v) = &st.cfa {
            self.cfa_sel = CfaSel::from_key(v);
        }
        if let Some(v) = st.detect_sigma.filter(|v| v.is_finite()) {
            self.detect_sigma = v.clamp(3.0, 15.0);
        }
        if let Some(v) = st.analysis_cache {
            self.use_cache = v;
        }
        if let Some(v) = st.hot_fix {
            self.hot_fix = v;
        }
        if let Some(v) = st.distortion {
            self.distortion_on = v;
        }
        if let Some(v) = st.low_memory {
            self.low_memory = v;
        }

        if let Some(v) = st.gpu {
            self.use_gpu = v;
        }
        // the old setting (off by default) is not carried over: on until turned off here
        if let Some(v) = st.take_memory {
            self.unload_ai = v;
        }
        if let Some(v) = st.flatten {
            self.flatten = v;
        }
        if let Some(v) = st.normalize {
            self.normalize = v;
        }
        if let Some(v) = st.thumb_size.filter(|v| v.is_finite()) {
            self.thumb_size = v.clamp(70.0, 240.0);
        }
        if let Some(v) = st.snr_weight {
            self.snr_weight = v;
        }
        if let Some(v) = st.accept_all {
            self.accept_all = v;
        }
        if let Some(v) = st.name_counts {
            self.name_counts = v;
        }
        if let Some(v) = st.neutral_bg {
            self.neutral_bg = v;
        }
        // never on without the consent to use the network
        self.net_ok = st.net_ok.unwrap_or(false);
        self.plate_solve = self.net_ok && st.plate_solve.unwrap_or(false);
        if let Some(v) = st.drizzle {
            self.drizzle = v;
        }
        if self.folder_text.is_empty() {
            if let Some(f) = st.last_folder {
                self.folder_text = f;
            }
        }
        self.last_settings =
            serde_json::to_string_pretty(&self.snapshot_settings()).unwrap_or_default();
    }

    /// Write settings when anything changed (cheap: small JSON compared every frame).
    fn save_settings_if_changed(&mut self) {
        let Ok(txt) = serde_json::to_string_pretty(&self.snapshot_settings()) else {
            return;
        };
        if txt != self.last_settings {
            let p = settings_path();
            if let Some(d) = p.parent() {
                let _ = std::fs::create_dir_all(d);
            }
            // write a temporary file and replace in one step: an interrupted write never leaves a
            // half file that would reset every setting on the next start
            let tmp = p.with_extension("json.tmp");
            if std::fs::write(&tmp, &txt).is_ok() && std::fs::rename(&tmp, &p).is_ok() {
                self.last_settings = txt;
            }
        }
    }

    /// Linear nucleus track in reference coordinates from the marked frames.
    fn comet_track(&self) -> Option<CometTrack> {
        let pts: Vec<(f64, f64, f64)> = self
            .comet_marks
            .iter()
            .filter_map(|(&i, &(x, y))| {
                let f = self.frames.get(i)?;
                let t = frame_time(f.info.as_ref()?)?;
                let (xr, yr) = f.align?.t.apply(x, y);
                Some((t, xr, yr))
            })
            .collect();
        if pts.len() < 2 {
            return None;
        }
        CometTrack::fit(&pts)
    }

    /// Predicted nucleus position (frame full-res px) of frame i.
    fn comet_pos_in_frame(&self, tr: &CometTrack, i: usize) -> Option<(f64, f64)> {
        let f = &self.frames[i];
        let t = frame_time(f.info.as_ref()?)?;
        let p = tr.at(t);
        Some(f.align?.t.inverse().apply(p.0, p.1))
    }

    fn update_frame_marks(&mut self) {
        self.frame_view.marks.clear();
        if !self.comet_mode {
            return;
        }
        let Some(i) = self.selected else { return };
        if let Some(&(x, y)) = self.comet_marks.get(&i) {
            self.frame_view.marks.push((x, y, 8.0, Color32::YELLOW));
        }
        if let Some(tr) = self.comet_track() {
            if let Some((x, y)) = self.comet_pos_in_frame(&tr, i) {
                self.frame_view.marks.push((
                    x,
                    y,
                    12.0,
                    Color32::from_rgb(80, 200, 255),
                ));
            }
        }
    }

    fn start_comet_mark(&mut self, i: usize, x: f64, y: f64, ctx: &egui::Context) {
        let path = self.frames[i].path.clone();
        let choice = self.cfa_sel.choice();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let r = refine_nucleus(&path, choice, x, y);
            let _ = tx.send(Msg::CometMark(i, path, r, (x, y)));
            ctx.request_repaint();
        });
    }

    fn show_comet_result(&mut self, which: usize, ctx: &egui::Context) {
        let Some(rs) = self.comet_results.clone() else {
            return;
        };
        self.comet_view = which;
        let res = rs[which].clone();
        let img = self.comet_pics.as_ref().map_or_else(|| stack_preview(&res), |p| p[which].clone());
        self.stack_view.set(ctx, "stack", img.clone(), false);
        self.stack_pic = Some(img);
        self.stack_view.full_w = res.w;
        self.stack_view.full_h = res.h;
        if self.stack_view.crop.is_none() {
            self.stack_view.crop = Some(self.crop_for(&rs[1]));
        }
        self.stack = Some(res);
    }

    fn frame_gain(&self, f: &FrameEntry) -> f32 {
        // exposure: transparency is measured per second, the pixel values are not - a 10 s sub
        // must be scaled up 6x to match a 60 s reference
        let rexp = self
            .ref_idx
            .and_then(|r| self.frames[r].info.as_ref())
            .map(|r| r.exptime)
            .unwrap_or(1.0);
        let e = f
            .info
            .as_ref()
            .map(|i| (rexp / i.exptime.max(1e-6)) as f32)
            .unwrap_or(1.0);
        // transparency is judged within the frame's filter; the scale to the reference also needs
        // the ratio between filters (LP passes far less starlight than IRCUT)
        let fr = if f.verdict.filter_ratio > 0.0 {
            f.verdict.filter_ratio
        } else {
            1.0
        };
        let tr = (f.verdict.transparency * fr).max(0.01);
        // a stacked file may be scaled differently by the program that made it (e.g. Seestar
        // stacks are ~3x the sub level): always bring it to the sub scale, with a wide range
        let stacked = f.info.as_ref().map(|i| i.n_sub > 1).unwrap_or(false);
        if stacked || f.verdict.filter_ratio > 0.0 {
            (e / tr).clamp(0.02, 50.0)
        } else if self.normalize {
            e * (1.0 / tr).clamp(0.5, 2.0)
        } else {
            e
        }
    }

    /// Stacking weight: SNR-based ((σ_ref/σ_eff)², includes the benefit of stacked inputs and of
    /// longer exposures) or, when off, the exposure it holds (subs × exposure, in reference subs).
    fn frame_weight(&self, f: &FrameEntry) -> f32 {
        let Some(info) = f.info.as_ref() else {
            return 0.0;
        };
        let rexp = self
            .ref_idx
            .and_then(|r| self.frames[r].info.as_ref())
            .map(|r| r.exptime)
            .unwrap_or(info.exptime);
        if !self.snr_weight {
            return info.n_sub as f32 * (info.exptime / rexp.max(1e-6)) as f32;
        }
        let rnoise = self
            .ref_idx
            .and_then(|r| self.frames[r].info.as_ref())
            .map(|r| r.noise)
            .unwrap_or(info.noise);
        let eff = (info.noise * self.frame_gain(f)).max(1e-9);
        ((rnoise / eff).powi(2)).clamp(0.02, 500.0)
    }

    fn busy(&self) -> bool {
        self.job != Job::None
    }

    /// Add files to the current set (only the new ones are analysed), then re-align everything.
    fn add_paths(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        if self.busy() {
            return;
        }
        if self.frames.is_empty() {
            self.open_paths(paths, ctx);
            return;
        }
        let have: std::collections::HashSet<PathBuf> =
            self.frames.iter().map(|f| f.path.clone()).collect();
        let mut new: Vec<PathBuf> = paths.into_iter().filter(|p| !have.contains(p)).collect();
        new.sort();
        if new.is_empty() {
            self.status = tr(
                "追加するファイルはありません（すべて読込済み）",
                "Nothing to add (all files are already loaded)",
            )
            .into();
            return;
        }
        let start = self.frames.len();
        for p in new {
            self.frames.push(FrameEntry {
                name: p
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default(),
                path: p,
                info: None,
                err: None,
                thumb: Arc::default(),
                tw: 0,
                th: 0,
                tex: None,
                restretch: false,
                time: None,
                align: None,
                verdict: Verdict::default(),
                manual: Manual::Auto,
                dup: false,
                note: None,
                note_stacked: false,
                note_single: false,
                dist: None,
            });
        }
        self.append_mode = true;
        self.cache_hits = 0;
        self.aligned_as = None;
        self.stack = None;
        self.stack_view.clear();
        self.analyzed = start;
        let idx: Vec<usize> = (start..self.frames.len()).collect();
        self.start_analyze_idx(idx, ctx);
    }

    /// Open files; while a folder is still being analysed or aligned, that is cancelled first and
    /// the new files are opened when it has stopped.
    fn request_open(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        if matches!(self.job, Job::Analyze | Job::Align) && !paths.is_empty() {
            self.cancel.store(true, Ordering::Relaxed);
            self.pending_open = Some(paths);
            self.status = tr("読み込みを中止して開き直します…", "Stopping the current folder, then opening…").into();
            return;
        }
        self.open_paths(paths, ctx);
    }

    /// After a cancelled analysis/alignment: open what was asked for meanwhile. True if it did.
    fn open_pending(&mut self, ctx: &egui::Context) -> bool {
        match self.pending_open.take() {
            Some(p) => {
                self.job = Job::None;
                self.open_paths(p, ctx);
                true
            }
            None => false,
        }
    }

    fn open_paths(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        if self.busy() || paths.is_empty() {
            if !paths.is_empty() {
                self.status = tr("処理中はフォルダを開けません（■ 中止してから開いてください）", "Cannot open a folder while working (press ■ Cancel first)").into();
            } else {
                self.status = tr("FITSファイルが見つかりません (.fit/.fits/.fts)。__MACOSX フォルダはmacの付属情報なので、その外の同名フォルダを開いてください", "No FITS files found (.fit/.fits/.fts). __MACOSX only holds Mac metadata: open the folder of the same name outside it").into();
            }
            return;
        }
        if let Some(d) = paths[0].parent() {
            self.folder_text = d.display().to_string();
            self.save_name = d.join("SFStacker_result.fits").display().to_string();
        }
        // files of other folders kept in RAM are let go
        fitstack_core::fits::retain_file_cache(&paths);
        // verdicts still being worked out belong to the old set
        self.eval_gen += 1;
        self.eval_running = false;
        self.eval_dirty = false;
        self.frames = paths
            .iter()
            .map(|p| FrameEntry {
                path: p.clone(),
                name: p
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default(),
                info: None,
                err: None,
                thumb: Arc::default(),
                tw: 0,
                th: 0,
                tex: None,
                restretch: false,
                time: None,
                align: None,
                verdict: Verdict::default(),
                manual: Manual::Auto,
                dup: false,
                note: None,
                note_stacked: false,
                note_single: false,
                dist: None,
            })
            .collect();
        self.ref_idx = None;
        self.ref_manual = false;
        self.aligned_as = None;
        self.stack_after_align = false;
        self.night_switched = false;
        self.selected = None;
        self.thumb_stf = None;
        self.comet_marks.clear();
        self.comet_results = None;
        self.comet_pics = None;
        self.stack_pic = None;
        self.crop_auto = None;
        self.stack = None;
        self.cmp = None;
        self.cmp_rect = None;
        self.cmp_ref = None;
        // the other folder's hot pixels and search results
        self.hot_map = Arc::new(Vec::new());
        self.found = None;
        self.stack_view.clear();
        self.stack_view.crop = None;
        self.stack_view.marks.clear();
        self.stack_info.clear();
        self.stack_geo.clear();
        // the selected-frame view still showed the previous folder's image
        self.frame_view.clear();
        self.frame_view.marks.clear();
        self.frame_view.clicked = None;
        self.dist_info = None;
        self.analyzed = 0;
        self.cache_hits = 0;
        self.mosaic_auto_checked = false;
        self.append_mode = false;
        let idx: Vec<usize> = (0..self.frames.len()).collect();
        self.start_analyze_idx(idx, ctx);
    }

    fn start_analyze_idx(&mut self, idx: Vec<usize>, ctx: &egui::Context) {
        self.job = Job::Analyze;
        self.cancel.store(false, Ordering::Relaxed);
        let paths: Vec<(usize, PathBuf)> = idx
            .iter()
            .map(|&i| (i, self.frames[i].path.clone()))
            .collect();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let cancel = self.cancel.clone();
        let choice = self.cfa_sel.choice();
        let sigma = self.detect_sigma;
        let cache = self.use_cache.then(frame_cache);
        std::thread::spawn(move || {
            // already analysed frames: from the cache, without reading the pixels
            let mut paths = paths;
            if let Some(c) = &cache {
                let miss: Vec<bool> = paths
                    .par_iter()
                    .map(|(i, p)| {
                        if cancel.load(Ordering::Relaxed) {
                            return true;
                        }
                        match c.get(p, choice, sigma) {
                            Some(info) => {
                                let _ = tx.send(Msg::Analyzed(*i, Box::new(Ok(info)), true));
                                ctx.request_repaint();
                                false
                            }
                            None => true,
                        }
                    })
                    .collect();
                let mut m = miss.into_iter();
                paths.retain(|_| m.next().unwrap_or(true));
            }
            // limit parallelism by frame size (memory). Subs mixed with stacked or drizzle results:
            // the large files on their own afterwards, with fewer threads, so that one of them does
            // not slow the whole folder down. The size of a small file says enough (16 bits per
            // value; an 8-bit or a float file is counted a little wrong); large ones by their header
            let cores = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            let threads = |p: &PathBuf| {
                let len = std::fs::metadata(p).map(|m| m.len() as usize).unwrap_or(0);
                let px = if len < 100_000_000 {
                    len / 2
                } else {
                    fits::read_header(p).map_or(len / 2, |(h, _)| {
                        let planes = if h.get_i64("NAXIS").unwrap_or(2) >= 3 { h.get_i64("NAXIS3").unwrap_or(1) } else { 1 };
                        (h.get_i64("NAXIS1").unwrap_or(1).max(1) * h.get_i64("NAXIS2").unwrap_or(1).max(1) * planes.clamp(1, 4)) as usize
                    })
                };
                // bytes per frame in flight (approx)
                (6_000_000_000usize / (px * 4 * 4).max(1)).clamp(1, cores)
            };
            let mut by_threads: std::collections::BTreeMap<usize, Vec<(usize, PathBuf)>> = Default::default();
            for (i, p) in paths {
                by_threads.entry(threads(&p)).or_default().push((i, p));
            }
            let one = |i: usize, p: &PathBuf| {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let r = analyze_frame(p, choice, sigma);
                if let (Some(c), Ok(info)) = (&cache, &r) {
                    c.put(p, choice, sigma, info);
                }
                let _ = tx.send(Msg::Analyzed(i, Box::new(r), false));
                ctx.request_repaint();
            };
            for (nthreads, paths) in by_threads.iter().rev() {
                match rayon::ThreadPoolBuilder::new().num_threads(*nthreads).build() {
                    Ok(pool) => pool.install(|| paths.par_iter().for_each(|(i, p)| one(*i, p))),
                    Err(e) => {
                        // no threads to be had: one frame at a time rather than stopping the app
                        fitstack_core::gpu::log(&format!("analysis thread pool failed ({e}), analysing one frame at a time"));
                        paths.iter().for_each(|(i, p)| one(*i, p));
                    }
                }
            }
            if let Some(c) = &cache {
                c.prune(CACHE_MAX_BYTES);
            }
            let _ = tx.send(Msg::AnalyzeDone);
            ctx.request_repaint();
        });
    }

    fn infos(&self) -> Vec<Option<FrameInfo>> {
        self.frames.iter().map(|f| f.info.as_deref().cloned()).collect()
    }

    fn start_align(&mut self, ctx: &egui::Context) {
        let Some(r) = self.ref_idx else { return };
        self.job = Job::Align;
        self.cancel.store(false, Ordering::Relaxed);
        self.status = tr("位置合わせ中…", "Aligning…").into();
        let shared: Vec<Option<Arc<FrameInfo>>> = self.frames.iter().map(|f| f.info.clone()).collect();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let cancel = self.cancel.clone();
        let mosaic = self.mosaic;
        let dist_on = self.distortion_on;
        let th = self.th.clone();
        let used = self.used_mask();
        self.align_used = used.clone();
        let masked = used.iter().any(|&u| !u);
        let choice = self.cfa_sel.choice();
        let sigma = self.detect_sigma;
        let on_sky = std::mem::take(&mut self.sky_next);
        self.sky = None;
        self.sky_note = None;
        self.stack_aligned = false;
        // a re-evaluation still running would bring verdicts for the old alignment
        self.eval_gen += 1;
        self.eval_running = false;
        self.eval_dirty = false;
        std::thread::spawn(move || {
            // the aligner takes owned infos: copied here, off the UI thread
            let infos: Vec<Option<FrameInfo>> = shared.iter().map(|f| f.as_deref().cloned()).collect();
            drop(shared);
            let n = infos.len();
            let step = |d: usize, t: usize| {
                let _ = tx.send(Msg::Progress(
                    d as f32 / t.max(1) as f32,
                    if on_sky { trf!("星表と照合 {d}/{n}", "Matching with the star catalogue {d}/{n}") } else { trf!("位置合わせ {d}/{n}", "Aligning {d}/{n}") },
                ));
                ctx.request_repaint();
            };
            let mut info = None;
            // plate solving on: every frame on the star catalogue; by the stars of the frames when
            // that is not possible
            let placed = if on_sky {
                let say = |m: String| {
                    let _ = tx.send(Msg::Progress(0.0, m));
                    ctx.request_repaint();
                };
                match plate::align(&infos, r, mosaic, &say, &step, &cancel) {
                    Ok((p, cat)) => {
                        let note = trf!(
                            "プレートソルブ {}/{}枚",
                            "Plate solved {}/{} frames",
                            p.solved.iter().filter(|&&s| s).count(),
                            infos.iter().flatten().count()
                        );
                        // (said on the screen, too: otherwise they would only seem to have failed)
                        let note = if p.elsewhere > 0 {
                            trf!("{note}（離れた場所の {} 枚は使いません）", "{note} ({} frames elsewhere in the sky not used)", p.elsewhere)
                        } else {
                            note
                        };
                        let _ = tx.send(Msg::Sky(Some(Arc::new((p.wcs.clone(), cat))), note));
                        Some(p)
                    }
                    Err(e) => {
                        fitstack_core::gpu::log(&format!("star catalogue not used: {e}"));
                        let _ = tx.send(Msg::Sky(None, trf!("プレートソルブできないため、星どうしの照合で位置合わせしました（{e}）", "Not plate solved, aligned by the stars of the frames ({e})")));
                        None
                    }
                }
            } else {
                None
            };
            let (res, sky) = match placed {
                Some(p) => (p.aligns, Some(p.sky)),
                None => (align_used(&infos, masked.then_some(&used[..]), r, mosaic, &step, &cancel), None),
            };
            let mut dists = vec![None; n];
            let mut res = res;
            let mut infos = infos;
            // frames stored mirrored whose header pattern no longer fits their pixels
            let cfa_fix = if cancel.load(Ordering::Relaxed) {
                Vec::new()
            } else {
                fitstack_core::pipeline::mirrored_cfa_fix(&infos, &res, r, choice, sigma)
            };
            for (i, nf, al) in &cfa_fix {
                fitstack_core::gpu::log(&format!(
                    "mirrored frame {}: Bayer pattern {} -> {}, aligned again: {}",
                    nf.name,
                    infos[*i].as_ref().and_then(|f| f.cfa).map(|c| c.name()).unwrap_or("-"),
                    nf.cfa.map(|c| c.name()).unwrap_or("-"),
                    al.map(|a| format!("{} stars", a.n_match)).unwrap_or_else(|| "no, kept where it was".into())
                ));
                infos[*i] = Some(nf.clone());
                // aligned directly to the reference; a mosaic frame that only a chain reaches keeps
                // its place (the pattern does not move the stars)
                if al.is_some() {
                    res[*i] = *al;
                }
            }
            // the distortion model from the used frames only (the others keep their alignment)
            let aside: Vec<(usize, FrameInfo)> = if masked {
                (0..n)
                    .filter(|&i| !used[i] && i != r)
                    .filter_map(|i| infos[i].take().map(|f| (i, f)))
                    .collect()
            } else {
                Vec::new()
            };
            // (on the catalogue always: the panels of a mosaic lie on different planes of the sky)
            if (dist_on || sky.is_some()) && !cancel.load(Ordering::Relaxed) {
                if let Some(rf) =
                    fitstack_core::distortion::refine_on(&infos, &res, r, true, sky.as_ref(), &|p, m| {
                        let _ = tx.send(Msg::Progress(p, m.to_string()));
                        ctx.request_repaint();
                    })
                {
                    info = Some(trf!(
                        "歪み補正: 残差 {:.2}→{:.2}px（最大 {:.1}px 補正）",
                        "Distortion correction: residual {:.2}→{:.2} px (max {:.1} px)",
                        rf.shared.rms_before,
                        rf.shared.rms_after,
                        rf.shared.max_shift
                    ));
                    res = rf.aligns;
                    dists = rf.per_frame;
                }
            }
            for (i, f) in aside {
                infos[i] = Some(f);
            }
            // the verdicts too: evaluating takes seconds for a thousand frames
            let verdicts = evaluate(&infos, &res, r, &th, mosaic);
            let _ = tx.send(Msg::Aligned(res, dists, info, verdicts, cfa_fix));
            ctx.request_repaint();
        });
    }

    /// Judge the frames again with the current thresholds, in the background: evaluating takes
    /// seconds for a thousand frames (3.7 s for 1085 on 2 cores), which froze the window when it
    /// ran on the UI thread. Changes made meanwhile are judged once the running one is done.
    fn reevaluate(&mut self) {
        let Some(r) = self.ref_idx else { return };
        if self.eval_running {
            self.eval_dirty = true;
            return;
        }
        self.eval_running = true;
        self.eval_dirty = false;
        self.eval_gen += 1;
        let gen = self.eval_gen;
        let shared: Vec<Option<Arc<FrameInfo>>> = self.frames.iter().map(|f| f.info.clone()).collect();
        let aligns: Vec<Option<AlignResult>> = self.frames.iter().map(|f| f.align).collect();
        let th = self.th.clone();
        let mosaic = self.mosaic;
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let infos: Vec<Option<FrameInfo>> = shared.iter().map(|f| f.as_deref().cloned()).collect();
            drop(shared);
            let v = evaluate(&infos, &aligns, r, &th, mosaic);
            let _ = tx.send(Msg::Evaluated(gen, v));
            ctx.request_repaint();
        });
    }

    /// Put verdicts on the frames ("All": metrics kept, no automatic rejection).
    fn apply_verdicts(&mut self, v: Vec<Verdict>) {
        if v.len() != self.frames.len() {
            return;
        }
        let all = self.accept_all;
        for (f, mut v) in self.frames.iter_mut().zip(v) {
            if all && f.info.is_some() && f.align.is_some() {
                // keep the metrics for the tooltip, drop the automatic rejection
                v.ok = true;
                v.reasons.clear();
            }
            f.verdict = v;
        }
        let n = self.frames.iter().filter(|f| f.verdict.ok && f.align.is_some()).count();
        fitstack_core::gpu::log(&format!("judged: {n} of {} frames pass", self.frames.len()));
    }

    /// Mixed sessions or stacked inputs -> stretch each thumbnail individually.
    fn auto_individual(&self) -> bool {
        let infos: Vec<&FrameInfo> = self.frames.iter().filter_map(|f| f.info.as_deref()).collect();
        if infos.iter().any(|i| i.n_sub > 1) {
            return true;
        }
        let mut nights: Vec<String> = infos
            .iter()
            .filter_map(|i| i.date_obs.as_ref().map(|d| d.chars().take(10).collect()))
            .collect();
        nights.sort();
        nights.dedup();
        nights.len() > 1
    }

    fn rebuild_thumbs(&mut self, ctx: &egui::Context) {
        let Some(r) = self.ref_idx else { return };
        let rf = &self.frames[r];
        if rf.thumb.is_empty() {
            return;
        }
        let n = rf.tw * rf.th;
        let stf = stretch::auto_stf(&rf.thumb, n, 3, true, 0.22);
        self.thumb_stf = if self.individual_stretch {
            None
        } else {
            Some(stf)
        };
        // one shared stretch per filter, from the best frame of that filter
        let ref_filter = rf.info.as_ref().and_then(|i| i.filter.clone());
        let mut best: std::collections::HashMap<Option<String>, usize> =
            std::collections::HashMap::new();
        for (i, f) in self.frames.iter().enumerate() {
            let Some(info) = f.info.as_ref() else {
                continue;
            };
            if f.thumb.is_empty() || info.filter == ref_filter {
                continue;
            }
            let e = best.entry(info.filter.clone()).or_insert(i);
            if fitstack_core::pipeline::quality_score(info)
                > fitstack_core::pipeline::quality_score(self.frames[*e].info.as_ref().unwrap())
            {
                *e = i;
            }
        }
        self.filter_stf = best
            .into_iter()
            .map(|(k, i)| {
                let f = &self.frames[i];
                (k, stretch::auto_stf(&f.thumb, f.tw * f.th, 3, true, 0.22))
            })
            .collect();
        // the images themselves when they come into view (the old ones stay until then)
        for f in &mut self.frames {
            f.restretch = !f.thumb.is_empty();
        }
        ctx.request_repaint();
    }

    fn set_reference(&mut self, i: usize, ctx: &egui::Context) {
        if self.busy() || self.frames[i].info.is_none() {
            return;
        }
        self.ref_idx = Some(i);
        self.ref_manual = true;
        self.rebuild_thumbs(ctx);
        self.start_align(ctx);
    }

    /// Frames judged and nothing running: their files are read into RAM while the user looks at
    /// them, so the stack does not wait for the disk (993 frames from a USB disk: two minutes).
    fn read_ahead(&mut self, ctx: &egui::Context) {
        let stop = |a: &mut Option<(u64, Arc<AtomicBool>, Arc<std::sync::atomic::AtomicUsize>, usize)>| {
            if let Some(a) = a.take() {
                a.1.store(true, Ordering::Relaxed);
            }
        };
        if self.busy() || self.eval_running || self.ref_idx.is_none() {
            stop(&mut self.ahead);
            return;
        }
        if ctx.input(|i| i.viewport().focused == Some(false) || i.viewport().minimized == Some(true)) {
            // (one that runs goes on; the files are let go after a while, see `release_when_away`)
            return;
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let mut n = 0;
        for f in self.frames.iter().filter(|f| f.included()) {
            f.path.hash(&mut h);
            n += 1;
        }
        let key = h.finish();
        if let Some((k, _, done, want)) = &self.ahead {
            if *k == key {
                if done.load(Ordering::Relaxed) < *want {
                    ctx.request_repaint_after(std::time::Duration::from_millis(500));
                }
                return;
            }
        }
        stop(&mut self.ahead);
        if n < 2 {
            return;
        }
        let paths: Vec<PathBuf> = self.frames.iter().filter(|f| f.included()).map(|f| f.path.clone()).collect();
        let (s, done) = (Arc::new(AtomicBool::new(false)), Arc::new(std::sync::atomic::AtomicUsize::new(0)));
        self.ahead = Some((key, s.clone(), done.clone(), n));
        std::thread::spawn(move || fitstack_core::fits::read_ahead(&paths, &s, &done));
    }

    /// The files kept in RAM (tens of GB with a big folder) are for stacking again quickly. While
    /// the window is in the background (minimised, or another app in front) with nothing running
    /// for 30 s, they are let go: the app in front may need the memory (AstroWizard could not get
    /// 2 GB for a big stack while they were held). Opened again, the files are read from disk.
    /// Only when RAM is getting short, though: with 80 GB free, 24 GB of files were let go and
    /// read again each time the user looked at another window.
    fn release_when_away(&mut self, ctx: &egui::Context) {
        let (n, bytes) = fitstack_core::fits::file_cache_size();
        let away = ctx.input(|i| i.viewport().focused == Some(false) || i.viewport().minimized == Some(true));
        if !away || self.busy() || self.eval_running || bytes == 0 {
            self.away_since = None;
            return;
        }
        let since = *self.away_since.get_or_insert_with(std::time::Instant::now);
        let short = fitstack_core::sysmem::available().is_none_or(|(ram, commit)| ram < 16 << 30 || commit < 24 << 30);
        if since.elapsed() >= std::time::Duration::from_secs(30) && short {
            if let Some(a) = self.ahead.take() {
                a.1.store(true, Ordering::Relaxed);
            }
            fitstack_core::fits::clear_file_cache();
            self.away_since = None;
            fitstack_core::gpu::log(&format!(
                "window in the background: files kept in RAM let go ({n} files, {:.1} GB)",
                bytes as f64 / 1e9
            ));
        } else {
            // no input comes while in the background: look again in a few seconds
            ctx.request_repaint_after(std::time::Duration::from_secs(5));
        }
    }

    /// Frames that shape the alignment: all but those excluded by hand (a whole night switched
    /// off, or frame by frame). Frames dropped as duplicates of a stacked file still count, as
    /// before. Nothing left -> all.
    fn used_mask(&self) -> Vec<bool> {
        let m: Vec<bool> = self
            .frames
            .iter()
            .map(|f| f.manual != Manual::Exclude || f.dup)
            .collect();
        if m.iter().any(|&u| u) {
            m
        } else {
            vec![true; m.len()]
        }
    }

    /// Reference among the used frames (subs preferred, as at loading).
    fn pick_ref(&self, used: &[bool]) -> Option<usize> {
        let infos: Vec<Option<Arc<FrameInfo>>> = self
            .frames
            .iter()
            .zip(used)
            .map(|(f, &u)| f.info.clone().filter(|_| u))
            .collect();
        let has_sub = infos.iter().flatten().any(|i| i.n_sub == 1);
        let pool: Vec<Option<Arc<FrameInfo>>> = if has_sub {
            infos.into_iter().map(|i| i.filter(|x| x.n_sub == 1)).collect()
        } else {
            infos
        };
        choose_reference(&pool)
    }

    /// The selection of used frames changed: align again when it matters, so that a night (or
    /// any set of frames) comes out as it would alone in its folder - the reference comes from the
    /// used frames and, in a mosaic, only they are chained and adjusted together. Returns true when
    /// an alignment was started.
    fn used_changed(&mut self, ctx: &egui::Context) -> bool {
        if self.busy() || self.ref_idx.is_none() {
            return false;
        }
        let mask = self.used_mask();
        if mask == self.align_used {
            return false;
        }
        let r = self.ref_idx.unwrap();
        let keep = self.ref_manual && mask.get(r).copied().unwrap_or(false);
        let nr = if keep { Some(r) } else { self.pick_ref(&mask).or(Some(r)) };
        if !self.mosaic && nr == Some(r) {
            // direct alignment to the same reference: nothing changes
            self.align_used = mask;
            return false;
        }
        if nr != Some(r) {
            self.ref_manual = false;
            self.ref_idx = nr;
            self.rebuild_thumbs(ctx);
        }
        fitstack_core::gpu::log(&format!(
            "frame selection changed: aligning again ({} of {} frames used, reference #{})",
            mask.iter().filter(|&&u| u).count(),
            mask.len(),
            nr.unwrap() + 1
        ));
        self.start_align(ctx);
        self.status = tr(
            "使うフレームが変わったので、位置合わせし直しています…",
            "The frames in use changed: aligning again…",
        )
        .into();
        true
    }

    /// Live view for the next stack (None when off): sends the frame being added and the
    /// stretched image so far to the UI.
    fn live_sink(&self, ctx: &egui::Context) -> Option<Arc<fitstack_core::live::Live>> {
        use fitstack_core::live::{Live, LiveEvent};
        let interval: f64 = match self.live_mode {
            LiveMode::Off => return None,
            LiveMode::Sec1 => 1.0,
            LiveMode::Every => 0.0,
        };
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};
        let tx = std::sync::Mutex::new(self.tx.clone());
        let ctx = ctx.clone();
        // the frame being added is followed at most this often: every strip goes through all the
        // frames (hundreds a second), and each one followed is read and shown
        let frame_gap = Duration::from_secs_f64(interval.max(0.2));
        let frame_at = std::sync::Mutex::new(None::<Instant>);
        let unseen = Arc::new(AtomicBool::new(false));
        let unseen2 = unseen.clone();
        // the picture so far, its stretch, when that was worked out and for which pass
        type Shown = (egui::ColorImage, stretch::Stf, Instant, usize);
        let shown = std::sync::Mutex::new(None::<Shown>);
        Some(Arc::new(Live {
            interval,
            ready: Box::new(move || !unseen2.load(Ordering::Acquire)),
            sink: Box::new(move |ev| {
                let msg = match ev {
                    LiveEvent::Frame(p) => {
                        let mut at = frame_at.lock().unwrap();
                        if at.is_some_and(|t| t.elapsed() < frame_gap) {
                            return;
                        }
                        *at = Some(Instant::now());
                        Msg::LiveFrame(p)
                    }
                    LiveEvent::Image { w, h, planes, data, rows, done, total, pass, passes } => {
                        // the stretch is worked out now and then; in between only the rows that
                        // changed are drawn again (one strip of many)
                        let mut shown = shown.lock().unwrap();
                        let (img, rows) = match shown.as_mut().filter(|s| s.0.size == [w, h] && s.3 == pass && s.2.elapsed() < Duration::from_millis(500)) {
                            Some(s) => (s, rows),
                            None => {
                                let stf = fitstack_core::live::live_stf(data, w * h, planes);
                                let img = shown.take().map(|s| s.0).filter(|i| i.size == [w, h]).unwrap_or_else(|| egui::ColorImage::filled([w, h], Color32::BLACK));
                                (shown.insert((img, stf, Instant::now(), pass)), (0, h))
                            }
                        };
                        stretch::rows_rgba8(data, w, h, planes, &img.1, rows.0, &mut img.0.as_raw_mut()[rows.0 * w * 4..rows.1 * w * 4]);
                        let label = if passes > 1 {
                            trf!("途中経過  パス{}/{}  {}/{}枚", "In progress  pass {}/{}  {}/{} frames", pass + 1, passes, done, total)
                        } else {
                            trf!("途中経過  {}/{}枚", "In progress  {}/{} frames", done, total)
                        };
                        unseen.store(true, Ordering::Release);
                        Msg::LiveImage(Arc::new(img.0.clone()), label, Unseen(unseen.clone()))
                    }
                };
                let _ = tx.lock().unwrap().send(msg);
                ctx.request_repaint();
            }),
        }))
    }

    /// Show the current stack result again (or nothing) after a live view that did not finish.
    fn restore_stack_view(&mut self, ctx: &egui::Context) {
        if self.comet_results.is_some() {
            let which = self.comet_view;
            self.show_comet_result(which, ctx);
        } else if let Some(res) = self.stack.clone() {
            let img = self.stack_pic.clone().unwrap_or_else(|| stack_preview(&res));
            self.stack_view.set(ctx, "stack", img, true);
            self.stack_view.full_w = res.w;
            self.stack_view.full_h = res.h;
            self.stack_view.crop = Some(self.crop_for(&res));
        } else {
            self.stack_view.clear();
        }
    }

    fn start_preview(&mut self, i: usize, ctx: &egui::Context) {
        self.preview_late = false;
        self.preview_at = Some(std::time::Instant::now());
        let path = self.frames[i].path.clone();
        let choice = self.cfa_sel.choice();
        let filt = self.frames[i].info.as_ref().map(|x| x.filter.clone());
        let stf = self.thumb_stf.map(|s| {
            filt.and_then(|k| self.filter_stf.get(&k).copied())
                .unwrap_or(s)
        });
        if self.preview_tx.is_none() {
            let (jtx, jrx) = channel::<PreviewJob>();
            let tx = self.tx.clone();
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                while let Ok(mut job) = jrx.recv() {
                    // skip requests that were overtaken while the previous one was loading
                    while let Ok(newer) = jrx.try_recv() {
                        job = newer;
                    }
                    let Ok((img, cfa)) = load_raw(&job.path, job.choice) else {
                        continue;
                    };
                    let (data, w, h, planes) = if let Some(c) = cfa {
                        let (d, w, h) = cfa::superpixel(&img.data, img.w, img.h, c);
                        (d, w, h, 3)
                    } else {
                        (img.data, img.w, img.h, img.planes.min(3))
                    };
                    let (d, dw, dh) = stretch::downsample(&data, w, h, planes, 2048);
                    let stf = job
                        .stf
                        .unwrap_or_else(|| stretch::auto_stf(&d, dw * dh, planes, false, 0.22));
                    let rgba = stretch::to_rgba8(&d, dw, dh, planes, &stf);
                    let _ = tx.send(Msg::Preview(job.i, job.path, pic(&rgba, dw, dh)));
                    ctx.request_repaint();
                }
            });
            self.preview_tx = Some(jtx);
        }
        if let Some(t) = &self.preview_tx {
            let _ = t.send(PreviewJob {
                i,
                path,
                choice,
                stf,
            });
        }
    }

    /// Default crop of a result (usual auto crop).
    fn crop_for(&self, res: &StackResult) -> [f32; 4] {
        self.crop_auto.unwrap_or_else(|| match &self.comet_results {
            // comet mode: the comet-aligned one's crop for both
            Some(rs) => auto_crop(&rs[1], false),
            None => auto_crop(res, self.mosaic),
        })
    }

    /// Crop to the area every stacked frame covers.
    fn common_crop(&self, res: &StackResult) -> Option<[f32; 4]> {
        let (x, y, w, h) = fitstack_core::pipeline::common_rect(
            &self.stack_geo,
            &res.canvas_to_ref,
            res.w,
            res.h,
        )?;
        Some([x as f32, y as f32, (x + w) as f32, (y + h) as f32])
    }

    /// Stack inputs from the included frames: the frames, the level / local matching inputs
    /// (`with_levels`), the reference position and the filters.
    fn stack_job(&self, rf: &FrameInfo, with_levels: bool) -> StackJob {
        let frames: Vec<StackFrame> = self
            .frames
            .iter()
            .filter(|f| f.included())
            .map(|f| {
                let info = f.info.as_ref().unwrap();
                StackFrame {
                    path: f.path.clone(),
                    cfa: info.cfa,
                    t: f.align.unwrap().t,
                    chan_bg: info.chan_bg,
                    gain: self.frame_gain(f),
                    w: info.w,
                    h: info.h,
                    planes: info.planes,
                    group: f.verdict.group,
                    weight: self.frame_weight(f),
                    level: [[0.0; 7]; 3],
                    dist: f.dist.clone(),
                    mask: None,
                    bgcorr: None,
                    valid: info.valid,
                }
            })
            .collect();
        // frames through the reference filter (mixed IRCUT + LP sessions: stars are taken from these)
        let rfilt = rf.filter.clone();
        let filt: Vec<Option<String>> = self
            .frames
            .iter()
            .filter(|f| f.included())
            .map(|f| f.info.as_ref().and_then(|i| i.filter.clone()))
            .collect();
        let mut filters: Vec<Option<String>> = filt.clone();
        filters.sort();
        filters.dedup();
        // reference filter first
        filters.sort_by_key(|k| if *k == rfilt { 0 } else { 1 });
        let mixed = filters.len() > 1 && filters[0] == rfilt;
        let level_in: Vec<(Arc<FrameInfo>, fitstack_core::align::Affine, f32)> = if with_levels {
            self.frames
                .iter()
                .filter(|f| f.included())
                .map(|f| {
                    (
                        f.info.clone().unwrap(),
                        f.align.unwrap().t,
                        self.frame_gain(f),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let anchor = self
            .frames
            .iter()
            .filter(|f| f.included())
            .position(|f| Some(&f.path) == self.ref_idx.map(|r| &self.frames[r].path))
            .unwrap_or(0);
        StackJob { frames, level_in, anchor, filt, filters, mixed }
    }

    fn start_stack(&mut self, ctx: &egui::Context) {
        // one job at a time (the buttons are disabled meanwhile; this guards other callers);
        // not on verdicts that are being worked out again
        if self.busy() || self.eval_running {
            return;
        }
        // Plate solving on: now the frames go on the star catalogue (opening a folder aligned them by
        // their stars). The placement is kept for the next stack; when the catalogue could not be
        // used, this stack goes on without and the next one tries again
        if !std::mem::take(&mut self.stack_aligned) {
            let want = self.plate_solve && self.net_ok;
            // frames switched off since the alignment: align for the frames in use first
            self.sky_next = want;
            if self.used_changed(ctx) {
                self.stack_after_align = true;
                return;
            }
            self.sky_next = want;
            // (or the last alignment was cancelled and holds only a part of the frames)
            let redo = want != self.sky.is_some() || self.aligned_as.is_none();
            if redo && self.ref_idx.is_some() && self.frames.iter().any(|f| f.included()) {
                self.stack_after_align = true;
                self.start_align(ctx);
                return;
            }
            self.sky_next = false;
        }
        let Some(r) = self.ref_idx else { return };
        let Some(rf) = self.frames[r].info.clone() else {
            return;
        };
        // level solve (mosaic) and local background matching (always, except comet mode)
        // (comet mode without a usable nucleus track falls back to a normal stack: match it too)
        let comet_fallback = self.comet_mode && !self.mosaic && self.comet_track().is_none();
        let StackJob { frames, level_in, anchor, filt, filters, mixed } =
            self.stack_job(&rf, self.mosaic || !self.comet_mode || comet_fallback);
        if frames.is_empty() {
            self.status = tr("採用フレームがありません", "No frames are included").into();
            return;
        }
        let opts = StackOpts {
            kappa: self.kappa,
            sigma_clip: self.sigma_clip,
            debayer: self.debayer,
            mosaic: self.mosaic,
            hot: if self.hot_fix {
                (*self.hot_map).clone()
            } else {
                Vec::new()
            },
            ref_bg: rf.chan_bg,
            ref_w: rf.w,
            ref_h: rf.h,
            choice: self.cfa_sel.choice(),
            flatten_bg: self.flatten,
            low_memory: self.low_memory,
            gpu: self.use_gpu,
            drizzle: self.drizzle,
            canvas: None,
            live: self.live_sink(ctx),
            cache: None,
        };
        fitstack_core::gpu::log(&format!(
            "stack start: {} frames, live {}",
            frames.len(),
            match self.live_mode {
                LiveMode::Off => "off",
                LiveMode::Sec1 => "1s",
                LiveMode::Every => "all",
            }
        ));
        let (subs, exp) = self.included_exposure();
        self.stack_exp = exp;
        self.stack_subs = subs;
        self.stack_filters = filters.iter().flatten().cloned().collect();
        self.stack_drizzle = self.drizzle;
        // sky position of the output centre (FITS RA/DEC): from the pointings of all included frames
        self.stack_sky = match (rf.ra, rf.dec) {
            (Some(ra), Some(dec)) => {
                let pts: Vec<((f64, f64), (f64, f64))> = self
                    .frames
                    .iter()
                    .filter(|f| f.included())
                    .filter_map(|f| {
                        let i = f.info.as_ref()?;
                        let c = f.align?.t.apply(i.w as f64 / 2.0, i.h as f64 / 2.0);
                        Some((c, (i.ra?, i.dec?)))
                    })
                    .collect();
                let fit = fit_sky(&pts, (ra, dec), rf.scale_deg);
                fitstack_core::gpu::log(&match &fit {
                    Some(f) => format!(
                        "sky fit: {} pointings, scale {:.2}\"/px, misfit {:.0} px, spread {:.0} px",
                        pts.len(),
                        f.scale_deg * 3600.0,
                        f.resid_px,
                        f.spread_px
                    ),
                    None => format!("sky fit: none ({} pointings), RA/DEC of the reference frame are written", pts.len()),
                });
                fit
            }
            _ => None,
        };
        // what the core actually does: kappa-sigma needs sigma clipping on and >= 3 frames
        let mth = if self.sigma_clip && frames.len() >= 3 {
            format!("KAPPA-SIGMA {:.1}", self.kappa)
        } else {
            "WEIGHTED-MEAN".into()
        };
        self.stack_method = if self.drizzle {
            format!("DRIZZLE {mth}")
        } else {
            mth
        };
        // how the frames were chosen, for the header: the strictness preset (or custom / no rejection)
        self.stack_strict = if self.accept_all {
            "ALL"
        } else {
            match self.th.which_preset() {
                Some(0) => "LOW",
                Some(1) => "STANDARD",
                Some(2) => "STRICT",
                Some(3) => "VSTRICT",
                _ => "CUSTOM",
            }
        };
        let used = self.frames.iter().filter(|f| f.included()).count();
        let files = self.frames.iter().filter(|f| f.info.is_some()).count();
        let strict_text = match self.stack_strict {
            "ALL" => "no automatic rejection",
            "LOW" => "strictness low",
            "STANDARD" => "strictness standard",
            "STRICT" => "strictness strict",
            "VSTRICT" => "strictness very strict",
            _ => "custom thresholds",
        };
        self.stack_note = format!(
            "{APP_NAME} {}: {strict_text}, {used} of {files} files used, {}",
            env!("CARGO_PKG_VERSION"),
            self.stack_method
        );
        self.stack_geo = frames
            .iter()
            .map(|f| fitstack_core::pipeline::GeoFrame {
                t: f.t,
                w: f.w,
                h: f.h,
                valid: f.valid,
                dist: f.dist.clone(),
            })
            .collect();
        self.job = Job::Stack;
        self.cancel.store(false, Ordering::Relaxed);
        let do_levels = self.mosaic;
        // comet: the same frames stacked twice, on the stars and on the nucleus
        let comet = if self.comet_mode && !self.mosaic {
            self.comet_track().map(|tr| {
                let tref = frame_time(&rf).unwrap_or(0.0);
                let pref = tr.at(tref);
                let inc: Vec<usize> = (0..self.frames.len())
                    .filter(|&i| self.frames[i].included())
                    .collect();
                let mut cometf = frames.clone();
                for (k, &i) in inc.iter().enumerate() {
                    let t = self.frames[i]
                        .info
                        .as_deref()
                        .and_then(frame_time)
                        .unwrap_or(tref);
                    let p = tr.at(t);
                    cometf[k].t =
                        fitstack_core::align::Affine::translate(pref.0 - p.0, pref.1 - p.1)
                            .compose(&cometf[k].t);
                }
                cometf
            })
        } else {
            None
        };
        if self.comet_mode && comet.is_none() {
            self.status = if self.mosaic {
                tr(
                    "彗星モードはモザイクでは使えません（通常スタックします）",
                    "Comet mode does not work with mosaics (stacking normally)",
                )
                .into()
            } else {
                tr("彗星モード: 核の位置を2枚以上のフレームで指定してください（通常スタックします）", "Comet mode: mark the nucleus in 2 or more frames (stacking normally)").into()
            };
        }
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let cancel = self.cancel.clone();
        let neutral = self.neutral_bg;
        let frames = frames;
        if let Some(cometf) = comet {
            set_gpu_hook(self.use_gpu, self.unload_ai, &self.cancel);
            std::thread::spawn(move || {
                let r = (|| -> Result<([StackResult; 2], [Pic; 2], [f32; 4]), String> {
                    let s1 = stack(
                        &frames,
                        &opts,
                        &|p, m| {
                            let _ = tx.send(Msg::Progress(
                                p * 0.5,
                                trf!("星基準 {m}", "Star-aligned {m}"),
                            ));
                            ctx.request_repaint();
                        },
                        &cancel,
                    )?;
                    let s2 = stack(
                        &cometf,
                        &opts,
                        &|p, m| {
                            let _ = tx.send(Msg::Progress(
                                0.5 + p * 0.5,
                                trf!("彗星基準 {m}", "Comet-aligned {m}"),
                            ));
                            ctx.request_repaint();
                        },
                        &cancel,
                    )?;
                    let mut out = [s1, s2];
                    if neutral {
                        fitstack_core::pipeline::neutralize_comet(&mut out);
                    }
                    // the previews here, not on the UI thread at every change of the tab
                    let pics = [stack_preview(&out[0]), stack_preview(&out[1])];
                    // one crop for both (so they can be layered), from the comet-aligned one: its
                    // frames are shifted against each other, so it is the smaller
                    let crop = auto_crop(&out[1], false);
                    Ok((out, pics, crop))
                })();
                let _ = tx.send(Msg::CometDone(r));
                ctx.request_repaint();
            });
            return;
        }
        let job = StackJob { frames, level_in, anchor, filt, filters, mixed };
        set_gpu_hook(self.use_gpu, self.unload_ai, &self.cancel);
        let take = self.unload_ai;
        let mosaic = self.mosaic;
        std::thread::spawn(move || {
            let send = |p: f32, m: String| {
                let _ = tx.send(Msg::Progress(p, m));
                ctx.request_repaint();
            };
            if take {
                if let Some(m) = vram::take_ram(files_bytes(job.frames.iter().map(|f| f.path.as_path()))) {
                    send(0.0, m);
                }
            }
            let watch = GpuWatch::start(opts.gpu);
            let res = run_stack_job(job, opts, do_levels, neutral, &send, &cancel);
            drop(watch);
            // the preview is made here, not on the UI thread
            let res = res.map(|r| {
                let p = stack_preview(&r);
                // (0.8 s for a canvas of 13000 x 21000)
                let crop = auto_crop(&r, mosaic);
                (r, p, crop)
            });
            let _ = tx.send(Msg::StackDone(Box::new(res)));
            ctx.request_repaint();
        });
    }

    /// The coordinates of a new result (WCS, written into the FITS): its frames lie on the star
    /// catalogue, so its stars are matched with the same catalogue once more. No network.
    fn start_solve(&mut self, ctx: &egui::Context) {
        let Some(sky) = self.sky.clone().filter(|_| !self.busy()) else { return };
        // comet mode: the star-aligned stack (the same canvas; the stars are trails in the other)
        let Some(res) = self.comet_results.as_ref().map(|c| c[0].clone()).or_else(|| self.stack.clone()) else {
            return;
        };
        self.job = Job::Solve;
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let (x, y) = res.canvas_to_ref.apply(res.w as f64 / 2.0, res.h as f64 / 2.0);
            let centre = fitstack_core::sky::sky_of(&sky.0, x, y);
            let scale = sky.0.scale_deg() * res.canvas_to_ref.scale();
            let r = fitstack_core::wcs::stack_stars(&res).and_then(|s| fitstack_core::wcs::solve(&s, (res.w, res.h), centre, scale, &sky.1));
            let _ = tx.send(Msg::Solved(r));
            ctx.request_repaint();
        });
    }

    /// Write the result to `path`.
    fn start_save(&mut self, path: PathBuf, ctx: &egui::Context) {
        // one job at a time (the buttons are disabled meanwhile; this guards other callers)
        if self.busy() {
            return;
        }
        // a TIFF holds no position
        let tiff = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff"));
        let wcs = self.wcs.clone().filter(|_| !tiff);
        let Some(res) = self.stack.clone() else {
            return;
        };
        let Some(r) = self.ref_idx else { return };
        let Some(rf) = self.frames[r].info.clone() else {
            return;
        };
        let ref_path = self.frames[r].path.clone();
        let stack_filters = self.stack_filters.clone();
        let stack_sky = self.stack_sky;
        let (stack_strict, stack_note) = (self.stack_strict, self.stack_note.clone());
        // totals of the frames that went into this result (recorded when the stack was started;
        // the selection may have changed since)
        let total_exp = self.stack_exp;
        let ncomb = self.stack_subs;
        let stack_method = if self.stack_method.is_empty() {
            "KAPPA-SIGMA".to_string()
        } else {
            self.stack_method.clone()
        };
        let crop_r = self.stack_view.crop.map(|c| {
            let x0 = (c[0].max(0.0).round() as usize).min(res.w.saturating_sub(1));
            let y0 = (c[1].max(0.0).round() as usize).min(res.h.saturating_sub(1));
            let x1 = (c[2].max(0.0).round() as usize).clamp(x0 + 1, res.w.max(x0 + 1));
            let y1 = (c[3].max(0.0).round() as usize).clamp(y0 + 1, res.h.max(y0 + 1));
            (x0, y0, x1 - x0, y1 - y0)
        });
        self.job = Job::Save;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let r = (|| -> Result<String, String> {
                // uncropped: write the result itself (no canvas-sized copy)
                let cropped;
                let (data, w, h): (&[f32], usize, usize) = if let Some(rect) = crop_r {
                    cropped = crop(&res, rect);
                    (&cropped.0, cropped.1, cropped.2)
                } else {
                    (&res.data, res.w, res.h)
                };
                // normalise so that the brightest 0.01% maps to <=1 only if over range
                let ext = path
                    .extension()
                    .map(|e| e.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                // write to a temporary file next to the target, then replace the target in one step:
                // an existing file is really overwritten (new timestamp), and a failed write never
                // leaves a truncated file behind
                let tmp = {
                    let mut n = path
                        .file_name()
                        .map(|n| n.to_os_string())
                        .unwrap_or_default();
                    n.push(".sfs-tmp");
                    path.with_file_name(n)
                };
                let written = if ext == "tif" || ext == "tiff" {
                    fits::write_tiff16(&tmp, w, h, res.planes, &data)
                } else {
                    let mut extra: Vec<(String, String, bool)> = vec![
                        ("NCOMBINE".into(), ncomb.to_string(), false),
                        // EXPTIME = one sub (pixel values are an average), totals separately
                        ("EXPTIME".into(), format!("{:.3}", rf.exptime), false),
                        ("TOTALEXP".into(), format!("{total_exp:.3}"), false),
                        ("LIVETIME".into(), format!("{total_exp:.3}"), false),
                        (
                            "CREATOR".into(),
                            format!("{APP_NAME} {}", env!("CARGO_PKG_VERSION")),
                            true,
                        ),
                        ("STACKMTH".into(), stack_method, true),
                    ];
                    if !stack_strict.is_empty() {
                        extra.push(("SFSSTRCT".into(), stack_strict.into(), true));
                        extra.push(("HISTORY".into(), stack_note, true));
                    }
                    if let Some(d) = &rf.date_obs {
                        extra.push(("DATE-OBS".into(), iso_date(d), true));
                    }
                    // RA/DEC of the image centre when the frames tell the orientation (mosaic,
                    // crop), else the reference pointing as before
                    let (x0, y0) = crop_r.map_or((0.0, 0.0), |c| (c.0 as f64, c.1 as f64));
                    let wcs = wcs.as_ref().map(|s| s.cropped(x0, y0));
                    let solved = wcs.as_ref().map(|s| s.px_to_sky((w as f64 - 1.0) / 2.0, (h as f64 - 1.0) / 2.0));
                    let centre = solved.or_else(|| stack_sky.map(|sky| {
                        let (cx, cy) = match crop_r {
                            Some((x, y, w, h)) => (x as f64 + w as f64 / 2.0, y as f64 + h as f64 / 2.0),
                            None => (res.w as f64 / 2.0, res.h as f64 / 2.0),
                        };
                        let (rx, ry) = res.canvas_to_ref.apply(cx, cy);
                        sky.radec(rx, ry)
                    }));
                    if let Some((ra, dec)) = centre {
                        fitstack_core::gpu::log(&format!(
                            "save: RA/DEC of the image centre {ra:.4} {dec:.4} (reference pointing {:?} {:?})",
                            rf.ra, rf.dec
                        ));
                    }
                    if let (Some(ra), Some(dec)) = centre.map(|(a, d)| (Some(a), Some(d))).unwrap_or((rf.ra, rf.dec)) {
                        extra.push(("RA".into(), format!("{ra:.6}"), false));
                        extra.push(("DEC".into(), format!("{dec:.6}"), false));
                    }
                    if let Some(ins) = &rf.instrument {
                        extra.push(("INSTRUME".into(), ins.clone(), true));
                    }
                    // several filters combined: all of them (reference first), not just the
                    // reference frame's
                    if stack_filters.len() > 1 {
                        extra.push(("FILTER".into(), stack_filters.join("+"), true));
                    }
                    // target, optics, camera, filter, site from the reference frame (pixel size
                    // scaled to the output pixels: drizzle x2 halves it)
                    match fits::read_header(&ref_path) {
                        Ok((hdr, _)) => {
                            let scale = res.canvas_to_ref.m[0].hypot(res.canvas_to_ref.m[3]);
                            for c in fits::carry_cards(&hdr, scale) {
                                if !extra.iter().any(|e| e.0 == c.0) {
                                    extra.push(c);
                                }
                            }
                        }
                        Err(e) => fitstack_core::gpu::log(&format!(
                            "save: header of the reference frame not readable ({e}), OBJECT/FOCALLEN/... not written"
                        )),
                    }
                    if let Some(s) = &wcs {
                        // the solution replaces what the reference frame said
                        let cards = s.cards();
                        extra.retain(|e| !cards.iter().any(|c| c.0 == e.0));
                        extra.extend(cards);
                        extra.push((
                            "HISTORY".into(),
                            format!("Plate solved with Gaia DR3: {} stars, rms {:.2} px", s.n_match, s.rms_px),
                            true,
                        ));
                    }
                    fits::write_fits_f32(&tmp, w, h, res.planes, &data, &extra)
                };
                if let Err(e) = written {
                    // a partly written temporary file is not left behind
                    let _ = std::fs::remove_file(&tmp);
                    return Err(e);
                }
                if let Err(e) = std::fs::rename(&tmp, &path) {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(trf!(
                        "{} に上書きできません（他のソフトで開いていませんか？）: {e}",
                        "Cannot overwrite {} (is it open in another program?): {e}",
                        path.display()
                    ));
                }
                let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                fitstack_core::gpu::log(&format!(
                    "saved {} ({} bytes, {}x{})",
                    path.display(),
                    size,
                    w,
                    h
                ));
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs() as i64 + 9 * 3600)
                    .unwrap_or(0);
                Ok(trf!(
                    "保存しました {:02}:{:02}:{:02}: {} ({}×{}, {} MB)",
                    "Saved {:02}:{:02}:{:02}: {} ({}×{}, {} MB)",
                    (now / 3600) % 24,
                    (now / 60) % 60,
                    now % 60,
                    path.display(),
                    w,
                    h,
                    size >> 20
                ))
            })()
            .map(|s| {
                let note = match &wcs {
                    Some(sol) => {
                        let (x0, y0, w, h) = crop_r.unwrap_or((0, 0, res.w, res.h));
                        fitstack_core::wcs::describe(&sol.cropped(x0 as f64, y0 as f64), (w, h))
                    }
                    None => String::new(),
                };
                if note.is_empty() { s } else { format!("{s}　{note}") }
            });
            if let Err(e) = &r {
                fitstack_core::gpu::log(&format!("save failed: {e}"));
            }
            let _ = tx.send(Msg::Saved(r));
            ctx.request_repaint();
        });
    }

    fn start_search(&mut self, root: PathBuf, ctx: &egui::Context) {
        // one job at a time (the buttons are disabled meanwhile; this guards other callers)
        if self.busy() {
            return;
        }
        let infos: Vec<&FrameInfo> = self.frames.iter().filter_map(|f| f.info.as_deref()).collect();
        let Some(rf) = self.ref_idx.and_then(|r| self.frames[r].info.as_ref()) else {
            self.status = tr("先にフォルダを読み込んでください", "Load a folder first").into();
            return;
        };
        let targets: Vec<(f64, f64)> = infos.iter().filter_map(|i| Some((i.ra?, i.dec?))).collect();
        if targets.is_empty() {
            self.status = tr(
                "FITSヘッダーに座標(RA/DEC)がないため検索できません",
                "Cannot search: the FITS header has no coordinates (RA/DEC)",
            )
            .into();
            return;
        }
        let fov = infos
            .iter()
            .filter_map(|i| i.scale_deg.map(|s| s * i.w.min(i.h) as f64))
            .fold(f64::MAX, f64::min);
        let fov = if fov.is_finite() && fov < 90.0 {
            fov
        } else {
            1.0
        };
        let geom = (rf.w, rf.h);
        let want_stacked = rf.n_sub > 1;
        // by path and by file name: Seestar/DWARF names carry the target and the time, so the same name
        // elsewhere is a copy of a frame already loaded (an archive folder, say), not another frame
        let mut skip: std::collections::HashSet<PathBuf> =
            self.frames.iter().map(|f| f.path.clone()).collect();
        skip.extend(
            self.frames
                .iter()
                .filter_map(|f| f.path.file_name().map(PathBuf::from)),
        );
        self.job = Job::Search;
        self.cancel.store(false, Ordering::Relaxed);
        self.status = trf!(
            "{} 以下を検索中…（画角 {:.2}°）",
            "Searching under {}… (field {:.2}°)",
            root.display(),
            fov
        );
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let cancel = self.cancel.clone();
        std::thread::spawn(move || {
            let found = find_overlapping(
                &root,
                4,
                &targets,
                geom,
                fov,
                want_stacked,
                &skip,
                &|d, n| {
                    let _ = tx.send(Msg::SearchProgress(d, n));
                    ctx.request_repaint();
                },
                &cancel,
            );
            let _ = tx.send(Msg::Found(found));
            ctx.request_repaint();
        });
    }

    fn search_root_default(&self) -> PathBuf {
        let cur = PathBuf::from(&self.folder_text);
        cur.parent().map(|p| p.to_path_buf()).unwrap_or(cur)
    }

    /// The question before the network is used for the first time.
    fn net_window(&mut self, ctx: &egui::Context) {
        if !self.net_ask {
            return;
        }
        let r = egui::Modal::new(egui::Id::unique("net_ask")).show(ctx, |ui| {
            ui.set_width(460.0);
            ui.heading(tr("インターネットに接続します", "This uses the internet"));
            ui.add_space(6.0);
            ui.label(trf!(
                "星図（星表）に合わせてスタックします。［スタック］を押した時に、写っている範囲の星表（Gaia DR3）を次のサーバーから取得します。\n\n接続先：{}（欧州宇宙機関 ESA の Gaia アーカイブ）\nつながらないときの予備（VizieR）：{}\n送る内容：写っている範囲の中心座標・半径・等級だけ（画像やファイル名は送りません）\n\n取得した星表はPCに保存し、同じ対象では次から接続しません。",
                "The frames are stacked on a star catalogue. When you press [Stack], the part of Gaia DR3 they show is fetched from this server:\n\nServer: {} (Gaia archive of ESA, the European Space Agency)\nIf it does not answer (VizieR): {}\nSent: only the centre, radius and magnitude limit of the field (no images, no file names)\n\nThe catalogue is kept on this PC; the same target needs no connection again.",
                plate::HOSTS[0].0,
                plate::HOSTS[1..].iter().map(|h| h.0).collect::<Vec<_>>().join(", ")
            ));
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let yes = ui.add(primary_button(tr("接続を許可して使う", "Allow and use"))).clicked();
                let no = ui.button(tr("使わない", "Do not use")).clicked();
                (yes, no)
            })
            .inner
        });
        if r.inner.0 {
            self.net_ok = true;
            self.plate_solve = true;
        }
        if r.inner.0 || r.inner.1 || r.should_close() {
            self.net_ask = false;
        }
    }

    fn found_window(&mut self, ctx: &egui::Context) {
        let Some(groups) = self.found.as_mut() else {
            return;
        };
        let mut open = true;
        let mut add: Option<Vec<PathBuf>> = None;
        egui::Window::new(tr("重なるFITS", "Overlapping FITS"))
            .open(&mut open)
            .resizable(true)
            .default_width(620.0)
            .show(ctx, |ui| {
                if groups.is_empty() {
                    ui.label(tr(
                        "重なるFITSは見つかりませんでした",
                        "No overlapping FITS found",
                    ));
                    return;
                }
                ui.label(tr(
                    "追加するフォルダを選んでください（撮影中心が現在のフレームから画角の80%以内）",
                    "Choose the folders to add (field centre within 80% of the field of view)",
                ));
                ui.separator();
                egui::ScrollArea::vertical()
                    .max_height(360.0)
                    .show(ui, |ui| {
                        for (dir, files, chk) in groups.iter_mut() {
                            let dmin = files.iter().map(|f| f.dist_deg).fold(f64::MAX, f64::min);
                            let obj = files
                                .iter()
                                .find_map(|f| f.object.clone())
                                .unwrap_or_default();
                            let dates: Vec<String> = {
                                let mut d: Vec<String> = files
                                    .iter()
                                    .filter_map(|f| {
                                        f.date.as_ref().map(|s| s.chars().take(10).collect())
                                    })
                                    .collect();
                                d.sort();
                                d.dedup();
                                d
                            };
                            ui.checkbox(
                                chk,
                                trf!(
                                    "{}  —  {}枚  {}  {}  （最近接 {:.2}°）",
                                    "{}  —  {} frames  {}  {}  (nearest {:.2}°)",
                                    dir.file_name()
                                        .map(|s| s.to_string_lossy().to_string())
                                        .unwrap_or_else(|| dir.display().to_string()),
                                    files.len(),
                                    obj,
                                    dates.join(", "),
                                    dmin
                                ),
                            )
                            .on_hover_text(dir.display().to_string());
                        }
                    });
                ui.separator();
                ui.horizontal(|ui| {
                    let n: usize = groups.iter().filter(|g| g.2).map(|g| g.1.len()).sum();
                    if ui
                        .add_enabled(
                            n > 0,
                            egui::Button::new(trf!(
                                "選択した {n} 枚を追加",
                                "Add the {n} selected frames"
                            )),
                        )
                        .clicked()
                    {
                        add = Some(
                            groups
                                .iter()
                                .filter(|g| g.2)
                                .flat_map(|g| g.1.iter().map(|f| f.path.clone()))
                                .collect(),
                        );
                    }
                });
            });
        if let Some(p) = add {
            self.found = None;
            self.add_paths(p, ctx);
        } else if !open {
            self.found = None;
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let t0 = std::time::Instant::now();
        loop {
            // a burst (hundreds of saved analysis results arrive at once when a folder is opened
            // again) is handled over several frames, so the window keeps drawing meanwhile
            if t0.elapsed() > std::time::Duration::from_millis(30) {
                ctx.request_repaint();
                break;
            }
            let Ok(m) = self.rx.try_recv() else { break };
            match m {
                Msg::Progress(p, s) => {
                    self.progress = p;
                    self.status = s;
                }
                Msg::CompareVerdicts(v) => self.compare_verdicts(ctx, v),
                Msg::Evaluated(gen, v) => {
                    // an older request (superseded by an alignment or a new folder) is dropped
                    if gen == self.eval_gen {
                        self.eval_running = false;
                        self.apply_verdicts(v);
                        if self.eval_dirty {
                            self.reevaluate();
                        }
                    }
                }
                Msg::CompareDone(r) => self.compare_done(ctx, *r),
                Msg::Analyzed(i, r, hit) => {
                    self.analyzed += 1;
                    self.cache_hits += hit as usize;
                    let n = self.frames.len();
                    self.progress = self.analyzed as f32 / n as f32;
                    self.status = if self.cache_hits > 0 {
                        trf!("解析中 {}/{}（保存済み {}）", "Analyzing {}/{} ({} cached)", self.analyzed, n, self.cache_hits)
                    } else {
                        trf!("解析中 {}/{}", "Analyzing {}/{}", self.analyzed, n)
                    };
                    let Some(f) = self.frames.get_mut(i) else { continue };
                    match *r {
                        Ok(mut info) => {
                            f.thumb = Arc::new(std::mem::take(&mut info.thumb));
                            f.tw = info.tw;
                            f.th = info.th;
                            f.time = fitstack_core::pipeline::frame_time(&info);
                            f.info = Some(Arc::new(info));
                            if self.thumb_stf.is_none() {
                                // provisional stretch from this frame until reference is chosen
                                self.thumb_stf = Some(stretch::auto_stf(&f.thumb, f.tw * f.th, 3, true, 0.22));
                            }
                            // stretched when it comes into view
                            f.restretch = true;
                        }
                        Err(e) => f.err = Some(e),
                    }
                }
                Msg::AnalyzeDone => {
                    self.job = Job::None;
                    fitstack_core::gpu::log(&format!(
                        "analysis done: {} of {} frames ({} from the saved results){}",
                        self.frames.iter().filter(|f| f.info.is_some()).count(),
                        self.frames.len(),
                        self.cache_hits,
                        if self.cancel.load(Ordering::Relaxed) { ", cancelled" } else { "" }
                    ));
                    if self.open_pending(ctx) {
                        continue;
                    }
                    if self.cancel.load(Ordering::Relaxed) {
                        self.status = tr("中止しました", "Cancelled").into();
                        continue;
                    }
                    // shared, not copied: a copy of every frame's analysis (about 2.6 MB each) on the
                    // UI thread stopped the window for a second at 667 frames
                    let infos: Vec<Option<Arc<FrameInfo>>> = self.frames.iter().map(|f| f.info.clone()).collect();
                    // hot pixel map from frames sharing the most common geometry (single-plane
                    // frames: CFA subs or mono; stacked RGB files have no hot-pixel candidates)
                    let geo = {
                        let mut cnt: std::collections::HashMap<(usize, usize), usize> =
                            std::collections::HashMap::new();
                        for f in infos.iter().flatten().filter(|f| f.planes == 1) {
                            *cnt.entry((f.w, f.h)).or_default() += 1;
                        }
                        cnt.into_iter().max_by_key(|&(g, c)| (c, g)).map(|(g, _)| g)
                    };
                    self.hot_map = Arc::new(match geo {
                        Some(g) => {
                            let same: Vec<&FrameInfo> =
                                infos.iter().flatten().map(|f| &**f).filter(|f| f.planes == 1 && (f.w, f.h) == g).collect();
                            build_hot_map(&same, 0.5)
                        }
                        None => Vec::new(),
                    });
                    // subs mixed with already-stacked files (e.g. a previous result saved in the same
                    // folder): exclude the stacked ones and pick the reference among the subs
                    // times of the subs: a stacked file of the SAME night duplicates them (exclude);
                    // one from another night is independent data and stays in
                    let sub_times: Vec<f64> = infos
                        .iter()
                        .flatten()
                        .filter(|i| i.n_sub == 1)
                        .filter_map(|i| frame_time(i))
                        .collect();
                    // DWARF stacks carry the time they were written (often the next day)
                    let win = |i: &FrameInfo| -> f64 {
                        if i.is_dwarf || fitstack_core::pipeline::is_dwarf(None, i.instrument.as_deref()) {
                            36.0 * 3600.0
                        } else {
                            12.0 * 3600.0
                        }
                    };
                    // a stacked file of the same night as subs duplicates them, unless it is at least
                    // 10× deeper: then the few subs (Seestar's Stacked_1 of a restarted run) cannot stand
                    // in for it, so the stack stays and those subs go instead
                    let dup_stack = |i: &FrameInfo| -> bool {
                        if i.n_sub <= 1 || sub_times.is_empty() {
                            return false;
                        }
                        match frame_time(i) {
                            Some(t) => {
                                let n = sub_times.iter().filter(|&&s| (s - t).abs() < win(i)).count();
                                n > 0 && (i.n_sub as usize) < 10 * n
                            }
                            None => true,
                        }
                    };
                    let kept_stacks: Vec<(f64, f64)> = infos
                        .iter()
                        .flatten()
                        .filter(|i| i.n_sub > 1 && !i.by_fitstack && !dup_stack(i))
                        .filter_map(|i| frame_time(i).map(|t| (t, win(i))))
                        .collect();
                    let stray_sub = |i: &FrameInfo| -> bool {
                        i.n_sub == 1
                            && frame_time(i).map(|t| kept_stacks.iter().any(|&(s, w)| (s - t).abs() < w)).unwrap_or(false)
                    };
                    let dup: Vec<bool> = infos.iter().map(|i| i.as_ref().map(|i| dup_stack(i)).unwrap_or(false)).collect();
                    let stray: Vec<bool> = infos.iter().map(|i| i.as_ref().map(|i| stray_sub(i)).unwrap_or(false)).collect();
                    let mut infos = infos;
                    // our own results are made from other files (usually ones in this set):
                    // re-stacking them double counts the subs. Exclude them as long as anything else
                    // is there (can be taken back by hand)
                    let has_other = infos.iter().flatten().any(|i| !i.by_fitstack);
                    if has_other {
                        for (f, inf) in self.frames.iter_mut().zip(infos.iter_mut()) {
                            if inf.as_ref().map(|i| i.by_fitstack).unwrap_or(false) {
                                f.manual = Manual::Exclude;
                                f.dup = true;
                                f.note = Some(tr("このアプリで作ったスタック結果（元データとの二重取り込みを防ぐため除外）", "Stack made by this app (excluded so the subs are not counted twice)").into());
                                *inf = None;
                            }
                        }
                    }
                    {
                        let mut n_ex = 0;
                        for (k, (f, inf)) in self.frames.iter_mut().zip(infos.iter_mut()).enumerate() {
                            if inf.is_none() {
                                continue;
                            }
                            if dup[k] {
                                f.manual = Manual::Exclude;
                                f.dup = true;
                                f.note = Some(tr("スタック済みファイル（同じ夜のサブフレームと重複のため除外）", "Stacked file (excluded: duplicates the subs of the same night)").into());
                                f.note_stacked = true;
                                *inf = None;
                                n_ex += 1;
                            } else if stray[k] {
                                f.manual = Manual::Exclude;
                                f.dup = true;
                                f.note = Some(tr("単独フレーム（同じ夜のずっと多い枚数のスタック済みファイルがあるため除外）", "Single frame (excluded: a much deeper stacked file of the same night is here)").into());
                                f.note_single = true;
                                *inf = None;
                                n_ex += 1;
                            }
                        }
                        if n_ex > 0 {
                            self.dist_info = None;
                        }
                    }
                    let has_sub = infos.iter().flatten().any(|i| i.n_sub == 1);
                    let keep = if self.append_mode {
                        self.ref_idx.filter(|&r| infos[r].is_some())
                    } else {
                        None
                    };
                    // the reference is always a sub when subs are present (stacked files of other nights
                    // have very different noise / star statistics)
                    let ref_pool: Vec<Option<Arc<FrameInfo>>> = if has_sub {
                        infos
                            .iter()
                            .map(|i| i.clone().filter(|x| x.n_sub == 1))
                            .collect()
                    } else {
                        infos.clone()
                    };
                    self.ref_idx = keep.or_else(|| choose_reference(&ref_pool));
                    self.mosaic_auto_checked = self.mosaic_auto_checked && !self.append_mode;
                    self.individual_stretch = self.auto_individual() && !has_sub;
                    if self.ref_idx.is_some() {
                        self.rebuild_thumbs(ctx);
                        self.start_align(ctx);
                    } else {
                        self.status = tr(
                            "解析できたフレームがありません",
                            "No frame could be analyzed",
                        )
                        .into();
                    }
                }
                Msg::Aligned(res, dists, dinfo, verdicts, cfa_fix) => {
                    for (i, nf, _) in cfa_fix {
                        if let Some(f) = self.frames.get_mut(i) {
                            f.time = fitstack_core::pipeline::frame_time(&nf);
                            f.info = Some(Arc::new(nf));
                        }
                    }
                    self.job = Job::None;
                    if self.open_pending(ctx) {
                        continue;
                    }
                    // cancelled on the way to a stack (while the catalogue was fetched or matched):
                    // the frames keep the alignment they had. It was replaced by the part that was
                    // done, and the next stack took those few frames without a word
                    if self.cancel.load(Ordering::Relaxed) && self.stack_after_align {
                        if let Some(a) = self.aligned_as.clone() {
                            if Some(a.reference) == self.ref_idx && a.mosaic == self.mosaic {
                                self.stack_after_align = false;
                                self.align_used = a.used;
                                self.sky = a.sky;
                                self.sky_note = a.sky_note;
                                self.status = tr("スタックを中止しました（位置合わせは元のままです）", "Stacking cancelled (the alignment is as it was)").into();
                                self.progress = 1.0;
                                continue;
                            }
                        }
                    }
                    for ((f, a), d) in self.frames.iter_mut().zip(res).zip(dists) {
                        f.align = a;
                        f.dist = d;
                    }
                    fitstack_core::gpu::log(&format!(
                        "alignment done: {} of {} frames aligned",
                        self.frames.iter().filter(|f| f.align.is_some()).count(),
                        self.frames.len()
                    ));
                    self.dist_info = dinfo;
                    // cancelled: frames not reached are None - they are not "far away", so the
                    // automatic mosaic decision must not run on a partial result
                    let cancelled = self.cancel.load(Ordering::Relaxed);
                    self.aligned_as = self.ref_idx.filter(|_| !cancelled).map(|reference| AlignedAs {
                        reference,
                        mosaic: self.mosaic,
                        used: self.align_used.clone(),
                        sky: self.sky.clone(),
                        sky_note: self.sky_note.clone(),
                    });
                    if !self.mosaic && !self.mosaic_auto_checked && !cancelled {
                        self.mosaic_auto_checked = true;
                        let valid: Vec<&FrameEntry> =
                            self.frames.iter().filter(|f| f.info.is_some()).collect();
                        let far = valid
                            .iter()
                            .filter(|f| match f.align {
                                None => true,
                                Some(a) => {
                                    let i = f.info.as_ref().unwrap();
                                    let (cx, cy) = a.t.apply(i.w as f64 / 2.0, i.h as f64 / 2.0);
                                    (cx - i.w as f64 / 2.0).hypot(cy - i.h as f64 / 2.0)
                                        > 0.3 * i.w.min(i.h) as f64
                                }
                            })
                            .count();
                        if valid.len() >= 4 && far as f32 > 0.15 * valid.len() as f32 {
                            self.mosaic = true;
                            self.sky_next = self.stack_after_align && self.plate_solve && self.net_ok;
                            self.start_align(ctx);
                            self.status = tr("視野の大きく異なるフレームが多いため、モザイクとして位置合わせし直しています…", "Many frames point elsewhere: re-aligning as a mosaic…").into();
                            continue;
                        }
                    }
                    self.apply_verdicts(verdicts);
                    if cancelled {
                        self.stack_after_align = false;
                        self.sky = None;
                        self.sky_note = None;
                        self.status = tr(
                            "位置合わせを中止しました（次のスタックの前に位置合わせし直します）",
                            "Alignment cancelled (done again before the next stack)",
                        )
                        .into();
                        self.progress = 1.0;
                        continue;
                    }
                    let dup = self.detect_combined();
                    let ok = self.frames.iter().filter(|f| f.included()).count();
                    self.status = trf!(
                        "解析完了：採用 {ok} / {} 枚。［スタック］で合成します",
                        "Analysis done: {ok} / {} frames included. Press [Stack] to combine",
                        self.frames.len()
                    );
                    if let Some(d) = dup {
                        self.status = format!("{}　{}", self.status, d);
                    }
                    if let Some(d) = &self.dist_info {
                        self.status = format!("{}　{}", self.status, d);
                    }
                    self.progress = 1.0;
                    // frames marked as duplicates of a stacked file just now: they took part
                    // in this alignment, as before, and need no second one
                    let now = self.used_mask();
                    for (i, f) in self.frames.iter().enumerate() {
                        if f.dup && i < self.align_used.len() {
                            self.align_used[i] = now[i];
                        }
                    }
                    if let Some(a) = &mut self.aligned_as {
                        a.used = self.align_used.clone();
                    }
                    if std::mem::take(&mut self.stack_after_align) {
                        self.stack_aligned = true;
                        self.start_stack(ctx);
                    } else if self.night_switched {
                        // nights switched while this alignment ran
                        self.night_switched = false;
                        self.used_changed(ctx);
                    }
                }
                Msg::StackDone(r) => {
                    self.job = Job::None;
                    self.progress = 1.0;
                    let had_live = self.live_label.take().is_some();
                    match *r {
                        Ok((res, img, crop)) => {
                            self.crop_auto = Some(crop);
                            self.stack_view.set(ctx, "stack", img.clone(), false);
                            self.stack_pic = Some(img);
                            self.comet_pics = None;
                            self.stack_view.full_w = res.w;
                            self.stack_view.full_h = res.h;
                            self.stack_view.crop = Some(self.crop_for(&res));
                            self.stack_info = if self.stack_subs as usize != res.n_frames {
                                trf!(
                                    "{}ファイル（サブ {}枚）スタック  総露出 {}  {}×{}",
                                    "{} files ({} subs) stacked  total {}  {}×{}",
                                    res.n_frames,
                                    self.stack_subs,
                                    fmt_exp(self.stack_exp),
                                    res.w,
                                    res.h
                                )
                            } else {
                                trf!(
                                    "{}枚スタック  総露出 {}  {}×{}",
                                    "{} frames stacked  total {}  {}×{}",
                                    res.n_frames,
                                    fmt_exp(self.stack_exp),
                                    res.w,
                                    res.h
                                )
                            };
                            self.status =
                                trf!("スタック完了（{}）", "Stack done ({})", self.stack_info);
                            if let Some(n) = &self.sky_note {
                                self.status = format!("{}　{n}", self.status);
                            }
                            self.stack = Some(Arc::new(res));
                            self.wcs = None;
                            self.comet_results = None;
                            self.view = View::Stack;
                            self.start_solve(ctx);
                        }
                        Err(e) => {
                            fitstack_core::gpu::log(&format!("stack ended without a result: {e}"));
                            self.status = trf!("スタック失敗: {e}", "Stack failed: {e}");
                            // the live image is not a result: back to the previous stack (or none)
                            if had_live {
                                self.restore_stack_view(ctx);
                            }
                        }
                    }
                }
                Msg::LiveFrame(path) => {
                    // follow the frame being added (selection, thumbnail list, frame view), once the
                    // one before is on screen: moving on at every frame, the frame view stayed empty
                    let reading = self.frame_shown && self.preview_at.is_some_and(|t| t.elapsed().as_secs() < 3);
                    if self.job == Job::Stack && !reading {
                        if let Some(i) = self.frames.iter().position(|f| f.path == path) {
                            if self.selected != Some(i) {
                                self.selected = Some(i);
                                self.scroll_to_sel = true;
                                self.update_frame_marks();
                                // (read and drawn only when it can be seen)
                                if self.frame_shown {
                                    self.start_preview(i, ctx);
                                } else {
                                    self.preview_late = true;
                                }
                            }
                        }
                    }
                }
                Msg::LiveImage(img, label, _unseen) => {
                    if self.job == Job::Stack {
                        let first = self.live_label.is_none();
                        let [w, h] = img.size;
                        self.stack_view.set(ctx, "stack_live", img, first);
                        self.stack_view.full_w = w;
                        self.stack_view.full_h = h;
                        self.stack_view.crop = None;
                        self.live_label = Some(label);
                        if first && self.view == View::Frame && self.stack.is_none() {
                            self.view = View::Stack;
                        }
                    }
                }
                Msg::Preview(i, path, img) => {
                    self.preview_at = None;
                    // ignore previews of a folder that has been replaced meanwhile
                    if self.selected == Some(i)
                        && self.frames.get(i).map(|f| f.path == path).unwrap_or(false)
                    {
                        self.frame_view.set(ctx, "frame", img, false);
                        if let Some(info) = self.frames[i].info.as_ref() {
                            self.frame_view.full_w = info.w;
                            self.frame_view.full_h = info.h;
                        }
                        self.update_frame_marks();
                    }
                }
                Msg::CometMark(i, path, r, click) => {
                    if self.frames.get(i).map(|f| f.path != path).unwrap_or(true) {
                        continue;
                    }
                    match r {
                        Some(p) => {
                            self.comet_marks.insert(i, p);
                            self.status = trf!(
                                "彗星核を指定: #{i} ({:.1}, {:.1})　指定 {}枚",
                                "Nucleus marked: #{i} ({:.1}, {:.1})  marked in {} frames",
                                p.0,
                                p.1,
                                self.comet_marks.len()
                            );
                        }
                        None => {
                            self.comet_marks.insert(i, click);
                            self.status = trf!(
                                "#{i}: 核が見つからないためクリック位置で指定しました",
                                "#{i}: no nucleus found, using the clicked position"
                            );
                        }
                    }
                    self.update_frame_marks();
                }
                Msg::CometDone(r) => {
                    self.job = Job::None;
                    self.progress = 1.0;
                    let had_live = self.live_label.take().is_some();
                    match r {
                        Ok(([a, b], pics, crop)) => {
                            self.crop_auto = Some(crop);
                            self.comet_results = Some([Arc::new(a), Arc::new(b)]);
                            self.comet_pics = Some(pics);
                            self.wcs = None;
                            self.stack_view.crop = None;
                            let which = self.comet_view;
                            self.show_comet_result(which, ctx);
                            let n = self.stack.as_ref().map(|s| s.n_frames).unwrap_or(0);
                            self.stack_info = trf!(
                                "彗星スタック {}枚  総露出 {}",
                                "Comet stack {} frames  total {}",
                                n,
                                fmt_exp(self.stack_exp)
                            );
                            self.status =
                                trf!("スタック完了（{}）", "Stack done ({})", self.stack_info);
                            if let Some(n) = &self.sky_note {
                                self.status = format!("{}　{n}", self.status);
                            }
                            self.view = View::Stack;
                            self.start_solve(ctx);
                        }
                        Err(e) => {
                            fitstack_core::gpu::log(&format!("stack ended without a result: {e}"));
                            self.status = trf!("スタック失敗: {e}", "Stack failed: {e}");
                            // the live image is not a result: back to the previous stack (or none)
                            if had_live {
                                self.restore_stack_view(ctx);
                            }
                        }
                    }
                }
                Msg::SearchProgress(d, n) => {
                    self.progress = d as f32 / n.max(1) as f32;
                    self.status = trf!("ヘッダー検索中 {d}/{n}", "Reading headers {d}/{n}");
                }
                Msg::Found(list) => {
                    self.job = Job::None;
                    let mut groups: Vec<(PathBuf, Vec<FoundFits>, bool)> = Vec::new();
                    for f in list {
                        let dir = f.path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
                        match groups.iter_mut().find(|g| g.0 == dir) {
                            Some(g) => g.1.push(f),
                            None => groups.push((dir, vec![f], true)),
                        }
                    }
                    let n: usize = groups.iter().map(|g| g.1.len()).sum();
                    self.status = trf!(
                        "重なるFITS: {} フォルダ・{} 枚",
                        "Overlapping FITS: {} folders, {} frames",
                        groups.len(),
                        n
                    );
                    if self.cancel.load(Ordering::Relaxed) {
                        self.status = trf!(
                            "検索を中止しました（{}）",
                            "Search cancelled ({})",
                            self.status
                        );
                    }
                    self.found = Some(groups);
                }
                Msg::Note(s) => {
                    // not over the progress of a job started meanwhile
                    if !self.busy() {
                        self.status = s;
                    }
                }
                Msg::Sky(s, note) => {
                    self.sky = s;
                    self.sky_note = Some(note);
                }
                Msg::Solved(r) => {
                    self.job = Job::None;
                    self.progress = 1.0;
                    match r {
                        Ok(w) => {
                            let size = self.stack.as_ref().map_or((1, 1), |s| (s.w, s.h));
                            let d = fitstack_core::wcs::describe(&w, size);
                            fitstack_core::gpu::log(&format!("result on the sky: {d}"));
                            self.status = format!("{}　{d}", self.status);
                            self.wcs = Some(w);
                        }
                        // the result is there all the same
                        Err(e) => {
                            fitstack_core::gpu::log(&format!("no coordinates for the result: {e}"));
                            self.status = trf!("{}　座標なし（{e}）", "{}  No coordinates ({e})", self.status);
                        }
                    }
                }
                Msg::Saved(r) => {
                    self.job = Job::None;
                    self.status = match r {
                        Ok(s) => s,
                        Err(e) => {
                            #[cfg(windows)]
                            {
                                let _ = in_dialog(|| rfd::MessageDialog::new()
                                    .set_level(rfd::MessageLevel::Error)
                                    .set_title(tr("保存失敗", "Save failed"))
                                    .set_description(&e)
                                    .show());
                            }
                            trf!("保存失敗: {e}", "Save failed: {e}")
                        }
                    };
                }
            }
        }
    }

    /// stack_<フォルダ名>_<撮影日(UTC=夜の日付)>.fits
    fn default_save_name(&self) -> String {
        let folder = self
            .frames
            .first()
            .and_then(|f| f.path.parent())
            .and_then(|p| p.file_name())
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "stack".into());
        // date of the LAST observation among the included frames, in Japan time (UTC+9)
        const JST: f64 = 9.0 * 3600.0;
        let last = self
            .frames
            .iter()
            .filter(|f| f.included())
            .filter_map(|f| {
                f.info
                    .as_deref()
                    .and_then(fitstack_core::pipeline::frame_time)
            })
            .fold(f64::NAN, f64::max);
        let secs = if last.is_finite() {
            last + JST
        } else {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0)
                + JST
        };
        let date = ymd_from_days((secs / 86400.0).floor() as i64);
        let clean: String = folder
            .chars()
            .map(|c| if r#"\/:*?"<>|"#.contains(c) { '_' } else { c })
            .collect();
        // optionally the stack's sub count and total exposure, as "680_11h20min"
        let counts = if self.name_counts && self.stack.is_some() && self.stack_subs > 0 {
            format!("_{}_{}", self.stack_subs, exposure_tag(self.stack_exp))
        } else {
            String::new()
        };
        // a drizzle result says so (its pixels are half the size)
        let dz = if self.stack.is_some() && self.stack_drizzle { "_drizzle" } else { "" };
        format!("SFStacker_{clean}_{date}{dz}{counts}.fits")
    }

    /// (number of subs, total exposure seconds) of the included files
    fn included_exposure(&self) -> (u64, f64) {
        self.frames
            .iter()
            .filter(|f| f.included())
            .filter_map(|f| f.info.as_ref())
            .fold((0, 0.0), |(n, e), i| (n + i.n_sub as u64, e + i.total_exp))
    }

    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.text_edit_focused() || self.frames.is_empty() {
            return;
        }
        // consume the keys so that a focused button is not activated by Space / arrows
        let (left, right, up, down, space, shift) = ctx.input_mut(|i| {
            let shift = i.modifiers.shift;
            let m = i.modifiers;
            (
                i.consume_key(m, egui::Key::ArrowLeft),
                i.consume_key(m, egui::Key::ArrowRight),
                i.consume_key(m, egui::Key::ArrowUp),
                i.consume_key(m, egui::Key::ArrowDown),
                i.consume_key(m, egui::Key::Space),
                shift,
            )
        });
        if shift {
            // Shift + 矢印: 表示中の画像をパン
            let step = 80.0;
            let d = Vec2::new(
                if left {
                    step
                } else if right {
                    -step
                } else {
                    0.0
                },
                if up {
                    step
                } else if down {
                    -step
                } else {
                    0.0
                },
            );
            if d != Vec2::ZERO {
                match self.view {
                    View::Stack => self.stack_view.pan += d,
                    View::Frame => self.frame_view.pan += d,
                }
            }
            return;
        }
        if space {
            if let Some(i) = self.selected.filter(|&i| self.frames[i].dup && self.frames[i].info.is_none()) {
                self.status = dup_note(self.frames[i].note_single);
            } else if let Some(i) = self.selected {
                let f = &mut self.frames[i];
                f.manual = if f.included() {
                    Manual::Exclude
                } else {
                    Manual::Include
                };
            }
        }
        if !(left || right || up || down) {
            return;
        }
        let visible: Vec<usize> = (0..self.frames.len())
            .filter(|&i| {
                let f = &self.frames[i];
                !self.show_only_rejected || !(f.included() || (f.info.is_none() && f.err.is_none()))
            })
            .collect();
        if visible.is_empty() {
            return;
        }
        let pos = self
            .selected
            .and_then(|s| visible.iter().position(|&i| i == s));
        let n = visible.len();
        let cols = self.thumb_cols.max(1);
        let next = match pos {
            None => 0,
            Some(p) => {
                if left {
                    p.saturating_sub(1) // 左端なら1段上の右端（並びが折り返しなので前の要素）
                } else if right {
                    (p + 1).min(n - 1) // 右端なら1段下の左端
                } else if up {
                    if p >= cols {
                        p - cols
                    } else {
                        p
                    } // 最上段ならそのまま
                } else if p + cols < n {
                    p + cols
                } else if p / cols < (n - 1) / cols {
                    n - 1 // 下の段が短い場合はその段の最後へ
                } else {
                    p // 最下段ならそのまま
                }
            }
        };
        let i = visible[next];
        if Some(i) != self.selected || self.view != View::Frame {
            self.selected = Some(i);
            self.view = View::Frame;
            self.scroll_to_sel = true;
            self.update_frame_marks();
            self.start_preview(i, ctx);
        }
    }

    /// A stacked file whose sub count equals the sum of other stacked files (>=2 of them)
    /// is a combination of those files: exclude it to avoid using the same data twice.
    fn detect_combined(&mut self) -> Option<String> {
        let stacks: Vec<(usize, u32)> = self
            .frames
            .iter()
            .enumerate()
            .filter_map(|(i, f)| {
                f.info
                    .as_ref()
                    .filter(|x| x.n_sub > 1)
                    .map(|x| (i, x.n_sub))
            })
            .collect();
        if stacks.len() < 3 {
            return None;
        }
        let mut msgs = Vec::new();
        let times: Vec<Option<f64>> = self
            .frames
            .iter()
            .map(|f| {
                f.info
                    .as_deref()
                    .and_then(fitstack_core::pipeline::frame_time)
            })
            .collect();
        let time = |i: usize| times[i];
        for &(i, target) in &stacks {
            // parts of a combination cannot be older than the combined file's first night
            let ti = time(i);
            let others: Vec<(usize, u32)> = stacks
                .iter()
                .copied()
                .filter(|&(j, n)| j != i && n < target)
                .filter(|&(j, _)| match (ti, time(j)) {
                    (Some(a), Some(b)) => b >= a - 86400.0,
                    _ => true,
                })
                .collect();
            // subset sum with reconstruction (target is at most a few thousand; a corrupt header
            // with a huge sub count is skipped instead of allocating the table)
            if target > 100_000 {
                continue;
            }
            let t = target as usize;
            let mut from: Vec<Option<(usize, usize)>> = vec![None; t + 1]; // sum -> (prev sum, item idx)
            let mut reach = vec![false; t + 1];
            reach[0] = true;
            for (k, &(_, n)) in others.iter().enumerate() {
                let n = n as usize;
                for sum in (n..=t).rev() {
                    if !reach[sum] && reach[sum - n] {
                        reach[sum] = true;
                        from[sum] = Some((sum - n, k));
                    }
                }
            }
            if !reach[t] {
                continue;
            }
            let mut parts = Vec::new();
            let mut cur = t;
            while cur > 0 {
                let (prev, k) = from[cur].unwrap();
                parts.push(others[k].0);
                cur = prev;
            }
            if parts.len() < 2 {
                continue;
            }
            // ... and the combined file starts with its earliest part (same night)
            if let Some(a) = ti {
                let first = parts
                    .iter()
                    .filter_map(|&j| time(j))
                    .fold(f64::MAX, f64::min);
                if first < f64::MAX && (first - a).abs() > 86400.0 {
                    continue;
                }
            }
            let names: Vec<String> = parts.iter().map(|&j| format!("#{j}")).collect();
            let note = trf!(
                "{} の合成済みファイル（サブ枚数 {} が一致）のため除外",
                "Excluded: combination of {} (sub count {} matches)",
                names.join("+"),
                target
            );
            let f = &mut self.frames[i];
            f.manual = Manual::Exclude;
            f.dup = true;
            f.note = Some(note);
            msgs.push(trf!(
                "#{i} は {} の合成済み",
                "#{i} = {} combined",
                names.join("+")
            ));
        }
        (!msgs.is_empty()).then(|| {
            trf!(
                "二重合成を防ぐため除外: {}（右クリックで変更可）",
                "Excluded to avoid double counting: {} (right-click to change)",
                msgs.join(" / ")
            )
        })
    }

    /// Notice when the adopted frames were taken through different filters (e.g. IRCUT + LP).
    fn mixed_filter_note(&self) -> Option<String> {
        let rf = self.ref_idx.and_then(|r| self.frames[r].info.as_ref())?;
        // (at every repaint: nothing copied)
        let mut fs: Vec<&str> = Vec::new();
        for i in self.frames.iter().filter(|f| f.included()).filter_map(|f| f.info.as_ref()) {
            let k = i.filter.as_deref().unwrap_or(tr("なし", "none"));
            if !fs.contains(&k) {
                fs.push(k);
            }
        }
        fs.sort();
        if fs.len() < 2 {
            return None;
        }
        let main = rf
            .filter
            .clone()
            .unwrap_or_else(|| tr("なし", "none").into());
        Some(trf!("※フィルター混在（{}）：フィルターごとにスタックし、{} に全体のレベルを合わせて合成します", "* Mixed filters ({}): each filter is stacked separately, then matched to {} as a whole and combined", fs.join(tr("・", "/")), main))
    }

    /// Observing nights (frames more than 4 h apart start a new night, as in the evaluation).
    /// Label: JST date of the evening the night began (03:00 on 12/01 belongs to "11/30").
    fn nights(&self) -> Vec<Night> {
        const JST: f64 = 9.0 * 3600.0;
        let mut ts: Vec<(f64, usize)> = self
            .frames
            .iter()
            .enumerate()
            .filter_map(|(i, f)| f.time.map(|t| (t, i)))
            .collect();
        ts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out: Vec<Night> = Vec::new();
        let mut cur: Vec<(f64, usize)> = Vec::new();
        let flush = |cur: &mut Vec<(f64, usize)>, out: &mut Vec<Night>| {
            if cur.is_empty() {
                return;
            }
            let (t0, t1) = (cur[0].0 + JST, cur[cur.len() - 1].0 + JST);
            let d = ymd_from_days(((t0 - 12.0 * 3600.0) / 86400.0).floor() as i64); // YYYYMMDD
            let label = format!(
                "{}/{}",
                d[4..6].trim_start_matches('0'),
                d[6..8].trim_start_matches('0')
            );
            let hm = |t: f64| {
                let s = t.rem_euclid(86400.0) as i64;
                format!("{:02}:{:02}", s / 3600, s / 60 % 60)
            };
            let mut members: Vec<usize> = cur.iter().map(|c| c.1).collect();
            members.sort_unstable();
            let inc = members
                .iter()
                .filter(|&&i| self.frames[i].included())
                .count();
            let tip = trf!(
                "{}/{}/{} の夜　{} 〜 {}（JST）\n{} 枚・採用 {} 枚\nクリックでこの夜の先頭へ", "Night of {}-{}-{}  {} – {} (JST)\n{} frames, {} included\nClick to jump to its first frame",
                &d[0..4],
                &d[4..6],
                &d[6..8],
                hm(t0),
                hm(t1),
                members.len(),
                inc
            );
            out.push(Night {
                label,
                range: format!("{}–{}", hm(t0), hm(t1)),
                tip,
                members,
                inc,
            });
            cur.clear();
        };
        for &(t, i) in &ts {
            if let Some(&(tl, _)) = cur.last() {
                if t - tl > 4.0 * 3600.0 {
                    flush(&mut cur, &mut out);
                }
            }
            cur.push((t, i));
        }
        flush(&mut cur, &mut out);
        out
    }

    /// Rejection reasons with counts (rejected frames only).
    /// (short label, full label, count) per rejection reason
    fn reject_counts(&self) -> Vec<(&'static str, &'static str, usize)> {
        let mut counts: Vec<(&str, &str, usize)> = Vec::new();
        for f in &self.frames {
            if f.included() || f.info.is_none() && f.err.is_none() {
                continue;
            }
            if f.manual == Manual::Exclude {
                if f.dup && f.note_single {
                    bump(&mut counts, tr("重複", "duplicate"), tr("重複(単独フレーム)", "duplicate (single frame)"));
                } else if f.dup {
                    bump(&mut counts, tr("重複", "duplicate"), tr("重複(スタック済み)", "duplicate (stacked)"));
                } else {
                    bump(&mut counts, tr("手動", "manual"), tr("手動除外", "excluded by hand"));
                }
                continue;
            }
            for r in &f.verdict.reasons {
                bump(&mut counts, r.short(), r.label());
            }
        }
        counts
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        // the language buttons go to the right end of this row when the buttons left room for
        // them in the last frame, else to the row below (right-aligned on a narrow window they
        // were drawn over "保存…" and "枚数・露出")
        let end_id = egui::Id::unique("top_bar_end");
        let right = ui.available_rect_before_wrap().right();
        let end: f32 = ui.ctx().data(|d| d.get_temp(end_id)).unwrap_or(0.0);
        let lang_here = end + 150.0 <= right;
        let lang = |ui: &mut egui::Ui| {
            let mut en = fitstack_core::i18n::english();
            let before = en;
            ui.selectable_value(&mut en, true, "English");
            ui.selectable_value(&mut en, false, "日本語");
            if en != before {
                fitstack_core::i18n::set_english(en);
            }
        };
        ui.horizontal(|ui| {
            // opening another folder is possible while one is still being read (it is cancelled)
            let loading = matches!(self.job, Job::Analyze | Job::Align);
            ui.add_enabled_ui(!self.busy() || loading, |ui| {
                if ui.button(tr("フォルダを開く…", "Open folder…")).clicked() {
                    #[cfg(windows)]
                    {
                        let mut dlg = rfd::FileDialog::new();
                        if !self.folder_text.is_empty() {
                            dlg = dlg.set_directory(&self.folder_text);
                        }
                        if let Some(d) = in_dialog(|| dlg.pick_folder()) {
                            self.request_open(list_fits(&d), &ctx);
                        }
                    }
                    #[cfg(not(windows))]
                    {
                        let p = PathBuf::from(&self.folder_text);
                        self.request_open(list_fits(&p), &ctx);
                    }
                }
                ui.add(egui::TextEdit::singleline(&mut self.folder_text).desired_width(260.0).hint_text(tr("フォルダのパス", "Folder path")));
                if ui.button(tr("再読込", "Reload")).on_hover_text(tr("パス欄のフォルダを読み込み直す", "Reload the folder in the path box")).clicked() {
                    let p = PathBuf::from(&self.folder_text);
                    self.request_open(list_fits(&p), &ctx);
                }
            });
            ui.add_enabled_ui(!self.busy(), |ui| {
                if ui.add_enabled(!self.frames.is_empty(), egui::Button::new(tr("＋フォルダ追加…", "+ Add folder…"))).on_hover_text(tr("別のフォルダのFITSを現在のセットに追加", "Add the FITS files of another folder to the current set")).clicked() {
                    #[cfg(windows)]
                    {
                        let mut dlg = rfd::FileDialog::new();
                        let d = self.search_root_default();
                        dlg = dlg.set_directory(&d);
                        if let Some(d) = in_dialog(|| dlg.pick_folder()) {
                            self.add_paths(list_fits(&d), &ctx);
                        }
                    }
                    #[cfg(not(windows))]
                    {
                        if let Ok(d) = std::env::var("FITSTACK_ADD") {
                            self.add_paths(list_fits(Path::new(&d)), &ctx);
                        }
                    }
                }
                if ui
                    .add_enabled(self.ref_idx.is_some() && !self.busy(), egui::Button::new(tr("重なるFITSを探す…", "Find overlapping FITS…")))
                    .on_hover_text(tr("指定フォルダ以下（4階層）から、同じセンサーで撮影範囲が重なるFITSを探す", "Search a folder (4 levels deep) for FITS from the same sensor that overlap this field"))
                    .clicked()
                {
                    #[cfg(windows)]
                    {
                        let dlg = rfd::FileDialog::new().set_directory(self.search_root_default()).set_title(tr("検索するフォルダ（この下を探します）", "Folder to search (including subfolders)"));
                        if let Some(d) = in_dialog(|| dlg.pick_folder()) {
                            self.start_search(d, &ctx);
                        }
                    }
                    #[cfg(not(windows))]
                    {
                        let d = self.search_root_default();
                        self.start_search(d, &ctx);
                    }
                }
                ui.separator();
                let can_stack = self.ref_idx.is_some() && self.frames.iter().any(|f| f.included()) && !self.busy() && !self.eval_running;
                if ui.add_enabled(can_stack, primary_button(tr("▶ スタック", "▶ Stack"))).clicked() {
                    self.start_stack(&ctx);
                }
                if ui.add_enabled(self.stack.is_some() && !self.busy(), outline_button(tr("保存…", "Save…"))).clicked() {
                    #[cfg(windows)]
                    {
                        let mut dlg = rfd::FileDialog::new()
                            .add_filter("FITS (32bit float)", &["fits", "fit"])
                            .add_filter(tr("TIFF（16bit 線形、表示のストレッチなし）", "TIFF (16-bit linear, no display stretch)"), &["tif", "tiff"])
                            .set_file_name(self.default_save_name());
                        if !self.folder_text.is_empty() {
                            dlg = dlg.set_directory(&self.folder_text);
                        }
                        if let Some(p) = in_dialog(|| dlg.save_file()) {
                            self.start_save(p, &ctx);
                        }
                    }
                    #[cfg(not(windows))]
                    {
                        // no dialog here: an empty folder box would save into the current directory
                        if self.folder_text.trim().is_empty() {
                            self.status = tr("保存先のフォルダが空です（フォルダのパスを入れてください）", "No folder to save into (enter the folder path)").into();
                        } else {
                            let mut p = PathBuf::from(&self.folder_text).join(self.default_save_name());
                            // test hook of the Linux build (no file dialog to pick TIFF there)
                            if let Ok(e) = std::env::var("SFS_SAVE_EXT") {
                                if !e.is_empty() {
                                    p.set_extension(e);
                                }
                            }
                            self.start_save(p, &ctx);
                        }
                    }
                }
                ui.checkbox(&mut self.name_counts, tr("枚数・露出", "Subs & exposure")).on_hover_text(tr(
                    "保存するファイル名の末尾に「スタック枚数_総露出時間」を付ける（例：SFStacker_IC 1805_20261213_680_11h20min.fits）。ドリズルの結果には、このチェックに関係なく _drizzle が付く",
                    "Add \"<subs>_<total exposure>\" to the file name (e.g. SFStacker_IC 1805_20261213_680_11h20min.fits). A drizzle result always gets _drizzle",
                ));
            });
            if self.busy() && self.job != Job::Save && ui.button(tr("■ 中止", "■ Cancel")).clicked() {
                self.cancel.store(true, Ordering::Relaxed);
            }
            let x = ui.cursor().min.x;
            ui.ctx().data_mut(|d| d.insert_temp(end_id, x));
            // UI language at the right end (saved with the settings)
            if lang_here {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), lang);
            }
        });
        ui.horizontal(|ui| {
            let status = |ui: &mut egui::Ui| {
                let pb = egui::ProgressBar::new(self.progress)
                    .desired_width(220.0)
                    .show_percentage();
                ui.add(pb);
                ui.label(&self.status);
                if let Some((_, _, done, want)) = self.ahead.as_ref().filter(|a| a.2.load(Ordering::Relaxed) < a.3) {
                    ui.label(egui::RichText::new(trf!("先読み {}/{}", "reading ahead {}/{}", done.load(Ordering::Relaxed), want)).color(pal::MUTED));
                }
            };
            if lang_here {
                status(ui);
            } else {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    lang(ui);
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), status);
                });
            }
        });
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        // strictness presets: always visible, the details are in the collapsible section below.
        // Not while working: a re-evaluation then waits for the busy thread pool (seconds) and
        // would change the frames under a running stack or comparison
        let idle = !self.busy();
        ui.horizontal(|ui| {
            if !idle {
                ui.disable();
            }
            ui.label(tr("判定の厳しさ", "Strictness"));
            let all = self.accept_all;
            let cur = if all { None } else { self.th.which_preset() };
            if ui
                .selectable_label(all, tr("全部", "All"))
                .on_hover_text(tr("自動除外しない：雲・もや・星像などの判定で除外せず、位置合わせできた全フレームをスタック\n（手動の除外と、重複するスタック済みファイルの除外は有効）", "No automatic rejection: stacks every aligned frame, skipping the cloud/haze/star checks\n(manual exclusions and excluded duplicate stacked files still apply)"))
                .clicked()
                && !all
            {
                self.accept_all = true;
                self.reevaluate();
                self.status = tr("自動除外オフ：全フレーム採用", "Automatic rejection off: all frames included").into();
            }
            let names = [("ゆるい", "Low"), ("標準", "Mid"), ("厳しい", "High"), ("とても厳しい", "Very high")];
            for (l, (ja, en)) in names.iter().enumerate() {
                if ui.selectable_label(cur == Some(l), tr(ja, en)).clicked() && cur != Some(l) {
                    self.accept_all = false;
                    self.th = Thresholds::preset(l);
                    self.reevaluate();
                }
            }
            if !all && cur.is_none() {
                ui.label(egui::RichText::new(tr("カスタム", "Custom")).color(pal::AMBER));
            }
            if ui
                .add_enabled(self.ref_idx.is_some(), accent_button(tr("比較…", "Compare…")))
                .on_hover_text(tr("「全部」と4つの厳しさで、一部の範囲だけをスタックして、ノイズ・星の鋭さ・コントラストを比べる", "Stack a small region with \"All\" and the four strictness levels and compare noise, star sharpness and contrast"))
                .clicked()
            {
                self.cmp_open = true;
            }
        });
        egui::CollapsingHeader::new(tr("判定しきい値（リファレンス比）", "Rejection thresholds (vs reference)")).default_open(false).show(ui, |ui| {
            if !idle {
                ui.disable();
            }
            let mut changed = false;
            changed |= th_slider(ui, &mut self.th.min_star_ratio, 0.1..=1.0, 0.05, false, tr("星数 下限", "Stars min"), None);
            changed |= th_slider(ui, &mut self.th.max_fwhm_ratio, 1.0..=3.0, 0.05, false, tr("FWHM 上限", "FWHM max"), None);
            changed |= th_slider(ui, &mut self.th.max_cloud, 0.1..=5.0, 0.05, true, tr("背景むら(雲) 上限(σ)", "Clouds max (σ)"), None);
            changed |= th_slider(
                ui,
                &mut self.th.max_haze,
                0.2..=10.0,
                0.05,
                true,
                tr("もや 上限(‰)", "Haze max (‰)"),
                Some(tr("リファレンスと比べた淡い背景むら（背景の千分率）。薄雲・もやの前後のフレームを除外。小さいほど厳しい", "Faint background unevenness vs the reference (per mille of the background). Rejects frames around thin cloud or haze. Smaller is stricter")),
            );
            changed |= th_slider(
                ui,
                &mut self.th.max_noise,
                1.1..=5.0,
                0.05,
                true,
                tr("ノイズ 上限(倍)", "Noise max (×)"),
                Some(tr("リファレンス（同じフィルター）と比べた空のノイズ（露出で補正）。明るい月・薄明で空が明るい夜を除外。小さいほど厳しい", "Sky noise vs the reference of the same filter (exposure-corrected). Rejects nights with a sky brightened by the moon or twilight. Smaller is stricter")),
            );
            changed |= th_slider(ui, &mut self.th.min_transparency, 0.1..=1.0, 0.05, false, tr("透明度 下限", "Transparency min"), None);
            changed |= th_slider(ui, &mut self.th.min_local_tr, 0.1..=1.0, 0.05, false, tr("局所透明度 下限", "Local transparency min"), None);
            changed |= th_slider(ui, &mut self.th.max_bg_rise, 1.0..=200.0, 1.0, true, tr("背景上昇 上限(σ)", "Background rise max (σ)"), None);
            changed |= th_slider(ui, &mut self.th.max_ell, 1.1..=3.0, 0.05, false, tr("楕円率 上限", "Elongation max"), None);
            if ui.button(tr("既定値（標準）に戻す", "Reset to defaults (Mid)")).clicked() {
                self.th = Thresholds::default();
                changed = true;
            }
            if changed {
                // touching a threshold means judging by the thresholds again
                self.accept_all = false;
                self.reevaluate();
            }
        });
        egui::CollapsingHeader::new(tr("彗星モード", "Comet mode")).default_open(self.comet_mode).show(ui, |ui| {
            if ui.checkbox(&mut self.comet_mode, tr("彗星モード（星基準・彗星基準）", "Comet mode (star-aligned, comet-aligned)")).changed() {
                self.update_frame_marks();
            }
            ui.add_enabled_ui(self.comet_mode, |ui| {
                ui.label(tr("「選択フレーム」で核をクリック → 2枚以上（最初と最後が理想）", "Click the nucleus in the Frame view → 2 or more frames (first and last are best)"));
                let tr = self.comet_track();
                match tr {
                    Some(t) => {
                        let v = (t.v.0 * t.v.0 + t.v.1 * t.v.1).sqrt() * 3600.0;
                        ui.label(trf!("指定 {}枚・移動 {:.1} px/時", "Marked {} frames, motion {:.1} px/h", self.comet_marks.len(), v));
                    }
                    None => {
                        ui.label(trf!("指定 {}枚（2枚以上必要）", "Marked {} frames (2 or more needed)", self.comet_marks.len()));
                    }
                }
            });
        });
        egui::CollapsingHeader::new(tr("スタック設定", "Stack settings")).default_open(false).show(ui, |ui| {
            ui.add_enabled_ui(!self.busy(), |ui| {
                let before = self.mosaic;
                ui.checkbox(&mut self.mosaic, tr("モザイク（パネルを連鎖位置合わせ・継ぎ目補正）", "Mosaic (chain-align panels, match seams)"));
                if before != self.mosaic && self.ref_idx.is_some() {
                    self.start_align(&ctx);
                }
                ui.checkbox(&mut self.drizzle, tr("ドリズル 2倍（ベイヤードリズル、出力が縦横2倍）", "Drizzle 2× (Bayer drizzle, output twice the size)"))
                    .on_hover_text(tr("ディザ（位置ずれ）のある多数枚で効果。デベイヤー設定は使いません。メモリは通常の約4〜8倍", "Works with many dithered frames. The debayer setting is not used. Needs about 4–8× the memory"));
                ui.horizontal(|ui| {
                    ui.label(tr("デベイヤー", "Debayer"));
                    ui.selectable_value(&mut self.debayer, DebayerMode::Bilinear, tr("バイリニア", "Bilinear"));
                    ui.selectable_value(&mut self.debayer, DebayerMode::SuperPixel, tr("スーパーピクセル(1/2)", "Super pixel (1/2)"));
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.sigma_clip, tr("κσクリップ", "κσ clipping"));
                    ui.add_enabled(self.sigma_clip, egui::Slider::new(&mut self.kappa, 1.5..=5.0).text("κ"));
                });
                ui.checkbox(&mut self.hot_fix, trf!("ホットピクセル補正（検出 {}）", "Hot pixel removal ({} found)", self.hot_map.len()));
                ui.checkbox(&mut self.normalize, tr("透明度で明るさを正規化", "Normalize brightness by transparency"));
                ui.checkbox(&mut self.snr_weight, tr("SNRで重み付け（ノイズの少ないフレームを重く）", "SNR weighting (less noisy frames count more)"));
                ui.checkbox(&mut self.neutral_bg, tr("背景をニュートラルに（空の色かぶりを除去）", "Neutral background (remove the sky colour cast)"))
                    .on_hover_text(tr("結果の R・B を一律にずらして、空（星雲のない部分）を灰色にします。\n星雲の色は変わりません。光害で空が赤い/オレンジのとき、他のソフトで開いても真っ赤になりません。\n次のスタックから有効", "Shifts R and B of the result so that the sky (areas without nebula) becomes grey.\nNebula colours are not changed; a red/orange light-polluted sky no longer turns the image red in other programs.\nApplies from the next stack"));
                if ui
                    .checkbox(&mut self.plate_solve, tr("プレートソルブ（星表に合わせて位置合わせ）", "Plate solve (align on a star catalogue)"))
                    .on_hover_text(tr(
                        "［スタック］を押すと、1枚ごとに星を星表（Gaia DR3）と照合し、空の座標で位置を決めてスタックします。フレームどうしをつないで合わせないので、よく似た星の並びへの誤った配置や、広いモザイク・複数夜でのずれがなくなります。\n照合できないフレームは、今までどおり星どうしの照合で合わせます。保存する FITS には座標（WCS）が入ります。\n星表は最初だけインターネット（ESA の Gaia アーカイブ、予備に VizieR）から取得し、PCに保存します",
                        "When you press [Stack], matches the stars of every frame with a catalogue (Gaia DR3) and places it by its position in the sky. No chain from frame to frame: no false place at a similar star pattern, no drift in wide mosaics or over several nights.\nFrames that cannot be matched are aligned by their stars as before. Saved FITS files carry the coordinates (WCS).\nThe catalogue is fetched from the internet (ESA's Gaia archive, else VizieR) the first time and kept on this PC",
                    ))
                    .changed()
                    && self.plate_solve
                {
                    // switched on again: servers that did not answer are asked again at once
                    plate::retry();
                    if !self.net_ok {
                        // the only use of the network: asked for once, before anything is sent
                        self.plate_solve = false;
                        self.net_ask = true;
                    }
                }
                ui.checkbox(&mut self.flatten, tr("フレームごとに背景の傾きを除去", "Remove the background gradient of each frame"));
                let before = self.distortion_on;
                ui.checkbox(&mut self.distortion_on, tr("歪み補正（全フレームの星から多項式で補正）", "Distortion correction (polynomial from the stars of all frames)"));
                if before != self.distortion_on && self.ref_idx.is_some() {
                    self.start_align(&ctx);
                }
                ui.checkbox(&mut self.low_memory, tr("CPU処理の省メモリ（大きいキャンバスを帯に分け、作業用のメモリを約2.5GBに）", "Low memory on the CPU (large canvases in strips, about 2.5 GB of working memory)"))
                    .on_hover_text(tr("OFF: キャンバス全体を一度に処理（速いがモザイクでは数GB〜十数GB使用）", "OFF: whole canvas at once (faster, but mosaics can use several GB to over 10 GB)"));
                let gname = match self.gpu_name.get() {
                    None => tr("確認中…", "checking…").to_string(),
                    Some(None) => tr("使用不可 → CPU", "not available → CPU").to_string(),
                    Some(Some(n)) => n.clone(),
                };
                ui.checkbox(&mut self.use_gpu, trf!("GPUでスタック（{gname}）", "Stack on the GPU ({gname})"))
                    .on_hover_text(tr("失敗した場合は自動でCPU処理に切り替えます。ログ: %APPDATA%\\SmartFITSStacker\\SmartFITSStacker.log", "Falls back to the CPU automatically if it fails. Log: %APPDATA%\\SmartFITSStacker\\SmartFITSStacker.log"));
                // (RAM is taken for stacks on the CPU, too)
                ui.checkbox(&mut self.unload_ai, tr("メモリ（VRAM・RAM）が足りないとき、使っていないアプリから空ける", "When memory (VRAM, RAM) is short, take it from programs that are not using it"))
                    .on_hover_text(tr(
                        "足りないときだけ働きます。どのアプリが持っているかは自動で調べます。\nVRAM: 1GB以上持っているアプリがこのPCのローカルAIなら、モデルを外すよう頼みます。アプリは終了せず、次に使うときモデルを読み直します。回答中のAIと、AI以外のアプリには何もしません。\nRAM: 1GB以上持っていて動いていないアプリのメモリを追い出します。消えるのではなく、次に使うとき戻ります。",
                        "Only when it is short. Which programs hold it is looked up automatically.\nVRAM: a program holding 1 GB or more that is a local AI on this PC is asked to drop its model. It is not closed, and loads the model again when it is used. An AI in the middle of an answer and all other programs are left alone.\nRAM: idle programs holding 1 GB or more have their memory pushed out. It is not lost and comes back when they use it.",
                    ));
                ui.horizontal(|ui| {
                    ui.label(tr("ベイヤー配列", "Bayer pattern"));
                    egui::ComboBox::from_id_salt("cfa").selected_text(self.cfa_sel.label()).show_ui(ui, |ui| {
                        for c in [CfaSel::Auto, CfaSel::Mono, CfaSel::RGGB, CfaSel::BGGR, CfaSel::GRBG, CfaSel::GBRG] {
                            ui.selectable_value(&mut self.cfa_sel, c, c.label());
                        }
                    });
                });
                ui.add(egui::Slider::new(&mut self.detect_sigma, 3.0..=15.0).text(tr("星検出しきい値(σ)", "Star detection threshold (σ)")));
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.use_cache, tr("解析結果を保存（同じファイルは再解析しない）", "Keep analysis results (same files are not analysed again)"))
                        .on_hover_text(tr(
                            "一度解析したファイルは、次に開くとき解析を省略します。ファイルが変わった・ベイヤー配列や星検出しきい値を変えた・アプリを更新したときは解析し直します。\n保存先: %LOCALAPPDATA%\\SmartFITSStacker\\cache（最大 4GB、古いものから削除）",
                            "Files analysed before are not analysed again when opened. They are re-analysed when the file changed, the Bayer pattern or detection threshold changed, or the app was updated.\nStored in %LOCALAPPDATA%\\SmartFITSStacker\\cache (up to 4 GB, oldest removed first)",
                        ));
                    if ui.button(tr("削除", "Clear")).on_hover_text(tr("保存した解析結果をすべて削除", "Delete all kept analysis results")).clicked() {
                        // thousands of files: in the background
                        let (tx, ctx) = (self.tx.clone(), ctx.clone());
                        self.status = tr("解析結果を削除しています…", "Deleting the kept analysis results…").into();
                        std::thread::spawn(move || {
                            let c = frame_cache();
                            let (bytes, n) = c.usage();
                            c.clear();
                            let _ = tx.send(Msg::Note(trf!("解析結果 {} 件（{:.0} MB）を削除しました", "Deleted {} kept analysis results ({:.0} MB)", n, bytes as f64 / 1e6)));
                            ctx.request_repaint();
                        });
                    }
                });
                if ui.button(tr("この設定で再解析", "Re-analyze with these settings")).clicked() && !self.frames.is_empty() {
                    let paths: Vec<PathBuf> = self.frames.iter().map(|f| f.path.clone()).collect();
                    self.open_paths(paths, &ctx);
                }
            });
        });
    }

    /// Overview card: included count, rejection reasons, list options and the night list.
    fn overview(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let n = self.frames.len();
        let inc = self.frames.iter().filter(|f| f.included()).count();
        let (subs, exp) = self.included_exposure();
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(inc.to_string())
                    .size(24.0)
                    .strong()
                    .color(pal::FG),
            );
            let rest = if subs as usize != inc {
                trf!(
                    "/ {n} 枚採用 · サブ {subs}枚 · 総露出 {}",
                    "/ {n} included · {subs} subs · total {}",
                    fmt_exp(exp)
                )
            } else {
                trf!(
                    "/ {n} 枚採用 · 総露出 {}",
                    "/ {n} included · total {}",
                    fmt_exp(exp)
                )
            };
            ui.label(egui::RichText::new(rest).color(pal::MUTED));
            // the count above is from the previous settings until the new verdicts arrive (at
            // the end of the line, which wraps: no button moves while judging)
            if self.eval_running {
                ui.spinner();
                ui.label(egui::RichText::new(tr("判定中…", "Judging…")).color(pal::AMBER));
            }
        });
        let counts = self.reject_counts();
        if !counts.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                // short labels keep this to one line, so the night list below does not jump
                for (k, long, v) in &counts {
                    chip(ui, &format!("{k} {v}"), pal::WARN, pal::WARN_BG).on_hover_text(*long);
                }
            });
        }
        if let Some(msg) = self.mixed_filter_note() {
            ui.add(egui::Label::new(egui::RichText::new(msg).color(pal::AMBER)).wrap());
        }
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut self.thumb_size, 70.0..=240.0).text(tr("サイズ", "Size")));
            ui.checkbox(&mut self.show_only_rejected, tr("除外のみ", "Rejected only"));
            if ui
                .checkbox(&mut self.individual_stretch, tr("個別ストレッチ", "Per-frame stretch"))
                .on_hover_text(tr("OFF: REF基準の共通ストレッチ（雲や明るさの違いが分かる）\nON: 1枚ずつ自動ストレッチ（別の夜・スタック済みファイル向け）", "OFF: one stretch from the REF (shows clouds and brightness differences)\nON: auto stretch per frame (for other nights and stacked files)"))
                .changed()
            {
                self.rebuild_thumbs(&ctx);
            }
            if ui.small_button(tr("全て自動判定", "All automatic")).on_hover_text(tr("手動の採用/除外を解除（重複するスタック済みファイルの除外は維持）", "Clear manual include/exclude (duplicate stacked files stay excluded)")).clicked() {
                for f in &mut self.frames {
                    f.manual = if f.dup { Manual::Exclude } else { Manual::Auto };
                }
            }
        });
        self.night_list(ui);
    }

    /// One row per observing night: use / exclude the whole night, included share, jump to it.
    fn night_list(&mut self, ui: &mut egui::Ui) {
        let nights = self.nights();
        if nights.len() < 2 {
            return;
        }
        ui.add_space(2.0);
        // in a frame, with one box in the header that switches every night at once
        egui::Frame::group(ui.style())
            .stroke(Stroke::new(1.0, pal::LINE2))
            .corner_radius(8.0)
            .inner_margin(egui::Margin::symmetric(6, 4))
            .show(ui, |ui| self.night_rows(ui, &nights));
    }

    fn night_rows(&mut self, ui: &mut egui::Ui, nights: &[Night]) {
        // the frames each night can switch (not duplicates)
        let own_of = |nt: &Night| -> Vec<usize> { nt.members.iter().copied().filter(|&i| !self.frames[i].dup).collect() };
        let all_own: Vec<usize> = nights.iter().flat_map(own_of).collect();
        let all_off = all_own.iter().all(|&i| self.frames[i].manual == Manual::Exclude);
        let all_auto = all_own.iter().all(|&i| self.frames[i].manual == Manual::Auto);
        let mut toggle_all = false;
        ui.horizontal(|ui| {
            let (cb, resp) = ui.allocate_exact_size(egui::vec2(20.0, 20.0), Sense::click());
            let cb = Rect::from_center_size(cb.center(), egui::vec2(16.0, 16.0));
            let p = ui.painter();
            if all_off {
                p.rect_stroke(cb, 4.0, Stroke::new(1.5, if resp.hovered() { pal::FG } else { pal::LINE2 }), StrokeKind::Inside);
            } else {
                p.rect_filled(cb, 4.0, if resp.hovered() { pal::FG } else { pal::SKY });
                p.text(cb.center(), Align2::CENTER_CENTER, if all_auto { "✓" } else { "−" }, FontId::proportional(13.0), pal::BG);
            }
            if resp
                .on_hover_text(if all_off {
                    tr("すべての夜を自動判定に戻す", "Put every night back to automatic")
                } else {
                    tr("すべての夜を除外", "Exclude every night")
                })
                .clicked()
            {
                toggle_all = true;
            }
            ui.label(egui::RichText::new(tr("夜", "Nights")).strong());
            let used: usize = nights.iter().map(|n| n.inc).sum();
            ui.label(
                egui::RichText::new(trf!(
                    "{}夜 · 採用 {} / {}",
                    "{} nights · {} / {} included",
                    nights.len(),
                    used,
                    self.frames.len()
                ))
                .color(pal::MUTED),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(tr("クリックで先頭へ", "click: jump"))
                        .small()
                        .color(pal::MUTED),
                );
            });
        });
        const ROW: f32 = 26.0;
        let mut toggle: Option<usize> = None;
        let mut jump: Option<usize> = None;
        egui::ScrollArea::vertical()
            .id_salt("nights")
            .max_height(ROW * 5.0 + 8.0) // at most 5 rows, then scroll inside
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                for (k, nt) in nights.iter().enumerate() {
                    // state of the night from the manual marks of its (non-duplicate) frames
                    let own: Vec<_> = nt
                        .members
                        .iter()
                        .map(|&i| &self.frames[i])
                        .filter(|f| !f.dup)
                        .collect();
                    // a night of duplicates only (stacked files) is excluded and cannot be switched
                    let dups_only = own.is_empty();
                    let off = dups_only || own.iter().all(|f| f.manual == Manual::Exclude);
                    let mixed = !off && own.iter().any(|f| f.manual != Manual::Auto);
                    let (rect, resp) = ui
                        .allocate_exact_size(egui::vec2(ui.available_width(), ROW), Sense::click());
                    let p = ui.painter();
                    if resp.hovered() {
                        p.rect_filled(rect, 6.0, pal::HOVER);
                    } else if !off {
                        p.rect_filled(rect, 6.0, pal::PANEL2);
                    }
                    let cb = Rect::from_center_size(
                        rect.left_center() + egui::vec2(16.0, 0.0),
                        egui::vec2(16.0, 16.0),
                    );
                    if off {
                        p.rect_stroke(cb, 4.0, Stroke::new(1.5, pal::LINE2), StrokeKind::Inside);
                    } else {
                        p.rect_filled(cb, 4.0, pal::SKY);
                        let mark = if mixed { "−" } else { "✓" };
                        p.text(
                            cb.center(),
                            Align2::CENTER_CENTER,
                            mark,
                            FontId::proportional(13.0),
                            pal::BG,
                        );
                    }
                    let fg = if off { pal::MUTED } else { pal::FG };
                    let y = rect.center().y;
                    p.text(
                        egui::pos2(rect.left() + 34.0, y),
                        Align2::LEFT_CENTER,
                        &nt.label,
                        FontId::proportional(13.0),
                        fg,
                    );
                    p.text(
                        egui::pos2(rect.left() + 82.0, y),
                        Align2::LEFT_CENTER,
                        &nt.range,
                        FontId::proportional(12.0),
                        pal::MUTED,
                    );
                    let cnt = format!("{}/{}", nt.inc, nt.members.len());
                    p.text(
                        egui::pos2(rect.left() + 222.0, y),
                        Align2::RIGHT_CENTER,
                        cnt,
                        FontId::monospace(12.0),
                        fg,
                    );
                    let bar = Rect::from_min_max(
                        egui::pos2(rect.left() + 232.0, y - 3.0),
                        egui::pos2(rect.right() - 10.0, y + 3.0),
                    );
                    if bar.width() > 10.0 {
                        p.rect_filled(bar, 3.0, pal::LINE);
                        let frac = nt.inc as f32 / nt.members.len().max(1) as f32;
                        let fill = Rect::from_min_size(
                            bar.min,
                            egui::vec2(bar.width() * frac, bar.height()),
                        );
                        p.rect_filled(fill, 3.0, if frac < 0.5 { pal::WARN } else { pal::SKY });
                    }
                    let resp = resp.on_hover_text(format!(
                        "{}\n{}",
                        nt.tip,
                        if dups_only {
                            tr(
                                "☐：スタック済みファイルだけの夜（重複のため除外、右クリックで個別に変更可）",
                                "☐: stacked files only (excluded as duplicates; right-click a frame to change)",
                            )
                        } else if off {
                            tr(
                                "☐：この夜は除外（左の四角をクリックで自動判定に戻す）",
                                "☐: night excluded (click the box to go back to automatic)",
                            )
                        } else if mixed {
                            tr(
                                "−：一部のフレームを手動で採用・除外（左の四角をクリックで夜ごと除外）",
                                "−: some frames set by hand (click the box to exclude the night)",
                            )
                        } else {
                            tr(
                                "☑：この夜を使う（左の四角をクリックで夜ごと除外）",
                                "☑: night used (click the box to exclude it)",
                            )
                        }
                    ));
                    if resp.clicked() {
                        let on_box = resp
                            .interact_pointer_pos()
                            .map(|q| q.x < rect.left() + 30.0)
                            .unwrap_or(false);
                        if on_box {
                            toggle = Some(k);
                        } else {
                            jump = Some(k);
                        }
                    }
                }
            });
        if let Some(k) = toggle {
            let nt = &nights[k];
            let own: Vec<usize> = nt
                .members
                .iter()
                .copied()
                .filter(|&i| !self.frames[i].dup)
                .collect();
            let off = !own.is_empty()
                && own
                    .iter()
                    .all(|&i| self.frames[i].manual == Manual::Exclude);
            // used (✓, or − with some frames marked by hand) -> the whole night excluded;
            // excluded -> back to automatic. (Deciding per frame flipped a partly marked night
            // between two partly marked states, so the click seemed to do nothing.)
            let to = if off { Manual::Auto } else { Manual::Exclude };
            for i in own {
                self.frames[i].manual = to;
            }
        }
        if toggle_all {
            // something used -> every night excluded; all excluded -> every night automatic
            let to = if all_off { Manual::Auto } else { Manual::Exclude };
            for i in all_own {
                self.frames[i].manual = to;
            }
        }
        if toggle.is_some() || toggle_all {
            // the nights in use shape the alignment (reference, mosaic chain): align again now,
            // or once the running job is done
            let ctx = self.ctx.clone();
            self.night_switched = !self.used_changed(&ctx) && self.busy();
        }
        if let Some(k) = jump {
            let shown = |i: usize| {
                let f = &self.frames[i];
                !(self.show_only_rejected
                    && (f.included() || (f.info.is_none() && f.err.is_none())))
            };
            self.scroll_to_top = nights[k].members.iter().copied().find(|&i| shown(i));
        }
    }

    fn thumbs(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let ts = self.thumb_size;
        let weights: Vec<f32> = self.frames.iter().map(|f| self.frame_weight(f)).collect();
        let inc_w: Vec<f32> = self
            .frames
            .iter()
            .zip(&weights)
            .filter(|(f, _)| f.included())
            .map(|(_, w)| *w)
            .collect();
        let mean_w = if inc_w.is_empty() {
            1.0
        } else {
            inc_w.iter().sum::<f32>() / inc_w.len() as f32
        };
        let mut action: Option<(usize, u8)> = None; // 0 select,1 ref,2 inc,3 exc,4 auto,5 toggle
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let avail = ui.available_width();
                self.thumb_cols = (((avail + 6.0) / (ts + 6.0)).floor() as usize).max(1);
                let (shared, indiv) = (self.thumb_stf, self.individual_stretch);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                    for (i, f) in self.frames.iter_mut().enumerate() {
                        if self.show_only_rejected
                            && (f.included() || (f.info.is_none() && f.err.is_none()))
                        {
                            continue;
                        }
                        let size = Vec2::new(ts, ts + 30.0);
                        let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
                        if self.scroll_to_top == Some(i) {
                            resp.scroll_to_me(Some(egui::Align::Min));
                        }
                        if !ui.is_rect_visible(rect) {
                            if self.scroll_to_sel && self.selected == Some(i) {
                                resp.scroll_to_me(Some(egui::Align::Center));
                            }
                            // three screens away: its texture is let go (a thousand frames scrolled
                            // through held 200 MB of VRAM)
                            let view = ui.clip_rect();
                            // (the comparison shows the reference's)
                            if f.tex.is_some() && !(self.cmp_open && self.ref_idx == Some(i)) && !rect.intersects(view.expand2(Vec2::new(0.0, 3.0 * view.height()))) {
                                f.tex = None;
                                f.restretch = true;
                            }
                            continue;
                        }
                        // its texture now, not for all the frames of the folder (a thousand of them
                        // at once held the window up)
                        make_thumb(f, i, indiv, &self.filter_stf, shared, ui.ctx());
                        let painter = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
                        let painter = &painter;
                        let img_rect = Rect::from_min_size(rect.min, Vec2::new(ts, ts));
                        painter.rect_filled(img_rect, 4.0, pal::VIEW);
                        let inc = f.included();
                        if let Some(tex) = &f.tex {
                            let a = f.tw as f32 / f.th.max(1) as f32;
                            let (w, h) = if a > 1.0 { (ts, ts / a) } else { (ts * a, ts) };
                            let r = Rect::from_center_size(img_rect.center(), Vec2::new(w, h));
                            let tint = if inc
                                || f.align.is_none() && f.info.is_some() && self.job != Job::None
                            {
                                Color32::WHITE
                            } else {
                                Color32::from_gray(110)
                            };
                            painter.image(
                                tex.id(),
                                r,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                tint,
                            );
                        } else if f.err.is_some() {
                            painter.text(
                                img_rect.center(),
                                Align2::CENTER_CENTER,
                                tr("読込失敗", "Load failed"),
                                FontId::proportional(12.0),
                                Color32::RED,
                            );
                        } else {
                            painter.text(
                                img_rect.center(),
                                Align2::CENTER_CENTER,
                                "…",
                                FontId::proportional(16.0),
                                Color32::GRAY,
                            );
                        }
                        let is_ref = self.ref_idx == Some(i);
                        let pending =
                            f.info.is_none() || (f.align.is_none() && self.job == Job::Align);
                        let border = if is_ref {
                            pal::AMBER
                        } else if pending {
                            pal::LINE
                        } else if inc {
                            pal::OK_DIM
                        } else {
                            pal::WARN_DIM
                        };
                        if self.selected == Some(i) {
                            // selection: sky outline, status colour just inside it
                            painter.rect_stroke(
                                img_rect,
                                4.0,
                                Stroke::new(3.0, pal::SKY),
                                StrokeKind::Inside,
                            );
                            painter.rect_stroke(
                                img_rect.shrink(3.0),
                                3.0,
                                Stroke::new(1.5, border),
                                StrokeKind::Inside,
                            );
                        } else {
                            painter.rect_stroke(
                                img_rect,
                                4.0,
                                Stroke::new(2.0, border),
                                StrokeKind::Inside,
                            );
                        }
                        // status badge: ★ REF / ✓ / × reason (symbol and colour)
                        if !pending || f.err.is_some() {
                            let (txt, fg, bg) = if is_ref {
                                ("★ REF".to_string(), pal::REF_FG, pal::REF_BG)
                            } else if inc {
                                ("✓".to_string(), pal::OK, pal::OK_BG)
                            } else {
                                let why = if f.err.is_some() {
                                    tr("読込×", "load×")
                                } else if f.note.is_some() && f.note_single {
                                    tr("単独", "single")
                                } else if f.note.is_some() && f.note_stacked {
                                    tr("スタック済", "stacked")
                                } else if f.note.is_some() {
                                    tr("合成済", "combined")
                                } else if f.manual == Manual::Exclude {
                                    tr("手動", "manual")
                                } else {
                                    f.verdict.reasons.first().map(|r| r.short()).unwrap_or("")
                                };
                                (format!("× {why}"), pal::WARN, pal::WARN_BG)
                            };
                            let galley =
                                painter.layout_no_wrap(txt, FontId::proportional(11.0), fg);
                            let pos = img_rect.left_top() + Vec2::new(6.0, 5.0);
                            let bgr = Rect::from_min_size(pos, galley.size())
                                .expand2(Vec2::new(5.0, 1.5));
                            painter.rect_filled(bgr, 8.0, bg);
                            painter.galley(pos, galley, fg);
                        }
                        // manual exclusion already reads "× 手動" in the badge
                        if f.manual == Manual::Include {
                            painter.text(
                                img_rect.right_top() + Vec2::new(-6.0, 5.0),
                                Align2::RIGHT_TOP,
                                tr("手動", "manual"),
                                FontId::proportional(11.0),
                                pal::AMBER,
                            );
                        }
                        // stacked file: sub count and total exposure, always visible
                        if let Some(info) = f.info.as_ref().filter(|i| i.n_sub > 1) {
                            let txt = trf!(
                                "{}枚 {}",
                                "{} subs {}",
                                info.n_sub,
                                fmt_exp_short(info.total_exp)
                            );
                            let font = FontId::proportional(11.0);
                            let galley = painter.layout_no_wrap(txt, font, Color32::WHITE);
                            let pos =
                                img_rect.left_bottom() + Vec2::new(5.0, -5.0 - galley.size().y);
                            let bg = Rect::from_min_size(pos, galley.size())
                                .expand2(Vec2::new(3.0, 1.0));
                            painter.rect_filled(bg, 3.0, Color32::from_black_alpha(170));
                            painter.galley(pos, galley, Color32::WHITE);
                        }
                        let line1 = format!("#{i} {}", short(&f.name, (ts / 7.0) as usize));
                        let line2 = match &f.info {
                            Some(info) => {
                                let tag = if !inc && f.note.is_some() && f.note_single {
                                    tr("単独", "single").to_string()
                                } else if !inc && f.note.is_some() && f.note_stacked {
                                    tr("スタック済", "stacked").to_string()
                                } else if !inc && f.note.is_some() {
                                    tr("合成済", "combined").to_string()
                                } else if !inc && f.manual == Manual::Exclude {
                                    tr("手動", "manual").to_string()
                                } else if !inc {
                                    f.verdict
                                        .reasons
                                        .iter()
                                        .map(|r| r.short())
                                        .collect::<Vec<_>>()
                                        .join(tr("・", "/"))
                                } else {
                                    String::new()
                                };
                                trf!(
                                    "★{} F{:.1} 雲{:.1} {}",
                                    "★{} F{:.1} C{:.1} {}",
                                    info.n_stars,
                                    info.fwhm,
                                    f.verdict.cloud,
                                    tag
                                )
                            }
                            None => f
                                .err
                                .clone()
                                .map(|_| tr("エラー", "Error").into())
                                .unwrap_or_default(),
                        };
                        let (c1, c2, cbad) = (pal::FG2, pal::MUTED, pal::WARN);
                        painter.text(
                            rect.min + Vec2::new(2.0, ts + 2.0),
                            Align2::LEFT_TOP,
                            line1,
                            FontId::proportional(11.0),
                            c1,
                        );
                        painter.text(
                            rect.min + Vec2::new(2.0, ts + 16.0),
                            Align2::LEFT_TOP,
                            line2,
                            FontId::proportional(11.0),
                            if inc { c2 } else { cbad },
                        );
                        if self.scroll_to_sel && self.selected == Some(i) {
                            resp.scroll_to_me(Some(egui::Align::Center));
                        }
                        let wt = f
                            .info
                            .as_ref()
                            .map(|_| (weights[i], weights[i] / mean_w.max(1e-9)));
                        let resp = resp.on_hover_ui(|ui| tile_tooltip(ui, f, is_ref, wt));
                        if resp.clicked() {
                            action = Some((i, 0));
                        }
                        if resp.double_clicked() {
                            action = Some((i, 5));
                        }
                        resp.context_menu(|ui| {
                            if ui
                                .button(tr("★ リファレンスに設定", "★ Set as reference"))
                                .clicked()
                            {
                                action = Some((i, 1));
                                ui.close();
                            }
                            ui.separator();
                            if ui.button(tr("採用に固定", "Always include")).clicked() {
                                action = Some((i, 2));
                                ui.close();
                            }
                            if ui.button(tr("除外に固定", "Always exclude")).clicked() {
                                action = Some((i, 3));
                                ui.close();
                            }
                            if ui
                                .button(tr("自動判定に戻す", "Back to automatic"))
                                .clicked()
                            {
                                action = Some((i, 4));
                                ui.close();
                            }
                        });
                    }
                });
            });
        self.scroll_to_sel = false;
        self.scroll_to_top = None;
        if let Some((i, a)) = action {
            match a {
                0 => {
                    self.selected = Some(i);
                    self.view = View::Frame;
                    self.update_frame_marks();
                    self.start_preview(i, &ctx);
                }
                1 => self.set_reference(i, &ctx),
                2 if self.frames[i].dup && self.frames[i].info.is_none() => self.status = dup_note(self.frames[i].note_single),
                2 => {
                    self.frames[i].manual = Manual::Include;
                    self.frames[i].note = None;
                }
                3 => self.frames[i].manual = Manual::Exclude,
                4 => {
                    self.frames[i].manual = Manual::Auto;
                    self.frames[i].note = None;
                }
                5 if self.frames[i].dup && self.frames[i].info.is_none() => self.status = dup_note(self.frames[i].note_single),
                5 => {
                    let f = &mut self.frames[i];
                    f.manual = if f.included() {
                        Manual::Exclude
                    } else {
                        Manual::Include
                    };
                }
                _ => {}
            }
        }
    }

    /// Header items of the stack result (comet result tabs, result info).
    fn stack_header(&mut self, ui: &mut egui::Ui) {
        if self.comet_results.is_some() {
            let ctx = ui.ctx().clone();
            for (k, name) in [
                tr("星基準", "Stars"),
                tr("彗星基準", "Comet"),
            ]
            .iter()
            .enumerate()
            {
                if ui.selectable_label(self.comet_view == k, *name).clicked()
                    && self.comet_view != k
                {
                    self.show_comet_result(k, &ctx);
                }
            }
            ui.separator();
        }
        if let Some(l) = &self.live_label {
            ui.add(egui::Label::new(egui::RichText::new(l).color(pal::AMBER)).truncate()).on_hover_text(l);
            return;
        }
        let text = if self.stack.is_some() {
            self.stack_info.clone()
        } else {
            tr("未スタック", "Not stacked").into()
        };
        // one line, cut with "…" at the edge (the whole text on hover)
        ui.add(egui::Label::new(&text).truncate()).on_hover_text(&text);
    }

    /// Header items of the selected frame (comet nucleus marks, name, rotation and shift).
    fn frame_header(&mut self, ui: &mut egui::Ui) {
        if self.comet_mode {
            ui.label(egui::RichText::new(trf!("彗星核 {}枚指定", "Nucleus marked in {} frames", self.comet_marks.len())).color(if ui.visuals().dark_mode { Color32::from_rgb(80, 200, 255) } else { Color32::from_rgb(0, 90, 170) }))
                .on_hover_text(tr("核をクリックで指定（2枚以上。最初と最後のフレームが理想）。黄=指定、水色=予測位置", "Click the nucleus to mark it (2 or more frames; first and last are best). Yellow = marked, cyan = predicted position"));
            if let Some(i) = self.selected {
                if self.comet_marks.contains_key(&i)
                    && ui
                        .small_button(tr("この指定を削除", "Remove this mark"))
                        .clicked()
                {
                    self.comet_marks.remove(&i);
                    self.update_frame_marks();
                }
            }
            if !self.comet_marks.is_empty()
                && ui.small_button(tr("全て解除", "Clear all")).clicked()
            {
                self.comet_marks.clear();
                self.update_frame_marks();
            }
            ui.separator();
        }
        if let Some(i) = self.selected {
            let f = &self.frames[i];
            let mut s = f.name.clone();
            if let Some(a) = f.align {
                s.push_str(&trf!(
                    "  回転 {:.2}°  移動 ({:.1}, {:.1})",
                    "  rotation {:.2}°  shift ({:.1}, {:.1})",
                    a.t.rotation_deg(),
                    a.t.m[2],
                    a.t.m[5]
                ));
            }
            // one line (side by side the panes must start at the same height)
            ui.add(egui::Label::new(s).truncate())
                .on_hover_text(&self.frames[i].name);
        }
    }

    /// The row above the image: view, live view, which image, its header.
    fn view_bar(&mut self, ui: &mut egui::Ui, split: bool, tall: bool, bar_id: egui::Id) {
        let left = ui.max_rect().min.x;
        // width of the buttons (the header after them truncates), for the next frame's layout
        let fixed_w = |ui: &mut egui::Ui| {
            let w = ui.cursor().min.x - left;
            ui.ctx().data_mut(|d| d.insert_temp(bar_id, w));
        };
        ui.label(egui::RichText::new(tr("表示", "View")).color(pal::MUTED));
        for (l, name) in [
            (Layout::Auto, tr("自動", "Auto")),
            (Layout::Split, tr("並べる", "Side by side")),
            (Layout::Single, tr("1枚", "Single")),
        ] {
            ui.selectable_value(&mut self.layout, l, name);
        }
        if self.layout == Layout::Auto && self.stack.is_some() {
            ui.label(
                egui::RichText::new(if tall {
                    tr("縦長 → 並べて表示", "tall → side by side")
                } else {
                    tr("横長 → 1枚ずつ", "wide → one at a time")
                })
                .small()
                .color(pal::MUTED),
            );
        }
        ui.separator();
        // live view while stacking (takes effect from the next stack)
        ui.add_enabled_ui(!self.busy(), |ui| {
            ui.label(egui::RichText::new(tr("途中経過", "Live")).color(pal::MUTED))
                .on_hover_text(tr(
                    "スタック中に、足しているフレームとそこまでの結果を表示（オンにするとスタックが遅くなります）",
                    "While stacking, show the frame being added and the result so far (slows stacking down)",
                ));
            for (m, name) in [
                (LiveMode::Off, tr("オフ", "Off")),
                (LiveMode::Sec1, tr("1秒", "1 s")),
                (LiveMode::Every, tr("全部", "Every frame")),
            ] {
                ui.selectable_value(&mut self.live_mode, m, name);
            }
        });
        ui.separator();
        if !split {
            ui.selectable_value(
                &mut self.view,
                View::Stack,
                tr("スタック結果", "Stack"),
            );
            ui.selectable_value(
                &mut self.view,
                View::Frame,
                tr("選択フレーム", "Frame"),
            );
            ui.separator();
            fixed_w(ui);
            match self.view {
                View::Stack => self.stack_header(ui),
                View::Frame => self.frame_header(ui),
            }
        }
        if split {
            fixed_w(ui);
        }
    }

    fn central(&mut self, ui: &mut egui::Ui) {
        // side by side for tall images (Seestar), one at a time for wide ones (DRACO, mosaics)
        let tall = {
            let v = if self.stack_view.tex.is_some() {
                &self.stack_view
            } else {
                &self.frame_view
            };
            v.h > v.w
        };
        let split = (self.stack.is_some() || self.live_label.is_some())
            && match self.layout {
                Layout::Split => true,
                Layout::Single => false,
                Layout::Auto => tall,
            };
        self.frame_shown = split || self.view == View::Frame;
        if self.frame_shown && self.preview_late {
            self.preview_late = false;
            if let Some(i) = self.selected.filter(|&i| i < self.frames.len()) {
                let ctx = ui.ctx().clone();
                self.start_preview(i, &ctx);
            }
        }
        // version at the right edge only when there is room for it: the buttons do not shrink,
        // and on a narrow window they were drawn over it ("スタック結果 ma選択フレームacker").
        // The window title carries the version too.
        let ver = format!("{APP_NAME} v{VERSION}");
        let ver_w = egui::WidgetText::from(egui::RichText::new(&ver).weak())
            .into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Body)
            .size()
            .x
            + ui.spacing().item_spacing.x;
        let bar_id = egui::Id::unique("view_bar_fixed_w");
        let fixed: f32 = ui.ctx().data(|d| d.get_temp(bar_id)).unwrap_or(f32::INFINITY);
        // room for the buttons, a little of the header text (it truncates) and the version
        let show_ver = fixed + 60.0 + ver_w <= ui.available_width();
        ui.horizontal(|ui| {
            if show_ver {
                // version first (right edge), the rest gets what is left so long names truncate
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(&ver).weak());
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        self.view_bar(ui, split, tall, bar_id);
                    });
                });
            } else {
                // a narrow window: the row wraps instead of running off the edge
                ui.horizontal_wrapped(|ui| self.view_bar(ui, split, tall, bar_id));
            }
        });
        if split || self.view == View::Stack {
            // (not over a live image: the crop belongs to the finished result)
            if let Some(res) = self.stack.clone().filter(|_| self.live_label.is_none()) {
                ui.horizontal(|ui| {
                    ui.toggle_value(&mut self.stack_view.crop_edit, tr("クロップ編集", "Edit crop"))
                        .on_hover_text(tr("枠の辺・角をドラッグで調整（Ctrl+ドラッグで枠ごと移動）。保存はこの範囲", "Drag the edges or corners (Ctrl+drag moves the whole frame). Saving uses this area"));
                    if ui.small_button(tr("自動", "Auto")).on_hover_text(tr("欠けのない範囲", "Area without gaps")).clicked() {
                        self.stack_view.crop = Some(self.crop_for(&res));
                    }
                    if ui
                        .add_enabled(!self.stack_geo.is_empty(), egui::Button::new(tr("共通範囲", "Common area")).small())
                        .on_hover_text(tr("全フレームが重なる範囲だけにする（枚数が減る縁のつなぎ目を落とす）", "Only the area covered by all frames (drops the thinner edges)"))
                        .clicked()
                    {
                        match self.common_crop(&res) {
                            Some(c) => self.stack_view.crop = Some(c),
                            None => self.status = tr("全フレームが重なる範囲がありません（モザイクなど）", "No area is covered by all frames (a mosaic?)").into(),
                        }
                    }
                    if ui.small_button(tr("全体", "Full")).clicked() {
                        self.stack_view.crop = None;
                    }
                    match self.stack_view.crop {
                        Some(c) => ui.label(trf!("保存範囲 {}×{}", "Save area {}×{}", (c[2] - c[0]).round(), (c[3] - c[1]).round())),
                        None => ui.label(trf!("保存範囲 全体 {}×{}", "Save area: full {}×{}", res.w, res.h)),
                    };
                });
            }
        }
        if split {
            // zoom and position follow each other. Compared with the last synced state (not
            // only the state before this frame's input), so a reset outside the UI — a new
            // stack result or a frame of another size shown at fit — is followed too.
            self.sync_split_views();
            ui.columns(2, |cols| {
                cols[0].horizontal(|ui| {
                    ui.label(egui::RichText::new(tr("スタック結果", "Stack")).strong());
                    self.stack_header(ui);
                });
                self.stack_view.show(&mut cols[0]);
                cols[1].horizontal(|ui| {
                    ui.label(egui::RichText::new(tr("選択フレーム", "Frame")).strong());
                    self.frame_header(ui);
                });
                self.frame_view.show(&mut cols[1]);
            });
            self.sync_split_views();
        } else {
            match self.view {
                View::Stack => self.stack_view.show(ui),
                View::Frame => self.frame_view.show(ui),
            }
        }
        if let Some((x, y)) = self.frame_view.clicked.take() {
            if self.comet_mode {
                if let Some(i) = self.selected {
                    let ctx = ui.ctx().clone();
                    self.start_comet_mark(i, x, y, &ctx);
                }
            }
        }
        self.stack_view.clicked = None;
    }
}

/// Largest-ish rectangle without missing data: coverage >= 50% of max (single field) or >= 1 (mosaic).
fn auto_crop(res: &StackResult, mosaic: bool) -> [f32; 4] {
    let maxc = *res.coverage.iter().max().unwrap_or(&1);
    let minc = if mosaic {
        1
    } else {
        ((maxc as f32) * 0.5).ceil() as u16
    };
    let (x, y, w, h) = auto_rect(&res.coverage, res.w, res.h, minc.max(1));
    [x as f32, y as f32, (x + w) as f32, (y + h) as f32]
}

/// Compact exposure for thumbnails: "3h42m", "36m", "45s".
fn fmt_exp_short(sec: f64) -> String {
    let s = sec.round() as u64;
    let (h, m) = (s / 3600, (s % 3600) / 60);
    if h > 0 {
        format!("{h}h{m:02}m")
    } else if m > 0 {
        format!("{m}m")
    } else {
        format!("{s}s")
    }
}

fn fmt_exp(sec: f64) -> String {
    let s = sec.round() as u64;
    let (h, m, ss) = (s / 3600, (s % 3600) / 60, s % 60);
    if h > 0 {
        trf!("{h}時間{m:02}分{ss:02}秒", "{h}h {m:02}m {ss:02}s")
    } else if m > 0 {
        trf!("{m}分{ss:02}秒", "{m}m {ss:02}s")
    } else {
        trf!("{ss}秒", "{ss}s")
    }
}

/// YYYYMMDD from unix days (UTC)
/// One observing night in the thumbnail list (frame indices in list order).
struct Night {
    label: String,
    /// "03:02–04:49" (JST)
    range: String,
    tip: String,
    members: Vec<usize>,
    inc: usize,
}

/// Total exposure for a file name: "11h20min", "45min" (rounded to the minute).
fn exposure_tag(secs: f64) -> String {
    let m = (secs / 60.0).round().max(0.0) as u64;
    if m >= 60 {
        format!("{}h{:02}min", m / 60, m % 60)
    } else {
        format!("{m}min")
    }
}

/// DATE-OBS in the usual form: Vaonis writes "2023-05-10 12:32:00 UTC", which other programs
/// do not read as a time.
fn iso_date(d: &str) -> String {
    let t = d.trim();
    let t = t.strip_suffix("UTC").or_else(|| t.strip_suffix("UT")).or_else(|| t.strip_suffix("GMT")).unwrap_or(t).trim_end();
    if !t.contains('T') && t.contains(' ') && fitstack_core::pipeline::parse_time_s(t).is_some() {
        t.replacen(' ', "T", 1)
    } else {
        d.to_string()
    }
}

fn ymd_from_days(z: i64) -> String {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}{:02}{:02}", if m <= 2 { y + 1 } else { y }, m, d)
}

fn bump<'a>(v: &mut Vec<(&'a str, &'a str, usize)>, short: &'a str, long: &'a str) {
    if let Some(e) = v.iter_mut().find(|e| e.1 == long) {
        e.2 += 1;
    } else {
        v.push((short, long, 1));
    }
}

fn short(s: &str, n: usize) -> String {
    let c: Vec<char> = s.chars().collect();
    if c.len() <= n {
        s.to_string()
    } else {
        let k = n.saturating_sub(1);
        format!("…{}", c[c.len() - k..].iter().collect::<String>())
    }
}

fn tile_tooltip(ui: &mut egui::Ui, f: &FrameEntry, is_ref: bool, weight: Option<(f32, f32)>) {
    // readable in both themes (yellow is invisible on the light background)
    let dark = ui.visuals().dark_mode;
    let warn = if dark {
        Color32::from_rgb(255, 200, 40)
    } else {
        Color32::from_rgb(160, 85, 0)
    };
    let bad = if dark {
        Color32::from_rgb(240, 120, 120)
    } else {
        Color32::from_rgb(180, 30, 30)
    };

    ui.label(egui::RichText::new(&f.name).strong());
    if let Some(e) = &f.err {
        ui.colored_label(Color32::RED, e);
        return;
    }
    let Some(i) = &f.info else {
        ui.label(tr("解析中…", "Analyzing…"));
        return;
    };
    if i.n_sub > 1 {
        ui.label(trf!(
            "{}×{}  スタック済み: サブ {}枚 × {:.0}s（総露出 {}）",
            "{}×{}  stacked: {} subs × {:.0}s (total {})",
            i.w,
            i.h,
            i.n_sub,
            i.exptime,
            fmt_exp(i.total_exp)
        ));
    } else {
        ui.label(trf!(
            "{}×{}  {}  露出 {:.1}s",
            "{}×{}  {}  exposure {:.1}s",
            i.w,
            i.h,
            i.cfa.map(|c| c.name()).unwrap_or("Mono/RGB"),
            i.exptime
        ));
    }
    if let Some(d) = &i.date_obs {
        ui.label(format!("DATE-OBS {d}"));
    }
    ui.label(trf!(
        "星数 {}   FWHM {:.2}px   楕円率 {:.2}",
        "Stars {}   FWHM {:.2}px   elongation {:.2}",
        i.n_stars,
        i.fwhm,
        i.ell
    ));
    ui.label(trf!(
        "背景 {:.4}   ノイズ {:.5}",
        "Background {:.4}   noise {:.5}",
        i.bg,
        i.noise
    ));
    if is_ref {
        ui.colored_label(warn, tr("リファレンス", "Reference"));
    }
    match f.align {
        Some(a) => {
            ui.label(trf!(
                "位置合わせ: 一致 {}星  残差 {:.2}px  回転 {:.2}°",
                "Alignment: {} stars matched  residual {:.2}px  rotation {:.2}°",
                a.n_match,
                a.rms,
                a.t.rotation_deg()
            ));
            let v = &f.verdict;
            ui.label(trf!(
                "比較: 星数 {:.0}%  FWHM {:.0}%  背景 {:+.1}σ  ノイズ {}  (パネル{})",
                "vs ref: stars {:.0}%  FWHM {:.0}%  background {:+.1}σ  noise {}  (panel {})",
                v.star_ratio * 100.0,
                v.fwhm_ratio * 100.0,
                v.bg_rise,
                if v.noise_ratio > 0.0 {
                    trf!("{:.2}倍", "{:.2}×", v.noise_ratio)
                } else {
                    "—".into()
                },
                v.group + 1
            ));
            ui.label(trf!(
                "雲: 背景むら {:.2}σ  もや {:.2}‰{}   透明度 {:.0}%（最悪区画 {:.0}%）",
                "Clouds {:.2}σ  haze {:.2}‰{}   transparency {:.0}% (worst cell {:.0}%)",
                v.cloud,
                v.haze,
                if v.haze_cross {
                    tr("（別の夜と比較）", " (vs other nights)")
                } else {
                    ""
                },
                v.transparency * 100.0,
                v.local_tr * 100.0
            ));
        }
        None => {
            ui.colored_label(bad, tr("位置合わせ失敗", "Not aligned"));
        }
    }
    if let Some((w, rel)) = weight {
        ui.label(trf!(
            "スタック重み {:.2}（採用平均比 {:.0}%）",
            "Stack weight {:.2} ({:.0}% of the included mean)",
            w,
            rel * 100.0
        ));
    }
    if !f.verdict.reasons.is_empty() {
        ui.colored_label(
            bad,
            trf!(
                "自動判定: 除外（{}）",
                "Automatic: rejected ({})",
                f.verdict
                    .reasons
                    .iter()
                    .map(|r| r.label())
                    .collect::<Vec<_>>()
                    .join(tr("・", "/"))
            ),
        );
    }
    if let Some(n) = &f.note {
        ui.colored_label(warn, n);
    }
    match f.manual {
        Manual::Include => {
            ui.colored_label(warn, tr("手動: 採用", "Manual: included"));
        }
        Manual::Exclude => {
            ui.colored_label(warn, tr("手動: 除外", "Manual: excluded"));
        }
        Manual::Auto => {}
    }
    ui.weak(tr(
        "クリック:表示  ダブルクリック:採用/除外切替  右クリック:メニュー",
        "Click: view  Double-click: include/exclude  Right-click: menu",
    ));
}

impl eframe::App for App {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.save_settings_if_changed();
        // (closed during a stack: no accident)
        if self.job == Job::Stack {
            let _ = std::fs::remove_file(stack_mark_path());
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // any frame that takes half a second or more (work done on the UI thread itself, idle or
        // not) goes to the log when it ends
        struct FrameTimer(std::time::Instant, u64);
        impl Drop for FrameTimer {
            fn drop(&mut self) {
                // without the time the user spent in a file dialog during this frame
                let dialog = DIALOG_MS.load(Ordering::Relaxed).saturating_sub(self.1) as f64 / 1000.0;
                let t = self.0.elapsed().as_secs_f64() - dialog;
                if t >= 0.5 {
                    fitstack_core::gpu::log(&format!("UI frame took {t:.1} s"));
                }
            }
        }
        let dialog_ms = DIALOG_MS.load(Ordering::Relaxed);
        let _timer = FrameTimer(std::time::Instant::now(), dialog_ms);
        let ctx = ui.ctx().clone();
        self.release_when_away(&ctx);
        self.read_ahead(&ctx);
        // while working the window keeps redrawing (spinner, progress); a gap of a second or more
        // means the UI thread was busy itself, which leaves the window "not responding"
        let now = std::time::Instant::now();
        // (a file dialog of the previous frame is not a stall)
        let gap = now.duration_since(self.last_frame).as_secs_f64() - dialog_ms.saturating_sub(self.last_dialog_ms) as f64 / 1000.0;
        self.last_frame = now;
        self.last_dialog_ms = dialog_ms;
        // the GPU's memory goes back when no job needs it (a local AI model shares the VRAM)
        if !self.busy() && fitstack_core::gpu::held() {
            std::thread::spawn(fitstack_core::gpu::release);
        }
        if self.busy() {
            if gap >= 1.0 {
                fitstack_core::gpu::log(&format!("UI blocked {gap:.1} s while working ({:?})", self.job));
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
        self.poll(&ctx);
        // closing while a file is written would leave its temporary file behind: wait for the save
        if self.job == Job::Save && ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.status = tr("保存中です。終わってから閉じてください", "Saving: close the window when it is done").into();
        }
        self.handle_keys(&ctx);
        // settings are compared (JSON) at most once a second, and once more on exit
        if self.settings_checked.elapsed().as_secs_f32() >= 1.0 {
            self.settings_checked = std::time::Instant::now();
            self.save_settings_if_changed();
        }
        self.found_window(&ctx);
        self.compare_window(&ctx);
        self.net_window(&ctx);
        // drag & drop
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        });
        if !dropped.is_empty() {
            let paths = if dropped.len() == 1 && dropped[0].is_dir() {
                list_fits(&dropped[0])
            } else {
                dropped
            };
            self.request_open(paths, &ctx);
        }
        egui::Panel::top("top")
            .frame(
                egui::Frame::new()
                    .fill(pal::SIDE)
                    .inner_margin(egui::Margin::symmetric(10, 4))
                    .stroke(Stroke::new(1.0, pal::LINE)),
            )
            .show(ui, |ui| {
                ui.add_space(4.0);
                self.top_bar(ui);
                ui.add_space(2.0);
            });
        // wide enough at start for three thumbnail columns at the saved size (160 -> 3 columns)
        let left_w = (3.0 * (self.thumb_size + 6.0) - 6.0 + 2.0 * 10.0 + THUMB_SCROLLBAR).max(440.0);
        egui::Panel::left("left")
            .resizable(true)
            .default_size(left_w)
            .min_size(260.0)
            .frame(
                egui::Frame::new()
                    .fill(pal::SIDE)
                    .inner_margin(10)
                    .stroke(Stroke::new(1.0, pal::LINE)),
            )
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 8.0;
                card(ui, |ui| self.settings(ui));
                card(ui, |ui| self.overview(ui));
                self.thumbs(ui);
            });
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(pal::BG).inner_margin(10))
            .show(ui, |ui| {
                self.central(ui);
            });
    }
}

/// UI language at start: the saved choice, else the OS language (Japanese if the OS is Japanese,
/// English otherwise).
fn initial_english() -> bool {
    if let Some(l) = std::fs::read_to_string(settings_path())
        .ok()
        .and_then(|t| serde_json::from_str::<Settings>(&t).ok())
        .and_then(|s| s.lang)
    {
        return l != "ja";
    }
    !os_is_japanese()
}

#[cfg(windows)]
fn os_is_japanese() -> bool {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetUserDefaultUILanguage() -> u16;
    }
    // SAFETY: no arguments, returns the LANGID of the user's UI language
    let id = unsafe { GetUserDefaultUILanguage() };
    id & 0x3ff == 0x11 // LANG_JAPANESE
}

#[cfg(not(windows))]
fn os_is_japanese() -> bool {
    ["LC_ALL", "LC_MESSAGES", "LANG"]
        .iter()
        .filter_map(|k| std::env::var(k).ok())
        .find(|v| !v.is_empty())
        .map(|v| v.starts_with("ja"))
        .unwrap_or(false)
}

/// Second handle to the log file, written without allocating when memory runs out.
static CRASH_LOG: std::sync::OnceLock<std::fs::File> = std::sync::OnceLock::new();

/// The system allocator, noting failed allocations in the log (the process then aborts with
/// 0xc0000409 and nothing else would say that memory ran out).
struct LoggingAlloc;

impl LoggingAlloc {
    /// `f` again after the files kept in RAM (up to tens of GB, only there to save time) were let
    /// go: a program that is refused memory dies, whatever it was for.
    fn again(size: usize, f: impl Fn() -> *mut u8) -> *mut u8 {
        // (small ones too: they are refused when the large ones have taken everything)
        if fitstack_core::fits::give_way() {
            use std::io::Write;
            if let Some(mut l) = CRASH_LOG.get() {
                let _ = l.write_all(b"out of memory: files kept in RAM let go\n");
            }
        } else {
            // another thread is letting them go, or has just done so
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let p = f();
        if p.is_null() {
            Self::failed(size);
        }
        p
    }

    fn failed(size: usize) {
        use std::io::Write;
        if let Some(mut f) = CRASH_LOG.get() {
            // format the size without allocating
            let mut buf = [0u8; 20];
            let mut i = buf.len();
            let mut n = size;
            loop {
                i -= 1;
                buf[i] = b'0' + (n % 10) as u8;
                n /= 10;
                if n == 0 || i == 0 {
                    break;
                }
            }
            let _ = f.write_all(b"OUT OF MEMORY: allocation of ");
            let _ = f.write_all(&buf[i..]);
            let _ = f.write_all(b" bytes failed\n");
        }
    }
}

unsafe impl std::alloc::GlobalAlloc for LoggingAlloc {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc(l) };
        if p.is_null() {
            return Self::again(l.size(), || unsafe { std::alloc::System.alloc(l) });
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc_zeroed(l) };
        if p.is_null() {
            return Self::again(l.size(), || unsafe { std::alloc::System.alloc_zeroed(l) });
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        let q = unsafe { std::alloc::System.realloc(p, l, n) };
        if q.is_null() {
            // (the old block is still there)
            return Self::again(n, || unsafe { std::alloc::System.realloc(p, l, n) });
        }
        q
    }
}

#[global_allocator]
static ALLOC: LoggingAlloc = LoggingAlloc;

/// Switches for the test harness and debugging that change the processing. A variable left in the
/// environment for something else must not change a stack, so the app ignores them unless
/// SFS_DEBUG=1 (examples/run reads them as before).
const DEBUG_ENV: &[&str] = &[
    "STRIPROWS", "ALIGNDBG", "DISTDBG", "MOSAICEVAL", "MOSAICCAP", "LEVELTILEPAR", "LEVELOBS", "LEVELCAP",
    "FS_ONE_NIGHT", "FS_LEVEL_TERMS", "FS_GAIN", "FITSTACK_ADD", "SFS_VIZIER",
];

/// Room the thumbnail list's vertical scroll bar takes from its width.
const THUMB_SCROLLBAR: f32 = 14.0;

fn main() -> eframe::Result {
    // before any thread starts (removing variables is only sound then)
    if std::env::var("SFS_DEBUG").map_or(true, |v| v != "1") {
        for k in DEBUG_ENV {
            std::env::remove_var(k);
        }
    }
    migrate_old_settings();
    fitstack_core::i18n::set_english(initial_english());
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1500.0, 950.0])
            // narrower, the top row no longer fits (its buttons do not shrink)
            .with_min_inner_size([1040.0, 600.0])
            .with_icon(std::sync::Arc::new(egui::IconData {
                rgba: include_bytes!("../assets/icon_64.rgba").to_vec(),
                width: 64,
                height: 64,
            }))
            .with_title(format!("{APP_NAME} v{VERSION}")),
        ..Default::default()
    };
    eframe::run_native(APP_DIR, opts, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}

/// Threshold slider with [-] [+] buttons (step), returns true when changed.
fn th_slider(
    ui: &mut egui::Ui,
    v: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f32,
    log: bool,
    label: &str,
    hover: Option<&str>,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let (lo, hi) = (*range.start(), *range.end());
        if ui.small_button("－").clicked() {
            *v = (((*v - step) / step).round() * step).clamp(lo, hi);
            changed = true;
        }
        // [-] bar [+] value label
        let r = ui.add(egui::Slider::new(v, range.clone()).logarithmic(log).show_value(false));
        if ui.small_button("＋").clicked() {
            *v = (((*v + step) / step).round() * step).clamp(lo, hi);
            changed = true;
        }
        let decimals = (-step.log10()).ceil().max(0.0) as usize;
        let d = ui.add(egui::DragValue::new(v).range(range).speed(step).fixed_decimals(decimals));
        let l = ui.label(label);
        if let Some(h) = hover {
            r.clone().on_hover_text(h);
            d.clone().on_hover_text(h);
            l.on_hover_text(h);
        }
        changed |= r.changed() || d.changed();
    });
    changed
}

#[cfg(test)]
mod name_tests {
    #[test]
    fn exposure_tag_matches_the_users_names() {
        assert_eq!(super::exposure_tag(680.0 * 60.0), "11h20min");
        assert_eq!(super::exposure_tag(228.0 * 60.0), "3h48min");
        assert_eq!(super::exposure_tag(797.0 * 60.0), "13h17min");
        assert_eq!(super::exposure_tag(60.0 * 60.0), "1h00min");
        assert_eq!(super::exposure_tag(45.0 * 60.0 + 20.0), "45min");
    }
}

#[cfg(all(test, target_os = "linux"))]
mod oom_tests {
    /// Refused memory: the files kept in RAM go, and the program lives. Run alone, with a folder of
    /// FITS files in SFS_TEST_FITS: `cargo test -p fitstack refused -- --ignored`.
    #[test]
    #[ignore]
    fn refused_memory_lets_the_files_go() {
        #[repr(C)]
        struct Lim(u64, u64);
        extern "C" {
            fn setrlimit(what: i32, l: *const Lim) -> i32;
        }
        std::env::set_var("SFS_KEEP_FREE_MB", "100");
        let dir = std::env::var("SFS_TEST_FITS").unwrap();
        for f in std::fs::read_dir(dir).unwrap() {
            let _ = fitstack_core::fits::read_fits(&f.unwrap().path());
        }
        let (n, bytes) = fitstack_core::fits::file_cache_size();
        assert!(bytes > 100 << 20, "{n} files kept");
        // as much address space as is used now, and half of what the files take
        let used = std::fs::read_to_string("/proc/self/statm").unwrap().split(' ').next().unwrap().parse::<u64>().unwrap() * 4096;
        assert_eq!(unsafe { setrlimit(9, &Lim(used + bytes / 2, u64::MAX)) }, 0);
        let v = vec![1u8; (bytes * 3 / 4) as usize];
        assert_eq!(v[v.len() - 1], 1);
        assert_eq!(fitstack_core::fits::file_cache_size().0, 0);
    }
}
