//! "Compare strictness": the frames of "all" and of the four presets stacked on one region (each
//! frame read once), shown side by side at 100% with the three axes and a recommendation.

use super::*;
use fitstack_core::compare::{self, Metrics};

/// The five choices, from the least to the most strict.
pub(crate) const CHOICES: [(&str, &str); 5] = [("全部", "All"), ("ゆるい", "Low"), ("標準", "Mid"), ("厳しい", "High"), ("とても厳しい", "Very high")];

/// Explanation of the axes (Japanese, English).
const HELP: (&str, &str) = (
    "対象÷ノイズ：明るい所（対象）と暗い所（空）の差を、空のノイズで割った値\n星の鋭さ：飽和していない星の FWHM の中央値（小さいほど鋭い）\nコントラスト：対象と空の差（透明度でそろえた後）\n背景のむら：画面全体を縮小してスタックし、リファレンス1枚と比べた差（かぶり・帯・段差。色ごとに見て最も悪い色。最小との比）\nおすすめ：背景のむらが最小の1.5倍以下のものの中で、対象÷ノイズが最大のもの。より厳しい設定で星の鋭さかコントラストが5%以上良く、対象÷ノイズの悪化が1割以内ならそちら",
    "Object/noise: bright part (object) minus dark part (sky), over the sky noise\nStar sharpness: median FWHM of unsaturated stars (smaller is sharper)\nContrast: object minus sky (after matching the transparency)\nBackground unevenness: the whole field stacked small, compared with the reference frame alone (glows, bands, seams; the worst colour; ratio to the flattest)\nRecommended: among those at most 1.5x as uneven as the flattest, the best object/noise, or a stricter choice whose star sharpness or contrast is 5%+ better with object/noise at most 10% worse",
);

/// Height of the whole-field views.
const LOW_VIEW: f32 = 360.0;

/// Chart colour of the background axis.
const UNEVEN_COLOR: Color32 = Color32::from_rgb(0xc3, 0x9b, 0xf0);

pub(crate) struct CmpOut {
    /// region (x0, y0, side) in reference pixels
    rect: (f64, f64, usize),
    counts: [usize; 5],
    /// RGBA, w, h of each result (one common stretch)
    images: Vec<Option<(Vec<u8>, usize, usize)>>,
    /// the whole field shrunk (one common stretch)
    lows: Vec<Option<(Vec<u8>, usize, usize)>>,
    metrics: Vec<Option<Metrics>>,
    rec: Option<usize>,
}

pub(crate) struct CmpView {
    rect: (f64, f64, usize),
    counts: [usize; 5],
    tex: Vec<Option<(TextureHandle, usize, usize)>>,
    low_tex: Vec<Option<(TextureHandle, usize, usize)>>,
    metrics: Vec<Option<Metrics>>,
    rec: Option<usize>,
    /// reference frame the result belongs to
    ref_path: PathBuf,
}

/// Region chosen for the comparison: reference frame, (x0, y0, side) in its pixels.
pub(crate) type CmpRect = (PathBuf, f64, f64, usize);

impl App {
    /// Region of the comparison (reference px): the one placed for this reference, else automatic.
    fn cmp_region(&self, rpath: &Path, rf: &FrameInfo) -> (f64, f64, usize) {
        match &self.cmp_rect {
            Some((p, x, y, s)) if p == rpath => (*x, *y, *s),
            _ => {
                let (x, y) = compare::auto_region(rf, compare::REGION);
                (x, y, compare::REGION.min(rf.w).min(rf.h))
            }
        }
    }

    /// Choose the frames of each choice like the real stack (verdicts of that preset, manual
    /// choices kept), then stack all five on the region in the background.
    pub(crate) fn start_compare(&mut self, ctx: &egui::Context) {
        if self.busy() {
            return;
        }
        let Some(r) = self.ref_idx else { return };
        if self.frames[r].info.is_none() {
            return;
        }
        // the verdicts of the five choices are worked out in the background: each is a full
        // evaluation (about 4 s for 1085 frames on 2 cores), and five of them on the UI thread left
        // the window not responding (IC 1805, 1094 frames)
        let infos = self.infos();
        let aligns: Vec<Option<AlignResult>> = self.frames.iter().map(|f| f.align).collect();
        let ths: Vec<Thresholds> = (0..5).map(|k| if k == 0 { self.th.clone() } else { Thresholds::preset(k - 1) }).collect();
        let mosaic = self.mosaic;
        self.job = Job::Compare;
        self.cancel.store(false, Ordering::Relaxed);
        self.progress = 0.0;
        self.status = tr("比較の準備中（5通りの判定）…", "Preparing the comparison (five verdicts)…").into();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let cancel = self.cancel.clone();
        std::thread::spawn(move || {
            // the five at once (one after another they took 25 s for 667 frames on 2 cores)
            use rayon::prelude::*;
            let t0 = std::time::Instant::now();
            let done = std::sync::atomic::AtomicUsize::new(0);
            let out: Vec<Option<Vec<Verdict>>> = ths
                .par_iter()
                .map(|th| {
                    if cancel.load(Ordering::Relaxed) {
                        return None;
                    }
                    let v = evaluate(&infos, &aligns, r, th, mosaic);
                    let k = done.fetch_add(1, Ordering::Relaxed) + 1;
                    let _ = tx.send(Msg::Progress(
                        k as f32 / 5.0 * 0.05,
                        trf!("比較の準備中（判定 {}/5）…", "Preparing the comparison (verdict {}/5)…", k),
                    ));
                    ctx.request_repaint();
                    Some(v)
                })
                .collect();
            fitstack_core::gpu::log(&format!("compare: five verdicts in {:.1}s", t0.elapsed().as_secs_f64()));
            let out: Option<Vec<Vec<Verdict>>> = if cancel.load(Ordering::Relaxed) { None } else { out.into_iter().collect() };
            let _ = tx.send(Msg::CompareVerdicts(out));
            ctx.request_repaint();
        });
    }

    /// The verdicts of the five choices are ready: choose the frames of each like the real stack
    /// (manual choices kept), then stack all five on the region in the background.
    pub(crate) fn compare_verdicts(&mut self, ctx: &egui::Context, vs: Option<Vec<Vec<Verdict>>>) {
        self.job = Job::None;
        // a cancel pressed after the last verdict counts too (the flag was cleared when the
        // comparison started and must not be cleared again before the region stacks)
        let vs = vs.filter(|_| !self.cancel.load(Ordering::Relaxed));
        let Some(vs) = vs.filter(|v| v.len() == 5 && v.iter().all(|x| x.len() == self.frames.len())) else {
            fitstack_core::gpu::log("compare cancelled while preparing");
            self.status = tr("比較を中止しました", "Comparison cancelled").into();
            return;
        };
        let Some(r) = self.ref_idx else { return };
        let Some(rf) = self.frames[r].info.as_deref().cloned() else { return };
        let rpath = self.frames[r].path.clone();
        // the frames of each choice (the current verdicts are put back afterwards)
        let saved_th = self.th.clone();
        let saved_all = self.accept_all;
        let saved: Vec<Verdict> = self.frames.iter().map(|f| f.verdict.clone()).collect();
        let mut jobs = Vec::new();
        for (k, v) in vs.into_iter().enumerate() {
            self.accept_all = k == 0;
            for (f, mut v) in self.frames.iter_mut().zip(v) {
                // "All": as reevaluate() with accept_all (metrics kept, no automatic rejection)
                if k == 0 && f.info.is_some() && f.align.is_some() {
                    v.ok = true;
                    v.reasons.clear();
                }
                f.verdict = v;
            }
            jobs.push(self.stack_job(&rf, true));
        }
        self.th = saved_th;
        self.accept_all = saved_all;
        for (f, v) in self.frames.iter_mut().zip(saved) {
            f.verdict = v;
        }
        let mut counts = [0usize; 5];
        for (c, j) in counts.iter_mut().zip(&jobs) {
            *c = j.frames.len();
        }
        if counts.iter().all(|&c| c == 0) {
            self.status = tr("採用フレームがありません", "No frames are included").into();
            return;
        }
        // region: canvas pixels as in the stack (super-pixel: 2 reference px), side within memory
        let s = if self.debayer == DebayerMode::SuperPixel && jobs.iter().any(|j| j.frames.iter().any(|f| f.cfa.is_some())) { 2.0 } else { 1.0 };
        let (x0, y0, side0) = self.cmp_region(&rpath, &rf);
        let (cx, cy) = (x0 + side0 as f64 / 2.0, y0 + side0 as f64 / 2.0);
        let phys = fitstack_core::sysmem::available().map(|(phys, _)| phys).unwrap_or(3 << 30);
        let budget = (phys / 3).min(3 << 30);
        let all: Vec<StackFrame> = jobs.iter().flat_map(|j| j.frames.iter().cloned()).collect();
        let ref_path = rpath.clone();
        let side = match compare::choose_side(&all, cx, cy, s, budget) {
            Ok(v) => v.min(side0),
            // the smallest region still fits in most of the free memory: go ahead with it
            Err(need) if need <= phys / 10 * 6 => 256.min(side0),
            Err(need) => {
                self.status = trf!(
                    "メモリが足りないため比較できません（約 {:.1} GB 必要、使えるのは {:.1} GB）",
                    "Not enough memory to compare (about {:.1} GB needed, {:.1} GB usable)",
                    need as f64 / 1e9,
                    (phys / 10 * 6) as f64 / 1e9
                );
                return;
            }
        };
        let rect = (cx - side as f64 / 2.0, cy - side as f64 / 2.0, side);
        let (cw, ch, c2r) = compare::region_canvas(rect, s);
        let hot = if self.hot_fix { (*self.hot_map).clone() } else { Vec::new() };
        let (kappa, sigma_clip, debayer, mosaic, choice, flatten) = (self.kappa, self.sigma_clip, self.debayer, self.mosaic, self.cfa_sel.choice(), self.flatten);
        // the five stacks of the region and of the shrunk field on the GPU too, when it stacks
        let gpu = self.use_gpu;
        set_gpu_hook(self.use_gpu, self.unload_ai, &self.cancel);
        let mk_opts = move |cache: Option<Arc<compare::RegionCache>>| StackOpts {
            kappa,
            sigma_clip,
            debayer,
            mosaic,
            hot: hot.clone(),
            ref_bg: rf.chan_bg,
            ref_w: rf.w,
            ref_h: rf.h,
            choice,
            flatten_bg: flatten,
            low_memory: false,
            gpu,
            drizzle: false,
            canvas: Some((cw, ch, c2r)),
            live: None,
            cache,
        };
        let paths: Vec<Vec<PathBuf>> = jobs.iter().map(|j| j.frames.iter().map(|f| f.path.clone()).collect()).collect();
        // background neutralization: from the sky of the whole reference frame (a region full of
        // nebula has no sky of its own); a uniform shift of R and B, so the measures do not change
        let do_levels = self.mosaic;
        let shift: Option<[f32; 3]> = self.neutral_bg.then(|| [rf.chan_bg[1] - rf.chan_bg[0], 0.0, rf.chan_bg[1] - rf.chan_bg[2]]);
        fitstack_core::gpu::log(&format!(
            "compare start: region {:.0},{:.0} side {side} (canvas {cw}x{ch}), frames {counts:?}",
            rect.0, rect.1
        ));
        self.cmp_rect = Some((rpath.clone(), rect.0, rect.1, rect.2));
        self.cmp_ref = Some(rpath);
        self.job = Job::Compare;
        self.progress = 0.0;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let cancel = self.cancel.clone();
        let take = self.unload_ai;
        std::thread::spawn(move || {
            let send = |p: f32, m: String| {
                let _ = tx.send(Msg::Progress(p, m));
                ctx.request_repaint();
            };
            // RAM for the files (kept for all five) taken from idle programs when short
            if take {
                if let Some(m) = crate::vram::take_ram(crate::files_bytes(all.iter().map(|f| f.path.as_path()))) {
                    send(0.0, m);
                }
            }
            let r = (|| -> Result<CmpOut, String> {
                let t0 = std::time::Instant::now();
                let (cache, lowc) = compare::build_cache(&all, &mk_opts(None), cw, ch, c2r, compare::LOW, &|p, m| send(p * 0.5, m.to_string()), &cancel)?;
                fitstack_core::gpu::log(&format!(
                    "compare: {} frames read, {:.0} MB + whole field {:.0} MB, {:.1}s",
                    cache.len(),
                    cache.bytes() as f64 / 1e6,
                    lowc.bytes() as f64 / 1e6,
                    t0.elapsed().as_secs_f64()
                ));
                // the whole field shrunk (background unevenness): same canvas placement as the stack
                let (lw, lh, lc2r) = compare::low_canvas(&all, &mk_opts(None), compare::LOW);
                let low_opts = StackOpts { canvas: Some((lw, lh, lc2r)), cache: Some(Arc::new(lowc)), ..mk_opts(None) };
                let ref_sf: Vec<StackFrame> = all.iter().filter(|f| f.path == ref_path).take(1).cloned().collect();
                drop(all);
                let cache = Arc::new(cache);
                let mut lows: Vec<Option<Arc<StackResult>>> = Vec::new();
                let mut results: Vec<Option<Arc<StackResult>>> = Vec::new();
                for (k, job) in jobs.into_iter().enumerate() {
                    let name = tr(CHOICES[k].0, CHOICES[k].1);
                    if job.frames.is_empty() {
                        results.push(None);
                        continue;
                    }
                    // the same frames as a less strict choice: the same result
                    if let Some(j) = (0..k).find(|&j| paths[j] == paths[k]) {
                        results.push(results[j].clone());
                        lows.push(lows[j].clone());
                        continue;
                    }
                    // levels and local background matching once for both stacks of this choice (the
                    // same frames and inputs: they were solved twice before 0.8.2)
                    let StackJob { mut frames, level_in, anchor, filt, filters, mixed } = job;
                    let prog = |p: f32, m: String| send(0.5 + (k as f32 + p) / 5.0 * 0.48, format!("{name}: {m}"));
                    apply_levels(&mut frames, &level_in, anchor, do_levels, &prog, &cancel)?;
                    drop(level_in);
                    let low_frames = compare::low_frames(&frames, compare::LOW);
                    let low = stack_job_frames(low_frames, filt.clone(), filters.clone(), mixed, low_opts.clone(), false, &|_, _| {}, &cancel)?;
                    lows.push(Some(Arc::new(low)));
                    let mut res = stack_job_frames(frames, filt, filters, mixed, mk_opts(Some(cache.clone())), false, &prog, &cancel)?;
                    if let Some(sh) = shift.filter(|_| res.planes == 3) {
                        let n = res.w * res.h;
                        for (c, d) in sh.iter().enumerate() {
                            res.data[c * n..(c + 1) * n].iter_mut().for_each(|v| *v += d);
                        }
                    }
                    results.push(Some(Arc::new(res)));
                }
                for _ in lows.len()..results.len() {
                    lows.push(None);
                }
                let refs: Vec<Option<&StackResult>> = results.iter().map(|r| r.as_deref()).collect();
                let base = (0..5).max_by_key(|&k| (counts[k], usize::MAX - k)).unwrap_or(0);
                let mut metrics = compare::measure_all(&refs, base);
                // background unevenness of the whole field, against the reference frame alone
                let lrefs: Vec<Option<&StackResult>> = lows.iter().map(|r| r.as_deref()).collect();
                let refonly = if ref_sf.is_empty() { None } else { stack(&compare::low_frames(&ref_sf, compare::LOW), &low_opts, &|_, _| {}, &cancel).ok() };
                let uneven = compare::unevenness(&lrefs, refonly.as_ref());
                for (m, u) in metrics.iter_mut().zip(&uneven) {
                    if let Some(m) = m {
                        m.uneven = *u;
                    }
                }
                let rec = compare::recommend(&metrics);
                let lows = match lrefs.get(base).copied().flatten() {
                    Some(b) => {
                        let stf = stretch::auto_stf(&b.data, b.w * b.h, b.planes, false, 0.22);
                        lrefs.iter().map(|r| r.map(|r| (stretch::to_rgba8(&r.data, r.w, r.h, r.planes, &stf), r.w, r.h))).collect()
                    }
                    None => vec![None; 5],
                };
                // one stretch for all (from the result with the most frames)
                let images = match refs[base] {
                    Some(b) => {
                        let stf = stretch::auto_stf(&b.data, b.w * b.h, b.planes, false, 0.22);
                        refs.iter().map(|r| r.map(|r| (stretch::to_rgba8(&r.data, r.w, r.h, r.planes, &stf), r.w, r.h))).collect()
                    }
                    None => vec![None; 5],
                };
                fitstack_core::gpu::log(&format!("compare done in {:.1}s: {metrics:?}, recommended {rec:?}", t0.elapsed().as_secs_f64()));
                Ok(CmpOut { rect, counts, images, lows, metrics, rec })
            })();
            let _ = tx.send(Msg::CompareDone(Box::new(r)));
            ctx.request_repaint();
        });
    }

    pub(crate) fn compare_done(&mut self, ctx: &egui::Context, r: Result<CmpOut, String>) {
        self.job = Job::None;
        self.progress = 1.0;
        match r {
            Ok(o) => {
                let tex = o
                    .images
                    .into_iter()
                    .enumerate()
                    .map(|(k, im)| {
                        im.map(|(rgba, w, h)| {
                            let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
                            (ctx.load_texture(format!("cmp{k}"), img, egui::TextureOptions::NEAREST), w, h)
                        })
                    })
                    .collect();
                let low_tex = o
                    .lows
                    .into_iter()
                    .enumerate()
                    .map(|(k, im)| {
                        im.map(|(rgba, w, h)| {
                            let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
                            (ctx.load_texture(format!("cmplow{k}"), img, egui::TextureOptions::LINEAR), w, h)
                        })
                    })
                    .collect();
                self.cmp = Some(CmpView {
                    rect: o.rect,
                    counts: o.counts,
                    tex,
                    low_tex,
                    metrics: o.metrics,
                    rec: o.rec,
                    ref_path: self.cmp_ref.clone().unwrap_or_default(),
                });
                self.status = match o.rec {
                    Some(k) => trf!("比較完了：おすすめは「{}」", "Comparison done: recommended \"{}\"", tr(CHOICES[k].0, CHOICES[k].1)),
                    None => tr("比較完了", "Comparison done").into(),
                };
            }
            Err(e) => {
                fitstack_core::gpu::log(&format!("compare ended without a result: {e}"));
                self.status = trf!("比較失敗: {e}", "Comparison failed: {e}");
            }
        }
    }

    /// Use choice `k` (0 = all, 1.. = presets) for the stack.
    fn apply_choice(&mut self, k: usize) {
        if k == 0 {
            self.accept_all = true;
        } else {
            self.accept_all = false;
            self.th = Thresholds::preset(k - 1);
        }
        self.reevaluate();
        self.status = trf!("判定を「{}」にしました", "Strictness set to \"{}\"", tr(CHOICES[k].0, CHOICES[k].1));
    }

    /// The comparison window.
    pub(crate) fn compare_window(&mut self, ctx: &egui::Context) {
        if !self.cmp_open {
            return;
        }
        let mut open = true;
        let mut start = false;
        let mut close = false;
        let mut apply: Option<usize> = None;
        let mut place: Option<Option<(f64, f64)>> = None; // Some(None) = automatic
        let scroll_to = self.cmp_scroll.take();
        let mut drag_dx = 0.0f32;
        let mut next_scroll: Option<f32> = None;
        // the reference's thumbnail: the list makes only those on screen, and lets the others go
        if let Some(r) = self.ref_idx.filter(|&r| r < self.frames.len()) {
            crate::make_thumb(&mut self.frames[r], r, self.individual_stretch, &self.filter_stf, self.thumb_stf, ctx);
        }
        let refd = self.ref_idx.and_then(|r| Some((self.frames[r].path.clone(), self.frames[r].info.clone()?, r)));
        let cur = if self.accept_all { Some(0) } else { self.th.which_preset().map(|p| p + 1) };
        egui::Window::new(tr("判定の厳しさを比較", "Compare strictness"))
            .open(&mut open)
            .resizable(true)
            .default_width(1000.0)
            .default_height(720.0)
            // below the toolbar and the status line, which it would otherwise hide
            .default_pos([16.0, 88.0])
            .show(ctx, |ui| {
                let Some((rpath, rf, ri)) = &refd else {
                    ui.label(tr("フォルダを読み込んで位置合わせしてから使えます", "Open a folder and let it align first"));
                    return;
                };
                ui.horizontal(|ui| {
                    let can = !self.busy() && self.frames.iter().any(|f| f.align.is_some());
                    if ui.add_enabled(can, primary_button(tr("▶ 比較する", "▶ Compare"))).clicked() {
                        start = true;
                    }
                    if self.job == Job::Compare {
                        // the window may cover the toolbar's cancel button and the status line:
                        // both are repeated here while the comparison runs
                        ui.spinner();
                        if ui.button(tr("■ 中止", "■ Cancel")).clicked() {
                            self.cancel.store(true, Ordering::Relaxed);
                        }
                        ui.label(egui::RichText::new(self.status.clone()).color(pal::MUTED));
                    } else {
                        ui.label(
                            egui::RichText::new(tr(
                                "「全部」と4つの厳しさで、下の範囲だけをスタックして比べます。",
                                "Stacks only the region below with \"All\" and the four strictness levels.",
                            ))
                            .color(pal::MUTED),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button(tr("閉じる", "Close")).clicked() {
                            close = true;
                        }
                    });
                });
                ui.add_space(4.0);
                let (x0, y0, side) = self.cmp_region(rpath, rf);
                let v = self.cmp.as_ref().filter(|v| &v.ref_path == rpath);
                let name = |k: usize| tr(CHOICES[k].0, CHOICES[k].1);
                let col = |f: &dyn Fn(&Metrics) -> Option<f32>| -> Vec<Option<f32>> {
                    v.map(|v| v.metrics.iter().map(|m| m.and_then(|m| f(&m))).collect()).unwrap_or_default()
                };
                let snr = col(&|m| Some(m.snr));
                let fw = col(&|m| m.fwhm);
                let con = col(&|m| Some(m.signal));
                let unev = col(&|m| m.uneven);
                let (bs, bf, bc) = (compare::best(&snr, true), compare::best(&fw, false), compare::best(&con, true));
                let bu = compare::best(&unev, false);
                let flat = bu.and_then(|k| unev[k]).unwrap_or(0.0);
                egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        // reference thumbnail with the region; a click moves it
                        let f = &self.frames[*ri];
                        if let Some(tex) = &f.tex {
                            let sc = (200.0 / f.tw.max(1) as f32).min(200.0 / f.th.max(1) as f32);
                            let size = Vec2::new(f.tw as f32 * sc, f.th as f32 * sc);
                            let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
                            ui.painter().image(tex.id(), rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                            let k = size.x / rf.w as f32;
                            let rr = Rect::from_min_size(rect.min + Vec2::new(x0 as f32 * k, y0 as f32 * k), Vec2::splat(side as f32 * k));
                            ui.painter().rect_stroke(rr, 0.0, Stroke::new(2.0, pal::AMBER), StrokeKind::Outside);
                            if let Some(p) = resp.interact_pointer_pos().filter(|_| resp.clicked()) {
                                let c = (p - rect.min) / k;
                                place = Some(Some((c.x as f64, c.y as f64)));
                            }
                            resp.on_hover_text(tr("クリックで比較範囲を移動", "Click to move the region"));
                        }
                        ui.label(egui::RichText::new(trf!("範囲 {}×{} px", "Region {}×{} px", side, side)).small());
                        if ui.small_button(tr("自動で選び直す", "Choose automatically")).clicked() {
                            place = Some(None);
                        }
                        if let Some(v) = v {
                            if v.rect != (x0, y0, side) {
                                ui.label(egui::RichText::new(tr("結果は前の範囲のもの", "Results are for the previous region")).small().color(pal::WARN));
                            }
                        }
                    });
                    ui.add_space(8.0);
                    let Some(v) = v else {
                        ui.label(egui::RichText::new(tr(HELP.0, HELP.1)).small().color(pal::MUTED));
                        return;
                    };
                    // chart: each axis as % of its best
                    let size = Vec2::new(430.0, 210.0);
                    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
                    let p = ui.painter_at(rect);
                    p.rect_filled(rect, 4.0, pal::PANEL);
                    let plot = Rect::from_min_max(rect.min + Vec2::new(44.0, 26.0), rect.max - Vec2::new(12.0, 40.0));
                    let pct = |vals: &[Option<f32>], hi: bool| -> Vec<Option<f32>> {
                        let b = if hi { vals.iter().flatten().fold(f32::MIN, |a, &x| a.max(x)) } else { vals.iter().flatten().fold(f32::MAX, |a, &x| a.min(x)) };
                        vals.iter().map(|x| x.filter(|_| b.is_finite() && b > 0.0).map(|x| if hi { 100.0 * x / b } else { 100.0 * b / x })).collect()
                    };
                    let series = [(pct(&snr, true), pal::SKY, bs, tr("対象÷ノイズ", "Object/noise")), (pct(&fw, false), pal::OK, bf, tr("星の鋭さ", "Star sharpness")), (pct(&con, true), pal::AMBER, bc, tr("コントラスト", "Contrast")), (pct(&unev, false), UNEVEN_COLOR, bu, tr("背景の平坦さ", "Background flatness"))];
                    let lo = series.iter().flat_map(|s| s.0.iter().flatten().copied()).fold(100f32, f32::min);
                    let ymin = ((lo - 5.0) / 10.0).floor().max(0.0) * 10.0;
                    let ymin = ymin.min(90.0);
                    let xp = |k: usize| plot.left() + plot.width() * (k as f32 + 0.5) / 5.0;
                    let yp = |v: f32| plot.bottom() - plot.height() * (v - ymin) / (100.0 - ymin);
                    let font = FontId::proportional(11.0);
                    for t in [ymin, (ymin + 100.0) / 2.0, 100.0] {
                        p.line_segment([Pos2::new(plot.left(), yp(t)), Pos2::new(plot.right(), yp(t))], Stroke::new(1.0, pal::LINE));
                        p.text(Pos2::new(plot.left() - 4.0, yp(t)), Align2::RIGHT_CENTER, format!("{t:.0}%"), font.clone(), pal::MUTED);
                    }
                    for k in 0..5 {
                        let c = if v.rec == Some(k) { pal::AMBER } else { pal::FG2 };
                        p.text(Pos2::new(xp(k), plot.bottom() + 6.0), Align2::CENTER_TOP, format!("{}\n{}", name(k), v.counts[k]), font.clone(), c);
                    }
                    for (vals, c, best, _) in &series {
                        let pts: Vec<Pos2> = (0..5).filter_map(|k| vals[k].map(|y| Pos2::new(xp(k), yp(y)))).collect();
                        if pts.len() > 1 {
                            p.add(egui::Shape::line(pts.clone(), Stroke::new(2.0, *c)));
                        }
                        for k in 0..5 {
                            if let Some(y) = vals[k] {
                                let r = if *best == Some(k) { 5.0 } else { 3.0 };
                                p.circle_filled(Pos2::new(xp(k), yp(y)), r, *c);
                            }
                        }
                    }
                    if let Some(k) = v.rec {
                        p.rect_stroke(Rect::from_center_size(Pos2::new(xp(k), plot.center().y), Vec2::new(plot.width() / 5.0 - 6.0, plot.height() + 8.0)), 4.0, Stroke::new(1.5, pal::AMBER), StrokeKind::Inside);
                    }
                    // legend
                    let mut lx = plot.left();
                    for (_, c, _, label) in &series {
                        p.circle_filled(Pos2::new(lx + 4.0, rect.top() + 12.0), 3.0, *c);
                        let g = p.layout_no_wrap(label.to_string(), font.clone(), pal::FG2);
                        let w = g.size().x;
                        p.galley(Pos2::new(lx + 10.0, rect.top() + 5.0), g, pal::FG2);
                        lx += w + 22.0;
                    }
                    ui.add_space(12.0);
                    // table of the values (click a row to use that choice)
                    ui.vertical(|ui| {
                        egui::Grid::new("cmp_table").striped(true).spacing(Vec2::new(14.0, 4.0)).show(ui, |ui| {
                            ui.label("");
                            ui.label(tr("枚数", "Frames"));
                            ui.label(tr("対象÷ノイズ", "Object/noise"));
                            ui.label(tr("星の鋭さ（FWHM）", "Star sharpness (FWHM)"));
                            ui.label(tr("コントラスト", "Contrast"));
                            ui.label(tr("背景のむら", "Unevenness"));
                            ui.label("");
                            ui.end_row();
                            let bcon = bc.and_then(|k| con[k]).unwrap_or(0.0);
                            for k in 0..5 {
                                let label = if cur == Some(k) { format!("● {}", name(k)) } else { name(k).to_string() };
                                if ui.selectable_label(cur == Some(k), label).on_hover_text(tr("クリックでこの設定にする", "Click to use this setting")).clicked() {
                                    apply = Some(k);
                                }
                                ui.label(v.counts[k].to_string());
                                let mark = |b: Option<usize>| if b == Some(k) { " ★" } else { "" };
                                match v.metrics[k] {
                                    Some(m) => {
                                        ui.label(format!("{:.1}{}", m.snr, mark(bs)));
                                        ui.label(m.fwhm.map(|f| format!("{f:.2} px{}", mark(bf))).unwrap_or("-".into()));
                                        ui.label(if bcon > 0.0 { format!("{:.0}%{}", 100.0 * m.signal / bcon, mark(bc)) } else { format!("{:.2e}", m.signal) });
                                        match m.uneven.filter(|_| flat > 0.0) {
                                            Some(u) => {
                                                let t = format!("{:.1}×{}", u / flat, mark(bu));
                                                if u > compare::UNEVEN_LIMIT * flat {
                                                    ui.label(egui::RichText::new(format!("⚠ {t}")).color(pal::WARN))
                                                        .on_hover_text(tr("背景のむらが大きい（帯・段差）ためおすすめにしない", "Too uneven a background (bands, seams): not recommended"));
                                                } else {
                                                    ui.label(t);
                                                }
                                            }
                                            None => {
                                                ui.label("-");
                                            }
                                        }
                                    }
                                    None => {
                                        ui.label("-");
                                        ui.label("-");
                                        ui.label("-");
                                        ui.label("-");
                                    }
                                }
                                if v.rec == Some(k) {
                                    ui.label(egui::RichText::new(tr("◎ おすすめ", "◎ Recommended")).color(pal::AMBER).strong());
                                } else {
                                    ui.label("");
                                }
                                ui.end_row();
                            }
                        });
                        ui.label(egui::RichText::new(tr("★ 軸ごとの最良　● 今の設定　（クリックでその設定に）", "★ best on that axis   ● current setting   (click to use it)")).small().color(pal::MUTED));
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new(tr(HELP.0, HELP.1)).small().color(pal::MUTED));
                    });
                });
                ui.add_space(6.0);
                let Some(v) = v else { return };
                // the five crops at 100% (one stretch); a click uses that choice
                // labels never wrap (a narrow window scrolls instead), each column as wide as its crop
                // dragging a crop slides the row (a click still picks that choice)
                let mut sa = egui::ScrollArea::both().id_salt("cmp_crops");
                if let Some(x) = scroll_to {
                    sa = sa.horizontal_scroll_offset(x);
                }
                let out = sa.show(ui, |ui| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                    ui.horizontal_top(|ui| {
                        let ppp = ui.ctx().pixels_per_point();
                        for k in 0..5 {
                            ui.vertical(|ui| {
                                if let Some((_, w, _)) = &v.tex[k] {
                                    ui.set_width(*w as f32 / ppp);
                                }
                                let t = format!("{}  {}", name(k), v.counts[k]);
                                let rt = if v.rec == Some(k) { egui::RichText::new(format!("◎ {t}")).color(pal::AMBER).strong() } else { egui::RichText::new(t) };
                                ui.label(rt);
                                match &v.tex[k] {
                                    Some((tex, w, h)) => {
                                        let size = Vec2::new(*w as f32 / ppp, *h as f32 / ppp);
                                        let r = ui.add(egui::Image::new((tex.id(), size)).sense(Sense::click_and_drag()));
                                        if r.dragged() {
                                            drag_dx += r.drag_delta().x;
                                            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                                        } else if r.hovered() {
                                            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                                        }
                                        if r.on_hover_text(tr("クリックでこの設定にする（ドラッグで横に移動）", "Click to use this setting (drag to slide)")).clicked() {
                                            apply = Some(k);
                                        }
                                    }
                                    None => {
                                        ui.label(tr("採用フレームなし", "No frames"));
                                    }
                                }
                                // the whole field, shrunk (what the background unevenness is measured on)
                                if let Some((tex, w, h)) = &v.low_tex[k] {
                                    ui.add_space(4.0);
                                    ui.label(egui::RichText::new(tr("画面全体（縮小）", "Whole field (shrunk)")).small().color(pal::MUTED));
                                    let sc = (LOW_VIEW / *h as f32).min(v.tex[k].as_ref().map_or(f32::MAX, |t| t.1 as f32 / ppp / *w as f32));
                                    let r = ui.add(egui::Image::new((tex.id(), Vec2::new(*w as f32 * sc, *h as f32 * sc))).sense(Sense::click()));
                                    if r.on_hover_text(tr("クリックでこの設定にする", "Click to use this setting")).clicked() {
                                        apply = Some(k);
                                    }
                                }
                            });
                        }
                    });
                });
                if drag_dx != 0.0 {
                    next_scroll = Some((out.state.clamped_offset().x - drag_dx).max(0.0));
                }
                });
            });
        if !open || close {
            self.cmp_open = false;
        }
        if next_scroll.is_some() {
            self.cmp_scroll = next_scroll;
            ctx.request_repaint();
        }
        if let Some(k) = apply {
            self.apply_choice(k);
        }
        if let Some(pl) = place {
            if let Some((rpath, rf, _)) = &refd {
                let side = compare::REGION.min(rf.w).min(rf.h);
                let (x, y) = match pl {
                    Some((cx, cy)) => ((cx - side as f64 / 2.0).clamp(0.0, (rf.w - side) as f64), (cy - side as f64 / 2.0).clamp(0.0, (rf.h - side) as f64)),
                    None => compare::auto_region(rf, compare::REGION),
                };
                self.cmp_rect = Some((rpath.clone(), x, y, side));
            }
        }
        if start {
            self.start_compare(ctx);
        }
    }
}
