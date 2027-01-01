//! Strictness comparison: the frames chosen by each strictness preset (and "all") are stacked on a
//! small region only, from frames read once, and measured on three axes: object / noise, star
//! sharpness (FWHM) and contrast (object minus the sky around it).

use crate::align::Affine;
use crate::trf;
use crate::pipeline::{load_raw, preload, preload_from, DebayerMode, FrameInfo, PreFrame, StackFrame, StackOpts, StackResult};
use std::sync::Arc;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// Side of the compared region, reference pixels (smaller when memory is short).
pub const REGION: usize = 512;
/// Extra image pixels kept around the region in each frame (interpolation, distortion).
const MARGIN: f64 = 48.0;
/// The whole field is also stacked shrunk by this factor, for the background (seams, bands,
/// gradients) that the small region may not contain.
pub const LOW: usize = 16;

/// Frames read once and cut to the region (see `StackOpts::cache`).
pub struct RegionCache {
    map: HashMap<PathBuf, PreFrame>,
}

impl RegionCache {
    pub fn get(&self, p: &Path) -> Option<&PreFrame> {
        self.map.get(p)
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
    pub fn bytes(&self) -> usize {
        self.map.values().map(|p| p.data.len() * 4).sum()
    }
}

/// Canvas of the region: `rect` = (x0, y0, side) in reference pixels; `s` = canvas pixel in
/// reference pixels (super-pixel 2, else 1). Returns (w, h, canvas -> ref).
pub fn region_canvas(rect: (f64, f64, usize), s: f64) -> (usize, usize, Affine) {
    let n = ((rect.2 as f64) / s).round().max(16.0) as usize;
    (n, n, Affine { m: [s, 0.0, rect.0 + (s - 1.0) / 2.0, 0.0, s, rect.1 + (s - 1.0) / 2.0] })
}

/// Read each frame once and keep only the part that falls on the region canvas, and (with `low` >
/// 1) the whole frame shrunk by `low` (second cache).
#[allow(clippy::too_many_arguments)]
pub fn build_cache(
    frames: &[StackFrame],
    o: &StackOpts,
    cw: usize,
    ch: usize,
    c2r: Affine,
    low: usize,
    progress: &(dyn Fn(f32, &str) + Sync),
    cancel: &AtomicBool,
) -> Result<(RegionCache, RegionCache), String> {
    let mut paths: Vec<&StackFrame> = Vec::new();
    for f in frames {
        if !paths.iter().any(|p| p.path == f.path) {
            paths.push(f);
        }
    }
    let n = paths.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    // as many frames at once as the cores allow, each read whole before it is cut: about 5 x 4 bytes
    // per pixel while it is processed, kept within half of the free memory
    let per = frames.iter().map(|f| f.w * f.h).max().unwrap_or(0) as u64 * 20;
    let free = crate::sysmem::available().map(|(phys, _)| phys).unwrap_or(4 << 30);
    let by_mem = (free / 2 / per.max(1)).max(1) as usize;
    let threads = rayon::current_num_threads().min(by_mem).max(1);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
    let out: Vec<Result<(PathBuf, PreFrame, Option<PreFrame>), String>> = pool.install(|| {
        paths
            .par_iter()
            .map(|sf| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(crate::i18n::cancelled());
                }
                let (cut, small) = read_frame(sf, o, cw, ch, c2r, low)?;
                let k = done.fetch_add(1, Ordering::Relaxed) + 1;
                progress(k as f32 / n as f32, &trf!("比較用に読み込み {}/{}", "Reading for the comparison {}/{}", k, n));
                Ok((sf.path.clone(), cut, small))
            })
            .collect()
    });
    let (mut map, mut lowmap) = (HashMap::new(), HashMap::new());
    for r in out {
        let (p, c, l) = r?;
        if let Some(l) = l {
            lowmap.insert(p.clone(), l);
        }
        map.insert(p, c);
    }
    Ok((RegionCache { map }, RegionCache { map: lowmap }))
}

/// The part of the frame held for the region (image pixels x0, y0, x1, y1) for an image of w x h
/// pixels of `s` frame pixels.
fn region_rect(sf: &StackFrame, s: f64, w: usize, h: usize, cw: usize, ch: usize, c2r: Affine) -> (usize, usize, usize, usize) {
    // region corners -> image pixels of this frame (affine; the margin covers distortion)
    let f = Affine::scale_offset(s, (s - 1.0) / 2.0);
    let m = f.inverse().compose(&sf.t.inverse()).compose(&c2r);
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (u, v) in [(0.0, 0.0), (cw as f64, 0.0), (0.0, ch as f64), (cw as f64, ch as f64)] {
        let (x, y) = m.apply(u, v);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    let clampi = |v: f64, hi: usize| -> usize { v.clamp(0.0, hi as f64) as usize };
    // plus this frame's largest distortion shift (frame pixels: generous for super-pixel)
    let mg = MARGIN + sf.dist.as_ref().map_or(0.0, |d| d.max_shift.ceil());
    // at least 2x2 (a frame off the region keeps a corner that no canvas pixel reaches)
    let xa = clampi((x0 - mg).floor(), w - 2);
    let ya = clampi((y0 - mg).floor(), h - 2);
    let xb = clampi((x1 + mg).ceil(), w).max(xa + 2);
    let yb = clampi((y1 + mg).ceil(), h).max(ya + 2);
    (xa, ya, xb, yb)
}

/// One frame for the comparison: the part on the region, and the whole frame shrunk by `low`
/// (when `low` > 1 and the frame is large enough), the same bit for bit as `preload` followed by
/// `PreFrame::cut` and `PreFrame::shrink`. With the bilinear debayer and no flattening the frame is
/// debayered `low` rows at a time and never held whole in colour (100 MB for 2160x3840).
fn read_frame(sf: &StackFrame, o: &StackOpts, cw: usize, ch: usize, c2r: Affine, low: usize) -> Result<(PreFrame, Option<PreFrame>), String> {
    let whole = |pre: PreFrame| -> (PreFrame, Option<PreFrame>) {
        let (xa, ya, xb, yb) = region_rect(sf, pre.s, pre.w, pre.h, cw, ch, c2r);
        let cut = pre.cut(xa, ya, xb, yb);
        let small = (low > 1 && pre.w >= low * 8 && pre.h >= low * 8).then(|| pre.shrink(low));
        (cut, small)
    };
    if o.debayer != DebayerMode::Bilinear || o.flatten_bg {
        return Ok(whole(preload(sf, o)?));
    }
    let (mut img, cfa) = load_raw(&sf.path, o.choice)?;
    let Some(cfa) = sf.cfa.or(cfa).filter(|_| img.planes == 1) else {
        // no debayer: as preload
        return Ok(whole(preload_from(o, img, None)?));
    };
    let (w, h) = (img.w, img.h);
    if !o.hot.is_empty() && w == o.ref_w && h == o.ref_h {
        crate::cfa::fix_pixels(&mut img.data, w, h, Some(cfa), &o.hot);
    }
    let rect = region_rect(sf, 1.0, w, h, cw, ch, c2r);
    Ok(cut_and_shrink(&img.data, w, h, cfa, rect, low))
}

/// The region part (`rect` = x0, y0, x1, y1) and the frame shrunk by `low` of a Bayer frame,
/// debayered `low` rows at a time.
fn cut_and_shrink(raw: &[f32], w: usize, h: usize, cfa: crate::cfa::Cfa, rect: (usize, usize, usize, usize), low: usize) -> (PreFrame, Option<PreFrame>) {
    let (xa, ya, xb, yb) = rect;
    let (cwid, chgt) = (xb - xa, yb - ya);
    let mut cut = vec![0f32; cwid * chgt * 3];
    let small_on = low > 1 && w >= low * 8 && h >= low * 8;
    let d = low.max(1);
    let (sw, sh) = (w / d, h / d);
    let mut small = if small_on { vec![0f32; sw * sh * 3] } else { Vec::new() };
    let inv = 1.0 / (d * d) as f32;
    let mut y = 0;
    while y < h {
        let y1 = (y + d).min(h);
        let need_cut = y1 > ya && y < yb;
        let need_small = small_on && y1 <= sh * d;
        if need_cut || need_small {
            let band = crate::cfa::debayer_bilinear_rows(raw, w, h, cfa, y, y1);
            let m = w * (y1 - y);
            if need_cut {
                for yy in y.max(ya)..y1.min(yb) {
                    for p in 0..3 {
                        let src = &band[p * m + (yy - y) * w + xa..p * m + (yy - y) * w + xb];
                        let at = p * cwid * chgt + (yy - ya) * cwid;
                        cut[at..at + cwid].copy_from_slice(src);
                    }
                }
            }
            if need_small {
                // box mean of d x d pixels, summed as `PreFrame::shrink` does
                let by = y / d;
                for p in 0..3 {
                    let src = &band[p * m..(p + 1) * m];
                    for bx in 0..sw {
                        let mut acc = 0f32;
                        for k in 0..d {
                            let r = k * w + bx * d;
                            acc += src[r..r + d].iter().sum::<f32>();
                        }
                        small[p * sw * sh + by * sw + bx] = acc * inv;
                    }
                }
            }
        }
        y = y1;
    }
    let cut = PreFrame { data: Arc::new(cut), w: cwid, h: chgt, s: 1.0, planes: 3, ox: xa, oy: ya, fw: w, fh: h };
    let small = small_on.then(|| PreFrame { data: Arc::new(small), w: sw, h: sh, s: d as f64, planes: 3, ox: 0, oy: 0, fw: sw, fh: sh });
    (cut, small)
}


/// Canvas of the whole field shrunk by `low` (same placement as the real stack's canvas).
pub fn low_canvas(frames: &[StackFrame], o: &StackOpts, low: usize) -> (usize, usize, Affine) {
    let full = StackOpts { canvas: None, drizzle: false, cache: None, live: None, hot: Vec::new(), ..o.clone() };
    let (cw, ch, c) = crate::pipeline::canvas_for(frames, &full);
    let s = c.m[0];
    let (x0, y0) = (c.m[2] - (s - 1.0) / 2.0, c.m[5] - (s - 1.0) / 2.0);
    let sl = s * low as f64;
    let (w, h) = ((cw as f64 / low as f64).ceil() as usize, (ch as f64 / low as f64).ceil() as usize);
    (w, h, Affine { m: [sl, 0.0, x0 + (sl - 1.0) / 2.0, 0.0, sl, y0 + (sl - 1.0) / 2.0] })
}

/// The frames for the shrunk stack: the valid area of each (stacks have empty borders) is pulled in
/// by `low` frame pixels so that no shrunk pixel mixes the border in.
pub fn low_frames(frames: &[StackFrame], low: usize) -> Vec<StackFrame> {
    frames
        .iter()
        .map(|f| {
            let mut f = f.clone();
            if let Some([x0, y0, x1, y1]) = f.valid {
                let m = low * 2;
                if x1 > x0 + 2 * m && y1 > y0 + 2 * m {
                    f.valid = Some([x0 + m, y0 + m, x1 - m, y1 - m]);
                }
            }
            f
        })
        .collect()
}

/// Background unevenness of each shrunk whole-field stack: what it has that the reference frame
/// alone (`refmap`, shrunk and stacked the same way) does not. The difference cancels the object and
/// the stars; only the offset is removed, and the RMS of the rest is taken over 3x3 tile
/// medians averaged over 5x5 tiles, per colour plane (the worst plane counts): glows, bands, seams at frame edges and patchy
/// residuals. Where the reference is bright (object core, bright stars) is left out. Each result is
/// measured where it and the reference are covered (2 px inside). Smaller is flatter.
/// (Before 0.8.3 a quadratic was removed, the planes were averaged and only the area every result
/// covered counted: a coloured twilight glow over a third of the field came out 1.1x and "All" was
/// recommended.)
pub fn unevenness(results: &[Option<&StackResult>], refmap: Option<&StackResult>) -> Vec<Option<f32>> {
    let none = vec![None; results.len()];
    let Some(rm) = refmap else { return none };
    let (w, h) = (rm.w, rm.h);
    if w < 24 || h < 24 || results.iter().flatten().any(|r| r.w != w || r.h != h) {
        return none;
    }
    let lr = lum(rm);
    // covered, 2 px inside
    let inside = |cov: &[bool]| -> Vec<bool> {
        let mut a = vec![false; w * h];
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                a[y * w + x] = (y - 2..=y + 2).all(|yy| (x - 2..=x + 2).all(|xx| cov[yy * w + xx]));
            }
        }
        a
    };
    let area = inside(&rm.coverage.iter().map(|&n| n > 0).collect::<Vec<_>>());
    // bright in the reference: left out (dilated by 2)
    let mut sky: Vec<f32> = (0..w * h).filter(|&i| area[i] && lr[i].is_finite()).map(|i| lr[i]).collect();
    let med = median(&mut sky);
    let mut dev: Vec<f32> = (0..w * h).filter(|&i| area[i] && lr[i].is_finite()).map(|i| (lr[i] - med).abs()).collect();
    let sig = median(&mut dev) * 1.4826;
    let mut use_ = area.clone();
    for y in 0..h {
        for x in 0..w {
            if lr[y * w + x] > med + 5.0 * sig {
                for yy in y.saturating_sub(2)..(y + 3).min(h) {
                    for xx in x.saturating_sub(2)..(x + 3).min(w) {
                        use_[yy * w + xx] = false;
                    }
                }
            }
        }
    }
    // 3x3 tiles
    results
        .iter()
        .map(|r| {
            let r = (*r)?;
            let mine = inside(&r.coverage.iter().map(|&n| n > 0).collect::<Vec<_>>());
            let n = w * h;
            let mut worst: Option<f32> = None;
            for c in 0..r.planes.min(rm.planes) {
                let l = &r.data[c * n..(c + 1) * n];
                let lr = &rm.data[c * n..(c + 1) * n];
                if let Some(v) = plane_unevenness(l, lr, &use_, &mine, (w, h)) {
                    worst = Some(worst.map_or(v, |x: f32| x.max(v)));
                }
            }
            worst
        })
        .collect()
}

/// RMS of the 3x3 tile medians of `l - lr` after an offset and a tilt are taken out (fitted without
/// the tiles that stand far out), over the pixels in `use_` and `mine`.
fn plane_unevenness(l: &[f32], lr: &[f32], use_: &[bool], mine: &[bool], (w, h): (usize, usize)) -> Option<f32> {
    let (tw, th) = (w / 3, h / 3);
    {
        {
            let mut tv: Vec<(f64, f64, f64)> = Vec::new(); // (u, v, median difference)
            let mut buf = Vec::with_capacity(9);
            let mut grid: Vec<Option<f64>> = vec![None; tw * th];
            for ty in 0..th {
                for tx in 0..tw {
                    buf.clear();
                    for y in ty * 3..ty * 3 + 3 {
                        for x in tx * 3..tx * 3 + 3 {
                            let i = y * w + x;
                            if use_[i] && mine[i] && l[i].is_finite() && lr[i].is_finite() {
                                buf.push(l[i] - lr[i]);
                            }
                        }
                    }
                    if buf.len() >= 6 {
                        grid[ty * tw + tx] = Some(median(&mut buf) as f64);
                    }
                }
            }
            // mean over 5x5 tiles (15 px of the small image): the difference carries the noise of
            // the single reference frame, which hid a glow under it (a twilight glow over half the
            // field came out 1.4x); a glow, a seam or a band wider than a tile stays
            for ty in 0..th {
                for tx in 0..tw {
                    if grid[ty * tw + tx].is_none() {
                        continue;
                    }
                    let (mut s, mut n) = (0f64, 0usize);
                    for yy in ty.saturating_sub(2)..(ty + 3).min(th) {
                        for xx in tx.saturating_sub(2)..(tx + 3).min(tw) {
                            if let Some(v) = grid[yy * tw + xx] {
                                s += v;
                                n += 1;
                            }
                        }
                    }
                    tv.push(((tx as f64 + 0.5) / tw as f64 - 0.5, (ty as f64 + 0.5) / th as f64 - 0.5, s / n as f64));
                }
            }
            if tv.len() < 40 {
                return None;
            }
            // only the offset: each frame's background is matched to the reference's, so a tilt or
            // a curve left in the difference is a glow the frames brought in (taking out a tilt
            // hid a twilight glow over half the field)
            const NB: usize = 1;
            let basis = |_u: f64, _v: f64| [1.0];
            let mut keep = vec![true; tv.len()];
            let mut coef = [0f64; NB];
            for _ in 0..3 {
                let mut a = vec![0f64; NB * NB];
                let mut b = vec![0f64; NB];
                for (t, &k) in tv.iter().zip(&keep) {
                    if !k {
                        continue;
                    }
                    let q = basis(t.0, t.1);
                    for p in 0..NB {
                        for c in 0..NB {
                            a[p * NB + c] += q[p] * q[c];
                        }
                        b[p] += q[p] * t.2;
                    }
                }
                for p in 0..NB {
                    a[p * NB + p] += 1e-18;
                }
                let c = crate::pipeline::cholesky_solve(&mut a, &b, NB)?;
                coef.copy_from_slice(&c);
                // the fit leaves out what stands far out (bands must not bend the sky model);
                // the RMS below still counts everything
                let res: Vec<f64> = tv.iter().map(|t| t.2 - (0..NB).map(|p| coef[p] * basis(t.0, t.1)[p]).sum::<f64>()).collect();
                let mut ad: Vec<f32> = res.iter().map(|x| x.abs() as f32).collect();
                let s = median(&mut ad) as f64 * 1.4826 + 1e-15;
                for (k, x) in keep.iter_mut().zip(&res) {
                    *k = x.abs() < 3.0 * s;
                }
            }
            let rms = (tv.iter().map(|t| (t.2 - (0..NB).map(|p| coef[p] * basis(t.0, t.1)[p]).sum::<f64>()).powi(2)).sum::<f64>() / tv.len() as f64).sqrt();
            Some(rms as f32)
        }
    }
}

/// Region side (reference px) for a comparison centred at (cx, cy): the largest of 512 ... 256 whose
/// cache fits `budget` bytes, counting only the frames that reach the region. `s`: image pixel in
/// reference pixels (super-pixel 2). Err(bytes needed at 256) when not even 256 fits.
pub fn choose_side(frames: &[StackFrame], cx: f64, cy: f64, s: f64, budget: u64) -> Result<usize, u64> {
    let mut need = 0;
    for side in [512usize, 448, 384, 320, 256] {
        let h = side as f64 / 2.0;
        // each file once: `frames` holds the five choices one after another, the cache each frame once
        let n = frames
            .iter()
            .filter(|f| {
                let pts = [(0.0, 0.0), (f.w as f64, 0.0), (0.0, f.h as f64), (f.w as f64, f.h as f64)].map(|(x, y)| f.t.apply(x, y));
                let (x0, x1) = pts.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.0), a.1.max(p.0)));
                let (y0, y1) = pts.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.1), a.1.max(p.1)));
                x1 > cx - h && x0 < cx + h && y1 > cy - h && y0 < cy + h
            })
            .map(|f| &f.path)
            .collect::<std::collections::HashSet<_>>()
            .len() as u64;
        // (the margin of `region_rect`)
        let bend = frames.iter().filter_map(|f| f.dist.as_ref()).map(|d| d.max_shift.ceil()).fold(0.0, f64::max);
        let px = (side as f64 / s + 2.0 * (MARGIN + bend)).powi(2) as u64;
        need = n * px * 3 * 4;
        if need <= budget {
            return Ok(side);
        }
    }
    Err(need)
}

/// Measured values of one stacked region.
#[derive(Clone, Copy, Debug, Default)]
pub struct Metrics {
    /// object minus sky (luminance)
    pub signal: f32,
    /// sky noise (luminance, robust)
    pub noise: f32,
    /// signal / noise
    pub snr: f32,
    /// median FWHM of unsaturated stars (canvas px), None when too few stars
    pub fwhm: Option<f32>,
    pub n_stars: usize,
    /// background unevenness of the whole field (shrunk stack minus the reference alone), None when
    /// not measured
    pub uneven: Option<f32>,
}

/// A choice whose background is more than this many times as uneven as the flattest one is not
/// recommended (bands, seams from frames the stricter choices leave out).
/// 1.5 since 0.8.3: normal sets came out 1.0-1.13x, a twilight glow over half the field 2.3x
/// (with the old measure 1.8x, and "All" was recommended).
pub const UNEVEN_LIMIT: f32 = 1.5;

const BLOCK: usize = 16;

fn lum(r: &StackResult) -> Vec<f32> {
    let n = r.w * r.h;
    (0..n).map(|i| (0..r.planes).map(|c| r.data[c * n + i]).sum::<f32>() / r.planes as f32).collect()
}

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    let k = v.len() / 2;
    v.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    v[k]
}

/// Block medians of `l` without the masked pixels (NaN where a block has too few pixels left).
fn block_medians(l: &[f32], w: usize, h: usize, star: &[bool]) -> (Vec<f32>, usize, usize) {
    let (bw, bh) = (w / BLOCK, h / BLOCK);
    let mut out = vec![f32::NAN; bw * bh];
    for by in 0..bh {
        for bx in 0..bw {
            let mut v = Vec::with_capacity(BLOCK * BLOCK);
            for y in by * BLOCK..(by + 1) * BLOCK {
                for x in bx * BLOCK..(bx + 1) * BLOCK {
                    let i = y * w + x;
                    if !star[i] && l[i].is_finite() {
                        v.push(l[i]);
                    }
                }
            }
            if v.len() >= BLOCK * BLOCK / 3 {
                out[by * bw + bx] = median(&mut v);
            }
        }
    }
    (out, bw, bh)
}

/// Measure every result on the same areas: the sky blocks (darkest fifth), the object blocks
/// (brightest fifth) and the star mask are taken from `base` (the result with the most frames);
/// blocks not covered in every result are left out. Stars: detected at 8 sigma, SNR > 30 and peak
/// below 30% of the brightest (unsaturated), as in the measurements of December 2026.
pub fn measure_all(results: &[Option<&StackResult>], base: usize) -> Vec<Option<Metrics>> {
    let Some(b) = results.get(base).copied().flatten() else {
        return vec![None; results.len()];
    };
    let (w, h) = (b.w, b.h);
    let lb = lum(b);
    // blocks covered by every result
    let (bw, bh) = (w / BLOCK, h / BLOCK);
    let mut covered = vec![true; bw * bh];
    for r in results.iter().flatten() {
        if r.w != w || r.h != h {
            return vec![None; results.len()];
        }
        for by in 0..bh {
            for bx in 0..bw {
                let all = (by * BLOCK..(by + 1) * BLOCK).all(|y| (bx * BLOCK..(bx + 1) * BLOCK).all(|x| r.coverage[y * w + x] > 0));
                covered[by * bw + bx] &= all;
            }
        }
    }
    // star mask: well above the local sky of the base, grown by 2 px
    let none = vec![false; w * h];
    let (bm0, _, _) = block_medians(&lb, w, h, &none);
    let mut d: Vec<f32> = (0..w * h)
        .filter_map(|i| {
            let (x, y) = (i % w, i / w);
            let (bx, by) = ((x / BLOCK).min(bw.saturating_sub(1)), (y / BLOCK).min(bh.saturating_sub(1)));
            let m = *bm0.get(by * bw + bx)?;
            (m.is_finite() && lb[i].is_finite()).then(|| (lb[i] - m).abs())
        })
        .collect();
    let sig0 = median(&mut d) * 1.4826;
    let mut star = vec![false; w * h];
    if sig0.is_finite() && sig0 > 0.0 {
        for y in 0..h {
            for x in 0..w {
                let (bx, by) = ((x / BLOCK).min(bw.saturating_sub(1)), (y / BLOCK).min(bh.saturating_sub(1)));
                let Some(&m) = bm0.get(by * bw + bx) else { continue };
                if lb[y * w + x] > m + 4.0 * sig0 {
                    for yy in y.saturating_sub(2)..(y + 3).min(h) {
                        for xx in x.saturating_sub(2)..(x + 3).min(w) {
                            star[yy * w + xx] = true;
                        }
                    }
                }
            }
        }
    }
    let (bmb, _, _) = block_medians(&lb, w, h, &star);
    let mut order: Vec<usize> = (0..bw * bh).filter(|&k| covered[k] && bmb[k].is_finite()).collect();
    order.sort_by(|&a, &b| bmb[a].total_cmp(&bmb[b]));
    let q = (order.len() / 5).max(1);
    if order.len() < 8 {
        return vec![None; results.len()];
    }
    let sky: Vec<usize> = order[..q].to_vec();
    let obj: Vec<usize> = order[order.len() - q..].to_vec();
    results
        .iter()
        .map(|r| {
            let r = (*r)?;
            let l = lum(r);
            let (bm, _, _) = block_medians(&l, w, h, &star);
            let mut sv: Vec<f32> = sky.iter().map(|&k| bm[k]).filter(|v| v.is_finite()).collect();
            let mut ov: Vec<f32> = obj.iter().map(|&k| bm[k]).filter(|v| v.is_finite()).collect();
            let signal = median(&mut ov) - median(&mut sv);
            // noise: pixel scatter about the block median in the sky blocks, without stars
            let mut dv = Vec::new();
            for &k in &sky {
                let (bx, by) = (k % bw, k / bw);
                let m = bm[k];
                for y in by * BLOCK..(by + 1) * BLOCK {
                    for x in bx * BLOCK..(bx + 1) * BLOCK {
                        let i = y * w + x;
                        if !star[i] && l[i].is_finite() {
                            dv.push((l[i] - m).abs());
                        }
                    }
                }
            }
            let noise = median(&mut dv) * 1.4826;
            let det = crate::stars::detect_stars(&l, w, h, 8.0, 200000);
            let pmax = det.stars.iter().map(|s| s.peak).fold(0f32, f32::max);
            let mut fw: Vec<f32> = det.stars.iter().filter(|s| s.snr > 30.0 && s.peak < 0.3 * pmax).map(|s| s.fwhm).collect();
            let n_stars = fw.len();
            let fwhm = (n_stars >= 5).then(|| median(&mut fw));
            Some(Metrics { signal, noise, snr: if noise > 0.0 { signal / noise } else { 0.0 }, fwhm, n_stars, uneven: None })
        })
        .collect()
}

/// Index of the best value (`higher`: larger is better). Equal values (the same frames chosen by
/// several presets) go to the one nearest to Standard (index 2 of all, low, standard, strict, very
/// strict).
pub fn best(v: &[Option<f32>], higher: bool) -> Option<usize> {
    let mut out: Option<usize> = None;
    for (i, x) in v.iter().enumerate() {
        let Some(x) = *x else { continue };
        if !x.is_finite() {
            continue;
        }
        out = match out {
            None => Some(i),
            Some(j) => {
                let y = v[j].unwrap();
                let better = if higher { x > y } else { x < y };
                let near = x == y && i.abs_diff(2) < j.abs_diff(2);
                Some(if better || near { i } else { j })
            }
        };
    }
    out
}

/// Recommendation among the results, ordered from the least to the most strict: the best
/// object / noise, unless a stricter one has stars (FWHM) or contrast better by >= 5% while its
/// object / noise is at most 10% worse (then the best such one by object / noise). Choices whose
/// background is more than `UNEVEN_LIMIT` times as uneven as the flattest are left out first.
pub fn recommend(m: &[Option<Metrics>]) -> Option<usize> {
    let flat = m.iter().flatten().filter_map(|x| x.uneven).filter(|u| u.is_finite()).fold(f32::MAX, f32::min);
    let m: Vec<Option<Metrics>> = m
        .iter()
        .map(|x| x.filter(|x| flat == f32::MAX || x.uneven.is_none_or(|u| u <= UNEVEN_LIMIT * flat)))
        .collect();
    let m = &m[..];
    let snr: Vec<Option<f32>> = m.iter().map(|x| x.map(|x| x.snr)).collect();
    let base = best(&snr, true)?;
    let b = m[base].unwrap();
    let mut pick = base;
    for (i, x) in m.iter().enumerate().skip(base + 1) {
        let Some(x) = x else { continue };
        let sharper = matches!((x.fwhm, b.fwhm), (Some(a), Some(c)) if a <= c * 0.95);
        let contrast = b.signal > 0.0 && x.signal >= b.signal * 1.05;
        if (sharper || contrast) && x.snr >= b.snr / 1.1 && (pick == base || x.snr > m[pick].unwrap().snr) {
            pick = i;
        }
    }
    Some(pick)
}

/// Default region (x0, y0) in reference pixels: the `side` x `side` square of the reference frame
/// with the widest spread of background levels (object and sky in one view), among the squares that
/// hold the brightest part (the object) in their inner 60%.
pub fn auto_region(info: &FrameInfo, side: usize) -> (f64, f64) {
    let (w, h) = (info.w as f64, info.h as f64);
    let side_f = (side as f64).min(w).min(h);
    let centre = ((w - side_f) / 2.0, (h - side_f) / 2.0);
    let (sw, sh, px) = (info.sw, info.sh, info.small_px);
    if info.lum_small.len() != sw * sh || sw < 8 || sh < 8 || px <= 0.0 {
        return centre;
    }
    // coarse block medians of the small luminance image (blocks of ~side/8 reference px)
    let bs = ((side_f / 8.0 / px).round() as usize).max(2);
    let (gw, gh) = (sw / bs, sh / bs);
    if gw < 8 || gh < 8 {
        return centre;
    }
    let mut g = vec![0f32; gw * gh];
    for by in 0..gh {
        for bx in 0..gw {
            let mut v: Vec<f32> = (by * bs..(by + 1) * bs).flat_map(|y| (bx * bs..(bx + 1) * bs).map(move |x| (x, y))).map(|(x, y)| info.lum_small[y * sw + x]).filter(|v| v.is_finite()).collect();
            g[by * gw + bx] = median(&mut v);
        }
    }
    // window of 8x8 blocks: spread = 85th - 15th percentile; ties go to the centre
    let n = ((side_f / px) / bs as f64).round().clamp(2.0, gw.min(gh) as f64) as usize;
    let top = (0..gw * gh).filter(|&k| g[k].is_finite()).max_by(|&a, &b| g[a].total_cmp(&g[b]));
    let holds = |wx: usize, wy: usize| -> bool {
        let Some(k) = top else { return true };
        let (tx, ty) = ((k % gw) as f64 + 0.5, (k / gw) as f64 + 0.5);
        let (lo, hi) = (0.2 * n as f64, 0.8 * n as f64);
        let (rx, ry) = (tx - wx as f64, ty - wy as f64);
        rx >= lo && rx <= hi && ry >= lo && ry <= hi
    };
    let mut best = (f32::MIN, centre);
    for pass in 0..2 {
    for wy in 0..=gh - n {
        for wx in 0..=gw - n {
            if pass == 0 && !holds(wx, wy) {
                continue;
            }
            let mut v: Vec<f32> = (wy..wy + n).flat_map(|y| (wx..wx + n).map(move |x| (x, y))).map(|(x, y)| g[y * gw + x]).collect();
            v.sort_by(|a, b| a.total_cmp(b));
            let spread = v[v.len() * 85 / 100] - v[v.len() * 15 / 100];
            let x0 = ((wx * bs) as f64 * px).clamp(0.0, w - side_f);
            let y0 = ((wy * bs) as f64 * px).clamp(0.0, h - side_f);
            let off = ((x0 - centre.0).hypot(y0 - centre.1) / w.hypot(h)) as f32;
            let score = spread * (1.0 - 0.2 * off);
            if score > best.0 {
                best = (score, (x0, y0));
            }
        }
    }
        // no square holds the object inside (it is at the frame edge): any square
        if best.0 > f32::MIN {
            break;
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(snr: f32, signal: f32, fwhm: f32) -> Option<Metrics> {
        Some(Metrics { signal, noise: signal / snr, snr, fwhm: Some(fwhm), n_stars: 50, uneven: None })
    }

    #[test]
    fn recommendation_rule() {
        // most frames win on object / noise
        assert_eq!(recommend(&[m(30.0, 1.0, 3.0), m(28.0, 1.0, 3.0), m(24.0, 1.0, 2.95), m(18.0, 1.02, 2.9), None]), Some(0));
        // M 101: very strict has +19% contrast but far more noise
        assert_eq!(recommend(&[m(2.4, 1.0, 3.0), m(2.0, 1.05, 3.0), m(1.5, 1.1, 3.0), m(1.0, 1.15, 3.0), m(0.7, 1.19, 3.0)]), Some(0));
        // stricter: 6% sharper stars, 5% less object / noise -> stricter
        assert_eq!(recommend(&[m(10.0, 1.0, 3.0), m(9.5, 1.0, 2.82), m(8.0, 1.0, 2.6), None, None]), Some(1));
        // a less strict one never replaces the best
        assert_eq!(recommend(&[m(8.0, 2.0, 2.0), m(10.0, 1.0, 3.0)]), Some(1));
        assert_eq!(recommend(&[None, None]), None);
        // the same frames in several presets: the one nearest to standard
        let same = m(10.0, 1.0, 3.0);
        assert_eq!(recommend(&[same, same, same, same, same]), Some(2));
        assert_eq!(recommend(&[same, same, m(9.0, 1.0, 3.0), None, None]), Some(1));
        assert_eq!(best(&[Some(1.0), Some(2.0), Some(2.0), Some(2.0)], true), Some(2));
        assert_eq!(best(&[Some(3.0), Some(2.0), None, Some(2.0)], false), Some(1));
        // M 31 stacked files: "all" and "low" have the best object / noise but bands and seams; of the
        // rest, very strict has 5.6% sharper stars at 5% less object / noise
        let u = |x: Option<Metrics>, v: f32| x.map(|x| Metrics { uneven: Some(v), ..x });
        let all = [u(m(68.5, 6.59, 3.48), 5.5e-5), u(m(60.8, 6.61, 3.47), 3.2e-5), u(m(49.7, 6.51, 3.40), 2.4e-5), u(m(49.7, 6.51, 3.40), 2.4e-5), u(m(47.1, 6.53, 3.21), 1.3e-5)];
        assert_eq!(recommend(&all), Some(4));
        // without the unevenness: all
        let plain: Vec<Option<Metrics>> = all.iter().map(|x| x.map(|x| Metrics { uneven: None, ..x })).collect();
        assert_eq!(recommend(&plain), Some(0));
    }
}

#[cfg(test)]
mod read_tests {
    use super::*;
    use crate::cfa::Cfa;

    #[test]
    fn banded_read_matches_whole_frame() {
        let mut seed = 99u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        for (w, h, low) in [(200, 150, 16), (257, 131, 16), (130, 129, 16), (64, 64, 4), (40, 30, 16)] {
            let raw: Vec<f32> = (0..w * h).map(|_| rnd()).collect();
            for cfa in [Cfa::RGGB, Cfa::GBRG] {
                let full = PreFrame { data: Arc::new(crate::cfa::debayer_bilinear(&raw, w, h, cfa)), w, h, s: 1.0, planes: 3, ox: 0, oy: 0, fw: w, fh: h };
                for rect in [(0, 0, w, h), (3, 5, w / 2, h / 2 + 7), (w - 9, h - 4, w, h), (17, 0, 40, 2)] {
                    let (c, sm) = cut_and_shrink(&raw, w, h, cfa, rect, low);
                    let rc = full.cut(rect.0, rect.1, rect.2, rect.3);
                    assert_eq!((c.w, c.h, c.ox, c.oy, c.fw, c.fh, c.s, c.planes), (rc.w, rc.h, rc.ox, rc.oy, rc.fw, rc.fh, rc.s, rc.planes));
                    assert!(c.data.iter().zip(rc.data.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "cut {w}x{h} {rect:?}");
                    let want = (low > 1 && w >= low * 8 && h >= low * 8).then(|| full.shrink(low));
                    assert_eq!(sm.is_some(), want.is_some());
                    if let (Some(a), Some(b)) = (sm, want) {
                        assert_eq!((a.w, a.h, a.s, a.fw, a.fh), (b.w, b.h, b.s, b.fw, b.fh));
                        assert!(a.data.iter().zip(b.data.iter()).all(|(x, y)| x.to_bits() == y.to_bits()), "shrink {w}x{h}");
                    }
                }
            }
        }
    }
}
