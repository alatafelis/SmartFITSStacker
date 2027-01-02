//! Bayer drizzle: raw CFA pixels (or mono / RGB plane pixels) are dropped directly onto a
//! finer output grid (scale 2), each into its own colour channel, with a square drop of
//! `PIXFRAC` input pixels. Two passes: robust centre/sigma, then kappa-sigma rejection.

use crate::trf;
use crate::align::Affine;
use crate::cfa;
use crate::pipeline::{load_raw, StackFrame, StackOpts};
use crate::sysmem::try_vec;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

pub const PIXFRAC: f64 = 0.7;

struct Loaded {
    data: Vec<f32>, // planar
    w: usize,
    h: usize,
    planes: usize,
    cfa: Option<cfa::Cfa>,
    fwd: Box<dyn Fn(f64, f64) -> (f64, f64) + Sync + Send>, // frame px -> canvas px
    inv: Box<dyn Fn(f64, f64) -> (f64, f64) + Sync + Send>, // canvas px -> frame px
    weight: f32,
    gain: f32,
    bg: [f32; 3],
    ref_bg: [f32; 3],
    level: [[f32; 7]; 3],
    mask: Option<(f64, f64, f64)>,
    feather: f32,
    bgcorr: Option<std::sync::Arc<crate::pipeline::BgCorr>>,
    /// valid rectangle of a stacked input (frame px, x0 y0 x1 y1): pixels outside carry no data
    valid: Option<[usize; 4]>,
}

fn load(sf: &StackFrame, o: &StackOpts, c2r: &Affine) -> Result<Loaded, String> {
    let (mut img, cfa) = load_raw(&sf.path, o.choice)?;
    let cfa = sf.cfa.or(cfa).filter(|_| img.planes == 1);
    if !o.hot.is_empty() && img.w == o.ref_w && img.h == o.ref_h && (cfa.is_some() || img.planes == 1) {
        cfa::fix_pixels(&mut img.data, img.w, img.h, cfa, &o.hot);
    }
    if o.flatten_bg {
        crate::pipeline::flatten_raw(&mut img.data, img.w, img.h, img.planes, cfa);
    }
    let r2c = c2r.inverse();
    let a = sf.t;
    let ainv = a.inverse();
    let c2r = *c2r;
    let dist = sf.dist.clone().filter(|d| d.w == sf.w && d.h == sf.h && !d.is_identity());
    let (fwd, inv): (Box<dyn Fn(f64, f64) -> (f64, f64) + Sync + Send>, Box<dyn Fn(f64, f64) -> (f64, f64) + Sync + Send>) = match dist {
        Some(d) => {
            let d2 = d.clone();
            (
                Box::new(move |x, y| {
                    let (ux, uy) = d.undistort(x, y);
                    let (rx, ry) = a.apply(ux, uy);
                    r2c.apply(rx, ry)
                }),
                Box::new(move |u, v| {
                    let (rx, ry) = c2r.apply(u, v);
                    let (qx, qy) = ainv.apply(rx, ry);
                    d2.distort(qx, qy)
                }),
            )
        }
        None => {
            let f = r2c.compose(&a);
            let b = ainv.compose(&c2r);
            (Box::new(move |x, y| f.apply(x, y)), Box::new(move |u, v| b.apply(u, v)))
        }
    };
    Ok(Loaded {
        w: img.w,
        h: img.h,
        planes: img.planes,
        data: img.data,
        cfa,
        fwd,
        inv,
        weight: sf.weight.max(1e-6),
        gain: sf.gain,
        bg: sf.chan_bg,
        ref_bg: o.ref_bg,
        level: sf.level,
        mask: sf.mask,
        feather: if o.mosaic { crate::pipeline::FEATHER } else { 0.0 },
        bgcorr: sf.bgcorr.clone(),
        valid: sf.valid,
    })
}

const BAND: usize = 32;

/// Visit every drop of frame `l` that lands in output rows [r0, r1): f(row, col, channel, value,
/// area, feather). The weight is area x feather; coverage counts on the area alone (as the GPU).
fn for_drops<F: FnMut(usize, usize, usize, f32, f32, f32)>(l: &Loaded, cw: usize, r0: usize, r1: usize, out_planes: usize, mut f: F) {
    // raw-pixel bounding box of this band
    let mut bx0 = f64::MAX;
    let mut by0 = f64::MAX;
    let mut bx1 = f64::MIN;
    let mut by1 = f64::MIN;
    // top and bottom edges at 16 steps (with a distortion model the outline in the raw frame is
    // curved, so corners and midpoints alone could miss pixels; the band is only a few rows tall)
    let edge = (0..=16).flat_map(|k| {
        let u = cw as f64 * k as f64 / 16.0;
        [(u, r0 as f64), (u, r1 as f64)]
    });
    for (u, v) in edge {
        let (x, y) = (l.inv)(u, v);
        bx0 = bx0.min(x);
        by0 = by0.min(y);
        bx1 = bx1.max(x);
        by1 = by1.max(y);
    }
    let (vx0, vy0, vx1, vy1) = match l.valid {
        Some([a, b, c, d]) => (a, b, c.min(l.w), d.min(l.h)),
        None => (0, 0, l.w, l.h),
    };
    let x0 = ((bx0 - 3.0).floor().max(0.0) as usize).max(vx0);
    let y0 = ((by0 - 3.0).floor().max(0.0) as usize).max(vy0);
    let x1 = ((bx1 + 3.0).ceil().max(0.0) as usize).min(vx1);
    let y1 = ((by1 + 3.0).ceil().max(0.0) as usize).min(vy1);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    // drop half-size in output pixels (local scale of the mapping)
    let (ax, ay) = (l.fwd)(l.w as f64 / 2.0, l.h as f64 / 2.0);
    let (bx, by) = (l.fwd)(l.w as f64 / 2.0 + 1.0, l.h as f64 / 2.0);
    let scale = (bx - ax).hypot(by - ay);
    let half = 0.5 * PIXFRAC * scale;
    let n = l.w * l.h;
    let (fw, fh) = (l.w as f32, l.h as f32);
    for y in y0..y1 {
        for x in x0..x1 {
            if let Some((mx, my, mr)) = l.mask {
                if (x as f64 - mx).hypot(y as f64 - my) <= mr {
                    continue;
                }
            }
            let (u, v) = (l.fwd)(x as f64, y as f64);
            // output pixel (i,j) covers [i-0.5, i+0.5]
            let ulo = u - half;
            let uhi = u + half;
            let vlo = v - half;
            let vhi = v + half;
            let j0 = (vlo + 0.5).floor().max(r0 as f64) as i64;
            let j1 = (vhi + 0.5).floor().min(r1 as f64 - 1.0) as i64;
            if j1 < j0 {
                continue;
            }
            let i0 = (ulo + 0.5).floor().max(0.0) as i64;
            let i1 = (uhi + 0.5).floor().min(cw as f64 - 1.0) as i64;
            if i1 < i0 {
                continue;
            }
            let fu = x as f32 / fw - 0.5;
            let fv = y as f32 / fh - 0.5;
            let fe = crate::pipeline::feather_w(x as f32, y as f32, fw, fh, l.feather);
            let chans: &[(usize, usize)] = &match l.cfa {
                Some(c) => [(c.color(x, y), 0), (usize::MAX, 0), (usize::MAX, 0)],
                None if l.planes >= 3 => [(0, 0), (1, 1), (2, 2)],
                None => [(0, 0), (usize::MAX, 0), (usize::MAX, 0)],
            };
            for &(oc, src) in chans {
                if oc == usize::MAX {
                    continue;
                }
                let c = oc.min(2);
                let raw = l.data[src * n + y * l.w + x];
                let lv = l.level[c];
                let corr = l.bgcorr.as_ref().map(|g| g.at(c, x as f32, y as f32)).unwrap_or(0.0);
                let val = (raw - l.bg[c]) * l.gain * (1.0 + lv[6]) + l.ref_bg[c] - crate::pipeline::level_at(&lv, fu, fv) - corr;
                let ochan = if out_planes == 1 { 0 } else { c };
                for j in j0..=j1 {
                    let oy = ((j as f64 + 0.5).min(vhi) - (j as f64 - 0.5).max(vlo)).max(0.0);
                    if oy <= 0.0 {
                        continue;
                    }
                    for i in i0..=i1 {
                        let ox = ((i as f64 + 0.5).min(uhi) - (i as f64 - 0.5).max(ulo)).max(0.0);
                        if ox > 0.0 {
                            f(j as usize, i as usize, ochan, val, (ox * oy) as f32, fe);
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn drizzle_region(
    frames: &[&StackFrame],
    o: &StackOpts,
    planes: usize,
    cw: usize,
    ch: usize,
    c2r: Affine,
    progress: &(dyn Fn(f32, &str) + Sync),
    p0: f32,
    p1: f32,
    cancel: &AtomicBool,
    live: Option<(&crate::live::LiveCanvas, usize)>,
) -> Result<(Vec<f32>, Vec<u16>), String> {
    let npx = cw * ch;
    let np = npx * planes;
    let clip = frames.len() >= 3 && o.sigma_clip;
    // pass-1 accumulators (per pixel & channel): sum w v, sum w v^2, sum w, min/max with weights;
    // the statistics (only needed for clipping) are not allocated otherwise
    let stat = |v: f32| if clip { try_vec(np, v) } else { Ok(Vec::new()) };
    let mut sw = try_vec(np, 0f32)?;
    let mut swv = try_vec(np, 0f32)?;
    let mut swv2 = stat(0.0)?;
    let mut vmin = stat(f32::MAX)?;
    let mut wmin = stat(0.0)?;
    let mut vmax = stat(f32::MIN)?;
    let mut wmax = stat(0.0)?;
    let mut cnt = try_vec(npx, 0u16)?;
    // values are accumulated relative to the reference sky level (f32 sums of squares on a
    // pedestal lose the small variance)
    let sh: [f32; 3] = if planes == 1 { [o.ref_bg[0]; 3] } else { o.ref_bg };
    let passes = if clip { 2 } else { 1 };
    let total = (frames.len() * passes) as f32;
    let row_len = cw * planes;

    // live view: the image so far when due (`val` reads the running result)
    let snap = |pass: usize, k: usize, val: &(dyn Fn(usize, usize) -> Option<f32> + Sync)| {
        if let Some((l, y0)) = live {
            // (the last one always: a strip done within the interval stayed black until the end)
            if l.due() || (pass + 1 == passes && k + 1 == frames.len()) {
                l.image(y0, ch, k + 1, frames.len(), pass, passes, val);
            }
        }
    };
    let run = |pass: usize, body: &mut dyn FnMut(&Loaded, usize)| -> Result<(), String> {
        std::thread::scope(|sc| -> Result<(), String> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Loaded, String>>(1);
            sc.spawn(move || {
                for fr in frames {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    if tx.send(load(fr, o, &c2r)).is_err() {
                        break;
                    }
                }
            });
            for (k, l) in rx.into_iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(crate::i18n::cancelled());
                }
                if let Some((lv, _)) = live {
                    lv.frame(&frames[k].path);
                }
                body(&l?, k);
                let done = (pass * frames.len() + k + 1) as f32;
                progress(p0 + (p1 - p0) * done / total, &trf!("ドリズル パス{}/{} : {}/{}", "Drizzle pass {}/{} : {}/{}", pass + 1, passes, k + 1, frames.len()));
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::i18n::cancelled());
            }
            Ok(())
        })
    };

    // ---- pass 1
    if !clip {
        run(0, &mut |l: &Loaded, k: usize| {
            let wt = l.weight;
            sw.par_chunks_mut(row_len * BAND)
                .zip(swv.par_chunks_mut(row_len * BAND))
                .zip(cnt.par_chunks_mut(cw * BAND))
                .enumerate()
                .for_each(|(b, ((a_sw, a_swv), a_cnt))| {
                    let r0 = b * BAND;
                    let r1 = (r0 + BAND).min(ch);
                    for_drops(l, cw, r0, r1, planes, |j, i, c, v, area, fe| {
                        let w = area * fe * wt;
                        let k = (j - r0) * row_len + i * planes + c;
                        a_sw[k] += w;
                        a_swv[k] += w * (v - sh[c]);
                        if area > 0.25 {
                            let ci = (j - r0) * cw + i;
                            a_cnt[ci] = a_cnt[ci].saturating_add(1);
                        }
                    });
                });
            let (sw, swv) = (&sw, &swv);
            snap(0, k, &|i, c| {
                let j = i * planes + c;
                (sw[j] > 0.0).then(|| swv[j] / sw[j] + sh[c])
            });
        })?;
        let had: Vec<bool> = sw.par_iter().map(|&w| w > 0.0).collect();
        let mut out = try_vec(np, 0f32)?;
        out.par_chunks_mut(planes).zip(sw.par_chunks(planes)).zip(swv.par_chunks(planes)).for_each(|((m, w), wv)| {
            for c in 0..m.len() {
                if w[c] > 0.0 {
                    m[c] = wv[c] / w[c] + sh[c];
                }
            }
        });
        drop(sw);
        drop(swv);
        return finish(out, had, cnt, cw, ch, planes);
    }
    run(0, &mut |l: &Loaded, k: usize| {
        let wt = l.weight;
        sw.par_chunks_mut(row_len * BAND)
            .zip(swv.par_chunks_mut(row_len * BAND))
            .zip(swv2.par_chunks_mut(row_len * BAND))
            .zip(vmin.par_chunks_mut(row_len * BAND))
            .zip(wmin.par_chunks_mut(row_len * BAND))
            .zip(vmax.par_chunks_mut(row_len * BAND))
            .zip(wmax.par_chunks_mut(row_len * BAND))
            .zip(cnt.par_chunks_mut(cw * BAND))
            .enumerate()
            .for_each(|(b, (((((((a_sw, a_swv), a_swv2), a_vmin), a_wmin), a_vmax), a_wmax), a_cnt))| {
                let r0 = b * BAND;
                let r1 = (r0 + BAND).min(ch);
                for_drops(l, cw, r0, r1, planes, |j, i, c, v, area, fe| {
                    let v = v - sh[c];
                    let w = area * fe * wt;
                    let k = (j - r0) * row_len + i * planes + c;
                    a_sw[k] += w;
                    a_swv[k] += w * v;
                    a_swv2[k] += w * v * v;
                    if v < a_vmin[k] {
                        a_vmin[k] = v;
                        a_wmin[k] = w;
                    }
                    if v > a_vmax[k] {
                        a_vmax[k] = v;
                        a_wmax[k] = w;
                    }
                    if area > 0.25 {
                        let ci = (j - r0) * cw + i;
                        a_cnt[ci] = a_cnt[ci].saturating_add(1);
                    }
                });
            });
        let (sw, swv) = (&sw, &swv);
        snap(0, k, &|i, c| {
            let j = i * planes + c;
            (sw[j] > 0.0).then(|| swv[j] / sw[j] + sh[c])
        });
    })?;

    let had: Vec<bool> = sw.par_iter().map(|&w| w > 0.0).collect();
    // robust centre (without the extreme drops) and sigma
    let mut mean = try_vec(np, 0f32)?;
    let mut sig = try_vec(np, f32::INFINITY)?;
    mean.par_iter_mut()
        .zip(sig.par_iter_mut())
        .enumerate()
        .for_each(|(k, (m, s))| {
            let (w, wv, wv2) = (sw[k], swv[k], swv2[k]);
            if w <= 0.0 {
                return;
            }
            let full_mean = wv / w;
            let wr = w - wmin[k] - wmax[k];
            if wr > 0.3 * w {
                let c = (wv - wmin[k] * vmin[k] - wmax[k] * vmax[k]) / wr;
                let q = (wv2 - wmin[k] * vmin[k] * vmin[k] - wmax[k] * vmax[k] * vmax[k]) / wr;
                *m = c;
                *s = (q - c * c).max(0.0).sqrt() * 1.3;
            } else {
                *m = full_mean;
                *s = f32::INFINITY;
            }
        });
    drop(vmin);
    drop(vmax);
    drop(wmin);
    drop(wmax);
    drop(swv2);

    let mut out = mean.clone();
    if clip {
        let kap = o.kappa;
        // reuse sw/swv as pass-2 accumulators
        sw.par_iter_mut().for_each(|v| *v = 0.0);
        swv.par_iter_mut().for_each(|v| *v = 0.0);
        let (mean_r, sig_r) = (&mean, &sig);
        run(1, &mut |l: &Loaded, k: usize| {
            let wt = l.weight;
            sw.par_chunks_mut(row_len * BAND).zip(swv.par_chunks_mut(row_len * BAND)).enumerate().for_each(|(b, (a_sw, a_swv))| {
                let r0 = b * BAND;
                let r1 = (r0 + BAND).min(ch);
                for_drops(l, cw, r0, r1, planes, |j, i, c, v, area, fe| {
                    let v = v - sh[c];
                    let gk = j * row_len + i * planes + c;
                    if (v - mean_r[gk]).abs() <= kap * sig_r[gk].max(1e-6) {
                        let lk = (j - r0) * row_len + i * planes + c;
                        a_sw[lk] += area * fe * wt;
                        a_swv[lk] += area * fe * wt * v;
                    }
                });
            });
            let (sw, swv, had) = (&sw, &swv, &had);
            snap(1, k, &|i, c| {
                let j = i * planes + c;
                if sw[j] > 0.0 {
                    Some(swv[j] / sw[j] + sh[c])
                } else {
                    had[j].then(|| mean_r[j] + sh[c])
                }
            });
        })?;
        out.par_iter_mut().zip(sw.par_iter()).zip(swv.par_iter()).for_each(|((m, &w), &wv)| {
            if w > 0.0 {
                *m = wv / w;
            }
        });
    }
    // back to absolute levels
    out.par_chunks_mut(planes).zip(had.par_chunks(planes)).for_each(|(m, h)| {
        for c in 0..m.len() {
            if h[c] {
                m[c] += sh[c];
            }
        }
    });
    finish(out, had, cnt, cw, ch, planes)
}

/// Fill channels that received no drop from their neighbours, zero uncovered pixels, de-interleave.
fn finish(mut out: Vec<f32>, had: Vec<bool>, cnt: Vec<u16>, cw: usize, ch: usize, planes: usize) -> Result<(Vec<f32>, Vec<u16>), String> {
    let npx = cw * ch;
    let np = npx * planes;
    let row_len = cw * planes;
    // fill holes (channels that received no drop, e.g. sparse R/B with few frames) from neighbours
    let mut have = had;
    let mut prev = crate::sysmem::try_vec(out.len(), 0f32)?;
    let mut prev_have = crate::sysmem::try_vec(have.len(), false)?;
    for _ in 0..FILL_ROUNDS {
        prev.copy_from_slice(&out);
        prev_have.copy_from_slice(&have);
        let any = std::sync::atomic::AtomicBool::new(false);
        out.par_chunks_mut(row_len).zip(have.par_chunks_mut(row_len)).enumerate().for_each(|(j, (orow, hrow))| {
            for i in 0..cw {
                for c in 0..planes {
                    let k = i * planes + c;
                    if hrow[k] {
                        continue;
                    }
                    let (mut s, mut n) = (0f32, 0f32);
                    for dj in -1i64..=1 {
                        let jj = j as i64 + dj;
                        if jj < 0 || jj >= ch as i64 {
                            continue;
                        }
                        for di in -1i64..=1 {
                            let ii = i as i64 + di;
                            if ii < 0 || ii >= cw as i64 {
                                continue;
                            }
                            let kk = (jj as usize * cw + ii as usize) * planes + c;
                            if prev_have[kk] {
                                s += prev[kk];
                                n += 1.0;
                            }
                        }
                    }
                    if n > 0.0 {
                        orow[k] = s / n;
                        hrow[k] = true;
                        any.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        });
        if !any.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
    }
    // what is still empty is NaN: filled later over the whole canvas (`fill_gaps`), or 0 outside the frames
    for (pi, &c) in cnt.iter().enumerate() {
        for p in 0..planes {
            let k = pi * planes + p;
            if c == 0 || !have[k] {
                out[k] = f32::NAN;
            }
        }
    }
    // interleaved -> planar
    let mut data = try_vec(np, 0f32)?;
    for c in 0..planes {
        let dst = &mut data[c * npx..(c + 1) * npx];
        dst.par_iter_mut().enumerate().for_each(|(i, d)| *d = out[i * planes + c]);
    }
    Ok((data, cnt))
}

/// Fill holes (values < -1e29 or non-finite) from valid neighbours, a few iterations.
/// Rounds of hole filling (3x3 neighbours each): a hole is filled from at most this many rows away.
pub const FILL_ROUNDS: usize = 4;

/// Extra rows computed above and below each strip of a drizzle stack, so that the hole filling near a
/// strip edge sees the same neighbours as in one piece (no seam); only the inner rows are kept.
pub const STRIP_MARGIN: usize = FILL_ROUNDS;

pub fn fill_holes(out: &mut [f32], cw: usize, ch: usize, planes: usize) -> Result<(), String> {
    fill_holes_in(out, &mut HoleBuf::default(), cw, ch, planes)
}

/// Memory of `fill_holes_in`, kept from strip to strip.
#[derive(Default)]
pub struct HoleBuf {
    /// the values of the round before
    prev: Vec<f32>,
    /// 1 where `prev` has a value
    good: Vec<u8>,
}

/// Empty samples take the mean of the samples with a value around them, `FILL_ROUNDS` times over.
/// Most empty samples of a mosaic lie outside it, with nothing around them: they are passed over by
/// the thousand, and after the first round only the rows beside a sample filled are looked at.
pub fn fill_holes_in(out: &mut [f32], buf: &mut HoleBuf, cw: usize, ch: usize, planes: usize) -> Result<(), String> {
    let row_len = cw * planes;
    let bad = |v: f32| !v.is_finite() || v < -1.0e29;
    if buf.prev.len() < out.len() {
        buf.prev = crate::sysmem::try_vec(out.len(), 0f32)?;
        buf.good = crate::sysmem::try_vec(out.len(), 0u8)?;
    }
    let (prev, good) = (&mut buf.prev[..out.len()], &mut buf.good[..out.len()]);
    // rows that changed in the round before (at first: all)
    let mut changed = vec![true; ch];
    for _ in 0..FILL_ROUNDS {
        let whole: Vec<bool> = prev
            .par_chunks_mut(row_len)
            .zip(good.par_chunks_mut(row_len))
            .zip(out.par_chunks(row_len))
            .zip(&changed)
            .map(|(((p, g), o), &c)| {
                if !c {
                    return false;
                }
                p.copy_from_slice(o);
                let mut all = 1u8;
                for (g, &v) in g.iter_mut().zip(o) {
                    *g = !bad(v) as u8;
                    all &= *g;
                }
                all == 1
            })
            .collect();
        let (prev, good) = (&*prev, &*good);
        let now: Vec<bool> = out
            .par_chunks_mut(row_len)
            .enumerate()
            .map_init(
                || (vec![0u8; row_len], vec![0u8; row_len + 2 * planes]),
                |(todo, near), (j, orow)| {
                    let (r0, r1) = (j.saturating_sub(1), (j + 2).min(ch));
                    if whole[j] || !changed[r0..r1].iter().any(|&c| c) {
                        return false;
                    }
                    // a value in the column of three, then in the nine around
                    near.fill(0);
                    for r in r0..r1 {
                        for (n, g) in near[planes..planes + row_len].iter_mut().zip(&good[r * row_len..(r + 1) * row_len]) {
                            *n |= g;
                        }
                    }
                    for (((t, a), b), c) in todo.iter_mut().zip(&near[..row_len]).zip(&near[planes..]).zip(&near[2 * planes..]) {
                        *t = a | b | c;
                    }
                    for (t, g) in todo.iter_mut().zip(&good[j * row_len..(j + 1) * row_len]) {
                        *t &= 1 - g;
                    }
                    let mut any = false;
                    for (q, part) in todo.chunks(64).enumerate() {
                        if part.iter().fold(0u8, |a, &b| a | b) == 0 {
                            continue;
                        }
                        for k in (q * 64..q * 64 + part.len()).filter(|&k| todo[k] != 0) {
                            let (i, c) = (k / planes, k % planes);
                            let (mut s, mut n) = (0f32, 0f32);
                            for jj in r0..r1 {
                                for ii in i.saturating_sub(1)..(i + 2).min(cw) {
                                    let v = prev[(jj * cw + ii) * planes + c];
                                    if !bad(v) {
                                        s += v;
                                        n += 1.0;
                                    }
                                }
                            }
                            orow[k] = s / n;
                            any = true;
                        }
                    }
                    any
                },
            )
            .collect();
        changed = now;
        if !changed.iter().any(|&c| c) {
            break;
        }
    }
    Ok(())
}

/// Fill the gaps a drizzle stack leaves where only a few frames overlap (NaN: no drop of that channel,
/// even after `FILL_ROUNDS`), from their surroundings, inside the footprint of the frames (`quads`:
/// the frame outlines on the canvas, convex). NaN outside every frame becomes 0.
/// Push-pull: halve the image (mean of the valid pixels of each 2x2 block) until no gap is left, then
/// back up level by level, filling only the gaps from the coarser level (bilinear). Measured pixels are
/// never changed; a gap of any size is filled smoothly.
pub fn fill_gaps(data: &mut [f32], cw: usize, ch: usize, planes: usize, quads: &[[(f64, f64); 4]]) {
    let npx = cw * ch;
    if data.par_iter().all(|v| v.is_finite()) {
        return;
    }
    // anything not finite counts as empty
    data.par_iter_mut().for_each(|v| {
        if v.is_infinite() {
            *v = f32::NAN;
        }
    });
    // (1: inside; 2: empty in the plane at hand. One buffer for both: it is 280 MB for 13000 x 21000)
    let mut inside = vec![0u8; npx];
    inside.par_chunks_mut(cw).enumerate().for_each(|(y, row)| {
        let yc = y as f64 + 0.5;
        for q in quads {
            let (mut lo, mut hi) = (f64::MAX, f64::MIN);
            for e in 0..4 {
                let (a, b) = (q[e], q[(e + 1) % 4]);
                if (a.1 <= yc && b.1 > yc) || (b.1 <= yc && a.1 > yc) {
                    let x = a.0 + (yc - a.1) * (b.0 - a.0) / (b.1 - a.1);
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
            }
            if lo < hi {
                let x0 = (lo - 0.5).ceil().max(0.0) as usize;
                let x1 = ((hi - 0.5).floor() + 1.0).clamp(0.0, cw as f64) as usize;
                for v in row.iter_mut().take(x1).skip(x0) {
                    *v = 1;
                }
            }
        }
    });
    for c in 0..planes {
        let p = &mut data[c * npx..(c + 1) * npx];
        // empty outside every frame stays empty (0), whatever push-pull put there
        inside.par_iter_mut().zip(p.par_iter()).for_each(|(i, v)| *i = *i & 1 | (v.is_nan() as u8) << 1);
        if inside.par_iter().any(|&i| i == 3) {
            push_pull(p, cw, ch);
        }
        p.par_iter_mut().zip(inside.par_iter()).for_each(|(v, &i)| {
            if i == 2 || !v.is_finite() {
                *v = 0.0;
            }
        });
    }
    // coverage stays the number of frames that really dropped there: the automatic crop keeps
    // avoiding the thin edges
}

/// Fill the NaN pixels of one plane from coarser versions of itself (see `fill_gaps`).
fn push_pull(p: &mut [f32], w: usize, h: usize) {
    fn down(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
        let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
        let mut d = vec![f32::NAN; nw * nh];
        d.par_chunks_mut(nw).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let (mut s, mut n) = (0f32, 0f32);
                for yy in 2 * y..(2 * y + 2).min(h) {
                    for xx in 2 * x..(2 * x + 2).min(w) {
                        let v = src[yy * w + xx];
                        if !v.is_nan() {
                            s += v;
                            n += 1.0;
                        }
                    }
                }
                if n > 0.0 {
                    *o = s / n;
                }
            }
        });
        (d, nw, nh)
    }
    // fill the NaN of `fine` (fw x fh) from `coarse` (cw x ch), bilinear over the valid coarse pixels
    fn up(fine: &mut [f32], fw: usize, coarse: &[f32], cw: usize, ch: usize) {
        fine.par_chunks_mut(fw).enumerate().for_each(|(y, row)| {
            let v = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (ch - 1) as f32);
            let y0 = v as usize;
            let y1 = (y0 + 1).min(ch - 1);
            let ty = v - y0 as f32;
            for (x, o) in row.iter_mut().enumerate() {
                if !o.is_nan() {
                    continue;
                }
                let u = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (cw - 1) as f32);
                let x0 = u as usize;
                let x1 = (x0 + 1).min(cw - 1);
                let tx = u - x0 as f32;
                let (mut s, mut n) = (0f32, 0f32);
                for (yy, wy) in [(y0, 1.0 - ty), (y1, ty)] {
                    for (xx, wx) in [(x0, 1.0 - tx), (x1, tx)] {
                        let c = coarse[yy * cw + xx];
                        let wgt = wy * wx;
                        if !c.is_nan() && wgt > 0.0 {
                            s += c * wgt;
                            n += wgt;
                        }
                    }
                }
                if n > 0.0 {
                    *o = s / n;
                }
            }
        });
    }
    let mut lv: Vec<(Vec<f32>, usize, usize)> = Vec::new();
    loop {
        let (src, sw, sh) = match lv.last() {
            Some((d, a, b)) => (d.as_slice(), *a, *b),
            None => (&*p, w, h),
        };
        if sw <= 1 && sh <= 1 {
            break;
        }
        let next = down(src, sw, sh);
        let done = !next.0.par_iter().any(|v| v.is_nan());
        lv.push(next);
        if done {
            break;
        }
    }
    for k in (1..lv.len()).rev() {
        let (a, b) = lv.split_at_mut(k);
        let (fine, fw, _) = &mut a[k - 1];
        let (coarse, cw, ch) = &b[0];
        up(fine, *fw, coarse, *cw, *ch);
    }
    if let Some((coarse, cw, ch)) = lv.first() {
        up(p, w, coarse, *cw, *ch);
    }
}
