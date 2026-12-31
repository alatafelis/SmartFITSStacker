//! Global adjustment of a mosaic after chain alignment.
//!
//! Frames that do not overlap the reference are aligned through a chain of neighbours, and small
//! rotation/scale errors add up along the chain: two panels can end up several pixels apart where
//! they overlap (doubled stars). Here every overlapping pair of frames is matched directly (offset
//! voting, so that pairs that are off by up to `SEARCH` px still match), and all affines are then
//! adjusted together so that matched stars coincide, with the reference frame held fixed.

use crate::align::{AlignResult, Affine};
use crate::pipeline::FrameInfo;
use rayon::prelude::*;

/// Largest disagreement between two frames that is still found (px).
const SEARCH: f64 = 40.0;
/// Stars per frame used for matching (brightest).
const NSTAR: usize = 500;

struct Pair {
    i: usize, // index into the frame list of the adjustment
    j: usize,
    pts: Vec<((f64, f64), (f64, f64))>, // star in frame i, same star in frame j (frame pixels)
}

fn footprint(t: &Affine, w: usize, h: usize) -> (f64, f64, f64, f64) {
    let c = [(0.0, 0.0), (w as f64, 0.0), (0.0, h as f64), (w as f64, h as f64)].map(|(x, y)| t.apply(x, y));
    let xs = c.map(|p| p.0);
    let ys = c.map(|p| p.1);
    (
        xs.iter().cloned().fold(f64::MAX, f64::min),
        ys.iter().cloned().fold(f64::MAX, f64::min),
        xs.iter().cloned().fold(f64::MIN, f64::max),
        ys.iter().cloned().fold(f64::MIN, f64::max),
    )
}

/// Matched stars of two frames whose current positions on the reference may disagree by up to
/// SEARCH px: vote for the common offset, then take the pairs at that offset.
fn match_pair(a: &[(f64, f64)], ta: &Affine, b: &[(f64, f64)], tb: &Affine) -> Vec<((f64, f64), (f64, f64))> {
    const BIN: f64 = 2.0;
    let nb = (2.0 * SEARCH / BIN) as usize + 1;
    let ma: Vec<(f64, f64)> = a.iter().map(|p| ta.apply(p.0, p.1)).collect();
    let mb: Vec<(f64, f64)> = b.iter().map(|p| tb.apply(p.0, p.1)).collect();
    let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> = std::collections::HashMap::new();
    for (k, p) in mb.iter().enumerate() {
        grid.entry(((p.0 / SEARCH).floor() as i64, (p.1 / SEARCH).floor() as i64)).or_default().push(k);
    }
    let near = |p: (f64, f64)| {
        let (gx, gy) = ((p.0 / SEARCH).floor() as i64, (p.1 / SEARCH).floor() as i64);
        let mut v = Vec::new();
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(l) = grid.get(&(gx + dx, gy + dy)) {
                    v.extend(l.iter().copied());
                }
            }
        }
        v
    };
    let mut hist = vec![0u32; nb * nb];
    for p in &ma {
        for k in near(*p) {
            let (dx, dy) = (mb[k].0 - p.0, mb[k].1 - p.1);
            if dx.abs() <= SEARCH && dy.abs() <= SEARCH {
                let (bx, by) = (((dx + SEARCH) / BIN) as usize, ((dy + SEARCH) / BIN) as usize);
                hist[by.min(nb - 1) * nb + bx.min(nb - 1)] += 1;
            }
        }
    }
    // peak of 3x3 sums
    let (mut best, mut bi) = (0u32, (0usize, 0usize));
    for y in 1..nb - 1 {
        for x in 1..nb - 1 {
            let mut s = 0;
            for yy in y - 1..=y + 1 {
                for xx in x - 1..=x + 1 {
                    s += hist[yy * nb + xx];
                }
            }
            if s > best {
                best = s;
                bi = (x, y);
            }
        }
    }
    if best < 12 {
        return Vec::new();
    }
    let (ox, oy) = (bi.0 as f64 * BIN - SEARCH + BIN / 2.0, bi.1 as f64 * BIN - SEARCH + BIN / 2.0);
    // pairs at that offset (nearest, one-to-one from a's side)
    let mut used = vec![false; mb.len()];
    let mut out = Vec::new();
    for (k, p) in ma.iter().enumerate() {
        let mut bst: Option<(usize, f64)> = None;
        for m in near(*p) {
            let d = (mb[m].0 - p.0 - ox).hypot(mb[m].1 - p.1 - oy);
            if d < 3.0 && bst.is_none_or(|b| d < b.1) {
                bst = Some((m, d));
            }
        }
        if let Some((m, _)) = bst {
            if !used[m] {
                used[m] = true;
                out.push((a[k], b[m]));
            }
        }
    }
    // the offset must be well defined: clearly more pairs than the random coincidences
    let n_rand = (best as f64) / 9.0; // rough level of one bin if all were random
    if out.len() < 12 || (out.len() as f64) < 4.0 * n_rand.sqrt() {
        return Vec::new();
    }
    out
}

/// Least-squares affine taking `src` onto `dst`.
pub(crate) fn fit_affine(src: &[(f64, f64)], dst: &[(f64, f64)]) -> Option<Affine> {
    if src.len() < 6 {
        return None;
    }
    let n = src.len() as f64;
    let (mx, my) = src.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
    let (mu, mv) = dst.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
    let (mut sxx, mut sxy, mut syy, mut sux, mut suy, mut svx, mut svy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (p, q) in src.iter().zip(dst) {
        let (x, y, u, v) = (p.0 - mx, p.1 - my, q.0 - mu, q.1 - mv);
        sxx += x * x;
        sxy += x * y;
        syy += y * y;
        sux += u * x;
        suy += u * y;
        svx += v * x;
        svy += v * y;
    }
    let det = sxx * syy - sxy * sxy;
    if det.abs() < 1e-9 {
        return None;
    }
    let a = (sux * syy - suy * sxy) / det;
    let b = (suy * sxx - sux * sxy) / det;
    let c = (svx * syy - svy * sxy) / det;
    let d = (svy * sxx - svx * sxy) / det;
    Some(Affine { m: [a, b, mu - a * mx - b * my, c, d, mv - c * mx - d * my] })
}

/// Adjust all mosaic affines together (reference fixed). Frames are logged when they move.
/// Overlap partners kept per frame (0: all pairs). Meissa (216 frames, 42 partners each): rms over
/// all 9061 pairs 0.782 px with all, 0.784 with 32, 0.789 with 16 partners.
pub const PARTNERS: usize = 24;

pub fn adjust(frames: &[Option<FrameInfo>], ref_idx: usize, res: &mut [Option<AlignResult>], cancel: &std::sync::atomic::AtomicBool) {
    let t0 = std::time::Instant::now();
    let idx: Vec<usize> = (0..frames.len()).filter(|&i| res[i].is_some() && frames[i].as_ref().is_some_and(|f| f.stars.len() >= 20)).collect();
    let Some(r) = idx.iter().position(|&i| i == ref_idx) else { return };
    if idx.len() < 3 {
        return;
    }
    let stars: Vec<Vec<(f64, f64)>> = idx
        .iter()
        .map(|&i| frames[i].as_ref().unwrap().stars.iter().filter(|s| s.snr >= 8.0).take(NSTAR).map(|s| (s.x, s.y)).collect())
        .collect();
    let mut t: Vec<Affine> = idx.iter().map(|&i| res[i].unwrap().t).collect();
    let fp: Vec<(f64, f64, f64, f64)> = idx
        .iter()
        .enumerate()
        .map(|(k, &i)| {
            let f = frames[i].as_ref().unwrap();
            footprint(&t[k], f.w, f.h)
        })
        .collect();
    // overlapping pairs (bounding boxes overlap by a meaningful area)
    let mut cand = Vec::new();
    for a in 0..idx.len() {
        for b in a + 1..idx.len() {
            let (p, q) = (fp[a], fp[b]);
            let ow = (p.2.min(q.2) - p.0.max(q.0)).max(0.0);
            let oh = (p.3.min(q.3) - p.1.max(q.1)).max(0.0);
            let area = ((p.2 - p.0) * (p.3 - p.1)).min((q.2 - q.0) * (q.3 - q.1));
            if ow * oh > 0.03 * area {
                cand.push((a, b, ow * oh / area));
            }
        }
    }
    // With many frames of one field nearly every frame overlaps every other (879 frames: 386k
    // pairs). Each frame keeps a sample of its partners spread over the whole range of overlap,
    // so the links between panels (small overlaps) stay; a frame's affine is then still fixed by
    // hundreds of stars.
    let all_cand: Vec<(usize, usize)> = if std::env::var("MOSAICEVAL").is_ok() { cand.iter().map(|&(a, b, _)| (a, b)).collect() } else { Vec::new() };
    let t_init = t.clone();
    // 0 = all; otherwise at least 2 (the spread over the overlap range divides by cap - 1)
    let cap: usize = std::env::var("MOSAICCAP").ok().and_then(|v| v.parse().ok()).map(|c: usize| if c == 0 { 0 } else { c.max(2) }).unwrap_or(PARTNERS);
    let cand: Vec<(usize, usize)> = if cap == 0 {
        cand.into_iter().map(|(a, b, _)| (a, b)).collect()
    } else {
        let mut per: Vec<Vec<(f64, usize)>> = vec![Vec::new(); idx.len()];
        for &(a, b, f) in &cand {
            per[a].push((f, b));
            per[b].push((f, a));
        }
        let mut keep = std::collections::BTreeSet::new();
        for (a, p) in per.iter_mut().enumerate() {
            if p.len() <= cap {
                keep.extend(p.iter().map(|&(_, b)| (a.min(b), a.max(b))));
                continue;
            }
            p.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
            for k in 0..cap {
                let b = p[k * (p.len() - 1) / (cap - 1)].1;
                keep.insert((a.min(b), a.max(b)));
            }
        }
        keep.into_iter().collect()
    };
    let pairs: Vec<Pair> = cand
        .par_iter()
        .filter_map(|&(a, b)| {
            let pts = match_pair(&stars[a], &t[a], &stars[b], &t[b]);
            (!pts.is_empty()).then_some(Pair { i: a, j: b, pts })
        })
        .collect();
    if pairs.is_empty() {
        return;
    }
    let before = pair_rms(&pairs, &t);
    // per frame: its matches as (own point, partner index, partner point)
    let mut links: Vec<Vec<((f64, f64), usize, (f64, f64))>> = vec![Vec::new(); idx.len()];
    for p in &pairs {
        for &(pa, pb) in &p.pts {
            links[p.i].push((pa, p.j, pb));
            links[p.j].push((pb, p.i, pa));
        }
    }
    // Gauss-Seidel: refit each frame's affine onto where its partners put the same stars
    for sweep in 0..300 {
        // cancelled: keep the transforms as they were
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let mut moved = 0.0f64;
        for k in 0..idx.len() {
            if k == r || links[k].len() < 12 {
                continue;
            }
            let (src, dst): (Vec<(f64, f64)>, Vec<(f64, f64)>) = links[k].iter().map(|&(p, j, q)| (p, t[j].apply(q.0, q.1))).unzip();
            // a refit may move and turn a frame a little, never rescale it: a near-degenerate star
            // set must not give a (nearly) singular transform, whose inverse the stacking needs
            if let Some(n) = fit_affine(&src, &dst).filter(|n| (0.9..=1.1).contains(&(n.scale() / t[k].scale()))) {
                let f = frames[idx[k]].as_ref().unwrap();
                let c = (f.w as f64 / 2.0, f.h as f64 / 2.0);
                let (a, b) = (t[k].apply(c.0, c.1), n.apply(c.0, c.1));
                moved = moved.max((a.0 - b.0).hypot(a.1 - b.1));
                t[k] = n;
            }
        }
        if moved < 0.01 && sweep > 3 {
            break;
        }
    }
    let after = pair_rms(&pairs, &t);
    if !all_cand.is_empty() {
        // evaluation: rms over every overlapping pair (matched with the starting transforms)
        let all: Vec<Pair> = all_cand
            .par_iter()
            .filter_map(|&(a, b)| {
                let pts = match_pair(&stars[a], &t_init[a], &stars[b], &t_init[b]);
                (!pts.is_empty()).then_some(Pair { i: a, j: b, pts })
            })
            .collect();
        let mut per: Vec<f64> = all.iter().map(|p| pair_rms(std::slice::from_ref(p), &t)).collect();
        per.sort_by(|a, b| a.total_cmp(b));
        crate::gpu::log(&format!(
            "mosaic eval: all {} pairs rms {:.3} px, worst pair {:.3}, p99 {:.3}",
            all.len(),
            pair_rms(&all, &t),
            per.last().copied().unwrap_or(0.0),
            per.get((per.len() * 99 / 100).min(per.len().saturating_sub(1))).copied().unwrap_or(0.0)
        ));
    }
    crate::gpu::log(&format!("mosaic adjust: {} frames, {} pairs, star rms {:.2} -> {:.2} px, {:.2}s", idx.len(), pairs.len(), before, after, t0.elapsed().as_secs_f64()));
    // keep the result only if it is better
    if after < before {
        for (k, &i) in idx.iter().enumerate() {
            if let Some(a) = res[i].as_mut() {
                a.t = t[k];
            }
        }
    }
}

fn pair_rms(pairs: &[Pair], t: &[Affine]) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for p in pairs {
        for &(a, b) in &p.pts {
            let (x, y) = t[p.i].apply(a.0, a.1);
            let (u, v) = t[p.j].apply(b.0, b.1);
            s += (x - u).powi(2) + (y - v).powi(2);
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { (s / n as f64).sqrt() }
}
