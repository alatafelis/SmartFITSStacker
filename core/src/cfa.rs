//! Bayer CFA handling: debayer, superpixel, hot pixels, per-channel stats.

use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cfa {
    RGGB,
    BGGR,
    GRBG,
    GBRG,
}

impl Cfa {
    pub fn parse(s: &str) -> Option<Cfa> {
        match s.trim().to_ascii_uppercase().as_str() {
            "RGGB" => Some(Cfa::RGGB),
            "BGGR" => Some(Cfa::BGGR),
            "GRBG" => Some(Cfa::GRBG),
            "GBRG" => Some(Cfa::GBRG),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Cfa::RGGB => "RGGB",
            Cfa::BGGR => "BGGR",
            Cfa::GRBG => "GRBG",
            Cfa::GBRG => "GBRG",
        }
    }
    /// 0=R 1=G 2=B for the 2x2 cell position (x&1, y&1)
    #[inline]
    pub fn color(&self, x: usize, y: usize) -> usize {
        let p = ((y & 1) << 1) | (x & 1);
        let pat: [usize; 4] = match self {
            Cfa::RGGB => [0, 1, 1, 2],
            Cfa::BGGR => [2, 1, 1, 0],
            Cfa::GRBG => [1, 0, 2, 1],
            Cfa::GBRG => [1, 2, 0, 1],
        };
        pat[p]
    }
    /// Shift pattern by offsets (XBAYROFF/YBAYROFF)
    pub fn shifted(&self, dx: usize, dy: usize) -> Cfa {
        let all = [Cfa::RGGB, Cfa::BGGR, Cfa::GRBG, Cfa::GBRG];
        for c in all {
            if (0..2).all(|y| (0..2).all(|x| c.color(x, y) == self.color(x + dx, y + dy))) {
                return c;
            }
        }
        *self
    }
}

/// Bilinear demosaic -> 3 planes, same resolution.
///
/// Inner pixels take a fixed path per Bayer site with the additions in the same order as the
/// general neighbour loop (used on the border), so the result is bit for bit the same as before;
/// about 6x faster (it was 0.12 s per 2160x3840 frame on one core, most of the comparison's reading).
pub fn debayer_bilinear(raw: &[f32], w: usize, h: usize, cfa: Cfa) -> Vec<f32> {
    let n = w * h;
    let mut out = vec![0f32; n * 3];
    let (r, rest) = out.split_at_mut(n);
    let (g, b) = rest.split_at_mut(n);
    r.par_chunks_mut(w)
        .zip(g.par_chunks_mut(w))
        .zip(b.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, ((rr, gg), bb))| bilinear_row(raw, w, h, cfa, y, rr, gg, bb));
    out
}

/// Rows `y0..y1` of `debayer_bilinear` (3 planes of `y1 - y0` rows), bit for bit the same.
pub fn debayer_bilinear_rows(raw: &[f32], w: usize, h: usize, cfa: Cfa, y0: usize, y1: usize) -> Vec<f32> {
    let n = w * (y1 - y0);
    let mut out = vec![0f32; n * 3];
    let (r, rest) = out.split_at_mut(n);
    let (g, b) = rest.split_at_mut(n);
    for (k, ((rr, gg), bb)) in r.chunks_mut(w).zip(g.chunks_mut(w)).zip(b.chunks_mut(w)).enumerate() {
        bilinear_row(raw, w, h, cfa, y0 + k, rr, gg, bb);
    }
    out
}

/// One row of the bilinear demosaic.
#[allow(clippy::too_many_arguments)]
fn bilinear_row(raw: &[f32], w: usize, h: usize, cfa: Cfa, y: usize, rr: &mut [f32], gg: &mut [f32], bb: &mut [f32]) {
    let mut put = |x: usize, px: [f32; 3]| {
        rr[x] = px[0];
        gg[x] = px[1];
        bb[x] = px[2];
    };
    if y == 0 || y + 1 >= h || w < 3 {
        for x in 0..w {
            put(x, bilinear_at(raw, w, h, cfa, x, y));
        }
        return;
    }
    put(0, bilinear_at(raw, w, h, cfa, 0, y));
    put(w - 1, bilinear_at(raw, w, h, cfa, w - 1, y));
    let up = &raw[(y - 1) * w..y * w];
    let mid = &raw[y * w..(y + 1) * w];
    let dn = &raw[(y + 1) * w..(y + 2) * w];
    // colours of this row's two sites, and of the sites left/right and above/below them
    let site = [cfa.color(0, y), cfa.color(1, y)];
    let vert = [cfa.color(0, y + 1), cfa.color(1, y + 1)];
    for x in 1..w - 1 {
        let c0 = site[x & 1];
        let mut px = [0f32; 3];
        px[c0] = mid[x];
        if c0 == 1 {
            // green: the row's other colour from left and right, the column's from above and
            // below (the general loop adds left then right, above then below)
            px[site[(x + 1) & 1]] = (0.0 + mid[x - 1] + mid[x + 1]) / 2.0;
            px[vert[x & 1]] = (0.0 + up[x] + dn[x]) / 2.0;
        } else {
            // red or blue: green from the cross (above, left, right, below), the other colour
            // from the diagonals (row above left to right, then row below)
            px[1] = (0.0 + up[x] + mid[x - 1] + mid[x + 1] + dn[x]) / 4.0;
            px[2 - c0] = (0.0 + up[x - 1] + up[x + 1] + dn[x - 1] + dn[x + 1]) / 4.0;
        }
        put(x, px);
    }
}

/// One pixel of the bilinear demosaic through the general neighbour loop (border pixels).
#[inline]
fn bilinear_at(raw: &[f32], w: usize, h: usize, cfa: Cfa, x: usize, y: usize) -> [f32; 3] {
    let mut sum = [0f32; 3];
    let mut cnt = [0u32; 3];
    let c0 = cfa.color(x, y);
    let y0 = y.saturating_sub(1);
    let y1 = (y + 1).min(h - 1);
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(w - 1);
    for yy in y0..=y1 {
        let row = &raw[yy * w..yy * w + w];
        for xx in x0..=x1 {
            let c = cfa.color(xx, yy);
            if c == c0 && (xx != x || yy != y) {
                continue;
            }
            // For green at non-green sites use only the 4-neighbours (cross)
            if c == 1 && c0 != 1 && xx != x && yy != y {
                continue;
            }
            sum[c] += row[xx];
            cnt[c] += 1;
        }
    }
    let v = raw[y * w + x];
    let mut px = [0f32; 3];
    for c in 0..3 {
        px[c] = if c == c0 { v } else if cnt[c] > 0 { sum[c] / cnt[c] as f32 } else { v };
    }
    px
}

#[cfg(test)]
/// The plain version (every pixel through the general neighbour loop): reference for the test.
fn debayer_bilinear_ref(raw: &[f32], w: usize, h: usize, cfa: Cfa) -> Vec<f32> {
    let n = w * h;
    let mut out = vec![0f32; n * 3];
    let (r, rest) = out.split_at_mut(n);
    let (g, b) = rest.split_at_mut(n);
    r.par_chunks_mut(w)
        .zip(g.par_chunks_mut(w))
        .zip(b.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, ((rr, gg), bb))| {
            for x in 0..w {
                let mut sum = [0f32; 3];
                let mut cnt = [0u32; 3];
                let c0 = cfa.color(x, y);
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                for yy in y0..=y1 {
                    let row = &raw[yy * w..yy * w + w];
                    for xx in x0..=x1 {
                        let c = cfa.color(xx, yy);
                        if c == c0 && (xx != x || yy != y) {
                            continue;
                        }
                        // For green at non-green sites use only the 4-neighbours (cross)
                        if c == 1 && c0 != 1 && xx != x && yy != y {
                            continue;
                        }
                        sum[c] += row[xx];
                        cnt[c] += 1;
                    }
                }
                let v = raw[y * w + x];
                let mut px = [0f32; 3];
                for c in 0..3 {
                    px[c] = if c == c0 { v } else if cnt[c] > 0 { sum[c] / cnt[c] as f32 } else { v };
                }
                rr[x] = px[0];
                gg[x] = px[1];
                bb[x] = px[2];
            }
        });
    out
}

/// 2x2 superpixel -> 3 planes at half resolution.
pub fn superpixel(raw: &[f32], w: usize, h: usize, cfa: Cfa) -> (Vec<f32>, usize, usize) {
    let hw = w / 2;
    let hh = h / 2;
    let n = hw * hh;
    if n == 0 {
        return (Vec::new(), hw, hh);
    }
    let mut out = vec![0f32; n * 3];
    let (r, rest) = out.split_at_mut(n);
    let (g, b) = rest.split_at_mut(n);
    r.par_chunks_mut(hw)
        .zip(g.par_chunks_mut(hw))
        .zip(b.par_chunks_mut(hw))
        .enumerate()
        .for_each(|(y, ((rr, gg), bb))| {
            for x in 0..hw {
                let mut s = [0f32; 3];
                let mut c = [0f32; 3];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let xx = 2 * x + dx;
                        let yy = 2 * y + dy;
                        let col = cfa.color(xx, yy);
                        s[col] += raw[yy * w + xx];
                        c[col] += 1.0;
                    }
                }
                rr[x] = s[0] / c[0].max(1.0);
                gg[x] = s[1] / c[1].max(1.0);
                bb[x] = s[2] / c[2].max(1.0);
            }
        });
    (out, hw, hh)
}

/// 2x2 binned average (luminance for CFA or mono).
pub fn bin2(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let hw = w / 2;
    let hh = h / 2;
    if hw * hh == 0 {
        return (Vec::new(), hw, hh);
    }
    let mut out = vec![0f32; hw * hh];
    out.par_chunks_mut(hw).enumerate().for_each(|(y, row)| {
        let a = &src[(2 * y) * w..(2 * y) * w + w];
        let b = &src[(2 * y + 1) * w..(2 * y + 1) * w + w];
        for x in 0..hw {
            row[x] = 0.25 * (a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1]);
        }
    });
    (out, hw, hh)
}

pub fn median_of(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let m = v.len() / 2;
    let (_, x, _) = v.select_nth_unstable_by(m, |a, b| a.total_cmp(b));
    *x
}

/// Robust location / scale (median, 1.4826*MAD) from a subsample.
pub fn robust_stats(it: impl Iterator<Item = f32>) -> (f32, f32) {
    let mut v: Vec<f32> = it.collect();
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let med = median_of(&mut v);
    for x in v.iter_mut() {
        *x = (*x - med).abs();
    }
    let mad = median_of(&mut v);
    (med, mad * 1.4826)
}

/// Per-channel median & sigma of a CFA raw image (subsampled).
pub fn cfa_channel_stats(raw: &[f32], w: usize, h: usize, cfa: Option<Cfa>) -> ([f32; 3], [f32; 3]) {
    let step = ((w * h) / 400_000).max(1);
    let mut med = [0f32; 3];
    let mut sig = [0f32; 3];
    match cfa {
        Some(cfa) => {
            let cells = (w / 2) * (h / 2);
            let cstep = ((cells / 200_000).max(1) as f64).sqrt().ceil() as usize;
            let mut vals: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for cy in (0..h / 2).step_by(cstep) {
                for cx in (0..w / 2).step_by(cstep) {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let x = 2 * cx + dx;
                            let y = 2 * cy + dy;
                            vals[cfa.color(x, y)].push(raw[y * w + x]);
                        }
                    }
                }
            }
            for c in 0..3 {
                let (m, s) = robust_stats(vals[c].drain(..));
                med[c] = m;
                sig[c] = s;
            }
        }
        None => {
            let (m, s) = robust_stats(raw.iter().step_by(step).copied());
            med = [m; 3];
            sig = [s; 3];
        }
    }
    (med, sig)
}

/// Candidate hot pixels in one frame: isolated single-pixel spikes.
pub fn hot_candidates(raw: &[f32], w: usize, h: usize, cfa: Option<Cfa>, med: &[f32; 3], sig: &[f32; 3]) -> Vec<u32> {
    let rows: Vec<Vec<u32>> = (1..h.saturating_sub(1))
        .into_par_iter()
        .map(|y| {
            let mut out = Vec::new();
            for x in 1..w - 1 {
                let c = cfa.map(|p| p.color(x, y)).unwrap_or(0);
                let v = raw[y * w + x];
                let ex = v - med[c];
                if ex <= 8.0 * sig[c].max(1e-6) {
                    continue;
                }
                let mut mx = f32::MIN;
                for dy in [-1i32, 0, 1] {
                    for dx in [-1i32, 0, 1] {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let xx = (x as i32 + dx) as usize;
                        let yy = (y as i32 + dy) as usize;
                        let cc = cfa.map(|p| p.color(xx, yy)).unwrap_or(0);
                        let e = raw[yy * w + xx] - med[cc];
                        if e > mx {
                            mx = e;
                        }
                    }
                }
                if ex > 3.0 * mx.max(0.0) + 3.0 * sig[c] {
                    out.push((y * w + x) as u32);
                }
            }
            out
        })
        .collect();
    rows.into_iter().flatten().collect()
}

/// Replace listed pixels with the mean of same-colour neighbours (distance 2).
pub fn fix_pixels(raw: &mut [f32], w: usize, h: usize, cfa: Option<Cfa>, list: &[u32]) {
    for (i, v) in fixed_pixels(|i| raw[i], w, h, cfa, list) {
        raw[i as usize] = v;
    }
}

/// What `fix_pixels` writes: (position, value), from the values `raw` gives.
pub fn fixed_pixels(raw: impl Fn(usize) -> f32, w: usize, h: usize, cfa: Option<Cfa>, list: &[u32]) -> Vec<(u32, f32)> {
    let step: i32 = if cfa.is_some() { 2 } else { 1 };
    let mut repl = Vec::with_capacity(list.len());
    for &i in list {
        let i = i as usize;
        let x = (i % w) as i32;
        let y = (i / w) as i32;
        let mut s = 0f32;
        let mut n = 0f32;
        for (dx, dy) in [(-step, 0), (step, 0), (0, -step), (0, step)] {
            let xx = x + dx;
            let yy = y + dy;
            if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                s += raw(yy as usize * w + xx as usize);
                n += 1.0;
            }
        }
        repl.push((i as u32, if n > 0.0 { s / n } else { raw(i) }));
    }
    repl
}

#[cfg(test)]
mod debayer_tests {
    use super::*;

    #[test]
    fn fast_debayer_is_bit_identical() {
        // odd and even sizes, every pattern, values with signs and zeros
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 0.3
        };
        for (w, h) in [(1, 1), (2, 2), (3, 3), (5, 4), (64, 37), (37, 64), (128, 96)] {
            let raw: Vec<f32> = (0..w * h).map(|i| if i % 17 == 0 { 0.0 } else { rnd() }).collect();
            for cfa in [Cfa::RGGB, Cfa::BGGR, Cfa::GRBG, Cfa::GBRG] {
                let a = debayer_bilinear(&raw, w, h, cfa);
                let b = debayer_bilinear_ref(&raw, w, h, cfa);
                assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "{w}x{h} {cfa:?}");
                // any band of rows
                for (y0, y1) in [(0, h), (0, 1.min(h)), (h / 3, h - h / 4), (h.saturating_sub(1), h)] {
                    if y1 <= y0 {
                        continue;
                    }
                    let r = debayer_bilinear_rows(&raw, w, h, cfa, y0, y1);
                    let m = w * (y1 - y0);
                    for p in 0..3 {
                        let full = &a[p * w * h + y0 * w..p * w * h + y1 * w];
                        assert!(r[p * m..(p + 1) * m].iter().zip(full).all(|(x, y)| x.to_bits() == y.to_bits()), "rows {y0}..{y1}");
                    }
                }
            }
        }
    }
}
