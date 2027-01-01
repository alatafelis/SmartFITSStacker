//! Display stretch (STF-like auto stretch) and resampling helpers.

use crate::cfa::robust_stats;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct Stf {
    pub c0: [f32; 3],
    pub m: [f32; 3],
}

#[inline]
fn mtf(m: f32, x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)
}

/// Compute auto-stretch parameters. `linked`: same params for all channels.
pub fn auto_stf(data: &[f32], n: usize, planes: usize, linked: bool, target: f32) -> Stf {
    let step = (n / 200_000).max(1);
    let mut st = [(0f32, 0f32); 3];
    for c in 0..planes.min(3) {
        // exact zeros are no data (the empty part of a mosaic, rotated borders): they would put the
        // median at 0 and turn the whole image white
        let ch = &data[c * n..(c + 1) * n];
        st[c] = robust_stats(ch.iter().step_by(step).copied().filter(|&v| v != 0.0));
        if st[c] == (0.0, 0.0) {
            st[c] = robust_stats(ch.iter().step_by(step).copied());
        }
    }
    if planes == 1 {
        st[1] = st[0];
        st[2] = st[0];
    }
    if linked {
        let m = (st[0].0 + st[1].0 + st[2].0) / 3.0;
        let s = (st[0].1 + st[1].1 + st[2].1) / 3.0;
        st = [(m, s); 3];
    }
    let mut c0 = [0f32; 3];
    let mut mm = [0.5f32; 3];
    for c in 0..3 {
        let (med, sig) = st[c];
        let lo = (med - 2.8 * sig).max(0.0);
        let range = (1.0 - lo).max(1e-6);
        let mn = ((med - lo) / range).clamp(1e-6, 1.0);
        c0[c] = lo;
        mm[c] = mtf(target, mn);
    }
    Stf { c0, m: mm }
}

/// Planar f32 -> RGBA8 with stretch.
pub fn to_rgba8(data: &[f32], w: usize, h: usize, planes: usize, stf: &Stf) -> Vec<u8> {
    let mut out = vec![255u8; w * h * 4];
    rows_rgba8(data, w, h, planes, stf, 0, &mut out);
    out
}

/// `to_rgba8` of the rows from `y0` that fill `out` (its alpha bytes are left as they are).
pub fn rows_rgba8(data: &[f32], w: usize, h: usize, planes: usize, stf: &Stf, y0: usize, out: &mut [u8]) {
    let n = w * h;
    let line = |(y, row): (usize, &mut [u8])| {
        for x in 0..w {
            let i = (y0 + y) * w + x;
            for c in 0..3 {
                let p = if planes >= 3 { c } else { 0 };
                let v = data[p * n + i];
                let x01 = ((v - stf.c0[c]) / (1.0 - stf.c0[c]).max(1e-6)).clamp(0.0, 1.0);
                row[x * 4 + c] = (mtf(stf.m[c], x01) * 255.0 + 0.5) as u8;
            }
        }
    };
    if out.len() < 4 << 18 {
        // thumbnails: done on the UI thread while the analysis keeps the thread pool busy, so a
        // parallel loop would wait (0.9 s seen with 1085 frames) for a sub-millisecond job
        out.chunks_mut(4 * w).enumerate().for_each(line);
    } else {
        out.par_chunks_mut(4 * w).enumerate().for_each(line);
    }
}

/// Area-average downsample of planar image so that max(w,h) <= max_dim.
pub fn downsample(data: &[f32], w: usize, h: usize, planes: usize, max_dim: usize) -> (Vec<f32>, usize, usize) {
    let f = (w.max(h) as f64 / max_dim as f64).ceil().max(1.0) as usize;
    if f <= 1 {
        return (data[..w * h * planes].to_vec(), w, h);
    }
    let ow = (w / f).max(1);
    let oh = (h / f).max(1);
    let n = w * h;
    let on = ow * oh;
    let mut out = vec![0f32; on * planes];
    out.par_chunks_mut(ow).enumerate().for_each(|(row_i, row)| {
        let c = row_i / oh;
        let oy = row_i % oh;
        let src = &data[c * n..(c + 1) * n];
        for ox in 0..ow {
            let (mut s, mut k) = (0f32, 0usize);
            for yy in oy * f..(oy * f + f).min(h) {
                for xx in ox * f..(ox * f + f).min(w) {
                    s += src[yy * w + xx];
                    k += 1;
                }
            }
            // blocks are whole except in an image smaller than the factor
            row[ox] = s / k.max(1) as f32;
        }
    });
    (out, ow, oh)
}
