//! Star detection and shape measurement on a luminance image.

use crate::cfa::median_of;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct Star {
    pub x: f64,
    pub y: f64,
    pub flux: f32,
    pub fwhm: f32,
    pub ell: f32, // elongation a/b (>=1)
    pub peak: f32,
    pub snr: f32,
}

pub struct Detection {
    pub stars: Vec<Star>, // sorted by flux desc
    pub n_total: usize,
    pub bg: f32,
    pub noise: f32,
    pub grid: Vec<f32>,
    pub gw: usize,
    pub gh: usize,
    pub tile: usize,
}

/// Background map from tile medians (median-filtered grid), bilinear interpolation.
struct BgMap {
    gw: usize,
    gh: usize,
    tile: usize,
    grid: Vec<f32>,
}

impl BgMap {
    fn build(img: &[f32], w: usize, h: usize, tile: usize) -> (BgMap, f32) {
        let gw = w.div_ceil(tile).max(1);
        let gh = h.div_ceil(tile).max(1);
        let cells: Vec<(f32, f32)> = (0..gw * gh)
            .into_par_iter()
            .map(|ci| {
                let gx = ci % gw;
                let gy = ci / gw;
                let x0 = gx * tile;
                let y0 = gy * tile;
                let x1 = (x0 + tile).min(w);
                let y1 = (y0 + tile).min(h);
                let mut v = Vec::with_capacity(tile * tile);
                for y in y0..y1 {
                    v.extend_from_slice(&img[y * w + x0..y * w + x1]);
                }
                let m = median_of(&mut v);
                for x in v.iter_mut() {
                    *x = (*x - m).abs();
                }
                let mad = median_of(&mut v);
                (m, mad * 1.4826)
            })
            .collect();
        // 3x3 median filter on grid to suppress big stars / nebula
        let mut grid = vec![0f32; gw * gh];
        for gy in 0..gh {
            for gx in 0..gw {
                let mut v = Vec::with_capacity(9);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let x = gx as i32 + dx;
                        let y = gy as i32 + dy;
                        if x >= 0 && y >= 0 && (x as usize) < gw && (y as usize) < gh {
                            v.push(cells[y as usize * gw + x as usize].0);
                        }
                    }
                }
                grid[gy * gw + gx] = median_of(&mut v);
            }
        }
        // cells without data (the empty part of a mosaic or a cropped stack: all one value) have no
        // noise; counting them would pull the noise to 0 and every noise speck would become a star
        let mut sig: Vec<f32> = cells.iter().map(|c| c.1).filter(|&s| s > 0.0).collect();
        let noise = if sig.is_empty() { 0.0 } else { median_of(&mut sig) };
        (BgMap { gw, gh, tile, grid }, noise)
    }

    #[inline]
    fn at(&self, x: usize, y: usize) -> f32 {
        let fx = ((x as f32 + 0.5) / self.tile as f32 - 0.5).clamp(0.0, (self.gw - 1) as f32);
        let fy = ((y as f32 + 0.5) / self.tile as f32 - 0.5).clamp(0.0, (self.gh - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.gw - 1);
        let y1 = (y0 + 1).min(self.gh - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let g = |x: usize, y: usize| self.grid[y * self.gw + x];
        (g(x0, y0) * (1.0 - tx) + g(x1, y0) * tx) * (1.0 - ty) + (g(x0, y1) * (1.0 - tx) + g(x1, y1) * tx) * ty
    }
}

pub fn detect_stars(img: &[f32], w: usize, h: usize, sigma_thresh: f32, max_keep: usize) -> Detection {
    let (bgm, noise) = BgMap::build(img, w, h, 32);
    let noise = noise.max(1e-7);
    let mut gv = bgm.grid.clone();
    let bg_med = median_of(&mut gv);
    let thr = sigma_thresh * noise;
    let r: i32 = 5;

    // background-subtracted image
    let mut sub = vec![0f32; w * h];
    sub.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            row[x] = img[y * w + x] - bgm.at(x, y);
        }
    });

    let peaks: Vec<(usize, usize)> = (r as usize..h.saturating_sub(r as usize))
        .into_par_iter()
        .flat_map_iter(|y| {
            let sub = &sub;
            (r as usize..w.saturating_sub(r as usize)).filter_map(move |x| {
                let v = sub[y * w + x];
                if v < thr {
                    return None;
                }
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let n = sub[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize];
                        // strict for "earlier" neighbours, >= for later -> unique peak on plateaus
                        if (dy < 0 || (dy == 0 && dx < 0)) && n >= v {
                            return None;
                        }
                        if n > v {
                            return None;
                        }
                    }
                }
                Some((x, y))
            })
        })
        .collect();

    let measure = |px: usize, py: usize| -> Option<Star> {
        let mut cx = px as f64;
        let mut cy = py as f64;
        let mut res = None;
        for round in 0..2 {
            let ix = cx.round() as i32;
            let iy = cy.round() as i32;
            if ix < r || iy < r || ix >= w as i32 - r || iy >= h as i32 - r {
                return None;
            }
            let mut peak = 0f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    peak = peak.max(sub[(iy + dy) as usize * w + (ix + dx) as usize]);
                }
            }
            // only pixels well above noise and above 10% of peak (rejects noise wings)
            let thr_px = (0.1 * peak).max(2.0 * noise);
            let (mut s, mut sx, mut sy) = (0f64, 0f64, 0f64);
            let mut npix = 0;
            for dy in -r..=r {
                for dx in -r..=r {
                    let v = sub[(iy + dy) as usize * w + (ix + dx) as usize];
                    if v > thr_px {
                        let wv = v as f64;
                        s += wv;
                        sx += wv * (ix + dx) as f64;
                        sy += wv * (iy + dy) as f64;
                        npix += 1;
                    }
                }
            }
            if s <= 0.0 || npix < 4 {
                return None;
            }
            let mx = sx / s;
            let my = sy / s;
            // the first round only centres the window
            if round == 0 {
                (cx, cy) = (mx, my);
                continue;
            }
            let (mut mxx, mut myy, mut mxy) = (0f64, 0f64, 0f64);
            for dy in -r..=r {
                for dx in -r..=r {
                    let v = sub[(iy + dy) as usize * w + (ix + dx) as usize];
                    if v > thr_px {
                        let wv = v as f64;
                        let ddx = (ix + dx) as f64 - mx;
                        let ddy = (iy + dy) as f64 - my;
                        mxx += wv * ddx * ddx;
                        myy += wv * ddy * ddy;
                        mxy += wv * ddx * ddy;
                    }
                }
            }
            // correct for truncation of a 2D Gaussian at thr_px
            let a = ((peak / thr_px).max(1.01) as f64).ln().min(10f64.ln());
            let corr = 1.0 / (1.0 - a * (-a).exp() / (1.0 - (-a).exp())).max(0.5);
            mxx *= corr / s;
            myy *= corr / s;
            mxy *= corr / s;
            let tr = mxx + myy;
            let det = (mxx - myy).powi(2) + 4.0 * mxy * mxy;
            let l1 = 0.5 * (tr + det.sqrt());
            let l2 = (0.5 * (tr - det.sqrt())).max(1e-6);
            let fwhm = 2.3548 * (0.5 * tr).max(0.0).sqrt();
            let ell = (l1 / l2).sqrt();
            // total flux within window (background subtracted)
            let mut flux = 0f64;
            for dy in -r..=r {
                for dx in -r..=r {
                    flux += sub[(iy + dy) as usize * w + (ix + dx) as usize] as f64;
                }
            }
            let s = flux.max(s);
            res = Some(Star { x: mx, y: my, flux: s as f32, fwhm: fwhm as f32, ell: ell as f32, peak, snr: peak / noise });
        }
        res.filter(|s| s.fwhm > 0.8 && s.fwhm < 2.0 * r as f32 && s.ell < 4.0)
    };

    let mut stars: Vec<Star> = peaks.par_iter().filter_map(|&(x, y)| measure(x, y)).collect();
    stars.sort_by(|a, b| b.flux.total_cmp(&a.flux));
    // dedupe (two peaks converging to same centroid)
    let mut kept: Vec<Star> = Vec::with_capacity(stars.len());
    let cell = 4.0f64;
    let gw = (w as f64 / cell).ceil() as usize + 1;
    let gh = (h as f64 / cell).ceil() as usize + 1;
    let mut occ = vec![false; gw * gh];
    for s in stars {
        let gx = ((s.x / cell) as usize).min(gw - 1);
        let gy = ((s.y / cell) as usize).min(gh - 1);
        let mut dup = false;
        'o: for yy in gy.saturating_sub(1)..=(gy + 1).min(gh - 1) {
            for xx in gx.saturating_sub(1)..=(gx + 1).min(gw - 1) {
                if occ[yy * gw + xx] {
                    dup = true;
                    break 'o;
                }
            }
        }
        if !dup {
            occ[gy * gw + gx] = true;
            kept.push(s);
        }
    }
    let n_total = kept.len();
    kept.truncate(max_keep);
    Detection { stars: kept, n_total, bg: bg_med, noise, grid: bgm.grid, gw: bgm.gw, gh: bgm.gh, tile: bgm.tile }
}

/// Median FWHM / elongation from high-SNR, unsaturated stars.
pub fn shape_stats(stars: &[Star]) -> (f32, f32) {
    if stars.is_empty() {
        return (0.0, 0.0);
    }
    let mut peaks: Vec<f32> = stars.iter().map(|s| s.peak).collect();
    peaks.sort_by(|a, b| b.total_cmp(a));
    let pmax = peaks[0];
    let sel: Vec<&Star> = stars.iter().filter(|s| s.snr >= 20.0 && s.peak < 0.7 * pmax).take(300).collect();
    let sel: Vec<&Star> = if sel.len() >= 5 { sel } else { stars.iter().take(300).collect() };
    let mut f: Vec<f32> = sel.iter().map(|s| s.fwhm).collect();
    let mut e: Vec<f32> = sel.iter().map(|s| s.ell).collect();
    (median_of(&mut f), median_of(&mut e))
}

/// Refine star centroids at full resolution on the raw CFA image using only green pixels
/// (unbiased by star colour). `stars` are in full-resolution coordinates.
pub fn refine_centroids_cfa(raw: &[f32], w: usize, h: usize, cfa: crate::cfa::Cfa, stars: &mut [Star]) {
    stars.par_iter_mut().for_each(|st| {
        let r = ((st.fwhm * 1.6).ceil() as i64).clamp(3, 10);
        let mut cx = st.x;
        let mut cy = st.y;
        for _ in 0..3 {
            let ix = cx.round() as i64;
            let iy = cy.round() as i64;
            let rb = r + 3;
            if ix - rb < 0 || iy - rb < 0 || ix + rb >= w as i64 || iy + rb >= h as i64 {
                return;
            }
            // local background: median of green pixels in the annulus r..r+3
            let mut ring = Vec::with_capacity(64);
            for dy in -rb..=rb {
                for dx in -rb..=rb {
                    let d2 = dx * dx + dy * dy;
                    if d2 > r * r && d2 <= rb * rb {
                        let (x, y) = ((ix + dx) as usize, (iy + dy) as usize);
                        if cfa.color(x, y) == 1 {
                            ring.push(raw[y * w + x]);
                        }
                    }
                }
            }
            if ring.len() < 8 {
                return;
            }
            let bg = crate::cfa::median_of(&mut ring);
            let mut peak = 0f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (x, y) = ((ix + dx) as usize, (iy + dy) as usize);
                    if cfa.color(x, y) == 1 {
                        peak = peak.max(raw[y * w + x] - bg);
                    }
                }
            }
            if peak <= 0.0 {
                return;
            }
            let thr = 0.05 * peak;
            let (mut s, mut sx, mut sy) = (0f64, 0f64, 0f64);
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dy * dy > r * r {
                        continue;
                    }
                    let (x, y) = ((ix + dx) as usize, (iy + dy) as usize);
                    if cfa.color(x, y) != 1 {
                        continue;
                    }
                    let v = raw[y * w + x] - bg - thr;
                    if v > 0.0 {
                        s += v as f64;
                        sx += v as f64 * x as f64;
                        sy += v as f64 * y as f64;
                    }
                }
            }
            if s <= 0.0 {
                return;
            }
            let nx = sx / s;
            let ny = sy / s;
            if (nx - st.x).hypot(ny - st.y) > 3.0 {
                return;
            }
            cx = nx;
            cy = ny;
        }
        st.x = cx;
        st.y = cy;
    });
}
