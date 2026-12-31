//! Shared optical distortion model + per-frame affine, refined against a star catalogue
//! built from all frames (leave-one-out), for sub-pixel registration of mosaics.
//!
//! Model: ref = A_k( D(p) ),  D(p) = p + sum_j c_j phi_j(u,v)  (2nd and 3rd order terms only)
//! where p is a full-resolution pixel position in frame k and u,v are normalised to the sensor.

use crate::align::{Affine, AlignResult};
use crate::pipeline::FrameInfo;
use rayon::prelude::*;

pub const NT: usize = 7; // u2 uv v2 u3 u2v uv2 v3

#[derive(Clone, Debug)]
pub struct Distortion {
    pub w: usize,
    pub h: usize,
    pub cx: f64,
    pub cy: f64,
    pub s: f64,
    pub a: [f64; NT], // x correction
    pub b: [f64; NT], // y correction
    inv_x: [f64; 10],
    inv_y: [f64; 10],
    /// rms of catalogue residuals before / after (pixels)
    pub rms_before: f64,
    pub rms_after: f64,
    pub max_shift: f64,
}

#[inline]
fn phi(u: f64, v: f64) -> [f64; NT] {
    [u * u, u * v, v * v, u * u * u, u * u * v, u * v * v, v * v * v]
}
#[inline]
fn phi_full(u: f64, v: f64) -> [f64; 10] {
    [1.0, u, v, u * u, u * v, v * v, u * u * u, u * u * v, u * v * v, v * v * v]
}

/// `q = A(p + terms(p))` through exact points of a smooth map over a `w` x `h` sensor: the affine
/// and the 2nd and 3rd order terms.
pub fn expand(map: &dyn Fn(f64, f64) -> Option<(f64, f64)>, w: usize, h: usize) -> Option<(Affine, [f64; NT], [f64; NT])> {
    let d = Distortion::identity(w, h);
    let mut ata = vec![0.0; 100];
    let (mut bx, mut by) = (vec![0.0; 10], vec![0.0; 10]);
    for iy in 0..=12 {
        for ix in 0..=12 {
            let (x, y) = (w as f64 * ix as f64 / 12.0, h as f64 * iy as f64 / 12.0);
            let q = map(x, y)?;
            let f = phi_full((x - d.cx) / d.s, (y - d.cy) / d.s);
            for i in 0..10 {
                for j in 0..10 {
                    ata[i * 10 + j] += f[i] * f[j];
                }
                bx[i] += f[i] * q.0;
                by[i] += f[i] * q.1;
            }
        }
    }
    let (cx, cy) = (solve(ata.clone(), bx, 10)?, solve(ata, by, 10)?);
    let m = [cx[1] / d.s, cx[2] / d.s, 0.0, cy[1] / d.s, cy[2] / d.s, 0.0];
    let t = Affine { m: [m[0], m[1], cx[0] - m[0] * d.cx - m[1] * d.cy, m[3], m[4], cy[0] - m[3] * d.cx - m[4] * d.cy] };
    let det = m[0] * m[4] - m[1] * m[3];
    if !det.is_finite() || det.abs() < 1e-9 {
        return None;
    }
    let (mut a, mut b) = ([0.0; NT], [0.0; NT]);
    for k in 0..NT {
        let (u, v) = (cx[3 + k], cy[3 + k]);
        a[k] = (m[4] * u - m[1] * v) / det;
        b[k] = (m[0] * v - m[3] * u) / det;
    }
    Some((t, a, b))
}

fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    // Gaussian elimination with partial pivoting
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs()))?;
        if a[p * n + c].abs() < 1e-14 {
            return None;
        }
        if p != c {
            for k in 0..n {
                a.swap(c * n + k, p * n + k);
            }
            b.swap(c, p);
        }
        for r in c + 1..n {
            let f = a[r * n + c] / a[c * n + c];
            if f != 0.0 {
                for k in c..n {
                    a[r * n + k] -= f * a[c * n + k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for k in r + 1..n {
            s -= a[r * n + k] * x[k];
        }
        x[r] = s / a[r * n + r];
    }
    Some(x)
}

impl Distortion {
    pub fn identity(w: usize, h: usize) -> Self {
        let mut d = Distortion {
            w,
            h,
            cx: w as f64 / 2.0,
            cy: h as f64 / 2.0,
            s: w.max(h) as f64 / 2.0,
            a: [0.0; NT],
            b: [0.0; NT],
            inv_x: [0.0; 10],
            inv_y: [0.0; 10],
            rms_before: 0.0,
            rms_after: 0.0,
            max_shift: 0.0,
        };
        d.fit_inverse();
        d
    }
    /// A model with these terms; None if it cannot be inverted.
    pub fn with_terms(w: usize, h: usize, a: [f64; NT], b: [f64; NT]) -> Option<Self> {
        let mut d = Distortion { a, b, ..Distortion::identity(w, h) };
        d.max_shift = d.largest_shift();
        d.fit_inverse().then_some(d)
    }
    /// The furthest a pixel of the sensor is moved.
    fn largest_shift(&self) -> f64 {
        let mut mx = 0f64;
        for iy in 0..=10 {
            for ix in 0..=10 {
                let (x, y) = (self.w as f64 * ix as f64 / 10.0, self.h as f64 * iy as f64 / 10.0);
                let (ux, uy) = self.undistort(x, y);
                mx = mx.max((ux - x).hypot(uy - y));
            }
        }
        mx
    }
    /// frame pixel -> undistorted pixel
    #[inline]
    pub fn undistort(&self, x: f64, y: f64) -> (f64, f64) {
        let f = phi((x - self.cx) / self.s, (y - self.cy) / self.s);
        let (mut dx, mut dy) = (0.0, 0.0);
        for j in 0..NT {
            dx += self.a[j] * f[j];
            dy += self.b[j] * f[j];
        }
        (x + dx, y + dy)
    }
    /// undistorted pixel -> frame pixel
    #[inline]
    pub fn distort(&self, x: f64, y: f64) -> (f64, f64) {
        let f = phi_full((x - self.cx) / self.s, (y - self.cy) / self.s);
        let (mut px, mut py) = (0.0, 0.0);
        for j in 0..10 {
            px += self.inv_x[j] * f[j];
            py += self.inv_y[j] * f[j];
        }
        (px, py)
    }
    /// Fit the inverse polynomial; false if the system is singular (the inverse is then unusable:
    /// all zero coefficients would send every pixel to (0, 0)).
    fn fit_inverse(&mut self) -> bool {
        let n = 10;
        let mut ata = vec![0.0; n * n];
        let mut bx = vec![0.0; n];
        let mut by = vec![0.0; n];
        let g = 40;
        for iy in 0..=g {
            for ix in 0..=g {
                let x = -0.05 * self.w as f64 + 1.1 * self.w as f64 * ix as f64 / g as f64;
                let y = -0.05 * self.h as f64 + 1.1 * self.h as f64 * iy as f64 / g as f64;
                let (qx, qy) = self.undistort(x, y);
                let f = phi_full((qx - self.cx) / self.s, (qy - self.cy) / self.s);
                for i in 0..n {
                    for j in 0..n {
                        ata[i * n + j] += f[i] * f[j];
                    }
                    bx[i] += f[i] * x;
                    by[i] += f[i] * y;
                }
            }
        }
        if let (Some(cx), Some(cy)) = (solve(ata.clone(), bx, n), solve(ata, by, n)) {
            self.inv_x.copy_from_slice(&cx);
            self.inv_y.copy_from_slice(&cy);
            true
        } else {
            false
        }
    }
    /// (cx, cy, s, inverse x coeffs, inverse y coeffs) for GPU evaluation of `distort`.
    pub fn inverse_coeffs(&self) -> (f64, f64, f64, [f64; 10], [f64; 10]) {
        (self.cx, self.cy, self.s, self.inv_x, self.inv_y)
    }
    pub fn is_identity(&self) -> bool {
        self.a.iter().chain(self.b.iter()).all(|&c| c == 0.0)
    }
}

struct Entry {
    sx: f64,
    sy: f64,
    n: u32,
    last: usize,
}

fn fit_affine_ls(pairs: &[((f64, f64), (f64, f64))]) -> Option<Affine> {
    if pairs.len() < 3 {
        return None;
    }
    let n = pairs.len() as f64;
    let (mut mx, mut my) = (0.0, 0.0);
    for (p, _) in pairs {
        mx += p.0;
        my += p.1;
    }
    mx /= n;
    my /= n;
    let mut a = vec![0.0; 9];
    let mut bx = vec![0.0; 3];
    let mut by = vec![0.0; 3];
    for (p, q) in pairs {
        let r = [p.0 - mx, p.1 - my, 1.0];
        for i in 0..3 {
            for j in 0..3 {
                a[i * 3 + j] += r[i] * r[j];
            }
            bx[i] += r[i] * q.0;
            by[i] += r[i] * q.1;
        }
    }
    let sx = solve(a.clone(), bx, 3)?;
    let sy = solve(a, by, 3)?;
    Some(Affine { m: [sx[0], sx[1], sx[2], sy[0], sy[1], sy[2]] }.compose(&Affine::translate(-mx, -my)))
}

/// Refine registration of all aligned frames that share the reference geometry.
/// Returns the shared distortion and updated per-frame alignments (t replaced by A_k).
#[inline]
fn poly_eval(d: &([f64; NT], [f64; NT]), f: &[f64; NT]) -> (f64, f64) {
    let (mut x, mut y) = (0.0, 0.0);
    for j in 0..NT {
        x += d.0[j] * f[j];
        y += d.1[j] * f[j];
    }
    (x, y)
}

#[inline]
fn undist_k(d: &Distortion, delta: &([f64; NT], [f64; NT]), x: f64, y: f64) -> (f64, f64) {
    let (ux, uy) = d.undistort(x, y);
    let f = phi((x - d.cx) / d.s, (y - d.cy) / d.s);
    let (dx, dy) = poly_eval(delta, &f);
    (ux + dx, uy + dy)
}

/// Result of the refinement: shared model, per-frame models (shared + own deviation), alignments.
pub struct Refined {
    pub shared: Distortion,
    pub per_frame: Vec<Option<std::sync::Arc<Distortion>>>,
    pub aligns: Vec<Option<AlignResult>>,
}

pub fn refine(
    frames: &[Option<FrameInfo>],
    aligns: &[Option<AlignResult>],
    ref_idx: usize,
    per_frame: bool,
    progress: &(dyn Fn(f32, &str) + Sync),
) -> Option<Refined> {
    refine_on(frames, aligns, ref_idx, per_frame, None, progress)
}

/// What the star catalogue knows about each frame (see `sky`).
#[derive(Clone, Default)]
pub struct Sky {
    /// place of the frame on the reference plane: affine, and the 2nd and 3rd order terms of the
    /// change between the two projection planes (panels of a mosaic lie on different planes)
    pub start: Vec<Option<(Affine, [f64; NT], [f64; NT])>>,
    /// stars of the frame and their catalogue places on the reference plane
    pub pairs: Vec<Vec<((f64, f64), (f64, f64))>>,
}

/// How much a catalogue star counts against a star seen in other frames.
const SKY_WEIGHT: usize = 2;

/// `refine`, held on the star catalogue where `sky` is given.
pub fn refine_on(
    frames: &[Option<FrameInfo>],
    aligns: &[Option<AlignResult>],
    ref_idx: usize,
    per_frame: bool,
    sky: Option<&Sky>,
    progress: &(dyn Fn(f32, &str) + Sync),
) -> Option<Refined> {
    let rf = frames.get(ref_idx)?.as_ref()?;
    let (w, h) = (rf.w, rf.h);
    let idx: Vec<usize> =
        (0..frames.len()).filter(|&i| aligns[i].is_some() && frames[i].as_ref().map(|f| f.w == w && f.h == h).unwrap_or(false)).collect();
    if idx.len() < 2 {
        return None;
    }
    let mut dist = Distortion::identity(w, h);
    let mut delta: Vec<([f64; NT], [f64; NT])> = vec![([0.0; NT], [0.0; NT]); idx.len()];
    let mut aff: Vec<Affine> = idx.iter().map(|&i| aligns[i].unwrap().t).collect();
    // what the per-frame terms are held to: zero, or the change of plane the catalogue tells
    let mut base = delta.clone();
    if let Some(s) = sky {
        for (k, &i) in idx.iter().enumerate() {
            if let Some((t, x, y)) = s.start[i] {
                aff[k] = t;
                base[k] = (x, y);
            }
        }
        delta = base.clone();
    }
    let mut last_pairs: Vec<Vec<((f64, f64), (f64, f64))>> = Vec::new();
    let tols = [3.0, 2.0, 1.5, 1.2];
    for (round, &tol) in tols.iter().enumerate() {
        progress(round as f32 / tols.len() as f32, &crate::trf!("歪み補正: 星カタログ作成 {}/{}", "Distortion: star catalogue {}/{}", round + 1, tols.len()));
        // ---- catalogue
        let cell = tol;
        let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>, std::hash::BuildHasherDefault<crate::wcs::CellHash>> = Default::default();
        let mut cat: Vec<Entry> = Vec::new();
        // per frame: (star frame pos, mapped pos, entry)
        let mut assign: Vec<Vec<((f64, f64), (f64, f64), usize)>> = vec![Vec::new(); idx.len()];
        let mapped: Vec<Vec<((f64, f64), (f64, f64))>> = idx
            .par_iter()
            .enumerate()
            .map(|(k, &fi)| {
                let stars = frames[fi].as_ref().unwrap().stars.iter().filter(|s| !(s.snr < 8.0));
                stars
                    .map(|s| {
                        let u = undist_k(&dist, &delta[k], s.x, s.y);
                        ((s.x, s.y), aff[k].apply(u.0, u.1))
                    })
                    .collect()
            })
            .collect();
        for (k, stars) in mapped.iter().enumerate() {
            for &(p, (rx, ry)) in stars {
                let gx = (rx / cell).floor() as i64;
                let gy = (ry / cell).floor() as i64;
                let mut best: Option<(usize, f64)> = None;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(v) = grid.get(&(gx + dx, gy + dy)) {
                            for &e in v {
                                let en = &cat[e];
                                if en.last == k {
                                    continue;
                                }
                                let d = (en.sx / en.n as f64 - rx).hypot(en.sy / en.n as f64 - ry);
                                if d < tol && best.map_or(true, |b| d < b.1) {
                                    best = Some((e, d));
                                }
                            }
                        }
                    }
                }
                let e = match best {
                    Some((e, _)) => {
                        let en = &mut cat[e];
                        en.sx += rx;
                        en.sy += ry;
                        en.n += 1;
                        en.last = k;
                        e
                    }
                    None => {
                        cat.push(Entry { sx: rx, sy: ry, n: 1, last: k });
                        grid.entry((gx, gy)).or_default().push(cat.len() - 1);
                        cat.len() - 1
                    }
                };
                assign[k].push((p, (rx, ry), e));
            }
        }
        // ---- leave-one-out targets
        let mut pairs: Vec<Vec<((f64, f64), (f64, f64))>> = assign
            .par_iter()
            .map(|v| {
                v.iter()
                    .filter(|(_, _, e)| cat[*e].n >= 2)
                    .map(|&(p, m, e)| {
                        let en = &cat[e];
                        let k = (en.n - 1) as f64;
                        (p, ((en.sx - m.0) / k, (en.sy - m.1) / k))
                    })
                    .collect()
            })
            .collect();
        if let Some(s) = sky {
            for (k, &i) in idx.iter().enumerate() {
                for _ in 0..SKY_WEIGHT {
                    pairs[k].extend_from_slice(&s.pairs[i]);
                }
            }
        }
        // residual rms with current model
        let resid = |dl: &([f64; NT], [f64; NT]), p: (f64, f64), q: (f64, f64), d: &Distortion, a: &Affine| {
            let (ux, uy) = undist_k(d, dl, p.0, p.1);
            let (rx, ry) = a.apply(ux, uy);
            (rx - q.0).hypot(ry - q.1)
        };
        let mut all: Vec<f32> =
            pairs.par_iter().enumerate().map(|(k, v)| v.iter().map(|&(p, q)| resid(&delta[k], p, q, &dist, &aff[k]) as f32).collect::<Vec<f32>>()).collect::<Vec<_>>().concat();
        if round == 0 {
            let b: Vec<f64> = all.iter().map(|r| *r as f64).filter(|r| *r < 2.0).collect();
            dist.rms_before = if b.is_empty() { 0.0 } else { (b.iter().map(|r| r * r).sum::<f64>() / b.len() as f64).sqrt() };
        }
        let clip = (crate::cfa::median_of(&mut all) as f64 * 3.0).max(0.6).min(tol);
        // ---- alternate: per-frame affine, then shared distortion
        for _ in 0..3 {
            let new_aff: Vec<Affine> = (0..idx.len())
                .into_par_iter()
                .map(|k| {
                    let pp: Vec<((f64, f64), (f64, f64))> = pairs[k]
                        .iter()
                        .filter(|&&(p, q)| resid(&delta[k], p, q, &dist, &aff[k]) < clip)
                        .map(|&(p, q)| (undist_k(&dist, &delta[k], p.0, p.1), q))
                        .collect();
                    if pp.len() >= 12 { fit_affine_ls(&pp).unwrap_or(aff[k]) } else { aff[k] }
                })
                .collect();
            // keep the reference frame's frame of reference: re-anchor so that the ref affine is unchanged
            aff = new_aff;
            // distortion: e = A^-1(q) - p  ≈ sum c phi(p)
            let mut ata = vec![0.0; NT * NT];
            let mut bx = vec![0.0; NT];
            let mut by = vec![0.0; NT];
            // (the rows in parallel, added up in one order: the same sum on every computer)
            let rows: Vec<Vec<([f64; NT], f64, f64)>> = pairs
                .par_iter()
                .enumerate()
                .map(|(k, v)| {
                    let ai = aff[k].inverse();
                    v.iter()
                        .filter(|&&(p, q)| !(resid(&delta[k], p, q, &dist, &aff[k]) >= clip))
                        .map(|&(p, q)| {
                            let (tx, ty) = ai.apply(q.0, q.1);
                            let f = phi((p.0 - dist.cx) / dist.s, (p.1 - dist.cy) / dist.s);
                            let (ddx, ddy) = poly_eval(&delta[k], &f);
                            (f, tx - p.0 - ddx, ty - p.1 - ddy)
                        })
                        .collect()
                })
                .collect();
            for (f, ex, ey) in rows.iter().flatten() {
                for i in 0..NT {
                    for j in 0..NT {
                        ata[i * NT + j] += f[i] * f[j];
                    }
                    bx[i] += f[i] * ex;
                    by[i] += f[i] * ey;
                }
            }
            for i in 0..NT {
                ata[i * NT + i] += 1.0; // weak ridge
            }
            if let (Some(a), Some(b)) = (solve(ata.clone(), bx, NT), solve(ata, by, NT)) {
                dist.a.copy_from_slice(&a);
                dist.b.copy_from_slice(&b);
            }
            // per-frame deviations from the shared model (ridge-regularised towards zero)
            if per_frame {
                let nd: Vec<([f64; NT], [f64; NT])> = (0..idx.len())
                    .into_par_iter()
                    .map(|k| {
                        let ai = aff[k].inverse();
                        let mut ata = vec![0.0; NT * NT];
                        let mut bx = vec![0.0; NT];
                        let mut by = vec![0.0; NT];
                        for &(p, q) in &pairs[k] {
                            if resid(&delta[k], p, q, &dist, &aff[k]) >= clip {
                                continue;
                            }
                            let (tx, ty) = ai.apply(q.0, q.1);
                            let (sx, sy) = dist.undistort(p.0, p.1);
                            let f = phi((p.0 - dist.cx) / dist.s, (p.1 - dist.cy) / dist.s);
                            let (zx, zy) = poly_eval(&base[k], &f);
                            for i in 0..NT {
                                for j in 0..NT {
                                    ata[i * NT + j] += f[i] * f[j];
                                }
                                bx[i] += f[i] * (tx - sx - zx);
                                by[i] += f[i] * (ty - sy - zy);
                            }
                        }
                        for i in 0..NT {
                            ata[i * NT + i] += 5.0;
                        }
                        match (solve(ata.clone(), bx, NT), solve(ata, by, NT)) {
                            (Some(a), Some(b)) => {
                                let mut da = [0.0; NT];
                                let mut db = [0.0; NT];
                                for i in 0..NT {
                                    da[i] = base[k].0[i] + a[i];
                                    db[i] = base[k].1[i] + b[i];
                                }
                                (da, db)
                            }
                            _ => delta[k],
                        }
                    })
                    .collect();
                delta = nd;
            }
        }
        last_pairs = pairs;
    }
    if !dist.fit_inverse() {
        progress(1.0, crate::i18n::tr("歪み補正: 逆変換を求められないため使いません", "Distortion: no inverse could be fitted, not used"));
        return None;
    }
    // final rms (inliers within 2px) with the final model
    let fin: Vec<f64> = last_pairs
        .iter()
        .enumerate()
        .flat_map(|(k, v)| {
            let a = aff[k];
            let d = &dist;
            let dk = delta[k];
            v.iter().map(move |&(p, q)| {
                let (ux, uy) = undist_k(d, &dk, p.0, p.1);
                let (rx, ry) = a.apply(ux, uy);
                (rx - q.0).hypot(ry - q.1)
            })
        })
        .filter(|r| *r < 2.0)
        .collect();
    if std::env::var("DISTDBG").is_ok() {
        // residual vs normalised radius, and mean residual vector field (4x4 sensor grid)
        let mut bins = vec![(0f64, 0usize); 6];
        let mut field = vec![(0f64, 0f64, 0usize); 16];
        for (k, v) in last_pairs.iter().enumerate() {
            for &(p, q) in v {
                let (ux, uy) = undist_k(&dist, &delta[k], p.0, p.1);
                let (rx, ry) = aff[k].apply(ux, uy);
                let r = (rx - q.0).hypot(ry - q.1);
                if r > 2.0 { continue; }
                let u = (p.0 - dist.cx) / dist.s;
                let vv = (p.1 - dist.cy) / dist.s;
                let rad = (u * u + vv * vv).sqrt();
                let b = ((rad / 1.2) * 6.0).min(5.0) as usize;
                bins[b].0 += r * r;
                bins[b].1 += 1;
                // residual in frame coords
                let ai = aff[k].inverse();
                let (tx, ty) = ai.apply(q.0, q.1);
                let gx = ((p.0 / w as f64) * 4.0).min(3.0) as usize;
                let gy = ((p.1 / h as f64) * 4.0).min(3.0) as usize;
                let f = &mut field[gy * 4 + gx];
                f.0 += tx - ux;
                f.1 += ty - uy;
                f.2 += 1;
            }
        }
        for (i, b) in bins.iter().enumerate() {
            eprintln!("radius bin {i}: rms {:.3} n {}", (b.0 / b.1.max(1) as f64).sqrt(), b.1);
        }
        for gy in 0..4 {
            let line: Vec<String> = (0..4).map(|gx| { let f = field[gy * 4 + gx]; format!("({:+.2},{:+.2})", f.0 / f.2.max(1) as f64, f.1 / f.2.max(1) as f64) }).collect();
            eprintln!("field {}", line.join(" "));
        }
    }
    let rms_final = if fin.is_empty() { 0.0 } else { (fin.iter().map(|r| r * r).sum::<f64>() / fin.len() as f64).sqrt() };
    // use the model only if it measurably helped (same inlier definition as rms_before: < 2 px)
    if fin.is_empty() || dist.rms_before <= 0.0 || rms_final >= dist.rms_before {
        progress(1.0, crate::i18n::tr("歪み補正: 改善しないため使いません", "Distortion: no improvement, not used"));
        return None;
    }
    // final residuals per frame
    let mut out: Vec<Option<AlignResult>> = aligns.to_vec();
    // re-anchor: express everything relative to the reference frame's refined mapping
    let kref = idx.iter().position(|&i| i == ref_idx).unwrap_or(0);
    let anchor = aff[kref].inverse();
    let mut sum2 = 0.0;
    let mut cnt = 0usize;
    for (k, &fi) in idx.iter().enumerate() {
        let a = anchor.compose(&aff[k]);
        let f = frames[fi].as_ref().unwrap();
        // per-frame rms against the (re-anchored) model using the frame's own stars vs other frames is
        // approximated by the last catalogue residuals
        let _ = f;
        let mut ar = aligns[fi].unwrap();
        ar.t = a;
        out[fi] = Some(ar);
        cnt += 1;
    }
    let _ = (&mut sum2, cnt);
    dist.max_shift = dist.largest_shift();
    dist.rms_after = rms_final;
    let mut pf: Vec<Option<std::sync::Arc<Distortion>>> = vec![None; frames.len()];
    let own: Vec<_> = idx.par_iter().enumerate().map(|(k, &fi)| {
        let mut d = dist.clone();
        for j in 0..NT {
            d.a[j] += delta[k].0[j];
            d.b[j] += delta[k].1[j];
        }
        // (its own: the panels of a wide mosaic are bent more than the lens does. The stack takes
        // the edge of a frame's place on the canvas from it)
        d.max_shift = d.largest_shift();
        // a frame whose own inverse cannot be fitted gets the shared model
        std::sync::Arc::new(if d.fit_inverse() {
            d
        } else {
            #[cfg(feature = "gpu")]
            crate::gpu::log(&format!("distortion: frame {fi} own inverse not solvable, shared model used"));
            #[cfg(not(feature = "gpu"))]
            eprintln!("distortion: frame {fi} own inverse not solvable, shared model used");
            dist.clone()
        })
    }).collect();
    for (d, &fi) in own.into_iter().zip(&idx) {
        pf[fi] = Some(d);
    }
    progress(1.0, crate::i18n::tr("歪み補正 完了", "Distortion done"));
    Some(Refined { shared: dist, per_frame: pf, aligns: out })
}
