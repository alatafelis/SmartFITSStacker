//! Placing the frames on the star catalogue: every frame is matched with the catalogue by itself
//! (plate solving), so its place comes from the sky and not from other frames. No chain through
//! neighbours, no drift over the nights, and a frame cannot land where a similar star pattern is.
//!
//! The canvas is the plane of the reference frame. Frames the catalogue does not place (few stars,
//! no position in the header) are placed by their stars on the others, as without the catalogue.

use crate::align::{measure, pairs_at, Affine, AlignResult, Lookup};
use crate::distortion::{expand, Sky};
use crate::i18n::tr;
use crate::mosaic::fit_affine;
use crate::pipeline::{align_opts, ang_dist_deg, plane_to_sky, sky_to_plane, FrameInfo};
use crate::wcs::{solve_in, CatQuery, CatStar, Field, Wcs};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Grid of the catalogue fields (degrees): frames of one target ask for the same field on every
/// night, however the pointing wandered, so the kept list serves again.
const STEP: f64 = 1.0;
/// Pointing errors of the headers allowed for (degrees): usually a fraction of a degree; the wide
/// one when the reference frame does not match with the first.
pub const MARGINS: [f64; 2] = [0.5, 2.5];

/// Position and half diagonal (degrees) of a frame by its header.
fn header_field(f: &FrameInfo) -> Option<((f64, f64), f64)> {
    let ok = |v: f64| v.is_finite();
    let (ra, dec) = (f.ra.filter(|v| ok(*v))?, f.dec.filter(|v| ok(*v) && v.abs() <= 90.0)?);
    let half = f.scale_deg.filter(|s| ok(*s) && *s > 0.0)? * (f.w as f64).hypot(f.h as f64) / 2.0;
    (half < 20.0).then_some(((ra.rem_euclid(360.0), dec), half))
}

/// The parts of the catalogue that hold the frames, few of them, on a fixed grid of the sky.
pub fn fields(frames: &[Option<FrameInfo>], margin: f64) -> Vec<CatQuery> {
    let mut left: Vec<((f64, f64), f64)> = frames.iter().flatten().filter_map(header_field).collect();
    let reach = 0.8 * STEP;
    let nodes = |p: (f64, f64)| -> Vec<(i32, i32)> {
        let mut v = Vec::new();
        let j0 = (p.1 / STEP).round() as i32;
        for j in j0 - 1..=j0 + 1 {
            let dec = j as f64 * STEP;
            if dec.abs() > 90.0 {
                continue;
            }
            let n = cells(j);
            let i0 = (p.0 / 360.0 * n as f64).round() as i32;
            for i in i0 - 1..=i0 + 1 {
                let k = (i.rem_euclid(n), j);
                if ang_dist_deg(node(k), p) <= reach && !v.contains(&k) {
                    v.push(k);
                }
            }
        }
        v
    };
    let mut out = Vec::new();
    while !left.is_empty() {
        let mut count: std::collections::BTreeMap<(i32, i32), usize> = Default::default();
        for f in &left {
            for k in nodes(f.0) {
                *count.entry(k).or_default() += 1;
            }
        }
        // (every point has a node within 0.71 steps)
        let Some((&k, _)) = count.iter().max_by_key(|(k, n)| (**n, std::cmp::Reverse(**k))) else { break };
        let c = node(k);
        let (mine, rest): (Vec<_>, Vec<_>) = left.into_iter().partition(|f| ang_dist_deg(c, f.0) <= reach);
        left = rest;
        let half = mine.iter().map(|f| f.1).fold(0.0, f64::max);
        out.push(CatQuery::for_field(c, (half * 10.0).ceil() / 10.0, reach + margin));
    }
    out
}

fn cells(j: i32) -> i32 {
    ((360.0 * (j as f64 * STEP).to_radians().cos() / STEP).round() as i32).max(1)
}

fn node((i, j): (i32, i32)) -> (f64, f64) {
    (i as f64 * 360.0 / cells(j) as f64, j as f64 * STEP)
}

/// Several fields put together: each star once.
pub fn unique(mut cat: Vec<CatStar>) -> Vec<CatStar> {
    cat.sort_by(|a, b| a.ra.total_cmp(&b.ra).then(a.dec.total_cmp(&b.dec)));
    cat.dedup_by(|a, b| (a.ra - b.ra).abs() < 1e-7 && (a.dec - b.dec).abs() < 1e-7);
    cat
}

/// The catalogue as the reference frame sees it: positions on its plane.
struct Plane {
    w: Wcs,
}

impl Plane {
    fn px(&self, s: (f64, f64)) -> Option<(f64, f64)> {
        if ang_dist_deg(self.w.crval, s) > 60.0 {
            return None;
        }
        let (x, y) = sky_to_plane(self.w.crval, s);
        let c = self.w.cd;
        let det = c[0] * c[3] - c[1] * c[2];
        Some((self.w.crpix.0 + (c[3] * x - c[1] * y) / det, self.w.crpix.1 + (c[0] * y - c[2] * x) / det))
    }
}

/// A frame matched with the catalogue.
struct Solved {
    w: Wcs,
    /// (star of the frame, star of the catalogue)
    pairs: Vec<(usize, usize)>,
}

/// The catalogue around a header position (`Field`), and the place of its stars in the whole list.
struct Around {
    near: Vec<usize>,
    field: Field,
}

/// The fields of the frames, each made once for all frames with the very same header position, scale
/// and size (kept only where more than one frame has it).
struct Fields<'a> {
    cat: &'a [CatStar],
    margin: f64,
    shared: HashMap<[u64; 5], OnceLock<Around>>,
}

impl<'a> Fields<'a> {
    fn new(frames: &[Option<FrameInfo>], cat: &'a [CatStar], margin: f64) -> Fields<'a> {
        let mut n: HashMap<[u64; 5], usize> = HashMap::new();
        for k in frames.iter().flatten().filter_map(Self::key) {
            *n.entry(k).or_default() += 1;
        }
        Fields { cat, margin, shared: n.into_iter().filter(|x| x.1 > 1).map(|x| (x.0, OnceLock::new())).collect() }
    }

    fn key(f: &FrameInfo) -> Option<[u64; 5]> {
        let (c, _) = header_field(f)?;
        Some([c.0.to_bits(), c.1.to_bits(), f.scale_deg?.to_bits(), f.w as u64, f.h as u64])
    }

    fn make(&self, f: &FrameInfo, c: (f64, f64), half: f64) -> Around {
        let cat = self.cat;
        let near: Vec<usize> = (0..cat.len()).filter(|&i| ang_dist_deg(c, (cat[i].ra, cat[i].dec)) <= half + self.margin).collect();
        let sub: Vec<CatStar> = near.iter().map(|&i| cat[i]).collect();
        Around { near, field: Field::new((f.w, f.h), c, f.scale_deg.unwrap_or(0.0), &sub) }
    }
}

fn solve_frame(f: &FrameInfo, fields: &Fields) -> Result<Solved, String> {
    let (c, half) = header_field(f).ok_or_else(|| tr("ヘッダーに座標か焦点距離がありません", "no position or focal length in the header").to_string())?;
    let margin = fields.margin;
    let own;
    let Around { near, field } = match Fields::key(f).and_then(|k| fields.shared.get(&k)) {
        Some(s) => s.get_or_init(|| fields.make(f, c, half)),
        None => {
            own = fields.make(f, c, half);
            &own
        }
    };
    let (w, pairs) = solve_in(&f.stars, field, true)?;
    // a camera shows the sky without a stretch, and points near where the header says
    let mid = w.px_to_sky((f.w as f64 - 1.0) / 2.0, (f.h as f64 - 1.0) / 2.0);
    if (Affine { m: [w.cd[0], w.cd[1], 0.0, w.cd[2], w.cd[3], 0.0] }).axis_ratio() < 0.985 || ang_dist_deg(mid, c) > margin + 0.5 {
        return Err(tr("星の並びが星表と一致しませんでした", "The star pattern did not match the catalogue").into());
    }
    Ok(Solved { w, pairs: pairs.into_iter().map(|(i, j)| (i, near[j])).collect() })
}

/// Least squares of the frame's stars onto their catalogue places, without the outliers.
fn fit(pts: &[((f64, f64), (f64, f64))]) -> Option<(Affine, f64)> {
    let mut v = pts.to_vec();
    let mut t = None;
    let mut rms = 0.0;
    for _ in 0..4 {
        let (a, b): (Vec<_>, Vec<_>) = v.iter().copied().unzip();
        let n = fit_affine(&a, &b)?;
        let e = |p: &((f64, f64), (f64, f64))| {
            let q = n.apply(p.0 .0, p.0 .1);
            (q.0 - p.1 .0).hypot(q.1 - p.1 .1)
        };
        rms = (v.iter().map(|p| e(p).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        let lim = (2.5 * rms).max(0.3);
        let kept: Vec<_> = pts.iter().copied().filter(|p| e(p) <= lim).collect();
        t = Some(n);
        if kept.len() < 8 || kept.len() == v.len() {
            break;
        }
        v = kept;
    }
    t.map(|t| (t, rms))
}

/// Brightness of a frame's stars against the catalogue: median of flux / 10^(-0.4 G).
fn zero_point(f: &FrameInfo, s: &Solved, cat: &[CatStar]) -> Option<f64> {
    let pk = f.stars.iter().map(|s| s.peak).fold(0f32, f32::max);
    let mut v: Vec<f32> = s
        .pairs
        .iter()
        .filter(|(i, _)| f.stars[*i].snr >= 8.0 && f.stars[*i].peak < 0.6 * pk)
        .map(|&(i, j)| f.stars[i].flux * 10f32.powf(0.4 * (cat[j].mag - 10.0)))
        .collect();
    (v.len() >= 5).then(|| crate::cfa::median_of(&mut v) as f64).filter(|z| z.is_finite() && *z > 0.0)
}

pub struct Placed {
    pub aligns: Vec<Option<AlignResult>>,
    /// per frame: placed by the catalogue
    pub solved: Vec<bool>,
    /// what the distortion correction needs (`distortion::refine_on`)
    pub sky: Sky,
    /// reference frame -> sky
    pub wcs: Wcs,
}

/// Place every frame the catalogue can place, on the plane of the reference frame.
/// Err: the reference frame itself does not match.
pub fn place(frames: &[Option<FrameInfo>], ref_idx: usize, cat: &[CatStar], margin: f64, progress: &(dyn Fn(usize, usize) + Sync), cancel: &AtomicBool) -> Result<Placed, String> {
    let n = frames.len();
    let rf = frames.get(ref_idx).and_then(|f| f.as_ref()).ok_or("reference")?;
    let fields = Fields::new(frames, cat, margin);
    let rs = solve_frame(rf, &fields)?;
    let plane = Plane { w: rs.w.clone() };
    let zr = zero_point(rf, &rs, cat);
    let look = Lookup::new(&rf.stars, 3.0);
    let done = AtomicUsize::new(1);
    type P = (f64, f64);
    type One = (AlignResult, Vec<(P, P)>, Option<(Affine, [f64; 7], [f64; 7])>);
    let v: Vec<Option<One>> = (0..n)
        .into_par_iter()
        .map(|i| {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let f = frames[i].as_ref()?;
            let own;
            let s = if i == ref_idx {
                &rs
            } else {
                let r = solve_frame(f, &fields);
                progress(done.fetch_add(1, Ordering::Relaxed) + 1, n);
                match r {
                    Ok(s) => own = s,
                    Err(e) => {
                        crate::gpu::log(&format!("star catalogue: {} not matched: {e}", f.name));
                        return None;
                    }
                }
                &own
            };
            let o = align_opts(f, rf);
            let k = s.w.scale_deg() / rs.w.scale_deg();
            if !(o.scale_min..=o.scale_max).contains(&k) {
                crate::gpu::log(&format!("star catalogue: {} matched at {k:.3} times the reference's scale: not used", f.name));
                return None;
            }
            let pts: Vec<_> = s.pairs.iter().filter_map(|&(a, b)| Some(((f.stars[a].x, f.stars[a].y), plane.px((cat[b].ra, cat[b].dec))?))).collect();
            let (t, rms) = fit(&pts)?;
            // (the same map without the affine approximation: from the frame's plane to the reference's)
            let start = expand(&|x, y| plane.px(s.w.px_to_sky(x, y)), f.w, f.h);
            if i == ref_idx {
                // the canvas is the reference frame itself
                let a = AlignResult { t: Affine::identity(), n_match: rf.stars.len(), rms: 0.0, flux_ratio: 1.0, flux_local_min: 1.0 };
                return Some((a, pts, start));
            }
            // brightness: against the reference's stars where the two overlap, else through the catalogue
            let ex = f.exptime / rf.exptime;
            let near = pairs_at(&f.stars, &look, &t, 3.0);
            let a = if near.len() >= 40 {
                let m = measure(&f.stars, &rf.stars, t, &near);
                AlignResult { t, n_match: s.pairs.len(), rms, flux_ratio: m.flux_ratio / ex, flux_local_min: m.flux_local_min / ex }
            } else {
                let q = zero_point(f, s, cat).zip(zr).map_or(1.0, |(a, b)| a / b / ex);
                AlignResult { t, n_match: s.pairs.len(), rms, flux_ratio: q, flux_local_min: q }
            };
            Some((a, pts, start))
        })
        .collect();
    let solved: Vec<bool> = v.iter().map(|x| x.is_some()).collect();
    let mut aligns = vec![None; n];
    let mut sky = Sky { start: vec![None; n], pairs: vec![Vec::new(); n] };
    for (i, x) in v.into_iter().enumerate() {
        if let Some((a, p, s)) = x {
            aligns[i] = Some(a);
            sky.pairs[i] = p;
            sky.start[i] = s;
        }
    }
    Ok(Placed { aligns, solved, sky, wcs: rs.w })
}

/// Align all frames on the star catalogue (`place`). The frames it does not place go by their stars
/// onto the others, and are checked against them as without the catalogue; the ones it placed
/// need no check by other frames. Left out: frames that miss the reference frame (`mosaic` off), or
/// that lie apart from the mosaic it belongs to.
pub fn align_on(
    frames: &[Option<FrameInfo>],
    ref_idx: usize,
    mosaic: bool,
    cat: &[CatStar],
    margin: f64,
    progress: &(dyn Fn(usize, usize) + Sync),
    cancel: &AtomicBool,
) -> Result<Placed, String> {
    let t0 = std::time::Instant::now();
    let mut p = place(frames, ref_idx, cat, margin, progress, cancel)?;
    let rf = frames[ref_idx].as_ref().ok_or("reference")?;
    let mut far = 0;
    if !mosaic {
        for (i, f) in frames.iter().enumerate() {
            let (Some(f), Some(a)) = (f, p.aligns[i]) else { continue };
            let on = (0..100)
                .filter(|k| {
                    let (x, y) = a.t.apply(((k % 10) as f64 + 0.5) * f.w as f64 / 10.0, ((k / 10) as f64 + 0.5) * f.h as f64 / 10.0);
                    x >= 0.0 && y >= 0.0 && x < rf.w as f64 && y < rf.h as f64
                })
                .count();
            if on < 10 {
                p.aligns[i] = None;
                far += 1;
            }
        }
    }
    // Mosaic: only what hangs together with the reference frame, each frame no further from the next
    // than a frame's diagonal. The catalogue knows the place of any frame: two targets in one folder
    // would otherwise share a canvas with the empty sky between them (60 degrees are 60 000 px)
    if mosaic {
        let at: Vec<Option<((f64, f64), f64)>> = (0..frames.len())
            .map(|i| {
                let (f, a) = (frames[i].as_ref()?, p.aligns[i]?);
                Some((a.t.apply(f.w as f64 / 2.0, f.h as f64 / 2.0), (f.w as f64).hypot(f.h as f64) * a.t.scale()))
            })
            .collect();
        let mut on = vec![false; frames.len()];
        on[ref_idx] = true;
        let mut todo = vec![ref_idx];
        while let Some(i) = todo.pop() {
            let Some((c, d)) = at[i] else { continue };
            for j in 0..frames.len() {
                if let Some((c1, d1)) = at[j].filter(|_| !on[j]) {
                    if (c.0 - c1.0).hypot(c.1 - c1.1) <= (d + d1) / 2.0 {
                        on[j] = true;
                        todo.push(j);
                    }
                }
            }
        }
        for i in 0..frames.len() {
            if p.aligns[i].is_some() && !on[i] {
                p.aligns[i] = None;
                far += 1;
            }
        }
    }
    let open: Vec<bool> = (0..frames.len()).map(|i| frames[i].is_some() && !p.solved[i]).collect();
    let mut by_stars = 0;
    if open.iter().any(|&o| o) && !cancel.load(Ordering::Relaxed) {
        let mut res = p.aligns.clone();
        crate::pipeline::place_by_stars(frames, &mut res, ref_idx, &open, mosaic, progress, cancel);
        for i in (0..frames.len()).filter(|&i| open[i]) {
            let (Some(f), Some(a)) = (&frames[i], res[i]) else { continue };
            // where the header says it points, too
            let (x, y) = a.t.apply(f.w as f64 / 2.0, f.h as f64 / 2.0);
            if header_field(f).is_none_or(|(c, _)| ang_dist_deg(sky_of(&p.wcs, x, y), c) <= margin + 0.5) {
                p.aligns[i] = Some(a);
                by_stars += 1;
            }
        }
    }
    crate::gpu::log(&format!(
        "star catalogue: {} of {} frames placed ({by_stars} more by the stars of other frames, {far} left out: another place in the sky), {:.2}s; reference {}",
        p.solved.iter().filter(|&&s| s).count(),
        frames.iter().flatten().count(),
        t0.elapsed().as_secs_f64(),
        crate::wcs::describe(&p.wcs, (rf.w, rf.h))
    ));
    Ok(p)
}

/// Sky position of a point of the reference plane.
pub fn sky_of(w: &Wcs, x: f64, y: f64) -> (f64, f64) {
    let (u, v) = (x - w.crpix.0, y - w.crpix.1);
    plane_to_sky(w.crval, (w.cd[0] * u + w.cd[1] * v, w.cd[2] * u + w.cd[3] * v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stars::Star;

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn blank() -> FrameInfo {
        FrameInfo {
            path: Default::default(),
            name: String::new(),
            w: 0,
            h: 0,
            planes: 1,
            cfa: None,
            exptime: 1.0,
            n_sub: 1,
            scale_deg: None,
            total_exp: 1.0,
            date_obs: None,
            ra: None,
            dec: None,
            filter: None,
            instrument: None,
            stars: Vec::new(),
            n_stars: 0,
            fwhm: 3.0,
            ell: 1.0,
            bg: 0.0,
            noise: 1.0,
            chan_bg: [0.0; 3],
            chan_noise: [1.0; 3],
            thumb: Vec::new(),
            tw: 0,
            th: 0,
            hot: Vec::new(),
            bg_grid: Vec::new(),
            bg_gw: 0,
            bg_gh: 0,
            bg_tile: 1,
            det_scale: 1,
            lum_small: Vec::new(),
            small_rgb: Vec::new(),
            sw: 0,
            sh: 0,
            small_px: 1.0,
            valid: None,
            by_fitstack: false,
            is_dwarf: false,
            stack_kind: 0,
        }
    }

    const W: usize = 2160;
    const H: usize = 3840;
    const SCALE: f64 = 3.67 / 3600.0;

    /// A frame of the sky at `c` turned by `rot` degrees, through a lens with a little distortion.
    fn frame(name: &str, cat: &[CatStar], c: (f64, f64), rot: f64, mirror: bool, faintest: f32, r: &mut dyn FnMut() -> f64) -> Option<FrameInfo> {
        let (sn, cs) = rot.to_radians().sin_cos();
        let mut stars = Vec::new();
        for s in cat.iter().filter(|s| s.mag < faintest && ang_dist_deg(c, (s.ra, s.dec)) < 4.0) {
            let (x, y) = sky_to_plane(c, (s.ra, s.dec));
            let (x, y) = (-x / SCALE, -y / SCALE);
            let (mut u, v) = (cs * x - sn * y, sn * x + cs * y);
            if mirror {
                u = -u;
            }
            let k = 1.0 + 4e-10 * (u * u + v * v);
            let (px, py) = (u * k + W as f64 / 2.0 + 0.2 * (r() - 0.5), v * k + H as f64 / 2.0 + 0.2 * (r() - 0.5));
            if px > 5.0 && py > 5.0 && px < W as f64 - 5.0 && py < H as f64 - 5.0 {
                stars.push(Star { x: px, y: py, flux: 10f32.powf(-0.4 * (s.mag - 12.0)), fwhm: 3.0, ell: 1.1, peak: 0.1, snr: 50.0 });
            }
        }
        stars.sort_by(|a, b| b.flux.total_cmp(&a.flux));
        // the header is off by a few arc minutes
        Some(FrameInfo {
            name: name.into(),
            w: W,
            h: H,
            exptime: 10.0,
            n_sub: 1,
            scale_deg: Some(SCALE * 1.02),
            ra: Some(c.0 + 0.1),
            dec: Some(c.1 - 0.08),
            instrument: Some("t".into()),
            stars,
            ..blank()
        })
    }

    #[test]
    fn frames_go_where_the_sky_says() {
        let mut r = rng(12345);
        // stars down to 12 mag around (350, 66), 0 h in between
        let cat: Vec<CatStar> = (0..9000)
            .map(|_| CatStar { ra: (340.0 + 40.0 * r()).rem_euclid(360.0), dec: 58.0 + 16.0 * r(), mag: (12.0 + 2.5 * r().powf(1.0).max(1e-4).log10() * 0.8) as f32 })
            .collect();
        // panels that do not touch each other, one mirrored, one through thick cloud
        let c = [(355.0, 65.0), (355.1, 65.1), (3.0, 66.5), (346.5, 67.0), (355.0, 69.2), (354.9, 65.0)];
        let mut f: Vec<Option<FrameInfo>> = c.iter().enumerate().map(|(i, &c)| frame(&format!("f{i}"), &cat, c, 3.0 * i as f64, i == 3, 12.0, &mut r)).collect();
        let few = f[5].as_mut().unwrap();
        few.stars.truncate(6);
        let none = AtomicBool::new(false);
        let p = align_on(&f, 0, true, &cat, 0.5, &|_, _| {}, &none).unwrap();
        assert_eq!(p.solved, [true, true, true, true, true, false]);
        assert!(p.aligns[5].is_none(), "six stars place nothing");
        // every star where the catalogue has it, the change of plane included; one affine for all
        // frames together is free (the canvas is the reference frame, with its own small error)
        let d = crate::distortion::refine_on(&f, &p.aligns, 0, true, Some(&p.sky), &|_, _| {}).expect("refined");
        let at = |i: usize| -> Vec<((f64, f64), (f64, f64))> {
            let (a, own) = (d.aligns[i].unwrap().t, d.per_frame[i].as_ref().unwrap());
            p.sky.pairs[i]
                .iter()
                .map(|(s, q)| {
                    let (x, y) = own.undistort(s.0, s.1);
                    (a.apply(x, y), *q)
                })
                .collect()
        };
        let all: Vec<_> = (0..5).flat_map(at).collect();
        let (t, _) = fit(&all).unwrap();
        for i in 0..5 {
            let mut e: Vec<f64> = at(i)
                .iter()
                .map(|(m, q)| {
                    let m = t.apply(m.0, m.1);
                    (m.0 - q.0).hypot(m.1 - q.1)
                })
                .collect();
            e.sort_by(|a, b| a.total_cmp(b));
            assert!(e.len() > 60 && e[e.len() / 2] < 0.25 && e[e.len() * 9 / 10] < 0.6, "frame {i}: {} stars, {:.2} px, 90 % {:.2}", e.len(), e[e.len() / 2], e[e.len() * 9 / 10]);
            // and the frame's middle where it was pointed
            let g = f[i].as_ref().unwrap();
            let m = p.aligns[i].unwrap().t.apply(g.w as f64 / 2.0, g.h as f64 / 2.0);
            assert!(ang_dist_deg(sky_of(&p.wcs, m.0, m.1), c[i]) < 0.01, "frame {i}");
        }
        assert!(p.aligns[3].unwrap().t.m[0] * p.aligns[3].unwrap().t.m[4] < 0.0, "mirrored");
        // without mosaic the panels that miss the reference are left out
        let q = align_on(&f, 0, false, &cat, 0.5, &|_, _| {}, &none).unwrap();
        assert_eq!(q.aligns.iter().map(|a| a.is_some()).collect::<Vec<_>>(), [true, true, false, false, false, false]);
        // a second target far off in the same folder: matched, but not put on the canvas
        let mut two = f.clone();
        two[4] = frame("far", &cat, (15.0, 71.5), 10.0, false, 12.0, &mut r);
        let q = align_on(&two, 0, true, &cat, 0.5, &|_, _| {}, &none).unwrap();
        assert!(q.solved[4] && q.aligns[4].is_none() && q.aligns[3].is_some());
        // another part of the sky: nothing matches
        let away: Vec<CatStar> = cat.iter().map(|s| CatStar { ra: s.ra, dec: 132.0 - s.dec, mag: s.mag }).collect();
        assert!(align_on(&f, 0, true, &away, 0.5, &|_, _| {}, &none).is_err());
    }

    #[test]
    fn reference_of_stacked_files_does_not_change_from_start_to_start() {
        let f = |w: usize, h: usize, own: bool, n: usize| Some(FrameInfo { w, h, n_sub: 100, by_fitstack: own, n_stars: n, ..blank() });
        // a camera's stack and a re-stack of another size: the camera's, however many stars
        let v = [f(2002, 3601, true, 14000), f(2160, 3840, false, 12000)];
        for _ in 0..50 {
            assert_eq!(crate::pipeline::choose_reference(&v), Some(1));
        }
    }

    #[test]
    fn one_target_asks_for_one_field() {
        let mut r = rng(7);
        let f: Vec<Option<FrameInfo>> = (0..50).map(|_| frame("a", &[], (83.8 + 0.2 * r(), -5.4 + 0.2 * r()), 0.0, false, 0.0, &mut r)).collect();
        let q = fields(&f, 0.5);
        assert_eq!(q.len(), 1);
        // the frames lie in the fields with the margin around them, across 0 h and at the pole too
        for c in [(359.9, 10.0), (12.0, 89.6), (200.0, -89.9), (83.8, -5.4)] {
            let f: Vec<Option<FrameInfo>> = (0..40).map(|_| frame("a", &[], (c.0 + 3.0 * r(), (c.1 + 3.0 * r()).min(89.9)), 0.0, false, 0.0, &mut r)).collect();
            let q = fields(&f, 0.5);
            for f in f.iter().flatten() {
                let (p, half) = header_field(f).unwrap();
                assert!(q.iter().any(|q| ang_dist_deg((q.ra, q.dec), p) + half + 0.5 <= q.radius + 1e-9), "{p:?} in {q:?}");
            }
            assert!(q.len() <= 16, "{} fields", q.len());
            // a kept list serves again, whatever its name rounds off
            assert!(q.iter().all(|q| CatQuery::from_file_name(&q.file_name()).unwrap().covers(q)), "{q:?}");
        }
    }
}
