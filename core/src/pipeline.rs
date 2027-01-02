//! High-level pipeline: analyze -> reference -> align (incl. mosaic chaining) -> evaluate -> stack.

use crate::i18n::tr;
use crate::trf;
use crate::align::{align, Affine, AlignOpts, AlignResult};
use crate::cfa::{self, Cfa};
use crate::fits;
use crate::stars::{detect_stars, shape_stats, Star};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfaChoice {
    Auto,
    Mono,
    Force(Cfa),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebayerMode {
    Bilinear,
    SuperPixel,
}

#[derive(Clone)]
pub struct FrameInfo {
    pub path: PathBuf,
    pub name: String,
    pub w: usize,
    pub h: usize,
    pub planes: usize,
    pub cfa: Option<Cfa>,
    pub exptime: f64,
    /// number of sub-exposures already combined in this file (stacked input), 1 for a single sub
    pub n_sub: u32,
    /// pixel scale (deg/px) from the header, if known
    pub scale_deg: Option<f64>,
    /// total integration of this file in seconds
    pub total_exp: f64,
    pub date_obs: Option<String>,
    pub ra: Option<f64>,  // degrees
    pub dec: Option<f64>, // degrees
    pub filter: Option<String>,
    pub instrument: Option<String>,
    pub stars: Vec<Star>,
    pub n_stars: usize,
    pub fwhm: f32,
    pub ell: f32,
    pub bg: f32,
    pub noise: f32,
    pub chan_bg: [f32; 3],
    pub chan_noise: [f32; 3],
    pub thumb: Vec<f32>,
    pub tw: usize,
    pub th: usize,
    pub hot: Vec<u32>,
    /// coarse background map (luminance, detection scale)
    pub bg_grid: Vec<f32>,
    pub bg_gw: usize,
    pub bg_gh: usize,
    pub bg_tile: usize,
    pub det_scale: usize,
    /// small luminance image (same geometry as the thumbnail)
    pub lum_small: Vec<f32>,
    /// small colour image (3 planes, same geometry as lum_small)
    pub small_rgb: Vec<f32>,
    pub sw: usize,
    pub sh: usize,
    /// full-resolution pixels per small pixel
    pub small_px: f64,
    /// valid rectangle (x0, y0, x1, y1) of a stacked/processed input whose borders hold no data
    /// (zeros) or only a few subs (noisy rim); None = whole frame
    pub valid: Option<[usize; 4]>,
    /// written by FitStack (a re-stack: wider, drifted canvas)
    pub by_fitstack: bool,
    /// DWARFLAB telescope (DATE-OBS = end of exposure), from ORIGIN / TELESCOP / INSTRUME
    pub is_dwarf: bool,
    /// which program made a stacked file: 1 = camera (STACKCNT: Seestar, DWARF), 2 = other (NCOMBINE/WZNSUBS)
    pub stack_kind: u8,
    /// how the mount stood (None: saved by a version before 0.9.3, to be read from the header)
    pub mount: Option<Mount>,
}

/// Header values of the mount (Seestar), for `mount_rotation_outliers`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mount {
    /// EQMODE: 1 = equatorial
    pub eqmode: Option<i64>,
    /// SITELAT, SITELONG (degrees)
    pub lat: Option<f64>,
    pub lon: Option<f64>,
}

impl Mount {
    pub fn of(h: &crate::fits::Header) -> Mount {
        Mount { eqmode: h.get_i64("EQMODE"), lat: h.get_f64("SITELAT"), lon: h.get_f64("SITELONG") }
    }
}

fn parse_sexa(s: &str, hours: bool) -> Option<f64> {
    let s = s.trim();
    if let Ok(v) = s.parse::<f64>() {
        return Some(v);
    }
    let neg = s.starts_with('-');
    let parts: Vec<f64> = s
        .trim_start_matches(['-', '+'])
        .split(|c: char| c == ':' || c == ' ' || c == 'h' || c == 'm' || c == 'd' || c == 's')
        .filter(|p| !p.is_empty())
        .filter_map(|p| p.parse().ok())
        .collect();
    if parts.is_empty() {
        return None;
    }
    let mut v = parts[0];
    if parts.len() > 1 {
        v += parts[1] / 60.0;
    }
    if parts.len() > 2 {
        v += parts[2] / 3600.0;
    }
    if neg {
        v = -v;
    }
    Some(if hours { v * 15.0 } else { v })
}

/// RA/DEC (degrees) from a header (decimal RA/DEC or sexagesimal OBJCTRA/OBJCTDEC).
pub fn header_radec(hd: &fits::Header) -> Option<(f64, f64)> {
    let ra = hd
        .get_str("RA")
        .and_then(|s| parse_sexa(&s, false))
        .or_else(|| hd.get_str("OBJCTRA").and_then(|s| parse_sexa(&s, true)))?;
    let dec = hd
        .get_str("DEC")
        .and_then(|s| parse_sexa(&s, false))
        .or_else(|| hd.get_str("OBJCTDEC").and_then(|s| parse_sexa(&s, false)))?;
    Some((ra, dec))
}

/// Pixel scale in degrees/pixel from FOCALLEN (mm) and XPIXSZ (µm), or from a CD matrix.
pub fn header_scale_deg(hd: &fits::Header) -> Option<f64> {
    if let (Some(f), Some(p)) = (hd.get_f64("FOCALLEN"), hd.get_f64("XPIXSZ")) {
        if f > 0.0 && p > 0.0 {
            return Some(p / f * 206.265 / 3600.0);
        }
    }
    let c11 = hd.get_f64("CD1_1")?;
    let c21 = hd.get_f64("CD2_1").unwrap_or(0.0);
    Some((c11 * c11 + c21 * c21).sqrt())
}

/// Gnomonic projection of `p` (RA/DEC deg) around `c`: standard coordinates (xi, eta) in degrees.
pub fn sky_to_plane(c: (f64, f64), p: (f64, f64)) -> (f64, f64) {
    let (a0, d0, a, d) = (c.0.to_radians(), c.1.to_radians(), p.0.to_radians(), p.1.to_radians());
    let den = d.sin() * d0.sin() + d.cos() * d0.cos() * (a - a0).cos();
    let xi = d.cos() * (a - a0).sin() / den;
    let eta = (d.sin() * d0.cos() - d.cos() * d0.sin() * (a - a0).cos()) / den;
    (xi.to_degrees(), eta.to_degrees())
}

/// Inverse of `sky_to_plane`: RA (0..360) / DEC in degrees.
pub fn plane_to_sky(c: (f64, f64), q: (f64, f64)) -> (f64, f64) {
    let (a0, d0, xi, eta) = (c.0.to_radians(), c.1.to_radians(), q.0.to_radians(), q.1.to_radians());
    let da = xi.atan2(d0.cos() - eta * d0.sin());
    let (up, out) = (d0.sin() + eta * d0.cos(), d0.cos() - eta * d0.sin());
    // (beyond the pole `out` is negative)
    let d = if out > 0.0 { (up * da.cos()).atan2(out) } else { up.atan2(xi.hypot(out)) };
    ((a0 + da).to_degrees().rem_euclid(360.0), d.to_degrees())
}

/// Sky position of reference-frame pixels, fitted from the header pointings (RA/DEC of the frame
/// centres) of many frames. The headers have no orientation, so the pixel -> sky map is only known
/// when the frames are spread widely enough (mosaic, large dither) for a reliable fit.
#[derive(Clone, Copy, Debug)]
pub struct SkyFit {
    pub c: (f64, f64),     // tangent point (RA/DEC deg)
    pub m: [f64; 6],       // ref px -> (xi, eta) deg: xi = m0 x + m1 y + m2, eta = m3 x + m4 y + m5
    pub scale_deg: f64,    // fitted degrees per ref pixel
    pub resid_px: f64,     // rms misfit of the pointings, ref px
    pub spread_px: f64,    // rms distance of the frame centres from their mean, ref px
}

impl SkyFit {
    pub fn radec(&self, x: f64, y: f64) -> (f64, f64) {
        let m = &self.m;
        plane_to_sky(self.c, (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]))
    }
}

/// Fit `SkyFit` from (frame centre in ref px, header RA/DEC of that frame). `c`: tangent point
/// (reference pointing). `hint`: pixel scale from the header (deg/px), checked against the fit.
/// None unless the fit is trustworthy: >= 4 frames, centres spread >= 500 px, a near-similarity map
/// (axes within 10%), the header scale within 10% when known, and misfit <= 1/4 of the spread.
pub fn fit_sky(pts: &[((f64, f64), (f64, f64))], c: (f64, f64), hint: Option<f64>) -> Option<SkyFit> {
    if pts.len() < 4 || !c.0.is_finite() || !c.1.is_finite() {
        return None;
    }
    let n = pts.len() as f64;
    let (mx, my) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 .0 / n, a.1 + p.0 .1 / n));
    let spread = (pts.iter().map(|p| (p.0 .0 - mx).powi(2) + (p.0 .1 - my).powi(2)).sum::<f64>() / n).sqrt();
    if spread.is_nan() || spread < 500.0 {
        return None;
    }
    let q: Vec<(f64, f64, f64, f64)> = pts
        .iter()
        .map(|&((x, y), s)| {
            let (xi, eta) = sky_to_plane(c, s);
            (x - mx, y - my, xi, eta)
        })
        .collect();
    if q.iter().any(|v| !(v.2.is_finite() && v.3.is_finite())) {
        return None;
    }
    // least squares on centred coordinates: the 2x2 part from the normal equations, offset = mean
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    let (mut sxu, mut syu, mut sxv, mut syv, mut mu, mut mv) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &(x, y, u, v) in &q {
        sxx += x * x;
        sxy += x * y;
        syy += y * y;
        mu += u / n;
        mv += v / n;
        sxu += x * u;
        syu += y * u;
        sxv += x * v;
        syv += y * v;
    }
    // u, v centred too (the x/y are already centred, so the cross sums are unchanged)
    let det = sxx * syy - sxy * sxy;
    if det.abs() < 1e-9 * sxx.max(syy).powi(2) {
        return None; // frames on one line: orientation undetermined
    }
    let a = (sxu * syy - syu * sxy) / det;
    let b = (syu * sxx - sxu * sxy) / det;
    let cc = (sxv * syy - syv * sxy) / det;
    let d = (syv * sxx - sxv * sxy) / det;
    // singular values of [[a, b], [cc, d]]
    let p1 = ((a + d).powi(2) + (b - cc).powi(2)).sqrt();
    let p2 = ((a - d).powi(2) + (b + cc).powi(2)).sqrt();
    let (s1, s2) = ((p1 + p2) / 2.0, (p1 - p2).abs() / 2.0);
    if !(s1 > 0.0) || s2 / s1 < 0.9 {
        return None;
    }
    let scale = (s1 * s2).sqrt();
    if let Some(h) = hint.filter(|h| *h > 0.0 && h.is_finite()) {
        if (scale / h - 1.0).abs() > 0.1 {
            return None;
        }
    }
    let resid = (q
        .iter()
        .map(|&(x, y, u, v)| (a * x + b * y + mu - u).powi(2) + (cc * x + d * y + mv - v).powi(2))
        .sum::<f64>()
        / n)
        .sqrt()
        / scale;
    if !resid.is_finite() || resid > spread / 4.0 {
        return None;
    }
    Some(SkyFit {
        c,
        m: [a, b, mu - a * mx - b * my, cc, d, mv - cc * mx - d * my],
        scale_deg: scale,
        resid_px: resid,
        spread_px: spread,
    })
}

pub fn ang_dist_deg(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (r1, d1, r2, d2) = (a.0.to_radians(), a.1.to_radians(), b.0.to_radians(), b.1.to_radians());
    let c = d1.sin() * d2.sin() + d1.cos() * d2.cos() * (r1 - r2).cos();
    c.clamp(-1.0, 1.0).acos().to_degrees()
}

/// A FITS file found by the overlap search.
#[derive(Clone, Debug)]
pub struct FoundFits {
    pub path: PathBuf,
    pub dist_deg: f64,
    pub object: Option<String>,
    pub date: Option<String>,
    pub n_sub: u32,
}

/// Walk `root` (depth <= max_depth) for FITS files that overlap the given pointings.
/// `skip`: paths or bare file names already loaded. `targets`: RA/DEC of loaded frames; `geom`: required (NAXIS1, NAXIS2); `fov_deg`: short side of the field.
pub fn find_overlapping(
    root: &Path,
    max_depth: usize,
    targets: &[(f64, f64)],
    geom: (usize, usize),
    fov_deg: f64,
    want_stacked: bool,
    skip: &std::collections::HashSet<PathBuf>,
    progress: &(dyn Fn(usize, usize) + Sync),
    cancel: &AtomicBool,
) -> Vec<FoundFits> {
    let mut files = Vec::new();
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((d, depth)) = stack.pop() {
        if cancel.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                let hidden = p.file_name().map(|n| {
                    let n = n.to_string_lossy();
                    n == "__MACOSX" || n.starts_with('.')
                });
                if depth < max_depth && hidden != Some(true) {
                    stack.push((p, depth + 1));
                }
            } else if is_fits_file(&p)
                && !skip.contains(&p)
                && !p.file_name().map(|n| skip.contains(Path::new(n))).unwrap_or(false)
            {
                files.push(p);
            }
        }
    }
    let n = files.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let lim = 0.8 * fov_deg;
    let mut out: Vec<FoundFits> = files
        .par_iter()
        .filter_map(|p| {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            if d % 20 == 0 || d == n {
                progress(d, n);
            }
            let (h, _) = fits::read_header(p).ok()?;
            let w = h.get_i64("NAXIS1")? as usize;
            let hh = h.get_i64("NAXIS2")? as usize;
            if (w, hh) != geom {
                return None;
            }
            let n_sub = h.get_i64("STACKCNT").or_else(|| h.get_i64("NCOMBINE")).unwrap_or(1).max(1) as u32;
            if (n_sub > 1) != want_stacked {
                return None;
            }
            // never offer FitStack's own results
            let ours = h.get_str("CREATOR").map(|c| is_own_creator(&c)).unwrap_or(false)
                || h.get_str("STACKMTH").map(|m| m.trim() == "KAPPA-SIGMA").unwrap_or(false);
            if ours {
                return None;
            }
            let rd = header_radec(&h)?;
            let dist = targets.iter().map(|t| ang_dist_deg(*t, rd)).fold(f64::MAX, f64::min);
            (dist < lim).then(|| FoundFits { path: p.clone(), dist_deg: dist, object: h.get_str("OBJECT"), date: h.get_str("DATE-OBS"), n_sub })
        })
        .collect();
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

pub fn header_cfa(h: &fits::Header) -> Option<Cfa> {
    let p = h.get_str("BAYERPAT").or_else(|| h.get_str("COLORTYP")).and_then(|s| Cfa::parse(&s))?;
    let dx = h.get_i64("XBAYROFF").unwrap_or(0).rem_euclid(2) as usize;
    let dy = h.get_i64("YBAYROFF").unwrap_or(0).rem_euclid(2) as usize;
    // Vaonis (Stellina, Vespera): the header's pattern is right as the rows are stored (GBRG for
    // the Vespera II). 0.8.3 shifted it a row (RGGB) and red came out green: the "RGGB" heard
    // of is for programs that read the rows bottom-up, and the purple frames are the raw colour.
    Some(p.shifted(dx, dy))
}

/// Vaonis smart telescope (Stellina, Vespera): INSTRUME 'vespera-60b545' / STELLINA by Vaonis.
pub fn is_vaonis(h: &fits::Header) -> bool {
    h.get_str("INSTRUME").is_some_and(|s| is_vaonis_name(&s))
        || h.get_str("TELESCOP").is_some_and(|s| is_vaonis_name(&s))
        || ["INSTRUME", "TELESCOP"].iter().any(|k| h.note(k).is_some_and(|c| c.to_ascii_lowercase().contains("vaonis")))
}

/// An INSTRUME / TELESCOP value of a Vaonis telescope.
pub fn is_vaonis_name(s: &str) -> bool {
    let s = s.trim().to_ascii_lowercase();
    s.starts_with("vespera") || s.starts_with("stellina") || s.contains("vaonis")
}

/// Load a frame as processed pixels (raw CFA kept as 1 plane) and its CFA.
pub fn load_raw(path: &Path, choice: CfaChoice) -> Result<(fits::FitsImage, Option<Cfa>), String> {
    let img = fits::read_fits(path)?;
    let cfa = raw_cfa(&img.header, img.planes, choice);
    Ok((img, cfa))
}

/// The colour pattern a frame is read with.
pub(crate) fn raw_cfa(h: &fits::Header, planes: usize, choice: CfaChoice) -> Option<Cfa> {
    if planes != 1 {
        return None;
    }
    match choice {
        CfaChoice::Auto => header_cfa(h),
        CfaChoice::Mono => None,
        CfaChoice::Force(c) => Some(c),
    }
}

pub fn analyze_frame(path: &Path, choice: CfaChoice, sigma: f32) -> Result<FrameInfo, String> {
    let (img, cfa) = load_raw(path, choice)?;
    let (w, h) = (img.w, img.h);
    let hd = img.header.clone();
    let hd = &hd;
    // in seconds: Vaonis gives EXPOSURE in ms ("/ [ms]"); read as seconds, 374 frames of 10 s
    // came to 1038 hours
    let exptime = hd.exposure_s().unwrap_or(1.0).max(1e-6);
    let n_sub = hd
        .get_i64("STACKCNT")
        .or_else(|| hd.get_i64("NCOMBINE"))
        .or_else(|| hd.get_i64("WZNSUBS"))
        .unwrap_or(1)
        .max(1) as u32;
    // DWARFLAB (Draco/Dwarf) stacks store the TOTAL exposure in EXPTIME
    let dwarf = is_dwarf(hd.get_str("ORIGIN").as_deref(), hd.get_str("TELESCOP").as_deref().or(hd.get_str("INSTRUME").as_deref()));
    // FitStack up to 0.6.8 also wrote the total into EXPTIME (recognisable by STACKMTH)
    let fitstack_old = hd.get_str("STACKMTH").map(|m| m.trim() == "KAPPA-SIGMA").unwrap_or(false) && hd.get_f64("TOTALEXP").is_none();
    let (exptime, dwarf_total) = if (dwarf || fitstack_old) && n_sub > 1 { (exptime / n_sub as f64, Some(exptime)) } else { (exptime, None) };
    let total_exp = hd
        .get_f64("TOTALEXP")
        .or_else(|| hd.get_f64("LIVETIME"))
        .or(dwarf_total)
        .unwrap_or(exptime * n_sub as f64);
    let ra = hd
        .get_str("RA")
        .and_then(|s| parse_sexa(&s, false))
        .or_else(|| hd.get_str("OBJCTRA").and_then(|s| parse_sexa(&s, true)));
    let dec = hd
        .get_str("DEC")
        .and_then(|s| parse_sexa(&s, false))
        .or_else(|| hd.get_str("OBJCTDEC").and_then(|s| parse_sexa(&s, false)));

    let mut img = img;
    let (chan_bg, chan_noise, hot) = if img.planes == 1 {
        let (m, s) = cfa::cfa_channel_stats(&img.data, w, h, cfa);
        let hot = cfa::hot_candidates(&img.data, w, h, cfa, &m, &s);
        // remove single-pixel spikes before star detection / thumbnail
        cfa::fix_pixels(&mut img.data, w, h, cfa, &hot);
        (m, s, hot)
    } else {
        let n = w * h;
        let mut m = [0f32; 3];
        let mut s = [0f32; 3];
        for c in 0..3 {
            let p = c.min(img.planes - 1);
            let st = cfa::robust_stats(img.data[p * n..(p + 1) * n].iter().step_by((n / 300_000).max(1)).copied());
            m[c] = st.0;
            s[c] = st.1;
        }
        (m, s, Vec::new())
    };

    // luminance for detection + colour preview for thumbnail
    // (the image itself where nothing has to be made from it: a colour stack is hundreds of MB)
    use std::borrow::Cow;
    let (lum, lw, lh, scale, col, cw, ch, cplanes): (Cow<[f32]>, usize, usize, usize, Option<Cow<[f32]>>, usize, usize, usize) = if let Some(c) = cfa {
        let (l, lw, lh) = cfa::bin2(&img.data, w, h);
        let (sp, sw, sh) = cfa::superpixel(&img.data, w, h, c);
        (l.into(), lw, lh, 2, Some(sp.into()), sw, sh, 3)
    } else if img.planes >= 3 {
        let n = w * h;
        let (r, g, b) = (&img.data[..n], &img.data[n..2 * n], &img.data[2 * n..3 * n]);
        let at = |i: usize| (r[i] + g[i] + b[i]) / 3.0;
        let col = Some(Cow::from(&img.data[..3 * n]));
        if n > 16_000_000 {
            // luminance and 2x2 mean in one go
            let (hw, hh) = (w / 2, h / 2);
            let mut l = vec![0f32; hw * hh];
            l.par_chunks_mut(hw.max(1)).enumerate().for_each(|(y, row)| {
                let (a, b) = (2 * y * w, (2 * y + 1) * w);
                for (x, o) in row.iter_mut().enumerate() {
                    *o = 0.25 * (at(a + 2 * x) + at(a + 2 * x + 1) + at(b + 2 * x) + at(b + 2 * x + 1));
                }
            });
            (l.into(), hw, hh, 2, col, w, h, 3)
        } else {
            let mut l = vec![0f32; n];
            l.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                for (x, o) in row.iter_mut().enumerate() {
                    *o = at(y * w + x);
                }
            });
            (l.into(), w, h, 1, col, w, h, 3)
        }
    } else if w * h > 16_000_000 {
        let (b, bw, bh) = cfa::bin2(&img.data, w, h);
        (b.into(), bw, bh, 2, None, bw, bh, 1)
    } else {
        (Cow::from(&img.data[..]), w, h, 1, None, w, h, 1)
    };
    // None: the preview is made from the luminance
    let col: &[f32] = col.as_deref().unwrap_or(&lum);

    let det = detect_stars(&lum, lw, lh, sigma, 600);
    let s = scale as f64;
    let off = (s - 1.0) / 2.0;
    let stars: Vec<Star> = det
        .stars
        .iter()
        // flux in full-resolution pixel units (the detection image may be a 2x2 average), so that
        // transparency ratios between CFA subs and RGB stacked files are comparable
        .map(|st| Star { x: st.x * s + off, y: st.y * s + off, fwhm: st.fwhm * scale as f32, flux: st.flux * (scale * scale) as f32, ..*st })
        .collect();
    let mut stars = stars;
    if let Some(c) = cfa {
        crate::stars::refine_centroids_cfa(&img.data, w, h, c, &mut stars);
    }
    let (fwhm, ell) = shape_stats(&stars);
    let (thumb, tw, th) = crate::stretch::downsample(col, cw, ch, cplanes, 256);
    let fd = ((cw.max(ch) as f64 / 256.0).ceil()).max(1.0);
    let col_scale = w as f64 / cw as f64;
    let tn = tw * th;
    let lum_small: Vec<f32> = (0..tn).map(|i| (0..cplanes).map(|c| thumb[c * tn + i]).sum::<f32>() / cplanes as f32).collect();
    let thumb = if cplanes == 1 {
        let mut t = thumb.clone();
        t.extend_from_slice(&thumb);
        t.extend_from_slice(&thumb);
        t
    } else {
        thumb
    };

    let small_rgb = thumb.clone();
    let valid = if cfa.is_none() { valid_rect(&img.data, w, h, img.planes) } else { None };
    Ok(FrameInfo {
        name: path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        path: path.to_path_buf(),
        w,
        h,
        planes: img.planes,
        cfa,
        exptime,
        n_sub,
        scale_deg: header_scale_deg(hd),
        total_exp,
        date_obs: hd.get_str("DATE-OBS"),
        ra,
        dec,
        filter: hd.get_str("FILTER"),
        instrument: hd.get_str("INSTRUME").or_else(|| hd.get_str("TELESCOP")),
        stars,
        n_stars: det.n_total,
        fwhm,
        ell,
        bg: det.bg,
        noise: det.noise,
        chan_bg,
        chan_noise,
        thumb,
        tw,
        th,
        hot,
        bg_grid: det.grid.clone(),
        bg_gw: det.gw,
        bg_gh: det.gh,
        bg_tile: det.tile,
        det_scale: scale,
        lum_small,
        small_rgb,
        sw: tw,
        sh: th,
        small_px: fd * col_scale,
        valid,
        mount: Some(Mount::of(hd)),
        stack_kind: if n_sub <= 1 { 0 } else if hd.get_i64("STACKCNT").is_some() { 1 } else { 2 },
        by_fitstack: hd.get_str("CREATOR").map(|c| is_own_creator(&c)).unwrap_or(false) || hd.get_str("STACKMTH").map(|m| m.trim() == "KAPPA-SIGMA").unwrap_or(false),
        is_dwarf: dwarf,
    })
}

/// Valid area of a non-CFA input: blocks touching the border that are empty (zeros / NaN) or much
/// noisier than the frame (rim of a stack covered by few subs) are cut off; returns the largest
/// rectangle without such blocks, or None when the whole frame is fine.
pub fn valid_rect(data: &[f32], w: usize, h: usize, planes: usize) -> Option<[usize; 4]> {
    const B: usize = 32;
    let (gw, gh) = (w / B, h / B);
    if gw < 8 || gh < 8 || data.len() < w * h {
        return None;
    }
    let n = w * h;
    let lum = |i: usize| -> f32 {
        let mut s = 0f32;
        for c in 0..planes.min(3) {
            s += data[c * n + i];
        }
        s / planes.min(3) as f32
    };
    let stats: Vec<(f32, f32)> = (0..gw * gh)
        .into_par_iter()
        .map(|k| {
            let (bx, by) = (k % gw, k / gw);
            let mut zeros = 0usize;
            let mut d: Vec<f32> = Vec::with_capacity(B * B);
            for y in by * B..(by + 1) * B {
                for x in bx * B..(bx + 1) * B - 1 {
                    let (a, b) = (lum(y * w + x), lum(y * w + x + 1));
                    if !a.is_finite() || a == 0.0 {
                        zeros += 1;
                        continue;
                    }
                    if b.is_finite() && b != 0.0 {
                        d.push((a - b).abs());
                    }
                }
            }
            let zf = zeros as f32 / (B * (B - 1)) as f32;
            let noise = if d.len() > 20 { cfa::median_of(&mut d) } else { f32::INFINITY };
            (zf, noise)
        })
        .collect();
    let mut ns: Vec<f32> = stats.iter().filter(|s| s.0 < 0.02 && s.1.is_finite()).map(|s| s.1).collect();
    if ns.len() < 16 {
        return None;
    }
    let med = cfa::median_of(&mut ns).max(1e-12);
    // a noisy rim is a band along an edge (few subs there): going inward from such a block, normal
    // blocks follow soon. A bright nebula touching the edge (more photon noise, not fewer subs)
    // stays noisy far inward; flooded as rim it cut the frame down to a sliver (0.8.4, M 42).
    let zero: Vec<bool> = stats.iter().map(|&(zf, nz)| zf > 0.02 || !nz.is_finite()).collect();
    let noisy: Vec<bool> = stats.iter().zip(&zero).map(|(&(_, nz), &z)| !z && nz > 1.8 * med).collect();
    let band = |g: usize| ((g as f32 * 0.2).ceil() as usize).max(2);
    let rim_like = |k: usize| -> bool {
        let (x, y) = (k % gw, k / gw);
        let good = |xx: usize, yy: usize| {
            let kk = yy * gw + xx;
            !zero[kk] && !noisy[kk]
        };
        let (bx, by) = (band(gw), band(gh));
        (x < bx && (x + 1..(bx + 1).min(gw)).any(|xx| good(xx, y)))
            || (gw - 1 - x < bx && (gw.saturating_sub(bx + 1)..x).any(|xx| good(xx, y)))
            || (y < by && (y + 1..(by + 1).min(gh)).any(|yy| good(x, yy)))
            || (gh - 1 - y < by && (gh.saturating_sub(by + 1)..y).any(|yy| good(x, yy)))
    };
    let bad: Vec<bool> = (0..gw * gh).map(|k| zero[k] || (noisy[k] && rim_like(k))).collect();
    // only bad blocks connected to the border count (bright nebula inside is fine)
    let mut rim = vec![false; gw * gh];
    let mut stack: Vec<usize> = Vec::new();
    for k in 0..gw * gh {
        let (x, y) = (k % gw, k / gw);
        if (x == 0 || y == 0 || x == gw - 1 || y == gh - 1) && bad[k] {
            rim[k] = true;
            stack.push(k);
        }
    }
    while let Some(k) = stack.pop() {
        let (x, y) = ((k % gw) as i64, (k / gw) as i64);
        for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
            let (xx, yy) = (x + dx, y + dy);
            if xx < 0 || yy < 0 || xx >= gw as i64 || yy >= gh as i64 {
                continue;
            }
            let kk = yy as usize * gw + xx as usize;
            if bad[kk] && !rim[kk] {
                rim[kk] = true;
                stack.push(kk);
            }
        }
    }
    if !rim.iter().any(|&r| r) {
        return None;
    }
    let good: Vec<u16> = rim.iter().map(|&r| if r { 0 } else { 1 }).collect();
    let (x, y, rw, rh) = crop_rect(&good, gw, gh, 1);
    if rw == 0 || rh == 0 {
        return None;
    }
    // one extra block of margin inside the cut, the partial last block counts as outside
    let x0 = ((x + 1) * B).min(w);
    let y0 = ((y + 1) * B).min(h);
    let x1 = ((x + rw).saturating_sub(1) * B).max(x0 + 1).min(w);
    let y1 = ((y + rh).saturating_sub(1) * B).max(y0 + 1).min(h);
    Some([x0, y0, x1, y1])
}

/// Pixels that are hot in at least `frac` of frames (same geometry as frames[0]).
pub fn build_hot_map(frames: &[&FrameInfo], frac: f32) -> Vec<u32> {
    if frames.is_empty() {
        return Vec::new();
    }
    let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for f in frames {
        for &i in &f.hot {
            *counts.entry(i).or_default() += 1;
        }
    }
    let need = ((frames.len() as f32 * frac).ceil() as u32).max(2);
    let mut v: Vec<u32> = counts.into_iter().filter(|&(_, c)| c >= need).map(|(i, _)| i).collect();
    v.sort();
    v
}

pub fn quality_score(f: &FrameInfo) -> f64 {
    if f.fwhm <= 0.0 {
        return 0.0;
    }
    f.n_stars as f64 / (f.fwhm as f64).max(0.5) / (1.0 + (f.ell as f64 - 1.0) * 2.0)
}

/// Reference frame: it fixes the canvas geometry and is the yardstick for the checks, so it should be
/// a typical native frame, not the deepest file. Subs are preferred over stacked files; among stacked
/// files those with the most common (sensor) size, not re-stacked by FitStack, ranked by quality.
pub fn choose_reference<T: std::borrow::Borrow<FrameInfo>>(frames: &[Option<T>]) -> Option<usize> {
    let all: Vec<(usize, &FrameInfo)> = frames.iter().enumerate().filter_map(|(i, f)| f.as_ref().map(|f| (i, f.borrow()))).collect();
    if all.is_empty() {
        return None;
    }
    let subs: Vec<(usize, &FrameInfo)> = all.iter().copied().filter(|(_, f)| f.n_sub <= 1).collect();
    if !subs.is_empty() {
        return subs.iter().max_by(|a, b| quality_score(a.1).total_cmp(&quality_score(b.1))).map(|x| x.0);
    }
    // only stacked files: most common size first, native (camera / other software) over FitStack re-stacks
    // (equally common sizes: one with a native file, then the larger; it was left to chance, and two
    // stacks of different sizes gave one or the other as the reference, differently at every start)
    let mut sizes: std::collections::BTreeMap<(usize, usize), (usize, bool)> = Default::default();
    for (_, f) in &all {
        let e = sizes.entry((f.w, f.h)).or_default();
        e.0 += 1;
        e.1 |= !f.by_fitstack;
    }
    let common = sizes.iter().max_by_key(|(k, v)| (v.0, v.1, k.0 * k.1)).map(|(k, _)| *k)?;
    let mut pool: Vec<(usize, &FrameInfo)> = all.iter().copied().filter(|(_, f)| (f.w, f.h) == common && !f.by_fitstack).collect();
    if pool.is_empty() {
        pool = all.iter().copied().filter(|(_, f)| (f.w, f.h) == common).collect();
    }
    // within native stacks of the same size, more stars (depth, transparency) and sharp round stars
    // make the best yardstick
    pool.iter().max_by(|a, b| quality_score(a.1).total_cmp(&quality_score(b.1))).map(|x| x.0)
}

fn ang_dist(a: &FrameInfo, b: &FrameInfo) -> Option<f64> {
    let (ra1, de1, ra2, de2) = (a.ra?, a.dec?, b.ra?, b.dec?);
    let (r1, d1, r2, d2) = (ra1.to_radians(), de1.to_radians(), ra2.to_radians(), de2.to_radians());
    let c = d1.sin() * d2.sin() + d1.cos() * d2.cos() * (r1 - r2).cos();
    Some(c.clamp(-1.0, 1.0).acos().to_degrees())
}

/// Limits for aligning `f` to `g`: the size of the pixels on the sky is known from the headers. The
/// same camera (instrument, frame size, header scale) gives the same size to a fraction of a
/// percent; other cameras as their headers say, whose nominal focal lengths are a few percent off.
/// Unknown: 0.8 to 1.25 as before.
pub fn align_opts(f: &FrameInfo, g: &FrameInfo) -> AlignOpts {
    let ok = |s: Option<f64>| s.filter(|v| v.is_finite() && *v > 0.0);
    let ratio = ok(f.scale_deg).zip(ok(g.scale_deg)).map(|(a, b)| a / b);
    let same = f.instrument.is_some() && f.instrument == g.instrument && (f.w, f.h) == (g.w, g.h) && ratio.is_none_or(|r| (r - 1.0).abs() < 0.005);
    let (lo, hi) = match ratio {
        _ if same => (0.985, 1.015),
        Some(r) if (0.5..2.0).contains(&r) => (r * 0.92, r * 1.08),
        _ => return AlignOpts::default(),
    };
    AlignOpts { scale_min: lo, scale_max: hi, ..Default::default() }
}

/// Align all frames to `ref_idx`. In mosaic mode, frames that do not overlap the
/// reference are chained through already-aligned neighbours.
pub fn align_all(
    frames: &[Option<FrameInfo>],
    ref_idx: usize,
    mosaic: bool,
    progress: &(dyn Fn(usize, usize) + Sync),
    cancel: &AtomicBool,
) -> Vec<Option<AlignResult>> {
    align_used(frames, None, ref_idx, mosaic, progress, cancel)
}

/// `align_all` where only the frames marked in `used` shape the mosaic: they alone chain to each
/// other and are adjusted together; the others are placed afterwards on top of that result without
/// moving it. So frames of other nights in the folder (excluded) no longer change where one
/// night's panels go: before 0.8.5 they took part in the chain and the adjustment, and a single
/// night came out different from the same night alone in its folder.
pub fn align_used(
    frames: &[Option<FrameInfo>],
    used: Option<&[bool]>,
    ref_idx: usize,
    mosaic: bool,
    progress: &(dyn Fn(usize, usize) + Sync),
    cancel: &AtomicBool,
) -> Vec<Option<AlignResult>> {
    let n = frames.len();
    let mut res: Vec<Option<AlignResult>> = vec![None; n];
    let Some(rf) = frames[ref_idx].as_ref() else { return res };
    res[ref_idx] = Some(AlignResult { t: Affine::identity(), n_match: rf.stars.len(), rms: 0.0, flux_ratio: 1.0, flux_local_min: 1.0 });
    let done = std::sync::atomic::AtomicUsize::new(1);
    let exp_norm = |f: &FrameInfo, g: &FrameInfo| f.exptime / g.exptime;
    let is_used = |i: usize| used.is_none_or(|u| u.get(i).copied().unwrap_or(true)) || i == ref_idx;

    // Pass 1: direct to reference
    let direct: Vec<(usize, Option<AlignResult>)> = (0..n)
        .into_par_iter()
        .filter(|&i| i != ref_idx)
        .map(|i| {
            if cancel.load(Ordering::Relaxed) {
                return (i, None);
            }
            let r = frames[i].as_ref().and_then(|f| {
                align(&f.stars, &rf.stars, &align_opts(f, rf)).map(|mut a| {
                    a.flux_ratio /= exp_norm(f, rf);
                    a.flux_local_min /= exp_norm(f, rf);
                    a
                })
            });
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            progress(d.min(n), n);
            (i, r)
        })
        .collect();
    for (i, r) in direct {
        res[i] = r;
    }
    if !mosaic {
        check_and_replace(frames, &mut res, ref_idx, progress, cancel);
        return res;
    }
    // the used frames chain among themselves and are adjusted together; the others' direct
    // results stay out of the adjustment
    let mut aside: Vec<(usize, AlignResult)> = Vec::new();
    for i in 0..n {
        if !is_used(i) {
            if let Some(a) = res[i].take() {
                aside.push((i, a));
            }
        }
    }
    chain_pending(frames, &mut res, ref_idx, &|i| is_used(i), &|j| is_used(j), false, progress, cancel);
    if !cancel.load(Ordering::Relaxed) {
        crate::mosaic::adjust(frames, ref_idx, &mut res, cancel);
    }
    for (i, a) in aside {
        res[i] = Some(a);
    }
    if used.is_some() {
        // then the others, through any aligned frame
        chain_pending(frames, &mut res, ref_idx, &|i| !is_used(i), &|_| true, false, progress, cancel);
    }
    if !cancel.load(Ordering::Relaxed) {
        check_and_replace(frames, &mut res, ref_idx, progress, cancel);
    }
    res
}

/// The frames `open` onto the ones that have a place already: on the reference, else (mosaic)
/// through neighbours, with the usual checks. The others keep their places.
pub(crate) fn place_by_stars(
    frames: &[Option<FrameInfo>],
    res: &mut Vec<Option<AlignResult>>,
    ref_idx: usize,
    open: &[bool],
    mosaic: bool,
    progress: &(dyn Fn(usize, usize) + Sync),
    cancel: &AtomicBool,
) {
    let Some(rf) = frames[ref_idx].as_ref() else { return };
    let direct: Vec<(usize, AlignResult)> = (0..frames.len())
        .into_par_iter()
        .filter(|&i| open[i])
        .filter_map(|i| {
            let f = frames[i].as_ref()?;
            let mut a = align(&f.stars, &rf.stars, &align_opts(f, rf))?;
            let e = f.exptime / rf.exptime;
            a.flux_ratio /= e;
            a.flux_local_min /= e;
            Some((i, a))
        })
        .collect();
    for (i, a) in direct {
        res[i] = Some(a);
    }
    if mosaic {
        chain_pending(frames, res, ref_idx, &|i| open[i], &|_| true, false, progress, cancel);
    }
    let before = res.clone();
    check_and_replace(frames, res, ref_idx, progress, cancel);
    for i in 0..res.len() {
        if !open[i] {
            res[i] = before[i];
        }
    }
}

/// Frames turned against the frames taken just before and after them: the camera does not turn
/// by itself, so the field's angle changes only slowly (an alt-az field rotation, a few degrees an
/// hour), or by 180 degrees at once (a meridian flip). A frame whose angle is more than 4 degrees
/// off from nearly all frames within 5 minutes of it (in a mosaic those are the other panels of
/// the same round, placed independently) is placed wrongly, however well it agrees with its
/// neighbours on the sky (a group placed by one false match agrees with itself).
pub fn rotation_outliers(frames: &[Option<FrameInfo>], res: &[Option<AlignResult>], ref_idx: usize) -> Vec<usize> {
    // angle, and whether stored mirrored (those are compared only with each other)
    let ang = |a: &AlignResult| -> (f64, bool) {
        let m = &a.t.m;
        let mir = m[0] * m[4] - m[1] * m[3] < 0.0;
        (if mir { (-m[3]).atan2(-m[0]).to_degrees() } else { m[3].atan2(m[0]).to_degrees() }, mir)
    };
    let pts: Vec<(usize, f64, (f64, bool))> = (0..frames.len())
        .filter_map(|i| {
            let f = frames[i].as_ref()?;
            let a = res[i]?;
            Some((i, frame_time(f)?, ang(&a)))
        })
        .collect();
    if pts.len() < 8 {
        return Vec::new();
    }
    let mut sorted = pts.clone();
    sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
    let wrap = |d: f64| ((d + 180.0).rem_euclid(360.0)) - 180.0;
    let mut out = Vec::new();
    for (k, &(i, t, (a, mir))) in sorted.iter().enumerate() {
        if i == ref_idx {
            continue;
        }
        let near: Vec<f64> = sorted[k.saturating_sub(40)..(k + 41).min(sorted.len())]
            .iter()
            .filter(|p| p.0 != i && (p.1 - t).abs() <= 300.0 && p.2 .1 == mir)
            .map(|p| p.2 .0)
            .collect();
        if near.len() < 4 {
            continue;
        }
        let agree = near.iter().filter(|&&b| wrap(b - a).abs() <= 4.0).count();
        if (agree as f64) < 0.25 * near.len() as f64 {
            out.push(i);
        }
    }
    if std::env::var("SFS_VERIFYDBG").is_ok() {
        eprintln!("ROTCHECK {} frames with times, turned: {:?}", pts.len(), out);
    }
    out
}

/// One frame for `turned_against_mount`: its angle on the reference, and from the header the
/// mount mode, the pointing (degrees), and for alt-az the parallactic angle (degrees).
#[derive(Clone, Debug)]
struct MountPt {
    i: usize,
    /// telescope (INSTRUME / TELESCOP): two telescopes hold their cameras at different angles
    scope: Option<String>,
    rot: f64,
    eq: bool,
    q: f64,
    ra: f64,
    dec: f64,
    t: f64,
}

/// Position angle (degrees, from north towards east) of the zenith at a pointing: what an alt-az
/// field turns with. `t`: Unix time; `ra`, `dec`, `lat`, `lon` (east positive) in degrees.
fn parallactic_deg(t: f64, ra: f64, dec: f64, lat: f64, lon: f64) -> f64 {
    let d = t / 86400.0 + 2440587.5 - 2451545.0;
    let lst = 280.46061837 + 360.98564736629 * d + lon;
    let (h, dec, lat) = ((lst - ra).to_radians(), dec.to_radians(), lat.to_radians());
    h.sin().atan2(lat.tan() * dec.cos() - dec.sin() * h.cos()).to_degrees()
}

/// Angle (degrees, towards east) of the direction to the pole at `p`, on the tangent plane around
/// `c`: 0 at `c`, about (offset in RA) x sin(dec) beside it. A camera that keeps north up shows
/// this turn against the reference: 3 degrees of sky east or west at dec 61 are 5.5 degrees.
fn north_angle_deg(c: (f64, f64), p: (f64, f64)) -> f64 {
    let e = if p.1 > 89.0 { -1e-3 } else { 1e-3 };
    let (a, b) = (sky_to_plane(c, p), sky_to_plane(c, (p.0, p.1 + e)));
    ((b.0 - a.0) * e.signum()).atan2((b.1 - a.1) * e.signum()).to_degrees()
}

fn wrap_deg(d: f64, period: f64) -> f64 {
    (d + period / 2.0).rem_euclid(period) - period / 2.0
}

/// The value with the least summed distance to the others (on a circle of `period`).
fn circ_median(v: &[f64], period: f64) -> f64 {
    let step = (v.len() / 200).max(1);
    let cost = |a: f64| v.iter().map(|x| wrap_deg(x - a, period).abs()).sum::<f64>();
    v.iter()
        .step_by(step)
        .map(|&a| (a, cost(a)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|a| a.0)
        .unwrap_or(0.0)
}

/// Which frames do not turn as their mount turns the field (see `mount_rotation_outliers`).
/// `c`: pointing of the reference.
fn turned_against_mount(pts: &[MountPt], c: (f64, f64)) -> Vec<usize> {
    let mut out = Vec::new();
    let mut scopes: Vec<&Option<String>> = pts.iter().map(|p| &p.scope).collect();
    scopes.sort();
    scopes.dedup();
    // each telescope by itself: next to the frames of another one, all of its frames would look
    // turned wrongly
    for (scope, eq) in scopes.into_iter().flat_map(|s| [(s, true), (s, false)]) {
        let g: Vec<&MountPt> = pts.iter().filter(|p| p.eq == eq && p.scope == *scope).collect();
        if g.len() < 6 {
            continue;
        }
        // a meridian flip turns an equatorial field by 180 degrees
        let period = if eq { 180.0 } else { 360.0 };
        // What is left of each angle after the turn expected from the header. The sign depends on
        // whether the rows are stored top or bottom first: the one that fits better.
        let (left, mid, med) = [-1.0f64, 1.0]
            .iter()
            .map(|&sg| {
                let r: Vec<f64> = g
                    .iter()
                    .map(|p| p.rot - sg * (north_angle_deg(c, (p.ra, p.dec)) + if eq { 0.0 } else { p.q }))
                    .collect();
                let mid = circ_median(&r, period);
                let mut dev: Vec<f64> = r.iter().map(|x| wrap_deg(x - mid, period).abs()).collect();
                dev.sort_by(|a, b| a.total_cmp(b));
                (r, mid, dev[dev.len() / 2])
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .unwrap();
        if std::env::var("SFS_VERIFYDBG").is_ok() {
            let dev = left.iter().map(|x| wrap_deg(x - mid, period).abs()).fold(0.0, f64::max);
            eprintln!("MOUNTCHECK {} {} frames: off by {med:.2} deg (median), {dev:.2} (most)", if eq { "eq" } else { "altaz" }, g.len());
        }
        // the header does not describe these frames: no verdict
        if med >= 3.0 {
            continue;
        }
        // A pole missed by a degree or two turns the field differently each night, more so near
        // the pole: 5 degrees, or what 2 degrees of misalignment give there.
        let limit = |p: &MountPt| if eq { (2.0 / p.dec.to_radians().cos().max(0.05)).max(5.0) } else { 8.0 };
        for (k, p) in g.iter().enumerate() {
            let off = wrap_deg(left[k] - mid, period).abs() > limit(p);
            // Within half an hour that turn is far below a degree: 2 degrees off the frames
            // taken around it is a wrong placement (equatorial only).
            let near: Vec<f64> = if eq && !off {
                (0..g.len()).filter(|&j| j != k && (g[j].t - p.t).abs() <= 1800.0).map(|j| left[j]).collect()
            } else {
                Vec::new()
            };
            let askew = near.len() >= 6 && {
                let m = circ_median(&near, period);
                let agree = near.iter().filter(|&&x| wrap_deg(x - m, period).abs() <= 1.0).count();
                agree * 4 >= near.len() * 3 && wrap_deg(left[k] - m, period).abs() > 2.0
            };
            if off || askew {
                out.push(p.i);
            }
        }
    }
    out.sort_unstable();
    out
}

/// Frames whose angle does not fit how the mount turns the field, from the header (Seestar:
/// EQMODE, SITELAT, SITELONG, RA/DEC, time). Equatorial: north keeps its angle in the camera
/// (nights included), or turns by 180 degrees at a meridian flip. Alt-az: the field turns with the
/// parallactic angle. In both, the panels of a mosaic are turned against each other as the
/// directions to the pole are (`north_angle_deg`). A group placed by one false match (a whole
/// night turned askew, say) agrees with itself and passes the other checks, but not this one.
/// When the header does not fit the frames as a whole, nothing is said.
pub fn mount_rotation_outliers(frames: &[Option<FrameInfo>], res: &[Option<AlignResult>], ref_idx: usize) -> Vec<usize> {
    let Some(c) = frames[ref_idx].as_ref().and_then(|f| Some((f.ra?, f.dec?))) else {
        return Vec::new();
    };
    let pts: Vec<MountPt> = (0..frames.len())
        .into_par_iter()
        .filter_map(|i| {
            let f = frames[i].as_ref()?;
            let m = res[i]?.t.m;
            if m[0] * m[4] - m[1] * m[3] < 0.0 {
                return None; // mirrored: not from such a mount
            }
            // (kept with the analysis: reading 1448 headers from a USB disk took 30 s)
            let h = f.mount.or_else(|| crate::fits::read_header(&f.path).ok().map(|(h, _)| Mount::of(&h)))?;
            let eq = h.eqmode? == 1;
            let (ra, dec, t) = (f.ra?, f.dec?, frame_time(f)?);
            if ang_dist_deg(c, (ra, dec)) > 60.0 {
                return None; // no sensible tangent plane
            }
            let q = if eq { 0.0 } else { parallactic_deg(t, ra, dec, h.lat?, h.lon?) };
            Some(MountPt { i, scope: f.instrument.clone(), rot: m[3].atan2(m[0]).to_degrees(), eq, q, ra, dec, t })
        })
        .collect();
    let mut out = turned_against_mount(&pts, c);
    out.retain(|&i| i != ref_idx);
    if std::env::var("SFS_VERIFYDBG").is_ok() {
        eprintln!("MOUNTCHECK turned {out:?}");
    }
    out
}

/// Cross-check, then try the frames it dropped once more through the frames that passed (each
/// placement confirmed by other frames there), and check again.
pub fn check_and_replace(frames: &[Option<FrameInfo>], res: &mut [Option<AlignResult>], ref_idx: usize, progress: &(dyn Fn(usize, usize) + Sync), cancel: &AtomicBool) {
    let names = |v: &[usize]| v.iter().take(20).map(|&i| frames[i].as_ref().map(|f| f.name.clone()).unwrap_or_default()).collect::<Vec<_>>();
    let mut bad = verify_alignments(frames, res, ref_idx);
    let mut turned = rotation_outliers(frames, res, ref_idx);
    turned.extend(mount_rotation_outliers(frames, res, ref_idx));
    turned.sort_unstable();
    turned.dedup();
    if !turned.is_empty() {
        crate::gpu::log(&format!("alignment check: {} frame(s) turned wrongly (against the frames taken around them, or the mount): {:?}", turned.len(), names(&turned)));
        for &i in &turned {
            res[i] = None;
        }
        bad.extend(turned);
        bad.sort_unstable();
        bad.dedup();
    }
    if bad.is_empty() || cancel.load(Ordering::Relaxed) {
        return;
    }
    crate::gpu::log(&format!("alignment check: {} frame(s) placed wrongly, placing them again: {:?}", bad.len(), names(&bad)));
    let set: std::collections::HashSet<usize> = bad.iter().copied().collect();
    chain_pending(frames, res, ref_idx, &|i| set.contains(&i), &|j| !set.contains(&j), true, progress, cancel);
    let mut bad2 = verify_alignments(frames, res, ref_idx);
    for i in rotation_outliers(frames, res, ref_idx).into_iter().chain(mount_rotation_outliers(frames, res, ref_idx)) {
        res[i] = None;
        bad2.push(i);
    }
    bad2.sort_unstable();
    bad2.dedup();
    let placed = bad.iter().filter(|&&i| res[i].is_some()).count();
    crate::gpu::log(&format!("alignment check: {placed} of them placed again; dropped now: {} {:?}", bad2.len(), names(&bad2)));
}

/// Colour filter of frames that are stored mirrored against the reference (found by the
/// alignment): software that writes the rows (or columns) the other way round may keep the
/// header's Bayer pattern, which then no longer fits the stored pixels. For each such frame the
/// medians of the four 2x2 sites are compared with the reference's, as they are and with the
/// pattern moved by a row, a column or both; a clearly better fit gives that frame's pattern.
/// Such frames are analysed again with it (the star detection had hot-pixel repair for the wrong
/// pattern) and aligned again to the reference. Returns (frame, new analysis, new alignment).
pub fn mirrored_cfa_fix(
    frames: &[Option<FrameInfo>],
    res: &[Option<AlignResult>],
    ref_idx: usize,
    choice: CfaChoice,
    sigma: f32,
) -> Vec<(usize, FrameInfo, Option<AlignResult>)> {
    let Some(rf) = frames.get(ref_idx).and_then(|f| f.as_ref()) else { return Vec::new() };
    let Some(rc) = rf.cfa else { return Vec::new() };
    let mirrored: Vec<usize> = (0..frames.len())
        .filter(|&i| {
            frames[i].as_ref().is_some_and(|f| f.cfa.is_some())
                && res[i].is_some_and(|a| {
                    let m = &a.t.m;
                    m[0] * m[4] - m[1] * m[3] < 0.0
                })
        })
        .collect();
    if mirrored.is_empty() {
        return Vec::new();
    }
    // site medians in storage order, as colour (0..3) per site: sky, mostly
    let sites = |raw: &[f32], w: usize, h: usize| -> [f32; 4] {
        let mut v: [Vec<f32>; 4] = Default::default();
        let cells = (w / 2) * (h / 2);
        let st = ((cells / 100_000).max(1) as f64).sqrt().ceil() as usize;
        for cy in (0..h / 2).step_by(st) {
            for cx in (0..w / 2).step_by(st) {
                for k in 0..4 {
                    let x = 2 * cx + (k & 1);
                    let y = 2 * cy + (k >> 1);
                    let p = raw[y * w + x];
                    if p.is_finite() {
                        v[k].push(p);
                    }
                }
            }
        }
        let mut out = [0f32; 4];
        for k in 0..4 {
            out[k] = if v[k].is_empty() { 0.0 } else { crate::cfa::median_of(&mut v[k]) };
        }
        out
    };
    // the reference's colour per site -> colour levels R, G, B
    let Ok((rimg, _)) = load_raw(&rf.path, choice) else { return Vec::new() };
    let rs = sites(&rimg.data, rimg.w, rimg.h);
    let mut lev = [0f32; 3];
    let mut cnt = [0f32; 3];
    for k in 0..4 {
        let c = rc.color(k & 1, k >> 1);
        lev[c] += rs[k];
        cnt[c] += 1.0;
    }
    for c in 0..3 {
        lev[c] /= cnt[c].max(1.0);
    }
    let mean = (lev[0] + lev[1] + lev[2]) / 3.0;
    if mean <= 0.0 {
        return Vec::new();
    }
    mirrored
        .par_iter()
        .filter_map(|&i| {
            let f = frames[i].as_ref()?;
            let fc = f.cfa?;
            let (img, _) = load_raw(&f.path, choice).ok()?;
            let fs = sites(&img.data, img.w, img.h);
            let fm = fs.iter().sum::<f32>() / 4.0;
            if fm <= 0.0 {
                return None;
            }
            // distance of the frame's sites from the reference's colours under a pattern
            let dist = |p: Cfa| -> f32 { (0..4).map(|k| (fs[k] / fm - lev[p.color(k & 1, k >> 1)] / mean).powi(2)).sum::<f32>().sqrt() };
            // the two green sites of a pattern read alike (whatever the sky's colour): this tells
            // a pattern moved by one row or column (greens on red and blue) from the right one
            let gdiff = |p: Cfa| -> f32 {
                let g: Vec<f32> = (0..4).filter(|&k| p.color(k & 1, k >> 1) == 1).map(|k| fs[k]).collect();
                (g[0] - g[1]).abs() / fm
            };
            let (g0, g1) = (gdiff(fc), gdiff(fc.shifted(0, 1)));
            let cand: Vec<Cfa> = if g0 > 0.01 && g1 < 0.5 * g0 {
                // moved by a row or a column: red and blue told apart by the reference's colours;
                // a row first (rows written the other way round is the usual case)
                let (a, b) = (fc.shifted(0, 1), fc.shifted(1, 0));
                if std::env::var("SFS_VERIFYDBG").is_ok() {
                    eprintln!("  row {:.4} col {:.4}", dist(a), dist(b));
                }
                vec![if dist(b) < 0.3 * dist(a) { b } else { a }]
            } else if g1 > 0.01 && g0 < 0.5 * g1 {
                // greens fit: only red and blue may be swapped (pattern turned over)
                let b = fc.shifted(1, 1);
                if dist(b) < 0.4 * dist(fc) && dist(fc) > 0.03 { vec![b] } else { vec![] }
            } else {
                vec![]
            };
            if std::env::var("SFS_VERIFYDBG").is_ok() {
                eprintln!("CFA {} g {g0:.4}/{g1:.4} dist {:.4} -> {:?}", f.name, dist(fc), cand.first().map(|c| c.name()));
            }
            let best = *cand.first()?;
            if best == fc {
                return None;
            }
            drop(img);
            let mut nf = analyze_frame(&f.path, CfaChoice::Force(best), sigma).ok()?;
            nf.name = f.name.clone();
            let al = align(&nf.stars, &rf.stars, &align_opts(&nf, rf)).map(|mut a| {
                let e = nf.exptime / rf.exptime;
                a.flux_ratio /= e;
                a.flux_local_min /= e;
                a
            });
            Some((i, nf, al))
        })
        .collect()
}

/// Cross-check of the alignment: a correctly placed frame has its stars where the other frames
/// covering the same sky have theirs. A frame placed by a false match (rotated, shifted: e.g. a
/// copy of the Horsehead turned 180 degrees in a corner of the stack) agrees with the reference
/// it was matched to, by chance, but with hardly any of the frames around it. For each frame the
/// share of its bright stars found again (2.5 px) in up to 12 frames that overlap it, spread over
/// the sequence; a frame far below the usual share is not aligned. Returns the frames dropped.
pub fn verify_alignments(frames: &[Option<FrameInfo>], res: &mut [Option<AlignResult>], ref_idx: usize) -> Vec<usize> {
    let n = frames.len();
    let placed: Vec<usize> = (0..n).filter(|&i| res[i].is_some() && frames[i].is_some()).collect();
    if placed.len() < 6 {
        return Vec::new();
    }
    let t0 = std::time::Instant::now();
    const NS: usize = 120; // bright stars per frame
    // generous: frames placed a few pixels off (distortion at the edge of a mosaic panel, a chain
    // over several nights) still agree; a false match is off by far more and agrees with nothing
    // (0.8.5 used 2.5 px and dropped hundreds of good frames of a three-night mosaic)
    const TOL: f64 = 10.0;
    const CELL: f64 = 10.0;
    // stars on the reference, and a grid per frame for lookup
    let mapped: Vec<Vec<(f64, f64)>> = (0..n)
        .into_par_iter()
        .map(|i| match (&frames[i], res[i]) {
            (Some(f), Some(a)) => f.stars.iter().take(NS).map(|s| a.t.apply(s.x, s.y)).collect(),
            _ => Vec::new(),
        })
        .collect();
    let grids: Vec<std::collections::HashMap<(i64, i64), Vec<u16>>> = mapped
        .par_iter()
        .map(|st| {
            let mut g: std::collections::HashMap<(i64, i64), Vec<u16>> = std::collections::HashMap::new();
            for (k, &(x, y)) in st.iter().enumerate() {
                g.entry(((x / CELL).floor() as i64, (y / CELL).floor() as i64)).or_default().push(k as u16);
            }
            g
        })
        .collect();
    let centre = |i: usize| {
        let f = frames[i].as_ref().unwrap();
        res[i].unwrap().t.apply(f.w as f64 / 2.0, f.h as f64 / 2.0)
    };
    let centres: Vec<(f64, f64)> = (0..n).map(|i| if res[i].is_some() && frames[i].is_some() { centre(i) } else { (f64::NAN, f64::NAN) }).collect();
    let inv: Vec<Option<Affine>> = (0..n).map(|i| res[i].map(|a| a.t.inverse())).collect();
    // share of i's stars inside j's frame that j has too
    let share = |i: usize, j: usize| -> Option<f64> {
        let fj = frames[j].as_ref().unwrap();
        let ij = inv[j].unwrap();
        let (mut inside, mut hit) = (0usize, 0usize);
        for &(x, y) in &mapped[i] {
            let (u, v) = ij.apply(x, y);
            if u < 8.0 || v < 8.0 || u > fj.w as f64 - 8.0 || v > fj.h as f64 - 8.0 {
                continue;
            }
            inside += 1;
            let (cx, cy) = ((x / CELL).floor() as i64, (y / CELL).floor() as i64);
            let found = (-1..=1).any(|dy| {
                (-1..=1).any(|dx| {
                    grids[j].get(&(cx + dx, cy + dy)).is_some_and(|ks| {
                        ks.iter().any(|&k| {
                            let (a, b) = mapped[j][k as usize];
                            (a - x).hypot(b - y) <= TOL
                        })
                    })
                })
            });
            if found {
                hit += 1;
            }
        }
        (inside >= 10).then(|| hit as f64 / inside as f64)
    };
    // share of i's stars that lie inside j's frame (overlap), without matching
    let inside_share = |i: usize, j: usize| -> f64 {
        let fj = frames[j].as_ref().unwrap();
        let ij = inv[j].unwrap();
        let k = mapped[i]
            .iter()
            .filter(|&&(x, y)| {
                let (u, v) = ij.apply(x, y);
                u >= 8.0 && v >= 8.0 && u <= fj.w as f64 - 8.0 && v <= fj.h as f64 - 8.0
            })
            .count();
        k as f64 / mapped[i].len().max(1) as f64
    };
    // for each frame up to 16 frames that overlap it well, spread over the sequence, and the
    // share of its stars each of them has too
    let edges: Vec<Vec<(usize, f64)>> = placed
        .par_iter()
        .map(|&i| {
            let fi = frames[i].as_ref().unwrap();
            let (cx, cy) = centres[i];
            let ri = (fi.w as f64).hypot(fi.h as f64) / 2.0;
            let near: Vec<usize> = placed
                .iter()
                .copied()
                .filter(|&j| {
                    let fj = frames[j].as_ref().unwrap();
                    j != i && (centres[j].0 - cx).hypot(centres[j].1 - cy) < ri + (fj.w as f64).hypot(fj.h as f64) / 2.0
                })
                .collect();
            let mut out: Vec<(usize, f64)> = Vec::new();
            let step = (near.len() / 48).max(1);
            // spread over the sequence (that links the panels of a mosaic to each other). The
            // sampling can miss the frames that really overlap this one when the panels repeat in
            // step with it, and a frame without partners would be dropped: then the nearest ones
            let mut order: Vec<usize> = (0..near.len()).step_by(step).map(|q| near[q]).collect();
            let spread = order.len();
            if step > 1 {
                let mut by: Vec<(f64, usize)> = near.iter().map(|&j| ((centres[j].0 - cx).hypot(centres[j].1 - cy), j)).collect();
                by.sort_by(|a, b| a.0.total_cmp(&b.0));
                order.extend(by.iter().take(48).map(|x| x.1));
            }
            for (q, j) in order.into_iter().enumerate() {
                if q >= spread && (out.len() >= 4 || out.iter().any(|x| x.0 == j)) {
                    continue;
                }
                if inside_share(i, j) < 0.08 {
                    continue;
                }
                if let Some(v) = share(i, j) {
                    out.push((j, v));
                }
                if out.len() >= 16 {
                    break;
                }
            }
            out
        })
        .collect();
    // usual agreement: each frame's best partner (a wrongly placed group, even a large one, does
    // not pull this down - its frames agree among themselves)
    let mut all: Vec<f64> = edges.iter().filter_map(|e| e.iter().map(|x| x.1).reduce(f64::max)).collect();
    if all.len() < 6 {
        return Vec::new();
    }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let typical = all[all.len() / 2];
    if typical < 0.3 {
        return Vec::new(); // too few stars agree anywhere to judge
    }
    let limit = (0.4 * typical).max(0.15);
    // frames that agree are joined; whatever is not joined to the reference's group, while it
    // overlaps frames of that group, is placed wrongly (a falsely matched group agrees within
    // itself, so a vote per frame is not enough)
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for (a, &i) in placed.iter().enumerate() {
        for &(j, v) in &edges[a] {
            if v >= limit {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                if ri != rj {
                    parent[ri] = rj;
                }
            }
        }
    }
    let root = find(&mut parent, ref_idx);
    let in_main: Vec<bool> = (0..n).map(|i| find(&mut parent, i) == root).collect();
    if std::env::var("SFS_VERIFYDBG").is_ok() {
        eprintln!(
            "VERIFY typical {typical:.3} limit {limit:.3} edges {} main {} of {}  {:.2}s",
            all.len(),
            placed.iter().filter(|&&i| in_main[i]).count(),
            placed.len(),
            t0.elapsed().as_secs_f64()
        );
    }
    // everything outside the reference's group goes: a frame placed rightly agrees with the
    // frames it was matched to (they overlap, by 8 % at least), so it is joined; a false place
    // agrees with nobody there, or lies where no frame is (an empty corner), or only with frames
    // placed by the same false match
    let mut dropped: Vec<usize> = placed.iter().copied().filter(|&i| !in_main[i]).collect();
    dropped.sort_unstable();
    for &i in &dropped {
        res[i] = None;
    }
    dropped
}

/// How well a frame placed by `t` agrees with frames already placed (`others`, with their
/// transforms): per other frame the share of its bright stars (inside that frame) that have a
/// star of the other within 10 px; the median over the others that overlap enough to tell.
fn placement_agrees(fi: &FrameInfo, t: &Affine, others: &[(&FrameInfo, Affine)]) -> Option<f64> {
    let pts: Vec<(f64, f64)> = fi.stars.iter().take(120).map(|s| t.apply(s.x, s.y)).collect();
    let mut v: Vec<f64> = Vec::new();
    for (g, tg) in others {
        let ig = tg.inverse();
        let gs: Vec<(f64, f64)> = g.stars.iter().take(400).map(|s| (s.x, s.y)).collect();
        let (mut inside, mut hit) = (0usize, 0usize);
        for &(x, y) in &pts {
            let (u, w) = ig.apply(x, y);
            if u < 8.0 || w < 8.0 || u > g.w as f64 - 8.0 || w > g.h as f64 - 8.0 {
                continue;
            }
            inside += 1;
            if gs.iter().any(|&(a, b)| (a - u).abs() <= 10.0 && (b - w).abs() <= 10.0 && (a - u).hypot(b - w) <= 10.0) {
                hit += 1;
            }
        }
        if inside >= 10 {
            v.push(hit as f64 / inside as f64);
        }
    }
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    Some(v[v.len() / 2])
}

/// Chain the frames `pending(i)` that are not aligned yet through aligned frames `anchor(j)`
/// (nearest on the sky first), round by round until none more can be placed.
fn chain_pending(
    frames: &[Option<FrameInfo>],
    res: &mut [Option<AlignResult>],
    ref_idx: usize,
    pending_ok: &(dyn Fn(usize) -> bool + Sync),
    anchor_ok: &(dyn Fn(usize) -> bool + Sync),
    confirmed_only: bool,
    progress: &(dyn Fn(usize, usize) + Sync),
    cancel: &AtomicBool,
) {
    let n = frames.len();
    let exp_norm = |f: &FrameInfo, g: &FrameInfo| f.exptime / g.exptime;
    loop {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let pending: Vec<usize> = (0..n).filter(|&i| res[i].is_none() && frames[i].is_some() && pending_ok(i)).collect();
        if pending.is_empty() {
            break;
        }
        let aligned: Vec<usize> = (0..n).filter(|&i| res[i].is_some() && anchor_ok(i)).collect();
        let snapshot = res.to_vec();
        let found: Vec<(usize, AlignResult)> = pending
            .par_iter()
            .filter_map(|&i| {
                let f = frames[i].as_ref()?;
                let mut cands: Vec<(f64, usize)> = aligned
                    .iter()
                    .filter(|&&j| j != ref_idx)
                    .map(|&j| {
                        let g = frames[j].as_ref().unwrap();
                        let d = ang_dist(f, g).unwrap_or((i as f64 - j as f64).abs() * 1e-3);
                        (d, j)
                    })
                    .collect();
                cands.sort_by(|a, b| a.0.total_cmp(&b.0));
                // try nearest anchors, but spread across distinct positions
                let mut tried = 0;
                let mut used_pos: Vec<(f64, f64)> = Vec::new();
                for (_, j) in cands {
                    if tried >= 10 {
                        break;
                    }
                    let g = frames[j].as_ref().unwrap();
                    let aj = snapshot[j].unwrap();
                    let c = aj.t.apply(g.w as f64 / 2.0, g.h as f64 / 2.0);
                    if used_pos.iter().any(|p| (p.0 - c.0).abs() < g.w as f64 * 0.05 && (p.1 - c.1).abs() < g.h as f64 * 0.05) {
                        continue;
                    }
                    used_pos.push(c);
                    tried += 1;
                    if let Some(a) = align(&f.stars, &g.stars, &align_opts(f, g)) {
                        if std::env::var("ALIGNDBG").is_ok() {
                            eprintln!("ALIGNDBG {i} via {j}: rot {:.2} n {} rms {:.2} -> total rot {:.2}", a.t.rotation_deg(), a.n_match, a.rms, aj.t.compose(&a.t).rotation_deg());
                        }
                        // confirmed by other placed frames there, if any: a false match through
                        // one anchor agrees with nobody else, and the next anchor is tried
                        let t = aj.t.compose(&a.t);
                        let c = t.apply(f.w as f64 / 2.0, f.h as f64 / 2.0);
                        let rf = (f.w as f64).hypot(f.h as f64) / 2.0;
                        let mut near: Vec<(f64, usize)> = aligned
                            .iter()
                            .copied()
                            .filter(|&k| k != j)
                            .filter_map(|k| {
                                let gk = frames[k].as_ref()?;
                                let ck = snapshot[k]?.t.apply(gk.w as f64 / 2.0, gk.h as f64 / 2.0);
                                let d = (ck.0 - c.0).hypot(ck.1 - c.1);
                                (d < 0.8 * (rf + (gk.w as f64).hypot(gk.h as f64) / 2.0)).then_some((d, k))
                            })
                            .collect();
                        near.sort_by(|a, b| a.0.total_cmp(&b.0));
                        let others: Vec<(&FrameInfo, Affine)> =
                            near.iter().step_by((near.len() / 6).max(1)).take(6).map(|&(_, k)| (frames[k].as_ref().unwrap(), snapshot[k].unwrap().t)).collect();
                        // placing a frame again (it was found wrong): only where frames agree
                        // with it - a false place in an empty corner has nobody to disagree
                        match placement_agrees(f, &t, &others) {
                            Some(v) if v < 0.15 => continue,
                            None if confirmed_only => continue,
                            _ => {}
                        }
                        return Some((
                            i,
                            AlignResult {
                                t: aj.t.compose(&a.t),
                                n_match: a.n_match,
                                rms: a.rms,
                                flux_ratio: a.flux_ratio / exp_norm(f, g) * aj.flux_ratio,
                                flux_local_min: a.flux_local_min / exp_norm(f, g) * aj.flux_ratio,
                            },
                        ));
                    }
                }
                None
            })
            .collect();
        if found.is_empty() {
            break;
        }
        for (i, a) in found {
            res[i] = Some(a);
        }
        let d = res.iter().filter(|r| r.is_some()).count();
        progress(d, n);
    }
}

#[derive(Clone, Debug)]
pub struct Thresholds {
    pub min_star_ratio: f32,
    pub max_fwhm_ratio: f32,
    pub min_transparency: f32,
    pub max_bg_rise: f32, // in units of reference noise
    pub max_ell: f32,
    pub max_cloud: f32,       // background structure vs reference, in units of pixel noise
    pub min_local_tr: f32,    // worst-cell transparency
    pub max_haze: f32,        // faint large-scale background structure vs reference, per-mille of background
    pub max_noise: f32,       // sky noise vs reference (exposure-normalized), ratio
}

impl Default for Thresholds {
    fn default() -> Self {
        Thresholds::preset(1)
    }
}

/// Strictness presets for the rejection thresholds: 0 Low, 1 Mid (= default), 2 High, 3 Very high.
pub const PRESET_COUNT: usize = 4;

impl Thresholds {
    pub fn preset(level: usize) -> Thresholds {
        let v: [[f32; 9]; PRESET_COUNT] = [
            // stars, fwhm, transp, bg rise, ell, cloud, local tr, haze, noise
            // haze (0.7.8): frames rejected for haze alone, added back to the stack, lowered the noise as
            // much as clear frames and did not make the background less even (NGC 2238 +13 frames:
            // noise -21 %, unevenness -18 %; M 101 +9: -19 %, -13 %; M 42 +3: -5 %, 0 %; IC 1805 mosaic
            // +3: -5 %, +6 %); their haze values were 0.8-1.9. The local background matching removes
            // what the haze metric sees. Before: 1.2 / 0.8 / 0.6 / 0.45 (see OLD_HAZE).
            [0.35, 1.8, 0.60, 45.0, 1.8, 0.8, 0.55, 3.0, 1.8],
            [0.50, 1.5, 0.75, 30.0, 1.6, 0.5, 0.70, 2.0, 1.5],
            [0.60, 1.35, 0.82, 20.0, 1.45, 0.4, 0.78, 1.2, 1.35],
            [0.70, 1.2, 0.88, 12.0, 1.3, 0.3, 0.85, 0.8, 1.2],
        ];
        let v = v[level.min(PRESET_COUNT - 1)];
        Thresholds {
            min_star_ratio: v[0],
            max_fwhm_ratio: v[1],
            min_transparency: v[2],
            max_bg_rise: v[3],
            max_ell: v[4],
            max_cloud: v[5],
            min_local_tr: v[6],
            max_haze: v[7],
            max_noise: v[8],
        }
    }

    /// Settings saved before 0.7.8 that equal a preset with its old haze limit: that preset as it is
    /// now (the user picked a strictness, not a haze value). Anything else is kept as it is.
    pub fn migrate_haze(self) -> Thresholds {
        const OLD_HAZE: [f32; PRESET_COUNT] = [1.2, 0.8, 0.6, 0.45];
        for (l, &h) in OLD_HAZE.iter().enumerate() {
            let p = Thresholds::preset(l);
            if (self.max_haze - h).abs() < 1e-3 && (Thresholds { max_haze: p.max_haze, ..self.clone() }).which_preset() == Some(l) {
                return p;
            }
        }
        self
    }

    /// The preset these thresholds equal, if any (None: edited by hand).
    pub fn which_preset(&self) -> Option<usize> {
        let a = |x: f32, y: f32| (x - y).abs() <= 1e-3 * y.abs().max(1.0);
        (0..PRESET_COUNT).find(|&l| {
            let p = Thresholds::preset(l);
            a(self.min_star_ratio, p.min_star_ratio)
                && a(self.max_fwhm_ratio, p.max_fwhm_ratio)
                && a(self.min_transparency, p.min_transparency)
                && a(self.max_bg_rise, p.max_bg_rise)
                && a(self.max_ell, p.max_ell)
                && a(self.max_cloud, p.max_cloud)
                && a(self.min_local_tr, p.min_local_tr)
                && a(self.max_haze, p.max_haze)
                && a(self.max_noise, p.max_noise)
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Reason {
    LoadError,
    AlignFail,
    FewStars,
    Fwhm,
    Transparency,
    Background,
    Elongation,
    Cloud,
    LocalTransparency,
    Haze,
    Noise,
}

impl Reason {
    pub fn short(&self) -> &'static str {
        match self {
            Reason::LoadError => tr("読込×", "load×"),
            Reason::AlignFail => tr("位置×", "align×"),
            Reason::FewStars => tr("星数", "stars"),
            Reason::Fwhm => "FWHM",
            Reason::Transparency => tr("透明度", "transp."),
            Reason::Background => tr("背景", "bg"),
            Reason::Elongation => tr("流れ", "trail"),
            Reason::Cloud => tr("雲", "cloud"),
            Reason::LocalTransparency => tr("局所透明", "local"),
            Reason::Haze => tr("もや", "haze"),
            Reason::Noise => tr("ノイズ", "noise"),
        }
    }
    pub fn label(&self) -> &'static str {
        match self {
            Reason::LoadError => tr("読込失敗", "Load failed"),
            Reason::AlignFail => tr("位置合わせ失敗", "Not aligned"),
            Reason::FewStars => tr("星数低下", "Few stars"),
            Reason::Fwhm => tr("星像肥大", "Large FWHM"),
            Reason::Transparency => tr("透明度低下(雲)", "Low transparency (cloud)"),
            Reason::Background => tr("背景上昇", "Bright background"),
            Reason::Elongation => tr("星像流れ", "Trailed stars"),
            Reason::Cloud => tr("雲(背景むら)", "Clouds (uneven background)"),
            Reason::LocalTransparency => tr("局所透明度低下", "Low local transparency"),
            Reason::Haze => tr("もや(淡い背景むら)", "Haze (faint unevenness)"),
            Reason::Noise => tr("ノイズ大(月・薄明)", "High noise (moon/twilight)"),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Verdict {
    pub ok: bool,
    /// star-flux ratio of this frame's filter to the reference filter (0 = same filter)
    pub filter_ratio: f32,
    pub reasons: Vec<Reason>,
    pub group: usize,
    pub star_ratio: f32,
    pub fwhm_ratio: f32,
    pub transparency: f32,
    pub bg_rise: f32,
    pub cloud: f32,
    pub local_tr: f32,
    /// faint background structure vs reference, per-mille of the background
    pub haze: f32,
    /// haze measured against another night (stack without a same-night partner)
    pub haze_cross: bool,
    /// sky noise vs the photometric reference, exposure-normalized (bright moon / twilight)
    pub noise_ratio: f32,
}

/// Evaluate frames. Each frame is compared against the reference of its mosaic panel group.
pub fn evaluate(
    frames: &[Option<FrameInfo>],
    aligns: &[Option<AlignResult>],
    ref_idx: usize,
    th: &Thresholds,
    mosaic: bool,
) -> Vec<Verdict> {
    let n = frames.len();
    let mut group = vec![usize::MAX; n];
    let mut group_ref: Vec<usize> = Vec::new();
    if let Some(rf) = frames[ref_idx].as_ref() {
        let tol = rf.w.min(rf.h) as f64 * 0.25;
        let mut centers: Vec<(f64, f64)> = Vec::new();
        let mut order: Vec<usize> = (0..n).filter(|&i| aligns[i].is_some()).collect();
        order.sort_by_key(|&i| if i == ref_idx { 0 } else { 1 });
        for i in order {
            let f = frames[i].as_ref().unwrap();
            let c = if mosaic { aligns[i].unwrap().t.apply(f.w as f64 / 2.0, f.h as f64 / 2.0) } else { (0.0, 0.0) };
            let g = centers.iter().position(|p| (p.0 - c.0).hypot(p.1 - c.1) < tol);
            let g = match g {
                Some(g) => g,
                None => {
                    centers.push(c);
                    group_ref.push(i);
                    centers.len() - 1
                }
            };
            group[i] = g;
            // best frame of group becomes group reference (ref frame stays for its own group)
            if group_ref[g] != ref_idx {
                let cur = frames[group_ref[g]].as_ref().unwrap();
                if quality_score(f) > quality_score(cur) {
                    group_ref[g] = i;
                }
            }
        }
    }
    // background reference per group for the cloud/haze metrics: among the best-quality frames, the one
    // whose background is most typical (smallest median haze against other frames of the group), so that
    // a frame taken in haze never becomes the yardstick
    // ... and per night: background structure (light pollution, gradients) differs from night to night,
    // so each night is judged against its own most typical frame
    let night: Vec<usize> = {
        let mut ts: Vec<(f64, usize)> = (0..n).filter_map(|i| frames[i].as_ref().and_then(frame_time).map(|t| (t, i))).collect();
        ts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut id = vec![0usize; n];
        let mut cur = 0usize;
        for k in 0..ts.len() {
            if k > 0 && ts[k].0 - ts[k - 1].0 > 4.0 * 3600.0 && std::env::var("FS_ONE_NIGHT").is_err() {
                cur += 1;
            }
            id[ts[k].1] = cur;
        }
        // frames without a time are a group of their own (not silently part of the first night)
        let mut timed = vec![false; n];
        for &(_, i) in &ts {
            timed[i] = true;
        }
        for i in 0..n {
            if !timed[i] {
                id[i] = cur + 1;
            }
        }
        id
    };
    // ... and per filter: the sky through IRCUT and LP differs in level and structure, so a frame is
    // compared with a typical frame of its own filter from the same night
    let filt = |i: usize| frames[i].as_ref().and_then(|f| f.filter.clone());
    // overlap fraction of frame i with the footprint of group g's reference (axis-aligned estimate)
    let overlap_with = |i: usize, g: usize| -> f64 {
        let (fi, fr) = (frames[i].as_ref().unwrap(), frames[group_ref[g]].as_ref().unwrap());
        let ci = aligns[i].unwrap().t.apply(fi.w as f64 / 2.0, fi.h as f64 / 2.0);
        let cr = aligns[group_ref[g]].unwrap().t.apply(fr.w as f64 / 2.0, fr.h as f64 / 2.0);
        let ox = (fr.w as f64 - (ci.0 - cr.0).abs()).max(0.0) / fr.w as f64;
        let oy = (fr.h as f64 - (ci.1 - cr.1).abs()).max(0.0) / fr.h as f64;
        ox * oy
    };
    // the most typical frame of a set: among the best-quality frames, the one with the smallest
    // median haze against frames spread over the set
    // `clear`: cross-panel cloud values; in a tiny set the clearest frame is taken then (a panel
    // that has only two or three frames, half of them under a passing cloud)
    let typical = |mut members: Vec<usize>, clear: Option<&[f32]>| -> Option<usize> {
        if members.is_empty() {
            return None;
        }
        if members.len() < 4 {
            if let Some(c) = clear {
                return members.iter().copied().min_by(|&a, &b| {
                    c[a].total_cmp(&c[b]).then(
                        quality_score(frames[b].as_ref().unwrap()).total_cmp(&quality_score(frames[a].as_ref().unwrap())),
                    )
                });
            }
            // tiny set: best quality frame
            return members
                .iter()
                .copied()
                .max_by(|&a, &b| quality_score(frames[a].as_ref().unwrap()).total_cmp(&quality_score(frames[b].as_ref().unwrap())));
        }
        members.sort_by(|&a, &b| quality_score(frames[b].as_ref().unwrap()).total_cmp(&quality_score(frames[a].as_ref().unwrap())));
        let cands: Vec<usize> = members.iter().copied().take(8).collect();
        let step = (members.len() as f64 / 16.0).max(1.0);
        // up to 16 frames spread over the set (each at most once)
        let sample: Vec<usize> = (0..16.min(members.len())).map(|k| members[((k as f64 * step) as usize).min(members.len() - 1)]).collect();
        let scores: Vec<(usize, f32)> = cands
            .par_iter()
            .map(|&c| {
                let (fc, ac) = (frames[c].as_ref().unwrap(), aligns[c].unwrap());
                let mut hz: Vec<f32> = sample
                    .iter()
                    .filter(|&&j| j != c)
                    .map(|&j| haze_metric(frames[j].as_ref().unwrap(), &aligns[j].unwrap().t, fc, &ac.t))
                    .collect();
                (c, if hz.is_empty() { f32::MAX } else { cfa::median_of(&mut hz) })
            })
            .collect();
        scores.iter().min_by(|a, b| a.1.total_cmp(&b.1)).map(|s| s.0)
    };
    let usable = |i: usize, nt: usize, fl: &Option<String>| night[i] == nt && filt(i) == *fl && frames[i].is_some() && aligns[i].is_some();
    let mut keys: Vec<(usize, usize, Option<String>)> =
        (0..n).filter(|&i| group[i] != usize::MAX).map(|i| (group[i], night[i], filt(i))).collect();
    keys.sort_unstable();
    keys.dedup();
    // Mosaic: a panel's own frames can all be cloudy (a panel shot while a cloud passed), and then
    // the in-panel comparison sees nothing - its best frame is measured against itself. Each frame is
    // therefore also compared with a typical frame of the same night chosen from every panel that
    // overlaps it by half or more. Only the cloud value is used across panels: it removes the
    // large-scale gradient and works on tile medians, so it stays near 0.1-0.2 between clear frames
    // of different panels, while the finer haze value picks up the fixed sensor pattern (vignetting,
    // amp glow) shifted between panels and would flag clear frames.
    let xref_map: std::collections::HashMap<(usize, usize, Option<String>), usize> = if mosaic {
        keys.par_iter()
            .filter_map(|(g, nt, fl)| {
                let m: Vec<usize> = (0..n).filter(|&i| usable(i, *nt, fl) && (group[i] == *g || overlap_with(i, *g) >= 0.5)).collect();
                typical(m, None).map(|r| ((*g, *nt, fl.clone()), r))
            })
            .collect()
    } else {
        Default::default()
    };
    let xcloud: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (Some(f), Some(a)) = (frames[i].as_ref(), aligns[i]) else { return 0.0 };
            if group[i] == usize::MAX || f.n_sub > 1 {
                return 0.0;
            }
            match xref_map.get(&(group[i], night[i], filt(i))) {
                Some(&r) if r != i && frames[r].as_ref().map(|g| g.n_sub <= 1).unwrap_or(false) => {
                    cloud_metric(f, &a.t, frames[r].as_ref().unwrap(), &aligns[r].unwrap().t)
                }
                _ => 0.0,
            }
        })
        .collect();
    // background reference per group/night/filter: the typical frame of the panel, never one that is
    // cloudy against the other panels. usize::MAX: no usable frame in the panel (only the
    // cross-panel cloud check applies then).
    let bg_ref_map: std::collections::HashMap<(usize, usize, Option<String>), usize> = keys
        .par_iter()
        .map(|(g, nt, fl)| {
            let key = (*g, *nt, fl.clone());
            // a yardstick must be clear by the standard limit even when the user loosens the cloud
            // threshold, or a looser setting would make clear frames fail against a cloudy one
            let ref_cloud = th.max_cloud.min(Thresholds::default().max_cloud);
            let m: Vec<usize> = (0..n).filter(|&i| group[i] == *g && usable(i, *nt, fl) && xcloud[i] <= ref_cloud).collect();
            (key, typical(m, if mosaic { Some(&xcloud) } else { None }).unwrap_or(usize::MAX))
        })
        .collect();
    let mut photo_ref: std::collections::HashMap<(usize, Option<String>), usize> = std::collections::HashMap::new();
    for i in 0..n {
        if group[i] == usize::MAX || aligns[i].is_none() {
            continue;
        }
        let Some(f) = frames[i].as_ref() else { continue };
        let gr = group_ref[group[i]];
        let key = (group[i], f.filter.clone());
        if frames[gr].as_ref().map(|g| g.filter == f.filter).unwrap_or(false) {
            photo_ref.insert(key, gr);
            continue;
        }
        let better = match photo_ref.get(&key) {
            Some(&c) => quality_score(f) > quality_score(frames[c].as_ref().unwrap()),
            None => true,
        };
        if better {
            photo_ref.insert(key, i);
        }
    }
    // brightness ratio between filters (photometric reference of a filter vs the group reference):
    // matched on the extended object when there is one, else on the stars
    let filter_ratio: std::collections::HashMap<usize, f32> = photo_ref
        .iter()
        .filter(|(k, &pr)| pr != group_ref[k.0])
        .map(|(k, &pr)| {
            let g0 = group_ref[k.0];
            let (fp, ap) = (frames[pr].as_ref().unwrap(), aligns[pr].unwrap());
            let (fg, ag) = (frames[g0].as_ref().unwrap(), aligns[g0].unwrap());
            let r = object_ratio(fp, &ap.t, fg, &ag.t).unwrap_or((ap.flux_ratio / ag.flux_ratio.max(1e-6)) as f32);
            (pr, r)
        })
        .collect();
    let out = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut v = Verdict { group: group[i], ..Default::default() };
            let Some(f) = frames[i].as_ref() else {
                v.reasons.push(Reason::LoadError);
                return v;
            };
            let Some(a) = aligns[i] else {
                v.reasons.push(Reason::AlignFail);
                return v;
            };
            // photometric reference: the group reference, or - when this frame was taken through
            // another filter (Seestar IRCUT vs LP) - the best frame of the group with the same filter,
            // because star counts and fluxes are not comparable across filters
            let pr = photo_ref.get(&(group[i], f.filter.clone())).copied().unwrap_or(group_ref[group[i]]);
            let gr = frames[pr].as_ref().unwrap();
            let gra = aligns[pr].unwrap();
            if pr != group_ref[group[i]] {
                v.filter_ratio = filter_ratio.get(&pr).copied().unwrap_or(1.0);
            }
            // background-based checks (rise, cloud, haze) use this night's typical frame of the group
            let br = match bg_ref_map.get(&(group[i], night[i], f.filter.clone())).copied() {
                Some(usize::MAX) => i, // no clear frame in this panel: compared with itself = no in-panel check
                Some(r) => r,
                None => group_ref[group[i]],
            };
            let (bgf, bga) = (frames[br].as_ref().unwrap(), aligns[br].unwrap());
            // Sky-given quantities (seeing -> FWHM, sky noise) are the same for every panel of a
            // mosaic, so they are compared with the reference of the main panel (same filter), not
            // with the frame's own panel: a panel shot only on poor nights would otherwise pass
            // against its own poor reference. Star counts, fluxes and background depend on the field
            // and stay per panel.
            let ng = match group.get(ref_idx) {
                Some(&g0) if g0 != usize::MAX => photo_ref.get(&(g0, f.filter.clone())).copied().unwrap_or(pr),
                _ => pr,
            };
            let ng = frames[ng].as_ref().unwrap();
            v.star_ratio = f.n_stars as f32 / gr.n_stars.max(1) as f32;
            v.fwhm_ratio = if ng.fwhm > 0.0 { f.fwhm / ng.fwhm } else { 1.0 };
            v.transparency = (a.flux_ratio / gra.flux_ratio.max(1e-6)) as f32;
            let rate = |x: &FrameInfo| x.bg / x.exptime as f32;
            v.bg_rise = (rate(f) - rate(bgf)) * bgf.exptime as f32 / bgf.noise.max(1e-7);
            // a stacked input differs from a sub (and from other stacks) in depth and scaling: star
            // counts, flux ratios and background statistics are not comparable, only star shapes are
            let stacked = f.n_sub > 1 || gr.n_sub > 1;
            // two stacks made the same way (same program, instrument and size, e.g. Seestar
            // "Stacked_*" files) share scaling and background handling: they are judged like subs,
            // with the star count corrected for depth (more subs -> fainter stars)
            let same_kind = f.n_sub > 1
                && gr.n_sub > 1
                && f.w == gr.w
                && f.h == gr.h
                && f.instrument == gr.instrument
                && f.stack_kind == gr.stack_kind
                && f.by_fitstack == gr.by_fitstack;
            if same_kind {
                v.star_ratio /= ((f.n_sub as f32) / (gr.n_sub as f32)).powf(0.45);
            }
            // a shorter exposure reaches fewer faint stars (same depth law as for stacks)
            if (f.exptime - gr.exptime).abs() > 1e-3 * gr.exptime {
                v.star_ratio /= ((f.exptime / gr.exptime) as f32).powf(0.45);
            }
            if v.star_ratio < th.min_star_ratio && (!stacked || same_kind) {
                v.reasons.push(Reason::FewStars);
            }
            if v.fwhm_ratio > th.max_fwhm_ratio {
                v.reasons.push(Reason::Fwhm);
            }
            if v.transparency < th.min_transparency && (!stacked || same_kind) {
                v.reasons.push(Reason::Transparency);
            }
            if v.bg_rise > th.max_bg_rise && !stacked {
                v.reasons.push(Reason::Background);
            }
            if f.ell > th.max_ell {
                v.reasons.push(Reason::Elongation);
            }
            // sky noise against the reference of the same filter, across nights: a whole night under a
            // bright moon (or in twilight) has a uniformly bright sky, so the in-night background checks
            // below do not see it. Background-limited noise grows as sqrt(exposure); stacks are averages
            // (noise ~ 1/sqrt(n_sub)), comparable only with a stack of the same kind.
            let sky_noise = |x: &FrameInfo| x.noise * (x.n_sub.max(1) as f32 / x.exptime.max(1e-3) as f32).sqrt();
            let n_same = f.n_sub > 1
                && ng.n_sub > 1
                && f.w == ng.w
                && f.h == ng.h
                && f.instrument == ng.instrument
                && f.stack_kind == ng.stack_kind
                && f.by_fitstack == ng.by_fitstack;
            let n_stacked = f.n_sub > 1 || ng.n_sub > 1;
            v.noise_ratio = if (!n_stacked || n_same) && ng.noise > 0.0 && f.noise.is_finite() {
                sky_noise(f) / sky_noise(ng)
            } else {
                0.0
            };
            if v.noise_ratio > th.max_noise {
                v.reasons.push(Reason::Noise);
            }
            v.local_tr = (a.flux_local_min / gra.flux_ratio.max(1e-6)) as f32;
            if v.local_tr < th.min_local_tr && !v.reasons.contains(&Reason::Transparency) && (!stacked || same_kind) {
                v.reasons.push(Reason::LocalTransparency);
            }
            // background comparisons are made within one night (bgf is this night's typical frame).
            // Stacks are compared with a stack of the same kind from the same night (several Seestar
            // "Stacked_*" files of one night); the cloud value is expressed in single-sub noise so that
            // deep stacks are not over-sensitive. A stack that is alone in its night has no partner:
            // its clouds show up as lower transparency / fewer stars instead.
            let bg_kind = f.n_sub > 1
                && bgf.n_sub > 1
                && f.w == bgf.w
                && f.h == bgf.h
                && f.instrument == bgf.instrument
                && f.stack_kind == bgf.stack_kind
                && f.by_fitstack == bgf.by_fitstack;
            let bg_ok = !std::ptr::eq(f, bgf) && (if f.n_sub > 1 || bgf.n_sub > 1 { bg_kind } else { true });
            v.cloud = if bg_ok { cloud_metric(f, &a.t, bgf, &bga.t) / (bgf.n_sub.max(1) as f32).sqrt() } else { 0.0 };
            v.cloud = v.cloud.max(xcloud[i]);
            if v.cloud > th.max_cloud {
                v.reasons.push(Reason::Cloud);
            }
            v.haze = if bg_ok { haze_metric(f, &a.t, bgf, &bga.t) } else { 0.0 };
            if v.haze > th.max_haze && !v.reasons.contains(&Reason::Cloud) {
                v.reasons.push(Reason::Haze);
            }
            // a stack alone in its night: compare with the reference stack of another night; judged
            // below against what is normal between nights
            if !bg_ok && same_kind && !std::ptr::eq(f, gr) {
                v.haze = haze_metric_x(f, &a.t, gr, &gra.t, true);
                v.haze_cross = true;
            }
            v.ok = v.reasons.is_empty();
            v
        })
        .collect::<Vec<Verdict>>();
    out.pipe_cross(th)
}

trait PipeCross {
    fn pipe_cross(self, th: &Thresholds) -> Vec<Verdict>;
}

impl PipeCross for Vec<Verdict> {
    /// Between nights the background pattern always differs (light pollution, airglow: typically
    /// ~3 per-mille), so a stack compared across nights is cloudy only when it stands out from the
    /// other nights: above 1.5x their lower quartile, and never below 1.6x the in-night haze limit. (Until 0.7.8
    /// the floor was 4x a limit 2.5x lower: Standard 3.2, Low 4.8 per-mille. The in-night limits were
    /// raised because the local background matching removes in-night haze; that says nothing about a
    /// whole night under cloud, so this floor keeps its old level.)
    fn pipe_cross(mut self, th: &Thresholds) -> Vec<Verdict> {
        let mut xs: Vec<f32> = self.iter().filter(|v| v.haze_cross).map(|v| v.haze).collect();
        if xs.is_empty() {
            return self;
        }
        // the lower quartile, not the median: with several bad nights the median itself rises
        // (M 31: 4 of 10 nights hazy, median limit 6.9 let a whitish night through; quartile 4.8)
        let q1 = if xs.len() >= 3 {
            xs.sort_by(|a, b| a.total_cmp(b));
            xs[(xs.len() - 1) / 4]
        } else {
            0.0
        };
        let limit = (1.5 * q1).max(1.6 * th.max_haze);
        #[cfg(feature = "gpu")]
        crate::gpu::log(&format!("cross-night haze: {} stacks, limit {:.2} (quartile {:.2})", xs.len(), limit, q1));
        for v in self.iter_mut().filter(|v| v.haze_cross) {
            if v.haze > limit && !v.reasons.contains(&Reason::Cloud) && !v.reasons.contains(&Reason::Haze) {
                v.reasons.push(Reason::Haze);
                v.ok = false;
            }
        }
        self
    }
}

/// Large-scale background structure of `f` relative to `g` (both aligned to the reference
/// via `tf`, `tg`). The small luminance image of `f` is compared with that of `g` resampled
/// into f's geometry; tile medians of the difference minus a robust plane (gradient drift);
/// spread P95-P5 of the residual in units of g's pixel noise. Nebulae and stars cancel.
pub fn cloud_metric(f: &FrameInfo, tf: &Affine, g: &FrameInfo, tg: &Affine) -> f32 {
    if f.lum_small.is_empty() || g.lum_small.is_empty() {
        return 0.0;
    }
    let f_to_g = tg.inverse().compose(tf);
    let k = (f.exptime / g.exptime) as f32;
    let (fw, fh) = (f.sw, f.sh);
    let mut diff = vec![f32::NAN; fw * fh];
    for v in 1..fh.saturating_sub(1) {
        for u in 1..fw.saturating_sub(1) {
            let xf = (u as f64 + 0.5) * f.small_px - 0.5;
            let yf = (v as f64 + 0.5) * f.small_px - 0.5;
            let (xg, yg) = f_to_g.apply(xf, yf);
            let ug = (xg + 0.5) / g.small_px - 0.5;
            let vg = (yg + 0.5) / g.small_px - 0.5;
            if ug < 1.0 || vg < 1.0 || ug > g.sw as f64 - 2.0 || vg > g.sh as f64 - 2.0 {
                continue;
            }
            let x0 = ug.floor() as usize;
            let y0 = vg.floor() as usize;
            let tx = (ug - x0 as f64) as f32;
            let ty = (vg - y0 as f64) as f32;
            let q = |x: usize, y: usize| g.lum_small[y * g.sw + x];
            let gv = (q(x0, y0) * (1.0 - tx) + q(x0 + 1, y0) * tx) * (1.0 - ty) + (q(x0, y0 + 1) * (1.0 - tx) + q(x0 + 1, y0 + 1) * tx) * ty;
            diff[v * fw + u] = f.lum_small[v * fw + u] / k - gv;
        }
    }
    let tile = 8usize;
    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    let mut ty = 0;
    while ty + tile <= fh {
        let mut tx = 0;
        while tx + tile <= fw {
            let mut d: Vec<f32> = Vec::with_capacity(tile * tile);
            for y in ty..ty + tile {
                for x in tx..tx + tile {
                    let v = diff[y * fw + x];
                    if v.is_finite() {
                        d.push(v);
                    }
                }
            }
            if d.len() >= tile * tile / 2 {
                let m = cfa::median_of(&mut d) as f64;
                pts.push(((tx + tile / 2) as f64 / fw as f64 - 0.5, (ty + tile / 2) as f64 / fh as f64 - 0.5, m));
            }
            tx += tile;
        }
        ty += tile;
    }
    if pts.len() < 12 {
        return 0.0;
    }
    let mut keep = vec![true; pts.len()];
    let mut coef = [0f64; 3];
    for _ in 0..3 {
        let mut a = [[0f64; 3]; 3];
        let mut b = [0f64; 3];
        for (i, p) in pts.iter().enumerate() {
            if !keep[i] {
                continue;
            }
            let r = [1.0, p.0, p.1];
            for j in 0..3 {
                for l in 0..3 {
                    a[j][l] += r[j] * r[l];
                }
                b[j] += r[j] * p.2;
            }
        }
        let Some(c) = solve3(a, b) else { break };
        coef = c;
        let res: Vec<f32> = pts.iter().map(|p| (p.2 - (c[0] + c[1] * p.0 + c[2] * p.1)) as f32).collect();
        let mut ar: Vec<f32> = res.iter().map(|r| r.abs()).collect();
        let sg = cfa::median_of(&mut ar) * 1.4826 + 1e-9;
        for (i, r) in res.iter().enumerate() {
            keep[i] = r.abs() < 2.5 * sg;
        }
    }
    let mut res: Vec<f32> = pts.iter().map(|p| (p.2 - (coef[0] + coef[1] * p.0 + coef[2] * p.1)) as f32).collect();
    res.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f32| res[((res.len() - 1) as f32 * p) as usize];
    (q(0.95) - q(0.05)) / g.noise.max(1e-7)
}

/// Thin haze: low-amplitude, large-scale background structure of `f` relative to `g`, in per-mille
/// of the background level. Like `cloud_metric`, but a quadratic (not just a plane) is removed and the
/// tile residual is smoothed over 3x3 tiles, with the remaining noise floor subtracted, so that faint
/// bands/patches that are far below the pixel noise become measurable.
/// Brightness ratio of frame `f` to frame `g` from the extended object (nebula) itself:
/// sky-subtracted tile medians (stars mostly removed by the median), fitted through the origin
/// over the tiles where `g` shows clear signal. Used to scale frames taken through another filter
/// (Seestar LP vs IRCUT): the star ratio would over-amplify the nebula, which the LP filter keeps.
/// None when the field has too little extended signal.
pub fn object_ratio(f: &FrameInfo, tf: &Affine, g: &FrameInfo, tg: &Affine) -> Option<f32> {
    if f.lum_small.is_empty() || g.lum_small.is_empty() || g.bg <= 0.0 {
        return None;
    }
    let f_to_g = tg.inverse().compose(tf);
    let k = (f.exptime / g.exptime) as f32;
    let tile = 6usize;
    let (gw, gh) = (f.sw / tile, f.sh / tile);
    if gw < 6 || gh < 6 {
        return None;
    }
    let mut pairs: Vec<(f32, f32)> = Vec::new();
    let mut fb: Vec<f32> = Vec::with_capacity(tile * tile);
    let mut gb: Vec<f32> = Vec::with_capacity(tile * tile);
    let mut all_f: Vec<f32> = Vec::new();
    let mut all_g: Vec<f32> = Vec::new();
    for gy in 0..gh {
        for gx in 0..gw {
            fb.clear();
            gb.clear();
            for v in gy * tile..(gy + 1) * tile {
                for u in gx * tile..(gx + 1) * tile {
                    let xf = (u as f64 + 0.5) * f.small_px - 0.5;
                    let yf = (v as f64 + 0.5) * f.small_px - 0.5;
                    let (xg, yg) = f_to_g.apply(xf, yf);
                    let ug = ((xg + 0.5) / g.small_px - 0.5).round();
                    let vg = ((yg + 0.5) / g.small_px - 0.5).round();
                    if ug < 0.0 || vg < 0.0 || ug >= g.sw as f64 || vg >= g.sh as f64 {
                        continue;
                    }
                    fb.push(f.lum_small[v * f.sw + u] / k);
                    gb.push(g.lum_small[vg as usize * g.sw + ug as usize]);
                }
            }
            if fb.len() >= tile * tile / 2 {
                let (a, b) = (cfa::median_of(&mut fb), cfa::median_of(&mut gb));
                all_f.push(a);
                all_g.push(b);
            }
        }
    }
    if all_g.len() < 40 {
        return None;
    }
    // sky level and tile scatter of each frame
    let sky = |v: &[f32]| {
        let mut c = v.to_vec();
        let m = cfa::median_of(&mut c);
        let mut d: Vec<f32> = v.iter().map(|x| (x - m).abs()).collect();
        (m, cfa::median_of(&mut d) * 1.4826 + 1e-9)
    };
    let (sf, _) = sky(&all_f);
    let (sg, ng) = sky(&all_g);
    for (a, b) in all_f.iter().zip(&all_g) {
        if b - sg > 8.0 * ng {
            pairs.push((b - sg, a - sf));
        }
    }
    if pairs.len() < 12 {
        return None;
    }
    // robust slope through the origin: median of ratios, then a weighted mean around it
    let mut r: Vec<f32> = pairs.iter().map(|(x, y)| y / x).collect();
    let m = cfa::median_of(&mut r);
    let (mut sxy, mut sxx) = (0f64, 0f64);
    for (x, y) in &pairs {
        if (y / x - m).abs() < 0.5 * m.abs().max(1e-6) {
            sxy += (*x as f64) * (*y as f64);
            sxx += (*x as f64) * (*x as f64);
        }
    }
    if sxx <= 0.0 {
        return None;
    }
    let s = (sxy / sxx) as f32;
    (s.is_finite() && s > 0.01 && s < 100.0).then_some(s)
}

pub fn haze_metric(f: &FrameInfo, tf: &Affine, g: &FrameInfo, tg: &Affine) -> f32 {
    haze_metric_x(f, tf, g, tg, false)
}

/// `cross`: `g` is a stack of another night. Tiles are then left out only when they are bright in
/// the reference `g` (the object): a part bright in `f` alone (stray light, a glow along one edge) is
/// background structure of `f`, exactly what the cross-night check is for.
pub fn haze_metric_x(f: &FrameInfo, tf: &Affine, g: &FrameInfo, tg: &Affine, cross: bool) -> f32 {
    if f.lum_small.is_empty() || g.lum_small.is_empty() || g.bg <= 0.0 {
        return 0.0;
    }
    let f_to_g = tg.inverse().compose(tf);
    let k = (f.exptime / g.exptime) as f32;
    let (fw, fh) = (f.sw, f.sh);
    let tile = 6usize;
    let (gw, gh) = (fw / tile, fh / tile);
    if gw < 6 || gh < 6 {
        return 0.0;
    }
    let mut grid = vec![f64::NAN; gw * gh];
    // reference brightness per tile: a transparency change scales the object itself,
    // which must not count as haze (bright extended targets such as M42)
    let mut gref = vec![f64::NAN; gw * gh];
    let mut buf: Vec<f32> = Vec::with_capacity(tile * tile);
    let mut gbuf: Vec<f32> = Vec::with_capacity(tile * tile);
    let mut fbuf: Vec<f32> = Vec::with_capacity(tile * tile);
    let mut fobj = vec![0f64; gw * gh];
    for gy in 0..gh {
        for gx in 0..gw {
            buf.clear();
            gbuf.clear();
            fbuf.clear();
            for v in gy * tile..(gy + 1) * tile {
                for u in gx * tile..(gx + 1) * tile {
                    let xf = (u as f64 + 0.5) * f.small_px - 0.5;
                    let yf = (v as f64 + 0.5) * f.small_px - 0.5;
                    let (xg, yg) = f_to_g.apply(xf, yf);
                    let ug = (xg + 0.5) / g.small_px - 0.5;
                    let vg = (yg + 0.5) / g.small_px - 0.5;
                    if ug < 1.0 || vg < 1.0 || ug > g.sw as f64 - 2.0 || vg > g.sh as f64 - 2.0 {
                        continue;
                    }
                    let x0 = ug.floor() as usize;
                    let y0 = vg.floor() as usize;
                    let tx = (ug - x0 as f64) as f32;
                    let ty = (vg - y0 as f64) as f32;
                    let q = |x: usize, y: usize| g.lum_small[y * g.sw + x];
                    let gv = (q(x0, y0) * (1.0 - tx) + q(x0 + 1, y0) * tx) * (1.0 - ty) + (q(x0, y0 + 1) * (1.0 - tx) + q(x0 + 1, y0 + 1) * tx) * ty;
                    buf.push(f.lum_small[v * fw + u] / k - gv);
                    gbuf.push(gv);
                    fbuf.push(f.lum_small[v * fw + u]);
                }
            }
            if buf.len() >= tile * tile / 2 {
                grid[gy * gw + gx] = cfa::median_of(&mut buf) as f64;
                gref[gy * gw + gx] = (cfa::median_of(&mut gbuf) - g.bg) as f64 / g.bg as f64;
                if f.bg > 0.0 {
                    fobj[gy * gw + gx] = (cfa::median_of(&mut fbuf) - f.bg) as f64 / f.bg as f64;
                }
            }
        }
    }
    // robust quadratic removal
    const NB: usize = 7;
    let basis = |gx: usize, gy: usize| -> [f64; NB] {
        let u = (gx as f64 + 0.5) / gw as f64 - 0.5;
        let v = (gy as f64 + 0.5) / gh as f64 - 0.5;
        let o = gref[gy * gw + gx];
        [1.0, u, v, u * u, u * v, v * v, if o.is_finite() { o } else { 0.0 }]
    };
    // bright object tiles (> 5 % above the sky) carry seeing / alignment residuals of the
    // object itself, not haze: leave them out (M42 core etc.)
    for k in 0..gw * gh {
        if (gref[k].is_finite() && gref[k] > 0.05) || (!cross && fobj[k] > 0.05) {
            grid[k] = f64::NAN;
        }
    }
    let mut keep: Vec<bool> = grid.iter().map(|v| v.is_finite()).collect();
    let mut coef = [0f64; NB];
    for _ in 0..3 {
        let mut a = vec![0f64; NB * NB];
        let mut b = vec![0f64; NB];
        for gy in 0..gh {
            for gx in 0..gw {
                let k = gy * gw + gx;
                if !keep[k] {
                    continue;
                }
                let r = basis(gx, gy);
                for i in 0..NB {
                    for j in 0..NB {
                        a[i * NB + j] += r[i] * r[j];
                    }
                    b[i] += r[i] * grid[k];
                }
            }
        }
        for i in 0..NB {
            a[i * NB + i] += 1e-12;
        }
        // small ridge on the object term: faint fields have (almost) no object signal
        a[NB * NB - 1] += 1e-4 * keep.iter().filter(|&&x| x).count() as f64;
        let Some(c) = cholesky_solve(&mut a, &b, NB) else { return 0.0 };
        coef.copy_from_slice(&c);
        let mut ar: Vec<f32> = Vec::new();
        for gy in 0..gh {
            for gx in 0..gw {
                let k = gy * gw + gx;
                if grid[k].is_finite() {
                    let r = basis(gx, gy);
                    ar.push((grid[k] - (0..NB).map(|i| coef[i] * r[i]).sum::<f64>()).abs() as f32);
                }
            }
        }
        let sg = cfa::median_of(&mut ar) as f64 * 1.4826 + 1e-12;
        for gy in 0..gh {
            for gx in 0..gw {
                let k = gy * gw + gx;
                if grid[k].is_finite() {
                    let r = basis(gx, gy);
                    keep[k] = (grid[k] - (0..NB).map(|i| coef[i] * r[i]).sum::<f64>()).abs() < 4.0 * sg;
                }
            }
        }
    }
    let mut res = vec![f64::NAN; gw * gh];
    for gy in 0..gh {
        for gx in 0..gw {
            let k = gy * gw + gx;
            if grid[k].is_finite() {
                let r = basis(gx, gy);
                res[k] = grid[k] - (0..NB).map(|i| coef[i] * r[i]).sum::<f64>();
            }
        }
    }
    // tile noise from neighbour differences (structure-insensitive)
    let mut dd: Vec<f32> = Vec::new();
    for gy in 0..gh {
        for gx in 0..gw.saturating_sub(1) {
            let (a, b) = (res[gy * gw + gx], res[gy * gw + gx + 1]);
            if a.is_finite() && b.is_finite() {
                dd.push((a - b).abs() as f32);
            }
        }
    }
    if dd.len() < 20 {
        return 0.0;
    }
    let sig_t = cfa::median_of(&mut dd) as f64 * 1.4826 / std::f64::consts::SQRT_2;
    // 3x3 box smoothing (needs >= 6 valid)
    let mut sm: Vec<f64> = Vec::new();
    for gy in 1..gh - 1 {
        for gx in 1..gw - 1 {
            let (mut s, mut n) = (0f64, 0f64);
            for yy in gy - 1..=gy + 1 {
                for xx in gx - 1..=gx + 1 {
                    let v = res[yy * gw + xx];
                    if v.is_finite() {
                        s += v;
                        n += 1.0;
                    }
                }
            }
            if n >= 6.0 {
                sm.push(s / n);
            }
        }
    }
    if sm.len() < 12 {
        return 0.0;
    }
    let mean = sm.iter().sum::<f64>() / sm.len() as f64;
    let var = sm.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / sm.len() as f64;
    let excess = (var - sig_t * sig_t / 9.0).max(0.0).sqrt();
    (excess / g.bg as f64 * 1000.0) as f32
}

// ---------------------------------------------------------------- stacking

#[derive(Clone)]
pub struct StackFrame {
    pub path: PathBuf,
    pub cfa: Option<Cfa>,
    pub t: Affine, // frame full-res -> reference full-res
    pub chan_bg: [f32; 3],
    pub gain: f32, // multiplicative normalisation
    pub weight: f32, // e.g. number of subs in a stacked input
    /// per-channel background plane to subtract: a + bx*u + by*v, u,v = frame coords normalised to [-0.5,0.5]
    /// per channel: background surface (1,u,v,u²,uv,v²) and [6] = gain correction k (value·(1+k))
    pub level: [[f32; 7]; 3],
    pub w: usize,
    pub h: usize,
    /// colour planes of the file (1 = mono or Bayer)
    pub planes: usize,
    pub group: usize,
    /// optical distortion of this frame (frame px -> undistorted), None = affine only
    pub dist: Option<std::sync::Arc<crate::distortion::Distortion>>,
    /// exclude a circle (frame full-res px: cx, cy, r), e.g. the comet in the star-aligned stack
    pub mask: Option<(f64, f64, f64)>,
    /// local background correction grid (subtracted), from `local_normalize`
    pub bgcorr: Option<std::sync::Arc<BgCorr>>,
    /// valid rectangle of the frame (x0, y0, x1, y1), outside = no data
    pub valid: Option<[usize; 4]>,
}

#[derive(Clone)]
pub struct StackOpts {
    pub kappa: f32,
    pub sigma_clip: bool,
    pub debayer: DebayerMode,
    pub mosaic: bool,
    pub hot: Vec<u32>,
    pub ref_bg: [f32; 3],
    pub ref_w: usize,
    pub ref_h: usize,
    pub choice: CfaChoice,
    pub flatten_bg: bool,
    /// limit accumulator memory by processing the canvas in strips
    pub low_memory: bool,
    /// Bayer drizzle onto a 2x finer grid
    pub drizzle: bool,
    /// use the GPU when available (falls back to the CPU on any error)
    pub gpu: bool,
    /// fixed output canvas (w, h, canvas->ref), e.g. to stack subsets onto the same grid
    pub canvas: Option<(usize, usize, Affine)>,
    /// live view while stacking (None = off)
    pub live: Option<std::sync::Arc<crate::live::Live>>,
    /// frames already read and cut to a small region (strictness comparison): `prepare` takes them
    /// from here instead of reading the file. CPU, no drizzle. None = read each file
    pub cache: Option<std::sync::Arc<crate::compare::RegionCache>>,
}

pub struct StackResult {
    pub w: usize,
    pub h: usize,
    pub planes: usize,
    pub data: Vec<f32>, // planar
    pub coverage: Vec<u16>,
    pub n_frames: usize,
    pub canvas_to_ref: Affine,
}

struct Prepared {
    img: Vec<f32>, // interleaved
    w: usize,
    h: usize,
    m: Affine, // canvas pixel -> image pixel (affine path)
    weight: f32,
    feather: f32,
    /// distortion path: canvas -> ref (c2r) -> A^-1 -> distort -> image px (finv)
    dist: Option<(Affine, Affine, Affine, std::sync::Arc<crate::distortion::Distortion>)>,
    /// image held from (ox, oy) of a (fw x fh) image (cut from the cache): the mosaic feather is
    /// measured on the whole image. (0, 0, w, h) when the whole image is held
    fo: (f32, f32, f32, f32),
    /// `canvas_box` of the frame
    reach: [f64; 4],
}

/// A frame read, hot pixels fixed, debayered and (option) flattened: planar `planes` x w x h, image
/// pixels of `s` frame pixels (super-pixel: 2), held from (ox, oy) of the whole (fw x fh) image.
#[derive(Clone)]
pub struct PreFrame {
    /// shared: a frame held for the strictness comparison is stacked up to ten times (five
    /// choices, two passes) without copying it
    pub data: Arc<Vec<f32>>,
    pub w: usize,
    pub h: usize,
    pub s: f64,
    pub planes: usize,
    pub ox: usize,
    pub oy: usize,
    pub fw: usize,
    pub fh: usize,
}

impl PreFrame {
    /// The whole image shrunk by `d` (box mean of d x d pixels): image pixels of `s * d` frame pixels.
    pub fn shrink(&self, d: usize) -> PreFrame {
        let (w, h) = (self.w / d, self.h / d);
        let mut data = vec![0f32; w * h * self.planes];
        let inv = 1.0 / (d * d) as f32;
        for p in 0..self.planes {
            let src = &self.data[p * self.w * self.h..(p + 1) * self.w * self.h];
            let dst = &mut data[p * w * h..(p + 1) * w * h];
            for y in 0..h {
                for x in 0..w {
                    let mut acc = 0f32;
                    for yy in y * d..(y + 1) * d {
                        let r = yy * self.w + x * d;
                        acc += src[r..r + d].iter().sum::<f32>();
                    }
                    dst[y * w + x] = acc * inv;
                }
            }
        }
        PreFrame { data: Arc::new(data), w, h, s: self.s * d as f64, planes: self.planes, ox: 0, oy: 0, fw: w, fh: h }
    }

    /// The part x0..x1, y0..y1 (image pixels).
    pub fn cut(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> PreFrame {
        let (w, h) = (x1 - x0, y1 - y0);
        let mut data = Vec::with_capacity(w * h * self.planes);
        for p in 0..self.planes {
            for y in y0..y1 {
                let r = p * self.w * self.h + y * self.w;
                data.extend_from_slice(&self.data[r + x0..r + x1]);
            }
        }
        PreFrame { data: Arc::new(data), w, h, s: self.s, planes: self.planes, ox: self.ox + x0, oy: self.oy + y0, fw: self.fw, fh: self.fh }
    }
}

/// Read and pre-process a whole frame (the part of `prepare` that does not depend on levels, gain
/// or the canvas).
pub fn preload(sf: &StackFrame, o: &StackOpts) -> Result<PreFrame, String> {
    // the frame's own pattern first: it may have been corrected after analysis (a mirrored frame)
    let (img, cfa) = load_raw(&sf.path, o.choice)?;
    let cfa = sf.cfa.or(cfa).filter(|_| img.planes == 1);
    preload_from(o, img, cfa)
}

/// `preload` of an image already read (`cfa`: its Bayer pattern, None for colour or mono).
pub fn preload_from(o: &StackOpts, mut img: fits::FitsImage, cfa: Option<Cfa>) -> Result<PreFrame, String> {
    let (w, h) = (img.w, img.h);
    // hot pixels (CFA or mono; the map is built from single-plane frames of the reference size)
    if !o.hot.is_empty() && w == o.ref_w && h == o.ref_h && (cfa.is_some() || img.planes == 1) {
        cfa::fix_pixels(&mut img.data, w, h, cfa, &o.hot);
    }
    let (data, iw, ih, s): (Vec<f32>, usize, usize, f64) = if let Some(c) = cfa {
        match o.debayer {
            DebayerMode::Bilinear => (cfa::debayer_bilinear(&img.data, w, h, c), w, h, 1.0),
            DebayerMode::SuperPixel => {
                let (d, sw, sh) = cfa::superpixel(&img.data, w, h, c);
                (d, sw, sh, 2.0)
            }
        }
    } else {
        (img.data, w, h, 1.0)
    };
    let src_planes = if cfa.is_some() { 3 } else { img.planes };
    let n = iw * ih;
    let mut data = data;
    if o.flatten_bg {
        for p in 0..src_planes.min(3) {
            flatten_plane(&mut data[p * n..(p + 1) * n], iw, ih);
        }
    }
    Ok(PreFrame { data: Arc::new(data), w: iw, h: ih, s, planes: src_planes, ox: 0, oy: 0, fw: iw, fh: ih })
}

/// Frames read for a stack that will be needed again (second pass, further strips), kept in RAM up
/// to a limit and let go after their last use. The ones read first stay when it is full: every
/// round goes through the frames in the same order, and dropping the oldest would drop each frame
/// just before it is needed again.
pub(crate) struct Kept<T> {
    m: std::sync::Mutex<KeptIn<T>>,
}

struct KeptIn<T> {
    /// how often each file will still be asked for
    left: std::collections::HashMap<PathBuf, usize>,
    held: std::collections::HashMap<PathBuf, (T, usize)>,
    bytes: usize,
    limit: usize,
    /// frames given from RAM, read from their files, and most bytes held (for the log)
    hits: usize,
    reads: usize,
    most: usize,
}

impl<T: Clone> Kept<T> {
    /// `uses`: every file as often as it will be read.
    pub(crate) fn new<'a>(uses: impl Iterator<Item = &'a PathBuf>, limit: usize) -> Kept<T> {
        let mut left: std::collections::HashMap<PathBuf, usize> = Default::default();
        for p in uses {
            *left.entry(p.clone()).or_default() += 1;
        }
        Kept { m: std::sync::Mutex::new(KeptIn { left, held: Default::default(), bytes: 0, limit, hits: 0, reads: 0, most: 0 }) }
    }

    /// The frame if it is held; counts as one use.
    pub(crate) fn take(&self, p: &Path) -> Option<T> {
        let mut g = self.m.lock().unwrap_or_else(|e| e.into_inner());
        let last = match g.left.get_mut(p) {
            Some(n) => {
                *n = n.saturating_sub(1);
                *n == 0
            }
            None => true,
        };
        let v = if last {
            g.held.remove(p).map(|(v, b)| {
                g.bytes -= b;
                v
            })
        } else {
            g.held.get(p).map(|x| x.0.clone())
        };
        if v.is_some() {
            g.hits += 1;
        } else {
            g.reads += 1;
        }
        v
    }

    /// One line for the log.
    pub(crate) fn note(&self) -> String {
        let g = self.m.lock().unwrap_or_else(|e| e.into_inner());
        format!("frames kept for the next round: {} from RAM, {} read, at most {} MB (limit {} MB)", g.hits, g.reads, g.most >> 20, g.limit >> 20)
    }

    /// Keep a frame just read, if it is needed again and there is room.
    pub(crate) fn put(&self, p: &Path, v: &T, bytes: usize) {
        let mut g = self.m.lock().unwrap_or_else(|e| e.into_inner());
        if g.left.get(p).is_some_and(|&n| n > 0) && g.bytes + bytes <= g.limit && !g.held.contains_key(p) {
            // other programs may have taken the RAM since the limit was set
            if crate::sysmem::spare().is_some_and(|a| (a as usize) < bytes + (2 << 30)) {
                g.limit = g.bytes;
                return;
            }
            g.bytes += bytes;
            g.most = g.most.max(g.bytes);
            g.held.insert(p.to_path_buf(), (v.clone(), bytes));
        }
    }
}

/// RAM for frames kept that way: a third of what is free, half when plenty is (2 GB when it cannot be
/// read). No floor: with little free RAM, reading again is better than running out of memory.
pub(crate) fn kept_limit() -> usize {
    match crate::sysmem::spare().map(|a| a as usize) {
        Some(a) if crate::gpu::careful() => (a / 4).min(8 << 30),
        // (848 frames needed 28 GB with 66 GB free: a third was too little, and 1377 of them were
        // decoded again)
        Some(a) => (a / 3).max((a / 2).min(a.saturating_sub(24 << 30))),
        None => 2 << 30,
    }
}

fn prepare(sf: &StackFrame, o: &StackOpts, planes: usize, canvas_to_ref: &Affine, kept: Option<&Kept<PreFrame>>) -> Result<Prepared, String> {
    let pre = match o.cache.as_ref().and_then(|c| c.get(&sf.path)) {
        Some(p) => p.clone(),
        None => match kept.and_then(|k| k.take(&sf.path)) {
            Some(p) => p,
            None => {
                let p = preload(sf, o)?;
                if let Some(k) = kept {
                    k.put(&sf.path, &p, p.data.len() * 4);
                }
                p
            }
        },
    };
    let PreFrame { data, w: iw, h: ih, s, planes: src_planes, ox, oy, fw: imw, fh: imh } = pre;
    let n = iw * ih;
    let mut inter = vec![0f32; n * planes];
    let lv = sf.level;
    let (fw, fh) = (sf.w as f32, sf.h as f32);
    let sf32 = s as f32;
    inter.par_chunks_mut(planes * iw).enumerate().for_each(|(y, row)| {
        let v = (sf32 * (y + oy) as f32 + (sf32 - 1.0) / 2.0) / fh - 0.5;
        for x in 0..iw {
            let u = (sf32 * (x + ox) as f32 + (sf32 - 1.0) / 2.0) / fw - 0.5;
            let i = y * iw + x;
            for c in 0..planes {
                let p = c.min(src_planes - 1);
                let cc = c.min(2);
                let bg = sf.chan_bg[cc];
                let l = lv[cc];
                let corr = match &sf.bgcorr {
                    Some(g) => g.at(cc, (u + 0.5) * fw, (v + 0.5) * fh),
                    None => 0.0,
                };
                row[x * planes + c] = (data[p * n + i] - bg) * sf.gain * (1.0 + l[6]) + o.ref_bg[cc] - level_at(&l, u, v) - corr;
            }
        }
    });
    if let Some([vx0, vy0, vx1, vy1]) = sf.valid {
        // outside the valid area of a stacked input: no data
        let to_img = |v: usize| -> f64 { (v as f64 - (s - 1.0) / 2.0) / s };
        let (x0, y0, x1, y1) = (to_img(vx0) - ox as f64, to_img(vy0) - oy as f64, to_img(vx1) - ox as f64, to_img(vy1) - oy as f64);
        inter.par_chunks_mut(iw * planes).enumerate().for_each(|(y, row)| {
            let yo = (y as f64) < y0 || (y as f64) >= y1;
            for x in 0..iw {
                if yo || (x as f64) < x0 || (x as f64) >= x1 {
                    for c in 0..planes {
                        row[x * planes + c] = f32::NAN;
                    }
                }
            }
        });
    }
    if let Some((mx, my, mr)) = sf.mask {
        let (cx, cy, r) = ((mx - (s - 1.0) / 2.0) / s - ox as f64, (my - (s - 1.0) / 2.0) / s - oy as f64, mr / s);
        let (y0, y1) = ((cy - r).floor().max(0.0) as usize, ((cy + r).ceil().max(0.0) as usize).min(ih));
        let (x0, x1) = ((cx - r).floor().max(0.0) as usize, ((cx + r).ceil().max(0.0) as usize).min(iw));
        for y in y0..y1 {
            for x in x0..x1 {
                if (x as f64 - cx).hypot(y as f64 - cy) <= r {
                    for c in 0..planes {
                        inter[(y * iw + x) * planes + c] = f32::NAN;
                    }
                }
            }
        }
    }
    let f = Affine::scale_offset(s, (s - 1.0) / 2.0);
    // full image px -> held part (only when a part is held: the whole image keeps the exact maps)
    let finv = if ox > 0 || oy > 0 { Affine::translate(-(ox as f64), -(oy as f64)).compose(&f.inverse()) } else { f.inverse() };
    let m = finv.compose(&sf.t.inverse()).compose(canvas_to_ref);
    let dist = sf
        .dist
        .as_ref()
        .filter(|d| d.w == sf.w && d.h == sf.h && !d.is_identity())
        .map(|d| (*canvas_to_ref, sf.t.inverse(), finv, d.clone()));
    let fo = (ox as f32, oy as f32, imw as f32, imh as f32);
    Ok(Prepared { img: inter, w: iw, h: ih, m, weight: sf.weight.max(1e-6), feather: if o.mosaic { FEATHER } else { 0.0 }, dist, fo, reach: canvas_box(sf, &canvas_to_ref.inverse()) })
}

/// Fit and subtract a plane (keeping the mean level) using star-free tile medians.
/// Background gradient removal on an unprocessed frame (GPU and drizzle paths, which work on the
/// raw data): each Bayer site (2x2 sub-image) or each plane gets its own plane fit, the same model
/// the CPU path fits per colour channel after debayering.
pub fn flatten_raw(d: &mut [f32], w: usize, h: usize, planes: usize, cfa: Option<Cfa>) {
    if cfa.is_some() && planes == 1 {
        let (sw, sh) = (w / 2, h / 2);
        for (dx, dy) in [(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
            let mut sub: Vec<f32> = (0..sw * sh).map(|k| d[(2 * (k / sw) + dy) * w + 2 * (k % sw) + dx]).collect();
            flatten_plane(&mut sub, sw, sh);
            for (k, v) in sub.into_iter().enumerate() {
                d[(2 * (k / sw) + dy) * w + 2 * (k % sw) + dx] = v;
            }
        }
    } else {
        let n = w * h;
        for p in 0..planes.min(3) {
            flatten_plane(&mut d[p * n..(p + 1) * n], w, h);
        }
    }
}

pub fn flatten_plane(d: &mut [f32], w: usize, h: usize) {
    let tile = (w.min(h) / 16).max(16);
    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    let mut ty = 0;
    while ty + tile <= h {
        let mut tx = 0;
        while tx + tile <= w {
            let mut v = Vec::with_capacity(tile * tile / 4);
            for y in (ty..ty + tile).step_by(2) {
                for x in (tx..tx + tile).step_by(2) {
                    v.push(d[y * w + x]);
                }
            }
            let m = cfa::median_of(&mut v) as f64;
            pts.push(((tx + tile / 2) as f64 / w as f64 - 0.5, (ty + tile / 2) as f64 / h as f64 - 0.5, m));
            tx += tile;
        }
        ty += tile;
    }
    if pts.len() < 6 {
        return;
    }
    let mut keep = vec![true; pts.len()];
    let mut coef = [0f64; 3];
    for _ in 0..4 {
        let mut a = [[0f64; 3]; 3];
        let mut b = [0f64; 3];
        for (i, p) in pts.iter().enumerate() {
            if !keep[i] {
                continue;
            }
            let r = [1.0, p.0, p.1];
            for j in 0..3 {
                for k in 0..3 {
                    a[j][k] += r[j] * r[k];
                }
                b[j] += r[j] * p.2;
            }
        }
        let Some(c) = solve3(a, b) else { return };
        coef = c;
        let mut res: Vec<f32> = pts.iter().map(|p| (p.2 - (c[0] + c[1] * p.0 + c[2] * p.1)) as f32).collect();
        let mut ar: Vec<f32> = res.iter().map(|r| r.abs()).collect();
        let s = cfa::median_of(&mut ar) * 1.4826 + 1e-9;
        for (i, r) in res.iter_mut().enumerate() {
            // tiles brighter than the plane are likely nebula / stars: reject asymmetrically
            keep[i] = *r < 2.0 * s && *r > -4.0 * s;
        }
    }
    let (b1, b2) = (coef[1] as f32, coef[2] as f32);
    d.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let fy = y as f32 / h as f32 - 0.5;
        for (x, v) in row.iter_mut().enumerate() {
            let fx = x as f32 / w as f32 - 0.5;
            *v -= b1 * fx + b2 * fy;
        }
    });
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(a);
    if d.abs() < 1e-15 {
        return None;
    }
    let mut r = [0.0; 3];
    for k in 0..3 {
        let mut m = a;
        for i in 0..3 {
            m[i][k] = b[i];
        }
        r[k] = det(m) / d;
    }
    Some(r)
}

/// The corners of a frame on the canvas, and how far the distortion moves its edge there (px).
fn canvas_corners(f: &StackFrame, r2c: &Affine) -> ([(f64, f64); 4], f64, f64) {
    let m = r2c.compose(&f.t);
    let scale = (m.m[0] * m.m[4] - m.m[1] * m.m[3]).abs().sqrt();
    let (w, h) = (f.w as f64, f.h as f64);
    ([(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].map(|p| m.apply(p.0, p.1)), f.dist.as_ref().map_or(0.0, |d| d.max_shift) * scale, scale)
}

/// Rows of the canvas a frame reaches (which strips it is part of).
pub(crate) fn canvas_rows(f: &StackFrame, r2c: &Affine) -> (f64, f64) {
    let (c, bend, _) = canvas_corners(f, r2c);
    let y = c.map(|p| p.1);
    (y.into_iter().fold(f64::MAX, f64::min) - bend, y.into_iter().fold(f64::MIN, f64::max) + bend)
}

/// Canvas pixels a frame can reach (x0, y0, x1, y1), with a little room: only they are worked on.
pub(crate) fn canvas_box(f: &StackFrame, r2c: &Affine) -> [f64; 4] {
    let (c, bend, scale) = canvas_corners(f, r2c);
    let mg = bend + 2.0 * scale + 2.0;
    let (x, y) = (c.map(|p| p.0), c.map(|p| p.1));
    let lo = |v: [f64; 4]| (v.into_iter().fold(f64::MAX, f64::min) - mg).floor();
    let hi = |v: [f64; 4]| (v.into_iter().fold(f64::MIN, f64::max) + mg).ceil();
    [lo(x), lo(y), hi(x), hi(y)]
}

impl Prepared {
    /// The columns to work on in canvas row `v` (none if the frame does not reach it).
    #[inline]
    fn columns(&self, v: usize, cw: usize) -> std::ops::Range<usize> {
        let [x0, y0, x1, y1] = self.reach;
        // (written so that numbers that are none mean the whole row)
        if (v as f64) < y0 || v as f64 > y1 {
            return 0..0;
        }
        let a = if x0 > 0.0 { (x0 as usize).min(cw) } else { 0 };
        let b = if x1 < cw as f64 { x1.max(0.0) as usize } else { cw };
        a..b.max(a)
    }

    #[inline]
    fn map(&self, u: f64, v: f64) -> (f64, f64) {
        match &self.dist {
            None => self.m.apply(u, v),
            Some((c2r, ainv, finv, d)) => {
                let (rx, ry) = c2r.apply(u, v);
                let (qx, qy) = ainv.apply(rx, ry);
                let (px, py) = d.distort(qx, qy);
                finv.apply(px, py)
            }
        }
    }
}

#[inline]
fn sample(p: &Prepared, planes: usize, x: f64, y: f64, out: &mut [f32; 4]) -> bool {
    if x < 0.0 || y < 0.0 || x > (p.w - 1) as f64 || y > (p.h - 1) as f64 {
        return false;
    }
    let x0 = (x.floor() as usize).min(p.w - 2);
    let y0 = (y.floor() as usize).min(p.h - 2);
    let tx = (x - x0 as f64) as f32;
    let ty = (y - y0 as f64) as f32;
    let i00 = (y0 * p.w + x0) * planes;
    let i10 = i00 + planes;
    let i01 = i00 + p.w * planes;
    let i11 = i01 + planes;
    let d = &p.img;
    for c in 0..planes {
        let a = d[i00 + c] + (d[i10 + c] - d[i00 + c]) * tx;
        let b = d[i01 + c] + (d[i11 + c] - d[i01 + c]) * tx;
        out[c] = a + (b - a) * ty;
    }
    out[0].is_finite()
}

pub fn canvas_for(frames: &[StackFrame], o: &StackOpts) -> (usize, usize, Affine) {
    if let Some(c) = o.canvas {
        return c;
    }
    let s = if o.drizzle {
        0.5
    } else if o.debayer == DebayerMode::SuperPixel && frames.iter().any(|f| f.cfa.is_some()) {
        2.0
    } else {
        1.0
    };
    let (mut x0, mut y0, mut x1, mut y1) = (0.0f64, 0.0f64, o.ref_w as f64, o.ref_h as f64);
    if o.mosaic {
        for f in frames {
            for (cx, cy) in [(0.0, 0.0), (f.w as f64, 0.0), (0.0, f.h as f64), (f.w as f64, f.h as f64)] {
                let (x, y) = f.t.apply(cx, cy);
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
        x0 = x0.floor();
        y0 = y0.floor();
    }
    let cw = ((x1 - x0) / s).ceil() as usize;
    let ch = ((y1 - y0) / s).ceil() as usize;
    let c2r = Affine { m: [s, 0.0, x0 + (s - 1.0) / 2.0, 0.0, s, y0 + (s - 1.0) / 2.0] };
    (cw.min(40000), ch.min(40000), c2r)
}

/// Memory budget for one canvas strip (accumulators), bytes.
const STRIP_BUDGET: usize = 2_500_000_000;

pub fn stack(
    frames: &[StackFrame],
    o: &StackOpts,
    progress: &(dyn Fn(f32, &str) + Sync),
    cancel: &AtomicBool,
) -> Result<StackResult, String> {
    if frames.is_empty() {
        return Err(tr("スタック対象のフレームがありません", "No frames to stack").into());
    }
    // colour as soon as one frame is: the first frame alone decided before, and with a mono one
    // there, only the red of the colour frames was stacked
    let planes = if frames.iter().any(|f| f.cfa.is_some() || f.planes >= 3) { 3 } else { 1 };
    let (cw, ch, c2r) = canvas_for(frames, o);
    let npx = cw * ch;
    // accumulators ~ planes*16 bytes + 2 per pixel (pass 1), similar in pass 2
    let per_px = if o.drizzle { planes * 40 + 4 } else { planes * 16 + 4 };
    let mut rows = if o.low_memory { (STRIP_BUDGET / (per_px * cw).max(1)).clamp(64, ch.max(64)).min(ch) } else { ch };
    // memory: the output (planar f32 + coverage) plus frames being read (a few per loader thread)
    // must fit; the CPU accumulators are then cut into strips so that they fit what is left
    let out_bytes = (npx * planes * 4 + npx * 2) as u64;
    let frame_bytes = frames.iter().map(|f| f.w * f.h * 16).max().unwrap_or(0) as u64;
    let loaders = (rayon::current_num_threads().min(8) * 2) as u64;
    let base = out_bytes + loaders * frame_bytes + (512u64 << 20);
    crate::sysmem::check(base, &trf!("出力 {cw}×{ch}", "the {cw}×{ch} output"))?;
    if let Some((_, commit)) = crate::sysmem::available() {
        let left = commit.saturating_sub(base) as usize;
        let fit = (left / (per_px * cw).max(1)).max(64);
        if fit < rows {
            crate::gpu::log(&format!("memory: CPU strips cut to {fit} rows (was {rows})"));
            rows = fit.min(ch);
        }
    }
    // test: env STRIPROWS forces the strip height
    if let Some(r) = std::env::var("STRIPROWS").ok().and_then(|v| v.parse::<usize>().ok()) {
        rows = r.clamp(1, ch);
    }
    let nstrips = ch.div_ceil(rows);
    let out_gb = (npx * planes * 4 + npx * 2) as f64 / 1e9;
    progress(0.0, &trf!("キャンバス {cw}×{ch}（{nstrips}分割、出力 {out_gb:.1} GB）", "Canvas {cw}×{ch} ({nstrips} strips, output {out_gb:.1} GB)"));
    let live = o.live.as_ref().map(|l| crate::live::LiveCanvas::new(l, cw, ch, planes));
    let live = live.as_ref();

    #[cfg(feature = "gpu")]
    if o.gpu && crate::gpu::get().is_some() {
        match crate::gpu::stack_canvas(frames, o, planes, cw, ch, c2r, progress, cancel, live) {
            Ok((mut data, cov)) => {
                drizzle_gaps(frames, o, c2r, cw, ch, planes, &mut data);
                progress(1.0, tr("完了", "Done"));
                return Ok(StackResult { w: cw, h: ch, planes, data, coverage: cov, n_frames: frames.len(), canvas_to_ref: c2r });
            }
            Err(e) if crate::i18n::is_cancelled(&e) => return Err(e),
            Err(e) => {
                crate::gpu::log(&format!("GPU failed, falling back to CPU: {e}"));
                progress(0.0, &trf!("GPUで失敗（{e}）→ CPUで処理します", "GPU failed ({e}) → using the CPU"));
            }
        }
    }
    let t_cpu = std::time::Instant::now();
    let mut data = crate::sysmem::try_vec(npx * planes, 0f32)?;
    let mut cov = crate::sysmem::try_vec(npx, 0u16)?;
    let r2c = c2r.inverse();
    // vertical extent of each frame on the canvas
    let extents: Vec<(f64, f64)> = frames.iter().map(|f| canvas_rows(f, &r2c)).collect();
    // drizzle: each strip is computed with a few extra rows above and below (hole filling sees across
    // the edge), only its own rows are kept
    let margin = if o.drizzle && nstrips > 1 { crate::drizzle::STRIP_MARGIN } else { 0 };
    let span = |k: usize| ((k * rows).saturating_sub(margin), (((k + 1) * rows).min(ch) + margin).min(ch));
    let work: Vec<usize> = (0..nstrips)
        .map(|k| {
            let (ya, yb) = span(k);
            extents.iter().filter(|e| e.1 >= ya as f64 - 2.0 && e.0 <= yb as f64 + 2.0).count()
        })
        .collect();
    let total: f32 = work.iter().sum::<usize>().max(1) as f32;
    let mut done = 0usize;
    // the frames are read once and kept for the second pass and the further strips, as far as the
    // RAM goes (drizzle reads the raw files, `stack_region` the debayered frames)
    let reach = |k: usize| {
        let (ya, yb) = span(k);
        extents.iter().enumerate().filter(move |(_, e)| e.1 >= ya as f64 - 2.0 && e.0 <= yb as f64 + 2.0).map(|(i, _)| i)
    };
    let kept: Option<Kept<PreFrame>> = (!o.drizzle && o.cache.is_none())
        .then(|| {
            let uses: Vec<&PathBuf> = (0..nstrips).flat_map(|k| (0..if region_passes(work[k], o) { 2 } else { 1 }).flat_map(move |_| reach(k)).collect::<Vec<_>>()).map(|i| &frames[i].path).collect();
            (uses.len() > frames.len()).then(|| Kept::new(uses.into_iter(), kept_limit()))
        })
        .flatten();
    for k in 0..nstrips {
        let y0 = k * rows;
        let y1 = ((k + 1) * rows).min(ch);
        let (ya, yb) = span(k);
        let sel: Vec<&StackFrame> = frames
            .iter()
            .zip(&extents)
            .filter(|(_, e)| e.1 >= ya as f64 - 2.0 && e.0 <= yb as f64 + 2.0)
            .map(|(f, _)| f)
            .collect();
        let p0 = done as f32 / total;
        done += sel.len();
        let p1 = done as f32 / total;
        if sel.is_empty() {
            continue;
        }
        let sub = c2r.compose(&Affine::translate(0.0, ya as f64));
        let sh = yb - ya;
        if let Some(l) = live {
            l.keep_rows(y0, y1);
        }
        let label = if nstrips > 1 { trf!("帯{}/{} ", "strip {}/{} ", k + 1, nstrips) } else { String::new() };
        let prog = |p: f32, m: &str| progress(p, &format!("{label}{m}"));
        let (d, c) = if o.drizzle {
            crate::drizzle::drizzle_region(&sel, o, planes, cw, sh, sub, &prog, p0, p1, cancel, live.map(|l| (l, ya)))?
        } else {
            stack_region(&sel, o, planes, cw, sh, sub, &prog, p0, p1, cancel, live.map(|l| (l, ya)), kept.as_ref())?
        };
        let sn = cw * sh;
        let (i0, i1) = ((y0 - ya) * cw, (y1 - ya) * cw);
        for pl in 0..planes {
            data[pl * npx + y0 * cw..pl * npx + y1 * cw].copy_from_slice(&d[pl * sn + i0..pl * sn + i1]);
        }
        cov[y0 * cw..y1 * cw].copy_from_slice(&c[i0..i1]);
    }
    #[cfg(feature = "gpu")]
    crate::gpu::log(&format!("CPU stack done in {:.2}s (canvas {cw}x{ch}, {} frames, drizzle {})", t_cpu.elapsed().as_secs_f64(), frames.len(), o.drizzle));
    #[cfg(feature = "gpu")]
    if let Some(k) = &kept {
        crate::gpu::log(&k.note());
    }
    let _ = t_cpu;
    drizzle_gaps(frames, o, c2r, cw, ch, planes, &mut data);
    progress(1.0, tr("完了", "Done"));
    Ok(StackResult { w: cw, h: ch, planes, data, coverage: cov, n_frames: frames.len(), canvas_to_ref: c2r })
}

/// Drizzle: fill the gaps left where few frames overlap, inside the outlines of the frames.
#[allow(clippy::too_many_arguments)]
fn drizzle_gaps(frames: &[StackFrame], o: &StackOpts, c2r: Affine, cw: usize, ch: usize, planes: usize, data: &mut [f32]) {
    if !o.drizzle {
        return;
    }
    let t = std::time::Instant::now();
    let r2c = c2r.inverse();
    let quads: Vec<[(f64, f64); 4]> = frames
        .iter()
        .map(|f| {
            let m = r2c.compose(&f.t);
            let [x0, y0, x1, y1] = f.valid.map(|v| v.map(|a| a as f64)).unwrap_or([0.0, 0.0, f.w as f64, f.h as f64]);
            [m.apply(x0, y0), m.apply(x1, y0), m.apply(x1, y1), m.apply(x0, y1)]
        })
        .collect();
    let holes = data.iter().filter(|v| v.is_nan()).count();
    crate::drizzle::fill_gaps(data, cw, ch, planes, &quads);
    #[cfg(feature = "gpu")]
    crate::gpu::log(&format!("drizzle gaps: {holes} empty samples, filled inside the frames in {:.2}s", t.elapsed().as_secs_f64()));
    let _ = (t, holes);
}

/// Input for the global background-level solve.
pub struct LevelInput<'a> {
    pub info: &'a FrameInfo,
    pub t: Affine, // frame full-res -> reference
    pub gain: f32,
}

/// Solve one background plane per frame and channel so that all frames agree in their
/// overlaps (least squares over tile medians of pairwise differences, robust reweighting).
/// The frame `anchor` is held fixed. Returns level planes for StackFrame::level.
/// Smooth per-frame background correction on a coarse grid in frame pixel coordinates.
#[derive(Clone, Debug)]
pub struct BgCorr {
    pub gw: usize,
    pub gh: usize,
    /// grid cell size in full-resolution frame pixels (cell centres at (i + 0.5) * cell)
    pub cell: f32,
    pub v: [Vec<f32>; 3],
}

impl BgCorr {
    /// bilinear value at frame pixel index coordinates (x, y)
    pub fn at(&self, c: usize, x: f32, y: f32) -> f32 {
        let gx = ((x + 0.5) / self.cell - 0.5).clamp(0.0, (self.gw - 1) as f32);
        let gy = ((y + 0.5) / self.cell - 0.5).clamp(0.0, (self.gh - 1) as f32);
        let x0 = (gx as usize).min(self.gw.saturating_sub(2));
        let y0 = (gy as usize).min(self.gh.saturating_sub(2));
        let (tx, ty) = (gx - x0 as f32, gy - y0 as f32);
        let x1 = (x0 + 1).min(self.gw - 1);
        let y1 = (y0 + 1).min(self.gh - 1);
        let g = &self.v[c];
        let a = g[y0 * self.gw + x0] * (1.0 - tx) + g[y0 * self.gw + x1] * tx;
        let b = g[y1 * self.gw + x0] * (1.0 - tx) + g[y1 * self.gw + x1] * tx;
        a * (1.0 - ty) + b * ty
    }
}

/// Local normalisation: compare each frame's background (coarse tiles, after the level surfaces) with
/// the consensus of all frames at the same sky position and return a smooth correction per frame.
/// Removes background structure that only some frames have (thin cloud, haze bands of one night,
/// sensor-aligned bands) wherever other frames overlap. Real sky structure is shared and kept.
pub fn local_normalize(items: &[LevelInput], levels: &[[[f32; 7]; 3]], weights: &[f32], progress: &(dyn Fn(f32, &str) + Sync)) -> Vec<Option<BgCorr>> {
    const TILE: usize = 6; // small pixels per tile
    let n = items.len();
    progress(0.0, tr("背景の局所合わせ…", "Local background matching…"));
    // per frame tile medians (normalised like `prepare`, without ref_bg) and their reference positions
    struct T {
        gw: usize,
        gh: usize,
        cell: f64,
        val: [Vec<f32>; 3],
        pos: Vec<(f64, f64)>,
    }
    let tiles: Vec<Option<T>> = items
        .par_iter()
        .zip(levels.par_iter())
        .map(|(it, lv)| {
            let f = it.info;
            let (sw, sh) = (f.sw, f.sh);
            let ni = sw * sh;
            if f.small_rgb.len() < 3 * ni || sw < 4 * TILE || sh < 4 * TILE {
                return None;
            }
            let (gw, gh) = (sw / TILE, sh / TILE);
            let cell = TILE as f64 * f.small_px;
            let mut val: [Vec<f32>; 3] = [vec![0f32; gw * gh], vec![0f32; gw * gh], vec![0f32; gw * gh]];
            let mut pos = vec![(0f64, 0f64); gw * gh];
            let mut buf = Vec::with_capacity(TILE * TILE);
            for gy in 0..gh {
                for gx in 0..gw {
                    let (cx, cy) = ((gx as f64 + 0.5) * cell - 0.5, (gy as f64 + 0.5) * cell - 0.5);
                    pos[gy * gw + gx] = it.t.apply(cx, cy);
                    if let Some([x0, y0, x1, y1]) = f.valid {
                        if cx < x0 as f64 || cy < y0 as f64 || cx >= x1 as f64 || cy >= y1 as f64 {
                            for c in 0..3 {
                                val[c][gy * gw + gx] = f32::NAN;
                            }
                            continue;
                        }
                    }
                    let (u, v) = ((cx / f.w as f64 - 0.5) as f32, (cy / f.h as f64 - 0.5) as f32);
                    for c in 0..3 {
                        buf.clear();
                        for y in gy * TILE..(gy + 1) * TILE {
                            for x in gx * TILE..(gx + 1) * TILE {
                                buf.push(f.small_rgb[c * ni + y * sw + x]);
                            }
                        }
                        let m = cfa::median_of(&mut buf);
                        let l = &lv[c];
                        val[c][gy * gw + gx] = (m - f.chan_bg[c]) * it.gain * (1.0 + l[6]) - level_at(l, u, v);
                    }
                }
            }
            Some(T { gw, gh, cell, val, pos })
        })
        .collect();
    // consensus grid in reference coordinates
    let cell = tiles.iter().flatten().map(|t| t.cell).fold(f64::MAX, f64::min);
    if !cell.is_finite() {
        return vec![None; n];
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for t in tiles.iter().flatten() {
        for &(x, y) in &t.pos {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
    }
    let cw = ((x1 - x0) / cell) as usize + 1;
    let ch = ((y1 - y0) / cell) as usize + 1;
    let cidx = |x: f64, y: f64| -> usize { (((y - y0) / cell) as usize).min(ch - 1) * cw + (((x - x0) / cell) as usize).min(cw - 1) };
    let mut cons: [Vec<f32>; 3] = [vec![f32::NAN; cw * ch], vec![f32::NAN; cw * ch], vec![f32::NAN; cw * ch]];
    {
        let mut lists: Vec<Vec<(usize, [f32; 3])>> = vec![Vec::new(); cw * ch];
        for (fi, t) in tiles.iter().enumerate() {
            if let Some(t) = t {
                for k in 0..t.gw * t.gh {
                    if !t.val[0][k].is_finite() {
                        continue;
                    }
                    let (x, y) = t.pos[k];
                    lists[cidx(x, y)].push((fi, [t.val[0][k], t.val[1][k], t.val[2][k]]));
                }
            }
        }
        let res: Vec<[f32; 3]> = lists
            .par_iter()
            .map(|l| {
                let mut nf: Vec<usize> = l.iter().map(|e| e.0).collect();
                nf.sort_unstable();
                nf.dedup();
                if nf.len() < 3 {
                    return [f32::NAN; 3];
                }
                // weighted median (frame weight = number of subs / SNR weight): a stacked file of a clean
                // night outvotes a short session with a band
                let mut out = [0f32; 3];
                for (c, o) in out.iter_mut().enumerate() {
                    let mut v: Vec<(f32, f32)> = l.iter().map(|e| (e.1[c], weights.get(e.0).copied().unwrap_or(1.0).max(1e-6))).collect();
                    v.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let tot: f32 = v.iter().map(|e| e.1).sum();
                    let mut acc = 0f32;
                    *o = v[v.len() - 1].0;
                    for e in &v {
                        acc += e.1;
                        if acc >= 0.5 * tot {
                            *o = e.0;
                            break;
                        }
                    }
                }
                out
            })
            .collect();
        for (k, r) in res.iter().enumerate() {
            for c in 0..3 {
                cons[c][k] = r[c];
            }
        }
    }
    progress(0.5, tr("背景の局所合わせ（補正量）…", "Local background matching (corrections)…"));
    // per frame difference -> fill gaps -> median 5x5 -> blur
    tiles
        .par_iter()
        .map(|t| {
            let t = t.as_ref()?;
            let (gw, gh) = (t.gw, t.gh);
            let mut out: [Vec<f32>; 3] = [vec![0f32; gw * gh], vec![0f32; gw * gh], vec![0f32; gw * gh]];
            let mut any = false;
            for c in 0..3 {
                let mut d = vec![f32::NAN; gw * gh];
                for k in 0..gw * gh {
                    let (x, y) = t.pos[k];
                    let r = cons[c][cidx(x, y)];
                    if r.is_finite() && t.val[c][k].is_finite() {
                        d[k] = t.val[c][k] - r;
                    }
                }
                let valid = d.iter().filter(|v| v.is_finite()).count();
                if valid < gw * gh / 10 {
                    continue;
                }
                any = true;
                // median 5x5 (robust to stars / residual mismatches), ignoring gaps
                let mut m = vec![f32::NAN; gw * gh];
                let mut buf = Vec::with_capacity(25);
                for y in 0..gh {
                    for x in 0..gw {
                        buf.clear();
                        for yy in y.saturating_sub(2)..(y + 3).min(gh) {
                            for xx in x.saturating_sub(2)..(x + 3).min(gw) {
                                let v = d[yy * gw + xx];
                                if v.is_finite() {
                                    buf.push(v);
                                }
                            }
                        }
                        if buf.len() >= 5 {
                            m[y * gw + x] = cfa::median_of(&mut buf);
                        }
                    }
                }
                // fill gaps by iterative neighbour averaging, then fade to 0 far from data
                for _ in 0..(gw + gh) {
                    let prev = m.clone();
                    let mut changed = false;
                    for y in 0..gh {
                        for x in 0..gw {
                            if prev[y * gw + x].is_finite() {
                                continue;
                            }
                            let (mut s, mut nn) = (0f32, 0f32);
                            for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                                let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                                if xx >= 0 && yy >= 0 && (xx as usize) < gw && (yy as usize) < gh {
                                    let v = prev[yy as usize * gw + xx as usize];
                                    if v.is_finite() {
                                        s += v;
                                        nn += 1.0;
                                    }
                                }
                            }
                            if nn > 0.0 {
                                m[y * gw + x] = s / nn;
                                changed = true;
                            }
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                // separable blur (binomial 1-4-6-4-1, twice)
                let mut a: Vec<f32> = m.iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect();
                let k = [1.0f32, 4.0, 6.0, 4.0, 1.0];
                for _ in 0..2 {
                    let mut b = vec![0f32; gw * gh];
                    for y in 0..gh {
                        for x in 0..gw {
                            let (mut s, mut ws) = (0f32, 0f32);
                            for (j, &kk) in k.iter().enumerate() {
                                let xx = x as i64 + j as i64 - 2;
                                if xx >= 0 && (xx as usize) < gw {
                                    s += kk * a[y * gw + xx as usize];
                                    ws += kk;
                                }
                            }
                            b[y * gw + x] = s / ws;
                        }
                    }
                    for y in 0..gh {
                        for x in 0..gw {
                            let (mut s, mut ws) = (0f32, 0f32);
                            for (j, &kk) in k.iter().enumerate() {
                                let yy = y as i64 + j as i64 - 2;
                                if yy >= 0 && (yy as usize) < gh {
                                    s += kk * b[yy as usize * gw + x];
                                    ws += kk;
                                }
                            }
                            a[y * gw + x] = s / ws;
                        }
                    }
                }
                out[c] = a;
            }
            if !any {
                return None;
            }
            Some(BgCorr { gw, gh, cell: t.cell as f32, v: out })
        })
        .collect()
}

/// A FITS file by extension, excluding macOS resource forks ("._name", "__MACOSX" folders).
pub fn is_fits_file(p: &Path) -> bool {
    let ext_ok = p.extension().map(|x| matches!(x.to_string_lossy().to_ascii_lowercase().as_str(), "fit" | "fits" | "fts")).unwrap_or(false);
    let name_ok = p.file_name().map(|n| !n.to_string_lossy().starts_with("._")).unwrap_or(false);
    let mac = p.components().any(|c| c.as_os_str() == "__MACOSX");
    ext_ok && name_ok && !mac
}

/// Mosaic edge feathering: frame weights ramp up over this fraction of the shorter frame side,
/// so that panel/session boundaries blend instead of stepping.
pub const FEATHER: f32 = 0.12;

/// Weight factor for a sample at (x, y) in a w×h frame (smoothstep from the edge, small floor).
#[inline]
pub fn feather_w(x: f32, y: f32, w: f32, h: f32, frac: f32) -> f32 {
    if frac <= 0.0 {
        return 1.0;
    }
    let d = x.min(w - 1.0 - x).min(y).min(h - 1.0 - y).max(0.0);
    let t = (d / (frac * w.min(h))).min(1.0);
    (t * t * (3.0 - 2.0 * t)).max(1e-3)
}

/// Background level surface (1, u, v, u², uv, v²) with u, v = frame position / size - 0.5.
#[inline]
pub fn level_at(l: &[f32; 7], u: f32, v: f32) -> f32 {
    l[0] + l[1] * u + l[2] * v + l[3] * u * u + l[4] * u * v + l[5] * v * v
}

/// Observations (tile pairs, as estimated) aimed at in the background level solve, at least and per
/// frame; beyond, tiles are sampled. About half the estimate remains (partial overlaps, borders).
/// Meissa (221 frames): ~4500 real points per frame move the levels by 1e-5 rms against all
/// tiles, ~1300 per frame by 2e-4.
pub const LEVEL_POINTS: usize = 3_000_000;
pub const LEVEL_POINTS_PER_FRAME: usize = 12_000;

/// Overlap partners kept per frame in the background level solve (0: all pairs). Tried 24 / 12
/// (env LEVELCAP) on Meissa (221 frames): 4x faster but the levels moved by rms 0.0007 (max 0.003)
/// against a spread of 0.004 between frames, so all pairs are kept until that is shown harmless.
pub const LEVEL_PARTNERS: usize = 0;

/// `stop`: polled between the steps (the dense solve takes about a minute for a thousand frames
/// on 2 cores); when it says stop, the levels found so far (zeros) are returned.
pub fn solve_levels(
    items: &[LevelInput],
    anchor: usize,
    progress: &(dyn Fn(f32, &str) + Sync),
    stop: &(dyn Fn() -> bool + Sync),
) -> Vec<[[f32; 7]; 3]> {
    let n = items.len();
    let mut out = vec![[[0f32; 7]; 3]; n];
    if n < 2 {
        return out;
    }
    progress(0.0, tr("背景レベルを解いています（重なりの比較）…", "Solving background levels (comparing overlaps)…"));
    let t_start = std::time::Instant::now();
    const TILE: usize = 8;
    // the shader (gpu.wgsl `lvpts`) holds the pixels of one tile in arrays of 64
    const _: () = assert!(TILE * TILE <= 64);
    // footprints in reference coordinates
    let boxes: Vec<(f64, f64, f64, f64)> = items
        .iter()
        .map(|it| {
            let f = it.info;
            let pts: Vec<(f64, f64)> =
                [(0.0, 0.0), (f.w as f64, 0.0), (0.0, f.h as f64), (f.w as f64, f.h as f64)].iter().map(|&(x, y)| it.t.apply(x, y)).collect();
            (
                pts.iter().map(|p| p.0).fold(f64::MAX, f64::min),
                pts.iter().map(|p| p.1).fold(f64::MAX, f64::min),
                pts.iter().map(|p| p.0).fold(f64::MIN, f64::max),
                pts.iter().map(|p| p.1).fold(f64::MIN, f64::max),
            )
        })
        .collect();
    // per frame: smooth local background on the tile grid (tile medians, then 5x5 median) so that the
    // gain estimate only sees small-scale signal (nebula structure), not background gradients
    struct BgGrid {
        gw: usize,
        gh: usize,
        v: [Vec<f32>; 3],
    }
    let grids: Vec<Option<BgGrid>> = items
        .par_iter()
        .map(|it| {
            if stop() {
                return None;
            }
            let f = it.info;
            let (sw, sh) = (f.sw, f.sh);
            let ni = sw * sh;
            if f.small_rgb.len() < 3 * ni || sw < TILE || sh < TILE {
                return None;
            }
            let (gw, gh) = (sw / TILE, sh / TILE);
            let mut tm: [Vec<f32>; 3] = [vec![0f32; gw * gh], vec![0f32; gw * gh], vec![0f32; gw * gh]];
            let mut buf = Vec::with_capacity(TILE * TILE);
            for c in 0..3 {
                for gy in 0..gh {
                    for gx in 0..gw {
                        buf.clear();
                        for y in gy * TILE..(gy + 1) * TILE {
                            for x in gx * TILE..(gx + 1) * TILE {
                                buf.push(f.small_rgb[c * ni + y * sw + x]);
                            }
                        }
                        tm[c][gy * gw + gx] = cfa::median_of(&mut buf);
                    }
                }
            }
            let mut v: [Vec<f32>; 3] = [vec![0f32; gw * gh], vec![0f32; gw * gh], vec![0f32; gw * gh]];
            for c in 0..3 {
                for gy in 0..gh {
                    for gx in 0..gw {
                        buf.clear();
                        for yy in gy.saturating_sub(2)..(gy + 3).min(gh) {
                            for xx in gx.saturating_sub(2)..(gx + 3).min(gw) {
                                buf.push(tm[c][yy * gw + xx]);
                            }
                        }
                        v[c][gy * gw + gx] = (cfa::median_of(&mut buf) - f.chan_bg[c]) * it.gain;
                    }
                }
            }
            Some(BgGrid { gw, gh, v })
        })
        .collect();
    let bg_at = |k: usize, x: f64, y: f64, c: usize| -> f32 {
        let g = grids[k].as_ref().unwrap();
        let f = items[k].info;
        let gx = ((x / f.small_px) / TILE as f64).floor().clamp(0.0, (g.gw - 1) as f64) as usize;
        let gy = ((y / f.small_px) / TILE as f64).floor().clamp(0.0, (g.gh - 1) as f64) as usize;
        g.v[c][gy * g.gw + gx]
    };
    let t_pairs = std::time::Instant::now();
    // overlapping pairs; per frame only a sample of its partners spread over the whole range of
    // overlap (so the links between panels stay), as all pairs grow as n^2: 880 frames of one
    // field are 390k pairs, with the same solution from a few dozen links per frame
    let cap: usize = std::env::var("LEVELCAP").ok().and_then(|v| v.parse().ok()).map_or(LEVEL_PARTNERS, |c: usize| if c == 0 { 0 } else { c.max(2) });
    let mut partners: Vec<Vec<(f64, usize)>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = (boxes[i], boxes[j]);
            let ox = (a.2.min(b.2) - a.0.max(b.0)).max(0.0);
            let oy = (a.3.min(b.3) - a.1.max(b.1)).max(0.0);
            let area = ((a.2 - a.0) * (a.3 - a.1)).min((b.2 - b.0) * (b.3 - b.1));
            if ox * oy > 0.03 * area && grids[i].is_some() && grids[j].is_some() {
                let f = ox * oy / area;
                partners[i].push((f, j));
                partners[j].push((f, i));
            }
        }
    }
    let mut keep = std::collections::HashSet::new();
    for (i, p) in partners.iter_mut().enumerate() {
        if cap == 0 || p.len() <= cap {
            keep.extend(p.iter().map(|&(_, j)| (i.min(j), i.max(j))));
            continue;
        }
        // sorted by overlap, then by index (deterministic); evenly spaced picks
        p.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for k in 0..cap {
            let j = p[k * (p.len() - 1) / (cap - 1)].1;
            keep.insert((i.min(j), i.max(j)));
        }
    }
    let mut pairs: Vec<(usize, usize)> = keep.into_iter().collect();
    pairs.sort_unstable();
    let t_pairs = t_pairs.elapsed().as_secs_f64();
    struct Obs {
        i: usize,
        ui: f32,
        vi: f32,
        j: usize,
        uj: f32,
        vj: f32,
        d: [f32; 3],   // median(a - b)
        a: [f32; 3],   // median(a)
        b: [f32; 3],   // median(b)
        ahp: [f32; 3], // a minus its local background
        bhp: [f32; 3],
    }
    let tile_par: Option<usize> = std::env::var("LEVELTILEPAR").ok().and_then(|v| v.parse().ok());
    // Every overlapping pair contributes, but with many frames of one field (880 frames: 390k
    // pairs, ~170 tiles each) the tiles are sampled so that about LEVEL_POINTS observations remain:
    // memory and time stay bounded, and with the regularisation scaled by the observations the
    // solution does not move beyond its noise (Meissa: every 2nd tile changes it by 3e-5 rms)
    let budget: usize = std::env::var("LEVELOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(LEVEL_POINTS.max(LEVEL_POINTS_PER_FRAME * n));
    let est: usize = pairs
        .iter()
        .map(|&(i, _)| {
            let f = items[i].info;
            (f.sw / TILE) * (f.sh / TILE)
        })
        .sum::<usize>()
        * 6
        / 10;
    let stride = est.div_ceil(budget.max(1)).max(1);
    let sample_stride = if tile_par.is_some() { 2 } else { stride };
    // on the GPU when it is on (the same tiles, the same medians; the CPU when it cannot)
    // (a small set: the CPU is quicker than sending the images)
    #[cfg(feature = "gpu")]
    let gpu_obs: Option<Vec<Obs>> = if crate::gpu::wanted() && tile_par.is_none() && est / stride >= 200_000 {
        let t_g = std::time::Instant::now();
        let mut offs = Vec::with_capacity(n);
        let mut raw: Vec<f32> = Vec::new();
        let mut ftab = vec![0f32; 16 * n];
        let mut ok = true;
        for (k, it) in items.iter().enumerate() {
            let f = it.info;
            if f.small_rgb.len() < 3 * f.sw * f.sh || raw.len() > u32::MAX as usize / 2 {
                ok = false;
                break;
            }
            offs.push(raw.len());
            let t = &mut ftab[16 * k..16 * k + 16];
            t[0] = f32::from_bits(raw.len() as u32);
            raw.extend_from_slice(&f.small_rgb[..3 * f.sw * f.sh]);
            t[1] = f.sw as f32;
            t[2] = f.sh as f32;
            t[3] = f.small_px as f32;
            t[4..7].copy_from_slice(&f.chan_bg);
            t[7] = it.gain;
            match f.valid {
                Some([x0, y0, x1, y1]) => {
                    t[8] = x0 as f32;
                    t[9] = y0 as f32;
                    t[10] = x1 as f32;
                    t[11] = y1 as f32;
                }
                None => {
                    t[8] = -1e30;
                    t[9] = -1e30;
                    t[10] = 1e30;
                    t[11] = 1e30;
                }
            }
            t[12] = f.w as f32;
            t[13] = f.h as f32;
        }
        let mut ptab = vec![0f32; 8 * pairs.len()];
        let mut work: Vec<[u32; 2]> = Vec::new();
        if ok {
            for (pk, &(i, j)) in pairs.iter().enumerate() {
                let (fi, fj) = (items[i].info, items[j].info);
                let m = items[j].t.inverse().compose(&items[i].t);
                let pt = &mut ptab[8 * pk..8 * pk + 8];
                pt[0] = f32::from_bits(i as u32);
                pt[1] = f32::from_bits(j as u32);
                let mc = m.m;
                for q in 0..6 {
                    pt[2 + q] = mc[q] as f32;
                }
                let (lo_x, lo_y, hi_x, hi_y) = {
                    let (x0, y0, x1, y1) = match fj.valid {
                        Some([x0, y0, x1, y1]) => (x0 as f64, y0 as f64, x1 as f64, y1 as f64),
                        None => (0.0, 0.0, fj.w as f64, fj.h as f64),
                    };
                    let mg = 2.0 * fj.small_px;
                    (x0.max(0.0) - mg, y0.max(0.0) - mg, x1.min(fj.w as f64) + mg, y1.min(fj.h as f64) + mg)
                };
                let (sw, sh) = (fi.sw, fi.sh);
                let mut ty = 1;
                while ty + TILE < sh {
                    let mut tx = 1;
                    while tx + TILE < sw {
                        let (gx, gy) = (tx / TILE, ty / TILE);
                        let skip = stride > 1 && (gx * 7 + gy * 13 + i * 31 + j * 17) % stride != 0;
                        if !skip {
                            let corner = |x: usize, y: usize| m.apply((x as f64 + 0.5) * fi.small_px - 0.5, (y as f64 + 0.5) * fi.small_px - 0.5);
                            let cs = [corner(tx, ty), corner(tx + TILE - 1, ty), corner(tx, ty + TILE - 1), corner(tx + TILE - 1, ty + TILE - 1)];
                            let out = cs.iter().all(|c| c.0 < lo_x) || cs.iter().all(|c| c.0 > hi_x) || cs.iter().all(|c| c.1 < lo_y) || cs.iter().all(|c| c.1 > hi_y);
                            if !out {
                                work.push([pk as u32, ((tx as u32) << 16) | ty as u32]);
                            }
                        }
                        tx += TILE;
                    }
                    ty += TILE;
                }
            }
        }
        let never = AtomicBool::new(false);
        match ok.then(|| crate::gpu::level_points(&raw, &ftab, &ptab, &work, TILE, &never)) {
            Some(Ok(v)) => {
                let mut o = Vec::with_capacity(work.len() / 2);
                for (w, r) in work.iter().zip(v.chunks(10)) {
                    if (r[0] as usize) * 4 < TILE * TILE * 3 {
                        continue;
                    }
                    let (i, j) = pairs[w[0] as usize];
                    let (fi, fj) = (items[i].info, items[j].info);
                    let m = items[j].t.inverse().compose(&items[i].t);
                    let (tx, ty) = ((w[1] >> 16) as usize, (w[1] & 0xffff) as usize);
                    let cxs = (tx as f64 + TILE as f64 / 2.0) * fi.small_px;
                    let cys = (ty as f64 + TILE as f64 / 2.0) * fi.small_px;
                    let (xj, yj) = m.apply(cxs, cys);
                    let mut ob = Obs {
                        i,
                        ui: (cxs / fi.w as f64 - 0.5) as f32,
                        vi: (cys / fi.h as f64 - 0.5) as f32,
                        j,
                        uj: (xj / fj.w as f64 - 0.5) as f32,
                        vj: (yj / fj.h as f64 - 0.5) as f32,
                        d: [r[1], r[2], r[3]],
                        a: [r[4], r[5], r[6]],
                        b: [r[7], r[8], r[9]],
                        ahp: [0.0; 3],
                        bhp: [0.0; 3],
                    };
                    for c in 0..3 {
                        ob.ahp[c] = ob.a[c] - bg_at(i, cxs, cys, c);
                        ob.bhp[c] = ob.b[c] - bg_at(j, xj, yj, c);
                    }
                    o.push(ob);
                }
                crate::gpu::log(&format!("level solve: points on the GPU, {} tiles in {:.1}s", work.len(), t_g.elapsed().as_secs_f64()));
                Some(o)
            }
            Some(Err(e)) => {
                crate::gpu::log(&format!("level solve: points on the GPU failed ({e}), on the CPU"));
                None
            }
            None => None,
        }
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    let gpu_obs: Option<Vec<Obs>> = None;
    let check = std::env::var_os("LVCHECK").is_some();
    let (gpu_obs2, gpu_obs) = if check { (None, gpu_obs) } else { (gpu_obs, None) };
    let obs: Vec<Obs> = if let Some(o) = gpu_obs2 { o } else { pairs
        .par_iter()
        .flat_map_iter(|&(i, j)| {
            if stop() {
                return Vec::new().into_iter();
            }
            let (fi, fj) = (items[i].info, items[j].info);
            let m = items[j].t.inverse().compose(&items[i].t); // i full -> j full
            let (gi, gj) = (items[i].gain, items[j].gain);
            let (sw, sh) = (fi.sw, fi.sh);
            let ni = sw * sh;
            let nj = fj.sw * fj.sh;
            let tile = TILE;
            let mut res: Vec<Obs> = Vec::new();
            // buffers reused for every tile (nine new vectors per tile were ~100 million
            // allocations for 1085 frames)
            let mut d: [Vec<f32>; 3] = [Vec::with_capacity(64), Vec::with_capacity(64), Vec::with_capacity(64)];
            let mut va: [Vec<f32>; 3] = [Vec::with_capacity(64), Vec::with_capacity(64), Vec::with_capacity(64)];
            let mut vb: [Vec<f32>; 3] = [Vec::with_capacity(64), Vec::with_capacity(64), Vec::with_capacity(64)];
            // frame j's usable area in its full pixels, 2 small pixels wider (a tile whose corners
            // all fall beyond one side of it has no pixel there: skipped without testing each)
            let (lo_x, lo_y, hi_x, hi_y) = {
                let (x0, y0, x1, y1) = match fj.valid {
                    Some([x0, y0, x1, y1]) => (x0 as f64, y0 as f64, x1 as f64, y1 as f64),
                    None => (0.0, 0.0, fj.w as f64, fj.h as f64),
                };
                let mg = 2.0 * fj.small_px;
                (x0.max(0.0) - mg, y0.max(0.0) - mg, x1.min(fj.w as f64) + mg, y1.min(fj.h as f64) + mg)
            };
            let mut ty = 1;
            while ty + tile < sh {
                let mut tx = 1;
                while tx + tile < sw {
                    // tile sampling (see `stride`), scattered differently for every pair
                    let (gx, gy) = (tx / tile, ty / tile);
                    let skip = match tile_par {
                        Some(pp) => (gx + gy) % 2 != pp,
                        None => stride > 1 && (gx * 7 + gy * 13 + i * 31 + j * 17) % stride != 0,
                    };
                    if skip {
                        tx += tile;
                        continue;
                    }
                    {
                        let corner = |x: usize, y: usize| m.apply((x as f64 + 0.5) * fi.small_px - 0.5, (y as f64 + 0.5) * fi.small_px - 0.5);
                        let cs = [corner(tx, ty), corner(tx + tile - 1, ty), corner(tx, ty + tile - 1), corner(tx + tile - 1, ty + tile - 1)];
                        if cs.iter().all(|c| c.0 < lo_x) || cs.iter().all(|c| c.0 > hi_x) || cs.iter().all(|c| c.1 < lo_y) || cs.iter().all(|c| c.1 > hi_y) {
                            tx += tile;
                            continue;
                        }
                    }
                    for v in d.iter_mut().chain(va.iter_mut()).chain(vb.iter_mut()) {
                        v.clear();
                    }
                    for y in ty..ty + tile {
                        for x in tx..tx + tile {
                            let xf = (x as f64 + 0.5) * fi.small_px - 0.5;
                            let yf = (y as f64 + 0.5) * fi.small_px - 0.5;
                            let (xj, yj) = m.apply(xf, yf);
                            let inside = |f: &FrameInfo, x: f64, y: f64| match f.valid {
                                Some([x0, y0, x1, y1]) => x >= x0 as f64 && y >= y0 as f64 && x < x1 as f64 && y < y1 as f64,
                                None => true,
                            };
                            if !inside(fi, xf, yf) || !inside(fj, xj, yj) {
                                continue;
                            }
                            let uj = ((xj + 0.5) / fj.small_px - 0.5).round();
                            let vj = ((yj + 0.5) / fj.small_px - 0.5).round();
                            if uj < 1.0 || vj < 1.0 || uj >= (fj.sw - 1) as f64 || vj >= (fj.sh - 1) as f64 {
                                continue;
                            }
                            let k = vj as usize * fj.sw + uj as usize;
                            for c in 0..3 {
                                let a = (fi.small_rgb[c * ni + y * sw + x] - fi.chan_bg[c]) * gi;
                                let b = (fj.small_rgb[c * nj + k] - fj.chan_bg[c]) * gj;
                                d[c].push(a - b);
                                va[c].push(a);
                                vb[c].push(b);
                            }
                        }
                    }
                    if d[0].len() >= tile * tile * 3 / 4 {
                        let cxs = (tx as f64 + tile as f64 / 2.0) * fi.small_px;
                        let cys = (ty as f64 + tile as f64 / 2.0) * fi.small_px;
                        let (xj, yj) = m.apply(cxs, cys);
                        let mut o = Obs {
                            i,
                            ui: (cxs / fi.w as f64 - 0.5) as f32,
                            vi: (cys / fi.h as f64 - 0.5) as f32,
                            j,
                            uj: (xj / fj.w as f64 - 0.5) as f32,
                            vj: (yj / fj.h as f64 - 0.5) as f32,
                            d: [0.0; 3],
                            a: [0.0; 3],
                            b: [0.0; 3],
                            ahp: [0.0; 3],
                            bhp: [0.0; 3],
                        };
                        for c in 0..3 {
                            o.d[c] = cfa::median_of(&mut d[c]);
                            o.a[c] = cfa::median_of(&mut va[c]);
                            o.b[c] = cfa::median_of(&mut vb[c]);
                            o.ahp[c] = o.a[c] - bg_at(i, cxs, cys, c);
                            o.bhp[c] = o.b[c] - bg_at(j, xj, yj, c);
                        }
                        res.push(o);
                    }
                    tx += tile;
                }
                ty += tile;
            }
            res.into_iter()
        })
        .collect() };
    #[cfg(feature = "gpu")]
    if check {
        if let Some(g) = &gpu_obs {
            let (mut same, mut diff, mut md) = (0usize, 0usize, 0f32);
            for (x, y) in g.iter().zip(&obs) {
                let e = (0..3).map(|c| (x.d[c] - y.d[c]).abs().max((x.a[c] - y.a[c]).abs()).max((x.b[c] - y.b[c]).abs())).fold(0f32, f32::max);
                if e == 0.0 && x.i == y.i && x.j == y.j { same += 1 } else { diff += 1; md = md.max(e) }
            }
            crate::gpu::log(&format!("LVCHECK gpu {} cpu {} same {same} differ {diff} max {md:.3e}", g.len(), obs.len()));
        }
    }
    crate::gpu::log(&format!("level solve: {n} frames, {} pairs (pair search {t_pairs:.2}s), {} points (every {stride}. tile), grids and points {:.1}s", pairs.len(), obs.len(), t_start.elapsed().as_secs_f64()));
    progress(0.4, &trf!("背景レベルを解いています（{}組・{}点）…", "Solving background levels ({} pairs, {} points)…", pairs.len(), obs.len()));
    if obs.is_empty() || stop() {
        return out;
    }

    // ---- step 1: per-channel gain corrections k from small-scale signal only:
    //      ahp(1+ki) = bhp(1+kj)  =>  ahp - bhp ≈ (kj - ki)·s,  s = (ahp + bhp)/2 (noise-symmetric regressor)
    // experimental (off): with nebula-poor channels it is poorly constrained and did not reduce session mismatch
    let use_gain = std::env::var("FS_GAIN").is_ok();
    let mut gains = vec![[0f64; 3]; n];
    if use_gain {
        for c in 0..3 {
            let mut w = vec![1f64; obs.len()];
            let ss: f64 = obs.iter().map(|o| (0.5 * (o.ahp[c] + o.bhp[c]) as f64).powi(2)).sum();
            let reg = (0.02 * ss / n as f64).max(1e-12);
            for _iter in 0..4 {
                let mut a = vec![0f64; n * n];
                let mut b = vec![0f64; n];
                for (o, &wk) in obs.iter().zip(&w) {
                    let sv = 0.5 * (o.ahp[c] + o.bhp[c]) as f64;
                    let dk = (o.ahp[c] - o.bhp[c]) as f64;
                    // dk = -ki s + kj s
                    let (p, q) = (o.i, o.j);
                    a[p * n + p] += wk * sv * sv;
                    a[q * n + q] += wk * sv * sv;
                    a[p * n + q] -= wk * sv * sv;
                    a[q * n + p] -= wk * sv * sv;
                    b[p] -= wk * sv * dk;
                    b[q] += wk * sv * dk;
                }
                for i in 0..n {
                    a[i * n + i] += reg;
                }
                a[anchor * n + anchor] += 1e9 * reg.max(1.0);
                let Some(k) = cholesky_solve(&mut a, &b, n) else { break };
                let res: Vec<f64> = obs
                    .iter()
                    .map(|o| {
                        let sv = 0.5 * (o.ahp[c] + o.bhp[c]) as f64;
                        (o.ahp[c] - o.bhp[c]) as f64 - (k[o.j] - k[o.i]) * sv
                    })
                    .collect();
                let mut ar: Vec<f32> = res.iter().map(|r| r.abs() as f32).collect();
                let sg = (cfa::median_of(&mut ar) as f64 * 1.4826).max(1e-12);
                for (kk, r) in res.iter().enumerate() {
                    let z = r.abs() / (1.5 * sg);
                    w[kk] = if z <= 1.0 { 1.0 } else { 1.0 / z };
                }
                for i in 0..n {
                    gains[i][c] = k[i].clamp(-0.5, 1.0);
                }
            }
        }
    }

    // ---- step 2: background surfaces on the gain-corrected values
    // quadratic surfaces per frame and channel (planes only for very large sets to bound the dense solve)
    let nt = match std::env::var("FS_LEVEL_TERMS").ok().as_deref() {
        Some("3") => 3,
        _ if n <= 700 => 6,
        _ => 3,
    };
    let dim = nt * n;
    let basis = |u: f64, v: f64| -> [f64; 6] { [1.0, u, v, u * u, u * v, v * v] };
    let mut resid = [0f64; 3];
    let (mut t_acc, mut t_chol, mut t_rw) = (0f64, 0f64, 0f64);
    for c in 0..3 {
        let dc: Vec<f64> = obs.iter().map(|o| o.d[c] as f64 + gains[o.i][c] * o.a[c] as f64 - gains[o.j][c] * o.b[c] as f64).collect();
        let mut w = vec![1f64; obs.len()];
        let mut x = vec![0f64; dim];
        for _iter in 0..4 {
            if stop() {
                return out;
            }
            // accumulate the normal equations in a few large chunks (one dense matrix per chunk);
            // the number of chunks is limited so that the partial matrices stay within ~1 GB
            // (700 frames: one matrix is ~140 MB)
            let ta = std::time::Instant::now();
            let mat_bytes = (dim * dim * 8).max(1);
            let nchunk = rayon::current_num_threads().clamp(1, 16).min(((1usize << 30) / mat_bytes).max(1));
            let csz = obs.len().div_ceil(nchunk).max(1);
            let parts: Vec<(Vec<f64>, Vec<f64>)> = obs
                .par_chunks(csz)
                .zip(w.par_chunks(csz))
                .zip(dc.par_chunks(csz))
                .map(|((oc, wc), dcc)| {
                    let mut a = vec![0f64; dim * dim];
                    let mut b = vec![0f64; dim];
                    // the observations come pair by pair: summed in a small 12x12 block per pair
                    // and added to the large matrix once per pair (added per observation, the
                    // scattered writes into the large matrix took most of the solve)
                    let m = 2 * nt;
                    let mut la = [0f64; 144];
                    let mut lb = [0f64; 12];
                    let mut cur: Option<(usize, usize)> = None;
                    let flush = |a: &mut [f64], b: &mut [f64], (i, j): (usize, usize), la: &mut [f64; 144], lb: &mut [f64; 12]| {
                        let mut idx = [0usize; 12];
                        for t in 0..nt {
                            idx[t] = nt * i + t;
                            idx[nt + t] = nt * j + t;
                        }
                        for p in 0..m {
                            b[idx[p]] += lb[p];
                            let row = idx[p] * dim;
                            for q in 0..m {
                                a[row + idx[q]] += la[p * 12 + q];
                            }
                        }
                        *la = [0f64; 144];
                        *lb = [0f64; 12];
                    };
                    for ((o, &wk), &dk) in oc.iter().zip(wc).zip(dcc) {
                        if cur != Some((o.i, o.j)) {
                            if let Some(pq) = cur {
                                flush(&mut a, &mut b, pq, &mut la, &mut lb);
                            }
                            cur = Some((o.i, o.j));
                        }
                        let bi = basis(o.ui as f64, o.vi as f64);
                        let bj = basis(o.uj as f64, o.vj as f64);
                        let mut val = [0f64; 12];
                        for t in 0..nt {
                            val[t] = bi[t];
                            val[nt + t] = -bj[t];
                        }
                        for p in 0..m {
                            lb[p] += wk * val[p] * dk;
                            let wp = wk * val[p];
                            for q in 0..m {
                                la[p * 12 + q] += wp * val[q];
                            }
                        }
                    }
                    if let Some(pq) = cur {
                        flush(&mut a, &mut b, pq, &mut la, &mut lb);
                    }
                    (a, b)
                })
                .collect();
            let mut a = vec![0f64; 0];
            let mut b = vec![0f64; dim];
            for (pa, pb) in parts {
                if a.is_empty() {
                    a = pa;
                } else {
                    a.par_iter_mut().zip(pa.par_iter()).for_each(|(x, y)| *x += y);
                }
                b.iter_mut().zip(pb.iter()).for_each(|(x, y)| *x += y);
            }
            if a.is_empty() {
                break;
            }
            // regularisation: tiny on offsets, mild on gradients and curvature, anchor fixed. When the
            // tiles are sampled the data weigh 1/stride as much, so the regularisation is scaled the
            // same way: the balance (and the solution) stays that of all tiles
            let rs = 1.0 / sample_stride as f64;
            for i in 0..n {
                a[(nt * i) * dim + nt * i] += 1e-6;
                for t in 1..nt {
                    a[(nt * i + t) * dim + nt * i + t] += rs * if t < 3 { 0.5 } else { 2.0 };
                }
            }
            for q in 0..nt {
                a[(nt * anchor + q) * dim + nt * anchor + q] += 1e9;
            }
            t_acc += ta.elapsed().as_secs_f64();
            let tc = std::time::Instant::now();
            let Some(sol) = solve_spd(&mut a, &b, dim) else { break };
            x = sol;
            t_chol += tc.elapsed().as_secs_f64();
            let tr = std::time::Instant::now();
            // robust reweighting (Huber)
            let surf = |i: usize, u: f32, v: f32| -> f64 {
                let bs = basis(u as f64, v as f64);
                (0..nt).map(|t| x[nt * i + t] * bs[t]).sum()
            };
            let res: Vec<f64> = obs.iter().zip(&dc).map(|(o, &dk)| dk - (surf(o.i, o.ui, o.vi) - surf(o.j, o.uj, o.vj))).collect();
            let mut ar: Vec<f32> = res.iter().map(|r| r.abs() as f32).collect();
            let sg = (cfa::median_of(&mut ar) as f64 * 1.4826).max(1e-9);
            resid[c] = sg;
            for (k, r) in res.iter().enumerate() {
                let z = r.abs() / (1.5 * sg);
                w[k] = if z <= 1.0 { 1.0 } else { 1.0 / z };
            }
            t_rw += tr.elapsed().as_secs_f64();
        }
        for i in 0..n {
            for t in 0..nt {
                out[i][c][t] = x[nt * i + t] as f32;
            }
            out[i][c][6] = gains[i][c] as f32;
        }
    }
    crate::gpu::log(&format!("level solve: {nt} terms, normal equations {t_acc:.1}s, factorisation {t_chol:.1}s, reweighting {t_rw:.1}s"));
    let kr: Vec<f64> = (0..3).map(|c| gains.iter().map(|g| g[c].abs()).fold(0.0, f64::max)).collect();
    progress(
        1.0,
        &trf!(
            "背景レベル解法 完了（{}項、重なりの残差 {:.2e} {:.2e} {:.2e}、色ゲイン補正 最大 {:.1}% {:.1}% {:.1}%）", "Background levels solved ({} terms, overlap residual {:.2e} {:.2e} {:.2e}, colour gain correction max {:.1}% {:.1}% {:.1}%)",
            nt,
            resid[0],
            resid[1],
            resid[2],
            kr[0] * 100.0,
            kr[1] * 100.0,
            kr[2] * 100.0
        ),
    );
    out
}

/// Solve A x = b for symmetric positive definite A (full, row-major; overwritten on the CPU path).
/// With the GPU on and a large system: factored on the GPU in f32 (diagonal scaled to 1), then
/// refined in f64 against A until the residual is that of the f64 solve; the CPU when the f32
/// factor is not good enough or there is no GPU.
pub fn solve_spd(a: &mut [f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    #[cfg(feature = "gpu")]
    if crate::gpu::wanted() && n >= 512 {
        let t0 = std::time::Instant::now();
        let sc: Vec<f64> = (0..n).map(|i| 1.0 / a[i * n + i].max(1e-300).sqrt()).collect();
        let mut af = vec![0f32; n * n];
        af.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
            for j in 0..=i {
                row[j] = (a[i * n + j] * sc[i] * sc[j]) as f32;
            }
        });
        match crate::gpu::cholesky_f32(&af, n) {
            Ok(l) => {
                let tf = t0.elapsed().as_secs_f64();
                // (S L L^T S)^-1 r
                let solve = |r: &[f64]| -> Vec<f64> {
                    let mut y: Vec<f64> = (0..n).map(|i| r[i] * sc[i]).collect();
                    for i in 0..n {
                        let row = &l[i * n..i * n + i];
                        let mut s = y[i];
                        for k in 0..i {
                            s -= row[k] as f64 * y[k];
                        }
                        y[i] = s / l[i * n + i] as f64;
                    }
                    for i in (0..n).rev() {
                        y[i] /= l[i * n + i] as f64;
                        let yi = y[i];
                        let row = &l[i * n..i * n + i];
                        for k in 0..i {
                            y[k] -= row[k] as f64 * yi;
                        }
                    }
                    y.iter().zip(&sc).map(|(v, s)| v * s).collect()
                };
                let bn = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
                let mut x = solve(b);
                let mut ok = false;
                let mut it = 0;
                while it < 40 {
                    let r: Vec<f64> = a.par_chunks(n).zip(b.par_iter()).map(|(row, &bi)| bi - row.iter().zip(&x).map(|(p, q)| p * q).sum::<f64>()).collect();
                    let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if !rn.is_finite() {
                        break;
                    }
                    if rn <= 1e-13 * bn {
                        ok = true;
                        break;
                    }
                    let d = solve(&r);
                    for (xi, di) in x.iter_mut().zip(&d) {
                        *xi += di;
                    }
                    it += 1;
                }
                crate::gpu::log(&format!("solve {n}: GPU factor {tf:.2}s, {it} refinements, {}", if ok { "converged" } else { "not converged: on the CPU" }));
                if ok {
                    return Some(x);
                }
            }
            Err(e) => crate::gpu::log(&format!("solve {n}: GPU factor failed ({e}): on the CPU")),
        }
    }
    cholesky_solve(a, b, n)
}

/// Solve A x = b for symmetric positive definite A (row-major, overwritten).
pub fn cholesky_solve(a: &mut [f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    // blocked, right-looking: each block of columns is factored, then the rest of the matrix is
    // updated once from it with short dot products over data in cache. Column by column every
    // step read all rows from memory again (3255 unknowns: 56 s of a 1085-frame level solve)
    const NB: usize = 64;
    let mut kb = 0;
    while kb < n {
        let ke = (kb + NB).min(n);
        // the diagonal block (its earlier blocks are already subtracted)
        for j in kb..ke {
            let mut d = a[j * n + j];
            for k in kb..j {
                d -= a[j * n + k] * a[j * n + k];
            }
            if !(d > 0.0 && d.is_finite()) {
                return None;
            }
            let d = d.sqrt();
            a[j * n + j] = d;
            for i in j + 1..ke {
                let mut s = a[i * n + j];
                for k in kb..j {
                    s -= a[i * n + k] * a[j * n + k];
                }
                a[i * n + j] = s / d;
            }
        }
        if ke < n {
            let (head, tail) = a.split_at_mut(ke * n);
            let diag = &head[kb * n..ke * n];
            // the panel below the block
            tail.par_chunks_mut(n).for_each(|row| {
                for j in kb..ke {
                    let rj = &diag[(j - kb) * n..(j - kb) * n + n];
                    let mut s = row[j];
                    for k in kb..j {
                        s -= row[k] * rj[k];
                    }
                    row[j] = s / rj[j];
                }
            });
            // the rest of the lower triangle, from the panel
            let panel: Vec<f64> = (ke..n).flat_map(|i| tail[(i - ke) * n + kb..(i - ke) * n + ke].iter().copied().collect::<Vec<_>>()).collect();
            let w = ke - kb;
            tail.par_chunks_mut(n).enumerate().for_each(|(ii, row)| {
                let i = ke + ii;
                let pi = &panel[ii * w..ii * w + w];
                let _ = i;
                // four rows of the panel at a time, four partial sums each (in strict order the
                // sum cannot use SIMD)
                let mut jj = 0;
                while jj + 4 <= ii + 1 {
                    let p0 = &panel[jj * w..jj * w + w];
                    let p1 = &panel[(jj + 1) * w..(jj + 1) * w + w];
                    let p2 = &panel[(jj + 2) * w..(jj + 2) * w + w];
                    let p3 = &panel[(jj + 3) * w..(jj + 3) * w + w];
                    let mut acc = [[0f64; 4]; 4];
                    let mut k = 0;
                    while k + 4 <= w {
                        for l in 0..4 {
                            let x = pi[k + l];
                            acc[0][l] += x * p0[k + l];
                            acc[1][l] += x * p1[k + l];
                            acc[2][l] += x * p2[k + l];
                            acc[3][l] += x * p3[k + l];
                        }
                        k += 4;
                    }
                    let mut sums = [0f64; 4];
                    for (r, a4) in acc.iter().enumerate() {
                        sums[r] = (a4[0] + a4[1]) + (a4[2] + a4[3]);
                    }
                    while k < w {
                        let x = pi[k];
                        sums[0] += x * p0[k];
                        sums[1] += x * p1[k];
                        sums[2] += x * p2[k];
                        sums[3] += x * p3[k];
                        k += 1;
                    }
                    for r in 0..4 {
                        row[ke + jj + r] -= sums[r];
                    }
                    jj += 4;
                }
                while jj <= ii {
                    let pj = &panel[jj * w..jj * w + w];
                    let mut s = 0.0;
                    for k in 0..w {
                        s += pi[k] * pj[k];
                    }
                    row[ke + jj] -= s;
                    jj += 1;
                }
            });
        }
        kb = ke;
    }
    let mut y = vec![0f64; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * y[k];
        }
        y[i] = s / a[i * n + i];
    }
    let mut x = vec![0f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in i + 1..n {
            s -= a[k * n + i] * x[k];
        }
        x[i] = s / a[i * n + i];
    }
    Some(x)
}

/// Does a strip with `n` frames need two passes (statistics, then the clipped mean)?
fn region_passes(n: usize, o: &StackOpts) -> bool {
    o.sigma_clip && n >= 3 && o.kappa.is_finite()
}

#[allow(clippy::too_many_arguments)]
fn stack_region(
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
    kept: Option<&Kept<PreFrame>>,
) -> Result<(Vec<f32>, Vec<u16>), String> {
    let npx = cw * ch;
    let mut cnt = vec![0u16; npx];
    let clip = frames.len() >= 2;
    let kappa = if o.sigma_clip && frames.len() >= 3 { o.kappa } else { f32::INFINITY };
    // with a finite kappa, pass 2 clips against the pass-1 statistics; without clipping the
    // weighted mean is accumulated in a single pass (no second read / debayer / warp)
    let two_pass = region_passes(frames.len(), o);
    let passes = if two_pass { 2 } else { 1 };
    let total = (frames.len() * passes) as f32;
    // statistics are accumulated relative to the reference sky level: f32 sums of squares of values
    // sitting on a pedestal lose the (much smaller) variance to rounding
    let mut sh = [0f32; 4];
    for (c, v) in sh.iter_mut().enumerate().take(planes) {
        *v = o.ref_bg[c.min(2)];
    }

    // live view: after a frame, the image so far when due (`val` reads the running result)
    let snap = |pass: usize, k: usize, val: &(dyn Fn(usize, usize) -> Option<f32> + Sync)| {
        if let Some((l, y0)) = live {
            // (the last one always: a strip done within the interval stayed black until the end)
            if l.due() || (pass + 1 == passes && k + 1 == frames.len()) {
                l.image(y0, ch, k + 1, frames.len(), pass, passes, val);
            }
        }
    };
    let run_pass = |pass: usize, f: &mut dyn FnMut(&Prepared, usize)| -> Result<(), String> {
        // frames cut to a small region (strictness comparison): preparing them is most of the work,
        // so prepare a few at once in parallel; they are still added one by one in file order
        if o.cache.is_some() {
            let chunk = (rayon::current_num_threads() * 2).max(2);
            for (c, part) in frames.chunks(chunk).enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(crate::i18n::cancelled());
                }
                let prepared: Vec<Result<Prepared, String>> = part.par_iter().map(|fr| prepare(fr, o, planes, &c2r, None)).collect();
                for (j, p) in prepared.into_iter().enumerate() {
                    let k = c * chunk + j;
                    f(&p?, k);
                    let done = (pass * frames.len() + k + 1) as f32;
                    progress(p0 + (p1 - p0) * done / total, &trf!("パス{}/{} : {}/{}", "pass {}/{} : {}/{}", pass + 1, passes, k + 1, frames.len()));
                }
            }
            return Ok(());
        }
        std::thread::scope(|sc| -> Result<(), String> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Prepared, String>>(1);
            sc.spawn(move || {
                for fr in frames {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    if tx.send(prepare(fr, o, planes, &c2r, kept)).is_err() {
                        break;
                    }
                }
            });
            for (k, p) in rx.into_iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(crate::i18n::cancelled());
                }
                let p = p?;
                if let Some((l, _)) = live {
                    l.frame(&frames[k].path);
                }
                f(&p, k);
                let done = (pass * frames.len() + k + 1) as f32;
                progress(p0 + (p1 - p0) * done / total, &trf!("パス{}/{} : {}/{}", "pass {}/{} : {}/{}", pass + 1, passes, k + 1, frames.len()));
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::i18n::cancelled());
            }
            Ok(())
        })
    };

    if !two_pass {
        // single pass: weighted sum (frame weight x mosaic feather) and, where all weights are
        // zero, the plain mean
        let mut us = vec![0f32; npx * planes];
        let mut ws = vec![0f32; npx * planes];
        let mut wn = vec![0f32; npx * planes];
        run_pass(0, &mut |p: &Prepared, k: usize| {
            us.par_chunks_mut(cw * planes)
                .zip(ws.par_chunks_mut(cw * planes))
                .zip(wn.par_chunks_mut(cw * planes))
                .zip(cnt.par_chunks_mut(cw))
                .enumerate()
                .for_each(|(v, (((ur, sr), nr), cr))| {
                    let mut px = [0f32; 4];
                    for u in p.columns(v, cw) {
                        let (x, y) = p.map(u as f64, v as f64);
                        if sample(p, planes, x, y, &mut px) {
                            cr[u] = cr[u].saturating_add(1);
                            let wf = if clip { p.weight * feather_w(x as f32 + p.fo.0, y as f32 + p.fo.1, p.fo.2, p.fo.3, p.feather) } else { 0.0 };
                            for c in 0..planes {
                                let i = u * planes + c;
                                let val = px[c] - sh[c];
                                ur[i] += val;
                                sr[i] += val * wf;
                                nr[i] += wf;
                            }
                        }
                    }
                });
            let (us, ws, wn, cnt) = (&us, &ws, &wn, &cnt);
            snap(0, k, &|i, c| {
                let n = cnt[i];
                let j = i * planes + c;
                if n == 0 {
                    None
                } else if wn[j] > 0.0 {
                    Some(ws[j] / wn[j] + sh[c])
                } else {
                    Some(us[j] / n as f32 + sh[c])
                }
            });
        })?;
        let mut out = us;
        out.par_chunks_mut(planes)
            .zip(ws.par_chunks(planes))
            .zip(wn.par_chunks(planes))
            .zip(cnt.par_iter())
            .for_each(|(((o_, s_), n_), &n)| {
                for c in 0..o_.len() {
                    o_[c] = if n == 0 {
                        0.0
                    } else if n_[c] > 0.0 {
                        s_[c] / n_[c] + sh[c]
                    } else {
                        o_[c] / n as f32 + sh[c]
                    };
                }
            });
        let mut data = vec![0f32; npx * planes];
        for c in 0..planes {
            let dst = &mut data[c * npx..(c + 1) * npx];
            dst.par_iter_mut().enumerate().for_each(|(i, d)| *d = out[i * planes + c]);
        }
        return Ok((data, cnt));
    }

    // Pass 1: sum, sum of squares, min, max  (robust centre = mean without the extremes)
    let mut mean = vec![0f32; npx * planes];
    let mut m2 = vec![0f32; npx * planes];
    let mut mn = vec![f32::MAX; npx * planes];
    let mut mx = vec![f32::MIN; npx * planes];
    run_pass(0, &mut |p: &Prepared, k: usize| {
        mean.par_chunks_mut(cw * planes)
            .zip(m2.par_chunks_mut(cw * planes))
            .zip(mn.par_chunks_mut(cw * planes))
            .zip(mx.par_chunks_mut(cw * planes))
            .zip(cnt.par_chunks_mut(cw))
            .enumerate()
            .for_each(|(v, ((((sr, qr), lo), hi), nr))| {
                let mut px = [0f32; 4];
                for u in p.columns(v, cw) {
                    let (x, y) = p.map(u as f64, v as f64);
                    if sample(p, planes, x, y, &mut px) {
                        nr[u] = nr[u].saturating_add(1);
                        for c in 0..planes {
                            let i = u * planes + c;
                            let val = px[c] - sh[c];
                            sr[i] += val;
                            qr[i] += val * val;
                            if val < lo[i] {
                                lo[i] = val;
                            }
                            if val > hi[i] {
                                hi[i] = val;
                            }
                        }
                    }
                }
            });
        let (mean, cnt) = (&mean, &cnt);
        snap(0, k, &|i, c| (cnt[i] > 0).then(|| mean[i * planes + c] / cnt[i] as f32 + sh[c]));
    })?;
    // -> centre (in `mean`) and sigma (in `m2`)
    mean.par_chunks_mut(planes)
        .zip(m2.par_chunks_mut(planes))
        .zip(mn.par_chunks(planes))
        .zip(mx.par_chunks(planes))
        .zip(cnt.par_iter())
        .for_each(|((((sm, sq), lo), hi), &n)| {
            for c in 0..sm.len() {
                if n == 0 {
                    sm[c] = 0.0;
                    sq[c] = f32::INFINITY;
                } else if n >= 4 {
                    let k = (n - 2) as f32;
                    let ctr = (sm[c] - lo[c] - hi[c]) / k;
                    let var = ((sq[c] - lo[c] * lo[c] - hi[c] * hi[c]) / k - ctr * ctr).max(0.0);
                    // removing the extremes shrinks the spread for small n
                    let corr = 1.0 / (1.0 - 1.6 / n as f32).max(0.3);
                    sm[c] = ctr + sh[c];
                    sq[c] = var.sqrt() * corr;
                } else if n == 3 {
                    let med = sm[c] - lo[c] - hi[c];
                    sm[c] = med + sh[c];
                    sq[c] = (med - lo[c]).min(hi[c] - med).max(0.0) * 1.5;
                } else {
                    let nf = n as f32;
                    let ctr = sm[c] / nf;
                    sm[c] = ctr + sh[c];
                    sq[c] = if n > 1 { ((sq[c] / nf - ctr * ctr).max(0.0) * nf / (nf - 1.0)).sqrt() } else { f32::INFINITY };
                }
            }
        });
    drop(mn);
    drop(mx);

    let mut out_inter = mean;
    {
        let sig = m2;
        let mut sum = vec![0f32; npx * planes];
        let mut cnt2 = vec![0f32; npx * planes];
        let kk = kappa;
        let mean_ref = &out_inter;
        run_pass(1, &mut |p: &Prepared, k: usize| {
            sum.par_chunks_mut(cw * planes)
                .zip(cnt2.par_chunks_mut(cw * planes))
                .enumerate()
                .for_each(|(v, (sr, nr))| {
                    let mut px = [0f32; 4];
                    let base = v * cw * planes;
                    for u in p.columns(v, cw) {
                        let (x, y) = p.map(u as f64, v as f64);
                        if sample(p, planes, x, y, &mut px) {
                            let wf = p.weight * feather_w(x as f32 + p.fo.0, y as f32 + p.fo.1, p.fo.2, p.fo.3, p.feather);
                            for c in 0..planes {
                                let i = u * planes + c;
                                let m = mean_ref[base + i];
                                let s = sig[base + i];
                                if (px[c] - m).abs() <= kk * s.max(1e-6) {
                                    sr[i] += px[c] * wf;
                                    nr[i] += wf;
                                }
                            }
                        }
                    }
                });
            let (sum, cnt2, cnt) = (&sum, &cnt2, &cnt);
            snap(1, k, &|i, c| {
                let j = i * planes + c;
                if cnt[i] == 0 {
                    None
                } else if cnt2[j] > 0.0 {
                    Some(sum[j] / cnt2[j])
                } else {
                    Some(mean_ref[j])
                }
            });
        })?;
        out_inter.par_iter_mut().zip(sum.par_iter()).zip(cnt2.par_iter()).for_each(|((m, &s), &n)| {
            if n > 0.0 {
                *m = s / n;
            }
        });
    }

    // interleaved -> planar
    let mut data = vec![0f32; npx * planes];
    for c in 0..planes {
        let dst = &mut data[c * npx..(c + 1) * npx];
        dst.par_iter_mut().enumerate().for_each(|(i, d)| *d = out_inter[i * planes + c]);
    }
    Ok((data, cnt))
}

/// Largest-area rectangle whose cells are all covered by >= min_cov frames. (Shrinking edge by
/// edge, as before 0.8.5, collapsed to a sliver when the covered area had a dent or a hole: every
/// column through it stayed "bad", so the cut ran through the whole image.)
pub fn crop_rect(cov: &[u16], w: usize, h: usize, min_cov: u16) -> (usize, usize, usize, usize) {
    if w == 0 || h == 0 {
        return (0, 0, 0, 0);
    }
    // histogram of covered run lengths per column, largest rectangle under it per row (stack)
    let mut hist = vec![0usize; w];
    let mut best = (0usize, 0usize, 0usize, 0usize, 0usize); // area, x, y, w, h
    let mut st: Vec<(usize, usize)> = Vec::with_capacity(w + 1); // (start x, height)
    for y in 0..h {
        for x in 0..w {
            hist[x] = if cov[y * w + x] >= min_cov { hist[x] + 1 } else { 0 };
        }
        st.clear();
        for x in 0..=w {
            let hx = if x < w { hist[x] } else { 0 };
            let mut start = x;
            while let Some(&(sx, sh)) = st.last() {
                if sh < hx {
                    break;
                }
                st.pop();
                let area = sh * (x - sx);
                if area > best.0 {
                    best = (area, sx, y + 1 - sh, x - sx, sh);
                }
                start = sx;
            }
            if hx > 0 {
                st.push((start, hx));
            }
        }
    }
    (best.1, best.2, best.3, best.4)
}

/// `crop_rect` that looks past the gaps of a drizzle stack of few frames: pixels no drop landed on
/// (filled afterwards) lie everywhere inside the frames, and the largest rectangle between them was a
/// sliver (4 frames: 158 x 1313 of 4320 x 7680). Blocks of 8 x 8 pixels count with their best pixel,
/// less one block at each side; taken only when it is clearly larger than the exact one.
pub fn auto_rect(cov: &[u16], w: usize, h: usize, min_cov: u16) -> (usize, usize, usize, usize) {
    const B: usize = 8;
    let exact = crop_rect(cov, w, h, min_cov);
    if w < 4 * B || h < 4 * B {
        return exact;
    }
    let (gw, gh) = (w.div_ceil(B), h.div_ceil(B));
    let mut cells = vec![0u16; gw * gh];
    cells.par_chunks_mut(gw).enumerate().for_each(|(gy, row)| {
        for line in cov[gy * B * w..((gy + 1) * B).min(h) * w].chunks(w) {
            for (c, px) in row.iter_mut().zip(line.chunks(B)) {
                *c = px.iter().fold(*c, |m, &v| m.max(v));
            }
        }
    });
    let (x, y, cw, ch) = crop_rect(&cells, gw, gh, min_cov);
    if cw < 3 || ch < 3 {
        return exact;
    }
    let (x0, y0) = ((x + 1) * B, (y + 1) * B);
    let wide = (x0, y0, ((x + cw - 1) * B).min(w) - x0, ((y + ch - 1) * B).min(h) - y0);
    if (exact.2 * exact.3) as f64 >= 0.9 * (wide.2 * wide.3) as f64 {
        exact
    } else {
        wide
    }
}

/// Largest axis-aligned rectangle of the canvas that every frame covers (geometric footprints,
/// independent of rejection / masks). `geo` = (frame→reference transform, frame w, frame h).
/// Geometry of one stacked frame, for the common-area crop.
#[derive(Clone)]
pub struct GeoFrame {
    pub t: Affine,
    pub w: usize,
    pub h: usize,
    /// valid rectangle of a stacked input (frame px), outside is not stacked
    pub valid: Option<[usize; 4]>,
    pub dist: Option<std::sync::Arc<crate::distortion::Distortion>>,
}

pub fn common_rect(geo: &[GeoFrame], c2r: &Affine, cw: usize, ch: usize) -> Option<(usize, usize, usize, usize)> {
    if geo.is_empty() || cw < 8 || ch < 8 {
        return None;
    }
    let step = ((cw.max(ch) / 1024).max(1)).min(8);
    let (gw, gh) = (cw.div_ceil(step), ch.div_ceil(step));
    let inv: Vec<(Affine, [f64; 4], &GeoFrame)> = geo
        .iter()
        .map(|g| {
            let (w, h) = (g.w as f64, g.h as f64);
            // same rule as the stacker: outside the valid rectangle is masked
            let b = match g.valid {
                Some([x0, y0, x1, y1]) => [x0 as f64 + 2.0, y0 as f64 + 2.0, (x1 as f64 - 3.0).min(w - 3.0), (y1 as f64 - 3.0).min(h - 3.0)],
                None => [2.0, 2.0, w - 3.0, h - 3.0],
            };
            (g.t.inverse(), b, g)
        })
        .collect();
    let n = geo.len() as u16;
    let cov: Vec<u16> = (0..gw * gh)
        .into_par_iter()
        .map(|k| {
            let (gx, gy) = (k % gw, k / gw);
            let (x, y) = ((gx * step).min(cw - 1) as f64, (gy * step).min(ch - 1) as f64);
            let (rx, ry) = c2r.apply(x, y);
            inv.iter()
                .filter(|(ti, b, g)| {
                    let (qx, qy) = ti.apply(rx, ry);
                    let (fx, fy) = match &g.dist {
                        Some(d) => d.distort(qx, qy),
                        None => (qx, qy),
                    };
                    fx >= b[0] && fy >= b[1] && fx <= b[2] && fy <= b[3]
                })
                .count() as u16
        })
        .collect();
    if !cov.contains(&n) {
        return None;
    }
    let (x, y, w, h) = crop_rect(&cov, gw, gh, n);
    // shrink by one grid cell to stay strictly inside
    let x0 = ((x + 1) * step).min(cw - 1);
    let y0 = ((y + 1) * step).min(ch - 1);
    let x1 = ((x + w).saturating_sub(1) * step).min(cw).max(x0 + 1);
    let y1 = ((y + h).saturating_sub(1) * step).min(ch).max(y0 + 1);
    Some((x0, y0, x1 - x0, y1 - y0))
}

pub fn crop(res: &StackResult, r: (usize, usize, usize, usize)) -> (Vec<f32>, usize, usize) {
    let (x0, y0, cw, ch) = r;
    let n = res.w * res.h;
    let mut out = Vec::with_capacity(cw * ch * res.planes);
    for c in 0..res.planes {
        for y in y0..y0 + ch {
            let s = c * n + y * res.w + x0;
            out.extend_from_slice(&res.data[s..s + cw]);
        }
    }
    (out, cw, ch)
}

// ---------------------------------------------------------------- comet

/// Seconds since 1970 from an ISO date-time (YYYY-MM-DDTHH:MM:SS[.fff]).
pub fn parse_time_s(s: &str) -> Option<f64> {
    // "2023-05-10T12:32:00.5", "...Z", and Vaonis' "2023-05-10 12:32:00 UTC"
    let s = s.trim();
    let s = s.strip_suffix("UTC").or_else(|| s.strip_suffix("UT")).or_else(|| s.strip_suffix("GMT")).unwrap_or(s).trim_end();
    let (date, time) = s.split_once(['T', ' ']).unwrap_or((s, "00:00:00"));
    let time = time.trim();
    let dp: Vec<i64> = date.split('-').filter_map(|x| x.parse().ok()).collect();
    if dp.len() < 3 {
        return None;
    }
    let (y, m, d) = (dp[0], dp[1], dp[2]);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let tp: Vec<f64> = time.trim_end_matches('Z').split(':').filter_map(|x| x.parse().ok()).collect();
    let secs = tp.first().unwrap_or(&0.0) * 3600.0 + tp.get(1).unwrap_or(&0.0) * 60.0 + tp.get(2).unwrap_or(&0.0);
    // "NaN" and "inf" parse as numbers: such a time is no time
    if !secs.is_finite() {
        return None;
    }
    // days from civil (Howard Hinnant)
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Some(days as f64 * 86400.0 + secs)
}

/// DWARFLAB telescopes (Draco, Dwarf): DATE-OBS is the END of the exposure, EXPTIME of a stack is the total.
pub fn is_dwarf(origin: Option<&str>, scope: Option<&str>) -> bool {
    let m = |s: Option<&str>| s.map(|x| {
        let x = x.trim().to_ascii_lowercase();
        x.contains("dwarf") || x.contains("draco")
    });
    m(origin) == Some(true) || m(scope) == Some(true)
}

/// Mid-exposure time of a frame (seconds since 1970).
pub fn frame_time(f: &FrameInfo) -> Option<f64> {
    // the flag from loading (ORIGIN/TELESCOP/INSTRUME); INSTRUME alone may only name the sensor
    let dwarf = f.is_dwarf || is_dwarf(None, f.instrument.as_deref());
    f.date_obs.as_deref().and_then(parse_time_s).map(|t| if dwarf { t - f.exptime / 2.0 } else { t + f.exptime / 2.0 })
}

/// Linear motion of the comet nucleus in reference coordinates.
#[derive(Clone, Copy, Debug)]
pub struct CometTrack {
    pub t0: f64,
    pub p0: (f64, f64),
    pub v: (f64, f64), // px / s
}

impl CometTrack {
    /// points: (time, x_ref, y_ref)
    pub fn fit(points: &[(f64, f64, f64)]) -> Option<CometTrack> {
        if points.is_empty() {
            return None;
        }
        let n = points.len() as f64;
        let t0 = points.iter().map(|p| p.0).sum::<f64>() / n;
        let mx = points.iter().map(|p| p.1).sum::<f64>() / n;
        let my = points.iter().map(|p| p.2).sum::<f64>() / n;
        let stt: f64 = points.iter().map(|p| (p.0 - t0).powi(2)).sum();
        let v = if stt > 1e-6 {
            (
                points.iter().map(|p| (p.0 - t0) * (p.1 - mx)).sum::<f64>() / stt,
                points.iter().map(|p| (p.0 - t0) * (p.2 - my)).sum::<f64>() / stt,
            )
        } else {
            (0.0, 0.0)
        };
        Some(CometTrack { t0, p0: (mx, my), v })
    }
    pub fn at(&self, t: f64) -> (f64, f64) {
        (self.p0.0 + self.v.0 * (t - self.t0), self.p0.1 + self.v.1 * (t - self.t0))
    }
}

/// Snap a clicked position (full-res frame px) to the local brightness centroid (nucleus).
pub fn refine_nucleus(path: &Path, choice: CfaChoice, x: f64, y: f64) -> Option<(f64, f64)> {
    let (img, cfa) = load_raw(path, choice).ok()?;
    let (w, h) = (img.w, img.h);
    // luminance at half resolution (2x2 bin) to average the Bayer pattern
    let (lum, lw, lh) = if cfa.is_some() || img.planes < 3 {
        cfa::bin2(&img.data[..w * h], w, h)
    } else {
        let n = w * h;
        let l: Vec<f32> = (0..n).map(|i| (img.data[i] + img.data[n + i] + img.data[2 * n + i]) / 3.0).collect();
        cfa::bin2(&l, w, h)
    };
    let (bx, by) = ((x - 0.5) / 2.0, (y - 0.5) / 2.0);
    let r = 12i64;
    let mut cx = bx;
    let mut cy = by;
    for _ in 0..4 {
        let ix = cx.round() as i64;
        let iy = cy.round() as i64;
        if ix - 2 * r < 0 || iy - 2 * r < 0 || ix + 2 * r >= lw as i64 || iy + 2 * r >= lh as i64 {
            return None;
        }
        // local background from an annulus
        let mut ring = Vec::new();
        for dy in -2 * r..=2 * r {
            for dx in -2 * r..=2 * r {
                let d2 = dx * dx + dy * dy;
                if d2 > r * r * 2 && d2 <= 4 * r * r {
                    ring.push(lum[(iy + dy) as usize * lw + (ix + dx) as usize]);
                }
            }
        }
        let bg = cfa::median_of(&mut ring);
        // brightest point nearby, then centroid of the top part around it
        let mut peak = (0f32, ix, iy);
        for dy in -r..=r {
            for dx in -r..=r {
                let v = lum[(iy + dy) as usize * lw + (ix + dx) as usize] - bg;
                if v > peak.0 {
                    peak = (v, ix + dx, iy + dy);
                }
            }
        }
        if peak.0 <= 0.0 {
            return None;
        }
        let thr = 0.5 * peak.0;
        let (mut s, mut sx, mut sy) = (0f64, 0f64, 0f64);
        for dy in -4..=4 {
            for dx in -4..=4 {
                let (px, py) = (peak.1 + dx, peak.2 + dy);
                let v = lum[py as usize * lw + px as usize] - bg - thr;
                if v > 0.0 {
                    s += v as f64;
                    sx += v as f64 * px as f64;
                    sy += v as f64 * py as f64;
                }
            }
        }
        if s <= 0.0 {
            return None;
        }
        let (nx, ny) = (sx / s, sy / s);
        if (nx - cx).abs() < 0.05 && (ny - cy).abs() < 0.05 {
            cx = nx;
            cy = ny;
            break;
        }
        cx = nx;
        cy = ny;
    }
    let lim = 2.0 * r as f64;
    if (cx - bx).hypot(cy - by) > lim {
        return None;
    }
    let _ = lh;
    Some((cx * 2.0 + 0.5, cy * 2.0 + 0.5))
}

/// Mixed-filter session (e.g. Seestar IRCUT + LP): each filter is stacked on its own onto the
/// same canvas, then the other stacks are level-matched to the reference-filter stack over the
/// whole image (per channel: robust linear fit of 16-px block medians, scale and offset) and
/// combined as a weighted mean (weights: frame weight sums, coverage-aware). No local or star
/// specific processing.
pub fn merge_filter_stacks(mut prim: StackResult, wp: f32, others: Vec<(StackResult, f32)>) -> StackResult {
    let (w, h, pl) = (prim.w, prim.h, prim.planes);
    let n = w * h;
    // frame count and weight of the running result (grow with every merged filter, so that a third
    // filter is weighed against everything merged so far)
    let mut np = prim.n_frames.max(1) as f32;
    let mut wp = wp;
    let b = 16usize;
    let (bw, bh) = (w / b, h / b);
    for (o, wo) in others {
        if o.w != w || o.h != h || o.planes != pl {
            continue;
        }
        let no = o.n_frames.max(1) as f32;
        for c in 0..pl {
            let pc = &prim.data[c * n..(c + 1) * n];
            let oc = &o.data[c * n..(c + 1) * n];
            // block medians where both stacks have data
            let pairs: Vec<(f32, f32)> = (0..bw * bh)
                .into_par_iter()
                .filter_map(|k| {
                    let (bx, by) = (k % bw, k / bw);
                    let (mut a, mut q): (Vec<f32>, Vec<f32>) = (Vec::with_capacity(b * b), Vec::with_capacity(b * b));
                    for y in by * b..(by + 1) * b {
                        for x in bx * b..(bx + 1) * b {
                            let i = y * w + x;
                            let (u, v) = (pc[i], oc[i]);
                            if u != 0.0 && v != 0.0 && u.is_finite() && v.is_finite() {
                                a.push(u);
                                q.push(v);
                            }
                        }
                    }
                    (a.len() >= b * b / 2).then(|| (cfa::median_of(&mut a), cfa::median_of(&mut q)))
                })
                .collect();
            // robust fit p = s * o + t (Huber-like reweighting)
            let (mut sc, mut of) = (1f64, 0f64);
            if pairs.len() >= 20 {
                let mut wt = vec![1f64; pairs.len()];
                for _ in 0..6 {
                    let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0f64, 0f64, 0f64, 0f64, 0f64);
                    for (k, &(p, q)) in pairs.iter().enumerate() {
                        let (x, y, ww) = (q as f64, p as f64, wt[k]);
                        sw += ww;
                        sx += ww * x;
                        sy += ww * y;
                        sxx += ww * x * x;
                        sxy += ww * x * y;
                    }
                    let det = sw * sxx - sx * sx;
                    if det.abs() < 1e-30 {
                        break;
                    }
                    sc = (sw * sxy - sx * sy) / det;
                    of = (sy - sc * sx) / sw;
                    let mut r: Vec<f32> = pairs.iter().map(|&(p, q)| (p as f64 - sc * q as f64 - of).abs() as f32).collect();
                    let sig = cfa::median_of(&mut r) as f64 * 1.4826 + 1e-12;
                    for (k, &(p, q)) in pairs.iter().enumerate() {
                        let e = (p as f64 - sc * q as f64 - of).abs() / (2.0 * sig);
                        wt[k] = if e <= 1.0 { 1.0 } else { 1.0 / e };
                    }
                }
                if !(sc.is_finite() && sc > 0.05 && sc < 20.0) {
                    sc = 1.0;
                    of = 0.0;
                }
            }
            fitstack_core_log(&format!("filter merge: channel {c} level match scale {sc:.3} offset {of:.3e}"));
            let (sc, of) = (sc as f32, of as f32);
            let out: Vec<f32> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let (p, q) = (pc[i], oc[i]);
                    let pv = p != 0.0 && p.is_finite();
                    let qv = q != 0.0 && q.is_finite();
                    let q2 = sc * q + of;
                    match (pv, qv) {
                        (true, true) => {
                            let a = prim.coverage[i] as f32 / np * wp;
                            let bb = o.coverage[i] as f32 / no * wo;
                            if a + bb > 0.0 { (a * p + bb * q2) / (a + bb) } else { p }
                        }
                        (true, false) => p,
                        (false, true) => q2,
                        _ => 0.0,
                    }
                })
                .collect();
            prim.data[c * n..(c + 1) * n].copy_from_slice(&out);
        }
        for i in 0..n {
            prim.coverage[i] = prim.coverage[i].saturating_add(o.coverage[i]);
        }
        prim.n_frames += o.n_frames;
        np += no;
        wp += wo;
    }
    prim
}

/// CREATOR written by this app (current name, or FitStack up to 0.6.26).
pub fn is_own_creator(c: &str) -> bool {
    c.contains("Smart FITS Stacker") || c.contains("FitStack")
}

pub(crate) fn fitstack_core_log(m: &str) {
    #[cfg(feature = "gpu")]
    crate::gpu::log(m);
    if std::env::var("FS_VERBOSE").is_ok() {
        eprintln!("{m}");
    }
}

/// Background neutralization of a colour stack: shifts R and B so that the sky level (20th
/// percentile of 32-px block medians, i.e. away from the nebula) equals G's. Offsets only - the
/// object colours are untouched; removes the colour cast of the light-polluted sky, which
/// otherwise shows the whole frame red/orange in programs that stretch the channels linked.
/// Returns the sky levels before the shift.
pub fn neutralize_background(r: &mut StackResult) -> Vec<f32> {
    let sky = sky_levels(r, 0.2);
    neutralize_with(r, &sky);
    sky
}

/// Comet mode: one neutralisation for both results (so they still match when layered), from
/// the comet-aligned stack's darkest blocks: a comet whose tail fills much of the frame put the
/// usual 20 % level inside the tail, and the tail's colour was taken away as a cast.
pub fn neutralize_comet(rs: &mut [StackResult; 2]) {
    let sky = sky_levels(&rs[1], 0.05);
    for r in rs.iter_mut() {
        neutralize_with(r, &sky);
    }
}

/// Per channel the `frac` quantile of the 32-px block medians (NaN when there are none).
fn sky_levels(r: &StackResult, frac: f32) -> Vec<f32> {
    let (w, h, pl) = (r.w, r.h, r.planes);
    if pl != 3 {
        return Vec::new();
    }
    let n = w * h;
    let b = 32usize;
    let (bw, bh) = (w / b, h / b);
    let sky: Vec<f32> = (0..3)
        .map(|c| {
            let d = &r.data[c * n..(c + 1) * n];
            let mut meds: Vec<f32> = (0..bw * bh)
                .into_par_iter()
                .filter_map(|k| {
                    let (bx, by) = (k % bw, k / bw);
                    let mut t: Vec<f32> = Vec::with_capacity(b * b);
                    for y in by * b..(by + 1) * b {
                        for x in bx * b..(bx + 1) * b {
                            let q = d[y * w + x];
                            if q != 0.0 && q.is_finite() {
                                t.push(q);
                            }
                        }
                    }
                    (t.len() > b * b / 2).then(|| cfa::median_of(&mut t))
                })
                .collect();
            if meds.is_empty() {
                return f32::NAN;
            }
            meds.sort_by(|a, b| a.total_cmp(b));
            meds[((meds.len() as f32 * frac) as usize).min(meds.len() - 1)]
        })
        .collect();
    sky
}

fn neutralize_with(r: &mut StackResult, sky: &[f32]) {
    let (w, h, pl) = (r.w, r.h, r.planes);
    let n = w * h;
    if pl != 3 || sky.len() != 3 || sky.iter().any(|v| !v.is_finite()) {
        return;
    }
    for c in [0usize, 2] {
        let off = sky[c] - sky[1];
        r.data[c * n..(c + 1) * n].par_iter_mut().for_each(|v| {
            if *v != 0.0 && v.is_finite() {
                *v -= off;
                if *v == 0.0 {
                    *v = f32::MIN_POSITIVE;
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    /// Zenith direction on the tangent plane from plain vectors (no parallactic-angle formula).
    fn up_angle(c: (f64, f64), p: (f64, f64), zen: (f64, f64)) -> f64 {
        let v = |a: (f64, f64)| {
            let (r, d) = (a.0.to_radians(), a.1.to_radians());
            [d.cos() * r.cos(), d.cos() * r.sin(), d.sin()]
        };
        let (a, z) = (v(p), v(zen));
        let q: Vec<f64> = (0..3).map(|k| a[k] + 1e-5 * z[k]).collect();
        let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        let p2 = (q[1].atan2(q[0]).to_degrees(), (q[2] / n).asin().to_degrees());
        let (s, e) = (sky_to_plane(c, p), sky_to_plane(c, p2));
        (e.0 - s.0).atan2(e.1 - s.1).to_degrees()
    }

    /// 6 panels up to 4 degrees east and west at dec 62, 72 frames in 2 h, two nights.
    fn mount_frames(eq: bool, parity: f64) -> (Vec<MountPt>, (f64, f64)) {
        let c = (38.0, 62.0);
        let (lat, lon) = (34.0, 134.5);
        let mut v = Vec::new();
        for i in 0..144usize {
            let t = 1.7955e9 + (i / 72) as f64 * 86400.0 + (i % 72) as f64 * 100.0;
            let k = (i / 2) % 6;
            let p = plane_to_sky(c, ([-4.0, 0.0, 4.0][k % 3], [-1.0, 1.0][k / 3]));
            let lst = 280.46061837 + 360.98564736629 * (t / 86400.0 + 2440587.5 - 2451545.0) + lon;
            let up = if eq { up_angle(c, p, (0.0, 90.0)) } else { up_angle(c, p, (lst, lat)) };
            // the pole missed a little, differently each night; the second night is flipped
            let extra = if eq { (i / 72) as f64 * 181.5 } else { 0.0 };
            v.push(MountPt { i, scope: None, rot: wrap_deg(parity * up + 17.0 + extra, 360.0), eq, q: parallactic_deg(t, p.0, p.1, lat, lon), ra: p.0, dec: p.1, t });
        }
        (v, c)
    }

    #[test]
    fn plane_and_sky_are_inverse_across_the_pole() {
        for c in [(10.0, 89.0), (200.0, -89.5), (83.8, -5.4), (359.9, 60.0)] {
            for q in [(2.0, 1.5), (-1.0, 3.0), (0.5, -3.0), (0.0, 2.0)] {
                let s = plane_to_sky(c, q);
                let p = sky_to_plane(c, s);
                assert!((p.0 - q.0).hypot(p.1 - q.1) < 1e-9, "{c:?} {q:?} {p:?}");
                // (the plane does not tell a point from the one opposite on the sphere: the distance
                // from the centre does)
                let far = q.0.hypot(q.1).to_radians().atan().to_degrees();
                assert!((-90.0..=90.0).contains(&s.1) && (ang_dist_deg(c, s) - far).abs() < 1e-6, "{c:?} {q:?} -> {s:?}");
            }
        }
    }

    #[test]
    fn odd_sized_files_do_not_stop_the_program() {
        let dir = std::env::temp_dir().join(format!("sfs_odd_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (w, h, planes) in [(1, 1, 1), (1, 400, 1), (400, 1, 1), (9, 400, 3), (8, 40, 1), (16, 16, 1), (16, 4000, 1), (4000, 17, 3), (17, 300, 2), (40, 40, 4)] {
            let p = dir.join(format!("{w}x{h}x{planes}.fits"));
            let d: Vec<f32> = (0..w * h * planes).map(|i| 0.1 + (i * 7919 % 101) as f32 * 1e-4).collect();
            for bayer in [false, true] {
                let extra: Vec<(String, String, bool)> = if bayer { vec![("BAYERPAT".into(), "GRBG".into(), true)] } else { Vec::new() };
                fits::write_fits_f32(&p, w, h, planes, &d, &extra).unwrap();
                let r = analyze_frame(&p, CfaChoice::Auto, 5.0);
                assert_eq!(r.is_ok(), w >= 16 && h >= 16, "{w}x{h}x{planes}: {:?}", r.err());
                let _ = refine_nucleus(&p, CfaChoice::Auto, w as f64 / 2.0, h as f64 / 2.0);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn each_telescope_has_its_own_angle() {
        // six frames of one telescope next to twenty of another whose camera sits 30 degrees round
        let mut v: Vec<MountPt> = (0..26)
            .map(|i| {
                let b = i >= 20;
                MountPt { i, scope: Some(if b { "B" } else { "A" }.into()), rot: if b { 30.0 } else { 0.0 }, eq: true, q: 0.0, ra: 80.0, dec: 5.0, t: i as f64 * 60.0 }
            })
            .collect();
        assert!(turned_against_mount(&v, (80.0, 5.0)).is_empty());
        v[3].rot = 58.0;
        v[22].rot = 58.0;
        assert_eq!(turned_against_mount(&v, (80.0, 5.0)), vec![3, 22]);
    }

    #[test]
    fn mount_check_allows_for_the_pole() {
        for eq in [true, false] {
            for parity in [-1.0, 1.0] {
                let (v, c) = mount_frames(eq, parity);
                let r: Vec<f64> = v.iter().take(12).map(|p| p.rot).collect();
                let spread = r.iter().fold(0.0f64, |a, x| a.max(wrap_deg(x - r[2], 360.0).abs()));
                assert!(!eq || spread > 6.0, "panels must differ for this test: {spread}");
                assert_eq!(turned_against_mount(&v, c), Vec::<usize>::new(), "eq {eq} parity {parity}");
                // a block of a night turned by one false match, and single frames
                let mut w = v.clone();
                let bad: Vec<usize> = (90..110).chain([5, 40]).collect();
                for &i in &bad {
                    w[i].rot = wrap_deg(w[i].rot + 20.0, 360.0);
                }
                let mut want = bad.clone();
                want.sort_unstable();
                assert_eq!(turned_against_mount(&w, c), want, "eq {eq} parity {parity}");
                if eq {
                    // slightly askew, which the 5 degrees alone would let through
                    let mut w = v.clone();
                    w[30].rot += 3.0;
                    assert_eq!(turned_against_mount(&w, c), vec![30]);
                }
            }
        }
    }

    #[test]
    fn mount_check_keeps_quiet_when_the_header_does_not_fit() {
        let (mut v, c) = mount_frames(true, -1.0);
        for p in v.iter_mut() {
            p.rot = (p.i as f64 * 37.0) % 360.0;
        }
        assert!(turned_against_mount(&v, c).is_empty());
    }

    #[test]
    fn sky_fit_finds_the_crop_centre() {
        // synthetic mosaic: 3.7"/px, rotated 25 deg and mirrored, pointing noise ~60 px
        let sc = 3.7 / 3600.0;
        let c0 = (359.8, 61.0); // across RA 0
        let (cs, sn) = (25f64.to_radians().cos(), 25f64.to_radians().sin());
        let truth = |x: f64, y: f64| plane_to_sky(c0, (sc * (cs * x - sn * y), sc * (-sn * x - cs * y)));
        let mut pts = Vec::new();
        let mut k = 0u32;
        for gy in 0..3 {
            for gx in 0..4 {
                let (x, y) = (gx as f64 * 900.0 - 300.0, gy as f64 * 1500.0 - 200.0);
                k = k.wrapping_mul(1103515245).wrapping_add(12345);
                let (nx, ny) = (((k >> 8) % 120) as f64 - 60.0, ((k >> 16) % 120) as f64 - 60.0);
                pts.push(((x, y), truth(x + nx, y + ny)));
            }
        }
        let f = fit_sky(&pts, truth(0.0, 0.0), Some(sc)).expect("fit");
        assert!((f.scale_deg / sc - 1.0).abs() < 0.02);
        let (x, y) = (2500.0, 2600.0);
        let e = ang_dist_deg(f.radec(x, y), truth(x, y)) / sc;
        assert!(e < 60.0, "error {e} px");
        // a dither of a few px, frames in a line, or a wrong header scale: no fit
        let small: Vec<_> = pts.iter().map(|&((x, y), _)| ((x / 20.0, y / 20.0), truth(x / 20.0, y / 20.0))).collect();
        assert!(fit_sky(&small, truth(0.0, 0.0), Some(sc)).is_none());
        let line: Vec<_> = (0..6).map(|i| ((i as f64 * 800.0, 0.0), truth(i as f64 * 800.0, 0.0))).collect();
        assert!(fit_sky(&line, truth(0.0, 0.0), Some(sc)).is_none());
        assert!(fit_sky(&pts, truth(0.0, 0.0), Some(sc * 2.0)).is_none());
        // projection round trip
        let p = (0.3, 60.5);
        let q = plane_to_sky(c0, sky_to_plane(c0, p));
        assert!(ang_dist_deg(p, q) < 1e-9);
    }

    #[test]
    fn broken_times_are_no_times() {
        assert!(parse_time_s("2026-12-13T05:51:42").is_some());
        assert!(parse_time_s("2026-01-01TNaN").is_none());
        assert!(parse_time_s("2026-01-01Tinf:00:00").is_none());
        assert!(parse_time_s("1970-13-45T00:00:00").is_none());
    }

    #[test]
    fn old_presets_follow_the_new_haze_limit() {
        for (l, h) in [(0, 1.2f32), (1, 0.8), (2, 0.6), (3, 0.45)] {
            let old = Thresholds { max_haze: h, ..Thresholds::preset(l) };
            assert_eq!(old.migrate_haze().which_preset(), Some(l));
        }
        // a hand-set haze limit, or any other edited value, is kept
        let own = Thresholds { max_haze: 1.0, ..Thresholds::preset(1) };
        assert!((own.migrate_haze().max_haze - 1.0).abs() < 1e-6);
        let edited = Thresholds { max_haze: 0.8, max_cloud: 0.7, ..Thresholds::preset(1) };
        assert!((edited.migrate_haze().max_haze - 0.8).abs() < 1e-6);
    }

    use super::*;

    #[test]
    fn time_parsing() {
        let a = parse_time_s("2026-11-26T19:02:47.282838").unwrap();
        let b = parse_time_s("2026-11-26T19:03:47.282838").unwrap();
        assert!((b - a - 60.0).abs() < 1e-6);
        assert!(parse_time_s("garbage").is_none());
    }

    /// Timing of the factorisation (cargo test --release cholesky_speed -- --ignored --nocapture).
    #[test]
    #[ignore]
    fn cholesky_speed() {
        let n = 3255;
        let mut a = vec![0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = if i == j { n as f64 } else { (((i * 31 + j * 17) % 97) as f64 - 48.0) * 1e-3 };
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        let b = vec![1f64; n];
        let t = std::time::Instant::now();
        let _ = cholesky_solve(&mut a, &b, n).unwrap();
        eprintln!("cholesky {n}: {:.2}s", t.elapsed().as_secs_f64());
    }

    /// The GPU factor with refinement solves like the f64 factor (needs a GPU; skipped without).
    #[cfg(feature = "gpu")]
    #[test]
    fn solve_spd_gpu_matches() {
        if crate::gpu::get().is_none() {
            eprintln!("no GPU: skipped");
            return;
        }
        crate::gpu::set_log_file(&std::env::temp_dir().join("sfs_solve_test.log"));
        crate::gpu::set_wanted(true);
        for &n in &[512usize, 700] {
            let mut st = 777u64;
            let mut rnd = || {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st >> 33) as f64 / (1u64 << 31) as f64) - 0.5
            };
            // a weighted graph Laplacian (overlaps) with an anchor, like the level solve
            let mut a = vec![0f64; n * n];
            for i in 0..n {
                for _ in 0..8 {
                    let j = ((rnd() + 0.5) * n as f64) as usize % n;
                    if j == i {
                        continue;
                    }
                    let w = 1.0 + rnd();
                    a[i * n + i] += w;
                    a[j * n + j] += w;
                    a[i * n + j] -= w;
                    a[j * n + i] -= w;
                }
                a[i * n + i] += 1e-6;
            }
            a[0] += 1e9;
            let b: Vec<f64> = (0..n).map(|_| rnd()).collect();
            let xg = solve_spd(&mut a.clone(), &b, n).unwrap();
            crate::gpu::set_wanted(false);
            let xc = cholesky_solve(&mut a.clone(), &b, n).unwrap();
            crate::gpu::set_wanted(true);
            let sc = xc.iter().map(|v| v.abs()).fold(0.0, f64::max);
            let err = xg.iter().zip(&xc).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            assert!(err <= 1e-8 * sc.max(1.0), "n {n}: {err} of {sc}");
        }
        crate::gpu::set_wanted(false);
    }

    /// The blocked factorisation solves like plain elimination (sizes around the block size).
    #[test]
    fn cholesky_blocked_solves() {
        for &n in &[1usize, 5, 63, 64, 65, 130, 200] {
            // SPD: M^T M + n I from a fixed pseudo-random M
            let mut st = 12345u64;
            let mut rnd = || {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st >> 33) as f64 / (1u64 << 31) as f64) - 0.5
            };
            let m: Vec<f64> = (0..n * n).map(|_| rnd()).collect();
            let mut a = vec![0f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] = (0..n).map(|k| m[k * n + i] * m[k * n + j]).sum::<f64>() + if i == j { n as f64 } else { 0.0 };
                }
            }
            let x0: Vec<f64> = (0..n).map(|_| rnd()).collect();
            let b: Vec<f64> = (0..n).map(|i| (0..n).map(|j| a[i * n + j] * x0[j]).sum()).collect();
            let x = cholesky_solve(&mut a.clone(), &b, n).unwrap();
            let err = x.iter().zip(&x0).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            assert!(err < 1e-9, "n {n}: error {err}");
        }
    }

    /// Vaonis (Vespera II) headers: time with a space and "UTC", exposure in ms, rows bottom-up.
    #[test]
    fn vaonis_header() {
        assert_eq!(parse_time_s("2023-05-10 12:32:00 UTC"), parse_time_s("2023-05-10T12:32:00"));
        assert!(parse_time_s("2023-05-10 12:32:00 UTC").is_some());
        let mut blocks = String::new();
        let card = |k: &str, v: &str, c: &str| format!("{:<8}= {:>20} / {:<47}", k, v, c);
        let cards = [
            card("SIMPLE", "T", "file does conform to FITS standard"),
            card("BITPIX", "16", ""),
            card("NAXIS", "2", ""),
            card("NAXIS1", "3840", ""),
            card("NAXIS2", "2160", ""),
            format!("{:<8}= {:<20} / {:<47}", "DATE-OBS", "'2023-05-10 12:32:00 UTC'", "Capture time"),
            card("EXPOSURE", "10000", "[ms] Total Exposure Time"),
            format!("{:<8}= {:<20} / {:<47}", "INSTRUME", "'vespera-60b545'", "VESPERA II by Vaonis"),
            format!("{:<8}= {:<20} / {:<47}", "BAYERPAT", "'GBRG    '", "Bayer pattern"),
        ];
        for c in &cards {
            blocks.push_str(&format!("{:<80}", &c[..c.len().min(80)]));
        }
        blocks.push_str(&format!("{:<80}", "END"));
        while blocks.len() % 2880 != 0 {
            blocks.push(' ');
        }
        let dir = std::env::temp_dir().join(format!("sfs_vaonis_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("img-0001.fits");
        std::fs::write(&p, blocks.as_bytes()).unwrap();
        let (h, _) = fits::read_header(&p).unwrap();
        assert!(is_vaonis(&h));
        assert_eq!(h.note("EXPOSURE"), Some("[ms] Total Exposure Time"));
        assert!((h.exposure_s().unwrap() - 10.0).abs() < 1e-9);
        // as the header says (0.8.3 shifted it a row and red came out green)
        assert_eq!(header_cfa(&h), Some(Cfa::GBRG));
        // newer firmware: seconds; a writer that says how it stored the rows is taken as it is
        let mut h2 = h.clone();
        h2.notes.retain(|(k, _)| k != "EXPOSURE");
        h2.notes.push(("EXPOSURE".into(), "[s] Total Exposure Time".into()));
        h2.cards.iter_mut().filter(|(k, _)| k == "EXPOSURE").for_each(|(_, v)| *v = "10".into());
        assert!((h2.exposure_s().unwrap() - 10.0).abs() < 1e-9);
        h2.cards.push(("ROWORDER".into(), "BOTTOM-UP".into()));
        assert_eq!(header_cfa(&h2), Some(Cfa::GBRG));
        // other cameras: as the header says, EXPTIME in seconds
        let mut h3 = h.clone();
        h3.cards.retain(|(k, _)| k != "INSTRUME");
        h3.notes.clear();
        assert_eq!(header_cfa(&h3), Some(Cfa::GBRG));
        h3.cards.push(("EXPTIME".into(), "30".into()));
        h3.notes.push(("EXPTIME".into(), "Exposure time in seconds".into()));
        assert!((h3.exposure_s().unwrap() - 30.0).abs() < 1e-9);
        // carried into the result in seconds
        let carried = fits::carry_cards(&h, 1.0);
        assert!(carried.iter().any(|(k, v, _)| k == "EXPOSURE" && v == "10"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cholesky_rejects_nan_and_solves() {
        let mut a = vec![4.0, 2.0, 2.0, 3.0];
        let x = cholesky_solve(&mut a, &[2.0, 1.0], 2).unwrap();
        assert!((4.0 * x[0] + 2.0 * x[1] - 2.0).abs() < 1e-12 && (2.0 * x[0] + 3.0 * x[1] - 1.0).abs() < 1e-12);
        let mut bad = vec![f64::NAN, 0.0, 0.0, 1.0];
        assert!(cholesky_solve(&mut bad, &[1.0, 1.0], 2).is_none());
    }

    #[test]
    fn crop_rect_survives_a_hole() {
        // a covered block with a gap inside one column: the old edge-by-edge shrink cut it to a sliver
        let (w, h) = (40, 30);
        let mut cov = vec![1u16; w * h];
        for y in 10..20 {
            cov[y * w + 25] = 0;
        }
        let (x0, y0, cw, ch) = crop_rect(&cov, w, h, 1);
        assert_eq!((x0, y0, cw, ch), (0, 0, 25, 30));
    }

    #[test]
    fn auto_rect_looks_past_drizzle_gaps() {
        // few frames: a pixel in seven without a drop, black rim of 20 px at the left
        let (w, h) = (400, 600);
        let mut s = 99u64;
        let mut cov: Vec<u16> = (0..w * h)
            .map(|k| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                if k % w < 20 || s % 7 == 0 { 0 } else { (s % 4 + 1) as u16 }
            })
            .collect();
        let (_, _, ew, eh) = crop_rect(&cov, w, h, 2);
        assert!(ew * eh < w * h / 20, "{ew}x{eh}");
        let (x0, y0, cw, ch) = auto_rect(&cov, w, h, 2);
        assert!((20..=32).contains(&x0) && y0 <= 8 && x0 + cw >= w - 8 && y0 + ch >= h - 8, "{x0},{y0} {cw}x{ch}");
        // many frames, no gaps: as before, to the pixel
        cov.iter_mut().enumerate().for_each(|(k, v)| *v = if k % w < 20 { 0 } else { 50 });
        assert_eq!(auto_rect(&cov, w, h, 25), (20, 0, w - 20, h));
    }

    #[test]
    fn valid_rect_ignores_bright_nebula_at_edge() {
        // stack: noisy 2-block rim on the left, a bright (noisier) nebula from the left edge to the
        // middle - only the rim may be cut
        let (w, h) = (640, 960);
        let mut s = 12345u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let mut d = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let neb = (x as f32) < 400.0 && (y as f32 - 480.0).abs() < 200.0;
                let sig = if x < 64 { 0.04 } else if neb { 0.05 } else { 0.01 };
                d[y * w + x] = if neb { 0.5 } else { 0.1 } + sig * rnd();
            }
        }
        let v = valid_rect(&d, w, h, 1).expect("rim found");
        assert!(v[0] >= 64 && v[0] <= 128 && v[2] >= w - 32 && v[1] <= 32 && v[3] >= h - 32, "{v:?}");
    }

    #[test]
    fn crop_rect_trims_uncovered_edges() {
        let (w, h) = (20, 10);
        let mut cov = vec![3u16; w * h];
        for y in 0..h {
            cov[y * w] = 0; // left column uncovered
        }
        for x in 0..w {
            cov[(h - 1) * w + x] = 1; // bottom row thin
        }
        let (x0, y0, cw, ch) = crop_rect(&cov, w, h, 2);
        assert_eq!((x0, y0, cw, ch), (1, 0, w - 1, h - 1));
    }

    #[test]
    fn flatten_raw_removes_cfa_gradient() {
        let (w, h) = (256, 192);
        // per-site pedestal (colour) + common gradient
        let mut d: Vec<f32> = (0..w * h).map(|k| {
            let (x, y) = (k % w, k / w);
            let site = [0.10f32, 0.20, 0.20, 0.15][(y % 2) * 2 + x % 2];
            site + 0.05 * x as f32 / w as f32 + 0.02 * y as f32 / h as f32
        }).collect();
        flatten_raw(&mut d, w, h, 1, Some(Cfa::RGGB));
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let left = d[(h / 2 + dy) * w + dx];
            let right = d[(h / 2 + dy) * w + w - 2 + dx];
            let top = d[dy * w + w / 2 + dx];
            let bottom = d[(h - 2 + dy) * w + w / 2 + dx];
            assert!((left - right).abs() < 1e-3 && (top - bottom).abs() < 1e-3, "site {dx},{dy}");
        }
        // colour (per-site level) is kept
        assert!((d[0] - d[1]).abs() > 0.05);
    }

    #[test]
    fn merge_three_filters_matches_levels() {
        // >= 20 blocks of 16 px are needed for the level fit
        let (w, h) = (128, 128);
        let n = w * h;
        let base: Vec<f32> = (0..n).map(|k| 0.1 + 0.3 * ((k % w) as f32 / w as f32) + 0.2 * ((k / w) as f32 / h as f32)).collect();
        let mk = |s: f32, o: f32, nf: usize| StackResult {
            w,
            h,
            planes: 1,
            data: base.iter().map(|&v| s * v + o).collect(),
            coverage: vec![nf as u16; n],
            n_frames: nf,
            canvas_to_ref: crate::align::Affine::translate(0.0, 0.0),
        };
        let r = merge_filter_stacks(mk(1.0, 0.0, 10), 10.0, vec![(mk(0.5, 0.02, 4), 4.0), (mk(2.0, -0.05, 6), 6.0)]);
        let err = r.data.iter().zip(&base).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-4, "max err {err}");
        assert_eq!(r.n_frames, 20);
    }
}
