//! Plate solving: the stars of a stack are matched to a catalogue (Gaia DR3, fetched by the app)
//! around the position the FITS header gives, and the result is written as a FITS WCS
//! (TAN, with SIP polynomials when the picture is not a plain projection, e.g. a wide mosaic).
//!
//! Pixel coordinates in here are those of the program (0 = centre of the first pixel); FITS counts
//! from 1.

use crate::i18n::tr;
use crate::pipeline::{plane_to_sky, sky_to_plane, StackResult};
use crate::stars::{detect_stars, Star};
use crate::trf;
use std::collections::HashMap;

/// One catalogue star, ICRS degrees (already moved to the epoch of the picture).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CatStar {
    pub ra: f64,
    pub dec: f64,
    pub mag: f32,
}

/// Exponents of the SIP terms used (order 2 and 3), in the order of `Wcs::sip`.
const SIP_TERMS: [(i32, i32); 7] = [(2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)];

#[derive(Clone, Debug)]
pub struct Wcs {
    /// sky position of `crpix` (degrees)
    pub crval: (f64, f64),
    /// reference pixel, 0-based
    pub crpix: (f64, f64),
    /// pixel offset -> plane (degrees): xi = cd0 u + cd1 v, eta = cd2 u + cd3 v
    pub cd: [f64; 4],
    /// SIP A and B coefficients (`SIP_TERMS`): u' = u + sum A u^p v^q, v' = v + sum B u^p v^q
    pub sip: Option<[[f64; 7]; 2]>,
    /// the same for the way back (AP, BP with the linear terms first: u, v, then `SIP_TERMS`)
    pub sip_inv: Option<[[f64; 9]; 2]>,
    pub n_match: usize,
    pub rms_px: f64,
}

impl Wcs {
    pub fn px_to_sky(&self, x: f64, y: f64) -> (f64, f64) {
        let (u, v) = (x - self.crpix.0, y - self.crpix.1);
        let (mut a, mut b) = (u, v);
        if let Some(s) = &self.sip {
            for (k, &(p, q)) in SIP_TERMS.iter().enumerate() {
                let t = u.powi(p) * v.powi(q);
                a += s[0][k] * t;
                b += s[1][k] * t;
            }
        }
        plane_to_sky(self.crval, (self.cd[0] * a + self.cd[1] * b, self.cd[2] * a + self.cd[3] * b))
    }

    /// Degrees per pixel.
    pub fn scale_deg(&self) -> f64 {
        (self.cd[0] * self.cd[3] - self.cd[1] * self.cd[2]).abs().sqrt()
    }

    /// Position angle (degrees, north through east) of the direction of decreasing y (up on screen).
    pub fn up_pa_deg(&self) -> f64 {
        (-self.cd[1]).atan2(-self.cd[3]).to_degrees()
    }

    /// The same solution for a part of the picture that starts at (x0, y0).
    pub fn cropped(&self, x0: f64, y0: f64) -> Wcs {
        let mut w = self.clone();
        w.crpix = (self.crpix.0 - x0, self.crpix.1 - y0);
        w
    }

    /// FITS cards (key, value, is text).
    pub fn cards(&self) -> Vec<(String, String, bool)> {
        let num = |v: f64| format!("{v:.12E}");
        let ty = if self.sip.is_some() { ("RA---TAN-SIP", "DEC--TAN-SIP") } else { ("RA---TAN", "DEC--TAN") };
        let mut c: Vec<(String, String, bool)> = vec![
            ("WCSAXES".into(), "2".into(), false),
            ("CTYPE1".into(), ty.0.into(), true),
            ("CTYPE2".into(), ty.1.into(), true),
            ("CUNIT1".into(), "deg".into(), true),
            ("CUNIT2".into(), "deg".into(), true),
            ("CRVAL1".into(), format!("{:.10}", self.crval.0), false),
            ("CRVAL2".into(), format!("{:.10}", self.crval.1), false),
            ("CRPIX1".into(), format!("{:.4}", self.crpix.0 + 1.0), false),
            ("CRPIX2".into(), format!("{:.4}", self.crpix.1 + 1.0), false),
            ("CD1_1".into(), num(self.cd[0]), false),
            ("CD1_2".into(), num(self.cd[1]), false),
            ("CD2_1".into(), num(self.cd[2]), false),
            ("CD2_2".into(), num(self.cd[3]), false),
            ("RADESYS".into(), "ICRS".into(), true),
            ("EQUINOX".into(), "2000.0".into(), false),
        ];
        if let Some(s) = &self.sip {
            for (name, co) in [("A", &s[0]), ("B", &s[1])] {
                c.push((format!("{name}_ORDER"), "3".into(), false));
                for (k, &(p, q)) in SIP_TERMS.iter().enumerate() {
                    c.push((format!("{name}_{p}_{q}"), num(co[k]), false));
                }
            }
        }
        if let Some(s) = &self.sip_inv {
            for (name, co) in [("AP", &s[0]), ("BP", &s[1])] {
                c.push((format!("{name}_ORDER"), "3".into(), false));
                c.push((format!("{name}_1_0"), num(co[0]), false));
                c.push((format!("{name}_0_1"), num(co[1]), false));
                for (k, &(p, q)) in SIP_TERMS.iter().enumerate() {
                    c.push((format!("{name}_{p}_{q}"), num(co[k + 2]), false));
                }
            }
        }
        c
    }
}

/// The part of the sky to ask the catalogue for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CatQuery {
    pub ra: f64,
    pub dec: f64,
    /// radius, degrees
    pub radius: f64,
    /// faintest G magnitude
    pub mag: f64,
}

/// Rows asked for at most. As many rows as this mean the list was cut: ask again, brighter only.
pub const CAT_MAX_ROWS: usize = 50_000;

/// Rows asked of ESA's archive (sorted, so what is left out is the faint end).
const ESA_ROWS: usize = 5000;

/// Gaia epoch of the catalogue positions (year).
const CAT_EPOCH: f64 = 2016.0;

impl CatQuery {
    /// Field of half diagonal `half_diag` (degrees) around a pointing known to `margin` degrees.
    pub fn for_field(centre: (f64, f64), half_diag: f64, margin: f64) -> CatQuery {
        let radius = half_diag + margin;
        // Gaia stars brighter than G per square degree, average of the sky (log10); at the
        // galactic poles about a third, in the Milky Way up to 5 times as many
        const DENS: [(f64, f64); 9] =
            [(8.0, 0.1), (9.0, 0.5), (10.0, 0.93), (11.0, 1.35), (12.0, 1.76), (13.0, 2.13), (14.0, 2.49), (15.0, 2.84), (16.0, 3.16)];
        let want = (3000.0 / (std::f64::consts::PI * radius * radius)).log10();
        let mut mag = 16.0;
        for w in DENS.windows(2) {
            if want <= w[1].1 {
                mag = w[0].0 + (w[1].0 - w[0].0) * ((want - w[0].1) / (w[1].1 - w[0].1)).max(0.0);
                break;
            }
        }
        CatQuery { ra: centre.0.rem_euclid(360.0), dec: centre.1.clamp(-90.0, 90.0), radius, mag: (mag * 10.0f64).round() / 10.0 }
    }

    /// Path and query of the VizieR request (tab separated text; I/355/gaiadr3 = Gaia DR3).
    pub fn vizier_path(&self) -> String {
        format!(
            "/viz-bin/asu-tsv?-source=I/355/gaiadr3&-c={:.5}%20{}{:.5}&-c.rd={:.3}&-out=RA_ICRS&-out=DE_ICRS&-out=Gmag&-out=pmRA&-out=pmDE&Gmag=%3C{:.1}&-out.max={}",
            self.ra,
            if self.dec < 0.0 { "-" } else { "%2B" },
            self.dec.abs(),
            self.radius,
            self.mag,
            CAT_MAX_ROWS
        )
    }

    /// Path and query for ESA's Gaia archive (TAP, comma separated): the brightest stars of the field.
    pub fn esa_path(&self) -> String {
        format!(
            "/tap-server/tap/sync?REQUEST=doQuery&LANG=ADQL&FORMAT=csv&QUERY=SELECT%20TOP%20{}%20ra%2Cdec%2Cphot_g_mean_mag%2Cpmra%2Cpmdec%20FROM%20gaiadr3.gaia_source%20WHERE%201%3DCONTAINS(POINT(ra%2Cdec)%2CCIRCLE({:.5}%2C{:.5}%2C{:.3}))%20AND%20phot_g_mean_mag%3C{:.1}%20ORDER%20BY%20phot_g_mean_mag",
            ESA_ROWS, self.ra, self.dec, self.radius, self.mag
        )
    }

    /// Does a list fetched for `self` hold everything `q` asks for? (To a thousandth of a degree: the
    /// file names are rounded, and a kept list must serve the very field it was fetched for.)
    pub fn covers(&self, q: &CatQuery) -> bool {
        crate::pipeline::ang_dist_deg((self.ra, self.dec), (q.ra, q.dec)) + q.radius <= self.radius + 1e-3 && self.mag + 1e-6 >= q.mag
    }

    /// Name of the file it is kept in.
    pub fn file_name(&self) -> String {
        format!("gaiadr3_{:.4}_{:+.4}_{:.3}_{:.1}.tsv", self.ra, self.dec, self.radius, self.mag)
    }

    pub fn from_file_name(n: &str) -> Option<CatQuery> {
        let v: Vec<f64> = n.strip_prefix("gaiadr3_")?.strip_suffix(".tsv")?.split('_').map(|s| s.parse().ok()).collect::<Option<_>>()?;
        match v[..] {
            [ra, dec, radius, mag] if v.iter().all(|x| x.is_finite()) => Some(CatQuery { ra, dec, radius, mag }),
            _ => None,
        }
    }
}

/// Read a star list as VizieR (tab separated) or ESA's archive (comma separated) send it. `year`: epoch of the picture, for the proper motions.
/// Err when it is not a star list (an error page, a proxy's login page, a cut reply).
pub fn parse_stars(txt: &str, year: f64) -> Result<Vec<CatStar>, String> {
    let mut cols: Option<[usize; 5]> = None;
    let mut out = Vec::new();
    let mut sep = '\t';
    for line in txt.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        if cols.is_none() {
            sep = if line.contains('\t') { '\t' } else { ',' };
        }
        let f: Vec<&str> = line.split(sep).map(|s| s.trim().trim_matches('"')).collect();
        let Some(c) = cols else {
            let at = |n: [&str; 2]| f.iter().position(|x| n.contains(x));
            if let (Some(a), Some(b), Some(m)) = (at(["RA_ICRS", "ra"]), at(["DE_ICRS", "dec"]), at(["Gmag", "phot_g_mean_mag"])) {
                cols = Some([a, b, m, at(["pmRA", "pmra"]).unwrap_or(usize::MAX), at(["pmDE", "pmdec"]).unwrap_or(usize::MAX)]);
            }
            continue;
        };
        let num = |i: usize| f.get(i).and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite());
        // the unit and dash lines below the names do not parse; a star without a magnitude is no use
        let (Some(ra), Some(dec), Some(mag)) = (num(c[0]), num(c[1]), num(c[2])) else { continue };
        if !(0.0..=360.0).contains(&ra) || !(-90.0..=90.0).contains(&dec) {
            continue;
        }
        let dt = (year - CAT_EPOCH).clamp(-150.0, 150.0) / 3.6e6;
        let (pa, pd) = (num(c[3]).unwrap_or(0.0), num(c[4]).unwrap_or(0.0));
        out.push(CatStar { ra: ra + pa * dt / dec.to_radians().cos().max(1e-3), dec: dec + pd * dt, mag: mag as f32 });
    }
    if cols.is_none() {
        return Err(tr("星表の応答を読めませんでした", "The reply of the star catalogue could not be read").into());
    }
    Ok(out)
}

/// Stars of a stack for plate solving, in canvas pixels, brightest first.
pub fn stack_stars(res: &StackResult) -> Result<Vec<Star>, String> {
    // binned so that the detection image has at most ~16 Mpx (drizzle, large mosaics)
    let n = res.w * res.h;
    let mut b = 1usize;
    while n / (b * b) > 16_000_000 {
        b += 1;
    }
    let (w, h) = (res.w / b, res.h / b);
    if w < 32 || h < 32 {
        return Err(tr("画像が小さすぎます", "The image is too small").into());
    }
    let mut lum = crate::sysmem::try_vec(w * h, 0f32)?;
    let np = res.planes.min(3);
    use rayon::prelude::*;
    lum.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for p in 0..np {
            for yy in y * b..(y + 1) * b {
                let src = &res.data[p * n + yy * res.w..p * n + yy * res.w + w * b];
                for (o, c) in row.iter_mut().zip(src.chunks_exact(b)) {
                    *o += c.iter().sum::<f32>();
                }
            }
        }
        let k = 1.0 / (np * b * b) as f32;
        for o in row.iter_mut() {
            *o = if o.is_finite() { *o * k } else { 0.0 };
        }
    });
    let det = detect_stars(&lum, w, h, 6.0, 6000);
    let off = (b as f64 - 1.0) / 2.0;
    Ok(det
        .stars
        .iter()
        .map(|s| Star { x: s.x * b as f64 + off, y: s.y * b as f64 + off, ..*s })
        // not the ragged edges of a mosaic
        .filter(|s| {
            let (x, y) = (s.x.round() as i64, s.y.round() as i64);
            let r = 8 * b as i64;
            [(-r, 0), (r, 0), (0, -r), (0, r)].iter().all(|&(dx, dy)| {
                let (x, y) = (x + dx, y + dy);
                x >= 0 && y >= 0 && (x as usize) < res.w && (y as usize) < res.h && res.coverage[y as usize * res.w + x as usize] > 0
            })
        })
        .collect())
}

type P = (f64, f64);

/// Hash for grid cells (two i32 or i64; for nothing else, other keys would collide a lot): a multiply
/// instead of the standard library's keyed hash, which took most of the time of a match.
#[derive(Default, Clone, Copy)]
pub(crate) struct CellHash(u64);

impl std::hash::Hasher for CellHash {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.write_i32(x as i32);
        }
    }
    fn write_i32(&mut self, v: i32) {
        self.write_i64(v as u32 as i64);
    }
    fn write_i64(&mut self, v: i64) {
        self.0 = (self.0.rotate_left(23) ^ v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type Cells = HashMap<(i32, i32), Vec<u32>, std::hash::BuildHasherDefault<CellHash>>;

struct Grid {
    cell: f64,
    map: Cells,
}

impl Grid {
    fn new(p: &[P], cell: f64) -> Grid {
        let mut map = Cells::default();
        for (i, q) in p.iter().enumerate() {
            map.entry(((q.0 / cell).floor() as i32, (q.1 / cell).floor() as i32)).or_default().push(i as u32);
        }
        Grid { cell, map }
    }
    /// Nearest point within `tol` (<= cell).
    fn nearest(&self, p: &[P], q: P, tol: f64) -> Option<usize> {
        let (gx, gy) = ((q.0 / self.cell).floor() as i32, (q.1 / self.cell).floor() as i32);
        let mut best = (tol * tol, None);
        for y in gy - 1..=gy + 1 {
            for x in gx - 1..=gx + 1 {
                for &i in self.map.get(&(x, y)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    let d = (p[i as usize].0 - q.0).powi(2) + (p[i as usize].1 - q.1).powi(2);
                    if d < best.0 {
                        best = (d, Some(i as usize));
                    }
                }
            }
        }
        best.1
    }
}

/// Triangles among neighbouring points: vertices ordered by the length of the opposite side,
/// two side ratios, longest side.
struct Tri {
    v: [usize; 3],
    r: [f64; 2],
    long: f64,
}

fn triangles(p: &[P], knn: usize, min_side: f64) -> Vec<Tri> {
    let d = |i: usize, j: usize| (p[i].0 - p[j].0).hypot(p[i].1 - p[j].1);
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for i in 0..p.len() {
        let mut nb: Vec<(f64, usize)> = (0..p.len()).filter(|&j| j != i).map(|j| (d(i, j), j)).filter(|x| x.0 >= min_side).collect();
        // the nearest ones only, in order
        if nb.len() > knn {
            nb.select_nth_unstable_by(knn, |a, b| a.0.total_cmp(&b.0));
            nb.truncate(knn);
        }
        nb.sort_by(|a, b| a.0.total_cmp(&b.0));
        for a in 0..nb.len() {
            for b in a + 1..nb.len() {
                let mut id = [i, nb[a].1, nb[b].1];
                id.sort_unstable();
                if !seen.insert(id) {
                    continue;
                }
                let mut v = [(d(id[1], id[2]), id[0]), (d(id[0], id[2]), id[1]), (d(id[0], id[1]), id[2])];
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                let l = v[2].0;
                // a flat or nearly isosceles triangle has no safe vertex order
                if v[0].0 < min_side || (v[1].0 - v[0].0) / l < 0.02 || (l - v[1].0) / l < 0.02 {
                    continue;
                }
                out.push(Tri { v: [v[0].1, v[1].1, v[2].1], r: [v[0].0 / l, v[1].0 / l], long: l });
            }
        }
    }
    out
}

/// Least squares of `cols` unknowns (rows: values of the terms, target).
fn lsq(rows: &[(Vec<f64>, f64)], cols: usize) -> Option<Vec<f64>> {
    let mut a = vec![0f64; cols * cols];
    let mut b = vec![0f64; cols];
    for (t, y) in rows {
        for i in 0..cols {
            b[i] += t[i] * y;
            for j in 0..cols {
                a[i * cols + j] += t[i] * t[j];
            }
        }
    }
    // Gauss with pivoting (small systems)
    for c in 0..cols {
        let p = (c..cols).max_by(|&i, &j| a[i * cols + c].abs().total_cmp(&a[j * cols + c].abs()))?;
        if a[p * cols + c].abs() < 1e-14 * rows.len() as f64 {
            return None;
        }
        if p != c {
            for k in 0..cols {
                a.swap(p * cols + k, c * cols + k);
            }
            b.swap(p, c);
        }
        for i in c + 1..cols {
            let f = a[i * cols + c] / a[c * cols + c];
            for k in c..cols {
                a[i * cols + k] -= f * a[c * cols + k];
            }
            b[i] -= f * b[c];
        }
    }
    for c in (0..cols).rev() {
        for k in c + 1..cols {
            b[c] -= a[c * cols + k] * b[k];
        }
        b[c] /= a[c * cols + c];
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}

/// Terms of the fit in scaled offsets: 1, u, v and (cubic) the SIP terms.
fn terms(u: f64, v: f64, cubic: bool) -> Vec<f64> {
    let mut t = vec![1.0, u, v];
    if cubic {
        t.extend(SIP_TERMS.iter().map(|&(p, q)| u.powi(p) * v.powi(q)));
    }
    t
}

/// Pixel -> plane polynomial about `c`, offsets divided by `s`.
#[derive(Clone)]
struct Poly {
    c: P,
    s: f64,
    cubic: bool,
    k: [Vec<f64>; 2],
}

impl Poly {
    fn fit(pairs: &[(P, P)], c: P, s: f64, cubic: bool) -> Option<Poly> {
        let n = if cubic { 10 } else { 3 };
        if pairs.len() < n + 1 {
            return None;
        }
        let rows = |k: usize| -> Vec<(Vec<f64>, f64)> {
            pairs.iter().map(|(p, q)| (terms((p.0 - c.0) / s, (p.1 - c.1) / s, cubic), if k == 0 { q.0 } else { q.1 })).collect()
        };
        Some(Poly { c, s, cubic, k: [lsq(&rows(0), n)?, lsq(&rows(1), n)?] })
    }
    fn at(&self, p: P) -> P {
        let t = terms((p.0 - self.c.0) / self.s, (p.1 - self.c.1) / self.s, self.cubic);
        let f = |k: &[f64]| k.iter().zip(&t).map(|(a, b)| a * b).sum::<f64>();
        (f(&self.k[0]), f(&self.k[1]))
    }
}

/// Match the stars of a picture (`w` x `h`, brightest first) with the catalogue.
/// `centre`: rough sky position of the picture's centre; `scale`: degrees per pixel (+-15%).
pub fn solve(stars: &[Star], dim: (usize, usize), centre: (f64, f64), scale: f64, cat: &[CatStar]) -> Result<Wcs, String> {
    solve_pairs(stars, dim, centre, scale, cat, false).map(|r| r.0)
}

/// `solve`, with the matched pairs (index in `stars`, index in `cat`). `plain`: a plain projection
/// only, no polynomials (frames of one camera, compared with each other).
pub fn solve_pairs(
    stars: &[Star],
    (w, h): (usize, usize),
    centre: (f64, f64),
    scale: f64,
    catalogue: &[CatStar],
    plain: bool,
) -> Result<(Wcs, Vec<(usize, usize)>), String> {
    solve_in(stars, &Field::new((w, h), centre, scale, catalogue), plain)
}

/// The catalogue around a header position, made ready for matching a picture: the same for every
/// frame with the same header position and size (all the frames of a target), so it is made once.
pub struct Field {
    dim: (usize, usize),
    centre: P,
    scale: f64,
    /// the catalogue, brightest first, and the place of each in the list given
    cat: Vec<CatStar>,
    order: Vec<usize>,
    /// on the tangent plane, in header pixels
    cp: Vec<P>,
    grid: Grid,
    rmax: f64,
    ratio: f64,
    tol0: f64,
    /// triangles of the brightest stars per round, sorted by their first side ratio, and that ratio
    tri: [std::sync::OnceLock<(Vec<Tri>, Vec<f64>)>; ROUNDS.len()],
}

/// Rounds of a match: stars of the picture, neighbours of each.
const ROUNDS: [(usize, usize); 4] = [(40, 8), (80, 8), (160, 8), (300, 7)];

/// The catalogue on the tangent plane at `c`, in units of header pixels (only what is in front).
fn project(cat: &[CatStar], c: P, scale: f64) -> Vec<P> {
    cat.iter()
        .map(|s| {
            if crate::pipeline::ang_dist_deg(c, (s.ra, s.dec)) > 60.0 {
                return (f64::MAX, f64::MAX);
            }
            let (x, y) = sky_to_plane(c, (s.ra, s.dec));
            (x / scale, y / scale)
        })
        .collect()
}

impl Field {
    pub fn new((w, h): (usize, usize), centre: P, scale: f64, catalogue: &[CatStar]) -> Field {
        let mut order: Vec<usize> = (0..catalogue.len()).collect();
        order.sort_by(|&a, &b| catalogue[a].mag.total_cmp(&catalogue[b].mag));
        let cat: Vec<CatStar> = order.iter().map(|&i| catalogue[i]).collect();
        let cp: Vec<P> = project(&cat, centre, scale).into_iter().filter(|p| p.0 < 1e8).collect();
        // how much larger the catalogue's area is than the picture: as many times more stars are
        // needed for the same depth
        let rmax = cp.iter().map(|p| p.0.hypot(p.1)).fold(0.0, f64::max);
        let ratio = (std::f64::consts::PI * rmax * rmax / (w * h) as f64).clamp(1.0, 60.0);
        let tol0 = ((w as f64).hypot(h as f64) * 0.002).clamp(6.0, 20.0);
        let grid = Grid::new(&cp, tol0);
        Field { dim: (w, h), centre, scale, cat, order, cp, grid, rmax, ratio, tol0, tri: Default::default() }
    }

    fn triangles(&self, round: usize) -> &(Vec<Tri>, Vec<f64>) {
        self.tri[round].get_or_init(|| {
            let (ni, knn) = ROUNDS[round];
            let diag = (self.dim.0 as f64).hypot(self.dim.1 as f64);
            let nc = ((ni as f64 * self.ratio * 1.3) as usize).min(self.cp.len()).min(6000);
            let mut t = triangles(&self.cp[..nc], knn, 0.0085 * diag.min(4000.0));
            t.sort_by(|a, b| a.r[0].total_cmp(&b.r[0]));
            let keys = t.iter().map(|t| t.r[0]).collect();
            (t, keys)
        })
    }
}

/// `solve_pairs` in a field made ready.
pub fn solve_in(stars: &[Star], field: &Field, plain: bool) -> Result<(Wcs, Vec<(usize, usize)>), String> {
    let Field { dim: (w, h), centre, scale, cat, order, cp, grid, rmax, ratio, tol0, .. } = field;
    let (w, h, centre, scale, rmax, ratio, tol0) = (*w, *h, *centre, *scale, *rmax, *ratio, *tol0);
    let few = || tr("星が足りません", "Too few stars").to_string();
    if stars.len() < 8 || cat.len() < 8 {
        return Err(few());
    }
    if !(scale > 0.0 && scale < 1.0) || !centre.0.is_finite() || !centre.1.is_finite() {
        return Err(tr("ヘッダーの座標・画素の大きさが使えません", "The position or the pixel scale in the header is not usable").into());
    }
    let mid = ((w as f64 - 1.0) / 2.0, (h as f64 - 1.0) / 2.0);
    let img: Vec<P> = stars.iter().map(|s| (s.x, s.y)).collect();
    let diag = (w as f64).hypot(h as f64);
    let check: Vec<P> = img.iter().copied().take(150).collect();
    let chance0 = cp.len() as f64 / (std::f64::consts::PI * rmax * rmax).max(1.0) * std::f64::consts::PI * tol0 * tol0;

    let mut best: Option<([f64; 6], usize)> = None;
    for (round, (ni, knn)) in ROUNDS.into_iter().enumerate() {
        let ti = triangles(&img[..ni.min(img.len())], knn, 0.01 * diag.min(4000.0));
        let (tc, keys) = field.triangles(round);
        let eps = 0.006;
        for t in &ti {
            for c in &tc[keys.partition_point(|&k| k < t.r[0] - eps)..] {
                if c.r[0] > t.r[0] + eps {
                    break;
                }
                if (c.r[1] - t.r[1]).abs() > eps || !(0.85..=1.18).contains(&(c.long / t.long)) {
                    continue;
                }
                // the three pairs give the affine map; it must be close to a similarity
                let (p, q) = (t.v.map(|i| img[i]), c.v.map(|i| cp[i]));
                let (ax, ay, bx, by) = (p[1].0 - p[0].0, p[1].1 - p[0].1, p[2].0 - p[0].0, p[2].1 - p[0].1);
                let det = ax * by - ay * bx;
                if det.abs() < 0.05 * t.long * t.long {
                    continue;
                }
                let row = |qa: f64, qb: f64| ((qa * by - qb * ay) / det, (qb * ax - qa * bx) / det);
                let (m0, m1) = row(q[1].0 - q[0].0, q[2].0 - q[0].0);
                let (m3, m4) = row(q[1].1 - q[0].1, q[2].1 - q[0].1);
                let m = [m0, m1, q[0].0 - m0 * p[0].0 - m1 * p[0].1, m3, m4, q[0].1 - m3 * p[0].0 - m4 * p[0].1];
                // counted only as long as it can still beat the best so far
                let need = best.map_or(0, |b| b.1 + 1);
                let mut hits = 0;
                for (k, s) in check.iter().enumerate() {
                    if hits + (check.len() - k) < need {
                        break;
                    }
                    if grid.nearest(cp, (m[0] * s.0 + m[1] * s.1 + m[2], m[3] * s.0 + m[4] * s.1 + m[5]), tol0).is_some() {
                        hits += 1;
                    }
                }
                if best.is_none_or(|b| hits > b.1) {
                    best = Some((m, hits));
                }
            }
        }
        let sure = (check.len() as f64 * chance0 * 3.0 + 12.0).max(check.len() as f64 * 0.25);
        if best.is_some_and(|b| b.1 as f64 >= sure) {
            break;
        }
    }
    let no = || tr("星の並びが星表と一致しませんでした", "The star pattern did not match the catalogue").to_string();
    let (m, _) = best.ok_or_else(no)?;

    // refine: the tangent point goes to the centre of the picture, more stars, tighter limits
    let s = diag / 2.0;
    // a star list much deeper than the other only adds chance pairs: same number per area
    let img_n = img.len().min((cat.len() as f64 / ratio * 1.5) as usize).max(40).min(img.len());
    // from here on only the catalogue stars that can be in the picture (it is projected a dozen times)
    let (order, cat) = {
        let c = (m[0] * mid.0 + m[1] * mid.1 + m[2], m[3] * mid.0 + m[4] * mid.1 + m[5]);
        let c = plane_to_sky(centre, (c.0 * scale, c.1 * scale));
        let near = 1.3 * s * scale;
        let keep: Vec<usize> = (0..cat.len()).filter(|&i| crate::pipeline::ang_dist_deg(c, (cat[i].ra, cat[i].dec)) <= near).collect();
        (keep.iter().map(|&i| order[i]).collect::<Vec<usize>>(), keep.iter().map(|&i| cat[i]).collect::<Vec<CatStar>>())
    };
    // pairs are (picture star, catalogue star)
    let pair_up = |tan: P, map: &Poly, tol: f64| -> (Vec<(usize, usize)>, usize) {
        let cp = project(&cat, tan, scale);
        let g = Grid::new(&cp, tol);
        let mut used = std::collections::HashSet::new();
        let v = (0..img_n)
            .filter_map(|i| {
                let j = g.nearest(&cp, map.at(img[i]), tol)?;
                used.insert(j).then_some((i, j))
            })
            .collect();
        // catalogue stars on the circle around the picture
        let n = cp.iter().filter(|q| q.0.hypot(q.1) < s).count();
        (v, n)
    };
    // fit of the pairs with the tangent point at the centre of the picture (the direction of north
    // changes with the tangent point, a lot near the poles: project again instead of shifting)
    let fit = |mut tan: P, v: &[(usize, usize)], cubic: bool| -> Option<(P, Poly, f64)> {
        let at = |tan: P| -> Vec<(P, P)> {
            v.iter()
                .map(|&(i, j)| {
                    let q = sky_to_plane(tan, (cat[j].ra, cat[j].dec));
                    (img[i], (q.0 / scale, q.1 / scale))
                })
                .collect()
        };
        for _ in 0..3 {
            let o = Poly::fit(&at(tan), mid, s, cubic)?.at(mid);
            tan = plane_to_sky(tan, (o.0 * scale, o.1 * scale));
        }
        let pts = at(tan);
        let f = Poly::fit(&pts, mid, s, cubic)?;
        let e = pts.iter().map(|(p, q)| (f.at(*p).0 - q.0).powi(2) + (f.at(*p).1 - q.1).powi(2)).sum::<f64>() / pts.len() as f64;
        Some((tan, f, e.sqrt()))
    };
    let first = Poly { c: (0.0, 0.0), s: 1.0, cubic: false, k: [vec![m[2], m[0], m[1]], vec![m[5], m[3], m[4]]] };
    let mut pairs = pair_up(centre, &first, tol0).0;
    for tol in [tol0, tol0 * 0.7, tol0 * 0.5] {
        let (t, f, _) = fit(centre, &pairs, false).ok_or_else(no)?;
        pairs = pair_up(t, &f, tol).0;
    }
    // is it a plain projection, or does it need the polynomials (wide mosaics, lens distortion)?
    // Only with stars all over the picture: a cubic runs away where there are none
    let spread = |v: &[(usize, usize)]| {
        let mut c = [0usize; 9];
        for &(i, _) in v {
            let k = |a: f64, n: usize| ((a.max(0.0) / n as f64 * 3.0) as usize).min(2);
            c[k(img[i].1, h) * 3 + k(img[i].0, w)] += 1;
        }
        c.iter().filter(|&&n| n >= 3).count()
    };
    let run = |cubic: bool| -> Option<(Poly, P, Vec<(usize, usize)>, f64)> {
        let mut v = pairs.clone();
        for _ in 0..6 {
            let (t, f, e) = fit(centre, &v, cubic)?;
            v = pair_up(t, &f, (3.0 * e).clamp(1.5, tol0 * 0.5)).0;
        }
        let (t, f, e) = fit(centre, &v, cubic)?;
        Some((f, t, v, e))
    };
    let lin = run(false).ok_or_else(no)?;
    let cub = (!plain).then(|| run(true)).flatten().filter(|c| {
        // clearly better per degree of freedom, on at least as many stars
        let dof = |n: usize, k: usize| (n as f64 / (n as f64 - k as f64).max(1.0)).sqrt();
        c.2.len() >= 40
            && spread(&c.2) >= 8
            && c.2.len() as f64 >= 0.95 * lin.2.len() as f64
            && (c.2.len() as f64 > 1.15 * lin.2.len() as f64 || c.3 * dof(c.2.len(), 10) < 0.85 * lin.3 * dof(lin.2.len(), 3))
    });
    let (map, tan, v, e) = cub.unwrap_or(lin);

    // clearly more than chance, on a map that is close to a similarity of about the header's scale
    let tol = (3.0 * e).clamp(1.5, tol0 * 0.5);
    let (_, in_pic) = pair_up(tan, &map, tol);
    let chance = img_n as f64 * in_pic as f64 / (std::f64::consts::PI * s * s) * std::f64::consts::PI * tol * tol;
    let (a, b, c, d) = (map.k[0][1] / s, map.k[0][2] / s, map.k[1][1] / s, map.k[1][2] / s);
    let (p1, p2) = ((a + d).hypot(b - c), (a - d).hypot(b + c));
    let (s1, s2) = ((p1 + p2) / 2.0, (p1 - p2).abs() / 2.0);
    if (v.len() as f64) < (4.0 * chance + 8.0) || s2 / s1 < 0.97 || !(0.8..1.25).contains(&(s1 * s2).sqrt()) {
        crate::pipeline::fitstack_core_log(&format!(
            "plate solve rejected: {} pairs (chance {chance:.1}), scale {:.3}, axes {:.3}, rms {e:.2}",
            v.len(),
            (s1 * s2).sqrt(),
            s2 / s1
        ));
        return Err(no());
    }
    let cd = [a * scale, b * scale, c * scale, d * scale];
    let inv = 1.0 / (a * d - b * c);
    let sip = map.cubic.then(|| {
        let mut r = [[0f64; 7]; 2];
        for (k, &(p, q)) in SIP_TERMS.iter().enumerate() {
            let f = s.powi(p + q);
            let (x, y) = (map.k[0][3 + k] / f, map.k[1][3 + k] / f);
            r[0][k] = (d * x - b * y) * inv;
            r[1][k] = (a * y - c * x) * inv;
        }
        r
    });
    let sip_inv = sip.as_ref().and_then(|sp| invert_sip(sp, mid, (w, h)));
    let pairs = v.iter().map(|&(i, j)| (i, order[j])).collect();
    Ok((Wcs { crval: tan, crpix: mid, cd, sip, sip_inv, n_match: v.len(), rms_px: e / (s1 * s2).sqrt() }, pairs))
}

/// AP/BP: from u' = u + A(u, v) back to u, fitted on a grid over the picture.
fn invert_sip(sp: &[[f64; 7]; 2], c: P, (w, h): (usize, usize)) -> Option<[[f64; 9]; 2]> {
    let s = (w as f64).hypot(h as f64) / 2.0;
    let mut rows: [Vec<(Vec<f64>, f64)>; 2] = [Vec::new(), Vec::new()];
    for iy in 0..=20 {
        for ix in 0..=20 {
            let (u, v) = (w as f64 * ix as f64 / 20.0 - c.0, h as f64 * iy as f64 / 20.0 - c.1);
            let (mut a, mut b) = (0.0, 0.0);
            for (k, &(p, q)) in SIP_TERMS.iter().enumerate() {
                a += sp[0][k] * u.powi(p) * v.powi(q);
                b += sp[1][k] * u.powi(p) * v.powi(q);
            }
            let t = terms((u + a) / s, (v + b) / s, true)[1..].to_vec();
            rows[0].push((t.clone(), -a));
            rows[1].push((t, -b));
        }
    }
    let mut out = [[0f64; 9]; 2];
    for k in 0..2 {
        let r = lsq(&rows[k], 9)?;
        for (i, x) in r.iter().enumerate() {
            let o = if i < 2 { 1 } else { SIP_TERMS[i - 2].0 + SIP_TERMS[i - 2].1 };
            out[k][i] = x / s.powi(o);
        }
    }
    Some(out)
}

/// Where the middle of a picture (`dim`: its size) is, scale and quality, for the status line.
pub fn describe(w: &Wcs, dim: (usize, usize)) -> String {
    let (ra, dec) = w.px_to_sky((dim.0 as f64 - 1.0) / 2.0, (dim.1 as f64 - 1.0) / 2.0);
    // rounded first: 59.97 minutes are the next hour, not "60.0"
    let rm = (ra.rem_euclid(360.0) * 40.0).round() as u32 % 14400;
    let am = (dec.abs() * 60.0).floor() as u32;
    trf!(
        "中心 {:02}h{:04.1}m {}{:02}°{:02}′、{:.2}″/px、{}星 誤差{:.2}px",
        "centre {:02}h{:04.1}m {}{:02}°{:02}′, {:.2}″/px, {} stars, error {:.2} px",
        rm / 600,
        (rm % 600) as f64 / 10.0,
        if dec < 0.0 { "−" } else { "+" },
        am / 60,
        am % 60,
        w.scale_deg() * 3600.0,
        w.n_match,
        w.rms_px
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn gauss(&mut self) -> f64 {
            (0..12).map(|_| self.f()).sum::<f64>() - 6.0
        }
    }

    /// `n` catalogue stars within `r` degrees of `c`.
    fn sky(c: (f64, f64), r: f64, n: usize, seed: u64) -> Vec<CatStar> {
        let mut g = Rng(seed);
        let mut v = Vec::new();
        while v.len() < n {
            let (x, y) = ((g.f() * 2.0 - 1.0) * r, (g.f() * 2.0 - 1.0) * r);
            if x.hypot(y) < r {
                let (ra, dec) = plane_to_sky(c, (x, y));
                v.push(CatStar { ra, dec, mag: (12.0 + g.f().max(1e-4).log10() * 2.0) as f32 });
            }
        }
        v
    }

    /// The picture of these stars: `rot` degrees, scale deg/px, mirrored or not, cubic `k3`
    /// (px at the corner), 0.2 px noise, brightness +-0.3 mag, a fifth missing, a fifth false.
    #[allow(clippy::too_many_arguments)]
    fn picture(cat: &[CatStar], c: (f64, f64), (w, h): (usize, usize), scale: f64, rot: f64, mirror: bool, k3: f64, seed: u64) -> Vec<Star> {
        let mut g = Rng(seed);
        let (sn, cs) = rot.to_radians().sin_cos();
        let half = (w as f64).hypot(h as f64) / 2.0;
        let star = |x: f64, y: f64, m: f64| Star { x, y, flux: 10f64.powf(-0.4 * m) as f32, fwhm: 3.0, ell: 1.1, peak: 1.0, snr: 50.0 };
        let mut v = Vec::new();
        for s in cat {
            let (xi, eta) = sky_to_plane(c, (s.ra, s.dec));
            let (a, b) = (if mirror { xi } else { -xi } / scale, -eta / scale);
            let (x, y) = (cs * a - sn * b, sn * a + cs * b);
            let r2 = (x * x + y * y) / (half * half);
            let (x, y) = (x + k3 * r2 * x / half + w as f64 / 2.0 + 0.2 * g.gauss(), y + k3 * r2 * y / half + h as f64 / 2.0 + 0.2 * g.gauss());
            if x > 0.0 && y > 0.0 && x < w as f64 && y < h as f64 && g.f() > 0.2 {
                v.push(star(x, y, s.mag as f64 + 0.3 * g.gauss()));
                if g.f() < 0.2 {
                    v.push(star(g.f() * w as f64, g.f() * h as f64, s.mag as f64));
                }
            }
        }
        v.sort_by(|a, b| b.flux.total_cmp(&a.flux));
        v
    }

    /// Largest error (px) of the solution over the picture, against the truth.
    fn worst(sol: &Wcs, cat: &[CatStar], c: (f64, f64), dim: (usize, usize), scale: f64, rot: f64, mirror: bool, k3: f64) -> f64 {
        let (sn, cs) = rot.to_radians().sin_cos();
        let half = (dim.0 as f64).hypot(dim.1 as f64) / 2.0;
        cat.iter()
            .filter_map(|s| {
                let (xi, eta) = sky_to_plane(c, (s.ra, s.dec));
                let (a, b) = (if mirror { xi } else { -xi } / scale, -eta / scale);
                let (x, y) = (cs * a - sn * b, sn * a + cs * b);
                let r2 = (x * x + y * y) / (half * half);
                let (x, y) = (x + k3 * r2 * x / half + dim.0 as f64 / 2.0, y + k3 * r2 * y / half + dim.1 as f64 / 2.0);
                (x > 0.0 && y > 0.0 && x < dim.0 as f64 && y < dim.1 as f64)
                    .then(|| crate::pipeline::ang_dist_deg(sol.px_to_sky(x, y), (s.ra, s.dec)) / scale)
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn solves_turned_mirrored_offset_fields() {
        let scale = 3.74 / 3600.0;
        for (i, (c, rot, mirror, off)) in [
            ((83.8, -5.4), 0.0, false, (0.1, 0.1)),
            ((38.2, 61.4), 137.0, false, (0.4, -0.3)),
            ((0.05, 66.7), -80.0, true, (-0.5, 0.2)),
            ((200.0, 88.6), 33.0, false, (6.0, 0.3)),
            ((310.0, -45.0), 180.0, true, (0.3, 0.4)),
        ]
        .into_iter()
        .enumerate()
        {
            let dim = (2160, 3840);
            let cat = sky(c, 3.4, 1800, 11 + i as u64);
            let st = picture(&cat, c, dim, scale, rot, mirror, 0.0, 5 + i as u64);
            // header scale 4% off, pointing off
            let sol = solve(&st, dim, (c.0 + off.0, c.1 + off.1), scale * 1.04, &cat).unwrap_or_else(|e| panic!("{i}: {e}"));
            let e = worst(&sol, &cat, c, dim, scale, rot, mirror, 0.0);
            assert!(e < 0.4 && sol.sip.is_none() && sol.n_match > 100, "{i}: {e} {sol:?}");
            assert!((sol.scale_deg() / scale - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn wide_distorted_field_gets_sip() {
        let (c, dim, scale) = ((85.0, 10.0), (9000, 8000), 3.74 / 3600.0);
        let cat = sky(c, 7.0, 3500, 3);
        let st = picture(&cat, c, dim, scale, 20.0, false, 12.0, 9);
        let sol = solve(&st, dim, (85.3, 9.8), scale, &cat).unwrap();
        assert!(sol.sip.is_some() && sol.sip_inv.is_some());
        let e = worst(&sol, &cat, c, dim, scale, 20.0, false, 12.0);
        assert!(e < 1.0, "{e} {sol:?}");
        // a part of the picture keeps the sky
        let (a, b) = (sol.px_to_sky(5000.0, 3000.0), sol.cropped(1200.0, 700.0).px_to_sky(3800.0, 2300.0));
        assert!((a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9);
    }

    #[test]
    fn another_field_is_refused() {
        let (dim, scale) = ((2160, 3840), 3.74 / 3600.0);
        for seed in 1..6 {
            let cat = sky((83.8, -5.4), 3.4, 1800, 100 + seed);
            let other = sky((83.8, -5.4), 3.4, 1800, 200 + seed);
            let st = picture(&other, (83.8, -5.4), dim, scale, 10.0, false, 0.0, seed);
            assert!(solve(&st, dim, (83.8, -5.4), scale, &cat).is_err());
        }
    }

    #[test]
    fn catalogue_replies_and_queries() {
        let txt = "#\n#   VizieR Astronomical Server\n#Name: I/355/gaiadr3\nRA_ICRS\tDE_ICRS\tGmag\tpmRA\tpmDE\ndeg\tdeg\tmag\tmas/yr\tmas/yr\n---------------\t---------------\t---------\t---------\t---------\n 83.81860000000\t -5.38970000000\t  5.0900\t   360.000\t  -720.000\n 83.90000000000\t -5.40000000000\t  9.1000\t         \t         \n 83.95000000000\t -5.40000000000\t         \t         \t         \n\n#END#\n";
        let v = parse_stars(txt, 2026.0).unwrap();
        assert_eq!(v.len(), 2);
        assert!((v[0].dec - (-5.3897 - 7.2 / 3600.0)).abs() < 1e-9);
        assert!((v[0].ra - (83.8186 + 3.6 / 3600.0 / (5.3897f64).to_radians().cos())).abs() < 1e-7);
        assert_eq!((v[1].ra, v[1].mag), (83.9, 9.1));
        assert!(parse_stars("<html>login</html>", 2026.0).is_err() && parse_stars("", 2026.0).is_err());
        let e = parse_stars("ra,dec,phot_g_mean_mag,pmra,pmdec\n83.8186,-5.3897,5.09,360.0,-720.0\n83.9,-5.4,9.1,,\n", 2026.0).unwrap();
        assert_eq!((e.len(), e[0], e[1].mag), (2, v[0], 9.1));

        let q = CatQuery::for_field((83.8, -5.4), 2.29, 0.7);
        assert!(q.vizier_path().contains("-c=83.80000%20-5.40000&"), "{}", q.vizier_path());
        assert!((11.0..13.5).contains(&q.mag), "{q:?}");
        assert!(q.esa_path().contains("CIRCLE(83.80000%2C-5.40000%2C2.990)") && !q.esa_path().contains([' ', '<', '+', ',']));
        assert_eq!(CatQuery::from_file_name(&q.file_name()).unwrap().file_name(), q.file_name());
        assert!(CatQuery { radius: 3.5, ..q }.covers(&q) && !q.covers(&CatQuery { radius: 3.5, ..q }));
        assert!(CatQuery::for_field((0.0, 0.0), 0.3, 0.7).mag > q.mag);
    }
}
