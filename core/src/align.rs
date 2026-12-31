//! Star-pattern registration: triangle matching + RANSAC + affine refinement.

use crate::stars::Star;

/// X = a x + b y + c ; Y = d x + e y + f
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    pub m: [f64; 6],
}

impl Affine {
    pub fn identity() -> Self {
        Affine { m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0] }
    }
    pub fn translate(tx: f64, ty: f64) -> Self {
        Affine { m: [1.0, 0.0, tx, 0.0, 1.0, ty] }
    }
    pub fn scale_offset(s: f64, o: f64) -> Self {
        Affine { m: [s, 0.0, o, 0.0, s, o] }
    }
    #[inline]
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let m = &self.m;
        (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5])
    }
    /// self ∘ o  (apply o first, then self)
    pub fn compose(&self, o: &Affine) -> Affine {
        let a = &self.m;
        let b = &o.m;
        Affine {
            m: [
                a[0] * b[0] + a[1] * b[3],
                a[0] * b[1] + a[1] * b[4],
                a[0] * b[2] + a[1] * b[5] + a[2],
                a[3] * b[0] + a[4] * b[3],
                a[3] * b[1] + a[4] * b[4],
                a[3] * b[2] + a[4] * b[5] + a[5],
            ],
        }
    }
    pub fn inverse(&self) -> Affine {
        let m = &self.m;
        let det = m[0] * m[4] - m[1] * m[3];
        let id = if det.abs() < 1e-12 { 0.0 } else { 1.0 / det };
        let a = m[4] * id;
        let b = -m[1] * id;
        let d = -m[3] * id;
        let e = m[0] * id;
        Affine { m: [a, b, -(a * m[2] + b * m[5]), d, e, -(d * m[2] + e * m[5])] }
    }
    pub fn scale(&self) -> f64 {
        let m = &self.m;
        (m[0] * m[4] - m[1] * m[3]).abs().sqrt()
    }
    /// Shortest over longest axis of the ellipse a circle becomes: 1 = turned and scaled only,
    /// less = stretched or sheared.
    pub fn axis_ratio(&self) -> f64 {
        let m = &self.m;
        let (a, b) = ((m[0] + m[4]).hypot(m[1] - m[3]), (m[0] - m[4]).hypot(m[1] + m[3]));
        (a - b).abs() / (a + b).max(1e-300)
    }
    pub fn rotation_deg(&self) -> f64 {
        self.m[3].atan2(self.m[0]).to_degrees()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AlignResult {
    pub t: Affine, // frame -> reference
    pub n_match: usize,
    pub rms: f64,
    pub flux_ratio: f64, // median(frame flux / ref flux) of matched, unsaturated stars
    pub flux_local_min: f64, // worst 4x4 cell median of the same ratio
}

struct Tri {
    v: [usize; 3],
    inv: [f64; 2],
}

fn triangles(p: &[(f64, f64)], knn: usize, min_side: f64) -> Vec<Tri> {
    let n = p.len();
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let d = |i: usize, j: usize| ((p[i].0 - p[j].0).powi(2) + (p[i].1 - p[j].1).powi(2)).sqrt();
    for i in 0..n {
        let mut nb: Vec<(f64, usize)> = (0..n).filter(|&j| j != i).map(|j| (d(i, j), j)).collect();
        nb.sort_by(|a, b| a.0.total_cmp(&b.0));
        nb.truncate(knn);
        for a in 0..nb.len() {
            for b in a + 1..nb.len() {
                let mut ids = [i, nb[a].1, nb[b].1];
                ids.sort();
                if !seen.insert(ids) {
                    continue;
                }
                let [i0, i1, i2] = ids;
                // side opposite each vertex
                let mut v = [(d(i1, i2), i0), (d(i0, i2), i1), (d(i0, i1), i2)];
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                let (s0, s1, s2) = (v[0].0, v[1].0, v[2].0);
                if s2 < min_side || s0 < 0.5 * min_side {
                    continue;
                }
                if (s1 - s0) / s2 < 0.03 || (s2 - s1) / s2 < 0.03 {
                    continue; // ambiguous vertex order
                }
                out.push(Tri { v: [v[0].1, v[1].1, v[2].1], inv: [s0 / s2, s1 / s2] });
            }
        }
    }
    out
}

fn similarity(p1: (f64, f64), p2: (f64, f64), q1: (f64, f64), q2: (f64, f64)) -> Option<Affine> {
    let dpx = p2.0 - p1.0;
    let dpy = p2.1 - p1.1;
    let dqx = q2.0 - q1.0;
    let dqy = q2.1 - q1.1;
    let l = dpx * dpx + dpy * dpy;
    if l < 1.0 {
        return None;
    }
    let al = (dqx * dpx + dqy * dpy) / l;
    let be = (dqy * dpx - dqx * dpy) / l;
    Some(Affine {
        m: [al, -be, q1.0 - (al * p1.0 - be * p1.1), be, al, q1.1 - (be * p1.0 + al * p1.1)],
    })
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(a);
    if d.abs() < 1e-12 {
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

fn fit_affine(pairs: &[((f64, f64), (f64, f64))]) -> Option<Affine> {
    if pairs.len() < 3 {
        return None;
    }
    // centre for conditioning
    let n = pairs.len() as f64;
    let (mut cx, mut cy) = (0.0, 0.0);
    for (p, _) in pairs {
        cx += p.0;
        cy += p.1;
    }
    cx /= n;
    cy /= n;
    let mut ata = [[0.0; 3]; 3];
    let mut bx = [0.0; 3];
    let mut by = [0.0; 3];
    for (p, q) in pairs {
        let r = [p.0 - cx, p.1 - cy, 1.0];
        for i in 0..3 {
            for j in 0..3 {
                ata[i][j] += r[i] * r[j];
            }
            bx[i] += r[i] * q.0;
            by[i] += r[i] * q.1;
        }
    }
    let sx = solve3(ata, bx)?;
    let sy = solve3(ata, by)?;
    let t = Affine { m: [sx[0], sx[1], sx[2], sy[0], sy[1], sy[2]] };
    Some(t.compose(&Affine::translate(-cx, -cy)))
}

/// Spatial hash for nearest-neighbour lookups.
struct Grid {
    cell: f64,
    map: std::collections::HashMap<(i64, i64), Vec<usize>>,
}
impl Grid {
    fn new(p: &[(f64, f64)], cell: f64) -> Grid {
        let mut map: std::collections::HashMap<(i64, i64), Vec<usize>> = std::collections::HashMap::new();
        for (i, q) in p.iter().enumerate() {
            map.entry(((q.0 / cell).floor() as i64, (q.1 / cell).floor() as i64)).or_default().push(i);
        }
        Grid { cell, map }
    }
    fn nearest(&self, p: &[(f64, f64)], x: f64, y: f64, tol: f64) -> Option<(usize, f64)> {
        let gx = (x / self.cell).floor() as i64;
        let gy = (y / self.cell).floor() as i64;
        let mut best: Option<(usize, f64)> = None;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(v) = self.map.get(&(gx + dx, gy + dy)) {
                    for &i in v {
                        let d = ((p[i].0 - x).powi(2) + (p[i].1 - y).powi(2)).sqrt();
                        if d < tol && best.map_or(true, |b| d < b.1) {
                            best = Some((i, d));
                        }
                    }
                }
            }
        }
        best
    }
}

pub struct AlignOpts {
    pub n_tri_stars: usize,
    pub knn: usize,
    pub tol: f64,
    pub scale_min: f64,
    pub scale_max: f64,
    pub min_matches: usize,
}

impl Default for AlignOpts {
    fn default() -> Self {
        AlignOpts { n_tri_stars: 60, knn: 8, tol: 3.0, scale_min: 0.8, scale_max: 1.25, min_matches: 8 }
    }
}

/// Align `frame` stars onto `reference` stars. Both sorted by flux desc.
pub fn align(frame: &[Star], reference: &[Star], o: &AlignOpts) -> Option<AlignResult> {
    let nf = frame.len().min(o.n_tri_stars);
    let nr = reference.len().min(o.n_tri_stars);
    if nf < 4 || nr < 4 {
        return None;
    }
    let pf: Vec<(f64, f64)> = frame[..nf].iter().map(|s| (s.x, s.y)).collect();
    let pr: Vec<(f64, f64)> = reference[..nr].iter().map(|s| (s.x, s.y)).collect();
    let tf = triangles(&pf, o.knn, 8.0);
    let mut tr = triangles(&pr, o.knn, 8.0);
    tr.sort_by(|a, b| a.inv[0].total_cmp(&b.inv[0]));
    let keys: Vec<f64> = tr.iter().map(|t| t.inv[0]).collect();
    let eps = 0.006;
    let mut votes = vec![0u32; nf * nr];
    for t in &tf {
        let lo = keys.partition_point(|&k| k < t.inv[0] - eps);
        for r in &tr[lo..] {
            if r.inv[0] > t.inv[0] + eps {
                break;
            }
            if (r.inv[1] - t.inv[1]).abs() < eps {
                for k in 0..3 {
                    votes[t.v[k] * nr + r.v[k]] += 1;
                }
            }
        }
    }
    let mut cand: Vec<(usize, usize, u32)> = Vec::new();
    for i in 0..nf {
        let row = &votes[i * nr..(i + 1) * nr];
        let mut best = (0usize, 0u32);
        let mut second = 0u32;
        for (j, &v) in row.iter().enumerate() {
            if v > best.1 {
                second = best.1;
                best = (j, v);
            } else if v > second {
                second = v;
            }
        }
        if best.1 >= 2 && best.1 > second {
            cand.push((i, best.0, best.1));
        }
    }
    if cand.len() < 3 {
        return None;
    }
    cand.sort_by(|a, b| b.2.cmp(&a.2));
    cand.truncate(40);

    // RANSAC over candidate pairs with similarity model. Mirrored as well: the triangle shapes
    // do not tell a mirrored frame from a straight one, and a frame stored upside down by its
    // software (row order) matched them but could only be placed rotated, wrongly (a Horsehead
    // turned over in a corner of the stack, Vaonis, 0.8.4)
    let mut best_t: Option<(Affine, usize)> = None;
    let flip = Affine { m: [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0] };
    for (a, b, mirror) in (0..cand.len()).flat_map(|a| (a + 1..cand.len()).flat_map(move |b| [(a, b, false), (a, b, true)])) {
        {
            let fl = |p: (f64, f64)| if mirror { (-p.0, p.1) } else { p };
            let Some(t) = similarity(fl(pf[cand[a].0]), fl(pf[cand[b].0]), pr[cand[a].1], pr[cand[b].1]) else {
                continue;
            };
            let t = if mirror { t.compose(&flip) } else { t };
            let s = t.scale();
            if s < o.scale_min * 0.97 || s > o.scale_max * 1.03 {
                continue;
            }
            let inl = cand
                .iter()
                .filter(|c| {
                    let (x, y) = t.apply(pf[c.0].0, pf[c.0].1);
                    (x - pr[c.1].0).powi(2) + (y - pr[c.1].1).powi(2) < o.tol * o.tol * 4.0
                })
                .count();
            if best_t.map_or(true, |bt| inl > bt.1) {
                best_t = Some((t, inl));
            }
        }
    }
    // the pairs behind a candidate can be a few pixels apart: the limits get tight only at the end
    let (mut t, inl) = best_t?;
    if inl < 3 {
        return None;
    }

    // Refinement using all stars
    let af: Vec<(f64, f64)> = frame.iter().map(|s| (s.x, s.y)).collect();
    let ar: Vec<(f64, f64)> = reference.iter().map(|s| (s.x, s.y)).collect();
    // nearest() searches the 3x3 cells around a point, so the cell must be at least as large as the
    // widest tolerance used (3 x tol in the first round)
    let grid = Grid::new(&ar, (3.0 * o.tol).max(8.0));
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (it, tol) in [3.0 * o.tol, 2.0 * o.tol, o.tol, o.tol].iter().enumerate() {
        pairs.clear();
        let mut used = vec![false; ar.len()];
        for (i, p) in af.iter().enumerate() {
            let (x, y) = t.apply(p.0, p.1);
            if let Some((j, _)) = grid.nearest(&ar, x, y, *tol) {
                if !used[j] {
                    used[j] = true;
                    pairs.push((i, j));
                }
            }
        }
        if pairs.len() < 3 {
            return None;
        }
        let pp: Vec<_> = pairs.iter().map(|&(i, j)| (af[i], ar[j])).collect();
        // first iterations: similarity-ish robust; later: full affine
        if let Some(nt) = fit_affine(&pp) {
            let s = nt.scale();
            if s >= o.scale_min && s <= o.scale_max {
                t = nt;
            } else if it == 3 {
                return None;
            }
        }
    }
    if pairs.len() < o.min_matches {
        return None;
    }
    // A camera's frames differ by a turn and a shift, never by a stretch, and by no more scale than
    // the caller expects. Pairs of unrelated star fields are "matched" about once in 5000 tries
    // (thousands of frames through ten anchors each make many tries), nearly always at 0.8 to 1.24
    // times the size: that put a tilted copy of a panel into a mosaic up to 0.8.7
    if t.axis_ratio() < 0.985 || !(o.scale_min..=o.scale_max).contains(&t.scale()) {
        if std::env::var("ALIGNDBG").is_ok() {
            eprintln!("ALIGNDBG rejected: scale {:.4}, axes {:.4}, {} pairs", t.scale(), t.axis_ratio(), pairs.len());
        }
        return None;
    }
    // The matches must clearly exceed chance: in a dense star field a wrong transform still finds
    // a few stars within `tol` of some star (a false match with 8 such pairs put a whole block of
    // a mosaic at -38 deg). Expected chance pairs = frame stars that land on the reference field x
    // reference star density x tolerance disc.
    {
        let bb = |v: &[(f64, f64)]| {
            v.iter().fold((f64::MAX, f64::MAX, f64::MIN, f64::MIN), |b, p| (b.0.min(p.0), b.1.min(p.1), b.2.max(p.0), b.3.max(p.1)))
        };
        let rb = bb(&ar);
        let area = ((rb.2 - rb.0) * (rb.3 - rb.1)).max(1.0);
        let on_ref = af
            .iter()
            .filter(|p| {
                let (x, y) = t.apply(p.0, p.1);
                x >= rb.0 && x <= rb.2 && y >= rb.1 && y <= rb.3
            })
            .count();
        // where detections crowd (knots of a bright nebula, a cluster) chance pairs are more frequent
        // than the average density says: counted with the frame moved by a few times the tolerance
        let mut moved = 0usize;
        for k in 0..12 {
            let (r, w) = (if k % 2 == 0 { 7.0 } else { 11.0 } * o.tol, k as f64 * std::f64::consts::PI / 6.0);
            moved += af
                .iter()
                .filter(|p| {
                    let (x, y) = t.apply(p.0, p.1);
                    grid.nearest(&ar, x + r * w.cos(), y + r * w.sin(), o.tol).is_some()
                })
                .count();
        }
        let chance = (on_ref as f64 * (ar.len() as f64 / area) * std::f64::consts::PI * o.tol * o.tol).max(moved as f64 / 12.0);
        // (true matches have at least 15 pairs even through cloud; false ones that pass every other
        // test have 8 to 10, with 0.3 to 1.2 expected by chance)
        if (pairs.len() as f64) < 8.0 * chance + 8.0 {
            if std::env::var("ALIGNDBG").is_ok() {
                eprintln!("ALIGNDBG rejected: {} pairs, chance {:.1} (stars on ref {on_ref})", pairs.len(), chance);
            }
            return None;
        }
    }
    Some(measure(frame, reference, t, &pairs))
}

/// The stars of a reference frame, ready for looking up the nearest one.
pub struct Lookup {
    ar: Vec<(f64, f64)>,
    grid: Grid,
}

impl Lookup {
    /// `tol`: the largest distance that will be asked for.
    pub fn new(reference: &[Star], tol: f64) -> Lookup {
        let ar: Vec<(f64, f64)> = reference.iter().map(|s| (s.x, s.y)).collect();
        Lookup { grid: Grid::new(&ar, tol.max(8.0)), ar }
    }
}

/// The pairs (frame star, reference star) of a placement that is known: nearest stars within `tol`.
pub fn pairs_at(frame: &[Star], reference: &Lookup, t: &Affine, tol: f64) -> Vec<(usize, usize)> {
    let Lookup { ar, grid } = reference;
    let mut used = vec![false; ar.len()];
    let mut pairs = Vec::new();
    for (i, s) in frame.iter().enumerate() {
        let (x, y) = t.apply(s.x, s.y);
        if let Some((j, _)) = grid.nearest(ar, x, y, tol) {
            if !used[j] {
                used[j] = true;
                pairs.push((i, j));
            }
        }
    }
    pairs
}

/// Residual and star brightness of `frame` against `reference` for the matched `pairs`.
pub fn measure(frame: &[Star], reference: &[Star], t: Affine, pairs: &[(usize, usize)]) -> AlignResult {
    let mut se = 0.0;
    let pk_f = frame.iter().map(|s| s.peak).fold(0f32, f32::max);
    let pk_r = reference.iter().map(|s| s.peak).fold(0f32, f32::max);
    let mut rs: Vec<(f64, f64, f32)> = Vec::with_capacity(pairs.len());
    for &(i, j) in pairs {
        let (x, y) = t.apply(frame[i].x, frame[i].y);
        se += (x - reference[j].x).powi(2) + (y - reference[j].y).powi(2);
        let (fs, rsr) = (&frame[i], &reference[j]);
        // skip saturated / near-saturated and very faint stars
        if rsr.flux > 0.0 && fs.peak < 0.6 * pk_f && rsr.peak < 0.6 * pk_r && rsr.snr >= 8.0 {
            rs.push((reference[j].x, reference[j].y, fs.flux / rsr.flux));
        }
    }
    let rms = (se / pairs.len() as f64).sqrt();
    let mut all: Vec<f32> = rs.iter().map(|r| r.2).collect();
    let flux_ratio = if all.len() < 3 { 1.0 } else { crate::cfa::median_of(&mut all) as f64 };
    let mut flux_local_min = flux_ratio;
    if rs.len() >= 40 {
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for r in &rs {
            x0 = x0.min(r.0);
            y0 = y0.min(r.1);
            x1 = x1.max(r.0);
            y1 = y1.max(r.1);
        }
        let g = 4usize;
        let mut cells: Vec<Vec<f32>> = vec![Vec::new(); g * g];
        for r in &rs {
            let cx = (((r.0 - x0) / (x1 - x0 + 1e-9)) * g as f64).min(g as f64 - 1.0) as usize;
            let cy = (((r.1 - y0) / (y1 - y0 + 1e-9)) * g as f64).min(g as f64 - 1.0) as usize;
            cells[cy * g + cx].push(r.2);
        }
        for c in cells.iter_mut() {
            if c.len() >= 8 {
                let m = crate::cfa::median_of(c) as f64;
                flux_local_min = flux_local_min.min(m);
            }
        }
    }
    AlignResult { t, n_match: pairs.len(), rms, flux_ratio, flux_local_min }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stars::Star;

    fn field(n: usize, seed: u64) -> Vec<Star> {
        let mut s = seed;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut v: Vec<Star> = (0..n)
            .map(|_| Star { x: r() * 2000.0, y: r() * 3000.0, flux: (r() * 100.0 + 1.0) as f32, fwhm: 3.0, ell: 1.1, peak: 1.0, snr: 50.0 })
            .collect();
        v.sort_by(|a, b| b.flux.total_cmp(&a.flux));
        v
    }

    #[test]
    fn unrelated_fields_do_not_align_at_the_cameras_scale() {
        // with the scale left open some of these fields "match"; at one camera's scale none may
        let tight = AlignOpts { scale_min: 0.985, scale_max: 1.015, ..Default::default() };
        let n = (0..400u64).filter(|&i| align(&field(400, 1000 + 2 * i), &field(400, 900_001 + 2 * i), &tight).is_some()).count();
        assert_eq!(n, 0);
        // a stretched copy is no frame of the same camera
        let rf = field(400, 7);
        let fr: Vec<Star> = rf.iter().map(|s| Star { x: s.x * 1.03, ..*s }).collect();
        assert!(align(&fr, &rf, &AlignOpts::default()).is_none());
    }

    #[test]
    fn aligns_mirrored_frame() {
        // a frame stored upside down (rows flipped) and turned a little: found, as a mirror
        let rf = field(400, 7);
        let (a, h) = (0.3f64.to_radians(), 3000.0);
        let fr: Vec<Star> = rf
            .iter()
            .map(|s| {
                let (x, y) = (s.x, h - s.y);
                Star { x: a.cos() * x - a.sin() * y + 12.0, y: a.sin() * x + a.cos() * y - 7.0, ..*s }
            })
            .collect();
        let r = align(&fr, &rf, &AlignOpts::default()).expect("aligned");
        assert!(r.n_match > 300, "{}", r.n_match);
        let m = &r.t.m;
        assert!(m[0] * m[4] - m[1] * m[3] < 0.0, "mirror expected: {m:?}");
        for s in fr.iter().zip(&rf).take(20) {
            let (x, y) = r.t.apply(s.0.x, s.0.y);
            assert!((x - s.1.x).hypot(y - s.1.y) < 0.05);
        }
    }
}
