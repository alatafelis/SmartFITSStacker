//! skycheck DIR CATDIR(|"query") [mosaic]: frames placed by the catalogue against the placement by stars.
use fitstack_core::{pipeline::*, sky, wcs};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mosaic = a.iter().any(|s| s == "mosaic");
    let mut p: Vec<_> = std::fs::read_dir(&a[1]).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "fit" || e == "fits")).collect();
    p.sort();
    let frames: Vec<Option<FrameInfo>> = p.par_iter().map(|p| analyze_frame(p, CfaChoice::Auto, 5.0).ok()).collect();
    let q = sky::fields(&frames, sky::MARGINS[0]);
    if a[2] == "query" {
        for q in &q {
            println!("{}\t{}", q.file_name(), q.esa_path());
        }
        return;
    }
    let mut cat = Vec::new();
    for q in &q {
        cat.extend(wcs::parse_stars(&std::fs::read_to_string(format!("{}/{}", a[2], q.file_name())).unwrap(), 2026.9).unwrap());
    }
    let cat = sky::unique(cat);
    println!("{} fields, {} catalogue stars, {} frames", q.len(), cat.len(), frames.len());
    let r = choose_reference(&frames).unwrap();
    // FALSE=allsky.csv N: each frame's stars against N unrelated places of the sky
    if let Ok(v) = std::env::var("FALSE") {
        let (f, n) = v.split_once(' ').unwrap();
        let all = wcs::parse_stars(&std::fs::read_to_string(f).unwrap(), 2026.9).unwrap();
        let n: usize = n.parse().unwrap();
        let hits: usize = (0..n)
            .into_par_iter()
            .map(|k| {
                let ra = (k as f64 * 137.50776) % 360.0;
                let dec = (1.0 - 2.0 * (k as f64 + 0.5) / n as f64).asin().to_degrees();
                let near: Vec<_> = all.iter().filter(|s| ang_dist_deg((ra, dec), (s.ra, s.dec)) < 3.6).copied().collect();
                let moved: Vec<Option<FrameInfo>> = frames
                    .iter()
                    .flatten()
                    .filter(|f| ang_dist_deg((ra, dec), (f.ra.unwrap(), f.dec.unwrap())) > 10.0)
                    .map(|f| Some(FrameInfo { ra: Some(ra), dec: Some(dec), ..f.clone() }))
                    .collect();
                (0..moved.len()).filter(|&i| sky::place(&moved[i..i + 1], 0, &near, 0.5, &|_, _| {}, &AtomicBool::new(false)).is_ok()).count()
            })
            .sum();
        println!("FALSE: {hits} matches in {} trials", n * frames.len());
        return;
    }
    let no = AtomicBool::new(false);
    let t = std::time::Instant::now();
    let s = sky::align_on(&frames, r, mosaic, &cat, sky::MARGINS[0], &|_, _| {}, &no).unwrap();
    println!("placed {} of {} in {:.2}s; {}", s.solved.iter().filter(|&&x| x).count(), frames.len(), t.elapsed().as_secs_f64(), wcs::describe(&s.wcs, (frames[r].as_ref().unwrap().w, frames[r].as_ref().unwrap().h)));
    let t = std::time::Instant::now();
    let al = align_all(&frames, r, mosaic, &|_, _| {}, &no);
    println!("by stars: {} in {:.2}s", al.iter().flatten().count(), t.elapsed().as_secs_f64());
    for (i, f) in frames.iter().enumerate() {
        let Some(f) = f else { continue };
        let d = al[i].zip(s.aligns[i]).map(|(x, y)| {
            [(0.0, 0.0), (f.w as f64, 0.0), (0.0, f.h as f64), (f.w as f64, f.h as f64), (f.w as f64 / 2.0, f.h as f64 / 2.0)].map(|(u, v)| {
                let (p, q) = (x.t.apply(u, v), y.t.apply(u, v));
                (p.0 - q.0).hypot(p.1 - q.1)
            })
        });
        println!(
            "{i:3} {} stars {:4} n {:4} rms {:.2} | flux {:.3} by stars {:.3} | {}",
            f.name.rsplit('_').next().unwrap_or(""),
            f.stars.len(),
            s.aligns[i].map_or(0, |a| a.n_match),
            s.aligns[i].map_or(0.0, |a| a.rms),
            s.aligns[i].map_or(0.0, |a| a.flux_ratio),
            al[i].map_or(0.0, |a| a.flux_ratio),
            d.map_or("-".into(), |d| format!("corners {:.2} {:.2} {:.2} {:.2} centre {:.2} px", d[0], d[1], d[2], d[3], d[4]))
        );
    }
    // after the distortion correction: how well the same star of two frames comes together, and
    // how well the frames' stars sit on the catalogue (one affine for all: the reference's own error)
    let q = |name: &str, r: Option<fitstack_core::distortion::Refined>, al: &[Option<fitstack_core::align::AlignResult>]| {
        let (al, pf) = match r {
            Some(r) => (r.aligns, r.per_frame),
            None => (al.to_vec(), vec![None; al.len()]),
        };
        let map = |i: usize, x: f64, y: f64| {
            let (x, y) = pf[i].as_ref().map_or((x, y), |d| d.undistort(x, y));
            al[i].unwrap().t.apply(x, y)
        };
        let st: Vec<Vec<(f64, f64)>> = (0..frames.len())
            .map(|i| if al[i].is_none() { vec![] } else { frames[i].as_ref().unwrap().stars.iter().filter(|s| s.snr >= 12.0).take(400).map(|s| map(i, s.x, s.y)).collect() })
            .collect();
        let (mut e, mut per) = (Vec::new(), Vec::new());
        for a in 0..st.len() {
            for b in a + 1..st.len() {
                let mut v = Vec::new();
                for p in &st[a] {
                    let d = st[b].iter().map(|q| (p.0 - q.0).hypot(p.1 - q.1)).fold(9.0, f64::min);
                    if d < 4.0 {
                        v.push(d);
                    }
                }
                if v.len() >= 15 {
                    v.sort_by(|x, y| x.total_cmp(y));
                    per.push(v[v.len() / 2]);
                    e.extend(v);
                }
            }
        }
        e.sort_by(|x, y| x.total_cmp(y));
        per.sort_by(|x, y| x.total_cmp(y));
        // catalogue: pairs (mapped star, place), one affine taken out, by least squares in both axes
        let pts: Vec<((f64, f64), (f64, f64))> = (0..frames.len()).filter(|&i| al[i].is_some()).flat_map(|i| s.sky.pairs[i].iter().map(move |p| (i, *p))).map(|(i, (p, q))| (map(i, p.0, p.1), q)).collect();
        let mut keep = pts.clone();
        let mut c = Vec::new();
        for _ in 0..4 {
            let n = keep.len() as f64;
            let (mx, my) = keep.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 .0 / n, a.1 + p.0 .1 / n));
            let (mut m, mut bx, mut by) = ([0f64; 3], [0f64; 2], [0f64; 2]);
            let (ux, uy) = keep.iter().fold((0.0, 0.0), |a, p| (a.0 + p.1 .0 / n, a.1 + p.1 .1 / n));
            for (p, q) in &keep {
                let (x, y) = (p.0 - mx, p.1 - my);
                m[0] += x * x; m[1] += x * y; m[2] += y * y;
                bx[0] += x * (q.0 - ux); bx[1] += y * (q.0 - ux);
                by[0] += x * (q.1 - uy); by[1] += y * (q.1 - uy);
            }
            let det = m[0] * m[2] - m[1] * m[1];
            let s2 = |b: [f64; 2]| ((m[2] * b[0] - m[1] * b[1]) / det, (m[0] * b[1] - m[1] * b[0]) / det);
            let (a, b) = (s2(bx), s2(by));
            let r = |p: &((f64, f64), (f64, f64))| {
                let (x, y) = (p.0 .0 - mx, p.0 .1 - my);
                (a.0 * x + a.1 * y + ux - p.1 .0).hypot(b.0 * x + b.1 * y + uy - p.1 .1)
            };
            c = pts.iter().map(&r).collect::<Vec<f64>>();
            keep = pts.iter().copied().filter(|p| r(p) < 6.0).collect();
        }
        c.sort_by(|x, y| x.total_cmp(y));
        let at = |v: &Vec<f64>, f: f64| v.get(((v.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(0.0);
        println!(
            "{name:28} frame to frame: median {:.3} p90 {:.3}, worst pair {:.3} ({} pairs, {} stars) | on the catalogue: median {:.3} p90 {:.3} p99 {:.3}",
            at(&e, 0.5), at(&e, 0.9), at(&per, 1.0), per.len(), e.len(), at(&c, 0.5), at(&c, 0.9), at(&c, 0.99)
        );
    };
    use fitstack_core::distortion::{refine, refine_on};
    q("by stars, affine", None, &al);
    q("by stars + distortion", refine(&frames, &al, r, true, &|_, _| {}), &al);
    q("catalogue, affine", None, &s.aligns);
    q("catalogue + old refine", refine(&frames, &s.aligns, r, true, &|_, _| {}), &s.aligns);
    q("catalogue + distortion", refine_on(&frames, &s.aligns, r, true, Some(&s.sky), &|_, _| {}), &s.aligns);
}
