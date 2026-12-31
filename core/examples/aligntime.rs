//! aligntime DIR N [CATDIR]: seconds for what follows the analysis with N copies of the frames of DIR
//! (alignment by the stars or on the catalogue, distortion, verdicts), and a hash of each result.
use fitstack_core::{distortion, pipeline::*, sky, wcs};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[2].parse().unwrap();
    let mut p: Vec<_> = std::fs::read_dir(&a[1]).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "fit" || e == "fits")).collect();
    p.sort();
    let one: Vec<Option<FrameInfo>> = p.par_iter().map(|p| analyze_frame(p, CfaChoice::Auto, 5.0).ok()).collect();
    let frames: Vec<Option<FrameInfo>> = (0..n).flat_map(|_| one.iter().cloned()).collect();
    let r = choose_reference(&frames).unwrap();
    let no = AtomicBool::new(false);
    let hash = |v: &mut dyn Iterator<Item = f64>| v.fold(0u64, |h, x| h.wrapping_mul(1099511628211) ^ x.to_bits());
    let t = std::time::Instant::now();
    let (al, sk) = if let Some(c) = a.get(3) {
        let cat: Vec<_> = sky::fields(&frames, sky::MARGINS[0]).iter().flat_map(|q| wcs::parse_stars(&std::fs::read_to_string(format!("{c}/{}", q.file_name())).unwrap(), 2026.9).unwrap()).collect();
        let s = sky::align_on(&frames, r, true, &sky::unique(cat), sky::MARGINS[0], &|_, _| {}, &no).unwrap();
        (s.aligns, Some(s.sky))
    } else {
        (align_used(&frames, None, r, true, &|_, _| {}, &no), None)
    };
    println!("{} frames: align {:.2}s hash {:016x}", frames.len(), t.elapsed().as_secs_f64(), hash(&mut al.iter().flatten().flat_map(|a| a.t.m)));
    let t = std::time::Instant::now();
    let al = match distortion::refine_on(&frames, &al, r, true, sk.as_ref(), &|_, _| {}) {
        Some(d) => {
            println!("distortion {:.2}s hash {:016x}", t.elapsed().as_secs_f64(), hash(&mut d.per_frame.iter().flatten().flat_map(|d| d.a.into_iter().chain(d.b))));
            d.aligns
        }
        None => al,
    };
    let t = std::time::Instant::now();
    let v = evaluate(&frames, &al, r, &Thresholds::default(), true);
    println!("verdicts {:.2}s hash {:016x}, {} pass", t.elapsed().as_secs_f64(), hash(&mut v.iter().flat_map(|v| [v.haze as f64, v.cloud as f64, v.star_ratio as f64])), v.iter().filter(|v| v.ok).count());
}
