//! skytime DIR CATDIR N: time to place N copies of the frames of DIR on the catalogue, and a hash of the result.
use fitstack_core::{pipeline::*, sky, wcs};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[3].parse().unwrap();
    let mut p: Vec<_> = std::fs::read_dir(&a[1]).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "fit" || e == "fits")).collect();
    p.sort();
    let one: Vec<Option<FrameInfo>> = p.par_iter().map(|p| analyze_frame(p, CfaChoice::Auto, 5.0).ok()).collect();
    let frames: Vec<Option<FrameInfo>> = (0..n).flat_map(|_| one.iter().cloned()).collect();
    let cat: Vec<_> = sky::fields(&frames, sky::MARGINS[0]).iter().flat_map(|q| wcs::parse_stars(&std::fs::read_to_string(format!("{}/{}", a[2], q.file_name())).unwrap(), 2026.9).unwrap()).collect();
    let cat = sky::unique(cat);
    let r = choose_reference(&frames).unwrap();
    let t = std::time::Instant::now();
    let s = sky::place(&frames, r, &cat, sky::MARGINS[0], &|_, _| {}, &AtomicBool::new(false)).unwrap();
    let dt = t.elapsed().as_secs_f64();
    let mut h = 0u64;
    for x in s.aligns.iter().flatten() {
        for v in x.t.m.iter().chain([&x.rms, &x.flux_ratio]) {
            h = h.wrapping_mul(1099511628211) ^ v.to_bits();
        }
    }
    println!("{} frames, {} catalogue stars: {dt:.2}s = {:.1} ms per frame and core; placed {}; hash {h:016x}", frames.len(), cat.len(), dt * 1000.0 * rayon::current_num_threads() as f64 / frames.len() as f64, s.aligns.iter().flatten().count());
}
