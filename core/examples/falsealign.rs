//! How often unrelated star fields are aligned all the same, and what those transforms look like.
//! falsealign N [DIR...]: N random pairs, then all pairs between frames of different folders;
//! also the axis ratio and scale of the true alignments inside each folder.
use fitstack_core::{align::*, pipeline::{self as p, CfaChoice}, stars::Star};
use rayon::prelude::*;
fn axes(t: &Affine) -> (f64, f64) {
    let m = &t.m;
    let (a, b) = ((m[0] + m[4]).hypot(m[1] - m[3]), (m[0] - m[4]).hypot(m[1] + m[3]));
    (((a + b) / 2.0 * ((a - b).abs() / 2.0)).sqrt(), (a - b).abs() / (a + b))
}
fn field(seed: u64, n: usize) -> Vec<Star> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..9 {
        r();
    }
    let mut v: Vec<Star> = (0..n).map(|_| Star { x: r() * 2160.0, y: r() * 3840.0, flux: (r().max(1e-6)).powf(-0.8) as f32, fwhm: 3.0, ell: 1.1, peak: 1.0, snr: 50.0 }).collect();
    v.sort_by(|a, b| b.flux.total_cmp(&a.flux));
    v
}
fn show(label: &str, tried: usize, v: &[AlignResult]) {
    println!("{label}: {} of {tried} accepted", v.len());
    let mut a: Vec<(f64, f64, usize, f64, f64)> = v.iter().map(|r| (axes(&r.t).1, axes(&r.t).0, r.n_match, r.rms, r.t.rotation_deg())).collect();
    a.sort_by(|x, y| y.0.total_cmp(&x.0));
    for x in a.iter().take(4).chain(a.iter().rev().take(2)) {
        println!("    axes {:.4} scale {:.4} n {} rms {:.2} rot {:.1}", x.0, x.1, x.2, x.3, x.4);
    }
    let mut ns: Vec<usize> = a.iter().map(|x| x.2).collect();
    ns.sort();
    println!("    fewest pairs {:?}", &ns[..ns.len().min(8)]);
    for lim in [0.95, 0.97, 0.98, 0.99] {
        print!("  axes>{lim}: {}", a.iter().filter(|x| x.0 > lim && (x.1 - 1.0).abs() < 0.03).count());
    }
    println!();
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = a[0].parse().unwrap();
    let o = if std::env::var("OPEN").is_ok() { AlignOpts::default() } else { AlignOpts { scale_min: 0.985, scale_max: 1.015, ..Default::default() } };
    for stars in [200usize, 400, 600] {
        let v: Vec<AlignResult> = (0..n as u64).into_par_iter().filter_map(|i| align(&field(2 * i + 1, stars), &field(2 * i + 2 + (1 << 40), stars), &o)).collect();
        show(&format!("random {stars} stars"), n, &v);
    }
    let sets: Vec<Vec<p::FrameInfo>> = a[1..]
        .iter()
        .map(|d| {
            let f: Vec<_> = std::fs::read_dir(d).unwrap().flatten().map(|e| e.path()).filter(|q| p::is_fits_file(q)).collect();
            f.par_iter().filter_map(|q| p::analyze_frame(q, CfaChoice::Auto, 5.0).ok()).collect()
        })
        .collect();
    for (i, s) in sets.iter().enumerate() {
        let pairs: Vec<(usize, usize)> = (0..s.len()).flat_map(|x| (0..x).map(move |y| (x, y))).collect();
        let v: Vec<AlignResult> = pairs.par_iter().filter_map(|&(x, y)| align(&s[x].stars, &s[y].stars, &o)).collect();
        show(&format!("inside {}", a[i + 1]), pairs.len(), &v);
        for t in &sets[..i] {
            let v: Vec<AlignResult> = s.par_iter().flat_map_iter(|x| t.iter().filter_map(|y| align(&x.stars, &y.stars, &o)).collect::<Vec<_>>()).collect();
            show("  unrelated folders", s.len() * t.len(), &v);
        }
    }
}
