//! Align two frames directly: cargo run --release --example pair -- a.fit b.fit
use fitstack_core::align::{align, AlignOpts};
use fitstack_core::pipeline::{analyze_frame, CfaChoice};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let fa = analyze_frame(std::path::Path::new(&a[1]), CfaChoice::Auto, 5.0).unwrap();
    let fb = analyze_frame(std::path::Path::new(&a[2]), CfaChoice::Auto, 5.0).unwrap();
    println!("A {} stars {}  ra {:?} dec {:?}", fa.name, fa.stars.len(), fa.ra, fa.dec);
    println!("B {} stars {}  ra {:?} dec {:?}", fb.name, fb.stars.len(), fb.ra, fb.dec);
    match align(&fa.stars, &fb.stars, &AlignOpts::default()) {
        Some(r) => println!("A->B rot {:.2} t=({:.1},{:.1}) scale {:.4} n={} rms={:.2}", r.t.rotation_deg(), r.t.m[2], r.t.m[5], r.t.scale(), r.n_match, r.rms),
        None => println!("A->B no match"),
    }
}
