use fitstack_core::pipeline::*;
fn main(){
    let p = std::env::args().nth(1).unwrap();
    let f = analyze_frame(std::path::Path::new(&p), CfaChoice::Auto, 5.0).unwrap();
    println!("bg {} noise {} n {}", f.bg, f.noise, f.n_stars);
    for s in f.stars.iter().take(15) { println!("{:8.2} {:8.2} flux {:.4} fwhm {:.2} ell {:.2} peak {:.4}", s.x, s.y, s.flux, s.fwhm, s.ell, s.peak); }
}
