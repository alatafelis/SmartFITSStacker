//! Plate solve a FITS file with a saved catalogue reply:
//! solve IN.fits CAT.tsv [RA DEC SCALE_arcsec] [OUT.fits]; "query" as CAT prints the VizieR path.
use fitstack_core::{fits, pipeline as p, wcs};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let img = fits::read_fits(std::path::Path::new(&a[1])).unwrap();
    let n = |i: usize| a.get(i).and_then(|s| s.parse::<f64>().ok());
    let c = match (n(3), n(4)) {
        (Some(r), Some(d)) => (r, d),
        _ => p::header_radec(&img.header).expect("RA/DEC"),
    };
    let sc = n(5).map(|s| s / 3600.0).or_else(|| p::header_scale_deg(&img.header)).expect("scale");
    let q = wcs::CatQuery::for_field(c, sc * (img.w as f64).hypot(img.h as f64) / 2.0, 0.7);
    if a[2] == "query" {
        println!("{}", q.vizier_path());
        return;
    }
    let cat = wcs::parse_stars(&std::fs::read_to_string(&a[2]).unwrap(), 2026.9).unwrap();
    let k = img.w * img.h;
    let cov: Vec<u16> = (0..k).map(|i| (img.data[i] != 0.0) as u16).collect();
    let res = p::StackResult { w: img.w, h: img.h, planes: img.planes, data: img.data, coverage: cov, n_frames: 1, canvas_to_ref: fitstack_core::align::Affine::identity() };
    let t = std::time::Instant::now();
    let st = wcs::stack_stars(&res).unwrap();
    let t1 = t.elapsed().as_secs_f64();
    println!("{} stars, catalogue {} (query {q:?})", st.len(), cat.len());
    match wcs::solve(&st, (res.w, res.h), c, sc, &cat) {
        Ok(s) => {
            println!("{}  up {:.2} deg, sip {}, detect {t1:.2}s solve {:.2}s", wcs::describe(&s, (res.w, res.h)), s.up_pa_deg(), s.sip.is_some(), t.elapsed().as_secs_f64() - t1);
            if let Some(o) = a.iter().skip(3).find(|s| s.ends_with(".fits")) {
                fits::write_fits_f32(std::path::Path::new(o), res.w, res.h, res.planes, &res.data, &s.cards()).unwrap();
            }
        }
        Err(e) => println!("FAILED {e}"),
    }
}
