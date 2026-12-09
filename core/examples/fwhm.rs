use fitstack_core::{fits, stars};
fn main(){
    for p in std::env::args().skip(1) {
        let img = fits::read_fits(std::path::Path::new(&p)).unwrap();
        let (w,h)=(img.w,img.h); let n=w*h;
        let lum: Vec<f32> = (0..n).map(|i| (img.data[i]+img.data[n+i]+img.data[2*n+i])/3.0).collect();
        drop(img);
        let det = stars::detect_stars(&lum, w, h, 8.0, 200000);
        let pmax = det.stars.iter().map(|s| s.peak).fold(0f32, f32::max);
        let mut all=vec![]; let mut ell=vec![];
        for s in det.stars.iter().filter(|s| s.snr>30.0 && s.peak < 0.3*pmax) { all.push(s.fwhm); ell.push(s.ell); }
        all.sort_by(|a,b|a.partial_cmp(b).unwrap()); ell.sort_by(|a,b|a.partial_cmp(b).unwrap());
        let q=|v:&Vec<f32>,f:f32| v[((v.len()-1) as f32*f) as usize];
        let g=8; let mut grid=vec![Vec::<f32>::new(); g*g];
        for s in det.stars.iter().filter(|s| s.snr>30.0 && s.peak < 0.3*pmax) { let gx=((s.x/w as f64)*g as f64) as usize; let gy=((s.y/h as f64)*g as f64) as usize; grid[gy.min(g-1)*g+gx.min(g-1)].push(s.fwhm); }
        for gy in 0..g { let line: Vec<String> = (0..g).map(|gx| { let mut v=grid[gy*g+gx].clone(); if v.len()<10 {"  -  ".into()} else { v.sort_by(|a,b|a.partial_cmp(b).unwrap()); format!("{:5.2}", v[v.len()/2]) } }).collect(); println!("  {}", line.join(" ")); }
        println!("{p}: n {} fwhm med {:.3} p90 {:.3} | ell med {:.3} p90 {:.3}", all.len(), q(&all,0.5), q(&all,0.9), q(&ell,0.5), q(&ell,0.9));
    }
}
