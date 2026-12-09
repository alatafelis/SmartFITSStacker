// render small-image difference (frame - ref) maps for given indices
use fitstack_core::pipeline::*;
use std::sync::atomic::AtomicBool;
fn main(){
    let a: Vec<String> = std::env::args().collect();
    let mut paths: Vec<_> = std::fs::read_dir(&a[1]).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().map(|e| e=="fit").unwrap_or(false)).collect();
    paths.sort();
    use rayon::prelude::*;
    let frames: Vec<Option<FrameInfo>> = paths.par_iter().map(|p| analyze_frame(p, CfaChoice::Auto, 5.0).ok()).collect();
    let r: usize = a[2].parse().unwrap();
    let al = align_all(&frames, r, false, &|_,_|{}, &AtomicBool::new(false));
    let g = frames[r].as_ref().unwrap();
    let idx: Vec<usize> = a[3].split(',').map(|s| s.parse().unwrap()).collect();
    let mut tiles = Vec::new();
    for &i in &idx {
        let f = frames[i].as_ref().unwrap();
        let m = al[r].unwrap().t.inverse().compose(&al[i].unwrap().t);
        let mut img = vec![0u8; f.sw*f.sh];
        for v in 1..f.sh-1 { for u in 1..f.sw-1 {
            let xf=(u as f64+0.5)*f.small_px-0.5; let yf=(v as f64+0.5)*f.small_px-0.5;
            let (xg,yg)=m.apply(xf,yf); let ug=((xg+0.5)/g.small_px-0.5).round() as isize; let vg=((yg+0.5)/g.small_px-0.5).round() as isize;
            if ug<0||vg<0||ug>=g.sw as isize||vg>=g.sh as isize {continue;}
            let d = f.lum_small[v*f.sw+u] - g.lum_small[vg as usize*g.sw+ug as usize];
            img[v*f.sw+u] = (128.0 + d / g.noise * 60.0).clamp(0.0,255.0) as u8;
        }}
        tiles.push((img,f.sw,f.sh));
    }
    let (w,h)=(tiles[0].1,tiles[0].2);
    let mut out=vec![0u8;(w+4)*tiles.len()*h];
    let ow=(w+4)*tiles.len();
    for (k,(img,_,_)) in tiles.iter().enumerate(){ for y in 0..h{ for x in 0..w{ out[y*ow+k*(w+4)+x]=img[y*w+x]; }}}
    let f=std::fs::File::create(&a[4]).unwrap();
    let mut e=png::Encoder::new(std::io::BufWriter::new(f),ow as u32,h as u32); e.set_color(png::ColorType::Grayscale); e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(&out).unwrap();
}
