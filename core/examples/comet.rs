//! comet test: comet <dir> <out>
use fitstack_core::pipeline::*;
use fitstack_core::{cfa, stretch};
use std::sync::atomic::AtomicBool;
fn save_png(path: &str, r: &StackResult) {
    let (d, dw, dh) = stretch::downsample(&r.data, r.w, r.h, r.planes, 1200);
    let stf = stretch::auto_stf(&d, dw * dh, r.planes, false, 0.2);
    let rgba = stretch::to_rgba8(&d, dw, dh, r.planes, &stf);
    let f = std::fs::File::create(path).unwrap();
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), dw as u32, dh as u32);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(&rgba).unwrap();
}
fn brightest(path: &std::path::Path) -> (f64, f64) {
    let (img, _) = load_raw(path, CfaChoice::Auto).unwrap();
    let (l, lw, lh) = cfa::bin2(&img.data, img.w, img.h);
    let mut best = (f32::MIN, 0, 0);
    for y in (8..lh - 8).step_by(2) { for x in (8..lw - 8).step_by(2) {
        let mut s = 0f32; for dy in -6i64..=6 { for dx in -6i64..=6 { s += l[(y as i64 + dy) as usize * lw + (x as i64 + dx) as usize]; } }
        if s > best.0 { best = (s, x, y); }
    }}
    (best.1 as f64 * 2.0 + 0.5 + 3.0, best.2 as f64 * 2.0 + 0.5 - 2.0) // deliberately off by a few px like a click
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut paths: Vec<_> = std::fs::read_dir(&a[1]).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().map(|e| e == "fit").unwrap_or(false)).collect();
    paths.sort();
    use rayon::prelude::*;
    let frames: Vec<Option<FrameInfo>> = paths.par_iter().map(|p| analyze_frame(p, CfaChoice::Auto, 5.0).ok()).collect();
    let r = choose_reference(&frames).unwrap();
    let al = align_all(&frames, r, false, &|_, _| {}, &AtomicBool::new(false));
    let n = frames.len();
    let mut pts = vec![];
    for &i in &[0usize, n - 1] {
        let f = frames[i].as_ref().unwrap();
        let g = brightest(&f.path);
        let p = refine_nucleus(&f.path, CfaChoice::Auto, g.0, g.1).expect("refine");
        let (xr, yr) = al[i].unwrap().t.apply(p.0, p.1);
        println!("mark frame {i}: click ({:.1},{:.1}) -> nucleus ({:.2},{:.2}) ref ({:.1},{:.1})", g.0, g.1, p.0, p.1, xr, yr);
        pts.push((frame_time(f).unwrap(), xr, yr));
    }
    let tr = CometTrack::fit(&pts).unwrap();
    println!("track v = ({:.4},{:.4}) px/s", tr.v.0, tr.v.1);
    let rf = frames[r].as_ref().unwrap();
    let tref = frame_time(rf).unwrap();
    let pref = tr.at(tref);
    let mk = |shift: bool| -> Vec<StackFrame> {
        (0..n).filter_map(|i| {
            let f = frames[i].as_ref()?; let a = al[i]?;
            let mut t = a.t;
            if shift { let p = tr.at(frame_time(f).unwrap()); t = fitstack_core::align::Affine::translate(pref.0 - p.0, pref.1 - p.1).compose(&t); }
            Some(StackFrame { path: f.path.clone(), cfa: f.cfa, t, chan_bg: f.chan_bg, gain: 1.0, weight: 1.0, level: [[0.0; 7]; 3], dist: None, w: f.w, h: f.h, group: 0, bgcorr: None, valid: f.valid, mask: if shift { None } else { let p = tr.at(frame_time(f).unwrap()); let q = a.t.inverse().apply(p.0, p.1); Some((q.0, q.1, 70.0)) } })
        }).collect()
    };
    let o = StackOpts { kappa: 2.5, sigma_clip: true, debayer: DebayerMode::Bilinear, mosaic: false, hot: vec![], ref_bg: rf.chan_bg, ref_w: rf.w, ref_h: rf.h, choice: CfaChoice::Auto, flatten_bg: false, low_memory: true, drizzle: false, gpu: std::env::var("GPU").is_ok(), canvas: None, live: None, cache: None };
    let c = AtomicBool::new(false);
    let s1 = stack(&mk(false), &o, &|_, _| {}, &c).unwrap();
    let s2 = stack(&mk(true), &o, &|_, _| {}, &c).unwrap();
    let mut ts: Vec<f64> = (0..n).filter_map(|i| frames[i].as_ref().and_then(frame_time)).collect();
    ts.sort_by(|a, b| a.total_cmp(b));
    let shifts: Vec<(f64, f64)> = ts.iter().map(|&t| { let p = tr.at(t); (pref.0 - p.0, pref.1 - p.1) }).collect();
    let s3 = comet_composite(&s1, &s2, &shifts);
    save_png(&format!("{}_stars.png", a[2]), &s1);
    save_png(&format!("{}_comet.png", a[2]), &s2);
    save_png(&format!("{}_both.png", a[2]), &s3);
}
