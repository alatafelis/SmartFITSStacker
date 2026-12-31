//! Strictness comparison without the GUI: cmp <dir> <outprefix> [mosaic] [super]
//! Stacks the frames of "all" and the four presets on one region (read once) and prints the three
//! axes and the recommendation. REGION=x0,y0,side overrides the automatic region.
//! Writes <out>_cmp.png (the five crops side by side, one common stretch).
use fitstack_core::compare;
use fitstack_core::pipeline::*;
use fitstack_core::stretch;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

static REF_EXP: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
fn gain_of(f: &FrameInfo, v: &Verdict) -> f32 {
    let e = (*REF_EXP.get().unwrap_or(&f.exptime) / f.exptime) as f32;
    let fr = if v.filter_ratio > 0.0 { v.filter_ratio } else { 1.0 };
    let tr = (v.transparency * fr).max(0.01);
    if f.n_sub > 1 || v.filter_ratio > 0.0 { (e / tr).clamp(0.02, 50.0) } else { e * (1.0 / tr).clamp(0.5, 2.0) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, out) = (&a[1], &a[2]);
    let mosaic = a.iter().any(|s| s == "mosaic");
    let sp = a.iter().any(|s| s == "super");
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|e| e == "fit" || e == "fits").unwrap_or(false))
        .collect();
    paths.sort();
    use rayon::prelude::*;
    let t0 = Instant::now();
    let frames: Vec<Option<FrameInfo>> = paths.par_iter().map(|p| analyze_frame(p, CfaChoice::Auto, 5.0).ok()).collect();
    let subs: Vec<Option<FrameInfo>> = frames.iter().map(|f| f.clone().filter(|i| i.n_sub == 1)).collect();
    let r = if subs.iter().any(|f| f.is_some()) { choose_reference(&subs).unwrap() } else { choose_reference(&frames).unwrap() };
    let cancel = AtomicBool::new(false);
    let mut al = align_all(&frames, r, mosaic, &|_, _| {}, &cancel);
    let mut per_dist = Vec::new();
    if let Some(rf) = fitstack_core::distortion::refine(&frames, &al, r, true, &|_, _| {}) {
        al = rf.aligns;
        per_dist = rf.per_frame;
    }
    eprintln!("analyze+align {:.1}s, {} files", t0.elapsed().as_secs_f64(), frames.len());
    let rf = frames[r].as_ref().unwrap();
    let _ = REF_EXP.set(rf.exptime);
    let o = StackOpts {
        kappa: 3.0,
        sigma_clip: true,
        debayer: if sp { DebayerMode::SuperPixel } else { DebayerMode::Bilinear },
        mosaic,
        hot: Vec::new(),
        ref_bg: rf.chan_bg,
        ref_w: rf.w,
        ref_h: rf.h,
        choice: CfaChoice::Auto,
        flatten_bg: false,
        low_memory: true,
        drizzle: false,
        gpu: false,
        canvas: None,
        live: None,
        cache: None,
    };
    // the five choices: all, then the presets from low to very strict
    let names = ["all", "low", "standard", "strict", "very strict"];
    let variants: Vec<Vec<usize>> = (0..5)
        .map(|k| {
            let th = if k == 0 { Thresholds::default() } else { Thresholds::preset(k - 1) };
            let v = evaluate(&frames, &al, r, &th, mosaic);
            (0..frames.len()).filter(|&i| al[i].is_some() && frames[i].is_some() && (k == 0 || v[i].ok)).collect()
        })
        .collect();
    let verdicts: Vec<Vec<Verdict>> = (0..5).map(|k| evaluate(&frames, &al, r, &if k == 0 { Thresholds::default() } else { Thresholds::preset(k - 1) }, mosaic)).collect();
    let build = |k: usize| -> Vec<StackFrame> {
        let v = &verdicts[k];
        let idx = &variants[k];
        let mut sf: Vec<StackFrame> = idx
            .iter()
            .map(|&i| {
                let f = frames[i].as_ref().unwrap();
                let g = gain_of(f, &v[i]);
                StackFrame {
                    path: f.path.clone(),
                    cfa: f.cfa,
                    t: al[i].unwrap().t,
                    chan_bg: f.chan_bg,
                    gain: g,
                    w: f.w,
                    h: f.h,
                    planes: f.planes,
                    group: v[i].group,
                    weight: ((rf.noise / (f.noise * g).max(1e-9)).powi(2)).clamp(0.02, 500.0),
                    level: [[0.0; 7]; 3],
                    dist: per_dist.get(i).cloned().flatten(),
                    mask: None,
                    bgcorr: None,
                    valid: f.valid,
                }
            })
            .collect();
        let items: Vec<LevelInput> = idx.iter().zip(&sf).map(|(&i, s)| LevelInput { info: frames[i].as_ref().unwrap(), t: s.t, gain: s.gain }).collect();
        if mosaic {
            let anchor = idx.iter().position(|&i| i == r).unwrap_or(0);
            for (s, l) in sf.iter_mut().zip(solve_levels(&items, anchor, &|_, _| {}, &|| false)) {
                s.level = l;
            }
        }
        let lvs: Vec<[[f32; 7]; 3]> = sf.iter().map(|f| f.level).collect();
        let wts: Vec<f32> = sf.iter().map(|f| f.weight).collect();
        for (s, c) in sf.iter_mut().zip(local_normalize(&items, &lvs, &wts, &|_, _| {})) {
            s.bgcorr = c.map(std::sync::Arc::new);
        }
        sf
    };
    let sets: Vec<Vec<StackFrame>> = (0..5).map(build).collect();
    // region
    let s = if sp { 2.0 } else { 1.0 };
    let rect = match std::env::var("REGION").ok() {
        Some(q) => {
            let q: Vec<f64> = q.split(',').map(|x| x.parse().unwrap()).collect();
            (q[0], q[1], q[2] as usize)
        }
        None => {
            let (x0, y0) = compare::auto_region(rf, compare::REGION);
            let c = (x0 + compare::REGION as f64 / 2.0, y0 + compare::REGION as f64 / 2.0);
            let side = compare::choose_side(&sets[0], c.0, c.1, s, 3 << 30).unwrap_or(256);
            (c.0 - side as f64 / 2.0, c.1 - side as f64 / 2.0, side)
        }
    };
    eprintln!("region {:.0},{:.0} side {}", rect.0, rect.1, rect.2);
    let (cw, ch, c2r) = compare::region_canvas(rect, s);
    let mut o = StackOpts { canvas: Some((cw, ch, c2r)), ..o };
    let t = Instant::now();
    let (cache, lowc) = compare::build_cache(&sets[0], &o, cw, ch, c2r, compare::LOW, &|_, _| {}, &cancel).unwrap();
    eprintln!("cache {} frames {:.0} MB + low {:.0} MB {:.1}s", cache.len(), cache.bytes() as f64 / 1e6, lowc.bytes() as f64 / 1e6, t.elapsed().as_secs_f64());
    o.cache = Some(std::sync::Arc::new(cache));
    let lowc = std::sync::Arc::new(lowc);
    // whole field shrunk: each choice, and the reference frame alone (object mask)
    let t = Instant::now();
    let (lw, lh, lc2r) = compare::low_canvas(&sets[0], &o, compare::LOW);
    let lo = StackOpts { canvas: Some((lw, lh, lc2r)), cache: Some(lowc.clone()), ..o.clone() };
    let low_stack = |sf: &[StackFrame]| -> Option<StackResult> {
        if sf.is_empty() {
            return None;
        }
        let lf = compare::low_frames(sf, compare::LOW);
        stack(&lf, &lo, &|_, _| {}, &cancel).ok()
    };
    let lows: Vec<Option<StackResult>> = sets.iter().map(|sf| low_stack(sf)).collect();
    let refonly = low_stack(&sets[0].iter().filter(|f| f.path == rf.path).cloned().collect::<Vec<_>>());
    let lref: Vec<Option<&StackResult>> = lows.iter().map(|r| r.as_ref()).collect();
    let uneven = compare::unevenness(&lref, refonly.as_ref());
    eprintln!("low stacks {lw}x{lh} {:.1}s, unevenness {:?}", t.elapsed().as_secs_f64(), uneven);
    for (k, r) in lows.iter().enumerate() {
        if let Some(r) = r {
            let stf = stretch::auto_stf(&r.data, r.w * r.h, r.planes, false, 0.2);
            let rgba = stretch::to_rgba8(&r.data, r.w, r.h, r.planes, &stf);
            let f = std::fs::File::create(format!("{out}_low{k}.png")).unwrap();
            let mut e = png::Encoder::new(std::io::BufWriter::new(f), r.w as u32, r.h as u32);
            e.set_color(png::ColorType::Rgba);
            e.set_depth(png::BitDepth::Eight);
            e.write_header().unwrap().write_image_data(&rgba).unwrap();
        }
    }
    let t = Instant::now();
    let filt_of = |p: &std::path::Path| frames.iter().flatten().find(|f| f.path == p).and_then(|f| f.filter.clone());
    let results: Vec<Option<StackResult>> = sets
        .iter()
        .enumerate()
        .map(|(k, sf)| {
            if sf.is_empty() {
                return None;
            }
            // same frames as a less strict choice: the same result
            if let Some(j) = (0..k).find(|&j| variants[j] == variants[k]) {
                eprintln!("{} = {}", names[k], names[j]);
            }
            let mut fl: Vec<Option<String>> = sf.iter().map(|f| filt_of(&f.path)).collect();
            fl.sort();
            fl.dedup();
            let mut r = if fl.len() > 1 {
                let rfilt = rf.filter.clone();
                let sub = |key: &Option<String>| {
                    let fs: Vec<StackFrame> = sf.iter().filter(|f| &filt_of(&f.path) == key).cloned().collect();
                    let w: f32 = fs.iter().map(|f| f.weight).sum();
                    (stack(&fs, &o, &|_, _| {}, &cancel).unwrap(), w)
                };
                let (p, wp) = sub(&rfilt);
                let others = fl.iter().filter(|k| **k != rfilt).map(sub).collect();
                merge_filter_stacks(p, wp, others)
            } else {
                stack(sf, &o, &|_, _| {}, &cancel).unwrap()
            };
            neutralize_background(&mut r);
            Some(r)
        })
        .collect();
    eprintln!("5 stacks {:.1}s", t.elapsed().as_secs_f64());
    let base = (0..5).max_by_key(|&k| results[k].as_ref().map(|r| r.n_frames).unwrap_or(0)).unwrap();
    let refs: Vec<Option<&StackResult>> = results.iter().map(|r| r.as_ref()).collect();
    let m = compare::measure_all(&refs, base);
    let rec = compare::recommend(&m);
    let col = |f: &dyn Fn(&compare::Metrics) -> Option<f32>| -> Vec<Option<f32>> { m.iter().map(|x| x.and_then(|x| f(&x))).collect() };
    let bs = compare::best(&col(&|x| Some(x.snr)), true);
    let bf = compare::best(&col(&|x| x.fwhm), false);
    let bc = compare::best(&col(&|x| Some(x.signal)), true);
    println!("{:<12} {:>6} {:>10} {:>10} {:>8} {:>8} {:>6}", "choice", "frames", "signal", "noise", "snr", "fwhm", "stars");
    for k in 0..5 {
        let n = variants[k].len();
        match m[k] {
            Some(x) => println!(
                "{:<12} {:>6} {:>10.3e}{} {:>10.3e} {:>8.2}{} {:>8}{} {:>6}{}",
                names[k],
                n,
                x.signal,
                if bc == Some(k) { "*" } else { " " },
                x.noise,
                x.snr,
                if bs == Some(k) { "*" } else { " " },
                x.fwhm.map(|f| format!("{f:.3}")).unwrap_or("-".into()),
                if bf == Some(k) { "*" } else { " " },
                x.n_stars,
                if rec == Some(k) { "  <- recommended" } else { "" }
            ),
            None => println!("{:<12} {:>6} -", names[k], n),
        }
    }
    // the five crops, one stretch (from the base)
    if let Some(b) = &results[base] {
        let stf = stretch::auto_stf(&b.data, b.w * b.h, b.planes, false, 0.2);
        let (w, h) = (b.w, b.h);
        let gap = 8;
        let tw = 5 * w + 4 * gap;
        let mut img = vec![40u8; tw * h * 4];
        for (k, r) in results.iter().enumerate() {
            let Some(r) = r else { continue };
            let rgba = stretch::to_rgba8(&r.data, r.w, r.h, r.planes, &stf);
            for y in 0..h {
                let d = (y * tw + k * (w + gap)) * 4;
                img[d..d + w * 4].copy_from_slice(&rgba[y * w * 4..(y + 1) * w * 4]);
            }
        }
        let f = std::fs::File::create(format!("{out}_cmp.png")).unwrap();
        let mut e = png::Encoder::new(std::io::BufWriter::new(f), tw as u32, h as u32);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.write_header().unwrap().write_image_data(&img).unwrap();
    }
}
