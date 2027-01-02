//! Headless pipeline run: run <dir> <outprefix> [mosaic] [super]
use fitstack_core::pipeline::*;
use fitstack_core::{fits, stretch};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn save_png(path: &str, data: &[f32], w: usize, h: usize, planes: usize) {
    let (d, dw, dh) = stretch::downsample(data, w, h, planes, 1200);
    let stf = stretch::auto_stf(&d, dw * dh, planes, false, 0.2);
    let rgba = stretch::to_rgba8(&d, dw, dh, planes, &stf);
    let f = std::fs::File::create(path).unwrap();
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), dw as u32, dh as u32);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(&rgba).unwrap();
}

fn main() {
    fitstack_core::gpu::set_log_file(std::path::Path::new("/tmp/gpu.log"));
    // LVGPU: the background level solve on the GPU (as the app with the GPU on)
    fitstack_core::gpu::set_wanted(std::env::var_os("LVGPU").is_some());
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[1];
    let out = &a[2];
    let mosaic = a.iter().any(|s| s == "mosaic");
    let sp = a.iter().any(|s| s == "super");
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|e| e == "fit" || e == "fits").unwrap_or(false))
        .collect();
    paths.sort();
    let t0 = Instant::now();
    use rayon::prelude::*;
    let frames: Vec<Option<FrameInfo>> = paths
        .par_iter()
        .map(|p| analyze_frame(p, CfaChoice::Auto, 5.0).map_err(|e| eprintln!("{e}")).ok())
        .collect();
    eprintln!("analyze {:.2}s", t0.elapsed().as_secs_f64());
    // USE=text: only frames whose name holds it are used (the rest stay in the folder, excluded),
    // as the app with nights switched off
    let used: Option<Vec<bool>> = std::env::var("USE").ok().map(|u| paths.iter().map(|p| p.to_string_lossy().contains(&u)).collect());
    let all_frames = frames.clone();
    let frames: Vec<Option<FrameInfo>> = match &used {
        Some(u) => frames.into_iter().zip(u).map(|(f, &k)| f.filter(|_| k)).collect(),
        None => frames,
    };
    let has_sub = frames.iter().flatten().any(|i| i.n_sub == 1);
    let r = if let Ok(rn) = std::env::var("REF") { frames.iter().position(|f| f.as_ref().map(|i| i.name.contains(&rn)).unwrap_or(false)).unwrap() } else if has_sub {
        let subs_only: Vec<Option<fitstack_core::pipeline::FrameInfo>> = frames.iter().map(|f| f.clone().filter(|i| i.n_sub == 1)).collect();
        choose_reference(&subs_only).unwrap()
    } else {
        choose_reference(&frames).unwrap()
    };
    eprintln!("ref = {} ({})", r, frames[r].as_ref().unwrap().name);
    let cancel = AtomicBool::new(false);
    let t0 = Instant::now();
    // SKYCAT=dir: aligned on the star catalogue (files as skycheck query names them)
    let skyp = std::env::var("SKYCAT").ok().map(|d| {
        use fitstack_core::{sky, wcs};
        let cat: Vec<_> = sky::fields(&frames, sky::MARGINS[0])
            .iter()
            .flat_map(|q| wcs::parse_stars(&std::fs::read_to_string(format!("{d}/{}", q.file_name())).unwrap(), 2026.9).unwrap())
            .collect();
        sky::align_on(&frames, r, mosaic, &sky::unique(cat), sky::MARGINS[0], &|_, _| {}, &cancel).unwrap()
    });
    let al = if let Some(s) = &skyp { s.aligns.clone() } else { match &used {
        // OLDALL: as before 0.8.5 (reference from all frames, all chained and adjusted together)
        Some(_) if std::env::var("OLDALL").is_ok() => {
            let r0 = choose_reference(&all_frames).unwrap();
            let mut a = align_all(&all_frames, r0, mosaic, &|_, _| {}, &cancel);
            // onto the used reference's canvas, as the comparison wants the same geometry
            let back = a[r].unwrap().t.inverse();
            for x in a.iter_mut().flatten() {
                x.t = back.compose(&x.t);
            }
            eprintln!("OLDALL ref {} ({})", r0, all_frames[r0].as_ref().unwrap().name);
            a
        }
        Some(u) => align_used(&all_frames, Some(u), r, mosaic, &|_, _| {}, &cancel),
        None => align_all(&frames, r, mosaic, &|_, _| {}, &cancel),
    } };
    eprintln!("aligned {} of {}", al.iter().filter(|a| a.is_some()).count(), al.len());
    let mut frames = frames;
    let mut al = al;
    for (i, nf, a) in mirrored_cfa_fix(&frames, &al, r, CfaChoice::Auto, 5.0) {
        eprintln!("mirrored {}: {} -> {}", nf.name, frames[i].as_ref().and_then(|f| f.cfa).map(|c| c.name()).unwrap_or("-"), nf.cfa.map(|c| c.name()).unwrap_or("-"));
        frames[i] = Some(nf);
        al[i] = a;
    }
    // FAKE=i,j,..: put these frames turned 180 degrees and shifted (a false match), then the check
    if let Ok(q) = std::env::var("FAKE") {
        let mut al2 = al.clone();
        for i in q.split(',').map(|x| x.parse::<usize>().unwrap()) {
            let f = frames[i].as_ref().unwrap();
            let (cx, cy) = (f.w as f64 * 0.8, f.h as f64 * 0.75);
            // rotate 180 about (cx, cy) after the true placement
            let rot = if let Ok(d) = std::env::var("FAKEROT") {
                // turned by d degrees about a common point (a group placed by one false match)
                let a: f64 = d.parse::<f64>().unwrap().to_radians();
                let (px, py) = (f.w as f64 * 0.5, f.h as f64 * 0.2);
                fitstack_core::align::Affine::translate(px, py)
                    .compose(&fitstack_core::align::Affine { m: [a.cos(), -a.sin(), 0.0, a.sin(), a.cos(), 0.0] })
                    .compose(&fitstack_core::align::Affine::translate(-px, -py))
            } else if std::env::var("FAKEFAR").is_ok() {
                // far off, where no frame is
                fitstack_core::align::Affine { m: [-1.0, 0.0, 2.0 * cx + 4.0 * f.w as f64, 0.0, -1.0, 2.0 * cy] }
            } else {
                fitstack_core::align::Affine { m: [-1.0, 0.0, 2.0 * cx, 0.0, -1.0, 2.0 * cy] }
            };
            if let Some(a) = al2[i].as_mut() {
                a.t = rot.compose(&a.t);
            }
        }
        // JIT=dx: the others of the list's second half put dx px off (a legit but imperfect placement)
        if let Ok(j) = std::env::var("JIT") {
            let dx: f64 = j.parse().unwrap();
            for (k, a) in al2.iter_mut().enumerate() {
                if k % 2 == 0 && k != r {
                    if let Some(a) = a.as_mut() {
                        a.t = fitstack_core::align::Affine::translate(dx, -dx * 0.5).compose(&a.t);
                    }
                }
            }
        }
        let orig = al.clone();
        let mut al3 = al2.clone();
        eprintln!("FAKE turned (before the cross-check): {:?} mount {:?}", fitstack_core::pipeline::rotation_outliers(&frames, &al2, r), fitstack_core::pipeline::mount_rotation_outliers(&frames, &al2, r));
        let bad = verify_alignments(&frames, &mut al2, r);
        eprintln!("FAKE dropped {bad:?}");
        // and placed again through the good frames: back where they belong?
        fitstack_core::pipeline::check_and_replace(&frames, &mut al3, r, &|_, _| {}, &cancel);
        for i in 0..al3.len() {
            if let (Some(a), Some(o)) = (al3[i], orig[i]) {
                let f = frames[i].as_ref().unwrap();
                let (p, q) = (a.t.apply(f.w as f64 / 2.0, f.h as f64 / 2.0), o.t.apply(f.w as f64 / 2.0, f.h as f64 / 2.0));
                let d = (p.0 - q.0).hypot(p.1 - q.1);
                if d > 1.0 {
                    eprintln!("FAKE {i}: {d:.1} px from its true place");
                }
            } else if orig[i].is_some() {
                eprintln!("FAKE {i}: not placed");
            }
        }
    }
    // the excluded frames are aligned too (the app shows them), but take no further part here
    let al: Vec<_> = al.into_iter().zip(&frames).map(|(a, f)| a.filter(|_| f.is_some())).collect();
    eprintln!("align {:.2}s", t0.elapsed().as_secs_f64());
    let mut al = al;
    let mut per_dist: Vec<Option<std::sync::Arc<fitstack_core::distortion::Distortion>>> = Vec::new();
    if std::env::var("NODIST").is_err() {
        let t0 = Instant::now();
        let pfm = std::env::var("SHAREDONLY").is_err();
        if let Some(rf) = fitstack_core::distortion::refine_on(&frames, &al, r, pfm, skyp.as_ref().map(|s| &s.sky), &|_, _| {}) {
            let d = &rf.shared;
            eprintln!("distortion: rms {:.3} -> {:.3} px, max shift {:.2} px, {:.2}s", d.rms_before, d.rms_after, d.max_shift, t0.elapsed().as_secs_f64());
            al = rf.aligns;
            per_dist = rf.per_frame;
        }
    }
    let v = evaluate(&frames, &al, r, &std::env::var("PRESET").ok().and_then(|p| p.parse().ok()).map(Thresholds::preset).unwrap_or_default(), mosaic);
    // CHECKPOS: frame centres on the reference with the pointing from the header (independent check)
    if std::env::var("CHECKPOS").is_ok() {
        for (i, f) in frames.iter().enumerate() {
            let (Some(f), Some(a)) = (f.as_ref(), al[i]) else { continue };
            let (cx, cy) = a.t.apply(f.w as f64 / 2.0, f.h as f64 / 2.0);
            println!("POS {i} {} {cx:.1} {cy:.1} {} {} {:.3} {}", f.name.rsplit('_').next().unwrap_or(""), f.ra.unwrap_or(f64::NAN), f.dec.unwrap_or(f64::NAN), a.t.rotation_deg(), v[i].ok);
        }
    }
    // DIAG=cx,cy,rad (canvas px): per accepted frame covering that point, the median offset of its
    // stars against the same stars in the other covering frames (finds misregistered frames)
    if let Ok(q) = std::env::var("DIAG") {
        let q: Vec<f64> = q.split(',').map(|x| x.parse().unwrap()).collect();
        let ok: Vec<usize> = (0..frames.len()).filter(|&i| v[i].ok && al[i].is_some()).collect();
        let map = |i: usize, x: f64, y: f64| {
            let (ux, uy) = match per_dist.get(i).cloned().flatten() { Some(d) => d.undistort(x, y), None => (x, y) };
            al[i].unwrap().t.apply(ux, uy)
        };
        let (mut x0, mut y0) = (f64::MAX, f64::MAX);
        for &i in &ok {
            let f = frames[i].as_ref().unwrap();
            for (x, y) in [(0.0, 0.0), (f.w as f64, 0.0), (0.0, f.h as f64), (f.w as f64, f.h as f64)] {
                let (a, b) = map(i, x, y);
                x0 = x0.min(a);
                y0 = y0.min(b);
            }
        }
        let (px, py, rad) = (q[0] + x0, q[1] + y0, q[2]);
        let mut sets: Vec<(usize, Vec<(f64, f64)>)> = Vec::new();
        for &i in &ok {
            let f = frames[i].as_ref().unwrap();
            let st: Vec<(f64, f64)> = f.stars.iter().filter(|s| s.snr >= 8.0).map(|s| map(i, s.x, s.y)).filter(|&(a, b)| (a - px).abs() < rad && (b - py).abs() < rad).collect();
            if st.len() >= 15 {
                sets.push((i, st));
            }
        }
        eprintln!("DIAG point ref ({px:.0},{py:.0}) frames {}", sets.len());
        let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); if v.is_empty() { f64::NAN } else { v[v.len() / 2] } };
        for (k, (i, a)) in sets.iter().enumerate() {
            let mut dxs = Vec::new();
            let mut dys = Vec::new();
            for (m, (_, b)) in sets.iter().enumerate() {
                if m == k { continue; }
                let mut ox = Vec::new();
                let mut oy = Vec::new();
                for &(x, y) in a.iter().take(80) {
                    let mut best = (25.0f64, 0.0, 0.0);
                    for &(u, w) in b.iter() {
                        let d = (u - x).hypot(w - y);
                        if d < best.0 { best = (d, x - u, y - w); }
                    }
                    if best.0 < 25.0 { ox.push(best.1); oy.push(best.2); }
                }
                if ox.len() >= 8 { dxs.push(med(ox)); dys.push(med(oy)); }
            }
            let f = frames[*i].as_ref().unwrap();
            eprintln!("DIAG {:3} {} g{} n={} vs {} frames: dx {:+.2} dy {:+.2}  rot {:.2} rms {:.2}", i, f.name.rsplit('_').next().unwrap_or(""), v[*i].group, a.len(), dxs.len(), med(dxs.clone()), med(dys.clone()), al[*i].unwrap().t.rotation_deg(), al[*i].unwrap().rms);
        }
        return;
    }
    for (i, f) in frames.iter().enumerate() {
        let Some(f) = f.as_ref() else { continue };
        let (rot, tx, ty, nm, rms) = al[i].map(|a| (a.t.rotation_deg(), a.t.m[2], a.t.m[5], a.n_match, a.rms)).unwrap_or_default();
        println!(
            "fx={:.2} fr={:.3} {:2} stars={:4} fwhm={:.2} ell={:.2} bg={:.4} | rot={:6.2} t=({:7.1},{:7.1}) n={:3} rms={:.2} | g{} sr={:.2} fr={:.2} tr={:.2} ltr={:.2} cl={:.2} hz={:.2} bgr={:5.1} nz={:.2} {} {:?}",
            al[i].map(|a| a.flux_ratio).unwrap_or(0.0), v[i].filter_ratio, i, f.n_stars, f.fwhm, f.ell, f.bg, rot, tx, ty, nm, rms, v[i].group, v[i].star_ratio, v[i].fwhm_ratio,
            v[i].transparency, v[i].local_tr, v[i].cloud, v[i].haze, v[i].bg_rise, v[i].noise_ratio, if v[i].ok { "OK" } else { "NG" },
            v[i].reasons.iter().map(|r| r.label()).collect::<Vec<_>>()
        );
        if std::env::var("HAZE").is_ok() {
            if let Some(a) = al[i] {
                let rf = frames[r].as_ref().unwrap();
                let h = fitstack_core::pipeline::haze_metric(f, &a.t, rf, &al[r].unwrap().t);
                println!("   haze {:2} {} {:.3}", i, f.name.split('-').last().unwrap_or(""), h);
            }
        }
    }
    for f in frames.iter().flatten() {
        if f.n_sub > 1 || f.valid.is_some() {
            println!("   info {} n_sub={} exp={} total={} {}x{} valid={:?}", f.name, f.n_sub, f.exptime, f.total_exp, f.w, f.h, f.valid);
        }
    }
    if std::env::var("ONLYEVAL").is_ok() {
        return;
    }
    let okf: Vec<&FrameInfo> = frames.iter().flatten().collect();
    let hot = build_hot_map(&okf, 0.5);
    eprintln!("hot pixels: {}", hot.len());
    let rf = frames[r].as_ref().unwrap();
    let _ = REF_EXP.set(rf.exptime);
    // SKYFIT: reference px -> sky from the header pointings (FITS RA/DEC of the output centre)
    if std::env::var("SKYFIT").is_ok() {
        let pts: Vec<((f64, f64), (f64, f64))> = (0..frames.len())
            .filter(|&i| v[i].ok)
            .filter_map(|i| {
                let f = frames[i].as_ref()?;
                Some((al[i]?.t.apply(f.w as f64 / 2.0, f.h as f64 / 2.0), (f.ra?, f.dec?)))
            })
            .collect();
        match (rf.ra, rf.dec) {
            (Some(ra), Some(dec)) => match fit_sky(&pts, (ra, dec), rf.scale_deg) {
                Some(f) => println!("SKYFIT {} pts: scale {:.3}\"/px misfit {:.1} px spread {:.0} px; ref centre -> {:?} (header {ra:.5} {dec:.5})", pts.len(), f.scale_deg * 3600.0, f.resid_px, f.spread_px, f.radec(rf.w as f64 / 2.0, rf.h as f64 / 2.0)),
                None => println!("SKYFIT {} pts: none", pts.len()),
            },
            _ => println!("SKYFIT: no RA/DEC"),
        }
    }
    // PICK=1,5,9: stack exactly these frames (indices as in the log); FORCEALL: every aligned frame
    let picked: Option<Vec<usize>> = std::env::var("PICK").ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect());
    let pick = |i: usize| match &picked {
        Some(p) => p.contains(&i) && al[i].is_some(),
        None => v[i].ok || (std::env::var("FORCEALL").is_ok() && al[i].is_some()),
    };
    let mut sf: Vec<StackFrame> = (0..frames.len())
        .filter(|&i| pick(i))
        .map(|i| {
            let f = frames[i].as_ref().unwrap();
            StackFrame {
                path: f.path.clone(),
                cfa: f.cfa,
                t: al[i].unwrap().t,
                chan_bg: f.chan_bg,
                gain: gain_of(f, &v[i]),
                w: f.w,
                h: f.h,
                planes: f.planes,
                group: v[i].group,
                // EQUALW: every frame the same weight (to compare with the SNR weighting)
                weight: if std::env::var("EQUALW").is_ok() { 1.0 } else { ((rf.noise / (f.noise * gain_of(f, &v[i])).max(1e-9)).powi(2)).clamp(0.02, 500.0) },
                level: [[0.0; 7]; 3],
                dist: per_dist.get(i).cloned().flatten(),
                mask: None,
                bgcorr: None,
                valid: f.valid,
            }
        })
        .collect();
    {
        let idx: Vec<usize> = (0..frames.len()).filter(|&i| pick(i)).collect();
        let items: Vec<LevelInput> = idx
            .iter()
            .map(|&i| LevelInput { info: frames[i].as_ref().unwrap(), t: al[i].unwrap().t, gain: gain_of(frames[i].as_ref().unwrap(), &v[i]) })
            .collect();
        // like the app: levels and local matching over all frames together; PERFILTERLN runs them
        // within each filter instead (tried in 0.6.19: M42 IRCUT+LP sky less flat)
        let fkey = |k: usize| frames[idx[k]].as_ref().unwrap().filter.clone();
        let mut keys: Vec<Option<String>> = (0..idx.len()).map(fkey).collect();
        keys.sort();
        keys.dedup();
        let per_filter = keys.len() > 1 && std::env::var("NOMERGE").is_err() && std::env::var("PERFILTERLN").is_ok();
        let sets: Vec<Vec<usize>> =
            if per_filter { keys.iter().map(|key| (0..idx.len()).filter(|&k| fkey(k) == *key).collect()).collect() } else { vec![(0..idx.len()).collect()] };
        for set in &sets {
            let its: Vec<LevelInput> = set.iter().map(|&k| LevelInput { info: items[k].info, t: items[k].t, gain: items[k].gain }).collect();
            if mosaic {
                let anchor = set.iter().position(|&k| idx[k] == r).unwrap_or(0);
                let t0 = Instant::now();
                let lv = solve_levels(&its, anchor, &|_, m| eprintln!("{m}"), &|| false);
                eprintln!("levels {:.2}s", t0.elapsed().as_secs_f64());
                if std::env::var("DUMPLEVELS").is_ok() {
                    for (&k, l) in set.iter().zip(&lv) {
                        println!("LV {} {:.6e} {:.6e} {:.6e} {:.6e}", idx[k], l[0][0], l[1][0], l[2][0], l[1][1]);
                    }
                    std::process::exit(0);
                }
                for (&k, l) in set.iter().zip(lv.iter().copied()) {
                    sf[k].level = l;
                }
            }
            if std::env::var("NOLN").is_err() {
                let t0 = Instant::now();
                let lvs: Vec<[[f32; 7]; 3]> = set.iter().map(|&k| sf[k].level).collect();
                let wts: Vec<f32> = set.iter().map(|&k| sf[k].weight).collect();
                let corr = fitstack_core::pipeline::local_normalize(&its, &lvs, &wts, &|_, m| eprintln!("{m}"));
                let mut mx = 0f32;
                for (&k, c) in set.iter().zip(corr) {
                    if let Some(c) = &c {
                        for ch in 0..3 {
                            mx = c.v[ch].iter().fold(mx, |a, &b| a.max(b.abs()));
                        }
                    }
                    sf[k].bgcorr = c.map(std::sync::Arc::new);
                }
                eprintln!("local normalize ({} frames) {:.2}s, max |corr| {:.2e}", set.len(), t0.elapsed().as_secs_f64(), mx);
            }
        }
    }
    if let Ok(only) = std::env::var("ONLY") {
        for f in sf.iter_mut() {
            if !f.path.to_string_lossy().contains(&only) {
                f.mask = Some((0.0, 0.0, 1.0e9));
            }
        }
    }
    let o = StackOpts {
        kappa: std::env::var("KAPPA").ok().and_then(|v| v.parse().ok()).unwrap_or(3.0),
        sigma_clip: std::env::var("NOCLIP").is_err(),
        debayer: if sp { DebayerMode::SuperPixel } else { DebayerMode::Bilinear },
        mosaic,
        hot,
        ref_bg: rf.chan_bg,
        ref_w: rf.w,
        ref_h: rf.h,
        choice: CfaChoice::Auto,
        flatten_bg: std::env::var("FLATTEN").is_ok(),
        low_memory: true,
        drizzle: a.iter().any(|s| s == "drizzle"),
        gpu: a.iter().any(|s| s == "gpu"),
        canvas: None,
        cache: None,
        // LIVE=<seconds>: live view like the app (stretch each image); LIVEDUMP=<dir>: save them
        live: std::env::var("LIVE").ok().and_then(|v| v.parse::<f64>().ok()).map(|interval| {
            let n = std::sync::atomic::AtomicUsize::new(0);
            std::sync::Arc::new(fitstack_core::live::Live {
                interval,
                sink: Box::new(move |ev| {
                    if let fitstack_core::live::LiveEvent::Image { w, h, planes, data, done, total, pass, passes, .. } = ev {
                        let stf = fitstack_core::live::live_stf(data, w * h, planes);
                        let rgba = fitstack_core::stretch::to_rgba8(data, w, h, planes, &stf);
                        let k = n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        eprintln!("live #{k} pass {}/{} {done}/{total} {w}x{h}", pass + 1, passes);
                        if let Ok(d) = std::env::var("LIVEDUMP") {
                            let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                            for px in rgba.chunks(4) {
                                ppm.extend_from_slice(&px[..3]);
                            }
                            std::fs::write(format!("{d}/live_{k:04}.ppm"), ppm).unwrap();
                        }
                    }
                }),
                ready: Box::new(|| true),
            })
        }),
    };
    // REGION=x0,y0,side (reference px): stack only that square on the CPU (strictness comparison);
    // CACHE=1 reads each frame once into a region cache first (must give the same pixels)
    let o = match std::env::var("REGION").ok().map(|q| q.split(',').map(|x| x.parse::<f64>().unwrap()).collect::<Vec<_>>()) {
        Some(q) => {
            let s = if o.debayer == DebayerMode::SuperPixel { 2.0 } else { 1.0 };
            let (cw, ch, c2r) = fitstack_core::compare::region_canvas((q[0], q[1], q[2] as usize), s);
            let mut o = StackOpts { canvas: Some((cw, ch, c2r)), gpu: false, drizzle: false, ..o };
            if std::env::var("CACHE").is_ok() {
                let t = Instant::now();
                let (c, _) = fitstack_core::compare::build_cache(&sf, &o, cw, ch, c2r, 0, &|_, _| {}, &cancel).unwrap();
                eprintln!("region cache: {} frames, {:.1} MB, {:.2}s", c.len(), c.bytes() as f64 / 1e6, t.elapsed().as_secs_f64());
                o.cache = Some(std::sync::Arc::new(c));
            }
            o
        }
        None => o,
    };
    let t0 = Instant::now();
    let last = std::sync::Mutex::new(-1i32);
    let filt_of = |p: &std::path::Path| frames.iter().flatten().find(|f| f.path == p).and_then(|f| f.filter.clone());
    let rfilt = rf.filter.clone();
    let mut fl: Vec<Option<String>> = sf.iter().map(|f| filt_of(&f.path)).collect();
    fl.sort();
    fl.dedup();
    let res = if fl.len() > 1 && std::env::var("NOMERGE").is_err() {
        let (cw, ch, c2r) = fitstack_core::pipeline::canvas_for(&sf, &o);
        let o2 = StackOpts { canvas: Some((cw, ch, c2r)), ..o };
        let sub = |k: &Option<String>| -> (StackResult, f32) {
            let fs: Vec<StackFrame> = sf.iter().filter(|f| &filt_of(&f.path) == k).cloned().collect();
            let wsum: f32 = fs.iter().map(|f| f.weight).sum();
            (stack(&fs, &o2, &|_, _| {}, &cancel).unwrap(), wsum)
        };
        let (p, wp) = sub(&rfilt);
        let others: Vec<(StackResult, f32)> = fl.iter().filter(|k| **k != rfilt).map(|k| sub(k)).collect();
        eprintln!("per-filter stacks: {} + {}", p.n_frames, others.iter().map(|o| o.0.n_frames.to_string()).collect::<Vec<_>>().join("+"));
        if std::env::var("FS_DUMP_PARTS").is_ok() {
            fits::write_fits_f32(std::path::Path::new("/tmp/part_p.fits"), p.w, p.h, p.planes, &p.data, &[]).unwrap();
            fits::write_fits_f32(std::path::Path::new("/tmp/part_o.fits"), others[0].0.w, others[0].0.h, others[0].0.planes, &others[0].0.data, &[]).unwrap();
            eprintln!("weights {} {}", wp, others[0].1);
        }
        fitstack_core::pipeline::merge_filter_stacks(p, wp, others)
    } else if let Ok(cq) = std::env::var("COMET") {
        // COMET=x0,y0,x1,y1: a nucleus moving linearly (reference px) from the first frame to the
        // last; {out}_stars (aligned on the stars) and {out} (on the nucleus) are written
        let v: Vec<f64> = cq.split(',').map(|x| x.parse().unwrap()).collect();
        let nf = sf.len().max(2) as f64 - 1.0;
        let mut cometf = sf.clone();
        for (k, f) in cometf.iter_mut().enumerate() {
            let q = k as f64 / nf;
            f.t = fitstack_core::align::Affine::translate((v[0] - v[2]) * q, (v[1] - v[3]) * q).compose(&f.t);
        }
        let s1 = stack(&sf, &o, &|_, _| {}, &cancel).unwrap();
        fits::write_fits_f32(std::path::Path::new(&format!("{out}_stars.fits")), s1.w, s1.h, s1.planes, &s1.data, &[]).unwrap();
        stack(&cometf, &o, &|_, _| {}, &cancel).unwrap()
    } else {
        stack(&sf, &o, &|p, m| { let q = (p * 20.0) as i32; let mut l = last.lock().unwrap(); if q != *l { *l = q; eprintln!("{p:.2} {m}"); } }, &cancel).unwrap()
    };
    if let Ok(q) = std::env::var("PROBE") {
        let v: Vec<usize> = q.split(',').map(|x| x.parse().unwrap()).collect();
        for y in (v[1]..v[3]).step_by(v.get(4).copied().unwrap_or(4)) {
            let mut line = String::new();
            for x in (v[0]..v[2]).step_by(v.get(4).copied().unwrap_or(4)) {
                line.push_str(&format!("{:3}/{:.2} ", res.coverage[y * res.w + x], res.data[y * res.w + x]));
            }
            eprintln!("{y}: {line}");
        }
    }
    {
        let geo: Vec<_> = sf.iter().filter(|f| f.mask.is_none()).map(|f| fitstack_core::pipeline::GeoFrame { t: f.t, w: f.w, h: f.h, valid: f.valid, dist: f.dist.clone() }).collect();
        let c = fitstack_core::pipeline::common_rect(&geo, &res.canvas_to_ref, res.w, res.h);
        let a = fitstack_core::pipeline::auto_rect(&res.coverage, res.w, res.h, ((*res.coverage.iter().max().unwrap_or(&1) as f32) * 0.5).ceil() as u16);
        eprintln!("canvas {}x{}  common {:?}  auto50% {:?}", res.w, res.h, c, a);
        if let Some((x0, y0, w, h)) = c {
            let mut mn = u16::MAX;
            let mut zero = 0usize;
            for y in y0..y0 + h {
                for x in x0..x0 + w {
                    mn = mn.min(res.coverage[y * res.w + x]);
                    if res.data[y * res.w + x] == 0.0 { zero += 1; }
                }
            }
            eprintln!("common rect: min coverage {mn} / {}  zero px {zero}", geo.len());
        }
    }
    eprintln!("stack {:.2}s  {}x{}", t0.elapsed().as_secs_f64(), res.w, res.h);
    fits::write_fits_f32(std::path::Path::new(&format!("{out}.fits")), res.w, res.h, res.planes, &res.data, &[]).unwrap();
    save_png(&format!("{out}.png"), &res.data, res.w, res.h, res.planes);
    // single reference frame preview for comparison
    let (img, cfa) = load_raw(&rf.path, CfaChoice::Auto).unwrap();
    let d = fitstack_core::cfa::debayer_bilinear(&img.data, img.w, img.h, cfa.unwrap());
    save_png(&format!("{out}_ref.png"), &d, img.w, img.h, 3);
}

static REF_EXP: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
fn gain_of(f: &FrameInfo, v: &fitstack_core::pipeline::Verdict) -> f32 {
    let e = (*REF_EXP.get().unwrap_or(&f.exptime) / f.exptime) as f32;
    let fr = if v.filter_ratio > 0.0 { v.filter_ratio } else { 1.0 };
    let tr = (v.transparency * fr).max(0.01);
    if f.n_sub > 1 || v.filter_ratio > 0.0 { (e / tr).clamp(0.02, 50.0) } else { e * (1.0 / tr).clamp(0.5, 2.0) }
}
