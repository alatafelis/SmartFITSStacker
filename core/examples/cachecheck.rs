//! Check the analysis cache on real data: for every folder with FITS files under <root>,
//! analyse all frames (and store them), then load them back from the cache, and compare.
//! usage: cachecheck <root> [out.csv]
//! The cache goes to a temporary folder that is emptied after each folder; nothing is written
//! under <root>.
use fitstack_core::cache::FrameCache;
use fitstack_core::pipeline::*;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn fnv(h: &mut u64, b: &[u8]) {
    for &x in b {
        *h ^= x as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

/// hash of every field (floats by their bits)
fn fingerprint(f: &FrameInfo) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let dbg = format!(
        "{:?}|{:?}|{}|{}|{}|{:?}|{:?}|{}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{}|{}|{}|{}|{}|{}|{}|{}|{:?}|{:?}|{}|{}|{}",
        f.path, f.name, f.w, f.h, f.planes, f.cfa, f.exptime.to_bits(), f.n_sub, f.scale_deg.map(f64::to_bits), f.total_exp.to_bits(),
        f.date_obs, f.ra.map(f64::to_bits), f.dec.map(f64::to_bits), f.filter, f.n_stars, f.instrument,
        f.fwhm.to_bits(), f.ell.to_bits(), f.bg.to_bits(), f.noise.to_bits(), (f.chan_bg.map(f32::to_bits), f.chan_noise.map(f32::to_bits)),
        f.tw, f.th, f.bg_gw, f.bg_gh, f.bg_tile, f.det_scale, f.sw, f.sh, f.small_px.to_bits(), f.valid, f.by_fitstack, f.is_dwarf, f.stack_kind
    );
    fnv(&mut h, dbg.as_bytes());
    for v in [&f.thumb, &f.lum_small, &f.small_rgb, &f.bg_grid] {
        fnv(&mut h, &(v.len() as u64).to_le_bytes());
        for x in v.iter() {
            fnv(&mut h, &x.to_bits().to_le_bytes());
        }
    }
    for x in &f.hot {
        fnv(&mut h, &x.to_le_bytes());
    }
    for s in &f.stars {
        for b in [s.x.to_bits(), s.y.to_bits()] {
            fnv(&mut h, &b.to_le_bytes());
        }
        for b in [s.flux, s.fwhm, s.ell, s.peak, s.snr] {
            fnv(&mut h, &b.to_bits().to_le_bytes());
        }
    }
    h
}

fn walk(root: &Path, out: &mut BTreeMap<PathBuf, Vec<PathBuf>>) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                let n = e.file_name().to_string_lossy().to_string();
                if n == "$RECYCLE.BIN" || n == "System Volume Information" || n == ".Encrypted" || n == "__MACOSX" || n == ".sfscache" {
                    continue;
                }
                stack.push(p);
            } else if is_fits_file(&p) {
                out.entry(d.clone()).or_default().push(p);
            }
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(a.get(1).expect("usage: cachecheck <root> [out.csv]"));
    let csv_path = a.get(2).cloned().unwrap_or_else(|| "cachecheck.csv".into());
    let cache_dir = std::env::temp_dir().join("sfs_cachecheck");
    let cache = FrameCache::new(cache_dir.clone(), "cachecheck");
    let (choice, sigma) = (CfaChoice::Auto, 5.0f32);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();

    println!("scanning {} ...", root.display());
    let mut dirs = BTreeMap::new();
    walk(&root, &mut dirs);
    let total_files: usize = dirs.values().map(|v| v.len()).sum();
    println!("{} folders, {} FITS files", dirs.len(), total_files);
    let mut csv = std::fs::File::create(&csv_path).unwrap();
    writeln!(csv, "folder,files,analysed,errors,cold_s,cached_s,speedup,mismatch,miss,kb_per_entry,first_error").unwrap();

    let (mut t_cold, mut t_warm, mut n_ok, mut n_err, mut n_bad, mut n_miss) = (0f64, 0f64, 0usize, 0usize, 0usize, 0usize);
    for (k, (dir, mut files)) in dirs.into_iter().enumerate() {
        files.sort();
        cache.clear();
        // pass 1: analyse + store (as when the folder is opened the first time)
        let t = Instant::now();
        let fresh: Vec<Result<u64, String>> = pool.install(|| {
            files
                .par_iter()
                .map(|p| {
                    let r = analyze_frame(p, choice, sigma)?;
                    cache.put(p, choice, sigma, &r);
                    Ok(fingerprint(&r))
                })
                .collect()
        });
        let cold = t.elapsed().as_secs_f64();
        let (bytes, entries) = cache.usage();
        // pass 2: load from the cache (as when it is opened again)
        let t = Instant::now();
        let warm: Vec<Option<u64>> = pool.install(|| files.par_iter().map(|p| cache.get(p, choice, sigma).map(|f| fingerprint(&f))).collect());
        let warm_s = t.elapsed().as_secs_f64();
        let ok = fresh.iter().filter(|r| r.is_ok()).count();
        let err = fresh.len() - ok;
        let mut bad = 0;
        let mut miss = 0;
        for (f, w) in fresh.iter().zip(&warm) {
            match (f, w) {
                (Ok(a), Some(b)) if a != b => bad += 1,
                (Ok(_), None) => miss += 1,
                (Err(_), Some(_)) => bad += 1, // a failed file must never come from the cache
                _ => {}
            }
        }
        let first_err = fresh.iter().find_map(|r| r.as_ref().err().cloned()).unwrap_or_default().replace([',', '\n', '\r'], " ");
        let kb = if entries > 0 { bytes as f64 / 1e3 / entries as f64 } else { 0.0 };
        let sp = if warm_s > 0.0 { cold / warm_s } else { 0.0 };
        println!(
            "[{}] {}  files {} ok {} err {}  cold {:.1}s  cached {:.2}s  x{:.0}  mismatch {} miss {}",
            k + 1, dir.display(), files.len(), ok, err, cold, warm_s, sp, bad, miss
        );
        writeln!(csv, "\"{}\",{},{},{},{:.2},{:.3},{:.1},{},{},{:.0},{}", dir.display(), files.len(), ok, err, cold, warm_s, sp, bad, miss, kb, first_err).unwrap();
        t_cold += cold;
        t_warm += warm_s;
        n_ok += ok;
        n_err += err;
        n_bad += bad;
        n_miss += miss;
    }
    cache.clear();
    let _ = std::fs::remove_dir(&cache_dir);
    let summary = format!(
        "TOTAL files {} analysed {} errors {}  cold {:.1}s  cached {:.1}s  x{:.1}  mismatch {} miss {}",
        total_files, n_ok, n_err, t_cold, t_warm, if t_warm > 0.0 { t_cold / t_warm } else { 0.0 }, n_bad, n_miss
    );
    println!("{summary}");
    writeln!(csv, "# {summary}").unwrap();
}
