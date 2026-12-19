//! On-disk cache of per-frame analysis results.
//!
//! Opening a folder analyses every frame (read the whole FITS, detect stars, build thumbnails),
//! which takes most of the time when the same subs are opened again. The result of
//! `analyze_frame` depends only on the file and on (CFA choice, detection sigma), so it is stored
//! in one small file per frame, keyed by file name + size + modification time + those settings +
//! a version tag (any change to the analysis code invalidates the entry).
//!
//! Entries live next to the subs, in `<folder>/.sfscache/<file name>.sfc`: they move or get
//! deleted together with the folder, and each FITS file has at most one entry (overwritten when
//! the settings or the program change). When the folder is not writable (card reader, read-only
//! share) the entry goes to a central folder instead, keyed by the full path, with a size limit.
//!
//! One file per entry (instead of a single database) keeps parallel analysis lock-free and makes
//! a damaged entry cost one re-analysis, never the whole cache. Entries are compressed (float
//! arrays byte-shuffled, then deflate).

use crate::cfa::Cfa;
use crate::pipeline::{CfaChoice, FrameInfo};
use crate::stars::Star;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAGIC: &[u8; 4] = b"SFSC";
/// bump when the entry layout changes
const FORMAT: u32 = 1;
const EXT: &str = "sfc";
/// cache folder created inside the folder of the FITS files
pub const LOCAL_DIR: &str = ".sfscache";

pub struct FrameCache {
    central: PathBuf,
    tag: String,
}

impl FrameCache {
    /// `central`: fallback folder for read-only source folders (created on first use). `tag`:
    /// program version; entries written by another version are ignored and overwritten.
    pub fn new(central: PathBuf, tag: &str) -> FrameCache {
        FrameCache { central, tag: tag.to_string() }
    }

    /// Key text for the entry next to the file (file name only: survives moving the folder) and
    /// for the central entry (full path), plus the two entry files.
    fn keys(&self, path: &Path, choice: CfaChoice, sigma: f32) -> Option<[(String, PathBuf); 2]> {
        let md = std::fs::metadata(path).ok()?;
        let mtime = md.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos();
        let name = path.file_name()?.to_string_lossy().to_string();
        let ch = match choice {
            CfaChoice::Auto => "auto",
            CfaChoice::Mono => "mono",
            CfaChoice::Force(c) => c.name(),
        };
        let rest = format!("{}|{}|{}|{:08x}|{}", md.len(), mtime, ch, sigma.to_bits(), self.tag);
        let local_key = format!("{name}|{rest}");
        let local = path.parent().unwrap_or(Path::new(".")).join(LOCAL_DIR).join(format!("{name}.{EXT}"));
        let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let full_key = format!("{}|{rest}", abs.display());
        let central = self.central.join(format!("{:016x}.{EXT}", fnv1a(full_key.as_bytes())));
        Some([(local_key, local), (full_key, central)])
    }

    /// Cached analysis of `path`, if there is a valid entry for the file as it is now.
    pub fn get(&self, path: &Path, choice: CfaChoice, sigma: f32) -> Option<FrameInfo> {
        let keys = self.keys(path, choice, sigma)?;
        let (mut info, file) = keys.into_iter().find_map(|(key, file)| {
            let bytes = std::fs::read(&file).ok()?;
            Some((decode(&bytes, &key)?, file))
        })?;
        info.path = path.to_path_buf();
        info.name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        // mark as recently used, so pruning of the central folder keeps it
        if file.starts_with(&self.central) {
            if let Ok(f) = std::fs::File::options().write(true).open(&file) {
                let _ = f.set_modified(SystemTime::now());
            }
        }
        Some(info)
    }

    /// Store an analysis result next to the file, or centrally if that fails (errors are
    /// ignored: the cache is only an accelerator).
    pub fn put(&self, path: &Path, choice: CfaChoice, sigma: f32, info: &FrameInfo) {
        let Some([(lkey, lfile), (ckey, cfile)]) = self.keys(path, choice, sigma) else { return };
        if !write_entry(&lfile, &encode(info, &lkey)) {
            write_entry(&cfile, &encode(info, &ckey));
        }
    }

    /// Delete the least recently used central entries until that folder is below `max_bytes`
    /// (down to 80 % of it, so that it does not run on every folder). Left-over temp files are
    /// removed too.
    pub fn prune(&self, max_bytes: u64) {
        let mut es = entries(&self.central);
        let old_tmp = SystemTime::now() - std::time::Duration::from_secs(3600);
        es.retain(|(p, _, t)| {
            let tmp = is_tmp(p);
            if tmp && *t < old_tmp {
                let _ = std::fs::remove_file(p);
            }
            !tmp
        });
        let mut total: u64 = es.iter().map(|e| e.1).sum();
        if total <= max_bytes {
            return;
        }
        es.sort_by_key(|e| e.2);
        let target = max_bytes / 10 * 8;
        for (p, len, _) in es {
            if total <= target {
                break;
            }
            if std::fs::remove_file(&p).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }

    /// In the cache folder next to the FITS files of `dir`: remove entries whose FITS file is
    /// gone and old temp files.
    pub fn prune_local(dir: &Path) {
        let cdir = dir.join(LOCAL_DIR);
        let old_tmp = SystemTime::now() - std::time::Duration::from_secs(3600);
        for (p, _, t) in entries(&cdir) {
            let gone = if is_tmp(&p) {
                t < old_tmp
            } else {
                p.file_stem().map(|n| !dir.join(n).is_file()).unwrap_or(false)
            };
            if gone {
                let _ = std::fs::remove_file(&p);
            }
        }
        // remove the folder when empty (fails otherwise)
        let _ = std::fs::remove_dir(&cdir);
    }

    /// Delete the central entries and those of the given source folders; returns (bytes, entries).
    pub fn clear(&self, dirs: &[PathBuf]) -> (u64, usize) {
        let mut total = 0;
        let mut n = 0;
        let local: Vec<PathBuf> = dirs.iter().map(|d| d.join(LOCAL_DIR)).collect();
        for d in std::iter::once(&self.central).chain(local.iter()) {
            for (p, len, _) in entries(d) {
                if std::fs::remove_file(&p).is_ok() {
                    total += len;
                    n += 1;
                }
            }
        }
        for d in &local {
            let _ = std::fs::remove_dir(d);
        }
        (total, n)
    }
}

/// write + rename, so a crash or a parallel reader never sees half an entry
fn write_entry(file: &Path, bytes: &[u8]) -> bool {
    let Some(dir) = file.parent() else { return false };
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let tmp = file.with_extension(format!("tmp{}", std::process::id()));
    if std::fs::write(&tmp, bytes).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return false;
    }
    if std::fs::rename(&tmp, file).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return false;
    }
    true
}

fn is_tmp(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).map(|e| e.starts_with("tmp")).unwrap_or(false)
}

fn entries(dir: &Path) -> Vec<(PathBuf, u64, SystemTime)> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    rd.flatten()
        .filter_map(|e| {
            let p = e.path();
            let ext = p.extension()?.to_str()?;
            if ext != EXT && !ext.starts_with("tmp") {
                return None;
            }
            let md = e.metadata().ok()?;
            md.is_file().then(|| (p, md.len(), md.modified().unwrap_or(UNIX_EPOCH)))
        })
        .collect()
}

fn fnv1a(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ---- encoding ---------------------------------------------------------------------------------

struct W(Vec<u8>);
impl W {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn us(&mut self, v: usize) {
        self.u64(v as u64);
    }
    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.us(b.len());
        self.0.extend_from_slice(b);
    }
    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }
    fn ostr(&mut self, s: &Option<String>) {
        match s {
            Some(s) => {
                self.u8(1);
                self.str(s);
            }
            None => self.u8(0),
        }
    }
    fn of64(&mut self, v: Option<f64>) {
        match v {
            Some(v) => {
                self.u8(1);
                self.f64(v);
            }
            None => self.u8(0),
        }
    }
    /// f32 array, byte planes split (exponent bytes together) so that deflate finds repeats
    fn f32s(&mut self, v: &[f32]) {
        self.us(v.len());
        for k in 0..4 {
            self.0.extend(v.iter().map(|x| x.to_bits().to_le_bytes()[k]));
        }
    }
    fn u32s(&mut self, v: &[u32]) {
        self.us(v.len());
        for k in 0..4 {
            self.0.extend(v.iter().map(|x| x.to_le_bytes()[k]));
        }
    }
}

struct R<'a>(&'a [u8]);
impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn us(&mut self) -> Option<usize> {
        usize::try_from(self.u64()?).ok()
    }
    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Option<f64> {
        Some(f64::from_bits(self.u64()?))
    }
    fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.us()?;
        self.take(n)
    }
    fn str(&mut self) -> Option<String> {
        String::from_utf8(self.bytes()?.to_vec()).ok()
    }
    fn ostr(&mut self) -> Option<Option<String>> {
        Some(if self.u8()? == 1 { Some(self.str()?) } else { None })
    }
    fn of64(&mut self) -> Option<Option<f64>> {
        Some(if self.u8()? == 1 { Some(self.f64()?) } else { None })
    }
    fn planes4(&mut self) -> Option<Vec<u32>> {
        let n = self.us()?;
        let b = self.take(n.checked_mul(4)?)?;
        Some((0..n).map(|i| u32::from_le_bytes([b[i], b[n + i], b[2 * n + i], b[3 * n + i]])).collect())
    }
    fn f32s(&mut self) -> Option<Vec<f32>> {
        Some(self.planes4()?.into_iter().map(f32::from_bits).collect())
    }
    fn u32s(&mut self) -> Option<Vec<u32>> {
        self.planes4()
    }
}

fn cfa_code(c: Option<Cfa>) -> u8 {
    match c {
        None => 0,
        Some(Cfa::RGGB) => 1,
        Some(Cfa::BGGR) => 2,
        Some(Cfa::GRBG) => 3,
        Some(Cfa::GBRG) => 4,
    }
}

fn cfa_from(v: u8) -> Option<Option<Cfa>> {
    Some(match v {
        0 => None,
        1 => Some(Cfa::RGGB),
        2 => Some(Cfa::BGGR),
        3 => Some(Cfa::GRBG),
        4 => Some(Cfa::GBRG),
        _ => return None,
    })
}

fn encode(f: &FrameInfo, key: &str) -> Vec<u8> {
    let mut w = W(Vec::with_capacity(1 << 20));
    // path and name are not stored: they come from the file being opened
    w.us(f.w);
    w.us(f.h);
    w.us(f.planes);
    w.u8(cfa_code(f.cfa));
    w.f64(f.exptime);
    w.u32(f.n_sub);
    w.of64(f.scale_deg);
    w.f64(f.total_exp);
    w.ostr(&f.date_obs);
    w.of64(f.ra);
    w.of64(f.dec);
    w.ostr(&f.filter);
    w.ostr(&f.instrument);
    w.us(f.stars.len());
    for s in &f.stars {
        w.f64(s.x);
        w.f64(s.y);
        w.f32(s.flux);
        w.f32(s.fwhm);
        w.f32(s.ell);
        w.f32(s.peak);
        w.f32(s.snr);
    }
    w.us(f.n_stars);
    w.f32(f.fwhm);
    w.f32(f.ell);
    w.f32(f.bg);
    w.f32(f.noise);
    for c in 0..3 {
        w.f32(f.chan_bg[c]);
        w.f32(f.chan_noise[c]);
    }
    w.f32s(&f.thumb);
    w.us(f.tw);
    w.us(f.th);
    w.u32s(&f.hot);
    w.f32s(&f.bg_grid);
    w.us(f.bg_gw);
    w.us(f.bg_gh);
    w.us(f.bg_tile);
    w.us(f.det_scale);
    w.f32s(&f.lum_small);
    // small_rgb is a copy of the thumbnail in every frame analyze_frame makes; stored only when not
    let same = f.small_rgb == f.thumb;
    w.u8(same as u8);
    if !same {
        w.f32s(&f.small_rgb);
    }
    w.us(f.sw);
    w.us(f.sh);
    w.f64(f.small_px);
    match f.valid {
        Some(v) => {
            w.u8(1);
            for x in v {
                w.us(x);
            }
        }
        None => w.u8(0),
    }
    w.u8(f.by_fitstack as u8);
    w.u8(f.is_dwarf as u8);
    w.u8(f.stack_kind);

    let body = miniz_oxide::deflate::compress_to_vec(&w.0, 3);
    let mut out = Vec::with_capacity(body.len() + key.len() + 32);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT.to_le_bytes());
    let mut h = W(Vec::new());
    h.str(key);
    h.us(w.0.len());
    out.extend_from_slice(&h.0);
    out.extend_from_slice(&body);
    out
}

fn decode(bytes: &[u8], key: &str) -> Option<FrameInfo> {
    let mut r = R(bytes);
    if r.take(4)? != MAGIC || r.u32()? != FORMAT {
        return None;
    }
    // the full key guards against hash collisions and stale entries
    if r.str()? != key {
        return None;
    }
    let raw_len = r.us()?;
    let raw = miniz_oxide::inflate::decompress_to_vec_with_limit(r.0, raw_len).ok()?;
    if raw.len() != raw_len {
        return None;
    }
    let mut r = R(&raw);
    let w = r.us()?;
    let h = r.us()?;
    let planes = r.us()?;
    let cfa = cfa_from(r.u8()?)?;
    let exptime = r.f64()?;
    let n_sub = r.u32()?;
    let scale_deg = r.of64()?;
    let total_exp = r.f64()?;
    let date_obs = r.ostr()?;
    let ra = r.of64()?;
    let dec = r.of64()?;
    let filter = r.ostr()?;
    let instrument = r.ostr()?;
    let ns = r.us()?;
    if ns > r.0.len() / 36 {
        return None;
    }
    let mut stars = Vec::with_capacity(ns);
    for _ in 0..ns {
        stars.push(Star { x: r.f64()?, y: r.f64()?, flux: r.f32()?, fwhm: r.f32()?, ell: r.f32()?, peak: r.f32()?, snr: r.f32()? });
    }
    let n_stars = r.us()?;
    let fwhm = r.f32()?;
    let ell = r.f32()?;
    let bg = r.f32()?;
    let noise = r.f32()?;
    let mut chan_bg = [0f32; 3];
    let mut chan_noise = [0f32; 3];
    for c in 0..3 {
        chan_bg[c] = r.f32()?;
        chan_noise[c] = r.f32()?;
    }
    let thumb = r.f32s()?;
    let tw = r.us()?;
    let th = r.us()?;
    let hot = r.u32s()?;
    let bg_grid = r.f32s()?;
    let bg_gw = r.us()?;
    let bg_gh = r.us()?;
    let bg_tile = r.us()?;
    let det_scale = r.us()?;
    let lum_small = r.f32s()?;
    let small_rgb = if r.u8()? == 1 { thumb.clone() } else { r.f32s()? };
    let sw = r.us()?;
    let sh = r.us()?;
    let small_px = r.f64()?;
    let valid = if r.u8()? == 1 { Some([r.us()?, r.us()?, r.us()?, r.us()?]) } else { None };
    let by_fitstack = r.u8()? != 0;
    let is_dwarf = r.u8()? != 0;
    let stack_kind = r.u8()?;
    if !r.0.is_empty() || thumb.len() != tw * th * 3 || lum_small.len() != sw * sh || bg_grid.len() != bg_gw * bg_gh {
        return None;
    }
    Some(FrameInfo {
        path: PathBuf::new(),
        name: String::new(),
        w,
        h,
        planes,
        cfa,
        exptime,
        n_sub,
        scale_deg,
        total_exp,
        date_obs,
        ra,
        dec,
        filter,
        instrument,
        stars,
        n_stars,
        fwhm,
        ell,
        bg,
        noise,
        chan_bg,
        chan_noise,
        thumb,
        tw,
        th,
        hot,
        bg_grid,
        bg_gw,
        bg_gh,
        bg_tile,
        det_scale,
        lum_small,
        small_rgb,
        sw,
        sh,
        small_px,
        valid,
        by_fitstack,
        is_dwarf,
        stack_kind,
    })
}
