//! On-disk cache of per-frame analysis results.
//!
//! Opening a folder analyses every frame (read the whole FITS, detect stars, build thumbnails),
//! which takes most of the time when the same subs are opened again. The result of
//! `analyze_frame` depends only on the file and on (CFA choice, detection sigma), so it is stored
//! in one small file per frame, keyed by path + size + modification time + those settings + a
//! version tag (the program version: any change to the analysis invalidates the whole cache).
//!
//! One file per entry (instead of a single database) keeps parallel analysis lock-free and makes
//! a damaged entry cost one re-analysis, never the whole cache. Entries are compressed (float
//! arrays byte-shuffled, then deflate), and the oldest are deleted beyond a size limit.

use crate::cfa::Cfa;
use crate::pipeline::{CfaChoice, FrameInfo};
use crate::stars::Star;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAGIC: &[u8; 4] = b"SFSC";
/// bump when the entry layout changes
const FORMAT: u32 = 1;
const EXT: &str = "sfc";

/// Version of what the analysis gives (the saved `FrameInfo`) and of the entry format. Raise it when
/// `analyze_frame` gives different results or the format changes (the test `analysis_unchanged`
/// fails then), and only then: saved results stay valid across app versions. Before 0.8.2 the
/// cache tag was the app version and a hash of the core sources, so every update analysed again.
pub const ANALYSIS_VERSION: u32 = 2;

/// Version 2 (0.8.7): the valid area of stacked inputs (`valid_rect`) changed in 0.8.5, and the
/// entries kept the old one (a bright nebula at the edge cut it to a strip, and that stayed after
/// the update). Entries of version 1 (and older tags) are still good for frames with a colour
/// filter pattern (raw subs: their analysis did not change); stacked or mono frames are analysed
/// again.
fn older_entry_stale(info: &FrameInfo) -> bool {
    info.cfa.is_none()
}

/// A Vaonis (Stellina, Vespera) entry made by an older version may hold the wrong exposure (ms,
/// before 0.8.2) or colours (0.8.3 shifted the pattern a row): checked against the header (only
/// for these files, so the others keep their saved results). Checked when an entry comes over from
/// an older tag; the ones of the current tag were made or checked by a version that reads them right.
fn vaonis_stale(info: &FrameInfo, path: &Path, choice: CfaChoice) -> bool {
    if !info.instrument.as_deref().is_some_and(crate::pipeline::is_vaonis_name) {
        return false;
    }
    let Ok((h, _)) = crate::fits::read_header(path) else { return true };
    let planes = if h.get_i64("NAXIS").unwrap_or(2) >= 3 { h.get_i64("NAXIS3").unwrap_or(1) } else { 1 };
    let cfa = if planes != 1 {
        None
    } else {
        match choice {
            CfaChoice::Auto => crate::pipeline::header_cfa(&h),
            CfaChoice::Mono => None,
            CfaChoice::Force(c) => Some(c),
        }
    };
    let exp = h.exposure_s().unwrap_or(1.0).max(1e-6);
    info.cfa != cfa || (info.exptime - exp).abs() > 1e-6 * exp
}

pub struct FrameCache {
    dir: PathBuf,
    tag: String,
    aliases: Vec<String>,
}

impl FrameCache {
    /// `dir`: cache folder (created on first write). `tag`: program version; entries written by
    /// another version are ignored (and pruned eventually).
    pub fn new(dir: PathBuf, tag: &str) -> FrameCache {
        FrameCache { dir, tag: tag.to_string(), aliases: Vec::new() }
    }

    /// Older tags whose entries hold the same analysis (read, and moved to the current tag when
    /// found): an app update does not throw the saved results away.
    pub fn with_aliases(mut self, tags: &[&str]) -> FrameCache {
        self.aliases = tags.iter().map(|t| t.to_string()).collect();
        self
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Full key text and the entry file it is stored in; None if the file cannot be stat'ed.
    fn key(&self, path: &Path, choice: CfaChoice, sigma: f32) -> Option<(String, PathBuf)> {
        self.key_for(&self.tag, path, choice, sigma)
    }

    fn key_for(&self, tag: &str, path: &Path, choice: CfaChoice, sigma: f32) -> Option<(String, PathBuf)> {
        let md = std::fs::metadata(path).ok()?;
        let mtime = md.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos();
        let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let ch = match choice {
            CfaChoice::Auto => "auto",
            CfaChoice::Mono => "mono",
            CfaChoice::Force(c) => c.name(),
        };
        let key = format!("{}|{}|{}|{}|{}|{:08x}", tag, abs.display(), md.len(), mtime, ch, sigma.to_bits());
        let file = self.dir.join(format!("{:016x}.{EXT}", fnv1a(key.as_bytes())));
        Some((key, file))
    }

    /// Cached analysis of `path`, if there is a valid entry for the file as it is now.
    pub fn get(&self, path: &Path, choice: CfaChoice, sigma: f32) -> Option<FrameInfo> {
        let (key, file) = self.key(path, choice, sigma)?;
        let mut info = match std::fs::read(&file).ok().and_then(|b| decode(&b, &key)) {
            Some(i) => i,
            None => {
                // an entry under an older tag with the same analysis: moved to the current tag
                let (info, old) = self.aliases.iter().find_map(|t| {
                    let (k, f) = self.key_for(t, path, choice, sigma)?;
                    let i = decode(&std::fs::read(&f).ok()?, &k)?;
                    Some((i, f))
                })?;
                if vaonis_stale(&info, path, choice) || older_entry_stale(&info) {
                    let _ = std::fs::remove_file(old);
                    return None;
                }
                let mut info = info;
                if info.mount.is_some() || !self.add_mount(path, choice, sigma, &mut info) {
                    self.put(path, choice, sigma, &info);
                }
                let _ = std::fs::remove_file(old);
                return self.get_moved(path, info);
            }
        };
        self.add_mount(path, choice, sigma, &mut info);
        // the path the folder was opened with (the key uses the canonical one)
        info.path = path.to_path_buf();
        info.name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        // mark as recently used, so pruning keeps it
        if let Ok(f) = std::fs::File::options().write(true).open(&file) {
            let _ = f.set_modified(SystemTime::now());
        }
        Some(info)
    }

    /// Entries of before 0.9.3 lack the mount's header values: read once and saved with the entry.
    fn add_mount(&self, path: &Path, choice: CfaChoice, sigma: f32, info: &mut FrameInfo) -> bool {
        if info.mount.is_some() {
            return false;
        }
        let Ok((h, _)) = crate::fits::read_header(path) else { return false };
        info.mount = Some(crate::pipeline::Mount::of(&h));
        self.put(path, choice, sigma, info);
        true
    }

    /// An entry just moved from an older tag: the opened path, as `get` gives it.
    fn get_moved(&self, path: &Path, mut info: FrameInfo) -> Option<FrameInfo> {
        info.path = path.to_path_buf();
        info.name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        Some(info)
    }

    /// Store an analysis result (errors are ignored: the cache is only an accelerator).
    pub fn put(&self, path: &Path, choice: CfaChoice, sigma: f32, info: &FrameInfo) {
        let Some((key, file)) = self.key(path, choice, sigma) else { return };
        if std::fs::create_dir_all(&self.dir).is_err() {
            return;
        }
        let bytes = encode(info, &key);
        // write + rename, so a crash or a parallel reader never sees half an entry
        let tmp = file.with_extension(format!("tmp{}", std::process::id()));
        if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, &file).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }

    /// Total size of the cache in bytes and number of entries.
    pub fn usage(&self) -> (u64, usize) {
        let mut total = 0;
        let mut n = 0;
        for (_, len, _) in self.entries() {
            total += len;
            n += 1;
        }
        (total, n)
    }

    fn entries(&self) -> Vec<(PathBuf, u64, SystemTime)> {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return Vec::new() };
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

    /// Delete the least recently used entries until the cache is below `max_bytes` (down to 80 %
    /// of it, so that it does not run on every folder). Left-over temp files are removed too.
    pub fn prune(&self, max_bytes: u64) {
        let mut es = self.entries();
        let old_tmp = SystemTime::now() - std::time::Duration::from_secs(3600);
        es.retain(|(p, _, t)| {
            let tmp = p.extension().and_then(|e| e.to_str()).map(|e| e != EXT).unwrap_or(false);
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

    /// Delete every entry.
    pub fn clear(&self) {
        for (p, _, _) in self.entries() {
            let _ = std::fs::remove_file(p);
        }
    }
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
    // (added in 0.9.3; entries without it stay valid)
    if let Some(m) = &f.mount {
        w.of64(m.eqmode.map(|v| v as f64));
        w.of64(m.lat);
        w.of64(m.lon);
    }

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
    let mount = if r.0.is_empty() { None } else { Some(crate::pipeline::Mount { eqmode: r.of64()?.map(|v| v as i64), lat: r.of64()?, lon: r.of64()? }) };
    // sizes a damaged file could have zeroed or blown up (the analysis never writes these); checked
    // first, so that the products below cannot overflow
    let sized = |v: usize| (1..=1_000_000).contains(&v);
    if ![w, h, tw, th, sw, sh, bg_gw, bg_gh, bg_tile, det_scale].into_iter().all(sized) || !(1..=4).contains(&planes) {
        return None;
    }
    if !r.0.is_empty() || thumb.len() != tw * th * 3 || lum_small.len() != sw * sh || bg_grid.len() != bg_gw * bg_gh {
        return None;
    }
    if hot.iter().any(|&i| i as usize >= w * h) {
        return None;
    }
    if valid.is_some_and(|[x0, y0, x1, y1]| x0 >= x1 || y0 >= y1 || x1 > w || y1 > h) {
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
        mount,
    })
}

#[cfg(test)]
mod analysis_tests {
    use super::*;
    use crate::pipeline::{analyze_frame, CfaChoice};

    /// A small Bayer frame with stars and a sky gradient, as a 16-bit FITS.
    fn synthetic_fits(path: &Path) {
        let (w, h) = (320usize, 240usize);
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64
        };
        let stars: Vec<(f64, f64, f64)> = (0..40).map(|_| (10.0 + rnd() * 300.0, 10.0 + rnd() * 220.0, 2000.0 + rnd() * 20000.0)).collect();
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let mut v = 1500.0 + 2.0 * x as f64 + 1.0 * y as f64 + (rnd() - 0.5) * 60.0;
                for &(sx, sy, a) in &stars {
                    let d2 = (x as f64 - sx).powi(2) + (y as f64 - sy).powi(2);
                    v += a * (-d2 / (2.0 * 1.6 * 1.6)).exp();
                }
                px.push(v.clamp(0.0, 65535.0) as u16);
            }
        }
        let mut hdr = String::new();
        for c in ["SIMPLE  =                    T", "BITPIX  =                   16", "NAXIS   =                    2", &format!("NAXIS1  = {w:>20}"), &format!("NAXIS2  = {h:>20}"), "BZERO   =                32768", "BSCALE  =                    1", "BAYERPAT= 'RGGB    '", "EXPTIME =                 10.0", "END"] {
            hdr.push_str(&format!("{c:<80}"));
        }
        while hdr.len() % 2880 != 0 {
            hdr.push(' ');
        }
        let mut bytes = hdr.into_bytes();
        for v in px {
            bytes.extend_from_slice(&((v as i32 - 32768) as i16).to_be_bytes());
        }
        while bytes.len() % 2880 != 0 {
            bytes.push(0);
        }
        std::fs::write(path, bytes).unwrap();
    }

    /// Entries under the previous tag: a raw (colour filter) frame's is moved and used; a mono or
    /// stacked frame's is dropped (its valid area changed).
    #[test]
    fn older_entries_raw_kept_stacked_redone() {
        let dir = std::env::temp_dir().join(format!("sfs_old_{}", std::process::id()));
        let cdir = dir.join("cache");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("synthetic.fits");
        synthetic_fits(&p);
        let info = analyze_frame(&p, CfaChoice::Auto, 5.0).unwrap();
        assert!(info.cfa.is_some());
        let old = FrameCache::new(cdir.clone(), "analysis-1");
        old.put(&p, CfaChoice::Auto, 5.0, &info);
        let new = FrameCache::new(cdir.clone(), "analysis-2").with_aliases(&["analysis-1"]);
        assert!(new.get(&p, CfaChoice::Auto, 5.0).is_some(), "raw entry kept");
        let mut mono = info.clone();
        mono.cfa = None;
        old.put(&p, CfaChoice::Mono, 5.0, &mono);
        assert!(new.get(&p, CfaChoice::Mono, 5.0).is_none(), "mono or stacked entry redone");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The analysis of a fixed frame, bit for bit. When this fails the analysis gives other
    /// results: raise `ANALYSIS_VERSION` (saved results of the old analysis are then not used) and
    /// put the new value here.
    #[test]
    fn analysis_unchanged() {
        let dir = std::env::temp_dir().join(format!("sfs_ana_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("synthetic.fits");
        synthetic_fits(&p);
        let info = analyze_frame(&p, CfaChoice::Auto, 5.0).unwrap();
        // the mount's header values came later (0.9.3) and are saved after the rest
        let with = encode(&info, "t");
        assert_eq!(decode(&with, "t").unwrap().mount, info.mount);
        let info = crate::pipeline::FrameInfo { mount: None, ..info };
        assert!(decode(&encode(&info, "t"), "t").unwrap().mount.is_none());
        let h = fnv1a(&encode(&info, "t"));
        if std::env::var_os("SFS_KEEP_SYNTH").is_none() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert_eq!((ANALYSIS_VERSION, format!("{h:016x}")), (2, "8f4e79ffc2fdda25".to_string()), "the analysis changed: raise ANALYSIS_VERSION");
    }
}
