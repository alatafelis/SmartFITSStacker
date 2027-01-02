//! Minimal FITS reader / writer (primary HDU only).

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct Header {
    pub cards: Vec<(String, String)>,
    /// the comment of each card that has one (key, text after the '/')
    pub notes: Vec<(String, String)>,
}

impl Header {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.cards
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    }
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(|v| v.trim().replace('D', "E").parse::<f64>().ok())
    }
    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.get_f64(key).map(|v| v as i64)
    }
    pub fn get_str(&self, key: &str) -> Option<String> {
        self.get(key).map(|v| v.trim().to_string()).filter(|s| !s.is_empty())
    }
    /// The comment of a card ("/ [ms] Total Exposure Time" gives "[ms] Total Exposure Time").
    pub fn note(&self, key: &str) -> Option<&str> {
        self.notes.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| v.as_str())
    }
    /// Seconds per unit of a time card, from the unit its comment names: Vaonis (Stellina,
    /// Vespera) writes "EXPOSURE= 10000 / [ms] Total Exposure Time", newer firmware "[s]".
    pub fn time_unit(&self, key: &str) -> f64 {
        let Some(c) = self.note(key) else { return 1.0 };
        let c = c.to_lowercase();
        let words: Vec<&str> = c.split(|ch: char| !(ch.is_alphanumeric() || ch == 'µ')).filter(|w| !w.is_empty()).collect();
        if words.iter().any(|w| matches!(*w, "ms" | "msec" | "msecs" | "millisecond" | "milliseconds")) {
            1e-3
        } else if words.iter().any(|w| matches!(*w, "us" | "µs" | "usec" | "usecs" | "microsecond" | "microseconds")) {
            1e-6
        } else {
            1.0
        }
    }
    /// Exposure of one frame in seconds (EXPTIME, else EXPOSURE), in the unit the comment names.
    pub fn exposure_s(&self) -> Option<f64> {
        ["EXPTIME", "EXPOSURE"].iter().find_map(|k| self.get_f64(k).map(|v| v * self.time_unit(k)))
    }
}

/// (key, value, comment)
fn parse_card(card: &str) -> Option<(String, String, String)> {
    if card.len() < 8 {
        return None;
    }
    let key = card[..8].trim().to_string();
    if key.is_empty() || key == "COMMENT" || key == "HISTORY" {
        return None;
    }
    let rest = &card[8..];
    let rest = rest.strip_prefix("= ").or_else(|| rest.strip_prefix('='))?;
    let rest = rest.trim_start();
    let comment = |after: &str| after.find('/').map(|i| after[i + 1..].trim().to_string()).unwrap_or_default();
    let (value, note) = if let Some(s) = rest.strip_prefix('\'') {
        // quoted string, '' is an escaped quote
        let mut out = String::new();
        let mut end = s.len();
        let mut chars = s.char_indices().peekable();
        while let Some((i, c)) = chars.next() {
            if c == '\'' {
                if chars.peek().map(|x| x.1) == Some('\'') {
                    out.push('\'');
                    chars.next();
                } else {
                    end = i + 1;
                    break;
                }
            } else {
                out.push(c);
            }
        }
        (out.trim_end().to_string(), comment(&s[end.min(s.len())..]))
    } else {
        match rest.find('/') {
            Some(i) => (rest[..i].trim().to_string(), rest[i + 1..].trim().to_string()),
            None => (rest.trim().to_string(), String::new()),
        }
    };
    Some((key, value, note))
}

/// Read only the primary header.
pub fn read_header(path: &Path) -> Result<(Header, usize), String> {
    // a file kept in RAM (unchanged on the disk) is not opened again
    if let Some(d) = kept(path) {
        return read_header_from(&mut std::io::Cursor::new(&d[..]));
    }
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    read_header_from(&mut f)
}

fn read_header_from<R: Read>(f: &mut R) -> Result<(Header, usize), String> {
    let mut header = Header::default();
    let mut block = [0u8; 2880];
    let mut nbytes = 0usize;
    loop {
        f.read_exact(&mut block).map_err(|e| crate::trf!("FITSヘッダー読込失敗: {}", "Could not read the FITS header: {}", e))?;
        nbytes += 2880;
        let mut end = false;
        for i in 0..36 {
            // a card is ASCII; any other byte (a renamed JPEG, a broken file) becomes '?' so that
            // the fixed column slicing below always falls on character boundaries
            let card: String = block[i * 80..(i + 1) * 80].iter().map(|&b| if (0x20..0x7f).contains(&b) { b as char } else { '?' }).collect();
            if card.starts_with("END") && card[3..].trim().is_empty() {
                end = true;
                break;
            }
            if let Some((k, v, note)) = parse_card(&card) {
                if !note.is_empty() {
                    header.notes.push((k.clone(), note));
                }
                header.cards.push((k, v));
            }
        }
        if end {
            break;
        }
        if nbytes > 2880 * 1000 {
            return Err(crate::i18n::tr("FITSヘッダーが不正です", "Invalid FITS header").into());
        }
    }
    if header.get("SIMPLE").map(|s| s.trim()) != Some("T") {
        return Err(crate::i18n::tr("FITSファイルではありません (SIMPLE != T)", "Not a FITS file (SIMPLE != T)").into());
    }
    Ok((header, nbytes))
}

/// Image data, planar, values normalized to ~[0,1].
#[derive(Clone)]
pub struct FitsImage {
    pub header: Header,
    pub w: usize,
    pub h: usize,
    pub planes: usize,
    pub data: Vec<f32>,
}

// ---------------------------------------------------------------- files kept in RAM
//
// Every FITS file read is kept in RAM while there is room, so a file is read from the disk once:
// the analysis, the comparison and both passes of the stack read the same files (from a USB disk
// that was three reads of 22 GB for 1353 frames, the disk at 100 % and the GPU at 5 %). Room:
// the files kept stay under 60 % of the RAM that was free with them, and at least 8 GB stays
// free; the files used longest ago go first.

struct Kept {
    len: u64,
    mtime: Option<std::time::SystemTime>,
    data: std::sync::Arc<Vec<u8>>,
    used: u64,
}

struct FileCache {
    map: std::collections::HashMap<std::path::PathBuf, Kept>,
    bytes: u64,
    tick: u64,
}

static FILES: std::sync::Mutex<Option<FileCache>> = std::sync::Mutex::new(None);
static FILES_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
const KEEP_FREE: u64 = 8 << 30;

/// Keep files in RAM (on by default).
pub fn set_file_cache(on: bool) {
    FILES_ON.store(on, std::sync::atomic::Ordering::Relaxed);
    if !on {
        clear_file_cache();
    }
}

/// Let go of every file kept (another folder opened).
pub fn clear_file_cache() {
    let old = FILES.lock().unwrap().take();
    free_later(old);
}

/// Giving tens of GB back takes the system a while: not on the caller's (UI) thread, nor with the
/// lock held.
fn free_later<T: Send + 'static>(old: T) {
    std::thread::spawn(move || drop(old));
}

/// The bytes of a kept file if it is unchanged on the disk.
fn kept(path: &Path) -> Option<std::sync::Arc<Vec<u8>>> {
    if FILES.lock().unwrap().as_ref().is_none_or(|c| !c.map.contains_key(path)) {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    let g = FILES.lock().unwrap();
    let k = g.as_ref()?.map.get(path)?;
    (k.len == meta.len() && k.mtime == meta.modified().ok()).then(|| k.data.clone())
}

/// Keep only the files of the folder now open.
pub fn retain_file_cache(paths: &[std::path::PathBuf]) {
    let keep: std::collections::HashSet<&std::path::PathBuf> = paths.iter().collect();
    let mut gone = Vec::new();
    if let Some(c) = FILES.lock().unwrap().as_mut() {
        let out: Vec<std::path::PathBuf> = c.map.keys().filter(|p| !keep.contains(p)).cloned().collect();
        gone.extend(out.iter().filter_map(|p| c.map.remove(p)));
        c.bytes = c.map.values().map(|k| k.data.len() as u64).sum();
    }
    free_later(gone);
}

/// (files kept, bytes)
pub fn file_cache_size() -> (usize, u64) {
    FILES.lock().unwrap().as_ref().map_or((0, 0), |c| (c.map.len(), c.bytes))
}

/// Let the files kept in RAM go because memory could not be had: called by the allocator (so it must
/// not wait for a lock this thread may hold, nor write to the log). True when there were any.
pub fn give_way() -> bool {
    for _ in 0..50 {
        if let Ok(mut g) = FILES.try_lock() {
            let had = g.take();
            drop(g);
            return had.is_some_and(|c| !c.map.is_empty());
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    false
}

/// Bytes the files kept may take, `free` bytes being free with `kept` of them in RAM.
fn room_for_files(free: u64, kept: u64) -> u64 {
    // free RAM counts what is kept already
    let pool = free + kept;
    // (test: env SFS_KEEP_FREE_MB in place of the 8 GB)
    let keep_free = std::env::var("SFS_KEEP_FREE_MB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(KEEP_FREE, |mb| mb << 20);
    let part = if crate::gpu::careful() { 0.3 } else { 0.6 };
    ((pool as f64 * part) as u64).min(pool.saturating_sub(keep_free))
}

/// What came from the disk (not from RAM) since `disk_note_start`.
struct DiskUse {
    files: usize,
    bytes: u64,
    /// time at least one file was being read
    busy: std::time::Duration,
    active: usize,
    since: Option<std::time::Instant>,
    /// end of the last read
    last: Option<std::time::Instant>,
}

static DISK: std::sync::Mutex<DiskUse> = std::sync::Mutex::new(DiskUse { files: 0, bytes: 0, busy: std::time::Duration::ZERO, active: 0, since: None, last: None });

/// Counts one read while it is held.
struct Reading(u64);

impl Reading {
    fn start() -> Reading {
        let mut d = DISK.lock().unwrap();
        d.active += 1;
        if d.active == 1 {
            d.since = Some(std::time::Instant::now());
        }
        Reading(0)
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        let mut d = DISK.lock().unwrap();
        d.active -= 1;
        d.files += (self.0 > 0) as usize;
        d.bytes += self.0;
        d.last = Some(std::time::Instant::now());
        if d.active == 0 {
            if let Some(t) = d.since.take() {
                d.busy += t.elapsed();
            }
        }
    }
}

/// Count the reads from the disk anew.
pub fn disk_use_start() {
    let mut d = DISK.lock().unwrap();
    (d.files, d.bytes, d.busy) = (0, 0, std::time::Duration::ZERO);
    if d.active > 0 {
        d.since = Some(std::time::Instant::now());
    }
}

impl DiskUse {
    /// MB per second while reading
    fn rate(&self) -> f64 {
        let t = self.busy + self.since.map_or(std::time::Duration::ZERO, |t| t.elapsed());
        self.bytes as f64 / 1e6 / t.as_secs_f64().max(1e-3)
    }
}

/// Reads from the disk since `disk_use_start`, for the log.
pub fn disk_use() -> String {
    let d = DISK.lock().unwrap();
    format!("{} files, {:.1} GB from the disk in {:.1} s ({:.0} MB/s)", d.files, d.bytes as f64 / 1e9, d.busy.as_secs_f64(), if d.files > 0 { d.rate() } else { 0.0 })
}

/// For the progress line: the speed of the disk while files are coming from it (so that it can be
/// seen what a slow stack waits for), else nothing.
pub fn disk_note() -> String {
    let d = DISK.lock().unwrap();
    if d.files < 4 || !(d.active > 0 || d.last.is_some_and(|t| t.elapsed().as_millis() < 500)) {
        return String::new();
    }
    crate::trf!("　ディスクから読み込み中 {:.0} MB/s", "  reading from the disk, {:.0} MB/s", d.rate())
}

/// Read the files into RAM ahead of the stack, one after another, while there is room, until
/// `stop`. `done` counts the files that are there.
pub fn read_ahead(paths: &[std::path::PathBuf], stop: &std::sync::atomic::AtomicBool, done: &std::sync::atomic::AtomicUsize) {
    use std::sync::atomic::Ordering::Relaxed;
    disk_use_start();
    for p in paths {
        if stop.load(Relaxed) || !FILES_ON.load(Relaxed) {
            break;
        }
        if kept(p).is_none() {
            let len = std::fs::metadata(p).map_or(0, |m| m.len());
            let have = file_cache_size().1;
            // (nothing is thrown out for a file read ahead)
            if crate::sysmem::spare().is_none_or(|a| have + len > room_for_files(a, have)) {
                // as far as it goes: nothing more is on its way
                crate::gpu::log(&format!("read ahead: {} of {} files, no more room in RAM; {}", done.load(Relaxed), paths.len(), disk_use()));
                done.store(paths.len(), Relaxed);
                return;
            }
            let _ = file_bytes(p);
        }
        done.fetch_add(1, Relaxed);
    }
    crate::gpu::log(&format!("read ahead: {} of {} files in RAM; {}", done.load(Relaxed), paths.len(), disk_use()));
}

/// One large file at a time from a disk whose head has to move.
static HEAD: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn file_bytes(path: &Path) -> Result<std::sync::Arc<Vec<u8>>, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (len, mtime) = (meta.len(), meta.modified().ok());
    let on = FILES_ON.load(std::sync::atomic::Ordering::Relaxed);
    let held = || {
        let mut g = FILES.lock().unwrap();
        let c = g.as_mut()?;
        c.tick += 1;
        let t = c.tick;
        let k = c.map.get_mut(path).filter(|k| k.len == len && k.mtime == mtime)?;
        k.used = t;
        Some(k.data.clone())
    };
    if let Some(d) = held().filter(|_| on) {
        return Ok(d);
    }
    let turn = crate::disk::one_at_a_time(path).then(|| HEAD.lock().unwrap_or_else(|e| e.into_inner()));
    // (read by another thread while this one waited for its turn)
    if let Some(d) = held().filter(|_| on && turn.is_some()) {
        return Ok(d);
    }
    let mut reading = Reading::start();
    let mut v: Vec<u8> = Vec::new();
    v.try_reserve_exact(len as usize).map_err(|_| crate::trf!("メモリが足りません（{:.1} GB を確保できませんでした）", "Out of memory (could not allocate {:.1} GB)", len as f64 / 1e9))?;
    File::open(path).and_then(|mut f| f.read_to_end(&mut v)).map_err(|e| format!("{}: {e}", path.display()))?;
    reading.0 = v.len() as u64;
    drop(reading);
    let data = std::sync::Arc::new(v);
    if on {
        let free = crate::sysmem::spare();
        let mut g = FILES.lock().unwrap();
        let c = g.get_or_insert_with(|| FileCache { map: Default::default(), bytes: 0, tick: 0 });
        if let Some(free) = free {
            let room = room_for_files(free, c.bytes);
            let need = data.len() as u64;
            while c.bytes + need > room && !c.map.is_empty() {
                let oldest = c.map.iter().min_by_key(|(_, k)| k.used).map(|(p, _)| p.clone()).unwrap();
                if let Some(k) = c.map.remove(&oldest) {
                    c.bytes -= k.data.len() as u64;
                }
            }
            if c.bytes + need <= room {
                c.tick += 1;
                let used = c.tick;
                c.bytes += need;
                if let Some(old) = c.map.insert(path.to_path_buf(), Kept { len, mtime, data: data.clone(), used }) {
                    c.bytes -= old.data.len() as u64;
                }
            }
        }
    }
    Ok(data)
}

/// Shortest side of an image that is read (pixels).
const MIN_SIDE: i64 = 16;

/// An image file in RAM with its header understood, its values not decoded yet.
struct Opened {
    header: Header,
    w: usize,
    h: usize,
    planes: usize,
    bitpix: i64,
    bzero: f64,
    bscale: f64,
    file: std::sync::Arc<Vec<u8>>,
    /// where the values begin, and how many bytes they are
    start: usize,
    bytes: usize,
}

fn open_image(path: &Path) -> Result<Opened, String> {
    let file = file_bytes(path)?;
    let mut f = std::io::Cursor::new(&file[..]);
    let (header, _) = read_header_from(&mut f)?;
    let bitpix = header.get_i64("BITPIX").ok_or(crate::i18n::tr("BITPIXがありません", "BITPIX is missing"))?;
    let naxis = header.get_i64("NAXIS").unwrap_or(0);
    if naxis < 2 {
        return Err(crate::i18n::tr("2次元画像ではありません", "Not a 2-D image").into());
    }
    // (before the loop over the axes: a broken count of millions would keep it busy for hours)
    if naxis > 9 {
        return Err(crate::trf!("未対応の次元数です (NAXIS={})", "Unsupported number of axes (NAXIS={})", naxis));
    }
    if naxis > 3 && (4..=naxis).any(|k| header.get_i64(&format!("NAXIS{k}")).unwrap_or(1) > 1) {
        return Err(crate::trf!("未対応の次元数です (NAXIS={})", "Unsupported number of axes (NAXIS={})", naxis));
    }
    let axis = |k: &str| header.get_i64(k).unwrap_or(0);
    let (w, h) = (axis("NAXIS1"), axis("NAXIS2"));
    let planes = if naxis >= 3 { header.get_i64("NAXIS3").unwrap_or(1) } else { 1 };
    if w <= 0 || h <= 0 || planes <= 0 {
        return Err(crate::i18n::tr("画像サイズが0です", "Image size is 0").into());
    }
    // no camera makes such a strip; the detection and the half-size images need a few pixels
    if w < MIN_SIDE || h < MIN_SIDE {
        return Err(crate::trf!("画像が小さすぎます ({}×{})", "Image too small ({}x{})", w, h));
    }
    // a broken header must not ask for an absurd amount of memory: the data has to be in the file
    const MAX_SIDE: i64 = 100_000;
    if w > MAX_SIDE || h > MAX_SIDE || planes > 4 {
        return Err(crate::trf!("画像サイズが大きすぎます ({}×{}×{})", "Image too large ({}x{}x{})", w, h, planes));
    }
    let (w, h, planes) = (w as usize, h as usize, planes as usize);
    let bpp = match bitpix {
        8 | 16 | 32 | -32 | -64 => (bitpix.unsigned_abs() / 8) as usize,
        _ => return Err(crate::trf!("未対応のBITPIX: {}", "Unsupported BITPIX: {}", bitpix)),
    };
    let n = w.checked_mul(h).and_then(|x| x.checked_mul(planes)).ok_or(crate::i18n::tr("画像サイズが大きすぎます", "Image too large"))?;
    let bytes = n.checked_mul(bpp).ok_or(crate::i18n::tr("画像サイズが大きすぎます", "Image too large"))?;
    let start = f.position() as usize;
    let file_len = (file.len() - start.min(file.len())) as u64;
    if (bytes as u64) > file_len {
        return Err(crate::trf!("ファイルが短すぎます（画像データ {} MB、ファイル {} MB）", "File too short (image data {} MB, file {} MB)", bytes >> 20, file_len >> 20));
    }
    let bzero = header.get_f64("BZERO").unwrap_or(0.0);
    let bscale = header.get_f64("BSCALE").unwrap_or(1.0);
    Ok(Opened { header, w, h, planes, bitpix, bzero, bscale, file, start, bytes })
}

/// A 16-bit image as it is in its file: big-endian values, `table` gives what each stands for.
pub struct Image16 {
    pub header: Header,
    pub w: usize,
    pub h: usize,
    pub planes: usize,
    pub file: std::sync::Arc<Vec<u8>>,
    /// first byte of the values
    pub start: usize,
    pub table: std::sync::Arc<Table16>,
}

/// The value (as `read_fits` gives it) of each of the 65536 16-bit numbers, for a BZERO and BSCALE.
pub struct Table16 {
    pub key: (u64, u64),
    pub v: Vec<f32>,
}

impl Image16 {
    /// The value at a position (planar).
    pub fn at(&self, i: usize) -> f32 {
        let b = self.start + 2 * i;
        self.table.v[u16::from_be_bytes([self.file[b], self.file[b + 1]]) as usize]
    }
}

fn value16(v: u16, bzero: f64, bscale: f64) -> f32 {
    // unsigned 16 if BZERO=32768, otherwise signed
    let range = if (bzero - 32768.0).abs() < 0.5 { 65535.0 } else { 32767.0 };
    let x = ((v as i16 as f64 * bscale + bzero) / range) as f32;
    if x.is_finite() { x } else { 0.0 }
}

fn table16(bzero: f64, bscale: f64) -> std::sync::Arc<Table16> {
    // (the frames of a folder share one)
    static LAST: std::sync::Mutex<Option<std::sync::Arc<Table16>>> = std::sync::Mutex::new(None);
    let key = (bzero.to_bits(), bscale.to_bits());
    let mut g = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = g.as_ref().filter(|t| t.key == key) {
        return t.clone();
    }
    let t = std::sync::Arc::new(Table16 { key, v: (0..=u16::MAX).map(|v| value16(v, bzero, bscale)).collect() });
    *g = Some(t.clone());
    t
}

/// The image undecoded; None when it is not one of 16 bits (`read_fits` reads those).
pub fn read_fits16(path: &Path) -> Result<Option<Image16>, String> {
    let o = open_image(path)?;
    if o.bitpix != 16 {
        return Ok(None);
    }
    let table = table16(o.bzero, o.bscale);
    Ok(Some(Image16 { header: o.header, w: o.w, h: o.h, planes: o.planes, file: o.file, start: o.start, table }))
}

pub fn read_fits(path: &Path) -> Result<FitsImage, String> {
    let Opened { header, w, h, planes, bitpix, bzero, bscale, file, start, bytes } = open_image(path)?;
    let n = w * h * planes;
    // the data straight from the file in RAM (no copy)
    let raw = &file[start..start + bytes];

    // Normalization to ~[0,1]; values that are none (NaN, infinite) become 0
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let mut data: Vec<f32> = Vec::new();
    data.try_reserve_exact(n).map_err(|_| {
        crate::trf!("メモリが足りません（{:.1} GB を確保できませんでした）", "Out of memory (could not allocate {:.1} GB)", (n * 4) as f64 / 1e9)
    })?;
    match bitpix {
        8 => data.extend(raw.iter().map(|&b| finite(((b as f64 * bscale + bzero) / 255.0) as f32))),
        16 => {
            if n >= 1 << 18 {
                // a table of the 65536 possible values instead of a division per pixel
                let table = table16(bzero, bscale);
                let table: &[f32; 65536] = table.v.as_slice().try_into().unwrap();
                data.extend(raw.chunks_exact(2).map(|c| table[u16::from_be_bytes([c[0], c[1]]) as usize]))
            } else {
                data.extend(raw.chunks_exact(2).map(|c| value16(u16::from_be_bytes([c[0], c[1]]), bzero, bscale)))
            }
        }
        32 => {
            let range = if (bzero - 2147483648.0).abs() < 1.0 { 4294967295.0 } else { 2147483647.0 };
            data.extend(raw.chunks_exact(4).map(|c| finite(((i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64 * bscale + bzero) / range) as f32)))
        }
        -32 => data.extend(raw.chunks_exact(4).map(|c| finite((f32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64 * bscale + bzero) as f32))),
        -64 => data.extend(raw.chunks_exact(8).map(|c| finite((f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) * bscale + bzero) as f32))),
        _ => return Err(crate::trf!("未対応のBITPIX: {}", "Unsupported BITPIX: {}", bitpix)),
    }
    if bitpix < 0 {
        // Float data: if it looks like 0..65535 ADU, rescale.
        let mut mx = 0f32;
        for &v in data.iter().step_by(97) {
            if v > mx {
                mx = v;
            }
        }
        if mx > 2.0 {
            let s = if mx <= 65535.5 { 65535.0 } else { mx };
            for v in data.iter_mut() {
                *v /= s;
            }
        }
    }
    Ok(FitsImage { header, w, h, planes, data })
}

/// FITS headers are printable ASCII only (0x20..0x7E); anything else becomes '_'
fn fits_ascii(s: &str) -> String {
    s.chars().map(|c| if (' '..='~').contains(&c) { c } else { '_' }).collect()
}

/// One 80-byte header card (always exactly 80 ASCII bytes). Numbers and logicals are right-aligned
/// to column 30, strings start at column 11 (FITS fixed format).
fn card_line(key: &str, value: &str, comment: &str) -> String {
    let v = fits_ascii(value);
    let mut s = if v.starts_with('\'') { format!("{:<8}= {}", fits_ascii(key), v) } else { format!("{:<8}= {:>20}", fits_ascii(key), v) };
    if !comment.is_empty() {
        s.push_str(" / ");
        s.push_str(&fits_ascii(comment));
    }
    s.truncate(80); // ASCII: bytes == chars
    while s.len() < 80 {
        s.push(' ');
    }
    s
}

/// HISTORY / COMMENT text: free text from column 9, split over as many cards as needed (72
/// characters each, at spaces where possible).
fn text_cards(key: &str, text: &str) -> Vec<String> {
    let t = fits_ascii(text);
    let mut out = Vec::new();
    let mut rest = t.trim();
    while !rest.is_empty() {
        let cut = if rest.len() <= 72 { rest.len() } else { rest[..72].rfind(' ').filter(|&i| i > 30).unwrap_or(72) };
        let mut s = format!("{:<8}{}", key, rest[..cut].trim_end());
        while s.len() < 80 {
            s.push(' ');
        }
        out.push(s);
        rest = rest[cut..].trim_start();
    }
    out
}

/// String-valued card; the value is shortened so that the closing quote stays inside the card.
fn card_str(key: &str, value: &str, comment: &str) -> String {
    let mut v = fits_ascii(value).replace('\'', "''");
    // 80 - "KEYWORD = " (10) - two quotes = 68 characters for the value
    if v.len() > 68 {
        v.truncate(68);
        // do not cut an escaped quote in half
        if v.ends_with('\'') && !v.ends_with("''") {
            v.pop();
        }
    }
    card_line(key, &format!("'{:<8}'", v), comment)
}

/// Write float32 FITS (planar data, values in [0,1]).
/// Header cards of the reference frame that still describe a stacked result, to copy into it:
/// target, optics, camera, filter, site. `pixel_scale` = output pixels per reference pixel side
/// (0.5 for drizzle x2, 2 for super-pixel): the pixel size cards are multiplied by it, so that
/// focal length and pixel size still give the right image scale (plate solving, colour calibration).
/// Not copied: BAYERPAT and the like (the result is already RGB), per-exposure values handled by the
/// caller (EXPTIME, DATE-OBS, ...), and data layout.
pub fn carry_cards(h: &Header, pixel_scale: f64) -> Vec<(String, String, bool)> {
    const TEXT: &[&str] = &["OBJECT", "TELESCOP", "OBSERVER", "FILTER", "IMAGETYP", "OBJCTRA", "OBJCTDEC", "SITENAME"];
    const NUM: &[&str] = &[
        "FOCALLEN", "FOCRATIO", "APTDIA", "APTAREA", "GAIN", "OFFSET", "EGAIN", "ISOSPEED", "CCD-TEMP", "SET-TEMP",
        "XBINNING", "YBINNING", "SITELAT", "SITELONG", "SITEELEV", "EQUINOX", "APERTURE", "FOCUSPOS", "EXPOSURE",
    ];
    const PIX: &[&str] = &["XPIXSZ", "YPIXSZ", "PIXSIZE1", "PIXSIZE2", "PIXSIZE"];
    let mut out = Vec::new();
    for (k, v) in &h.cards {
        let k = k.to_ascii_uppercase();
        if out.iter().any(|(o, _, _): &(String, String, bool)| *o == k) {
            continue;
        }
        let v = v.trim();
        if v.is_empty() {
            continue;
        }
        let num = v.replace('D', "E").parse::<f64>().ok();
        if TEXT.contains(&k.as_str()) {
            out.push((k, v.to_string(), true));
        } else if PIX.contains(&k.as_str()) {
            if let Some(x) = num {
                let y = x * pixel_scale;
                out.push((k, format!("{}", (y * 1e6).round() / 1e6), false));
            }
        } else if k == "EXPOSURE" {
            // in seconds, like EXPTIME (the comment that named ms is not carried)
            if let Some(x) = num {
                out.push((k.clone(), format!("{}", x * h.time_unit(&k)), false));
            }
        } else if NUM.contains(&k.as_str()) {
            // a number stays a number; some programs write e.g. SITELAT as text
            match num {
                Some(_) => out.push((k, v.to_string(), false)),
                None => out.push((k, v.to_string(), true)),
            }
        }
    }
    out
}

pub fn write_fits_f32(
    path: &Path,
    w: usize,
    h: usize,
    planes: usize,
    data: &[f32],
    extra: &[(String, String, bool)], // key, value, is_string
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut f = BufWriter::new(f);
    let mut cards = vec![
        card_line("SIMPLE", "T", "conforms to FITS standard"),
        card_line("BITPIX", "-32", "32-bit float"),
        card_line("NAXIS", if planes > 1 { "3" } else { "2" }, ""),
        card_line("NAXIS1", &w.to_string(), ""),
        card_line("NAXIS2", &h.to_string(), ""),
    ];
    if planes > 1 {
        cards.push(card_line("NAXIS3", &planes.to_string(), ""));
    }
    cards.push(card_line("BZERO", "0.0", ""));
    cards.push(card_line("BSCALE", "1.0", ""));
    for (k, v, is_str) in extra {
        if k == "HISTORY" || k == "COMMENT" {
            cards.extend(text_cards(k, v));
        } else {
            cards.push(if *is_str { card_str(k, v, "") } else { card_line(k, v, "") });
        }
    }
    if !extra.iter().any(|(k, _, _)| k.eq_ignore_ascii_case("CREATOR")) {
        cards.push(card_str("CREATOR", "Smart FITS Stacker", ""));
    }
    let mut end = "END".to_string();
    while end.len() < 80 {
        end.push(' ');
    }
    cards.push(end);
    let mut hdr = cards.concat().into_bytes();
    while hdr.len() % 2880 != 0 {
        hdr.push(b' ');
    }
    f.write_all(&hdr).map_err(|e| e.to_string())?;
    // big-endian floats, written in chunks (no second full-size copy of the image)
    let mut buf = Vec::with_capacity(1 << 20);
    for chunk in data.chunks(1 << 18) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_be_bytes());
        }
        f.write_all(&buf).map_err(|e| e.to_string())?;
    }
    let pad = (2880 - (data.len() * 4) % 2880) % 2880;
    f.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?;
    f.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Write 16-bit RGB (or gray) TIFF from planar [0,1] data.
pub fn write_tiff16(path: &Path, w: usize, h: usize, planes: usize, data: &[f32]) -> Result<(), String> {
    use tiff::encoder::{colortype, TiffEncoder};
    let f = File::create(path).map_err(|e| e.to_string())?;
    let mut enc = TiffEncoder::new(BufWriter::new(f)).map_err(|e| e.to_string())?;
    let q = |v: f32| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
    if planes >= 3 {
        let n = w * h;
        let mut buf = vec![0u16; n * 3];
        for i in 0..n {
            buf[i * 3] = q(data[i]);
            buf[i * 3 + 1] = q(data[n + i]);
            buf[i * 3 + 2] = q(data[2 * n + i]);
        }
        enc.write_image::<colortype::RGB16>(w as u32, h as u32, &buf).map_err(|e| e.to_string())?;
    } else {
        let buf: Vec<u16> = data[..w * h].iter().map(|&v| q(v)).collect();
        enc.write_image::<colortype::Gray16>(w as u32, h as u32, &buf).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_are_80_ascii_bytes() {
        for c in [
            card_line("NAXIS1", "2160", ""),
            card_line("EXPTIME", "60.000", "a comment that is far too long to fit into one header card at all"),
            card_str("OBJECT", "M 42 オリオン大星雲", ""),
            card_str("PATH", &"x".repeat(200), ""),
            card_str("Q", &"'".repeat(100), ""),
        ] {
            assert_eq!(c.len(), 80, "{c}");
            assert!(c.bytes().all(|b| (0x20..=0x7e).contains(&b)), "{c}");
        }
        // a string card keeps its closing quote
        let c = card_str("PATH", &"x".repeat(200), "");
        assert_eq!(c.trim_end().chars().last(), Some('\''));
    }

    #[test]
    fn carry_cards_scales_pixel_size() {
        let mut h = Header::default();
        for (k, v) in [("OBJECT", "NGC 2244"), ("FOCALLEN", "160"), ("XPIXSZ", "2.9"), ("YPIXSZ", "2.9"), ("FILTER", "LP"), ("GAIN", "80"), ("BAYERPAT", "GRBG"), ("SITELAT", "+35 40 00"), ("EXPTIME", "60")] {
            h.cards.push((k.to_string(), v.to_string()));
        }
        let c = carry_cards(&h, 0.5);
        let get = |k: &str| c.iter().find(|x| x.0 == k).map(|x| (x.1.clone(), x.2));
        assert_eq!(get("OBJECT"), Some(("NGC 2244".into(), true)));
        assert_eq!(get("FOCALLEN"), Some(("160".into(), false)));
        assert_eq!(get("XPIXSZ"), Some(("1.45".into(), false)));
        assert_eq!(get("YPIXSZ"), Some(("1.45".into(), false)));
        assert_eq!(get("FILTER"), Some(("LP".into(), true)));
        assert_eq!(get("GAIN"), Some(("80".into(), false)));
        assert_eq!(get("SITELAT"), Some(("+35 40 00".into(), true)));
        assert_eq!(get("BAYERPAT"), None);
        assert_eq!(get("EXPTIME"), None);
    }

    #[test]
    fn history_text_is_written_and_read_back() {
        let p = std::env::temp_dir().join("sfs_history_test.fits");
        let long = "Smart FITS Stacker 0.7.8: strictness standard, 680 of 812 files used, DRIZZLE KAPPA-SIGMA 2.5, a long note to wrap";
        let extra = vec![("SFSSTRCT".to_string(), "STANDARD".to_string(), true), ("HISTORY".to_string(), long.to_string(), true)];
        write_fits_f32(&p, 4, 4, 1, &vec![0.1f32; 16], &extra).unwrap();
        let b = std::fs::read(&p).unwrap();
        let hdr = String::from_utf8_lossy(&b[..2880]).to_string();
        let cards: Vec<&str> = (0..36).map(|i| &hdr[i * 80..(i + 1) * 80]).collect();
        let hist: Vec<&&str> = cards.iter().filter(|c| c.starts_with("HISTORY ")).collect();
        assert_eq!(hist.len(), 2);
        let joined: String = hist.iter().map(|c| c[8..].trim_end()).collect::<Vec<_>>().join(" ");
        assert_eq!(joined, long);
        let (h, _) = read_header(&p).unwrap();
        assert_eq!(h.get("SFSSTRCT").as_deref(), Some("STANDARD"));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn non_ascii_header_is_refused_not_a_panic() {
        let p = std::env::temp_dir().join("sfs_jpeg_test.fits");
        let mut b = vec![0xFFu8, 0xD8, 0xFF, 0xE0];
        b.extend((0..4000).map(|i| (i * 37 % 251) as u8 | 0x80));
        std::fs::write(&p, &b).unwrap();
        assert!(read_fits(&p).is_err());
        assert!(read_header(&p).is_err());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn absurd_number_of_axes_is_refused_at_once() {
        let p = std::env::temp_dir().join("sfs_naxis_test.fits");
        write_fits_f32(&p, 64, 64, 1, &vec![0.25f32; 64 * 64], &[]).unwrap();
        let b = String::from_utf8_lossy(&std::fs::read(&p).unwrap()[..2880]).to_string();
        let i = b.find("NAXIS   =").unwrap();
        let mut raw = std::fs::read(&p).unwrap();
        raw[i..i + 80].copy_from_slice(card_line("NAXIS", "2000000000", "").as_bytes());
        std::fs::write(&p, &raw).unwrap();
        let t = std::time::Instant::now();
        assert!(read_fits(&p).is_err() && t.elapsed().as_secs_f64() < 1.0);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn broken_files_are_refused() {
        let dir = std::env::temp_dir();
        let p = dir.join("sfs_trunc_test.fits");
        let data = vec![0.25f32; 64 * 64 * 3];
        write_fits_f32(&p, 64, 64, 3, &data, &[]).unwrap();
        assert!(read_fits(&p).is_ok());
        // cut the data short
        let b = std::fs::read(&p).unwrap();
        std::fs::write(&p, &b[..b.len() - 40000]).unwrap();
        assert!(read_fits(&p).is_err());
        // absurd size in the header
        let mut b2 = b.clone();
        let hdr = String::from_utf8_lossy(&b2[..2880]).to_string();
        let i = hdr.find("NAXIS1").unwrap();
        let card = format!("{:<8}= {:>20}", "NAXIS1", 2_000_000_000i64);
        b2[i..i + card.len()].copy_from_slice(card.as_bytes());
        std::fs::write(&p, &b2).unwrap();
        assert!(read_fits(&p).is_err());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn write_read_roundtrip_single_creator() {
        let dir = std::env::temp_dir().join(format!("fitstack_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.fits");
        let (w, h) = (23, 17);
        let data: Vec<f32> = (0..w * h * 3).map(|i| i as f32 / 100.0).collect();
        let extra = vec![("CREATOR".to_string(), "FitStack test".to_string(), true), ("OBJECT".to_string(), "M 42".to_string(), true)];
        write_fits_f32(&p, w, h, 3, &data, &extra).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(bytes.len() % 2880, 0);
        let hdr = String::from_utf8_lossy(&bytes[..2880]);
        assert_eq!(hdr.matches("CREATOR =").count(), 1);
        let img = read_fits(&p).unwrap();
        assert_eq!((img.w, img.h, img.planes), (w, h, 3));
        assert_eq!(img.header.get_str("OBJECT").as_deref(), Some("M 42"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tiff16_writes_rgb() {
        let dir = std::env::temp_dir().join(format!("fitstack_tiff_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.tif");
        let (w, h) = (9, 4);
        let data: Vec<f32> = (0..w * h * 3).map(|i| i as f32 / (w * h * 3) as f32).collect();
        write_tiff16(&p, w, h, 3, &data).unwrap();
        let b = std::fs::read(&p).unwrap();
        assert_eq!(&b[..4], b"II*\0");
        assert!(b.len() >= w * h * 3 * 2);
        if let Ok(keep) = std::env::var("FITSTACK_KEEP_TIFF") {
            std::fs::copy(&p, keep).unwrap();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
