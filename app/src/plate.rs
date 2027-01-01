//! Plate solving: the frames are aligned on the star catalogue (Gaia DR3; `fitstack_core::sky`).
//! The parts of it they show come from the network the first time and are kept on disk.
//!
//! ESA's Gaia archive, where the catalogue comes from, is asked first; the VizieR servers stand in
//! when it does not answer. (VizieR in Strasbourg was off the net from November 2026 on, and CDS
//! itself points to ESA for Gaia; not every mirror has this catalogue.)
//!
//! This is the only place where the program uses the network, and only after the user agreed to it
//! (`App::net_ok`). What is sent: the centre, the radius and the magnitude limit of the field.

use fitstack_core::gpu::log;
use fitstack_core::i18n::{cancelled, tr};
use fitstack_core::pipeline::{frame_time, FrameInfo};
use fitstack_core::wcs::{self, CatQuery, CatStar, CAT_MAX_ROWS};
use fitstack_core::{sky, trf};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Where the catalogue is asked for, in this order: (server, ESA's archive or VizieR).
pub const HOSTS: [(&str, bool); 4] =
    [("gea.esac.esa.int", true), ("vizier.idia.ac.za", false), ("vizier.cfa.harvard.edu", false), ("vizier.cds.unistra.fr", false)];

/// Longest wait for one server's reply.
const MAX_WAIT_S: u64 = 75;
/// More than this is no star list (50000 rows are about 4 MB).
const MAX_BYTES: usize = 64 << 20;

fn catalogue_dir() -> PathBuf {
    crate::cache_dir().with_file_name("stars")
}

/// Where the requests go. Test servers (SFS_VIZIER=http://127.0.0.1:8099,... in place of the hosts,
/// in their order; the last one stands for the rest) count only with SFS_DEBUG=1 (see `DEBUG_ENV`).
fn base_urls() -> Vec<(String, bool)> {
    let test = std::env::var("SFS_VIZIER").ok();
    let t: Vec<&str> = test.as_deref().map(|s| s.split(',').collect()).unwrap_or_default();
    HOSTS
        .iter()
        .enumerate()
        .map(|(i, &(h, esa))| (t.get(i).or(t.last()).map_or_else(|| format!("https://{h}"), |u| u.to_string()), esa))
        .collect()
}

fn net_err(what: &str) -> String {
    trf!("星表サーバーにつながりません（{what}）", "Cannot reach the star catalogue server ({what})")
}

/// GET through Windows' own HTTP client (its proxy settings and certificates).
#[cfg(windows)]
fn get(url: &str) -> Result<Vec<u8>, String> {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::Networking::WinHttp::*;
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain([0]).collect() };
    let (tls, rest) = match url.strip_prefix("https://") {
        Some(r) => (true, r),
        None => (false, url.strip_prefix("http://").ok_or("url")?),
    };
    let (host, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    let (host, port) = match host.split_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().map_err(|e| e.to_string())?),
        None => (host, if tls { 443 } else { 80 }),
    };
    struct H(*mut core::ffi::c_void);
    impl Drop for H {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: a handle this function opened, closed once
                unsafe { WinHttpCloseHandle(self.0) };
            }
        }
    }
    // SAFETY: WinHTTP calls on handles checked for null, with buffers that outlive each call
    unsafe {
        let fail = |step: &str| net_err(&format!("{step} {}", GetLastError()));
        let agent = wide(concat!("SmartFITSStacker/", env!("CARGO_PKG_VERSION")));
        let s = H(WinHttpOpen(agent.as_ptr(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, std::ptr::null(), std::ptr::null(), 0));
        if s.0.is_null() {
            return Err(fail("open"));
        }
        // name, connect, send, receive (ms): a query of a dense field takes the server a while
        WinHttpSetTimeouts(s.0, 15_000, 15_000, 30_000, 65_000);
        let c = H(WinHttpConnect(s.0, wide(host).as_ptr(), port, 0));
        if c.0.is_null() {
            return Err(fail("connect"));
        }
        let r = H(WinHttpOpenRequest(
            c.0,
            wide("GET").as_ptr(),
            wide(path).as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            // the path is sent as written (already escaped)
            WINHTTP_FLAG_ESCAPE_DISABLE | if tls { WINHTTP_FLAG_SECURE } else { 0 },
        ));
        if r.0.is_null() {
            return Err(fail("request"));
        }
        if WinHttpSendRequest(r.0, std::ptr::null(), 0, std::ptr::null(), 0, 0, 0) == 0 {
            return Err(fail("send"));
        }
        if WinHttpReceiveResponse(r.0, std::ptr::null_mut()) == 0 {
            return Err(fail("receive"));
        }
        let number = |what: u32| -> Option<u32> {
            let (mut v, mut n) = (0u32, 4u32);
            let ok = WinHttpQueryHeaders(
                r.0,
                what | WINHTTP_QUERY_FLAG_NUMBER,
                std::ptr::null(),
                &mut v as *mut u32 as *mut core::ffi::c_void,
                &mut n,
                std::ptr::null_mut(),
            );
            (ok != 0).then_some(v)
        };
        match number(WINHTTP_QUERY_STATUS_CODE) {
            Some(200) => {}
            st => return Err(net_err(&format!("HTTP {}", st.unwrap_or(0)))),
        }
        let len = number(WINHTTP_QUERY_CONTENT_LENGTH);
        let mut out = Vec::new();
        let mut buf = vec![0u8; 1 << 16];
        loop {
            let mut n = 0u32;
            if WinHttpReadData(r.0, buf.as_mut_ptr() as *mut core::ffi::c_void, buf.len() as u32, &mut n) == 0 {
                return Err(fail("read"));
            }
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n as usize]);
            if out.len() > MAX_BYTES {
                return Err(net_err("size"));
            }
        }
        if len.is_some_and(|l| out.len() < l as usize) {
            return Err(net_err("cut short"));
        }
        Ok(out)
    }
}

/// The Linux build (tests) asks curl.
#[cfg(not(windows))]
fn get(url: &str) -> Result<Vec<u8>, String> {
    let o = std::process::Command::new("curl")
        .args(["-sS", "--fail", "-L", "--max-redirs", "5", "--connect-timeout", "15", "--max-time", "70", "--max-filesize", &MAX_BYTES.to_string(), url])
        .output()
        .map_err(|e| net_err(&e.to_string()))?;
    if o.status.success() {
        Ok(o.stdout)
    } else {
        Err(net_err(String::from_utf8_lossy(&o.stderr).trim()))
    }
}

/// `get` in a thread of its own, so that a cancel does not wait for the network.
fn get_text(url: String, cancel: &AtomicBool) -> Result<String, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(get(&url));
    });
    let t = std::time::Instant::now();
    loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(r) => return r.map(|b| String::from_utf8_lossy(&b).into_owned()),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Err(net_err("-")),
            Err(_) if cancel.load(Ordering::Relaxed) => return Err(cancelled()),
            Err(_) if t.elapsed().as_secs() > MAX_WAIT_S => return Err(net_err("timeout")),
            Err(_) => {}
        }
    }
}

/// The lists kept on disk.
fn kept_lists() -> Vec<(CatQuery, PathBuf)> {
    let mut v: Vec<(CatQuery, PathBuf)> = std::fs::read_dir(catalogue_dir())
        .map(|d| d.flatten().filter_map(|e| Some((CatQuery::from_file_name(&e.file_name().to_string_lossy())?, e.path()))).collect())
        .unwrap_or_default();
    v.sort_by(|a, b| a.1.cmp(&b.1));
    v
}

/// A kept list. None: damaged (then it is deleted, to be fetched again).
fn read_kept(p: &Path, year: f64) -> Option<Vec<CatStar>> {
    let v = std::fs::read_to_string(p).ok().and_then(|t| wcs::parse_stars(&t, year).ok()).filter(|v| !v.is_empty());
    match &v {
        Some(v) => log(&format!("plate solve: {} stars from {}", v.len(), p.display())),
        None => {
            log(&format!("plate solve: {} is damaged, deleted", p.display()));
            let _ = std::fs::remove_file(p);
        }
    }
    v
}

/// Seconds before a field no server gave is asked for again.
const AGAIN_S: u64 = 600;

/// Fields that could not be fetched a moment ago, and when.
fn failed() -> std::sync::MutexGuard<'static, Vec<(CatQuery, std::time::Instant)>> {
    static FAILED: std::sync::Mutex<Vec<(CatQuery, std::time::Instant)>> = std::sync::Mutex::new(Vec::new());
    FAILED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Ask for everything again at the next stack (the user switched plate solving on).
pub fn retry() {
    failed().clear();
}

/// The server is there but has too much to do.
fn busy(e: &str) -> bool {
    e.contains("503") || e.contains("429")
}

/// The stars for `q` from the first server that has them (then kept). `down`: servers (index in
/// `HOSTS`) that gave nothing in this alignment, not asked again in it. `have`: there are stars of
/// other parts of the frames' sky already; then only ESA is asked: the mirrors are slow (over a
/// minute) or gone, and the frames of a missing part mostly match on the parts beside it.
#[allow(clippy::too_many_arguments)]
fn catalogue(q: CatQuery, year: f64, have: bool, down: &mut Vec<usize>, part: &str, say: &dyn Fn(String), cancel: &AtomicBool) -> Result<Vec<CatStar>, String> {
    let mut why = String::new();
    for (k, ((base, esa), (host, _))) in base_urls().into_iter().zip(HOSTS).enumerate() {
        if down.contains(&k) || have && !esa {
            continue;
        }
        say(trf!("保存されていない範囲の星表（Gaia DR3）を取得しています {part}…（{host}）", "Fetching the star catalogue (Gaia DR3) for a part of the sky not kept yet {part}… ({host})"));
        // ESA refuses for a moment after a few queries in a row: once more, after a pause
        let mut r = fetch(&base, esa, q, year, cancel);
        for pause in [4, 10] {
            match &r {
                Err(e) if esa && busy(e) => log(&format!("plate solve: {host}: {e}; again in {pause} s")),
                _ => break,
            }
            for _ in 0..pause * 10 {
                if cancel.load(Ordering::Relaxed) {
                    return Err(cancelled());
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            r = fetch(&base, esa, q, year, cancel);
        }
        match r {
            Ok((q, txt, v)) => {
                keep(&catalogue_dir(), &q, &txt);
                return Ok(v);
            }
            Err(e) if cancel.load(Ordering::Relaxed) => return Err(e),
            Err(e) => {
                log(&format!("plate solve: {host}: {e}"));
                down.push(k);
                // the first server is the one that matters to the user
                if why.is_empty() {
                    why = e;
                }
            }
        }
    }
    Err(if why.is_empty() { net_err("-") } else { why })
}

/// The stars for `q` from one server: what was asked in the end, the reply and its stars.
fn fetch(base: &str, esa: bool, mut q: CatQuery, year: f64, cancel: &AtomicBool) -> Result<(CatQuery, String, Vec<CatStar>), String> {
    for _ in 0..6 {
        let url = format!("{base}{}", if esa { q.esa_path() } else { q.vizier_path() });
        log(&format!("plate solve: GET {url}"));
        let t = std::time::Instant::now();
        let txt = get_text(url, cancel)?;
        let v = wcs::parse_stars(&txt, year)?;
        log(&format!("plate solve: {} stars, {} bytes, {:.1} s", v.len(), txt.len(), t.elapsed().as_secs_f64()));
        if !esa && v.len() >= CAT_MAX_ROWS {
            // cut by the row limit: not the brightest ones (ESA's are sorted), so ask for fewer
            q.mag -= 1.0;
            continue;
        }
        // the fields asked for hold hundreds of stars: a mirror without this catalogue, or with its
        // database down, answers with an empty list
        if v.len() < 20 {
            return Err(tr("星表が空でした", "The star list was empty").into());
        }
        return Ok((q, txt, v));
    }
    Err(tr("星表の応答を読めませんでした", "The reply of the star catalogue could not be read").into())
}

/// Write the reply next to its final name first: a list cut by a crash is never read.
fn keep(dir: &Path, q: &CatQuery, txt: &str) {
    let p = dir.join(q.file_name());
    let tmp = p.with_extension("tmp");
    let r = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(&tmp, txt)).and_then(|_| std::fs::rename(&tmp, &p));
    if let Err(e) = r {
        let _ = std::fs::remove_file(&tmp);
        log(&format!("plate solve: could not keep {}: {e}", p.display()));
    }
}

/// Align the frames on the star catalogue: fetch (or read) the parts of it they show, and match
/// each frame. Returns the placement and the catalogue. Err: not possible, align by stars.
pub fn align(
    frames: &[Option<FrameInfo>],
    ref_idx: usize,
    mosaic: bool,
    say: &(dyn Fn(String) + Sync),
    progress: &(dyn Fn(usize, usize) + Sync),
    cancel: &AtomicBool,
) -> Result<(sky::Placed, Vec<CatStar>), String> {
    let year = frames[ref_idx].as_ref().and_then(frame_time).map_or(2026.0, |t| 1970.0 + t / 31_557_600.0);
    let mut down = Vec::new();
    let mut last = tr("ヘッダーに座標か焦点距離がありません", "no position or focal length in the header").to_string();
    // the header's pointing is usually good to a fraction of a degree; once more, wider, if not
    for margin in sky::MARGINS {
        let mut cat = Vec::new();
        // the lists kept on disk first; only the parts of the sky that none of them holds are fetched
        let q = loop {
            let kept = kept_lists();
            let (used, q) = sky::needed(frames, margin, &kept.iter().map(|k| k.0).collect::<Vec<_>>());
            let lists: Vec<_> = used.iter().map(|&i| read_kept(&kept[i].1, year)).collect();
            if lists.iter().all(|l| l.is_some()) {
                cat.extend(lists.into_iter().flatten().flatten());
                break q;
            }
            // (one was damaged and is gone now: looked at again without it. One that cannot be
            // deleted must not hold the stack here)
            if used.iter().zip(&lists).any(|(&i, l)| l.is_none() && kept[i].1.exists()) {
                cat.extend(lists.into_iter().flatten().flatten());
                break q;
            }
        };
        // what no server gave a moment ago is not asked for at every stack: its frames go by their stars
        failed().retain(|f| f.1.elapsed().as_secs() < AGAIN_S);
        let (skip, q): (Vec<_>, Vec<_>) = q.into_iter().partition(|q| failed().iter().any(|f| f.0.file_name() == q.file_name()));
        if !skip.is_empty() {
            log(&format!("plate solve: {} part(s) of the catalogue could not be fetched a moment ago, not asked for again yet", skip.len()));
            last = tr("星表を取得できなかったので、10分間は問い合わせません。すぐ試すときはプレートソルブを入れ直してください", "the star catalogue could not be fetched; not asked for again for 10 minutes. To try at once, switch plate solving off and on").into();
        }
        // one after another: ESA answered three requests at once with "service unavailable"
        let n = q.len();
        let mut told = false;
        for (k, q) in q.into_iter().enumerate() {
            let part = if n > 1 { format!("{}/{n}", k + 1) } else { String::new() };
            match catalogue(q, year, !cat.is_empty(), &mut down, &part, say, cancel) {
                Ok(v) => cat.extend(v),
                Err(_) if cancel.load(Ordering::Relaxed) => return Err(cancelled()),
                // the frames of that part go by the parts beside it, or by their stars
                Err(e) => {
                    failed().push((q, std::time::Instant::now()));
                    // (the first one says why; the later ones only that nobody is left to ask)
                    if !told {
                        last = e;
                        told = true;
                    }
                }
            }
        }
        if cat.is_empty() {
            break;
        }
        let cat = sky::unique(cat);
        match sky::align_on(frames, ref_idx, mosaic, &cat, margin, progress, cancel) {
            Ok(p) => return Ok((p, cat)),
            Err(_) if cancel.load(Ordering::Relaxed) => return Err(cancelled()),
            Err(e) => {
                log(&format!("star catalogue: the reference frame did not match (header good to {margin} deg assumed): {e}"));
                last = e;
            }
        }
    }
    Err(last)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against a test server: SFS_VIZIER=http://127.0.0.1:8099 cargo test -- --ignored fetch
    /// (its answers: a list, then errors; also run as a Windows program under Wine).
    #[test]
    #[ignore]
    fn fetch_from_test_server() {
        let q = CatQuery { ra: 38.75, dec: 61.58, radius: 1.5, mag: 11.0 };
        for (base, esa) in base_urls() {
            let r = fetch(&base, esa, q, 2026.0, &AtomicBool::new(false));
            println!("RESULT {base} {:?}", r.as_ref().map(|v| (v.2.len(), v.2[0])));
        }
    }
}
