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

/// `get` in a thread of its own, so that a cancel does not wait for the network. `wait`: seconds given
/// to the server (`MAX_WAIT_S`, less when none answered a moment ago).
fn get_text(url: String, wait: u64, cancel: &AtomicBool) -> Result<String, String> {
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
            Err(_) if t.elapsed().as_secs() > wait => return Err(net_err("timeout")),
            Err(_) => {}
        }
    }
}

/// Servers that did not answer (index in `HOSTS`): asked last, as a large mosaic asks several times
/// and each time out takes a minute. When none answers, the next alignment tries them all again.
fn down() -> std::sync::MutexGuard<'static, Vec<usize>> {
    static DOWN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    DOWN.lock().unwrap_or_else(|e| e.into_inner())
}

fn down_add(k: usize) {
    let mut d = down();
    if !d.contains(&k) {
        d.push(k);
    }
}

/// The stars for `q`: from a kept list that covers it, else from the first server that has them
/// (then kept).
fn catalogue(q: CatQuery, year: f64, wait: u64, say: &dyn Fn(String), cancel: &AtomicBool) -> Result<Vec<CatStar>, String> {
    let dir = catalogue_dir();
    let mut kept: Vec<(CatQuery, PathBuf)> = std::fs::read_dir(&dir)
        .map(|d| d.flatten().filter_map(|e| Some((CatQuery::from_file_name(&e.file_name().to_string_lossy())?, e.path()))).collect())
        .unwrap_or_default();
    kept.retain(|k| k.0.covers(&q));
    // the one with the least around the field
    kept.sort_by(|a, b| a.0.radius.total_cmp(&b.0.radius));
    for (_, p) in kept {
        if let Ok(v) = std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|t| wcs::parse_stars(&t, year)) {
            if !v.is_empty() {
                log(&format!("plate solve: {} stars from {}", v.len(), p.display()));
                return Ok(v);
            }
        }
        // damaged: fetched again
        let _ = std::fs::remove_file(&p);
    }
    let mut why = String::new();
    let down = down().clone();
    let mut order: Vec<_> = base_urls().into_iter().zip(HOSTS).enumerate().collect();
    order.sort_by_key(|(k, _)| down.contains(k));
    if down.len() == order.len() {
        // all of them, a moment ago (no connection): not again for every part of the sky
        return Err(net_err("-"));
    }
    for (k, ((base, esa), (host, _))) in order {
        say(trf!("星表（Gaia DR3）を取得しています…（{host}）", "Fetching the star catalogue (Gaia DR3)… ({host})"));
        match fetch(&base, esa, q, year, wait, cancel) {
            Ok((q, txt, v)) => {
                keep(&dir, &q, &txt);
                return Ok(v);
            }
            Err(e) if cancel.load(Ordering::Relaxed) => return Err(e),
            Err(e) => {
                log(&format!("plate solve: {host}: {e}"));
                down_add(k);
                // the first server is the one that matters to the user
                if why.is_empty() {
                    why = e;
                }
            }
        }
    }
    Err(why)
}

/// The stars for `q` from one server: what was asked in the end, the reply and its stars.
fn fetch(base: &str, esa: bool, mut q: CatQuery, year: f64, wait: u64, cancel: &AtomicBool) -> Result<(CatQuery, String, Vec<CatStar>), String> {
    for _ in 0..6 {
        let url = format!("{base}{}", if esa { q.esa_path() } else { q.vizier_path() });
        log(&format!("plate solve: GET {url}"));
        let t = std::time::Instant::now();
        let txt = get_text(url, wait, cancel)?;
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
    // no server answered the last time (no connection): asked again, as it may be back, but without
    // the long wait for each
    static SILENT: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    // (held for a moment only, never while the network is waited for)
    let silent = || SILENT.lock().unwrap_or_else(|e| e.into_inner());
    let short = silent().is_some_and(|t| t.elapsed().as_secs() < 600);
    let wait = if short { 10 } else { MAX_WAIT_S };
    if down().len() == HOSTS.len() {
        down().clear();
    }
    let mut last = tr("ヘッダーに座標か焦点距離がありません", "no position or focal length in the header").to_string();
    // the header's pointing is usually good to a fraction of a degree; once more, wider, if not
    for margin in sky::MARGINS {
        let q = sky::fields(frames, margin);
        let mut cat = Vec::new();
        // a few parts of a wide mosaic at a time (the first alone: it shows which server answers)
        let next = std::sync::atomic::AtomicUsize::new(1);
        let mut got: Vec<Result<Vec<CatStar>, String>> = q.first().map(|q| catalogue(*q, year, wait, say, cancel)).into_iter().collect();
        std::thread::scope(|sc| {
            let work = || {
                let mut v = Vec::new();
                while let Some(q) = q.get(next.fetch_add(1, Ordering::Relaxed)) {
                    v.push(catalogue(*q, year, wait, say, cancel));
                }
                v
            };
            let hands: Vec<_> = (0..q.len().saturating_sub(1).min(3)).map(|_| sc.spawn(work)).collect();
            for h in hands {
                match h.join() {
                    Ok(v) => got.extend(v),
                    Err(_) => log("plate solve: a thread fetching the star catalogue stopped"),
                }
            }
        });
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        for r in got {
            match r {
                Ok(v) => cat.extend(v),
                // the frames of that part go by their stars
                Err(e) => last = e,
            }
        }
        // (counted from the first time: with short waits only, a slow server would never be heard)
        if !(cat.is_empty() && down().len() == HOSTS.len()) {
            *silent() = None;
        } else if !short {
            *silent() = Some(std::time::Instant::now());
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
            let r = fetch(&base, esa, q, 2026.0, MAX_WAIT_S, &AtomicBool::new(false));
            println!("RESULT {base} {:?}", r.as_ref().map(|v| (v.2.len(), v.2[0])));
        }
    }
}
