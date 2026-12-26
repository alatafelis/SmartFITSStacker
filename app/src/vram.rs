//! Making room in the GPU's memory (VRAM) for a stack when other programs hold it.
//!
//! Windows does not let one program take the VRAM another holds: past this program's budget it
//! moves this program's own buffers to system memory, where a stack crawls. So when the free VRAM
//! is short of what a stack needs (`fitstack_core::gpu::set_vram_hook`), other programs are asked
//! to let go: the user's command, then the local AI servers that can unload a model on request
//! (Ollama, LM Studio). What still holds VRAM afterwards is named in the log and the message.

use fitstack_core::gpu::log;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

/// Run the user's command (cmd /C on Windows, no window; sh -c elsewhere), up to a minute.
pub fn run_cmd(cmd: &str) {
    let cmd = cmd.trim();
    if cmd.is_empty() {
        return;
    }
    let t = Instant::now();
    #[cfg(windows)]
    let mut c = {
        use std::os::windows::process::CommandExt;
        let mut c = std::process::Command::new("cmd");
        // no console window; the command line as typed
        c.creation_flags(0x0800_0000).arg("/C").raw_arg(cmd);
        c
    };
    #[cfg(not(windows))]
    let mut c = {
        let mut c = std::process::Command::new("sh");
        c.arg("-c").arg(cmd);
        c
    };
    c.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    let how = match c.spawn() {
        Ok(mut ch) => loop {
            match ch.try_wait() {
                Ok(Some(st)) => break format!("exit {}", st.code().map_or("-".into(), |c| c.to_string())),
                Ok(None) if t.elapsed().as_secs() < 60 => std::thread::sleep(Duration::from_millis(100)),
                Ok(None) => {
                    let _ = ch.kill();
                    break "stopped after 60 s".into();
                }
                Err(e) => break format!("{e}"),
            }
        },
        Err(e) => format!("could not start: {e}"),
    };
    log(&format!("VRAM: ran `{cmd}`: {how}, {:.1} s", t.elapsed().as_secs_f64()));
}

/// One HTTP request to a local server; the response body, or None (not running, error).
/// `wait`: how long to wait for the answer (unloading a model takes a few seconds).
fn http(port: u16, method: &str, path: &str, body: &str, wait: Duration) -> Option<String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_millis(300)).ok()?;
    s.set_read_timeout(Some(wait)).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).ok()?;
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    let (head, rest) = text.split_once("\r\n\r\n")?;
    if !head.starts_with("HTTP/1.1 2") && !head.starts_with("HTTP/1.0 2") {
        return None;
    }
    // chunked replies: drop the chunk sizes (the JSON lines are what matters)
    if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        let mut out = String::new();
        let mut r = rest;
        while let Some((size, after)) = r.split_once("\r\n") {
            let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
            if n == 0 || after.len() < n {
                break;
            }
            out.push_str(&after[..n]);
            r = after[n..].trim_start_matches("\r\n");
        }
        return Some(out);
    }
    Some(rest.to_string())
}

/// Ollama (port 11434): unload every model it holds (`keep_alive: 0`). It loads one again by itself
/// when it is next asked. Returns the models unloaded.
fn unload_ollama() -> Vec<String> {
    let Some(ps) = http(11434, "GET", "/api/ps", "", Duration::from_secs(5)) else { return Vec::new() };
    let names: Vec<String> = serde_json::from_str::<serde_json::Value>(&ps)
        .ok()
        .and_then(|v| v.get("models").and_then(|m| m.as_array()).cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(|m| m.get("model").or_else(|| m.get("name")).and_then(|n| n.as_str()).map(str::to_string))
        .collect();
    let mut done = Vec::new();
    for n in names {
        let body = serde_json::json!({ "model": n, "keep_alive": 0, "stream": false }).to_string();
        let ok = http(11434, "POST", "/api/generate", &body, Duration::from_secs(60)).is_some();
        log(&format!("VRAM: Ollama unload {n}: {}", if ok { "done" } else { "failed" }));
        if ok {
            done.push(n);
        }
    }
    done
}

/// LM Studio: `lms unload --all` when LM Studio is running (its CLI would start it otherwise).
#[cfg(windows)]
fn unload_lmstudio() -> bool {
    let running = std::process::Command::new("tasklist")
        .args(["/FI", "IMAGENAME eq LM Studio.exe", "/NH"])
        .creation_flags_no_window()
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains("LM Studio.exe"))
        .unwrap_or(false);
    if !running {
        return false;
    }
    let home = std::env::var_os("USERPROFILE").map(std::path::PathBuf::from).unwrap_or_default();
    let Some(lms) = [home.join(".lmstudio").join("bin").join("lms.exe"), home.join(".cache").join("lm-studio").join("bin").join("lms.exe")]
        .into_iter()
        .find(|p| p.is_file())
    else {
        log("VRAM: LM Studio is running but its lms.exe was not found");
        return false;
    };
    let ok = std::process::Command::new(&lms)
        .args(["unload", "--all"])
        .creation_flags_no_window()
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    log(&format!("VRAM: LM Studio unload --all: {}", if ok { "done" } else { "failed" }));
    ok
}

#[cfg(windows)]
trait NoWindow {
    fn creation_flags_no_window(&mut self) -> &mut Self;
}
#[cfg(windows)]
impl NoWindow for std::process::Command {
    fn creation_flags_no_window(&mut self) -> &mut Self {
        use std::os::windows::process::CommandExt;
        self.creation_flags(0x0800_0000)
    }
}

/// Dedicated VRAM per process now (Windows: the "GPU Process Memory / Dedicated Usage" counters),
/// only for the adapter with this LUID when it is given. None when the counters cannot be read.
#[cfg(windows)]
fn dedicated_per_process(luid: Option<[u8; 8]>) -> Option<std::collections::HashMap<u32, u64>> {
    use std::collections::HashMap;
    use windows_sys::Win32::System::Performance::*;
    // the counter instances are named "pid_1234_luid_0xHIGH_0xLOW_phys_0"
    let tag = luid.map(|l| {
        let low = u32::from_le_bytes([l[0], l[1], l[2], l[3]]);
        let high = u32::from_le_bytes([l[4], l[5], l[6], l[7]]);
        format!("luid_0x{high:08x}_0x{low:08x}")
    });
    let mut per_pid: HashMap<u32, u64> = HashMap::new();
    // SAFETY: PDH calls with buffers sized as PDH asks; the query is closed below
    unsafe {
        let mut q: PDH_HQUERY = std::ptr::null_mut();
        if PdhOpenQueryW(std::ptr::null(), 0, &mut q) != 0 {
            return None;
        }
        let path: Vec<u16> = "\\GPU Process Memory(*)\\Dedicated Usage\0".encode_utf16().collect();
        let mut c: PDH_HCOUNTER = std::ptr::null_mut();
        let mut ok = false;
        if PdhAddEnglishCounterW(q, path.as_ptr(), 0, &mut c) == 0 && PdhCollectQueryData(q) == 0 {
            let (mut size, mut count) = (0u32, 0u32);
            let st = PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, &mut size, &mut count, std::ptr::null_mut());
            if st == PDH_MORE_DATA && size > 0 {
                // u64 words: the items need 8-byte alignment
                let mut buf = vec![0u64; (size as usize).div_ceil(8)];
                let items = buf.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W;
                if PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, &mut size, &mut count, items) == 0 {
                    ok = true;
                    for k in 0..count as usize {
                        let it = &*items.add(k);
                        let mut len = 0;
                        while *it.szName.add(len) != 0 {
                            len += 1;
                        }
                        let name = String::from_utf16_lossy(std::slice::from_raw_parts(it.szName, len)).to_ascii_lowercase();
                        if tag.as_ref().is_some_and(|t| !name.contains(t.as_str())) {
                            continue;
                        }
                        if let Some(pid) = name.strip_prefix("pid_").and_then(|r| r.split('_').next()).and_then(|p| p.parse::<u32>().ok()) {
                            let v = it.FmtValue.Anonymous.largeValue.max(0) as u64;
                            *per_pid.entry(pid).or_default() += v;
                        }
                    }
                }
            }
        }
        PdhCloseQuery(q);
        ok.then_some(per_pid)
    }
}

/// Bytes of this GPU's VRAM held by other programs (the probe for `fitstack_core::gpu`).
#[cfg(windows)]
pub fn others_dedicated(luid: Option<[u8; 8]>) -> Option<u64> {
    let me = std::process::id();
    let mut per = dedicated_per_process(luid)?;
    // with a LUID no entry at all means the names did not match: count every adapter instead
    if per.is_empty() && luid.is_some() {
        per = dedicated_per_process(None)?;
    }
    Some(per.into_iter().filter(|&(pid, _)| pid != me).map(|(_, b)| b).sum())
}

#[cfg(not(windows))]
pub fn others_dedicated(_luid: Option<[u8; 8]>) -> Option<u64> {
    None
}

/// Programs holding VRAM now, largest first: (program, bytes), 256 MB or more, this program left out.
#[cfg(windows)]
pub fn holders() -> Vec<(String, u64)> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION};
    let Some(per_pid) = dedicated_per_process(None) else { return Vec::new() };
    let me = std::process::id();
    let mut out: Vec<(String, u64)> = per_pid
        .into_iter()
        .filter(|&(pid, b)| pid != me && b >= 256 << 20)
        .map(|(pid, b)| {
            // SAFETY: a query-only handle, closed after reading the image name
            let name = unsafe {
                let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
                let mut s = format!("pid {pid}");
                if !h.is_null() {
                    let mut w = [0u16; 520];
                    let mut n = w.len() as u32;
                    if QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, w.as_mut_ptr(), &mut n) != 0 {
                        let full = String::from_utf16_lossy(&w[..n as usize]);
                        s = full.rsplit(['\\', '/']).next().unwrap_or(&full).to_string();
                    }
                    CloseHandle(h);
                }
                s
            };
            (name, b)
        })
        .collect();
    out.sort_by(|a, b| b.1.cmp(&a.1));
    out
}

#[cfg(not(windows))]
pub fn holders() -> Vec<(String, u64)> {
    Vec::new()
}

/// The hook: make room (command, then Ollama and LM Studio when `unload_ai`) and name what still
/// holds VRAM (for the log and the message when the stack has to go to the CPU).
pub fn make_room(cmd: &str, unload_ai: bool) -> Option<String> {
    run_cmd(cmd);
    if unload_ai {
        let n = unload_ollama();
        #[cfg(windows)]
        let lm = unload_lmstudio();
        #[cfg(not(windows))]
        let lm = false;
        if !n.is_empty() || lm {
            // the driver takes a moment to give the memory back
            std::thread::sleep(Duration::from_millis(800));
        }
    }
    let h = holders();
    if h.is_empty() {
        return None;
    }
    let list = h.iter().take(5).map(|(n, b)| format!("{n} {:.1} GB", *b as f64 / (1u64 << 30) as f64)).collect::<Vec<_>>().join(", ");
    log(&format!("VRAM held by: {list}"));
    Some(fitstack_core::trf!("VRAMを使っているアプリ: {}", "VRAM held by: {}", list))
}
