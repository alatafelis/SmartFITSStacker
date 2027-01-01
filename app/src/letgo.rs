//! Asking the programs that hold VRAM to let go of it.
//!
//! Which programs these are is looked up when VRAM is short, never assumed: Windows says who holds
//! it, and whether that program (or the one that started it) answers as a local AI server on this PC.
//! Such servers can drop their model without being closed; they load it again when they are asked
//! something. A server in the middle of an answer is left alone, and so is every program that is no
//! such server. Nothing leaves this PC: only 127.0.0.1 / ::1, only ports of the programs found.

use fitstack_core::gpu::log;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, PartialEq)]
pub enum Reply {
    /// the server says it dropped its model(s): how it was asked
    Freed(String),
    /// it is working for someone now
    Busy,
    /// an AI server, but it has no way to drop its model, or wants a key: why
    Cannot(String),
    /// nothing is loaded
    Empty,
    /// not an AI server
    Other,
}

/// One request to a server on this PC. None: no answer (or none that is HTTP).
fn http(at: SocketAddr, method: &str, path: &str, body: Option<&str>, wait: Duration, cancel: &AtomicBool) -> Option<(u16, String)> {
    let end = Instant::now() + wait;
    let mut s = TcpStream::connect_timeout(&at, Duration::from_millis(500)).ok()?;
    s.set_read_timeout(Some(Duration::from_millis(250))).ok()?;
    s.set_write_timeout(Some(Duration::from_secs(2))).ok()?;
    let body = body.unwrap_or("");
    let more = if method == "POST" { format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len()) } else { String::new() };
    s.write_all(format!("{method} {path} HTTP/1.1\r\nHost: {at}\r\nAccept: application/json\r\n{more}Connection: close\r\n\r\n{body}").as_bytes()).ok()?;
    let mut v = Vec::new();
    let mut buf = [0u8; 16384];
    loop {
        match s.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                v.extend_from_slice(&buf[..n]);
                if v.len() > 4 << 20 || complete(&v) {
                    break;
                }
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
            Err(_) => break,
        }
        if Instant::now() > end || cancel.load(Ordering::Relaxed) {
            break;
        }
    }
    parse(&v)
}

/// The header block's end, and the length of the body when it is told.
fn head(v: &[u8]) -> Option<(usize, String)> {
    let i = v.windows(4).position(|w| w == b"\r\n\r\n")?;
    Some((i + 4, String::from_utf8_lossy(&v[..i]).to_ascii_lowercase()))
}

fn complete(v: &[u8]) -> bool {
    let Some((at, h)) = head(v) else { return false };
    if h.contains("transfer-encoding: chunked") {
        return v.ends_with(b"\r\n0\r\n\r\n") || v[at..] == *b"0\r\n\r\n";
    }
    let len = h.lines().find_map(|l| l.strip_prefix("content-length:")?.trim().parse::<usize>().ok());
    len.is_some_and(|n| v.len() >= at.saturating_add(n))
}

fn parse(v: &[u8]) -> Option<(u16, String)> {
    let (at, h) = head(v)?;
    let status = h.strip_prefix("http/1.")?.split_whitespace().nth(1)?.parse().ok()?;
    let mut body = v[at..].to_vec();
    if h.contains("transfer-encoding: chunked") {
        let (mut out, mut rest) = (Vec::new(), &body[..]);
        while let Some(e) = rest.windows(2).position(|w| w == b"\r\n") {
            let n = usize::from_str_radix(String::from_utf8_lossy(&rest[..e]).split(';').next().unwrap_or("").trim(), 16).unwrap_or(0);
            let Some(part) = rest.get(e + 2..).and_then(|r| r.get(..n)).filter(|_| n > 0) else { break };
            out.extend_from_slice(part);
            rest = rest.get(e + 2 + n + 2..).unwrap_or(&[]);
        }
        body = out;
    }
    Some((status, String::from_utf8_lossy(&body).into_owned()))
}

/// Find out whether an AI server listens there and have it drop its models.
pub fn unload_at(at: SocketAddr, cancel: &AtomicBool) -> Reply {
    use serde_json::{json, Value};
    let get = |p: &str| http(at, "GET", p, None, Duration::from_secs(2), cancel);
    let look = |p: &str| get(p).filter(|r| r.0 == 200).and_then(|r| serde_json::from_str::<Value>(&r.1).ok());
    let post = |p: &str, b: Value| http(at, "POST", p, Some(&b.to_string()), Duration::from_secs(30), cancel);
    let ok = |r: &Option<(u16, String)>| r.as_ref().is_some_and(|r| (200..300).contains(&r.0));
    let ids = |v: &Value, list: &str, key: &str| -> Vec<String> {
        v[list].as_array().map(|a| a.iter().filter_map(|m| m[key].as_str().map(str::to_string)).collect()).unwrap_or_default()
    };
    // every model by its own request: freed when one was, busy when one refuses for now. No more after
    // one without an answer, a cancel or half a minute: the stack waits for this
    let each = |how: &str, names: Vec<String>, body: &dyn Fn(&str) -> Value| -> Reply {
        let t = Instant::now();
        let mut r = Vec::new();
        for n in &names {
            r.push(post(how, body(n)));
            if r.last().is_some_and(|r| r.is_none()) || cancel.load(Ordering::Relaxed) || t.elapsed().as_secs() >= 30 {
                break;
            }
        }
        if r.iter().any(ok) {
            Reply::Freed(how.into())
        } else if r.iter().flatten().any(|r| matches!(r.0, 409 | 429 | 503)) {
            Reply::Busy
        } else if names.is_empty() {
            Reply::Empty
        } else {
            Reply::Cannot(format!("{how}: {}", r.iter().flatten().map(|r| r.0.to_string()).next().unwrap_or("-".into())))
        }
    };
    let Some(first) = get("/v1/models") else {
        return Reply::Other;
    };
    // Ollama
    if let Some(v) = look("/api/ps").filter(|v| v["models"].is_array()) {
        return each("/api/generate", ids(&v, "models", "name"), &|n| json!({"model": n, "keep_alive": 0}));
    }
    // LM Studio
    if let Some(v) = look("/api/v1/models") {
        if let Some(m) = v["models"].as_array().filter(|m| m.iter().any(|m| m["loaded_instances"].is_array())) {
            let on = m.iter().flat_map(|m| m["loaded_instances"].as_array().cloned().unwrap_or_default()).filter_map(|i| i["id"].as_str().map(str::to_string)).collect();
            return each("/api/v1/models/unload", on, &|n| json!({"instance_id": n}));
        }
    }
    // ComfyUI
    if look("/system_stats").is_some_and(|v| v["system"]["comfyui_version"].is_string()) {
        // (it takes this in between two jobs; one in progress is not cut short)
        let r = post("/free", json!({"unload_models": true, "free_memory": true}));
        return if ok(&r) { Reply::Freed("/free".into()) } else { Reply::Cannot("/free".into()) };
    }
    if matches!(first.0, 401 | 403) {
        return Reply::Cannot("it wants an API key".into());
    }
    let Some(list) = serde_json::from_str::<Value>(&first.1).ok().filter(|v| first.0 == 200 && v["data"].is_array()) else {
        return Reply::Other;
    };
    // a server that speaks the OpenAI protocol: the ways such servers are told (Strata, Basalt;
    // llama.cpp's router; text-generation-webui). One it does not know is answered with 404
    let r = post("/unload", json!({}));
    if ok(&r) {
        return Reply::Freed("/unload".into());
    }
    match &r {
        Some(r) if matches!(r.0, 409 | 429 | 503) => return Reply::Busy,
        None => return Reply::Cannot("/unload: no answer".into()),
        _ => {}
    }
    let mut last = Reply::Cannot("it has no way to be told".into());
    let on: Vec<String> = list["data"]
        .as_array()
        .map(|a| {
            let off = |m: &Value| [&m["status"], &m["status"]["value"], &m["state"]].iter().any(|s| s.as_str() == Some("unloaded"));
            a.iter().filter(|m| !off(m)).filter_map(|m| m["id"].as_str().map(str::to_string)).take(20).collect()
        })
        .unwrap_or_default();
    if on.is_empty() {
        return Reply::Empty;
    }
    for how in ["/v1/unload", "/models/unload"] {
        if cancel.load(Ordering::Relaxed) {
            return last;
        }
        match each(how, on.clone(), &|n| json!({"model": n})) {
            // (no answer at all: the other ways would not get one either)
            Reply::Cannot(w) if w.ends_with(": -") => return Reply::Cannot(w),
            Reply::Cannot(_) => {}
            r => return r,
        }
    }
    let r = post("/v1/internal/model/unload", json!({}));
    if ok(&r) {
        last = Reply::Freed("/v1/internal/model/unload".into());
    }
    last
}

/// A running program: number, the one that started it, file name.
#[derive(Clone, Debug)]
pub struct Proc {
    pub pid: u32,
    pub parent: u32,
    pub name: String,
}

/// The program `pid` belongs to: itself, those that started it (up to the shell or the desktop) and
/// all they started. The part that holds the VRAM is often not the one that can be asked: an engine
/// started by a server.
pub fn family(procs: &[Proc], pid: u32) -> Vec<u32> {
    const STOP: [&str; 19] = [
        "explorer.exe", "cmd.exe", "powershell.exe", "pwsh.exe", "windowsterminal.exe", "openconsole.exe", "conhost.exe", "services.exe", "svchost.exe",
        "wininit.exe", "winlogon.exe", "userinit.exe", "taskeng.exe", "taskhostw.exe", "sihost.exe", "code.exe", "bash.exe", "system", "wslservice.exe",
    ];
    let find = |p: u32| procs.iter().find(|x| x.pid == p && p != 0);
    let mut top = pid;
    for _ in 0..8 {
        let Some(up) = find(top).and_then(|p| find(p.parent)).filter(|u| u.pid != top && !STOP.contains(&u.name.to_ascii_lowercase().as_str())) else { break };
        top = up.pid;
    }
    let mut out = vec![top];
    let mut k = 0;
    while k < out.len() {
        let p = out[k];
        for c in procs.iter().filter(|c| c.parent == p && c.pid != p) {
            if !out.contains(&c.pid) {
                out.push(c.pid);
            }
        }
        k += 1;
    }
    if !out.contains(&pid) {
        out.push(pid);
    }
    out
}

/// All running programs.
#[cfg(windows)]
pub fn processes() -> Vec<Proc> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::*;
    let mut out = Vec::new();
    // SAFETY: a snapshot handle, checked and closed; the entry has its size set as asked
    unsafe {
        let h = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if h == INVALID_HANDLE_VALUE {
            return out;
        }
        let mut e: PROCESSENTRY32W = std::mem::zeroed();
        e.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
        let mut more = Process32FirstW(h, &mut e);
        while more != 0 {
            let n = e.szExeFile.iter().position(|&c| c == 0).unwrap_or(e.szExeFile.len());
            out.push(Proc { pid: e.th32ProcessID, parent: e.th32ParentProcessID, name: String::from_utf16_lossy(&e.szExeFile[..n]) });
            more = Process32NextW(h, &mut e);
        }
        CloseHandle(h);
    }
    out
}

/// Where programs listen on this PC: (program, address to reach it from here).
#[cfg(windows)]
pub fn listeners() -> Vec<(u32, SocketAddr)> {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    use windows_sys::Win32::NetworkManagement::IpHelper::*;
    use windows_sys::Win32::Networking::WinSock::{AF_INET, AF_INET6};
    let table = |family: u32| -> Vec<u32> {
        let mut size = 0u32;
        // SAFETY: the size is asked for first, the table fits the buffer (32-bit words, as aligned)
        unsafe {
            GetExtendedTcpTable(std::ptr::null_mut(), &mut size, 0, family, TCP_TABLE_OWNER_PID_LISTENER, 0);
            for _ in 0..4 {
                size += 4096;
                let mut v = vec![0u32; size as usize / 4 + 1];
                if GetExtendedTcpTable(v.as_mut_ptr() as *mut core::ffi::c_void, &mut size, 0, family, TCP_TABLE_OWNER_PID_LISTENER, 0) == 0 {
                    return v;
                }
            }
        }
        Vec::new()
    };
    // (the rows are read as 32-bit words below: these are their places)
    const _: () = {
        use std::mem::{offset_of, size_of};
        assert!(size_of::<MIB_TCPROW_OWNER_PID>() == 24 && offset_of!(MIB_TCPROW_OWNER_PID, dwLocalAddr) == 4);
        assert!(offset_of!(MIB_TCPROW_OWNER_PID, dwLocalPort) == 8 && offset_of!(MIB_TCPROW_OWNER_PID, dwOwningPid) == 20);
        assert!(size_of::<MIB_TCP6ROW_OWNER_PID>() == 56 && offset_of!(MIB_TCP6ROW_OWNER_PID, ucLocalAddr) == 0);
        assert!(offset_of!(MIB_TCP6ROW_OWNER_PID, dwLocalPort) == 20 && offset_of!(MIB_TCP6ROW_OWNER_PID, dwOwningPid) == 52);
    };
    let port = |w: u32| u16::from_be((w & 0xffff) as u16);
    let mut out = Vec::new();
    // rows of six words: state, address, port, remote address, remote port, owner
    let v = table(AF_INET as u32);
    for r in v.get(1..).unwrap_or(&[]).chunks_exact(6).take(v.first().map_or(0, |n| *n as usize)) {
        let a = Ipv4Addr::from(r[1].to_ne_bytes());
        // (only what can be reached on this PC itself: listening here, or everywhere)
        if a.is_loopback() || a.is_unspecified() {
            out.push((r[5], SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port(r[2]))));
        }
    }
    // rows of fourteen: address (4), scope, port, remote address (4), scope, port, state, owner
    let v = table(AF_INET6 as u32);
    for r in v.get(1..).unwrap_or(&[]).chunks_exact(14).take(v.first().map_or(0, |n| *n as usize)) {
        let mut b = [0u8; 16];
        for k in 0..4 {
            b[k * 4..k * 4 + 4].copy_from_slice(&r[k].to_ne_bytes());
        }
        let a = Ipv6Addr::from(b);
        if a.is_loopback() || a.is_unspecified() {
            out.push((r[13], SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), port(r[5]))));
        }
    }
    out
}

#[cfg(not(windows))]
pub fn processes() -> Vec<Proc> {
    Vec::new()
}

#[cfg(not(windows))]
pub fn listeners() -> Vec<(u32, SocketAddr)> {
    Vec::new()
}

/// Ask the programs `who` (number, name) to drop what they hold. Returns those that say they did.
pub fn ask(who: &[(u32, String)], cancel: &AtomicBool) -> Vec<String> {
    ask_among(who, &processes(), &listeners(), cancel)
}

fn ask_among(who: &[(u32, String)], procs: &[Proc], ports: &[(u32, SocketAddr)], cancel: &AtomicBool) -> Vec<String> {
    let mut seen: Vec<SocketAddr> = Vec::new();
    let mut freed = Vec::new();
    for (pid, name) in who {
        let fam = family(procs, *pid);
        let mut at: Vec<SocketAddr> = ports.iter().filter(|p| fam.contains(&p.0)).map(|p| p.1).collect();
        // the same server on both protocols: once
        at.sort_by_key(|a| (a.port(), a.is_ipv6()));
        at.dedup_by_key(|a| a.port());
        let mut said = String::from("not a local AI server");
        for a in at {
            if cancel.load(Ordering::Relaxed) {
                return freed;
            }
            if seen.contains(&a) {
                said = "asked already".into();
                continue;
            }
            seen.push(a);
            said = match unload_at(a, cancel) {
                Reply::Other => continue,
                Reply::Freed(how) => {
                    freed.push(name.clone());
                    format!("port {}: dropped its model ({how})", a.port())
                }
                Reply::Busy => format!("port {}: in use now, left alone", a.port()),
                Reply::Empty => format!("port {}: nothing loaded", a.port()),
                Reply::Cannot(why) => format!("port {}: cannot drop its model ({why})", a.port()),
            };
            break;
        }
        log(&format!("VRAM: {name} (pid {pid}): {said}"));
    }
    freed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// A server that answers each "METHOD path" as told (others: 404), and what it was asked.
    fn server(answers: &'static [(&'static str, u16, &'static str)]) -> (SocketAddr, Arc<Mutex<Vec<String>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let (at, log) = (l.local_addr().unwrap(), Arc::new(Mutex::new(Vec::new())));
        let seen = log.clone();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let mut s = s.unwrap();
                let mut v = Vec::new();
                let mut b = [0u8; 4096];
                while !head(&v).is_some_and(|(at, h)| v.len() >= at + h.lines().find_map(|l| l.strip_prefix("content-length:")?.trim().parse::<usize>().ok()).unwrap_or(0)) {
                    let n = s.read(&mut b).unwrap();
                    if n == 0 {
                        break;
                    }
                    v.extend_from_slice(&b[..n]);
                }
                let t = String::from_utf8_lossy(&v).into_owned();
                let what = t.split(" HTTP").next().unwrap_or("").to_string();
                let body = t.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
                let (st, a) = answers.iter().find(|a| a.0 == what).map_or((404, "{}"), |a| (a.1, a.2));
                if what.starts_with("POST") {
                    seen.lock().unwrap().push(format!("{what} {body}"));
                }
                // one of them in pieces, as Python servers send
                let r = if what.contains("/v1/models") {
                    format!("HTTP/1.1 {st} X\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{a}\r\n0\r\n\r\n", a.len())
                } else {
                    format!("HTTP/1.1 {st} X\r\nContent-Length: {}\r\n\r\n{a}", a.len())
                };
                let _ = s.write_all(r.as_bytes());
            }
        });
        (at, log)
    }

    const ONE: &str = r#"{"object":"list","data":[{"id":"m1"}]}"#;

    #[test]
    fn each_server_is_asked_its_way() {
        let no = AtomicBool::new(false);
        let run = |a: &'static [(&'static str, u16, &'static str)]| {
            let (at, log) = server(a);
            let r = unload_at(at, &no);
            let l = log.lock().unwrap().clone();
            (r, l)
        };
        // Strata, Basalt
        assert_eq!(run(&[("GET /v1/models", 200, ONE), ("POST /unload", 200, "{}")]), (Reply::Freed("/unload".into()), vec!["POST /unload {}".to_string()]));
        // answering someone: asked once, left alone
        assert_eq!(run(&[("GET /v1/models", 200, ONE), ("POST /unload", 409, "{}")]), (Reply::Busy, vec!["POST /unload {}".to_string()]));
        // Ollama: each loaded model
        let (r, l) = run(&[("GET /v1/models", 200, ONE), ("GET /api/ps", 200, r#"{"models":[{"name":"a:1"},{"name":"b:2"}]}"#), ("POST /api/generate", 200, "{}")]);
        assert_eq!(r, Reply::Freed("/api/generate".into()));
        assert_eq!(l, [r#"POST /api/generate {"keep_alive":0,"model":"a:1"}"#, r#"POST /api/generate {"keep_alive":0,"model":"b:2"}"#]);
        assert_eq!(run(&[("GET /v1/models", 200, ONE), ("GET /api/ps", 200, r#"{"models":[]}"#)]), (Reply::Empty, vec![]));
        // LM Studio
        let (r, l) = run(&[
            ("GET /v1/models", 200, ONE),
            ("GET /api/v1/models", 200, r#"{"models":[{"key":"x","loaded_instances":[{"id":"x:2"}]},{"key":"y","loaded_instances":[]}]}"#),
            ("POST /api/v1/models/unload", 200, "{}"),
        ]);
        assert_eq!((r, l), (Reply::Freed("/api/v1/models/unload".into()), vec![r#"POST /api/v1/models/unload {"instance_id":"x:2"}"#.to_string()]));
        // llama.cpp's router: only what is loaded
        let (r, l) = run(&[
            ("GET /v1/models", 200, r#"{"data":[{"id":"q","status":{"value":"loaded"}},{"id":"z","status":{"value":"unloaded"}}]}"#),
            ("POST /models/unload", 200, r#"{"success":true}"#),
        ]);
        assert_eq!(r, Reply::Freed("/models/unload".into()));
        assert_eq!(l.last().unwrap(), r#"POST /models/unload {"model":"q"}"#);
        assert!(!l.iter().any(|l| l.contains("\"z\"")));
        // ComfyUI
        assert_eq!(run(&[("GET /system_stats", 200, r#"{"system":{"comfyui_version":"0.9"}}"#), ("POST /free", 200, "")]).0, Reply::Freed("/free".into()));
        // a key is wanted; no way to be told; no AI server at all: nothing is sent to that one
        assert_eq!(run(&[("GET /v1/models", 401, "{}")]).1, Vec::<String>::new());
        assert!(matches!(run(&[("GET /v1/models", 200, ONE)]).0, Reply::Cannot(_)));
        assert_eq!(run(&[("GET /v1/models", 200, "<html>")]), (Reply::Other, vec![]));
        assert_eq!(run(&[]), (Reply::Other, vec![]));
    }

    /// A server that takes requests and never answers one is asked once, not once per model, and a
    /// cancel ends the wait.
    #[test]
    fn a_server_that_hangs_is_not_asked_again() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let (at, posts) = (l.local_addr().unwrap(), Arc::new(Mutex::new(0)));
        let (n, stop) = (posts.clone(), Arc::new(AtomicBool::new(false)));
        let st = stop.clone();
        std::thread::spawn(move || {
            let mut held = Vec::new();
            for s in l.incoming() {
                let mut s = s.unwrap();
                let mut b = [0u8; 4096];
                let k = s.read(&mut b).unwrap();
                let t = String::from_utf8_lossy(&b[..k]).into_owned();
                if t.starts_with("GET /v1/models") {
                    let list = r#"{"data":[]}"#;
                    let _ = s.write_all(format!("HTTP/1.1 200 X\r\nContent-Length: {}\r\n\r\n{list}", list.len()).as_bytes());
                } else if t.starts_with("GET /api/ps") {
                    let list = r#"{"models":[{"name":"a"},{"name":"b"},{"name":"c"}]}"#;
                    let _ = s.write_all(format!("HTTP/1.1 200 X\r\nContent-Length: {}\r\n\r\n{list}", list.len()).as_bytes());
                } else {
                    *n.lock().unwrap() += 1;
                    held.push(s);
                    st.store(true, Ordering::Relaxed);
                }
            }
        });
        let t = Instant::now();
        assert!(matches!(unload_at(at, &stop), Reply::Cannot(_)));
        assert!(t.elapsed().as_secs() < 5);
        assert_eq!(*posts.lock().unwrap(), 1);
    }

    #[test]
    fn the_server_that_started_the_engine_is_found() {
        let p = |pid, parent, name: &str| Proc { pid, parent, name: name.into() };
        let all = [
            p(4, 0, "System"), p(100, 4, "explorer.exe"), p(200, 100, "WindowsTerminal.exe"), p(210, 200, "cmd.exe"), p(300, 210, "python.exe"), p(310, 300, "strata.exe"),
            p(320, 300, "vision.exe"), p(400, 210, "other.exe"), p(500, 100, "LM Studio.exe"), p(510, 500, "LM Studio.exe"), p(520, 500, "node.exe"), p(600, 999, "orphan.exe"),
        ];
        let f = |pid| {
            let mut v = family(&all, pid);
            v.sort_unstable();
            v
        };
        assert_eq!(f(310), [300, 310, 320]);
        assert_eq!(f(520), [500, 510, 520]);
        assert_eq!(f(600), [600]);
        assert_eq!(f(777), [777]);
    }

    /// Run as a Windows program (Wine): this program listens, a program it started is the holder.
    #[test]
    #[ignore]
    fn finds_the_listening_parent() {
        let (at, log) = server(&[("GET /v1/models", 200, ONE), ("POST /unload", 200, "{}")]);
        let mut c = std::process::Command::new("cmd").args(["/C", "ping -n 20 127.0.0.1"]).stdout(std::process::Stdio::null()).spawn().unwrap();
        println!("parent {} child {} port {}: {:?}", std::process::id(), c.id(), at.port(), listeners().iter().filter(|l| l.1 == at).collect::<Vec<_>>());
        // (Wine does not tell who listens)
        let ports: Vec<_> = listeners().into_iter().map(|l| if l == (0, at) { (std::process::id(), at) } else { l }).collect();
        assert!(ports.contains(&(std::process::id(), at)));
        let r = ask_among(&[(c.id(), "engine.exe".into())], &processes(), &ports, &AtomicBool::new(false));
        let _ = c.kill();
        assert_eq!(r, ["engine.exe"]);
        assert_eq!(log.lock().unwrap().len(), 1);
    }
}
