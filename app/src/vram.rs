//! Making room in the GPU's memory (VRAM) for a stack when other programs hold it.
//!
//! Windows does not let one program take the VRAM another holds: past this program's budget it
//! moves this program's own buffers to system memory, where a stack crawls. So when the free VRAM
//! is short of what a stack needs (`fitstack_core::gpu::set_vram_hook`), the programs that hold it
//! are looked up and asked to let go (`letgo`), and what still holds VRAM is named in the log and
//! the message. RAM: idle programs give up what they hold (`take_ram`). No program is assumed to be
//! running, and the user has nothing to name.

use fitstack_core::gpu::log;
use std::time::Duration;

/// Dedicated VRAM per process now (Windows: the "GPU Process Memory / Dedicated Usage" counters),
/// only for the adapter with this LUID when it is given. None when the counters cannot be read.
#[cfg(windows)]
fn dedicated_per_process(luid: Option<[u8; 8]>) -> Option<std::collections::HashMap<u32, u64>> {
    memory_per_process("Dedicated", luid)
}

/// "Dedicated" (VRAM) or "Shared" (system memory the GPU uses).
#[cfg(windows)]
fn memory_per_process(kind: &str, luid: Option<[u8; 8]>) -> Option<std::collections::HashMap<u32, u64>> {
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
        let path: Vec<u16> = format!("\\GPU Process Memory(*)\\{kind} Usage\0").encode_utf16().collect();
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

/// Programs holding VRAM now, largest first: (number, program, bytes), 256 MB or more, this program
/// left out.
#[cfg(windows)]
pub fn holders() -> Vec<(u32, String, u64)> {
    let Some(per_pid) = dedicated_per_process(None) else { return Vec::new() };
    let me = std::process::id();
    let mut out: Vec<(u32, String, u64)> = per_pid
        .into_iter()
        .filter(|&(pid, b)| pid != me && b >= 256 << 20)
        .map(|(pid, b)| (pid, program(pid), b))
        .collect();
    out.sort_by(|a, b| b.2.cmp(&a.2));
    out
}

#[cfg(not(windows))]
pub fn holders() -> Vec<(u32, String, u64)> {
    Vec::new()
}

/// How much of the GPU each program uses over a second, largest first: (number, percent of its
/// busiest engine).
#[cfg(windows)]
fn busy_per_process() -> Vec<(u32, f64)> {
    use windows_sys::Win32::System::Performance::*;
    let mut per: std::collections::HashMap<(u32, String), f64> = Default::default();
    // SAFETY: PDH calls with buffers sized as PDH asks; the query is closed below
    unsafe {
        let mut q: PDH_HQUERY = std::ptr::null_mut();
        if PdhOpenQueryW(std::ptr::null(), 0, &mut q) != 0 {
            return Vec::new();
        }
        let path: Vec<u16> = "\\GPU Engine(*)\\Utilization Percentage\0".encode_utf16().collect();
        let mut c: PDH_HCOUNTER = std::ptr::null_mut();
        if PdhAddEnglishCounterW(q, path.as_ptr(), 0, &mut c) == 0 && PdhCollectQueryData(q) == 0 {
            std::thread::sleep(Duration::from_secs(1));
            let (mut size, mut count) = (0u32, 0u32);
            if PdhCollectQueryData(q) == 0 && PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE, &mut size, &mut count, std::ptr::null_mut()) == PDH_MORE_DATA && size > 0 {
                // u64 words: the items need 8-byte alignment
                let mut buf = vec![0u64; (size as usize).div_ceil(8)];
                let items = buf.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W;
                if PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE, &mut size, &mut count, items) == 0 {
                    for k in 0..count as usize {
                        let it = &*items.add(k);
                        let mut len = 0;
                        while *it.szName.add(len) != 0 {
                            len += 1;
                        }
                        // "pid_1234_luid_0x..._0x..._phys_0_eng_3_engtype_Compute_0"
                        let name = String::from_utf16_lossy(std::slice::from_raw_parts(it.szName, len));
                        let Some((pid, engine)) = name.strip_prefix("pid_").and_then(|r| r.split_once('_')) else { continue };
                        let Ok(pid) = pid.parse::<u32>() else { continue };
                        let v = it.FmtValue.Anonymous.doubleValue;
                        if v.is_finite() && v > 0.0 {
                            *per.entry((pid, engine.to_string())).or_default() += v;
                        }
                    }
                }
            }
        }
        PdhCloseQuery(q);
    }
    let mut most: std::collections::HashMap<u32, f64> = Default::default();
    for ((pid, _), v) in per {
        let m = most.entry(pid).or_default();
        *m = m.max(v);
    }
    let mut out: Vec<(u32, f64)> = most.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// Who uses the GPU while a stack runs, until `stop`: in the log (with where this program's own GPU
/// memory is), and in the progress line when another program takes a good part of it.
#[cfg(windows)]
pub fn watch(stop: &std::sync::atomic::AtomicBool) {
    use std::sync::atomic::Ordering::Relaxed;
    let me = std::process::id();
    let rest = |s: u32| (0..s * 10).all(|_| {
        std::thread::sleep(Duration::from_millis(100));
        !stop.load(Relaxed)
    });
    let mut wait = 4;
    for _ in 0..12 {
        if !rest(wait) {
            break;
        }
        wait = 20;
        let busy = busy_per_process();
        if stop.load(Relaxed) {
            break;
        }
        let mine = busy.iter().find(|b| b.0 == me).map_or(0.0, |b| b.1);
        let others: Vec<(String, f64)> = busy.iter().filter(|b| b.0 != me && b.1 >= 3.0).take(4).map(|b| (program(b.0), b.1)).collect();
        let held = |k: &str| memory_per_process(k, None).and_then(|m| m.get(&me).copied()).unwrap_or(0) >> 20;
        log(&format!(
            "GPU use: this program {mine:.0} %, {}; its GPU memory: {} MB in VRAM, {} MB in system memory",
            if others.is_empty() { "no other".to_string() } else { others.iter().map(|(n, v)| format!("{n} {v:.0} %")).collect::<Vec<_>>().join(", ") },
            held("Dedicated"),
            held("Shared")
        ));
        let big: Vec<String> = others.iter().filter(|o| o.1 >= 15.0).map(|(n, v)| format!("{n} {v:.0}%")).collect();
        fitstack_core::gpu::set_gpu_note(if big.is_empty() { String::new() } else { fitstack_core::trf!("　GPUを使っている他のアプリ: {}", "  also using the GPU: {}", big.join(", ")) });
    }
    while rest(1) {}
    fitstack_core::gpu::set_gpu_note(String::new());
}

#[cfg(not(windows))]
pub fn watch(_stop: &std::sync::atomic::AtomicBool) {}

/// While a stack runs, its work comes a little before that of other programs on the GPU (the step
/// that needs no administrator); back to normal afterwards.
#[cfg(windows)]
pub fn ahead(on: bool) {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // D3DKMT_SCHEDULINGPRIORITYCLASS
    const NORMAL: i32 = 2;
    const ABOVE_NORMAL: i32 = 3;
    // SAFETY: looked up by name (a system without it goes on without it) and called with its
    // documented signature and this process's own pseudo handle
    let st = unsafe {
        let m = LoadLibraryA(c"gdi32.dll".as_ptr() as *const u8);
        if m.is_null() {
            return;
        }
        let Some(f) = GetProcAddress(m, c"D3DKMTSetProcessSchedulingPriorityClass".as_ptr() as *const u8) else { return };
        let f: unsafe extern "system" fn(HANDLE, i32) -> i32 = std::mem::transmute(f);
        f(GetCurrentProcess(), if on { ABOVE_NORMAL } else { NORMAL })
    };
    if st != 0 && on {
        log(&format!("GPU scheduling priority not raised ({st:#x})"));
    }
}

#[cfg(not(windows))]
pub fn ahead(_on: bool) {}

/// The program's file name.
#[cfg(windows)]
fn program(pid: u32) -> String {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION};
    // SAFETY: a query-only handle, closed after reading the image name
    unsafe {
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
    }
}

/// The hook: when VRAM is short, the programs that hold much of it are asked to let go (`take`: the
/// user's setting), and what still holds VRAM is named (log and message).
pub fn make_room(take: bool, cancel: &std::sync::atomic::AtomicBool) -> Option<String> {
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    let list = |h: &[(u32, String, u64)]| h.iter().take(5).map(|(_, n, b)| format!("{n} {:.1} GB", gb(*b))).collect::<Vec<_>>().join(", ");
    let h = holders();
    if h.is_empty() {
        return None;
    }
    log(&format!("VRAM held by: {}", list(&h)));
    if take {
        // (the desktop, browsers and the like hold less, and are not asked)
        let who: Vec<(u32, String)> = h.iter().filter(|h| h.2 >= 1 << 30).take(6).map(|h| (h.0, h.1.clone())).collect();
        let freed = crate::letgo::ask(&who, cancel);
        if !freed.is_empty() {
            fitstack_core::gpu::VRAM_LET_GO.store(true, std::sync::atomic::Ordering::Relaxed);
            // the driver takes a moment to give the memory back
            std::thread::sleep(Duration::from_millis(800));
            return Some(fitstack_core::trf!("VRAMを空けてもらいました: {}", "VRAM given back by: {}", freed.join(", ")));
        }
    }
    Some(fitstack_core::trf!("VRAMを使っているアプリ: {}", "VRAM held by: {}", list(&h)))
}

// ---------------------------------------------------------------- RAM held by idle programs

/// Idle programs holding a lot of RAM give it up: their working set is emptied (the pages go to
/// the standby list or the page file and come back when the program uses them again, so an idle
/// local AI answers its next question a little slower and nothing is lost). Programs with 1 GB or
/// more in RAM that used under 2 % of a core in the last half second; this program left out.
/// Returns (program, bytes given up).
#[cfg(windows)]
pub fn trim_idle() -> Vec<(String, u64)> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE};
    use windows_sys::Win32::System::ProcessStatus::{K32EmptyWorkingSet, K32EnumProcesses, K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::{GetProcessTimes, OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SET_QUOTA};
    const MIN_WS: usize = 1 << 30;
    let me = std::process::id();
    let mut pids = vec![0u32; 4096];
    let mut got = 0u32;
    // SAFETY: the buffer is as long as said; handles are closed below
    unsafe {
        if K32EnumProcesses(pids.as_mut_ptr(), (pids.len() * 4) as u32, &mut got) == 0 {
            return Vec::new();
        }
    }
    pids.truncate(got as usize / 4);
    let ws = |h: HANDLE| -> usize {
        let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        // SAFETY: c is a PROCESS_MEMORY_COUNTERS of the size given
        if unsafe { K32GetProcessMemoryInfo(h, &mut c, c.cb) } != 0 { c.WorkingSetSize } else { 0 }
    };
    let cpu = |h: HANDLE| -> u64 {
        let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut a, mut b, mut k, mut u) = (z, z, z, z);
        // SAFETY: four FILETIMEs to fill
        if unsafe { GetProcessTimes(h, &mut a, &mut b, &mut k, &mut u) } == 0 {
            return u64::MAX;
        }
        let t = |f: FILETIME| ((f.dwHighDateTime as u64) << 32) | f.dwLowDateTime as u64;
        t(k) + t(u)
    };
    let name = |h: HANDLE, pid: u32| -> String {
        let mut w = [0u16; 520];
        let mut n = w.len() as u32;
        // SAFETY: the buffer is as long as said
        if unsafe { QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, w.as_mut_ptr(), &mut n) } != 0 {
            let full = String::from_utf16_lossy(&w[..n as usize]);
            full.rsplit(['\\', '/']).next().unwrap_or(&full).to_string()
        } else {
            format!("pid {pid}")
        }
    };
    // the large ones, and their CPU time now
    let mut big: Vec<(HANDLE, u32, usize, u64)> = Vec::new();
    for &pid in &pids {
        if pid <= 4 || pid == me {
            continue;
        }
        // SAFETY: a handle for reading its numbers and emptying its working set, closed below
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SET_QUOTA, 0, pid) };
        if h.is_null() {
            continue;
        }
        let w = ws(h);
        if w >= MIN_WS {
            big.push((h, pid, w, cpu(h)));
        } else {
            // SAFETY: opened above
            unsafe { CloseHandle(h) };
        }
    }
    if big.is_empty() {
        return Vec::new();
    }
    std::thread::sleep(Duration::from_millis(500));
    let mut out = Vec::new();
    for (h, pid, w0, c0) in big {
        let c1 = cpu(h);
        // 100 ns units: 2 % of a core over 0.5 s = 0.01 s = 100 000
        let idle = c0 != u64::MAX && c1 != u64::MAX && c1.saturating_sub(c0) < 100_000;
        if idle {
            // SAFETY: the handle has PROCESS_SET_QUOTA
            unsafe { K32EmptyWorkingSet(h) };
            let w1 = ws(h);
            out.push((name(h, pid), w0.saturating_sub(w1) as u64));
        }
        // SAFETY: opened above
        unsafe { CloseHandle(h) };
    }
    out.sort_by(|a, b| b.1.cmp(&a.1));
    out
}

#[cfg(not(windows))]
pub fn trim_idle() -> Vec<(String, u64)> {
    Vec::new()
}

/// Before a job that will read `need` bytes of files (kept in RAM) and more: if the free RAM is
/// short, idle programs give up their RAM (whatever they are).
/// Returns a line for the status, None when nothing was needed.
pub fn take_ram(need: u64) -> Option<String> {
    let free0 = fitstack_core::sysmem::available()?.0;
    // the files, room for the stack, and the 8 GB left free
    if free0 >= need + (12u64 << 30) {
        return None;
    }
    log(&format!("RAM: {:.1} GB free, about {:.1} GB wanted: asking other programs to let go", free0 as f64 / 1e9, (need + (12u64 << 30)) as f64 / 1e9));
    let mut what: Vec<String> = Vec::new();
    let t = trim_idle();
    for (n, b) in t.iter().filter(|(_, b)| *b >= 256 << 20).take(6) {
        what.push(format!("{n} {:.1} GB", *b as f64 / 1e9));
    }
    std::thread::sleep(Duration::from_millis(500));
    let free1 = fitstack_core::sysmem::available().map_or(free0, |a| a.0);
    let line = format!("RAM: {:.1} -> {:.1} GB free ({})", free0 as f64 / 1e9, free1 as f64 / 1e9, if what.is_empty() { "nothing to take".into() } else { what.join(", ") });
    log(&line);
    Some(fitstack_core::trf!(
        "メモリを空けました：空き {:.1} → {:.1} GB（{}）",
        "Freed memory: {:.1} -> {:.1} GB free ({})",
        free0 as f64 / 1e9,
        free1 as f64 / 1e9,
        if what.is_empty() { fitstack_core::i18n::tr("取れるものなし", "nothing to take").to_string() } else { what.join("、") }
    ))
}
