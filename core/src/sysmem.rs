//! Free memory and allocations that fail with an error instead of aborting the process.

use crate::trf;

/// Memory still available: (physical RAM, commit = RAM + page file) in bytes.
#[cfg(windows)]
pub fn available() -> Option<(u64, u64)> {
    #[repr(C)]
    struct MemoryStatusEx {
        len: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page: u64,
        avail_page: u64,
        total_virt: u64,
        avail_virt: u64,
        avail_ext: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(m: *mut MemoryStatusEx) -> i32;
    }
    let mut m = MemoryStatusEx { len: std::mem::size_of::<MemoryStatusEx>() as u32, load: 0, total_phys: 0, avail_phys: 0, total_page: 0, avail_page: 0, total_virt: 0, avail_virt: 0, avail_ext: 0 };
    // SAFETY: the struct is laid out as MEMORYSTATUSEX and its length is set
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) };
    (ok != 0).then_some((m.avail_phys, m.avail_page))
}

/// Memory still available: (MemAvailable, MemAvailable + free swap) in bytes.
#[cfg(not(windows))]
pub fn available() -> Option<(u64, u64)> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let get = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()).map(|kb| kb * 1024);
    let a = get("MemAvailable:")?;
    Some((a, a + get("SwapFree:").unwrap_or(0)))
}

/// RAM that may be filled with files and frames: what is free, and not more than Windows still
/// promises (with a small page file that ends first, and a program that asks for more dies).
pub fn spare() -> Option<u64> {
    available().map(|(ram, commit)| ram.min(commit.saturating_sub(4 << 30)))
}

/// `n` copies of `v`, or an error when the memory cannot be had.
pub fn try_vec<T: Clone>(n: usize, v: T) -> Result<Vec<T>, String> {
    let mut x = Vec::new();
    x.try_reserve_exact(n).map_err(|_| {
        trf!(
            "メモリが足りません（{:.1} GB を確保できませんでした）",
            "Out of memory (could not allocate {:.1} GB)",
            (n * std::mem::size_of::<T>()) as f64 / 1e9
        )
    })?;
    x.resize(n, v);
    Ok(x)
}

/// Error unless `need` bytes fit into the memory still available (commit). Logs the numbers.
pub fn check(need: u64, what: &str) -> Result<(), String> {
    let Some((phys, commit)) = available() else { return Ok(()) };
    let gb = |b: u64| b as f64 / 1e9;
    crate::gpu::log(&format!("memory for {what}: need ~{:.1} GB, available {:.1} GB (RAM {:.1} GB)", gb(need), gb(commit), gb(phys)));
    if need > commit {
        return Err(trf!(
            "メモリが足りません：{} に約 {:.1} GB 必要ですが、空きは {:.1} GB です。他のアプリを閉じるか、キャンバスを小さくしてください",
            "Not enough memory: {} needs about {:.1} GB but {:.1} GB is free. Close other applications or make the canvas smaller",
            what,
            gb(need),
            gb(commit)
        ));
    }
    Ok(())
}
