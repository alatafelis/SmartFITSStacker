//! What kind of disk a folder is on. A disk with a moving head (a hard disk, many USB disks) reads
//! one large file after another fastest: eight at once made the head jump between them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

static KNOWN: Mutex<Option<HashMap<PathBuf, bool>>> = Mutex::new(None);

/// Does the disk of this file read one file at a time best? (asked once per folder)
pub fn one_at_a_time(path: &Path) -> bool {
    let dir = path.parent().unwrap_or(path).to_path_buf();
    // (held while asking: the other threads wait for the answer instead of asking too)
    let mut known = KNOWN.lock().unwrap();
    let known = known.get_or_insert_with(Default::default);
    if let Some(&v) = known.get(&dir) {
        return v;
    }
    let (v, what) = match std::env::var("SFS_HDD").ok().as_deref() {
        // test: env SFS_HDD=1/0 stands in for the disk's answer
        Some(s) => (s == "1", "test".to_string()),
        None => ask(&dir),
    };
    crate::gpu::log(&format!("disk of {}: {what}{}", dir.display(), if v { ", files are read one at a time" } else { "" }));
    known.insert(dir, v);
    v
}

/// (one at a time, description for the log)
#[cfg(windows)]
fn ask(dir: &Path) -> (bool, String) {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{CreateFileW, GetVolumeNameForVolumeMountPointW, GetVolumePathNameW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING};
    use windows_sys::Win32::System::Ioctl::{
        PropertyStandardQuery, StorageDeviceProperty, StorageDeviceSeekPenaltyProperty, DEVICE_SEEK_PENALTY_DESCRIPTOR, IOCTL_STORAGE_QUERY_PROPERTY, STORAGE_DEVICE_DESCRIPTOR,
        STORAGE_PROPERTY_QUERY,
    };
    use windows_sys::Win32::System::IO::DeviceIoControl;
    const BUS_USB: i32 = 7;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut root = [0u16; 1024];
    let mut vol = [0u16; 64];
    // SAFETY: zero-terminated strings and buffers of the lengths given; the handle is opened
    // without any access (only questions to the device) and closed here
    unsafe {
        if GetVolumePathNameW(wide.as_ptr(), root.as_mut_ptr(), root.len() as u32) == 0 || GetVolumeNameForVolumeMountPointW(root.as_ptr(), vol.as_mut_ptr(), vol.len() as u32) == 0 {
            return (false, "not a local disk".into());
        }
        // the device is the volume's name without its last backslash
        let n = vol.iter().position(|&c| c == 0).unwrap_or(0);
        if n > 0 && vol[n - 1] == b'\\' as u16 {
            vol[n - 1] = 0;
        }
        let h = CreateFileW(vol.as_ptr(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut());
        if h == INVALID_HANDLE_VALUE {
            return (false, "unknown".into());
        }
        let query = |id: i32, out: *mut core::ffi::c_void, len: usize| -> usize {
            let q = STORAGE_PROPERTY_QUERY { PropertyId: id, QueryType: PropertyStandardQuery, AdditionalParameters: [0] };
            let mut got = 0u32;
            let ok = DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q as *const _ as *const _, std::mem::size_of_val(&q) as u32, out, len as u32, &mut got, std::ptr::null_mut());
            if ok != 0 { got as usize } else { 0 }
        };
        // (u8 in place of the descriptor's bool: any byte may come back)
        let mut seek = [0u8; std::mem::size_of::<DEVICE_SEEK_PENALTY_DESCRIPTOR>()];
        let at = std::mem::offset_of!(DEVICE_SEEK_PENALTY_DESCRIPTOR, IncursSeekPenalty);
        let moving = (query(StorageDeviceSeekPenaltyProperty, seek.as_mut_ptr() as *mut _, seek.len()) > at).then(|| seek[at] != 0);
        let mut dev: STORAGE_DEVICE_DESCRIPTOR = std::mem::zeroed();
        let size = std::mem::size_of_val(&dev);
        let usb = query(StorageDeviceProperty, &mut dev as *mut _ as *mut _, size) > std::mem::offset_of!(STORAGE_DEVICE_DESCRIPTOR, BusType) && dev.BusType == BUS_USB;
        CloseHandle(h);
        let bus = if usb { " (USB)" } else { "" };
        match moving {
            Some(true) => (true, format!("hard disk{bus}")),
            Some(false) => (false, format!("SSD{bus}")),
            // a USB disk that does not say: large files one after another cost an SSD little
            None => (usb, format!("kind unknown{bus}")),
        }
    }
}

#[cfg(not(windows))]
fn ask(_dir: &Path) -> (bool, String) {
    (false, "not asked".into())
}
