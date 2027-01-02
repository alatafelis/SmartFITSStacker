//! GPU (wgpu compute) implementation of stacking and drizzle.

use crate::i18n::tr;
use crate::trf;
use crate::align::Affine;
use crate::cfa::{self, Cfa};
use crate::pipeline::{load_raw, DebayerMode, StackFrame, StackOpts};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------- log

static LOG: Mutex<Option<std::fs::File>> = Mutex::new(None);

/// Set the log file (truncated; the previous one is kept as `<name>_prev.<ext>`). Every `log()`
/// line is appended with a timestamp. Returns a second handle to the file (for crash reports).
pub fn set_log_file(path: &std::path::Path) -> Option<std::fs::File> {
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    if path.exists() {
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let ext = path.extension().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let _ = std::fs::rename(path, path.with_file_name(format!("{stem}_prev.{ext}")));
    }
    let f = std::fs::File::create(path).ok()?;
    let dup = f.try_clone().ok();
    *LOG.lock().unwrap() = Some(f);
    dup
}

pub fn log(msg: &str) {
    use std::io::Write;
    static T0: OnceLock<Instant> = OnceLock::new();
    let t = T0.get_or_init(Instant::now).elapsed().as_secs_f64();
    if let Some(f) = LOG.lock().unwrap().as_mut() {
        let _ = writeln!(f, "[{t:9.3}] {msg}");
        let _ = f.flush();
    }
}

// ---------------------------------------------------------------- device

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub name: String,
    pub backend: String,
    pub max_binding: u64,
    layout: wgpu::BindGroupLayout,
    unpack_layout: wgpu::BindGroupLayout,
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
    /// the driver takes priorities for memory (Vulkan, VK_EXT_memory_priority)
    priority: bool,
}

/// The device while stacking. Made when a stack needs it and given back afterwards (`release`):
/// VRAM is shared with other programs (a local AI model holds most of it), so it is held only
/// while working.
static GPU: Mutex<Option<Arc<Gpu>>> = Mutex::new(None);
/// No usable adapter (found once, not tried again).
static GPU_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Called when the free VRAM is short of what a stack needs (need, free bytes), set by the app: it
/// makes other programs let go of VRAM (unloads local AI models, runs the user's command) and may
/// return a line on who still holds it. Windows does not let one program take another's VRAM.
type VramHook = Arc<dyn Fn(u64, u64) -> Option<String> + Send + Sync>;
static VRAM_HOOK: Mutex<Option<VramHook>> = Mutex::new(None);

/// What the app found out about the GPU during a stack (who else is using it), for the progress line.
static GPU_NOTE: Mutex<String> = Mutex::new(String::new());

pub fn set_gpu_note(s: String) {
    *GPU_NOTE.lock().unwrap() = s;
}

fn gpu_note() -> String {
    GPU_NOTE.lock().unwrap().clone()
}

/// The program ended in the middle of a GPU stack last time: no memory priorities, no memory of our
/// own making, small batches, less RAM for frames (as up to 0.9.2).
static CAREFUL: AtomicBool = AtomicBool::new(false);

pub fn set_careful(on: bool) {
    CAREFUL.store(on, Ordering::Relaxed);
}

pub fn careful() -> bool {
    CAREFUL.load(Ordering::Relaxed)
}

/// Set by the hook when a program did give VRAM back: only then is it worth waiting for.
pub static VRAM_LET_GO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set (or clear) the hook called when VRAM is short (see `VRAM_HOOK`).
pub fn set_vram_hook(f: Option<VramHook>) {
    *VRAM_HOOK.lock().unwrap() = f;
}

/// "name (backend)" of the GPU, kept for the label after the device is given back.
static GPU_INFO: OnceLock<Option<String>> = OnceLock::new();
/// First wgpu error since the last check (validation, out-of-memory, device lost).
static ERR: Mutex<Option<String>> = Mutex::new(None);

fn take_err() -> Result<(), String> {
    match ERR.lock().unwrap().take() {
        Some(e) => {
            log(&format!("wgpu error: {e}"));
            Err(trf!("GPUエラー: {}", "GPU error: {}", e.lines().next().unwrap_or("")))
        }
        None => Ok(()),
    }
}

/// The device, made if there is none now; None when no usable adapter.
pub fn get() -> Option<Arc<Gpu>> {
    if GPU_FAILED.load(Ordering::Relaxed) {
        return None;
    }
    let mut slot = GPU.lock().unwrap();
    if let Some(g) = slot.as_ref() {
        return Some(g.clone());
    }
    match init() {
        Ok(g) => {
            log(&format!("GPU: {} ({}), max storage binding {} MB{}", g.name, g.backend, g.max_binding >> 20, if g.priority { ", memory priority" } else { "" }));
            let _ = GPU_INFO.set(Some(format!("{} ({})", g.name, g.backend)));
            let g = Arc::new(g);
            *slot = Some(g.clone());
            Some(g)
        }
        Err(e) => {
            log(&format!("GPU unavailable: {e}"));
            GPU_FAILED.store(true, Ordering::Relaxed);
            let _ = GPU_INFO.set(None);
            None
        }
    }
}

/// Is a device held now?
pub fn held() -> bool {
    GPU.lock().unwrap().is_some()
}

/// Give the device and all its memory back (call when no job is running): its buffers are freed
/// once the GPU is done with them, then the device itself goes. The next stack makes a new one
/// (about a second).
pub fn release() {
    let g = GPU.lock().unwrap().take();
    if let Some(g) = g {
        let used = vram_free(&g).map(|(free, budget)| budget.saturating_sub(free));
        let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(10)) });
        drop(g);
        match used {
            Some(u) => log(&format!("GPU released ({} MB of VRAM were in use)", u >> 20)),
            None => log("GPU released"),
        }
    }
}

/// "name (backend)" of the GPU (the device is made once to find out).
pub fn info() -> Option<String> {
    if let Some(i) = GPU_INFO.get() {
        return i.clone();
    }
    get().and_then(|_| GPU_INFO.get().cloned().flatten())
}

const ENTRIES: &[&str] = &["prepare", "acc1", "fin1", "acc2", "fin2", "dacc1", "dacc2", "dfin1", "dfin2", "clear", "live", "lvpts", "chdiag", "chpanel", "chupd"];

fn init() -> Result<Gpu, String> {
    let mut idesc = wgpu::InstanceDescriptor::new_without_display_handle();
    idesc.backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12;
    let instance = wgpu::Instance::new(idesc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("adapter: {e}"))?;
    let ai = adapter.get_info();
    let al = adapter.limits();
    if al.max_storage_buffers_per_shader_stage < 11 {
        return Err(format!("storage buffers per stage {} < 11", al.max_storage_buffers_per_shader_stage));
    }
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffers_per_shader_stage = 11;
    limits.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size;
    limits.max_buffer_size = al.max_buffer_size;
    limits.max_compute_workgroups_per_dimension = al.max_compute_workgroups_per_dimension.min(65535);
    let desc = wgpu::DeviceDescriptor { label: Some("fitstack"), required_features: wgpu::Features::empty(), required_limits: limits.clone(), ..Default::default() };
    let (device, queue, priority) = match device_with_priority(&adapter, &desc) {
        Some((d, q)) => (d, q, true),
        None => {
            let (d, q) = pollster::block_on(adapter.request_device(&desc)).map_err(|e| format!("device: {e}"))?;
            (d, q, false)
        }
    };
    device.on_uncaptured_error(Arc::new(|e: wgpu::Error| {
        let mut g = ERR.lock().unwrap();
        if g.is_none() {
            *g = Some(format!("{e}"));
        }
    }));
    device.set_device_lost_callback(|r, m| {
        let mut g = ERR.lock().unwrap();
        if g.is_none() {
            *g = Some(format!("device lost {r:?}: {m}"));
        }
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fitstack.wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()),
    });
    let ro = |b: u32| wgpu::BindGroupLayoutEntry {
        binding: b,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let rw = |b: u32| wgpu::BindGroupLayoutEntry {
        binding: b,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let mut entries = vec![ro(0), ro(1)];
    for b in 2..=10 {
        entries.push(rw(b));
    }
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("fs"), entries: &entries });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("fs"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
    let mut pipes = HashMap::new();
    for &e in ENTRIES {
        let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(e),
            layout: Some(&pl),
            module: &module,
            entry_point: Some(e),
            compilation_options: Default::default(),
            cache: None,
        });
        pipes.insert(e, p);
    }
    let (unpack_layout, more) = unpack_pipes(&device);
    pipes.extend(more);
    take_err()?;
    Ok(Gpu {
        unpack_layout,
        device,
        queue,
        name: ai.name.clone(),
        backend: format!("{:?}", ai.backend),
        max_binding: (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size),
        layout,
        pipes,
        priority,
    })
}

/// The kernels of `unpack.wgsl`.
fn unpack_pipes(device: &wgpu::Device) -> (wgpu::BindGroupLayout, Vec<(&'static str, wgpu::ComputePipeline)>) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("unpack.wgsl"), source: wgpu::ShaderSource::Wgsl(include_str!("unpack.wgsl").into()) });
    let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..4)
        .map(|b| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: b < 3 }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        })
        .collect();
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("unpack"), entries: &entries });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("unpack"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
    let pipes = ["unpack", "patch_px"]
        .map(|e| {
            let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(e),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(e),
                compilation_options: Default::default(),
                cache: None,
            });
            (e, p)
        })
        .into_iter()
        .collect();
    (layout, pipes)
}

/// A Vulkan device that may say how much its memory matters (VK_EXT_memory_priority and, where
/// there, VK_EXT_pageable_device_local_memory): when the programs on the GPU want more VRAM than
/// there is, Windows moves the less important to system memory. None: the usual device is made.
fn device_with_priority(adapter: &wgpu::Adapter, desc: &wgpu::DeviceDescriptor) -> Option<(wgpu::Device, wgpu::Queue)> {
    use ash::{ext, vk};
    use wgpu::hal::api::Vulkan;
    if careful() || adapter.get_info().backend != wgpu::Backend::Vulkan || std::env::var_os("SFS_NOPRIO").is_some() {
        return None;
    }
    // SAFETY: the extensions are added only where the driver offers them and has the feature, and
    // nothing wgpu asked for is changed; the device goes back to the adapter it came from
    unsafe {
        let open = {
            let ha = adapter.as_hal::<Vulkan>()?;
            let caps = ha.physical_device_capabilities();
            if !caps.supports_extension(ext::memory_priority::NAME) {
                return None;
            }
            let pageable = caps.supports_extension(ext::pageable_device_local_memory::NAME);
            let (mut has1, mut has2) = (vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default(), vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default());
            {
                let mut f = vk::PhysicalDeviceFeatures2::default().push_next(&mut has1);
                if pageable {
                    f = f.push_next(&mut has2);
                }
                ha.shared_instance().raw_instance().get_physical_device_features2(ha.raw_physical_device(), &mut f);
            }
            if has1.memory_priority == 0 {
                return None;
            }
            let pageable = pageable && has2.pageable_device_local_memory != 0;
            let mut f1 = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
            let mut f2 = vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default().pageable_device_local_memory(true);
            let (r1, r2) = (&mut f1, &mut f2);
            ha.open_with_callback(
                desc.required_features,
                &desc.required_limits,
                &desc.memory_hints,
                Some(Box::new(move |args| {
                    args.extensions.push(ext::memory_priority::NAME);
                    *args.create_info = args.create_info.push_next(r1);
                    if pageable {
                        args.extensions.push(ext::pageable_device_local_memory::NAME);
                        *args.create_info = args.create_info.push_next(r2);
                    }
                })),
            )
        };
        match open.map_err(|e| e.to_string()).and_then(|o| adapter.create_device_from_hal::<Vulkan>(o, desc).map_err(|e| e.to_string())) {
            Ok(r) => Some(r),
            Err(e) => {
                log(&format!("GPU: no device with memory priorities ({e})"));
                None
            }
        }
    }
}

/// A Vulkan buffer with memory of its own, of a type that has `want` and none of `not`, mapped when
/// it can be (pointer, else null). None when it cannot be had.
fn own_buffer(g: &Gpu, label: &str, size: u64, usage: wgpu::BufferUsages, want: ash::vk::MemoryPropertyFlags, not: ash::vk::MemoryPropertyFlags) -> Option<(wgpu::Buffer, *mut u8)> {
    use ash::vk;
    use wgpu::hal::api::Vulkan;
    let size = size.max(16).next_multiple_of(4);
    let mut vu = vk::BufferUsageFlags::empty();
    for (w, v) in [
        (wgpu::BufferUsages::STORAGE, vk::BufferUsageFlags::STORAGE_BUFFER),
        (wgpu::BufferUsages::COPY_SRC, vk::BufferUsageFlags::TRANSFER_SRC),
        (wgpu::BufferUsages::COPY_DST, vk::BufferUsageFlags::TRANSFER_DST),
    ] {
        if usage.contains(w) {
            vu |= v;
        }
    }
    // SAFETY: buffer and memory are made on wgpu's own device and handed over to it (it frees
    // both); everything is undone on an error
    unsafe {
        let (buf, mem, ptr) = {
            let hd = g.device.as_hal::<Vulkan>()?;
            let dev = hd.raw_device();
            let mp = hd.shared_instance().raw_instance().get_physical_device_memory_properties(hd.raw_physical_device());
            let buf = dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vu).sharing_mode(vk::SharingMode::EXCLUSIVE), None).ok()?;
            let req = dev.get_buffer_memory_requirements(buf);
            let ty = (0..mp.memory_type_count).find(|&i| {
                let f = mp.memory_types[i as usize].property_flags;
                req.memory_type_bits & (1 << i) != 0 && f.contains(want) && !f.intersects(not)
            });
            let Some(ty) = ty else {
                dev.destroy_buffer(buf, None);
                return None;
            };
            let mut pr = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
            let mut ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
            if g.priority {
                ai = ai.push_next(&mut pr);
            }
            let Ok(mem) = dev.allocate_memory(&ai, None) else {
                dev.destroy_buffer(buf, None);
                return None;
            };
            let mut ptr = std::ptr::null_mut();
            let mut ok = dev.bind_buffer_memory(buf, mem, 0).is_ok();
            if ok && want.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                match dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) {
                    Ok(p) => ptr = p as *mut u8,
                    Err(_) => ok = false,
                }
            }
            if !ok {
                dev.destroy_buffer(buf, None);
                dev.free_memory(mem, None);
                return None;
            }
            (buf, mem, ptr)
        };
        let hb = wgpu::hal::vulkan::Buffer::from_raw_managed(buf, mem, 0, size);
        Some((g.device.create_buffer_from_hal::<Vulkan>(hb, &wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false }), ptr))
    }
}

/// A large buffer of the stack: in VRAM with the highest priority where the driver takes one.
fn vram_storage(g: &Gpu, label: &str, size: u64) -> wgpu::Buffer {
    use ash::vk::MemoryPropertyFlags as F;
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
    if g.priority && size >= 1 << 20 {
        if let Some((b, _)) = own_buffer(g, label, size, usage, F::DEVICE_LOCAL, F::HOST_VISIBLE | F::LAZILY_ALLOCATED) {
            // (new memory holds anything; wgpu clears only the buffers it makes itself)
            let mut enc = g.device.create_command_encoder(&Default::default());
            enc.clear_buffer(&b, 0, None);
            g.queue.submit([enc.finish()]);
            return b;
        }
    }
    storage(&g.device, label, size)
}

/// Where the frames of a batch wait for the GPU: system memory the GPU can read. wgpu's own
/// transfer buffers are put in VRAM where the whole VRAM can be written by the CPU (resizable
/// BAR): hundreds of MB that no plan counted, in a card that was full.
struct Upload {
    buf: wgpu::Buffer,
    ptr: *mut u8,
    size: u64,
    /// the submission that reads what is in it
    read_by: Option<wgpu::SubmissionIndex>,
}

impl Upload {
    fn new(g: &Gpu, size: u64) -> Option<Upload> {
        use ash::vk::MemoryPropertyFlags as F;
        if g.backend != "Vulkan" || careful() {
            return None;
        }
        let host = F::HOST_VISIBLE | F::HOST_COHERENT;
        // (a GPU without memory of its own has only the one kind)
        let (buf, ptr) = own_buffer(g, "upload", size, wgpu::BufferUsages::COPY_SRC, host, F::DEVICE_LOCAL).or_else(|| own_buffer(g, "upload", size, wgpu::BufferUsages::COPY_SRC, host, F::empty()))?;
        (!ptr.is_null()).then(|| Upload { size: buf.size(), buf, ptr, read_by: None })
    }

    /// Write at a byte offset (the GPU must be done with what was there).
    fn put(&self, at: u64, bytes: &[u8]) {
        assert!(at + bytes.len() as u64 <= self.size);
        // SAFETY: inside the mapping, which lives as long as the buffer held here; nobody else
        // writes there
        let to = unsafe { std::slice::from_raw_parts_mut(self.ptr.add(at as usize), bytes.len()) };
        // (one thread copied 58 GB in 9 s of a 23 s stack)
        to.par_chunks_mut(2 << 20).zip(bytes.par_chunks(2 << 20)).for_each(|(t, f)| t.copy_from_slice(f));
    }
}

// ---------------------------------------------------------------- frame loading (with optional RAM cache)

struct Raw {
    /// the values (empty when `packed` has them)
    data: Arc<Vec<f32>>,
    /// a 16-bit frame as it is in its file, decoded on the GPU: half the RAM and half the transfer
    /// of decoded values, and nothing to do for the CPU (1513 frames with 17 strips: 20000 times
    /// decoded again because they did not fit, 133 GB sent, 95 s)
    packed: Option<Packed>,
    w: usize,
    h: usize,
    planes: usize,
    cfa: Option<Cfa>,
    /// a frame held for the strictness comparison (`StackOpts::cache`): already debayered and cut;
    /// (frame pixels per image pixel, image offset x, y of the part held)
    cut: Option<(f64, usize, usize)>,
}

struct Packed {
    img: crate::fits::Image16,
    /// hot pixels: (position, bits of the value)
    patches: Vec<u32>,
}

impl Raw {
    /// Bytes sent for the whole frame.
    fn sent(&self) -> u64 {
        match &self.packed {
            Some(p) => (self.w * self.h * self.planes * 2 + p.patches.len() * 4) as u64,
            None => (self.data.len() * 4) as u64,
        }
    }

    /// Bytes it takes in RAM.
    fn held(&self) -> usize {
        self.packed.as_ref().map_or(self.data.len() * 4, |p| p.img.file.len())
    }
}

/// Decoded frames kept for the second pass (and further strips).
type Cache = crate::pipeline::Kept<Arc<Raw>>;

/// Frames sent to the GPU together in one submit: at most this many, and up to about this many
/// bytes of raw data. Every submit has a fixed cost when the video memory is full (an LLM loaded
/// beside, say): Windows makes all the buffers resident again, about 0.3-0.6 s on an RTX 5090
/// with 32 GB taken, against 0.04 s of work per frame. Batching spreads that cost.
///
/// The frames wait in system memory and go through one raw frame's VRAM one after another, so a
/// large batch takes no more VRAM than a small one. (Before 0.9.3 every frame of a batch had a
/// place in VRAM, and the plan went down to 2 frames when VRAM was short: eight times as many
/// submits exactly where each cost most; 993 frames took 0.24 s per submit.)
const BATCH_FRAMES: usize = 16;
/// The batch grows up to this while the GPU is done with one quickly (see `BATCH_S`).
const BATCH_MOST: usize = 64;
const BATCH_BYTES: u64 = 512 << 20;
/// GPU seconds a batch may take to grow, and above which it shrinks (Windows resets a GPU that is
/// busy with one piece of work for two seconds).
const BATCH_S: (f64, f64) = (0.25, 1.0);

/// How far the loaders may read ahead of the frame that is added next. Frames are added in file
/// order, so those read before their turn wait in RAM; without a limit, one slow file let the other
/// loaders read hundreds of frames (33 MB each) meanwhile, and the app died of it (0.9.3, 1648
/// frames).
#[derive(Default)]
struct Window {
    /// (frame that is added next, the stack has ended)
    at: Mutex<(usize, bool)>,
    moved: std::sync::Condvar,
}

impl Window {
    /// Wait until frame `i` is less than `reach` ahead. False: nothing more is to be read.
    fn wait(&self, i: usize, reach: usize, cancel: &AtomicBool) -> bool {
        let mut g = self.at.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if g.1 || cancel.load(Ordering::Relaxed) {
                return false;
            }
            if i < g.0 + reach {
                return true;
            }
            g = self.moved.wait_timeout(g, Duration::from_millis(200)).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    fn reached(&self, next: usize) {
        self.at.lock().unwrap_or_else(|e| e.into_inner()).0 = next;
        self.moved.notify_all();
    }
}

struct WindowEnd<'a>(&'a Window);

impl Drop for WindowEnd<'_> {
    fn drop(&mut self) {
        self.0.at.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
        self.0.moved.notify_all();
    }
}

fn drizzle_with_cache(o: &StackOpts) -> bool {
    o.drizzle && o.cache.is_some()
}

fn load(sf: &StackFrame, o: &StackOpts, cache: Option<&Cache>) -> Result<Arc<Raw>, String> {
    // held for the comparison: shared, not copied (hot pixels and flattening already applied)
    if let Some(pre) = o.cache.as_ref().and_then(|c| c.get(&sf.path)) {
        return Ok(Arc::new(Raw { data: pre.data.clone(), packed: None, w: pre.w, h: pre.h, planes: pre.planes, cfa: None, cut: Some((pre.s, pre.ox, pre.oy)) }));
    }
    if let Some(c) = cache {
        if let Some(r) = c.take(&sf.path) {
            return Ok(r);
        }
    }
    if !o.flatten_bg && std::env::var_os("SFS_NOPACK").is_none() {
        if let Some(img) = crate::fits::read_fits16(&sf.path)? {
            let cfa = sf.cfa.or(crate::pipeline::raw_cfa(&img.header, img.planes, o.choice)).filter(|_| img.planes == 1);
            let mut patches = Vec::new();
            if !o.hot.is_empty() && img.w == o.ref_w && img.h == o.ref_h && img.planes == 1 {
                patches = cfa::fixed_pixels(|i| img.at(i), img.w, img.h, cfa, &o.hot).into_iter().flat_map(|(i, v)| [i, v.to_bits()]).collect();
            }
            let r = Arc::new(Raw { w: img.w, h: img.h, planes: img.planes, cfa, data: Arc::new(Vec::new()), packed: Some(Packed { img, patches }), cut: None });
            if let Some(c) = cache {
                c.put(&sf.path, &r, r.held());
            }
            return Ok(r);
        }
    }
    let (mut img, cfa) = load_raw(&sf.path, o.choice)?;
    let cfa = sf.cfa.or(cfa).filter(|_| img.planes == 1);
    if !o.hot.is_empty() && img.w == o.ref_w && img.h == o.ref_h && (cfa.is_some() || img.planes == 1) {
        cfa::fix_pixels(&mut img.data, img.w, img.h, cfa, &o.hot);
    }
    if o.flatten_bg {
        crate::pipeline::flatten_raw(&mut img.data, img.w, img.h, img.planes, cfa);
    }
    let r = Arc::new(Raw { w: img.w, h: img.h, planes: img.planes, cfa, data: Arc::new(img.data), packed: None, cut: None });
    if let Some(c) = cache {
        c.put(&sf.path, &r, r.held());
    }
    Ok(r)
}

// ---------------------------------------------------------------- parameters

const NP: usize = 128;

fn put_aff(p: &mut [f32], o: usize, a: &Affine) {
    for i in 0..6 {
        p[o + i] = a.m[i] as f32;
    }
}

#[allow(clippy::too_many_arguments)]
fn params(sf: &StackFrame, o: &StackOpts, raw: &Raw, cw: usize, rows: usize, planes: usize, c2r: &Affine, kappa: f32, drizzle: bool) -> (Vec<f32>, usize, usize) {
    let mut p = vec![0f32; NP];
    let s = match raw.cut {
        Some((s, _, _)) => s,
        None if drizzle || raw.cfa.is_none() || o.debayer == DebayerMode::Bilinear => 1.0,
        None => 2.0,
    };
    let (iw, ih) = if s > 1.5 && raw.cut.is_none() { (raw.w / 2, raw.h / 2) } else { (raw.w, raw.h) };
    p[0] = cw as f32;
    p[1] = rows as f32;
    p[2] = iw as f32;
    p[3] = ih as f32;
    p[4] = planes as f32;
    p[5] = raw.planes as f32;
    let dist = sf.dist.as_ref().filter(|d| d.w == sf.w && d.h == sf.h && !d.is_identity());
    p[6] = if dist.is_some() { 1.0 } else { 0.0 };
    p[7] = kappa;
    p[8] = sf.weight.max(1e-6);
    put_aff(&mut p, 16, c2r);
    put_aff(&mut p, 22, &sf.t.inverse());
    // frame px -> image px (of the part held: minus its offset)
    let f2i = Affine::scale_offset(s, (s - 1.0) / 2.0).inverse();
    match raw.cut {
        Some((_, ox, oy)) => put_aff(&mut p, 28, &Affine::translate(-(ox as f64), -(oy as f64)).compose(&f2i)),
        None => put_aff(&mut p, 28, &f2i),
    }
    if let Some(d) = dist {
        let (cx, cy, sc, ix, iy) = d.inverse_coeffs();
        p[34] = cx as f32;
        p[35] = cy as f32;
        p[36] = sc as f32;
        for j in 0..10 {
            p[37 + j] = ix[j] as f32;
            p[47 + j] = iy[j] as f32;
        }
    }
    for c in 0..3 {
        p[57 + c] = sf.chan_bg[c];
        p[61 + c] = o.ref_bg[c];
        for k in 0..6 {
            p[96 + c * 6 + k] = sf.level[c][k];
        }
        p[114 + c] = sf.level[c][6];
    }
    p[60] = sf.gain;
    // frame size (levels, feathering) and, for raw data, its row length; a held part: its offset
    // in image px (124, 125) so that its pixels map to frame px
    match raw.cut {
        Some((_, ox, oy)) => {
            p[73] = sf.w as f32;
            p[74] = sf.h as f32;
            p[124] = ox as f32;
            p[125] = oy as f32;
        }
        None => {
            p[73] = raw.w as f32;
            p[74] = raw.h as f32;
        }
    }
    p[75] = s as f32;
    p[76] = match raw.cfa {
        Some(Cfa::RGGB) => 0.0,
        Some(Cfa::BGGR) => 1.0,
        Some(Cfa::GRBG) => 2.0,
        Some(Cfa::GBRG) => 3.0,
        None => -1.0,
    };
    if let Some((mx, my, mr)) = sf.mask {
        p[77] = 1.0;
        p[78] = mx as f32;
        p[79] = my as f32;
        p[80] = mr as f32;
    }
    p[82] = crate::drizzle::PIXFRAC as f32;
    // output pixels per input pixel (drizzle)
    let r2c = c2r.inverse();
    let a = r2c.compose(&sf.t);
    p[83] = a.scale() as f32;
    p[84] = 1.0;
    p[85] = if drizzle { 1.0 } else { 0.0 };
    p[86] = if o.mosaic { crate::pipeline::FEATHER } else { 0.0 };
    if let Some([x0, y0, x1, y1]) = sf.valid {
        p[87] = 1.0;
        p[88] = x0 as f32;
        p[89] = y0 as f32;
        p[90] = x1 as f32;
        p[91] = y1 as f32;
    }
    if let Some(g) = &sf.bgcorr {
        p[120] = 1.0;
        p[121] = g.gw as f32;
        p[122] = g.gh as f32;
        p[123] = g.cell;
        for c in 0..3 {
            p.extend_from_slice(&g.v[c]);
        }
    }
    (p, iw, ih)
}

// ---------------------------------------------------------------- run

struct Bufs {
    acc: Vec<wgpu::Buffer>, // A..G
    cnt: wgpu::Buffer,
}

fn storage(dev: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn groups_1d(n: usize) -> (u32, u32) {
    let g = n.div_ceil(256).max(1);
    if g <= 65535 {
        (g as u32, 1)
    } else {
        (65535, g.div_ceil(65535) as u32)
    }
}

/// Free VRAM for this program: the driver's budget of the largest device-local heap minus what this
/// program already uses there, and the budget (Vulkan with VK_EXT_memory_budget; None otherwise).
/// The budget already leaves out what other programs (a game, a local AI model) hold.
fn vram_free(g: &Gpu) -> Option<(u64, u64)> {
    vram_heap(g).map(|h| (h.budget.saturating_sub(h.usage), h.budget))
}

/// The largest device-local heap: its size, the driver's budget for this program and what this
/// program uses of it.
struct VramHeap {
    size: u64,
    budget: u64,
    usage: u64,
    /// what this program uses of the other heaps (system memory the GPU reaches across the bus)
    usage_other: u64,
}

fn vram_heap(g: &Gpu) -> Option<VramHeap> {
    use ash::vk;
    // SAFETY: read-only queries on the device's own physical device
    unsafe {
        let hd = g.device.as_hal::<wgpu::hal::api::Vulkan>()?;
        let inst = hd.shared_instance().raw_instance();
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mp = {
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            inst.get_physical_device_memory_properties2(hd.raw_physical_device(), &mut props);
            props.memory_properties
        };
        let n = (mp.memory_heap_count as usize).min(vk::MAX_MEMORY_HEAPS);
        let mut best: Option<(usize, VramHeap)> = None;
        for i in 0..n {
            if mp.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                let (b, u) = (budget.heap_budget[i], budget.heap_usage[i]);
                if b > 0 && best.as_ref().is_none_or(|(_, h)| b > h.budget) {
                    best = Some((i, VramHeap { size: mp.memory_heaps[i].size, budget: b, usage: u, usage_other: 0 }));
                }
            }
        }
        best.map(|(bi, mut h)| {
            h.usage_other = (0..n).filter(|&i| i != bi && !mp.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|i| budget.heap_usage[i]).sum();
            h
        })
    }
}

/// The adapter's LUID (Windows), to pick its entries among the GPU memory counters.
fn adapter_luid(g: &Gpu) -> Option<[u8; 8]> {
    use ash::vk;
    // SAFETY: a read-only query on the device's own physical device
    unsafe {
        let hd = g.device.as_hal::<wgpu::hal::api::Vulkan>()?;
        let inst = hd.shared_instance().raw_instance();
        let mut id = vk::PhysicalDeviceIDProperties::default();
        {
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            inst.get_physical_device_properties2(hd.raw_physical_device(), &mut props);
        }
        (id.device_luid_valid != 0).then_some(id.device_luid)
    }
}

/// Bytes of this GPU's VRAM that other programs hold (set by the app; Windows' per-process GPU
/// memory counters). The driver's budget does not always show them: a local AI model on CUDA held
/// most of a 32 GB card while the budget said 27 GB were free, and the stack's buffers went to
/// system memory without an error (60 s per batch instead of 0.25 s).
type VramProbe = Arc<dyn Fn(Option<[u8; 8]>) -> Option<u64> + Send + Sync>;
static VRAM_PROBE: Mutex<Option<VramProbe>> = Mutex::new(None);

/// Set (or clear) the probe of VRAM held by other programs (see `VRAM_PROBE`).
pub fn set_vram_probe(f: Option<VramProbe>) {
    *VRAM_PROBE.lock().unwrap() = f;
}

/// Free VRAM really usable now: the driver's budget minus this program's use, and no more than the
/// heap minus what all programs hold (when the probe can tell). (free, budget)
fn vram_now(g: &Gpu) -> Option<(u64, u64)> {
    let h = vram_heap(g)?;
    let mut free = h.budget.saturating_sub(h.usage);
    let probe = VRAM_PROBE.lock().unwrap().clone();
    if let Some(others) = probe.and_then(|p| p(adapter_luid(g))) {
        let real = h.size.saturating_sub(others + h.usage);
        if real < free {
            // (looked at four times a second while other programs let go: one line per change)
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
            if SAID.swap(real >> 26, Ordering::Relaxed) != real >> 26 {
                log(&format!("GPU VRAM: other programs hold {} MB of {} MB; free {} MB (the driver said {} MB)", others >> 20, h.size >> 20, real >> 20, free >> 20));
            }
            free = real;
        }
    }
    Some((free, h.budget))
}

/// Bytes of VRAM the last try found in place (buffers that went to system memory left out), for
/// the next try's plan.
static LAST_FIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A frame's box on the strip (x, y, w, h): canvas columns, rows counted from the strip's first `ya`.
fn frame_box(f: &StackFrame, r2c: &Affine, cw: usize, ya: usize, sh: usize) -> (usize, usize, usize, usize) {
    let [x0, y0, x1, y1] = crate::pipeline::canvas_box(f, r2c);
    let cl = |v: f64, hi: usize| v.clamp(0.0, hi as f64) as usize;
    let (bx0, bx1) = (cl(x0, cw), cl(x1, cw));
    let (by0, by1) = (cl(y0 - ya as f64, sh), cl(y1 - ya as f64, sh));
    (bx0, by0, bx1 - bx0, by1 - by0)
}

/// The part of the raw frame (`w` x `h`) that a frame's box on the strip reads (x0, y0, x1, y1): only
/// its rows are sent to the GPU and only it is debayered. The strips of a tall canvas otherwise sent
/// every frame whole, once per strip and pass. The shader reads what an earlier frame left outside
/// of it, so it must never be too small: the same map as the shader's, on a grid, with a margin far
/// above what the map bends between two grid points (test `raw_part_holds_all_that_is_read`).
fn raw_part(f: &StackFrame, sub: &Affine, (bx, by, bw, bh): (usize, usize, usize, usize), w: usize, h: usize) -> (usize, usize, usize, usize) {
    if bw == 0 || bh == 0 {
        return (0, 0, 0, 0);
    }
    let m = f.t.inverse().compose(sub);
    let dist = f.dist.as_ref().filter(|d| d.w == f.w && d.h == f.h && !d.is_identity());
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for iy in 0..=8 {
        for ix in 0..=8 {
            let q = m.apply(bx as f64 + bw as f64 * ix as f64 / 8.0, by as f64 + bh as f64 * iy as f64 / 8.0);
            let q = dist.map_or(q, |d| d.distort(q.0, q.1));
            for (k, v) in [q.0, q.1].into_iter().enumerate() {
                lo[k] = lo[k].min(v);
                hi[k] = hi[k].max(v);
            }
        }
    }
    let side = |k: usize, n: usize| {
        // no usable numbers: all of it
        if !(lo[k] <= hi[k]) {
            return (0, n);
        }
        // neighbours for the debayering and the interpolation, and the bend between the points
        const MORE: f64 = 24.0;
        let cl = |v: f64| v.clamp(0.0, n as f64) as usize;
        // even: whole Bayer cells
        let (a, b) = (cl((lo[k] - MORE).floor()) & !1, cl((hi[k] + MORE).ceil()).next_multiple_of(2).min(n));
        // nearly all of it: all of it
        if (b - a) * 10 >= n * 9 { (0, n) } else { (a, b) }
    };
    let ((x0, x1), (y0, y1)) = (side(0, w), side(1, h));
    (x0, y0, x1, y1)
}

/// Seconds the GPU may take for one submission before it is given up (the stack then falls back
/// to the CPU). Normally a batch takes well under a second; a slow software GPU a few seconds.
const GPU_WAIT_MAX: u64 = 300;

/// Wait for the latest GPU submission a second at a time: a cancel is honoured within a second, a
/// wait over 10 s goes to the log every 10 s (what was waited for), and after `GPU_WAIT_MAX` s the
/// GPU is given up. (A wait without a limit left the stack and its cancel hanging.)
fn wait_gpu(g: &Gpu, cancel: Option<&AtomicBool>, what: &str) -> Result<(), String> {
    wait_gpu_for(g, None, cancel, what)
}

/// `wait_gpu` for one submission (None: the latest).
fn wait_gpu_for(g: &Gpu, idx: Option<wgpu::SubmissionIndex>, cancel: Option<&AtomicBool>, what: &str) -> Result<(), String> {
    let t = Instant::now();
    let mut said = 0u64;
    loop {
        match g.device.poll(wgpu::PollType::Wait { submission_index: idx.clone(), timeout: Some(Duration::from_secs(1)) }) {
            Ok(_) => {
                if said > 0 {
                    log(&format!("GPU {what}: finished after {:.1} s", t.elapsed().as_secs_f64()));
                }
                return Ok(());
            }
            Err(wgpu::PollError::Timeout) => {}
            Err(e) => return Err(format!("poll: {e}")),
        }
        let sec = t.elapsed().as_secs();
        if sec >= 10 * (said + 1) {
            said = sec / 10;
            log(&format!("GPU {what}: still waiting for the GPU after {sec} s"));
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(crate::i18n::cancelled());
        }
        if sec >= GPU_WAIT_MAX {
            return Err(format!("GPU did not finish {what} in {sec} s"));
        }
    }
}

/// The answer of `map_async`. It comes while the GPU is waited for, so it is there afterwards; a
/// driver that never sends it must not hold the stack for good.
fn mapped(rx: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>) -> Result<(), String> {
    rx.recv_timeout(Duration::from_secs(10)).map_err(|e| format!("map: {e}"))?.map_err(|e| format!("map: {e}"))
}

/// Read `bytes` from `offset` of a GPU buffer.
fn read_back_at(g: &Gpu, buf: &wgpu::Buffer, offset: u64, bytes: u64, cancel: Option<&AtomicBool>) -> Result<Vec<u8>, String> {
    let mut v = Vec::new();
    read_back(g, &mut Vec::new(), &[(buf, offset, bytes)], cancel, &mut |p| v = p[0].to_vec())?;
    Ok(v)
}

/// Read parts (buffer, offset, bytes) of GPU buffers in one submission and hand them over as they
/// lie in the mapped memory. `staging`: the buffers for it, kept from call to call.
fn read_back(
    g: &Gpu,
    staging: &mut Vec<wgpu::Buffer>,
    parts: &[(&wgpu::Buffer, u64, u64)],
    cancel: Option<&AtomicBool>,
    take: &mut dyn FnMut(&[&[u8]]),
) -> Result<(), String> {
    let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rb") });
    for (k, &(buf, offset, bytes)) in parts.iter().enumerate() {
        if staging.get(k).is_none_or(|b| b.size() < bytes) {
            let b = g.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            staging.truncate(k);
            staging.push(b);
        }
        enc.copy_buffer_to_buffer(buf, offset, &staging[k], 0, bytes);
    }
    g.queue.submit([enc.finish()]);
    let rx: Vec<_> = parts
        .iter()
        .enumerate()
        .map(|(k, p)| {
            let (tx, rx) = std::sync::mpsc::channel();
            staging[k].map_async(wgpu::MapMode::Read, ..p.2, move |r| {
                let _ = tx.send(r);
            });
            rx
        })
        .collect();
    wait_gpu(g, cancel, "read-back")?;
    take_err()?;
    for r in &rx {
        mapped(r)?;
    }
    {
        let views = parts.iter().enumerate().map(|(k, p)| staging[k].get_mapped_range(..p.2).map_err(|e| format!("range: {e:?}"))).collect::<Result<Vec<_>, _>>()?;
        take(&views.iter().map(|v| &v[..]).collect::<Vec<&[u8]>>());
    }
    for b in &staging[..parts.len()] {
        b.unmap();
    }
    Ok(())
}

/// Stack (or drizzle) all frames onto the canvas with the GPU.
/// Returns planar data and coverage, like the CPU path.
#[allow(clippy::too_many_arguments)]
pub fn stack_canvas(
    frames: &[StackFrame],
    o: &StackOpts,
    planes: usize,
    cw: usize,
    ch: usize,
    c2r: Affine,
    progress: &(dyn Fn(f32, &str) + Sync),
    cancel: &AtomicBool,
    live: Option<&crate::live::LiveCanvas>,
) -> Result<(Vec<f32>, Vec<u16>), String> {
    // the GPU refused memory after all (more taken by others since it was measured): the plan is
    // halved and tried again on the GPU, twice, before the CPU takes over
    let mut shrink = 0u32;
    let mut cap: Option<u64> = None;
    // this program's VRAM before the first try: a retry waits until the refused buffers are gone
    let base = get().and_then(|g| vram_heap(&g)).map(|h| h.usage);
    loop {
        LAST_FIT.store(0, Ordering::Relaxed);
        match stack_canvas_plan(frames, o, planes, cw, ch, c2r, progress, cancel, live, shrink, cap) {
            Err(e) if shrink < 2 && is_oom(&e) => {
                shrink += 1;
                // what did fit (buffers in system memory found), else half of the last plan
                let fit = LAST_FIT.load(Ordering::Relaxed);
                cap = (fit > 0).then_some(fit / 10 * 9);
                log(&format!("GPU out of memory ({e}): trying again with a smaller plan"));
                // the refused buffers are freed before the next try allocates (and measures)
                if let Some(g) = get() {
                    let t = Instant::now();
                    loop {
                        let _ = g.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(1)) });
                        let now = vram_heap(&g).map(|h| h.usage);
                        if base.zip(now).is_none_or(|(b, n)| n <= b + (64 << 20)) || t.elapsed().as_secs() >= 3 {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
            }
            r => return r,
        }
    }
}

/// A GPU error that says it ran out of memory.
fn is_oom(e: &str) -> bool {
    let l = e.to_ascii_lowercase();
    l.contains("out of memory") || l.contains("outofmemory") || l.contains("out_of_memory")
}

/// `stack_canvas` with the free VRAM taken as 1/2^`shrink` of what was measured.
#[allow(clippy::too_many_arguments)]
fn stack_canvas_plan(
    frames: &[StackFrame],
    o: &StackOpts,
    planes: usize,
    cw: usize,
    ch: usize,
    c2r: Affine,
    progress: &(dyn Fn(f32, &str) + Sync),
    cancel: &AtomicBool,
    live: Option<&crate::live::LiveCanvas>,
    shrink: u32,
    fit_cap: Option<u64>,
) -> Result<(Vec<f32>, Vec<u16>), String> {
    let garc = get().ok_or(tr("GPUが使えません", "GPU not available"))?;
    let g: &Gpu = &garc;
    // held parts (strictness comparison) are already debayered; drizzle needs the raw frames
    if drizzle_with_cache(o) {
        return Err("drizzle on held parts".into());
    }
    let _ = ERR.lock().unwrap().take();
    let t_all = Instant::now();
    crate::fits::disk_use_start();
    let drizzle = o.drizzle;
    let nbuf = if drizzle { 7 } else { 4 };
    // strip height from the per-buffer limit
    let per_row = (cw * planes * 4) as u64;
    // ("low memory" is about RAM: on the GPU the plan below fits the strips to the free VRAM, and
    // 512 MB strips and 128 MB batches left the GPU waiting)
    let cap = g.max_binding.min(2u64 << 30);
    let mut rows = ((cap / per_row.max(1)) as usize).clamp(16, ch.max(16)).min(ch);
    // VRAM: what the stack needs is worked out and set aside before it starts. Over the free VRAM
    // (the driver's budget minus what this program uses) Windows moves buffers to system memory
    // and a stack crawled or seemed to hang (a 6925x11727 mosaic beside other programs on the GPU).
    // Short of it, the stack stays on the GPU (the CPU is several times slower):
    // 1. other programs are asked to let go (the app's hook: local AI models, the user's command),
    //    and the free VRAM is looked at again for a few seconds while the driver takes it back;
    // 2. the plan shrinks to fit: more strips, at most about
    //    64 (420 strips of 16 rows took over 10 minutes where one took 45 s);
    // 3. if even that does not fit, that plan runs beyond the budget (some buffers in system
    //    memory: slower, still faster than the CPU).
    let fmax = frames.iter().map(|f| (f.w * f.h) as u64).max().unwrap_or(0);
    // raw frame: one plane for Bayer or mono data, up to three for colour or stacked inputs; the
    // debayered one: as many as the result has
    let raw_max = frames.iter().map(|f| (f.w * f.h * if f.cfa.is_some() { 1 } else { f.planes.clamp(1, 4) } * 4) as u64).max().unwrap_or(0);
    let deb_need = if drizzle { 16 } else { fmax * planes as u64 * 4 };
    let per_row_all = cw as u64 * (nbuf as u64 * planes as u64 * 4 + 4);
    // drizzle strips carry a few extra rows above and below
    let extra_rows = if drizzle { 2 * crate::drizzle::STRIP_MARGIN } else { 0 };
    let need_of = |r: usize| (r + extra_rows).min(ch) as u64 * per_row_all + raw_max * 3 / 2 + deb_need + (64 << 20);
    // test: env VRAMFREE (MB) stands in for the free VRAM (VRAMFREE2: after the hook)
    let fake = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok()).map(|mb| (mb << 20, mb << 20));
    let mut vram = fake("VRAMFREE").or_else(|| vram_now(g));
    // this program's VRAM before the buffers: their placement is checked after they are made
    let used0 = vram_heap(g).map(|h| (h.usage, h.usage_other));
    if shrink > 0 {
        // after a refusal: what fitted last time, or a fraction of what was free (or of the plan)
        let base = vram.map_or(need_of(rows), |v| v.0);
        vram = Some((fit_cap.unwrap_or(base >> shrink), vram.map_or(base, |v| v.1)));
    }
    // test: env GPUOOM makes the first try fail as if the GPU had refused memory
    if shrink == 0 && std::env::var_os("GPUOOM").is_some() {
        return Err("GPU error: Out of Memory (test)".into());
    }
    let mut holders: Option<String> = None;
    if let Some((free, _)) = vram.filter(|_| shrink <= 1) {
        let full = need_of(rows);
        let hook = VRAM_HOOK.lock().unwrap().clone();
        if free / 10 * 8 < full {
            if let Some(h) = hook {
                log(&format!("GPU VRAM short before the stack: need {} MB, free {} MB; asking other programs to let go", full >> 20, free >> 20));
                VRAM_LET_GO.store(false, Ordering::Relaxed);
                holders = h(full, free);
                // the driver gives the memory back over a moment (not waited for when nobody let
                // go: that was two seconds in front of every stack)
                let patience = if VRAM_LET_GO.load(Ordering::Relaxed) { 2.0 } else { 0.25 };
                let t = Instant::now();
                let mut moved = (free, Instant::now());
                loop {
                    vram = fake("VRAMFREE2").or_else(|| fake("VRAMFREE")).or_else(|| vram_now(g));
                    // a retry stays within what fitted last time
                    if let (Some(c), Some(v)) = (fit_cap.filter(|_| shrink > 0), vram.as_mut()) {
                        v.0 = v.0.min(c);
                    }
                    let f2 = vram.map_or(0, |v| v.0);
                    if f2 > moved.0 + (64 << 20) {
                        moved = (f2, Instant::now());
                    }
                    if f2 / 10 * 8 >= full || t.elapsed().as_secs_f64() >= 5.0 || moved.1.elapsed().as_secs_f64() >= patience || cancel.load(Ordering::Relaxed) {
                        log(&format!("GPU VRAM free now {} MB", f2 >> 20));
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(250));
                }
            }
        }
    }
    if let Some((free, budget)) = vram {
        let usable = free / 10 * 8;
        if need_of(rows) > usable {
            let rows_fit = (usable.saturating_sub(need_of(0)) / per_row_all.max(1)) as usize;
            let min_rows = 256.max(ch.div_ceil(16)).min(rows);
            // (up to about 64 strips: the frames are in RAM and only the rows a strip reads are
            // sent, so a strip more costs little, buffers in system memory a lot: 17 strips that
            // needed 1.5 GB took 27 s of GPU time with 0.8 GB free and 1.3 s with 1.5 GB free)
            let short = rows_fit < 128.max(ch.div_ceil(64)).min(rows);
            rows = if short { min_rows } else { rows_fit.min(rows) };
            log(&format!(
                "GPU VRAM: free {} MB of budget {} MB; plan cut to {} rows per strip{}",
                free >> 20,
                budget >> 20,
                rows,
                if short { ", still over: running beyond the budget" } else { "" }
            ));
            let who = holders.as_deref().map(|h| format!(" {h}")).unwrap_or_default();
            progress(
                0.0,
                &trf!(
                    "GPUのメモリ（VRAM）の空きが少ないので、小分けにして処理します（空き {} MB）。{}",
                    "Little free GPU memory (VRAM: {} MB): stacking in smaller pieces.{}",
                    free >> 20,
                    who
                ),
            );
        }
    }
    // test: env STRIPROWS forces the strip height
    if let Some(r) = std::env::var("STRIPROWS").ok().and_then(|v| v.parse::<usize>().ok()) {
        rows = (r + 2 * crate::drizzle::STRIP_MARGIN).min(ch);
    }
    // drizzle: each strip is computed with a few extra rows above and below so that the hole filling
    // near its edges sees the same neighbours as in one piece (no seam); only its own rows are kept
    let margin = if drizzle && rows < ch { crate::drizzle::STRIP_MARGIN } else { 0 };
    rows = rows.saturating_sub(2 * margin).max(16);
    let nstrips = ch.div_ceil(rows);
    let span = |k: usize| ((k * rows).saturating_sub(margin), (((k + 1) * rows).min(ch) + margin).min(ch));
    log(&format!(
        "GPU stack: canvas {cw}x{ch} planes {planes} drizzle {drizzle} frames {} strips {nstrips} (rows {rows}) buffers {}x{} MB",
        frames.len(),
        nbuf,
        (rows as u64 * per_row) >> 20
    ));
    let need = (rows + 2 * margin).min(ch) as u64 * per_row_all + raw_max * 3 / 2 + deb_need;
    match vram {
        Some((free, budget)) => log(&format!(
            "GPU VRAM: need {} MB, free {} MB of budget {} MB",
            need >> 20,
            free >> 20,
            budget >> 20
        )),
        None => log(&format!("GPU VRAM: need {} MB, free unknown", need >> 20)),
    }
    let npx = cw * ch;
    let mut data = crate::sysmem::try_vec(npx * planes, 0f32)?;
    let mut cov = crate::sysmem::try_vec(npx, 0u16)?;
    let r2c = c2r.inverse();
    let extents: Vec<(f64, f64)> = frames.iter().map(|f| crate::pipeline::canvas_rows(f, &r2c)).collect();
    // clipping needs >= 3 frames: decided per strip from the frames that reach it, as the CPU path
    // does (a mosaic edge strip covered by one or two frames gets the plain weighted mean there too)
    let passes = |n: usize| -> (bool, f32, Vec<usize>, f32) {
        let clip = o.sigma_clip && n >= 3;
        let kappa = if clip { o.kappa } else { 3.0e38 };
        // without clipping one pass gives the weighted mean directly: the weighted pass (acc2) for
        // the normal stack, the statistics pass (dacc1, plain weighted mean) for drizzle
        let list = match (clip, drizzle) {
            (true, _) => vec![0, 1],
            (false, true) => vec![0],
            (false, false) => vec![1],
        };
        (clip, kappa, list, if clip { 0.0 } else { 1.0 })
    };
    let strip_frames: Vec<usize> = (0..nstrips)
        .map(|k| {
            let (ya, yb) = span(k);
            extents.iter().filter(|e| e.1 >= ya as f64 - 2.0 && e.0 <= yb as f64 + 2.0).count()
        })
        .collect();
    let two_pass = strip_frames.iter().any(|&n| passes(n).2.len() > 1);
    // decoded frames are kept in RAM only when they will be read again (second pass, more strips),
    // each until its last use
    let cache: Option<Cache> = (two_pass || nstrips > 1).then(|| {
        let uses = (0..nstrips).flat_map(|k| {
            let (ya, yb) = span(k);
            let sel: Vec<&PathBuf> = frames.iter().zip(&extents).filter(|(_, e)| e.1 >= ya as f64 - 2.0 && e.0 <= yb as f64 + 2.0).map(|(f, _)| &f.path).collect();
            let n = passes(sel.len()).2.len();
            (0..n).flat_map(move |_| sel.clone())
        });
        crate::pipeline::Kept::new(uses, crate::pipeline::kept_limit())
    });
    let total_work: usize = strip_frames.iter().map(|&n| n * passes(n).2.len()).sum::<usize>().max(1);
    let mut done = 0usize;
    let (mut t_read, mut t_gpu) = (0f64, 0f64);
    // where the GPU thread's time goes: handing the frames to the GPU (copies), waiting for it,
    // the live image, the final read-back
    let (mut t_up, mut t_wait, mut t_live, mut t_back) = (0f64, 0f64, 0f64, 0f64);
    let mut nsubmit = 0usize;
    // drizzle: the strip as read back, its counts, and a copy for filling the holes
    let (mut inter, mut cnts_all, mut hole_buf): (Vec<f32>, Vec<u32>, crate::drizzle::HoleBuf) = Default::default();
    // seconds waiting for frames (read and decoded by the loaders) and filling holes (for the log)
    let (mut t_frames, mut t_fill) = (0f64, 0f64);
    // most frames that waited for their turn
    let mut most_early = 0usize;
    // the largest batch and the longest time the GPU took for one (for the log)
    let (mut largest, mut slowest) = (0usize, 0f64);
    let mut sent = 0u64;
    // the placement of the buffers is checked once, on the first strip
    let mut placed_checked = false;
    // the buffers are made once, for the tallest strip and the largest frame, and serve all strips
    // and passes (each strip clears what it uses)
    let sh_max = (0..nstrips).map(|k| span(k).1 - span(k).0).max().unwrap_or(1);
    let bufs = Bufs {
        acc: (0..7).map(|i| vram_storage(g, "acc", if i < nbuf { (cw * sh_max * planes * 4) as u64 } else { 16 })).collect(),
        cnt: vram_storage(g, "cnt", (cw * sh_max * 4) as u64),
    };
    let pmax = NP + frames.iter().map(|f| f.bgcorr.as_ref().map(|g| 3 * g.gw * g.gh).unwrap_or(0)).max().unwrap_or(0);
    let pbuf = storage(&g.device, "params", (pmax * 4) as u64);
    // parameters per frame of a batch (one buffer each, so no offset alignment)
    let slot_p: Vec<wgpu::Buffer> = (0..BATCH_MOST).map(|_| storage(&g.device, "params", (pmax * 4) as u64)).collect();
    // the raw frame being added and the debayered one, at the largest frame size (they only grow
    // if a frame is larger after all)
    let mut raw_buf: Option<(wgpu::Buffer, u64)> = (raw_max > 0).then(|| (vram_storage(g, "raw", raw_max.min(g.max_binding)), raw_max.min(g.max_binding)));
    // 16-bit frames are decoded on the GPU: the rows as they are in the file, the table(s) of the
    // values, and the parameters of each part of a batch
    let mut pk_buf: Option<(wgpu::Buffer, u64)> = None;
    let mut tables: HashMap<(u64, u64), wgpu::Buffer> = HashMap::new();
    let mut unpack_p: Vec<wgpu::Buffer> = Vec::new();
    let mut batch_frames = BATCH_FRAMES;
    // one batch is filled while the GPU works on the other
    let batch_bytes = BATCH_BYTES.max(raw_max).min((raw_max * BATCH_MOST as u64).max(16));
    let mut uploads: Option<[Upload; 2]> = Upload::new(g, batch_bytes).zip(Upload::new(g, batch_bytes)).map(|(a, b)| [a, b]);
    if uploads.is_none() {
        log("GPU: frames go through the library's own transfer buffers");
    }
    let mut turn = 0usize;
    // times a batch had to wait for its transfer buffer (for the log)
    let mut held_up = 0usize;
    let mut deb_buf: Option<(wgpu::Buffer, u64)> = (!drizzle && deb_need > 0).then(|| (vram_storage(g, "deb", deb_need.min(g.max_binding)), deb_need.min(g.max_binding)));
    let mut staging: Vec<wgpu::Buffer> = Vec::new();
    for k in 0..nstrips {
        let y0 = k * rows;
        let y1 = ((k + 1) * rows).min(ch);
        let (ya, yb) = span(k);
        let sh = yb - ya;
        let sel: Vec<&StackFrame> =
            frames.iter().zip(&extents).filter(|(_, e)| e.1 >= ya as f64 - 2.0 && e.0 <= yb as f64 + 2.0).map(|(f, _)| f).collect();
        if sel.is_empty() {
            continue;
        }
        if let Some(l) = live {
            l.keep_rows(y0, y1);
        }
        let (clip, kappa, pass_list, one_pass) = passes(sel.len());
        let npass = pass_list.len();
        // each frame's box on this strip: the accumulation runs only there (a mosaic canvas is many
        // times one frame: 6925x11727 against 2160x3840)
        let boxes: Vec<(usize, usize, usize, usize)> = sel.iter().map(|f| frame_box(f, &r2c, cw, ya, sh)).collect();
        let sub = c2r.compose(&Affine::translate(0.0, ya as f64));
        let np = cw * sh * planes;
        // clear
        {
            let p0 = vec![0f32; NP];
            let mut p = p0;
            p[0] = cw as f32;
            p[1] = sh as f32;
            p[4] = planes as f32;
            p[85] = if drizzle { 1.0 } else { 0.0 };
            p[9] = one_pass;
            g.queue.write_buffer(&pbuf, 0, bytemuck::cast_slice(&p));
            let (d1, d2) = (storage(&g.device, "dummy1", 16), storage(&g.device, "dummy2", 16));
            let bg = bind(g, &pbuf, &d1, &d2, &bufs);
            let mut enc = g.device.create_command_encoder(&Default::default());
            dispatch(g, &mut enc, "clear", &bg, groups_1d(np.max(cw * sh)));
            g.queue.submit([enc.finish()]);
        }
        for &pass in &pass_list {
            let (acc, fin) = match (drizzle, pass) {
                (false, 0) => ("acc1", "fin1"),
                (false, _) => ("acc2", "fin2"),
                (true, 0) => ("dacc1", "dfin1"),
                (true, _) => ("dacc2", "dfin2"),
            };
            // loader thread: read the next frame while the GPU works
            let next = std::sync::atomic::AtomicUsize::new(0);
            let window = Window::default();
            let res: Result<(), String> = std::thread::scope(|sc| {
                let nload = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 16);
                let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Result<Arc<Raw>, String>, f64)>(nload);
                let (sel2, next2, window2) = (&sel, &next, &window);
                // frames read before their turn: no more than this many (see `Window`)
                let reach = 2 * nload;
                let cache_ref = cache.as_ref();
                for _ in 0..nload {
                    let tx = tx.clone();
                    sc.spawn(move || loop {
                        let i = next2.fetch_add(1, Ordering::Relaxed);
                        if i >= sel2.len() || !window2.wait(i, reach, cancel) {
                            break;
                        }
                        let t = Instant::now();
                        let r = load(sel2[i], o, cache_ref);
                        let dt = t.elapsed().as_secs_f64();
                        if dt >= 10.0 {
                            log(&format!("slow frame read {dt:.1} s: {}", sel2[i].path.display()));
                        }
                        if tx.send((i, r, dt)).is_err() {
                            break;
                        }
                    });
                }
                drop(tx);
                // (on an error too: the loaders waiting for their turn must end)
                let _end = WindowEnd(&window);
                let mut nrecv = 0usize;
                // frames read before their turn: they are added in file order, whichever thread
                // was first, so a stack gives the same numbers every time
                let mut early: std::collections::BTreeMap<usize, Arc<Raw>> = Default::default();
                let mut next_i = 0usize;
                // when the last batch went to the GPU, and how many frames were in it
                let mut went: Option<(Instant, usize)> = None;
                let mut free_since = Instant::now();
                // strip rows changed since the last live image
                let mut dirty: Option<(usize, usize)> = None;
                // the batch the GPU may still be working on
                let mut in_flight: Option<wgpu::SubmissionIndex> = None;
                // the live image made after the batch in flight (sent after its wait)
                let mut pending: Option<PendingLive> = None;
                // a buffer refused shows here, before any frame is read
                take_err()?;
                // did they land in VRAM? The driver places what does not fit in system memory
                // without an error (others' VRAM the budget did not show), and the GPU then reads
                // and writes them across the bus
                if !placed_checked {
                    placed_checked = true;
                    let spill_test = std::env::var_os("VRAMSPILL").is_some() && shrink == 0;
                    if let (Some((u0, o0)), Some(h)) = (used0, vram_heap(g)) {
                        let got = if spill_test { 0 } else { h.usage.saturating_sub(u0) };
                        let spilt = if spill_test { need } else { h.usage_other.saturating_sub(o0) };
                        // spilt: VRAM grew by much less than asked and system memory by the rest
                        // (the VRAM count alone can lag behind or reuse freed blocks: a false
                        // alarm cut a plan to 16 strips)
                        if got < need / 10 * 7 && spilt >= need / 4 {
                            LAST_FIT.store(got.max(need / 4), Ordering::Relaxed);
                            return Err(format!("out of memory: only {} MB of {} MB went to VRAM", got >> 20, need >> 20));
                        }
                    }
                }
                loop {
                    // collect a batch: wait for the next frame, then take more up to the limits
                    let mut batch = Vec::new();
                    let mut bytes = 0u64;
                    let mut first: Option<Instant> = None;
                    let tc = Instant::now();
                    while batch.len() < batch_frames {
                        // (what the frame takes of the batch's memory: its rows, at most all)
                        if let Some(raw) = early.get(&next_i) {
                            let b = raw.sent();
                            if !batch.is_empty() && bytes + b > batch_bytes {
                                break;
                            }
                            bytes += b;
                            batch.push((next_i, early.remove(&next_i).unwrap()));
                            next_i += 1;
                            window.reached(next_i);
                            first.get_or_insert_with(Instant::now);
                            continue;
                        }
                        // files come slowly: on with what is there
                        if first.is_some_and(|t| t.elapsed().as_secs_f64() > 0.3) {
                            break;
                        }
                        // a second at a time: a cancel must not wait for a file that is slow to read
                        let mut waited = 0u64;
                        let got = loop {
                            match rx.recv_timeout(if first.is_some() { Duration::from_millis(100) } else { Duration::from_secs(1) }) {
                                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if first.is_some() => break Err(false),
                                Ok(v) => break Ok(v),
                                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break Err(true),
                                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                    if cancel.load(Ordering::Relaxed) {
                                        return Err(crate::i18n::cancelled());
                                    }
                                    waited += 1;
                                    if waited % 10 == 0 {
                                        log(&format!("GPU stack: waiting {waited} s for frame files ({} of {} read)", nrecv + batch.len(), sel.len()));
                                    }
                                }
                            }
                        };
                        match got {
                            Ok((i, r, tr)) => {
                                t_read += tr;
                                early.insert(i, r?);
                                most_early = most_early.max(early.len());
                            }
                            Err(true) => break,
                            Err(false) => {}
                        }
                    }
                    t_frames += tc.elapsed().as_secs_f64();
                    // cancel first: the loaders stop on cancel, so an empty batch can also mean
                    // "cancelled", not "all frames done" (a partial result must not come back as Ok)
                    if cancel.load(Ordering::Relaxed) {
                        return Err(crate::i18n::cancelled());
                    }
                    if batch.is_empty() {
                        if let (Some(l), Some(pl)) = (live, pending.take()) {
                            let tl = Instant::now();
                            let w = live_finish(g, l, pl, cancel)?;
                            t_wait += w;
                            t_live += tl.elapsed().as_secs_f64() - w;
                        }
                        // the strip as it ends: done within the interval it stayed black on the
                        // live view until the whole stack ended
                        if let (Some(l), Some(rows)) = (live, dirty.take().filter(|_| pass_list.last() == Some(&pass))) {
                            let tl = Instant::now();
                            let pl = live_start(g, l, &bufs, (drizzle, pass, clip), o, (cw, sh, ya, planes), rows, (nrecv, sel.len()), npass - 1, npass);
                            let w = live_finish(g, l, pl, cancel)?;
                            t_wait += w;
                            t_live += tl.elapsed().as_secs_f64() - w;
                        }
                        break;
                    }
                    turn += 1;
                    // The GPU must have read what is in the buffer before it is written again.
                    // (The first 0.9.3 trusted the one-batch-in-flight wait below, which starts anew with
                    // every pass: the last frames of a pass were overwritten while a busy GPU
                    // still had them to add, and came out as other frames: dark and green blocks,
                    // different ones each time.)
                    if let Some(u) = uploads.as_mut() {
                        if let Some(idx) = u[turn % 2].read_by.take() {
                            let tw = Instant::now();
                            wait_gpu_for(g, Some(idx), Some(cancel), "the transfer buffer")?;
                            let w = tw.elapsed().as_secs_f64();
                            held_up += (w > 0.002) as usize;
                            t_wait += w;
                            t_gpu += w;
                        }
                    }
                    let upload = uploads.as_ref().map(|u| &u[turn % 2]);
                    let mut at_up = 0u64;
                    let tg = Instant::now();
                    let mut enc = g.device.create_command_encoder(&Default::default());
                    let mut n_unpack = 0usize;
                    for (slot, (i, raw)) in batch.iter().enumerate() {
                        nrecv += 1;
                        let fr = sel[*i];
                        if let Some(l) = live {
                            l.frame(&fr.path);
                        }
                        let (p, iw, ih) = params(fr, o, raw, cw, sh, planes, &sub, kappa, drizzle);
                        let (bx, by, bw, bh) = boxes[*i];
                        let p = {
                            let mut p = p;
                            if !drizzle && pass == 0 {
                                p[8] = 1.0;
                            }
                            p[9] = one_pass;
                            p[126] = bx as f32;
                            p[127] = by as f32;
                            p
                        };
                        dirty = Some(dirty.map_or((by, by + bh), |(a, b): (usize, usize)| (a.min(by), b.max(by + bh))));
                        let raw_bytes = (raw.w * raw.h * raw.planes * 4) as u64;
                        if raw_bytes > g.max_binding {
                            return Err(trf!("フレームがGPUの上限を超えています ({} MB)", "Frame exceeds the GPU limit ({} MB)", raw_bytes >> 20));
                        }
                        if raw_buf.as_ref().map(|b| b.1 < raw_bytes).unwrap_or(true) {
                            raw_buf = Some((vram_storage(g, "raw", raw_bytes), raw_bytes));
                        }
                        let deb_bytes = if drizzle { 16 } else { (iw * ih * planes * 4) as u64 };
                        if deb_bytes > g.max_binding {
                            return Err(trf!("フレームがGPUの上限を超えています ({} MB)", "Frame exceeds the GPU limit ({} MB)", deb_bytes >> 20));
                        }
                        if deb_buf.as_ref().map(|b| b.1 < deb_bytes).unwrap_or(true) {
                            deb_buf = Some((vram_storage(g, "deb", deb_bytes), deb_bytes));
                        }
                        let (rb, _) = raw_buf.as_ref().unwrap();
                        let (db, _) = deb_buf.as_ref().unwrap();
                        // (a held part is small and has its own rows: sent whole)
                        let (c0, r0, c1, r1) = if raw.cut.is_some() { (0, 0, raw.w, raw.h) } else { raw_part(fr, &sub, boxes[*i], raw.w, raw.h) };
                        let step = if ih < raw.h { 2 } else { 1 };
                        let (i0, i1) = (r0 / step, r1.div_ceil(step).min(ih));
                        let (j0, j1) = (c0 / step, c1.div_ceil(step).min(iw));
                        let mut p = p;
                        p[92] = i0 as f32;
                        p[93] = j0 as f32;
                        g.queue.write_buffer(&slot_p[slot], 0, bytemuck::cast_slice(&p));
                        // into a buffer of the GPU at a byte offset, by way of the batch's memory
                        let mut give = |enc: &mut wgpu::CommandEncoder, to: &wgpu::Buffer, to_at: u64, part: &[u8]| -> Result<(), String> {
                            let nb = (part.len() as u64).next_multiple_of(4);
                            match upload {
                                Some(u) if at_up + nb <= u.size => {
                                    u.put(at_up, part);
                                    enc.copy_buffer_to_buffer(&u.buf, at_up, to, to_at, nb);
                                    at_up += nb;
                                }
                                _ => {
                                    let st = g.device.create_buffer(&wgpu::BufferDescriptor { label: Some("upload"), size: nb, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true });
                                    {
                                        let mut v = st.get_mapped_range_mut(..part.len() as u64 / 4 * 4).map_err(|e| format!("range: {e:?}"))?;
                                        v.copy_from_slice(&part[..part.len() / 4 * 4]);
                                    }
                                    if part.len() % 4 != 0 {
                                        let mut last = [0u8; 4];
                                        last[..part.len() % 4].copy_from_slice(&part[part.len() / 4 * 4..]);
                                        st.get_mapped_range_mut(part.len() as u64 / 4 * 4..).map_err(|e| format!("range: {e:?}"))?.copy_from_slice(&last);
                                    }
                                    st.unmap();
                                    enc.copy_buffer_to_buffer(&st, 0, to, to_at, nb);
                                }
                            }
                            sent += nb;
                            Ok(())
                        };
                        for pl in 0..if r1 > r0 { raw.planes } else { 0 } {
                            let at = (pl * raw.h + r0) * raw.w;
                            let len = (r1 - r0) * raw.w;
                            let Some(pk) = &raw.packed else {
                                give(&mut enc, rb, (at * 4) as u64, bytemuck::cast_slice(&raw.data[at..at + len]))?;
                                continue;
                            };
                            // whole 32-bit words of the file: the part may begin in the middle of one
                            let a = at & !1;
                            let bytes = &pk.img.file[pk.img.start + 2 * a..pk.img.start + 2 * (at + len)];
                            let words = bytes.len().div_ceil(4);
                            let list = if pl == 0 { &pk.patches[..] } else { &[] };
                            let need_pk = (words * 4 + list.len() * 4).max(16) as u64;
                            if need_pk > g.max_binding {
                                return Err(trf!("フレームがGPUの上限を超えています ({} MB)", "Frame exceeds the GPU limit ({} MB)", need_pk >> 20));
                            }
                            if pk_buf.as_ref().is_none_or(|b| b.1 < need_pk) {
                                pk_buf = Some((vram_storage(g, "packed", need_pk), need_pk));
                            }
                            let (pb, _) = pk_buf.as_ref().unwrap();
                            give(&mut enc, pb, 0, bytes)?;
                            if !list.is_empty() {
                                give(&mut enc, pb, words as u64 * 4, bytemuck::cast_slice(list))?;
                            }
                            let key = pk.img.table.key;
                            let tab = tables.entry(key).or_insert_with(|| {
                                let b = storage(&g.device, "table", 65536 * 4);
                                g.queue.write_buffer(&b, 0, bytemuck::cast_slice(&pk.img.table.v));
                                b
                            });
                            if unpack_p.len() <= n_unpack {
                                unpack_p.push(storage(&g.device, "unpack", 32));
                            }
                            let q = [raw.w as u32, (r1 - r0) as u32, at as u32, (at - a) as u32, (list.len() / 2) as u32, words as u32, 0, 0];
                            g.queue.write_buffer(&unpack_p[n_unpack], 0, bytemuck::cast_slice(&q));
                            let entries = [(0, &unpack_p[n_unpack]), (1, pb), (2, &*tab), (3, rb)].map(|(i, b)| wgpu::BindGroupEntry { binding: i, resource: b.as_entire_binding() });
                            let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &g.unpack_layout, entries: &entries });
                            n_unpack += 1;
                            dispatch(g, &mut enc, "unpack", &bg, ((raw.w as u32).div_ceil(16), ((r1 - r0) as u32).div_ceil(16)));
                            if !list.is_empty() {
                                dispatch(g, &mut enc, "patch_px", &bg, ((list.len() as u32 / 2).div_ceil(64), 1));
                            }
                        }
                        let bg = bind(g, &slot_p[slot], rb, db, &bufs);
                        // the frames of a batch are accumulated one after another in this order
                        // (wgpu puts barriers between the passes), as when sent one by one
                        if !drizzle && i1 > i0 && j1 > j0 {
                            dispatch(g, &mut enc, "prepare", &bg, (((j1 - j0) as u32).div_ceil(16), ((i1 - i0) as u32).div_ceil(16)));
                        }
                        if bw > 0 && bh > 0 {
                            dispatch(g, &mut enc, acc, &bg, ((bw as u32).div_ceil(16), (bh as u32).div_ceil(16)));
                        }
                    }
                    let idx = g.queue.submit([enc.finish()]);
                    if let Some(u) = uploads.as_mut() {
                        u[turn % 2].read_by = Some(idx.clone());
                    }
                    t_up += tg.elapsed().as_secs_f64();
                    // one batch in flight: the GPU works on this one while the next is collected
                    // and handed over (the queue keeps the order: uploads into the slots happen
                    // after the batch that used them). Waiting for each batch left the GPU idle
                    // most of the time (11% busy).
                    let tw = Instant::now();
                    if let Some(prev) = in_flight.replace(idx) {
                        wait_gpu_for(g, Some(prev), Some(cancel), &format!("batch {nsubmit}"))?;
                    }
                    take_err()?;
                    t_wait += tw.elapsed().as_secs_f64();
                    // how long the GPU had the batch that is done now: the size of the next ones
                    let now = Instant::now();
                    if let Some((t, n)) = went.replace((now, batch.len())) {
                        let dt = now.duration_since(t.max(free_since)).as_secs_f64();
                        slowest = slowest.max(dt);
                        if dt < BATCH_S.0 && n >= batch_frames {
                            batch_frames = (batch_frames * 2).min(if careful() { BATCH_FRAMES } else { BATCH_MOST });
                        } else if dt > BATCH_S.1 {
                            batch_frames = (n / 2).max(4);
                        }
                    }
                    free_since = now;
                    largest = largest.max(batch.len());
                    if let (Some(l), Some(pl)) = (live, pending.take()) {
                        let tl = Instant::now();
                        let w = live_finish(g, l, pl, cancel)?;
                        t_wait += w;
                        t_live += tl.elapsed().as_secs_f64() - w;
                    }
                    t_gpu += tg.elapsed().as_secs_f64();
                    done += batch.len();
                    nsubmit += 1;
                    if let Some(l) = live {
                        if pending.is_none() && l.due() {
                            // only the rows the frames since the last image reached, reduced on
                            // the GPU (reading the strip's sums back was up to 1.2 GB per image
                            // and made every batch wait); it is sent after the next batch's wait,
                            // so the GPU does not sit idle for it
                            let tl = Instant::now();
                            let rows = dirty.take().unwrap_or((0, 0));
                            let pl = live_start(g, l, &bufs, (drizzle, pass, clip), o, (cw, sh, ya, planes), rows, (nrecv, sel.len()), pass_list.iter().position(|&q| q == pass).unwrap_or(0), npass);
                            // waiting for the live image also waits for this batch (queue order)
                            in_flight = Some(pl.idx.clone());
                            pending = Some(pl);
                            t_live += tl.elapsed().as_secs_f64();
                        }
                    }
                    let say = trf!(
                            "{}GPU パス{}/{} : {}/{}", "{}GPU pass {}/{} : {}/{}",
                            if nstrips > 1 { trf!("帯{}/{} ", "strip {}/{} ", k + 1, nstrips) } else { String::new() },
                            pass_list.iter().position(|&q| q == pass).unwrap_or(0) + 1,
                            npass,
                            nrecv,
                            sel.len()
                    );
                    progress(done as f32 / total_work as f32, &format!("{say}{}{}", crate::fits::disk_note(), gpu_note()));
                }
                Ok(())
            });
            res?;
            // finalise this pass
            let mut p = vec![0f32; NP];
            p[0] = cw as f32;
            p[1] = sh as f32;
            p[4] = planes as f32;
            p[7] = kappa;
            p[9] = one_pass;
            p[61..64].copy_from_slice(&o.ref_bg);
            p[84] = 1.0;
            g.queue.write_buffer(&pbuf, 0, bytemuck::cast_slice(&p));
            let (d1, d2) = (storage(&g.device, "dummy1", 16), storage(&g.device, "dummy2", 16));
            let bg = bind(g, &pbuf, &d1, &d2, &bufs);
            let mut enc = g.device.create_command_encoder(&Default::default());
            dispatch(g, &mut enc, fin, &bg, groups_1d(np));
            g.queue.submit([enc.finish()]);
        }
        // read back
        let tg = Instant::now();
        // in row chunks (about 64 MB), straight into the output: a huge canvas must not need
        // several canvas-sized copies at once
        let out_buf = if drizzle { &bufs.acc[3] } else { &bufs.acc[0] };
        let per = ((64usize << 20) / (cw * planes * 4)).max(1);
        // drizzle fills holes over the whole strip, so it collects the strip first
        // (the same memory for every strip; it is written over completely)
        if drizzle && inter.len() < np {
            inter = crate::sysmem::try_vec(np, 0f32)?;
        }
        if drizzle && cnts_all.len() < cw * sh {
            cnts_all = crate::sysmem::try_vec(cw * sh, 0u32)?;
        }
        // drizzle: empty is NaN, filled over the whole canvas afterwards (`drizzle::fill_gaps`)
        let hole = if drizzle { f32::NAN } else { 0.0 };
        let put = |data: &mut [f32], cov: &mut [u16], r0: usize, vals: &[f32], cnts: &[u32]| {
            // the margin rows belong to the neighbouring strips
            let (a, b) = ((ya + r0).max(y0), (ya + r0 + cnts.len() / cw).min(y1));
            if a >= b {
                return;
            }
            let at = (a - ya - r0) * cw;
            cov[a * cw..b * cw].par_iter_mut().zip(&cnts[at..]).for_each(|(o, &c)| *o = c.min(65535) as u16);
            for pl in 0..planes {
                data[pl * npx + a * cw..pl * npx + b * cw].par_chunks_mut(cw).enumerate().for_each(|(y, row)| {
                    let k0 = at + y * cw;
                    for (x, o) in row.iter_mut().enumerate() {
                        let (c, v) = (cnts[k0 + x], vals[(k0 + x) * planes + pl]);
                        *o = if c == 0 || !v.is_finite() || v < -1.0e29 { hole } else { v };
                    }
                });
            }
        };
        let mut r0 = 0usize;
        while r0 < sh {
            let r1 = (r0 + per).min(sh);
            let n = (r1 - r0) * cw;
            let parts = [(out_buf, (r0 * cw * planes * 4) as u64, (n * planes * 4) as u64), (&bufs.cnt, (r0 * cw * 4) as u64, (n * 4) as u64)];
            read_back(g, &mut staging, &parts, Some(cancel), &mut |p| {
                let (vals, cnts): (&[f32], &[u32]) = (bytemuck::cast_slice(p[0]), bytemuck::cast_slice(p[1]));
                if drizzle {
                    inter[r0 * cw * planes..r1 * cw * planes].copy_from_slice(vals);
                    cnts_all[r0 * cw..r1 * cw].copy_from_slice(cnts);
                } else {
                    put(&mut data, &mut cov, r0, vals, cnts);
                }
            })?;
            r0 = r1;
        }
        t_gpu += tg.elapsed().as_secs_f64();
        t_back += tg.elapsed().as_secs_f64();
        if drizzle {
            let tf = Instant::now();
            crate::drizzle::fill_holes_in(&mut inter[..np], &mut hole_buf, cw, sh, planes)?;
            put(&mut data, &mut cov, 0, &inter[..np], &cnts_all[..cw * sh]);
            t_fill += tf.elapsed().as_secs_f64();
        }
    }
    log(&format!(
        "GPU stack done in {:.2}s (file read/decode {:.2}s [sum over loader threads, overlapped], GPU upload+compute+wait {:.2}s in {} submits, {} MB sent: hand-over {:.2}s, waiting for the GPU {:.2}s, live {:.2}s, read-back {:.2}s)",
        t_all.elapsed().as_secs_f64(),
        t_read,
        t_gpu,
        nsubmit,
        sent >> 20,
        t_up,
        t_wait,
        t_live,
        t_back
    ));
    if let Some(c) = &cache {
        log(&c.note());
    }
    let (nk, bk) = crate::fits::file_cache_size();
    log(&format!("waiting for frames {t_frames:.1} s, filling holes {t_fill:.1} s; at most {most_early} frames read before their turn; batches of up to {largest} frames, longest {slowest:.2} s, {held_up} waited for their transfer buffer; {}", crate::fits::disk_use()));
    log(&format!("files kept in RAM: {nk} ({:.1} GB)", bk as f64 / 1e9));
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::i18n::cancelled());
    }
    Ok((data, cov))
}

type MapDone = std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>;

/// A live image the GPU is making: sent once its submission is done (the next batch's wait).
struct PendingLive {
    idx: wgpu::SubmissionIndex,
    rows: Option<(usize, usize, wgpu::Buffer, MapDone)>,
    done: usize,
    total: usize,
    pi: usize,
    npass: usize,
}

/// Start a live image after the batches submitted so far: the GPU makes the block means of the
/// strip rows d0..d1 (`live` in the shader) into a small buffer; nothing waits here.
#[allow(clippy::too_many_arguments)]
fn live_start(
    g: &Gpu,
    l: &crate::live::LiveCanvas,
    bufs: &Bufs,
    (drizzle, pass, clip): (bool, usize, bool),
    o: &StackOpts,
    (cw, sh, y0, planes): (usize, usize, usize, usize),
    (d0, d1): (usize, usize),
    (done, total): (usize, usize),
    pi: usize,
    npass: usize,
) -> PendingLive {
    // widened to whole preview rows (blocks of f canvas rows)
    let f = l.block_rows();
    let a0 = ((y0 + d0) / f * f).max(y0);
    let b0 = ((y0 + d1).div_ceil(f) * f).min(y0 + sh);
    let mut enc = g.device.create_command_encoder(&Default::default());
    let mut rows = None;
    if let Some((a, b, ly0, nly)) = (b0 > a0).then(|| l.rows_for(a0, b0 - a0)).flatten() {
        let (lw, chh) = l.sizes();
        let mut p = vec![0f32; NP];
        p[0] = cw as f32;
        p[1] = sh as f32;
        p[4] = planes as f32;
        p[61..64].copy_from_slice(&o.ref_bg);
        p[100] = match (drizzle, pass) {
            (false, 0) => 0.0,
            (false, _) => 1.0,
            (true, 0) => 2.0,
            (true, _) => 3.0,
        };
        p[101] = if clip { 1.0 } else { 0.0 };
        p[102] = f as f32;
        p[103] = lw as f32;
        p[104] = ly0 as f32;
        p[105] = nly as f32;
        p[106] = a as f32;
        p[107] = b as f32;
        p[108] = y0 as f32;
        p[109] = chh as f32;
        let bytes = ((lw * nly * planes * 4) as u64).max(16);
        let pb = storage(&g.device, "live params", (NP * 4) as u64);
        let ob = storage(&g.device, "live image", bytes);
        let dummy = storage(&g.device, "dummy", 16);
        let staging = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("live readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        g.queue.write_buffer(&pb, 0, bytemuck::cast_slice(&p));
        let bg = bind(g, &pb, &dummy, &ob, bufs);
        dispatch(g, &mut enc, "live", &bg, ((lw as u32).div_ceil(16), (nly as u32).div_ceil(16)));
        enc.copy_buffer_to_buffer(&ob, 0, &staging, 0, bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        let idx = g.queue.submit([enc.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        rows = Some((ly0, nly, staging, rx));
        return PendingLive { idx, rows, done, total, pi, npass };
    }
    let idx = g.queue.submit([enc.finish()]);
    PendingLive { idx, rows, done, total, pi, npass }
}

/// Wait for a live image (normally already done) and send it. Returns the seconds spent waiting
/// for the GPU (counted as such in the log, not as live-image time).
fn live_finish(g: &Gpu, l: &crate::live::LiveCanvas, pl: PendingLive, cancel: &AtomicBool) -> Result<f64, String> {
    let tw = Instant::now();
    wait_gpu_for(g, Some(pl.idx), Some(cancel), "live image")?;
    take_err()?;
    let waited = tw.elapsed().as_secs_f64();
    if let Some((ly0, nly, staging, rx)) = pl.rows {
        match rx.try_recv() {
            Ok(r) => r.map_err(|e| format!("map: {e}"))?,
            Err(_) => {
                wait_gpu(g, Some(cancel), "live image")?;
                mapped(&rx)?;
            }
        }
        let img: Vec<f32> = bytemuck::pod_collect_to_vec(&staging.get_mapped_range(..).map_err(|e| format!("range: {e:?}"))?);
        staging.unmap();
        l.set_rows(ly0, nly, &img);
    }
    l.send(pl.done, pl.total, pl.pi, pl.npass);
    Ok(waited)
}

fn bind(g: &Gpu, p: &wgpu::Buffer, raw: &wgpu::Buffer, deb: &wgpu::Buffer, b: &Bufs) -> wgpu::BindGroup {
    let mut entries = vec![
        wgpu::BindGroupEntry { binding: 0, resource: p.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: raw.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: deb.as_entire_binding() },
    ];
    for (i, a) in b.acc.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry { binding: 3 + i as u32, resource: a.as_entire_binding() });
    }
    entries.push(wgpu::BindGroupEntry { binding: 10, resource: b.cnt.as_entire_binding() });
    g.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &g.layout, entries: &entries })
}

fn dispatch(g: &Gpu, enc: &mut wgpu::CommandEncoder, name: &str, bg: &wgpu::BindGroup, groups: (u32, u32)) {
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(name), timestamp_writes: None });
    pass.set_pipeline(&g.pipes[name]);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(groups.0, groups.1, 1);
}


// ---------------------------------------------------------------- other work on the GPU

/// Whether the user turned the GPU on (set when a stack or a comparison starts): the parts that
/// are not stacking (background level solve) use it too then.
static WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_wanted(on: bool) {
    WANTED.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn wanted() -> bool {
    WANTED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The observations of the background level solve (`lvpts` in the shader): `raw` all small
/// images one after another, `frames` 16 floats per frame, `pairs` 8 per pair, `items` (pair,
/// tx<<16 | ty). Returns 10 floats per item (count, then the medians of a - b, a, b).
pub fn level_points(raw: &[f32], frames: &[f32], pairs: &[f32], items: &[[u32; 2]], tile: usize, cancel: &AtomicBool) -> Result<Vec<f32>, String> {
    let g = get().ok_or("no GPU")?;
    let raw_bytes = (raw.len() * 4) as u64;
    if raw_bytes > g.max_binding {
        return Err(format!("small images {} MB over the binding limit", raw_bytes >> 20));
    }
    take_err()?;
    let rb = storage(&g.device, "lv small", raw_bytes);
    g.queue.write_buffer(&rb, 0, bytemuck::cast_slice(raw));
    let fb = storage(&g.device, "lv frames", (frames.len() * 4) as u64);
    g.queue.write_buffer(&fb, 0, bytemuck::cast_slice(frames));
    let pb_pairs = storage(&g.device, "lv pairs", (pairs.len() * 4) as u64);
    g.queue.write_buffer(&pb_pairs, 0, bytemuck::cast_slice(pairs));
    // batches: their items and results stay well inside the binding limit
    let per = ((g.max_binding / 48).min(4_000_000) as usize).max(1024);
    let mut out = Vec::with_capacity(items.len() * 10);
    let dummies: Vec<wgpu::Buffer> = (0..5).map(|_| storage(&g.device, "dummy", 16)).collect();
    for chunk in items.chunks(per) {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(crate::i18n::cancelled());
        }
        let ib = storage(&g.device, "lv items", (chunk.len() * 8) as u64);
        g.queue.write_buffer(&ib, 0, bytemuck::cast_slice(chunk));
        let ob = storage(&g.device, "lv out", (chunk.len() * 40) as u64);
        let mut p = vec![0f32; NP];
        p[0] = chunk.len() as f32;
        p[1] = tile as f32;
        let pb = storage(&g.device, "lv params", (NP * 4) as u64);
        g.queue.write_buffer(&pb, 0, bytemuck::cast_slice(&p));
        let bufs = Bufs {
            acc: vec![ib, fb.clone(), pb_pairs.clone(), dummies[0].clone(), dummies[1].clone(), dummies[2].clone(), dummies[3].clone()],
            cnt: dummies[4].clone(),
        };
        let bg = bind(&g, &pb, &rb, &ob, &bufs);
        let mut enc = g.device.create_command_encoder(&Default::default());
        dispatch(&g, &mut enc, "lvpts", &bg, groups_1d(chunk.len()));
        g.queue.submit([enc.finish()]);
        let v: Vec<f32> = bytemuck::pod_collect_to_vec(&read_back_at(&g, &ob, 0, (chunk.len() * 40) as u64, None)?);
        take_err()?;
        out.extend_from_slice(&v[..chunk.len() * 10]);
    }
    Ok(out)
}

/// Cholesky factor (f32) of a symmetric positive definite matrix (row-major `n` x `n`; only its
/// lower triangle is read). The factor comes back in the lower triangle. Err when a pivot is not
/// positive (f32 is not enough for it) or the GPU cannot.
pub fn cholesky_f32(a: &[f32], n: usize) -> Result<Vec<f32>, String> {
    let g = get().ok_or("no GPU")?;
    let bytes = (n * n * 4) as u64;
    if bytes > g.max_binding {
        return Err(format!("matrix {} MB over the binding limit", bytes >> 20));
    }
    take_err()?;
    let ab = storage(&g.device, "chol matrix", bytes);
    g.queue.write_buffer(&ab, 0, bytemuck::cast_slice(a));
    let flag = storage(&g.device, "chol flag", 16);
    g.queue.write_buffer(&flag, 0, bytemuck::cast_slice(&[0f32; 4]));
    let dummies: Vec<wgpu::Buffer> = (0..8).map(|_| storage(&g.device, "dummy", 16)).collect();
    const NB: usize = 32;
    let mut enc = g.device.create_command_encoder(&Default::default());
    let mut params = Vec::new();
    let mut kb = 0;
    while kb < n {
        let ke = (kb + NB).min(n);
        let mut p = vec![0f32; NP];
        p[0] = n as f32;
        p[1] = kb as f32;
        p[2] = ke as f32;
        let pb = storage(&g.device, "chol params", (NP * 4) as u64);
        g.queue.write_buffer(&pb, 0, bytemuck::cast_slice(&p));
        let bufs = Bufs {
            acc: vec![ab.clone(), dummies[0].clone(), dummies[1].clone(), dummies[2].clone(), dummies[3].clone(), dummies[4].clone(), dummies[5].clone()],
            cnt: dummies[6].clone(),
        };
        let bg = bind(&g, &pb, &dummies[7], &flag, &bufs);
        dispatch(&g, &mut enc, "chdiag", &bg, (1, 1));
        if ke < n {
            let m = n - ke;
            dispatch(&g, &mut enc, "chpanel", &bg, ((m as u32).div_ceil(256), 1));
            let t = (m as u32).div_ceil(16);
            dispatch(&g, &mut enc, "chupd", &bg, (t, t));
        }
        params.push((pb, bg));
        kb = ke;
    }
    g.queue.submit([enc.finish()]);
    let f: Vec<f32> = bytemuck::pod_collect_to_vec(&read_back_at(&g, &flag, 0, 16, None)?);
    take_err()?;
    if f[0] != 0.0 {
        return Err("a pivot is not positive in f32".into());
    }
    let v: Vec<f32> = bytemuck::pod_collect_to_vec(&read_back_at(&g, &ab, 0, bytes, None)?);
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distortion::Distortion;

    /// Every raw pixel the shader reads for a strip lies in `raw_part` (frames turned, scaled and
    /// bent far more than a telescope does), and in the frame's box on the canvas.
    #[test]
    fn raw_part_holds_all_that_is_read() {
        let (w, h) = (1080usize, 1920usize);
        let mut r = 1u64;
        let mut rnd = |a: f64, b: f64| {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            a + (b - a) * (r >> 33) as f64 / (1u64 << 31) as f64
        };
        let mut cut = 0;
        for n in 0..120 {
            let ang = rnd(-3.2, 3.2);
            let sc = rnd(0.7, 1.4);
            let t = Affine { m: [sc * ang.cos(), -sc * ang.sin(), rnd(-900.0, 900.0), sc * ang.sin(), sc * ang.cos(), rnd(-900.0, 900.0)] };
            // up to 25 px of bend in the corners
            let c: Vec<f64> = (0..14).map(|_| rnd(-5.0, 5.0)).collect();
            let d = Distortion::with_terms(w, h, c[..7].try_into().unwrap(), c[7..].try_into().unwrap()).unwrap();
            let f = StackFrame {
                path: PathBuf::new(),
                cfa: None,
                t,
                chan_bg: [0.0; 3],
                gain: 1.0,
                weight: 1.0,
                level: [[0.0; 7]; 3],
                w,
                h,
                planes: 1,
                group: 0,
                dist: (n % 3 > 0).then(|| Arc::new(d)),
                mask: None,
                bgcorr: None,
                valid: None,
            };
            let (cw, ya, sh) = (2600usize, rnd(0.0, 2000.0) as usize, rnd(16.0, 500.0) as usize);
            let c2r = Affine::translate(-1300.0, -1300.0);
            let sub = c2r.compose(&Affine::translate(0.0, ya as f64));
            let (bx, by, bw, bh) = frame_box(&f, &c2r.inverse(), cw, ya, sh);
            let (x0, y0, x1, y1) = raw_part(&f, &sub, (bx, by, bw, bh), w, h);
            cut += (y1 - y0 < h) as usize;
            for v in (0..sh).step_by(3) {
                for u in (0..cw).step_by(3) {
                    let q = f.t.inverse().compose(&sub).apply(u as f64, v as f64);
                    let q = f.dist.as_ref().map_or(q, |d| d.distort(q.0, q.1));
                    if q.0 < 0.0 || q.1 < 0.0 || q.0 > w as f64 - 1.0 || q.1 > h as f64 - 1.0 {
                        continue;
                    }
                    assert!(u >= bx && u < bx + bw && v >= by && v < by + bh, "case {n}: canvas {u},{v} outside the box");
                    // (two neighbours for the interpolation, one more for the debayering)
                    let ok = |q: f64, a: usize, b: usize, n: usize| (a == 0 || q - 2.0 >= a as f64) && (b == n || q + 3.0 <= b as f64);
                    assert!(ok(q.0, x0, x1, w) && ok(q.1, y0, y1, h), "case {n}: raw {q:?} outside {x0},{y0}..{x1},{y1}");
                    // half-size debayering: a pixel is a cell of 2 x 2, the part is taken in cells
                    let half = |q: f64, a: usize, b: usize, n: usize| {
                        let (i, a, b, n) = (((q - 0.5) / 2.0).floor(), a / 2, b.div_ceil(2).min(n / 2), n / 2);
                        i.max(0.0) >= a as f64 && (i + 1.0).min(n as f64 - 1.0) < b as f64
                    };
                    assert!(half(q.0, x0, x1, w) && half(q.1, y0, y1, h), "case {n}: half-size raw {q:?} outside {x0},{y0}..{x1},{y1}");
                }
            }
        }
        assert!(cut > 60, "{cut}");
    }
}
