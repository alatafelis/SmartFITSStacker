//! GPU (wgpu compute) implementation of stacking and drizzle.

use crate::i18n::tr;
use crate::trf;
use crate::align::Affine;
use crate::cfa::{self, Cfa};
use crate::pipeline::{load_raw, DebayerMode, StackFrame, StackOpts};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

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
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
}

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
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

/// Initialise once; None when no usable adapter.
pub fn get() -> Option<&'static Gpu> {
    GPU.get_or_init(|| match init() {
        Ok(g) => {
            log(&format!("GPU: {} ({}), max storage binding {} MB", g.name, g.backend, g.max_binding >> 20));
            Some(g)
        }
        Err(e) => {
            log(&format!("GPU unavailable: {e}"));
            None
        }
    })
    .as_ref()
}

pub fn info() -> Option<String> {
    get().map(|g| format!("{} ({})", g.name, g.backend))
}

const ENTRIES: &[&str] = &["prepare", "acc1", "fin1", "acc2", "fin2", "dacc1", "dacc2", "dfin1", "dfin2", "clear"];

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
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("fitstack"),
        required_features: wgpu::Features::empty(),
        required_limits: limits.clone(),
        ..Default::default()
    }))
    .map_err(|e| format!("device: {e}"))?;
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
    take_err()?;
    Ok(Gpu {
        device,
        queue,
        name: ai.name.clone(),
        backend: format!("{:?}", ai.backend),
        max_binding: (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size),
        layout,
        pipes,
    })
}

// ---------------------------------------------------------------- frame loading (with optional RAM cache)

struct Raw {
    data: Vec<f32>,
    w: usize,
    h: usize,
    planes: usize,
    cfa: Option<Cfa>,
}

/// Decoded frames kept for the second pass (and further strips): frames, bytes held, byte limit.
type Cache = Mutex<(HashMap<PathBuf, Arc<Raw>>, usize, usize)>;

/// Upper limit of the RAM cache: a third of the free RAM, at most 16 GB (2 GB when it cannot be
/// read); frames beyond it are read again. No floor: with little free RAM, reading again is better
/// than running out of memory.
fn cache_limit() -> usize {
    match crate::sysmem::available() {
        Some(a) => (a.0 as usize / 3).min(16 << 30),
        None => 2 << 30,
    }
}

/// Frames sent to the GPU together in one submit: at most this many, and up to about this many
/// bytes of raw data. Every submit has a fixed cost when the video memory is full (an LLM loaded
/// beside, say): Windows makes all the buffers resident again, about 0.3-0.6 s on an RTX 5090
/// with 32 GB taken, against 0.04 s of work per frame. Batching spreads that cost.
const BATCH_FRAMES: usize = 16;
const BATCH_BYTES: u64 = 512 << 20;

fn load(sf: &StackFrame, o: &StackOpts, cache: Option<&Cache>) -> Result<Arc<Raw>, String> {
    if let Some(c) = cache {
        if let Some(r) = c.lock().unwrap().0.get(&sf.path) {
            return Ok(r.clone());
        }
    }
    let (mut img, cfa) = load_raw(&sf.path, o.choice)?;
    let cfa = cfa.or(sf.cfa).filter(|_| img.planes == 1);
    if !o.hot.is_empty() && img.w == o.ref_w && img.h == o.ref_h && (cfa.is_some() || img.planes == 1) {
        cfa::fix_pixels(&mut img.data, img.w, img.h, cfa, &o.hot);
    }
    if o.flatten_bg {
        crate::pipeline::flatten_raw(&mut img.data, img.w, img.h, img.planes, cfa);
    }
    let r = Arc::new(Raw { w: img.w, h: img.h, planes: img.planes, cfa, data: img.data });
    if let Some(c) = cache {
        let mut g = c.lock().unwrap();
        let bytes = r.data.len() * 4;
        if g.1 + bytes <= g.2 && !g.0.contains_key(&sf.path) {
            g.1 += bytes;
            g.0.insert(sf.path.clone(), r.clone());
        }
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
    let s = if drizzle || raw.cfa.is_none() || o.debayer == DebayerMode::Bilinear { 1.0 } else { 2.0 };
    let (iw, ih) = if s > 1.5 { (raw.w / 2, raw.h / 2) } else { (raw.w, raw.h) };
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
    put_aff(&mut p, 28, &Affine::scale_offset(s, (s - 1.0) / 2.0).inverse());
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
    p[73] = raw.w as f32;
    p[74] = raw.h as f32;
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

/// Read `bytes` from `offset` of a GPU buffer.
fn read_back_at(g: &Gpu, buf: &wgpu::Buffer, offset: u64, bytes: u64) -> Result<Vec<u8>, String> {
    let staging = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rb") });
    enc.copy_buffer_to_buffer(buf, offset, &staging, 0, bytes);
    g.queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = tx.send(r);
    });
    g.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("poll: {e}"))?;
    take_err()?;
    rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map: {e}"))?;
    let v = staging.get_mapped_range(..).map_err(|e| format!("range: {e:?}"))?.to_vec();
    staging.unmap();
    Ok(v)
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
    let g = get().ok_or(tr("GPUが使えません", "GPU not available"))?;
    let _ = ERR.lock().unwrap().take();
    let t_all = Instant::now();
    let drizzle = o.drizzle;
    let nbuf = if drizzle { 7 } else { 4 };
    // strip height from the per-buffer limit
    let per_row = (cw * planes * 4) as u64;
    let cap = g.max_binding.min(if o.low_memory { 512 << 20 } else { 2u64 << 30 });
    let mut rows = ((cap / per_row.max(1)) as usize).clamp(16, ch.max(16)).min(ch);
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
    let npx = cw * ch;
    let mut data = crate::sysmem::try_vec(npx * planes, 0f32)?;
    let mut cov = crate::sysmem::try_vec(npx, 0u16)?;
    let r2c = c2r.inverse();
    let extents: Vec<(f64, f64)> = frames
        .iter()
        .map(|f| {
            let m = r2c.compose(&f.t);
            let ys: Vec<f64> = [(0.0, 0.0), (f.w as f64, 0.0), (0.0, f.h as f64), (f.w as f64, f.h as f64)].iter().map(|&(x, y)| m.apply(x, y).1).collect();
            (ys.iter().cloned().fold(f64::MAX, f64::min), ys.iter().cloned().fold(f64::MIN, f64::max))
        })
        .collect();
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
    // decoded frames are kept in RAM only when they will be read again (second pass, more strips)
    let cache: Option<Cache> = if o.low_memory || (!two_pass && nstrips < 2) { None } else { Some(Mutex::new((HashMap::new(), 0, cache_limit()))) };
    let total_work: usize = strip_frames.iter().map(|&n| n * passes(n).2.len()).sum::<usize>().max(1);
    let mut done = 0usize;
    let (mut t_read, mut t_gpu) = (0f64, 0f64);
    let mut nsubmit = 0usize;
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
        let sub = c2r.compose(&Affine::translate(0.0, ya as f64));
        let np = cw * sh * planes;
        let bufs = Bufs {
            acc: (0..7).map(|i| storage(&g.device, "acc", if i < nbuf { (np * 4) as u64 } else { 16 })).collect(),
            cnt: storage(&g.device, "cnt", (cw * sh * 4) as u64),
        };
        let pmax = NP + sel.iter().map(|f| f.bgcorr.as_ref().map(|g| 3 * g.gw * g.gh).unwrap_or(0)).max().unwrap_or(0);
        let pbuf = storage(&g.device, "params", (pmax * 4) as u64);
        let batch_bytes = if o.low_memory { BATCH_BYTES / 4 } else { BATCH_BYTES };
        // per batch slot: parameters and raw frame (one buffer each, so no offset alignment)
        let slot_p: Vec<wgpu::Buffer> = (0..BATCH_FRAMES).map(|_| storage(&g.device, "params", (pmax * 4) as u64)).collect();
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
            let res: Result<(), String> = std::thread::scope(|sc| {
                let nload = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 8);
                let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Result<Arc<Raw>, String>, f64)>(nload);
                let (sel2, next2) = (&sel, &next);
                let cache_ref = cache.as_ref();
                for _ in 0..nload {
                    let tx = tx.clone();
                    sc.spawn(move || loop {
                        let i = next2.fetch_add(1, Ordering::Relaxed);
                        if i >= sel2.len() || cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        let t = Instant::now();
                        let r = load(sel2[i], o, cache_ref);
                        if tx.send((i, r, t.elapsed().as_secs_f64())).is_err() {
                            break;
                        }
                    });
                }
                drop(tx);
                let mut nrecv = 0usize;
                let mut raw_bufs: Vec<Option<(wgpu::Buffer, u64)>> = (0..BATCH_FRAMES).map(|_| None).collect();
                let mut deb_buf: Option<(wgpu::Buffer, u64)> = None;
                loop {
                    // collect a batch: wait for the next frame, then take more up to the limits
                    let mut batch = Vec::new();
                    let mut bytes = 0u64;
                    while batch.len() < BATCH_FRAMES && bytes < batch_bytes {
                        match rx.recv() {
                            Ok((i, r, tr)) => {
                                t_read += tr;
                                let raw = r?;
                                bytes += (raw.data.len() * 4) as u64;
                                batch.push((i, raw));
                            }
                            Err(_) => break,
                        }
                    }
                    // cancel first: the loaders stop on cancel, so an empty batch can also mean
                    // "cancelled", not "all frames done" (a partial result must not come back as Ok)
                    if cancel.load(Ordering::Relaxed) {
                        return Err(crate::i18n::cancelled());
                    }
                    if batch.is_empty() {
                        break;
                    }
                    // accumulate in file order within the batch (the loaders finish in any order)
                    batch.sort_by_key(|b| b.0);
                    let tg = Instant::now();
                    let mut enc = g.device.create_command_encoder(&Default::default());
                    for (slot, (i, raw)) in batch.iter().enumerate() {
                        nrecv += 1;
                        let fr = sel[*i];
                        if let Some(l) = live {
                            l.frame(&fr.path);
                        }
                        let (p, iw, ih) = params(fr, o, raw, cw, sh, planes, &sub, kappa, drizzle);
                        let p = {
                            let mut p = p;
                            if !drizzle && pass == 0 {
                                p[8] = 1.0;
                            }
                            p[9] = one_pass;
                            p
                        };
                        let raw_bytes = (raw.data.len() * 4) as u64;
                        if raw_bytes > g.max_binding {
                            return Err(trf!("フレームがGPUの上限を超えています ({} MB)", "Frame exceeds the GPU limit ({} MB)", raw_bytes >> 20));
                        }
                        if raw_bufs[slot].as_ref().map(|b| b.1 < raw_bytes).unwrap_or(true) {
                            raw_bufs[slot] = Some((storage(&g.device, "raw", raw_bytes), raw_bytes));
                        }
                        let deb_bytes = if drizzle { 16 } else { (iw * ih * 3 * 4) as u64 };
                        if deb_bytes > g.max_binding {
                            return Err(trf!("フレームがGPUの上限を超えています ({} MB)", "Frame exceeds the GPU limit ({} MB)", deb_bytes >> 20));
                        }
                        if deb_buf.as_ref().map(|b| b.1 < deb_bytes).unwrap_or(true) {
                            deb_buf = Some((storage(&g.device, "deb", deb_bytes), deb_bytes));
                        }
                        let (rb, _) = raw_bufs[slot].as_ref().unwrap();
                        let (db, _) = deb_buf.as_ref().unwrap();
                        g.queue.write_buffer(&slot_p[slot], 0, bytemuck::cast_slice(&p));
                        g.queue.write_buffer(rb, 0, bytemuck::cast_slice(&raw.data));
                        let bg = bind(g, &slot_p[slot], rb, db, &bufs);
                        // the frames of a batch are accumulated one after another in this order
                        // (wgpu puts barriers between the passes), as when sent one by one
                        if !drizzle {
                            dispatch(g, &mut enc, "prepare", &bg, ((iw as u32).div_ceil(16), (ih as u32).div_ceil(16)));
                        }
                        dispatch(g, &mut enc, acc, &bg, ((cw as u32).div_ceil(16), (sh as u32).div_ceil(16)));
                    }
                    g.queue.submit([enc.finish()]);
                    // wait so that the uploads of the next batch do not overwrite in-flight data
                    g.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("poll: {e}"))?;
                    take_err()?;
                    t_gpu += tg.elapsed().as_secs_f64();
                    done += batch.len();
                    nsubmit += 1;
                    if let Some(l) = live {
                        if l.due() {
                            live_image(g, l, &bufs, (drizzle, pass, clip), o, (cw, sh, ya, planes), (nrecv, sel.len()), pass_list.iter().position(|&q| q == pass).unwrap_or(0), npass)?;
                        }
                    }
                    progress(
                        done as f32 / total_work as f32,
                        &trf!(
                            "{}GPU パス{}/{} : {}/{}", "{}GPU pass {}/{} : {}/{}",
                            if nstrips > 1 { trf!("帯{}/{} ", "strip {}/{} ", k + 1, nstrips) } else { String::new() },
                            pass_list.iter().position(|&q| q == pass).unwrap_or(0) + 1,
                            npass,
                            nrecv,
                            sel.len()
                        ),
                    );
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
            for c in 0..3 {
                p[61 + c] = o.ref_bg[c];
            }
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
        let mut inter = if drizzle { crate::sysmem::try_vec(np, 0f32)? } else { Vec::new() };
        let mut cnts_all = if drizzle { crate::sysmem::try_vec(cw * sh, 0u32)? } else { Vec::new() };
        // drizzle: empty is NaN, filled over the whole canvas afterwards (`drizzle::fill_gaps`)
        let hole = if drizzle { f32::NAN } else { 0.0 };
        let put = |data: &mut [f32], cov: &mut [u16], r0: usize, vals: &[f32], cnts: &[u32]| {
            for (k, &c) in cnts.iter().enumerate() {
                let pi = r0 * cw + k;
                // the margin rows belong to the neighbouring strips
                let y = ya + pi / cw;
                if y < y0 || y >= y1 {
                    continue;
                }
                cov[ya * cw + pi] = c.min(65535) as u16;
                for pl in 0..planes {
                    let v = vals[k * planes + pl];
                    data[pl * npx + ya * cw + pi] = if c == 0 || !v.is_finite() || v < -1.0e29 { hole } else { v };
                }
            }
        };
        let mut r0 = 0usize;
        while r0 < sh {
            let r1 = (r0 + per).min(sh);
            let vals: Vec<f32> = bytemuck::pod_collect_to_vec(&read_back_at(g, out_buf, (r0 * cw * planes * 4) as u64, ((r1 - r0) * cw * planes * 4) as u64)?);
            let cnts: Vec<u32> = bytemuck::pod_collect_to_vec(&read_back_at(g, &bufs.cnt, (r0 * cw * 4) as u64, ((r1 - r0) * cw * 4) as u64)?);
            if drizzle {
                inter[r0 * cw * planes..r1 * cw * planes].copy_from_slice(&vals);
                cnts_all[r0 * cw..r1 * cw].copy_from_slice(&cnts);
            } else {
                put(&mut data, &mut cov, r0, &vals, &cnts);
            }
            r0 = r1;
        }
        t_gpu += tg.elapsed().as_secs_f64();
        if drizzle {
            crate::drizzle::fill_holes(&mut inter, cw, sh, planes)?;
            put(&mut data, &mut cov, 0, &inter, &cnts_all);
        }
    }
    log(&format!(
        "GPU stack done in {:.2}s (file read/decode {:.2}s [sum over loader threads, overlapped], GPU upload+compute+wait {:.2}s in {} submits)",
        t_all.elapsed().as_secs_f64(),
        t_read,
        t_gpu,
        nsubmit
    ));
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::i18n::cancelled());
    }
    Ok((data, cov))
}

/// Live view: read the running sums of this strip back and send the image so far.
/// Read in row chunks (about 64 MB per buffer) so that a huge canvas does not need several
/// canvas-sized copies in memory at once.
#[allow(clippy::too_many_arguments)]
fn live_image(
    g: &Gpu,
    l: &crate::live::LiveCanvas,
    bufs: &Bufs,
    (drizzle, pass, clip): (bool, usize, bool),
    o: &StackOpts,
    (cw, sh, y0, planes): (usize, usize, usize, usize),
    (done, total): (usize, usize),
    pi: usize,
    npass: usize,
) -> Result<(), String> {
    let row_f = (cw * planes * 4) as u64; // bytes per canvas row of a plane-buffer
    let row_u = (cw * 4) as u64; // bytes per canvas row of the coverage buffer
    let f = l.block_rows();
    let per = ((64usize << 20) / (cw * planes * 4)).max(1).div_ceil(f) * f;
    let bg = |c: usize| o.ref_bg[c.min(2)];
    let mut r0 = 0usize;
    while r0 < sh {
        // chunks end on whole preview rows (absolute canvas row multiple of f)
        let r1 = ((((y0 + r0) / f) * f + per).saturating_sub(y0)).min(sh).max(r0 + 1);
        let rows = (r1 - r0) as u64;
        let rb = |b: &wgpu::Buffer| -> Result<Vec<f32>, String> { Ok(bytemuck::pod_collect_to_vec(&read_back_at(g, b, r0 as u64 * row_f, rows * row_f)?)) };
        let rbu = |b: &wgpu::Buffer| -> Result<Vec<u32>, String> { Ok(bytemuck::pod_collect_to_vec(&read_back_at(g, b, r0 as u64 * row_u, rows * row_u)?)) };
        let ys = y0 + r0;
        let n = (r1 - r0) as usize;
        match (drizzle, pass) {
            (false, 0) => {
                // acc1: A = sum relative to the reference sky
                let (a, cn) = (rb(&bufs.acc[0])?, rbu(&bufs.cnt)?);
                l.update(ys, n, &|i, c| (cn[i] > 0).then(|| a[i * planes + c] / cn[i] as f32 + bg(c)));
            }
            (false, _) => {
                // acc2: C = sum w v, D = sum w (absolute); A = pass-1 centre when clipping
                let (cs, ds, cn) = (rb(&bufs.acc[2])?, rb(&bufs.acc[3])?, rbu(&bufs.cnt)?);
                let a = if clip { rb(&bufs.acc[0])? } else { Vec::new() };
                l.update(ys, n, &|i, c| {
                    let j = i * planes + c;
                    if cn[i] == 0 {
                        None
                    } else if ds[j] > 0.0 {
                        Some(cs[j] / ds[j])
                    } else if clip {
                        Some(a[j])
                    } else {
                        None
                    }
                });
            }
            (true, 0) => {
                // dacc1: A = sum w, B = sum w v (relative)
                let (a, b) = (rb(&bufs.acc[0])?, rb(&bufs.acc[1])?);
                l.update(ys, n, &|i, c| {
                    let j = i * planes + c;
                    (a[j] > 0.0).then(|| b[j] / a[j] + bg(c))
                });
            }
            (true, _) => {
                // dacc2: F = sum w, G = sum w v (absolute); D = pass-1 centre (MASKED = none)
                let (d, fw, gg) = (rb(&bufs.acc[3])?, rb(&bufs.acc[5])?, rb(&bufs.acc[6])?);
                l.update(ys, n, &|i, c| {
                    let j = i * planes + c;
                    if fw[j] > 0.0 {
                        Some(gg[j] / fw[j])
                    } else {
                        (d[j] > -1.0e29).then(|| d[j])
                    }
                });
            }
        }
        r0 = r1;
    }
    l.send(done, total, pi, npass);
    Ok(())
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
