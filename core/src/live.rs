//! Live view while stacking: which frame is being added and, at most every `interval` seconds,
//! the image so far (reduced to a preview size).

use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub enum LiveEvent {
    /// the frame now being added
    Frame(PathBuf),
    /// the image so far: planar, reduced (w, h, planes); `done` frames of this pass added
    Image { w: usize, h: usize, planes: usize, data: Vec<f32>, done: usize, total: usize, pass: usize, passes: usize },
}

pub struct Live {
    /// seconds between images (0 = after every frame)
    pub interval: f64,
    pub sink: Box<dyn Fn(LiveEvent) + Send + Sync>,
}

/// Preview size (longest side) of the live image.
const LIVE_MAX: usize = 2048;

/// Per-stack state: the reduced canvas, filled strip by strip.
pub struct LiveCanvas<'a> {
    live: &'a Live,
    cw: usize,
    ch: usize,
    planes: usize,
    f: usize,
    lw: usize,
    lh: usize,
    st: Mutex<(Option<Instant>, Vec<f32>)>,
    /// canvas rows the current strip owns: its extra rows (computed only for the drizzle hole
    /// filling) belong to the neighbouring strips and are not drawn
    keep: Mutex<(usize, usize)>,
}

impl<'a> LiveCanvas<'a> {
    pub fn new(live: &'a Live, cw: usize, ch: usize, planes: usize) -> Self {
        let f = cw.max(ch).div_ceil(LIVE_MAX).max(1);
        let (lw, lh) = (cw.div_ceil(f), ch.div_ceil(f));
        LiveCanvas { live, cw, ch, planes, f, lw, lh, st: Mutex::new((None, vec![0.0; lw * lh * planes])), keep: Mutex::new((0, usize::MAX)) }
    }

    pub fn frame(&self, p: &Path) {
        (self.live.sink)(LiveEvent::Frame(p.to_path_buf()));
    }

    /// Time for the next image?
    pub fn due(&self) -> bool {
        let st = self.st.lock().unwrap();
        st.0.is_none_or(|t| t.elapsed() >= Duration::from_secs_f64(self.live.interval))
    }

    /// Canvas rows per preview row (chunks that start on a multiple of this fill whole preview rows).
    pub fn block_rows(&self) -> usize {
        self.f
    }

    /// Update the rows of the strip starting at canvas row `y0` (`sh` rows) from `val(pixel index
    /// within the strip, plane)` (None = nothing there yet) and send the whole image.
    #[allow(clippy::too_many_arguments)]
    pub fn image(&self, y0: usize, sh: usize, done: usize, total: usize, pass: usize, passes: usize, val: &(dyn Fn(usize, usize) -> Option<f32> + Sync)) {
        self.update(y0, sh, val);
        self.send(done, total, pass, passes);
    }

    /// Rows `y0..y1` of the canvas belong to the strip being stacked (see `keep`).
    pub fn keep_rows(&self, y0: usize, y1: usize) {
        *self.keep.lock().unwrap() = (y0, y1);
    }

    /// Update canvas rows `y0..y0+sh` of the preview (see `image`) without sending it.
    pub fn update(&self, y0: usize, sh: usize, val: &(dyn Fn(usize, usize) -> Option<f32> + Sync)) {
        let (cw, f, lw, planes) = (self.cw, self.f, self.lw, self.planes);
        let (k0, k1) = *self.keep.lock().unwrap();
        let (a, b) = (y0.max(k0), (y0 + sh).min(k1));
        if a >= b {
            return;
        }
        let ly0 = a / f;
        let ly1 = b.div_ceil(f).min(self.lh);
        let ln = lw * self.lh;
        // block means over the strip's rows, per reduced row
        let rows: Vec<(usize, Vec<f32>)> = (ly0..ly1)
            .into_par_iter()
            .map(|ly| {
                let mut row = vec![0f32; lw * planes];
                let (r0, r1) = ((ly * f).max(a), ((ly + 1) * f).min(b).min(self.ch));
                for lx in 0..lw {
                    let (c0, c1) = (lx * f, ((lx + 1) * f).min(cw));
                    for c in 0..planes {
                        let (mut s, mut n) = (0f32, 0u32);
                        for y in r0..r1 {
                            for x in c0..c1 {
                                if let Some(v) = val((y - y0) * cw + x, c) {
                                    if v.is_finite() {
                                        s += v;
                                        n += 1;
                                    }
                                }
                            }
                        }
                        row[c * lw + lx] = if n > 0 { s / n as f32 } else { 0.0 };
                    }
                }
                (ly, row)
            })
            .collect();
        let mut st = self.st.lock().unwrap();
        for (ly, row) in rows {
            for c in 0..planes {
                st.1[c * ln + ly * lw..c * ln + (ly + 1) * lw].copy_from_slice(&row[c * lw..(c + 1) * lw]);
            }
        }
    }

    /// The preview rows a strip starting at canvas row `y0` with `sh` rows fills: (first canvas
    /// row drawn, end row, first preview row, number of preview rows), None when none.
    pub fn rows_for(&self, y0: usize, sh: usize) -> Option<(usize, usize, usize, usize)> {
        let (k0, k1) = *self.keep.lock().unwrap();
        let (a, b) = (y0.max(k0), (y0 + sh).min(k1).min(self.ch));
        if a >= b {
            return None;
        }
        let ly0 = a / self.f;
        let ly1 = b.div_ceil(self.f).min(self.lh);
        (ly1 > ly0).then_some((a, b, ly0, ly1 - ly0))
    }

    /// Preview width (pixels per preview row) and canvas height.
    pub fn sizes(&self) -> (usize, usize) {
        (self.lw, self.ch)
    }

    /// Put preview rows `ly0..ly0+n` made elsewhere (the GPU): planar, `n` rows of `lw` per plane.
    pub fn set_rows(&self, ly0: usize, n: usize, data: &[f32]) {
        let (lw, planes, ln) = (self.lw, self.planes, self.lw * self.lh);
        let mut st = self.st.lock().unwrap();
        for c in 0..planes {
            for j in 0..n {
                let src = &data[(c * n + j) * lw..(c * n + j + 1) * lw];
                st.1[c * ln + (ly0 + j) * lw..c * ln + (ly0 + j + 1) * lw].copy_from_slice(src);
            }
        }
    }

    /// Send the preview as it is now.
    pub fn send(&self, done: usize, total: usize, pass: usize, passes: usize) {
        let data = {
            let mut st = self.st.lock().unwrap();
            st.0 = Some(Instant::now());
            st.1.clone()
        };
        let (w, h, planes) = (self.lw, self.lh, self.planes);
        (self.live.sink)(LiveEvent::Image { w, h, planes, data, done, total, pass, passes });
    }
}

/// Display stretch of a live image from its filled pixels only (strips not reached yet are 0
/// and would pull the statistics down).
pub fn live_stf(data: &[f32], n: usize, planes: usize) -> crate::stretch::Stf {
    // (the statistics take 200 000 pixels at most: a sample of the filled ones is enough)
    let idx: Vec<usize> = (0..n).step_by((n / 400_000).max(1)).filter(|&i| (0..planes).any(|c| data[c * n + i] != 0.0)).collect();
    if idx.is_empty() {
        return crate::stretch::auto_stf(data, n, planes, false, 0.22);
    }
    let m = idx.len();
    let mut v = vec![0f32; m * planes];
    for c in 0..planes {
        for (k, &i) in idx.iter().enumerate() {
            v[c * m + k] = data[c * n + i];
        }
    }
    crate::stretch::auto_stf(&v, m, planes, false, 0.22)
}
