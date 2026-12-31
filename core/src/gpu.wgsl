// Smart FITS Stacker GPU kernels (stacking + drizzle)

@group(0) @binding(0) var<storage, read> P: array<f32>;          // parameters
@group(0) @binding(1) var<storage, read> RAW: array<f32>;        // raw frame (planar)
@group(0) @binding(2) var<storage, read_write> DEB: array<f32>;  // prepared image (planar)
@group(0) @binding(3) var<storage, read_write> A: array<f32>;
@group(0) @binding(4) var<storage, read_write> B: array<f32>;
@group(0) @binding(5) var<storage, read_write> C: array<f32>;
@group(0) @binding(6) var<storage, read_write> D: array<f32>;
@group(0) @binding(7) var<storage, read_write> E: array<f32>;
@group(0) @binding(8) var<storage, read_write> F: array<f32>;
@group(0) @binding(9) var<storage, read_write> G: array<f32>;
@group(0) @binding(10) var<storage, read_write> CNT: array<u32>;

const MASKED: f32 = -1.0e30;

fn pu(i: u32) -> u32 { return u32(P[i]); }

fn cfa_color(x: u32, y: u32) -> u32 {
    let code = P[76];
    let k = ((y & 1u) << 1u) | (x & 1u);
    if (code < 0.5) { // RGGB
        return select(select(1u, 2u, k == 3u), 0u, k == 0u);
    } else if (code < 1.5) { // BGGR
        return select(select(1u, 0u, k == 3u), 2u, k == 0u);
    } else if (code < 2.5) { // GRBG
        if (k == 1u) { return 0u; }
        if (k == 2u) { return 2u; }
        return 1u;
    }
    // GBRG
    if (k == 1u) { return 2u; }
    if (k == 2u) { return 0u; }
    return 1u;
}

fn aff(o: u32, x: f32, y: f32) -> vec2<f32> {
    return vec2<f32>(P[o] * x + P[o + 1u] * y + P[o + 2u], P[o + 3u] * x + P[o + 4u] * y + P[o + 5u]);
}

fn distort(q: vec2<f32>) -> vec2<f32> {
    let s = P[36];
    let u = (q.x - P[34]) / s;
    let v = (q.y - P[35]) / s;
    let f = array<f32, 10>(1.0, u, v, u * u, u * v, v * v, u * u * u, u * u * v, u * v * v, v * v * v);
    var px = 0.0;
    var py = 0.0;
    for (var j = 0u; j < 10u; j = j + 1u) {
        px = px + P[37u + j] * f[j];
        py = py + P[47u + j] * f[j];
    }
    return vec2<f32>(px, py);
}

// canvas pixel -> frame full-resolution pixel
fn canvas_to_frame(u: f32, v: f32) -> vec2<f32> {
    let r = aff(16u, u, v);
    let q = aff(22u, r.x, r.y);
    if (P[6] > 0.5) {
        return distort(q);
    }
    return q;
}

// full-res frame pixel -> prepared image pixel
fn frame_to_img(p: vec2<f32>) -> vec2<f32> {
    return aff(28u, p.x, p.y);
}

fn level(c: u32, fx: f32, fy: f32) -> f32 {
    let fu = fx / P[73] - 0.5;
    let fv = fy / P[74] - 0.5;
    let o = 96u + c * 6u;
    return P[o] + P[o + 1u] * fu + P[o + 2u] * fv + P[o + 3u] * fu * fu + P[o + 4u] * fu * fv + P[o + 5u] * fv * fv;
}

// mosaic edge feathering (frame px), P[86] = fraction of the shorter side (0 = off)
fn feather(q: vec2<f32>) -> f32 {
    let fr = P[86];
    if (fr <= 0.0) { return 1.0; }
    let fw = P[73];
    let fh = P[74];
    let d = max(min(min(q.x, fw - 1.0 - q.x), min(q.y, fh - 1.0 - q.y)), 0.0);
    let t = min(d / (fr * min(fw, fh)), 1.0);
    return max(t * t * (3.0 - 2.0 * t), 1.0e-3);
}

// local background correction grid: P[120] on, 121 gw, 122 gh, 123 cell (frame px), data from 128 (per channel)
fn bgcorr(c: u32, fx: f32, fy: f32) -> f32 {
    if (P[120] < 0.5) { return 0.0; }
    let gw = u32(P[121]);
    let gh = u32(P[122]);
    let cell = P[123];
    let gx = clamp((fx + 0.5) / cell - 0.5, 0.0, f32(gw - 1u));
    let gy = clamp((fy + 0.5) / cell - 0.5, 0.0, f32(gh - 1u));
    let x0 = min(u32(gx), max(gw, 2u) - 2u);
    let y0 = min(u32(gy), max(gh, 2u) - 2u);
    let tx = gx - f32(x0);
    let ty = gy - f32(y0);
    let x1 = min(x0 + 1u, gw - 1u);
    let y1 = min(y0 + 1u, gh - 1u);
    let b = 128u + c * gw * gh;
    let a = P[b + y0 * gw + x0] * (1.0 - tx) + P[b + y0 * gw + x1] * tx;
    let d = P[b + y1 * gw + x0] * (1.0 - tx) + P[b + y1 * gw + x1] * tx;
    return a * (1.0 - ty) + d * ty;
}

fn normalize(c: u32, raw: f32, fx: f32, fy: f32) -> f32 {
    return (raw - P[57u + c]) * P[60] * (1.0 + P[114u + c]) + P[61u + c] - level(c, fx, fy) - bgcorr(c, fx, fy);
}

fn masked(fx: f32, fy: f32) -> bool {
    // valid rectangle of a stacked input (P[87] on, 88..91 = x0, y0, x1, y1 in frame px)
    if (P[87] > 0.5 && (fx < P[88] || fy < P[89] || fx >= P[90] || fy >= P[91])) { return true; }
    if (P[77] < 0.5) { return false; }
    let d = vec2<f32>(fx - P[78], fy - P[79]);
    return dot(d, d) <= P[80] * P[80];
}

// ---------------------------------------------------------------- prepare (debayer + normalise)
// params: 2 iw, 3 ih (prepared size), 75 s (1 bilinear / 2 superpixel), 76 cfa (-1 none), 5 src planes
@compute @workgroup_size(16, 16)
fn prepare(@builtin(global_invocation_id) id: vec3<u32>) {
    let iw = pu(2u);
    let ih = pu(3u);
    // the dispatch covers only the part this strip reads: P[93], P[92] = its corner
    let x = id.x + pu(93u);
    let y = id.y + pu(92u);
    if (x >= iw || y >= ih) { return; }
    let n = iw * ih;
    let fw = pu(73u);
    let fh = pu(74u);
    let s = P[75];
    // P[124], P[125]: offset of a held part (strictness comparison), 0 for a whole frame
    let fx = s * (f32(x) + P[124]) + (s - 1.0) * 0.5;
    let fy = s * (f32(y) + P[125]) + (s - 1.0) * 0.5;
    let msk = masked(fx, fy);
    if (P[76] < -0.5) {
        // already colour (or mono): normalise each plane
        // (as many planes as the result has: `sample` reads no more)
        let sp = pu(5u);
        let planes = pu(4u);
        for (var c = 0u; c < planes; c = c + 1u) {
            let p = min(c, sp - 1u);
            var v = normalize(c, RAW[p * n + y * iw + x], fx, fy);
            if (msk) { v = MASKED; }
            DEB[c * n + y * iw + x] = v;
        }
        return;
    }
    var px = array<f32, 3>(0.0, 0.0, 0.0);
    if (s > 1.5) {
        // superpixel
        var sum = array<f32, 3>(0.0, 0.0, 0.0);
        var cnt = array<f32, 3>(0.0, 0.0, 0.0);
        for (var dy = 0u; dy < 2u; dy = dy + 1u) {
            for (var dx = 0u; dx < 2u; dx = dx + 1u) {
                let xx = 2u * x + dx;
                let yy = 2u * y + dy;
                let c = cfa_color(xx, yy);
                sum[c] = sum[c] + RAW[yy * fw + xx];
                cnt[c] = cnt[c] + 1.0;
            }
        }
        for (var c = 0u; c < 3u; c = c + 1u) { px[c] = sum[c] / max(cnt[c], 1.0); }
    } else {
        // bilinear (same rules as the CPU version)
        let c0 = cfa_color(x, y);
        var sum = array<f32, 3>(0.0, 0.0, 0.0);
        var cnt = array<f32, 3>(0.0, 0.0, 0.0);
        let y0 = select(y - 1u, 0u, y == 0u);
        let y1 = min(y + 1u, fh - 1u);
        let x0 = select(x - 1u, 0u, x == 0u);
        let x1 = min(x + 1u, fw - 1u);
        for (var yy = y0; yy <= y1; yy = yy + 1u) {
            for (var xx = x0; xx <= x1; xx = xx + 1u) {
                let c = cfa_color(xx, yy);
                if (c == c0 && (xx != x || yy != y)) { continue; }
                if (c == 1u && c0 != 1u && xx != x && yy != y) { continue; }
                sum[c] = sum[c] + RAW[yy * fw + xx];
                cnt[c] = cnt[c] + 1.0;
            }
        }
        let v = RAW[y * fw + x];
        for (var c = 0u; c < 3u; c = c + 1u) {
            if (c == c0) { px[c] = v; } else if (cnt[c] > 0.0) { px[c] = sum[c] / cnt[c]; } else { px[c] = v; }
        }
    }
    for (var c = 0u; c < 3u; c = c + 1u) {
        var v = normalize(c, px[c], fx, fy);
        if (msk) { v = MASKED; }
        DEB[c * n + y * iw + x] = v;
    }
}

// bilinear sample of the prepared image; returns false when outside/masked
fn sample(u: f32, v: f32, out: ptr<function, array<f32, 3>>) -> bool {
    let iw = pu(2u);
    let ih = pu(3u);
    let ip = frame_to_img(canvas_to_frame(u, v));
    let x = ip.x;
    let y = ip.y;
    if (x < 0.0 || y < 0.0 || x > f32(iw - 1u) || y > f32(ih - 1u)) { return false; }
    let x0 = min(u32(floor(x)), iw - 2u);
    let y0 = min(u32(floor(y)), ih - 2u);
    let tx = x - f32(x0);
    let ty = y - f32(y0);
    let n = iw * ih;
    let planes = pu(4u);
    for (var c = 0u; c < planes; c = c + 1u) {
        let b = c * n;
        let a00 = DEB[b + y0 * iw + x0];
        let a10 = DEB[b + y0 * iw + x0 + 1u];
        let a01 = DEB[b + (y0 + 1u) * iw + x0];
        let a11 = DEB[b + (y0 + 1u) * iw + x0 + 1u];
        if (min(min(a00, a10), min(a01, a11)) < -1.0e29) { return false; }
        let a = a00 + (a10 - a00) * tx;
        let bb = a01 + (a11 - a01) * tx;
        (*out)[c] = a + (bb - a) * ty;
    }
    return true;
}

// ---------------------------------------------------------------- warp + accumulate
// A sum, B sumsq, C min, D max (interleaved: pixel*planes + c), CNT count per pixel
@compute @workgroup_size(16, 16)
fn acc1(@builtin(global_invocation_id) id: vec3<u32>) {
    // the dispatch covers only this frame's box on the canvas: P[126], P[127] = its corner
    let gx = id.x + pu(126u);
    let gy = id.y + pu(127u);
    let cw = pu(0u);
    let ch = pu(1u);
    if (gx >= cw || gy >= ch) { return; }
    var px = array<f32, 3>(0.0, 0.0, 0.0);
    if (!sample(f32(gx), f32(gy), &px)) { return; }
    let planes = pu(4u);
    let pi = gy * cw + gx;
    CNT[pi] = CNT[pi] + 1u;
    for (var c = 0u; c < planes; c = c + 1u) {
        let k = pi * planes + c;
        // relative to the reference sky level (P[61..63]): f32 sums of squares on a pedestal
        // would lose the small variance
        let v = px[c] - P[61u + c];
        A[k] = A[k] + v;
        B[k] = B[k] + v * v;
        C[k] = min(C[k], v);
        D[k] = max(D[k], v);
    }
}

// robust centre (A) and sigma (B), clears C/D for pass 2
@compute @workgroup_size(256)
fn fin1(@builtin(global_invocation_id) id: vec3<u32>) {
    let planes = pu(4u);
    let np = pu(0u) * pu(1u) * planes;
    let k = id.x + id.y * 65535u * 256u;
    if (k >= np) { return; }
    let n = CNT[k / planes];
    let sm = A[k];
    let sq = B[k];
    let lo = C[k];
    let hi = D[k];
    var ctr = 0.0;
    var sig = 3.0e38;
    if (n >= 4u) {
        let kk = f32(n - 2u);
        ctr = (sm - lo - hi) / kk;
        let vr = max((sq - lo * lo - hi * hi) / kk - ctr * ctr, 0.0);
        let corr = 1.0 / max(1.0 - 1.6 / f32(n), 0.3);
        sig = sqrt(vr) * corr;
    } else if (n == 3u) {
        ctr = sm - lo - hi;
        sig = max(min(ctr - lo, hi - ctr), 0.0) * 1.5;
    } else if (n > 0u) {
        let nf = f32(n);
        ctr = sm / nf;
        if (n > 1u) { sig = sqrt(max(sq / nf - ctr * ctr, 0.0) * nf / (nf - 1.0)); }
    }
    if (n > 0u) { ctr = ctr + P[61u + k % planes]; }
    A[k] = ctr;
    B[k] = sig;
    C[k] = 0.0;
    D[k] = 0.0;
}

// pass 2: C += w v, D += w for samples within kappa sigma
@compute @workgroup_size(16, 16)
fn acc2(@builtin(global_invocation_id) id: vec3<u32>) {
    // the dispatch covers only this frame's box on the canvas: P[126], P[127] = its corner
    let gx = id.x + pu(126u);
    let gy = id.y + pu(127u);
    let cw = pu(0u);
    let ch = pu(1u);
    if (gx >= cw || gy >= ch) { return; }
    var px = array<f32, 3>(0.0, 0.0, 0.0);
    if (!sample(f32(gx), f32(gy), &px)) { return; }
    let planes = pu(4u);
    let pi = gy * cw + gx;
    // single-pass mode (no clipping, P[9] on): this pass also counts the coverage
    if (P[9] > 0.5) { CNT[pi] = CNT[pi] + 1u; }
    let kap = P[7];
    let w = P[8] * feather(canvas_to_frame(f32(gx), f32(gy)));
    for (var c = 0u; c < planes; c = c + 1u) {
        let k = pi * planes + c;
        if (abs(px[c] - A[k]) <= kap * max(B[k], 1.0e-6)) {
            C[k] = C[k] + w * px[c];
            D[k] = D[k] + w;
        }
    }
}

// final: A = C / D (keep robust centre where nothing survived)
@compute @workgroup_size(256)
fn fin2(@builtin(global_invocation_id) id: vec3<u32>) {
    let planes = pu(4u);
    let np = pu(0u) * pu(1u) * planes;
    let k = id.x + id.y * 65535u * 256u;
    if (k >= np) { return; }
    if (D[k] > 0.0) { A[k] = C[k] / D[k]; }
}

// ---------------------------------------------------------------- drizzle (gather)
// For output pixel (u,v): look at raw pixels around its pre-image, accumulate overlap areas.
// pass 1 buffers: A sw, B swv, C swv2, D vmin, E wmin, F vmax, G wmax
fn drizzle_visit(u: u32, v: u32, pass2: bool) {
    let cw = pu(0u);
    let planes = pu(4u);
    let fw = pu(73u);
    let fh = pu(74u);
    let q = canvas_to_frame(f32(u), f32(v));
    // half size of the output pixel in input pixels, half drop size
    let ho = 0.5 / P[83];
    let hd = 0.5 * P[82];
    let ix0 = i32(floor(q.x - ho - hd + 0.5));
    let ix1 = i32(floor(q.x + ho + hd + 0.5));
    let iy0 = i32(floor(q.y - ho - hd + 0.5));
    let iy1 = i32(floor(q.y + ho + hd + 0.5));
    let pi = v * cw + u;
    let w0 = P[8] * feather(q);
    let area_scale = P[83] * P[83];
    let has_cfa = P[76] > -0.5;
    let sp = pu(5u);
    let n = fw * fh;
    for (var iy = iy0; iy <= iy1; iy = iy + 1) {
        if (iy < 0 || iy >= i32(fh)) { continue; }
        let oy = min(q.y + ho, f32(iy) + hd) - max(q.y - ho, f32(iy) - hd);
        if (oy <= 0.0) { continue; }
        for (var ix = ix0; ix <= ix1; ix = ix + 1) {
            if (ix < 0 || ix >= i32(fw)) { continue; }
            let ox = min(q.x + ho, f32(ix) + hd) - max(q.x - ho, f32(ix) - hd);
            if (ox <= 0.0) { continue; }
            let fx = f32(ix);
            let fy = f32(iy);
            if (masked(fx, fy)) { continue; }
            let area = ox * oy * area_scale;
            let w = area * w0;
            var c_first = 0u;
            var c_last = 0u;
            if (has_cfa) {
                c_first = cfa_color(u32(ix), u32(iy));
                c_last = c_first;
            } else {
                c_last = min(planes, 3u) - 1u;
            }
            for (var c = c_first; c <= c_last; c = c + 1u) {
                var src = 0u;
                if (!has_cfa) { src = min(c, sp - 1u); }
                let raw = RAW[src * n + u32(iy) * fw + u32(ix)];
                let oc = select(c, 0u, planes == 1u);
                // pass-1 statistics relative to the reference sky level (see acc1); D (centre after
                // dfin1) and the pass-2 sums are absolute
                let vabs = normalize(c, raw, fx, fy);
                let val = vabs - P[61u + oc];
                let k = pi * planes + oc;
                if (!pass2) {
                    A[k] = A[k] + w;
                    B[k] = B[k] + w * val;
                    C[k] = C[k] + w * val * val;
                    if (val < D[k]) { D[k] = val; E[k] = w; }
                    if (val > F[k]) { F[k] = val; G[k] = w; }
                    if (area > 0.25) { CNT[pi] = CNT[pi] + 1u; }
                } else {
                    // pass 2: D mean, E sigma (from dfin1); accumulate into F (sw) and G (swv)
                    if (abs(vabs - D[k]) <= P[7] * max(E[k], 1.0e-6)) {
                        F[k] = F[k] + w;
                        G[k] = G[k] + w * vabs;
                    }
                }
            }
        }
    }
}

@compute @workgroup_size(16, 16)
fn dacc1(@builtin(global_invocation_id) id: vec3<u32>) {
    // the dispatch covers only this frame's box on the canvas: P[126], P[127] = its corner
    let gx = id.x + pu(126u);
    let gy = id.y + pu(127u);
    if (gx >= pu(0u) || gy >= pu(1u)) { return; }
    drizzle_visit(gx, gy, false);
}

@compute @workgroup_size(16, 16)
fn dacc2(@builtin(global_invocation_id) id: vec3<u32>) {
    // the dispatch covers only this frame's box on the canvas: P[126], P[127] = its corner
    let gx = id.x + pu(126u);
    let gy = id.y + pu(127u);
    if (gx >= pu(0u) || gy >= pu(1u)) { return; }
    drizzle_visit(gx, gy, true);
}

// drizzle pass-1 -> D mean (robust), E sigma; F, G cleared. Holes -> D = MASKED
@compute @workgroup_size(256)
fn dfin1(@builtin(global_invocation_id) id: vec3<u32>) {
    let planes = pu(4u);
    let np = pu(0u) * pu(1u) * planes;
    let k = id.x + id.y * 65535u * 256u;
    if (k >= np) { return; }
    let w = A[k];
    let wv = B[k];
    let wv2 = C[k];
    var m = MASKED;
    var s = 3.0e38;
    if (w > 0.0) {
        let wr = w - E[k] - G[k];
        if (wr > 0.3 * w) {
            let c = (wv - E[k] * D[k] - G[k] * F[k]) / wr;
            let q = (wv2 - E[k] * D[k] * D[k] - G[k] * F[k] * F[k]) / wr;
            m = c;
            s = sqrt(max(q - c * c, 0.0)) * 1.3;
        } else {
            m = wv / w;
        }
        // single pass (no clipping): the plain weighted mean is the result
        if (P[9] > 0.5) { m = wv / w; }
        m = m + P[61u + k % planes];
    }
    D[k] = m;
    E[k] = s;
    F[k] = 0.0;
    G[k] = 0.0;
}

// drizzle final -> D
@compute @workgroup_size(256)
fn dfin2(@builtin(global_invocation_id) id: vec3<u32>) {
    let planes = pu(4u);
    let np = pu(0u) * pu(1u) * planes;
    let k = id.x + id.y * 65535u * 256u;
    if (k >= np) { return; }
    if (P[84] > 0.5 && F[k] > 0.0) { D[k] = G[k] / F[k]; }
}

// fill buffers: A,B,C,CNT = 0 ; D = +big, F = -big (min/max init) (P[85] selects layout)
@compute @workgroup_size(256)
fn clear(@builtin(global_invocation_id) id: vec3<u32>) {
    let planes = pu(4u);
    let npx = pu(0u) * pu(1u);
    let np = npx * planes;
    let k = id.x + id.y * 65535u * 256u;
    if (k < npx) { CNT[k] = 0u; }
    if (k >= np) { return; }
    A[k] = 0.0;
    B[k] = 0.0;
    if (P[85] > 0.5) {
        // drizzle layout
        C[k] = 0.0;
        D[k] = 3.0e38;
        E[k] = 0.0;
        F[k] = -3.0e38;
        G[k] = 0.0;
    } else if (P[9] > 0.5) {
        // single pass: C/D are the weighted sums of acc2
        C[k] = 0.0;
        D[k] = 0.0;
    } else {
        C[k] = 3.0e38;
        D[k] = -3.0e38;
    }
}

// The live image: means of the current estimate over blocks of f x f canvas pixels, straight from
// the sums, so that only the small image is read back (the strip's sums were up to 1.2 GB per
// image). The same formulas as the CPU version had. Params: 100 mode (0 acc1, 1 acc2, 2 dacc1,
// 3 dacc2), 101 clip, 102 f, 103 preview width, 104 first preview row, 105 rows, 106/107 canvas
// rows drawn a..b, 108 canvas row of strip row 0, 109 canvas height; 61..63 reference sky.
@compute @workgroup_size(16, 16)
fn live(@builtin(global_invocation_id) id: vec3<u32>) {
    let cw = pu(0u);
    let planes = pu(4u);
    let mode = pu(100u);
    let clip = P[101u] > 0.5;
    let f = pu(102u);
    let lw = pu(103u);
    let ly0 = pu(104u);
    let nly = pu(105u);
    let a = pu(106u);
    let b = pu(107u);
    let y0 = pu(108u);
    let chh = pu(109u);
    let lx = id.x;
    let j = id.y;
    if (lx >= lw || j >= nly) { return; }
    let ly = ly0 + j;
    let r0 = max(ly * f, a);
    let r1 = min(min((ly + 1u) * f, b), chh);
    let c0 = lx * f;
    let c1 = min((lx + 1u) * f, cw);
    for (var c = 0u; c < planes; c = c + 1u) {
        var s = 0.0;
        var n = 0u;
        for (var y = r0; y < r1; y = y + 1u) {
            for (var x = c0; x < c1; x = x + 1u) {
                let pi = (y - y0) * cw + x;
                let k = pi * planes + c;
                var ok = false;
                var v = 0.0;
                if (mode == 0u) {
                    let cn = CNT[pi];
                    if (cn > 0u) { v = A[k] / f32(cn) + P[61u + c]; ok = true; }
                } else if (mode == 1u) {
                    if (CNT[pi] > 0u) {
                        if (D[k] > 0.0) { v = C[k] / D[k]; ok = true; } else if (clip) { v = A[k]; ok = true; }
                    }
                } else if (mode == 2u) {
                    if (A[k] > 0.0) { v = B[k] / A[k] + P[61u + c]; ok = true; }
                } else {
                    if (F[k] > 0.0) { v = G[k] / F[k]; ok = true; } else if (D[k] > -1.0e29) { v = D[k]; ok = true; }
                }
                // finite only (NaN fails v == v)
                if (ok && v == v && abs(v) < 3.0e38) { s = s + v; n = n + 1u; }
            }
        }
        var m = 0.0;
        if (n > 0u) { m = s / f32(n); }
        DEB[(c * nly + j) * lw + lx] = m;
    }
}

// ---- background level solve: one observation per sampled tile of a frame pair (as the CPU
// version in pipeline::solve_levels): the 8x8 small pixels of frame i that land in frame j, and
// the upper medians of a - b, a and b per colour. A: items (pair, tx<<16|ty as u32 bits),
// B: frames (16 each: offset bits, sw, sh, small px, bg0..2, gain, valid x0 y0 x1 y1, w, h),
// C: pairs (8 each: i bits, j bits, affine i full -> j full), RAW: the small images, DEB: out
// (10 each: count, d0..2, a0..2, b0..2). P[0] items, P[1] tile.
fn rnd_away(v: f32) -> f32 {
    // Rust's round: halves away from zero (WGSL round() goes to even)
    return select(ceil(v - 0.5), floor(v + 0.5), v >= 0.0);
}

fn upper_median(v: ptr<function, array<f32, 64>>, n: u32) -> f32 {
    // insertion sort of the first n, then the element at n/2
    for (var i = 1u; i < n; i = i + 1u) {
        let x = (*v)[i];
        var j = i;
        while (j > 0u && (*v)[j - 1u] > x) {
            (*v)[j] = (*v)[j - 1u];
            j = j - 1u;
        }
        (*v)[j] = x;
    }
    return (*v)[n / 2u];
}

@compute @workgroup_size(256)
fn lvpts(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let k = id.x + id.y * nwg.x * 256u;
    if (k >= pu(0u)) { return; }
    let tile = pu(1u);
    let pr = bitcast<u32>(A[2u * k]);
    let txy = bitcast<u32>(A[2u * k + 1u]);
    let tx = txy >> 16u;
    let ty = txy & 0xffffu;
    let fi = bitcast<u32>(C[8u * pr]);
    let fj = bitcast<u32>(C[8u * pr + 1u]);
    let m0 = C[8u * pr + 2u]; let m1 = C[8u * pr + 3u]; let m2 = C[8u * pr + 4u];
    let m3 = C[8u * pr + 5u]; let m4 = C[8u * pr + 6u]; let m5 = C[8u * pr + 7u];
    let bi = 16u * fi;
    let bj = 16u * fj;
    let offi = bitcast<u32>(B[bi]);
    let swi = u32(B[bi + 1u]); let shi = u32(B[bi + 2u]); let spi = B[bi + 3u];
    let offj = bitcast<u32>(B[bj]);
    let swj = u32(B[bj + 1u]); let shj = u32(B[bj + 2u]); let spj = B[bj + 3u];
    let ni = swi * shi;
    let nj = swj * shj;
    var d0: array<f32, 64>; var d1: array<f32, 64>; var d2: array<f32, 64>;
    var a0: array<f32, 64>; var a1: array<f32, 64>; var a2: array<f32, 64>;
    var b0: array<f32, 64>; var b1: array<f32, 64>; var b2: array<f32, 64>;
    var n = 0u;
    for (var y = ty; y < ty + tile; y = y + 1u) {
        for (var x = tx; x < tx + tile; x = x + 1u) {
            let xf = (f32(x) + 0.5) * spi - 0.5;
            let yf = (f32(y) + 0.5) * spi - 0.5;
            let xj = m0 * xf + m1 * yf + m2;
            let yj = m3 * xf + m4 * yf + m5;
            if (!(xf >= B[bi + 8u] && yf >= B[bi + 9u] && xf < B[bi + 10u] && yf < B[bi + 11u])) { continue; }
            if (!(xj >= B[bj + 8u] && yj >= B[bj + 9u] && xj < B[bj + 10u] && yj < B[bj + 11u])) { continue; }
            let uj = rnd_away((xj + 0.5) / spj - 0.5);
            let vj = rnd_away((yj + 0.5) / spj - 0.5);
            if (uj < 1.0 || vj < 1.0 || uj >= f32(swj - 1u) || vj >= f32(shj - 1u)) { continue; }
            let kk = u32(vj) * swj + u32(uj);
            let pi = y * swi + x;
            let ra = (RAW[offi + pi] - B[bi + 4u]) * B[bi + 7u];
            let ga = (RAW[offi + ni + pi] - B[bi + 5u]) * B[bi + 7u];
            let ba = (RAW[offi + 2u * ni + pi] - B[bi + 6u]) * B[bi + 7u];
            let rb = (RAW[offj + kk] - B[bj + 4u]) * B[bj + 7u];
            let gb = (RAW[offj + nj + kk] - B[bj + 5u]) * B[bj + 7u];
            let bb = (RAW[offj + 2u * nj + kk] - B[bj + 6u]) * B[bj + 7u];
            d0[n] = ra - rb; d1[n] = ga - gb; d2[n] = ba - bb;
            a0[n] = ra; a1[n] = ga; a2[n] = ba;
            b0[n] = rb; b1[n] = gb; b2[n] = bb;
            n = n + 1u;
        }
    }
    let o = 10u * k;
    DEB[o] = f32(n);
    if (n * 4u < tile * tile * 3u) { return; }
    DEB[o + 1u] = upper_median(&d0, n); DEB[o + 2u] = upper_median(&d1, n); DEB[o + 3u] = upper_median(&d2, n);
    DEB[o + 4u] = upper_median(&a0, n); DEB[o + 5u] = upper_median(&a1, n); DEB[o + 6u] = upper_median(&a2, n);
    DEB[o + 7u] = upper_median(&b0, n); DEB[o + 8u] = upper_median(&b1, n); DEB[o + 9u] = upper_median(&b2, n);
}

// ---- dense Cholesky factorisation (f32, blocks of 32 columns; the background level solve).
// A: the matrix (row-major, lower triangle used), P[0] n, P[1] first column of the block,
// P[2] its end. DEB[0] set to 1 when a pivot is not positive.
var<workgroup> CB: array<f32, 1024>;

@compute @workgroup_size(32)
fn chdiag(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n = pu(0u);
    let kb = pu(1u);
    let w = pu(2u) - kb;
    let t = lid.x;
    if (t < w) {
        for (var k = 0u; k < w; k = k + 1u) { CB[t * 32u + k] = A[(kb + t) * n + kb + k]; }
    }
    workgroupBarrier();
    for (var j = 0u; j < w; j = j + 1u) {
        if (t == 0u) {
            let d = CB[j * 32u + j];
            if (!(d > 0.0)) { DEB[0] = 1.0; CB[j * 32u + j] = 1.0; } else { CB[j * 32u + j] = sqrt(d); }
        }
        workgroupBarrier();
        if (t > j && t < w) { CB[t * 32u + j] = CB[t * 32u + j] / CB[j * 32u + j]; }
        workgroupBarrier();
        if (t > j && t < w) {
            for (var k = j + 1u; k <= t; k = k + 1u) { CB[t * 32u + k] = CB[t * 32u + k] - CB[t * 32u + j] * CB[k * 32u + j]; }
        }
        workgroupBarrier();
    }
    if (t < w) {
        for (var k = 0u; k <= t; k = k + 1u) { A[(kb + t) * n + kb + k] = CB[t * 32u + k]; }
    }
}

@compute @workgroup_size(256)
fn chpanel(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = pu(0u);
    let kb = pu(1u);
    let ke = pu(2u);
    let w = ke - kb;
    let i = ke + id.x;
    if (i >= n) { return; }
    var r: array<f32, 32>;
    for (var k = 0u; k < w; k = k + 1u) { r[k] = A[i * n + kb + k]; }
    for (var j = 0u; j < w; j = j + 1u) {
        var s = r[j];
        for (var k = 0u; k < j; k = k + 1u) { s = s - r[k] * A[(kb + j) * n + kb + k]; }
        r[j] = s / A[(kb + j) * n + kb + j];
    }
    for (var k = 0u; k < w; k = k + 1u) { A[i * n + kb + k] = r[k]; }
}

var<workgroup> TI: array<f32, 512>;
var<workgroup> TJ: array<f32, 512>;

@compute @workgroup_size(16, 16)
fn chupd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = pu(0u);
    let kb = pu(1u);
    let ke = pu(2u);
    let w = ke - kb;
    let i0 = ke + wg.y * 16u;
    let j0 = ke + wg.x * 16u;
    if (j0 > i0 + 15u) { return; }
    let lin = lid.y * 16u + lid.x;
    // the panel rows of this tile: 16 x w each, loaded by the 256 threads
    for (var q = lin; q < 16u * 32u; q = q + 256u) {
        let rr = q / 32u;
        let k = q % 32u;
        var vi = 0.0;
        var vj = 0.0;
        if (k < w && i0 + rr < n) { vi = A[(i0 + rr) * n + kb + k]; }
        if (k < w && j0 + rr < n) { vj = A[(j0 + rr) * n + kb + k]; }
        TI[q] = vi;
        TJ[q] = vj;
    }
    workgroupBarrier();
    let i = i0 + lid.y;
    let j = j0 + lid.x;
    if (i < n && j < n && j <= i) {
        var s = 0.0;
        for (var k = 0u; k < w; k = k + 1u) { s = s + TI[lid.y * 32u + k] * TJ[lid.x * 32u + k]; }
        A[i * n + j] = A[i * n + j] - s;
    }
}
