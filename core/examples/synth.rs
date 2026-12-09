//! Generate synthetic Seestar-like CFA FITS frames for testing.
//! usage: synth <outdir> [mosaic]
use std::io::Write;

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f64 {
        let u1 = self.u().max(1e-12);
        let u2 = self.u();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

struct SkyStar {
    x: f64,
    y: f64,
    flux: f64,
    col: [f64; 3],
}

fn write_fits16(path: &std::path::Path, w: usize, h: usize, data: &[f32], cards: &[(&str, String)]) {
    let mut hdr = String::new();
    let mut card = |k: &str, v: &str| {
        let mut s = format!("{:<8}= {:>20}", k, v);
        while s.len() < 80 {
            s.push(' ');
        }
        hdr.push_str(&s[..80]);
    };
    card("SIMPLE", "T");
    card("BITPIX", "16");
    card("NAXIS", "2");
    card("NAXIS1", &w.to_string());
    card("NAXIS2", &h.to_string());
    card("BZERO", "32768");
    card("BSCALE", "1");
    for (k, v) in cards {
        card(k, v);
    }
    let mut end = "END".to_string();
    while end.len() < 80 {
        end.push(' ');
    }
    hdr.push_str(&end);
    let mut bytes = hdr.into_bytes();
    while bytes.len() % 2880 != 0 {
        bytes.push(b' ');
    }
    for &v in data {
        let u = (v.clamp(0.0, 1.0) * 65535.0).round() as i32;
        let s = (u - 32768) as i16;
        bytes.extend_from_slice(&s.to_be_bytes());
    }
    while bytes.len() % 2880 != 0 {
        bytes.push(0);
    }
    std::fs::File::create(path).unwrap().write_all(&bytes).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = std::path::PathBuf::from(&args[1]);
    let mosaic = args.get(2).map(|s| s == "mosaic").unwrap_or(false);
    let comet = args.get(2).map(|s| s == "comet").unwrap_or(false);
    std::fs::create_dir_all(&out).unwrap();
    let (w, h) = (1080usize, 1920usize);
    let mut rng = Rng(0x9E3779B97F4A7C15);
    // sky
    let sky = 6000.0;
    let mut stars = Vec::new();
    for _ in 0..30000 {
        let f = 0.02 * (rng.u().max(1e-4)).powf(-1.3); // power law
        let t = rng.u();
        let col = [0.6 + 0.8 * t, 1.0, 1.4 - 0.8 * t];
        stars.push(SkyStar { x: (rng.u() - 0.5) * sky, y: (rng.u() - 0.5) * sky, flux: f.min(200.0), col });
    }
    // nebula blob
    let neb = |x: f64, y: f64| -> [f64; 3] {
        let r2 = (x * x + y * y) / (400.0f64 * 400.0);
        let v = 0.02 * (-r2).exp();
        [v * 1.6, v * 0.5, v * 0.7]
    };
    let hot: Vec<(usize, usize)> = (0..300).map(|_| ((rng.u() * w as f64) as usize, (rng.u() * h as f64) as usize)).collect();
    let cfa = |x: usize, y: usize| -> usize {
        // GRBG
        match (x & 1, y & 1) {
            (0, 0) => 1,
            (1, 0) => 0,
            (0, 1) => 2,
            _ => 1,
        }
    };

    let mut plan: Vec<(f64, f64, f64, &str)> = Vec::new(); // cx, cy, rot, tag
    if mosaic {
        for (px, py) in [(-0.35, -0.35), (0.35, -0.35), (-0.35, 0.35), (0.35, 0.35)] {
            for k in 0..8 {
                plan.push((px * w as f64 + k as f64 * 3.0, py * h as f64 - k as f64 * 2.0, 0.3 * k as f64, "ok"));
            }
        }
    } else if comet {
        for k in 0..30 {
            plan.push((k as f64 * 4.0 + rng.n() * 3.0, -(k as f64) * 2.5 + rng.n() * 3.0, k as f64 * 0.2, "ok"));
        }
    } else {
        for k in 0..40 {
            let tag = match k {
                10 | 11 => "cloud",
                25 => "thin",
                30 => "trail",
                31 => "defocus",
                5 => "sat",
                14 | 15 | 20 => "patch",
                _ => "ok",
            };
            plan.push((k as f64 * 4.0 + rng.n() * 3.0, -(k as f64) * 2.5 + rng.n() * 3.0, k as f64 * 0.4, tag));
        }
    }

    for (fi, &(cx, cy, rot_deg, tag)) in plan.iter().enumerate() {
        let th = rot_deg.to_radians();
        let (c, s) = (th.cos(), th.sin());
        let mut img = vec![[0f64; 3]; w * h];
        let mut fwhm: f64 = 2.6;
        let mut ell: f64 = 1.0;
        let mut att = 1.0;
        let mut bg_add = 0.0;
        match tag {
            "cloud" => {
                att = 0.2;
                bg_add = 0.06;
            }
            "thin" => {
                att = 0.45;
                bg_add = 0.02;
            }
            "trail" => ell = 2.2,
            "defocus" => fwhm = 5.5,
            _ => {}
        }
        // patchy lit cloud: blobs in frame coordinates
        let blobs: Vec<(f64, f64, f64)> = if tag == "patch" {
            (0..4).map(|_| (rng.u() * w as f64, rng.u() * h as f64, 150.0 + rng.u() * 250.0)).collect()
        } else {
            Vec::new()
        };
        let cloud_at = |x: f64, y: f64| -> f64 {
            let mut c = 0.0;
            for b in &blobs {
                let r2 = ((x - b.0).powi(2) + (y - b.1).powi(2)) / (b.2 * b.2);
                c += (-r2).exp();
            }
            c.min(1.0)
        };
        let sig = fwhm / 2.3548;
        let (sx, sy) = (sig * ell, sig);
        // sky -> frame: inverse of frame->sky
        for st in &stars {
            let dx = st.x - cx;
            let dy = st.y - cy;
            let fx = c * dx + s * dy + w as f64 / 2.0;
            let fy = -s * dx + c * dy + h as f64 / 2.0;
            if fx < -10.0 || fy < -10.0 || fx > w as f64 + 10.0 || fy > h as f64 + 10.0 {
                continue;
            }
            let r = (4.0 * sx).ceil() as i64;
            let norm = st.flux * att * (1.0 - 0.3 * cloud_at(fx, fy)) / (2.0 * std::f64::consts::PI * sx * sy);
            for yy in (fy as i64 - r).max(0)..=(fy as i64 + r).min(h as i64 - 1) {
                for xx in (fx as i64 - r).max(0)..=(fx as i64 + r).min(w as i64 - 1) {
                    let ddx = xx as f64 - fx;
                    let ddy = yy as f64 - fy;
                    let v = norm * (-(ddx * ddx / (2.0 * sx * sx) + ddy * ddy / (2.0 * sy * sy))).exp();
                    let p = &mut img[yy as usize * w + xx as usize];
                    for k in 0..3 {
                        p[k] += v * st.col[k];
                    }
                }
            }
        }
        if comet {
            // comet in sky coords, moving 3 px/frame in x and 1.5 in y
            let (sx0, sy0) = (300.0 + fi as f64 * 3.0, -400.0 + fi as f64 * 1.5);
            let dx = sx0 - cx;
            let dy = sy0 - cy;
            let fx = c * dx + s * dy + w as f64 / 2.0;
            let fy = -s * dx + c * dy + h as f64 / 2.0;
            // tail direction in sky (-x,-y) rotated into frame
            let (tx, ty) = (-0.9f64, -0.44f64);
            let (tfx, tfy) = (c * tx + s * ty, -s * tx + c * ty);
            let r = 220i64;
            for yy in (fy as i64 - r).max(0)..=(fy as i64 + r).min(h as i64 - 1) {
                for xx in (fx as i64 - r).max(0)..=(fx as i64 + r).min(w as i64 - 1) {
                    let ddx = xx as f64 - fx;
                    let ddy = yy as f64 - fy;
                    let r2 = ddx * ddx + ddy * ddy;
                    let core = 0.4 * (-r2 / (2.0 * 2.0 * 2.0)).exp();
                    let coma = 0.03 * (-r2 / (2.0 * 22.0 * 22.0)).exp();
                    let along = ddx * tfx + ddy * tfy;
                    let perp = -ddx * tfy + ddy * tfx;
                    let tail = if along > 0.0 { 0.012 * (-along / 120.0).exp() * (-(perp * perp) / (2.0 * (8.0 + along * 0.15).powi(2))).exp() } else { 0.0 };
                    let v = (core + coma + tail) / 0.3;
                    let p = &mut img[yy as usize * w + xx as usize];
                    p[0] += v * 0.8;
                    p[1] += v * 1.1;
                    p[2] += v * 1.0;
                }
            }
        }
        let mut raw = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let ch = cfa(x, y);
                // nebula in sky coords
                let dx = (x as f64 - w as f64 / 2.0) * c - (y as f64 - h as f64 / 2.0) * s + cx;
                let dy = (x as f64 - w as f64 / 2.0) * s + (y as f64 - h as f64 / 2.0) * c + cy;
                let nb = neb(dx - 200.0, dy + 300.0)[ch] * att;
                let kk = fi as f64;
                let grad = 0.01 * (y as f64 / h as f64) * (1.0 + kk * 0.03) + 0.004 * (x as f64 / w as f64) * kk / 40.0;
                let cl = if blobs.is_empty() { 0.0 } else { 0.004 * cloud_at(x as f64, y as f64) };
                let bg = 0.05 + grad + bg_add + nb + cl;
                let v = img[y * w + x][ch] * 0.3 + bg;
                let noise = (0.0025f64 * 0.0025 + v * 0.00003).sqrt();
                raw[y * w + x] = (v + rng.n() * noise) as f32;
            }
        }
        if tag == "sat" {
            for t in 0..w {
                let y = (300.0 + t as f64 * 1.3) as usize;
                if y < h {
                    for d in 0..2 {
                        raw[(y + d).min(h - 1) * w + t] += 0.3;
                    }
                }
            }
        }
        for &(x, y) in &hot {
            raw[y * w + x] += 0.6;
        }
        let pxscale = 2.39 / 3600.0;
        let ra = 270.0 + cx * pxscale;
        let dec = -24.0 - cy * pxscale;
        let name = out.join(format!("Light_M8_10.0s_IRCUT_{:04}.fit", fi));
        write_fits16(
            &name,
            w,
            h,
            &raw,
            &[
                ("BAYERPAT", "'GRBG    '".into()),
                ("EXPTIME", "10.0".into()),
                ("RA", format!("{ra:.6}")),
                ("DEC", format!("{dec:.6}")),
                ("INSTRUME", "'Synthetic'".into()),
                ("DATE-OBS", format!("'2026-11-26T19:{:02}:{:02}.000'", (fi * 12) / 60, (fi * 12) % 60)),
            ],
        );
        eprintln!("{} {}", name.display(), tag);
    }
}
