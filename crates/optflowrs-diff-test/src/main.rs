use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use optflowrs_core::{
    compute_scene_score, linear_blend_u8, psnr_u8, CostMetric, MciConfig, MciMode, MeConfig,
    OptflowContext, PlaneU8, ScdConfig, MAP_ID, VERSION,
};

const REAL_VIDEO_PATH: &str = "/root/video/rustren-showreel.mp4";

/// Generates a rich textured frame with an optional global pan offset `(ox, oy)`,
/// radial zoom factor `zoom` (1.0 = no zoom), and an optional moving foreground disc.
fn render_scene(
    width: usize,
    height: usize,
    bg_ox: f32,
    bg_oy: f32,
    zoom: f32,
    obj_center: Option<(f32, f32, f32)>,
) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    let hw = width as f32 * 0.5;
    let hh = height as f32 * 0.5;
    let inv_z = 1.0 / zoom.max(0.25);

    for y in 0..height {
        for x in 0..width {
            let bx = (x as f32 - hw) * inv_z + hw - bg_ox;
            let by = (y as f32 - hh) * inv_z + hh - bg_oy;
            let mut v = 122.0
                + 42.0 * (bx * 0.085).sin()
                + 34.0 * (by * 0.105).cos()
                + 22.0 * ((bx + by) * 0.055).sin()
                + 16.0 * ((bx - by * 1.3) * 0.14).cos();

            let gx = (bx.rem_euclid(48.0) - 24.0).abs();
            let gy = (by.rem_euclid(48.0) - 24.0).abs();
            if gx < 1.5 || gy < 1.5 {
                v += 30.0;
            }

            if let Some((cx, cy, r)) = obj_center {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let dist2 = dx * dx + dy * dy;
                if dist2 <= r * r {
                    let ring = (dist2.sqrt() * 0.35).cos() * 28.0;
                    v = 205.0 + ring - 30.0 * (dx / r).abs();
                }
            }

            out[y * width + x] = v.clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Generates a contrasting hard-cut scene for SCD verification.
fn render_cut_scene(width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let checker = ((x / 16) + (y / 16)) & 1;
            out[y * width + x] = if checker == 0 { 22 } else { 232 };
        }
    }
    out
}

/// Decodes a triplet of consecutive gray8 frames from an FFmpeg `-f lavfi` source.
fn decode_lavfi_triplet(source: &str, width: usize, height: usize, skip_frames: usize) -> Option<[Vec<u8>; 3]> {
    let total = skip_frames + 3;
    let vf = format!("scale={width}:{height},format=gray");
    let output = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            source,
            "-frames:v",
            &total.to_string(),
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let fb = width * height;
    if !output.status.success() || output.stdout.len() < total * fb {
        return None;
    }
    let off = skip_frames * fb;
    Some([
        output.stdout[off..off + fb].to_vec(),
        output.stdout[off + fb..off + 2 * fb].to_vec(),
        output.stdout[off + 2 * fb..off + 3 * fb].to_vec(),
    ])
}

/// Decodes a triplet of consecutive gray8 frames from a real video file starting at `ss_sec`.
fn decode_video_triplet(path: &str, ss_sec: f32, width: usize, height: usize) -> Option<[Vec<u8>; 3]> {
    if !Path::new(path).exists() {
        return None;
    }
    let vf = format!("scale={width}:{height},format=gray");
    let output = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            &format!("{ss_sec:.2}"),
            "-i",
            path,
            "-frames:v",
            "3",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let fb = width * height;
    if !output.status.success() || output.stdout.len() < 3 * fb {
        return None;
    }
    Some([
        output.stdout[0..fb].to_vec(),
        output.stdout[fb..2 * fb].to_vec(),
        output.stdout[2 * fb..3 * fb].to_vec(),
    ])
}

/// Runs FFmpeg `minterpolate=mi_mode=mci` on a 2-frame raw gray8 pair to produce
/// an interpolated midpoint frame at `t = 0.5`.
fn ffmpeg_minterpolate_midpoint(prev: &[u8], curr: &[u8], width: usize, height: usize) -> Option<Vec<u8>> {
    let frame_bytes = width * height;
    let size_arg = format!("{width}x{height}");
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            &size_arg,
            "-r",
            "1",
            "-i",
            "pipe:0",
            "-vf",
            "minterpolate=fps=2:mi_mode=mci:mc_mode=aobmc:vsbmc=1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(prev);
        let _ = stdin.write_all(curr);
        let _ = stdin.write_all(curr);
    }

    let mut out = Vec::new();
    if let Some(mut stdout) = child.stdout.take() {
        let _ = stdout.read_to_end(&mut out);
    }
    let status = child.wait().ok()?;
    if !status.success() || out.len() < frame_bytes * 2 {
        return None;
    }
    Some(out[frame_bytes..frame_bytes * 2].to_vec())
}

#[allow(clippy::too_many_arguments)]
fn eval_triplet(
    label: &str,
    prev: &[u8],
    gt: &[u8],
    curr: &[u8],
    width: usize,
    height: usize,
    cfg: MciConfig,
    ctx: &mut OptflowContext,
) -> (f64, f64, Option<f64>) {
    let p = PlaneU8::new(prev, width, height, width).unwrap();
    let g = PlaneU8::new(gt, width, height, width).unwrap();
    let c = PlaneU8::new(curr, width, height, width).unwrap();

    let mut blend = vec![0u8; width * height];
    let mut mci = vec![0u8; width * height];
    linear_blend_u8(p, c, 0.5, &mut blend, width);
    let stats = ctx.interpolate_u8(p, c, 0.5, cfg, &mut mci, width).unwrap();

    let psnr_blend = psnr_u8(PlaneU8::new(&blend, width, height, width).unwrap(), g).min(99.9);
    let psnr_mci = psnr_u8(PlaneU8::new(&mci, width, height, width).unwrap(), g).min(99.9);
    let gain = psnr_mci - psnr_blend;

    let ff_psnr = ffmpeg_minterpolate_midpoint(prev, curr, width, height)
        .map(|ff| psnr_u8(PlaneU8::new(&ff, width, height, width).unwrap(), g).min(99.9));

    if let Some(ff) = ff_psnr {
        println!(
            "[{label:<20}] blend={psnr_blend:5.2} dB | mci={psnr_mci:5.2} dB ({gain:+6.2}) | ff={ff:5.2} dB ({:+6.2} vs ff) | occ={:4.1}% | scd={:.3}{}",
            psnr_mci - ff,
            stats.occluded_ratio * 100.0,
            stats.scd.score,
            if stats.used_scd_fallback { " [CUT]" } else { "" }
        );
    } else {
        println!(
            "[{label:<20}] blend={psnr_blend:5.2} dB | mci={psnr_mci:5.2} dB ({gain:+6.2}) | ff=n/a | occ={:4.1}% | scd={:.3}{}",
            stats.occluded_ratio * 100.0,
            stats.scd.score,
            if stats.used_scd_fallback { " [CUT]" } else { "" }
        );
    }
    (psnr_blend, psnr_mci, ff_psnr)
}

fn bench_resolution(label: &str, width: usize, height: usize, iters: usize, cfg: MciConfig) -> f64 {
    let prev = render_scene(
        width,
        height,
        0.0,
        0.0,
        1.0,
        Some((width as f32 * 0.42, height as f32 * 0.5, 36.0)),
    );
    let curr = render_scene(
        width,
        height,
        8.0,
        4.0,
        1.0,
        Some((width as f32 * 0.42 + 12.0, height as f32 * 0.5 - 4.0, 36.0)),
    );
    let mut out = vec![0u8; width * height];
    let p = PlaneU8::new(&prev, width, height, width).unwrap();
    let c = PlaneU8::new(&curr, width, height, width).unwrap();
    let mut ctx = OptflowContext::new();

    // Warmup.
    let _ = ctx.interpolate_u8(p, c, 0.5, cfg, &mut out, width).unwrap();

    let start = Instant::now();
    for _ in 0..iters {
        let _ = ctx.interpolate_u8(p, c, 0.5, cfg, &mut out, width).unwrap();
    }
    let elapsed = start.elapsed().as_secs_f64();
    let fps = iters as f64 / elapsed;
    println!(
        "bench {label} ({width}x{height}): {fps:6.2} FPS ({:6.2} ms/frame)",
        elapsed * 1000.0 / iters as f64
    );
    fps
}

fn main() {
    println!("optflowrs differential & corpus harness v{VERSION} (map node: {MAP_ID})");
    println!("Target FFmpeg surface: libavfilter/vf_minterpolate.c, motion_estimation.c\n");

    let cfg = MciConfig {
        me: MeConfig {
            block_size: 8,
            pyramid_levels: 3,
            search_radius: 4,
            diamond_iters: 8,
            cost_metric: CostMetric::Sad,
        },
        scd: ScdConfig::default(),
        mode: MciMode::Mci,
        ..MciConfig::default()
    };
    let mut ctx = OptflowContext::new();

    // 1. Synthetic motion sequences (320x180).
    let (w, h) = (320, 180);
    println!("--- Synthetic Motion Corpus (320x180) ---");
    let pan_prev = render_scene(w, h, 0.0, 0.0, 1.0, None);
    let pan_gt = render_scene(w, h, 4.0, 2.0, 1.0, None);
    let pan_curr = render_scene(w, h, 8.0, 4.0, 1.0, None);
    let (_, pan_mci, _) = eval_triplet("syn_pan", &pan_prev, &pan_gt, &pan_curr, w, h, cfg, &mut ctx);

    let fpan_prev = render_scene(w, h, 0.0, 0.0, 1.0, None);
    let fpan_gt = render_scene(w, h, 9.0, -5.0, 1.0, None);
    let fpan_curr = render_scene(w, h, 18.0, -10.0, 1.0, None);
    let (_, _, _) = eval_triplet("syn_fast_pan", &fpan_prev, &fpan_gt, &fpan_curr, w, h, cfg, &mut ctx);

    let zoom_prev = render_scene(w, h, 0.0, 0.0, 0.96, None);
    let zoom_gt = render_scene(w, h, 0.0, 0.0, 1.00, None);
    let zoom_curr = render_scene(w, h, 0.0, 0.0, 1.04, None);
    let (_, _, _) = eval_triplet("syn_zoom", &zoom_prev, &zoom_gt, &zoom_curr, w, h, cfg, &mut ctx);

    let obj_prev = render_scene(w, h, 0.0, 0.0, 1.0, Some((130.0, 90.0, 28.0)));
    let obj_gt = render_scene(w, h, 2.0, 0.0, 1.0, Some((136.0, 90.0, 28.0)));
    let obj_curr = render_scene(w, h, 4.0, 0.0, 1.0, Some((142.0, 90.0, 28.0)));
    let (obj_blend, obj_mci, _) = eval_triplet("syn_occlusion", &obj_prev, &obj_gt, &obj_curr, w, h, cfg, &mut ctx);

    // 2. FFmpeg lavfi corpus (320x180).
    println!("\n--- FFmpeg lavfi Corpus (320x180) ---");
    for (name, src, skip) in [
        ("lavfi_mandelbrot", "mandelbrot=size=320x180:rate=25", 10usize),
        ("lavfi_testsrc2", "testsrc2=size=320x180:rate=25", 12usize),
        ("lavfi_life", "life=size=320x180:rate=25:ratio=0.3:seed=42", 8usize),
    ] {
        if let Some([p, g, c]) = decode_lavfi_triplet(src, w, h, skip) {
            eval_triplet(name, &p, &g, &c, w, h, cfg, &mut ctx);
        } else {
            println!("[{name:<20}] unavailable");
        }
    }

    // 3. Real video corpus (/root/video/rustren-showreel.mp4).
    println!("\n--- Real Video Corpus (rustren-showreel.mp4, 320x180) ---");
    for ss in [1.0_f32, 3.0, 6.0, 9.0] {
        if let Some([p, g, c]) = decode_video_triplet(REAL_VIDEO_PATH, ss, w, h) {
            let lbl = format!("real_t{ss:.0}s");
            eval_triplet(&lbl, &p, &g, &c, w, h, cfg, &mut ctx);
        }
    }

    // 4. Scene-change detection check.
    println!("\n--- Scene-Change Detection (SCD) ---");
    let cut = render_cut_scene(w, h);
    let p_plane = PlaneU8::new(&pan_prev, w, h, w).unwrap();
    let c_plane = PlaneU8::new(&pan_curr, w, h, w).unwrap();
    let cut_plane = PlaneU8::new(&cut, w, h, w).unwrap();
    let smooth_scd = compute_scene_score(p_plane, c_plane, ScdConfig::default()).unwrap();
    let cut_scd = compute_scene_score(p_plane, cut_plane, ScdConfig::default()).unwrap();
    let mut cut_out = vec![0u8; w * h];
    let cut_stats = ctx.interpolate_u8(p_plane, cut_plane, 0.25, cfg, &mut cut_out, w).unwrap();
    println!(
        "[scd] smooth_pan={:.3} (cut={}) | hard_cut={:.3} (cut={}) | fallback={} | exact_prev={}",
        smooth_scd.score,
        smooth_scd.is_scene_change,
        cut_scd.score,
        cut_scd.is_scene_change,
        cut_stats.used_scd_fallback,
        cut_out == pan_prev
    );

    // 5. Throughput benchmarks.
    println!("\n--- Throughput Benchmarks ---");
    let _ = bench_resolution("360p", 640, 360, 20, cfg);
    let _ = bench_resolution("720p", 1280, 720, 6, cfg);

    assert!(pan_mci > 35.0, "expected strong pan PSNR");
    assert!(obj_mci > obj_blend + 5.0, "expected strong moving-object PSNR gain");
    assert!(!smooth_scd.is_scene_change, "false positive SCD on smooth pan");
    assert!(cut_scd.is_scene_change, "missed SCD on hard cut");
    assert!(cut_stats.used_scd_fallback && cut_out == pan_prev, "SCD fallback must prevent ghosting");
    println!("\nALL DIFFERENTIAL & CORPUS CHECKS PASSED.");
}
