use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use optflowrs_core::{
    compute_scene_score, linear_blend_u8, psnr_u8, CostMetric, MciConfig, MciMode, MeConfig,
    OptflowContext, PlaneU8, ScdConfig, MAP_ID, VERSION,
};

/// Generates a rich textured frame with an optional global pan offset `(ox, oy)`
/// and an optional moving foreground disc centered at `(cx, cy)`.
fn render_scene(
    width: usize,
    height: usize,
    bg_ox: f32,
    bg_oy: f32,
    obj_center: Option<(f32, f32, f32)>,
) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let bx = x as f32 - bg_ox;
            let by = y as f32 - bg_oy;
            let mut v = 122.0
                + 42.0 * (bx * 0.085).sin()
                + 34.0 * (by * 0.105).cos()
                + 22.0 * ((bx + by) * 0.055).sin()
                + 16.0 * ((bx - by * 1.3) * 0.14).cos();

            // Subtle grid bars give crisp motion cues.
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

/// Runs FFmpeg `minterpolate=mi_mode=mci` on a 2-frame raw gray8 sequence to produce
/// an interpolated midpoint frame at `t = 0.5`. Returns `None` if FFmpeg is unavailable
/// or fails.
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
    // Frame 0 = prev, Frame 1 = interpolated midpoint.
    Some(out[frame_bytes..frame_bytes * 2].to_vec())
}

fn bench_resolution(label: &str, width: usize, height: usize, iters: usize, cfg: MciConfig) -> f64 {
    let prev = render_scene(width, height, 0.0, 0.0, Some((width as f32 * 0.42, height as f32 * 0.5, 36.0)));
    let curr = render_scene(width, height, 8.0, 4.0, Some((width as f32 * 0.42 + 12.0, height as f32 * 0.5 - 4.0, 36.0)));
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
    println!("bench {label} ({width}x{height}): {fps:.2} FPS ({:.2} ms/frame)", elapsed * 1000.0 / iters as f64);
    fps
}

fn main() {
    println!("optflowrs differential harness v{VERSION} (map node: {MAP_ID})");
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

    // Sequence 1: Global panning (320x180) with ground truth at t=0.5.
    let (w, h) = (320, 180);
    let pan_prev = render_scene(w, h, 0.0, 0.0, None);
    let pan_gt = render_scene(w, h, 4.0, 2.0, None);
    let pan_curr = render_scene(w, h, 8.0, 4.0, None);

    let p = PlaneU8::new(&pan_prev, w, h, w).unwrap();
    let g = PlaneU8::new(&pan_gt, w, h, w).unwrap();
    let c = PlaneU8::new(&pan_curr, w, h, w).unwrap();
    let mut ctx = OptflowContext::new();
    let mut blend = vec![0u8; w * h];
    let mut mci = vec![0u8; w * h];

    linear_blend_u8(p, c, 0.5, &mut blend, w);
    let pan_stats = ctx.interpolate_u8(p, c, 0.5, cfg, &mut mci, w).unwrap();
    let pan_psnr_blend = psnr_u8(PlaneU8::new(&blend, w, h, w).unwrap(), g);
    let pan_psnr_mci = psnr_u8(PlaneU8::new(&mci, w, h, w).unwrap(), g);
    println!(
        "[pan 320x180] linear_blend={pan_psnr_blend:.2} dB | optflowrs_mci={pan_psnr_mci:.2} dB | gain=+{:.2} dB | occluded={:.1}%",
        pan_psnr_mci - pan_psnr_blend,
        pan_stats.occluded_ratio * 100.0
    );

    if let Some(ff) = ffmpeg_minterpolate_midpoint(&pan_prev, &pan_curr, w, h) {
        let ff_psnr = psnr_u8(PlaneU8::new(&ff, w, h, w).unwrap(), g);
        println!("[pan 320x180] ffmpeg_minterpolate={ff_psnr:.2} dB | delta_vs_ff={:+.2} dB", pan_psnr_mci - ff_psnr);
    } else {
        println!("[pan 320x180] ffmpeg_minterpolate=unavailable");
    }

    // Sequence 2: Moving foreground object over panning textured background (occlusion test).
    let (ow, oh) = (320, 180);
    let obj_prev = render_scene(ow, oh, 0.0, 0.0, Some((130.0, 90.0, 28.0)));
    let obj_gt = render_scene(ow, oh, 2.0, 0.0, Some((136.0, 90.0, 28.0)));
    let obj_curr = render_scene(ow, oh, 4.0, 0.0, Some((142.0, 90.0, 28.0)));

    let op = PlaneU8::new(&obj_prev, ow, oh, ow).unwrap();
    let og = PlaneU8::new(&obj_gt, ow, oh, ow).unwrap();
    let oc = PlaneU8::new(&obj_curr, ow, oh, ow).unwrap();
    let mut obj_blend = vec![0u8; ow * oh];
    let mut obj_mci = vec![0u8; ow * oh];
    linear_blend_u8(op, oc, 0.5, &mut obj_blend, ow);
    let obj_stats = ctx.interpolate_u8(op, oc, 0.5, cfg, &mut obj_mci, ow).unwrap();
    let obj_psnr_blend = psnr_u8(PlaneU8::new(&obj_blend, ow, oh, ow).unwrap(), og);
    let obj_psnr_mci = psnr_u8(PlaneU8::new(&obj_mci, ow, oh, ow).unwrap(), og);
    println!(
        "[obj 320x180] linear_blend={obj_psnr_blend:.2} dB | optflowrs_mci={obj_psnr_mci:.2} dB | gain=+{:.2} dB | occluded={:.1}%",
        obj_psnr_mci - obj_psnr_blend,
        obj_stats.occluded_ratio * 100.0
    );

    if let Some(ff) = ffmpeg_minterpolate_midpoint(&obj_prev, &obj_curr, ow, oh) {
        let ff_psnr = psnr_u8(PlaneU8::new(&ff, ow, oh, ow).unwrap(), og);
        println!("[obj 320x180] ffmpeg_minterpolate={ff_psnr:.2} dB | delta_vs_ff={:+.2} dB", obj_psnr_mci - ff_psnr);
    }

    // Sequence 3: Scene-change detection (smooth pan vs hard cut).
    let cut = render_cut_scene(w, h);
    let smooth_scd = compute_scene_score(p, c, ScdConfig::default()).unwrap();
    let cut_scd = compute_scene_score(p, PlaneU8::new(&cut, w, h, w).unwrap(), ScdConfig::default()).unwrap();
    println!(
        "\n[scd] smooth_pan score={:.3} (cut={}) | hard_cut score={:.3} (cut={})",
        smooth_scd.score, smooth_scd.is_scene_change, cut_scd.score, cut_scd.is_scene_change
    );

    let mut cut_out = vec![0u8; w * h];
    let cut_stats = ctx
        .interpolate_u8(p, PlaneU8::new(&cut, w, h, w).unwrap(), 0.25, cfg, &mut cut_out, w)
        .unwrap();
    println!(
        "[scd] fallback_triggered={} | exact_prev_match={}",
        cut_stats.used_scd_fallback,
        cut_out == pan_prev
    );

    // Throughput benchmarks at 360p and 720p.
    println!();
    let _ = bench_resolution("360p", 640, 360, 12, cfg);
    let _ = bench_resolution("720p", 1280, 720, 4, cfg);

    assert!(pan_psnr_mci > pan_psnr_blend + 5.0, "expected strong pan PSNR gain");
    assert!(obj_psnr_mci > obj_psnr_blend + 5.0, "expected strong moving-object PSNR gain");
    assert!(!smooth_scd.is_scene_change, "false positive SCD on smooth pan");
    assert!(cut_scd.is_scene_change, "missed SCD on hard cut");
    assert!(cut_stats.used_scd_fallback && cut_out == pan_prev, "SCD fallback must prevent ghosting");
    println!("\nALL DIFFERENTIAL CHECKS PASSED.");
}
