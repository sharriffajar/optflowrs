//! Zero-dependency `wasm32-unknown-unknown` studio module for `optflowrs`.

use std::sync::Mutex;

use optflowrs_core::{
    linear_blend_u8, psnr_u8, CostMetric, MciConfig, MciMode, MeConfig, OptflowContext, PlaneU8,
    ScdConfig,
};

const WIDTH: usize = 320;
const HEIGHT: usize = 180;
const BLOCK_SIZE: usize = 8;
const MV_COLS: usize = WIDTH / BLOCK_SIZE;
const MV_ROWS: usize = HEIGHT / BLOCK_SIZE;

struct StudioState {
    prev: Vec<u8>,
    curr: Vec<u8>,
    mci_luma: Vec<u8>,
    blend_luma: Vec<u8>,
    gt_luma: Vec<u8>,
    rgba: Vec<u8>,
    /// Packed motion vectors: `[dx, dy]` per block as `i16`.
    mvs: Vec<i16>,
    ctx: OptflowContext,
    mci_psnr: f32,
    blend_psnr: f32,
    scene_score: f32,
    occluded_ratio: f32,
}

impl StudioState {
    fn new() -> Self {
        let prev = render_demo_frame(0.0);
        let curr = render_demo_frame(1.0);
        Self {
            prev,
            curr,
            mci_luma: vec![0u8; WIDTH * HEIGHT],
            blend_luma: vec![0u8; WIDTH * HEIGHT],
            gt_luma: vec![0u8; WIDTH * HEIGHT],
            rgba: vec![255u8; WIDTH * HEIGHT * 4],
            mvs: vec![0i16; MV_COLS * MV_ROWS * 2],
            ctx: OptflowContext::new(),
            mci_psnr: 0.0,
            blend_psnr: 0.0,
            scene_score: 0.0,
            occluded_ratio: 0.0,
        }
    }

    fn render(&mut self, phase_t: f32, mode: i32) {
        let t = phase_t.clamp(0.0, 1.0);
        self.gt_luma = render_demo_frame(t);

        let p = PlaneU8::new(&self.prev, WIDTH, HEIGHT, WIDTH).unwrap();
        let c = PlaneU8::new(&self.curr, WIDTH, HEIGHT, WIDTH).unwrap();
        let g = PlaneU8::new(&self.gt_luma, WIDTH, HEIGHT, WIDTH).unwrap();

        linear_blend_u8(p, c, t, &mut self.blend_luma, WIDTH);

        let cfg = MciConfig {
            me: MeConfig {
                block_size: BLOCK_SIZE,
                pyramid_levels: 3,
                search_radius: 4,
                diamond_iters: 8,
                cost_metric: CostMetric::Sad,
            },
            scd: ScdConfig::default(),
            mode: if mode == 1 {
                MciMode::LinearBlend
            } else {
                MciMode::Mci
            },
            ..MciConfig::default()
        };

        if let Ok(stats) = self
            .ctx
            .interpolate_u8(p, c, t, cfg, &mut self.mci_luma, WIDTH)
        {
            self.scene_score = stats.scd.score;
            self.occluded_ratio = stats.occluded_ratio;
        }

        // Pack latest forward MVs when MCI ran (keep updated if empty).
        let field = self.ctx.last_forward_field();
        if field.cols == MV_COLS && field.rows == MV_ROWS {
            for (i, mv) in field.vectors.iter().enumerate() {
                self.mvs[i * 2] = mv.dx;
                self.mvs[i * 2 + 1] = mv.dy;
            }
        }

        let m_plane = PlaneU8::new(&self.mci_luma, WIDTH, HEIGHT, WIDTH).unwrap();
        let b_plane = PlaneU8::new(&self.blend_luma, WIDTH, HEIGHT, WIDTH).unwrap();
        self.mci_psnr = psnr_u8(m_plane, g).min(99.9) as f32;
        self.blend_psnr = psnr_u8(b_plane, g).min(99.9) as f32;

        // Write grayscale RGBA frame with subtle cool obsidian tint.
        let src = if mode == 1 {
            &self.blend_luma
        } else {
            &self.mci_luma
        };
        for (i, &y) in src.iter().enumerate() {
            let o = i * 4;
            let r = (y as f32 * 0.94) as u8;
            let g_ch = (y as f32 * 0.99) as u8;
            let b = (y as f32 * 1.04).min(255.0) as u8;
            self.rgba[o] = r;
            self.rgba[o + 1] = g_ch;
            self.rgba[o + 2] = b;
            self.rgba[o + 3] = 255;
        }
    }
}

fn render_demo_frame(t: f32) -> Vec<u8> {
    let mut out = vec![0u8; WIDTH * HEIGHT];
    let bg_ox = 8.0 * t;
    let bg_oy = 4.0 * t;
    let cx = 128.0 + 20.0 * t;
    let cy = 90.0 - 8.0 * t;
    let r = 28.0_f32;

    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let bx = x as f32 - bg_ox;
            let by = y as f32 - bg_oy;
            let mut v = 112.0
                + 40.0 * (bx * 0.085).sin()
                + 32.0 * (by * 0.105).cos()
                + 20.0 * ((bx + by) * 0.055).sin();

            let gx = (bx.rem_euclid(40.0) - 20.0).abs();
            let gy = (by.rem_euclid(40.0) - 20.0).abs();
            if gx < 1.3 || gy < 1.3 {
                v += 34.0;
            }

            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let d2 = dx * dx + dy * dy;
            if d2 <= r * r {
                v = 212.0 + 26.0 * (d2.sqrt() * 0.38).cos() - 28.0 * (dx / r).abs();
            }
            out[y * WIDTH + x] = v.clamp(0.0, 255.0) as u8;
        }
    }
    out
}

static STATE: Mutex<Option<StudioState>> = Mutex::new(None);

fn with_state<R>(f: impl FnOnce(&mut StudioState) -> R) -> R {
    let mut guard = STATE.lock().unwrap();
    let state = guard.get_or_insert_with(StudioState::new);
    f(state)
}

#[no_mangle]
pub extern "C" fn wasm_width() -> usize {
    WIDTH
}

#[no_mangle]
pub extern "C" fn wasm_height() -> usize {
    HEIGHT
}

#[no_mangle]
pub extern "C" fn wasm_mv_cols() -> usize {
    MV_COLS
}

#[no_mangle]
pub extern "C" fn wasm_mv_rows() -> usize {
    MV_ROWS
}

#[no_mangle]
pub extern "C" fn wasm_block_size() -> usize {
    BLOCK_SIZE
}

#[no_mangle]
pub extern "C" fn wasm_render(phase_t: f32, mode: i32) {
    with_state(|s| s.render(phase_t, mode));
}

#[no_mangle]
pub extern "C" fn wasm_rgba_ptr() -> *const u8 {
    with_state(|s| s.rgba.as_ptr())
}

#[no_mangle]
pub extern "C" fn wasm_mv_ptr() -> *const i16 {
    with_state(|s| s.mvs.as_ptr())
}

#[no_mangle]
pub extern "C" fn wasm_mci_psnr() -> f32 {
    with_state(|s| s.mci_psnr)
}

#[no_mangle]
pub extern "C" fn wasm_blend_psnr() -> f32 {
    with_state(|s| s.blend_psnr)
}

#[no_mangle]
pub extern "C" fn wasm_scene_score() -> f32 {
    with_state(|s| s.scene_score)
}

#[no_mangle]
pub extern "C" fn wasm_occluded_ratio() -> f32 {
    with_state(|s| s.occluded_ratio)
}
