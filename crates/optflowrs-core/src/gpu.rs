//! GPU-ready compute dispatch descriptors for future `wgpu` shader execution.

/// Target compute backend for optical flow execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBackend {
    /// Pure-Rust CPU reference implementation.
    Cpu,
    /// Future `wgpu` compute shader backend.
    Wgpu,
}

/// 3D compute workgroup size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeWorkgroupSize {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl ComputeWorkgroupSize {
    /// Computes dispatch counts covering `(width, height)` threads.
    #[inline]
    pub const fn dispatch_2d(self, width: u32, height: u32) -> [u32; 3] {
        [width.div_ceil(self.x), height.div_ceil(self.y), 1]
    }
}

/// Descriptor for a single pyramid downsample compute stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyramidStageDesc {
    pub level: u32,
    pub src_width: u32,
    pub src_height: u32,
    pub dst_width: u32,
    pub dst_height: u32,
    pub workgroups: [u32; 3],
}

/// Descriptor for a hierarchical motion estimation compute dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MotionEstDispatchDesc {
    pub level: u32,
    pub block_size: u32,
    pub cols: u32,
    pub rows: u32,
    pub search_radius: u32,
    pub use_satd: bool,
    pub workgroups: [u32; 3],
}

/// Descriptor for a bidirectional MCI compute dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MciDispatchDesc {
    pub width: u32,
    pub height: u32,
    pub block_size: u32,
    pub phase_t: f32,
    pub occlusion_threshold: u32,
    pub workgroups: [u32; 3],
}

/// Complete GPU-ready dispatch plan derived from frame geometry and configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct OptflowDispatchPlan {
    pub backend: GpuBackend,
    pub pyramid_stages: Vec<PyramidStageDesc>,
    pub motion_stages: Vec<MotionEstDispatchDesc>,
    pub mci_stage: MciDispatchDesc,
}

/// Builds a `wgpu`-ready dispatch plan for the given dimensions and parameters.
#[allow(clippy::too_many_arguments)]
pub fn plan_dispatch(
    width: usize,
    height: usize,
    block_size: usize,
    pyramid_levels: usize,
    search_radius: usize,
    use_satd: bool,
    phase_t: f32,
    occlusion_threshold: u32,
) -> OptflowDispatchPlan {
    let wg_px = ComputeWorkgroupSize { x: 16, y: 16, z: 1 };
    let wg_blk = ComputeWorkgroupSize { x: 8, y: 8, z: 1 };

    let mut dims = vec![(width as u32, height as u32)];
    for _ in 1..pyramid_levels.max(1) {
        let (pw, ph) = *dims.last().unwrap();
        let nw = pw.div_ceil(2);
        let nh = ph.div_ceil(2);
        if nw < 8 || nh < 8 {
            break;
        }
        dims.push((nw, nh));
    }

    let mut pyramid_stages = Vec::with_capacity(dims.len().saturating_sub(1));
    for i in 1..dims.len() {
        let (sw, sh) = dims[i - 1];
        let (dw, dh) = dims[i];
        pyramid_stages.push(PyramidStageDesc {
            level: i as u32,
            src_width: sw,
            src_height: sh,
            dst_width: dw,
            dst_height: dh,
            workgroups: wg_px.dispatch_2d(dw, dh),
        });
    }

    let bs = block_size.max(4) as u32;
    let mut motion_stages = Vec::with_capacity(dims.len());
    for (lvl, &(lw, lh)) in dims.iter().enumerate().rev() {
        let cols = lw.div_ceil(bs);
        let rows = lh.div_ceil(bs);
        motion_stages.push(MotionEstDispatchDesc {
            level: lvl as u32,
            block_size: bs,
            cols,
            rows,
            search_radius: search_radius as u32,
            use_satd,
            workgroups: wg_blk.dispatch_2d(cols, rows),
        });
    }

    let mci_stage = MciDispatchDesc {
        width: width as u32,
        height: height as u32,
        block_size: bs,
        phase_t: phase_t.clamp(0.0, 1.0),
        occlusion_threshold,
        workgroups: wg_px.dispatch_2d(width as u32, height as u32),
    };

    OptflowDispatchPlan {
        backend: GpuBackend::Cpu,
        pyramid_stages,
        motion_stages,
        mci_stage,
    }
}
