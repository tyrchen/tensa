//! Cross-backend (Metal / CUDA) GPU harness helpers for `tensa-wan` integration tests.

#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{Backend, SharedBuffer};
use tensa_wan::core::{ActiveBackend, WanGpu, WanIm2Col3dParams};

pub fn open_gpu() -> Result<(Arc<ActiveBackend>, WanGpu), Box<dyn std::error::Error>> {
    let backend = Arc::new(ActiveBackend::open()?);
    let gpu = WanGpu::from_shared(Arc::clone(&backend))?;
    Ok((backend, gpu))
}

pub fn assert_vram_reclaimed(
    backend: &ActiveBackend,
    before: usize,
    max_slack_bytes: usize,
    label: &str,
) {
    let after = backend.current_allocated_bytes();
    assert!(
        after <= before + max_slack_bytes,
        "{label} GPU memory leaked: before={before}, after={after}"
    );
}

/// Runs a causal 3x3x3 3D convolution via `im2col_3d_bf16 + linear_bf16` and reads back FP32.
pub fn run_causal_im2col_conv3d_bf16(
    gpu: &WanGpu,
    inp: &[f32],
    cache: Option<(&[f32], usize)>,
    w_buf: &SharedBuffer<ActiveBackend>,
    b_buf: &SharedBuffer<ActiveBackend>,
    c_in: usize,
    c_out: usize,
    t_len: usize,
    h: usize,
    w: usize,
    use_fast_gemm: bool,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let rows = t_len * h * w;
    let k_total = 27 * c_in;
    let x_buf = gpu.buffer_from_f32_as_bf16(inp)?;
    let cache_buf = match cache {
        Some((c, _)) => Some(gpu.buffer_from_f32_as_bf16(c)?),
        None => None,
    };
    let cache_t = cache.map_or(0, |(_, ct)| ct);
    let cols = gpu.alloc_buffer(rows * k_total * 2)?;
    let out = gpu.alloc_buffer(rows * c_out * 2)?;
    let params = WanIm2Col3dParams {
        c_in: c_in as u32,
        t_in: t_len as u32,
        h_in: h as u32,
        w_in: w as u32,
        h_out: h as u32,
        w_out: w as u32,
        t_out_start: 0,
        h_out_start: 0,
        strip_rows: rows as u32,
        kt: 3,
        kh: 3,
        kw: 3,
        st: 1,
        sh: 1,
        sw: 1,
        pad_t_left: 2,
        pad_h_top: 1,
        pad_w_left: 1,
        cache_t: cache_t as u32,
    };
    let batch = gpu.begin_batch()?;
    gpu.im2col_3d_bf16(
        &batch,
        x_buf.as_slice(),
        cache_buf.as_ref(),
        cols.as_slice(),
        params,
    )?;
    gpu.ops().linear_bf16(
        &batch,
        cols.as_slice(),
        w_buf,
        Some(b_buf),
        out.as_slice(),
        rows,
        k_total,
        c_out,
        use_fast_gemm,
    )?;
    batch.commit_and_wait()?;
    Ok(gpu.read_bf16_as_f32(&out, rows * c_out)?)
}
