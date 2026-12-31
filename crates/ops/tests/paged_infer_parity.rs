//! Numerical parity & safety tests for `SharedPagedInferOps` across CPU and Apple Metal
//! (`clade:RFC-172`, `clade:DES-581`).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_cpu::CpuContext;
use tensa_ops::{
    ArgmaxRowsParams, GatherRowsParams, GumbelMaxRowsParams, PAGED_KV_BLOCK_SIZE,
    PAGED_SCATTER_SKIP_SLOT, PagedGqaDecodeParams, PagedInferBackend, PagedKvScatterParams,
    recommended_argmax_blocks,
};

fn det_val(idx: usize) -> f32 {
    let x = ((idx.wrapping_mul(2_654_435_761) ^ (idx >> 5)) & 0xFFFF) as f32 / 65535.0;
    (x - 0.5) * 2.0
}

fn bf16_vec(len: usize, seed_off: usize) -> Vec<bf16> {
    (0..len)
        .map(|i| bf16::from_f32(det_val(i + seed_off)))
        .collect()
}

fn read_bf16<B: Backend>(buf: &B::Buffer, len: usize) -> Vec<f32> {
    let bytes = buf.as_bytes().expect("host readable");
    bytes[..len * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_le_bytes(b).to_f32())
        .collect()
}

fn read_u32<B: Backend>(buf: &B::Buffer, len: usize) -> Vec<u32> {
    let bytes = buf.as_bytes().expect("host readable");
    bytes[..len * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect()
}

fn run_paged_gqa_bf16_case<B: PagedInferBackend>(
    dev: &Arc<B>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let ops = dev.load_paged_infer_ops().expect("load paged ops");
    let num_blocks = 8_usize;
    let bs = PAGED_KV_BLOCK_SIZE;
    let pool_elems = num_blocks * n_kv_heads * bs * head_dim;

    // Populate 3 sequences with non-contiguous block mappings & varying lengths:
    // seq 0: len=21 -> blocks [5, 2]
    // seq 1: len=16 -> blocks [7]
    // seq 2: len=0  (padded CUDA Graph dummy slot -> must output exact zeros!)
    let total_kv_toks = 21 + 16 + 1; // +1 dummy token with PAGED_SCATTER_SKIP_SLOT
    let k_src_host = bf16_vec(total_kv_toks * n_kv_heads * head_dim, 100);
    let v_src_host = bf16_vec(total_kv_toks * n_kv_heads * head_dim, 9_000);
    let mut slot_mapping = Vec::with_capacity(total_kv_toks);
    for t in 0..21_u32 {
        let blk = if t < 16 { 5 } else { 2 };
        slot_mapping.push(blk * (bs as u32) + (t % (bs as u32)));
    }
    for t in 0..16_u32 {
        slot_mapping.push(7 * (bs as u32) + t);
    }
    slot_mapping.push(PAGED_SCATTER_SKIP_SLOT);

    let k_src = dev.device_buffer_from_slice(&k_src_host).expect("k_src");
    let v_src = dev.device_buffer_from_slice(&v_src_host).expect("v_src");
    let slot_buf = dev.device_buffer_from_slice(&slot_mapping).expect("slots");
    let k_pool = dev
        .device_buffer_from_slice(&vec![bf16::from_f32(f32::NAN); pool_elems])
        .expect("k_pool");
    let v_pool = dev
        .device_buffer_from_slice(&vec![bf16::from_f32(f32::NAN); pool_elems])
        .expect("v_pool");

    let q_host = bf16_vec(4 * n_heads * head_dim, 40_000);
    let q_buf = dev.device_buffer_from_slice(&q_host).expect("q");
    let max_blocks_per_seq = 4_usize;
    let block_tables_host: Vec<u32> = vec![
        5, 2, 0, 0, // seq 0
        7, 0, 0, 0, // seq 1
        0, 0, 0, 0, // seq 2 (unused / kv_len = 0)
    ];
    let block_tables = dev
        .device_buffer_from_slice(&block_tables_host)
        .expect("btab");
    // 4 queries: seq 0 at kv_len=21, seq 0 at kv_len=9 (prefix chunk), seq 1 at kv_len=16, seq 2
    // dummy
    let q_seq_idx = dev
        .device_buffer_from_slice(&[0_u32, 0, 1, 2])
        .expect("q_seq_idx");
    let q_kv_len = dev
        .device_buffer_from_slice(&[21_u32, 9, 16, 0])
        .expect("q_kv_len");
    let out = dev
        .alloc_buffer(4 * n_heads * head_dim * 2, Placement::Host)
        .expect("out");

    let mut batch = dev.begin_batch().expect("begin");
    ops.paged_kv_scatter_bf16(
        &mut batch,
        k_src.view(),
        v_src.view(),
        slot_buf.view(),
        k_pool.view(),
        v_pool.view(),
        PagedKvScatterParams {
            num_tokens: total_kv_toks as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            block_size: bs as u32,
        },
    )
    .expect("scatter");
    batch.barrier().expect("barrier");
    ops.paged_gqa_decode_bf16(
        &mut batch,
        q_buf.view(),
        k_pool.view(),
        v_pool.view(),
        block_tables.view(),
        q_seq_idx.view(),
        q_kv_len.view(),
        out.view(),
        PagedGqaDecodeParams {
            num_queries: 4,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            max_blocks_per_seq: max_blocks_per_seq as u32,
            block_size: bs as u32,
            scale: (head_dim as f32).sqrt().recip(),
            _pad: 0,
        },
    )
    .expect("decode");
    batch.commit_and_wait().expect("commit");

    let res = read_bf16::<B>(&out, 4 * n_heads * head_dim);
    // Query 3 (kv_len=0) MUST be exact zero despite NaN-poisoned unallocated blocks!
    let q3_off = 3 * n_heads * head_dim;
    for &v in &res[q3_off..] {
        assert_eq!(v, 0.0, "padded kv_len=0 query must output exact zero");
    }
    // Queries 0..3 must have zero NaNs/Infs.
    for &v in &res[..q3_off] {
        assert!(v.is_finite(), "non-finite attention output {v}");
    }
    res
}

fn run_paged_gqa_fp8_case<B: PagedInferBackend>(
    dev: &Arc<B>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let ops = dev.load_paged_infer_ops().expect("load paged ops");
    let num_blocks = 8_usize;
    let bs = PAGED_KV_BLOCK_SIZE;
    let pool_bytes = num_blocks * n_kv_heads * bs * head_dim;
    let scale_elems = num_blocks * n_kv_heads * bs;

    let total_kv_toks = 21 + 16;
    let k_src_host = bf16_vec(total_kv_toks * n_kv_heads * head_dim, 100);
    let v_src_host = bf16_vec(total_kv_toks * n_kv_heads * head_dim, 9_000);
    let mut slot_mapping = Vec::with_capacity(total_kv_toks);
    for t in 0..21_u32 {
        let blk = if t < 16 { 5 } else { 2 };
        slot_mapping.push(blk * (bs as u32) + (t % (bs as u32)));
    }
    for t in 0..16_u32 {
        slot_mapping.push(7 * (bs as u32) + t);
    }

    let k_src = dev.device_buffer_from_slice(&k_src_host).expect("k_src");
    let v_src = dev.device_buffer_from_slice(&v_src_host).expect("v_src");
    let slot_buf = dev.device_buffer_from_slice(&slot_mapping).expect("slots");
    let k_pool = dev.alloc_buffer(pool_bytes, Placement::Device).expect("kp");
    let v_pool = dev.alloc_buffer(pool_bytes, Placement::Device).expect("vp");
    let k_scales = dev
        .alloc_buffer(scale_elems * 4, Placement::Device)
        .expect("ks");
    let v_scales = dev
        .alloc_buffer(scale_elems * 4, Placement::Device)
        .expect("vs");

    let q_host = bf16_vec(4 * n_heads * head_dim, 40_000);
    let q_buf = dev.device_buffer_from_slice(&q_host).expect("q");
    let block_tables = dev
        .device_buffer_from_slice(&[5_u32, 2, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0])
        .expect("btab");
    let q_seq_idx = dev
        .device_buffer_from_slice(&[0_u32, 0, 1, 2])
        .expect("q_seq_idx");
    let q_kv_len = dev
        .device_buffer_from_slice(&[21_u32, 9, 16, 0])
        .expect("q_kv_len");
    let out = dev
        .alloc_buffer(4 * n_heads * head_dim * 2, Placement::Host)
        .expect("out");

    let mut batch = dev.begin_batch().expect("begin");
    ops.paged_kv_scatter_fp8(
        &mut batch,
        k_src.view(),
        v_src.view(),
        slot_buf.view(),
        k_pool.view(),
        v_pool.view(),
        k_scales.view(),
        v_scales.view(),
        PagedKvScatterParams {
            num_tokens: total_kv_toks as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            block_size: bs as u32,
        },
    )
    .expect("scatter fp8");
    batch.barrier().expect("barrier");
    ops.paged_gqa_decode_fp8(
        &mut batch,
        q_buf.view(),
        k_pool.view(),
        v_pool.view(),
        k_scales.view(),
        v_scales.view(),
        block_tables.view(),
        q_seq_idx.view(),
        q_kv_len.view(),
        out.view(),
        PagedGqaDecodeParams {
            num_queries: 4,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            max_blocks_per_seq: 4,
            block_size: bs as u32,
            scale: (head_dim as f32).sqrt().recip(),
            _pad: 0,
        },
    )
    .expect("decode fp8");
    batch.commit_and_wait().expect("commit");
    read_bf16::<B>(&out, 4 * n_heads * head_dim)
}

fn run_gather_argmax_gumbel<B: PagedInferBackend>(dev: &Arc<B>) -> (Vec<f32>, Vec<u32>, Vec<u32>) {
    let ops = dev.load_paged_infer_ops().expect("load paged ops");
    // 1. Gather rows
    let src_host = bf16_vec(10 * 32, 777);
    let src = dev.device_buffer_from_slice(&src_host).expect("src");
    let idxs = dev.device_buffer_from_slice(&[7_u32, 0, 9]).expect("idxs");
    let dst = dev.alloc_buffer(3 * 32 * 2, Placement::Host).expect("dst");

    // 2. Argmax with tie-breaking (row 1 has duplicate max at 100 and 500 -> must pick 100!)
    let rows = 3_usize;
    let vocab = 4099_usize;
    let mut logits_host = vec![bf16::from_f32(-3.0); rows * vocab];
    logits_host[1234] = bf16::from_f32(5.5);
    logits_host[vocab + 100] = bf16::from_f32(4.0);
    logits_host[vocab + 500] = bf16::from_f32(4.0);
    logits_host[2 * vocab + 4098] = bf16::from_f32(9.25);

    let logits = dev.device_buffer_from_slice(&logits_host).expect("logits");
    let nb = recommended_argmax_blocks(vocab);
    let p_vals = dev
        .alloc_buffer(rows * (nb as usize) * 4, Placement::Device)
        .expect("pv");
    let p_idxs = dev
        .alloc_buffer(rows * (nb as usize) * 4, Placement::Device)
        .expect("pi");
    let argmax_out = dev.alloc_buffer(rows * 4, Placement::Host).expect("am");
    let gumbel_out = dev.alloc_buffer(rows * 4, Placement::Host).expect("gm");

    let am_p = ArgmaxRowsParams {
        rows: rows as u32,
        vocab_size: vocab as u32,
        num_blocks: nb,
        softcap: 30.0,
    };
    let gm_p = GumbelMaxRowsParams {
        rows: rows as u32,
        vocab_size: vocab as u32,
        num_blocks: nb,
        inv_temp: 1.0 / 0.8,
        softcap: 30.0,
        seed_lo: 0x1234_5678,
        seed_hi: 0x9ABC_DEF0,
        step: 7,
    };

    let mut batch = dev.begin_batch().expect("begin");
    ops.gather_rows_bf16(
        &mut batch,
        src.view(),
        idxs.view(),
        dst.view(),
        GatherRowsParams {
            out_rows: 3,
            cols: 32,
            total_rows: 10,
            _pad: 0,
        },
    )
    .expect("gather");
    ops.argmax_rows_stage1_bf16(
        &mut batch,
        logits.view(),
        p_vals.view(),
        p_idxs.view(),
        am_p,
    )
    .expect("am1");
    batch.barrier().expect("b1");
    ops.argmax_rows_stage2_f32(
        &mut batch,
        p_vals.view(),
        p_idxs.view(),
        argmax_out.view(),
        am_p,
    )
    .expect("am2");
    batch.barrier().expect("b2");
    ops.gumbel_max_rows_stage1_bf16(
        &mut batch,
        logits.view(),
        p_vals.view(),
        p_idxs.view(),
        gm_p,
    )
    .expect("gm1");
    batch.barrier().expect("b3");
    ops.argmax_rows_stage2_f32(
        &mut batch,
        p_vals.view(),
        p_idxs.view(),
        gumbel_out.view(),
        am_p,
    )
    .expect("gm2");
    batch.commit_and_wait().expect("commit");

    let gathered = read_bf16::<B>(&dst, 3 * 32);
    let am = read_u32::<B>(&argmax_out, rows);
    let gm = read_u32::<B>(&gumbel_out, rows);
    assert_eq!(am, vec![1234, 100, 4098]);
    for &id in &gm {
        assert!((id as usize) < vocab);
    }
    (gathered, am, gm)
}

#[test]
fn test_should_execute_paged_infer_ops_on_cpu_across_head_dims_and_fp8() {
    let cpu = Arc::new(CpuContext::new());
    for hd in [64_usize, 128, 256] {
        let bf = run_paged_gqa_bf16_case(&cpu, 8, 2, hd);
        let fp8 = run_paged_gqa_fp8_case(&cpu, 8, 2, hd);
        let max_err = bf
            .iter()
            .zip(&fp8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 0.08,
            "FP8 vs BF16 paged GQA max error too high for head_dim={hd}: {max_err}"
        );
    }
    let _ = run_gather_argmax_gumbel(&cpu);
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_cpu_and_metal_paged_infer_ops_across_head_dims() {
    let cpu = Arc::new(CpuContext::new());
    let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));

    for hd in [64_usize, 128, 256] {
        let ref_bf = run_paged_gqa_bf16_case(&cpu, 8, 2, hd);
        let got_bf = run_paged_gqa_bf16_case(&metal, 8, 2, hd);
        let max_err = ref_bf
            .iter()
            .zip(&got_bf)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 2e-2,
            "Metal vs CPU paged_gqa_decode_bf16 mismatch for head_dim={hd}: {max_err}"
        );

        let ref_fp8 = run_paged_gqa_fp8_case(&cpu, 8, 2, hd);
        let got_fp8 = run_paged_gqa_fp8_case(&metal, 8, 2, hd);
        let max_fp8_err = ref_fp8
            .iter()
            .zip(&got_fp8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_fp8_err < 2e-2,
            "Metal vs CPU paged_gqa_decode_fp8 mismatch for head_dim={hd}: {max_fp8_err}"
        );
    }

    let (cg, cam, cgm) = run_gather_argmax_gumbel(&cpu);
    let (mg, mam, mgm) = run_gather_argmax_gumbel(&metal);
    assert_eq!(cg, mg);
    assert_eq!(cam, mam);
    assert_eq!(
        cgm, mgm,
        "Philox Gumbel-Max must match CPU <-> Metal bit-for-bit!"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_match_cuda_paged_prefill_fa2_and_fused_qkv_norm_rope_scatter() {
    use tensa_ops::{PagedGqaPrefillParams, PagedQkvNormRopeScatterParams, TrainBackend};

    let Ok(cuda) = tensa_cuda::CudaContext::with_ordinal(0) else {
        return;
    };
    let cuda = Arc::new(cuda);
    let paged_ops = cuda.load_paged_infer_ops().expect("load cuda paged ops");
    let train_ops = cuda.load_train_ops().expect("load cuda train ops");
    let bs = PAGED_KV_BLOCK_SIZE;

    // 1. Verify fused `paged_qkv_norm_rope_scatter_bf16` vs unfused rmsnorm + rope + scatter across
    //    head_dim = 64, 128, 256, with/without QK-norm, with/without write_k_rot, and with a padded
    //    `PAGED_SCATTER_SKIP_SLOT` row.
    for &(hd, has_qn, has_kn, write_k_rot) in &[
        (128_usize, true, true, false),
        (128, true, true, true),
        (128, false, false, true),
        (64, true, false, true),
        (256, true, true, false),
    ] {
        let num_tokens = 5_usize;
        let n_heads = 8_usize;
        let n_kv_heads = 2_usize;
        let num_blocks = 4_usize;
        let max_pos = 64_usize;
        let half_d = hd / 2;
        let eps = 1e-6_f32;

        let q_raw_h = bf16_vec(num_tokens * n_heads * hd, 11);
        let k_raw_h = bf16_vec(num_tokens * n_kv_heads * hd, 2001);
        let v_src_h = bf16_vec(num_tokens * n_kv_heads * hd, 4001);
        let qn_w_h: Vec<bf16> = (0..hd)
            .map(|i| bf16::from_f32(0.8 + 0.4 * det_val(i + 700)))
            .collect();
        let kn_w_h: Vec<bf16> = (0..hd)
            .map(|i| bf16::from_f32(0.9 + 0.3 * det_val(i + 900)))
            .collect();
        let pos_ids_h: Vec<u32> = vec![0, 3, 17, 42, 0];
        let slot_map_h: Vec<u32> = vec![
            2 * (bs as u32) + 1,
            7,
            3 * (bs as u32) + 15,
            bs as u32,
            PAGED_SCATTER_SKIP_SLOT,
        ];
        let mut cos_h = vec![0.0_f32; max_pos * half_d];
        let mut sin_h = vec![0.0_f32; max_pos * half_d];
        for pos in 0..max_pos {
            for i in 0..half_d {
                let freq = 10_000.0_f32.powf(-2.0 * (i as f32) / (hd as f32));
                let ang = (pos as f32) * freq;
                cos_h[pos * half_d + i] = ang.cos();
                sin_h[pos * half_d + i] = ang.sin();
            }
        }

        let q_raw = cuda.device_buffer_from_slice(&q_raw_h).expect("q_raw");
        let k_raw = cuda.device_buffer_from_slice(&k_raw_h).expect("k_raw");
        let v_src = cuda.device_buffer_from_slice(&v_src_h).expect("v_src");
        let qn_w = cuda.device_buffer_from_slice(&qn_w_h).expect("qn_w");
        let kn_w = cuda.device_buffer_from_slice(&kn_w_h).expect("kn_w");
        let pos_ids = cuda.device_buffer_from_slice(&pos_ids_h).expect("pos");
        let cos_tbl = cuda.device_buffer_from_slice(&cos_h).expect("cos");
        let sin_tbl = cuda.device_buffer_from_slice(&sin_h).expect("sin");
        let slot_map = cuda.device_buffer_from_slice(&slot_map_h).expect("slot");

        let pool_elems = num_blocks * n_kv_heads * bs * hd;
        let sentinel = vec![bf16::from_f32(3.25); pool_elems];

        // Unfused reference
        let q_normed = cuda
            .alloc_buffer(num_tokens * n_heads * hd * 2, Placement::Device)
            .expect("qn");
        let k_normed = cuda
            .alloc_buffer(num_tokens * n_kv_heads * hd * 2, Placement::Device)
            .expect("kn");
        let q_rot_ref = cuda
            .alloc_buffer(num_tokens * n_heads * hd * 2, Placement::Host)
            .expect("qr_ref");
        let k_rot_ref = cuda
            .alloc_buffer(num_tokens * n_kv_heads * hd * 2, Placement::Host)
            .expect("kr_ref");
        let k_pool_ref = cuda
            .alloc_buffer(pool_elems * 2, Placement::Host)
            .expect("kp_ref");
        let v_pool_ref = cuda
            .alloc_buffer(pool_elems * 2, Placement::Host)
            .expect("vp_ref");
        let mut k_pool_ref = k_pool_ref;
        let mut v_pool_ref = v_pool_ref;
        k_pool_ref.write_slice(&sentinel).expect("init kp_ref");
        v_pool_ref.write_slice(&sentinel).expect("init vp_ref");

        let mut b = cuda.begin_batch().expect("b");
        let q_in = if has_qn {
            train_ops
                .rmsnorm_bf16(
                    &mut b,
                    q_raw.view(),
                    qn_w.view(),
                    q_normed.view(),
                    num_tokens * n_heads,
                    hd,
                    eps,
                )
                .expect("qn");
            q_normed.view()
        } else {
            q_raw.view()
        };
        let k_in = if has_kn {
            train_ops
                .rmsnorm_bf16(
                    &mut b,
                    k_raw.view(),
                    kn_w.view(),
                    k_normed.view(),
                    num_tokens * n_kv_heads,
                    hd,
                    eps,
                )
                .expect("kn");
            k_normed.view()
        } else {
            k_raw.view()
        };
        b.barrier().expect("b1");
        train_ops
            .rope_fwd_bf16(
                &mut b,
                q_in,
                pos_ids.view(),
                cos_tbl.view(),
                sin_tbl.view(),
                q_rot_ref.view(),
                num_tokens,
                n_heads,
                hd,
            )
            .expect("rope_q");
        train_ops
            .rope_fwd_bf16(
                &mut b,
                k_in,
                pos_ids.view(),
                cos_tbl.view(),
                sin_tbl.view(),
                k_rot_ref.view(),
                num_tokens,
                n_kv_heads,
                hd,
            )
            .expect("rope_k");
        b.barrier().expect("b2");
        paged_ops
            .paged_kv_scatter_bf16(
                &mut b,
                k_rot_ref.view(),
                v_src.view(),
                slot_map.view(),
                k_pool_ref.view(),
                v_pool_ref.view(),
                PagedKvScatterParams {
                    num_tokens: num_tokens as u32,
                    n_kv_heads: n_kv_heads as u32,
                    head_dim: hd as u32,
                    block_size: bs as u32,
                },
            )
            .expect("scatter");
        b.commit_and_wait().expect("commit ref");

        // Fused candidate
        let q_rot_got = cuda
            .alloc_buffer(num_tokens * n_heads * hd * 2, Placement::Host)
            .expect("qr_got");
        let mut k_rot_got = cuda
            .alloc_buffer(num_tokens * n_kv_heads * hd * 2, Placement::Host)
            .expect("kr_got");
        let k_rot_sentinel = vec![bf16::from_f32(-7.5); num_tokens * n_kv_heads * hd];
        k_rot_got.write_slice(&k_rot_sentinel).expect("init kr_got");
        let mut k_pool_got = cuda
            .alloc_buffer(pool_elems * 2, Placement::Host)
            .expect("kp_got");
        let mut v_pool_got = cuda
            .alloc_buffer(pool_elems * 2, Placement::Host)
            .expect("vp_got");
        k_pool_got.write_slice(&sentinel).expect("init kp_got");
        v_pool_got.write_slice(&sentinel).expect("init vp_got");

        assert!(paged_ops.has_fused_qkv_norm_rope_scatter_bf16());
        let mut b2 = cuda.begin_batch().expect("b2");
        paged_ops
            .paged_qkv_norm_rope_scatter_bf16(
                &mut b2,
                q_raw.view(),
                k_raw.view(),
                v_src.view(),
                qn_w.view(),
                kn_w.view(),
                pos_ids.view(),
                cos_tbl.view(),
                sin_tbl.view(),
                slot_map.view(),
                q_rot_got.view(),
                k_rot_got.view(),
                k_pool_got.view(),
                v_pool_got.view(),
                PagedQkvNormRopeScatterParams {
                    num_tokens: num_tokens as u32,
                    n_heads: n_heads as u32,
                    n_kv_heads: n_kv_heads as u32,
                    head_dim: hd as u32,
                    block_size: bs as u32,
                    has_q_norm: u32::from(has_qn),
                    has_k_norm: u32::from(has_kn),
                    write_k_rot: u32::from(write_k_rot),
                    eps,
                    _pad: 0,
                },
            )
            .expect("fused qkv");
        b2.commit_and_wait().expect("commit fused");

        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };
        let qr_r = read_bf16::<tensa_cuda::CudaContext>(&q_rot_ref, num_tokens * n_heads * hd);
        let qr_g = read_bf16::<tensa_cuda::CudaContext>(&q_rot_got, num_tokens * n_heads * hd);
        assert!(
            max_abs(&qr_r, &qr_g) < 3e-2,
            "fused q_rot mismatch hd={hd} qn={has_qn}: {}",
            max_abs(&qr_r, &qr_g)
        );
        let kp_r = read_bf16::<tensa_cuda::CudaContext>(&k_pool_ref, pool_elems);
        let kp_g = read_bf16::<tensa_cuda::CudaContext>(&k_pool_got, pool_elems);
        assert!(
            max_abs(&kp_r, &kp_g) < 3e-2,
            "fused k_pool mismatch hd={hd} kn={has_kn}: {}",
            max_abs(&kp_r, &kp_g)
        );
        let vp_r = read_bf16::<tensa_cuda::CudaContext>(&v_pool_ref, pool_elems);
        let vp_g = read_bf16::<tensa_cuda::CudaContext>(&v_pool_got, pool_elems);
        assert_eq!(vp_r, vp_g, "fused v_pool must match bit-for-bit hd={hd}");
        let kr_g = read_bf16::<tensa_cuda::CudaContext>(&k_rot_got, num_tokens * n_kv_heads * hd);
        if write_k_rot {
            let kr_r =
                read_bf16::<tensa_cuda::CudaContext>(&k_rot_ref, num_tokens * n_kv_heads * hd);
            assert!(
                max_abs(&kr_r, &kr_g) < 3e-2,
                "fused k_rot mismatch hd={hd}: {}",
                max_abs(&kr_r, &kr_g)
            );
        } else {
            assert!(
                kr_g.iter().all(|&v| (v - (-7.5)).abs() == 0.0),
                "k_rot_out must not be written when write_k_rot=0"
            );
        }

        // Verify packed-QKV `[num_tokens, q_dim + 2 * kv_dim]` fused kernel matches bit-for-bit!
        assert!(paged_ops.has_fused_qkv_packed_norm_rope_scatter_bf16());
        let q_dim = n_heads * hd;
        let kv_dim = n_kv_heads * hd;
        let mut qkv_packed_h = Vec::with_capacity(num_tokens * (q_dim + 2 * kv_dim));
        for t in 0..num_tokens {
            qkv_packed_h.extend_from_slice(&q_raw_h[t * q_dim..(t + 1) * q_dim]);
            qkv_packed_h.extend_from_slice(&k_raw_h[t * kv_dim..(t + 1) * kv_dim]);
            qkv_packed_h.extend_from_slice(&v_src_h[t * kv_dim..(t + 1) * kv_dim]);
        }
        let qkv_packed = cuda
            .device_buffer_from_slice(&qkv_packed_h)
            .expect("qkv_packed");
        let q_rot_pk = cuda
            .alloc_buffer(num_tokens * q_dim * 2, Placement::Host)
            .expect("qr_pk");
        let mut k_rot_pk = cuda
            .alloc_buffer(num_tokens * kv_dim * 2, Placement::Host)
            .expect("kr_pk");
        k_rot_pk.write_slice(&k_rot_sentinel).expect("init kr_pk");
        let mut v_out_pk = cuda
            .alloc_buffer(num_tokens * kv_dim * 2, Placement::Host)
            .expect("vo_pk");
        v_out_pk.write_slice(&k_rot_sentinel).expect("init vo_pk");
        let mut k_pool_pk = cuda
            .alloc_buffer(pool_elems * 2, Placement::Host)
            .expect("kp_pk");
        let mut v_pool_pk = cuda
            .alloc_buffer(pool_elems * 2, Placement::Host)
            .expect("vp_pk");
        k_pool_pk.write_slice(&sentinel).expect("init kp_pk");
        v_pool_pk.write_slice(&sentinel).expect("init vp_pk");

        let mut b3 = cuda.begin_batch().expect("b3");
        paged_ops
            .paged_qkv_packed_norm_rope_scatter_bf16(
                &mut b3,
                qkv_packed.view(),
                qn_w.view(),
                kn_w.view(),
                pos_ids.view(),
                cos_tbl.view(),
                sin_tbl.view(),
                slot_map.view(),
                q_rot_pk.view(),
                k_rot_pk.view(),
                v_out_pk.view(),
                k_pool_pk.view(),
                v_pool_pk.view(),
                PagedQkvNormRopeScatterParams {
                    num_tokens: num_tokens as u32,
                    n_heads: n_heads as u32,
                    n_kv_heads: n_kv_heads as u32,
                    head_dim: hd as u32,
                    block_size: bs as u32,
                    has_q_norm: u32::from(has_qn),
                    has_k_norm: u32::from(has_kn),
                    write_k_rot: u32::from(write_k_rot),
                    eps,
                    _pad: 0,
                },
            )
            .expect("fused packed qkv");
        b3.commit_and_wait().expect("commit packed");

        assert_eq!(
            qr_g,
            read_bf16::<tensa_cuda::CudaContext>(&q_rot_pk, num_tokens * q_dim),
            "packed q_rot must match unpacked fused q_rot bit-for-bit hd={hd}"
        );
        assert_eq!(
            kp_g,
            read_bf16::<tensa_cuda::CudaContext>(&k_pool_pk, pool_elems),
            "packed k_pool must match unpacked fused k_pool bit-for-bit hd={hd}"
        );
        assert_eq!(
            vp_g,
            read_bf16::<tensa_cuda::CudaContext>(&v_pool_pk, pool_elems),
            "packed v_pool must match unpacked fused v_pool bit-for-bit hd={hd}"
        );
        let vo_g = read_bf16::<tensa_cuda::CudaContext>(&v_out_pk, num_tokens * kv_dim);
        if write_k_rot {
            assert_eq!(
                kr_g,
                read_bf16::<tensa_cuda::CudaContext>(&k_rot_pk, num_tokens * kv_dim),
                "packed k_rot must match bit-for-bit hd={hd}"
            );
            let v_src_f32: Vec<f32> = v_src_h.iter().map(|v| v.to_f32()).collect();
            assert_eq!(
                v_src_f32, vo_g,
                "packed v_out must match v_src bit-for-bit hd={hd}"
            );
        } else {
            assert!(
                vo_g.iter().all(|&v| (v - (-7.5)).abs() == 0.0),
                "v_out must not be written when write_k_rot=0"
            );
        }
    }

    // 2. Verify SM80+ Tensor Core `paged_gqa_prefill_fa2_bf16` vs `paged_gqa_decode_bf16` across
    //    head_dim = 64 & 128, GQA ratios 4/2/1, cold & warm prefix, and non-zero `q_offset`.
    if !paged_ops.has_prefill_fa2_bf16() {
        return;
    }
    for &(hd, n_heads, n_kv_heads, q_offset, q_len, kv_len) in &[
        (128_usize, 16_usize, 4_usize, 0_usize, 73_usize, 73_usize),
        (128, 16, 8, 19, 41, 165),
        (128, 4, 4, 7, 131, 259),
        (64, 8, 2, 5, 53, 149),
    ] {
        let num_blocks = kv_len.div_ceil(bs) + 4;
        let max_blocks_per_seq = num_blocks;
        let pool_elems = num_blocks * n_kv_heads * bs * hd;
        let total_q_rows = q_offset + q_len + 3;

        // Permuted non-contiguous physical block order for seq_idx = 1.
        let mut block_tables_h = vec![0_u32; 2 * max_blocks_per_seq];
        let seq_blocks = kv_len.div_ceil(bs);
        for bi in 0..seq_blocks {
            block_tables_h[max_blocks_per_seq + bi] = ((bi * 3 + 2) % num_blocks) as u32;
        }
        let k_src_h = bf16_vec(kv_len * n_kv_heads * hd, 500 + hd);
        let v_src_h = bf16_vec(kv_len * n_kv_heads * hd, 50_000 + hd);
        let slot_map_h: Vec<u32> = (0..kv_len)
            .map(|t| {
                let pb = block_tables_h[max_blocks_per_seq + t / bs];
                pb * (bs as u32) + ((t % bs) as u32)
            })
            .collect();
        let q_h = bf16_vec(total_q_rows * n_heads * hd, 90_000 + q_len);
        let mut q_seq_idx_h = vec![0_u32; total_q_rows];
        let mut q_kv_len_h = vec![0_u32; total_q_rows];
        let q_pos_offset = kv_len - q_len;
        for r in 0..q_len {
            q_seq_idx_h[q_offset + r] = 1;
            q_kv_len_h[q_offset + r] = (q_pos_offset + r + 1) as u32;
        }

        let k_src = cuda.device_buffer_from_slice(&k_src_h).expect("ks");
        let v_src = cuda.device_buffer_from_slice(&v_src_h).expect("vs");
        let slot_map = cuda.device_buffer_from_slice(&slot_map_h).expect("sm");
        let k_pool = cuda
            .device_buffer_from_slice(&vec![bf16::from_f32(f32::NAN); pool_elems])
            .expect("kp");
        let v_pool = cuda
            .device_buffer_from_slice(&vec![bf16::from_f32(f32::NAN); pool_elems])
            .expect("vp");
        let q_buf = cuda.device_buffer_from_slice(&q_h).expect("q");
        let btab = cuda.device_buffer_from_slice(&block_tables_h).expect("bt");
        let q_seq_idx = cuda.device_buffer_from_slice(&q_seq_idx_h).expect("qs");
        let q_kv_len = cuda.device_buffer_from_slice(&q_kv_len_h).expect("ql");
        let out_ref = cuda
            .alloc_buffer(total_q_rows * n_heads * hd * 2, Placement::Host)
            .expect("out_ref");
        let out_fa2 = cuda
            .alloc_buffer(total_q_rows * n_heads * hd * 2, Placement::Host)
            .expect("out_fa2");
        let scale = (hd as f32).sqrt().recip();

        let mut b = cuda.begin_batch().expect("b");
        paged_ops
            .paged_kv_scatter_bf16(
                &mut b,
                k_src.view(),
                v_src.view(),
                slot_map.view(),
                k_pool.view(),
                v_pool.view(),
                PagedKvScatterParams {
                    num_tokens: kv_len as u32,
                    n_kv_heads: n_kv_heads as u32,
                    head_dim: hd as u32,
                    block_size: bs as u32,
                },
            )
            .expect("scatter");
        b.barrier().expect("b1");
        paged_ops
            .paged_gqa_decode_bf16(
                &mut b,
                q_buf.view(),
                k_pool.view(),
                v_pool.view(),
                btab.view(),
                q_seq_idx.view(),
                q_kv_len.view(),
                out_ref.view(),
                PagedGqaDecodeParams {
                    num_queries: total_q_rows as u32,
                    n_heads: n_heads as u32,
                    n_kv_heads: n_kv_heads as u32,
                    head_dim: hd as u32,
                    max_blocks_per_seq: max_blocks_per_seq as u32,
                    block_size: bs as u32,
                    scale,
                    _pad: 0,
                },
            )
            .expect("decode ref");
        paged_ops
            .paged_gqa_prefill_fa2_bf16(
                &mut b,
                q_buf.view(),
                k_pool.view(),
                v_pool.view(),
                btab.view(),
                out_fa2.view(),
                PagedGqaPrefillParams {
                    q_offset: q_offset as u32,
                    q_len: q_len as u32,
                    kv_len: kv_len as u32,
                    n_heads: n_heads as u32,
                    n_kv_heads: n_kv_heads as u32,
                    head_dim: hd as u32,
                    seq_idx: 1,
                    max_blocks_per_seq: max_blocks_per_seq as u32,
                    block_size: bs as u32,
                    scale,
                },
            )
            .expect("prefill fa2");
        b.commit_and_wait().expect("commit");

        let ref_v = read_bf16::<tensa_cuda::CudaContext>(&out_ref, total_q_rows * n_heads * hd);
        let fa2_v = read_bf16::<tensa_cuda::CudaContext>(&out_fa2, total_q_rows * n_heads * hd);
        let row_stride = n_heads * hd;
        let slice_start = q_offset * row_stride;
        let slice_end = (q_offset + q_len) * row_stride;
        let max_err = ref_v[slice_start..slice_end]
            .iter()
            .zip(&fa2_v[slice_start..slice_end])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 2e-2,
            "paged_gqa_prefill_fa2_bf16 mismatch hd={hd} h={n_heads}/{n_kv_heads} q_len={q_len} \
             kv_len={kv_len}: max_err={max_err}"
        );
    }
}
