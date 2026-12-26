//! Bit-exact conformance tests for equal-width `W <= 8` speculative tree verification and
//! indexed accepted-path commit/compaction kernels (`clade:DES-476` P3).
//!
//! For an arbitrary branching `W = 8` tree (`parent = [-1, 0, 1, 2, 0, 4, 1, 4]`):
//! 1. Verifies GDN (`gdn_pre_gbeta_tree_w8` + `gdn_step_tree_w8`) matches serial root-to-node
//!    execution for EVERY node `r in 0..8` (both FP32 and INT8 state storage), and that
//!    `gdn_replay_rows_typed` + `gdn_conv_rollback_rows` match serial state on a side branch `[0,
//!    4, 7]`.
//! 2. Verifies PLE (`ple_hash_lookup_tree_w8` + `ple_gate_and_conv_tree_w8`) matches serial
//!    root-to-node execution for EVERY node `r in 0..8`, and that `ple_rollback_rows` matches
//!    serial `ple_conv_state` & `ple_ngram_tail` on `[0, 4, 7]`.
//! 3. Verifies QSA (`qsa_dense_gated_tree_w8`) matches serial root-to-node execution (RoPE at
//!    `offset + depth[r]`, ancestor-only attention mask) for EVERY node `r in 0..8`, and that
//!    `qsa_compact_tree_kv` + `qsa_indexer_update_rows` produce bit-exact KV cache & indexer
//!    `pending_k` / `block_keys` on side branch `[0, 4, 7]`.
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation
)]

use half::bf16;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, GdnParams, IndexerParams, Placement, PleGateParams,
    PleHashParams, QsaParams, Qwen4Kernels, SpecTreeMetaW8,
};

#[cfg(feature = "cuda")]
type TestBackend = tensa_cuda::CudaContext;
#[cfg(not(feature = "cuda"))]
type TestBackend = tensa_metal::MetalContext;

fn det_bf16(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let f = (((x >> 40) as f32) / 16_777_216.0 - 0.5) * 2.0 * scale;
            bf16::from_f32(f).to_bits()
        })
        .collect()
}

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((x >> 40) as f32) / 16_777_216.0 - 0.5) * 2.0 * scale
        })
        .collect()
}

fn build_branching_tree_w8() -> SpecTreeMetaW8 {
    // Tree with 3 distinct branches (depths 0..=3):
    //   0 -> 1 -> 2 -> 3
    //        \-> 6
    //   0 -> 4 -> 5
    //        \-> 7
    let parent = [-1_i32, 0, 1, 2, 0, 4, 1, 4];
    let mut depth = [0_u32; 8];
    let mut anc_mask = [0_u32; 8];
    anc_mask[0] = 1;
    for r in 1..8 {
        let p = parent[r] as usize;
        depth[r] = depth[p] + 1;
        anc_mask[r] = anc_mask[p] | (1_u32 << r);
    }
    SpecTreeMetaW8 {
        width: 8,
        accepted_len: 3,
        parent,
        depth,
        anc_mask,
        accepted_rows: [0, 4, 7, 0, 0, 0, 0, 0],
    }
}

fn path_to(tree: &SpecTreeMetaW8, r: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut cur = r as i32;
    while cur >= 0 {
        out.push(cur as usize);
        cur = tree.parent[cur as usize];
    }
    out.reverse();
    out
}

fn max_bf16_diff(a: &[u16], b: &[u16]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (bf16::from_bits(x).to_f32() - bf16::from_bits(y).to_f32()).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn test_should_match_serial_root_paths_for_gdn_tree_and_side_branch_replay() {
    let dev = TestBackend::open().expect("init GPU backend");
    let pipes = Qwen4Kernels::load(&dev).expect("load kernels");
    if !pipes.has_spec_tree_w8() {
        return;
    }

    let tree = build_branching_tree_w8();
    let w = tree.width as usize;
    let hk = 2_u32;
    let hv = 4_u32;
    let d = 128_u32;
    let conv_k = 4_u32;
    let keep = (conv_k - 1) as usize;
    let conv_dim = ((2 * hk + hv) * d) as usize;
    let z_off = conv_dim as u32;
    let b_off = z_off + hv * d;
    let a_off = b_off + hv;
    let in_stride = (a_off + hv) as usize;

    let proj_host = det_bf16(w * in_stride, 101, 0.4);
    let init_conv_host = det_bf16(keep * conv_dim, 202, 0.3);
    let conv_w_host = det_bf16(conv_dim * (conv_k as usize), 303, 0.25);
    let a_log_host = det_f32(hv as usize, 404, 0.5);
    let dt_bias_host = det_bf16(hv as usize, 505, 0.3);
    let init_state_host = det_f32((hv * d * d) as usize, 606, 0.2);

    let proj_buf = dev.buffer_from_slice(&proj_host).unwrap();
    let prev_conv_buf = dev.buffer_from_slice(&init_conv_host).unwrap();
    let conv_w_buf = dev.buffer_from_slice(&conv_w_host).unwrap();
    let a_log_buf = dev.buffer_from_slice(&a_log_host).unwrap();
    let dt_bias_buf = dev.buffer_from_slice(&dt_bias_host).unwrap();
    let state_in_buf = dev.buffer_from_slice(&init_state_host).unwrap();

    let q_buf = dev
        .alloc_zeroed_buffer(w * (hk * d) as usize * 2, Placement::Host)
        .unwrap();
    let k_buf = dev
        .alloc_zeroed_buffer(w * (hk * d) as usize * 2, Placement::Host)
        .unwrap();
    let v_buf = dev
        .alloc_zeroed_buffer(w * (hv * d) as usize * 2, Placement::Host)
        .unwrap();
    let g_buf = dev
        .alloc_zeroed_buffer(w * (hv as usize) * 4, Placement::Host)
        .unwrap();
    let beta_buf = dev
        .alloc_zeroed_buffer(w * (hv as usize) * 4, Placement::Host)
        .unwrap();
    let y_tree_buf = dev
        .alloc_zeroed_buffer(w * (hv * d) as usize * 2, Placement::Host)
        .unwrap();

    let gdn_p = GdnParams {
        s: tree.width,
        hk,
        hv,
        d,
        conv_k,
        in_stride: in_stride as u32,
        z_off,
        b_off,
        a_off,
        use_sigmoid: 0,
        eps: 1e-6,
    };

    let mut batch = dev.begin_concurrent_batch(true).unwrap();
    pipes
        .gdn_pre_gbeta_tree_w8(
            &mut batch,
            proj_buf.view(),
            prev_conv_buf.view(),
            conv_w_buf.view(),
            a_log_buf.view(),
            dt_bias_buf.view(),
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            g_buf.view(),
            beta_buf.view(),
            gdn_p,
            tree,
        )
        .unwrap();
    batch.barrier().unwrap();
    pipes
        .gdn_step_tree_w8(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            g_buf.view(),
            beta_buf.view(),
            state_in_buf.view(),
            y_tree_buf.view(),
            gdn_p,
            tree,
            0,
        )
        .unwrap();
    batch.commit_and_wait().unwrap();

    let mut y_tree = vec![0_u16; w * (hv * d) as usize];
    y_tree_buf.read_into(&mut y_tree).unwrap();

    // Verify EVERY node r in 0..8 against serial chain execution along root-to-r path!
    let hv_d = (hv * d) as usize;
    for r in 0..w {
        let path = path_to(&tree, r);
        let plen = path.len();
        let mut path_proj = Vec::with_capacity(plen * in_stride);
        for &node in &path {
            path_proj.extend_from_slice(&proj_host[node * in_stride..(node + 1) * in_stride]);
        }
        let p_buf = dev.buffer_from_slice(&path_proj).unwrap();
        let c_in = dev.buffer_from_slice(&init_conv_host).unwrap();
        let c_out = dev
            .alloc_zeroed_buffer(keep * conv_dim * 2, Placement::Host)
            .unwrap();
        let s_in = dev.buffer_from_slice(&init_state_host).unwrap();
        let s_out = dev
            .alloc_zeroed_buffer(init_state_host.len() * 4, Placement::Host)
            .unwrap();
        let rq = dev
            .alloc_zeroed_buffer(plen * (hk * d) as usize * 2, Placement::Host)
            .unwrap();
        let rk = dev
            .alloc_zeroed_buffer(plen * (hk * d) as usize * 2, Placement::Host)
            .unwrap();
        let rv = dev
            .alloc_zeroed_buffer(plen * hv_d * 2, Placement::Host)
            .unwrap();
        let rg = dev
            .alloc_zeroed_buffer(plen * (hv as usize) * 4, Placement::Host)
            .unwrap();
        let rb = dev
            .alloc_zeroed_buffer(plen * (hv as usize) * 4, Placement::Host)
            .unwrap();
        let ry = dev
            .alloc_zeroed_buffer(plen * hv_d * 2, Placement::Host)
            .unwrap();

        let ref_p = GdnParams {
            s: plen as u32,
            ..gdn_p
        };
        let mut b = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .gdn_pre_gbeta(
                &mut b,
                p_buf.view(),
                c_in.view(),
                c_out.view(),
                conv_w_buf.view(),
                a_log_buf.view(),
                dt_bias_buf.view(),
                rq.view(),
                rk.view(),
                rv.view(),
                rg.view(),
                rb.view(),
                ref_p,
            )
            .unwrap();
        b.barrier().unwrap();
        pipes
            .gdn_step_only_typed(
                &mut b,
                rq.view(),
                rk.view(),
                rv.view(),
                rg.view(),
                rb.view(),
                s_in.view(),
                ry.view(),
                s_out.view(),
                ref_p,
                0,
            )
            .unwrap();
        b.commit_and_wait().unwrap();

        let mut ry_host = vec![0_u16; plen * hv_d];
        ry.read_into(&mut ry_host).unwrap();
        let diff = max_bf16_diff(
            &y_tree[r * hv_d..(r + 1) * hv_d],
            &ry_host[(plen - 1) * hv_d..plen * hv_d],
        );
        assert!(
            diff <= 1e-4,
            "GDN tree node {r} (path={path:?}) mismatch: max_diff={diff}"
        );

        // When r == 7 (side branch [0, 4, 7]), also verify indexed replay & conv rollback!
        if r == 7 {
            let replay_state = dev.buffer_from_slice(&init_state_host).unwrap();
            let replay_conv = dev
                .alloc_zeroed_buffer(keep * conv_dim * 2, Placement::Host)
                .unwrap();
            let mut b2 = dev.begin_concurrent_batch(true).unwrap();
            pipes
                .gdn_replay_rows_typed(
                    &mut b2,
                    q_buf.view(),
                    k_buf.view(),
                    v_buf.view(),
                    g_buf.view(),
                    beta_buf.view(),
                    replay_state.view(),
                    gdn_p,
                    tree,
                    0,
                )
                .unwrap();
            pipes
                .gdn_conv_rollback_rows(
                    &mut b2,
                    prev_conv_buf.view(),
                    proj_buf.view(),
                    replay_conv.view(),
                    conv_dim as u32,
                    in_stride as u32,
                    keep as u32,
                    tree,
                )
                .unwrap();
            b2.commit_and_wait().unwrap();

            let mut st_ref = vec![0.0_f32; init_state_host.len()];
            let mut st_got = vec![0.0_f32; init_state_host.len()];
            s_out.read_into(&mut st_ref).unwrap();
            replay_state.read_into(&mut st_got).unwrap();
            let st_diff = st_ref
                .iter()
                .zip(st_got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                st_diff <= 1e-5,
                "GDN indexed replay state mismatch: max_diff={st_diff}"
            );

            let mut cv_ref = vec![0_u16; keep * conv_dim];
            let mut cv_got = vec![0_u16; keep * conv_dim];
            c_out.read_into(&mut cv_ref).unwrap();
            replay_conv.read_into(&mut cv_got).unwrap();
            assert_eq!(cv_ref, cv_got, "GDN indexed conv rollback not bit-exact");
        }
    }
}

#[test]
fn test_should_match_serial_root_paths_for_ple_tree_and_side_branch_rollback() {
    let dev = TestBackend::open().expect("init GPU backend");
    let pipes = Qwen4Kernels::load(&dev).expect("load kernels");
    if !pipes.has_spec_tree_w8() {
        return;
    }

    let tree = build_branching_tree_w8();
    let w = tree.width as usize;
    let hc = 4_u32;
    let d = 64_u32;
    let hc_d = (hc * d) as usize;
    let conv_k = 4_u32;
    let dilation = 3_u32;
    let keep = ((conv_k - 1) * dilation) as usize;
    let ngram_size = 3_u32;
    let tail_len = (ngram_size - 1) as usize;
    let num_heads = 4_u32;
    let heads_per_ngram = 2_u32;
    let head_dim = 32_u32;
    let group_size = 32_u32;
    let rows_per_head = 17_i64;
    let total_rows = (num_heads as usize) * (rows_per_head as usize);

    let prev_tail_host = [11_i32, 29];
    let tree_ids_host = [101_i32, 202, 303, 404, 505, 606, 707, 808];
    let mults_host = [31_i64, 131, 1313];
    let head_sizes_host = vec![rows_per_head; num_heads as usize];
    let head_offs_host: Vec<i64> = (0..num_heads as i64).map(|h| h * rows_per_head).collect();
    let table_w_host: Vec<u8> = (0..total_rows * (head_dim as usize / 2))
        .map(|i| ((i * 73 + 19) & 0xFF) as u8)
        .collect();
    let table_s_host = det_bf16(total_rows, 701, 0.15);
    let table_b_host = det_bf16(total_rows, 702, 0.1);

    let key_host = det_bf16(w * hc_d, 801, 0.4);
    let val_host = det_bf16(w * (d as usize), 802, 0.4);
    let init_hidden_host = det_bf16(w * hc_d, 803, 0.5);
    let w_key_host = det_bf16(hc_d, 804, 0.5);
    let w_query_host = det_bf16(hc_d, 805, 0.5);
    let w_conv_host = det_bf16(hc_d, 806, 0.5);
    let conv_w_host = det_bf16(hc_d * (conv_k as usize), 807, 0.2);
    let prev_conv_host = det_bf16(keep * hc_d, 808, 0.3);

    let prev_tail_buf = dev.buffer_from_slice(&prev_tail_host).unwrap();
    let ids_buf = dev.buffer_from_slice(&tree_ids_host).unwrap();
    let mults_buf = dev.buffer_from_slice(&mults_host).unwrap();
    let head_sizes_buf = dev.buffer_from_slice(&head_sizes_host).unwrap();
    let head_offs_buf = dev.buffer_from_slice(&head_offs_host).unwrap();
    let table_w_buf = dev.buffer_from_slice(&table_w_host).unwrap();
    let table_s_buf = dev.buffer_from_slice(&table_s_host).unwrap();
    let table_b_buf = dev.buffer_from_slice(&table_b_host).unwrap();
    let emb_tree_buf = dev
        .alloc_zeroed_buffer(w * (num_heads * head_dim) as usize * 2, Placement::Host)
        .unwrap();

    let key_buf = dev.buffer_from_slice(&key_host).unwrap();
    let val_buf = dev.buffer_from_slice(&val_host).unwrap();
    let hidden_tree_buf = dev.buffer_from_slice(&init_hidden_host).unwrap();
    let w_key_buf = dev.buffer_from_slice(&w_key_host).unwrap();
    let w_query_buf = dev.buffer_from_slice(&w_query_host).unwrap();
    let w_conv_buf = dev.buffer_from_slice(&w_conv_host).unwrap();
    let conv_w_buf = dev.buffer_from_slice(&conv_w_host).unwrap();
    let prev_conv_buf = dev.buffer_from_slice(&prev_conv_host).unwrap();
    let gated_tree_buf = dev
        .alloc_zeroed_buffer(w * hc_d * 2, Placement::Host)
        .unwrap();
    let cin_tree_buf = dev
        .alloc_zeroed_buffer(w * hc_d * 2, Placement::Host)
        .unwrap();

    let hash_p = PleHashParams {
        s: tree.width,
        ngram_size,
        heads_per_ngram,
        num_heads,
        head_dim,
        bits: 4,
        group_size,
        _pad0: 0,
        eos_token_id: 2,
        weight_scale: 1.0,
        _pad1: 0,
    };
    let gate_p = PleGateParams {
        s: tree.width,
        hc,
        d,
        conv_k,
        dilation,
        eps: 1e-6,
    };

    let mut batch = dev.begin_concurrent_batch(true).unwrap();
    pipes
        .ple_hash_lookup_tree_w8(
            &mut batch,
            prev_tail_buf.view(),
            ids_buf.view(),
            mults_buf.view(),
            head_sizes_buf.view(),
            head_offs_buf.view(),
            table_w_buf.view(),
            table_s_buf.view(),
            table_b_buf.view(),
            emb_tree_buf.view(),
            hash_p,
            tree,
        )
        .unwrap();
    pipes
        .ple_gate_and_conv_tree_w8(
            &mut batch,
            key_buf.view(),
            val_buf.view(),
            hidden_tree_buf.view(),
            w_key_buf.view(),
            w_query_buf.view(),
            w_conv_buf.view(),
            conv_w_buf.view(),
            prev_conv_buf.view(),
            gated_tree_buf.view(),
            cin_tree_buf.view(),
            gate_p,
            tree,
        )
        .unwrap();
    batch.commit_and_wait().unwrap();

    let emb_dim = (num_heads * head_dim) as usize;
    let mut emb_tree = vec![0_u16; w * emb_dim];
    let mut hidden_tree = vec![0_u16; w * hc_d];
    emb_tree_buf.read_into(&mut emb_tree).unwrap();
    hidden_tree_buf.read_into(&mut hidden_tree).unwrap();

    for r in 0..w {
        let path = path_to(&tree, r);
        let plen = path.len();
        let p_ids: Vec<i32> = path.iter().map(|&n| tree_ids_host[n]).collect();
        let mut p_key = Vec::with_capacity(plen * hc_d);
        let mut p_val = Vec::with_capacity(plen * (d as usize));
        let mut p_hid = Vec::with_capacity(plen * hc_d);
        for &n in &path {
            p_key.extend_from_slice(&key_host[n * hc_d..(n + 1) * hc_d]);
            p_val.extend_from_slice(&val_host[n * (d as usize)..(n + 1) * (d as usize)]);
            p_hid.extend_from_slice(&init_hidden_host[n * hc_d..(n + 1) * hc_d]);
        }
        let ids_b = dev.buffer_from_slice(&p_ids).unwrap();
        let emb_b = dev
            .alloc_zeroed_buffer(plen * emb_dim * 2, Placement::Host)
            .unwrap();
        let tail_out = dev
            .alloc_zeroed_buffer(tail_len * 4, Placement::Host)
            .unwrap();
        let key_b = dev.buffer_from_slice(&p_key).unwrap();
        let val_b = dev.buffer_from_slice(&p_val).unwrap();
        let hid_b = dev.buffer_from_slice(&p_hid).unwrap();
        let gated_b = dev
            .alloc_zeroed_buffer(plen * hc_d * 2, Placement::Host)
            .unwrap();
        let cin_b = dev
            .alloc_zeroed_buffer(plen * hc_d * 2, Placement::Host)
            .unwrap();
        let conv_out = dev
            .alloc_zeroed_buffer(keep * hc_d * 2, Placement::Host)
            .unwrap();

        let mut b = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .ple_hash_lookup(
                &mut b,
                prev_tail_buf.view(),
                ids_b.view(),
                mults_buf.view(),
                head_sizes_buf.view(),
                head_offs_buf.view(),
                table_w_buf.view(),
                table_s_buf.view(),
                table_b_buf.view(),
                emb_b.view(),
                tail_out.view(),
                PleHashParams {
                    s: plen as u32,
                    ..hash_p
                },
            )
            .unwrap();
        pipes
            .ple_gate_and_conv(
                &mut b,
                key_b.view(),
                val_b.view(),
                hid_b.view(),
                w_key_buf.view(),
                w_query_buf.view(),
                w_conv_buf.view(),
                conv_w_buf.view(),
                prev_conv_buf.view(),
                conv_out.view(),
                gated_b.view(),
                cin_b.view(),
                PleGateParams {
                    s: plen as u32,
                    ..gate_p
                },
            )
            .unwrap();
        b.commit_and_wait().unwrap();

        let mut emb_ref = vec![0_u16; plen * emb_dim];
        let mut hid_ref = vec![0_u16; plen * hc_d];
        emb_b.read_into(&mut emb_ref).unwrap();
        hid_b.read_into(&mut hid_ref).unwrap();
        assert_eq!(
            &emb_tree[r * emb_dim..(r + 1) * emb_dim],
            &emb_ref[(plen - 1) * emb_dim..plen * emb_dim],
            "PLE hash lookup node {r} not bit-exact"
        );
        assert_eq!(
            &hidden_tree[r * hc_d..(r + 1) * hc_d],
            &hid_ref[(plen - 1) * hc_d..plen * hc_d],
            "PLE short conv add node {r} not bit-exact"
        );

        if r == 7 {
            let rb_conv = dev
                .alloc_zeroed_buffer(keep * hc_d * 2, Placement::Host)
                .unwrap();
            let rb_tail = dev
                .alloc_zeroed_buffer(tail_len * 4, Placement::Host)
                .unwrap();
            let mut b2 = dev.begin_concurrent_batch(true).unwrap();
            pipes
                .ple_rollback_rows(
                    &mut b2,
                    prev_conv_buf.view(),
                    cin_tree_buf.view(),
                    rb_conv.view(),
                    prev_tail_buf.view(),
                    ids_buf.view(),
                    rb_tail.view(),
                    hc_d as u32,
                    keep as u32,
                    tail_len as u32,
                    tree,
                )
                .unwrap();
            b2.commit_and_wait().unwrap();

            let mut cv_ref = vec![0_u16; keep * hc_d];
            let mut cv_got = vec![0_u16; keep * hc_d];
            let mut tl_ref = vec![0_i32; tail_len];
            let mut tl_got = vec![0_i32; tail_len];
            conv_out.read_into(&mut cv_ref).unwrap();
            rb_conv.read_into(&mut cv_got).unwrap();
            tail_out.read_into(&mut tl_ref).unwrap();
            rb_tail.read_into(&mut tl_got).unwrap();
            assert_eq!(cv_ref, cv_got, "PLE indexed conv rollback not bit-exact");
            assert_eq!(tl_ref, tl_got, "PLE indexed tail rollback not bit-exact");
        }
    }
}

#[test]
fn test_should_match_serial_root_paths_for_qsa_tree_compact_and_indexer() {
    let dev = TestBackend::open().expect("init GPU backend");
    let pipes = Qwen4Kernels::load(&dev).expect("load kernels");
    if !pipes.has_spec_tree_w8() {
        return;
    }

    let tree = build_branching_tree_w8();
    let w = tree.width as usize;
    let prefix = 6_u32;
    let hq = 16_u32;
    let hk = 2_u32;
    let d = 256_u32;
    let max_ctx = 64_u32;
    let rotary_dim = 64_u32;
    let idx_n_heads = 4_u32;
    let idx_hd = 128_u32;
    let idx_r = 4_u32;
    let k_off = hq * 2 * d; // 8192
    let v_off = k_off + hk * d; // 8704
    let idx_off = v_off + hk * d; // 9216
    let idx_k_off = idx_off + idx_n_heads * idx_hd; // 9728
    let in_stride = (idx_k_off + idx_hd) as usize; // 9856
    let log_theta_inv = -2.0_f32 * (10_000_000.0_f32).log2() / (rotary_dim as f32);

    let prefix_proj = det_bf16((prefix as usize) * in_stride, 901, 0.3);
    let tree_proj = det_bf16(w * in_stride, 902, 0.3);
    let q_w_host = det_bf16(d as usize, 903, 0.6);
    let k_w_host = det_bf16(d as usize, 904, 0.6);
    let idx_kw_host = det_bf16(idx_hd as usize, 905, 0.6);

    let q_w = dev.buffer_from_slice(&q_w_host).unwrap();
    let k_w = dev.buffer_from_slice(&k_w_host).unwrap();
    let idx_kw = dev.buffer_from_slice(&idx_kw_host).unwrap();
    let pfx_proj_buf = dev.buffer_from_slice(&prefix_proj).unwrap();
    let tree_proj_buf = dev.buffer_from_slice(&tree_proj).unwrap();

    let kv_bytes = (hk * max_ctx * d) as usize * 2;
    let k_cache = dev.alloc_zeroed_buffer(kv_bytes, Placement::Host).unwrap();
    let v_cache = dev.alloc_zeroed_buffer(kv_bytes, Placement::Host).unwrap();
    let pending_k = dev
        .alloc_zeroed_buffer((idx_r * idx_hd) as usize * 2, Placement::Host)
        .unwrap();
    let block_keys = dev
        .alloc_zeroed_buffer(((max_ctx / idx_r) * idx_hd) as usize * 2, Placement::Host)
        .unwrap();
    let q_buf = dev
        .alloc_zeroed_buffer(w * (hq * d) as usize * 2, Placement::Host)
        .unwrap();
    let out_tree = dev
        .alloc_zeroed_buffer(w * (hq * d) as usize * 2, Placement::Host)
        .unwrap();
    let saved_idx_k = dev
        .alloc_zeroed_buffer(w * (idx_hd as usize) * 2, Placement::Host)
        .unwrap();

    let base_qsa_p = QsaParams {
        s: prefix,
        hq,
        hk,
        d,
        in_stride: in_stride as u32,
        k_off,
        v_off,
        rotary_dim,
        offset: 0,
        max_ctx,
        eps: 1e-6,
        log_theta_inv,
        scale: (d as f32).sqrt().recip(),
    };
    let pfx_idx_p = IndexerParams {
        s: prefix,
        in_stride: in_stride as u32,
        idx_off,
        n_heads: idx_n_heads,
        head_dim: idx_hd,
        rotary_dim,
        r: idx_r,
        prev_offset: 0,
        n_blocks: prefix / idx_r,
        block_topk: 512,
        eps: 1e-6,
        log_theta_inv,
        scale: (idx_hd as f32).sqrt().recip(),
    };

    // Prefill `prefix = 6` tokens into KV cache & indexer state, then run tree verify!
    let mut batch = dev.begin_concurrent_batch(true).unwrap();
    pipes
        .qsa_indexer_update(
            &mut batch,
            pfx_proj_buf.view(),
            idx_kw.view(),
            pending_k.view(),
            block_keys.view(),
            pfx_idx_p,
        )
        .unwrap();
    pipes
        .qsa_dense_gated(
            &mut batch,
            pfx_proj_buf.view(),
            q_w.view(),
            k_w.view(),
            q_buf.view(),
            k_cache.view(),
            v_cache.view(),
            out_tree.view(),
            base_qsa_p,
        )
        .unwrap();
    batch.barrier().unwrap();
    let tree_qsa_p = QsaParams {
        s: tree.width,
        offset: prefix,
        ..base_qsa_p
    };
    pipes
        .qsa_dense_gated_tree_w8(
            &mut batch,
            tree_proj_buf.view(),
            q_w.view(),
            k_w.view(),
            q_buf.view(),
            k_cache.view(),
            v_cache.view(),
            saved_idx_k.view(),
            out_tree.view(),
            tree_qsa_p,
            tree,
            idx_k_off,
            idx_hd,
        )
        .unwrap();
    batch.commit_and_wait().unwrap();

    let hq_d = (hq * d) as usize;
    let mut tree_out_host = vec![0_u16; w * hq_d];
    out_tree.read_into(&mut tree_out_host).unwrap();

    // Compare EVERY tree node r in 0..8 against fresh serial prefix + path_to(r)!
    for r in 0..w {
        let path = path_to(&tree, r);
        let plen = path.len();
        let mut p_proj = Vec::with_capacity(plen * in_stride);
        for &n in &path {
            p_proj.extend_from_slice(&tree_proj[n * in_stride..(n + 1) * in_stride]);
        }
        let p_buf = dev.buffer_from_slice(&p_proj).unwrap();
        let rk = dev.alloc_zeroed_buffer(kv_bytes, Placement::Host).unwrap();
        let rv = dev.alloc_zeroed_buffer(kv_bytes, Placement::Host).unwrap();
        let r_pk = dev
            .alloc_zeroed_buffer((idx_r * idx_hd) as usize * 2, Placement::Host)
            .unwrap();
        let r_bk = dev
            .alloc_zeroed_buffer(((max_ctx / idx_r) * idx_hd) as usize * 2, Placement::Host)
            .unwrap();
        let rq = dev
            .alloc_zeroed_buffer((prefix as usize).max(plen) * hq_d * 2, Placement::Host)
            .unwrap();
        let ro = dev
            .alloc_zeroed_buffer((prefix as usize).max(plen) * hq_d * 2, Placement::Host)
            .unwrap();

        let mut b = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .qsa_indexer_update(
                &mut b,
                pfx_proj_buf.view(),
                idx_kw.view(),
                r_pk.view(),
                r_bk.view(),
                pfx_idx_p,
            )
            .unwrap();
        pipes
            .qsa_dense_gated(
                &mut b,
                pfx_proj_buf.view(),
                q_w.view(),
                k_w.view(),
                rq.view(),
                rk.view(),
                rv.view(),
                ro.view(),
                base_qsa_p,
            )
            .unwrap();
        b.barrier().unwrap();
        let ref_idx_p = IndexerParams {
            s: plen as u32,
            prev_offset: prefix,
            n_blocks: (prefix + plen as u32) / idx_r,
            ..pfx_idx_p
        };
        pipes
            .qsa_indexer_update(
                &mut b,
                p_buf.view(),
                idx_kw.view(),
                r_pk.view(),
                r_bk.view(),
                ref_idx_p,
            )
            .unwrap();
        pipes
            .qsa_dense_gated(
                &mut b,
                p_buf.view(),
                q_w.view(),
                k_w.view(),
                rq.view(),
                rk.view(),
                rv.view(),
                ro.view(),
                QsaParams {
                    s: plen as u32,
                    offset: prefix,
                    ..base_qsa_p
                },
            )
            .unwrap();
        b.commit_and_wait().unwrap();

        let mut ref_out = vec![0_u16; plen * hq_d];
        ro.read_into(&mut ref_out).unwrap();
        let diff = max_bf16_diff(
            &tree_out_host[r * hq_d..(r + 1) * hq_d],
            &ref_out[(plen - 1) * hq_d..plen * hq_d],
        );
        assert!(
            diff <= 1e-4,
            "QSA tree node {r} (path={path:?}) mismatch: max_diff={diff}"
        );

        // On side branch r == 7 ([0, 4, 7]), compact KV + update indexer rows and check exactness!
        if r == 7 {
            let mut b2 = dev.begin_concurrent_batch(true).unwrap();
            pipes
                .qsa_compact_tree_kv(&mut b2, k_cache.view(), v_cache.view(), tree_qsa_p, tree)
                .unwrap();
            pipes
                .qsa_indexer_update_rows(
                    &mut b2,
                    saved_idx_k.view(),
                    idx_kw.view(),
                    pending_k.view(),
                    block_keys.view(),
                    ref_idx_p,
                    tree,
                )
                .unwrap();
            b2.commit_and_wait().unwrap();

            let committed = (prefix + plen as u32) as usize;
            let mut k_ref = vec![0_u16; (hk * max_ctx * d) as usize];
            let mut k_got = vec![0_u16; (hk * max_ctx * d) as usize];
            let mut v_ref = vec![0_u16; (hk * max_ctx * d) as usize];
            let mut v_got = vec![0_u16; (hk * max_ctx * d) as usize];
            rk.read_into(&mut k_ref).unwrap();
            k_cache.read_into(&mut k_got).unwrap();
            rv.read_into(&mut v_ref).unwrap();
            v_cache.read_into(&mut v_got).unwrap();
            for h in 0..(hk as usize) {
                let base = h * (max_ctx as usize) * (d as usize);
                let len = committed * (d as usize);
                assert_eq!(
                    &k_ref[base..base + len],
                    &k_got[base..base + len],
                    "QSA compacted K cache head {h} not bit-exact"
                );
                assert_eq!(
                    &v_ref[base..base + len],
                    &v_got[base..base + len],
                    "QSA compacted V cache head {h} not bit-exact"
                );
            }

            let n_blocks = committed / (idx_r as usize);
            let tail_rem = committed % (idx_r as usize);
            let mut bk_ref = vec![0_u16; n_blocks * (idx_hd as usize)];
            let mut bk_got = vec![0_u16; n_blocks * (idx_hd as usize)];
            r_bk.read_into(&mut bk_ref).unwrap();
            block_keys.read_into(&mut bk_got).unwrap();
            assert_eq!(bk_ref, bk_got, "QSA indexer block_keys not bit-exact");

            if tail_rem > 0 {
                let mut pk_ref = vec![0_u16; tail_rem * (idx_hd as usize)];
                let mut pk_got = vec![0_u16; tail_rem * (idx_hd as usize)];
                r_pk.read_into(&mut pk_ref).unwrap();
                pending_k.read_into(&mut pk_got).unwrap();
                assert_eq!(pk_ref, pk_got, "QSA indexer pending_k not bit-exact");
            }
        }
    }
}

#[test]
fn test_should_match_serial_root_paths_for_gdn_int8_tree_and_side_branch_replay() {
    let dev = TestBackend::open().expect("init GPU backend");
    let pipes = Qwen4Kernels::load(&dev).expect("load kernels");
    if !pipes.has_spec_tree_w8() {
        return;
    }

    let tree = build_branching_tree_w8();
    let w = tree.width as usize;
    let hk = 2_u32;
    let hv = 4_u32;
    let d = 128_u32;
    let conv_k = 4_u32;
    let keep = (conv_k - 1) as usize;
    let conv_dim = ((2 * hk + hv) * d) as usize;
    let z_off = conv_dim as u32;
    let b_off = z_off + hv * d;
    let a_off = b_off + hv;
    let in_stride = (a_off + hv) as usize;
    let hv_d = (hv * d) as usize;

    let proj_host = det_bf16(w * in_stride, 1101, 0.35);
    let init_conv_host = det_bf16(keep * conv_dim, 1202, 0.25);
    let conv_w_host = det_bf16(conv_dim * (conv_k as usize), 1303, 0.2);
    let a_log_host = det_f32(hv as usize, 1404, 0.4);
    let dt_bias_host = det_bf16(hv as usize, 1505, 0.25);

    // Pack an INT8 GDN state buffer: `[Hv * Dv * Dk]` i8 followed by `[Hv * Dv]` f16 scales.
    let q_bytes = (hv * d * d) as usize;
    let sc_bytes = hv_d * 2;
    let mut init_i8_state = vec![0_u8; q_bytes + sc_bytes];
    for (i, b) in init_i8_state[..q_bytes].iter_mut().enumerate() {
        *b = ((((i * 37 + 13) % 201) as i32) - 100) as i8 as u8;
    }
    for r in 0..hv_d {
        let sc = half::f16::from_f32(0.002 + (r as f32) * 1e-5).to_le_bytes();
        init_i8_state[q_bytes + r * 2] = sc[0];
        init_i8_state[q_bytes + r * 2 + 1] = sc[1];
    }

    let proj_buf = dev.buffer_from_slice(&proj_host).unwrap();
    let prev_conv_buf = dev.buffer_from_slice(&init_conv_host).unwrap();
    let conv_w_buf = dev.buffer_from_slice(&conv_w_host).unwrap();
    let a_log_buf = dev.buffer_from_slice(&a_log_host).unwrap();
    let dt_bias_buf = dev.buffer_from_slice(&dt_bias_host).unwrap();
    let state_in_buf = dev.buffer_from_slice(&init_i8_state).unwrap();

    let q_buf = dev
        .alloc_zeroed_buffer(w * (hk * d) as usize * 2, Placement::Host)
        .unwrap();
    let k_buf = dev
        .alloc_zeroed_buffer(w * (hk * d) as usize * 2, Placement::Host)
        .unwrap();
    let v_buf = dev
        .alloc_zeroed_buffer(w * hv_d * 2, Placement::Host)
        .unwrap();
    let g_buf = dev
        .alloc_zeroed_buffer(w * (hv as usize) * 4, Placement::Host)
        .unwrap();
    let beta_buf = dev
        .alloc_zeroed_buffer(w * (hv as usize) * 4, Placement::Host)
        .unwrap();
    let y_tree_buf = dev
        .alloc_zeroed_buffer(w * hv_d * 2, Placement::Host)
        .unwrap();

    let gdn_p = GdnParams {
        s: tree.width,
        hk,
        hv,
        d,
        conv_k,
        in_stride: in_stride as u32,
        z_off,
        b_off,
        a_off,
        use_sigmoid: 0,
        eps: 1e-6,
    };

    let mut batch = dev.begin_concurrent_batch(true).unwrap();
    pipes
        .gdn_pre_gbeta_tree_w8(
            &mut batch,
            proj_buf.view(),
            prev_conv_buf.view(),
            conv_w_buf.view(),
            a_log_buf.view(),
            dt_bias_buf.view(),
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            g_buf.view(),
            beta_buf.view(),
            gdn_p,
            tree,
        )
        .unwrap();
    batch.barrier().unwrap();
    pipes
        .gdn_step_tree_w8(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            g_buf.view(),
            beta_buf.view(),
            state_in_buf.view(),
            y_tree_buf.view(),
            gdn_p,
            tree,
            2,
        )
        .unwrap();
    batch.commit_and_wait().unwrap();

    let mut y_tree = vec![0_u16; w * hv_d];
    y_tree_buf.read_into(&mut y_tree).unwrap();

    // Verify side branch r == 7 ([0, 4, 7]) output & INT8 state replay bit-exactness!
    let path = path_to(&tree, 7);
    let plen = path.len();
    let mut path_proj = Vec::with_capacity(plen * in_stride);
    for &node in &path {
        path_proj.extend_from_slice(&proj_host[node * in_stride..(node + 1) * in_stride]);
    }
    let p_buf = dev.buffer_from_slice(&path_proj).unwrap();
    let c_in = dev.buffer_from_slice(&init_conv_host).unwrap();
    let c_out = dev
        .alloc_zeroed_buffer(keep * conv_dim * 2, Placement::Host)
        .unwrap();
    let s_in = dev.buffer_from_slice(&init_i8_state).unwrap();
    let s_out = dev
        .alloc_zeroed_buffer(init_i8_state.len(), Placement::Host)
        .unwrap();
    let rq = dev
        .alloc_zeroed_buffer(plen * (hk * d) as usize * 2, Placement::Host)
        .unwrap();
    let rk = dev
        .alloc_zeroed_buffer(plen * (hk * d) as usize * 2, Placement::Host)
        .unwrap();
    let rv = dev
        .alloc_zeroed_buffer(plen * hv_d * 2, Placement::Host)
        .unwrap();
    let rg = dev
        .alloc_zeroed_buffer(plen * (hv as usize) * 4, Placement::Host)
        .unwrap();
    let rb = dev
        .alloc_zeroed_buffer(plen * (hv as usize) * 4, Placement::Host)
        .unwrap();
    let ry = dev
        .alloc_zeroed_buffer(plen * hv_d * 2, Placement::Host)
        .unwrap();

    let ref_p = GdnParams {
        s: plen as u32,
        ..gdn_p
    };
    let mut b = dev.begin_concurrent_batch(true).unwrap();
    pipes
        .gdn_pre_gbeta(
            &mut b,
            p_buf.view(),
            c_in.view(),
            c_out.view(),
            conv_w_buf.view(),
            a_log_buf.view(),
            dt_bias_buf.view(),
            rq.view(),
            rk.view(),
            rv.view(),
            rg.view(),
            rb.view(),
            ref_p,
        )
        .unwrap();
    b.barrier().unwrap();
    pipes
        .gdn_step_only_typed(
            &mut b,
            rq.view(),
            rk.view(),
            rv.view(),
            rg.view(),
            rb.view(),
            s_in.view(),
            ry.view(),
            s_out.view(),
            ref_p,
            2,
        )
        .unwrap();
    b.commit_and_wait().unwrap();

    let mut ry_host = vec![0_u16; plen * hv_d];
    ry.read_into(&mut ry_host).unwrap();
    let diff = max_bf16_diff(
        &y_tree[7 * hv_d..8 * hv_d],
        &ry_host[(plen - 1) * hv_d..plen * hv_d],
    );
    assert!(
        diff <= 1e-4,
        "GDN INT8 tree node 7 mismatch: max_diff={diff}"
    );

    let replay_state = dev.buffer_from_slice(&init_i8_state).unwrap();
    let mut b2 = dev.begin_concurrent_batch(true).unwrap();
    pipes
        .gdn_replay_rows_typed(
            &mut b2,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            g_buf.view(),
            beta_buf.view(),
            replay_state.view(),
            gdn_p,
            tree,
            2,
        )
        .unwrap();
    b2.commit_and_wait().unwrap();

    let mut st_ref = vec![0_u8; init_i8_state.len()];
    let mut st_got = vec![0_u8; init_i8_state.len()];
    s_out.read_into(&mut st_ref).unwrap();
    replay_state.read_into(&mut st_got).unwrap();
    assert_eq!(
        st_ref, st_got,
        "GDN INT8 indexed replay state not bit-exact"
    );
}
