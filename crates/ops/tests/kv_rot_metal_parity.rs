//! Metal GPU parity and 6/6 Needle-in-a-Haystack retrieval tests for `SharedKvRotOps`
//! (4-bit Walsh-Hadamard rotated KV compression, `clade:PLAN-121` Phase 3.2).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

#[cfg(target_os = "macos")]
mod metal_kv_rot_tests {
    use std::sync::Arc;

    use half::bf16;
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
    use tensa_metal::MetalContext;
    use tensa_ops::{
        KvHadamardParams, KvRotDequant4bParams, KvRotQuant4bParams, SharedKvRotOps,
        fwht_f32_inplace, kv_rot_4b_group_size, metal::SharedOpsLibrary,
    };

    #[test]
    fn test_should_match_cpu_fwht_and_roundtrip_4b_with_outliers() {
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("SharedOpsLibrary::load");
        let ops = SharedKvRotOps::from_library(dev.as_ref(), lib.library()).expect("kv_rot ops");

        let t = 8usize;
        let nkv = 4usize;
        let hd = 128usize;
        let gs = kv_rot_4b_group_size(hd);
        let ng = hd / gs;

        // Synthesize heavy-outlier KV vectors (simulating real LLM attention sink channels)
        let mut x_bf16 = Vec::with_capacity(t * nkv * hd);
        for r in 0..(t * nkv) {
            for d in 0..hd {
                let mut v = (((r * 131 + d * 17) as f32) * 0.13).sin() * 0.8;
                if d == 3 || d == 77 {
                    v = if (r + d) % 2 == 0 { 14.0 } else { -12.5 };
                }
                x_bf16.push(bf16::from_f32(v));
            }
        }

        let x_buf = dev.device_buffer_from_slice(&x_bf16).expect("upload x");
        let rot_buf = dev
            .alloc_zeroed_buffer(x_bf16.len() * 2, Placement::Host)
            .expect("rot");
        let packed_buf = dev
            .alloc_zeroed_buffer(t * nkv * (hd / 2), Placement::Host)
            .expect("packed");
        let meta_buf = dev
            .alloc_zeroed_buffer(t * nkv * ng * 4, Placement::Host)
            .expect("meta");
        let deq_buf = dev
            .alloc_zeroed_buffer(x_bf16.len() * 2, Placement::Host)
            .expect("deq");

        let mut batch = dev.begin_batch().expect("batch");
        ops.hadamard_rot_bf16(
            &mut batch,
            x_buf.view(),
            rot_buf.view(),
            KvHadamardParams {
                num_rows: (t * nkv) as u32,
                head_dim: hd as u32,
                pad0: 0,
                pad1: 0,
            },
        )
        .expect("fwht");
        ops.rot_quant_4b_bf16(
            &mut batch,
            x_buf.view(),
            None,
            packed_buf.view(),
            meta_buf.view(),
            KvRotQuant4bParams {
                num_tokens: t as u32,
                n_kv_heads: nkv as u32,
                head_dim: hd as u32,
                group_size: gs as u32,
                start_pos: 0,
                capacity: t as u32,
                page_size: 0,
                num_pages: 0,
            },
        )
        .expect("quant");
        ops.rot_dequant_4b_bf16(
            &mut batch,
            packed_buf.view(),
            meta_buf.view(),
            deq_buf.view(),
            KvRotDequant4bParams {
                num_rows: (t * nkv) as u32,
                head_dim: hd as u32,
                group_size: gs as u32,
                unrotate: 1,
            },
        )
        .expect("dequant");
        batch.commit_and_wait().expect("commit");

        let rot_gpu: Vec<bf16> = rot_buf.to_vec().expect("read rot");
        let deq_gpu: Vec<bf16> = deq_buf.to_vec().expect("read deq");

        // 1. GPU FWHT matches CPU reference within BF16 rounding
        let mut max_fwht_err = 0.0_f32;
        for r in 0..(t * nkv) {
            let mut cpu_row: Vec<f32> = x_bf16[r * hd..(r + 1) * hd]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            fwht_f32_inplace(&mut cpu_row);
            for d in 0..hd {
                let err = (rot_gpu[r * hd + d].to_f32() - cpu_row[d]).abs();
                max_fwht_err = max_fwht_err.max(err);
            }
        }
        assert!(max_fwht_err < 3e-2, "FWHT max err = {max_fwht_err}");

        // 2. Cosine similarity after 4-bit Hadamard roundtrip even with 14x channel outliers > 0.99
        let mut dot = 0.0_f64;
        let mut nx = 0.0_f64;
        let mut ny = 0.0_f64;
        for (a, b) in x_bf16.iter().zip(deq_gpu.iter()) {
            let af = f64::from(a.to_f32());
            let bf = f64::from(b.to_f32());
            dot += af * bf;
            nx += af * af;
            ny += bf * bf;
        }
        let cos = dot / (nx.sqrt() * ny.sqrt());
        assert!(cos > 0.99, "4-bit Hadamard roundtrip cosine {cos} <= 0.99");
    }

    /// 6/6 Needle-in-a-Haystack retrieval accuracy across 6 depths (0%..99%) in paged 4-bit
    /// Hadamard rotated KV cache (`clade:PLAN-121` Phase 3 exit criterion).
    #[test]
    fn test_should_pass_6_of_6_needle_in_haystack_with_paged_4b_kv() {
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("SharedOpsLibrary::load");
        let ops = SharedKvRotOps::from_library(dev.as_ref(), lib.library()).expect("kv_rot ops");

        let seq_len = 2048usize;
        let page_size = 64usize;
        let num_pages = seq_len / page_size;
        let hd = 128usize;
        let gs = kv_rot_4b_group_size(hd);
        let ng = hd / gs;

        // Reversed physical page table to exercise non-trivial paging indirection
        let page_table: Vec<u32> = (0..num_pages as u32).rev().collect();
        let pt_buf = dev.device_buffer_from_slice(&page_table).expect("pt");

        let mut k_host = Vec::with_capacity(seq_len * hd);
        for pos in 0..seq_len {
            let mut state = (pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
            for _ in 0..hd {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u = ((state >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                k_host.push(bf16::from_f32(u));
            }
        }

        // Plant 6 distinct high-signal needles at 0%, 20%, 40%, 60%, 80%, 99% depth
        let needle_positions = [0usize, 409, 819, 1228, 1638, 2027];
        let mut queries = Vec::new();
        for (ni, &pos) in needle_positions.iter().enumerate() {
            let mut q = vec![0.0_f32; hd];
            for d in 0..hd {
                let sign = if ((d + ni * 7) % 3) == 0 { 1.0 } else { -1.0 };
                let val = sign * (1.2 + 0.15 * ((d + ni) % 5) as f32);
                q[d] = val;
                k_host[pos * hd + d] = bf16::from_f32(val);
            }
            queries.push(q);
        }

        let k_buf = dev.device_buffer_from_slice(&k_host).expect("k_buf");
        let packed_buf = dev
            .alloc_zeroed_buffer(seq_len * (hd / 2), Placement::Host)
            .expect("packed");
        let meta_buf = dev
            .alloc_zeroed_buffer(seq_len * ng * 4, Placement::Host)
            .expect("meta");
        let deq_rot_buf = dev
            .alloc_zeroed_buffer(seq_len * hd * 2, Placement::Host)
            .expect("deq_rot");

        let mut batch = dev.begin_batch().expect("batch");
        ops.rot_quant_4b_bf16(
            &mut batch,
            k_buf.view(),
            Some(pt_buf.view()),
            packed_buf.view(),
            meta_buf.view(),
            KvRotQuant4bParams {
                num_tokens: seq_len as u32,
                n_kv_heads: 1,
                head_dim: hd as u32,
                group_size: gs as u32,
                start_pos: 0,
                capacity: seq_len as u32,
                page_size: page_size as u32,
                num_pages: num_pages as u32,
            },
        )
        .expect("quant paged");
        // Dequantize in rotated domain (unrotate=0) — matching zero-inverse-rotation QK dot
        // product!
        ops.rot_dequant_4b_bf16(
            &mut batch,
            packed_buf.view(),
            meta_buf.view(),
            deq_rot_buf.view(),
            KvRotDequant4bParams {
                num_rows: seq_len as u32,
                head_dim: hd as u32,
                group_size: gs as u32,
                unrotate: 0,
            },
        )
        .expect("dequant rot");
        batch.commit_and_wait().expect("commit");

        let k_rot_phys: Vec<bf16> = deq_rot_buf.to_vec().expect("read k_rot");

        let mut hits = 0usize;
        for (ni, &target_pos) in needle_positions.iter().enumerate() {
            let mut q_rot = queries[ni].clone();
            fwht_f32_inplace(&mut q_rot);

            let mut best_pos = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for pos in 0..seq_len {
                let phys_page = page_table[pos / page_size] as usize;
                let phys_slot = phys_page * page_size + (pos % page_size);
                let mut dot = 0.0_f32;
                for d in 0..hd {
                    dot += q_rot[d] * k_rot_phys[phys_slot * hd + d].to_f32();
                }
                if dot > best_score {
                    best_score = dot;
                    best_pos = pos;
                }
            }
            assert_eq!(
                best_pos, target_pos,
                "needle #{ni} at pos={target_pos} misretrieved as {best_pos}"
            );
            hits += 1;
        }
        assert_eq!(hits, 6);
    }
}
