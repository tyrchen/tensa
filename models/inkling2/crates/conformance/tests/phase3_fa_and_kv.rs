//! Phase 3.1 & 3.2 conformance tests (`clade:PLAN-121`):
//! - Direct numerical equivalence of fused `relbias_fa_{prefill,decode}_bf16` (Ring SWA wrap +
//!   Split-KV Paged Full) against the Phase 2 reference `relbias_attn_bf16` (`max_abs_diff <=
//!   5e-3`);
//! - 131K context GPU memory budget checks (`<= 4.6 GiB` BF16, `<= 1.5 GiB` RotQ4);
//! - End-to-end `Inkling2Model` inference with `KvPrecision::RotQ4`, multi-page pool growth (`> 64`
//!   tokens), and `truncate()` page reclamation.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::disallowed_methods)]

#[cfg(target_os = "macos")]
mod phase3_metal_tests {
    use std::sync::Arc;

    use half::bf16;
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
    use tensa_inkling2::{
        InkKvAppendPagedParams, InkRelBiasAttnParams, InkRelBiasFaParams, Inkling2Backend,
        Inkling2Config, Inkling2Model, KV_PAGE_SIZE, KvPrecision, LoopedSchedule, MAX_FA_SPLITS,
        estimate_cache_memory_bytes,
    };
    use tensa_metal::MetalContext;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn det_bf16(seed: u64, n: usize, scale: f32) -> Vec<bf16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                bf16::from_f32(u * scale)
            })
            .collect()
    }

    fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    /// Verifies 131K context KV+SConv memory budgets for official `Inkling-2-Mini` dimensions
    /// (`clade:PLAN-121` Phase 3 exit criterion: BF16 <= 4.6 GiB, RotQ4 <= 1.5 GiB).
    #[test]
    fn test_should_meet_131k_memory_budgets_for_inkling2_mini() {
        let cfg_json = r#"{
          "model_type": "inkling2_loop",
          "eos_token_id": 200006,
          "text_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "model_max_length": 1048576,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "d_rel": 16,
            "rel_extent": 1024,
            "sliding_window_size": 1024,
            "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
            "sconv_kernel_size": 4,
            "n_layers_per_attn_res_block": 6,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "intermediate_size": 1152,
            "loop_config": {
              "core_start": 6,
              "core_end": 18,
              "num_passes": 3,
              "gate_rank": 64
            }
          }
        }"#;
        let cfg: Inkling2Config = serde_json::from_str(cfg_json).expect("parse official config");
        cfg.validate().expect("valid official config");
        let schedule = LoopedSchedule::from_config(&cfg.text_config).expect("schedule");

        let bf16_bytes =
            estimate_cache_memory_bytes(&cfg.text_config, &schedule, 131_072, KvPrecision::Bf16);
        let q4_bytes =
            estimate_cache_memory_bytes(&cfg.text_config, &schedule, 131_072, KvPrecision::RotQ4);

        assert!(
            bf16_bytes <= (46 * GIB) / 10,
            "131K BF16 KV budget exceeded: {:.2} GiB > 4.60 GiB",
            bf16_bytes as f64 / GIB as f64
        );
        assert!(
            q4_bytes <= (15 * GIB) / 10,
            "131K RotQ4 KV budget exceeded: {:.2} GiB > 1.50 GiB",
            q4_bytes as f64 / GIB as f64
        );
        eprintln!(
            "131K Inkling-2-Mini KV+SConv footprint: BF16={:.2} GiB (<=4.60), RotQ4={:.2} GiB \
             (<=1.50)",
            bf16_bytes as f64 / GIB as f64,
            q4_bytes as f64 / GIB as f64
        );
    }

    /// Direct kernel parity: fused Split-KV Decode & Tiled Prefill FA (with reversed Paged Full
    /// page table AND SWA ring wrap-around) vs Phase 2 reference `relbias_attn_bf16`
    /// (`max_abs_diff <= 5e-3`).
    #[test]
    fn test_should_match_fused_fa_split_kv_and_ring_against_reference() {
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let (_, _, _, kernels, fa_kernels) = dev.load_inkling2_ops().expect("load ops");

        let kv_len = 320usize; // 5 pages of 64; triggers multi-split decode (4 splits)
        let q_len = 8usize;
        let nh = 8usize;
        let nkv = 2usize;
        let hd = 64usize;
        let dr = 16usize;
        let ext = 64usize;
        let swa_win = 48usize;
        let ring_cap = 64usize; // Forces ring wrap-around over 320 tokens!
        let num_pages = kv_len.div_ceil(KV_PAGE_SIZE);
        let scale = 1.0_f32 / (hd as f32).sqrt();

        let k_all = det_bf16(0x1111, kv_len * nkv * hd, 0.4);
        let v_all = det_bf16(0x2222, kv_len * nkv * hd, 0.4);
        let q_pref = det_bf16(0x3333, q_len * nh * hd, 0.4);
        let r_pref = det_bf16(0x4444, q_len * nh * dr, 0.3);
        let prel = det_bf16(0x5555, ext * dr, 0.2);
        let sink = det_f32(0x6666, q_len * nh, 0.3);

        let k_ref = dev.device_buffer_from_slice(&k_all).expect("k_ref");
        let v_ref = dev.device_buffer_from_slice(&v_all).expect("v_ref");
        let q_buf = dev.device_buffer_from_slice(&q_pref).expect("q");
        let r_buf = dev.device_buffer_from_slice(&r_pref).expect("r");
        let prel_buf = dev.device_buffer_from_slice(&prel).expect("prel");
        let sink_buf = dev.device_buffer_from_slice(&sink).expect("sink");

        // 1. Paged Full Split-KV Decode (reversed page table!) at q_offset = kv_len - 1
        let page_table: Vec<u32> = (0..num_pages as u32).rev().collect();
        let pt_buf = dev.device_buffer_from_slice(&page_table).expect("pt");
        let k_paged = dev
            .alloc_zeroed_buffer(num_pages * KV_PAGE_SIZE * nkv * hd * 2, Placement::Device)
            .expect("kp");
        let v_paged = dev
            .alloc_zeroed_buffer(num_pages * KV_PAGE_SIZE * nkv * hd * 2, Placement::Device)
            .expect("vp");
        let po = dev
            .alloc_zeroed_buffer(nh * MAX_FA_SPLITS * hd * 4, Placement::Device)
            .expect("po");
        let pm = dev
            .alloc_zeroed_buffer(nh * MAX_FA_SPLITS * 4, Placement::Device)
            .expect("pm");
        let pl = dev
            .alloc_zeroed_buffer(nh * MAX_FA_SPLITS * 4, Placement::Device)
            .expect("pl");

        let out_ref_dec = dev
            .alloc_zeroed_buffer(nh * hd * 2, Placement::Host)
            .expect("out_ref_dec");
        let out_fa_dec = dev
            .alloc_zeroed_buffer(nh * hd * 2, Placement::Host)
            .expect("out_fa_dec");

        let mut batch = dev.begin_batch().expect("batch");
        fa_kernels
            .kv_append_ring_paged_bf16(
                &mut batch,
                k_ref.view(),
                v_ref.view(),
                Some(pt_buf.view()),
                k_paged.view(),
                v_paged.view(),
                InkKvAppendPagedParams {
                    num_tokens: kv_len as u32,
                    n_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    start_pos: 0,
                    capacity: (num_pages * KV_PAGE_SIZE) as u32,
                    page_size: KV_PAGE_SIZE as u32,
                    num_pages: num_pages as u32,
                    pad: 0,
                },
            )
            .expect("append paged");
        kernels
            .relbias_attn_bf16(
                &mut batch,
                q_buf.slice(0, nh * hd * 2).expect("q0"),
                k_ref.view(),
                v_ref.view(),
                r_buf.slice(0, nh * dr * 2).expect("r0"),
                prel_buf.view(),
                sink_buf.slice(0, nh * 4).expect("s0"),
                out_ref_dec.view(),
                InkRelBiasAttnParams {
                    q_len: 1,
                    kv_len: kv_len as u32,
                    q_offset: (kv_len - 1) as u32,
                    n_heads: nh as u32,
                    n_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    d_rel: dr as u32,
                    rel_extent: ext as u32,
                    swa_window: 0,
                    scale,
                },
            )
            .expect("ref dec");
        fa_kernels
            .relbias_fa_decode_bf16(
                &mut batch,
                q_buf.slice(0, nh * hd * 2).expect("q0"),
                k_paged.view(),
                v_paged.view(),
                Some(pt_buf.view()),
                r_buf.slice(0, nh * dr * 2).expect("r0"),
                prel_buf.view(),
                sink_buf.slice(0, nh * 4).expect("s0"),
                po.view(),
                pm.view(),
                pl.view(),
                out_fa_dec.view(),
                InkRelBiasFaParams {
                    q_len: 1,
                    kv_len: kv_len as u32,
                    q_offset: (kv_len - 1) as u32,
                    n_heads: nh as u32,
                    n_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    d_rel: dr as u32,
                    rel_extent: ext as u32,
                    swa_window: 0,
                    kv_capacity: (num_pages * KV_PAGE_SIZE) as u32,
                    page_size: KV_PAGE_SIZE as u32,
                    num_pages: num_pages as u32,
                    num_splits: 8,
                    group_size: 0,
                    scale,
                    pad: 0,
                },
            )
            .expect("fa dec");

        // 2. SWA Ring wrap-around Prefill (q_len = 8 at offset = kv_len - q_len)
        let k_ring = dev
            .alloc_zeroed_buffer(ring_cap * nkv * hd * 2, Placement::Device)
            .expect("kr");
        let v_ring = dev
            .alloc_zeroed_buffer(ring_cap * nkv * hd * 2, Placement::Device)
            .expect("vr");
        let hist_len = kv_len - q_len;
        let out_ref_swa = dev
            .alloc_zeroed_buffer(q_len * nh * hd * 2, Placement::Host)
            .expect("out_ref_swa");
        let out_fa_swa = dev
            .alloc_zeroed_buffer(q_len * nh * hd * 2, Placement::Host)
            .expect("out_fa_swa");

        fa_kernels
            .kv_append_ring_paged_bf16(
                &mut batch,
                k_ref.slice(0, hist_len * nkv * hd * 2).expect("kh"),
                v_ref.slice(0, hist_len * nkv * hd * 2).expect("vh"),
                None,
                k_ring.view(),
                v_ring.view(),
                InkKvAppendPagedParams {
                    num_tokens: hist_len as u32,
                    n_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    start_pos: 0,
                    capacity: ring_cap as u32,
                    page_size: 0,
                    num_pages: 0,
                    pad: 0,
                },
            )
            .expect("append ring");
        kernels
            .relbias_attn_bf16(
                &mut batch,
                q_buf.view(),
                k_ref.view(),
                v_ref.view(),
                r_buf.view(),
                prel_buf.view(),
                sink_buf.view(),
                out_ref_swa.view(),
                InkRelBiasAttnParams {
                    q_len: q_len as u32,
                    kv_len: kv_len as u32,
                    q_offset: hist_len as u32,
                    n_heads: nh as u32,
                    n_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    d_rel: dr as u32,
                    rel_extent: ext as u32,
                    swa_window: swa_win as u32,
                    scale,
                },
            )
            .expect("ref swa");
        fa_kernels
            .relbias_fa_prefill_bf16(
                &mut batch,
                q_buf.view(),
                k_ring.view(),
                v_ring.view(),
                k_ref
                    .slice(hist_len * nkv * hd * 2, q_len * nkv * hd * 2)
                    .expect("kin"),
                v_ref
                    .slice(hist_len * nkv * hd * 2, q_len * nkv * hd * 2)
                    .expect("vin"),
                None,
                r_buf.view(),
                prel_buf.view(),
                sink_buf.view(),
                out_fa_swa.view(),
                InkRelBiasFaParams {
                    q_len: q_len as u32,
                    kv_len: kv_len as u32,
                    q_offset: hist_len as u32,
                    n_heads: nh as u32,
                    n_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    d_rel: dr as u32,
                    rel_extent: ext as u32,
                    swa_window: swa_win as u32,
                    kv_capacity: ring_cap as u32,
                    page_size: 0,
                    num_pages: 0,
                    num_splits: 1,
                    group_size: 0,
                    scale,
                    pad: 0,
                },
            )
            .expect("fa swa");
        batch.commit_and_wait().expect("commit");

        let ref_dec: Vec<bf16> = out_ref_dec.to_vec().expect("rd");
        let fa_dec: Vec<bf16> = out_fa_dec.to_vec().expect("fd");
        let dec_mad = ref_dec
            .iter()
            .zip(fa_dec.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            dec_mad <= 5e-3,
            "Split-KV Paged Full FA decode mismatch vs reference: {dec_mad:.4e}"
        );

        let ref_swa: Vec<bf16> = out_ref_swa.to_vec().expect("rs");
        let fa_swa: Vec<bf16> = out_fa_swa.to_vec().expect("fs");
        let swa_mad = ref_swa
            .iter()
            .zip(fa_swa.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            swa_mad <= 5e-3,
            "Ring SWA wrap-around FA prefill mismatch vs reference: {swa_mad:.4e}"
        );
    }

    /// Verifies end-to-end `Inkling2Model` inference under `KvPrecision::RotQ4`, multi-page pool
    /// growth (> 64 tokens), and `truncate()` page reclamation.
    #[test]
    fn test_should_run_end_to_end_rot_q4_kv_and_page_reclamation() {
        let fixture_dir =
            std::path::PathBuf::from(std::env::var("TENSA_INKLING2_GOLDEN_DIR").unwrap_or_else(
                |_| "/tmp/tensa-spikes/inkling2-phase0/synthetic_golden".to_owned(),
            ));
        if !fixture_dir.join("model.safetensors").exists() {
            return;
        }
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let model = Inkling2Model::load_official(Arc::clone(&dev), &fixture_dir).expect("load");

        let prompt = [1_u32, 7, 23, 42, 11, 88, 3, 19, 105, 64];
        let mut cache_bf16 = model
            .alloc_cache_with_precision(192, KvPrecision::Bf16)
            .expect("bf16 cache");
        let mut cache_q4 = model
            .alloc_cache_with_precision(192, KvPrecision::RotQ4)
            .expect("q4 cache");

        let out_bf16 = model
            .forward_tokens_last_logits(&prompt, &mut cache_bf16, false)
            .expect("bf16 prefill");
        let out_q4 = model
            .forward_tokens_last_logits(&prompt, &mut cache_q4, false)
            .expect("q4 prefill");
        let l_bf16 = out_bf16.last_logits();
        let l_q4 = out_q4.last_logits();
        assert_eq!(l_bf16.len(), l_q4.len());
        assert!(l_q4.iter().all(|v| v.is_finite()));
        let dot: f64 = l_bf16
            .iter()
            .zip(l_q4.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let n_a: f64 = l_bf16
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt();
        let n_b: f64 = l_q4
            .iter()
            .map(|&b| f64::from(b) * f64::from(b))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (n_a * n_b).max(1e-12);
        assert!(
            cos > 0.99,
            "RotQ4 logits cosine similarity vs BF16 too low: cos={cos:.6}"
        );

        // Push past KV_PAGE_SIZE (64) to exercise on-demand paged pool mapping & growth
        let extra: Vec<u32> = (0..130).map(|i| ((i * 13 + 5) % 115) as u32).collect();
        let after_extra = model
            .forward_tokens_last_logits(&extra, &mut cache_q4, false)
            .expect("q4 long prefill");
        assert_eq!(cache_q4.committed_len(), 140);
        assert!(after_extra.last_logits().iter().all(|v| v.is_finite()));

        // Decode 1 token at pos = 140 (triggers multi-split RotQ4 decode!)
        let next_tok = after_extra.greedy_next_token().expect("next");
        let dec = model
            .forward_tokens_last_logits(&[next_tok], &mut cache_q4, false)
            .expect("q4 decode");
        assert_eq!(cache_q4.committed_len(), 141);
        assert!(dec.last_logits().iter().all(|v| v.is_finite()));

        // Truncate back to 30 tokens -> Full slots should reclaim pages above ceil(30/64) = 1
        cache_q4.truncate(30).expect("truncate");
        assert_eq!(cache_q4.committed_len(), 30);
        for s in 0..model.schedule().num_cache_slots() {
            let slot_idx = tensa_inkling2::CacheSlotIdx(s as u16);
            let slot = cache_q4.kv_slot(slot_idx).expect("slot");
            if !model.schedule().slot_attn_kinds()[s].is_sliding() {
                assert_eq!(slot.mapped_pages(), 1);
            }
        }

        // P0-2 regression: writing beyond SWA_RING_SLACK after snapshot() MUST invalidate rollback
        // so callers never silently attend over wrapped SWA ring garbage.
        cache_q4.reset(dev.as_ref()).expect("reset");
        let _ = model
            .forward_tokens_last_logits(&prompt, &mut cache_q4, false)
            .expect("prefill for wrap check");
        cache_q4
            .snapshot(dev.as_ref(), model.kernels())
            .expect("snapshot");
        let wrap_tokens: Vec<u32> = (0..(tensa_inkling2::SWA_RING_SLACK + 8))
            .map(|i| ((i * 7 + 1) % 115) as u32)
            .collect();
        let _ = model
            .forward_tokens_last_logits(&wrap_tokens, &mut cache_q4, false)
            .expect("advance past SWA ring slack");
        let rb = cache_q4.rollback_to_snapshot(dev.as_ref(), model.kernels());
        assert!(
            rb.is_err(),
            "rollback_to_snapshot MUST fail once SWA ring wrapped past SWA_RING_SLACK"
        );
    }
}
