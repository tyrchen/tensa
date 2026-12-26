//! Statistical and greedy parity tests for batched speculative draft + exact rejection
//! sampling (`clade:RFC-129` M2).
//!
//! Verifies:
//! 1. Exact greedy equivalence when `inv_temp <= 0.0` (both accept and reject paths).
//! 2. Lossless marginal distribution equivalence via a 32,000-sample Monte Carlo Pearson
//!    chi-squared test against an analytical target distribution under a deliberately mismatched
//!    draft distribution (exercising acceptance, rejection, and Gumbel-Max residual resampling).

use half::bf16;
use tensa_qwen4_backend::{
    BatchedMtpSampleParams, BatchedSampleSlotDesc, CommandList, DeviceBuffer, MTP_SPARSE_DIST_M,
    Placement, Qwen4Backend, Qwen4Kernels,
};

fn run_stochastic_mtp_parity<B: Qwen4Backend>(ctx: B) -> Result<(), Box<dyn std::error::Error>> {
    let pipes = Qwen4Kernels::load(&ctx)?;

    // --- 1. Exact Greedy Equivalence (inv_temp = 0.0) ---
    {
        let b = 4_u32;
        let v = 32_u32;
        let mut draft_logits = vec![bf16::from_f32(-5.0); (b * v) as usize];
        let mut target_logits = vec![bf16::from_f32(-5.0); (b * v) as usize];
        // Slot 0 & 2 match argmax; slot 1 & 3 disagree.
        let draft_peaks = [3_usize, 7, 15, 22];
        let target_peaks = [3_usize, 11, 15, 29];
        for s in 0..b as usize {
            draft_logits[s * v as usize + draft_peaks[s]] = bf16::from_f32(4.0);
            target_logits[s * v as usize + target_peaks[s]] = bf16::from_f32(4.0);
        }
        let slots = vec![
            BatchedSampleSlotDesc {
                inv_temp: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                top_k: 0,
                rng_seed: 42,
                ..BatchedSampleSlotDesc::default()
            };
            b as usize
        ];
        let d_logits_buf = ctx.buffer_from_slice(&draft_logits)?;
        let t_logits_buf = ctx.buffer_from_slice(&target_logits)?;
        let slots_buf = ctx.buffer_from_slice(&slots)?;
        let draft_ids = ctx.alloc_zeroed_buffer(b as usize * 4, Placement::Host)?;
        let draft_dist = ctx.alloc_zeroed_buffer(
            b as usize * (MTP_SPARSE_DIST_M as usize) * 8,
            Placement::Device,
        )?;
        let out_toks = ctx.alloc_zeroed_buffer(b as usize * 4, Placement::Host)?;
        let out_acc = ctx.alloc_zeroed_buffer(b as usize * 4, Placement::Host)?;

        let mut batch = ctx.begin_batch()?;
        pipes.mtp_draft_sample_batched(
            &mut batch,
            d_logits_buf.view(),
            slots_buf.view(),
            None,
            draft_ids.view(),
            draft_dist.view(),
            BatchedMtpSampleParams {
                b,
                v,
                use_vocab_map: 0,
                sparse_m: MTP_SPARSE_DIST_M,
                stage_salt: 0x11,
                mode: 0,
            },
        )?;
        batch.barrier()?;
        pipes.mtp_verify_sample_batched(
            &mut batch,
            t_logits_buf.view(),
            slots_buf.view(),
            None,
            draft_ids.view(),
            draft_dist.view(),
            out_toks.view(),
            out_acc.view(),
            BatchedMtpSampleParams {
                b,
                v,
                use_vocab_map: 0,
                sparse_m: MTP_SPARSE_DIST_M,
                stage_salt: 0x33,
                mode: 1,
            },
        )?;
        batch.commit_and_wait()?;

        let mut got_draft = vec![0_u32; b as usize];
        let mut got_toks = vec![0_u32; b as usize];
        let mut got_acc = vec![0_u32; b as usize];
        draft_ids.read_into(&mut got_draft)?;
        out_toks.read_into(&mut got_toks)?;
        out_acc.read_into(&mut got_acc)?;

        assert_eq!(got_draft, vec![3, 7, 15, 22]);
        assert_eq!(got_toks, vec![3, 11, 15, 29]);
        assert_eq!(got_acc, vec![1, 0, 1, 0]);
    }

    // --- 2. Monte Carlo Lossless Distribution Verification (32,000 samples, chi-squared) ---
    {
        let b = 64_u32;
        let v = 8_u32;
        let rounds = 500_u32; // 64 * 500 = 32,000 samples
        let temp = 0.8_f32;
        let inv_temp = 1.0 / temp;

        // Deliberately mismatched draft vs target logits across 8 tokens so some tokens have
        // q > p (triggers rejection & residual Gumbel-Max) and others have q < p (always accept
        // plus residual mass recovery).
        let target_raw: [f32; 8] = [2.2, 1.8, 1.4, 1.1, 0.8, 0.5, 0.2, 0.0];
        let draft_raw: [f32; 8] = [1.0, 2.5, 0.4, 1.9, 1.6, 0.1, 0.9, 0.7];

        // Exact BF16-rounded target distribution p(v).
        let target_bf16: Vec<bf16> = target_raw.iter().map(|&x| bf16::from_f32(x)).collect();
        let draft_bf16: Vec<bf16> = draft_raw.iter().map(|&x| bf16::from_f32(x)).collect();
        let max_t = target_bf16
            .iter()
            .map(|x| x.to_f32())
            .fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f64> = target_bf16
            .iter()
            .map(|x| f64::from(((x.to_f32() - max_t) * inv_temp).exp()))
            .collect();
        let w_sum: f64 = weights.iter().sum();
        let expected_p: Vec<f64> = weights.iter().map(|&w| w / w_sum).collect();

        let mut d_logits_host = Vec::with_capacity((b * v) as usize);
        let mut t_logits_host = Vec::with_capacity((b * v) as usize);
        for _ in 0..b {
            d_logits_host.extend_from_slice(&draft_bf16);
            t_logits_host.extend_from_slice(&target_bf16);
        }
        let d_logits_buf = ctx.buffer_from_slice(&d_logits_host)?;
        let t_logits_buf = ctx.buffer_from_slice(&t_logits_host)?;
        let mut slots_buf = ctx.alloc_zeroed_buffer(
            b as usize * std::mem::size_of::<BatchedSampleSlotDesc>(),
            Placement::Host,
        )?;
        let draft_ids = ctx.alloc_zeroed_buffer(b as usize * 4, Placement::Device)?;
        let draft_dist = ctx.alloc_zeroed_buffer(
            b as usize * (MTP_SPARSE_DIST_M as usize) * 8,
            Placement::Device,
        )?;
        let out_toks = ctx.alloc_zeroed_buffer(b as usize * 4, Placement::Host)?;
        let out_acc = ctx.alloc_zeroed_buffer(b as usize * 4, Placement::Host)?;

        let mut counts = [0_u64; 8];
        let mut total_accepted = 0_u64;
        let mut slot_descs = vec![BatchedSampleSlotDesc::default(); b as usize];
        let mut got_toks = vec![0_u32; b as usize];
        let mut got_acc = vec![0_u32; b as usize];

        for r in 0..rounds {
            for (i, sd) in slot_descs.iter_mut().enumerate() {
                *sd = BatchedSampleSlotDesc {
                    inv_temp,
                    top_p: 1.0,
                    min_p: 0.0,
                    top_k: 0,
                    rng_seed: (r * b + i as u32)
                        .wrapping_mul(2_654_435_761)
                        .wrapping_add(1),
                    ..BatchedSampleSlotDesc::default()
                };
            }
            slots_buf.write_slice(&slot_descs)?;
            let mut batch = ctx.begin_batch()?;
            pipes.mtp_draft_sample_batched(
                &mut batch,
                d_logits_buf.view(),
                slots_buf.view(),
                None,
                draft_ids.view(),
                draft_dist.view(),
                BatchedMtpSampleParams {
                    b,
                    v,
                    use_vocab_map: 0,
                    sparse_m: MTP_SPARSE_DIST_M,
                    stage_salt: 0x11,
                    mode: 0,
                },
            )?;
            batch.barrier()?;
            pipes.mtp_verify_sample_batched(
                &mut batch,
                t_logits_buf.view(),
                slots_buf.view(),
                None,
                draft_ids.view(),
                draft_dist.view(),
                out_toks.view(),
                out_acc.view(),
                BatchedMtpSampleParams {
                    b,
                    v,
                    use_vocab_map: 0,
                    sparse_m: MTP_SPARSE_DIST_M,
                    stage_salt: 0x33,
                    mode: 1,
                },
            )?;
            batch.commit_and_wait()?;

            out_toks.read_into(&mut got_toks)?;
            out_acc.read_into(&mut got_acc)?;
            for (&tok, &acc) in got_toks.iter().zip(got_acc.iter()) {
                assert!((tok as usize) < 8, "out-of-range sampled token {tok}");
                counts[tok as usize] += 1;
                total_accepted += u64::from(acc);
            }
        }

        let n_total = f64::from(b * rounds);
        let mut chi2 = 0.0_f64;
        for i in 0..8 {
            let expected = expected_p[i] * n_total;
            let diff = (counts[i] as f64) - expected;
            chi2 += (diff * diff) / expected;
        }
        let accept_rate = (total_accepted as f64) / n_total;
        // Both acceptance and rejection paths must have been heavily exercised.
        assert!(
            accept_rate > 0.35 && accept_rate < 0.85,
            "unexpected accept rate {accept_rate:.4}"
        );
        // df = 7: p=0.01 critical value is 18.48; unbiased distribution typically yields chi2 < 14.
        assert!(
            chi2 < 18.48,
            "speculative sampling distribution biased! chi2={chi2:.3} counts={counts:?} \
             expected={expected_p:?} accept_rate={accept_rate:.4}"
        );
    }

    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_preserve_exact_distribution_stochastic_mtp_metal()
-> Result<(), Box<dyn std::error::Error>> {
    use tensa_core::Backend;
    let ctx = tensa_metal::MetalContext::open()?;
    run_stochastic_mtp_parity(ctx)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU with CUDA driver"]
fn test_should_preserve_exact_distribution_stochastic_mtp_cuda()
-> Result<(), Box<dyn std::error::Error>> {
    use tensa_core::Backend;
    let ctx = tensa_cuda::CudaContext::open()?;
    run_stochastic_mtp_parity(ctx)
}
