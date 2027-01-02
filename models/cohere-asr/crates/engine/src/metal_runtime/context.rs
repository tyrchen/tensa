//! Thin zero-`unsafe` GPU context wrapper over [`tensa_model_kit::runtime`] (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

use tensa_model_kit::runtime::ModelGpuRuntime;
pub use tensa_model_kit::runtime::{
    ActiveBatch as CommandBatch, ActiveBuffer as MetalBuffer, ActiveBufferSlice as BufferSlice,
    ActiveDeviceContext as DeviceContext, ActiveKernel as ComputePipeline,
    ActiveResidencySet as MetalResidencySet, ActiveScratchArena as ScratchArena,
};

#[cfg(feature = "cuda")]
use crate::metal_runtime::COHERE_TRANSCRIBE_CUDA_BUNDLE;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use crate::metal_runtime::COHERE_TRANSCRIBE_METALLIB;
use crate::metal_runtime::MetalError;

/// Shared GPU context paired with Cohere Transcribe's namespace-isolated shader library.
#[derive(Debug)]
pub struct MetalContext(ModelGpuRuntime);

impl Deref for MetalContext {
    type Target = ModelGpuRuntime;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl MetalContext {
    /// Opens a standalone default GPU context and loads Cohere Transcribe's embedded shader
    /// library.
    ///
    /// # Errors
    /// Returns [`MetalError`] if device initialization or shader library loading fails.
    pub fn new() -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::open_cuda(&COHERE_TRANSCRIBE_CUDA_BUNDLE)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt =
            ModelGpuRuntime::open_metal(&COHERE_TRANSCRIBE_METALLIB, "ctc_head_nax_f32", None)?;
        Ok(Self(rt))
    }

    /// Binds Cohere Transcribe's shader library onto a shared [`DeviceContext`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<DeviceContext>) -> Result<Self, MetalError> {
        #[cfg(feature = "cuda")]
        let rt = ModelGpuRuntime::from_shared_cuda(shared, &COHERE_TRANSCRIBE_CUDA_BUNDLE)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let rt = ModelGpuRuntime::from_shared_metal(
            shared,
            &COHERE_TRANSCRIBE_METALLIB,
            "ctc_head_nax_f32",
        )?;
        Ok(Self(rt))
    }

    /// Creates a new incremental [`MetalResidencySet`] builder.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on [`MetalResidencySet::commit`].
    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
    ) -> Result<MetalResidencySet, MetalError> {
        Ok(self.0.new_residency_set(initial_capacity))
    }
}

#[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
#[allow(clippy::expect_used)]
mod tests {
    use half::bf16;

    use super::*;
    use crate::metal_runtime::ops::MetalOps;

    #[test]
    fn test_should_load_portable_metal3_library_and_compile_kernels() {
        let shared = Arc::new(
            tensa_metal::MetalContext::new_metal3().expect("Apple Silicon Metal 3 context"),
        );
        let ctx = MetalContext::from_shared(shared).expect("load Metal 3 metallib");
        assert!(ctx.aot_metallib_kb() > 0);
        for kernel in [
            "subsampler_conv0_bf16",
            "ctc_head_tiled_f32",
            "enc_qkv_split_norm_rope_bf16",
            "dec_qkv_split_norm_rope_kv_bf16",
            "dec_qkv_split_norm_rope_kv_devpos_bf16",
            "decoder_causal_gqa_batched_devpos_bf16",
            "boundary_enc_proj_f32",
            "boundary_projector_preproj_f32",
            "boundary_dilated_conv_gelu_v4_f32",
            "boundary_pw_conv_v4_f32",
        ] {
            assert!(
                ctx.pipeline(kernel).is_ok(),
                "portable Metal 3 library missing kernel {kernel}"
            );
        }
    }

    #[test]
    fn test_should_match_reference_for_accelerated_cohere_kernels() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = MetalOps::new(ctx.clone()).expect("MetalOps");

        // 1. Encoder FlashAttention-2 (D=96, T=70, valid=65) vs scalar reference kernel
        let (t_dim, valid_t, num_heads, head_dim) = (70usize, 65usize, 4usize, 96usize);
        let total = t_dim * num_heads * head_dim;
        let q_bf: Vec<u16> = (0..total)
            .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.08).to_bits())
            .collect();
        let k_bf: Vec<u16> = (0..total)
            .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.08).to_bits())
            .collect();
        let v_bf: Vec<u16> = (0..total)
            .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.05).to_bits())
            .collect();
        let q_buf = ctx.buffer_from_slice(&q_bf).expect("q");
        let k_buf = ctx.buffer_from_slice(&k_bf).expect("k");
        let v_buf = ctx.buffer_from_slice(&v_bf).expect("v");
        let o_fast = ctx.alloc_buffer(total * 2).expect("o_fast");
        let o_ref = ctx.alloc_buffer(total * 2).expect("o_ref");

        let batch = ctx.begin_batch().expect("batch");
        ops.encoder_flash_attn(
            &batch, &q_buf, 0, &k_buf, 0, &v_buf, 0, &o_fast, 0, t_dim, valid_t, num_heads,
            head_dim,
        )
        .expect("encoder_flash_attn fast");
        let pso_ref = ctx
            .pipeline("encoder_flash_attn_bf16")
            .expect("scalar enc attn");
        batch.set_pipeline(&pso_ref);
        batch.set_buffer(0, &q_buf, 0);
        batch.set_buffer(1, &k_buf, 0);
        batch.set_buffer(2, &v_buf, 0);
        batch.set_buffer(3, &o_ref, 0);
        batch.set_bytes(4, &(t_dim as u32));
        batch.set_bytes(5, &(valid_t as u32));
        batch.set_bytes(6, &(num_heads as u32));
        batch.set_bytes(7, &(head_dim as u32));
        batch.dispatch_threadgroups((num_heads, t_dim, 1), (32, 1, 1));
        batch.commit_and_wait().expect("commit");

        let got: Vec<u16> = o_fast.read_vec(0, total).expect("read fast");
        let want: Vec<u16> = o_ref.read_vec(0, total).expect("read ref");
        for i in 0..total {
            let g = bf16::from_bits(got[i]).to_f32();
            let w = bf16::from_bits(want[i]).to_f32();
            assert!(
                (g - w).abs() < 3e-2,
                "encoder_flash_attn mismatch at {i}: got={g} ref={w}"
            );
        }

        // 2. Batched Causal GQA (B=2, D=128) + Fast Cross-Attn vs legacy kernels
        let (b_sz, t_q, pos_off, stride, n_q, n_kv, d_dec) = (2usize, 1, 19, 64, 8, 4, 128);
        let qd_bf: Vec<u16> = (0..b_sz * t_q * n_q * d_dec)
            .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.05).to_bits())
            .collect();
        let kc_bf: Vec<u16> = (0..b_sz * stride * n_kv * d_dec)
            .map(|i| bf16::from_f32(((i % 15) as f32 - 7.0) * 0.05).to_bits())
            .collect();
        let vc_bf: Vec<u16> = (0..b_sz * stride * n_kv * d_dec)
            .map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.04).to_bits())
            .collect();
        let qd_buf = ctx.buffer_from_slice(&qd_bf).expect("qd");
        let kc_buf = ctx.buffer_from_slice(&kc_bf).expect("kc");
        let vc_buf = ctx.buffer_from_slice(&vc_bf).expect("vc");
        let og_batched = ctx.alloc_buffer(qd_bf.len() * 2).expect("og_batched");
        let og_b0 = ctx.alloc_buffer(n_q * d_dec * 2).expect("og_b0");

        let batch = ctx.begin_batch().expect("batch gqa");
        ops.decoder_causal_gqa_batched(
            &batch,
            &qd_buf,
            0,
            &kc_buf,
            &vc_buf,
            &og_batched,
            0,
            b_sz,
            t_q,
            pos_off,
            stride,
            0,
            n_q,
            n_kv,
            d_dec,
        )
        .expect("batched gqa");
        ops.decoder_causal_gqa(
            &batch, &qd_buf, 0, &kc_buf, &vc_buf, &og_b0, 0, t_q, pos_off, n_q, n_kv, d_dec,
        )
        .expect("ref gqa");
        batch.commit_and_wait().expect("commit gqa");

        let gb: Vec<u16> = og_batched.read_vec(0, n_q * d_dec).expect("read gb");
        let gr: Vec<u16> = og_b0.read_vec(0, n_q * d_dec).expect("read gr");
        for i in 0..n_q * d_dec {
            let g = bf16::from_bits(gb[i]).to_f32();
            let r = bf16::from_bits(gr[i]).to_f32();
            assert!((g - r).abs() < 2e-2, "gqa mismatch at {i}: got={g} ref={r}");
        }

        // 3. Accelerated CTC Head (NAX/Tiled FP32) vs CPU reference
        let (t_enc, d_enc, vocab) = (37usize, 128usize, 133usize);
        let h_bf: Vec<u16> = (0..t_enc * d_enc)
            .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.06).to_bits())
            .collect();
        let w_bf: Vec<u16> = (0..vocab * d_enc)
            .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.06).to_bits())
            .collect();
        let b_bf: Vec<u16> = (0..vocab)
            .map(|i| bf16::from_f32((i as f32 - 50.0) * 0.01).to_bits())
            .collect();
        let h_buf = ctx.buffer_from_slice(&h_bf).expect("h");
        let w_buf = ctx.buffer_from_slice(&w_bf).expect("w");
        let b_buf = ctx.buffer_from_slice(&b_bf).expect("b");
        let ctc_fast = ctx.alloc_buffer(t_enc * vocab * 4).expect("ctc_fast");

        let batch = ctx.begin_batch().expect("batch ctc");
        ops.ctc_head(
            &batch, &h_buf, 0, &w_buf, &b_buf, &ctc_fast, t_enc, d_enc, vocab,
        )
        .expect("ctc fast");
        batch.commit_and_wait().expect("commit ctc");

        let cf: Vec<f32> = ctc_fast.read_vec(0, t_enc * vocab).expect("cf");
        for t in 0..t_enc {
            for v in 0..vocab {
                let mut acc = bf16::from_bits(b_bf[v]).to_f32();
                for d in 0..d_enc {
                    acc += bf16::from_bits(h_bf[t * d_enc + d]).to_f32()
                        * bf16::from_bits(w_bf[v * d_enc + d]).to_f32();
                }
                let got = cf[t * vocab + v];
                assert!(
                    (got - acc).abs() < 1e-2,
                    "ctc_head mismatch at ({t},{v}): got={got} ref={acc}"
                );
            }
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;

    #[test]
    fn test_should_embed_all_cohere_transcribe_cuda_kernels() {
        let tu = COHERE_TRANSCRIBE_CUDA_BUNDLE.translation_unit();
        assert!(!tu.is_empty());
        for kernel in [
            "subsampler_conv0_bf16",
            "subsampler_dw_conv2d_bf16",
            "subsampler_pw_conv2d_silu_bf16",
            "subsampler_flatten_bf16",
            "conformer_glu_mask_bf16",
            "conformer_dw_conv1d_silu_bf16",
            "enc_qkv_split_norm_rope_bf16",
            "encoder_flash_attn_bf16",
            "encoder_flash_attn_fa2_bf16",
            "dec_qkv_split_norm_rope_kv_bf16",
            "dec_qkv_split_norm_rope_kv_devpos_bf16",
            "decoder_causal_gqa_batched_devpos_bf16",
            "ctc_head_tiled_f32",
            "boundary_enc_proj_f32",
            "boundary_projector_preproj_f32",
            "masked_groupnorm1_f32",
            "boundary_dilated_conv_gelu_v4_f32",
            "boundary_pw_conv_v4_f32",
        ] {
            assert!(
                tu.contains(kernel),
                "Cohere Transcribe CUDA bundle missing kernel {kernel}"
            );
        }
    }
}
