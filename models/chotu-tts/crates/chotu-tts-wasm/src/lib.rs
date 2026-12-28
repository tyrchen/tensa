//! Zero-bloat pure-Rust `wasm32 + simd128` streaming inference engine for `Chotu-TTS v0.3`.
//!
//! Designed to replace the ~14.5 MB generic `onnxruntime-web` WASM runtime with a sub-100 KB
//! dedicated WebAssembly SIMD engine paired with compact `.ctts` v1 binary weights (~0.88 MB).
#![forbid(unsafe_code)]

pub mod engine;
pub mod fft;
pub mod simd;
pub mod weights;

pub use engine::ChotuStreamEngine;
pub use simd::is_wasm_simd_enabled;
pub use weights::{
    CTTS_MAGIC, CTTS_VERSION, ChotuWeights, FLAG_CREAK_32, FLAG_MATRIX_I8, FLAG_NOISE_I8,
    FLAG_SMALL_F16, VOICE_DIM,
};

#[cfg(feature = "wasm")]
mod wasm_api {
    use wasm_bindgen::prelude::*;

    use crate::{ChotuStreamEngine, is_wasm_simd_enabled};

    /// Browser WebAssembly handle for stateful streaming `Chotu-TTS v0.3` inference.
    #[wasm_bindgen]
    #[derive(Debug)]
    pub struct WasmChotuEngine {
        inner: ChotuStreamEngine,
    }

    #[wasm_bindgen]
    impl WasmChotuEngine {
        /// Loads a `.ctts` v1 binary weights blob into WASM memory.
        #[wasm_bindgen(constructor)]
        pub fn new(weights: &[u8]) -> Result<Self, JsValue> {
            let inner = ChotuStreamEngine::from_bytes(weights).map_err(JsValue::from_str)?;
            Ok(Self { inner })
        }

        /// Returns `true` if this WASM binary was compiled with `simd128`.
        #[wasm_bindgen(js_name = isSimdEnabled)]
        #[must_use]
        pub fn is_simd_enabled() -> bool {
            is_wasm_simd_enabled()
        }

        /// Resets all 9 streaming states (`enc_kv`, `dec_kv`, positions, conv buffers, phase, OLA).
        pub fn reset(&mut self) {
            self.inner.reset();
        }

        /// Runs one stateful streaming chunk step and returns the 24 kHz `Float32Array` PCM slice.
        pub fn step(
            &mut self,
            phoneme_chunk: &[u32],
            voice_vec: &[f32],
            commit_len: usize,
        ) -> Result<Vec<f32>, JsValue> {
            self.inner
                .step(phoneme_chunk, voice_vec, commit_len)
                .map_err(JsValue::from_str)
        }
    }
}

#[cfg(feature = "wasm")]
pub use wasm_api::WasmChotuEngine;
