//! Shared macOS Metal test harness, canary OOB sentinel buffers, and NaN-guarded inputs.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::unwrap_used
)]

use std::sync::{Arc, OnceLock};

use half::bf16;
use tensa_ltx::metal_runtime::{BufferSlice, MetalBuffer, MetalContext, MetalOps, VaeMetalOps};

use super::{bf16_slice_bytes, f32_bytes, u32_bytes};

pub const CANARY_U32: u32 = 0xDEAD_BEEF;
pub const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();
pub const PRE_GUARD: usize = 264;
pub const POST_GUARD: usize = 256;
pub const ALL_FWHT_GROUPS: [usize; 10] = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

pub struct LtxHarness {
    pub ctx: Arc<MetalContext>,
    pub ops: MetalOps,
    pub vae: VaeMetalOps,
    pub ctx_m3: Arc<MetalContext>,
    pub ops_m3: MetalOps,
}

pub fn harness() -> &'static LtxHarness {
    static H: OnceLock<LtxHarness> = OnceLock::new();
    H.get_or_init(|| {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let ops = MetalOps::new(Arc::clone(&ctx)).expect("MetalOps::new");
        let vae = VaeMetalOps::new(Arc::clone(&ctx)).expect("VaeMetalOps::new");
        let ctx_m3 = Arc::new(MetalContext::new_metal3().expect("MetalContext::new_metal3"));
        let ops_m3 = MetalOps::new(Arc::clone(&ctx_m3)).expect("MetalOps::new m3");
        LtxHarness {
            ctx,
            ops,
            vae,
            ctx_m3,
            ops_m3,
        }
    })
}

pub struct CanaryBuf {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
    post: usize,
}

impl CanaryBuf {
    pub fn new_output(ctx: &MetalContext, payload: usize, pre: usize) -> Result<Self, String> {
        let post = POST_GUARD;
        let raw: Vec<u8> = (0..pre + payload + post)
            .map(|i| {
                let off = if i < pre {
                    i
                } else if i < pre + payload {
                    i - pre
                } else {
                    i - pre - payload
                };
                CANARY_BYTES[off % 4]
            })
            .collect();
        let buf = ctx
            .buffer_from_bytes(&raw)
            .map_err(|e| format!("canary alloc: {e}"))?;
        Ok(Self {
            buf,
            pre,
            payload,
            post,
        })
    }

    pub fn new_init(ctx: &MetalContext, init: &[u8], pre: usize) -> Result<Self, String> {
        let post = POST_GUARD;
        let payload = init.len();
        let mut raw = vec![0u8; pre + payload + post];
        for (i, b) in raw[..pre].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        raw[pre..pre + payload].copy_from_slice(init);
        for (i, b) in raw[pre + payload..].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        let buf = ctx
            .buffer_from_bytes(&raw)
            .map_err(|e| format!("canary init: {e}"))?;
        Ok(Self {
            buf,
            pre,
            payload,
            post,
        })
    }

    pub fn slice(&self) -> BufferSlice<'_> {
        self.buf
            .subslice(self.pre, self.payload)
            .expect("canary subslice")
    }

    pub fn read_bf16(&self) -> Vec<bf16> {
        self.buf
            .read_vec::<bf16>(self.pre, self.payload / 2)
            .expect("read bf16")
    }

    pub fn read_f32(&self) -> Vec<f32> {
        self.buf
            .read_vec::<f32>(self.pre, self.payload / 4)
            .expect("read f32")
    }

    pub fn assert_canaries_intact(&self, label: &str) {
        let bytes = self
            .buf
            .read_vec::<u8>(0, self.pre + self.payload + self.post)
            .expect("read canary");
        for (i, &b) in bytes[..self.pre].iter().enumerate() {
            let exp = CANARY_BYTES[i % 4];
            assert_eq!(
                b, exp,
                "{label}: PRE-GUARD corrupted at byte {i}: got 0x{b:02X}, exp 0x{exp:02X}"
            );
        }
        for (i, &b) in bytes[self.pre + self.payload..].iter().enumerate() {
            let exp = CANARY_BYTES[i % 4];
            assert_eq!(
                b, exp,
                "{label}: POST-GUARD corrupted at post byte {i} (payload={}): got 0x{b:02X}, exp \
                 0x{exp:02X}",
                self.payload
            );
        }
    }
}

pub struct NanInput {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
}

impl NanInput {
    fn from_guarded(ctx: &MetalContext, data_bytes: &[u8], guard: &[u8], pre: usize) -> Self {
        let payload = data_bytes.len();
        let mut raw = vec![0u8; pre + payload + POST_GUARD];
        for (i, b) in raw[..pre].iter_mut().enumerate() {
            *b = guard[i % guard.len()];
        }
        raw[pre..pre + payload].copy_from_slice(data_bytes);
        for (i, b) in raw[pre + payload..].iter_mut().enumerate() {
            *b = guard[i % guard.len()];
        }
        Self {
            buf: ctx.buffer_from_bytes(&raw).expect("nan guarded input"),
            pre,
            payload,
        }
    }

    pub fn from_bf16(ctx: &MetalContext, data: &[bf16], pre: usize) -> Self {
        Self::from_guarded(ctx, &bf16_slice_bytes(data), &bf16::NAN.to_le_bytes(), pre)
    }

    pub fn from_f32(ctx: &MetalContext, data: &[f32], pre: usize) -> Self {
        Self::from_guarded(ctx, &f32_bytes(data), &f32::NAN.to_le_bytes(), pre)
    }

    pub fn from_u32(ctx: &MetalContext, data: &[u32], pre: usize) -> Self {
        Self::from_guarded(ctx, &u32_bytes(data), &[0xFF], pre)
    }

    pub fn slice(&self) -> BufferSlice<'_> {
        self.buf
            .subslice(self.pre, self.payload)
            .expect("input subslice")
    }
}
