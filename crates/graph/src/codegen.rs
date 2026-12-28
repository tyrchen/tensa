//! Parameterized Multi-Backend JIT Codegen (Metal MSL, CUDA NVRTC C++, and CPU L1-Tiled
//! Single-Pass Evaluator) (`clade:DES-497`, M2-PR1).
//!
//! All emitted GPU kernels take runtime `(count, rows, cols)` via a uniform struct so dynamic
//! shapes reuse the exact same compiled kernel binary with zero recompilation.
#![forbid(unsafe_code)]

use std::{collections::HashMap, fmt::Write};

use half::{bf16, f16};
use rayon::prelude::*;
use tensa_core::{CUDA_LAUNCH_PARAMS, DType};

use crate::{
    fusion::{FusedKernelKind, FusedKernelSpec},
    ir::{GraphBinaryOp, GraphReduceOp, GraphUnaryOp, NodeId, OpKind},
};

/// `#[repr(C)]` runtime shape uniform passed to every JIT-compiled Metal & CUDA fused kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FusedUniforms {
    /// Total element count for `Elementwise` kernels.
    pub count: u32,
    /// Number of rows for `ElementwiseReduceLast` kernels.
    pub rows: u32,
    /// Row width (reduction length) for `ElementwiseReduceLast` kernels.
    pub cols: u32,
    /// Alignment padding.
    pub _pad: u32,
}

fn fmt_f32(v: f32) -> String {
    if v.fract() == 0.0 && v.is_finite() {
        format!("{v:.1}f")
    } else {
        format!("{v:?}f")
    }
}

fn emit_body_exprs(
    spec: &FusedKernelSpec,
    idx_expr: &str,
    is_cuda: bool,
    dtype: DType,
    out: &mut String,
) -> String {
    let mut name_map: HashMap<NodeId, String> = HashMap::new();
    for (i, &ext_id) in spec.external_inputs.iter().enumerate() {
        let var = format!("v_in{i}");
        match (is_cuda, dtype) {
            (true, DType::F32) => {
                let _ = writeln!(out, "    float {var} = __ldg(in{i} + {idx_expr});");
            }
            (true, DType::BF16) => {
                let _ = writeln!(
                    out,
                    "    float {var} = tensa_bf16_to_f32(__ldg(in{i} + {idx_expr}));"
                );
            }
            (true, DType::F16) => {
                let _ = writeln!(
                    out,
                    "    float {var} = tensa_f16_to_f32(__ldg(in{i} + {idx_expr}));"
                );
            }
            (false, DType::F32) => {
                let _ = writeln!(out, "    float {var} = in{i}[{idx_expr}];");
            }
            (false, DType::BF16 | DType::F16) => {
                let _ = writeln!(out, "    float {var} = float(in{i}[{idx_expr}]);");
            }
            _ => {
                let _ = writeln!(out, "    float {var} = float(in{i}[{idx_expr}]);");
            }
        }
        name_map.insert(ext_id, var);
    }

    for (step, node) in spec.body_nodes.iter().enumerate() {
        let var = format!("t{step}");
        match node.op {
            OpKind::Constant { value } => {
                let _ = writeln!(out, "    float {var} = {};", fmt_f32(value));
            }
            OpKind::Unary { op, input } => {
                let x = &name_map[&input];
                let rhs = emit_unary_expr(op, x, is_cuda);
                let _ = writeln!(out, "    float {var} = {rhs};");
            }
            OpKind::Binary { op, lhs, rhs } => {
                let a = &name_map[&lhs];
                let b = &name_map[&rhs];
                let expr = match op {
                    GraphBinaryOp::Add => format!("({a} + {b})"),
                    GraphBinaryOp::Sub => format!("({a} - {b})"),
                    GraphBinaryOp::Mul => format!("({a} * {b})"),
                    GraphBinaryOp::Div => format!("({a} / {b})"),
                    GraphBinaryOp::Max => {
                        if is_cuda {
                            format!("fmaxf({a}, {b})")
                        } else {
                            format!("max({a}, {b})")
                        }
                    }
                    GraphBinaryOp::Min => {
                        if is_cuda {
                            format!("fminf({a}, {b})")
                        } else {
                            format!("min({a}, {b})")
                        }
                    }
                };
                let _ = writeln!(out, "    float {var} = {expr};");
            }
            OpKind::Where { cond, a, b } => {
                let c = &name_map[&cond];
                let av = &name_map[&a];
                let bv = &name_map[&b];
                let _ = writeln!(out, "    float {var} = ({c} != 0.0f) ? {av} : {bv};");
            }
            _ => {}
        }
        name_map.insert(node.id, var);
    }

    name_map
        .get(&spec.root_expr)
        .cloned()
        .unwrap_or_else(|| "0.0f".to_owned())
}

fn emit_unary_expr(op: GraphUnaryOp, x: &str, is_cuda: bool) -> String {
    let (exp, log, sqrt, rsqrt, sin, cos, tanh, abs, fma_fn, min_fn, max_fn) = if is_cuda {
        (
            "expf", "logf", "sqrtf", "rsqrtf", "sinf", "cosf", "tanhf", "fabsf", "fmaf", "fminf",
            "fmaxf",
        )
    } else {
        (
            "precise::exp",
            "precise::log",
            "precise::sqrt",
            "precise::rsqrt",
            "precise::sin",
            "precise::cos",
            "precise::tanh",
            "fabs",
            "fma",
            "min",
            "max",
        )
    };
    match op {
        GraphUnaryOp::Neg => format!("(-{x})"),
        GraphUnaryOp::Abs => format!("{abs}({x})"),
        GraphUnaryOp::Exp => format!("{exp}({x})"),
        GraphUnaryOp::Log => format!("{log}({x})"),
        GraphUnaryOp::Sqrt => format!("{sqrt}({x})"),
        GraphUnaryOp::Rsqrt => format!("{rsqrt}({x})"),
        GraphUnaryOp::Sin => format!("{sin}({x})"),
        GraphUnaryOp::Cos => format!("{cos}({x})"),
        GraphUnaryOp::Tanh => format!("{tanh}({min_fn}({max_fn}({x}, -20.0f), 20.0f))"),
        GraphUnaryOp::Sigmoid => {
            format!("(({x} >= -80.0f) ? (1.0f / (1.0f + {exp}(-{x}))) : 0.0f)")
        }
        GraphUnaryOp::Silu => {
            format!("(({x} >= -80.0f) ? ({x} / (1.0f + {exp}(-{x}))) : 0.0f)")
        }
        GraphUnaryOp::Gelu => format!(
            "(0.5f * {x} * (1.0f + {tanh}({min_fn}({max_fn}(0.7978845608f * {fma_fn}(0.044715f, \
             {x} * {x} * {x}, {x}), -15.0f), 15.0f))))"
        ),
        GraphUnaryOp::Relu => format!("{max_fn}({x}, 0.0f)"),
        GraphUnaryOp::Softplus => format!("(({x} > 20.0f) ? {x} : {log}(1.0f + {exp}({x})))"),
        GraphUnaryOp::Recip => format!("(1.0f / {x})"),
        GraphUnaryOp::Square => format!("({x} * {x})"),
        GraphUnaryOp::Clamp { min, max } => {
            format!(
                "{min_fn}({max_fn}({x}, {}), {})",
                fmt_f32(min),
                fmt_f32(max)
            )
        }
        GraphUnaryOp::Affine { scale, bias } => {
            format!("{fma_fn}({x}, {}, {})", fmt_f32(scale), fmt_f32(bias))
        }
    }
}

/// Emits parameterized Metal Shading Language (MSL) source for `spec` in FP32 with entry point
/// `tensa_jit_kernel`.
#[must_use]
pub fn emit_metal_msl(spec: &FusedKernelSpec) -> String {
    emit_metal_msl_for_dtype(spec, DType::F32)
}

/// Emits parameterized Metal Shading Language (MSL) source for `spec` with storage dtype
/// `F32`, `BF16`, or `F16` (always accumulating internally in FP32 registers, `clade:PLAN-125`
/// PR-6.1).
#[must_use]
pub fn emit_metal_msl_for_dtype(spec: &FusedKernelSpec, dtype: DType) -> String {
    let elem_ty = match dtype {
        DType::BF16 => "bfloat",
        DType::F16 => "half",
        _ => "float",
    };
    let store_expr = |expr: &str| -> String {
        match dtype {
            DType::BF16 => format!("bfloat({expr})"),
            DType::F16 => format!("half({expr})"),
            _ => expr.to_owned(),
        }
    };
    let mut s = String::with_capacity(2048);
    s.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    s.push_str(
        "struct FusedUniforms {\n    uint count;\n    uint rows;\n    uint cols;\n    uint \
         _pad;\n};\n\n",
    );
    s.push_str("kernel void tensa_jit_kernel(\n");
    for i in 0..spec.external_inputs.len() {
        let _ = writeln!(s, "    device const {elem_ty}* in{i} [[buffer({i})]],");
    }
    let out_slot = spec.external_inputs.len();
    let uni_slot = out_slot + 1;
    let _ = writeln!(s, "    device {elem_ty}* out [[buffer({out_slot})]],");
    let _ = writeln!(s, "    constant FusedUniforms& u [[buffer({uni_slot})]],");

    match spec.kind {
        FusedKernelKind::Elementwise => {
            s.push_str("    uint gid [[thread_position_in_grid]]\n) {\n");
            s.push_str("    if (gid >= u.count) return;\n");
            let root = emit_body_exprs(spec, "gid", false, dtype, &mut s);
            let _ = writeln!(s, "    out[gid] = {};\n}}", store_expr(&root));
        }
        FusedKernelKind::ElementwiseReduceLast { op, .. } => {
            s.push_str("    uint tid [[thread_index_in_threadgroup]],\n");
            s.push_str("    uint r [[threadgroup_position_in_grid]]\n) {\n");
            s.push_str("    if (r >= u.rows) return;\n");
            s.push_str("    ulong row_base = ulong(r) * ulong(u.cols);\n");
            s.push_str("    threadgroup float sg_buf[8];\n");
            s.push_str("    uint lane = tid & 31u;\n");
            s.push_str("    uint sg = tid >> 5;\n");

            match op {
                GraphReduceOp::Sum | GraphReduceOp::Mean => {
                    s.push_str("    float acc = 0.0f;\n");
                    s.push_str("    for (uint j = tid; j < u.cols; j += 256u) {\n");
                    s.push_str("        ulong idx = row_base + ulong(j);\n");
                    let root = emit_body_exprs(spec, "idx", false, dtype, &mut s);
                    let _ = writeln!(s, "        acc += {root};");
                    s.push_str("    }\n");
                    s.push_str("    float s_sg = simd_sum(acc);\n");
                    s.push_str("    if (lane == 0u) sg_buf[sg] = s_sg;\n");
                    s.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
                    s.push_str("    if (sg == 0u) {\n");
                    s.push_str(
                        "        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);\n",
                    );
                    if matches!(op, GraphReduceOp::Mean) {
                        let _ = writeln!(
                            s,
                            "        if (lane == 0u) out[r] = {};",
                            store_expr("tot / float(u.cols)")
                        );
                    } else {
                        let _ = writeln!(s, "        if (lane == 0u) out[r] = {};", store_expr("tot"));
                    }
                    s.push_str("    }\n}");
                }
                GraphReduceOp::Max => {
                    s.push_str("    float acc = -INFINITY;\n");
                    s.push_str("    for (uint j = tid; j < u.cols; j += 256u) {\n");
                    s.push_str("        ulong idx = row_base + ulong(j);\n");
                    let root = emit_body_exprs(spec, "idx", false, dtype, &mut s);
                    let _ = writeln!(s, "        acc = max(acc, {root});");
                    s.push_str("    }\n");
                    s.push_str("    float m_sg = simd_max(acc);\n");
                    s.push_str("    if (lane == 0u) sg_buf[sg] = m_sg;\n");
                    s.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
                    s.push_str("    if (sg == 0u) {\n");
                    s.push_str(
                        "        float tot = simd_max((lane < 8u) ? sg_buf[lane] : -INFINITY);\n",
                    );
                    let _ = writeln!(s, "        if (lane == 0u) out[r] = {};", store_expr("tot"));
                    s.push_str("    }\n}");
                }
                GraphReduceOp::LogSumExp => {
                    s.push_str("    threadgroup float row_max;\n");
                    s.push_str("    float lmax = -INFINITY;\n");
                    s.push_str("    for (uint j = tid; j < u.cols; j += 256u) {\n");
                    s.push_str("        ulong idx = row_base + ulong(j);\n");
                    let root1 = emit_body_exprs(spec, "idx", false, dtype, &mut s);
                    let _ = writeln!(s, "        lmax = max(lmax, {root1});");
                    s.push_str("    }\n");
                    s.push_str("    float m_sg = simd_max(lmax);\n");
                    s.push_str("    if (lane == 0u) sg_buf[sg] = m_sg;\n");
                    s.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
                    s.push_str("    if (sg == 0u) {\n");
                    s.push_str(
                        "        float m = simd_max((lane < 8u) ? sg_buf[lane] : -INFINITY);\n",
                    );
                    s.push_str("        if (lane == 0u) row_max = m;\n");
                    s.push_str("    }\n");
                    s.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
                    s.push_str("    float rmax = row_max;\n");
                    s.push_str("    float lsum = 0.0f;\n");
                    s.push_str("    for (uint j = tid; j < u.cols; j += 256u) {\n");
                    s.push_str("        ulong idx = row_base + ulong(j);\n");
                    let root2 = emit_body_exprs(spec, "idx", false, dtype, &mut s);
                    let _ = writeln!(s, "        lsum += precise::exp({root2} - rmax);");
                    s.push_str("    }\n");
                    s.push_str("    float s_sg = simd_sum(lsum);\n");
                    s.push_str("    if (lane == 0u) sg_buf[sg] = s_sg;\n");
                    s.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
                    s.push_str("    if (sg == 0u) {\n");
                    s.push_str(
                        "        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);\n",
                    );
                    let _ = writeln!(
                        s,
                        "        if (lane == 0u) out[r] = {};",
                        store_expr("rmax + precise::log(tot)")
                    );
                    s.push_str("    }\n}");
                }
            }
        }
    }
    s
}

/// Emits parameterized CUDA C++ source in FP32 for NVRTC compilation with entry point
/// `tensa_jit_kernel`.
#[must_use]
pub fn emit_cuda_source(spec: &FusedKernelSpec) -> String {
    emit_cuda_source_for_dtype(spec, DType::F32)
}

/// Emits parameterized CUDA C++ source for NVRTC compilation with storage dtype `F32`, `BF16`, or
/// `F16` (always accumulating internally in FP32 registers, `clade:PLAN-125` PR-6.1).
#[must_use]
pub fn emit_cuda_source_for_dtype(spec: &FusedKernelSpec, dtype: DType) -> String {
    let elem_ty = match dtype {
        DType::BF16 | DType::F16 => "unsigned short",
        _ => "float",
    };
    let store_expr = |expr: &str| -> String {
        match dtype {
            DType::BF16 => format!("tensa_f32_to_bf16({expr})"),
            DType::F16 => format!("tensa_f32_to_f16({expr})"),
            _ => expr.to_owned(),
        }
    };
    let mut s = String::with_capacity(2800);
    s.push_str("typedef unsigned int uint;\ntypedef unsigned long long ulong;\n");
    s.push_str("#ifndef INFINITY\n#define INFINITY __int_as_float(0x7f800000)\n#endif\n");
    if matches!(dtype, DType::BF16) {
        s.push_str(
            "__device__ static inline float tensa_bf16_to_f32(unsigned short bits) {\n\
             \x20   return __uint_as_float(static_cast<uint>(bits) << 16);\n\
             }\n\
             __device__ static inline unsigned short tensa_f32_to_bf16(float x) {\n\
             \x20   uint u = __float_as_uint(x);\n\
             \x20   if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<unsigned short>((u >> 16) | 0x0040u);\n\
             \x20   uint lsb = (u >> 16) & 1u;\n\
             \x20   u += 0x7fffu + lsb;\n\
             \x20   return static_cast<unsigned short>(u >> 16);\n\
             }\n",
        );
    } else if matches!(dtype, DType::F16) {
        s.push_str(
            "__device__ static inline float tensa_f16_to_f32(unsigned short h) {\n\
             \x20   uint sign = (static_cast<uint>(h) & 0x8000u) << 16;\n\
             \x20   uint exp = (static_cast<uint>(h) >> 10) & 0x1fu;\n\
             \x20   uint mant = static_cast<uint>(h) & 0x03ffu;\n\
             \x20   if (exp == 0u) {\n\
             \x20       if (mant == 0u) return __uint_as_float(sign);\n\
             \x20       return __uint_as_float(sign | 0x33800000u) * static_cast<float>(mant);\n\
             \x20   } else if (exp == 31u) {\n\
             \x20       return __uint_as_float(sign | 0x7f800000u | (mant << 13));\n\
             \x20   }\n\
             \x20   return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));\n\
             }\n\
             __device__ static inline unsigned short tensa_f32_to_f16(float f) {\n\
             \x20   uint x = __float_as_uint(f);\n\
             \x20   uint sign = (x >> 16) & 0x8000u;\n\
             \x20   uint raw_exp = (x >> 23) & 0xffu;\n\
             \x20   uint mant = x & 0x007fffffu;\n\
             \x20   if (raw_exp == 0xffu) {\n\
             \x20       return static_cast<unsigned short>(sign | 0x7c00u | (mant ? 0x0200u : 0u));\n\
             \x20   }\n\
             \x20   int exp = static_cast<int>(raw_exp) - 127 + 15;\n\
             \x20   if (exp <= 0) {\n\
             \x20       if (exp < -10) return static_cast<unsigned short>(sign);\n\
             \x20       mant = (mant | 0x00800000u) >> (1 - exp);\n\
             \x20       return static_cast<unsigned short>(sign | ((mant + 0x1000u) >> 13));\n\
             \x20   } else if (exp >= 31) {\n\
             \x20       return static_cast<unsigned short>(sign | 0x7c00u);\n\
             \x20   }\n\
             \x20   uint h = sign | (static_cast<uint>(exp) << 10) | (mant >> 13);\n\
             \x20   return static_cast<unsigned short>(h + ((mant >> 12) & 1u));\n\
             }\n",
        );
    }
    s.push_str("struct FusedUniforms { uint count; uint rows; uint cols; uint _pad; };\n\n");
    s.push_str("__device__ static inline float warp_sum(float v) {\n");
    s.push_str(
        "    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);\n",
    );
    s.push_str("    return v;\n}\n");
    s.push_str("__device__ static inline float warp_max(float v) {\n");
    s.push_str(
        "    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, \
         off));\n",
    );
    s.push_str("    return v;\n}\n\n");

    s.push_str("extern \"C\" __global__ void tensa_jit_kernel(\n");
    for param in CUDA_LAUNCH_PARAMS {
        let _ = writeln!(s, "    {param},");
    }
    for i in 0..spec.external_inputs.len() {
        let _ = writeln!(s, "    const {elem_ty}* __restrict__ in{i},");
    }
    let _ = writeln!(
        s,
        "    {elem_ty}* __restrict__ out,\n    const FusedUniforms u\n) {{"
    );

    match spec.kind {
        FusedKernelKind::Elementwise => {
            s.push_str("    uint gid = blockIdx.x * blockDim.x + threadIdx.x;\n");
            s.push_str("    if (gid >= u.count) return;\n");
            let root = emit_body_exprs(spec, "gid", true, dtype, &mut s);
            let _ = writeln!(s, "    out[gid] = {};\n}}", store_expr(&root));
        }
        FusedKernelKind::ElementwiseReduceLast { op, .. } => {
            s.push_str("    uint r = blockIdx.x;\n    if (r >= u.rows) return;\n");
            s.push_str("    uint tid = threadIdx.x;\n");
            s.push_str("    ulong row_base = static_cast<ulong>(r) * u.cols;\n");
            s.push_str("    __shared__ float sg_buf[8];\n");
            s.push_str("    uint lane = tid & 31u;\n    uint sg = tid >> 5;\n");
            match op {
                GraphReduceOp::Sum | GraphReduceOp::Mean => {
                    s.push_str("    float acc = 0.0f;\n");
                    s.push_str("    for (uint j = tid; j < u.cols; j += 256u) {\n");
                    s.push_str("        ulong idx = row_base + j;\n");
                    let root = emit_body_exprs(spec, "idx", true, dtype, &mut s);
                    let _ = writeln!(s, "        acc += {root};");
                    s.push_str("    }\n");
                    s.push_str("    float s_sg = warp_sum(acc);\n");
                    s.push_str("    if (lane == 0u) sg_buf[sg] = s_sg;\n    __syncthreads();\n");
                    s.push_str("    if (sg == 0u) {\n");
                    s.push_str(
                        "        float tot = warp_sum((lane < 8u) ? sg_buf[lane] : 0.0f);\n",
                    );
                    if matches!(op, GraphReduceOp::Mean) {
                        let _ = writeln!(
                            s,
                            "        if (lane == 0u) out[r] = {};",
                            store_expr("tot / static_cast<float>(u.cols)")
                        );
                    } else {
                        let _ = writeln!(s, "        if (lane == 0u) out[r] = {};", store_expr("tot"));
                    }
                    s.push_str("    }\n}");
                }
                GraphReduceOp::Max => {
                    s.push_str("    float acc = -INFINITY;\n");
                    s.push_str("    for (uint j = tid; j < u.cols; j += 256u) {\n");
                    s.push_str("        ulong idx = row_base + j;\n");
                    let root = emit_body_exprs(spec, "idx", true, dtype, &mut s);
                    let _ = writeln!(s, "        acc = fmaxf(acc, {root});");
                    s.push_str("    }\n");
                    s.push_str("    float m_sg = warp_max(acc);\n");
                    s.push_str("    if (lane == 0u) sg_buf[sg] = m_sg;\n    __syncthreads();\n");
                    s.push_str("    if (sg == 0u) {\n");
                    s.push_str(
                        "        float tot = warp_max((lane < 8u) ? sg_buf[lane] : -INFINITY);\n",
                    );
                    let _ = writeln!(s, "        if (lane == 0u) out[r] = {};", store_expr("tot"));
                    s.push_str("    }\n}");
                }
                GraphReduceOp::LogSumExp => {
                    s.push_str("    __shared__ float row_max;\n");
                    s.push_str("    float lmax = -INFINITY;\n");
                    s.push_str("    for (uint j = tid; j < u.cols; j += 256u) {\n");
                    s.push_str("        ulong idx = row_base + j;\n");
                    let root1 = emit_body_exprs(spec, "idx", true, dtype, &mut s);
                    let _ = writeln!(s, "        lmax = fmaxf(lmax, {root1});");
                    s.push_str("    }\n");
                    s.push_str("    float m_sg = warp_max(lmax);\n");
                    s.push_str("    if (lane == 0u) sg_buf[sg] = m_sg;\n    __syncthreads();\n");
                    s.push_str("    if (sg == 0u) {\n");
                    s.push_str(
                        "        float m = warp_max((lane < 8u) ? sg_buf[lane] : -INFINITY);\n",
                    );
                    s.push_str(
                        "        if (lane == 0u) row_max = m;\n    }\n    __syncthreads();\n",
                    );
                    s.push_str("    float rmax = row_max;\n    float lsum = 0.0f;\n");
                    s.push_str("    for (uint j = tid; j < u.cols; j += 256u) {\n");
                    s.push_str("        ulong idx = row_base + j;\n");
                    let root2 = emit_body_exprs(spec, "idx", true, dtype, &mut s);
                    let _ = writeln!(s, "        lsum += expf({root2} - rmax);");
                    s.push_str("    }\n");
                    s.push_str("    float s_sg = warp_sum(lsum);\n");
                    s.push_str("    if (lane == 0u) sg_buf[sg] = s_sg;\n    __syncthreads();\n");
                    s.push_str("    if (sg == 0u) {\n");
                    s.push_str(
                        "        float tot = warp_sum((lane < 8u) ? sg_buf[lane] : 0.0f);\n",
                    );
                    let _ = writeln!(
                        s,
                        "        if (lane == 0u) out[r] = {};",
                        store_expr("rmax + logf(tot)")
                    );
                    s.push_str("    }\n}");
                }
            }
        }
    }
    s
}

/// Pre-lowered compact bytecode instruction for single-pass L1-cache-resident CPU fused execution
/// (zero heap allocation, zero `unsafe`, full multi-core `rayon` parallelism).
#[derive(Debug, Clone, Copy)]
enum CpuInstr {
    Constant(f32),
    Unary(GraphUnaryOp, usize),
    Binary(GraphBinaryOp, usize, usize),
    Where(usize, usize, usize),
}

/// Compiled CPU fused program evaluating an entire [`FusedKernelSpec`] in a single register-level
/// pass per tile across all CPU cores via `rayon`.
#[derive(Debug, Clone)]
pub struct CpuFusedProgram {
    num_inputs: usize,
    instrs: Vec<CpuInstr>,
    root_reg: usize,
    pub(crate) kind: FusedKernelKind,
}

impl CpuFusedProgram {
    /// Compiles `spec` into register-indexed single-pass CPU bytecode.
    #[must_use]
    pub fn compile(spec: &FusedKernelSpec) -> Self {
        let mut reg_map: HashMap<NodeId, usize> = HashMap::new();
        for (i, &ext) in spec.external_inputs.iter().enumerate() {
            reg_map.insert(ext, i);
        }
        let num_inputs = spec.external_inputs.len();
        let mut instrs = Vec::with_capacity(spec.body_nodes.len());
        for node in &spec.body_nodes {
            let reg = num_inputs + instrs.len();
            let inst = match node.op {
                OpKind::Constant { value } => CpuInstr::Constant(value),
                OpKind::Unary { op, input } => CpuInstr::Unary(op, reg_map[&input]),
                OpKind::Binary { op, lhs, rhs } => {
                    CpuInstr::Binary(op, reg_map[&lhs], reg_map[&rhs])
                }
                OpKind::Where { cond, a, b } => {
                    CpuInstr::Where(reg_map[&cond], reg_map[&a], reg_map[&b])
                }
                _ => CpuInstr::Constant(0.0),
            };
            instrs.push(inst);
            reg_map.insert(node.id, reg);
        }
        let root_reg = *reg_map.get(&spec.root_expr).unwrap_or(&0);
        Self {
            num_inputs,
            instrs,
            root_reg,
            kind: spec.kind,
        }
    }

    /// Evaluates the entire fused DAG over a contiguous `[base..base+len]` L1-resident tile
    /// (`len <= 256`), reading external inputs directly (zero-copy) and keeping all intermediates
    /// in L1-resident scratch buffers so LLVM emits full-width NEON / AVX2 / AVX-512 SIMD loops.
    #[inline]
    fn eval_tile(&self, inputs: &[&[f32]], base: usize, len: usize, temps: &mut [[f32; 256]]) {
        let n_in = self.num_inputs;
        for (step, &inst) in self.instrs.iter().enumerate() {
            let (prev_temps, cur_and_after) = temps.split_at_mut(step);
            let dst = &mut cur_and_after[0][..len];
            let get_src = |reg: usize| -> &[f32] {
                if reg < n_in {
                    &inputs[reg][base..base + len]
                } else {
                    &prev_temps[reg - n_in][..len]
                }
            };
            match inst {
                CpuInstr::Constant(v) => dst.fill(v),
                CpuInstr::Unary(op, a) => eval_cpu_unary_slice(op, get_src(a), dst),
                CpuInstr::Binary(op, a, b) => {
                    eval_cpu_binary_slice(op, get_src(a), get_src(b), dst);
                }
                CpuInstr::Where(c, a, b) => {
                    let sc = get_src(c);
                    let sa = get_src(a);
                    let sb = get_src(b);
                    for i in 0..len {
                        dst[i] = if sc[i] != 0.0 { sa[i] } else { sb[i] };
                    }
                }
            }
        }
    }

    #[inline]
    fn root_slice<'a>(
        &self,
        inputs: &'a [&'a [f32]],
        temps: &'a [[f32; 256]],
        base: usize,
        len: usize,
    ) -> &'a [f32] {
        if self.root_reg < self.num_inputs {
            &inputs[self.root_reg][base..base + len]
        } else {
            &temps[self.root_reg - self.num_inputs][..len]
        }
    }

    /// Executes this fused program over `u16` (`BF16` or `F16`) buffers using FP32 accumulation.
    pub fn run_u16(
        &self,
        inputs: &[&[u16]],
        out: &mut [u16],
        rows: usize,
        cols: usize,
        dtype: DType,
    ) {
        let f32_inputs: Vec<Vec<f32>> = inputs
            .iter()
            .map(|sl| {
                sl.iter()
                    .map(|&bits| match dtype {
                        DType::BF16 => bf16::from_bits(bits).to_f32(),
                        DType::F16 => f16::from_bits(bits).to_f32(),
                        _ => f32::from(bits),
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = f32_inputs.iter().map(Vec::as_slice).collect();
        let mut f32_out = vec![0.0_f32; out.len()];
        self.run(&refs, &mut f32_out, rows, cols);
        for (dst, &v) in out.iter_mut().zip(&f32_out) {
            *dst = match dtype {
                DType::BF16 => bf16::from_f32(v).to_bits(),
                DType::F16 => f16::from_f32(v).to_bits(),
                _ => v as u16,
            };
        }
    }

    /// Executes this fused program over flat `f32` slices in parallel with L1-resident SIMD tiles.
    pub fn run(&self, inputs: &[&[f32]], out: &mut [f32], rows: usize, cols: usize) {
        const TILE: usize = 256;
        let num_temps = self.instrs.len().max(1);
        match self.kind {
            FusedKernelKind::Elementwise => {
                const WORK_CHUNK: usize = TILE * 32;
                out.par_chunks_mut(WORK_CHUNK)
                    .enumerate()
                    .for_each(|(chunk_id, dst_chunk)| {
                        let chunk_base = chunk_id * WORK_CHUNK;
                        let mut temps = vec![[0.0_f32; TILE]; num_temps];
                        for (tile_i, tile_out) in dst_chunk.chunks_mut(TILE).enumerate() {
                            let base = chunk_base + tile_i * TILE;
                            let len = tile_out.len();
                            self.eval_tile(inputs, base, len, &mut temps);
                            tile_out.copy_from_slice(self.root_slice(inputs, &temps, base, len));
                        }
                    });
            }
            FusedKernelKind::ElementwiseReduceLast { op, .. } => {
                out.par_iter_mut()
                    .take(rows)
                    .enumerate()
                    .for_each(|(r, dst)| {
                        let row_base = r * cols;
                        let mut temps = vec![[0.0_f32; TILE]; num_temps];
                        *dst = match op {
                            GraphReduceOp::Sum | GraphReduceOp::Mean => {
                                let mut acc = 0.0_f64;
                                let mut off = 0;
                                while off < cols {
                                    let len = TILE.min(cols - off);
                                    self.eval_tile(inputs, row_base + off, len, &mut temps);
                                    let vals = self.root_slice(inputs, &temps, row_base + off, len);
                                    let mut tile_sum = 0.0_f32;
                                    for &v in vals {
                                        tile_sum += v;
                                    }
                                    acc += f64::from(tile_sum);
                                    off += len;
                                }
                                if matches!(op, GraphReduceOp::Mean) {
                                    (acc / (cols as f64)) as f32
                                } else {
                                    acc as f32
                                }
                            }
                            GraphReduceOp::Max => {
                                let mut best = f32::NEG_INFINITY;
                                let mut off = 0;
                                while off < cols {
                                    let len = TILE.min(cols - off);
                                    self.eval_tile(inputs, row_base + off, len, &mut temps);
                                    for &v in self.root_slice(inputs, &temps, row_base + off, len) {
                                        best = best.max(v);
                                    }
                                    off += len;
                                }
                                best
                            }
                            GraphReduceOp::LogSumExp => {
                                let mut rmax = f32::NEG_INFINITY;
                                let mut off = 0;
                                while off < cols {
                                    let len = TILE.min(cols - off);
                                    self.eval_tile(inputs, row_base + off, len, &mut temps);
                                    for &v in self.root_slice(inputs, &temps, row_base + off, len) {
                                        rmax = rmax.max(v);
                                    }
                                    off += len;
                                }
                                let mut rsum = 0.0_f64;
                                let mut off = 0;
                                while off < cols {
                                    let len = TILE.min(cols - off);
                                    self.eval_tile(inputs, row_base + off, len, &mut temps);
                                    for &v in self.root_slice(inputs, &temps, row_base + off, len) {
                                        rsum += f64::from(v - rmax).exp();
                                    }
                                    off += len;
                                }
                                (f64::from(rmax) + rsum.ln()) as f32
                            }
                        };
                    });
            }
        }
    }
}

#[inline]
fn eval_cpu_binary_slice(op: GraphBinaryOp, a: &[f32], b: &[f32], dst: &mut [f32]) {
    match op {
        GraphBinaryOp::Add => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av + bv;
            }
        }
        GraphBinaryOp::Sub => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av - bv;
            }
        }
        GraphBinaryOp::Mul => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av * bv;
            }
        }
        GraphBinaryOp::Div => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av / bv;
            }
        }
        GraphBinaryOp::Max => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av.max(bv);
            }
        }
        GraphBinaryOp::Min => {
            for ((d, &av), &bv) in dst.iter_mut().zip(a).zip(b) {
                *d = av.min(bv);
            }
        }
    }
}

#[inline]
fn eval_cpu_unary_slice(op: GraphUnaryOp, src: &[f32], dst: &mut [f32]) {
    match op {
        GraphUnaryOp::Neg => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = -x;
            }
        }
        GraphUnaryOp::Abs => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x.abs();
            }
        }
        GraphUnaryOp::Exp => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x.exp();
            }
        }
        GraphUnaryOp::Log => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x.ln();
            }
        }
        GraphUnaryOp::Sqrt => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x.sqrt();
            }
        }
        GraphUnaryOp::Rsqrt => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = 1.0 / x.sqrt();
            }
        }
        GraphUnaryOp::Sin => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x.sin();
            }
        }
        GraphUnaryOp::Cos => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x.cos();
            }
        }
        GraphUnaryOp::Tanh => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x.clamp(-20.0, 20.0).tanh();
            }
        }
        GraphUnaryOp::Sigmoid => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = if x >= -80.0 {
                    1.0 / (1.0 + (-x).exp())
                } else {
                    0.0
                };
            }
        }
        GraphUnaryOp::Silu => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = if x >= -80.0 {
                    x / (1.0 + (-x).exp())
                } else {
                    0.0
                };
            }
        }
        GraphUnaryOp::Gelu => {
            const C: f32 = 0.797_884_6;
            for (d, &x) in dst.iter_mut().zip(src) {
                let inner = (C * (0.044_715_f32.mul_add(x * x * x, x))).clamp(-15.0, 15.0);
                *d = 0.5 * x * (1.0 + inner.tanh());
            }
        }
        GraphUnaryOp::Relu => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x.max(0.0);
            }
        }
        GraphUnaryOp::Softplus => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            }
        }
        GraphUnaryOp::Recip => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = 1.0 / x;
            }
        }
        GraphUnaryOp::Square => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x * x;
            }
        }
        GraphUnaryOp::Clamp { min, max } => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x.clamp(min, max);
            }
        }
        GraphUnaryOp::Affine { scale, bias } => {
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x.mul_add(scale, bias);
            }
        }
    }
}
