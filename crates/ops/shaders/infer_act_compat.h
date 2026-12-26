#pragma once

#include "tensa_bf16_compat.h"
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

// Shared FP16 (`half`) and BF16 (`bf16_t`) activation conversion helpers for
// `infer_quant_common.metal`, `infer_attn_lora.metal`, and `audio_infer.metal`.
// Compiles cleanly on Metal 2.4, Metal 3.1, Metal 4.0, and iOS Metal 3.1.

inline float infer_act_to_f32(half v) {
    return float(v);
}

inline float infer_act_to_f32(bf16_t v) {
    return bf16_to_f32(v);
}

template <typename ActT>
inline ActT infer_f32_to_act(float v);

template <>
inline half infer_f32_to_act<half>(float v) {
    return half(v);
}

template <>
inline bf16_t infer_f32_to_act<bf16_t>(float v) {
    return f32_to_bf16(v);
}

inline float4 infer_actx4_to_f32x4(const device half* p) {
    return float4(*reinterpret_cast<const device half4*>(p));
}

inline float4 infer_actx4_to_f32x4(const device bf16_t* p) {
    return bf16x4_to_f32x4(p);
}

inline void infer_store_actx4(device half* p, float4 v) {
    *reinterpret_cast<device half4*>(p) = half4(half(v.x), half(v.y), half(v.z), half(v.w));
}

inline void infer_store_actx4(device bf16_t* p, float4 v) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    *reinterpret_cast<device bfloat4*>(p) =
        bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
#else
    *reinterpret_cast<device ushort4*>(p) = ushort4(
        f32_to_bf16(v.x),
        f32_to_bf16(v.y),
        f32_to_bf16(v.z),
        f32_to_bf16(v.w)
    );
#endif
}

inline float infer_silu_f32(float x) {
    return (x >= -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f;
}

// High-accuracy Abramowitz-Stegun erf GELU (max error < 1.5e-7, matches PyTorch / MLX exact GELU).
inline float infer_gelu_exact_f32(float x) {
    float z = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
               + t * (-1.453152027f + t * 1.061405429f))));
    float erf_abs = 1.0f - poly * exp(-z * z);
    float erf_x = (x >= 0.0f) ? erf_abs : -erf_abs;
    return 0.5f * x * (1.0f + erf_x);
}
