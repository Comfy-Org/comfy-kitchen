# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Header-free NVRTC CUDA kernels and CPU references for LLM, MoE, and KV-cache ops.

Ops registered on ``nvrtc_cuda`` (``{"cuda"}``) and ``nvrtc_cpu`` (``{"cpu"}``):
  - ``moe_prologue_fused`` (RMSNorm + router top-K + W4A16/W4A8/W6A8/NVFP4-prefill quant)
  - ``moe_swiglu_quant_fused`` (SwiGLU + W4A16/W4A8/W6A8/NVFP4-prefill quant)
  - ``moe_epilogue_scatter_fused`` (weighted expert combine + optional shared residual)
  - ``kv_int8_quantize`` / ``kv_int8_dequantize`` (per-group-64 finite-fp16 clamped INT8 KV)
  - ``router_padded_f32`` (padded FP32 router GEMM: N=264 prefill / N=272 decode)
  - ``gdn_norm_gated`` (sigmoid-gated GDN RMSNorm)
  - ``exact_int8_lm_head`` (INT8 full-vocab scorer + optional Cauchy-Schwarz shortlist rescore)
  - ``rmsnorm_f32`` / ``swiglu_residual_f32``
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

import torch

from comfy_kitchen.allocation import allocation_context
from comfy_kitchen.constraints import ExactDims, FunctionConstraints, ParamConstraint, ValidationResult

from . import register_nvrtc_op
from .runtime import assert_same_cuda_device, get_nvrtc_module, safe_int

# Format identifiers for fused MoE prologue / SwiGLU / epilogue ops.
MOE_FMT_W4A8: int = 0
MOE_FMT_W6A8: int = 1
MOE_FMT_NVFP4: int = 2
MOE_FMT_W4A16: int = 3

MOE_PROLOGUE_MAX_D: int = 2048
MOE_PROLOGUE_MAX_E: int = 512
MOE_PROLOGUE_MAX_K: int = 8
MOE_SWIGLU_MAX_D_EXP: int = 512
MOE_NVFP4_MIN_PREFILL_M: int = 64

KV_INT8_GROUP_SIZE: int = 64
KV_INT8_FP16_CLAMP_MAX: float = 65504.0

ROUTER_PAD_PREFILL: int = 264
ROUTER_PAD_DECODE: int = 272

_FLOAT_DTYPES = frozenset({torch.float32, torch.float16, torch.bfloat16})
_MOE_MODULE_KEY = "llm_moe_kv_ops"

LLM_MOE_NVRTC_KERNELS_SRC = r"""
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float ck_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ uint16_t ck_f32_to_bf16_rn(float f) {
    uint32_t x = __float_as_uint(f);
    uint32_t lsb = (x >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((x >> 16) | 0x0040u);
    }
    return (uint16_t)((x + rounding_bias) >> 16);
}

__device__ __forceinline__ float ck_fp16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ uint16_t ck_f32_to_fp16_rn(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

// Positive FP32 -> FP8 E4M3FN encoder with subnormal carry and RNE rounding.
__device__ __forceinline__ uint8_t ck_f32_to_fp8_e4m3fn_pos(float v) {
    if (v != v) return 0x7Fu;
    if (v <= 0.0f) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    uint32_t bits = __float_as_uint(v);
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp < -6) {
        float scaled = v * 512.0f;
        int32_t m = __float2int_rn(scaled);
        if (m < 0) m = 0;
        if (m >= 8) return 0x08u;
        return (uint8_t)m;
    }
    int32_t e4 = exp + 7;
    uint32_t shift = 20u;
    uint32_t m3 = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (m3 & 1u))) {
        m3 += 1u;
        if (m3 == 8u) {
            m3 = 0u;
            e4 += 1;
        }
    }
    if (e4 >= 15) {
        if (e4 > 15 || m3 >= 7u) return 0x7Eu;
    }
    return (uint8_t)(((uint32_t)e4 << 3) | (m3 & 7u));
}

__device__ __forceinline__ float ck_fp8_e4m3fn_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)b & 0x80u) << 24;
    uint32_t exp = ((uint32_t)b >> 3) & 0x0Fu;
    uint32_t mant = (uint32_t)b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = (float)mant * 0.001953125f;
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7FC00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

// IEEE round-to-nearest-even FP32 -> E2M1 FP4 code (0..15).
__device__ __forceinline__ uint32_t ck_f32_to_e2m1_rn(float v) {
    if (v != v) return 0u;
    uint32_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint32_t mag;
    if (a <= 0.25f) {
        mag = 0u;
    } else if (a < 0.75f) {
        mag = 1u;
    } else if (a <= 1.25f) {
        mag = 2u;
    } else if (a < 1.75f) {
        mag = 3u;
    } else if (a <= 2.5f) {
        mag = 4u;
    } else if (a < 3.5f) {
        mag = 5u;
    } else if (a <= 5.0f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return sign | mag;
}

__device__ __forceinline__ float ck_finite_clamp(float v, float lim) {
    if (v != v) return 0.0f;
    return fminf(fmaxf(v, -lim), lim);
}

__device__ __forceinline__ float ck_warp_reduce_sum(float v) {
    for (int32_t off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float ck_warp_reduce_max(float v) {
    for (int32_t off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Fused MoE prologue: RMSNorm + router softmax/top-K/renorm + activation quant/gather.
// format_id: 0 = W4A8, 1 = W6A8, 2 = NVFP4 (M >= 64 prefill only), 3 = W4A16 (BF16).
extern "C" __global__ void __launch_bounds__(256, 2)
ck_moe_prologue_fused(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ rms_w_bf16,
    const float*    __restrict__ router_logits,
    int8_t*         __restrict__ out_q_int8,
    float*          __restrict__ out_scale_f32,
    uint8_t*        __restrict__ out_q_fp4,
    uint8_t*        __restrict__ out_sf_fp8,
    uint16_t*       __restrict__ out_act_bf16,
    int32_t*        __restrict__ out_topk_ids,
    float*          __restrict__ out_topk_w,
    int32_t M,
    int32_t D,
    int32_t E,
    int32_t K,
    float eps,
    float nvfp4_global_scale,
    int32_t format_id
) {
    int32_t m = (int32_t)blockIdx.x;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t lane = tid & 31;
    int32_t warp = tid >> 5;
    if (m >= M || D < 16 || D > 2048 || E < 1 || E > 512 || K < 1 || K > 8 || K > E) return;
    if (format_id == 2 && M < 64) return;

    __shared__ float smem_red[8];
    __shared__ float s_inv_rms;
    __shared__ float s_max_logit;
    __shared__ float s_rsum;
    __shared__ float s_amax;
    __shared__ float smem_norm[2048];
    __shared__ float smem_router[512];
    __shared__ uint8_t smem_picked[512];
    __shared__ float smem_topk_w[8];
    __shared__ int32_t smem_topk_id[8];

    const uint16_t* x_row = x_bf16 + (uint64_t)m * (uint64_t)D;
    float x_local_amax = 0.0f;
    for (int32_t i = tid; i < D; i += 256) {
        float v = ck_finite_clamp(ck_bf16_to_f32(x_row[i]), 1e18f);
        smem_norm[i] = v;
        x_local_amax = fmaxf(x_local_amax, fabsf(v));
    }
    x_local_amax = ck_warp_reduce_max(x_local_amax);
    if (lane == 0) smem_red[warp] = x_local_amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_red[lane] : 0.0f;
        v = ck_warp_reduce_max(v);
        if (lane == 0) s_amax = v;
    }
    __syncthreads();
    float rms_scale = fmaxf(s_amax, 1.0f);
    float inv_rms_scale = __fdiv_rn(1.0f, rms_scale);
    float sum_sq = 0.0f;
    for (int32_t i = tid; i < D; i += 256) {
        float vs = __fmul_rn(smem_norm[i], inv_rms_scale);
        sum_sq += vs * vs;
    }
    sum_sq = ck_warp_reduce_sum(sum_sq);
    if (lane == 0) smem_red[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_red[lane] : 0.0f;
        v = ck_warp_reduce_sum(v);
        if (lane == 0) {
            float scaled_eps = __fmul_rn(__fmul_rn(eps, inv_rms_scale), inv_rms_scale);
            float scaled_rms = __fsqrt_rn(__fadd_rn(__fdiv_rn(v, (float)D), scaled_eps));
            s_inv_rms = __fdiv_rn(inv_rms_scale, scaled_rms);
        }
    }
    __syncthreads();
    float inv_rms = s_inv_rms;

    float local_amax = 0.0f;
    for (int32_t i = tid; i < D; i += 256) {
        float v = ck_finite_clamp(smem_norm[i] * inv_rms * ck_bf16_to_f32(rms_w_bf16[i]), 1e30f);
        smem_norm[i] = v;
        local_amax = fmaxf(local_amax, fabsf(v));
    }

    const float neg_inf = __uint_as_float(0xFF800000u);
    float rmax = neg_inf;
    uint64_t r_base = (uint64_t)m * (uint64_t)E;
    for (int32_t e = tid; e < E; e += 256) {
        float rl = router_logits[r_base + (uint64_t)e];
        smem_router[e] = rl;
        rmax = fmaxf(rmax, rl);
    }
    rmax = ck_warp_reduce_max(rmax);
    if (lane == 0) smem_red[warp] = rmax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_red[lane] : neg_inf;
        v = ck_warp_reduce_max(v);
        if (lane == 0) s_max_logit = v;
    }
    __syncthreads();
    float max_logit = s_max_logit;

    float rsum = 0.0f;
    for (int32_t e = tid; e < E; e += 256) {
        float rl = smem_router[e];
        float ex = (rl == rl && max_logit == max_logit) ? expf(rl - max_logit) : 0.0f;
        smem_router[e] = ex;
        rsum += ex;
    }
    rsum = ck_warp_reduce_sum(rsum);
    if (lane == 0) smem_red[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_red[lane] : 0.0f;
        v = ck_warp_reduce_sum(v);
        if (lane == 0) s_rsum = v;
    }
    __syncthreads();
    float inv_rsum = __fdiv_rn(1.0f, fmaxf(s_rsum, 1e-12f));
    for (int32_t e = tid; e < E; e += 256) {
        smem_router[e] = __fmul_rn(smem_router[e], inv_rsum);
        smem_picked[e] = 0u;
    }
    __syncthreads();

    if (tid == 0) {
        float w_sum = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            float best_v = neg_inf;
            int32_t best_i = -1;
            for (int32_t e = 0; e < E; ++e) {
                if (smem_picked[e]) continue;
                float p = smem_router[e];
                if (best_i < 0 || ((p == p) && (!(best_v == best_v) || p > best_v))) {
                    best_v = p;
                    best_i = e;
                }
            }
            if (best_i < 0) best_i = k;
            float clean_v = (best_v == best_v && best_v > 0.0f) ? best_v : 0.0f;
            smem_picked[best_i] = 1u;
            smem_topk_id[k] = best_i;
            smem_topk_w[k] = clean_v;
            w_sum += clean_v;
        }
        float inv_wsum = (w_sum > 0.0f) ? __fdiv_rn(1.0f, fmaxf(w_sum, 1e-12f)) : 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            out_topk_ids[(uint64_t)m * (uint64_t)K + (uint64_t)k] = smem_topk_id[k];
            out_topk_w[(uint64_t)m * (uint64_t)K + (uint64_t)k] = smem_topk_w[k] * inv_wsum;
        }
    }

    if (format_id == 0 || format_id == 1) {
        float amax = ck_warp_reduce_max(local_amax);
        if (lane == 0) smem_red[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem_red[lane] : 0.0f;
            v = ck_warp_reduce_max(v);
            if (lane == 0) s_amax = v;
        }
        __syncthreads();
        float row_scale = fmaxf(s_amax / 127.0f, 1e-8f);
        float inv_scale = 1.0f / row_scale;

        if (tid < K) {
            out_scale_f32[(uint64_t)m * (uint64_t)K + (uint64_t)tid] = row_scale;
        }
        for (int32_t i = tid; i < D; i += 256) {
            float qf = smem_norm[i] * inv_scale;
            int32_t qi = __float2int_rn(fminf(fmaxf(qf, -127.0f), 127.0f));
            int8_t qb = (int8_t)qi;
            for (int32_t k = 0; k < K; ++k) {
                out_q_int8[((uint64_t)m * (uint64_t)K + (uint64_t)k) * (uint64_t)D + (uint64_t)i] = qb;
            }
        }
    } else if (format_id == 3) {
        if (tid < K) {
            out_scale_f32[(uint64_t)m * (uint64_t)K + (uint64_t)tid] = 1.0f;
        }
        for (int32_t i = tid; i < D; i += 256) {
            uint16_t hb = ck_f32_to_bf16_rn(smem_norm[i]);
            for (int32_t k = 0; k < K; ++k) {
                out_act_bf16[((uint64_t)m * (uint64_t)K + (uint64_t)k) * (uint64_t)D + (uint64_t)i] = hb;
            }
        }
    } else {
        __syncthreads();
        int32_t num_blocks = D >> 4;
        if (tid < num_blocks) {
            int32_t base = tid << 4;
            float bmax = 0.0f;
            for (int32_t j = 0; j < 16; ++j) {
                bmax = fmaxf(bmax, fabsf(smem_norm[base + j]));
            }
            float raw_sf = (bmax / 6.0f) / fmaxf(nvfp4_global_scale, 1e-12f);
            uint8_t sf_byte = ck_f32_to_fp8_e4m3fn_pos(raw_sf);
            float eff_scale = ck_fp8_e4m3fn_to_f32(sf_byte) * nvfp4_global_scale;
            float inv_eff = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;

            // Blackwell e2m1x2 lo_first nibble packing: (c1 << 4) | c0 in a single uint64_t register.
            uint64_t packed_u64 = 0ULL;
            for (int32_t p = 0; p < 8; ++p) {
                uint32_t c0 = ck_f32_to_e2m1_rn(smem_norm[base + 2 * p] * inv_eff);
                uint32_t c1 = ck_f32_to_e2m1_rn(smem_norm[base + 2 * p + 1] * inv_eff);
                uint64_t byte_v = (uint64_t)(((c1 & 0x0Fu) << 4) | (c0 & 0x0Fu));
                packed_u64 |= (byte_v << (p * 8));
            }
            int32_t half_d = D >> 1;
            int32_t out_byte_base = tid << 3;
            for (int32_t k = 0; k < K; ++k) {
                uint64_t row_idx = (uint64_t)m * (uint64_t)K + (uint64_t)k;
                out_sf_fp8[row_idx * (uint64_t)num_blocks + (uint64_t)tid] = sf_byte;
                uint8_t* dst = out_q_fp4 + row_idx * (uint64_t)half_d + (uint64_t)out_byte_base;
                for (int32_t p = 0; p < 8; ++p) {
                    dst[p] = (uint8_t)((packed_u64 >> (p * 8)) & 0xFFu);
                }
            }
        }
    }
}

// Fused inter-GEMM SwiGLU + activation quantization.
extern "C" __global__ void __launch_bounds__(256, 2)
ck_moe_swiglu_quant_fused(
    const uint16_t* __restrict__ gate_up_bf16,
    int8_t*         __restrict__ mid_q_int8,
    float*          __restrict__ mid_scale_f32,
    uint8_t*        __restrict__ mid_q_fp4,
    uint8_t*        __restrict__ mid_sf_fp8,
    uint16_t*       __restrict__ mid_act_bf16,
    int32_t MK,
    int32_t M,
    int32_t D_EXP,
    float nvfp4_global_scale,
    int32_t format_id
) {
    int32_t row = (int32_t)blockIdx.x;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t lane = tid & 31;
    int32_t warp = tid >> 5;
    if (row >= MK || D_EXP < 16 || D_EXP > 512) return;
    if (format_id == 2 && M < 64) return;

    __shared__ float smem_act[512];
    __shared__ float smem_red[8];
    __shared__ float s_amax;

    const uint16_t* gu_row = gate_up_bf16 + (uint64_t)row * (uint64_t)(2 * D_EXP);
    float local_amax = 0.0f;
    for (int32_t i = tid; i < D_EXP; i += 256) {
        float g = ck_bf16_to_f32(gu_row[i]);
        float u = ck_bf16_to_f32(gu_row[D_EXP + i]);
        float sig = 1.0f / (1.0f + expf(-g));
        float act = ck_finite_clamp((g * sig) * u, 1e30f);
        smem_act[i] = act;
        local_amax = fmaxf(local_amax, fabsf(act));
    }

    if (format_id == 0 || format_id == 1) {
        float amax = ck_warp_reduce_max(local_amax);
        if (lane == 0) smem_red[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem_red[lane] : 0.0f;
            v = ck_warp_reduce_max(v);
            if (lane == 0) s_amax = v;
        }
        __syncthreads();
        float row_scale = fmaxf(s_amax / 127.0f, 1e-8f);
        float inv_scale = 1.0f / row_scale;
        if (tid == 0) mid_scale_f32[row] = row_scale;

        int8_t* dst = mid_q_int8 + (uint64_t)row * (uint64_t)D_EXP;
        for (int32_t i = tid; i < D_EXP; i += 256) {
            float qf = smem_act[i] * inv_scale;
            dst[i] = (int8_t)__float2int_rn(fminf(fmaxf(qf, -127.0f), 127.0f));
        }
    } else if (format_id == 3) {
        if (tid == 0) mid_scale_f32[row] = 1.0f;
        uint16_t* dst = mid_act_bf16 + (uint64_t)row * (uint64_t)D_EXP;
        for (int32_t i = tid; i < D_EXP; i += 256) {
            dst[i] = ck_f32_to_bf16_rn(smem_act[i]);
        }
    } else {
        __syncthreads();
        int32_t num_blocks = D_EXP >> 4;
        if (tid < num_blocks) {
            int32_t base = tid << 4;
            float bmax = 0.0f;
            for (int32_t j = 0; j < 16; ++j) {
                bmax = fmaxf(bmax, fabsf(smem_act[base + j]));
            }
            float raw_sf = (bmax / 6.0f) / fmaxf(nvfp4_global_scale, 1e-12f);
            uint8_t sf_byte = ck_f32_to_fp8_e4m3fn_pos(raw_sf);
            float eff_scale = ck_fp8_e4m3fn_to_f32(sf_byte) * nvfp4_global_scale;
            float inv_eff = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;

            mid_sf_fp8[(uint64_t)row * (uint64_t)num_blocks + (uint64_t)tid] = sf_byte;
            uint8_t* dst = mid_q_fp4 + (uint64_t)row * (uint64_t)(D_EXP >> 1) + (uint64_t)(tid << 3);
            for (int32_t p = 0; p < 8; ++p) {
                uint32_t c0 = ck_f32_to_e2m1_rn(smem_act[base + 2 * p] * inv_eff);
                uint32_t c1 = ck_f32_to_e2m1_rn(smem_act[base + 2 * p + 1] * inv_eff);
                dst[p] = (uint8_t)(((c1 & 0x0Fu) << 4) | (c0 & 0x0Fu));
            }
        }
    }
}

// Fused MoE epilogue scatter (0 atomicAdd races; no __restrict__ on shared/out for safe aliasing).
extern "C" __global__ void __launch_bounds__(256, 2)
ck_moe_epilogue_scatter_fused(
    const uint16_t* __restrict__ down_out_bf16,
    const float*    __restrict__ down_scale_f32,
    const float*    __restrict__ topk_w_f32,
    const uint16_t* shared_bf16,
    uint16_t*       y_out_bf16,
    int32_t M,
    int32_t D,
    int32_t K,
    int32_t has_shared
) {
    if (M <= 0 || D <= 0) return;
    int32_t d_tiles = (int32_t)(((int64_t)D + 255LL) >> 8);
    int32_t blk = (int32_t)blockIdx.x;
    int32_t m = blk / d_tiles;
    int32_t d_tile = blk - m * d_tiles;
    int64_t d = ((int64_t)d_tile << 8) + (int64_t)threadIdx.x;
    if (m >= M || d >= (int64_t)D) return;

    float acc = 0.0f;
    uint64_t mk_base = (uint64_t)m * (uint64_t)K;
    for (int32_t k = 0; k < K; ++k) {
        uint64_t r = mk_base + (uint64_t)k;
        float v = ck_bf16_to_f32(down_out_bf16[r * (uint64_t)D + (uint64_t)d]);
        float s = down_scale_f32[r];
        float w = topk_w_f32[r];
        acc += (v * s) * w;
    }
    if (has_shared) {
        acc += ck_bf16_to_f32(shared_bf16[(uint64_t)m * (uint64_t)D + (uint64_t)d]);
    }
    y_out_bf16[(uint64_t)m * (uint64_t)D + (uint64_t)d] = ck_f32_to_bf16_rn(acc);
}

// Finite-fp16 clamped KV INT8 quantizer (per-group-64, fp16 scale, int64_t warp_id).
extern "C" __global__ void __launch_bounds__(256, 4)
ck_kv_int8_quantize_clamped_f16s(
    const uint16_t* __restrict__ kv_in,
    int8_t*         __restrict__ q_out,
    uint16_t*       __restrict__ scale_out,
    int64_t num_groups,
    int32_t is_fp16
) {
    int64_t warp_id = (((int64_t)blockIdx.x * (int64_t)blockDim.x) + (int64_t)threadIdx.x) >> 5;
    int32_t lane    = (int32_t)(threadIdx.x & 31);
    if (warp_id >= num_groups) return;

    int64_t base = warp_id * 64LL;
    uint16_t raw0 = kv_in[base + lane];
    uint16_t raw1 = kv_in[base + lane + 32];
    float v0 = is_fp16 ? ck_fp16_to_f32(raw0) : ck_bf16_to_f32(raw0);
    float v1 = is_fp16 ? ck_fp16_to_f32(raw1) : ck_bf16_to_f32(raw1);

    v0 = (v0 != v0) ? 0.0f : fminf(fmaxf(v0, -65504.0f), 65504.0f);
    v1 = (v1 != v1) ? 0.0f : fminf(fmaxf(v1, -65504.0f), 65504.0f);

    float local_max = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    float amax = local_max;

    float scale_f32 = fminf(amax * (1.0f / 127.0f), 515.5f);
    uint16_t scale_h = ck_f32_to_fp16_rn(scale_f32);
    float scale_rt = ck_fp16_to_f32(scale_h);
    float inv_scale = (scale_rt > 0.0f) ? (1.0f / scale_rt) : 0.0f;

    int32_t q0 = __float2int_rn(fminf(fmaxf(v0 * inv_scale, -127.0f), 127.0f));
    int32_t q1 = __float2int_rn(fminf(fmaxf(v1 * inv_scale, -127.0f), 127.0f));

    q_out[base + lane]      = (int8_t)q0;
    q_out[base + lane + 32] = (int8_t)q1;
    if (lane == 0) {
        scale_out[warp_id] = scale_h;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
ck_kv_int8_quantize_clamped_f32_f16s(
    const float* __restrict__ kv_in,
    int8_t*      __restrict__ q_out,
    uint16_t*    __restrict__ scale_out,
    int64_t num_groups
) {
    int64_t warp_id = (((int64_t)blockIdx.x * (int64_t)blockDim.x) + (int64_t)threadIdx.x) >> 5;
    int32_t lane    = (int32_t)(threadIdx.x & 31);
    if (warp_id >= num_groups) return;

    int64_t base = warp_id * 64LL;
    float v0 = kv_in[base + lane];
    float v1 = kv_in[base + lane + 32];

    v0 = (v0 != v0) ? 0.0f : fminf(fmaxf(v0, -65504.0f), 65504.0f);
    v1 = (v1 != v1) ? 0.0f : fminf(fmaxf(v1, -65504.0f), 65504.0f);

    float local_max = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    float amax = local_max;

    float scale_f32 = fminf(amax * (1.0f / 127.0f), 515.5f);
    uint16_t scale_h = ck_f32_to_fp16_rn(scale_f32);
    float scale_rt = ck_fp16_to_f32(scale_h);
    float inv_scale = (scale_rt > 0.0f) ? (1.0f / scale_rt) : 0.0f;

    int32_t q0 = __float2int_rn(fminf(fmaxf(v0 * inv_scale, -127.0f), 127.0f));
    int32_t q1 = __float2int_rn(fminf(fmaxf(v1 * inv_scale, -127.0f), 127.0f));

    q_out[base + lane]      = (int8_t)q0;
    q_out[base + lane + 32] = (int8_t)q1;
    if (lane == 0) {
        scale_out[warp_id] = scale_h;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
ck_kv_int8_dequantize_f16s(
    const int8_t* __restrict__ q_in,
    const void*   __restrict__ scale_in,
    float*        __restrict__ out_f32,
    int64_t num_groups,
    int32_t scale_dtype_code
) {
    int64_t warp_id = (((int64_t)blockIdx.x * (int64_t)blockDim.x) + (int64_t)threadIdx.x) >> 5;
    int32_t lane    = (int32_t)(threadIdx.x & 31);
    if (warp_id >= num_groups) return;

    float sc;
    if (scale_dtype_code == 2) {
        sc = ((const float*)scale_in)[warp_id];
    } else {
        uint16_t sraw = ((const uint16_t*)scale_in)[warp_id];
        sc = (scale_dtype_code == 1) ? ck_fp16_to_f32(sraw) : ck_bf16_to_f32(sraw);
    }
    int64_t base = warp_id * 64LL;
    out_f32[base + lane]      = __fmul_rn((float)q_in[base + lane], sc);
    out_f32[base + lane + 32] = __fmul_rn((float)q_in[base + lane + 32], sc);
}

// Zero-padded FP32 router GEMM with fixed sequential K reduction (M on blockIdx.x).
extern "C" __global__ void __launch_bounds__(256)
ck_router_padded_f32(
    const float* __restrict__ hidden,
    const float* __restrict__ w_pad,
    float*       __restrict__ logits,
    int32_t M,
    int32_t N_pad,
    int32_t K
) {
    int32_t m = (int32_t)blockIdx.x;
    int32_t n = (int32_t)(blockIdx.y * blockDim.x + threadIdx.x);
    if (m >= M || n >= N_pad) return;
    const float* h_row = hidden + (uint64_t)m * (uint64_t)K;
    const float* w_row = w_pad + (uint64_t)n * (uint64_t)K;
    float acc = 0.0f;
    for (int32_t k = 0; k < K; ++k) {
        acc = __fadd_rn(acc, __fmul_rn(h_row[k], w_row[k]));
    }
    logits[(uint64_t)m * (uint64_t)N_pad + (uint64_t)n] = acc;
}

// Sigmoid-gated GDN RMSNorm: y = rmsnorm(x) * weight * sigmoid(gate).
extern "C" __global__ void __launch_bounds__(256)
ck_gdn_norm_gated_f32(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ weight,
    float*       __restrict__ out,
    int32_t T,
    int32_t D,
    float eps
) {
    __shared__ float slots[256];
    __shared__ float s_inv;
    int32_t row = (int32_t)blockIdx.x;
    if (row >= T) return;
    int32_t tid = (int32_t)threadIdx.x;
    int32_t nthr = (int32_t)blockDim.x;
    const float* xr = x + (uint64_t)row * (uint64_t)D;
    const float* gr = gate + (uint64_t)row * (uint64_t)D;
    float* yr = out + (uint64_t)row * (uint64_t)D;
    for (int32_t s = tid; s < 256; s += nthr) {
        float p = 0.0f;
        for (int32_t i = s; i < D; i += 256) {
            float v = xr[i];
            p = __fadd_rn(p, __fmul_rn(v, v));
        }
        slots[s] = p;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int32_t s = 0; s < 256; ++s) {
            tot = __fadd_rn(tot, slots[s]);
        }
        float mean = __fdiv_rn(tot, (float)D);
        s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    }
    __syncthreads();
    float inv = s_inv;
    for (int32_t i = tid; i < D; i += nthr) {
        float g = gr[i];
        float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
        yr[i] = __fmul_rn(__fmul_rn(__fmul_rn(xr[i], inv), weight[i]), sig);
    }
}

// Exact-INT8 full-vocab lm_head scorer (flattened (M, vocab_tile) on blockIdx.x).
extern "C" __global__ void __launch_bounds__(256, 2)
ck_exact_int8_lm_head_f32(
    const int8_t* __restrict__ h_i8,
    const float*  __restrict__ h_scales,
    const int8_t* __restrict__ w_i8,
    const float*  __restrict__ w_scales,
    float*        __restrict__ logits_out,
    int32_t M,
    int32_t V,
    int32_t K
) {
    if (M <= 0 || V <= 0) return;
    int32_t v_tiles = (int32_t)(((int64_t)V + 255LL) >> 8);
    int32_t blk = (int32_t)blockIdx.x;
    int32_t m = blk / v_tiles;
    int32_t v_tile = blk - m * v_tiles;
    int64_t row = ((int64_t)v_tile << 8) + (int64_t)threadIdx.x;
    if (row >= (int64_t)V || m >= M) return;

    const int8_t* h_row = h_i8 + (uint64_t)m * (uint64_t)K;
    const int8_t* w_row = w_i8 + (uint64_t)row * (uint64_t)K;
    int64_t acc = 0;
    for (int32_t k = 0; k < K; ++k) {
        acc += (int64_t)((int32_t)h_row[k] * (int32_t)w_row[k]);
    }
    logits_out[(uint64_t)m * (uint64_t)V + (uint64_t)row] = (float)acc * h_scales[m] * w_scales[row];
}

// Sound Cauchy-Schwarz predicate + in-place exact IEEE-754 FP32 rescorer (flattened (M, vocab_tile) on blockIdx.x).
// Zero atomics and zero survivor cap: every (m, v) with lq + eps >= thr[m] is rescored in place.
extern "C" __global__ void __launch_bounds__(128, 2)
ck_lm_head_cauchy_rescore_inplace_f32(
    const float* __restrict__ hidden,
    const float* __restrict__ rescore_weights,
    const float* __restrict__ h_norms,
    const float* __restrict__ h_err_norms,
    const float* __restrict__ row_err_l2,
    const float* __restrict__ w_hat_norms,
    const float* __restrict__ thr,
    float*       __restrict__ logits_io,
    int32_t M,
    int32_t V,
    int32_t K
) {
    if (M <= 0 || V <= 0) return;
    int32_t v_tiles = (int32_t)(((int64_t)V + 127LL) >> 7);
    int32_t blk = (int32_t)blockIdx.x;
    int32_t m = blk / v_tiles;
    int32_t v_tile = blk - m * v_tiles;
    int64_t v = ((int64_t)v_tile << 7) + (int64_t)threadIdx.x;
    if (v >= (int64_t)V || m >= M) return;

    uint64_t idx = (uint64_t)m * (uint64_t)V + (uint64_t)v;
    float eps = __fadd_rn(__fmul_rn(h_norms[m], row_err_l2[v]), __fmul_rn(h_err_norms[m], w_hat_norms[v]));
    float upper = __fadd_rn(logits_io[idx], eps);
    if (upper >= thr[m]) {
        const float* h_row = hidden + (uint64_t)m * (uint64_t)K;
        const float* w_row = rescore_weights + (uint64_t)v * (uint64_t)K;
        float acc = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            acc = __fadd_rn(acc, __fmul_rn(h_row[k], w_row[k]));
        }
        logits_io[idx] = acc;
    }
}

// Exact sequential IEEE-754 FP32 row rescorer for lm_head shortlists (M on blockIdx.x).
extern "C" __global__ void __launch_bounds__(128, 2)
ck_lm_head_rescore_rows_f32(
    const float*   __restrict__ hidden,
    const float*   __restrict__ rescore_weights,
    const float*   __restrict__ rescore_scales,
    const int32_t* __restrict__ row_ids,
    const int32_t* __restrict__ row_counts,
    float*         __restrict__ logits_out,
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t R,
    int32_t weights_indexed_by_slot
) {
    if (M <= 0 || R <= 0) return;
    int32_t r_tiles = (int32_t)(((int64_t)R + 127LL) >> 7);
    int32_t blk = (int32_t)blockIdx.x;
    int32_t m = blk / r_tiles;
    int32_t r_tile = blk - m * r_tiles;
    int64_t r = ((int64_t)r_tile << 7) + (int64_t)threadIdx.x;
    if (m >= M) return;
    int32_t cnt = (row_counts != 0) ? row_counts[m] : R;
    if (r >= (int64_t)cnt || r >= (int64_t)R) return;

    int32_t vid = row_ids[(uint64_t)m * (uint64_t)R + (uint64_t)r];
    if (vid < 0 || vid >= V) return;

    const float* h_row = hidden + (uint64_t)m * (uint64_t)K;
    int32_t w_idx = weights_indexed_by_slot ? (int32_t)r : vid;
    const float* w_row = rescore_weights + (uint64_t)w_idx * (uint64_t)K;
    float sc = (rescore_scales != 0) ? rescore_scales[w_idx] : 1.0f;
    float acc = 0.0f;
    for (int32_t k = 0; k < K; ++k) {
        float wf = __fmul_rn(w_row[k], sc);
        acc = __fadd_rn(acc, __fmul_rn(h_row[k], wf));
    }
    logits_out[(uint64_t)m * (uint64_t)V + (uint64_t)vid] = acc;
}

// IEEE-exact FP32 RMSNorm (M rows on blockIdx.x, 0 rsqrt.approx).
extern "C" __global__ void __launch_bounds__(256, 2)
ck_rmsnorm_f32(
    const float* __restrict__ x_in,
    const float* __restrict__ norm_w,
    float*       __restrict__ x_out,
    int32_t M,
    int32_t dim,
    float eps
) {
    __shared__ float smem[8];
    int32_t m = (int32_t)blockIdx.x;
    if (m >= M) return;
    int32_t tid = (int32_t)threadIdx.x;
    const float* xr = x_in + (uint64_t)m * (uint64_t)dim;
    float* yr = x_out + (uint64_t)m * (uint64_t)dim;
    float sum_sq = 0.0f;
    for (int32_t i = tid; i < dim; i += (int32_t)blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }
    sum_sq = ck_warp_reduce_sum(sum_sq);
    int32_t lane = tid & 31;
    int32_t warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        for (int32_t off = 4; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        }
        if (lane == 0) {
            smem[0] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(val, (float)dim), eps)));
        }
    }
    __syncthreads();
    float inv_rms = smem[0];
    for (int32_t i = tid; i < dim; i += (int32_t)blockDim.x) {
        yr[i] = xr[i] * inv_rms * norm_w[i];
    }
}

// Fused SwiGLU + scaled residual add.
extern "C" __global__ void __launch_bounds__(256, 2)
ck_swiglu_residual_f32(
    const float* __restrict__ gate_in,
    const float* __restrict__ up_in,
    const float* __restrict__ residual_in,
    float*       __restrict__ out,
    int32_t numel,
    float residual_scale
) {
    int32_t idx = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= numel) return;
    float g = gate_in[idx];
    float silu = g / (1.0f + expf(-g));
    out[idx] = residual_in[idx] + residual_scale * (silu * up_in[idx]);
}
"""

LLM_MOE_KERNEL_NAMES = (
    "ck_moe_prologue_fused",
    "ck_moe_swiglu_quant_fused",
    "ck_moe_epilogue_scatter_fused",
    "ck_kv_int8_quantize_clamped_f16s",
    "ck_kv_int8_quantize_clamped_f32_f16s",
    "ck_kv_int8_dequantize_f16s",
    "ck_router_padded_f32",
    "ck_gdn_norm_gated_f32",
    "ck_exact_int8_lm_head_f32",
    "ck_lm_head_cauchy_rescore_inplace_f32",
    "ck_lm_head_rescore_rows_f32",
    "ck_rmsnorm_f32",
    "ck_swiglu_residual_f32",
)


def _get_llm_moe_runtime(device: torch.device | int | None = None):
    return get_nvrtc_module(
        _MOE_MODULE_KEY,
        src=LLM_MOE_NVRTC_KERNELS_SRC,
        kernel_names=LLM_MOE_KERNEL_NAMES,
        prog_name="llm_moe_kv_ops.cu",
        device=device,
    )


def _is_finite_positive(value: Any) -> bool:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0.0


def resolve_moe_quant_format(quant_format: str | int) -> int:
    if isinstance(quant_format, int) and not isinstance(quant_format, bool):
        if quant_format in (MOE_FMT_W4A8, MOE_FMT_W6A8, MOE_FMT_NVFP4, MOE_FMT_W4A16):
            return quant_format
        raise ValueError(f"Unsupported quant_format id: {quant_format!r}")
    key = str(quant_format).strip().upper()
    mapping = {
        "W4A8": MOE_FMT_W4A8,
        "W6A8": MOE_FMT_W6A8,
        "NVFP4": MOE_FMT_NVFP4,
        "W4A16": MOE_FMT_W4A16,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported quant_format {quant_format!r}; expected one of {tuple(mapping)}")
    return mapping[key]


def resolve_router_n_pad(phase: str) -> int:
    key = str(phase).strip().lower()
    if key == "prefill":
        return ROUTER_PAD_PREFILL
    if key == "decode":
        return ROUTER_PAD_DECODE
    raise ValueError(f"phase must be 'prefill' or 'decode', got {phase!r}")


def resolve_gdn_norm_num_warps(num_tokens: int) -> int:
    return 1 if int(num_tokens) <= 16 else 8


# =============================================================================
# Validation call rules
# =============================================================================


def _moe_prologue_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    x = kwargs.get("x")
    rms_w = kwargs.get("rms_w")
    router_logits = kwargs.get("router_logits")
    top_k_raw = kwargs.get("top_k", 8)
    eps = kwargs.get("eps", 1e-6)
    quant_format = kwargs.get("quant_format", "W4A8")
    nvfp4_global_scale = kwargs.get("nvfp4_global_scale", 1.0)
    if x is None:
        return ValidationResult.fail("x", "required tensor x must not be None")
    if rms_w is None:
        return ValidationResult.fail("rms_w", "required tensor rms_w must not be None")
    if router_logits is None:
        return ValidationResult.fail("router_logits", "required tensor router_logits must not be None")
    k_int, k_err = safe_int(top_k_raw, "top_k")
    if k_err is not None:
        return k_err
    assert k_int is not None
    try:
        fmt_id = resolve_moe_quant_format(quant_format)
    except ValueError as exc:
        return ValidationResult.fail("quant_format", str(exc))
    if not _is_finite_positive(eps):
        return ValidationResult.fail("eps", f"must be finite and > 0, got {eps!r}")
    m, d = x.shape
    if m < 1:
        return ValidationResult.fail("x", f"M must be >= 1, got {m}")
    if d < 16 or d > MOE_PROLOGUE_MAX_D or d % 16 != 0:
        return ValidationResult.fail("x", f"D={d} must be in [16, {MOE_PROLOGUE_MAX_D}] and divisible by 16")
    if fmt_id == MOE_FMT_NVFP4 and m < MOE_NVFP4_MIN_PREFILL_M:
        return ValidationResult.fail(
            "quant_format",
            f"NVFP4 MoE prologue is prefill-only (M={m} < {MOE_NVFP4_MIN_PREFILL_M}); use W4A16, W4A8, or W6A8",
        )
    if fmt_id == MOE_FMT_NVFP4 and not _is_finite_positive(nvfp4_global_scale):
        return ValidationResult.fail("nvfp4_global_scale", f"must be finite and > 0, got {nvfp4_global_scale!r}")
    if tuple(rms_w.shape) != (d,):
        return ValidationResult.fail("rms_w", f"expected {(d,)}, got {tuple(rms_w.shape)}")
    rm, e = router_logits.shape
    if rm != m:
        return ValidationResult.fail("router_logits", f"M mismatch: {rm} != {m}")
    if e < 1 or e > MOE_PROLOGUE_MAX_E:
        return ValidationResult.fail("router_logits", f"E={e} must be in [1, {MOE_PROLOGUE_MAX_E}]")
    if k_int < 1 or k_int > min(MOE_PROLOGUE_MAX_K, e):
        return ValidationResult.fail("top_k", f"top_k={k_int} must be in [1, {min(MOE_PROLOGUE_MAX_K, e)}]")
    return ValidationResult.ok()


def _moe_swiglu_quant_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    gate_up = kwargs.get("gate_up")
    quant_format = kwargs.get("quant_format", "W4A8")
    nvfp4_global_scale = kwargs.get("nvfp4_global_scale", 1.0)
    m_tokens = kwargs.get("m_tokens")
    top_k_raw = kwargs.get("top_k", 8)
    topk_ids = kwargs.get("topk_ids")
    topk_w = kwargs.get("topk_w")
    if gate_up is None:
        return ValidationResult.fail("gate_up", "required tensor gate_up must not be None")
    try:
        fmt_id = resolve_moe_quant_format(quant_format)
    except ValueError as exc:
        return ValidationResult.fail("quant_format", str(exc))
    mk, two_d = gate_up.shape
    if mk < 1:
        return ValidationResult.fail("gate_up", f"MK must be >= 1, got {mk}")
    if two_d < 32 or two_d % 32 != 0:
        return ValidationResult.fail("gate_up", f"2*D_EXP={two_d} must be >= 32 and divisible by 32")
    d_exp = two_d // 2
    if d_exp > MOE_SWIGLU_MAX_D_EXP:
        return ValidationResult.fail("gate_up", f"D_EXP={d_exp} exceeds SMEM limit {MOE_SWIGLU_MAX_D_EXP}")
    if fmt_id == MOE_FMT_NVFP4:
        witness = topk_ids if topk_ids is not None else topk_w
        if witness is None:
            return ValidationResult.fail(
                "topk_ids",
                "NVFP4 MoE SwiGLU-quant requires topk_ids or topk_w witness tensor of shape (M, K) with M >= 64 and M * K == MK",
            )
        if witness.ndim != 2:
            return ValidationResult.fail("topk_ids", f"expected 2D witness tensor (M, K), got {tuple(witness.shape)}")
        wm, wk = int(witness.shape[0]), int(witness.shape[1])
        if wk < 1 or wk > MOE_PROLOGUE_MAX_K:
            return ValidationResult.fail("topk_ids", f"witness K={wk} must be in [1, {MOE_PROLOGUE_MAX_K}]")
        if wm * wk != mk:
            return ValidationResult.fail(
                "topk_ids", f"witness shape {(wm, wk)} does not match gate_up MK={mk} ({wm} * {wk} != {mk})"
            )
        if topk_ids is not None and topk_w is not None and tuple(topk_ids.shape) != tuple(topk_w.shape):
            return ValidationResult.fail(
                "topk_w", f"topk_w shape {tuple(topk_w.shape)} != topk_ids shape {tuple(topk_ids.shape)}"
            )
        k_int, k_err = safe_int(top_k_raw, "top_k")
        if k_err is not None:
            return k_err
        assert k_int is not None
        if k_int != wk:
            return ValidationResult.fail("top_k", f"top_k={k_int} != witness K={wk}")
        if m_tokens is not None:
            m_int, m_err = safe_int(m_tokens, "m_tokens")
            if m_err is not None:
                return m_err
            assert m_int is not None
            if m_int != wm:
                return ValidationResult.fail("m_tokens", f"m_tokens={m_int} != witness M={wm}")
        if wm < MOE_NVFP4_MIN_PREFILL_M:
            return ValidationResult.fail(
                "quant_format",
                f"NVFP4 MoE SwiGLU-quant is prefill-only (M={wm} < {MOE_NVFP4_MIN_PREFILL_M})",
            )
        if not _is_finite_positive(nvfp4_global_scale):
            return ValidationResult.fail("nvfp4_global_scale", f"must be finite and > 0, got {nvfp4_global_scale!r}")
    return ValidationResult.ok()


def _moe_epilogue_scatter_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    down_out = kwargs.get("down_out")
    down_scale = kwargs.get("down_scale")
    topk_w = kwargs.get("topk_w")
    shared_out = kwargs.get("shared_out")
    quant_format = kwargs.get("quant_format")
    out = kwargs.get("out")
    if down_out is None:
        return ValidationResult.fail("down_out", "required tensor down_out must not be None")
    if down_scale is None:
        return ValidationResult.fail("down_scale", "required tensor down_scale must not be None")
    if topk_w is None:
        return ValidationResult.fail("topk_w", "required tensor topk_w must not be None")
    if quant_format is None:
        return ValidationResult.fail(
            "quant_format",
            "explicit quant_format ('W4A16', 'W4A8', 'W6A8', or 'NVFP4') is required on MoE epilogue",
        )
    try:
        fmt_id = resolve_moe_quant_format(quant_format)
    except ValueError as exc:
        return ValidationResult.fail("quant_format", str(exc))
    m, k = topk_w.shape
    if m < 1 or k < 1:
        return ValidationResult.fail("topk_w", f"M and K must be >= 1, got {tuple(topk_w.shape)}")
    if m > 0x7FFFFFFF or k > 0x7FFFFFFF:
        return ValidationResult.fail("topk_w", f"M={m} and K={k} must be <= {0x7FFFFFFF}")
    if fmt_id == MOE_FMT_NVFP4 and m < MOE_NVFP4_MIN_PREFILL_M:
        return ValidationResult.fail(
            "quant_format",
            f"NVFP4 MoE epilogue is prefill-only (M={m} < {MOE_NVFP4_MIN_PREFILL_M})",
        )
    mk, d = down_out.shape
    if mk != m * k or d < 1:
        return ValidationResult.fail("down_out", f"expected {(m * k, d)} with D>=1, got {tuple(down_out.shape)}")
    if d > 0x7FFFFFFF:
        return ValidationResult.fail("down_out", f"D={d} must be <= {0x7FFFFFFF}")
    d_tiles = (d + 255) // 256
    if m * d_tiles > 0x7FFFFFFF:
        return ValidationResult.fail("down_out", f"flattened grid.x={m * d_tiles} exceeds CUDA limit {0x7FFFFFFF}")
    if tuple(down_scale.shape) != (m * k,):
        return ValidationResult.fail("down_scale", f"expected {(m * k,)}, got {tuple(down_scale.shape)}")
    if shared_out is not None and tuple(shared_out.shape) != (m, d):
        return ValidationResult.fail("shared_out", f"expected {(m, d)}, got {tuple(shared_out.shape)}")
    if out is not None and tuple(out.shape) != (m, d):
        return ValidationResult.fail("out", f"expected {(m, d)}, got {tuple(out.shape)}")
    return ValidationResult.ok()


def _kv_int8_quantize_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    kv = kwargs.get("kv")
    if kv is None:
        return ValidationResult.fail("kv", "required tensor kv must not be None")
    group_size, gs_err = safe_int(kwargs.get("group_size", KV_INT8_GROUP_SIZE), "group_size")
    if gs_err is not None:
        return gs_err
    assert group_size is not None
    finite_fp16_clamp = kwargs.get("finite_fp16_clamp", True)
    if finite_fp16_clamp is not True:
        return ValidationResult.fail(
            "finite_fp16_clamp",
            "finite-fp16 KV clamp guard must be enabled (finite_fp16_clamp=True) to prevent inf scale -> NaN",
        )
    if group_size != KV_INT8_GROUP_SIZE:
        return ValidationResult.fail("group_size", f"expected group_size={KV_INT8_GROUP_SIZE}, got {group_size}")
    if kv.numel() == 0 or kv.shape[-1] < group_size or kv.shape[-1] % group_size != 0:
        return ValidationResult.fail(
            "kv", f"last dim must be positive and divisible by {group_size}, got {tuple(kv.shape)}"
        )
    return ValidationResult.ok()


def _kv_int8_dequantize_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    q = kwargs.get("q")
    scale = kwargs.get("scale")
    if q is None:
        return ValidationResult.fail("q", "required tensor q must not be None")
    if scale is None:
        return ValidationResult.fail("scale", "required tensor scale must not be None")
    group_size, gs_err = safe_int(kwargs.get("group_size", KV_INT8_GROUP_SIZE), "group_size")
    if gs_err is not None:
        return gs_err
    assert group_size is not None
    out_dtype = kwargs.get("out_dtype", torch.float32)
    if out_dtype not in _FLOAT_DTYPES:
        return ValidationResult.fail("out_dtype", f"unsupported out_dtype {out_dtype!r}")
    if group_size != KV_INT8_GROUP_SIZE:
        return ValidationResult.fail("group_size", f"expected group_size={KV_INT8_GROUP_SIZE}, got {group_size}")
    if q.numel() == 0 or q.shape[-1] < group_size or q.shape[-1] % group_size != 0:
        return ValidationResult.fail("q", f"last dim must be divisible by {group_size}, got {tuple(q.shape)}")
    expected_scale_shape = (*q.shape[:-1], q.shape[-1] // group_size)
    if tuple(scale.shape) != expected_scale_shape:
        return ValidationResult.fail("scale", f"expected {expected_scale_shape}, got {tuple(scale.shape)}")
    return ValidationResult.ok()


def _router_padded_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    hidden = kwargs.get("hidden")
    weight = kwargs.get("weight")
    phase = kwargs.get("phase", "decode")
    if hidden is None or weight is None:
        return ValidationResult.fail("hidden", "hidden and weight must not be None")
    try:
        n_pad = resolve_router_n_pad(phase)
    except ValueError as exc:
        return ValidationResult.fail("phase", str(exc))
    m, k = hidden.shape
    n_out, wk = weight.shape
    if m < 1 or k < 1 or wk != k:
        return ValidationResult.fail("weight", f"K mismatch: hidden {(m, k)} vs weight {(n_out, wk)}")
    if n_out < 1 or n_out > n_pad:
        return ValidationResult.fail("weight", f"N={n_out} must be in [1, {n_pad}] for phase={phase!r}")
    return ValidationResult.ok()


def _gdn_norm_gated_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    x = kwargs.get("x")
    gate = kwargs.get("gate")
    weight = kwargs.get("weight")
    eps = kwargs.get("eps", 1e-6)
    if x is None or gate is None or weight is None:
        return ValidationResult.fail("x", "x, gate, and weight must not be None")
    if not _is_finite_positive(eps):
        return ValidationResult.fail("eps", f"eps must be finite and > 0, got {eps!r}")
    if tuple(x.shape) != tuple(gate.shape):
        return ValidationResult.fail("gate", f"shape mismatch: {tuple(gate.shape)} != {tuple(x.shape)}")
    if tuple(weight.shape) != (x.shape[-1],):
        return ValidationResult.fail("weight", f"expected {(x.shape[-1],)}, got {tuple(weight.shape)}")
    return ValidationResult.ok()


def _exact_int8_lm_head_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    hidden = kwargs.get("hidden")
    weight_i8 = kwargs.get("weight_i8")
    weight_scales = kwargs.get("weight_scales")
    if hidden is None or weight_i8 is None or weight_scales is None:
        return ValidationResult.fail("hidden", "hidden, weight_i8, and weight_scales must not be None")
    m, k = hidden.shape
    v, wk = weight_i8.shape
    if m < 1 or v < 1 or k < 1 or wk != k:
        return ValidationResult.fail("weight_i8", f"shape mismatch: hidden {(m, k)} vs weight {(v, wk)}")
    if m > 0x7FFFFFFF or k > 0x7FFFFFFF:
        return ValidationResult.fail("hidden", f"M={m} and K={k} must be <= {0x7FFFFFFF}")
    if v > 0x7FFFFFFF:
        return ValidationResult.fail("weight_i8", f"V={v} must be <= {0x7FFFFFFF}")
    v_tiles_256 = (v + 255) // 256
    if m * v_tiles_256 > 0x7FFFFFFF:
        return ValidationResult.fail("weight_i8", f"flattened grid.x={m * v_tiles_256} exceeds CUDA limit {0x7FFFFFFF}")
    if tuple(weight_scales.shape) != (v,):
        return ValidationResult.fail("weight_scales", f"expected {(v,)}, got {tuple(weight_scales.shape)}")
    rescore_w = kwargs.get("rescore_weights")
    if rescore_w is not None and tuple(rescore_w.shape) != (v, k):
        return ValidationResult.fail("rescore_weights", f"expected {(v, k)}, got {tuple(rescore_w.shape)}")
    row_err_l2 = kwargs.get("row_err_l2")
    if row_err_l2 is not None and tuple(row_err_l2.shape) != (v,):
        return ValidationResult.fail("row_err_l2", f"expected {(v,)}, got {tuple(row_err_l2.shape)}")
    if rescore_w is not None:
        if row_err_l2 is not None:
            v_tiles_128 = (v + 127) // 128
            if m * v_tiles_128 > 0x7FFFFFFF:
                return ValidationResult.fail(
                    "rescore_weights",
                    f"rescore flattened grid.x={m * v_tiles_128} exceeds CUDA limit {0x7FFFFFFF}",
                )
        else:
            shortlist_k = int(kwargs.get("shortlist_k", 0) or 0)
            if shortlist_k > 0:
                rk = min(shortlist_k, v)
                r_tiles_128 = (rk + 127) // 128
                if rk > 0x7FFFFFFF or m * r_tiles_128 > 0x7FFFFFFF:
                    return ValidationResult.fail(
                        "shortlist_k",
                        f"shortlist flattened grid.x={m * r_tiles_128} exceeds CUDA limit {0x7FFFFFFF}",
                    )
    return ValidationResult.ok()


def _rmsnorm_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    x = kwargs.get("x")
    weight = kwargs.get("weight")
    eps = kwargs.get("eps", 1e-6)
    if x is None or weight is None:
        return ValidationResult.fail("x", "x and weight must not be None")
    if not _is_finite_positive(eps):
        return ValidationResult.fail("eps", f"eps must be finite and > 0, got {eps!r}")
    if tuple(weight.shape) != (x.shape[-1],):
        return ValidationResult.fail("weight", f"expected {(x.shape[-1],)}, got {tuple(weight.shape)}")
    return ValidationResult.ok()


def _swiglu_residual_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    gate = kwargs.get("gate")
    up = kwargs.get("up")
    residual = kwargs.get("residual")
    if gate is None or up is None or residual is None:
        return ValidationResult.fail("gate", "gate, up, and residual must not be None")
    if tuple(gate.shape) != tuple(up.shape) or tuple(gate.shape) != tuple(residual.shape):
        return ValidationResult.fail("up", "gate, up, and residual must have identical shapes")
    if residual.numel() >= (1 << 31):
        return ValidationResult.fail("residual", f"numel={residual.numel()} must be < 2^31")
    return ValidationResult.ok()


# =============================================================================
# Pure CPU references (registered strictly on nvrtc_cpu / {"cpu"})
# =============================================================================


def _encode_e4m3fn_pos_scalar(v: float) -> int:
    if math.isnan(v):
        return 0x7F
    if v <= 0.0:
        return 0
    if v >= 448.0:
        return 0x7E
    if v < 2.0**-6:
        m = round(v * 512.0)
        if m <= 0:
            return 0
        if m >= 8:
            return 0x08
        return m
    bits = ctypes.c_uint32.from_buffer(ctypes.c_float(v)).value
    exp = ((bits >> 23) & 0xFF) - 127
    mant = bits & 0x7FFFFF
    e4 = exp + 7
    m3 = mant >> 20
    rem = mant & ((1 << 20) - 1)
    half = 1 << 19
    if rem > half or (rem == half and (m3 & 1)):
        m3 += 1
        if m3 == 8:
            m3 = 0
            e4 += 1
    if e4 >= 15 and (e4 > 15 or m3 >= 7):
        return 0x7E
    return ((e4 & 0xF) << 3) | (m3 & 0x7)


def _decode_e4m3fn_scalar(b: int) -> float:
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    if exp == 0:
        return sign * (mant * (2.0**-9))
    if exp == 15 and mant == 7:
        return float("nan")
    return sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)


def _f32_to_e2m1_rn_scalar(v: float) -> int:
    if math.isnan(v):
        return 0
    sign = 8 if v < 0.0 else 0
    a = abs(v)
    if a <= 0.25:
        mag = 0
    elif a < 0.75:
        mag = 1
    elif a <= 1.25:
        mag = 2
    elif a < 1.75:
        mag = 3
    elif a <= 2.5:
        mag = 4
    elif a < 3.5:
        mag = 5
    elif a <= 5.0:
        mag = 6
    else:
        mag = 7
    return sign | mag


def _pack_nvfp4_e2m1_block16_cpu(x_f32: torch.Tensor, nvfp4_global_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    rows, dim = x_f32.shape
    num_blocks = dim // 16
    q_fp4 = torch.zeros((rows, dim // 2), dtype=torch.uint8)
    sf_fp8 = torch.zeros((rows, num_blocks), dtype=torch.uint8)
    gscale = max(float(nvfp4_global_scale), 1e-12)
    x_list = x_f32.tolist()
    for r in range(rows):
        row = x_list[r]
        for b in range(num_blocks):
            base = b * 16
            blk = row[base : base + 16]
            bmax = max(abs(float(v)) for v in blk)
            sf_byte = _encode_e4m3fn_pos_scalar((bmax / 6.0) / gscale)
            sf_fp8[r, b] = sf_byte
            eff = _decode_e4m3fn_scalar(sf_byte) * gscale
            inv_eff = (1.0 / eff) if eff > 0.0 else 0.0
            for p in range(8):
                c0 = _f32_to_e2m1_rn_scalar(float(blk[2 * p]) * inv_eff)
                c1 = _f32_to_e2m1_rn_scalar(float(blk[2 * p + 1]) * inv_eff)
                q_fp4[r, b * 8 + p] = ((c1 & 0xF) << 4) | (c0 & 0xF)
    return q_fp4, sf_fp8


def _cpu_moe_prologue_fused(
    x: torch.Tensor,
    rms_w: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    top_k: int = 8,
    eps: float = 1e-6,
    quant_format: str = "W4A8",
    nvfp4_global_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    fmt_id = resolve_moe_quant_format(quant_format)
    x_f = torch.nan_to_num(x.to(torch.bfloat16).float(), nan=0.0, posinf=1e18, neginf=-1e18).clamp(-1e18, 1e18)
    w_f = rms_w.to(torch.bfloat16).float()
    rms_scale = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    inv_rms_scale = 1.0 / rms_scale
    x_scaled = x_f * inv_rms_scale
    scaled_eps = float(eps) * (inv_rms_scale * inv_rms_scale)
    inv_rms = inv_rms_scale / torch.sqrt(x_scaled.pow(2).mean(dim=-1, keepdim=True) + scaled_eps)
    normed = (x_f * inv_rms * w_f).clamp(-1e30, 1e30)
    normed = torch.nan_to_num(normed, nan=0.0)

    # Router softmax + NaN-safe top-K + renorm
    rl = router_logits.float()
    m, e = rl.shape
    topk_ids = torch.empty((m, top_k), dtype=torch.int32)
    topk_w = torch.empty((m, top_k), dtype=torch.float32)
    for i in range(m):
        row = rl[i]
        finite_vals = [float(v) for v in row.tolist() if not math.isnan(float(v))]
        rmax = max(finite_vals) if finite_vals else float("nan")
        probs = [0.0 if (math.isnan(float(v)) or math.isnan(rmax)) else math.exp(float(v) - rmax) for v in row.tolist()]
        rsum = max(sum(probs), 1e-12)
        probs = [p / rsum for p in probs]
        picked = [False] * e
        ids_i: list[int] = []
        ws_i: list[float] = []
        for _ in range(top_k):
            best_idx = -1
            best_val = -float("inf")
            for idx in range(e):
                if picked[idx]:
                    continue
                p = probs[idx]
                if best_idx < 0 or (not math.isnan(p) and (math.isnan(best_val) or p > best_val)):
                    best_idx = idx
                    best_val = p
            picked[best_idx] = True
            ids_i.append(best_idx)
            ws_i.append(best_val if (not math.isnan(best_val) and best_val > 0.0) else 0.0)
        wsum = sum(ws_i)
        inv_w = (1.0 / max(wsum, 1e-12)) if wsum > 0.0 else 0.0
        topk_ids[i] = torch.tensor(ids_i, dtype=torch.int32)
        topk_w[i] = torch.tensor([w * inv_w for w in ws_i], dtype=torch.float32)

    if fmt_id in (MOE_FMT_W4A8, MOE_FMT_W6A8):
        amax = normed.abs().amax(dim=-1)
        row_scale = torch.clamp(amax / 127.0, min=1e-8)
        q_row = torch.round((normed / row_scale.unsqueeze(-1)).clamp(-127.0, 127.0)).to(torch.int8)
        q_act = q_row.unsqueeze(1).expand(m, top_k, x.shape[1]).reshape(m * top_k, x.shape[1]).contiguous()
        scale = row_scale.unsqueeze(1).expand(m, top_k).reshape(m * top_k).contiguous()
        return {"q_act": q_act, "scale": scale, "topk_ids": topk_ids, "topk_w": topk_w}
    if fmt_id == MOE_FMT_W4A16:
        act_row = normed.to(torch.bfloat16)
        act_bf16 = act_row.unsqueeze(1).expand(m, top_k, x.shape[1]).reshape(m * top_k, x.shape[1]).contiguous()
        scale = torch.ones((m * top_k,), dtype=torch.float32)
        return {"act_bf16": act_bf16, "scale": scale, "topk_ids": topk_ids, "topk_w": topk_w}
    q_row, sf_row = _pack_nvfp4_e2m1_block16_cpu(normed, nvfp4_global_scale)
    q_fp4 = q_row.unsqueeze(1).expand(m, top_k, x.shape[1] // 2).reshape(m * top_k, x.shape[1] // 2).contiguous()
    sf_fp8 = sf_row.unsqueeze(1).expand(m, top_k, x.shape[1] // 16).reshape(m * top_k, x.shape[1] // 16).contiguous()
    return {"q_fp4": q_fp4, "sf_fp8": sf_fp8, "topk_ids": topk_ids, "topk_w": topk_w}


def _cpu_moe_swiglu_quant_fused(
    gate_up: torch.Tensor,
    *,
    quant_format: str = "W4A8",
    nvfp4_global_scale: float = 1.0,
    m_tokens: int | None = None,
    top_k: int = 8,
    topk_ids: torch.Tensor | None = None,
    topk_w: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    _ = (m_tokens, top_k, topk_ids, topk_w)
    fmt_id = resolve_moe_quant_format(quant_format)
    gu = gate_up.to(torch.bfloat16).float()
    d_exp = gu.shape[1] // 2
    g = gu[:, :d_exp]
    u = gu[:, d_exp:]
    act = torch.nan_to_num((g / (1.0 + torch.exp(-g))) * u, nan=0.0).clamp(-1e30, 1e30)
    if fmt_id in (MOE_FMT_W4A8, MOE_FMT_W6A8):
        row_scale = torch.clamp(act.abs().amax(dim=-1) / 127.0, min=1e-8)
        q_act = torch.round((act / row_scale.unsqueeze(-1)).clamp(-127.0, 127.0)).to(torch.int8)
        return {"q_act": q_act, "scale": row_scale}
    if fmt_id == MOE_FMT_W4A16:
        return {"act_bf16": act.to(torch.bfloat16), "scale": torch.ones((gu.shape[0],), dtype=torch.float32)}
    q_fp4, sf_fp8 = _pack_nvfp4_e2m1_block16_cpu(act, nvfp4_global_scale)
    return {"q_fp4": q_fp4, "sf_fp8": sf_fp8}


def _cpu_moe_epilogue_scatter_fused(
    down_out: torch.Tensor,
    down_scale: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    quant_format: str | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    _ = quant_format
    m, k = topk_w.shape
    d = down_out.shape[1]
    vals = down_out.to(torch.bfloat16).float().view(m, k, d)
    scales = down_scale.float().view(m, k, 1)
    weights = topk_w.float().view(m, k, 1)
    acc = ((vals * scales) * weights).sum(dim=1)
    if shared_out is not None:
        acc = acc + shared_out.to(torch.bfloat16).float()
    target_dtype = out.dtype if out is not None else down_out.dtype
    res = acc.to(torch.bfloat16).to(target_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _cpu_kv_int8_quantize(
    kv: torch.Tensor,
    *,
    group_size: int = KV_INT8_GROUP_SIZE,
    finite_fp16_clamp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ = finite_fp16_clamp
    orig_shape = kv.shape
    x = kv.float()
    x = torch.nan_to_num(x, nan=0.0, posinf=KV_INT8_FP16_CLAMP_MAX, neginf=-KV_INT8_FP16_CLAMP_MAX)
    x = x.clamp(-KV_INT8_FP16_CLAMP_MAX, KV_INT8_FP16_CLAMP_MAX)
    g = x.reshape(-1, group_size)
    amax = g.abs().amax(dim=-1)
    # Cap fp16 scale at 515.5 (127 * 515.5 = 65468.5 <= 65504.0) so RNE rounding
    # of 65504.0 / 127.0 = 515.78 to 516.0 cannot overflow fp16 dequantize to +/-inf.
    scale_h = (amax * (1.0 / 127.0)).clamp(max=515.5).to(torch.float16)
    scale_rt = scale_h.float()
    inv_scale = torch.where(scale_rt > 0.0, 1.0 / scale_rt, torch.zeros_like(scale_rt))
    q = torch.round((g * inv_scale.unsqueeze(-1)).clamp(-127.0, 127.0)).to(torch.int8)
    return q.reshape(orig_shape), scale_h.reshape(*orig_shape[:-1], orig_shape[-1] // group_size)


def _cpu_kv_int8_dequantize(
    q: torch.Tensor,
    scale: torch.Tensor,
    *,
    group_size: int = KV_INT8_GROUP_SIZE,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    g = q.reshape(-1, group_size).float()
    sc = scale.reshape(-1, 1).float()
    out = (g * sc).reshape(q.shape)
    if out_dtype == torch.float16:
        out = out.clamp(-KV_INT8_FP16_CLAMP_MAX, KV_INT8_FP16_CLAMP_MAX)
    return out.to(out_dtype)


def _cpu_router_padded_f32(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    phase: str = "decode",
) -> torch.Tensor:
    n_pad = resolve_router_n_pad(phase)
    h = hidden.float()
    w = weight.float()
    n_out, k = w.shape
    if n_out < n_pad:
        w_pad = torch.zeros((n_pad, k), dtype=torch.float32)
        w_pad[:n_out] = w
    else:
        w_pad = w
    with torch.amp.autocast("cpu", enabled=False):
        return (h @ w_pad.t())[:, :n_out].contiguous()


def _cpu_gdn_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    xf = x.float()
    gf = gate.float()
    wf = weight.float()
    inv = 1.0 / torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    sig = 1.0 / (1.0 + torch.exp(-gf))
    return (xf * inv * wf * sig).to(x.dtype)


def _cpu_exact_int8_lm_head(
    hidden: torch.Tensor,
    weight_i8: torch.Tensor,
    weight_scales: torch.Tensor,
    *,
    rescore_weights: torch.Tensor | None = None,
    row_err_l2: torch.Tensor | None = None,
    shortlist_k: int = 0,
) -> torch.Tensor:
    with torch.amp.autocast("cpu", enabled=False):
        hf = hidden.float()
        h_scales = torch.clamp(hf.abs().amax(dim=-1) / 127.0, min=1e-8)
        h_i8 = torch.round((hf / h_scales.unsqueeze(-1)).clamp(-127.0, 127.0)).to(torch.int8)
        logits = (h_i8.float() @ weight_i8.float().t()) * h_scales.unsqueeze(-1) * weight_scales.float().unsqueeze(0)
        if rescore_weights is not None:
            rw = rescore_weights.float()
            m, v = logits.shape
            if row_err_l2 is not None:
                err_f = row_err_l2.float()
                h_hat = h_i8.float() * h_scales.unsqueeze(-1)
                h_norms = torch.linalg.norm(hf, dim=-1)
                h_err_norms = torch.linalg.norm(hf - h_hat, dim=-1)
                w_hat_norms = torch.linalg.norm(weight_i8.float(), dim=-1) * weight_scales.float().abs()
                eps_mat = h_norms.unsqueeze(-1) * err_f.unsqueeze(0) + h_err_norms.unsqueeze(-1) * w_hat_norms.unsqueeze(0)
                thr = (logits - eps_mat).amax(dim=-1)
                for i in range(m):
                    upper = logits[i] + eps_mat[i]
                    surv = torch.nonzero(upper >= thr[i], as_tuple=False).flatten()
                    if surv.numel() > 0:
                        logits[i, surv] = hf[i] @ rw[surv].t()
            elif shortlist_k > 0:
                rk = min(int(shortlist_k), v)
                top_idx = torch.topk(logits, k=rk, dim=-1).indices
                for i in range(m):
                    idx_i = top_idx[i]
                    logits[i, idx_i] = hf[i] @ rw[idx_i].t()
        return logits


def _cpu_rmsnorm_f32(x: torch.Tensor, weight: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = 1.0 / torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * inv * weight.float()).to(x.dtype)


def _cpu_swiglu_residual_f32(
    gate: torch.Tensor,
    up: torch.Tensor,
    residual: torch.Tensor,
    *,
    residual_scale: float = 0.01,
) -> torch.Tensor:
    gf = gate.float()
    silu = gf / (1.0 + torch.exp(-gf))
    return (residual.float() + float(residual_scale) * (silu * up.float())).to(residual.dtype)


# =============================================================================
# NVRTC CUDA implementations (registered strictly on nvrtc_cuda / {"cuda"})
# =============================================================================


def _cuda_moe_prologue_fused(
    x: torch.Tensor,
    rms_w: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    top_k: int = 8,
    eps: float = 1e-6,
    quant_format: str = "W4A8",
    nvfp4_global_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    dev = assert_same_cuda_device(x, rms_w, router_logits)
    fmt_id = resolve_moe_quant_format(quant_format)
    m, d = int(x.shape[0]), int(x.shape[1])
    e = int(router_logits.shape[1])
    k = int(top_k)

    x_bf16 = x.to(torch.bfloat16).contiguous()
    w_bf16 = rms_w.to(torch.bfloat16).contiguous()
    rl_f32 = router_logits.to(torch.float32).contiguous()

    with allocation_context():
        topk_ids = torch.empty((m, k), device=dev, dtype=torch.int32)
        topk_w = torch.empty((m, k), device=dev, dtype=torch.float32)
        if fmt_id in (MOE_FMT_W4A8, MOE_FMT_W6A8):
            out_q_int8 = torch.empty((m * k, d), device=dev, dtype=torch.int8)
            out_scale_f32 = torch.empty((m * k,), device=dev, dtype=torch.float32)
            out_q_fp4 = torch.empty((1,), device=dev, dtype=torch.uint8)
            out_sf_fp8 = torch.empty((1,), device=dev, dtype=torch.uint8)
            out_act_bf16 = torch.empty((1,), device=dev, dtype=torch.bfloat16)
        elif fmt_id == MOE_FMT_W4A16:
            out_q_int8 = torch.empty((1,), device=dev, dtype=torch.int8)
            out_scale_f32 = torch.empty((m * k,), device=dev, dtype=torch.float32)
            out_q_fp4 = torch.empty((1,), device=dev, dtype=torch.uint8)
            out_sf_fp8 = torch.empty((1,), device=dev, dtype=torch.uint8)
            out_act_bf16 = torch.empty((m * k, d), device=dev, dtype=torch.bfloat16)
        else:
            out_q_int8 = torch.empty((1,), device=dev, dtype=torch.int8)
            out_scale_f32 = torch.empty((1,), device=dev, dtype=torch.float32)
            out_q_fp4 = torch.empty((m * k, d // 2), device=dev, dtype=torch.uint8)
            out_sf_fp8 = torch.empty((m * k, d // 16), device=dev, dtype=torch.uint8)
            out_act_bf16 = torch.empty((1,), device=dev, dtype=torch.bfloat16)

    rt = _get_llm_moe_runtime(dev)
    rt.launch(
        "ck_moe_prologue_fused",
        grid=(m, 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(x_bf16.data_ptr()),
            ctypes.c_void_p(w_bf16.data_ptr()),
            ctypes.c_void_p(rl_f32.data_ptr()),
            ctypes.c_void_p(out_q_int8.data_ptr()),
            ctypes.c_void_p(out_scale_f32.data_ptr()),
            ctypes.c_void_p(out_q_fp4.data_ptr()),
            ctypes.c_void_p(out_sf_fp8.data_ptr()),
            ctypes.c_void_p(out_act_bf16.data_ptr()),
            ctypes.c_void_p(topk_ids.data_ptr()),
            ctypes.c_void_p(topk_w.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(d),
            ctypes.c_int32(e),
            ctypes.c_int32(k),
            ctypes.c_float(float(eps)),
            ctypes.c_float(float(nvfp4_global_scale)),
            ctypes.c_int32(fmt_id),
        ],
    )
    if fmt_id in (MOE_FMT_W4A8, MOE_FMT_W6A8):
        return {"q_act": out_q_int8, "scale": out_scale_f32, "topk_ids": topk_ids, "topk_w": topk_w}
    if fmt_id == MOE_FMT_W4A16:
        return {"act_bf16": out_act_bf16, "scale": out_scale_f32, "topk_ids": topk_ids, "topk_w": topk_w}
    return {"q_fp4": out_q_fp4, "sf_fp8": out_sf_fp8, "topk_ids": topk_ids, "topk_w": topk_w}


def _cuda_moe_swiglu_quant_fused(
    gate_up: torch.Tensor,
    *,
    quant_format: str = "W4A8",
    nvfp4_global_scale: float = 1.0,
    m_tokens: int | None = None,
    top_k: int = 8,
    topk_ids: torch.Tensor | None = None,
    topk_w: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    dev = assert_same_cuda_device(gate_up, topk_ids, topk_w)
    fmt_id = resolve_moe_quant_format(quant_format)
    mk = int(gate_up.shape[0])
    d_exp = int(gate_up.shape[1]) // 2
    witness = topk_ids if topk_ids is not None else topk_w
    m_val = int(witness.shape[0]) if witness is not None else (int(m_tokens) if m_tokens is not None else mk)
    gu_bf16 = gate_up.to(torch.bfloat16).contiguous()

    with allocation_context():
        if fmt_id in (MOE_FMT_W4A8, MOE_FMT_W6A8):
            mid_q_int8 = torch.empty((mk, d_exp), device=dev, dtype=torch.int8)
            mid_scale_f32 = torch.empty((mk,), device=dev, dtype=torch.float32)
            mid_q_fp4 = torch.empty((1,), device=dev, dtype=torch.uint8)
            mid_sf_fp8 = torch.empty((1,), device=dev, dtype=torch.uint8)
            mid_act_bf16 = torch.empty((1,), device=dev, dtype=torch.bfloat16)
        elif fmt_id == MOE_FMT_W4A16:
            mid_q_int8 = torch.empty((1,), device=dev, dtype=torch.int8)
            mid_scale_f32 = torch.empty((mk,), device=dev, dtype=torch.float32)
            mid_q_fp4 = torch.empty((1,), device=dev, dtype=torch.uint8)
            mid_sf_fp8 = torch.empty((1,), device=dev, dtype=torch.uint8)
            mid_act_bf16 = torch.empty((mk, d_exp), device=dev, dtype=torch.bfloat16)
        else:
            mid_q_int8 = torch.empty((1,), device=dev, dtype=torch.int8)
            mid_scale_f32 = torch.empty((1,), device=dev, dtype=torch.float32)
            mid_q_fp4 = torch.empty((mk, d_exp // 2), device=dev, dtype=torch.uint8)
            mid_sf_fp8 = torch.empty((mk, d_exp // 16), device=dev, dtype=torch.uint8)
            mid_act_bf16 = torch.empty((1,), device=dev, dtype=torch.bfloat16)

    rt = _get_llm_moe_runtime(dev)
    rt.launch(
        "ck_moe_swiglu_quant_fused",
        grid=(mk, 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(gu_bf16.data_ptr()),
            ctypes.c_void_p(mid_q_int8.data_ptr()),
            ctypes.c_void_p(mid_scale_f32.data_ptr()),
            ctypes.c_void_p(mid_q_fp4.data_ptr()),
            ctypes.c_void_p(mid_sf_fp8.data_ptr()),
            ctypes.c_void_p(mid_act_bf16.data_ptr()),
            ctypes.c_int32(mk),
            ctypes.c_int32(m_val),
            ctypes.c_int32(d_exp),
            ctypes.c_float(float(nvfp4_global_scale)),
            ctypes.c_int32(fmt_id),
        ],
    )
    if fmt_id in (MOE_FMT_W4A8, MOE_FMT_W6A8):
        return {"q_act": mid_q_int8, "scale": mid_scale_f32}
    if fmt_id == MOE_FMT_W4A16:
        return {"act_bf16": mid_act_bf16, "scale": mid_scale_f32}
    return {"q_fp4": mid_q_fp4, "sf_fp8": mid_sf_fp8}


def _tensor_byte_range(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        return (0, 0)
    base = int(t.data_ptr())
    elem = int(t.element_size())
    min_off = 0
    max_off = 0
    for sz, st in zip(t.shape, t.stride(), strict=True):
        if sz > 1:
            span = (sz - 1) * st * elem
            if span >= 0:
                max_off += span
            else:
                min_off += span
    return (base + min_off, base + max_off + elem)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor | None) -> bool:
    if b is None or a.numel() == 0 or b.numel() == 0:
        return False
    a0, a1 = _tensor_byte_range(a)
    b0, b1 = _tensor_byte_range(b)
    return a0 < b1 and b0 < a1


def _same_tensor_layout(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        int(a.data_ptr()) == int(b.data_ptr())
        and tuple(a.shape) == tuple(b.shape)
        and tuple(a.stride()) == tuple(b.stride())
    )


def _cuda_moe_epilogue_scatter_fused(
    down_out: torch.Tensor,
    down_scale: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    quant_format: str | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    _ = quant_format
    dev = assert_same_cuda_device(down_out, down_scale, topk_w, shared_out, out)
    m, k = int(topk_w.shape[0]), int(topk_w.shape[1])
    d = int(down_out.shape[1])
    down_bf16 = down_out.to(torch.bfloat16).contiguous()
    ds_f32 = down_scale.to(torch.float32).contiguous()
    tw_f32 = topk_w.to(torch.float32).contiguous()
    has_shared = 1 if shared_out is not None else 0
    sh_bf16 = shared_out.to(torch.bfloat16).contiguous() if shared_out is not None else torch.empty((1,), device=dev, dtype=torch.bfloat16)

    can_write_directly = False
    if out is not None and out.dtype == torch.bfloat16 and out.is_contiguous():
        overlaps_inputs = (
            _tensors_overlap(out, down_out)
            or _tensors_overlap(out, down_bf16)
            or _tensors_overlap(out, down_scale)
            or _tensors_overlap(out, ds_f32)
            or _tensors_overlap(out, topk_w)
            or _tensors_overlap(out, tw_f32)
        )
        if not overlaps_inputs:
            if shared_out is None:
                can_write_directly = True
            else:
                overlaps_shared = _tensors_overlap(out, shared_out) or _tensors_overlap(out, sh_bf16)
                identical_shared = _same_tensor_layout(out, shared_out) and _same_tensor_layout(out, sh_bf16)
                can_write_directly = (not overlaps_shared) or identical_shared
    if can_write_directly:
        y_bf16 = out
    else:
        with allocation_context():
            y_bf16 = torch.empty((m, d), device=dev, dtype=torch.bfloat16)

    rt = _get_llm_moe_runtime(dev)
    d_tiles = (d + 255) // 256
    rt.launch(
        "ck_moe_epilogue_scatter_fused",
        grid=(m * d_tiles, 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(down_bf16.data_ptr()),
            ctypes.c_void_p(ds_f32.data_ptr()),
            ctypes.c_void_p(tw_f32.data_ptr()),
            ctypes.c_void_p(sh_bf16.data_ptr()),
            ctypes.c_void_p(y_bf16.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(d),
            ctypes.c_int32(k),
            ctypes.c_int32(has_shared),
        ],
    )
    if out is not None:
        if not can_write_directly:
            out.copy_(y_bf16.to(out.dtype))
        return out
    return y_bf16.to(down_out.dtype) if down_out.dtype != torch.bfloat16 else y_bf16


def _cuda_kv_int8_quantize(
    kv: torch.Tensor,
    *,
    group_size: int = KV_INT8_GROUP_SIZE,
    finite_fp16_clamp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ = finite_fp16_clamp
    dev = assert_same_cuda_device(kv)
    kv_c = kv.contiguous()
    num_groups = kv_c.numel() // group_size
    with allocation_context():
        q_out = torch.empty(kv_c.shape, device=dev, dtype=torch.int8)
        scale_out = torch.empty((*kv_c.shape[:-1], kv_c.shape[-1] // group_size), device=dev, dtype=torch.float16)

    rt = _get_llm_moe_runtime(dev)
    warps_per_block = 8
    grid_x = (num_groups + warps_per_block - 1) // warps_per_block
    if kv_c.dtype == torch.float32:
        rt.launch(
            "ck_kv_int8_quantize_clamped_f32_f16s",
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            args=[
                ctypes.c_void_p(kv_c.data_ptr()),
                ctypes.c_void_p(q_out.data_ptr()),
                ctypes.c_void_p(scale_out.data_ptr()),
                ctypes.c_int64(num_groups),
            ],
        )
    else:
        is_fp16 = 1 if kv_c.dtype == torch.float16 else 0
        rt.launch(
            "ck_kv_int8_quantize_clamped_f16s",
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            args=[
                ctypes.c_void_p(kv_c.data_ptr()),
                ctypes.c_void_p(q_out.data_ptr()),
                ctypes.c_void_p(scale_out.data_ptr()),
                ctypes.c_int64(num_groups),
                ctypes.c_int32(is_fp16),
            ],
        )
    return q_out, scale_out


def _cuda_kv_int8_dequantize(
    q: torch.Tensor,
    scale: torch.Tensor,
    *,
    group_size: int = KV_INT8_GROUP_SIZE,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    dev = assert_same_cuda_device(q, scale)
    q_c = q.contiguous()
    sc_c = scale.contiguous()
    if sc_c.dtype == torch.float16:
        scale_dtype_code = 1
    elif sc_c.dtype == torch.bfloat16:
        scale_dtype_code = 0
    else:
        sc_c = sc_c.to(torch.float32).contiguous()
        scale_dtype_code = 2
    num_groups = q_c.numel() // group_size
    with allocation_context():
        out_f32 = torch.empty(q_c.shape, device=dev, dtype=torch.float32)

    rt = _get_llm_moe_runtime(dev)
    grid_x = (num_groups + 7) // 8
    rt.launch(
        "ck_kv_int8_dequantize_f16s",
        grid=(grid_x, 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(q_c.data_ptr()),
            ctypes.c_void_p(sc_c.data_ptr()),
            ctypes.c_void_p(out_f32.data_ptr()),
            ctypes.c_int64(num_groups),
            ctypes.c_int32(scale_dtype_code),
        ],
    )
    if out_dtype == torch.float16:
        out_f32 = out_f32.clamp(-KV_INT8_FP16_CLAMP_MAX, KV_INT8_FP16_CLAMP_MAX)
    return out_f32.to(out_dtype) if out_dtype != torch.float32 else out_f32


def _cuda_router_padded_f32(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    phase: str = "decode",
) -> torch.Tensor:
    dev = assert_same_cuda_device(hidden, weight)
    n_pad = resolve_router_n_pad(phase)
    h_f32 = hidden.to(torch.float32).contiguous()
    w_f32 = weight.to(torch.float32).contiguous()
    m, k = int(h_f32.shape[0]), int(h_f32.shape[1])
    n_out = int(w_f32.shape[0])
    with allocation_context():
        if n_out < n_pad:
            w_pad = torch.zeros((n_pad, k), device=dev, dtype=torch.float32)
            w_pad[:n_out] = w_f32
        else:
            w_pad = w_f32
        logits_pad = torch.empty((m, n_pad), device=dev, dtype=torch.float32)

    rt = _get_llm_moe_runtime(dev)
    rt.launch(
        "ck_router_padded_f32",
        grid=(m, (n_pad + 255) // 256, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(h_f32.data_ptr()),
            ctypes.c_void_p(w_pad.data_ptr()),
            ctypes.c_void_p(logits_pad.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(n_pad),
            ctypes.c_int32(k),
        ],
    )
    return logits_pad[:, :n_out].contiguous()


def _cuda_gdn_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    dev = assert_same_cuda_device(x, gate, weight)
    orig_shape = x.shape
    orig_dtype = x.dtype
    if x.numel() == 0:
        return torch.empty(orig_shape, device=dev, dtype=orig_dtype)
    d = int(x.shape[-1])
    t = x.numel() // d
    xf = x.reshape(t, d).to(torch.float32).contiguous()
    gf = gate.reshape(t, d).to(torch.float32).contiguous()
    wf = weight.to(torch.float32).contiguous()
    with allocation_context():
        out_f32 = torch.empty((t, d), device=dev, dtype=torch.float32)

    nwarps = resolve_gdn_norm_num_warps(t)
    rt = _get_llm_moe_runtime(dev)
    rt.launch(
        "ck_gdn_norm_gated_f32",
        grid=(t, 1, 1),
        block=(32 * nwarps, 1, 1),
        args=[
            ctypes.c_void_p(xf.data_ptr()),
            ctypes.c_void_p(gf.data_ptr()),
            ctypes.c_void_p(wf.data_ptr()),
            ctypes.c_void_p(out_f32.data_ptr()),
            ctypes.c_int32(t),
            ctypes.c_int32(d),
            ctypes.c_float(float(eps)),
        ],
    )
    return out_f32.reshape(orig_shape).to(orig_dtype)


def _cuda_exact_int8_lm_head(
    hidden: torch.Tensor,
    weight_i8: torch.Tensor,
    weight_scales: torch.Tensor,
    *,
    rescore_weights: torch.Tensor | None = None,
    row_err_l2: torch.Tensor | None = None,
    shortlist_k: int = 0,
) -> torch.Tensor:
    dev = assert_same_cuda_device(hidden, weight_i8, weight_scales, rescore_weights, row_err_l2)
    hf = hidden.to(torch.float32).contiguous()
    w_i8 = weight_i8.to(torch.int8).contiguous()
    ws = weight_scales.to(torch.float32).contiguous()
    m, k = int(hf.shape[0]), int(hf.shape[1])
    v = int(w_i8.shape[0])

    h_scales = torch.clamp(hf.abs().amax(dim=-1) / 127.0, min=1e-8).contiguous()
    h_i8 = torch.round((hf / h_scales.unsqueeze(-1)).clamp(-127.0, 127.0)).to(torch.int8).contiguous()

    with allocation_context():
        logits = torch.empty((m, v), device=dev, dtype=torch.float32)

    rt = _get_llm_moe_runtime(dev)
    v_tiles_256 = (v + 255) // 256
    rt.launch(
        "ck_exact_int8_lm_head_f32",
        grid=(m * v_tiles_256, 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(h_i8.data_ptr()),
            ctypes.c_void_p(h_scales.data_ptr()),
            ctypes.c_void_p(w_i8.data_ptr()),
            ctypes.c_void_p(ws.data_ptr()),
            ctypes.c_void_p(logits.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(v),
            ctypes.c_int32(k),
        ],
    )

    if rescore_weights is not None:
        rw = rescore_weights.to(torch.float32).contiguous()
        if row_err_l2 is not None:
            err_f = row_err_l2.to(torch.float32).contiguous()
            h_hat = h_i8.to(torch.float32) * h_scales.unsqueeze(-1)
            h_norms = torch.linalg.norm(hf, dim=-1).contiguous()
            h_err_norms = torch.linalg.norm(hf - h_hat, dim=-1).contiguous()
            w_hat_norms = (torch.linalg.norm(w_i8.to(torch.float32), dim=-1) * ws.abs()).contiguous()
            eps_mat = h_norms.unsqueeze(-1) * err_f.unsqueeze(0) + h_err_norms.unsqueeze(-1) * w_hat_norms.unsqueeze(0)
            thr = (logits - eps_mat).amax(dim=-1).contiguous()
            v_tiles_128 = (v + 127) // 128
            rt.launch(
                "ck_lm_head_cauchy_rescore_inplace_f32",
                grid=(m * v_tiles_128, 1, 1),
                block=(128, 1, 1),
                args=[
                    ctypes.c_void_p(hf.data_ptr()),
                    ctypes.c_void_p(rw.data_ptr()),
                    ctypes.c_void_p(h_norms.data_ptr()),
                    ctypes.c_void_p(h_err_norms.data_ptr()),
                    ctypes.c_void_p(err_f.data_ptr()),
                    ctypes.c_void_p(w_hat_norms.data_ptr()),
                    ctypes.c_void_p(thr.data_ptr()),
                    ctypes.c_void_p(logits.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(v),
                    ctypes.c_int32(k),
                ],
            )
        elif shortlist_k > 0:
            rk = min(int(shortlist_k), v)
            top_idx = torch.topk(logits, k=rk, dim=-1).indices.to(torch.int32).contiguous()
            r_tiles_128 = (rk + 127) // 128
            rt.launch(
                "ck_lm_head_rescore_rows_f32",
                grid=(m * r_tiles_128, 1, 1),
                block=(128, 1, 1),
                args=[
                    ctypes.c_void_p(hf.data_ptr()),
                    ctypes.c_void_p(rw.data_ptr()),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(top_idx.data_ptr()),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(logits.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(v),
                    ctypes.c_int32(k),
                    ctypes.c_int32(rk),
                    ctypes.c_int32(0),
                ],
            )
    return logits


def _cuda_rmsnorm_f32(x: torch.Tensor, weight: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    dev = assert_same_cuda_device(x, weight)
    orig_shape = x.shape
    orig_dtype = x.dtype
    if x.numel() == 0:
        return torch.empty(orig_shape, device=dev, dtype=orig_dtype)
    dim = int(x.shape[-1])
    m = x.numel() // dim
    xf = x.reshape(m, dim).to(torch.float32).contiguous()
    wf = weight.to(torch.float32).contiguous()
    with allocation_context():
        out_f32 = torch.empty((m, dim), device=dev, dtype=torch.float32)

    rt = _get_llm_moe_runtime(dev)
    rt.launch(
        "ck_rmsnorm_f32",
        grid=(m, 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(xf.data_ptr()),
            ctypes.c_void_p(wf.data_ptr()),
            ctypes.c_void_p(out_f32.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(dim),
            ctypes.c_float(float(eps)),
        ],
    )
    return out_f32.reshape(orig_shape).to(orig_dtype)


def _cuda_swiglu_residual_f32(
    gate: torch.Tensor,
    up: torch.Tensor,
    residual: torch.Tensor,
    *,
    residual_scale: float = 0.01,
) -> torch.Tensor:
    dev = assert_same_cuda_device(gate, up, residual)
    orig_shape = residual.shape
    orig_dtype = residual.dtype
    if residual.numel() == 0:
        return torch.empty(orig_shape, device=dev, dtype=orig_dtype)
    gf = gate.to(torch.float32).contiguous()
    uf = up.to(torch.float32).contiguous()
    rf = residual.to(torch.float32).contiguous()
    numel = rf.numel()
    with allocation_context():
        out_f32 = torch.empty_like(rf)

    rt = _get_llm_moe_runtime(dev)
    rt.launch(
        "ck_swiglu_residual_f32",
        grid=((numel + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(gf.data_ptr()),
            ctypes.c_void_p(uf.data_ptr()),
            ctypes.c_void_p(rf.data_ptr()),
            ctypes.c_void_p(out_f32.data_ptr()),
            ctypes.c_int32(numel),
            ctypes.c_float(float(residual_scale)),
        ],
    )
    return out_f32.reshape(orig_shape).to(orig_dtype)


# =============================================================================
# Backend registration
# =============================================================================


def _constraints(
    params: dict[str, ParamConstraint],
    call_rule,
    *,
    device: str,
) -> FunctionConstraints:
    return FunctionConstraints(
        params=params,
        default_devices={device},
        call_rules=(call_rule,),
    )


def _register_all() -> None:
    specs = [
        (
            "moe_prologue_fused",
            _cuda_moe_prologue_fused,
            _cpu_moe_prologue_fused,
            {
                "x": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "rms_w": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(1),)),
                "router_logits": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
            },
            _moe_prologue_call_rule,
        ),
        (
            "moe_swiglu_quant_fused",
            _cuda_moe_swiglu_quant_fused,
            _cpu_moe_swiglu_quant_fused,
            {
                "gate_up": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
            },
            _moe_swiglu_quant_call_rule,
        ),
        (
            "moe_epilogue_scatter_fused",
            _cuda_moe_epilogue_scatter_fused,
            _cpu_moe_epilogue_scatter_fused,
            {
                "down_out": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "down_scale": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(1),)),
                "topk_w": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
            },
            _moe_epilogue_scatter_call_rule,
        ),
        (
            "kv_int8_quantize",
            _cuda_kv_int8_quantize,
            _cpu_kv_int8_quantize,
            {"kv": ParamConstraint(dtypes=_FLOAT_DTYPES)},
            _kv_int8_quantize_call_rule,
        ),
        (
            "kv_int8_dequantize",
            _cuda_kv_int8_dequantize,
            _cpu_kv_int8_dequantize,
            {
                "q": ParamConstraint(dtypes=frozenset({torch.int8})),
                "scale": ParamConstraint(dtypes=_FLOAT_DTYPES),
            },
            _kv_int8_dequantize_call_rule,
        ),
        (
            "router_padded_f32",
            _cuda_router_padded_f32,
            _cpu_router_padded_f32,
            {
                "hidden": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "weight": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
            },
            _router_padded_call_rule,
        ),
        (
            "gdn_norm_gated",
            _cuda_gdn_norm_gated,
            _cpu_gdn_norm_gated,
            {
                "x": ParamConstraint(dtypes=_FLOAT_DTYPES),
                "gate": ParamConstraint(dtypes=_FLOAT_DTYPES),
                "weight": ParamConstraint(dtypes=_FLOAT_DTYPES),
            },
            _gdn_norm_gated_call_rule,
        ),
        (
            "exact_int8_lm_head",
            _cuda_exact_int8_lm_head,
            _cpu_exact_int8_lm_head,
            {
                "hidden": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "weight_i8": ParamConstraint(dtypes=frozenset({torch.int8}), shape_rules=(ExactDims(2),)),
                "weight_scales": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(1),)),
            },
            _exact_int8_lm_head_call_rule,
        ),
        (
            "rmsnorm_f32",
            _cuda_rmsnorm_f32,
            _cpu_rmsnorm_f32,
            {
                "x": ParamConstraint(dtypes=_FLOAT_DTYPES),
                "weight": ParamConstraint(dtypes=_FLOAT_DTYPES),
            },
            _rmsnorm_call_rule,
        ),
        (
            "swiglu_residual_f32",
            _cuda_swiglu_residual_f32,
            _cpu_swiglu_residual_f32,
            {
                "gate": ParamConstraint(dtypes=_FLOAT_DTYPES),
                "up": ParamConstraint(dtypes=_FLOAT_DTYPES),
                "residual": ParamConstraint(dtypes=_FLOAT_DTYPES),
            },
            _swiglu_residual_call_rule,
        ),
    ]
    for name, cuda_fn, cpu_fn, params, rule in specs:
        register_nvrtc_op(
            name,
            cuda_fn=cuda_fn,
            cpu_fn=cpu_fn,
            cuda_constraints=_constraints(params, rule, device="cuda"),
            cpu_constraints=_constraints(params, rule, device="cpu"),
        )


_register_all()
