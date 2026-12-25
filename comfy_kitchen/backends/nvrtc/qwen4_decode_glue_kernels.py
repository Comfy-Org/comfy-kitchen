# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole-model CUDA-Graph decode glue NVRTC kernels for Qwen4 architectures.

Header-free NVRTC module (``0 B`` register spills and ``0 B`` stack frame across
``sm_75``, ``sm_86``, ``sm_89``, and ``sm_120``, zero ``__expf``, zero
``rsqrt.approx``, zero PDL, CUDA-Graph capture safe):

1. **QSA Indexer Update Step** (``qwen4_qsa_indexer_update_step_bf16``):
   Single-CTA in-place update of raw indexer keys, 3D M-RoPE positions, and
   completed mean-pooled + RMSNorm(1 + w) + interleaved M-RoPE pooled keys at
   device-side ``kv_pos`` (zero host sync).
2. **Hyper-Connection Pre-Mix** (``qwen4_hc_pre_mix_bf16``):
   Two-launch fused GroupedRMSNorm + low-rank down/inject projection + SiLU +
   up projection + sigmoid gate + stream mean mix. Supports both concatenated
   ``[W_down; W_inject]`` and separate ``(W_down, W_inject)`` weights with zero
   concatenation copy. The group-32 INT8 variant uses four kernels to fuse
   activation quantization with normalization and SiLU, then mix gates in registers.
3. **Hyper-Connection Post-Combine** (``qwen4_hc_post_combine_bf16``):
   Single-launch fused ``x + block_out.unsqueeze(-2) * (2 * sigmoid(inject)).unsqueeze(-1)``
   with optional in-place ``out=x``.
4. **MoE Weighted Scatter + Optional Shared Gate Add**
   (``qwen4_moe_weighted_scatter_bf16``):
   Single-launch weighted reduction over active expert rows indexed by device
   ``slot_map`` (skipping ``< 0`` slots), optionally fusing
   ``+ sigmoid(shared_gate) * shared_out``. With ``qwen4_moe_shared_hc_postmix``
   the same reduction also updates the HC streams in registers.
5. **Fused SwiGLU + Group-32 INT8 Quantizer** (``qwen4_swiglu_quant_g32_i8``):
   Single-launch ``silu(gate) * up`` directly quantized to ``quant_act_g32_i8``
   format (packed ``int32`` + ``amax / 127^2`` FP32 scales) for immediate use
   with ``w8a8_g32_dp4a_dense_prequant``. The ``qwen4_moe_swiglu_quant_g32``
   variant returns INT8 views and defaults to ``amax / 127`` for NVFP4.
6. **Fused GDN Sigmoid-Gated RMSNorm + Group-32 INT8 Quantizer**
   (``qwen4_gdn_norm_gate_quant_g32_i8``):
   Single-launch plain-weight ``RMSNorm(core_out, weight) * sigmoid(z)``
   directly quantized to ``quant_act_g32_i8`` format (plus optional BF16 copy).
7. **Fused QSA QK-Norm + Partial RoPE + KV Cache Update**
   (``qwen4_qsa_qknorm_rope_kv_bf16``):
   Single-launch ``q_norm`` + ``k_norm`` + partial split-half RoPE + optional
   interleaved ``[Q | gate]`` split + in-place device-indexed ``k_cache`` /
   ``v_cache`` write producing ``[B, H_q, M, D]`` BHSD output.
"""
from __future__ import annotations

import contextlib
import ctypes
import math
from functools import lru_cache

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import mxfp6_dense_kernels as packed
from . import register_nvrtc_op
from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    get_nvrtc_module,
    resolve_cuda_device_index,
    resolve_prefetch_ring_ptr,
)

QWEN4_DECODE_GLUE_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ float ck_q4g_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t ck_q4g_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ck_q4g_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}
__device__ __forceinline__ float ck_q4g_load_in(const void* ptr, int64_t idx, int mode) {
    if (mode == 0) return ck_q4g_f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    if (mode == 1) return ck_q4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    return __ldg(reinterpret_cast<const float*>(ptr) + idx);
}
__device__ __forceinline__ float ck_q4g_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float ck_q4g_silu(float x) {
    return x / (1.0f + expf(-x));
}
static __device__ __forceinline__ void ck_prefetch_ring_consume(
    unsigned long long ring_ptr, unsigned long long bytes) {
    if (ring_ptr != 0ull) {
        asm volatile(
            "{\n\t"
            ".reg .s32 %%en;\n\t"
            ".reg .pred %%p;\n\t"
            "ld.volatile.global.s32 %%en, [%0+12];\n\t"
            "setp.ne.s32 %%p, %%en, 0;\n\t"
            "@%%p red.global.add.u64 [%0+56], %1;\n\t"
            "}\n\t"
            :: "l"(ring_ptr), "l"(bytes) : "memory");
    }
}
// Stack-free exact FP32 sin/cos via FP64 quadrant range reduction + Horner polynomial.
// Guarantees 0 B local/stack frame across sm_75..sm_120 with < 1 ULP FP32 accuracy.
__device__ __forceinline__ void ck_q4g_sincosf_nostack(float theta, float* out_s, float* out_c) {
    const double td = (double)theta;
    const double qd = floor(td * 0.636619772367581343075535 + 0.5);
    const int quad = ((int)(int64_t)qd) & 3;
    const double r = td - qd * 1.570796326794896619231322;
    const double r2 = r * r;
    const double sr = r * (1.0 + r2 * (-0.16666666666666666 + r2 * (0.008333333333333333
        + r2 * (-0.0001984126984126984 + r2 * (2.7557319223985893e-6 - r2 * 2.505210838544172e-8)))));
    const double cr = 1.0 + r2 * (-0.5 + r2 * (0.041666666666666664
        + r2 * (-0.001388888888888889 + r2 * (2.48015873015873e-5 - r2 * 2.7557319223985893e-7))));
    double sv, cv;
    if (quad == 0) {
        sv = sr; cv = cr;
    } else if (quad == 1) {
        sv = cr; cv = -sr;
    } else if (quad == 2) {
        sv = -sr; cv = -cr;
    } else {
        sv = -cr; cv = sr;
    }
    *out_s = (float)sv;
    *out_c = (float)cv;
}
__device__ __forceinline__ float ck_q4g_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}
__device__ __forceinline__ int ck_q4g_quant_i8_safe(float v, float mx, int kind) {
    if (kind == 0) return 0;
    if (kind == 3) {
        if (!isfinite(v)) return (v > 0.0f) ? 127 : ((-127) & 0xFF);
        return 0;
    }
    float scaled = __fdiv_rn(v, mx) * 127.0f;
    int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, scaled)));
    return q & 0xFF;
}
__device__ __forceinline__ float ck_q4g_bf16_lo(uint32_t v) {
    return __uint_as_float(v << 16);
}
__device__ __forceinline__ float ck_q4g_bf16_hi(uint32_t v) {
    return __uint_as_float(v & 0xFFFF0000u);
}
__device__ __forceinline__ float ck_q4g_bf16_u4_sq(uint4 v) {
    float x0 = ck_q4g_bf16_lo(v.x);
    float x1 = ck_q4g_bf16_hi(v.x);
    float x2 = ck_q4g_bf16_lo(v.y);
    float x3 = ck_q4g_bf16_hi(v.y);
    float x4 = ck_q4g_bf16_lo(v.z);
    float x5 = ck_q4g_bf16_hi(v.z);
    float x6 = ck_q4g_bf16_lo(v.w);
    float x7 = ck_q4g_bf16_hi(v.w);
    float s = x0 * x0;
    s = fmaf(x1, x1, s);
    s = fmaf(x2, x2, s);
    s = fmaf(x3, x3, s);
    s = fmaf(x4, x4, s);
    s = fmaf(x5, x5, s);
    s = fmaf(x6, x6, s);
    s = fmaf(x7, x7, s);
    return s;
}
__device__ __forceinline__ float ck_q4g_bf16_u4_dot(uint4 a, uint4 b) {
    float d = ck_q4g_bf16_lo(a.x) * ck_q4g_bf16_lo(b.x);
    d = fmaf(ck_q4g_bf16_hi(a.x), ck_q4g_bf16_hi(b.x), d);
    d = fmaf(ck_q4g_bf16_lo(a.y), ck_q4g_bf16_lo(b.y), d);
    d = fmaf(ck_q4g_bf16_hi(a.y), ck_q4g_bf16_hi(b.y), d);
    d = fmaf(ck_q4g_bf16_lo(a.z), ck_q4g_bf16_lo(b.z), d);
    d = fmaf(ck_q4g_bf16_hi(a.z), ck_q4g_bf16_hi(b.z), d);
    d = fmaf(ck_q4g_bf16_lo(a.w), ck_q4g_bf16_lo(b.w), d);
    d = fmaf(ck_q4g_bf16_hi(a.w), ck_q4g_bf16_hi(b.w), d);
    return d;
}
__device__ __forceinline__ uint4 ck_q4g_norm_u4(
    uint4 xv, const void* __restrict__ norm_w, int64_t w_base, int u,
    float inv_rms, int w_is_f32, int norm_add_one
) {
    float w0, w1, w2, w3, w4, w5, w6, w7;
    if (w_is_f32) {
        const float4* wp = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(norm_w) + w_base + ((int64_t)u << 3)
        );
        const float4 wa = __ldg(wp);
        const float4 wb = __ldg(wp + 1);
        w0 = wa.x; w1 = wa.y; w2 = wa.z; w3 = wa.w;
        w4 = wb.x; w5 = wb.y; w6 = wb.z; w7 = wb.w;
    } else {
        const uint4 wv = __ldg(
            reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(norm_w) + w_base) + u
        );
        w0 = ck_q4g_bf16_lo(wv.x); w1 = ck_q4g_bf16_hi(wv.x);
        w2 = ck_q4g_bf16_lo(wv.y); w3 = ck_q4g_bf16_hi(wv.y);
        w4 = ck_q4g_bf16_lo(wv.z); w5 = ck_q4g_bf16_hi(wv.z);
        w6 = ck_q4g_bf16_lo(wv.w); w7 = ck_q4g_bf16_hi(wv.w);
    }
    if (norm_add_one) {
        w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f;
        w4 += 1.0f; w5 += 1.0f; w6 += 1.0f; w7 += 1.0f;
    }
    uint4 nv;
    const uint16_t n0 = ck_q4g_f32_to_bf16(ck_q4g_bf16_lo(xv.x) * inv_rms * w0);
    const uint16_t n1 = ck_q4g_f32_to_bf16(ck_q4g_bf16_hi(xv.x) * inv_rms * w1);
    const uint16_t n2 = ck_q4g_f32_to_bf16(ck_q4g_bf16_lo(xv.y) * inv_rms * w2);
    const uint16_t n3 = ck_q4g_f32_to_bf16(ck_q4g_bf16_hi(xv.y) * inv_rms * w3);
    const uint16_t n4 = ck_q4g_f32_to_bf16(ck_q4g_bf16_lo(xv.z) * inv_rms * w4);
    const uint16_t n5 = ck_q4g_f32_to_bf16(ck_q4g_bf16_hi(xv.z) * inv_rms * w5);
    const uint16_t n6 = ck_q4g_f32_to_bf16(ck_q4g_bf16_lo(xv.w) * inv_rms * w6);
    const uint16_t n7 = ck_q4g_f32_to_bf16(ck_q4g_bf16_hi(xv.w) * inv_rms * w7);
    nv.x = (uint32_t)n0 | ((uint32_t)n1 << 16);
    nv.y = (uint32_t)n2 | ((uint32_t)n3 << 16);
    nv.z = (uint32_t)n4 | ((uint32_t)n5 << 16);
    nv.w = (uint32_t)n6 | ((uint32_t)n7 << 16);
    return nv;
}

// =========================================================================
// 1. QSA Indexer Window Update (raw key + pos + pooled key w/ M-RoPE)
//    Grid = (1, B, 1), Block = (128, 1, 1). Supports D_idx <= 512.
// =========================================================================
__device__ __forceinline__ void ck_qwen4_index_row(
    const uint16_t* __restrict__ k_raw_new,
    uint16_t*       __restrict__ k_raw_cache,
    int64_t*        __restrict__ pos_raw_cache,
    uint16_t*       __restrict__ k_pool_cache,
    const void*     __restrict__ k_ln_weight,
    const float*    __restrict__ inv_freq,
    const void*     __restrict__ kv_pos_ptr,
    const void*     __restrict__ rope_pos_ptr,
    int D_idx, int cap, int pool_cap, int compress_ratio,
    int half_rot, int mrope_0, int mrope_1, int mrope_2,
    int mrope_interleaved, int w_is_f32, int kv_pos_is_i64, int rope_pos_is_i64,
    float eps, int row
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int64_t pos = kv_pos_is_i64
        ? reinterpret_cast<const int64_t*>(kv_pos_ptr)[row]
        : (int64_t)reinterpret_cast<const int32_t*>(kv_pos_ptr)[row];
    if (pos < 0 || pos >= (int64_t)cap) return;

    // 1. Write new raw key and 3D position at kv_pos.
    for (int d = tid; d < D_idx; d += 128) {
        k_raw_cache[pos * (int64_t)D_idx + d] = k_raw_new[row * D_idx + d];
    }
    if (tid < 3) {
        const int64_t rp = rope_pos_is_i64
            ? reinterpret_cast<const int64_t*>(rope_pos_ptr)[3 * row + tid]
            : (int64_t)reinterpret_cast<const int32_t*>(rope_pos_ptr)[3 * row + tid];
        pos_raw_cache[(int64_t)tid * (int64_t)cap + pos] = rp;
    }

    const int64_t next_len = pos + 1;
    if ((next_len % (int64_t)compress_ratio) != 0) return;
    const int64_t p_idx = (next_len / (int64_t)compress_ratio) - 1;
    if (p_idx < 0 || p_idx >= (int64_t)pool_cap) return;

    __syncthreads();

    __shared__ float sm_red[4];
    __shared__ float sm_mean[512];
    __shared__ float sm_norm[512];
    __shared__ float sm_pos[3];

    const int64_t base = p_idx * (int64_t)compress_ratio;
    if (tid < 3) {
        sm_pos[tid] = (float)pos_raw_cache[(int64_t)tid * (int64_t)cap + base];
    }

    // 2. Mean pool over [base .. base + R - 1] in FP32 -> BF16 round -> RMSNorm sum of squares.
    const float inv_r = 1.0f / (float)compress_ratio;
    float local_sq = 0.0f;
    for (int d = tid; d < D_idx; d += 128) {
        float acc = 0.0f;
        for (int r = 0; r < compress_ratio; ++r) {
            acc += ck_q4g_bf16_to_f32(k_raw_cache[(base + r) * (int64_t)D_idx + d]);
        }
        const float m_bf = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(acc * inv_r));
        sm_mean[d] = m_bf;
        local_sq = fmaf(m_bf, m_bf, local_sq);
    }

    local_sq = ck_q4g_warp_sum(local_sq);
    if (lane == 0) sm_red[wid] = local_sq;
    __syncthreads();

    const float tot_sq = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
    const float inv_rms = 1.0f / sqrtf(tot_sq / (float)D_idx + eps);

    // 3. RMSNorm with (1 + k_ln_weight) rounded to BF16 (matching Qwen4Indexer).
    for (int d = tid; d < D_idx; d += 128) {
        const float w_raw = w_is_f32
            ? __ldg(reinterpret_cast<const float*>(k_ln_weight) + d)
            : ck_q4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(k_ln_weight) + d));
        const float norm_val = sm_mean[d] * inv_rms * (w_raw + 1.0f);
        sm_norm[d] = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(norm_val));
    }
    __syncthreads();

    // 4. Apply split-half M-RoPE on [0..2*half_rot) and copy pass-through tail.
    uint16_t* dst = k_pool_cache + p_idx * (int64_t)D_idx;
    const int rot_dim = half_rot * 2;
    for (int k = tid; k < half_rot; k += 128) {
        int axis = 0;
        if (mrope_interleaved) {
            const int mod3 = k % 3;
            if (mod3 == 1 && k < mrope_1 * 3) {
                axis = 1;
            } else if (mod3 == 2 && k < mrope_2 * 3) {
                axis = 2;
            }
        } else {
            if (k < mrope_0) {
                axis = 0;
            } else if (k < mrope_0 + mrope_1) {
                axis = 1;
            } else {
                axis = 2;
            }
        }
        const float theta = sm_pos[axis] * __ldg(inv_freq + k);
        float s, c;
        ck_q4g_sincosf_nostack(theta, &s, &c);
        const float x0 = sm_norm[k];
        const float x1 = sm_norm[k + half_rot];
        dst[k] = ck_q4g_f32_to_bf16(fmaf(x0, c, -x1 * s));
        dst[k + half_rot] = ck_q4g_f32_to_bf16(fmaf(x0, s, x1 * c));
    }
    for (int d = rot_dim + tid; d < D_idx; d += 128) {
        dst[d] = ck_q4g_f32_to_bf16(sm_norm[d]);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) ck_qwen4_qsa_indexer_update_step_bf16(
    const uint16_t* __restrict__ k_raw_new,
    uint16_t*       __restrict__ k_raw_cache,
    int64_t*        __restrict__ pos_raw_cache,
    uint16_t*       __restrict__ k_pool_cache,
    const void*     __restrict__ k_ln_weight,
    const float*    __restrict__ inv_freq,
    const void*     __restrict__ kv_pos_ptr,
    const void*     __restrict__ rope_pos_ptr,
    int D_idx, int cap, int pool_cap, int compress_ratio,
    int half_rot, int mrope_0, int mrope_1, int mrope_2,
    int mrope_interleaved, int w_is_f32, int kv_pos_is_i64, int rope_pos_is_i64,
    float eps, int rows
) {
    const int slot = blockIdx.y;
    k_raw_cache += (int64_t)slot * cap * D_idx;
    k_pool_cache += (int64_t)slot * pool_cap * D_idx;
    pos_raw_cache += (int64_t)slot * 3 * cap;
    // Keep all writes for a window in one CTA. A completed pool can span
    // both the previous cache and several earlier rows of this window.
    for (int row = 0; row < rows; ++row) {
        ck_qwen4_index_row(k_raw_new, k_raw_cache, pos_raw_cache, k_pool_cache, k_ln_weight,
            inv_freq, kv_pos_ptr, rope_pos_ptr, D_idx, cap, pool_cap, compress_ratio,
            half_rot, mrope_0, mrope_1, mrope_2, mrope_interleaved, w_is_f32,
            kv_pos_is_i64, rope_pos_is_i64, eps, slot * rows + row);
        __syncthreads();
    }
}

// =========================================================================
// 2. Hyper-Connection Pre-Mix (2-Launch Fast Path + General Fallback)
// =========================================================================

// Fast Launch 1: C * H <= 8192 and H % 8 == 0.
// Computes GroupedRMSNorm into smem (and writes xn_out from blockIdx.x == 0),
// then streams 2 output rows of [W_down; W_inject] per CTA (64 threads/row).
// Grid = ((N_out + 1) / 2, M, 1), Block = (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 3) ck_qwen4_hc_norm_down_inject_smem(
    const uint16_t* __restrict__ X,
    const void*     __restrict__ norm_w,
    const uint16_t* __restrict__ W_down,
    const uint16_t* __restrict__ W_inject,
    uint16_t*       __restrict__ xn_out,
    uint16_t*       __restrict__ lo_out,
    float*          __restrict__ inj_out,
    int C, int H, int R, int has_inject,
    int w_is_f32, int norm_per_stream, int norm_add_one, float eps,
    unsigned long long ring_ptr
) {
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int m = (int)blockIdx.y;
    const int h_u4 = H >> 3;
    const int ch_u4 = C * h_u4;
    const int n_out = has_inject ? (R + C) : R;
    const float inv_c = 1.0f / (float)C;

    __shared__ uint4 sm_xn[1024];  // up to 8192 BF16 = 16 KiB
    __shared__ float sm_red[4];

    const uint4* x_m = reinterpret_cast<const uint4*>(X) + (int64_t)m * ch_u4;
    uint4* xn_m = reinterpret_cast<uint4*>(xn_out) + (int64_t)m * ch_u4;
    const int write_xn = (blockIdx.x == 0) ? 1 : 0;

    if (C <= 4) {
        // 1 warp per stream c -> pure warp-shuffle RMSNorm, ONLY 1 __syncthreads() total!
        if (wid < C) {
            const int c = wid;
            const uint4* x_c = x_m + (int64_t)c * h_u4;
            float sq = 0.0f;
            #pragma unroll 1
            for (int u = lane; u < h_u4; u += 32) {
                sq += ck_q4g_bf16_u4_sq(__ldg(x_c + u));
            }
            sq = ck_q4g_warp_sum(sq);
            const float inv_rms = 1.0f / sqrtf(sq / (float)H + eps);
            const int64_t w_base = norm_per_stream ? ((int64_t)c * (int64_t)H) : 0LL;

            #pragma unroll 1
            for (int u = lane; u < h_u4; u += 32) {
                const uint4 xv = __ldg(x_c + u);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                if (w_is_f32) {
                    const float4* wp = reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(norm_w) + w_base + (u << 3)
                    );
                    const float4 wa = __ldg(wp);
                    const float4 wb = __ldg(wp + 1);
                    w0 = wa.x; w1 = wa.y; w2 = wa.z; w3 = wa.w;
                    w4 = wb.x; w5 = wb.y; w6 = wb.z; w7 = wb.w;
                } else {
                    const uint4 wv = __ldg(
                        reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(norm_w) + w_base) + u
                    );
                    w0 = ck_q4g_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu));
                    w1 = ck_q4g_bf16_to_f32((uint16_t)(wv.x >> 16));
                    w2 = ck_q4g_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu));
                    w3 = ck_q4g_bf16_to_f32((uint16_t)(wv.y >> 16));
                    w4 = ck_q4g_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu));
                    w5 = ck_q4g_bf16_to_f32((uint16_t)(wv.z >> 16));
                    w6 = ck_q4g_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu));
                    w7 = ck_q4g_bf16_to_f32((uint16_t)(wv.w >> 16));
                }
                if (norm_add_one) {
                    w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f;
                    w4 += 1.0f; w5 += 1.0f; w6 += 1.0f; w7 += 1.0f;
                }
                uint4 nv;
                const uint16_t n0 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.x & 0xFFFFu)) * inv_rms * w0);
                const uint16_t n1 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.x >> 16)) * inv_rms * w1);
                const uint16_t n2 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.y & 0xFFFFu)) * inv_rms * w2);
                const uint16_t n3 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.y >> 16)) * inv_rms * w3);
                const uint16_t n4 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.z & 0xFFFFu)) * inv_rms * w4);
                const uint16_t n5 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.z >> 16)) * inv_rms * w5);
                const uint16_t n6 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.w & 0xFFFFu)) * inv_rms * w6);
                const uint16_t n7 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.w >> 16)) * inv_rms * w7);
                nv.x = (uint32_t)n0 | ((uint32_t)n1 << 16);
                nv.y = (uint32_t)n2 | ((uint32_t)n3 << 16);
                nv.z = (uint32_t)n4 | ((uint32_t)n5 << 16);
                nv.w = (uint32_t)n6 | ((uint32_t)n7 << 16);
                const int dst_u = c * h_u4 + u;
                sm_xn[dst_u] = nv;
                if (write_xn) xn_m[dst_u] = nv;
            }
        }
        __syncthreads();
    } else {
        for (int c = 0; c < C; ++c) {
            const uint4* x_c = x_m + (int64_t)c * h_u4;
            float sq = 0.0f;
            for (int u = tid; u < h_u4; u += 128) {
                sq += ck_q4g_bf16_u4_sq(__ldg(x_c + u));
            }
            sq = ck_q4g_warp_sum(sq);
            if (lane == 0) sm_red[wid] = sq;
            __syncthreads();
            const float inv_rms = 1.0f / sqrtf((sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) / (float)H + eps);
            const int64_t w_base = norm_per_stream ? ((int64_t)c * (int64_t)H) : 0LL;

            for (int u = tid; u < h_u4; u += 128) {
                const uint4 xv = __ldg(x_c + u);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                if (w_is_f32) {
                    const float4* wp = reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(norm_w) + w_base + (u << 3)
                    );
                    const float4 wa = __ldg(wp);
                    const float4 wb = __ldg(wp + 1);
                    w0 = wa.x; w1 = wa.y; w2 = wa.z; w3 = wa.w;
                    w4 = wb.x; w5 = wb.y; w6 = wb.z; w7 = wb.w;
                } else {
                    const uint4 wv = __ldg(
                        reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(norm_w) + w_base) + u
                    );
                    w0 = ck_q4g_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu));
                    w1 = ck_q4g_bf16_to_f32((uint16_t)(wv.x >> 16));
                    w2 = ck_q4g_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu));
                    w3 = ck_q4g_bf16_to_f32((uint16_t)(wv.y >> 16));
                    w4 = ck_q4g_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu));
                    w5 = ck_q4g_bf16_to_f32((uint16_t)(wv.z >> 16));
                    w6 = ck_q4g_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu));
                    w7 = ck_q4g_bf16_to_f32((uint16_t)(wv.w >> 16));
                }
                if (norm_add_one) {
                    w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f;
                    w4 += 1.0f; w5 += 1.0f; w6 += 1.0f; w7 += 1.0f;
                }
                uint4 nv;
                const uint16_t n0 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.x & 0xFFFFu)) * inv_rms * w0);
                const uint16_t n1 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.x >> 16)) * inv_rms * w1);
                const uint16_t n2 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.y & 0xFFFFu)) * inv_rms * w2);
                const uint16_t n3 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.y >> 16)) * inv_rms * w3);
                const uint16_t n4 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.z & 0xFFFFu)) * inv_rms * w4);
                const uint16_t n5 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.z >> 16)) * inv_rms * w5);
                const uint16_t n6 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.w & 0xFFFFu)) * inv_rms * w6);
                const uint16_t n7 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.w >> 16)) * inv_rms * w7);
                nv.x = (uint32_t)n0 | ((uint32_t)n1 << 16);
                nv.y = (uint32_t)n2 | ((uint32_t)n3 << 16);
                nv.z = (uint32_t)n4 | ((uint32_t)n5 << 16);
                nv.w = (uint32_t)n6 | ((uint32_t)n7 << 16);
                const int dst_u = c * h_u4 + u;
                sm_xn[dst_u] = nv;
                if (write_xn) xn_m[dst_u] = nv;
            }
            __syncthreads();
        }
    }

    const int local_r = wid >> 1;   // 0 or 1
    const int sub_w = wid & 1;      // 0 or 1
    const int t64 = (sub_w << 5) | lane;
    const int row = ((int)blockIdx.x << 1) + local_r;
    if (row < n_out) {
        const uint4* w_row = (row < R)
            ? (reinterpret_cast<const uint4*>(W_down) + (int64_t)row * ch_u4)
            : ((W_inject != 0)
                ? (reinterpret_cast<const uint4*>(W_inject) + (int64_t)(row - R) * ch_u4)
                : (reinterpret_cast<const uint4*>(W_down) + (int64_t)row * ch_u4));
        float acc = 0.0f;
        #pragma unroll 1
        for (int u = t64; u < ch_u4; u += 64) {
            acc += ck_q4g_bf16_u4_dot(__ldg(w_row + u), sm_xn[u]);
        }
        acc = ck_q4g_warp_sum(acc);
        if (lane == 0) sm_red[wid] = acc;
    }
    __syncthreads();

    if (lane == 0 && sub_w == 0 && row < n_out) {
        const float tot = (sm_red[local_r * 2] + sm_red[local_r * 2 + 1]) * inv_c;
        if (row < R) {
            lo_out[(int64_t)m * R + row] = ck_q4g_f32_to_bf16(ck_q4g_silu(tot));
        } else if (inj_out != 0) {
            inj_out[(int64_t)m * C + (row - R)] = tot;
        }
    }
    if (tid == 0 && m == 0) {
        const int row0 = (int)blockIdx.x << 1;
        const int rem = n_out - row0;
        const int rows_in_block = (rem < 2) ? rem : 2;
        if (rows_in_block > 0) {
            ck_prefetch_ring_consume(
                ring_ptr, (unsigned long long)rows_in_block * (unsigned long long)C * (unsigned long long)H * 2ull);
        }
    }
}

// General fallback GroupedRMSNorm for arbitrary (C, H). Grid = (C * M, 1, 1), Block = (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) ck_qwen4_hc_grouped_rmsnorm_gen(
    const uint16_t* __restrict__ X,
    const void*     __restrict__ norm_w,
    uint16_t*       __restrict__ xn_out,
    int M, int C, int H, int w_is_f32, int norm_per_stream, int norm_add_one, float eps
) {
    const int cm = (int)blockIdx.x;
    if (cm >= M * C) return;
    const int c = cm % C;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm_red[4];

    const uint16_t* x_row = X + (int64_t)cm * H;
    uint16_t* dst = xn_out + (int64_t)cm * H;

    float sq = 0.0f;
    for (int h = tid; h < H; h += 128) {
        const float v = ck_q4g_bf16_to_f32(__ldg(x_row + h));
        sq = fmaf(v, v, sq);
    }
    sq = ck_q4g_warp_sum(sq);
    if (lane == 0) sm_red[wid] = sq;
    __syncthreads();
    const float inv_rms = 1.0f / sqrtf((sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) / (float)H + eps);
    const int64_t w_base = norm_per_stream ? ((int64_t)c * (int64_t)H) : 0LL;

    for (int h = tid; h < H; h += 128) {
        const float v = ck_q4g_bf16_to_f32(__ldg(x_row + h));
        float w = w_is_f32
            ? __ldg(reinterpret_cast<const float*>(norm_w) + w_base + h)
            : ck_q4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(norm_w) + w_base + h));
        if (norm_add_one) w += 1.0f;
        dst[h] = ck_q4g_f32_to_bf16(v * inv_rms * w);
    }
}

// General fallback down+inject GEMV. Grid = ((N_out + 3) / 4, M, 1), Block = (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) ck_qwen4_hc_down_inject_gen(
    const uint16_t* __restrict__ xn,
    const uint16_t* __restrict__ W_down,
    const uint16_t* __restrict__ W_inject,
    uint16_t*       __restrict__ lo_out,
    float*          __restrict__ inj_out,
    int C, int H, int R, int has_inject,
    unsigned long long ring_ptr
) {
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row0 = (int)blockIdx.x << 2;
    const int row = row0 + wid;
    const int n_out = has_inject ? (R + C) : R;
    const int m = (int)blockIdx.y;
    if (row < n_out) {
        const int ch = C * H;
        const uint16_t* x_row = xn + (int64_t)m * ch;
        const uint16_t* w_row = (row < R)
            ? (W_down + (int64_t)row * ch)
            : ((W_inject != 0) ? (W_inject + (int64_t)(row - R) * ch) : (W_down + (int64_t)row * ch));

        float acc = 0.0f;
        for (int k = lane; k < ch; k += 32) {
            acc = fmaf(ck_q4g_bf16_to_f32(__ldg(w_row + k)), ck_q4g_bf16_to_f32(__ldg(x_row + k)), acc);
        }
        acc = ck_q4g_warp_sum(acc);
        if (lane == 0) {
            const float tot = acc / (float)C;
            if (row < R) {
                lo_out[(int64_t)m * R + row] = ck_q4g_f32_to_bf16(ck_q4g_silu(tot));
            } else if (inj_out != 0) {
                inj_out[(int64_t)m * C + (row - R)] = tot;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && m == 0) {
        const int rem = n_out - row0;
        const int rows_in_block = (rem < 4) ? rem : 4;
        if (rows_in_block > 0) {
            ck_prefetch_ring_consume(
                ring_ptr, (unsigned long long)rows_in_block * (unsigned long long)C * (unsigned long long)H * 2ull);
        }
    }
}

// Fast Launch 2: up projection + sigmoid gate + stream mean mix.
// 1 warp per output channel h, register-resident lo for R <= 256 (R % 8 == 0).
// Grid = ((H + 3) / 4, M, 1), Block = (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) ck_qwen4_hc_up_gate_mix(
    const uint16_t* __restrict__ xn,
    const uint16_t* __restrict__ lo,
    const uint16_t* __restrict__ W_up,
    uint16_t*       __restrict__ mixed_out,
    int C, int H, int R,
    unsigned long long ring_ptr
) {
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int h0 = (int)blockIdx.x << 2;
    const int h = h0 + wid;
    const int m = (int)blockIdx.y;
    if (h < H) {
        const float inv_c = 1.0f / (float)C;

        if (R <= 256 && (R & 7) == 0) {
            const int r_u4 = R >> 3;
            const uint4* lo_u4 = reinterpret_cast<const uint4*>(lo + (int64_t)m * R);
            uint4 lo_v = {0u, 0u, 0u, 0u};
            if (lane < r_u4) {
                lo_v = __ldg(lo_u4 + lane);
            }
            const float l0 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.x & 0xFFFFu));
            const float l1 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.x >> 16));
            const float l2 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.y & 0xFFFFu));
            const float l3 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.y >> 16));
            const float l4 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.z & 0xFFFFu));
            const float l5 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.z >> 16));
            const float l6 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.w & 0xFFFFu));
            const float l7 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.w >> 16));

            const uint4* w_base = reinterpret_cast<const uint4*>(W_up);
            float mix_acc = 0.0f;
            for (int c = 0; c < C; ++c) {
                const int64_t row = (int64_t)c * H + h;
                float dot = 0.0f;
                if (lane < r_u4) {
                    const uint4 wv = __ldg(w_base + row * r_u4 + lane);
                    dot = ck_q4g_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)) * l0;
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.x >> 16)), l1, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)), l2, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.y >> 16)), l3, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)), l4, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.z >> 16)), l5, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)), l6, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.w >> 16)), l7, dot);
                }
                dot = ck_q4g_warp_sum(dot);
                if (lane == 0) {
                    const float g_bf = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(dot));
                    const float xnv = ck_q4g_bf16_to_f32(__ldg(xn + ((int64_t)m * C + c) * H + h));
                    mix_acc = fmaf(xnv, ck_q4g_sigmoid(g_bf), mix_acc);
                }
            }
            if (lane == 0) {
                mixed_out[(int64_t)m * H + h] = ck_q4g_f32_to_bf16(mix_acc * inv_c);
            }
        } else {
            // General path for R > 256 or R % 8 != 0.
            const uint16_t* lo_row = lo + (int64_t)m * R;
            float mix_acc = 0.0f;
            for (int c = 0; c < C; ++c) {
                const uint16_t* w_row = W_up + ((int64_t)c * H + h) * R;
                float dot = 0.0f;
                if ((R & 7) == 0) {
                    const int r_u4 = R >> 3;
                    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
                    const uint4* l_u4 = reinterpret_cast<const uint4*>(lo_row);
                    for (int u = lane; u < r_u4; u += 32) {
                        dot += ck_q4g_bf16_u4_dot(__ldg(w_u4 + u), __ldg(l_u4 + u));
                    }
                } else {
                    for (int r = lane; r < R; r += 32) {
                        dot = fmaf(ck_q4g_bf16_to_f32(__ldg(w_row + r)), ck_q4g_bf16_to_f32(__ldg(lo_row + r)), dot);
                    }
                }
                dot = ck_q4g_warp_sum(dot);
                if (lane == 0) {
                    const float g_bf = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(dot));
                    const float xnv = ck_q4g_bf16_to_f32(__ldg(xn + ((int64_t)m * C + c) * H + h));
                    mix_acc = fmaf(xnv, ck_q4g_sigmoid(g_bf), mix_acc);
                }
            }
            if (lane == 0) {
                mixed_out[(int64_t)m * H + h] = ck_q4g_f32_to_bf16(mix_acc * inv_c);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && m == 0) {
        const int rem = H - h0;
        const int h_in_block = (rem < 4) ? rem : 4;
        if (h_in_block > 0) {
            ck_prefetch_ring_consume(
                ring_ptr, (unsigned long long)h_in_block * (unsigned long long)C * (unsigned long long)R * 2ull);
        }
    }
}

// =========================================================================
// 3. Hyper-Connection Post-Combine (supports in-place out == x)
//    x_out = x + block_out.unsqueeze(-2) * bf16(2 * sigmoid(inject)).unsqueeze(-1)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4) ck_qwen4_hc_post_combine_bf16(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ block_out,
    const void*     __restrict__ inject,
    uint16_t*       __restrict__ Out,
    int M, int C, int H, int inj_is_f32
) {
    const int64_t tid = (int64_t)blockIdx.x * 128LL + (int64_t)threadIdx.x;
    if ((H & 7) == 0) {
        const int h_u4 = H >> 3;
        const int64_t total_u4 = (int64_t)M * C * h_u4;
        if (tid >= total_u4) return;
        const int64_t cm = tid / h_u4;
        const int u = (int)(tid - cm * h_u4);
        const int m = (int)(cm / C);
        const float inj = inj_is_f32
            ? __ldg(reinterpret_cast<const float*>(inject) + cm)
            : ck_q4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(inject) + cm));
        const float w = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(2.0f * ck_q4g_sigmoid(inj)));

        const uint4 xv = reinterpret_cast<const uint4*>(X)[tid];
        const uint4 bv = __ldg(reinterpret_cast<const uint4*>(block_out) + (int64_t)m * h_u4 + u);

        uint4 ov;
        const uint16_t o0 = ck_q4g_f32_to_bf16(fmaf(ck_q4g_bf16_to_f32((uint16_t)(bv.x & 0xFFFFu)), w, ck_q4g_bf16_to_f32((uint16_t)(xv.x & 0xFFFFu))));
        const uint16_t o1 = ck_q4g_f32_to_bf16(fmaf(ck_q4g_bf16_to_f32((uint16_t)(bv.x >> 16)), w, ck_q4g_bf16_to_f32((uint16_t)(xv.x >> 16))));
        const uint16_t o2 = ck_q4g_f32_to_bf16(fmaf(ck_q4g_bf16_to_f32((uint16_t)(bv.y & 0xFFFFu)), w, ck_q4g_bf16_to_f32((uint16_t)(xv.y & 0xFFFFu))));
        const uint16_t o3 = ck_q4g_f32_to_bf16(fmaf(ck_q4g_bf16_to_f32((uint16_t)(bv.y >> 16)), w, ck_q4g_bf16_to_f32((uint16_t)(xv.y >> 16))));
        const uint16_t o4 = ck_q4g_f32_to_bf16(fmaf(ck_q4g_bf16_to_f32((uint16_t)(bv.z & 0xFFFFu)), w, ck_q4g_bf16_to_f32((uint16_t)(xv.z & 0xFFFFu))));
        const uint16_t o5 = ck_q4g_f32_to_bf16(fmaf(ck_q4g_bf16_to_f32((uint16_t)(bv.z >> 16)), w, ck_q4g_bf16_to_f32((uint16_t)(xv.z >> 16))));
        const uint16_t o6 = ck_q4g_f32_to_bf16(fmaf(ck_q4g_bf16_to_f32((uint16_t)(bv.w & 0xFFFFu)), w, ck_q4g_bf16_to_f32((uint16_t)(xv.w & 0xFFFFu))));
        const uint16_t o7 = ck_q4g_f32_to_bf16(fmaf(ck_q4g_bf16_to_f32((uint16_t)(bv.w >> 16)), w, ck_q4g_bf16_to_f32((uint16_t)(xv.w >> 16))));
        ov.x = (uint32_t)o0 | ((uint32_t)o1 << 16);
        ov.y = (uint32_t)o2 | ((uint32_t)o3 << 16);
        ov.z = (uint32_t)o4 | ((uint32_t)o5 << 16);
        ov.w = (uint32_t)o6 | ((uint32_t)o7 << 16);
        reinterpret_cast<uint4*>(Out)[tid] = ov;
        return;
    }

    const int64_t total = (int64_t)M * C * H;
    if (tid >= total) return;
    const int64_t cm = tid / H;
    const int h = (int)(tid - cm * H);
    const int m = (int)(cm / C);
    const float inj = inj_is_f32
        ? __ldg(reinterpret_cast<const float*>(inject) + cm)
        : ck_q4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(inject) + cm));
    const float w = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(2.0f * ck_q4g_sigmoid(inj)));
    const float xv = ck_q4g_bf16_to_f32(X[tid]);
    const float bv = ck_q4g_bf16_to_f32(__ldg(block_out + (int64_t)m * H + h));
    Out[tid] = ck_q4g_f32_to_bf16(fmaf(bv, w, xv));
}

// =========================================================================
// 4. MoE Weighted Scatter + Optional Sigmoid-Gated Shared Expert Add
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 8) ck_qwen4_moe_weighted_scatter_bf16(
    const uint16_t* __restrict__ down_out,
    const int32_t*  __restrict__ slot_map,
    const void*     __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out,
    const void*     __restrict__ shared_gate,
    uint16_t*       __restrict__ Out,
    int M, int M_active, int topk, int H, int w_is_f32, int sg_is_f32
) {
    const int m = (int)blockIdx.y;
    if (m >= M) return;
    const int tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;

    float sh_scale = 1.0f;
    if (shared_out != 0 && shared_gate != 0) {
        const float g = sg_is_f32
            ? __ldg(reinterpret_cast<const float*>(shared_gate) + m)
            : ck_q4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(shared_gate) + m));
        sh_scale = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(ck_q4g_sigmoid(g)));
    }

    if ((H & 3) == 0) {
        const int h_u2 = H >> 2;
        if (tid >= h_u2) return;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const uint2* dn_u2 = reinterpret_cast<const uint2*>(down_out);
        for (int k = 0; k < topk; ++k) {
            const int row = __ldg(slot_map + (int64_t)m * topk + k);
            if (row >= 0 && row < M_active) {
                const float w = w_is_f32
                    ? __ldg(reinterpret_cast<const float*>(topk_weights) + (int64_t)m * topk + k)
                    : ck_q4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(topk_weights) + (int64_t)m * topk + k));
                const uint2 dv = __ldg(dn_u2 + (int64_t)row * h_u2 + tid);
                a0 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(dv.x & 0xFFFFu)), w, a0);
                a1 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(dv.x >> 16)), w, a1);
                a2 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(dv.y & 0xFFFFu)), w, a2);
                a3 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(dv.y >> 16)), w, a3);
            }
        }
        if (shared_out != 0) {
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(shared_out) + (int64_t)m * h_u2 + tid);
            a0 = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(a0)) + ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(sv.x & 0xFFFFu)) * sh_scale));
            a1 = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(a1)) + ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(sv.x >> 16)) * sh_scale));
            a2 = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(a2)) + ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(sv.y & 0xFFFFu)) * sh_scale));
            a3 = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(a3)) + ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(sv.y >> 16)) * sh_scale));
        }
        uint2 ov;
        ov.x = (uint32_t)ck_q4g_f32_to_bf16(a0) | ((uint32_t)ck_q4g_f32_to_bf16(a1) << 16);
        ov.y = (uint32_t)ck_q4g_f32_to_bf16(a2) | ((uint32_t)ck_q4g_f32_to_bf16(a3) << 16);
        reinterpret_cast<uint2*>(Out)[(int64_t)m * h_u2 + tid] = ov;
        return;
    }

    if (tid >= H) return;
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const int row = __ldg(slot_map + (int64_t)m * topk + k);
        if (row >= 0 && row < M_active) {
            const float w = w_is_f32
                ? __ldg(reinterpret_cast<const float*>(topk_weights) + (int64_t)m * topk + k)
                : ck_q4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(topk_weights) + (int64_t)m * topk + k));
            acc = fmaf(ck_q4g_bf16_to_f32(__ldg(down_out + (int64_t)row * H + tid)), w, acc);
        }
    }
    if (shared_out != 0) {
        const float r_bf = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(acc));
        const float sv = ck_q4g_bf16_to_f32(__ldg(shared_out + (int64_t)m * H + tid));
        acc = r_bf + ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(sv * sh_scale));
    }
    Out[(int64_t)m * H + tid] = ck_q4g_f32_to_bf16(acc);
}

// One thread owns a token/channel across all HC streams. Preserve the BF16
// rounding points of weighted scatter and post-combine without storing the sum.
extern "C" __global__ void __launch_bounds__(128, 4) ck_qwen4_moe_shared_hc_postmix(
    const uint16_t* down, const int32_t* slots, const void* weights,
    const uint16_t* shared_out, const void* shared_gate,
    const uint16_t* x, const void* inject, uint16_t* out,
    int active, int topk, int H, int C, int weight_mode, int gate_mode, int inject_mode
) {
    const int m = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const int slot = m * topk + k;
        const int row = __ldg(slots + slot);
        if (row >= 0 && row < active) {
            const float v = ck_q4g_bf16_to_f32(__ldg(down + (int64_t)row * H + h));
            acc = fmaf(v, ck_q4g_load_in(weights, slot, weight_mode), acc);
        }
    }
    const float routed = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(acc));
    const float gate = ck_q4g_sigmoid(ck_q4g_load_in(shared_gate, m, gate_mode));
    const float sh = ck_q4g_bf16_to_f32(__ldg(shared_out + (int64_t)m * H + h));
    const float gated = sh * ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(gate));
    const float sum = routed + ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(gated));
    const float block = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(sum));
    for (int c = 0; c < C; ++c) {
        const int mc = m * C + c;
        const int64_t idx = (int64_t)mc * H + h;
        const float w = 2.0f * ck_q4g_sigmoid(ck_q4g_load_in(inject, mc, inject_mode));
        const float scale = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(w));
        out[idx] = ck_q4g_f32_to_bf16(fmaf(block, scale, ck_q4g_bf16_to_f32(x[idx])));
    }
}

// =========================================================================
// 5. Fused SwiGLU + Group-32 Symmetric INT8 Activation Quantizer
//    One warp per group. The scale includes 1/127 for each INT8 operand.
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4) ck_qwen4_swiglu_quant_g32_i8(
    const void* __restrict__ Gate,
    const void* __restrict__ Up,
    int32_t*    __restrict__ Out_i8,
    float*      __restrict__ Out_sc,
    int M, int I_dim, int in_mode, int fused_gate_up, float scale_factor
) {
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int n_groups = I_dim >> 5;
    const int64_t global_g = ((int64_t)blockIdx.x << 2) + wid;
    const int64_t total_g = (int64_t)M * (int64_t)n_groups;
    if (global_g >= total_g) return;

    const int64_t m = global_g / n_groups;
    const int g = (int)(global_g - m * n_groups);
    const int col = (g << 5) + lane;

    float gv, uv;
    if (fused_gate_up) {
        const int64_t base = m * ((int64_t)I_dim << 1);
        gv = ck_q4g_load_in(Gate, base + col, in_mode);
        uv = ck_q4g_load_in(Gate, base + I_dim + col, in_mode);
    } else {
        const int64_t idx = m * (int64_t)I_dim + col;
        gv = ck_q4g_load_in(Gate, idx, in_mode);
        uv = ck_q4g_load_in(Up, idx, in_mode);
    }
    const float v = ck_q4g_silu(gv) * uv;

    int has_nan = isnan(v) ? 1 : 0;
    float mx = has_nan ? 0.0f : fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (ov > mx) mx = ov;
        has_nan |= __shfl_xor_sync(0xFFFFFFFFu, has_nan, off);
    }

    float sc = 0.0f;
    int kind = 0;
    if (has_nan) {
        sc = __uint_as_float(0x7FC00000u);
        kind = 0;
    } else if (!isfinite(mx)) {
        sc = mx;
        kind = 3;
    } else if (mx > 0.0f) {
        sc = mx * scale_factor;
        kind = 1;
    }

    const int q0 = ck_q4g_quant_i8_safe(v, mx, kind);
    const int q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
    const int q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
    const int q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
    if ((lane & 3) == 0) {
        Out_i8[(global_g << 3) + (lane >> 2)] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) {
        Out_sc[global_g] = sc;
    }
}

// =========================================================================
// 6. Fused GDN Sigmoid-Gated RMSNorm (plain weight, NO +1) + Group-32 INT8 Quant
//    Grid = (M * H_v, 1, 1), Block = (128, 1, 1). D_v must be multiple of 32.
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4) ck_qwen4_gdn_norm_gate_quant_g32_i8(
    const void* __restrict__ CoreOut,
    const void* __restrict__ Z,
    const void* __restrict__ Weight,
    int32_t*    __restrict__ Out_i8,
    float*      __restrict__ Out_sc,
    uint16_t*   __restrict__ Out_bf16,
    int M, int H_v, int D_v, int in_mode, int z_mode, int w_is_f32, float eps
) {
    const int mh = (int)blockIdx.x;
    if (mh >= M * H_v) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_g_head = D_v >> 5;
    __shared__ float sm_red[4];

    const int64_t head_base = (int64_t)mh * (int64_t)D_v;
    float sq = 0.0f;
    float cached_x = 0.0f;
    if (D_v == 128) {
        cached_x = ck_q4g_load_in(CoreOut, head_base + tid, in_mode);
        sq = cached_x * cached_x;
    } else {
        for (int d = tid; d < D_v; d += 128) {
            const float x_d = ck_q4g_load_in(CoreOut, head_base + d, in_mode);
            sq = fmaf(x_d, x_d, sq);
        }
    }
    sq = ck_q4g_warp_sum(sq);
    if (lane == 0) sm_red[wid] = sq;
    __syncthreads();
    const float inv_rms = 1.0f / sqrtf((sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]) / (float)D_v + eps);

    const int64_t g_head_base = (int64_t)mh * (int64_t)n_g_head;
    for (int g = wid; g < n_g_head; g += 4) {
        const int d = (g << 5) + lane;
        const float x_d = (D_v == 128) ? cached_x : ck_q4g_load_in(CoreOut, head_base + d, in_mode);
        const float z_d = ck_q4g_load_in(Z, head_base + d, z_mode);
        const float w_d = w_is_f32
            ? __ldg(reinterpret_cast<const float*>(Weight) + d)
            : ck_q4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(Weight) + d));
        const float v = (x_d * inv_rms * w_d) * ck_q4g_sigmoid(z_d);
        if (Out_bf16 != 0) {
            Out_bf16[head_base + d] = ck_q4g_f32_to_bf16(v);
        }

        int has_nan = isnan(v) ? 1 : 0;
        float mx = has_nan ? 0.0f : fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
            if (ov > mx) mx = ov;
            has_nan |= __shfl_xor_sync(0xFFFFFFFFu, has_nan, off);
        }

        float sc = 0.0f;
        int kind = 0;
        if (has_nan) {
            sc = __uint_as_float(0x7FC00000u);
            kind = 0;
        } else if (!isfinite(mx)) {
            sc = mx;
            kind = 3;
        } else if (mx > 0.0f) {
            sc = mx * (1.0f / 16129.0f);
            kind = 1;
        }

        const int q0 = ck_q4g_quant_i8_safe(v, mx, kind);
        const int q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
        const int q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
        const int q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
        const int64_t global_g = g_head_base + g;
        if ((lane & 3) == 0) {
            Out_i8[(global_g << 3) + (lane >> 2)] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
        if (lane == 0) {
            Out_sc[global_g] = sc;
        }
    }
}

// =========================================================================
// 7. Fused QSA QK-Norm + Partial Split-Half RoPE + KV Cache Update
//    Grid = (H_q + H_kv, M, B), Block = (256, 1, 1). Supports D <= 1024, rot <= 512.
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_qsa_qknorm_rope_kv_bf16(
    const uint16_t* __restrict__ Q_in,
    const uint16_t* __restrict__ K_in,
    const uint16_t* __restrict__ V_in,
    const void*     __restrict__ Q_norm_w,
    const void*     __restrict__ K_norm_w,
    const float*    __restrict__ Rope_cs,
    const void*     __restrict__ Kv_pos_ptr,
    uint16_t*       __restrict__ Xq_out,
    uint16_t*       __restrict__ Gate_out,
    uint16_t*       __restrict__ K_cache,
    uint16_t*       __restrict__ V_cache,
    uint16_t*       __restrict__ Xk_out,
    uint16_t*       __restrict__ Xv_out,
    int H_q, int H_kv, int D, int rotary_dim, int cap, int rope_cap,
    int q_gate_split, int rope_is_table, int qw_is_f32, int kw_is_f32,
    int kv_pos_is_i64, int norm_add_one, float eps
) {
    const int slot = blockIdx.z;
    const int row = blockIdx.y;
    const int input_row = slot * gridDim.y + row;
    Xq_out += slot * gridDim.y * H_q * D;
    if (Xk_out) Xk_out += slot * gridDim.y * H_kv * D;
    if (Xv_out) Xv_out += slot * gridDim.y * H_kv * D;
    if (K_cache) K_cache += (int64_t)slot * H_kv * cap * D;
    if (V_cache) V_cache += (int64_t)slot * H_kv * cap * D;
    Q_in += input_row * H_q * D * (q_gate_split ? 2 : 1);
    K_in += input_row * H_kv * D;
    V_in += input_row * H_kv * D;
    if (Gate_out) Gate_out += input_row * H_q * D;
    const int blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int half_rot = rotary_dim >> 1;

    __shared__ float sm_red[8];
    __shared__ float sm_rot[512];

    int64_t pos = 0;
    if (Kv_pos_ptr != 0) {
        pos = kv_pos_is_i64
            ? reinterpret_cast<const int64_t*>(Kv_pos_ptr)[input_row]
            : (int64_t)reinterpret_cast<const int32_t*>(Kv_pos_ptr)[input_row];
    }
    const float* cs_row = Rope_cs + input_row * rotary_dim;
    if (rope_is_table) {
        const int64_t rpos = (pos < 0) ? 0 : ((pos >= rope_cap) ? (rope_cap - 1) : pos);
        cs_row = Rope_cs + rpos * (int64_t)rotary_dim;
    }

    const int is_q = (blk < H_q) ? 1 : 0;
    const int h = is_q ? blk : (blk - H_q);
    if (!is_q && h >= H_kv) return;

    const uint16_t* src = is_q
        ? (Q_in + (int64_t)h * (q_gate_split ? (2 * D) : D))
        : (K_in + (int64_t)h * D);
    const void* nw = is_q ? Q_norm_w : K_norm_w;
    const int w_is_f32 = is_q ? qw_is_f32 : kw_is_f32;

    if (is_q && q_gate_split && Gate_out != 0) {
        const uint16_t* gate_src = src + D;
        uint16_t* gate_dst = Gate_out + (int64_t)h * D;
        for (int d = tid; d < D; d += 256) {
            gate_dst[d] = __ldg(gate_src + d);
        }
    }

    float sq = 0.0f;
    float cached_x = 0.0f;
    if (D == 256) {
        cached_x = ck_q4g_bf16_to_f32(__ldg(src + tid));
        sq = cached_x * cached_x;
    } else {
        for (int d = tid; d < D; d += 256) {
            const float v = ck_q4g_bf16_to_f32(__ldg(src + d));
            sq = fmaf(v, v, sq);
        }
    }
    sq = ck_q4g_warp_sum(sq);
    if (lane == 0) sm_red[wid] = sq;
    __syncthreads();
    const float tot_sq = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]
                       + sm_red[4] + sm_red[5] + sm_red[6] + sm_red[7];
    const float inv_rms = 1.0f / sqrtf(tot_sq / (float)D + eps);

    uint16_t* dst_primary = 0;
    uint16_t* dst_secondary = 0;
    if (is_q) {
        dst_primary = Xq_out + ((int64_t)h * gridDim.y + row) * D;
    } else {
        if (K_cache != 0 && pos >= 0 && pos < (int64_t)cap) {
            dst_primary = K_cache + ((int64_t)h * cap + pos) * D;
        }
        if (Xk_out != 0) {
            dst_secondary = Xk_out + ((int64_t)h * gridDim.y + row) * D;
        }
    }

    for (int d = tid; d < D; d += 256) {
        const float x_d = (D == 256) ? cached_x : ck_q4g_bf16_to_f32(__ldg(src + d));
        float w_d = w_is_f32
            ? __ldg(reinterpret_cast<const float*>(nw) + d)
            : ck_q4g_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(nw) + d));
        if (norm_add_one) w_d += 1.0f;
        const uint16_t normed_bf = ck_q4g_f32_to_bf16(x_d * inv_rms * w_d);
        if (d < rotary_dim) {
            sm_rot[d] = ck_q4g_bf16_to_f32(normed_bf);
        } else {
            if (dst_primary != 0) dst_primary[d] = normed_bf;
            if (dst_secondary != 0) dst_secondary[d] = normed_bf;
        }
    }
    __syncthreads();

    for (int k = tid; k < half_rot; k += 256) {
        const float c = __ldg(cs_row + k);
        const float s = __ldg(cs_row + half_rot + k);
        const float x0 = sm_rot[k];
        const float x1 = sm_rot[k + half_rot];
        const uint16_t y0 = ck_q4g_f32_to_bf16(fmaf(x0, c, -x1 * s));
        const uint16_t y1 = ck_q4g_f32_to_bf16(fmaf(x0, s, x1 * c));
        if (dst_primary != 0) {
            dst_primary[k] = y0;
            dst_primary[k + half_rot] = y1;
        }
        if (dst_secondary != 0) {
            dst_secondary[k] = y0;
            dst_secondary[k + half_rot] = y1;
        }
    }

    if (!is_q) {
        const uint16_t* v_src = V_in + (int64_t)h * D;
        uint16_t* v_dst1 = (V_cache != 0 && pos >= 0 && pos < (int64_t)cap)
            ? (V_cache + ((int64_t)h * cap + pos) * D)
            : 0;
        uint16_t* v_dst2 = (Xv_out != 0) ? (Xv_out + ((int64_t)h * gridDim.y + row) * D) : 0;
        for (int d = tid; d < D; d += 256) {
            const uint16_t vv = __ldg(v_src + d);
            if (v_dst1 != 0) v_dst1[d] = vv;
            if (v_dst2 != 0) v_dst2[d] = vv;
        }
    }
}

// =========================================================================
// 2b. High-Occupancy Split-K Hyper-Connection Pre-Mix Kernels (sm_75..sm_120)
//     Eliminates redundant GroupedRMSNorm across 130 CTAs and fills high-SM GPUs.
// =========================================================================

// Stage A: Vectorized GroupedRMSNorm (1 CTA per (m, c) stream, 256 threads).
// For H == 2048 (h_u4 == 256), each thread reads X ONCE into a register uint4.
extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_hc_grouped_rmsnorm_v8(
    const uint16_t* __restrict__ X,
    const void*     __restrict__ norm_w,
    uint16_t*       __restrict__ xn_out,
    int C, int H, int w_is_f32, int norm_per_stream, int norm_add_one, float eps
) {
    const int c = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    if (c >= C) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_u4 = H >> 3;
    const int64_t base_u4 = ((int64_t)m * C + c) * h_u4;
    const uint4* x_c = reinterpret_cast<const uint4*>(X) + base_u4;
    uint4* xn_c = reinterpret_cast<uint4*>(xn_out) + base_u4;
    __shared__ float sm_red[8];

    uint4 xv_cached = {0u, 0u, 0u, 0u};
    float sq = 0.0f;
    if (h_u4 == 256) {
        xv_cached = __ldg(x_c + tid);
        sq = ck_q4g_bf16_u4_sq(xv_cached);
    } else {
        for (int u = tid; u < h_u4; u += 256) {
            sq += ck_q4g_bf16_u4_sq(__ldg(x_c + u));
        }
    }
    sq = ck_q4g_warp_sum(sq);
    if (lane == 0) sm_red[wid] = sq;
    __syncthreads();
    const float tot_sq = (sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3])
                       + (sm_red[4] + sm_red[5]) + (sm_red[6] + sm_red[7]);
    const float inv_rms = 1.0f / sqrtf(tot_sq / (float)H + eps);
    const int64_t w_base = norm_per_stream ? ((int64_t)c * (int64_t)H) : 0LL;

    for (int u = tid; u < h_u4; u += 256) {
        const uint4 xv = (h_u4 == 256) ? xv_cached : __ldg(x_c + u);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        if (w_is_f32) {
            const float4* wp = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(norm_w) + w_base + (u << 3)
            );
            const float4 wa = __ldg(wp);
            const float4 wb = __ldg(wp + 1);
            w0 = wa.x; w1 = wa.y; w2 = wa.z; w3 = wa.w;
            w4 = wb.x; w5 = wb.y; w6 = wb.z; w7 = wb.w;
        } else {
            const uint4 wv = __ldg(
                reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(norm_w) + w_base) + u
            );
            w0 = ck_q4g_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu));
            w1 = ck_q4g_bf16_to_f32((uint16_t)(wv.x >> 16));
            w2 = ck_q4g_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu));
            w3 = ck_q4g_bf16_to_f32((uint16_t)(wv.y >> 16));
            w4 = ck_q4g_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu));
            w5 = ck_q4g_bf16_to_f32((uint16_t)(wv.z >> 16));
            w6 = ck_q4g_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu));
            w7 = ck_q4g_bf16_to_f32((uint16_t)(wv.w >> 16));
        }
        if (norm_add_one) {
            w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f;
            w4 += 1.0f; w5 += 1.0f; w6 += 1.0f; w7 += 1.0f;
        }
        uint4 nv;
        const uint16_t n0 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.x & 0xFFFFu)) * inv_rms * w0);
        const uint16_t n1 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.x >> 16)) * inv_rms * w1);
        const uint16_t n2 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.y & 0xFFFFu)) * inv_rms * w2);
        const uint16_t n3 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.y >> 16)) * inv_rms * w3);
        const uint16_t n4 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.z & 0xFFFFu)) * inv_rms * w4);
        const uint16_t n5 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.z >> 16)) * inv_rms * w5);
        const uint16_t n6 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.w & 0xFFFFu)) * inv_rms * w6);
        const uint16_t n7 = ck_q4g_f32_to_bf16(ck_q4g_bf16_to_f32((uint16_t)(xv.w >> 16)) * inv_rms * w7);
        nv.x = (uint32_t)n0 | ((uint32_t)n1 << 16);
        nv.y = (uint32_t)n2 | ((uint32_t)n3 << 16);
        nv.z = (uint32_t)n4 | ((uint32_t)n5 << 16);
        nv.w = (uint32_t)n6 | ((uint32_t)n7 << 16);
        xn_c[u] = nv;
    }
}

// Stage B: High-occupancy 1-row-per-CTA [W_down; W_inject] @ xn + SiLU -> lo_buf + inj_out.
// Grid = (N_out, M, 1), Block = (256, 1, 1) -> 260 CTAs x 256 threads (> 188 SMs, 4 upfront uint4/thread).
// Single launch: eliminates Split-K partials buffer AND separate reduce_silu launch!
extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_hc_down_inject_1row_bf16(
    const uint16_t* __restrict__ xn,
    const uint16_t* __restrict__ W_down,
    const uint16_t* __restrict__ W_inject,
    uint16_t*       __restrict__ lo_out,
    float*          __restrict__ inj_out,
    int C, int H, int R, int has_inject,
    unsigned long long ring_ptr
) {
    const int row = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int n_out = has_inject ? (R + C) : R;
    if (row >= n_out) return;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ch_u4 = (C * H) >> 3;
    const float inv_c = 1.0f / (float)C;

    const uint4* xn_m = reinterpret_cast<const uint4*>(xn) + (int64_t)m * ch_u4;
    const uint4* w_row = (row < R)
        ? (reinterpret_cast<const uint4*>(W_down) + (int64_t)row * ch_u4)
        : ((W_inject != 0)
            ? (reinterpret_cast<const uint4*>(W_inject) + (int64_t)(row - R) * ch_u4)
            : (reinterpret_cast<const uint4*>(W_down) + (int64_t)row * ch_u4));

    float acc = 0.0f;
    if (ch_u4 == 1024) {
        // Exact Qwen4 C=4, H=2048 fast path: all 4 uint4 loads issued upfront (4x MLP).
        const uint4 w0 = __ldg(w_row + tid);
        const uint4 w1 = __ldg(w_row + tid + 256);
        const uint4 w2 = __ldg(w_row + tid + 512);
        const uint4 w3 = __ldg(w_row + tid + 768);
        const uint4 x0 = __ldg(xn_m + tid);
        const uint4 x1 = __ldg(xn_m + tid + 256);
        const uint4 x2 = __ldg(xn_m + tid + 512);
        const uint4 x3 = __ldg(xn_m + tid + 768);
        acc += ck_q4g_bf16_u4_dot(w0, x0);
        acc += ck_q4g_bf16_u4_dot(w1, x1);
        acc += ck_q4g_bf16_u4_dot(w2, x2);
        acc += ck_q4g_bf16_u4_dot(w3, x3);
    } else {
        #pragma unroll 1
        for (int u = tid; u < ch_u4; u += 256) {
            acc += ck_q4g_bf16_u4_dot(__ldg(w_row + u), __ldg(xn_m + u));
        }
    }

    __shared__ float sm_red[8];
    acc = ck_q4g_warp_sum(acc);
    if (lane == 0) sm_red[wid] = acc;
    __syncthreads();

    if (wid == 0 && lane == 0) {
        const float tot = ((sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3])
                         + (sm_red[4] + sm_red[5]) + (sm_red[6] + sm_red[7])) * inv_c;
        if (row < R) {
            lo_out[(int64_t)m * R + row] = ck_q4g_f32_to_bf16(ck_q4g_silu(tot));
        } else if (inj_out != 0) {
            inj_out[(int64_t)m * C + (row - R)] = tot;
        }
        if (m == 0) {
            ck_prefetch_ring_consume(
                ring_ptr, (unsigned long long)C * (unsigned long long)H * 2ull);
        }
    }
}

// Stage C2: High-occupancy W_up @ lo + sigmoid + stream mix reading 512 B lo_buf from L1.
// Grid = ((H + 1) / 2, M, 1), Block = (64, 1, 1) -> 1024 CTAs for H=2048.
// Issues all 4 stream uint4 loads upfront when C == 4 for 4x memory-level parallelism.
extern "C" __global__ void __launch_bounds__(64, 8) ck_qwen4_hc_up_gate_mix_v4(
    const uint16_t* __restrict__ xn,
    const uint16_t* __restrict__ lo,
    const uint16_t* __restrict__ W_up,
    uint16_t*       __restrict__ mixed_out,
    int C, int H, int R,
    unsigned long long ring_ptr
) {
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int h0 = (int)blockIdx.x << 1;
    const int h = h0 + wid;
    const int m = (int)blockIdx.y;
    if (h < H) {
        const float inv_c = 1.0f / (float)C;

        const int r_u4 = R >> 3;
        const uint4* lo_u4 = reinterpret_cast<const uint4*>(lo + (int64_t)m * R);
        uint4 lo_v = {0u, 0u, 0u, 0u};
        if (lane < r_u4) {
            lo_v = __ldg(lo_u4 + lane);
        }
        const float l0 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.x & 0xFFFFu));
        const float l1 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.x >> 16));
        const float l2 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.y & 0xFFFFu));
        const float l3 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.y >> 16));
        const float l4 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.z & 0xFFFFu));
        const float l5 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.z >> 16));
        const float l6 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.w & 0xFFFFu));
        const float l7 = ck_q4g_bf16_to_f32((uint16_t)(lo_v.w >> 16));

        const uint4* w_base = reinterpret_cast<const uint4*>(W_up);
        if (C == 4) {
            uint4 wv0 = {0u, 0u, 0u, 0u}, wv1 = {0u, 0u, 0u, 0u};
            uint4 wv2 = {0u, 0u, 0u, 0u}, wv3 = {0u, 0u, 0u, 0u};
            if (lane < r_u4) {
                wv0 = __ldg(w_base + (int64_t)(0 * H + h) * r_u4 + lane);
                wv1 = __ldg(w_base + (int64_t)(1 * H + h) * r_u4 + lane);
                wv2 = __ldg(w_base + (int64_t)(2 * H + h) * r_u4 + lane);
                wv3 = __ldg(w_base + (int64_t)(3 * H + h) * r_u4 + lane);
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (lane < r_u4) {
                d0 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv0.x & 0xFFFFu)), l0, d0);
                d0 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv0.x >> 16)), l1, d0);
                d0 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv0.y & 0xFFFFu)), l2, d0);
                d0 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv0.y >> 16)), l3, d0);
                d0 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv0.z & 0xFFFFu)), l4, d0);
                d0 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv0.z >> 16)), l5, d0);
                d0 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv0.w & 0xFFFFu)), l6, d0);
                d0 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv0.w >> 16)), l7, d0);

                d1 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv1.x & 0xFFFFu)), l0, d1);
                d1 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv1.x >> 16)), l1, d1);
                d1 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv1.y & 0xFFFFu)), l2, d1);
                d1 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv1.y >> 16)), l3, d1);
                d1 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv1.z & 0xFFFFu)), l4, d1);
                d1 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv1.z >> 16)), l5, d1);
                d1 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv1.w & 0xFFFFu)), l6, d1);
                d1 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv1.w >> 16)), l7, d1);

                d2 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv2.x & 0xFFFFu)), l0, d2);
                d2 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv2.x >> 16)), l1, d2);
                d2 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv2.y & 0xFFFFu)), l2, d2);
                d2 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv2.y >> 16)), l3, d2);
                d2 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv2.z & 0xFFFFu)), l4, d2);
                d2 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv2.z >> 16)), l5, d2);
                d2 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv2.w & 0xFFFFu)), l6, d2);
                d2 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv2.w >> 16)), l7, d2);

                d3 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv3.x & 0xFFFFu)), l0, d3);
                d3 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv3.x >> 16)), l1, d3);
                d3 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv3.y & 0xFFFFu)), l2, d3);
                d3 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv3.y >> 16)), l3, d3);
                d3 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv3.z & 0xFFFFu)), l4, d3);
                d3 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv3.z >> 16)), l5, d3);
                d3 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv3.w & 0xFFFFu)), l6, d3);
                d3 = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv3.w >> 16)), l7, d3);
            }
            d0 = ck_q4g_warp_sum(d0);
            d1 = ck_q4g_warp_sum(d1);
            d2 = ck_q4g_warp_sum(d2);
            d3 = ck_q4g_warp_sum(d3);
            if (lane == 0) {
                const int64_t xbase = (int64_t)m * 4LL * H + h;
                const float x0 = ck_q4g_bf16_to_f32(__ldg(xn + xbase + 0LL * H));
                const float x1 = ck_q4g_bf16_to_f32(__ldg(xn + xbase + 1LL * H));
                const float x2 = ck_q4g_bf16_to_f32(__ldg(xn + xbase + 2LL * H));
                const float x3 = ck_q4g_bf16_to_f32(__ldg(xn + xbase + 3LL * H));
                float mix_acc = x0 * ck_q4g_sigmoid(ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(d0)));
                mix_acc = fmaf(x1, ck_q4g_sigmoid(ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(d1))), mix_acc);
                mix_acc = fmaf(x2, ck_q4g_sigmoid(ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(d2))), mix_acc);
                mix_acc = fmaf(x3, ck_q4g_sigmoid(ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(d3))), mix_acc);
                mixed_out[(int64_t)m * H + h] = ck_q4g_f32_to_bf16(mix_acc * 0.25f);
            }
        } else {
            float mix_acc = 0.0f;
            for (int c = 0; c < C; ++c) {
                const int64_t row = (int64_t)c * H + h;
                float dot = 0.0f;
                if (lane < r_u4) {
                    const uint4 wv = __ldg(w_base + row * r_u4 + lane);
                    dot = ck_q4g_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)) * l0;
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.x >> 16)), l1, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)), l2, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.y >> 16)), l3, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)), l4, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.z >> 16)), l5, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)), l6, dot);
                    dot = fmaf(ck_q4g_bf16_to_f32((uint16_t)(wv.w >> 16)), l7, dot);
                }
                dot = ck_q4g_warp_sum(dot);
                if (lane == 0) {
                    const float g_bf = ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(dot));
                    const float xnv = ck_q4g_bf16_to_f32(__ldg(xn + ((int64_t)m * C + c) * H + h));
                    mix_acc = fmaf(xnv, ck_q4g_sigmoid(g_bf), mix_acc);
                }
            }
            if (lane == 0) {
                mixed_out[(int64_t)m * H + h] = ck_q4g_f32_to_bf16(mix_acc * inv_c);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && m == 0) {
        const int rem = H - h0;
        const int h_in_block = (rem < 2) ? rem : 2;
        if (h_in_block > 0) {
            ck_prefetch_ring_consume(
                ring_ptr, (unsigned long long)h_in_block * (unsigned long long)C * (unsigned long long)R * 2ull);
        }
    }
}

// =========================================================================
// 2c. 2-Launch Split-by-Stream Fused Norm + Down/Inject & Half-Warp Up-Gate-Mix
//     Specialized for C == 4, H == 2048 (h_u4 == 256), R <= 256, R % 8 == 0, 1 <= M <= 16.
//     Eliminates the separate GroupedRMSNorm launch (520 CTAs across high-SM GPUs)
//     and guarantees 0 B spills + bitwise M=1 == M=2..16 invariance.
// =========================================================================

extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_hc_norm_down_splitc_2r_m1(
    const uint16_t* __restrict__ X,
    const void*     __restrict__ norm_w,
    const uint16_t* __restrict__ W_down,
    const uint16_t* __restrict__ W_inject,
    uint16_t*       __restrict__ xn_out,
    float*          __restrict__ partials,
    int C, int H, int R, int has_inject,
    int w_is_f32, int norm_per_stream, int norm_add_one, float eps,
    unsigned long long ring_ptr
) {
    const int row0 = (int)blockIdx.x * 2;
    const int row1 = row0 + 1;
    const int n_out = has_inject ? (R + C) : R;
    if (row0 >= n_out) return;
    const int c = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_u4 = H >> 3;
    const int ch_u4 = C * h_u4;

    const uint4* w0_p = (row0 < R)
        ? (reinterpret_cast<const uint4*>(W_down) + (int64_t)row0 * ch_u4 + (int64_t)c * h_u4)
        : ((W_inject != 0)
            ? (reinterpret_cast<const uint4*>(W_inject) + (int64_t)(row0 - R) * ch_u4 + (int64_t)c * h_u4)
            : (reinterpret_cast<const uint4*>(W_down) + (int64_t)row0 * ch_u4 + (int64_t)c * h_u4));
    const uint4* w1_p = (row1 < R)
        ? (reinterpret_cast<const uint4*>(W_down) + (int64_t)row1 * ch_u4 + (int64_t)c * h_u4)
        : ((W_inject != 0)
            ? (reinterpret_cast<const uint4*>(W_inject) + (int64_t)(row1 - R) * ch_u4 + (int64_t)c * h_u4)
            : (reinterpret_cast<const uint4*>(W_down) + (int64_t)row1 * ch_u4 + (int64_t)c * h_u4));

    const int64_t base_u4 = (int64_t)c * h_u4;
    const int64_t w_base = norm_per_stream ? ((int64_t)c * (int64_t)H) : 0LL;

    // Issue W_down, X, and BF16 norm_w loads upfront to overlap DRAM weight fetch with RMSNorm.
    const uint4 w0v = __ldg(w0_p + tid);
    const uint4 w1v = (row1 < n_out) ? __ldg(w1_p + tid) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X) + base_u4 + tid);
    const uint4 nwv = (!w_is_f32)
        ? __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(norm_w) + w_base) + tid)
        : make_uint4(0u, 0u, 0u, 0u);

    __shared__ float sm_red[16];
    float sq = ck_q4g_warp_sum(ck_q4g_bf16_u4_sq(xv));
    if (lane == 0) sm_red[wid] = sq;
    __syncthreads();
    const float tot_sq = (sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3])
                       + (sm_red[4] + sm_red[5]) + (sm_red[6] + sm_red[7]);
    const float inv_rms = 1.0f / sqrtf(tot_sq / (float)H + eps);
    uint4 xnv;
    if (!w_is_f32) {
        float w0 = ck_q4g_bf16_lo(nwv.x), w1 = ck_q4g_bf16_hi(nwv.x);
        float w2 = ck_q4g_bf16_lo(nwv.y), w3 = ck_q4g_bf16_hi(nwv.y);
        float w4 = ck_q4g_bf16_lo(nwv.z), w5 = ck_q4g_bf16_hi(nwv.z);
        float w6 = ck_q4g_bf16_lo(nwv.w), w7 = ck_q4g_bf16_hi(nwv.w);
        if (norm_add_one) {
            w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f;
            w4 += 1.0f; w5 += 1.0f; w6 += 1.0f; w7 += 1.0f;
        }
        const uint16_t n0 = ck_q4g_f32_to_bf16(ck_q4g_bf16_lo(xv.x) * inv_rms * w0);
        const uint16_t n1 = ck_q4g_f32_to_bf16(ck_q4g_bf16_hi(xv.x) * inv_rms * w1);
        const uint16_t n2 = ck_q4g_f32_to_bf16(ck_q4g_bf16_lo(xv.y) * inv_rms * w2);
        const uint16_t n3 = ck_q4g_f32_to_bf16(ck_q4g_bf16_hi(xv.y) * inv_rms * w3);
        const uint16_t n4 = ck_q4g_f32_to_bf16(ck_q4g_bf16_lo(xv.z) * inv_rms * w4);
        const uint16_t n5 = ck_q4g_f32_to_bf16(ck_q4g_bf16_hi(xv.z) * inv_rms * w5);
        const uint16_t n6 = ck_q4g_f32_to_bf16(ck_q4g_bf16_lo(xv.w) * inv_rms * w6);
        const uint16_t n7 = ck_q4g_f32_to_bf16(ck_q4g_bf16_hi(xv.w) * inv_rms * w7);
        xnv.x = (uint32_t)n0 | ((uint32_t)n1 << 16);
        xnv.y = (uint32_t)n2 | ((uint32_t)n3 << 16);
        xnv.z = (uint32_t)n4 | ((uint32_t)n5 << 16);
        xnv.w = (uint32_t)n6 | ((uint32_t)n7 << 16);
    } else {
        xnv = ck_q4g_norm_u4(xv, norm_w, w_base, tid, inv_rms, 1, norm_add_one);
    }
    if (row0 == 0) {
        reinterpret_cast<uint4*>(xn_out)[base_u4 + tid] = xnv;
    }

    float a0 = ck_q4g_warp_sum(ck_q4g_bf16_u4_dot(w0v, xnv));
    float a1 = ck_q4g_warp_sum(ck_q4g_bf16_u4_dot(w1v, xnv));
    if (lane == 0) {
        sm_red[wid] = a0;
        sm_red[8 + wid] = a1;
    }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        partials[(int64_t)row0 * C + c] =
            (sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3])
          + (sm_red[4] + sm_red[5]) + (sm_red[6] + sm_red[7]);
        if (row1 < n_out) {
            partials[(int64_t)row1 * C + c] =
                (sm_red[8] + sm_red[9]) + (sm_red[10] + sm_red[11])
              + (sm_red[12] + sm_red[13]) + (sm_red[14] + sm_red[15]);
        }
        const int rows_in_block = (row1 < n_out) ? 2 : 1;
        ck_prefetch_ring_consume(
            ring_ptr, (unsigned long long)rows_in_block * (unsigned long long)H * 2ull);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_hc_norm_down_splitc_2r_smallm(
    const uint16_t* __restrict__ X,
    const void*     __restrict__ norm_w,
    const uint16_t* __restrict__ W_down,
    const uint16_t* __restrict__ W_inject,
    uint16_t*       __restrict__ xn_out,
    float*          __restrict__ partials,
    int M, int C, int H, int R, int has_inject,
    int w_is_f32, int norm_per_stream, int norm_add_one, float eps,
    unsigned long long ring_ptr
) {
    const int row0 = (int)blockIdx.x * 2;
    const int row1 = row0 + 1;
    const int n_out = has_inject ? (R + C) : R;
    if (row0 >= n_out) return;
    const int c = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_u4 = H >> 3;
    const int ch_u4 = C * h_u4;

    const uint4* w0_p = (row0 < R)
        ? (reinterpret_cast<const uint4*>(W_down) + (int64_t)row0 * ch_u4 + (int64_t)c * h_u4)
        : ((W_inject != 0)
            ? (reinterpret_cast<const uint4*>(W_inject) + (int64_t)(row0 - R) * ch_u4 + (int64_t)c * h_u4)
            : (reinterpret_cast<const uint4*>(W_down) + (int64_t)row0 * ch_u4 + (int64_t)c * h_u4));
    const uint4* w1_p = (row1 < R)
        ? (reinterpret_cast<const uint4*>(W_down) + (int64_t)row1 * ch_u4 + (int64_t)c * h_u4)
        : ((W_inject != 0)
            ? (reinterpret_cast<const uint4*>(W_inject) + (int64_t)(row1 - R) * ch_u4 + (int64_t)c * h_u4)
            : (reinterpret_cast<const uint4*>(W_down) + (int64_t)row1 * ch_u4 + (int64_t)c * h_u4));

    const uint4 w0v = __ldg(w0_p + tid);
    const uint4 w1v = (row1 < n_out) ? __ldg(w1_p + tid) : make_uint4(0u, 0u, 0u, 0u);
    const int64_t w_base = norm_per_stream ? ((int64_t)c * (int64_t)H) : 0LL;

    __shared__ float sm_sq[16][8];
    __shared__ float sm_dot[32][8];

    #pragma unroll 1
    for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X) + ((int64_t)m * C + c) * h_u4 + tid);
        float sq = ck_q4g_warp_sum(ck_q4g_bf16_u4_sq(xv));
        if (lane == 0) sm_sq[m][wid] = sq;
    }
    __syncthreads();

    const int write_xn = (row0 == 0) ? 1 : 0;
    #pragma unroll 1
    for (int m = 0; m < M; ++m) {
        const float tot_sq = (sm_sq[m][0] + sm_sq[m][1]) + (sm_sq[m][2] + sm_sq[m][3])
                           + (sm_sq[m][4] + sm_sq[m][5]) + (sm_sq[m][6] + sm_sq[m][7]);
        const float inv_rms = 1.0f / sqrtf(tot_sq / (float)H + eps);
        const int64_t base_u4 = ((int64_t)m * C + c) * h_u4;
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X) + base_u4 + tid);
        const uint4 xnv = ck_q4g_norm_u4(xv, norm_w, w_base, tid, inv_rms, w_is_f32, norm_add_one);
        if (write_xn) {
            reinterpret_cast<uint4*>(xn_out)[base_u4 + tid] = xnv;
        }
        float a0 = ck_q4g_warp_sum(ck_q4g_bf16_u4_dot(w0v, xnv));
        float a1 = ck_q4g_warp_sum(ck_q4g_bf16_u4_dot(w1v, xnv));
        if (lane == 0) {
            sm_dot[2 * m + 0][wid] = a0;
            sm_dot[2 * m + 1][wid] = a1;
        }
    }
    __syncthreads();

    if (tid < M * 2) {
        const int m = tid >> 1;
        const int r_out = row0 + (tid & 1);
        if (r_out < n_out) {
            const float tot = (sm_dot[tid][0] + sm_dot[tid][1]) + (sm_dot[tid][2] + sm_dot[tid][3])
                            + (sm_dot[tid][4] + sm_dot[tid][5]) + (sm_dot[tid][6] + sm_dot[tid][7]);
            partials[((int64_t)m * n_out + r_out) * C + c] = tot;
        }
    }
    if (tid == 0) {
        const int rows_in_block = (row1 < n_out) ? 2 : 1;
        ck_prefetch_ring_consume(
            ring_ptr, (unsigned long long)rows_in_block * (unsigned long long)H * 2ull);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_hc_up_gate_mix_splitc_m1(
    const uint16_t* __restrict__ xn,
    const float*    __restrict__ partials,
    const uint16_t* __restrict__ W_up,
    uint16_t*       __restrict__ mixed_out,
    float*          __restrict__ inj_out,
    int H, int R, int N_out,
    unsigned long long ring_ptr
) {
    const int tid = (int)threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int lh = hw >> 2;
    const int c_idx = hw & 3;
    const int h = ((int)blockIdx.x << 2) + lh;
    const int r_u4 = R >> 3;

    const uint4* w_row = reinterpret_cast<const uint4*>(W_up) + (int64_t)(c_idx * H + h) * r_u4;
    const uint4 wa = (h < H && hlane < r_u4) ? __ldg(w_row + hlane) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wb = (h < H && (hlane + 16) < r_u4) ? __ldg(w_row + hlane + 16) : make_uint4(0u, 0u, 0u, 0u);

    __shared__ uint16_t sm_lo[256];
    __shared__ float sm_mix[4][4];
    if (tid < R) {
        const float4 p = __ldg(reinterpret_cast<const float4*>(partials + (int64_t)tid * 4));
        sm_lo[tid] = ck_q4g_f32_to_bf16(ck_q4g_silu(((p.x + p.y) + (p.z + p.w)) * 0.25f));
    }
    if (blockIdx.x == 0 && tid < 4 && inj_out != 0) {
        const float4 p = __ldg(reinterpret_cast<const float4*>(partials + (int64_t)(R + tid) * 4));
        inj_out[tid] = ((p.x + p.y) + (p.z + p.w)) * 0.25f;
    }
    __syncthreads();

    float d = 0.0f;
    if (h < H) {
        const uint4* lo_u4 = reinterpret_cast<const uint4*>(sm_lo);
        if (hlane < r_u4) d = ck_q4g_bf16_u4_dot(wa, lo_u4[hlane]);
        if (hlane + 16 < r_u4) d += ck_q4g_bf16_u4_dot(wb, lo_u4[hlane + 16]);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
    if (hlane == 0 && h < H) {
        const float xnv = ck_q4g_bf16_to_f32(__ldg(xn + (int64_t)c_idx * H + h));
        sm_mix[lh][c_idx] = xnv * ck_q4g_sigmoid(ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(d)));
    }
    __syncthreads();
    if (tid < 4) {
        const int h_out = ((int)blockIdx.x << 2) + tid;
        if (h_out < H) {
            const float tot = (sm_mix[tid][0] + sm_mix[tid][1]) + (sm_mix[tid][2] + sm_mix[tid][3]);
            mixed_out[h_out] = ck_q4g_f32_to_bf16(tot * 0.25f);
        }
    }
    if (tid == 0) {
        const int h0 = (int)blockIdx.x << 2;
        const int rem = H - h0;
        const int h_in_block = (rem < 4) ? rem : 4;
        if (h_in_block > 0) {
            ck_prefetch_ring_consume(
                ring_ptr, 4ull * (unsigned long long)h_in_block * (unsigned long long)R * 2ull);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_hc_up_gate_mix_splitc_smallm(
    const uint16_t* __restrict__ xn,
    const float*    __restrict__ partials,
    const uint16_t* __restrict__ W_up,
    uint16_t*       __restrict__ mixed_out,
    float*          __restrict__ inj_out,
    int M, int H, int R, int N_out,
    unsigned long long ring_ptr
) {
    const int tid = (int)threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int lh = hw >> 2;
    const int c_idx = hw & 3;
    const int h = ((int)blockIdx.x << 2) + lh;
    const int r_u4 = R >> 3;

    const uint4* w_row = reinterpret_cast<const uint4*>(W_up) + (int64_t)(c_idx * H + h) * r_u4;
    const uint4 wa = (h < H && hlane < r_u4) ? __ldg(w_row + hlane) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wb = (h < H && (hlane + 16) < r_u4) ? __ldg(w_row + hlane + 16) : make_uint4(0u, 0u, 0u, 0u);

    __shared__ uint16_t sm_lo[16][256];
    __shared__ float sm_mix[16][4][4];
    #pragma unroll 1
    for (int m = 0; m < M; ++m) {
        if (tid < R) {
            const float4 p = __ldg(reinterpret_cast<const float4*>(partials + ((int64_t)m * N_out + tid) * 4));
            sm_lo[m][tid] = ck_q4g_f32_to_bf16(ck_q4g_silu(((p.x + p.y) + (p.z + p.w)) * 0.25f));
        }
        if (blockIdx.x == 0 && tid < 4 && inj_out != 0) {
            const float4 p = __ldg(reinterpret_cast<const float4*>(partials + ((int64_t)m * N_out + (R + tid)) * 4));
            inj_out[(int64_t)m * 4 + tid] = ((p.x + p.y) + (p.z + p.w)) * 0.25f;
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int m = 0; m < M; ++m) {
        float d = 0.0f;
        if (h < H) {
            const uint4* lo_u4 = reinterpret_cast<const uint4*>(sm_lo[m]);
            if (hlane < r_u4) d = ck_q4g_bf16_u4_dot(wa, lo_u4[hlane]);
            if (hlane + 16 < r_u4) d += ck_q4g_bf16_u4_dot(wb, lo_u4[hlane + 16]);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
        if (hlane == 0 && h < H) {
            const float xnv = ck_q4g_bf16_to_f32(__ldg(xn + ((int64_t)m * 4 + c_idx) * H + h));
            sm_mix[m][lh][c_idx] = xnv * ck_q4g_sigmoid(ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(d)));
        }
    }
    __syncthreads();

    if (tid < M * 4) {
        const int m = tid >> 2;
        const int h_local = tid & 3;
        const int h_out = ((int)blockIdx.x << 2) + h_local;
        if (h_out < H) {
            const float tot = (sm_mix[m][h_local][0] + sm_mix[m][h_local][1])
                            + (sm_mix[m][h_local][2] + sm_mix[m][h_local][3]);
            mixed_out[(int64_t)m * H + h_out] = ck_q4g_f32_to_bf16(tot * 0.25f);
        }
    }
    if (tid == 0) {
        const int h0 = (int)blockIdx.x << 2;
        const int rem = H - h0;
        const int h_in_block = (rem < 4) ? rem : 4;
        if (h_in_block > 0) {
            ck_prefetch_ring_consume(
                ring_ptr, 4ull * (unsigned long long)h_in_block * (unsigned long long)R * 2ull);
        }
    }
}

// =========================================================================
// 8. Fused Sigmoid-Gated Multiply + Group-32 INT8 Quantizer (QSA o_proj prep)
//    v = bf16(X) * bf16(sigmoid(Gate.float())), then quantize per-group-32 INT8.
//    1 warp = 1 group of 32 elements. Grid = ((total_g + 3) / 4, 1, 1), Block = (128, 1, 1).
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 8) ck_qwen4_sigmoid_mul_quant_g32_i8(
    const void* __restrict__ X,
    const void* __restrict__ Gate,
    int32_t*    __restrict__ Out_i8,
    float*      __restrict__ Out_sc,
    int M, int K, int x_mode, int g_mode
) {
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int n_groups = K >> 5;
    const int64_t global_g = ((int64_t)blockIdx.x << 2) + wid;
    const int64_t total_g = (int64_t)M * (int64_t)n_groups;
    if (global_g >= total_g) return;

    const int64_t elem_idx = (global_g << 5) + lane;
    const float xv = ck_q4g_load_in(X, elem_idx, x_mode);
    const float gv = ck_q4g_load_in(Gate, elem_idx, g_mode);
    const float sg = ck_q4g_sigmoid(gv);
    const float sg_cast = (x_mode == 1) ? ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(sg)) : sg;
    const float prod = xv * sg_cast;
    const float v = (x_mode == 1) ? ck_q4g_bf16_to_f32(ck_q4g_f32_to_bf16(prod)) : prod;

    int has_nan = isnan(v) ? 1 : 0;
    float mx = has_nan ? 0.0f : fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (ov > mx) mx = ov;
        has_nan |= __shfl_xor_sync(0xFFFFFFFFu, has_nan, off);
    }

    float sc = 0.0f;
    int kind = 0;
    if (has_nan) {
        sc = __uint_as_float(0x7FC00000u);
        kind = 0;
    } else if (!isfinite(mx)) {
        sc = mx;
        kind = 3;
    } else if (mx > 0.0f) {
        sc = mx * (1.0f / 16129.0f);
        kind = 1;
    }

    const int q0 = ck_q4g_quant_i8_safe(v, mx, kind);
    const int q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
    const int q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
    const int q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
    if ((lane & 3) == 0) {
        Out_i8[(global_g << 3) + (lane >> 2)] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) {
        Out_sc[global_g] = sc;
    }
}

// =========================================================================
// 11. Batch-Invariant Small-M BF16 Linear (1 <= M <= 16, K % 8 == 0)
//     1 warp per output row and row tile reading W[row, :] as uint4 (8 BF16/lane).
//     Explicit scalar accumulators a0..a4 guarantee 0 B spills and exact
//     bitwise M=1 == M=2..16 invariance (eliminating cuBLAS GEMV vs WMMA drift).
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 8) ck_qwen4_bf16_linear_smallm(
    const uint16_t* __restrict__ X,   // [M, K] bf16
    const uint16_t* __restrict__ W,   // [N, K] bf16
    uint16_t*       __restrict__ Y,   // [M, N] bf16
    int M, int N, int K,
    unsigned long long ring_ptr
) {
    const int warps_per_cta = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row0 = (int)blockIdx.x * warps_per_cta;
    const int row = row0 + wid;

    if (row < N) {
        const int k_u4 = K >> 3;
        const uint4* w_row = reinterpret_cast<const uint4*>(W) + (int64_t)row * k_u4;
        const uint4* xb = reinterpret_cast<const uint4*>(X);

        const int first = blockIdx.y * M / gridDim.y;
        const int end = (blockIdx.y + 1) * M / gridDim.y;
        xb += (int64_t)first * k_u4;
        Y += (int64_t)first * N;
        const int m_tile = end - first;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
        #pragma unroll 1
        for (int u = lane; u < k_u4; u += 32) {
            const uint4 wv = __ldg(w_row + u);
            a0 += ck_q4g_bf16_u4_dot(wv, __ldg(xb + u));
            if (m_tile > 1) a1 += ck_q4g_bf16_u4_dot(wv, __ldg(xb + (int64_t)k_u4 + u));
            if (m_tile > 2) a2 += ck_q4g_bf16_u4_dot(wv, __ldg(xb + (int64_t)2 * k_u4 + u));
            if (m_tile > 3) a3 += ck_q4g_bf16_u4_dot(wv, __ldg(xb + (int64_t)3 * k_u4 + u));
            if (m_tile > 4) a4 += ck_q4g_bf16_u4_dot(wv, __ldg(xb + (int64_t)4 * k_u4 + u));
        }
        const float t0 = ck_q4g_warp_sum(a0);
        if (lane == 0) Y[(int64_t)row] = ck_q4g_f32_to_bf16(t0);
        if (m_tile > 1) {
            const float t1 = ck_q4g_warp_sum(a1);
            if (lane == 0) Y[(int64_t)N + row] = ck_q4g_f32_to_bf16(t1);
        }
        if (m_tile > 2) {
            const float t2 = ck_q4g_warp_sum(a2);
            if (lane == 0) Y[(int64_t)2 * N + row] = ck_q4g_f32_to_bf16(t2);
        }
        if (m_tile > 3) {
            const float t3 = ck_q4g_warp_sum(a3);
            if (lane == 0) Y[(int64_t)3 * N + row] = ck_q4g_f32_to_bf16(t3);
        }
        if (m_tile > 4) {
            const float t4 = ck_q4g_warp_sum(a4);
            if (lane == 0) Y[(int64_t)4 * N + row] = ck_q4g_f32_to_bf16(t4);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.y == 0) {
        const int rem = N - row0;
        const int rows_in_block = (rem < warps_per_cta) ? rem : warps_per_cta;
        if (rows_in_block > 0) {
            ck_prefetch_ring_consume(
                ring_ptr, (unsigned long long)rows_in_block * (unsigned long long)K * 2ull);
        }
    }
}

// 1-row-per-CTA high-occupancy variant for small N (N <= 1024, e.g. router gate [256, 2048],
// in_proj_ba [64, 2048], index_qk_proj [640, 2048]): 256 threads/CTA reads 2048 BF16 elements
// in a single coalesced uint4 load per thread. 0 B spills, exact bitwise M=1 == M=2..16.
extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_bf16_linear_smallm_1row(
    const uint16_t* __restrict__ X,   // [M, K] bf16
    const uint16_t* __restrict__ W,   // [N, K] bf16
    uint16_t*       __restrict__ Y,   // [M, N] bf16
    int M, int N, int K,
    unsigned long long ring_ptr
) {
    const int row = (int)blockIdx.x;
    if (row >= N) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int k_u4 = K >> 3;

    const uint4* w_row = reinterpret_cast<const uint4*>(W) + (int64_t)row * k_u4;
    const uint4* xb = reinterpret_cast<const uint4*>(X);

    const int first = blockIdx.y * M / gridDim.y;
    const int end = (blockIdx.y + 1) * M / gridDim.y;
    xb += (int64_t)first * k_u4;
    Y += (int64_t)first * N;
    M = end - first;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    #pragma unroll 1
    for (int u = tid; u < k_u4; u += 256) {
        const uint4 wv = __ldg(w_row + u);
        a0 += ck_q4g_bf16_u4_dot(wv, __ldg(xb + u));
        if (M > 1) a1 += ck_q4g_bf16_u4_dot(wv, __ldg(xb + (int64_t)k_u4 + u));
        if (M > 2) a2 += ck_q4g_bf16_u4_dot(wv, __ldg(xb + (int64_t)2 * k_u4 + u));
        if (M > 3) a3 += ck_q4g_bf16_u4_dot(wv, __ldg(xb + (int64_t)3 * k_u4 + u));
        if (M > 4) a4 += ck_q4g_bf16_u4_dot(wv, __ldg(xb + (int64_t)4 * k_u4 + u));
    }
    __shared__ float sm[5][8];
    a0 = ck_q4g_warp_sum(a0);
    if (lane == 0) sm[0][wid] = a0;
    if (M > 1) {
        a1 = ck_q4g_warp_sum(a1);
        if (lane == 0) sm[1][wid] = a1;
    }
    if (M > 2) {
        a2 = ck_q4g_warp_sum(a2);
        if (lane == 0) sm[2][wid] = a2;
    }
    if (M > 3) {
        a3 = ck_q4g_warp_sum(a3);
        if (lane == 0) sm[3][wid] = a3;
    }
    if (M > 4) {
        a4 = ck_q4g_warp_sum(a4);
        if (lane == 0) sm[4][wid] = a4;
    }
    __syncthreads();
    if (tid < M) {
        const float tot = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3])
                        + (sm[tid][4] + sm[tid][5]) + (sm[tid][6] + sm[tid][7]);
        Y[(int64_t)tid * N + row] = ck_q4g_f32_to_bf16(tot);
    }
    if (tid == 0 && blockIdx.y == 0) {
        ck_prefetch_ring_consume(ring_ptr, (unsigned long long)K * 2ull);
    }
}

// Gather the packed group and its scale together after routing.
extern "C" __global__ void __launch_bounds__(128) ck_qwen4_moe_gather_k128(
    const int* x, const float* scales, const int* tokens, int* y, float* out_sc,
    int groups, int rows
) {
    const int g = blockIdx.x * 4 + threadIdx.x / 32;
    const int row = g / groups;
    const int lane = threadIdx.x & 31;
    if (row >= rows * 8) return;
    const int src = tokens[row];
    const bool valid = (unsigned)src < (unsigned)rows;
    const int idx = valid ? src * groups + g % groups : 0;
    y[g * 32 + lane] = valid ? x[idx * 32 + lane] : 0;
    if (!lane) out_sc[g] = valid ? scales[idx] : 0.0f;
}
"""

QWEN4_DECODE_GLUE_KERNELS = (
    "ck_qwen4_moe_gather_k128",
    "ck_qwen4_qsa_indexer_update_step_bf16",
    "ck_qwen4_hc_norm_down_inject_smem",
    "ck_qwen4_hc_grouped_rmsnorm_v8",
    "ck_qwen4_hc_down_inject_1row_bf16",
    "ck_qwen4_hc_up_gate_mix_v4",
    "ck_qwen4_hc_norm_down_splitc_2r_m1",
    "ck_qwen4_hc_norm_down_splitc_2r_smallm",
    "ck_qwen4_hc_up_gate_mix_splitc_m1",
    "ck_qwen4_hc_up_gate_mix_splitc_smallm",
    "ck_qwen4_hc_grouped_rmsnorm_gen",
    "ck_qwen4_hc_down_inject_gen",
    "ck_qwen4_hc_up_gate_mix",
    "ck_qwen4_hc_post_combine_bf16",
    "ck_qwen4_moe_weighted_scatter_bf16",
    "ck_qwen4_moe_shared_hc_postmix",
    "ck_qwen4_swiglu_quant_g32_i8",
    "ck_qwen4_gdn_norm_gate_quant_g32_i8",
    "ck_qwen4_qsa_qknorm_rope_kv_bf16",
    "ck_qwen4_sigmoid_mul_quant_g32_i8",
    "ck_qwen4_bf16_linear_smallm",
    "ck_qwen4_bf16_linear_smallm_1row",
)

_DTYPE_TO_MODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}


def _get_qwen4_decode_glue_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    dev_idx = resolve_cuda_device_index(device)
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.qwen4_decode_glue.v10",
        QWEN4_DECODE_GLUE_SRC,
        QWEN4_DECODE_GLUE_KERNELS,
        "qwen4_decode_glue_kernels.cu",
        device=dev_idx,
    )


@contextlib.contextmanager
def _cuda_stream_scope(dev: torch.device, stream_ptr: int | None, *tracked: torch.Tensor | None):
    """Run tensor preparation, scratch allocation, and kernel launch under the owning stream."""
    with torch.cuda.device(dev):
        cur_stream = torch.cuda.current_stream(dev)
        if stream_ptr is None or int(stream_ptr) == int(cur_stream.cuda_stream):
            yield int(cur_stream.cuda_stream)
            return
        ext_stream = torch.cuda.ExternalStream(int(stream_ptr), device=dev)
        for t in tracked:
            if t is not None and t.is_cuda:
                t.record_stream(ext_stream)
        with torch.cuda.stream(ext_stream):
            yield int(stream_ptr)


def _quant_act_g32_i8_ref_tensor(x_f32: torch.Tensor, scale_factor: float = 1.0 / 16129.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact group-32 INT8 quantizer reference matching ``quant_act_g32_i8``."""
    m, k = int(x_f32.shape[0]), int(x_f32.shape[1])
    n_groups = k // 32
    if m == 0:
        return (
            torch.empty((0, k // 4), dtype=torch.int32, device=x_f32.device),
            torch.empty((0, n_groups), dtype=torch.float32, device=x_f32.device),
        )
    xg = x_f32.reshape(m, n_groups, 32)
    has_nan = torch.isnan(xg).any(dim=-1)
    mx = torch.where(torch.isnan(xg), torch.zeros_like(xg), xg.abs()).amax(dim=-1)
    is_inf = torch.isinf(mx) & ~has_nan
    pos_fin = (mx > 0.0) & ~has_nan & ~is_inf

    sc = torch.zeros((m, n_groups), dtype=torch.float32, device=x_f32.device)
    sc = torch.where(pos_fin, mx * scale_factor, sc)
    sc = torch.where(is_inf, mx, sc)
    sc = torch.where(has_nan, torch.full_like(sc, float("nan")), sc)

    safe_mx = torch.where(pos_fin, mx, torch.ones_like(mx)).unsqueeze(-1)
    q_fin = torch.round((xg / safe_mx * 127.0).clamp(-127.0, 127.0)).to(torch.int8)
    q_inf = torch.where(
        torch.isinf(xg),
        torch.where(xg > 0.0, torch.full_like(q_fin, 127), torch.full_like(q_fin, -127)),
        torch.zeros_like(q_fin),
    )
    q = torch.where(pos_fin.unsqueeze(-1), q_fin, torch.zeros_like(q_fin))
    q = torch.where(is_inf.unsqueeze(-1), q_inf, q)
    q_i32 = q.reshape(m, k).contiguous().view(torch.int32)
    return q_i32, sc.contiguous()


# =============================================================================
# 1. qwen4_qsa_indexer_update_step_bf16
# =============================================================================


def _validate_qsa_indexer_inputs(
    k_raw_new: torch.Tensor,
    k_raw_cache: torch.Tensor,
    pos_raw_cache: torch.Tensor,
    k_pool_cache: torch.Tensor,
    k_ln_weight: torch.Tensor,
    inv_freq: torch.Tensor,
    kv_pos: torch.Tensor,
    rope_pos: torch.Tensor,
    compress_ratio: int,
    mrope_section: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    batch = k_raw_cache.size(0)
    if not (batch == kv_pos.numel() or (batch == 1 and 1 <= kv_pos.numel() <= 16)):
        raise ValueError("Expected one position per slot or a single verification window")
    if k_raw_new.dtype != torch.bfloat16:
        raise ValueError(f"k_raw_new must be bfloat16, got {k_raw_new.dtype}")
    if k_raw_cache.ndim != 3 or k_raw_cache.shape[0] != batch or k_raw_cache.dtype != torch.bfloat16:
        raise ValueError(f"k_raw_cache must be [B, cap, D_idx] bfloat16, got {tuple(k_raw_cache.shape)} {k_raw_cache.dtype}")
    cap, d_idx = int(k_raw_cache.shape[1]), int(k_raw_cache.shape[2])
    if d_idx <= 0 or d_idx > 512:
        raise ValueError(f"D_idx must be in [1, 512], got {d_idx}")
    if k_raw_new.numel() != kv_pos.numel() * d_idx:
        raise ValueError(f"k_raw_new must have {d_idx} elements, got shape {tuple(k_raw_new.shape)}")
    if not k_raw_cache.is_contiguous():
        raise ValueError("k_raw_cache must be contiguous")
    if pos_raw_cache.shape not in ((batch, 3, cap), (3 * batch, cap)) or pos_raw_cache.dtype != torch.int64 or not pos_raw_cache.is_contiguous():
        raise ValueError(
            f"pos_raw_cache must be contiguous int64 (3, {cap}), got {tuple(pos_raw_cache.shape)} {pos_raw_cache.dtype}"
        )
    if (
        k_pool_cache.ndim != 3
        or k_pool_cache.shape[0] != batch
        or int(k_pool_cache.shape[2]) != d_idx
        or k_pool_cache.dtype != torch.bfloat16
        or not k_pool_cache.is_contiguous()
    ):
        raise ValueError(
            f"k_pool_cache must be contiguous bfloat16 [B, pool_cap, {d_idx}], "
            f"got {tuple(k_pool_cache.shape)} {k_pool_cache.dtype}"
        )
    pool_cap = int(k_pool_cache.shape[1])
    if k_ln_weight.shape != (d_idx,) or k_ln_weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"k_ln_weight must be ({d_idx},) bfloat16/float32, got {tuple(k_ln_weight.shape)} {k_ln_weight.dtype}"
        )
    if inv_freq.ndim != 1 or inv_freq.dtype != torch.float32:
        raise ValueError(f"inv_freq must be 1D float32, got {tuple(inv_freq.shape)} {inv_freq.dtype}")
    half_rot = int(inv_freq.shape[0])
    if half_rot < 0 or (half_rot * 2) > d_idx:
        raise ValueError(f"2 * len(inv_freq) ({2 * half_rot}) must be <= D_idx ({d_idx})")
    if not 1 <= batch <= 16 or kv_pos.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"kv_pos must be one position per slot, int64/int32, got {tuple(kv_pos.shape)} {kv_pos.dtype}")
    if rope_pos.numel() != kv_pos.numel() * 3 or rope_pos.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"rope_pos must be three positions per slot, int64/int32, got {tuple(rope_pos.shape)} {rope_pos.dtype}")
    if compress_ratio <= 0:
        raise ValueError(f"compress_ratio must be positive, got {compress_ratio}")
    if len(mrope_section) != 3 or any(int(s) < 0 for s in mrope_section):
        raise ValueError(f"mrope_section must be a 3-tuple of non-negative ints, got {mrope_section}")
    return d_idx, cap, pool_cap, half_rot


def qwen4_qsa_indexer_update_step_bf16_cpu(
    k_raw_new: torch.Tensor,
    k_raw_cache: torch.Tensor,
    pos_raw_cache: torch.Tensor,
    k_pool_cache: torch.Tensor,
    k_ln_weight: torch.Tensor,
    inv_freq: torch.Tensor,
    kv_pos: torch.Tensor,
    rope_pos: torch.Tensor,
    *,
    compress_ratio: int = 4,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    mrope_interleaved: bool = True,
    eps: float = 1e-6,
    stream_ptr: int | None = None,
) -> None:
    """CPU reference for single-step QSA indexer key + pooled key M-RoPE update."""
    del stream_ptr
    d_idx, cap, pool_cap, half_rot = _validate_qsa_indexer_inputs(
        k_raw_new, k_raw_cache, pos_raw_cache, k_pool_cache, k_ln_weight, inv_freq, kv_pos, rope_pos,
        compress_ratio, mrope_section,
    )
    if k_raw_cache.size(0) == 1 and kv_pos.numel() > 1:
        for key, pos, rope in zip(
            k_raw_new.reshape(-1, d_idx), kv_pos.flatten(), rope_pos.reshape(-1, 3), strict=True
        ):
            qwen4_qsa_indexer_update_step_bf16_cpu(
                key, k_raw_cache, pos_raw_cache, k_pool_cache, k_ln_weight, inv_freq, pos, rope,
                compress_ratio=compress_ratio, mrope_section=mrope_section,
                mrope_interleaved=mrope_interleaved, eps=eps,
            )
        return
    batch = kv_pos.numel()
    pos = kv_pos.flatten().long()
    valid = (pos >= 0) & (pos < cap)
    slots = torch.arange(batch)[valid]
    pos_raw_cache = pos_raw_cache.view(batch, 3, cap)
    k_raw_cache[slots, pos[valid]] = k_raw_new.reshape(batch, d_idx)[valid]
    pos_raw_cache[slots, :, pos[valid]] = rope_pos.reshape(batch, 3)[valid].long()

    complete = valid & ((pos + 1) % compress_ratio == 0) & (pos // compress_ratio < pool_cap)
    slots = torch.arange(batch)[complete]
    p_idx = pos[complete] // compress_ratio
    base = p_idx * compress_ratio
    indices = base[:, None] + torch.arange(compress_ratio)
    raw = k_raw_cache[slots[:, None], indices]
    x_f = raw.float().mean(dim=1).bfloat16().float()
    inv_rms = 1.0 / torch.sqrt((x_f * x_f).mean(-1, keepdim=True) + float(eps))
    k_normed = (x_f * inv_rms * (k_ln_weight.float() + 1.0)).bfloat16().float()

    pool_pos = pos_raw_cache[slots, :, base].float()
    freqs = inv_freq * pool_pos.unsqueeze(-1)
    if mrope_interleaved:
        theta = freqs[:, 0].clone()
        for axis_idx, offset in ((1, 1), (2, 2)):
            length = int(mrope_section[axis_idx]) * 3
            theta[:, offset:length:3] = freqs[:, axis_idx, offset:length:3]
    else:
        m0, m1 = int(mrope_section[0]), int(mrope_section[1])
        theta = torch.empty_like(freqs[:, 0])
        for k in range(half_rot):
            if k < m0:
                theta[:, k] = freqs[:, 0, k]
            elif k < m0 + m1:
                theta[:, k] = freqs[:, 1, k]
            else:
                theta[:, k] = freqs[:, 2, k]

    cos_v = torch.cos(theta)
    sin_v = torch.sin(theta)
    out = k_normed.clone()
    if half_rot > 0:
        x0 = k_normed[:, :half_rot]
        x1 = k_normed[:, half_rot : 2 * half_rot]
        out[:, :half_rot] = x0 * cos_v - x1 * sin_v
        out[:, half_rot : 2 * half_rot] = x0 * sin_v + x1 * cos_v
    k_pool_cache[slots, p_idx] = out.to(torch.bfloat16)


def qwen4_qsa_indexer_update_step_bf16_cuda(
    k_raw_new: torch.Tensor,
    k_raw_cache: torch.Tensor,
    pos_raw_cache: torch.Tensor,
    k_pool_cache: torch.Tensor,
    k_ln_weight: torch.Tensor,
    inv_freq: torch.Tensor,
    kv_pos: torch.Tensor,
    rope_pos: torch.Tensor,
    *,
    compress_ratio: int = 4,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    mrope_interleaved: bool = True,
    eps: float = 1e-6,
    stream_ptr: int | None = None,
) -> None:
    """One CTA per slot for graph-safe QSA indexer update step (CUDA NVRTC, ``0 B`` spills)."""
    dev = assert_same_cuda_device(
        k_raw_new, k_raw_cache, pos_raw_cache, k_pool_cache, k_ln_weight, inv_freq, kv_pos, rope_pos
    )
    d_idx, cap, pool_cap, half_rot = _validate_qsa_indexer_inputs(
        k_raw_new, k_raw_cache, pos_raw_cache, k_pool_cache, k_ln_weight, inv_freq, kv_pos, rope_pos,
        compress_ratio, mrope_section,
    )
    with _cuda_stream_scope(
        dev, stream_ptr, k_raw_new, k_raw_cache, pos_raw_cache, k_pool_cache, k_ln_weight, inv_freq, kv_pos, rope_pos
    ) as eff_stream:
        k_new_c = k_raw_new.contiguous()
        w_c = k_ln_weight.contiguous()
        inv_c = inv_freq.contiguous()
        pos_c = kv_pos.contiguous()
        rpos_c = rope_pos.contiguous()
        rt = _get_qwen4_decode_glue_runtime(dev)
        rt.launch(
            "ck_qwen4_qsa_indexer_update_step_bf16",
            (1, k_raw_cache.size(0), 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(k_new_c.data_ptr()),
                ctypes.c_uint64(k_raw_cache.data_ptr()),
                ctypes.c_uint64(pos_raw_cache.data_ptr()),
                ctypes.c_uint64(k_pool_cache.data_ptr()),
                ctypes.c_uint64(w_c.data_ptr()),
                ctypes.c_uint64(inv_c.data_ptr()),
                ctypes.c_uint64(pos_c.data_ptr()),
                ctypes.c_uint64(rpos_c.data_ptr()),
                ctypes.c_int32(d_idx),
                ctypes.c_int32(cap),
                ctypes.c_int32(pool_cap),
                ctypes.c_int32(int(compress_ratio)),
                ctypes.c_int32(half_rot),
                ctypes.c_int32(int(mrope_section[0])),
                ctypes.c_int32(int(mrope_section[1])),
                ctypes.c_int32(int(mrope_section[2])),
                ctypes.c_int32(1 if mrope_interleaved else 0),
                ctypes.c_int32(1 if w_c.dtype == torch.float32 else 0),
                ctypes.c_int32(1 if pos_c.dtype == torch.int64 else 0),
                ctypes.c_int32(1 if rpos_c.dtype == torch.int64 else 0),
                ctypes.c_float(float(eps)),
                ctypes.c_int32(kv_pos.numel() // k_raw_cache.size(0)),
            ],
            stream_ptr=eff_stream,
        )


# =============================================================================
# 2. qwen4_hc_pre_mix_bf16
# =============================================================================


_FP8_MIX_SRC = r"""
extern "C" __global__ void mix_norm(
    const bf16 *x, const void *weight, bf16 *xn, int D, int type, int per_stream, float eps) {
    int t = threadIdx.x, row = blockIdx.x*D;
    int w_off = per_stream ? ((blockIdx.x & 3) * D) : 0;
    __shared__ float sums[8];
    float ss = 0;
    for (int j=t; j<D; j+=256) {
        float v = widen(x[row+j]);
        ss = fmaf(v,v,ss);
    }
    ss = warp_sum(ss);
    if (!(t&31)) sums[t/32] = ss;
    __syncthreads();
    if (t<32) {
        float total = warp_sum(t<8 ? sums[t] : 0.f);
        if (!t) sums[0] = __fdiv_rn(1.f, __fsqrt_rn(total/D + eps));
    }
    __syncthreads();
    for (int j=t; j<D; j+=256)
        xn[row+j] = narrow(widen(x[row+j])*sums[0]*(1.f+load(weight,w_off+j,type)));
}

// Down and injection projections share the normalized input and split grid.
extern "C" __global__ void mix_down(
    const bf16 *xn, const byte *down, const void *ds, const byte *inject, const void *is,
    float *parts, int M, int K, int R, int dt, int it) {
    int col = blockIdx.x, split = blockIdx.y;
    bool inj = col >= R;
    int row = inj ? col-R : col;
    const byte *w = (inj ? inject : down) + row*K;
    float sum[ROWS] = {};
    for (int k=split*512+threadIdx.x*16; k<K; k+=gridDim.y*512) {
        float s = load(inj ? is : ds, (row*K+k)/32, inj ? it : dt);
        fp8_dot(sum, xn, w+k, s, M,k,K,1,0,0);
    }
    #pragma unroll
    for (int i=0; i<ROWS; ++i) if (i<M) {
        float dot = warp_sum(sum[i]);
        if (!threadIdx.x) parts[(split*M+i)*gridDim.x+col] = dot;
    }
}

extern "C" __global__ void mix_silu(
    const float *parts, bf16 *lo, float *inject, int M, int N, int R, int splits) {
    int col = blockIdx.x*blockDim.x+threadIdx.x, i = blockIdx.y;
    if (col>=N) return;
    float v = 0;
    for (int s=0; s<splits; ++s) v += parts[(s*M+i)*N+col];
    v *= 0.25f;
    if (col<R) lo[i*R+col] = narrow(v/(1.f+expf(-v)));
    else inject[i*4+col-R] = v;
}

// Four eight-lane reductions produce the gates for one feature. Their
// leaders mix the streams without materializing the expanded gate matrix.
extern "C" __global__ void mix_up(
    const bf16 *xn, const bf16 *lo, const byte *up, const void *us, bf16 *out,
    int M, int D, int R, int type) {
    int lane = threadIdx.x, feature = blockIdx.x;
    int col = (lane/8)*D+feature;
    float sum[ROWS] = {};
    for (int k=(lane%8)*16; k<R; k+=128) {
        float s = load(us, (col*R+k)/32, type);
        fp8_dot(sum, lo, up+col*R+k, s, M,k,R,1,0,0);
    }
    #pragma unroll
    for (int i=0; i<ROWS; ++i) if (i<M) {
        float gate = warp_sum(sum[i],8);
        if (!(lane&7)) {
            float v = widen(xn[i*4*D+col])/(1.f+expf(-widen(narrow(gate))));
            v += __shfl_down_sync(0x01010101,v,16);
            v += __shfl_down_sync(0x01010101,v,8);
            if (!lane) out[i*D+feature] = narrow(v*0.25f);
        }
    }
}
"""


@lru_cache
def _fp8_mix_source(rows):
    return f"#define ROWS {rows}\n" + packed._PACKED_COMMON + _FP8_MIX_SRC


def _validate_quantized_mix(x, norm, dq, ds, uq, us, iq, ins, hc_count, *, int8=False):
    if x.ndim not in (3, 4) or x.dtype != torch.bfloat16 or x.shape[-2] != hc_count or hc_count != 4:
        raise ValueError("Expected BF16 input [M, 4, D] or [B, T, 4, D]")
    m, d = math.prod(x.shape[:-2]), x.shape[-1]
    k = 4 * d
    if not 1 <= m <= 16 or not k or k % 32 or norm.shape not in ((d,), (hc_count, d)) or norm.dtype not in _BF16_F32:
        raise ValueError("Expected 1..16 rows, group-32 width and a BF16 or FP32 norm of shape (D,) or (4, D)")
    if dq.ndim != 2 or not dq.shape[0] or dq.shape[0] % 32:
        raise ValueError("Expected a positive rank divisible by 32")
    r = dq.shape[0]
    if (iq is None) != (ins is None):
        raise ValueError("Provide both injection weights and scales or neither")
    projections = [(dq, ds, r, k), (uq, us, k, r)]
    if iq is not None:
        projections.append((iq, ins, 4, k))
    dtypes = (torch.int8,) if int8 else (torch.uint8, torch.float8_e4m3fn)
    encoding = "INT8" if int8 else "E4M3 bytes"
    for q, s, n, width in projections:
        if q.shape != (n, width) or q.dtype not in dtypes:
            raise ValueError(f"Expected {encoding} of shape ({n}, {width})")
        if s.shape != (n, width // 32) or s.dtype not in packed._FLOAT:
            raise ValueError(f"Expected floating point scales of shape ({n}, {width // 32})")
    return m, d, r


def qwen4_hc_pre_mix_fp8_cpu(
    x: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down_q: torch.Tensor,
    w_down_s: torch.Tensor,
    w_up_q: torch.Tensor,
    w_up_s: torch.Tensor,
    w_inject_q: torch.Tensor | None = None,
    w_inject_s: torch.Tensor | None = None,
    eps: float = 1e-6,
    hc_count: int = 4,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference pre-mix with group-32 E4M3 weights and BF16 activation rounding."""
    m, d, _ = _validate_quantized_mix(
        x, hc_norm_w, w_down_q, w_down_s, w_up_q, w_up_s, w_inject_q, w_inject_s, hc_count
    )

    def weight(q, s):
        return packed.dequantize_fp8_hc(q.view(torch.float8_e4m3fn), s).t()

    v = x.reshape(m, 4, d).float()
    inv = 1.0 / torch.sqrt(v.square().mean(-1, keepdim=True) + eps)
    xn = (v * inv * (1 + hc_norm_w.float())).bfloat16().float()
    flat = xn.flatten(1)
    down = flat @ weight(w_down_q, w_down_s)
    lo = torch.nn.functional.silu(down / 4).bfloat16().float()
    gate = (lo @ weight(w_up_q, w_up_s)).bfloat16().float().reshape_as(xn)
    mixed = (xn * gate.sigmoid()).mean(1).bfloat16()
    inject = None if w_inject_q is None else (flat @ weight(w_inject_q, w_inject_s)) / 4
    return mixed, inject


def qwen4_hc_pre_mix_fp8(
    x: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down_q: torch.Tensor,
    w_down_s: torch.Tensor,
    w_up_q: torch.Tensor,
    w_up_s: torch.Tensor,
    w_inject_q: torch.Tensor | None = None,
    w_inject_s: torch.Tensor | None = None,
    eps: float = 1e-6,
    hc_count: int = 4,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return BF16 mixed rows [M, D] and optional FP32 injection logits [M, 4]."""
    args = (x, hc_norm_w, w_down_q, w_down_s, w_up_q, w_up_s, w_inject_q, w_inject_s)
    if x.device.type == "cpu":
        return qwen4_hc_pre_mix_fp8_cpu(*args, eps, hc_count)
    device = assert_same_cuda_device(*args)
    m, d, r = _validate_quantized_mix(*args, hc_count)
    rt = get_nvrtc_module(
        "hc_pre_mix_fp8", _fp8_mix_source(packed._rows(m)),
        ("mix_norm", "mix_down", "mix_silu", "mix_up"), "hc_pre_mix_fp8.cu", device,
    )
    x, norm, dq, ds, uq, us, iq, ins = (packed._aligned(t) if t is not None else None for t in args)
    n = r + (4 if iq is not None else 0)
    splits = min((4 * d + 511) // 512, (1024 + n - 1) // n)
    xn = x.new_empty((m, 4 * d))
    parts = x.new_empty((splits, m, n), dtype=torch.float32)
    lo = x.new_empty((m, r))
    mixed = x.new_empty((m, d))
    inject = x.new_empty((m, 4), dtype=torch.float32) if iq is not None else None

    def launch(name, grid, threads, buffers, sizes, *extra):
        params = [*map(packed._ptr, buffers), *map(ctypes.c_int, sizes), *extra]
        rt.launch(name, grid, (threads, 1, 1), params)

    launch(
        "mix_norm", (4 * m, 1, 1), 256, (x, norm, xn),
        (d, packed._type(norm), int(norm.ndim == 2)), ctypes.c_float(eps),
    )
    launch("mix_down", (n, splits, 1), 32, (xn, dq, ds, iq, ins, parts),
           (m, 4 * d, r, packed._type(ds), packed._type(ins) if ins is not None else 0))
    launch("mix_silu", ((n + 63) // 64, m, 1), 64, (parts, lo, inject), (m, n, r, splits))
    launch("mix_up", (d, 1, 1), 32, (xn, lo, uq, us, mixed), (m, d, r, packed._type(us)))
    return mixed, inject


qwen4_hc_pre_mix_fp8_cuda = qwen4_hc_pre_mix_fp8


_W8A8_MIX_KERNELS = (
    "hc_w8a8_norm_quant",
    "hc_w8a8_down_dp4a",
    "hc_w8a8_silu_quant",
    "hc_w8a8_up_dp4a_mix",
)

_W8A8_MIX_SRC = r"""
static __device__ __forceinline__ void ck_prefetch_ring_consume(
    unsigned long long ring_ptr, unsigned long long bytes) {
    if (ring_ptr != 0ull) {
        asm volatile(
            "{\n\t"
            ".reg .s32 %%en;\n\t"
            ".reg .pred %%p;\n\t"
            "ld.volatile.global.s32 %%en, [%0+12];\n\t"
            "setp.ne.s32 %%p, %%en, 0;\n\t"
            "@%%p red.global.add.u64 [%0+56], %1;\n\t"
            "}\n\t"
            :: "l"(ring_ptr), "l"(bytes) : "memory");
    }
}

// The weight buffer holds raw maxima. Fold both divisors into the activation scale.
__device__ __forceinline__ void quant_group(float v, signed char *q, float *scale, int idx) {
    float a = fabsf(v);
    for (int delta=16; delta; delta>>=1)
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, delta));
    if (!(idx & 31)) scale[idx/32] = a * (1.f/16129.f);
    q[idx] = a > 0.f ? __float2int_rn((v/a)*127.f) : 0;
}

template<int FixedD>
__device__ __forceinline__ void norm_quant(
    const bf16 *x, const void *weight, bf16 *xn, signed char *q, float *scale,
    int width, int type, int per_stream, float eps) {
    const int D = FixedD ? FixedD : width;
    // Normally one block per stream. If a group straddles streams, normalize
    // all four in the same block so each warp still owns a complete group.
    int t = threadIdx.x, warp = t/32;
    int streams = (D & 31) ? 4 : 1;
    int base = blockIdx.x * streams * D;
    int threads = 256 / streams;
    int stream = t / threads;
    __shared__ float sums[8], inv[4];
    float ss = 0.f;
    // Keep the production width in registers across the block reduction.
    float cached[FixedD ? FixedD/256 : 1];
    #pragma unroll
    for (int i=0, j=t%threads; FixedD ? i<FixedD/256 : j<D; ++i, j+=threads) {
        float v = widen(x[base+stream*D+j]);
        if (FixedD) cached[i] = v;
        ss = fmaf(v,v,ss);
    }
    ss = warp_sum(ss);
    if (!(t&31)) sums[warp] = ss;
    __syncthreads();
    if (warp < streams) {
        int lane = t&31, count = threads/32;
        float total = warp_sum(lane<count ? sums[warp*count+lane] : 0.f);
        if (!lane) inv[warp] = __fdiv_rn(1.f, __fsqrt_rn(total/D + eps));
    }
    __syncthreads();
    #pragma unroll
    for (int i=0, j=t; FixedD ? i<FixedD/256 : j<streams*D; ++i, j+=256) {
        int s = streams == 1 ? 0 : j/D;
        int w = per_stream ? (streams == 1 ? (blockIdx.x&3)*D+j : j) : j-s*D;
        float value = FixedD ? cached[i] : widen(x[base+j]);
        bf16 v = narrow(value*inv[s]*(1.f+load(weight,w,type)));
        xn[base+j] = v;
        quant_group(widen(v), q, scale, base+j);
    }
}

extern "C" __global__ void hc_w8a8_norm_quant(
    const bf16 *x, const void *weight, bf16 *xn, signed char *q, float *scale,
    int D, int type, int per_stream, float eps) {
    if (D == 2048) norm_quant<2048>(x,weight,xn,q,scale,D,type,per_stream,eps);
    else norm_quant<0>(x,weight,xn,q,scale,D,type,per_stream,eps);
}

// Adjacent lanes own the two halves of a group. Combine their integer
// products before scaling. Each 16-byte weight fragment serves every row.
__device__ __forceinline__ void group_dot(
    float (&sum)[ROWS], const int4 *x, const float *scale, int4 w, float amax,
    int M, int k, int K) {
    #pragma unroll
    for (int i=0; i<ROWS; ++i) if (i<M) {
        int pos = i*K+k;
        int4 v = x[pos/16];
        int dot = __dp4a(v.x,w.x,0);
        dot = __dp4a(v.y,w.y,dot);
        dot = __dp4a(v.z,w.z,dot);
        dot = __dp4a(v.w,w.w,dot);
        dot += __shfl_xor_sync(3u << (threadIdx.x & 30), dot, 1);
        sum[i] = fmaf(float(dot), scale[pos/32]*amax, sum[i]);
    }
}

// Each pair holds the same group sum, so the last shuffle is unnecessary.
__device__ __forceinline__ float reduce_pairs(float v, int width) {
    for (int delta=width/2; delta>=2; delta>>=1)
        v += __shfl_down_sync(0xffffffff, v, delta, width);
    return v;
}

extern "C" __global__ void hc_w8a8_down_dp4a(
    const int4 *x, const float *scale, const int4 *down, const void *ds,
    const int4 *inject, const void *is, float *parts, int M, int K, int R, int dt, int it,
    unsigned long long ring_ptr) {
    int col = blockIdx.x, split = blockIdx.y;
    bool inj = col >= R;
    int row = inj ? col-R : col;
    float sum[ROWS] = {};
    for (int k=split*512+threadIdx.x*16; k<K; k+=gridDim.y*512) {
        int pos = row*K+k;
        int4 w = (inj ? inject : down)[pos/16];
        float a = load(inj ? is : ds, pos/32, inj ? it : dt);
        group_dot(sum, x, scale, w, a, M, k, K);
    }
    #pragma unroll
    for (int i=0; i<ROWS; ++i) if (i<M) {
        float dot = reduce_pairs(sum[i],32);
        if (!threadIdx.x) parts[(split*M+i)*gridDim.x+col] = dot;
    }
    if (!threadIdx.x) {
        unsigned long long bytes = 0ull;
        for (int k0 = split * 512; k0 < K; k0 += (int)gridDim.y * 512) {
            int rem = K - k0;
            bytes += (unsigned long long)(rem < 512 ? rem : 512);
        }
        ck_prefetch_ring_consume(ring_ptr, bytes);
    }
}

extern "C" __global__ void hc_w8a8_silu_quant(
    const float *parts, signed char *lo, float *scale, float *inject, int M, int N, int R, int splits) {
    int col = blockIdx.x*32+threadIdx.x, i = blockIdx.y;
    if (col>=N) return;
    float v = 0.f;
    for (int s=0; s<splits; ++s) v += parts[(s*M+i)*N+col];
    v *= 0.25f;
    if (col<R) quant_group(v/(1.f+expf(-v)), lo, scale, i*R+col);
    else inject[i*4+col-R] = v;
}

extern "C" __global__ void hc_w8a8_up_dp4a_mix(
    const bf16 *xn, const int4 *lo, const float *scale, const int4 *up, const void *us,
    bf16 *out, int M, int D, int R, int type, unsigned long long ring_ptr) {
    int lane = threadIdx.x, feature = blockIdx.x;
    int col = (lane/8)*D+feature;
    float sum[ROWS] = {};
    for (int k=(lane%8)*16; k<R; k+=128) {
        int pos = col*R+k;
        group_dot(sum, lo, scale, up[pos/16], load(us,pos/32,type), M, k, R);
    }
    #pragma unroll
    for (int i=0; i<ROWS; ++i) if (i<M) {
        float gate = reduce_pairs(sum[i],8);
        if (!(lane&7)) {
            float v = widen(xn[i*4*D+col])/(1.f+expf(-gate));
            v += __shfl_down_sync(0x01010101,v,16);
            v += __shfl_down_sync(0x01010101,v,8);
            if (!lane) out[i*D+feature] = narrow(v*0.25f);
        }
    }
    if (!lane) {
        ck_prefetch_ring_consume(ring_ptr, 4ull * (unsigned long long)R);
    }
}
"""


@lru_cache
def _w8a8_mix_source(rows):
    return f"#define ROWS {rows}\n" + packed._PACKED_COMMON + _W8A8_MIX_SRC


def qwen4_hc_pre_mix_w8a8_g32_cpu(
    x: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down_q: torch.Tensor,
    w_down_amax: torch.Tensor,
    w_up_q: torch.Tensor,
    w_up_amax: torch.Tensor,
    w_inject_q: torch.Tensor | None = None,
    w_inject_amax: torch.Tensor | None = None,
    eps: float = 1e-6,
    hc_count: int = 4,
    *,
    ring_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference using exact group integer products and FP32 scales and gates."""
    del ring_ptr
    args = (x, hc_norm_w, w_down_q, w_down_amax, w_up_q, w_up_amax, w_inject_q, w_inject_amax)
    m, d, _ = _validate_quantized_mix(*args, hc_count, int8=True)

    def quantize(v):
        q, scale = _quant_act_g32_i8_ref_tensor(v)
        return q.view(torch.int8).reshape(m, -1, 32).float(), scale

    def project(activation, q, amax):
        xq, scale = activation
        # All 32-term INT8 products and sums are exactly representable in FP32.
        dots = torch.einsum("mgk,ngk->mng", xq, q.float().reshape(q.shape[0], -1, 32))
        return (dots.contiguous() * (scale[:, None, :] * amax.float())).sum(-1)

    v = x.reshape(m, 4, d).float()
    inv = 1.0 / torch.sqrt(v.square().mean(-1, keepdim=True) + eps)
    xn = (v * inv * (1 + hc_norm_w.float())).bfloat16().float()
    flat = quantize(xn.flatten(1))
    down = project(flat, w_down_q, w_down_amax) * 0.25
    lo = quantize(torch.nn.functional.silu(down))
    gate = project(lo, w_up_q, w_up_amax).reshape_as(xn)
    mixed = (xn * gate.sigmoid()).mean(1).bfloat16()
    inject = None if w_inject_q is None else project(flat, w_inject_q, w_inject_amax) * 0.25
    return mixed, inject


def qwen4_hc_pre_mix_w8a8_g32(
    x: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down_q: torch.Tensor,
    w_down_amax: torch.Tensor,
    w_up_q: torch.Tensor,
    w_up_amax: torch.Tensor,
    w_inject_q: torch.Tensor | None = None,
    w_inject_amax: torch.Tensor | None = None,
    eps: float = 1e-6,
    hc_count: int = 4,
    *,
    ring_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return BF16 mixed rows [M, D] and optional FP32 injection logits [M, 4].

    Each weight group dequantizes as q * (amax / 127). Warm up before graph capture.
    """
    args = (x, hc_norm_w, w_down_q, w_down_amax, w_up_q, w_up_amax, w_inject_q, w_inject_amax)
    if x.device.type == "cpu":
        return qwen4_hc_pre_mix_w8a8_g32_cpu(*args, eps, hc_count)
    device = assert_same_cuda_device(*args)
    m, d, r = _validate_quantized_mix(*args, hc_count, int8=True)
    eff_ring_ptr = resolve_prefetch_ring_ptr(device, ring_ptr)
    rt = get_nvrtc_module(
        "hc_pre_mix_w8a8_g32.v2", _w8a8_mix_source(packed._rows(m)),
        _W8A8_MIX_KERNELS, "hc_pre_mix_w8a8_g32.cu", device,
    )
    x, norm, dq, ds, uq, us, iq, ins = (packed._aligned(t) if t is not None else None for t in args)
    k = 4 * d
    n = r + (4 if iq is not None else 0)
    splits = min(16, (k + 511) // 512)
    xn = x.new_empty((m, k))
    xq = x.new_empty((m, k), dtype=torch.int8)
    xs = x.new_empty((m, k // 32), dtype=torch.float32)
    parts = x.new_empty((splits, m, n), dtype=torch.float32)
    lo = x.new_empty((m, r), dtype=torch.int8)
    ls = x.new_empty((m, r // 32), dtype=torch.float32)
    mixed = x.new_empty((m, d))
    inject = x.new_empty((m, 4), dtype=torch.float32) if iq is not None else None

    def launch(name, grid, threads, buffers, sizes, *extra):
        params = [*map(packed._ptr, buffers), *map(ctypes.c_int, sizes), *extra]
        rt.launch(name, grid, (threads, 1, 1), params)

    launch(
        "hc_w8a8_norm_quant", (m if d % 32 else 4 * m, 1, 1), 256, (x, norm, xn, xq, xs),
        (d, packed._type(norm), int(norm.ndim == 2)), ctypes.c_float(eps),
    )
    launch(
        "hc_w8a8_down_dp4a", (n, splits, 1), 32, (xq, xs, dq, ds, iq, ins, parts),
        (m, k, r, packed._type(ds), packed._type(ins) if ins is not None else 0),
        ctypes.c_uint64(eff_ring_ptr),
    )
    launch("hc_w8a8_silu_quant", ((n + 31) // 32, m, 1), 32, (parts, lo, ls, inject), (m, n, r, splits))
    launch(
        "hc_w8a8_up_dp4a_mix", (d, 1, 1), 32, (xn, lo, ls, uq, us, mixed),
        (m, d, r, packed._type(us)), ctypes.c_uint64(eff_ring_ptr),
    )
    return mixed, inject


qwen4_hc_pre_mix_w8a8_g32_cuda = qwen4_hc_pre_mix_w8a8_g32


def _validate_hc_pre_mix_inputs(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_or_cat: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None,
) -> tuple[tuple[int, ...], int, int, int, int, bool, bool]:
    if x.ndim < 3 or x.dtype != torch.bfloat16:
        raise ValueError(f"Expected x [..., C, H] bfloat16 with ndim >= 3, got {tuple(x.shape)} {x.dtype}")
    lead_shape = tuple(int(s) for s in x.shape[:-2])
    m = math.prod(lead_shape)
    c, h = int(x.shape[-2]), int(x.shape[-1])
    ch = c * h
    if c <= 0 or h <= 0:
        raise ValueError(f"Expected positive C and H, got C={c}, H={h}")
    if norm_weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"norm_weight must be bfloat16/float32, got {norm_weight.dtype}")
    if norm_weight.shape == (c, h):
        norm_per_stream = True
    elif norm_weight.shape == (h,):
        norm_per_stream = False
    else:
        raise ValueError(f"norm_weight must have shape ({c}, {h}) or ({h},), got {tuple(norm_weight.shape)}")
    if w_up.ndim != 2 or int(w_up.shape[0]) != ch or w_up.dtype != torch.bfloat16:
        raise ValueError(f"w_up must be ({ch}, R) bfloat16, got {tuple(w_up.shape)} {w_up.dtype}")
    r = int(w_up.shape[1])
    if r <= 0:
        raise ValueError(f"R must be positive, got {r}")
    if w_down_or_cat.ndim != 2 or int(w_down_or_cat.shape[1]) != ch or w_down_or_cat.dtype != torch.bfloat16:
        raise ValueError(
            f"w_down_or_cat must be (R, {ch}) or (R+C, {ch}) bfloat16, got {tuple(w_down_or_cat.shape)} {w_down_or_cat.dtype}"
        )
    if w_inject is not None:
        if int(w_down_or_cat.shape[0]) != r:
            raise ValueError(
                f"When w_inject is provided, w_down_or_cat must have R={r} rows, got {tuple(w_down_or_cat.shape)}"
            )
        if w_inject.shape != (c, ch) or w_inject.dtype != torch.bfloat16:
            raise ValueError(f"w_inject must be ({c}, {ch}) bfloat16, got {tuple(w_inject.shape)} {w_inject.dtype}")
        has_inject = True
    else:
        rows = int(w_down_or_cat.shape[0])
        if rows == r + c:
            has_inject = True
        elif rows == r:
            has_inject = False
        else:
            raise ValueError(
                f"w_down_or_cat rows must be R={r} or R+C={r + c}, got {rows}"
            )
    return lead_shape, m, c, h, r, has_inject, norm_per_stream


def qwen4_hc_pre_mix_bf16_cpu(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_or_cat: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    norm_add_one: bool = True,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """CPU reference for Hyper-Connection pre-mix (exact match to ``HyperConnection.pre_mix``)."""
    del stream_ptr, ring_ptr
    lead_shape, m, c, h, r, has_inject, norm_per_stream = _validate_hc_pre_mix_inputs(
        x, norm_weight, w_down_or_cat, w_up, w_inject
    )
    if m == 0:
        mixed = torch.empty((*lead_shape, h), dtype=torch.bfloat16, device=x.device)
        inj = torch.empty((*lead_shape, c), dtype=torch.float32, device=x.device) if has_inject else None
        return mixed, inj

    x_m = x.reshape(m, c, h).float()
    inv_rms = 1.0 / torch.sqrt((x_m * x_m).mean(dim=-1, keepdim=True) + float(eps))
    w_n = norm_weight.float()
    if norm_add_one:
        w_n = w_n + 1.0
    if not norm_per_stream:
        w_n = w_n.unsqueeze(0)
    xn = (x_m * inv_rms * w_n.unsqueeze(0)).to(torch.bfloat16)
    xn_flat = xn.reshape(m, c * h).float()
    inv_c = 1.0 / float(c)

    if w_inject is not None:
        down = xn_flat @ w_down_or_cat.float().t()
        inj_raw = xn_flat @ w_inject.float().t()
        inject: torch.Tensor | None = (inj_raw * inv_c).reshape(*lead_shape, c)
    elif has_inject:
        combined = xn_flat @ w_down_or_cat.float().t()
        down = combined[:, :r]
        inject = (combined[:, r:] * inv_c).reshape(*lead_shape, c)
    else:
        down = xn_flat @ w_down_or_cat.float().t()
        inject = None

    lo = torch.nn.functional.silu(down * inv_c).to(torch.bfloat16)
    gate = (lo.float() @ w_up.float().t()).to(torch.bfloat16).reshape(m, c, h)
    mixed = (xn.float() * torch.sigmoid(gate.float())).mean(dim=1).to(torch.bfloat16).reshape(*lead_shape, h)
    return mixed, inject


def qwen4_hc_pre_mix_bf16_cuda(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_or_cat: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    norm_add_one: bool = True,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """2-launch fused Hyper-Connection pre-mix (CUDA NVRTC, ``0 B`` spills)."""
    dev = assert_same_cuda_device(x, norm_weight, w_down_or_cat, w_up, w_inject)
    lead_shape, m, c, h, r, has_inject, norm_per_stream = _validate_hc_pre_mix_inputs(
        x, norm_weight, w_down_or_cat, w_up, w_inject
    )
    with _cuda_stream_scope(dev, stream_ptr, x, norm_weight, w_down_or_cat, w_up, w_inject) as eff_stream:
        mixed_out = torch.empty((*lead_shape, h), dtype=torch.bfloat16, device=dev)
        inj_out = torch.empty((*lead_shape, c), dtype=torch.float32, device=dev) if has_inject else None
        if m == 0:
            return mixed_out, inj_out

        x_c = x.reshape(m, c, h).contiguous()
        nw_c = norm_weight.contiguous()
        wd_c = w_down_or_cat.contiguous()
        wu_c = w_up.contiguous()
        wi_c = w_inject.contiguous() if w_inject is not None else None

        xn_buf = torch.empty((m, c, h), dtype=torch.bfloat16, device=dev)
        n_out = (r + c) if has_inject else r
        eff_ring_ptr = resolve_prefetch_ring_ptr(dev, ring_ptr)
        rt = _get_qwen4_decode_glue_runtime(dev)

        if (
            c == 4
            and h == 2048
            and r <= 256
            and (r % 8) == 0
            and 1 <= m <= 16
            and (x_c.data_ptr() & 15) == 0
            and (nw_c.data_ptr() & 15) == 0
            and (wd_c.data_ptr() & 15) == 0
            and (wu_c.data_ptr() & 15) == 0
            and (wi_c is None or (wi_c.data_ptr() & 15) == 0)
        ):
            # High-occupancy 2-launch split-by-stream path (C=4, H=2048, M=1..16):
            # Launch 1 fuses GroupedRMSNorm + [W_down; W_inject] across (N_out/2, 4) CTAs
            # (520 CTAs, eliminating the standalone GroupedRMSNorm launch and wave tail);
            # Launch 2 fuses partial-sum SiLU + W_up + sigmoid mix across 512 half-warp CTAs.
            partials_buf = torch.empty((m, n_out, c), dtype=torch.float32, device=dev)
            if m == 1:
                rt.launch(
                    "ck_qwen4_hc_norm_down_splitc_2r_m1",
                    ((n_out + 1) // 2, c, 1),
                    (256, 1, 1),
                    [
                        ctypes.c_uint64(x_c.data_ptr()),
                        ctypes.c_uint64(nw_c.data_ptr()),
                        ctypes.c_uint64(wd_c.data_ptr()),
                        ctypes.c_uint64(wi_c.data_ptr() if wi_c is not None else 0),
                        ctypes.c_uint64(xn_buf.data_ptr()),
                        ctypes.c_uint64(partials_buf.data_ptr()),
                        ctypes.c_int32(c),
                        ctypes.c_int32(h),
                        ctypes.c_int32(r),
                        ctypes.c_int32(1 if has_inject else 0),
                        ctypes.c_int32(1 if nw_c.dtype == torch.float32 else 0),
                        ctypes.c_int32(1 if norm_per_stream else 0),
                        ctypes.c_int32(1 if norm_add_one else 0),
                        ctypes.c_float(float(eps)),
                        ctypes.c_uint64(eff_ring_ptr),
                    ],
                    stream_ptr=eff_stream,
                )
                rt.launch(
                    "ck_qwen4_hc_up_gate_mix_splitc_m1",
                    ((h + 3) // 4, 1, 1),
                    (256, 1, 1),
                    [
                        ctypes.c_uint64(xn_buf.data_ptr()),
                        ctypes.c_uint64(partials_buf.data_ptr()),
                        ctypes.c_uint64(wu_c.data_ptr()),
                        ctypes.c_uint64(mixed_out.data_ptr()),
                        ctypes.c_uint64(inj_out.data_ptr() if inj_out is not None else 0),
                        ctypes.c_int32(h),
                        ctypes.c_int32(r),
                        ctypes.c_int32(n_out),
                        ctypes.c_uint64(eff_ring_ptr),
                    ],
                    stream_ptr=eff_stream,
                )
            else:
                rt.launch(
                    "ck_qwen4_hc_norm_down_splitc_2r_smallm",
                    ((n_out + 1) // 2, c, 1),
                    (256, 1, 1),
                    [
                        ctypes.c_uint64(x_c.data_ptr()),
                        ctypes.c_uint64(nw_c.data_ptr()),
                        ctypes.c_uint64(wd_c.data_ptr()),
                        ctypes.c_uint64(wi_c.data_ptr() if wi_c is not None else 0),
                        ctypes.c_uint64(xn_buf.data_ptr()),
                        ctypes.c_uint64(partials_buf.data_ptr()),
                        ctypes.c_int32(m),
                        ctypes.c_int32(c),
                        ctypes.c_int32(h),
                        ctypes.c_int32(r),
                        ctypes.c_int32(1 if has_inject else 0),
                        ctypes.c_int32(1 if nw_c.dtype == torch.float32 else 0),
                        ctypes.c_int32(1 if norm_per_stream else 0),
                        ctypes.c_int32(1 if norm_add_one else 0),
                        ctypes.c_float(float(eps)),
                        ctypes.c_uint64(eff_ring_ptr),
                    ],
                    stream_ptr=eff_stream,
                )
                rt.launch(
                    "ck_qwen4_hc_up_gate_mix_splitc_smallm",
                    ((h + 3) // 4, 1, 1),
                    (256, 1, 1),
                    [
                        ctypes.c_uint64(xn_buf.data_ptr()),
                        ctypes.c_uint64(partials_buf.data_ptr()),
                        ctypes.c_uint64(wu_c.data_ptr()),
                        ctypes.c_uint64(mixed_out.data_ptr()),
                        ctypes.c_uint64(inj_out.data_ptr() if inj_out is not None else 0),
                        ctypes.c_int32(m),
                        ctypes.c_int32(h),
                        ctypes.c_int32(r),
                        ctypes.c_int32(n_out),
                        ctypes.c_uint64(eff_ring_ptr),
                    ],
                    stream_ptr=eff_stream,
                )
            return mixed_out, inj_out

        if (h % 8) == 0 and r <= 256 and (r % 8) == 0 and (c * h) >= 2048 and ((c * h) % 32) == 0 and m <= 16:
            # High-occupancy 3-launch path: 1) vectorized GroupedRMSNorm (4 CTAs),
            # 2) 1-row/CTA down+inject+SiLU (260 CTAs x 256 threads, 4x upfront uint4 loads),
            # 3) 4x upfront W_up + sigmoid mix reading 512 B lo_buf straight from L1.
            lo_buf = torch.empty((m, r), dtype=torch.bfloat16, device=dev)
            rt.launch(
                "ck_qwen4_hc_grouped_rmsnorm_v8",
                (c, m, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(x_c.data_ptr()),
                    ctypes.c_uint64(nw_c.data_ptr()),
                    ctypes.c_uint64(xn_buf.data_ptr()),
                    ctypes.c_int32(c),
                    ctypes.c_int32(h),
                    ctypes.c_int32(1 if nw_c.dtype == torch.float32 else 0),
                    ctypes.c_int32(1 if norm_per_stream else 0),
                    ctypes.c_int32(1 if norm_add_one else 0),
                    ctypes.c_float(float(eps)),
                ],
                stream_ptr=eff_stream,
            )
            rt.launch(
                "ck_qwen4_hc_down_inject_1row_bf16",
                (n_out, m, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(xn_buf.data_ptr()),
                    ctypes.c_uint64(wd_c.data_ptr()),
                    ctypes.c_uint64(wi_c.data_ptr() if wi_c is not None else 0),
                    ctypes.c_uint64(lo_buf.data_ptr()),
                    ctypes.c_uint64(inj_out.data_ptr() if inj_out is not None else 0),
                    ctypes.c_int32(c),
                    ctypes.c_int32(h),
                    ctypes.c_int32(r),
                    ctypes.c_int32(1 if has_inject else 0),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )
            rt.launch(
                "ck_qwen4_hc_up_gate_mix_v4",
                ((h + 1) // 2, m, 1),
                (64, 1, 1),
                [
                    ctypes.c_uint64(xn_buf.data_ptr()),
                    ctypes.c_uint64(lo_buf.data_ptr()),
                    ctypes.c_uint64(wu_c.data_ptr()),
                    ctypes.c_uint64(mixed_out.data_ptr()),
                    ctypes.c_int32(c),
                    ctypes.c_int32(h),
                    ctypes.c_int32(r),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )
            return mixed_out, inj_out

        lo_buf = torch.empty((m, r), dtype=torch.bfloat16, device=dev)
        if (c * h) <= 8192 and (h % 8) == 0:
            # 2-launch fast path: GroupedRMSNorm + [W_down; W_inject] + SiLU in Launch 1.
            rt.launch(
                "ck_qwen4_hc_norm_down_inject_smem",
                ((n_out + 1) // 2, m, 1),
                (128, 1, 1),
                [
                    ctypes.c_uint64(x_c.data_ptr()),
                    ctypes.c_uint64(nw_c.data_ptr()),
                    ctypes.c_uint64(wd_c.data_ptr()),
                    ctypes.c_uint64(wi_c.data_ptr() if wi_c is not None else 0),
                    ctypes.c_uint64(xn_buf.data_ptr()),
                    ctypes.c_uint64(lo_buf.data_ptr()),
                    ctypes.c_uint64(inj_out.data_ptr() if inj_out is not None else 0),
                    ctypes.c_int32(c),
                    ctypes.c_int32(h),
                    ctypes.c_int32(r),
                    ctypes.c_int32(1 if has_inject else 0),
                    ctypes.c_int32(1 if nw_c.dtype == torch.float32 else 0),
                    ctypes.c_int32(1 if norm_per_stream else 0),
                    ctypes.c_int32(1 if norm_add_one else 0),
                    ctypes.c_float(float(eps)),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )
        else:
            rt.launch(
                "ck_qwen4_hc_grouped_rmsnorm_gen",
                (m * c, 1, 1),
                (128, 1, 1),
                [
                    ctypes.c_uint64(x_c.data_ptr()),
                    ctypes.c_uint64(nw_c.data_ptr()),
                    ctypes.c_uint64(xn_buf.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(c),
                    ctypes.c_int32(h),
                    ctypes.c_int32(1 if nw_c.dtype == torch.float32 else 0),
                    ctypes.c_int32(1 if norm_per_stream else 0),
                    ctypes.c_int32(1 if norm_add_one else 0),
                    ctypes.c_float(float(eps)),
                ],
                stream_ptr=eff_stream,
            )
            rt.launch(
                "ck_qwen4_hc_down_inject_gen",
                ((n_out + 3) // 4, m, 1),
                (128, 1, 1),
                [
                    ctypes.c_uint64(xn_buf.data_ptr()),
                    ctypes.c_uint64(wd_c.data_ptr()),
                    ctypes.c_uint64(wi_c.data_ptr() if wi_c is not None else 0),
                    ctypes.c_uint64(lo_buf.data_ptr()),
                    ctypes.c_uint64(inj_out.data_ptr() if inj_out is not None else 0),
                    ctypes.c_int32(c),
                    ctypes.c_int32(h),
                    ctypes.c_int32(r),
                    ctypes.c_int32(1 if has_inject else 0),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )

        # Launch 2: W_up @ lo + sigmoid + stream mean mix.
        rt.launch(
            "ck_qwen4_hc_up_gate_mix",
            ((h + 3) // 4, m, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(xn_buf.data_ptr()),
                ctypes.c_uint64(lo_buf.data_ptr()),
                ctypes.c_uint64(wu_c.data_ptr()),
                ctypes.c_uint64(mixed_out.data_ptr()),
                ctypes.c_int32(c),
                ctypes.c_int32(h),
                ctypes.c_int32(r),
                ctypes.c_uint64(eff_ring_ptr),
            ],
            stream_ptr=eff_stream,
        )
    return mixed_out, inj_out


# =============================================================================
# 3. qwen4_hc_post_combine_bf16
# =============================================================================


def _validate_hc_post_combine_inputs(
    x: torch.Tensor,
    block_out: torch.Tensor,
    inject: torch.Tensor,
    out: torch.Tensor | None,
) -> tuple[tuple[int, ...], int, int, int]:
    if x.ndim < 3 or x.dtype != torch.bfloat16:
        raise ValueError(f"Expected x [..., C, H] bfloat16 with ndim >= 3, got {tuple(x.shape)} {x.dtype}")
    lead_shape = tuple(int(s) for s in x.shape[:-2])
    m = math.prod(lead_shape)
    c, h = int(x.shape[-2]), int(x.shape[-1])
    if block_out.shape != (*lead_shape, h) or block_out.dtype != torch.bfloat16:
        raise ValueError(
            f"block_out must be {(*lead_shape, h)} bfloat16, got {tuple(block_out.shape)} {block_out.dtype}"
        )
    if inject.shape != (*lead_shape, c) or inject.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"inject must be {(*lead_shape, c)} float32/bfloat16, got {tuple(inject.shape)} {inject.dtype}"
        )
    if out is not None and (out.shape != x.shape or out.dtype != torch.bfloat16 or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {tuple(x.shape)} bfloat16, got {tuple(out.shape)} {out.dtype}")
    return lead_shape, m, c, h


def qwen4_hc_post_combine_bf16_cpu(
    x: torch.Tensor,
    block_out: torch.Tensor,
    inject: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for Hyper-Connection post-combine (supports in-place ``out=x``)."""
    del stream_ptr
    _validate_hc_post_combine_inputs(x, block_out, inject, out)
    w = (2.0 * torch.sigmoid(inject.float())).to(torch.bfloat16).unsqueeze(-1)
    res = (x.float() + block_out.unsqueeze(-2).float() * w.float()).to(torch.bfloat16)
    if out is not None:
        out.copy_(res)
        return out
    return res


def qwen4_hc_post_combine_bf16_cuda(
    x: torch.Tensor,
    block_out: torch.Tensor,
    inject: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Single-launch fused Hyper-Connection post-combine (CUDA NVRTC, ``0 B`` spills)."""
    dev = assert_same_cuda_device(x, block_out, inject, out)
    _, m, c, h = _validate_hc_post_combine_inputs(x, block_out, inject, out)
    with _cuda_stream_scope(dev, stream_ptr, x, block_out, inject, out) as eff_stream:
        x_c = x.contiguous()
        b_c = block_out.contiguous()
        i_c = inject.contiguous()
        if out is None:
            out = torch.empty_like(x_c)
        if m == 0 or c == 0 or h == 0:
            return out
        n_work = (m * c * (h // 8)) if (h % 8) == 0 else (m * c * h)
        rt = _get_qwen4_decode_glue_runtime(dev)
        rt.launch(
            "ck_qwen4_hc_post_combine_bf16",
            ((n_work + 127) // 128, 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(x_c.data_ptr()),
                ctypes.c_uint64(b_c.data_ptr()),
                ctypes.c_uint64(i_c.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(c),
                ctypes.c_int32(h),
                ctypes.c_int32(1 if i_c.dtype == torch.float32 else 0),
            ],
            stream_ptr=eff_stream,
        )
    return out


# =============================================================================
# 4. qwen4_moe_weighted_scatter_bf16
# =============================================================================


def _validate_moe_scatter_inputs(
    down_out: torch.Tensor,
    slot_map: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: torch.Tensor | None,
    shared_gate: torch.Tensor | None,
    out: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    if down_out.ndim != 2 or down_out.dtype != torch.bfloat16:
        raise ValueError(f"down_out must be 2D [M_active, H] bfloat16, got {tuple(down_out.shape)} {down_out.dtype}")
    m_active, h = int(down_out.shape[0]), int(down_out.shape[1])
    if slot_map.ndim != 2 or slot_map.dtype != torch.int32:
        raise ValueError(f"slot_map must be 2D [M, topk] int32, got {tuple(slot_map.shape)} {slot_map.dtype}")
    m, topk = int(slot_map.shape[0]), int(slot_map.shape[1])
    if topk_weights.shape != (m, topk) or topk_weights.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"topk_weights must be ({m}, {topk}) float32/bfloat16, got {tuple(topk_weights.shape)} {topk_weights.dtype}"
        )
    if shared_gate is not None and shared_out is None:
        raise ValueError("shared_gate cannot be provided without shared_out")
    if shared_out is not None and (shared_out.shape != (m, h) or shared_out.dtype != torch.bfloat16):
        raise ValueError(
            f"shared_out must be ({m}, {h}) bfloat16, got {tuple(shared_out.shape)} {shared_out.dtype}"
        )
    if shared_gate is not None and (
        shared_gate.numel() != m or shared_gate.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            f"shared_gate must have {m} float32/bfloat16 elements, got {tuple(shared_gate.shape)} {shared_gate.dtype}"
        )
    if out is not None and (out.shape != (m, h) or out.dtype != torch.bfloat16 or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous ({m}, {h}) bfloat16, got {tuple(out.shape)} {out.dtype}")
    return m, m_active, topk, h


def qwen4_moe_weighted_scatter_bf16_cpu(
    down_out: torch.Tensor,
    slot_map: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for MoE weighted scatter with optional gated shared-expert add."""
    del stream_ptr
    m, m_active, _topk, h = _validate_moe_scatter_inputs(
        down_out, slot_map, topk_weights, shared_out, shared_gate, out
    )
    res = torch.zeros((m, h), dtype=torch.float32, device=down_out.device)
    if m > 0 and h > 0:
        valid = (slot_map >= 0) & (slot_map < m_active)
        safe_idx = slot_map.clamp(0, max(0, m_active - 1)).long()
        if m_active > 0:
            gathered = down_out[safe_idx].float()  # [M, topk, H]
            weighted = gathered * topk_weights.float().unsqueeze(-1)
            res = torch.where(valid.unsqueeze(-1), weighted, 0.0).sum(dim=1)
        res_bf = res.to(torch.bfloat16)
        if shared_out is not None:
            if shared_gate is not None:
                s = torch.sigmoid(shared_gate.reshape(m, 1).float()).to(torch.bfloat16)
                sh = (shared_out.float() * s.float()).to(torch.bfloat16)
            else:
                sh = shared_out
            res_bf = (res_bf.float() + sh.float()).to(torch.bfloat16)
    else:
        res_bf = res.to(torch.bfloat16)
    if out is not None:
        out.copy_(res_bf)
        return out
    return res_bf


def qwen4_moe_weighted_scatter_bf16_cuda(
    down_out: torch.Tensor,
    slot_map: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Single-launch fused MoE weighted scatter + optional shared add (CUDA NVRTC, ``0 B`` spills)."""
    dev = assert_same_cuda_device(down_out, slot_map, topk_weights, shared_out, shared_gate, out)
    m, m_active, topk, h = _validate_moe_scatter_inputs(
        down_out, slot_map, topk_weights, shared_out, shared_gate, out
    )
    with _cuda_stream_scope(dev, stream_ptr, down_out, slot_map, topk_weights, shared_out, shared_gate, out) as eff_stream:
        if out is None:
            out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
        if m == 0 or h == 0:
            return out
        dn_c = down_out.contiguous()
        sm_c = slot_map.contiguous()
        tw_c = topk_weights.contiguous()
        so_c = shared_out.contiguous() if shared_out is not None else None
        sg_c = shared_gate.reshape(m).contiguous() if shared_gate is not None else None
        n_work = (h // 4) if (h % 4) == 0 else h
        blk_x = 32 if ((h % 4) == 0 and m <= 8) else 128
        rt = _get_qwen4_decode_glue_runtime(dev)
        rt.launch(
            "ck_qwen4_moe_weighted_scatter_bf16",
            ((n_work + blk_x - 1) // blk_x, m, 1),
            (blk_x, 1, 1),
            [
                ctypes.c_uint64(dn_c.data_ptr()),
                ctypes.c_uint64(sm_c.data_ptr()),
                ctypes.c_uint64(tw_c.data_ptr()),
                ctypes.c_uint64(so_c.data_ptr() if so_c is not None else 0),
                ctypes.c_uint64(sg_c.data_ptr() if sg_c is not None else 0),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(m_active),
                ctypes.c_int32(topk),
                ctypes.c_int32(h),
                ctypes.c_int32(1 if tw_c.dtype == torch.float32 else 0),
                ctypes.c_int32(1 if (sg_c is not None and sg_c.dtype == torch.float32) else 0),
            ],
            stream_ptr=eff_stream,
        )
    return out


def _validate_moe_postmix(down_out, slot_map, topk_weights, shared_out, shared_gate, x, inject, out):
    m, active, topk, h = _validate_moe_scatter_inputs(
        down_out, slot_map, topk_weights, shared_out, shared_gate, None
    )
    if not 1 <= m <= 16 or shared_out is None or shared_gate is None:
        raise ValueError("Expected 1..16 tokens with shared expert outputs and gate logits")
    if x.ndim < 3 or math.prod(x.shape[:-2]) != m or x.shape[-1] != h:
        raise ValueError("Residual must have shape [..., C, H] matching the routed tokens")
    _validate_hc_post_combine_inputs(x, shared_out.view(*x.shape[:-2], h), inject, out)
    return m, active, topk, h, x.shape[-2]


def qwen4_moe_shared_hc_postmix_cpu(
    down_out: torch.Tensor, slot_map: torch.Tensor, topk_weights: torch.Tensor,
    shared_out: torch.Tensor, shared_gate: torch.Tensor, x: torch.Tensor, inject: torch.Tensor,
    *, out: torch.Tensor | None = None, stream_ptr: int | None = None,
) -> torch.Tensor:
    """Reference for routed reduction, shared gating and HC residual injection."""
    _validate_moe_postmix(down_out, slot_map, topk_weights, shared_out, shared_gate, x, inject, out)
    block = qwen4_moe_weighted_scatter_bf16_cpu(
        down_out, slot_map, topk_weights, shared_out=shared_out, shared_gate=shared_gate
    )
    return qwen4_hc_post_combine_bf16_cpu(x, block.view(*x.shape[:-2], x.shape[-1]), inject, out=out)


def qwen4_moe_shared_hc_postmix_cuda(
    down_out: torch.Tensor, slot_map: torch.Tensor, topk_weights: torch.Tensor,
    shared_out: torch.Tensor, shared_gate: torch.Tensor, x: torch.Tensor, inject: torch.Tensor,
    *, out: torch.Tensor | None = None, stream_ptr: int | None = None,
) -> torch.Tensor:
    """Combine compact expert rows directly into the HC residual, optionally in place."""
    inputs = (down_out, slot_map, topk_weights, shared_out, shared_gate, x, inject)
    dev = assert_same_cuda_device(*inputs, out)
    m, active, topk, h, c = _validate_moe_postmix(*inputs, out)
    with _cuda_stream_scope(dev, stream_ptr, *inputs, out) as stream:
        if out is None:
            out = torch.empty(x.shape, dtype=x.dtype, device=dev)
        if h == 0 or c == 0:
            return out
        buffers = [t.contiguous() for t in inputs] + [out]
        modes = [_DTYPE_TO_MODE[t.dtype] for t in (topk_weights, shared_gate, inject)]
        _get_qwen4_decode_glue_runtime(dev).launch(
            "ck_qwen4_moe_shared_hc_postmix",
            ((h + 63) // 64, m, 1), (64, 1, 1),
            [ctypes.c_uint64(t.data_ptr()) for t in buffers]
            + [ctypes.c_int32(v) for v in (active, topk, h, c, *modes)],
            stream_ptr=stream,
        )
    return out


# =============================================================================
# 5. qwen4_swiglu_quant_g32_i8
# =============================================================================


def _validate_swiglu_quant_g32_inputs(
    gate: torch.Tensor,
    up: torch.Tensor | None,
    out_i8x4: torch.Tensor | None,
    out_sc: torch.Tensor | None,
) -> tuple[int, int, bool]:
    if gate.ndim < 2 or gate.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Expected gate [..., I] or [..., 2*I] fp16/bf16/fp32, got {tuple(gate.shape)} {gate.dtype}")
    m = math.prod(int(s) for s in gate.shape[:-1])
    if up is not None:
        if up.shape != gate.shape or up.dtype != gate.dtype:
            raise ValueError(f"up must match gate shape/dtype {tuple(gate.shape)} {gate.dtype}, got {tuple(up.shape)} {up.dtype}")
        i_dim = int(gate.shape[-1])
        fused = False
    else:
        last = int(gate.shape[-1])
        if (last % 2) != 0:
            raise ValueError(f"When up is None, gate last dim must be even (2*I), got {last}")
        i_dim = last // 2
        fused = True
    if i_dim <= 0 or (i_dim % 32) != 0:
        raise ValueError(f"Intermediate size I must be a positive multiple of 32, got {i_dim}")
    n_groups = i_dim // 32
    if out_i8x4 is not None and (
        out_i8x4.shape != (m, i_dim // 4) or out_i8x4.dtype != torch.int32 or not out_i8x4.is_contiguous()
    ):
        raise ValueError(
            f"out_i8x4 must be contiguous int32 ({m}, {i_dim // 4}), got {tuple(out_i8x4.shape)} {out_i8x4.dtype}"
        )
    if out_sc is not None and (
        out_sc.shape != (m, n_groups) or out_sc.dtype != torch.float32 or not out_sc.is_contiguous()
    ):
        raise ValueError(
            f"out_sc must be contiguous float32 ({m}, {n_groups}), got {tuple(out_sc.shape)} {out_sc.dtype}"
        )
    return m, i_dim, fused


def qwen4_swiglu_quant_g32_i8_cpu(
    gate: torch.Tensor,
    up: torch.Tensor | None = None,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    stream_ptr: int | None = None,
    int8_weights: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference for fused SwiGLU + group-32 INT8 activation quantization."""
    del stream_ptr
    m, i_dim, fused = _validate_swiglu_quant_g32_inputs(gate, up, out_i8x4, out_sc)
    if fused:
        gu = gate.reshape(m, 2 * i_dim).float()
        g_f, u_f = gu[:, :i_dim], gu[:, i_dim:]
    else:
        assert up is not None
        g_f = gate.reshape(m, i_dim).float()
        u_f = up.reshape(m, i_dim).float()
    y = torch.nn.functional.silu(g_f) * u_f
    qi, sc = _quant_act_g32_i8_ref_tensor(y, 1.0 / (16129.0 if int8_weights else 127.0))
    if out_i8x4 is not None:
        out_i8x4.copy_(qi)
        qi = out_i8x4
    if out_sc is not None:
        out_sc.copy_(sc)
        sc = out_sc
    return qi, sc


def qwen4_swiglu_quant_g32_i8_cuda(
    gate: torch.Tensor,
    up: torch.Tensor | None = None,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    stream_ptr: int | None = None,
    int8_weights: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused SwiGLU + group-32 INT8 quantizer (CUDA NVRTC, ``0 B`` spills)."""
    dev = assert_same_cuda_device(gate, up, out_i8x4, out_sc)
    m, i_dim, fused = _validate_swiglu_quant_g32_inputs(gate, up, out_i8x4, out_sc)
    n_groups = i_dim // 32
    with _cuda_stream_scope(dev, stream_ptr, gate, up, out_i8x4, out_sc) as eff_stream:
        if out_i8x4 is None:
            out_i8x4 = torch.empty((m, i_dim // 4), dtype=torch.int32, device=dev)
        if out_sc is None:
            out_sc = torch.empty((m, n_groups), dtype=torch.float32, device=dev)
        if m == 0:
            return out_i8x4, out_sc
        g_c = gate.contiguous()
        u_c = up.contiguous() if up is not None else None
        total_g = m * n_groups
        rt = _get_qwen4_decode_glue_runtime(dev)
        rt.launch(
            "ck_qwen4_swiglu_quant_g32_i8",
            ((total_g + 3) // 4, 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(g_c.data_ptr()),
                ctypes.c_uint64(u_c.data_ptr() if u_c is not None else 0),
                ctypes.c_uint64(out_i8x4.data_ptr()),
                ctypes.c_uint64(out_sc.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(i_dim),
                ctypes.c_int32(_DTYPE_TO_MODE[g_c.dtype]),
                ctypes.c_int32(1 if fused else 0),
                ctypes.c_float(1.0 / (16129.0 if int8_weights else 127.0)),
            ],
            stream_ptr=eff_stream,
        )
    return out_i8x4, out_sc


def qwen4_moe_swiglu_quant_g32_cpu(
    gate: torch.Tensor, up: torch.Tensor | None = None, *,
    int8_weights: bool = False, stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return INT8 rows and amax/127 scales. W8 weights need an extra factor of 1/127."""
    packed, scales = qwen4_swiglu_quant_g32_i8_cpu(gate, up, int8_weights=int8_weights)
    return packed.view(torch.int8), scales


def qwen4_moe_swiglu_quant_g32_cuda(
    gate: torch.Tensor, up: torch.Tensor | None = None, *,
    int8_weights: bool = False, stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize concatenated or separate gate/up projections in one launch."""
    packed, scales = qwen4_swiglu_quant_g32_i8_cuda(gate, up, int8_weights=int8_weights, stream_ptr=stream_ptr)
    return packed.view(torch.int8), scales


# =============================================================================
# 6. qwen4_gdn_norm_gate_quant_g32_i8
# =============================================================================


def _validate_gdn_norm_gate_quant_inputs(
    core_out: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out_i8x4: torch.Tensor | None,
    out_sc: torch.Tensor | None,
) -> tuple[int, int, int]:
    if core_out.ndim < 3 or core_out.dtype not in _DTYPE_TO_MODE:
        raise ValueError(
            f"core_out must be [..., H_v, D_v] fp16/bf16/fp32, got {tuple(core_out.shape)} {core_out.dtype}"
        )
    m = math.prod(int(s) for s in core_out.shape[:-2])
    h_v, d_v = int(core_out.shape[-2]), int(core_out.shape[-1])
    if h_v <= 0 or d_v <= 0 or (d_v % 32) != 0:
        raise ValueError(f"Expected H_v > 0 and D_v positive multiple of 32, got H_v={h_v}, D_v={d_v}")
    if z.numel() != m * h_v * d_v or z.dtype not in _DTYPE_TO_MODE:
        raise ValueError(
            f"z must have {m * h_v * d_v} fp16/bf16/fp32 elements, got {tuple(z.shape)} {z.dtype}"
        )
    if weight.shape != (d_v,) or weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"weight must be ({d_v},) bfloat16/float32, got {tuple(weight.shape)} {weight.dtype}")
    k_flat = h_v * d_v
    if out_i8x4 is not None and (
        out_i8x4.shape != (m, k_flat // 4) or out_i8x4.dtype != torch.int32 or not out_i8x4.is_contiguous()
    ):
        raise ValueError(
            f"out_i8x4 must be contiguous int32 ({m}, {k_flat // 4}), got {tuple(out_i8x4.shape)} {out_i8x4.dtype}"
        )
    if out_sc is not None and (
        out_sc.shape != (m, k_flat // 32) or out_sc.dtype != torch.float32 or not out_sc.is_contiguous()
    ):
        raise ValueError(
            f"out_sc must be contiguous float32 ({m}, {k_flat // 32}), got {tuple(out_sc.shape)} {out_sc.dtype}"
        )
    return m, h_v, d_v


def qwen4_gdn_norm_gate_quant_g32_i8_cpu(
    core_out: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    out_bf16: bool = False,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU reference for fused GDN sigmoid-gated RMSNorm (plain weight, NO +1) + G32 INT8 quant."""
    del stream_ptr
    m, h_v, d_v = _validate_gdn_norm_gate_quant_inputs(core_out, z, weight, out_i8x4, out_sc)
    x_f = core_out.reshape(m, h_v, d_v).float()
    z_f = z.reshape(m, h_v, d_v).float()
    inv_rms = 1.0 / torch.sqrt((x_f * x_f).mean(dim=-1, keepdim=True) + float(eps))
    y = (x_f * inv_rms * weight.float().view(1, 1, d_v)) * torch.sigmoid(z_f)
    y_flat = y.reshape(m, h_v * d_v)
    qi, sc = _quant_act_g32_i8_ref_tensor(y_flat)
    if out_i8x4 is not None:
        out_i8x4.copy_(qi)
        qi = out_i8x4
    if out_sc is not None:
        out_sc.copy_(sc)
        sc = out_sc
    if out_bf16:
        return qi, sc, y_flat.to(torch.bfloat16)
    return qi, sc


def qwen4_gdn_norm_gate_quant_g32_i8_cuda(
    core_out: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    out_bf16: bool = False,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch fused GDN sigmoid-gated RMSNorm + G32 INT8 quantizer (CUDA NVRTC, ``0 B`` spills)."""
    dev = assert_same_cuda_device(core_out, z, weight, out_i8x4, out_sc)
    m, h_v, d_v = _validate_gdn_norm_gate_quant_inputs(core_out, z, weight, out_i8x4, out_sc)
    k_flat = h_v * d_v
    with _cuda_stream_scope(dev, stream_ptr, core_out, z, weight, out_i8x4, out_sc) as eff_stream:
        if out_i8x4 is None:
            out_i8x4 = torch.empty((m, k_flat // 4), dtype=torch.int32, device=dev)
        if out_sc is None:
            out_sc = torch.empty((m, k_flat // 32), dtype=torch.float32, device=dev)
        y_bf16 = torch.empty((m, k_flat), dtype=torch.bfloat16, device=dev) if out_bf16 else None
        if m == 0:
            return (out_i8x4, out_sc, y_bf16) if y_bf16 is not None else (out_i8x4, out_sc)
        x_c = core_out.reshape(m * h_v, d_v).contiguous()
        z_c = z.reshape(m * h_v, d_v).contiguous()
        w_c = weight.contiguous()
        rt = _get_qwen4_decode_glue_runtime(dev)
        rt.launch(
            "ck_qwen4_gdn_norm_gate_quant_g32_i8",
            (m * h_v, 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(x_c.data_ptr()),
                ctypes.c_uint64(z_c.data_ptr()),
                ctypes.c_uint64(w_c.data_ptr()),
                ctypes.c_uint64(out_i8x4.data_ptr()),
                ctypes.c_uint64(out_sc.data_ptr()),
                ctypes.c_uint64(y_bf16.data_ptr() if y_bf16 is not None else 0),
                ctypes.c_int32(m),
                ctypes.c_int32(h_v),
                ctypes.c_int32(d_v),
                ctypes.c_int32(_DTYPE_TO_MODE[x_c.dtype]),
                ctypes.c_int32(_DTYPE_TO_MODE[z_c.dtype]),
                ctypes.c_int32(1 if w_c.dtype == torch.float32 else 0),
                ctypes.c_float(float(eps)),
            ],
            stream_ptr=eff_stream,
        )
    if y_bf16 is not None:
        return out_i8x4, out_sc, y_bf16
    return out_i8x4, out_sc


# =============================================================================
# 7. qwen4_qsa_qknorm_rope_kv_bf16
# =============================================================================


def _validate_qsa_qknorm_rope_kv_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rope_cos_sin: torch.Tensor,
    k_cache: torch.Tensor | None,
    v_cache: torch.Tensor | None,
    kv_pos: torch.Tensor | None,
    *,
    num_heads: int | None,
    num_kv_heads: int | None,
    head_dim: int | None,
    rotary_dim: int,
    q_gate_split: bool,
) -> tuple[int, int, int, int, int, bool]:
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError(f"q, k, v must be bfloat16, got {q.dtype}, {k.dtype}, {v.dtype}")
    if q_norm_weight.ndim != 1 or k_norm_weight.ndim != 1:
        raise ValueError("q_norm_weight and k_norm_weight must be 1D [D]")
    if q_norm_weight.dtype not in (torch.bfloat16, torch.float32) or k_norm_weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("q_norm_weight and k_norm_weight must be bfloat16/float32")
    d = int(q_norm_weight.shape[0]) if head_dim is None else int(head_dim)
    if int(q_norm_weight.shape[0]) != d or int(k_norm_weight.shape[0]) != d:
        raise ValueError(f"q_norm_weight/k_norm_weight must match head_dim={d}")
    if d <= 0 or d > 1024:
        raise ValueError(f"head_dim must be in [1, 1024], got {d}")
    if rotary_dim < 0 or (rotary_dim % 2) != 0 or rotary_dim > d or rotary_dim > 512:
        raise ValueError(f"rotary_dim must be even in [0, min(D, 512)], got {rotary_dim}")

    batch = kv_pos.numel() if kv_pos is not None else 1
    if not 1 <= batch <= 16:
        raise ValueError("Expected one position per slot for 1 to 16 slots")
    q_stride = 2 * d if q_gate_split else d
    if (q.numel() % q_stride) != 0:
        raise ValueError(f"q.numel()={q.numel()} not divisible by per-head width {q_stride}")
    h_q = (q.numel() // (batch * q_stride)) if num_heads is None else int(num_heads)
    if q.numel() != batch * h_q * q_stride:
        raise ValueError(f"q.numel()={q.numel()} != H_q*width ({h_q * q_stride})")

    if (k.numel() % d) != 0 or v.numel() != k.numel():
        raise ValueError(f"k/v numel ({k.numel()}/{v.numel()}) must match H_kv * D (D={d})")
    h_kv = (k.numel() // (batch * d)) if num_kv_heads is None else int(num_kv_heads)
    if k.numel() != batch * h_kv * d:
        raise ValueError(f"k.numel()={k.numel()} != H_kv*D ({h_kv * d})")

    if (k_cache is None) != (v_cache is None):
        raise ValueError("k_cache and v_cache must either both be provided or both be None")
    cap = 0
    if k_cache is not None:
        assert v_cache is not None
        if (
            k_cache.ndim != 4
            or k_cache.shape[0] not in (1, batch)
            or int(k_cache.shape[1]) != h_kv
            or int(k_cache.shape[3]) != d
            or k_cache.dtype != torch.bfloat16
            or not k_cache.is_contiguous()
        ):
            raise ValueError(
                f"k_cache must be contiguous [B, {h_kv}, cap, {d}] bfloat16, got {tuple(k_cache.shape)} {k_cache.dtype}"
            )
        if v_cache.shape != k_cache.shape or v_cache.dtype != torch.bfloat16 or not v_cache.is_contiguous():
            raise ValueError(f"v_cache must match k_cache {tuple(k_cache.shape)} bfloat16")
        cap = int(k_cache.shape[2])

    half_rot = rotary_dim // 2
    if rope_cos_sin.dtype != torch.float32:
        raise ValueError(f"rope_cos_sin must be float32, got {rope_cos_sin.dtype}")
    if batch > 1:
        if rope_cos_sin.shape != (batch, 2, half_rot):
            raise ValueError("Batched decode requires per-slot cos/sin [B, 2, rotary_dim/2]")
        rope_is_table = False
        rope_cap = batch
    elif rope_cos_sin.shape in ((2, half_rot), (rotary_dim,)):
        rope_is_table = False
        rope_cap = 1
    elif (
        (rope_cos_sin.ndim == 3 and tuple(int(s) for s in rope_cos_sin.shape[1:]) == (2, half_rot))
        or (rope_cos_sin.ndim == 2 and int(rope_cos_sin.shape[1]) == rotary_dim)
    ):
        rope_is_table = True
        rope_cap = int(rope_cos_sin.shape[0])
        if rope_cap <= 0:
            raise ValueError("rope_cos_sin table must have positive capacity")
    else:
        raise ValueError(
            f"rope_cos_sin must have shape (2, {half_rot}), ({rotary_dim},), "
            f"(cap, 2, {half_rot}), or (cap, {rotary_dim}); got {tuple(rope_cos_sin.shape)}"
        )

    if (k_cache is not None or rope_is_table) and kv_pos is None:
        raise ValueError("kv_pos is required when k_cache/v_cache or table-indexed rope_cos_sin is used")
    if kv_pos is not None and (kv_pos.dtype not in (torch.int64, torch.int32)):
        raise ValueError(f"kv_pos must be int64/int32, got {tuple(kv_pos.shape)} {kv_pos.dtype}")
    return h_q, h_kv, d, cap, rope_cap, rope_is_table


def qwen4_qsa_qknorm_rope_kv_bf16_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rope_cos_sin: torch.Tensor,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    kv_pos: torch.Tensor | None = None,
    *,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    rotary_dim: int = 64,
    eps: float = 1e-6,
    norm_add_one: bool = True,
    q_gate_split: bool = False,
    return_kv: bool = False,
    stream_ptr: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """CPU reference for fused QSA QK-Norm + partial RoPE + optional gate split & KV cache update."""
    del stream_ptr
    h_q, h_kv, d, cap, rope_cap, rope_is_table = _validate_qsa_qknorm_rope_kv_inputs(
        q, k, v, q_norm_weight, k_norm_weight, rope_cos_sin, k_cache, v_cache, kv_pos,
        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        rotary_dim=rotary_dim, q_gate_split=q_gate_split,
    )
    batch = kv_pos.numel() if kv_pos is not None else 1
    pos = kv_pos.flatten().long() if kv_pos is not None else None
    half_rot = rotary_dim // 2
    cs = rope_cos_sin.reshape(rope_cap, 2, half_rot)
    if rope_is_table:
        cs = cs.index_select(0, pos.clamp(0, rope_cap - 1))
    cos_v, sin_v = cs[:, :1], cs[:, 1:]

    def _norm_rope(x_h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x_h.float()
        inv_rms = 1.0 / torch.sqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))
        wf = w.float() + (1.0 if norm_add_one else 0.0)
        normed = (xf * inv_rms * wf.unsqueeze(0)).to(torch.bfloat16).float()
        out = normed.clone()
        if half_rot > 0:
            x0 = normed[..., :half_rot]
            x1 = normed[..., half_rot:rotary_dim]
            out[..., :half_rot] = x0 * cos_v - x1 * sin_v
            out[..., half_rot:rotary_dim] = x0 * sin_v + x1 * cos_v
        return out.to(torch.bfloat16)

    if q_gate_split:
        qg = q.reshape(batch, h_q, 2 * d)
        q_part = qg[..., :d]
        gate_out = qg[..., d:].reshape(batch, 1, h_q * d).contiguous()
    else:
        q_part = q.reshape(batch, h_q, d)
        gate_out = None

    xq_out = _norm_rope(q_part, q_norm_weight).view(batch, h_q, 1, d)
    xk_out = _norm_rope(k.reshape(batch, h_kv, d), k_norm_weight).view(batch, h_kv, 1, d)
    xv_out = v.reshape(batch, h_kv, 1, d).contiguous()

    if k_cache is not None:
        valid = torch.arange(batch)[(pos >= 0) & (pos < cap)]
        slots = valid if k_cache.size(0) == batch else torch.zeros_like(valid)
        k_cache[slots, :, pos[valid]] = xk_out[valid, :, 0]
        v_cache[slots, :, pos[valid]] = xv_out[valid, :, 0]

    if batch > 1 and (k_cache.size(0) if k_cache is not None else q.size(0)) == 1:
        xq_out = xq_out.transpose(0, 2).contiguous()
        xk_out = xk_out.transpose(0, 2).contiguous()
        xv_out = xv_out.transpose(0, 2).contiguous()
        if gate_out is not None:
            gate_out = gate_out.transpose(0, 1)

    if q_gate_split and return_kv:
        assert gate_out is not None
        return xq_out, gate_out, xk_out, xv_out
    if q_gate_split:
        assert gate_out is not None
        return xq_out, gate_out
    if return_kv:
        return xq_out, xk_out, xv_out
    return xq_out


def qwen4_qsa_qknorm_rope_kv_bf16_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rope_cos_sin: torch.Tensor,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    kv_pos: torch.Tensor | None = None,
    *,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    rotary_dim: int = 64,
    eps: float = 1e-6,
    norm_add_one: bool = True,
    q_gate_split: bool = False,
    return_kv: bool = False,
    stream_ptr: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Single-launch fused QSA QK-Norm + partial RoPE + KV cache update (CUDA NVRTC, ``0 B`` spills)."""
    dev = assert_same_cuda_device(
        q, k, v, q_norm_weight, k_norm_weight, rope_cos_sin, k_cache, v_cache, kv_pos
    )
    h_q, h_kv, d, cap, rope_cap, rope_is_table = _validate_qsa_qknorm_rope_kv_inputs(
        q, k, v, q_norm_weight, k_norm_weight, rope_cos_sin, k_cache, v_cache, kv_pos,
        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        rotary_dim=rotary_dim, q_gate_split=q_gate_split,
    )
    with _cuda_stream_scope(
        dev, stream_ptr, q, k, v, q_norm_weight, k_norm_weight, rope_cos_sin, k_cache, v_cache, kv_pos
    ) as eff_stream:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        qw_c = q_norm_weight.contiguous()
        kw_c = k_norm_weight.contiguous()
        cs_c = rope_cos_sin.contiguous()
        pos_c = kv_pos.contiguous() if kv_pos is not None else None

        batch = kv_pos.numel() if kv_pos is not None else 1
        slots = k_cache.size(0) if k_cache is not None else q.size(0)
        rows = batch if slots == 1 else 1
        batch //= rows
        xq_out = torch.empty((batch, h_q, rows, d), dtype=torch.bfloat16, device=dev)
        gate_out = torch.empty((batch, rows, h_q * d), dtype=torch.bfloat16, device=dev) if q_gate_split else None
        xk_out = torch.empty((batch, h_kv, rows, d), dtype=torch.bfloat16, device=dev) if return_kv else None
        xv_out = torch.empty((batch, h_kv, rows, d), dtype=torch.bfloat16, device=dev) if return_kv else None

        rt = _get_qwen4_decode_glue_runtime(dev)
        rt.launch(
            "ck_qwen4_qsa_qknorm_rope_kv_bf16",
            (h_q + h_kv, rows, batch),
            (256, 1, 1),
            [
                ctypes.c_uint64(q_c.data_ptr()),
                ctypes.c_uint64(k_c.data_ptr()),
                ctypes.c_uint64(v_c.data_ptr()),
                ctypes.c_uint64(qw_c.data_ptr()),
                ctypes.c_uint64(kw_c.data_ptr()),
                ctypes.c_uint64(cs_c.data_ptr()),
                ctypes.c_uint64(pos_c.data_ptr() if pos_c is not None else 0),
                ctypes.c_uint64(xq_out.data_ptr()),
                ctypes.c_uint64(gate_out.data_ptr() if gate_out is not None else 0),
                ctypes.c_uint64(k_cache.data_ptr() if k_cache is not None else 0),
                ctypes.c_uint64(v_cache.data_ptr() if v_cache is not None else 0),
                ctypes.c_uint64(xk_out.data_ptr() if xk_out is not None else 0),
                ctypes.c_uint64(xv_out.data_ptr() if xv_out is not None else 0),
                ctypes.c_int32(h_q),
                ctypes.c_int32(h_kv),
                ctypes.c_int32(d),
                ctypes.c_int32(int(rotary_dim)),
                ctypes.c_int32(cap),
                ctypes.c_int32(rope_cap),
                ctypes.c_int32(1 if q_gate_split else 0),
                ctypes.c_int32(1 if rope_is_table else 0),
                ctypes.c_int32(1 if qw_c.dtype == torch.float32 else 0),
                ctypes.c_int32(1 if kw_c.dtype == torch.float32 else 0),
                ctypes.c_int32(1 if (pos_c is not None and pos_c.dtype == torch.int64) else 0),
                ctypes.c_int32(1 if norm_add_one else 0),
                ctypes.c_float(float(eps)),
            ],
            stream_ptr=eff_stream,
        )

    if q_gate_split and return_kv:
        assert gate_out is not None and xk_out is not None and xv_out is not None
        return xq_out, gate_out, xk_out, xv_out
    if q_gate_split:
        assert gate_out is not None
        return xq_out, gate_out
    if return_kv:
        assert xk_out is not None and xv_out is not None
        return xq_out, xk_out, xv_out
    return xq_out


# =============================================================================
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# =============================================================================

_BF16_ONLY = frozenset({torch.bfloat16})
_BF16_F32 = frozenset({torch.bfloat16, torch.float32})
_FLOAT_ALL = frozenset({torch.float16, torch.bfloat16, torch.float32})
_INT_POS = frozenset({torch.int32, torch.int64})

_QSA_INDEXER_PARAMS = {
    "k_raw_new": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "k_raw_cache": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "pos_raw_cache": ParamConstraint(dtypes=frozenset({torch.int64}), shape_rules=()),
    "k_pool_cache": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "k_ln_weight": ParamConstraint(dtypes=_BF16_F32, shape_rules=()),
    "inv_freq": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
    "kv_pos": ParamConstraint(dtypes=_INT_POS, shape_rules=()),
    "rope_pos": ParamConstraint(dtypes=_INT_POS, shape_rules=()),
}
register_nvrtc_op(
    "qwen4_qsa_indexer_update_step_bf16",
    cuda_fn=qwen4_qsa_indexer_update_step_bf16_cuda,
    cpu_fn=qwen4_qsa_indexer_update_step_bf16_cpu,
    cuda_constraints=FunctionConstraints(params=_QSA_INDEXER_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_QSA_INDEXER_PARAMS, default_devices={"cpu"}),
)

_HC_W8A8_PARAMS = {
    "x": ParamConstraint(dtypes=_BF16_ONLY),
    "hc_norm_w": ParamConstraint(dtypes=_BF16_F32),
    **{name: ParamConstraint(dtypes=frozenset({torch.int8})) for name in ("w_down_q", "w_up_q")},
    **{name: ParamConstraint(dtypes=packed._FLOAT) for name in ("w_down_amax", "w_up_amax")},
}
register_nvrtc_op(
    "qwen4_hc_pre_mix_w8a8_g32",
    cuda_fn=qwen4_hc_pre_mix_w8a8_g32_cuda,
    cpu_fn=qwen4_hc_pre_mix_w8a8_g32_cpu,
    cuda_constraints=FunctionConstraints(params=_HC_W8A8_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_HC_W8A8_PARAMS, default_devices={"cpu"}),
)

_HC_FP8_PARAMS = {
    "x": ParamConstraint(dtypes=_BF16_ONLY),
    "hc_norm_w": ParamConstraint(dtypes=_BF16_F32),
    **{name: ParamConstraint(dtypes=frozenset({torch.uint8, torch.float8_e4m3fn}))
       for name in ("w_down_q", "w_up_q")},
    **{name: ParamConstraint(dtypes=packed._FLOAT) for name in ("w_down_s", "w_up_s")},
}
register_nvrtc_op(
    "qwen4_hc_pre_mix_fp8",
    cuda_fn=qwen4_hc_pre_mix_fp8_cuda,
    cpu_fn=qwen4_hc_pre_mix_fp8_cpu,
    cuda_constraints=FunctionConstraints(params=_HC_FP8_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_HC_FP8_PARAMS, default_devices={"cpu"}),
)

_HC_PRE_MIX_PARAMS = {
    "x": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "norm_weight": ParamConstraint(dtypes=_BF16_F32, shape_rules=()),
    "w_down_or_cat": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "w_up": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
}
register_nvrtc_op(
    "qwen4_hc_pre_mix_bf16",
    cuda_fn=qwen4_hc_pre_mix_bf16_cuda,
    cpu_fn=qwen4_hc_pre_mix_bf16_cpu,
    cuda_constraints=FunctionConstraints(params=_HC_PRE_MIX_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_HC_PRE_MIX_PARAMS, default_devices={"cpu"}),
)

_HC_POST_COMBINE_PARAMS = {
    "x": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "block_out": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "inject": ParamConstraint(dtypes=_BF16_F32, shape_rules=()),
}
register_nvrtc_op(
    "qwen4_hc_post_combine_bf16",
    cuda_fn=qwen4_hc_post_combine_bf16_cuda,
    cpu_fn=qwen4_hc_post_combine_bf16_cpu,
    cuda_constraints=FunctionConstraints(params=_HC_POST_COMBINE_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_HC_POST_COMBINE_PARAMS, default_devices={"cpu"}),
)

_MOE_SCATTER_PARAMS = {
    "down_out": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "slot_map": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "topk_weights": ParamConstraint(dtypes=_BF16_F32, shape_rules=()),
}
register_nvrtc_op(
    "qwen4_moe_weighted_scatter_bf16",
    cuda_fn=qwen4_moe_weighted_scatter_bf16_cuda,
    cpu_fn=qwen4_moe_weighted_scatter_bf16_cpu,
    cuda_constraints=FunctionConstraints(params=_MOE_SCATTER_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_MOE_SCATTER_PARAMS, default_devices={"cpu"}),
)

_SWIGLU_QUANT_G32_PARAMS = {
    "gate": ParamConstraint(dtypes=_FLOAT_ALL, shape_rules=()),
}
register_nvrtc_op(
    "qwen4_swiglu_quant_g32_i8",
    cuda_fn=qwen4_swiglu_quant_g32_i8_cuda,
    cpu_fn=qwen4_swiglu_quant_g32_i8_cpu,
    cuda_constraints=FunctionConstraints(params=_SWIGLU_QUANT_G32_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_SWIGLU_QUANT_G32_PARAMS, default_devices={"cpu"}),
)

_MOE_POSTMIX_PARAMS = {
    **_MOE_SCATTER_PARAMS,
    "shared_out": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "shared_gate": ParamConstraint(dtypes=_BF16_F32, shape_rules=()),
    "x": _HC_POST_COMBINE_PARAMS["x"],
    "inject": _HC_POST_COMBINE_PARAMS["inject"],
}
register_nvrtc_op(
    "qwen4_moe_shared_hc_postmix",
    cuda_fn=qwen4_moe_shared_hc_postmix_cuda,
    cpu_fn=qwen4_moe_shared_hc_postmix_cpu,
    cuda_constraints=FunctionConstraints(params=_MOE_POSTMIX_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_MOE_POSTMIX_PARAMS, default_devices={"cpu"}),
)
register_nvrtc_op(
    "qwen4_moe_swiglu_quant_g32",
    cuda_fn=qwen4_moe_swiglu_quant_g32_cuda,
    cpu_fn=qwen4_moe_swiglu_quant_g32_cpu,
    cuda_constraints=FunctionConstraints(params=_SWIGLU_QUANT_G32_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_SWIGLU_QUANT_G32_PARAMS, default_devices={"cpu"}),
)

_GDN_NORM_GATE_QUANT_PARAMS = {
    "core_out": ParamConstraint(dtypes=_FLOAT_ALL, shape_rules=()),
    "z": ParamConstraint(dtypes=_FLOAT_ALL, shape_rules=()),
    "weight": ParamConstraint(dtypes=_BF16_F32, shape_rules=()),
}
register_nvrtc_op(
    "qwen4_gdn_norm_gate_quant_g32_i8",
    cuda_fn=qwen4_gdn_norm_gate_quant_g32_i8_cuda,
    cpu_fn=qwen4_gdn_norm_gate_quant_g32_i8_cpu,
    cuda_constraints=FunctionConstraints(params=_GDN_NORM_GATE_QUANT_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_GDN_NORM_GATE_QUANT_PARAMS, default_devices={"cpu"}),
)

_QSA_QKNORM_ROPE_KV_PARAMS = {
    "q": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "k": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "v": ParamConstraint(dtypes=_BF16_ONLY, shape_rules=()),
    "q_norm_weight": ParamConstraint(dtypes=_BF16_F32, shape_rules=()),
    "k_norm_weight": ParamConstraint(dtypes=_BF16_F32, shape_rules=()),
    "rope_cos_sin": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
}
register_nvrtc_op(
    "qwen4_qsa_qknorm_rope_kv_bf16",
    cuda_fn=qwen4_qsa_qknorm_rope_kv_bf16_cuda,
    cpu_fn=qwen4_qsa_qknorm_rope_kv_bf16_cpu,
    cuda_constraints=FunctionConstraints(params=_QSA_QKNORM_ROPE_KV_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_QSA_QKNORM_ROPE_KV_PARAMS, default_devices={"cpu"}),
)


def _validate_sigmoid_mul_quant_g32_inputs(
    x: torch.Tensor,
    gate: torch.Tensor,
    out_i8x4: torch.Tensor | None,
    out_sc: torch.Tensor | None,
) -> tuple[int, int]:
    if x.ndim < 2 or x.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Expected x [..., K] fp16/bf16/fp32, got {tuple(x.shape)} {x.dtype}")
    if gate.shape != x.shape or gate.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"gate must match x shape {tuple(x.shape)} fp16/bf16/fp32, got {tuple(gate.shape)} {gate.dtype}")
    m = math.prod(int(s) for s in x.shape[:-1])
    k = int(x.shape[-1])
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"K must be a positive multiple of 32, got {k}")
    n_groups = k // 32
    if out_i8x4 is not None and (
        out_i8x4.shape != (m, k // 4) or out_i8x4.dtype != torch.int32 or not out_i8x4.is_contiguous()
    ):
        raise ValueError(f"out_i8x4 must be contiguous int32 ({m}, {k // 4}), got {tuple(out_i8x4.shape)}")
    if out_sc is not None and (
        out_sc.shape != (m, n_groups) or out_sc.dtype != torch.float32 or not out_sc.is_contiguous()
    ):
        raise ValueError(f"out_sc must be contiguous float32 ({m}, {n_groups}), got {tuple(out_sc.shape)}")
    return m, k


def qwen4_sigmoid_mul_quant_g32_i8_cpu(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference for fused ``x * sigmoid(gate)`` + group-32 INT8 quantizer."""
    del stream_ptr
    m, k = _validate_sigmoid_mul_quant_g32_inputs(x, gate, out_i8x4, out_sc)
    sg = torch.sigmoid(gate.reshape(m, k).float())
    if x.dtype == torch.bfloat16:
        prod = (x.reshape(m, k) * sg.to(torch.bfloat16)).float()
    else:
        prod = x.reshape(m, k).float() * sg
    q_i32, sc = _quant_act_g32_i8_ref_tensor(prod)
    if out_i8x4 is not None:
        out_i8x4.copy_(q_i32)
        q_i32 = out_i8x4
    if out_sc is not None:
        out_sc.copy_(sc)
        sc = out_sc
    return q_i32, sc


def qwen4_sigmoid_mul_quant_g32_i8_cuda(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused ``x * sigmoid(gate)`` + group-32 INT8 quantizer (CUDA NVRTC, ``0 B`` spills)."""
    dev = assert_same_cuda_device(x, gate, out_i8x4, out_sc)
    m, k = _validate_sigmoid_mul_quant_g32_inputs(x, gate, out_i8x4, out_sc)
    n_groups = k // 32
    with _cuda_stream_scope(dev, stream_ptr, x, gate, out_i8x4, out_sc) as eff_stream:
        if out_i8x4 is None:
            out_i8x4 = torch.empty((m, k // 4), dtype=torch.int32, device=dev)
        if out_sc is None:
            out_sc = torch.empty((m, n_groups), dtype=torch.float32, device=dev)
        if m == 0:
            return out_i8x4, out_sc
        x_c = x.reshape(m, k).contiguous()
        g_c = gate.reshape(m, k).contiguous()
        total_g = m * n_groups
        rt = _get_qwen4_decode_glue_runtime(dev)
        rt.launch(
            "ck_qwen4_sigmoid_mul_quant_g32_i8",
            ((total_g + 3) // 4, 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(x_c.data_ptr()),
                ctypes.c_uint64(g_c.data_ptr()),
                ctypes.c_uint64(out_i8x4.data_ptr()),
                ctypes.c_uint64(out_sc.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(k),
                ctypes.c_int32(_DTYPE_TO_MODE[x_c.dtype]),
                ctypes.c_int32(_DTYPE_TO_MODE[g_c.dtype]),
            ],
            stream_ptr=eff_stream,
        )
    return out_i8x4, out_sc


_SIGMOID_MUL_QUANT_G32_PARAMS = {
    "x": ParamConstraint(dtypes=_FLOAT_ALL, shape_rules=()),
    "gate": ParamConstraint(dtypes=_FLOAT_ALL, shape_rules=()),
}
register_nvrtc_op(
    "qwen4_sigmoid_mul_quant_g32_i8",
    cuda_fn=qwen4_sigmoid_mul_quant_g32_i8_cuda,
    cpu_fn=qwen4_sigmoid_mul_quant_g32_i8_cpu,
    cuda_constraints=FunctionConstraints(params=_SIGMOID_MUL_QUANT_G32_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_SIGMOID_MUL_QUANT_G32_PARAMS, default_devices={"cpu"}),
)


def qwen4_bf16_linear_smallm_cpu(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for batch-invariant small-M BF16 linear ``x @ weight.T``."""
    _ = (stream_ptr, ring_ptr)
    if x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError(f"Incompatible shapes x={tuple(x.shape)} weight={tuple(weight.shape)}")
    y = torch.nn.functional.linear(x.float(), weight.float()).to(torch.bfloat16)
    if out is not None:
        out.copy_(y)
        return out
    return y


def qwen4_bf16_linear_smallm_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> torch.Tensor:
    """Batch-invariant small-M (1 <= M <= 16) BF16 linear (CUDA NVRTC, ``0 B`` spills)."""
    dev = assert_same_cuda_device(x, weight, out)
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 x and weight, got {x.dtype}, {weight.dtype}")
    if x.ndim < 2 or weight.ndim != 2:
        raise ValueError(f"Expected >=2D x and 2D weight, got {tuple(x.shape)}, {tuple(weight.shape)}")
    k = int(x.shape[-1])
    n, wk = int(weight.shape[0]), int(weight.shape[1])
    if wk != k or k <= 0 or (k % 8) != 0:
        raise ValueError(f"Expected matching K divisible by 8, got x K={k} weight=({n}, {wk})")
    orig_prefix = tuple(x.shape[:-1])
    m = 1
    for d in orig_prefix:
        m *= int(d)
    if m < 1 or m > 16:
        y = torch.nn.functional.linear(x, weight)
        if out is not None:
            out.copy_(y)
            return out
        return y
    with _cuda_stream_scope(dev, stream_ptr, x, weight, out) as eff_stream:
        x_c = x.reshape(m, k).contiguous()
        if (x_c.data_ptr() & 15) != 0:
            x_c = x_c.clone()
        w_c = weight.contiguous()
        if (w_c.data_ptr() & 15) != 0:
            w_c = w_c.clone()
        if out is None:
            y_2d = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
        else:
            y_2d = out.reshape(m, n)
        eff_ring_ptr = resolve_prefetch_ring_ptr(dev, ring_ptr)
        rt = _get_qwen4_decode_glue_runtime(dev)
        if n <= 1024 and k >= 1024:
            rt.launch(
                "ck_qwen4_bf16_linear_smallm_1row",
                (n, (m + 4) // 5, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(x_c.data_ptr()),
                    ctypes.c_uint64(w_c.data_ptr()),
                    ctypes.c_uint64(y_2d.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )
        else:
            warps_per_cta = 1 if n <= 512 else (2 if n <= 2048 else 4)
            rt.launch(
                "ck_qwen4_bf16_linear_smallm",
                ((n + warps_per_cta - 1) // warps_per_cta, (m + 4) // 5, 1),
                (warps_per_cta * 32, 1, 1),
                [
                    ctypes.c_uint64(x_c.data_ptr()),
                    ctypes.c_uint64(w_c.data_ptr()),
                    ctypes.c_uint64(y_2d.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )
    return out if out is not None else y_2d.view(*orig_prefix, n)


def qwen4_moe_gather_k128_cpu(x, scales, tokens):
    return x.index_select(0, tokens), scales.index_select(0, tokens)


def qwen4_moe_gather_k128_cuda(x, scales, tokens, *, stream_ptr=None):
    dev = assert_same_cuda_device(x, scales, tokens)
    m, groups = scales.shape
    if (x.dtype != torch.int32 or scales.dtype != torch.float32 or tokens.dtype != torch.int32
            or x.shape != (m, groups * 32) or tokens.shape != (8 * m,) or not m or not groups):
        raise ValueError("Expected packed K128 rows, FP32 scales and eight INT32 route indices per token")
    with _cuda_stream_scope(dev, stream_ptr, x, scales, tokens) as stream:
        x, scales, tokens = x.contiguous(), scales.contiguous(), tokens.contiguous()
        out = x.new_empty((8 * m, groups * 32))
        out_sc = scales.new_empty((8 * m, groups))
        _get_qwen4_decode_glue_runtime(dev).launch(
            "ck_qwen4_moe_gather_k128", (2 * m * groups, 1, 1), (128, 1, 1),
            [ctypes.c_uint64(t.data_ptr()) for t in (x, scales, tokens, out, out_sc)]
            + [ctypes.c_int32(groups), ctypes.c_int32(m)], stream_ptr=stream,
        )
        return out, out_sc


_GATHER_PARAMS = {
    "x": ParamConstraint(dtypes=frozenset({torch.int32})),
    "scales": ParamConstraint(dtypes=frozenset({torch.float32})),
    "tokens": ParamConstraint(dtypes=frozenset({torch.int32})),
}
register_nvrtc_op(
    "qwen4_moe_gather_k128",
    cuda_fn=qwen4_moe_gather_k128_cuda,
    cpu_fn=qwen4_moe_gather_k128_cpu,
    cuda_constraints=FunctionConstraints(params=_GATHER_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_GATHER_PARAMS, default_devices={"cpu"}),
)


_BF16_LINEAR_SMALLM_PARAMS = {
    "x": ParamConstraint(dtypes=frozenset({torch.bfloat16}), shape_rules=()),
    "weight": ParamConstraint(dtypes=frozenset({torch.bfloat16}), shape_rules=()),
}
register_nvrtc_op(
    "qwen4_bf16_linear_smallm",
    cuda_fn=qwen4_bf16_linear_smallm_cuda,
    cpu_fn=qwen4_bf16_linear_smallm_cpu,
    cuda_constraints=FunctionConstraints(params=_BF16_LINEAR_SMALLM_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_BF16_LINEAR_SMALLM_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "QWEN4_DECODE_GLUE_KERNELS",
    "QWEN4_DECODE_GLUE_SRC",
    "_get_qwen4_decode_glue_runtime",
    "qwen4_bf16_linear_smallm_cpu",
    "qwen4_bf16_linear_smallm_cuda",
    "qwen4_gdn_norm_gate_quant_g32_i8_cpu",
    "qwen4_gdn_norm_gate_quant_g32_i8_cuda",
    "qwen4_hc_post_combine_bf16_cpu",
    "qwen4_hc_post_combine_bf16_cuda",
    "qwen4_hc_pre_mix_fp8",
    "qwen4_hc_pre_mix_fp8_cpu",
    "qwen4_hc_pre_mix_w8a8_g32",
    "qwen4_hc_pre_mix_w8a8_g32_cpu",
    "qwen4_hc_pre_mix_w8a8_g32_cuda",
    "qwen4_hc_pre_mix_fp8_cuda",
    "qwen4_hc_pre_mix_bf16_cpu",
    "qwen4_hc_pre_mix_bf16_cuda",
    "qwen4_moe_shared_hc_postmix_cpu",
    "qwen4_moe_shared_hc_postmix_cuda",
    "qwen4_moe_swiglu_quant_g32_cpu",
    "qwen4_moe_swiglu_quant_g32_cuda",
    "qwen4_moe_weighted_scatter_bf16_cpu",
    "qwen4_moe_weighted_scatter_bf16_cuda",
    "qwen4_qsa_indexer_update_step_bf16_cpu",
    "qwen4_qsa_indexer_update_step_bf16_cuda",
    "qwen4_qsa_qknorm_rope_kv_bf16_cpu",
    "qwen4_qsa_qknorm_rope_kv_bf16_cuda",
    "qwen4_sigmoid_mul_quant_g32_i8_cpu",
    "qwen4_sigmoid_mul_quant_g32_i8_cuda",
    "qwen4_swiglu_quant_g32_i8_cpu",
    "qwen4_swiglu_quant_g32_i8_cuda",
]
