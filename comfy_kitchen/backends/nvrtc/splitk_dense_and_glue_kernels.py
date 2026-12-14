# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Intra-block Split-K W8A8-DP4A dense and single-pass fused glue NVRTC kernels.

Header-free NVRTC modules (``0 B`` register spills and ``0 B`` stack frame across
``sm_75``, ``sm_86``, ``sm_89``, and ``sm_120``, zero ``__expf``, zero PDL,
CUDA-Graph capture safe):

1. **Intra-Block Split-K W8A8-DP4A Dense & Single-Pass Quantizer** (``SPLITK_DENSE_SRC``):
   - ``ck_splitk_quant_tok_to_i8``: single-read register-cached ``uint4`` per-token
     symmetric INT8 quantizer for ``K <= 4096`` (``K % 8 == 0``), with general
     ``K % 4 == 0`` fallback across FP16, BF16, and FP32.
   - ``ck_w8a8_dp4a_r1_sk4_tm{1,4,8}``: 4 warps (128 threads) cooperating on 1 output
     row across ``K`` with a single shared-memory warp reduction (no extra launch,
     no atomics). Saturates high-SM GPUs on small/medium-``N`` projections and breaks
     power-of-2 row-stride channel camping.
   - ``ck_w8a8_dp4a_r1_sk2_tm{1,4,8}``: 2 warps/row, 2 rows/CTA with double-buffered
     ``uint4`` loads for medium-``N`` projections at ``M = 1..8``.
   - ``ck_w8a8_dp4a_r4_sk1_tm{1,4,8,16}``: 4 rows/CTA (zero smem, zero barriers)
     with 4-accumulator ILP at ``M = 1`` for large-``N`` ``lm_head``, short-``K``
     projections, and ``M > 8`` batched decoding.

2. **Single-Pass Fused Glue Kernels** (``FUSED_GLUE_SRC``):
   - ``ck_hc_res_rmsnorm_triple_quant_d2048``: fused 4-stream hyper-connection mix +
     residual add + exact IEEE RMSNorm + triple-output INT8 quantization (per-token
     INT8, per-``k128`` unrotated INT8, and in-register FWHT-128 rotated per-``k128``
     INT8) in one pass.
   - ``ck_moe_epilogue_rmsnorm_quant_d2048``: fused Top-8 MoE gather-reduce + shared
     expert add + 4-stream residual update + next-layer RMSNorm + per-token INT8 quant.
   - ``ck_gdn_state_ab_bf16`` & ``ck_gdn_state_ab_bf16_s64``: register-stationary
     Gated DeltaNet recurrence + ``in_proj_ab`` gating directly from ``qkvz``.
   - ``ck_router_topk8_bf16``: single-launch exact Top-8 selection over ``[M, 256]``.
   - ``ck_swiglu_quant_tok_bf16_i8``: single-pass ``uint2`` SwiGLU + per-token INT8 quant.
   - ``ck_swiglu_quant_moe_and_shared_bf16``: fused MoE ``SwiGLU -> k128 INT8 / FWHT-128``
     and concurrent Shared Expert ``SwiGLU -> per-token INT8`` in one launch.
"""
from __future__ import annotations

import contextlib
import ctypes

import torch
import torch.nn.functional as fn

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    get_nvrtc_module,
)

# ---------------------------------------------------------------------------
# Header-free NVRTC Source 1: Intra-Block Split-K W8A8-DP4A Dense + Quantizer
# ---------------------------------------------------------------------------

SPLITK_DENSE_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ float ck_sk_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t ck_sk_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ck_sk_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}
__device__ __forceinline__ uint16_t ck_sk_f32_to_f16(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}
__device__ __forceinline__ int32_t ck_sk_dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ int64_t ck_sk_warp_sum_i64(int64_t s) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t lo = (uint32_t)s;
        uint32_t hi = (uint32_t)((uint64_t)s >> 32);
        lo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
        hi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
        s += (int64_t)(((uint64_t)hi << 32) | (uint64_t)lo);
    }
    return s;
}
__device__ __forceinline__ int ck_sk_q_i8_safe(float v, float gmax, float inv, int row_kind) {
    if (row_kind == 0) return 0;
    if (row_kind == 3) {
        if (!isfinite(v)) return (v > 0.0f) ? 127 : ((-127) & 0xFF);
        return 0;
    }
    float scaled = (row_kind == 2) ? ((v / gmax) * 127.0f) : (v * inv);
    int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, scaled)));
    return q & 0xFF;
}
__device__ __forceinline__ int32_t ck_sk_pack4_i8_safe(
    float v0, float v1, float v2, float v3, float gmax, float inv, int row_kind
) {
    return (int32_t)(
        ck_sk_q_i8_safe(v0, gmax, inv, row_kind)
        | (ck_sk_q_i8_safe(v1, gmax, inv, row_kind) << 8)
        | (ck_sk_q_i8_safe(v2, gmax, inv, row_kind) << 16)
        | (ck_sk_q_i8_safe(v3, gmax, inv, row_kind) << 24)
    );
}
__device__ __forceinline__ void ck_sk_store_out(void* Y, int64_t idx, float val, int out_mode) {
    if (out_mode == 0) {
        reinterpret_cast<uint16_t*>(Y)[idx] = ck_sk_f32_to_f16(val);
    } else if (out_mode == 1) {
        reinterpret_cast<uint16_t*>(Y)[idx] = ck_sk_f32_to_bf16(val);
    } else {
        reinterpret_cast<float*>(Y)[idx] = val;
    }
}

// =========================================================================
// 1. Single-Pass Vectorized Per-Token INT8 Quantizer (uint4 register-cached)
//    in_mode: 0 = FP16, 1 = BF16, 2 = FP32. K % 4 == 0.
//    Fast path requires 16-byte base alignment for X and 8-byte alignment for X_i8.
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) ck_splitk_quant_tok_to_i8(
    const void* __restrict__ X,
    int32_t*    __restrict__ X_i8,
    float*      __restrict__ x_sc,
    int M, int K, int in_mode
) {
    int t = (int)blockIdx.x;
    if (t >= M) return;
    int tid = (int)threadIdx.x;
    __shared__ float sm_max[8];
    __shared__ int sm_nan[8];

    const uint64_t x_addr = (uint64_t)X;
    const uint64_t xi_addr = (uint64_t)(X_i8 + (int64_t)t * (K >> 2));
    const bool vec_aligned = ((x_addr & 15ULL) == 0ULL) && ((xi_addr & 7ULL) == 0ULL);

    if ((in_mode == 0 || in_mode == 1) && ((K & 7) == 0) && K <= 4096 && vec_aligned) {
        const int n_u4 = K >> 3;
        const uint4* row_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(X) + (int64_t)t * K
        );
        uint4 v0 = (tid < n_u4) ? __ldg(row_u4 + tid) : make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = (tid + 256 < n_u4) ? __ldg(row_u4 + tid + 256) : make_uint4(0u, 0u, 0u, 0u);

        float f0[8], f1[8];
        float mx = 0.0f;
        int has_nan = 0;
        if (tid < n_u4) {
            if (in_mode == 1) {
                f0[0] = ck_sk_bf16_to_f32((uint16_t)(v0.x & 0xFFFFu)); f0[1] = ck_sk_bf16_to_f32((uint16_t)(v0.x >> 16));
                f0[2] = ck_sk_bf16_to_f32((uint16_t)(v0.y & 0xFFFFu)); f0[3] = ck_sk_bf16_to_f32((uint16_t)(v0.y >> 16));
                f0[4] = ck_sk_bf16_to_f32((uint16_t)(v0.z & 0xFFFFu)); f0[5] = ck_sk_bf16_to_f32((uint16_t)(v0.z >> 16));
                f0[6] = ck_sk_bf16_to_f32((uint16_t)(v0.w & 0xFFFFu)); f0[7] = ck_sk_bf16_to_f32((uint16_t)(v0.w >> 16));
            } else {
                f0[0] = ck_sk_f16_to_f32((uint16_t)(v0.x & 0xFFFFu)); f0[1] = ck_sk_f16_to_f32((uint16_t)(v0.x >> 16));
                f0[2] = ck_sk_f16_to_f32((uint16_t)(v0.y & 0xFFFFu)); f0[3] = ck_sk_f16_to_f32((uint16_t)(v0.y >> 16));
                f0[4] = ck_sk_f16_to_f32((uint16_t)(v0.z & 0xFFFFu)); f0[5] = ck_sk_f16_to_f32((uint16_t)(v0.z >> 16));
                f0[6] = ck_sk_f16_to_f32((uint16_t)(v0.w & 0xFFFFu)); f0[7] = ck_sk_f16_to_f32((uint16_t)(v0.w >> 16));
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (isnan(f0[i])) has_nan = 1;
                else {
                    float av = fabsf(f0[i]);
                    if (av > mx) mx = av;
                }
            }
        }
        if (tid + 256 < n_u4) {
            if (in_mode == 1) {
                f1[0] = ck_sk_bf16_to_f32((uint16_t)(v1.x & 0xFFFFu)); f1[1] = ck_sk_bf16_to_f32((uint16_t)(v1.x >> 16));
                f1[2] = ck_sk_bf16_to_f32((uint16_t)(v1.y & 0xFFFFu)); f1[3] = ck_sk_bf16_to_f32((uint16_t)(v1.y >> 16));
                f1[4] = ck_sk_bf16_to_f32((uint16_t)(v1.z & 0xFFFFu)); f1[5] = ck_sk_bf16_to_f32((uint16_t)(v1.z >> 16));
                f1[6] = ck_sk_bf16_to_f32((uint16_t)(v1.w & 0xFFFFu)); f1[7] = ck_sk_bf16_to_f32((uint16_t)(v1.w >> 16));
            } else {
                f1[0] = ck_sk_f16_to_f32((uint16_t)(v1.x & 0xFFFFu)); f1[1] = ck_sk_f16_to_f32((uint16_t)(v1.x >> 16));
                f1[2] = ck_sk_f16_to_f32((uint16_t)(v1.y & 0xFFFFu)); f1[3] = ck_sk_f16_to_f32((uint16_t)(v1.y >> 16));
                f1[4] = ck_sk_f16_to_f32((uint16_t)(v1.z & 0xFFFFu)); f1[5] = ck_sk_f16_to_f32((uint16_t)(v1.z >> 16));
                f1[6] = ck_sk_f16_to_f32((uint16_t)(v1.w & 0xFFFFu)); f1[7] = ck_sk_f16_to_f32((uint16_t)(v1.w >> 16));
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (isnan(f1[i])) has_nan = 1;
                else {
                    float av = fabsf(f1[i]);
                    if (av > mx) mx = av;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
            if (ov > mx) mx = ov;
            has_nan |= __shfl_xor_sync(0xFFFFFFFFu, has_nan, off);
        }
        if ((tid & 31) == 0) {
            sm_max[tid >> 5] = mx;
            sm_nan[tid >> 5] = has_nan;
        }
        __syncthreads();
        float gmax = sm_max[0];
        int row_nan = sm_nan[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_max[w] > gmax) gmax = sm_max[w];
            row_nan |= sm_nan[w];
        }
        float sc = 0.0f, inv = 0.0f;
        int row_kind = 0;
        if (row_nan) {
            sc = __uint_as_float(0x7FC00000u);
            row_kind = 0;
        } else if (!isfinite(gmax)) {
            sc = gmax;
            row_kind = 3;
        } else if (gmax > 0.0f) {
            sc = gmax * (1.0f / 127.0f);
            if (gmax > 1e-30f) { inv = 127.0f / gmax; row_kind = 1; }
            else { row_kind = 2; }
        }
        if (tid == 0) x_sc[t] = sc;

        int2* out2 = reinterpret_cast<int2*>(X_i8 + (int64_t)t * (K >> 2));
        if (tid < n_u4) {
            out2[tid] = make_int2(
                ck_sk_pack4_i8_safe(f0[0], f0[1], f0[2], f0[3], gmax, inv, row_kind),
                ck_sk_pack4_i8_safe(f0[4], f0[5], f0[6], f0[7], gmax, inv, row_kind)
            );
        }
        if (tid + 256 < n_u4) {
            out2[tid + 256] = make_int2(
                ck_sk_pack4_i8_safe(f1[0], f1[1], f1[2], f1[3], gmax, inv, row_kind),
                ck_sk_pack4_i8_safe(f1[4], f1[5], f1[6], f1[7], gmax, inv, row_kind)
            );
        }
        return;
    }

    // General alignment-safe path (any K % 4 == 0, FP16/BF16/FP32)
    float mx = 0.0f;
    int has_nan = 0;
    if (in_mode == 0) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(X) + (int64_t)t * K;
        for (int d = tid; d < K; d += 256) {
            float raw = ck_sk_f16_to_f32(__ldg(row + d));
            if (isnan(raw)) has_nan = 1;
            else { float av = fabsf(raw); if (av > mx) mx = av; }
        }
    } else if (in_mode == 1) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(X) + (int64_t)t * K;
        for (int d = tid; d < K; d += 256) {
            float raw = ck_sk_bf16_to_f32(__ldg(row + d));
            if (isnan(raw)) has_nan = 1;
            else { float av = fabsf(raw); if (av > mx) mx = av; }
        }
    } else {
        const float* row = reinterpret_cast<const float*>(X) + (int64_t)t * K;
        for (int d = tid; d < K; d += 256) {
            float raw = __ldg(row + d);
            if (isnan(raw)) has_nan = 1;
            else { float av = fabsf(raw); if (av > mx) mx = av; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (ov > mx) mx = ov;
        has_nan |= __shfl_xor_sync(0xFFFFFFFFu, has_nan, off);
    }
    if ((tid & 31) == 0) {
        sm_max[tid >> 5] = mx;
        sm_nan[tid >> 5] = has_nan;
    }
    __syncthreads();
    float gmax = sm_max[0];
    int row_nan = sm_nan[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (sm_max[w] > gmax) gmax = sm_max[w];
        row_nan |= sm_nan[w];
    }
    float sc = 0.0f, inv = 0.0f;
    int row_kind = 0;
    if (row_nan) {
        sc = __uint_as_float(0x7FC00000u);
        row_kind = 0;
    } else if (!isfinite(gmax)) {
        sc = gmax;
        row_kind = 3;
    } else if (gmax > 0.0f) {
        sc = gmax * (1.0f / 127.0f);
        if (gmax > 1e-30f) { inv = 127.0f / gmax; row_kind = 1; }
        else { row_kind = 2; }
    }
    if (tid == 0) x_sc[t] = sc;

    int K4 = K >> 2;
    int32_t* out = X_i8 + (int64_t)t * K4;
    if (in_mode == 0) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(X) + (int64_t)t * K;
        for (int q = tid; q < K4; q += 256) {
            int d = q << 2;
            out[q] = ck_sk_pack4_i8_safe(
                ck_sk_f16_to_f32(__ldg(row + d + 0)), ck_sk_f16_to_f32(__ldg(row + d + 1)),
                ck_sk_f16_to_f32(__ldg(row + d + 2)), ck_sk_f16_to_f32(__ldg(row + d + 3)),
                gmax, inv, row_kind
            );
        }
    } else if (in_mode == 1) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(X) + (int64_t)t * K;
        for (int q = tid; q < K4; q += 256) {
            int d = q << 2;
            out[q] = ck_sk_pack4_i8_safe(
                ck_sk_bf16_to_f32(__ldg(row + d + 0)), ck_sk_bf16_to_f32(__ldg(row + d + 1)),
                ck_sk_bf16_to_f32(__ldg(row + d + 2)), ck_sk_bf16_to_f32(__ldg(row + d + 3)),
                gmax, inv, row_kind
            );
        }
    } else {
        const float* row = reinterpret_cast<const float*>(X) + (int64_t)t * K;
        for (int q = tid; q < K4; q += 256) {
            int d = q << 2;
            out[q] = ck_sk_pack4_i8_safe(
                __ldg(row + d + 0), __ldg(row + d + 1), __ldg(row + d + 2), __ldg(row + d + 3),
                gmax, inv, row_kind
            );
        }
    }
}

// =========================================================================
// 2. Intra-Block Split-K4: 4 warps (128 threads) cooperate on 1 output row
//    Grid = (N, ceil(M/TM), 1), Block = (128, 1, 1).
// =========================================================================
template <int TM>
__device__ __forceinline__ void ck_dp4a_r1_sk4_core(
    const int32_t* __restrict__ X_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ W_i8,
    const float*   __restrict__ w_sc,
    const float*   __restrict__ bias,
    void*          __restrict__ Y,
    int M, int N, int K4, int out_mode
) {
    __shared__ int64_t sm_red[4][TM];
    const int row = (int)blockIdx.x;
    const int m0 = (int)blockIdx.y * TM;
    const int m_cnt = (M - m0 < TM) ? (M - m0) : TM;
    if (row >= N || m_cnt <= 0) return;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_u4 = K4 >> 2;
    const int rem_k4 = K4 & 3;
    const bool aligned16 = (rem_k4 == 0) && ((((uint64_t)W_i8 | (uint64_t)X_i8) & 15ULL) == 0ULL);

    if (TM == 1) {
        int64_t acc64 = 0;
        if (aligned16) {
            const uint4* w_row = reinterpret_cast<const uint4*>(W_i8 + (int64_t)row * K4);
            const uint4* x_row = reinterpret_cast<const uint4*>(X_i8 + (int64_t)m0 * K4);
            int32_t a0 = 0, a1 = 0;
            int q = tid;
            #pragma unroll 1
            for (; q + 128 < n_u4; q += 256) {
                uint4 w0 = __ldg(w_row + q);
                uint4 w1 = __ldg(w_row + q + 128);
                uint4 x0 = __ldg(x_row + q);
                uint4 x1 = __ldg(x_row + q + 128);
                a0 = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, a0);
                a0 = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, a0);
                a0 = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, a0);
                a0 = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, a0);
                a1 = ck_sk_dp4a((int32_t)x1.x, (int32_t)w1.x, a1);
                a1 = ck_sk_dp4a((int32_t)x1.y, (int32_t)w1.y, a1);
                a1 = ck_sk_dp4a((int32_t)x1.z, (int32_t)w1.z, a1);
                a1 = ck_sk_dp4a((int32_t)x1.w, (int32_t)w1.w, a1);
            }
            for (; q < n_u4; q += 128) {
                uint4 w0 = __ldg(w_row + q);
                uint4 x0 = __ldg(x_row + q);
                a0 = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, a0);
                a0 = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, a0);
                a0 = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, a0);
                a0 = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, a0);
            }
            acc64 = (int64_t)a0 + (int64_t)a1;
        } else {
            int32_t a0 = 0;
            const int32_t* w_s = W_i8 + (int64_t)row * K4;
            const int32_t* x_s = X_i8 + (int64_t)m0 * K4;
            for (int q = tid; q < K4; q += 128) {
                a0 = ck_sk_dp4a(__ldg(x_s + q), __ldg(w_s + q), a0);
            }
            acc64 = (int64_t)a0;
        }
        acc64 = ck_sk_warp_sum_i64(acc64);
        if (lane == 0) sm_red[wid][0] = acc64;
        __syncthreads();
        if (tid == 0) {
            int64_t sv = sm_red[0][0] + sm_red[1][0] + sm_red[2][0] + sm_red[3][0];
            float ws = __ldg(w_sc + row);
            float b = (bias != 0) ? __ldg(bias + row) : 0.0f;
            float val = fmaf((float)sv * ws, __ldg(x_sc + m0), b);
            ck_sk_store_out(Y, (int64_t)m0 * N + row, val, out_mode);
        }
        return;
    }

    int32_t acc[TM];
    #pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0;

    if (m_cnt == TM) {
        const int64_t x_stride_u4 = (int64_t)n_u4;
        if (aligned16) {
            const uint4* w_row = reinterpret_cast<const uint4*>(W_i8 + (int64_t)row * K4);
            const uint4* x_base = reinterpret_cast<const uint4*>(X_i8 + (int64_t)m0 * K4);
            int q = tid;
            #pragma unroll 1
            for (; q + 128 < n_u4; q += 256) {
                uint4 w0 = __ldg(w_row + q);
                uint4 w1 = __ldg(w_row + q + 128);
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    uint4 x0 = __ldg(x_base + (int64_t)t * x_stride_u4 + q);
                    uint4 x1 = __ldg(x_base + (int64_t)t * x_stride_u4 + q + 128);
                    int32_t s = acc[t];
                    s = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, s);
                    s = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, s);
                    s = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, s);
                    s = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, s);
                    s = ck_sk_dp4a((int32_t)x1.x, (int32_t)w1.x, s);
                    s = ck_sk_dp4a((int32_t)x1.y, (int32_t)w1.y, s);
                    s = ck_sk_dp4a((int32_t)x1.z, (int32_t)w1.z, s);
                    s = ck_sk_dp4a((int32_t)x1.w, (int32_t)w1.w, s);
                    acc[t] = s;
                }
            }
            for (; q < n_u4; q += 128) {
                uint4 w0 = __ldg(w_row + q);
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    uint4 x0 = __ldg(x_base + (int64_t)t * x_stride_u4 + q);
                    int32_t s = acc[t];
                    s = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, s);
                    s = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, s);
                    s = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, s);
                    s = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, s);
                    acc[t] = s;
                }
            }
        } else {
            for (int q = tid; q < K4; q += 128) {
                int32_t wv = __ldg(W_i8 + (int64_t)row * K4 + q);
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    int32_t xv = __ldg(X_i8 + (int64_t)(m0 + t) * K4 + q);
                    acc[t] = ck_sk_dp4a(xv, wv, acc[t]);
                }
            }
        }
    } else {
        if (aligned16) {
            const uint4* w_row = reinterpret_cast<const uint4*>(W_i8 + (int64_t)row * K4);
            const uint4* x_base = reinterpret_cast<const uint4*>(X_i8 + (int64_t)m0 * K4);
            for (int q = tid; q < n_u4; q += 128) {
                uint4 w0 = __ldg(w_row + q);
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    if (t < m_cnt) {
                        uint4 x0 = __ldg(x_base + (int64_t)t * (int64_t)n_u4 + q);
                        int32_t s = acc[t];
                        s = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, s);
                        s = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, s);
                        s = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, s);
                        s = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, s);
                        acc[t] = s;
                    }
                }
            }
        } else {
            for (int q = tid; q < K4; q += 128) {
                int32_t wv = __ldg(W_i8 + (int64_t)row * K4 + q);
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    if (t < m_cnt) {
                        int32_t xv = __ldg(X_i8 + (int64_t)(m0 + t) * K4 + q);
                        acc[t] = ck_sk_dp4a(xv, wv, acc[t]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < m_cnt) {
            int64_t sv = ck_sk_warp_sum_i64((int64_t)acc[t]);
            if (lane == 0) sm_red[wid][t] = sv;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < m_cnt) {
        int64_t sv = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane];
        float ws = __ldg(w_sc + row);
        float b = (bias != 0) ? __ldg(bias + row) : 0.0f;
        float val = fmaf((float)sv * ws, __ldg(x_sc + m0 + lane), b);
        ck_sk_store_out(Y, (int64_t)(m0 + lane) * N + row, val, out_mode);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_dp4a_r1_sk4_tm1(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) { ck_dp4a_r1_sk4_core<1>(X, xs, W, ws, b, Y, M, N, K4, out_mode); }

extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_dp4a_r1_sk4_tm4(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) { ck_dp4a_r1_sk4_core<4>(X, xs, W, ws, b, Y, M, N, K4, out_mode); }

extern "C" __global__ void __launch_bounds__(128, 2) ck_w8a8_dp4a_r1_sk4_tm8(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) { ck_dp4a_r1_sk4_core<8>(X, xs, W, ws, b, Y, M, N, K4, out_mode); }

// =========================================================================
// 3. Intra-Block Split-K2: 2 warps/row, 2 rows/CTA (128 threads)
//    Grid = (ceil(N/2), ceil(M/TM), 1), Block = (128, 1, 1).
// =========================================================================
template <int TM>
__device__ __forceinline__ void ck_dp4a_r1_sk2_core(
    const int32_t* __restrict__ X_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ W_i8,
    const float*   __restrict__ w_sc,
    const float*   __restrict__ bias,
    void*          __restrict__ Y,
    int M, int N, int K4, int out_mode
) {
    __shared__ int64_t sm_red[2][2][TM];
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r_loc = wid >> 1;
    const int sk_id = wid & 1;
    const int row = ((int)blockIdx.x << 1) + r_loc;
    const int m0 = (int)blockIdx.y * TM;
    const int m_cnt = (M - m0 < TM) ? (M - m0) : TM;
    const bool valid = (row < N) && (m_cnt > 0);

    const int n_u4 = K4 >> 2;
    const int rem_k4 = K4 & 3;
    const bool aligned16 = (rem_k4 == 0) && ((((uint64_t)W_i8 | (uint64_t)X_i8) & 15ULL) == 0ULL);
    const int lane64 = (sk_id << 5) | lane;

    if (TM == 1) {
        int64_t acc64 = 0;
        if (valid) {
            if (aligned16) {
                const uint4* w_row = reinterpret_cast<const uint4*>(W_i8 + (int64_t)row * K4);
                const uint4* x_row = reinterpret_cast<const uint4*>(X_i8 + (int64_t)m0 * K4);
                int32_t a0 = 0, a1 = 0;
                int q = lane64;
                #pragma unroll 1
                for (; q + 64 < n_u4; q += 128) {
                    uint4 w0 = __ldg(w_row + q);
                    uint4 w1 = __ldg(w_row + q + 64);
                    uint4 x0 = __ldg(x_row + q);
                    uint4 x1 = __ldg(x_row + q + 64);
                    a0 = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, a0);
                    a0 = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, a0);
                    a0 = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, a0);
                    a0 = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, a0);
                    a1 = ck_sk_dp4a((int32_t)x1.x, (int32_t)w1.x, a1);
                    a1 = ck_sk_dp4a((int32_t)x1.y, (int32_t)w1.y, a1);
                    a1 = ck_sk_dp4a((int32_t)x1.z, (int32_t)w1.z, a1);
                    a1 = ck_sk_dp4a((int32_t)x1.w, (int32_t)w1.w, a1);
                }
                for (; q < n_u4; q += 64) {
                    uint4 w0 = __ldg(w_row + q);
                    uint4 x0 = __ldg(x_row + q);
                    a0 = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, a0);
                    a0 = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, a0);
                    a0 = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, a0);
                    a0 = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, a0);
                }
                acc64 = (int64_t)a0 + (int64_t)a1;
            } else {
                int32_t a0 = 0;
                const int32_t* w_s = W_i8 + (int64_t)row * K4;
                const int32_t* x_s = X_i8 + (int64_t)m0 * K4;
                for (int q = lane64; q < K4; q += 64) {
                    a0 = ck_sk_dp4a(__ldg(x_s + q), __ldg(w_s + q), a0);
                }
                acc64 = (int64_t)a0;
            }
        }
        acc64 = ck_sk_warp_sum_i64(acc64);
        if (lane == 0) sm_red[r_loc][sk_id][0] = acc64;
        __syncthreads();
        if (valid && sk_id == 0 && lane == 0) {
            int64_t sv = sm_red[r_loc][0][0] + sm_red[r_loc][1][0];
            float ws = __ldg(w_sc + row);
            float b = (bias != 0) ? __ldg(bias + row) : 0.0f;
            float val = fmaf((float)sv * ws, __ldg(x_sc + m0), b);
            ck_sk_store_out(Y, (int64_t)m0 * N + row, val, out_mode);
        }
        return;
    }

    int32_t acc[TM];
    #pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0;

    if (valid) {
        if (aligned16) {
            const uint4* w_row = reinterpret_cast<const uint4*>(W_i8 + (int64_t)row * K4);
            const uint4* x_base = reinterpret_cast<const uint4*>(X_i8 + (int64_t)m0 * K4);
            if (m_cnt == TM) {
                int q = lane64;
                #pragma unroll 1
                for (; q + 64 < n_u4; q += 128) {
                    uint4 w0 = __ldg(w_row + q);
                    uint4 w1 = __ldg(w_row + q + 64);
                    #pragma unroll
                    for (int t = 0; t < TM; ++t) {
                        uint4 x0 = __ldg(x_base + (int64_t)t * n_u4 + q);
                        uint4 x1 = __ldg(x_base + (int64_t)t * n_u4 + q + 64);
                        int32_t s = acc[t];
                        s = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, s);
                        s = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, s);
                        s = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, s);
                        s = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, s);
                        s = ck_sk_dp4a((int32_t)x1.x, (int32_t)w1.x, s);
                        s = ck_sk_dp4a((int32_t)x1.y, (int32_t)w1.y, s);
                        s = ck_sk_dp4a((int32_t)x1.z, (int32_t)w1.z, s);
                        s = ck_sk_dp4a((int32_t)x1.w, (int32_t)w1.w, s);
                        acc[t] = s;
                    }
                }
                for (; q < n_u4; q += 64) {
                    uint4 w0 = __ldg(w_row + q);
                    #pragma unroll
                    for (int t = 0; t < TM; ++t) {
                        uint4 x0 = __ldg(x_base + (int64_t)t * n_u4 + q);
                        int32_t s = acc[t];
                        s = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, s);
                        s = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, s);
                        s = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, s);
                        s = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, s);
                        acc[t] = s;
                    }
                }
            } else {
                for (int q = lane64; q < n_u4; q += 64) {
                    uint4 w0 = __ldg(w_row + q);
                    #pragma unroll
                    for (int t = 0; t < TM; ++t) {
                        if (t < m_cnt) {
                            uint4 x0 = __ldg(x_base + (int64_t)t * n_u4 + q);
                            int32_t s = acc[t];
                            s = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, s);
                            s = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, s);
                            s = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, s);
                            s = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, s);
                            acc[t] = s;
                        }
                    }
                }
            }
        } else {
            for (int q = lane64; q < K4; q += 64) {
                int32_t wv = __ldg(W_i8 + (int64_t)row * K4 + q);
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    if (t < m_cnt) {
                        acc[t] = ck_sk_dp4a(__ldg(X_i8 + (int64_t)(m0 + t) * K4 + q), wv, acc[t]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < m_cnt) {
            int64_t sv = ck_sk_warp_sum_i64((int64_t)acc[t]);
            if (lane == 0) sm_red[r_loc][sk_id][t] = sv;
        }
    }
    __syncthreads();
    if (valid && sk_id == 0 && lane < m_cnt) {
        int64_t sv = sm_red[r_loc][0][lane] + sm_red[r_loc][1][lane];
        float ws = __ldg(w_sc + row);
        float b = (bias != 0) ? __ldg(bias + row) : 0.0f;
        float val = fmaf((float)sv * ws, __ldg(x_sc + m0 + lane), b);
        ck_sk_store_out(Y, (int64_t)(m0 + lane) * N + row, val, out_mode);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_dp4a_r1_sk2_tm1(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) { ck_dp4a_r1_sk2_core<1>(X, xs, W, ws, b, Y, M, N, K4, out_mode); }

extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_dp4a_r1_sk2_tm4(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) { ck_dp4a_r1_sk2_core<4>(X, xs, W, ws, b, Y, M, N, K4, out_mode); }

extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_dp4a_r1_sk2_tm8(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) { ck_dp4a_r1_sk2_core<8>(X, xs, W, ws, b, Y, M, N, K4, out_mode); }

// =========================================================================
// 4. Multi-Row 1-Warp/Row (4 rows/CTA, zero smem, zero syncthreads)
// =========================================================================
template <int TM>
__device__ __forceinline__ void ck_dp4a_r4_sk1_core(
    const int32_t* __restrict__ X_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ W_i8,
    const float*   __restrict__ w_sc,
    const float*   __restrict__ bias,
    void*          __restrict__ Y,
    int M, int N, int K4, int out_mode
) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = ((int)blockIdx.x << 2) + wid;
    const int m0 = (int)blockIdx.y * TM;
    const int m_cnt = (M - m0 < TM) ? (M - m0) : TM;
    if (row >= N || m_cnt <= 0) return;

    const int n_u4 = K4 >> 2;
    const int rem_k4 = K4 & 3;
    const bool aligned16 = (rem_k4 == 0) && ((((uint64_t)W_i8 | (uint64_t)X_i8) & 15ULL) == 0ULL);
    const float ws = __ldg(w_sc + row);
    const float b = (bias != 0) ? __ldg(bias + row) : 0.0f;

    if (TM == 1) {
        int64_t acc64 = 0;
        if (aligned16) {
            const uint4* w_row = reinterpret_cast<const uint4*>(W_i8 + (int64_t)row * K4);
            const uint4* x_row = reinterpret_cast<const uint4*>(X_i8 + (int64_t)m0 * K4);
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int q = lane;
            #pragma unroll 1
            for (; q + 96 < n_u4; q += 128) {
                uint4 w0 = __ldg(w_row + q);
                uint4 w1 = __ldg(w_row + q + 32);
                uint4 w2 = __ldg(w_row + q + 64);
                uint4 w3 = __ldg(w_row + q + 96);
                uint4 x0 = __ldg(x_row + q);
                uint4 x1 = __ldg(x_row + q + 32);
                uint4 x2 = __ldg(x_row + q + 64);
                uint4 x3 = __ldg(x_row + q + 96);
                a0 = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, a0);
                a0 = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, a0);
                a0 = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, a0);
                a0 = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, a0);
                a1 = ck_sk_dp4a((int32_t)x1.x, (int32_t)w1.x, a1);
                a1 = ck_sk_dp4a((int32_t)x1.y, (int32_t)w1.y, a1);
                a1 = ck_sk_dp4a((int32_t)x1.z, (int32_t)w1.z, a1);
                a1 = ck_sk_dp4a((int32_t)x1.w, (int32_t)w1.w, a1);
                a2 = ck_sk_dp4a((int32_t)x2.x, (int32_t)w2.x, a2);
                a2 = ck_sk_dp4a((int32_t)x2.y, (int32_t)w2.y, a2);
                a2 = ck_sk_dp4a((int32_t)x2.z, (int32_t)w2.z, a2);
                a2 = ck_sk_dp4a((int32_t)x2.w, (int32_t)w2.w, a2);
                a3 = ck_sk_dp4a((int32_t)x3.x, (int32_t)w3.x, a3);
                a3 = ck_sk_dp4a((int32_t)x3.y, (int32_t)w3.y, a3);
                a3 = ck_sk_dp4a((int32_t)x3.z, (int32_t)w3.z, a3);
                a3 = ck_sk_dp4a((int32_t)x3.w, (int32_t)w3.w, a3);
            }
            for (; q < n_u4; q += 32) {
                uint4 w0 = __ldg(w_row + q);
                uint4 x0 = __ldg(x_row + q);
                a0 = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, a0);
                a0 = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, a0);
                a0 = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, a0);
                a0 = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, a0);
            }
            acc64 = ((int64_t)a0 + (int64_t)a1) + ((int64_t)a2 + (int64_t)a3);
        } else {
            int32_t a0 = 0;
            const int32_t* w_s = W_i8 + (int64_t)row * K4;
            const int32_t* x_s = X_i8 + (int64_t)m0 * K4;
            for (int q = lane; q < K4; q += 32) {
                a0 = ck_sk_dp4a(__ldg(x_s + q), __ldg(w_s + q), a0);
            }
            acc64 = (int64_t)a0;
        }
        int64_t sv = ck_sk_warp_sum_i64(acc64);
        if (lane == 0) {
            float val = fmaf((float)sv * ws, __ldg(x_sc + m0), b);
            ck_sk_store_out(Y, (int64_t)m0 * N + row, val, out_mode);
        }
        return;
    }

    int32_t acc[TM];
    #pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0;

    if (aligned16) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_i8 + (int64_t)row * K4);
        const uint4* x_base = reinterpret_cast<const uint4*>(X_i8 + (int64_t)m0 * K4);
        if (m_cnt == TM) {
            int q = lane;
            #pragma unroll 1
            for (; q + 32 < n_u4; q += 64) {
                uint4 w0 = __ldg(w_row + q);
                uint4 w1 = __ldg(w_row + q + 32);
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    uint4 x0 = __ldg(x_base + (int64_t)t * n_u4 + q);
                    uint4 x1 = __ldg(x_base + (int64_t)t * n_u4 + q + 32);
                    int32_t s = acc[t];
                    s = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, s);
                    s = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, s);
                    s = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, s);
                    s = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, s);
                    s = ck_sk_dp4a((int32_t)x1.x, (int32_t)w1.x, s);
                    s = ck_sk_dp4a((int32_t)x1.y, (int32_t)w1.y, s);
                    s = ck_sk_dp4a((int32_t)x1.z, (int32_t)w1.z, s);
                    s = ck_sk_dp4a((int32_t)x1.w, (int32_t)w1.w, s);
                    acc[t] = s;
                }
            }
            for (; q < n_u4; q += 32) {
                uint4 w0 = __ldg(w_row + q);
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    uint4 x0 = __ldg(x_base + (int64_t)t * n_u4 + q);
                    int32_t s = acc[t];
                    s = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, s);
                    s = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, s);
                    s = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, s);
                    s = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, s);
                    acc[t] = s;
                }
            }
        } else {
            for (int q = lane; q < n_u4; q += 32) {
                uint4 w0 = __ldg(w_row + q);
                #pragma unroll
                for (int t = 0; t < TM; ++t) {
                    if (t < m_cnt) {
                        uint4 x0 = __ldg(x_base + (int64_t)t * n_u4 + q);
                        int32_t s = acc[t];
                        s = ck_sk_dp4a((int32_t)x0.x, (int32_t)w0.x, s);
                        s = ck_sk_dp4a((int32_t)x0.y, (int32_t)w0.y, s);
                        s = ck_sk_dp4a((int32_t)x0.z, (int32_t)w0.z, s);
                        s = ck_sk_dp4a((int32_t)x0.w, (int32_t)w0.w, s);
                        acc[t] = s;
                    }
                }
            }
        }
    } else {
        for (int q = lane; q < K4; q += 32) {
            int32_t wv = __ldg(W_i8 + (int64_t)row * K4 + q);
            #pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t < m_cnt) {
                    acc[t] = ck_sk_dp4a(__ldg(X_i8 + (int64_t)(m0 + t) * K4 + q), wv, acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < m_cnt) {
            int64_t sv = ck_sk_warp_sum_i64((int64_t)acc[t]);
            if (lane == 0) {
                float val = fmaf((float)sv * ws, __ldg(x_sc + m0 + t), b);
                ck_sk_store_out(Y, (int64_t)(m0 + t) * N + row, val, out_mode);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_dp4a_r4_sk1_tm1(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) { ck_dp4a_r4_sk1_core<1>(X, xs, W, ws, b, Y, M, N, K4, out_mode); }

extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_dp4a_r4_sk1_tm4(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) { ck_dp4a_r4_sk1_core<4>(X, xs, W, ws, b, Y, M, N, K4, out_mode); }

extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_dp4a_r4_sk1_tm8(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) { ck_dp4a_r4_sk1_core<8>(X, xs, W, ws, b, Y, M, N, K4, out_mode); }

extern "C" __global__ void __launch_bounds__(128, 2) ck_w8a8_dp4a_r4_sk1_tm16(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) { ck_dp4a_r4_sk1_core<16>(X, xs, W, ws, b, Y, M, N, K4, out_mode); }
"""

SPLITK_DENSE_KERNELS = (
    "ck_splitk_quant_tok_to_i8",
    "ck_w8a8_dp4a_r1_sk4_tm1",
    "ck_w8a8_dp4a_r1_sk4_tm4",
    "ck_w8a8_dp4a_r1_sk4_tm8",
    "ck_w8a8_dp4a_r1_sk2_tm1",
    "ck_w8a8_dp4a_r1_sk2_tm4",
    "ck_w8a8_dp4a_r1_sk2_tm8",
    "ck_w8a8_dp4a_r4_sk1_tm1",
    "ck_w8a8_dp4a_r4_sk1_tm4",
    "ck_w8a8_dp4a_r4_sk1_tm8",
    "ck_w8a8_dp4a_r4_sk1_tm16",
)

# ---------------------------------------------------------------------------
# Header-free NVRTC Source 2: Single-Pass Fused Glue Kernels
# ---------------------------------------------------------------------------

FUSED_GLUE_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ float ck_gl_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t ck_gl_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ uint32_t ck_gl_pack_bf16x2(float a, float b) {
    return (uint32_t)ck_gl_f32_to_bf16(a) | (((uint32_t)ck_gl_f32_to_bf16(b)) << 16);
}
__device__ __forceinline__ float ck_gl_silu_mul(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}
__device__ __forceinline__ float ck_gl_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ int ck_gl_q_i8(float v, float inv) {
    int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v * inv)));
    return q & 0xFF;
}
__device__ __forceinline__ int32_t ck_gl_pack4_i8(float v0, float v1, float v2, float v3, float inv) {
    return (int32_t)(
        ck_gl_q_i8(v0, inv)
        | (ck_gl_q_i8(v1, inv) << 8)
        | (ck_gl_q_i8(v2, inv) << 16)
        | (ck_gl_q_i8(v3, inv) << 24)
    );
}
__device__ __forceinline__ float ck_gl_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float ck_gl_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
__device__ __forceinline__ void ck_gl_warp_fwht128(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        bool hi = ((lane & mask) != 0);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    const float inv_s = 0.08838834764831845f;
    v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
}

// =========================================================================
// 1. Fused 4-Stream HC Mix + Residual + RMSNorm + Triple-Output INT8 Quant
//    Optimized for D = 2048 (16 k128 groups = 8 warps x 2 groups/warp).
//    Grid = (M, 1, 1), Block = (256, 1, 1).
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) ck_hc_res_rmsnorm_triple_quant_d2048(
    uint16_t*       __restrict__ h_st,        // [4, M, 2048] BF16 (in-place updated)
    const uint16_t* __restrict__ y_att,       // [M, 2048] BF16
    const uint16_t* __restrict__ hc_mix,      // [4, 4] BF16
    const uint16_t* __restrict__ rms_w,       // [2048] BF16
    int32_t*        __restrict__ x_tok_i8x4,  // [M, 512]
    float*          __restrict__ x_tok_sc,    // [M]
    int32_t*        __restrict__ x_w4_i8x4,   // [M, 512]
    float*          __restrict__ x_w4_sc,     // [M, 16]
    int32_t*        __restrict__ x_st_i8x4,   // [M, 512]
    float*          __restrict__ x_st_sc,     // [M, 16]
    int M,
    float eps
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_mix[16];
    __shared__ float sm_sq[8];
    __shared__ float sm_am[8];

    if (tid < 16) sm_mix[tid] = ck_gl_bf16_to_f32(__ldg(hc_mix + tid));
    __syncthreads();

    const int64_t md_u2 = (int64_t)M * 512LL;
    const int g0 = wid * 2;
    const int g1 = g0 + 1;
    const int idx0 = g0 * 32 + lane;
    const int idx1 = g1 * 32 + lane;

    uint2* h0_p = reinterpret_cast<uint2*>(h_st) + (int64_t)m * 512LL;
    const uint2* ya_p = reinterpret_cast<const uint2*>(y_att) + (int64_t)m * 512LL;
    const uint2* rw_p = reinterpret_cast<const uint2*>(rms_w);

    float norm_v0[4], norm_v1[4];
    float sq_sum = 0.0f;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = (p == 0) ? idx0 : idx1;
        uint2 ya_u = __ldg(ya_p + idx);
        uint2 rw_u = __ldg(rw_p + idx);
        float ya[4] = {
            ck_gl_bf16_to_f32((uint16_t)(ya_u.x & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(ya_u.x >> 16)),
            ck_gl_bf16_to_f32((uint16_t)(ya_u.y & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(ya_u.y >> 16))
        };
        float rw[4] = {
            ck_gl_bf16_to_f32((uint16_t)(rw_u.x & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(rw_u.x >> 16)),
            ck_gl_bf16_to_f32((uint16_t)(rw_u.y & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(rw_u.y >> 16))
        };
        float hs[4][4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint2 hu = __ldg(h0_p + (int64_t)s * md_u2 + idx);
            hs[s][0] = ck_gl_bf16_to_f32((uint16_t)(hu.x & 0xFFFFu));
            hs[s][1] = ck_gl_bf16_to_f32((uint16_t)(hu.x >> 16));
            hs[s][2] = ck_gl_bf16_to_f32((uint16_t)(hu.y & 0xFFFFu));
            hs[s][3] = ck_gl_bf16_to_f32((uint16_t)(hu.y >> 16));
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float m0 = sm_mix[s * 4 + 0], m1 = sm_mix[s * 4 + 1], m2 = sm_mix[s * 4 + 2], m3 = sm_mix[s * 4 + 3];
            float o0 = m0 * hs[0][0] + m1 * hs[1][0] + m2 * hs[2][0] + m3 * hs[3][0] + ya[0];
            float o1 = m0 * hs[0][1] + m1 * hs[1][1] + m2 * hs[2][1] + m3 * hs[3][1] + ya[1];
            float o2 = m0 * hs[0][2] + m1 * hs[1][2] + m2 * hs[2][2] + m3 * hs[3][2] + ya[2];
            float o3 = m0 * hs[0][3] + m1 * hs[1][3] + m2 * hs[2][3] + m3 * hs[3][3] + ya[3];
            h0_p[(int64_t)s * md_u2 + idx] = make_uint2(ck_gl_pack_bf16x2(o0, o1), ck_gl_pack_bf16x2(o2, o3));
            if (s == 0) {
                sq_sum = fmaf(o0, o0, sq_sum);
                sq_sum = fmaf(o1, o1, sq_sum);
                sq_sum = fmaf(o2, o2, sq_sum);
                sq_sum = fmaf(o3, o3, sq_sum);
                if (p == 0) {
                    norm_v0[0] = o0 * rw[0]; norm_v0[1] = o1 * rw[1]; norm_v0[2] = o2 * rw[2]; norm_v0[3] = o3 * rw[3];
                } else {
                    norm_v1[0] = o0 * rw[0]; norm_v1[1] = o1 * rw[1]; norm_v1[2] = o2 * rw[2]; norm_v1[3] = o3 * rw[3];
                }
            }
        }
    }

    sq_sum = ck_gl_warp_sum(sq_sum);
    if (lane == 0) sm_sq[wid] = sq_sum;
    __syncthreads();
    float tot_sq = sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3] + sm_sq[4] + sm_sq[5] + sm_sq[6] + sm_sq[7];
    float inv_rms = 1.0f / sqrtf(tot_sq * (1.0f / 2048.0f) + eps);

    float am_g0 = 0.0f, am_g1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        norm_v0[i] *= inv_rms;
        norm_v1[i] *= inv_rms;
        am_g0 = fmaxf(am_g0, fabsf(norm_v0[i]));
        am_g1 = fmaxf(am_g1, fabsf(norm_v1[i]));
    }

    am_g0 = ck_gl_warp_max(am_g0);
    am_g1 = ck_gl_warp_max(am_g1);
    float tok_am_w = fmaxf(am_g0, am_g1);
    if (lane == 0) sm_am[wid] = tok_am_w;

    float sc_w4_0 = (am_g0 > 0.0f) ? (am_g0 * (1.0f / 127.0f)) : 0.0f;
    float inv_w4_0 = (am_g0 > 0.0f) ? (127.0f / am_g0) : 0.0f;
    float sc_w4_1 = (am_g1 > 0.0f) ? (am_g1 * (1.0f / 127.0f)) : 0.0f;
    float inv_w4_1 = (am_g1 > 0.0f) ? (127.0f / am_g1) : 0.0f;
    x_w4_i8x4[(int64_t)m * 512LL + idx0] = ck_gl_pack4_i8(norm_v0[0], norm_v0[1], norm_v0[2], norm_v0[3], inv_w4_0);
    x_w4_i8x4[(int64_t)m * 512LL + idx1] = ck_gl_pack4_i8(norm_v1[0], norm_v1[1], norm_v1[2], norm_v1[3], inv_w4_1);
    if (lane == 0) {
        x_w4_sc[(int64_t)m * 16LL + g0] = sc_w4_0;
        x_w4_sc[(int64_t)m * 16LL + g1] = sc_w4_1;
    }

    __syncthreads();
    float gmax = fmaxf(
        fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3])),
        fmaxf(fmaxf(sm_am[4], sm_am[5]), fmaxf(sm_am[6], sm_am[7]))
    );
    float sc_tok = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    float inv_tok = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) x_tok_sc[m] = sc_tok;
    x_tok_i8x4[(int64_t)m * 512LL + idx0] = ck_gl_pack4_i8(norm_v0[0], norm_v0[1], norm_v0[2], norm_v0[3], inv_tok);
    x_tok_i8x4[(int64_t)m * 512LL + idx1] = ck_gl_pack4_i8(norm_v1[0], norm_v1[1], norm_v1[2], norm_v1[3], inv_tok);

    ck_gl_warp_fwht128(norm_v0[0], norm_v0[1], norm_v0[2], norm_v0[3], lane);
    float am_s0 = ck_gl_warp_max(fmaxf(fmaxf(fabsf(norm_v0[0]), fabsf(norm_v0[1])), fmaxf(fabsf(norm_v0[2]), fabsf(norm_v0[3]))));
    float sc_s0 = (am_s0 > 0.0f) ? (am_s0 * (1.0f / 127.0f)) : 0.0f;
    float inv_s0 = (am_s0 > 0.0f) ? (127.0f / am_s0) : 0.0f;
    x_st_i8x4[(int64_t)m * 512LL + idx0] = ck_gl_pack4_i8(norm_v0[0], norm_v0[1], norm_v0[2], norm_v0[3], inv_s0);
    if (lane == 0) x_st_sc[(int64_t)m * 16LL + g0] = sc_s0;

    ck_gl_warp_fwht128(norm_v1[0], norm_v1[1], norm_v1[2], norm_v1[3], lane);
    float am_s1 = ck_gl_warp_max(fmaxf(fmaxf(fabsf(norm_v1[0]), fabsf(norm_v1[1])), fmaxf(fabsf(norm_v1[2]), fabsf(norm_v1[3]))));
    float sc_s1 = (am_s1 > 0.0f) ? (am_s1 * (1.0f / 127.0f)) : 0.0f;
    float inv_s1 = (am_s1 > 0.0f) ? (127.0f / am_s1) : 0.0f;
    x_st_i8x4[(int64_t)m * 512LL + idx1] = ck_gl_pack4_i8(norm_v1[0], norm_v1[1], norm_v1[2], norm_v1[3], inv_s1);
    if (lane == 0) x_st_sc[(int64_t)m * 16LL + g1] = sc_s1;
}

// =========================================================================
// 2. Fused MoE Top-8 Epilogue + Shared Expert + 4-Stream Residual + RMSNorm + INT8 Quant
//    Grid = (M, 1, 1), Block = (256, 1, 1) for D = 2048.
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) ck_moe_epilogue_rmsnorm_quant_d2048(
    const uint16_t* __restrict__ dn_flat,     // [T, 2048] BF16
    const int32_t*  __restrict__ tok_row_idx, // [M, 8]
    const uint16_t* __restrict__ y_sh,         // [M, 2048] BF16
    const uint16_t* __restrict__ rms_w,        // [2048] BF16
    uint16_t*       __restrict__ h_st,         // [4, M, 2048] BF16 (in-place updated)
    int32_t*        __restrict__ x_next_i8x4,  // [M, 512]
    float*          __restrict__ x_next_sc,    // [M]
    const float*    __restrict__ topk_weights, // [M, 8] FP32 or nullptr (unweighted 0.125 mean)
    const float*    __restrict__ shared_gate,  // [M] FP32 pre-sigmoid logit or nullptr (1.0)
    int M,
    int total_rows,
    float eps
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t sm_rows[8];
    __shared__ float sm_w[8];
    __shared__ float sm_sh_scale;
    __shared__ float sm_sq[8];
    __shared__ float sm_am[8];

    if (tid < 8) {
        sm_rows[tid] = __ldg(tok_row_idx + m * 8 + tid);
        sm_w[tid] = (topk_weights != nullptr) ? __ldg(topk_weights + m * 8 + tid) : 0.125f;
    }
    if (tid == 0) {
        sm_sh_scale = (shared_gate != nullptr) ? ck_gl_sigmoid(__ldg(shared_gate + m)) : 1.0f;
    }
    __syncthreads();

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint4* dn_u4 = reinterpret_cast<const uint4*>(dn_flat);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int r = sm_rows[k];
        if (r >= 0 && r < total_rows) {
            float wk = sm_w[k];
            uint4 v = __ldg(dn_u4 + (int64_t)r * 256LL + tid);
            acc[0] = fmaf(ck_gl_bf16_to_f32((uint16_t)(v.x & 0xFFFFu)), wk, acc[0]);
            acc[1] = fmaf(ck_gl_bf16_to_f32((uint16_t)(v.x >> 16)),      wk, acc[1]);
            acc[2] = fmaf(ck_gl_bf16_to_f32((uint16_t)(v.y & 0xFFFFu)), wk, acc[2]);
            acc[3] = fmaf(ck_gl_bf16_to_f32((uint16_t)(v.y >> 16)),      wk, acc[3]);
            acc[4] = fmaf(ck_gl_bf16_to_f32((uint16_t)(v.z & 0xFFFFu)), wk, acc[4]);
            acc[5] = fmaf(ck_gl_bf16_to_f32((uint16_t)(v.z >> 16)),      wk, acc[5]);
            acc[6] = fmaf(ck_gl_bf16_to_f32((uint16_t)(v.w & 0xFFFFu)), wk, acc[6]);
            acc[7] = fmaf(ck_gl_bf16_to_f32((uint16_t)(v.w >> 16)),      wk, acc[7]);
        }
    }

    uint4 sh_u = __ldg(reinterpret_cast<const uint4*>(y_sh) + (int64_t)m * 256LL + tid);
    float sh_s = sm_sh_scale;
    float delta[8];
    delta[0] = fmaf(ck_gl_bf16_to_f32((uint16_t)(sh_u.x & 0xFFFFu)), sh_s, acc[0]);
    delta[1] = fmaf(ck_gl_bf16_to_f32((uint16_t)(sh_u.x >> 16)),      sh_s, acc[1]);
    delta[2] = fmaf(ck_gl_bf16_to_f32((uint16_t)(sh_u.y & 0xFFFFu)), sh_s, acc[2]);
    delta[3] = fmaf(ck_gl_bf16_to_f32((uint16_t)(sh_u.y >> 16)),      sh_s, acc[3]);
    delta[4] = fmaf(ck_gl_bf16_to_f32((uint16_t)(sh_u.z & 0xFFFFu)), sh_s, acc[4]);
    delta[5] = fmaf(ck_gl_bf16_to_f32((uint16_t)(sh_u.z >> 16)),      sh_s, acc[5]);
    delta[6] = fmaf(ck_gl_bf16_to_f32((uint16_t)(sh_u.w & 0xFFFFu)), sh_s, acc[6]);
    delta[7] = fmaf(ck_gl_bf16_to_f32((uint16_t)(sh_u.w >> 16)),      sh_s, acc[7]);

    uint4* h_u4 = reinterpret_cast<uint4*>(h_st) + (int64_t)m * 256LL + tid;
    const int64_t md_u4 = (int64_t)M * 256LL;
    float h0_new[8];
    float sq_sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 hu = __ldg(h_u4 + (int64_t)s * md_u4);
        float v0 = ck_gl_bf16_to_f32((uint16_t)(hu.x & 0xFFFFu)) + delta[0];
        float v1 = ck_gl_bf16_to_f32((uint16_t)(hu.x >> 16))      + delta[1];
        float v2 = ck_gl_bf16_to_f32((uint16_t)(hu.y & 0xFFFFu)) + delta[2];
        float v3 = ck_gl_bf16_to_f32((uint16_t)(hu.y >> 16))      + delta[3];
        float v4 = ck_gl_bf16_to_f32((uint16_t)(hu.z & 0xFFFFu)) + delta[4];
        float v5 = ck_gl_bf16_to_f32((uint16_t)(hu.z >> 16))      + delta[5];
        float v6 = ck_gl_bf16_to_f32((uint16_t)(hu.w & 0xFFFFu)) + delta[6];
        float v7 = ck_gl_bf16_to_f32((uint16_t)(hu.w >> 16))      + delta[7];
        h_u4[(int64_t)s * md_u4] = make_uint4(
            ck_gl_pack_bf16x2(v0, v1), ck_gl_pack_bf16x2(v2, v3),
            ck_gl_pack_bf16x2(v4, v5), ck_gl_pack_bf16x2(v6, v7)
        );
        if (s == 0) {
            h0_new[0] = v0; h0_new[1] = v1; h0_new[2] = v2; h0_new[3] = v3;
            h0_new[4] = v4; h0_new[5] = v5; h0_new[6] = v6; h0_new[7] = v7;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq_sum = fmaf(h0_new[i], h0_new[i], sq_sum);
        }
    }

    sq_sum = ck_gl_warp_sum(sq_sum);
    if (lane == 0) sm_sq[wid] = sq_sum;
    __syncthreads();
    float tot_sq = sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3] + sm_sq[4] + sm_sq[5] + sm_sq[6] + sm_sq[7];
    float inv_rms = 1.0f / sqrtf(tot_sq * (1.0f / 2048.0f) + eps);

    uint4 rw_u = __ldg(reinterpret_cast<const uint4*>(rms_w) + tid);
    float rw[8] = {
        ck_gl_bf16_to_f32((uint16_t)(rw_u.x & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(rw_u.x >> 16)),
        ck_gl_bf16_to_f32((uint16_t)(rw_u.y & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(rw_u.y >> 16)),
        ck_gl_bf16_to_f32((uint16_t)(rw_u.z & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(rw_u.z >> 16)),
        ck_gl_bf16_to_f32((uint16_t)(rw_u.w & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(rw_u.w >> 16))
    };
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h0_new[i] = h0_new[i] * inv_rms * rw[i];
        am = fmaxf(am, fabsf(h0_new[i]));
    }
    am = ck_gl_warp_max(am);
    if (lane == 0) sm_am[wid] = am;
    __syncthreads();
    float gmax = fmaxf(
        fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3])),
        fmaxf(fmaxf(sm_am[4], sm_am[5]), fmaxf(sm_am[6], sm_am[7]))
    );
    float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) x_next_sc[m] = sc;

    int2* out2 = reinterpret_cast<int2*>(x_next_i8x4 + (int64_t)m * 512LL);
    out2[tid] = make_int2(
        ck_gl_pack4_i8(h0_new[0], h0_new[1], h0_new[2], h0_new[3], inv),
        ck_gl_pack4_i8(h0_new[4], h0_new[5], h0_new[6], h0_new[7], inv)
    );
}

// =========================================================================
// 3. Fused Read-Only BF16 State Linear Projection + in_proj_ab Sigmoid Gating
//    Computes y[m, h, j] = (sum_k q[m, h, k] * state[h, k, j])
//                        * sigmoid(a[m, h]) * (0.5 + 0.5 * sigmoid(b[m, h]))
//    NOTE: Reads a const BF16 state tensor; does NOT perform Qwen4 FP32
//    gated-delta-rule decay, delta update, or in-place state writeback.
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4) ck_gdn_state_ab_bf16(
    const uint16_t* __restrict__ qkvz,      // [M, 6144] BF16 (q=[0..4095], ab=[4096..4159])
    const uint16_t* __restrict__ state,     // [32, 128, 128] BF16 (const)
    uint16_t*       __restrict__ y_out,     // [M, 4096] BF16
    int M
) {
    const int64_t bid = (int64_t)blockIdx.x;
    const int m = (int)(bid >> 5);
    const int h = (int)(bid & 31);
    if (h >= 32 || m >= M) return;
    const int j = (int)threadIdx.x;

    __shared__ float sm_q[128];
    __shared__ float sm_gate;

    const uint16_t* q_row = qkvz + (int64_t)m * 6144LL + h * 128;
    sm_q[j] = ck_gl_bf16_to_f32(__ldg(q_row + j));
    if (j == 0) {
        float a_val = ck_gl_bf16_to_f32(__ldg(qkvz + (int64_t)m * 6144LL + 4096 + h));
        float b_val = ck_gl_bf16_to_f32(__ldg(qkvz + (int64_t)m * 6144LL + 4096 + 32 + h));
        sm_gate = ck_gl_sigmoid(a_val) * (0.5f + 0.5f * ck_gl_sigmoid(b_val));
    }
    __syncthreads();

    const uint16_t* st_h = state + (int64_t)h * (128LL * 128LL) + j;
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 128; k += 2) {
        float s0 = ck_gl_bf16_to_f32(__ldg(st_h + k * 128));
        float s1 = ck_gl_bf16_to_f32(__ldg(st_h + (k + 1) * 128));
        acc0 = fmaf(sm_q[k],     s0, acc0);
        acc1 = fmaf(sm_q[k + 1], s1, acc1);
    }
    float val = (acc0 + acc1) * sm_gate;
    y_out[(int64_t)m * 4096LL + h * 128 + j] = ck_gl_f32_to_bf16(val);
}

extern "C" __global__ void __launch_bounds__(64, 8) ck_gdn_state_ab_bf16_s64(
    const uint16_t* __restrict__ qkvz,      // [M, 6144] BF16
    const uint16_t* __restrict__ state,     // [32, 128, 128] BF16 (const)
    uint16_t*       __restrict__ y_out,     // [M, 4096] BF16
    int M
) {
    const int64_t bid = (int64_t)blockIdx.x;
    const int m = (int)(bid >> 6);
    const int hb = (int)(bid & 63);
    const int h = hb >> 1;
    const int half = hb & 1;
    if (h >= 32 || m >= M) return;
    const int tid = (int)threadIdx.x;
    const int j = half * 64 + tid;

    __shared__ float sm_q[128];
    __shared__ float sm_gate;

    const uint16_t* q_row = qkvz + (int64_t)m * 6144LL + h * 128;
    sm_q[tid]      = ck_gl_bf16_to_f32(__ldg(q_row + tid));
    sm_q[tid + 64] = ck_gl_bf16_to_f32(__ldg(q_row + tid + 64));
    if (tid == 0) {
        float a_val = ck_gl_bf16_to_f32(__ldg(qkvz + (int64_t)m * 6144LL + 4096 + h));
        float b_val = ck_gl_bf16_to_f32(__ldg(qkvz + (int64_t)m * 6144LL + 4096 + 32 + h));
        sm_gate = ck_gl_sigmoid(a_val) * (0.5f + 0.5f * ck_gl_sigmoid(b_val));
    }
    __syncthreads();

    const uint16_t* st_h = state + (int64_t)h * (128LL * 128LL) + j;
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 128; k += 2) {
        float s0 = ck_gl_bf16_to_f32(__ldg(st_h + k * 128));
        float s1 = ck_gl_bf16_to_f32(__ldg(st_h + (k + 1) * 128));
        acc0 = fmaf(sm_q[k],     s0, acc0);
        acc1 = fmaf(sm_q[k + 1], s1, acc1);
    }
    y_out[(int64_t)m * 4096LL + h * 128 + j] = ck_gl_f32_to_bf16((acc0 + acc1) * sm_gate);
}

// =========================================================================
// 4. Single-Launch Exact Top-8 Router Selection over [M, 256] BF16 Logits
//    Tracks per-lane eligibility independently of value so -Inf rows never
//    emit duplicate expert IDs.
// =========================================================================
__device__ __forceinline__ bool ck_gl_router_better(
    int32_t oa, float ov, int32_t oi, int32_t a, float v, int32_t id
) {
    if (oa != a) return oa > a;
    if (oa == 0) return false;
    bool ov_nan = isnan(ov);
    bool v_nan = isnan(v);
    if (ov_nan != v_nan) return !ov_nan;
    if (ov > v) return true;
    if (ov < v) return false;
    return oi < id;
}

extern "C" __global__ void __launch_bounds__(256, 4) ck_router_topk8_bf16(
    const uint16_t* __restrict__ logits,     // [M, 256] BF16
    float*          __restrict__ topk_vals,  // [M, 8] FP32
    int32_t*        __restrict__ topk_idx,   // [M, 8] INT32
    int M
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_val[8];
    __shared__ int32_t sm_idx[8];
    __shared__ int32_t sm_avail[8];
    __shared__ int32_t sm_win;

    const float NEG_INF = -__int_as_float(0x7f800000);
    float my_v = ck_gl_bf16_to_f32(__ldg(logits + (int64_t)m * 256LL + tid));
    int32_t my_i = tid;
    int32_t my_avail = 1;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = my_v;
        int32_t id = my_i;
        int32_t av = my_avail;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, off);
            int32_t oa = __shfl_xor_sync(0xFFFFFFFFu, av, off);
            if (ck_gl_router_better(oa, ov, oi, av, v, id)) {
                v = ov;
                id = oi;
                av = oa;
            }
        }
        if (lane == 0) {
            sm_val[wid] = v;
            sm_idx[wid] = id;
            sm_avail[wid] = av;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? sm_val[lane] : NEG_INF;
            int32_t bi = (lane < 8) ? sm_idx[lane] : 999;
            int32_t ba = (lane < 8) ? sm_avail[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                int32_t oa = __shfl_xor_sync(0xFFFFFFFFu, ba, off);
                if (ck_gl_router_better(oa, ov, oi, ba, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    ba = oa;
                }
            }
            if (lane == 0) {
                topk_vals[(int64_t)m * 8LL + k] = bv;
                topk_idx[(int64_t)m * 8LL + k] = bi;
                sm_win = bi;
            }
        }
        __syncthreads();
        if (my_i == sm_win) my_avail = 0;
    }
}

// =========================================================================
// 5. Single-Pass Fused SwiGLU + Per-Token INT8 Quant (BF16 gate_up [M, 2*H])
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) ck_swiglu_quant_tok_bf16_i8(
    const uint16_t* __restrict__ gate_up,  // [M, 2*H] BF16
    int32_t*        __restrict__ x_i8x4,   // [M, H/4]
    float*          __restrict__ x_sc,     // [M]
    int M, int H
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    __shared__ float sm_max[8];

    const uint16_t* g_row = gate_up + (int64_t)m * (int64_t)(H << 1);
    const uint16_t* u_row = g_row + H;

    if (H == 512) {
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        float mx = 0.0f;
        if (tid < 128) {
            uint2 gu = __ldg(reinterpret_cast<const uint2*>(g_row) + tid);
            uint2 uu = __ldg(reinterpret_cast<const uint2*>(u_row) + tid);
            v0 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.x & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(uu.x & 0xFFFFu)));
            v1 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.x >> 16)),      ck_gl_bf16_to_f32((uint16_t)(uu.x >> 16)));
            v2 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.y & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(uu.y & 0xFFFFu)));
            v3 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.y >> 16)),      ck_gl_bf16_to_f32((uint16_t)(uu.y >> 16)));
            mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        }
        mx = ck_gl_warp_max(mx);
        if ((tid & 31) == 0) sm_max[tid >> 5] = mx;
        __syncthreads();
        float gmax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
        float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
        if (tid == 0) x_sc[m] = sc;
        if (tid < 128) {
            x_i8x4[(int64_t)m * 128LL + tid] = ck_gl_pack4_i8(v0, v1, v2, v3, inv);
        }
        return;
    }

    const int H4 = H >> 2;
    const uint2* g_u2 = reinterpret_cast<const uint2*>(g_row);
    const uint2* u_u2 = reinterpret_cast<const uint2*>(u_row);
    float mx = 0.0f;
    for (int q = tid; q < H4; q += 256) {
        uint2 gu = __ldg(g_u2 + q);
        uint2 uu = __ldg(u_u2 + q);
        float v0 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.x & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(uu.x & 0xFFFFu)));
        float v1 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.x >> 16)),      ck_gl_bf16_to_f32((uint16_t)(uu.x >> 16)));
        float v2 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.y & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(uu.y & 0xFFFFu)));
        float v3 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.y >> 16)),      ck_gl_bf16_to_f32((uint16_t)(uu.y >> 16)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    mx = ck_gl_warp_max(mx);
    if ((tid & 31) == 0) sm_max[tid >> 5] = mx;
    __syncthreads();
    float gmax = fmaxf(
        fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3])),
        fmaxf(fmaxf(sm_max[4], sm_max[5]), fmaxf(sm_max[6], sm_max[7]))
    );
    float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) x_sc[m] = sc;

    int32_t* out = x_i8x4 + (int64_t)m * H4;
    for (int q = tid; q < H4; q += 256) {
        uint2 gu = __ldg(g_u2 + q);
        uint2 uu = __ldg(u_u2 + q);
        float v0 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.x & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(uu.x & 0xFFFFu)));
        float v1 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.x >> 16)),      ck_gl_bf16_to_f32((uint16_t)(uu.x >> 16)));
        float v2 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.y & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(uu.y & 0xFFFFu)));
        float v3 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.y >> 16)),      ck_gl_bf16_to_f32((uint16_t)(uu.y >> 16)));
        out[q] = ck_gl_pack4_i8(v0, v1, v2, v3, inv);
    }
}

// =========================================================================
// 6. Fused MoE SwiGLU-k128-Quant + Shared Expert SwiGLU-Tok-Quant
//    Grid = (T * (K/128) + M, 1, 1), Block = (128, 1, 1).
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 6) ck_swiglu_quant_moe_and_shared_bf16(
    const uint16_t* __restrict__ moe_gu,        // [T, 2*K] BF16
    const int32_t*  __restrict__ expert_offsets,// [E_uniq + 1]
    int32_t*        __restrict__ moe_i8x4,      // [T, K/4]
    float*          __restrict__ moe_sc,        // [T, K/128]
    const uint16_t* __restrict__ sh_gu,         // [M, 1024] BF16 (H=512)
    int32_t*        __restrict__ sh_i8x4,       // [M, 128]
    float*          __restrict__ sh_sc,         // [M]
    int T, int k_w4, int K, int M
) {
    const int n_g128 = K >> 7;
    const int moe_blks = T * n_g128;
    const int blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    if (blk < moe_blks) {
        if (tid >= 32) return;
        const int lane = tid;
        const int row = blk / n_g128;
        const int g = blk - row * n_g128;
        int w4_tok_end = (k_w4 > 0 && expert_offsets != 0) ? __ldg(expert_offsets + k_w4) : 0;
        if (w4_tok_end < 0) w4_tok_end = 0;
        if (w4_tok_end > T) w4_tok_end = T;
        const int k0 = g * 128 + lane * 4;
        const int64_t row_base = (int64_t)row * (int64_t)(K << 1);
        const uint2 gb = __ldg(reinterpret_cast<const uint2*>(moe_gu + row_base + k0));
        const uint2 ub = __ldg(reinterpret_cast<const uint2*>(moe_gu + row_base + K + k0));
        float v0 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gb.x & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(ub.x & 0xFFFFu)));
        float v1 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gb.x >> 16)),      ck_gl_bf16_to_f32((uint16_t)(ub.x >> 16)));
        float v2 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gb.y & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(ub.y & 0xFFFFu)));
        float v3 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gb.y >> 16)),      ck_gl_bf16_to_f32((uint16_t)(ub.y >> 16)));
        if (row >= w4_tok_end) ck_gl_warp_fwht128(v0, v1, v2, v3, lane);

        float am = ck_gl_warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        moe_i8x4[(int64_t)row * (int64_t)(K >> 2) + (int64_t)(g * 32 + lane)] = ck_gl_pack4_i8(v0, v1, v2, v3, inv);
        if (lane == 0) moe_sc[(int64_t)row * (int64_t)n_g128 + (int64_t)g] = sc;
    } else {
        const int m = blk - moe_blks;
        if (m >= M) return;
        __shared__ float sm_max[4];
        const uint16_t* g_row = sh_gu + (int64_t)m * 1024LL;
        const uint16_t* u_row = g_row + 512;
        uint2 gu = __ldg(reinterpret_cast<const uint2*>(g_row) + tid);
        uint2 uu = __ldg(reinterpret_cast<const uint2*>(u_row) + tid);
        float v0 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.x & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(uu.x & 0xFFFFu)));
        float v1 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.x >> 16)),      ck_gl_bf16_to_f32((uint16_t)(uu.x >> 16)));
        float v2 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.y & 0xFFFFu)), ck_gl_bf16_to_f32((uint16_t)(uu.y & 0xFFFFu)));
        float v3 = ck_gl_silu_mul(ck_gl_bf16_to_f32((uint16_t)(gu.y >> 16)),      ck_gl_bf16_to_f32((uint16_t)(uu.y >> 16)));
        float mx = ck_gl_warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        if ((tid & 31) == 0) sm_max[tid >> 5] = mx;
        __syncthreads();
        float gmax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
        float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
        if (tid == 0) sh_sc[m] = sc;
        sh_i8x4[(int64_t)m * 128LL + tid] = ck_gl_pack4_i8(v0, v1, v2, v3, inv);
    }
}
"""

FUSED_GLUE_KERNELS = (
    "ck_hc_res_rmsnorm_triple_quant_d2048",
    "ck_moe_epilogue_rmsnorm_quant_d2048",
    "ck_gdn_state_ab_bf16",
    "ck_gdn_state_ab_bf16_s64",
    "ck_router_topk8_bf16",
    "ck_swiglu_quant_tok_bf16_i8",
    "ck_swiglu_quant_moe_and_shared_bf16",
)

_DTYPE_TO_MODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}


def _get_splitk_dense_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.splitk_dense.v1",
        SPLITK_DENSE_SRC,
        SPLITK_DENSE_KERNELS,
        "splitk_dense_kernels.cu",
        device=device,
    )


def _get_fused_glue_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.fused_glue.v2",
        FUSED_GLUE_SRC,
        FUSED_GLUE_KERNELS,
        "fused_glue_kernels.cu",
        device=device,
    )


# ---------------------------------------------------------------------------
# Public Dispatch & CUDA / CPU Implementations
# ---------------------------------------------------------------------------


def choose_splitk_dense_variant(m: int, n: int, k: int, num_sms: int = 128) -> tuple[str, int, int]:
    """Select optimal ``(kernel_name, rows_per_cta, tile_m)`` for ``(m, n, k, num_sms)``."""
    _ = num_sms
    n_u4 = k // 16
    if m <= 1:
        tm = 1
    elif m <= 4:
        tm = 4
    elif m <= 8:
        tm = 8
    else:
        tm = 16

    if tm == 16:
        return "ck_w8a8_dp4a_r4_sk1_tm16", 4, 16

    # Split-K4 for small-N projections (e.g. router [256x2048], sh_gu [1024x2048])
    if n_u4 >= 128 and n <= 1024 and tm <= 4:
        return f"ck_w8a8_dp4a_r1_sk4_tm{tm}", 1, tm
    # Split-K2 for medium-N projections (e.g. O_proj [2048x4096], QKVZ [6144x2048])
    if n_u4 >= 128 and n <= 16384:
        return f"ck_w8a8_dp4a_r1_sk2_tm{tm}", 2, tm
    # Multi-row 1-warp/row (zero smem, 4-acc ILP at M=1) for large-N lm_head & short-K
    return f"ck_w8a8_dp4a_r4_sk1_tm{tm}", 4, tm


# Maximum K guaranteed safe against per-lane int32 DP4A accumulator overflow even for worst-case
# int8 (-128 * -128 = 16384): each warp lane accumulates at most ceil(K / 512) groups of 16 products
# (8191 * 16 * 16384 = 2,147,221,504 <= 2^31 - 1), with cross-lane reduction in int64.
_MAX_SAFE_DP4A_K = 4_193_792


def _aligned_contiguous(
    t: torch.Tensor, align_bytes: int, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Return a contiguous tensor whose base pointer is aligned to ``align_bytes``."""
    out = t if dtype is None or t.dtype == dtype else t.to(dtype)
    if not out.is_contiguous():
        out = out.contiguous()
    if out.numel() > 0 and align_bytes > 1 and (out.data_ptr() % align_bytes) != 0:
        out = out.clone()
    return out


def _require_output_buffer(
    t: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    name: str,
    align_bytes: int = 4,
) -> None:
    """Validate an output or in-place tensor's exact shape, dtype, contiguity, and alignment."""
    if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous {dtype} with shape {shape}, "
            f"got {tuple(t.shape)} {t.dtype} contiguous={t.is_contiguous()}"
        )
    if t.numel() > 0 and align_bytes > 1 and (t.data_ptr() % align_bytes) != 0:
        raise ValueError(
            f"{name} data pointer must be {align_bytes}-byte aligned for vectorized stores"
        )


@contextlib.contextmanager
def _cuda_stream_scope(dev: torch.device, stream_ptr: int | None, *tracked: torch.Tensor | None):
    """Run tensor preparation, allocations, and kernel launch under the owning stream."""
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


def quant_tok_to_i8_cpu(
    x: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference for per-token symmetric INT8 quantization (packed ``int32`` + ``fp32`` scale)."""
    _ = stream_ptr
    if x.ndim != 2 or x.shape[1] % 4 != 0:
        raise ValueError(f"x must be 2D with K % 4 == 0, got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    if m == 0 or k == 0:
        q_empty = out_i8x4 if out_i8x4 is not None else torch.empty((m, k // 4), dtype=torch.int32, device=x.device)
        s_empty = out_sc if out_sc is not None else torch.empty((m,), dtype=torch.float32, device=x.device)
        return q_empty, s_empty
    xf = x.float()
    has_nan = torch.isnan(xf).any(dim=-1)
    xf_no_nan = torch.where(torch.isnan(xf), torch.zeros_like(xf), xf)
    am = xf_no_nan.abs().amax(dim=-1)
    has_inf = torch.isinf(am) & ~has_nan
    finite_pos = (~has_nan) & (~has_inf) & (am > 0.0)

    sc = torch.zeros_like(am)
    sc = torch.where(finite_pos, am / 127.0, sc)
    sc = torch.where(has_inf, am, sc)
    sc = torch.where(has_nan, torch.full_like(am, float("nan")), sc)

    safe_am = torch.where(finite_pos, am, torch.ones_like(am))
    scaled = (xf / safe_am.unsqueeze(-1)) * 127.0
    q_finite = torch.round(torch.clamp(scaled, -127.0, 127.0))
    q_finite = torch.where(finite_pos.unsqueeze(-1), q_finite, torch.zeros_like(q_finite))

    q_inf = torch.where(
        torch.isinf(xf),
        torch.where(xf > 0.0, torch.full_like(xf, 127.0), torch.full_like(xf, -127.0)),
        torch.zeros_like(xf),
    )
    q_all = torch.where(has_inf.unsqueeze(-1), q_inf, q_finite)
    q_all = torch.where(has_nan.unsqueeze(-1), torch.zeros_like(q_all), q_all)
    q_i32 = q_all.to(torch.int8).contiguous().view(torch.int32).reshape(m, k // 4)
    sc_c = sc.contiguous()
    if out_i8x4 is not None:
        out_i8x4.copy_(q_i32)
        q_i32 = out_i8x4
    if out_sc is not None:
        out_sc.copy_(sc_c)
        sc_c = out_sc
    return q_i32, sc_c


def quant_tok_to_i8_cuda(
    x: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``uint4`` register-cached per-token symmetric INT8 quantizer."""
    if x.ndim != 2 or x.shape[1] % 4 != 0:
        raise ValueError(f"x must be 2D with K % 4 == 0, got {tuple(x.shape)}")
    if x.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported dtype {x.dtype}; expected float16, bfloat16, or float32")
    dev = assert_same_cuda_device(x, out_i8x4, out_sc)
    m, k = int(x.shape[0]), int(x.shape[1])
    if out_i8x4 is not None and (
        out_i8x4.shape != (m, k // 4) or out_i8x4.dtype != torch.int32 or not out_i8x4.is_contiguous()
    ):
        raise ValueError(f"out_i8x4 must be contiguous int32 {(m, k // 4)}, got {tuple(out_i8x4.shape)} {out_i8x4.dtype}")
    if out_sc is not None and (out_sc.shape != (m,) or out_sc.dtype != torch.float32 or not out_sc.is_contiguous()):
        raise ValueError(f"out_sc must be contiguous float32 {(m,)}, got {tuple(out_sc.shape)} {out_sc.dtype}")
    with _cuda_stream_scope(dev, stream_ptr, x, out_i8x4, out_sc) as eff_stream:
        x_c = x.contiguous()
        if out_i8x4 is None:
            out_i8x4 = torch.empty((m, k // 4), dtype=torch.int32, device=dev)
        if out_sc is None:
            out_sc = torch.empty((m,), dtype=torch.float32, device=dev)
        if m == 0 or k == 0:
            return out_i8x4, out_sc
        rt = _get_splitk_dense_runtime(dev)
        rt.launch(
            "ck_splitk_quant_tok_to_i8",
            (m, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(x_c.data_ptr()),
                ctypes.c_uint64(out_i8x4.data_ptr()),
                ctypes.c_uint64(out_sc.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(k),
                ctypes.c_int32(_DTYPE_TO_MODE[x_c.dtype]),
            ],
            stream_ptr=eff_stream,
        )
    return out_i8x4, out_sc


def w8a8_dp4a_splitk_dense_cpu(
    x_i8x4: torch.Tensor,
    x_sc: torch.Tensor,
    w_i8x4: torch.Tensor,
    w_sc: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    variant: str = "auto",
    num_sms: int = 128,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for intra-block Split-K W8A8-DP4A dense GEMM."""
    _ = (variant, num_sms, stream_ptr)
    if x_i8x4.ndim != 2 or w_i8x4.ndim != 2 or x_i8x4.dtype != torch.int32 or w_i8x4.dtype != torch.int32:
        raise ValueError(
            f"Expected 2D int32 x_i8x4/w_i8x4, got x={tuple(x_i8x4.shape)} {x_i8x4.dtype}, "
            f"w={tuple(w_i8x4.shape)} {w_i8x4.dtype}"
        )
    m, k4 = int(x_i8x4.shape[0]), int(x_i8x4.shape[1])
    n = int(w_i8x4.shape[0])
    if int(w_i8x4.shape[1]) != k4:
        raise ValueError(f"K4 mismatch: x_i8x4={k4} vs w_i8x4={int(w_i8x4.shape[1])}")
    k = k4 * 4
    target_dtype = out.dtype if out is not None else out_dtype
    if m == 0 or n == 0:
        if out is not None:
            return out
        return torch.empty((m, n), dtype=target_dtype, device=x_i8x4.device)
    x_q = x_i8x4.contiguous().view(torch.int8).reshape(m, k).to(torch.int64)
    w_q = w_i8x4.contiguous().view(torch.int8).reshape(n, k).to(torch.int64)
    dot_i64 = torch.matmul(x_q, w_q.t())
    y = dot_i64.to(torch.float32) * (x_sc.float().unsqueeze(-1) * w_sc.float().unsqueeze(0))
    if bias is not None:
        y = y + bias.float().unsqueeze(0)
    y_cast = y.to(target_dtype)
    if out is not None:
        out.copy_(y_cast)
        return out
    return y_cast


def w8a8_dp4a_splitk_dense_cuda(
    x_i8x4: torch.Tensor,
    x_sc: torch.Tensor,
    w_i8x4: torch.Tensor,
    w_sc: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    variant: str = "auto",
    num_sms: int = 128,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Launch intra-block Split-K (``r1_sk4`` / ``r1_sk2`` / ``r4_sk1``) W8A8-DP4A dense kernel."""
    dev = assert_same_cuda_device(x_i8x4, x_sc, w_i8x4, w_sc, bias, out)
    if x_i8x4.ndim != 2 or w_i8x4.ndim != 2 or x_i8x4.dtype != torch.int32 or w_i8x4.dtype != torch.int32:
        raise ValueError(
            f"Expected 2D int32 x_i8x4/w_i8x4, got x={tuple(x_i8x4.shape)} {x_i8x4.dtype}, "
            f"w={tuple(w_i8x4.shape)} {w_i8x4.dtype}"
        )
    m, k4 = int(x_i8x4.shape[0]), int(x_i8x4.shape[1])
    n = int(w_i8x4.shape[0])
    if int(w_i8x4.shape[1]) != k4:
        raise ValueError(f"K4 mismatch: x_i8x4={k4} vs w_i8x4={int(w_i8x4.shape[1])}")
    k = k4 * 4
    if k > _MAX_SAFE_DP4A_K:
        raise ValueError(f"K={k} exceeds safe int32 per-lane DP4A limit ({_MAX_SAFE_DP4A_K})")
    if x_sc.shape != (m,) or x_sc.dtype != torch.float32:
        raise ValueError(f"x_sc must be float32 {(m,)}, got {tuple(x_sc.shape)} {x_sc.dtype}")
    if w_sc.shape != (n,) or w_sc.dtype != torch.float32:
        raise ValueError(f"w_sc must be float32 {(n,)}, got {tuple(w_sc.shape)} {w_sc.dtype}")
    if bias is not None and (bias.shape != (n,) or bias.dtype != torch.float32):
        raise ValueError(f"bias must be float32 {(n,)}, got {tuple(bias.shape)} {bias.dtype}")
    if out is not None:
        if out.shape != (m, n) or not out.is_contiguous():
            raise ValueError(f"out must be contiguous {(m, n)}, got {tuple(out.shape)}")
        out_dtype = out.dtype
    if out_dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported out_dtype {out_dtype}")

    with _cuda_stream_scope(dev, stream_ptr, x_i8x4, x_sc, w_i8x4, w_sc, bias, out) as eff_stream:
        if out is None:
            out = torch.empty((m, n), dtype=out_dtype, device=dev)
        if m == 0 or n == 0:
            return out

        x_i = x_i8x4.contiguous()
        x_s = x_sc.contiguous()
        w_i = w_i8x4.contiguous()
        w_s = w_sc.contiguous()
        b_c = bias.contiguous() if bias is not None else None

        if variant == "auto":
            kname, rows_per_cta, tm = choose_splitk_dense_variant(m, n, k, num_sms=num_sms)
        else:
            kname = variant
            if "_r1_sk4_" in kname:
                rows_per_cta = 1
            elif "_r1_sk2_" in kname:
                rows_per_cta = 2
            else:
                rows_per_cta = 4
            tm = int(kname.rsplit("_tm", 1)[1])

        grid_x = (n + rows_per_cta - 1) // rows_per_cta
        grid_y = (m + tm - 1) // tm
        rt = _get_splitk_dense_runtime(dev)
        rt.launch(
            kname,
            (grid_x, grid_y, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(x_i.data_ptr()),
                ctypes.c_uint64(x_s.data_ptr()),
                ctypes.c_uint64(w_i.data_ptr()),
                ctypes.c_uint64(w_s.data_ptr()),
                ctypes.c_uint64(b_c.data_ptr() if b_c is not None else 0),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(n),
                ctypes.c_int32(k4),
                ctypes.c_int32(_DTYPE_TO_MODE[out_dtype]),
            ],
            stream_ptr=eff_stream,
        )
    return out


def _fwht128_torch(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    v = x.float().reshape(-1, orig[-1] // 128, 128)
    h = 1
    while h < 128:
        v = v.reshape(-1, 128 // (2 * h), 2, h)
        a, b = v[..., 0, :], v[..., 1, :]
        v = torch.stack([a + b, a - b], dim=-2).reshape(-1, 128)
        h *= 2
    return (v * (1.0 / (128.0 ** 0.5))).reshape(orig)


def _quant_k128_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = int(x.shape[0]), int(x.shape[1])
    xg = x.float().reshape(m, k // 128, 128)
    am = xg.abs().amax(dim=-1)
    sc = torch.where(am > 0.0, am / 127.0, torch.zeros_like(am))
    inv = torch.where(am > 0.0, 127.0 / am.clamp_min(1e-38), torch.zeros_like(am))
    q = torch.round(xg * inv.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    return q.view(torch.int32).reshape(m, k // 4), sc.contiguous()


def hc_res_rmsnorm_triple_quant_cpu(
    h_st: torch.Tensor,
    y_att: torch.Tensor,
    hc_mix: torch.Tensor,
    rms_w: torch.Tensor,
    x_tok_i8x4: torch.Tensor,
    x_tok_sc: torch.Tensor,
    x_w4_i8x4: torch.Tensor,
    x_w4_sc: torch.Tensor,
    x_st_i8x4: torch.Tensor,
    x_st_sc: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    """CPU reference for fused 4-stream HC mix + residual + RMSNorm + triple INT8 quant."""
    h_new = torch.einsum("ij,jmd->imd", hc_mix.float(), h_st.float()) + y_att.float().unsqueeze(0)
    h_st.copy_(h_new.to(torch.bfloat16))
    h0 = h_new[0]
    inv_rms = 1.0 / torch.sqrt((h0 * h0).mean(dim=-1, keepdim=True) + eps)
    h0_norm = h0 * inv_rms * rms_w.float()
    tok_q, tok_s = quant_tok_to_i8_cpu(h0_norm)
    w4_q, w4_s = _quant_k128_torch(h0_norm)
    st_q, st_s = _quant_k128_torch(_fwht128_torch(h0_norm))
    x_tok_i8x4.copy_(tok_q)
    x_tok_sc.copy_(tok_s)
    x_w4_i8x4.copy_(w4_q)
    x_w4_sc.copy_(w4_s)
    x_st_i8x4.copy_(st_q)
    x_st_sc.copy_(st_s)


def hc_res_rmsnorm_triple_quant_cuda(
    h_st: torch.Tensor,
    y_att: torch.Tensor,
    hc_mix: torch.Tensor,
    rms_w: torch.Tensor,
    x_tok_i8x4: torch.Tensor,
    x_tok_sc: torch.Tensor,
    x_w4_i8x4: torch.Tensor,
    x_w4_sc: torch.Tensor,
    x_st_i8x4: torch.Tensor,
    x_st_sc: torch.Tensor,
    *,
    eps: float = 1e-6,
    stream_ptr: int | None = None,
) -> None:
    """Launch fused 4-stream HC mix + residual + RMSNorm + triple-output INT8 quant (``D=2048``)."""
    dev = assert_same_cuda_device(
        h_st, y_att, hc_mix, rms_w, x_tok_i8x4, x_tok_sc, x_w4_i8x4, x_w4_sc, x_st_i8x4, x_st_sc
    )
    if h_st.ndim != 3 or int(h_st.shape[0]) != 4 or int(h_st.shape[2]) != 2048:
        raise ValueError(f"Expected h_st [4, M, 2048], got {tuple(h_st.shape)}")
    m = int(h_st.shape[1])
    if y_att.shape != (m, 2048) or y_att.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 y_att {(m, 2048)}, got {tuple(y_att.shape)} {y_att.dtype}")
    if hc_mix.shape != (4, 4) or hc_mix.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 hc_mix (4, 4), got {tuple(hc_mix.shape)} {hc_mix.dtype}")
    if rms_w.shape != (2048,) or rms_w.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 rms_w (2048,), got {tuple(rms_w.shape)} {rms_w.dtype}")
    _require_output_buffer(h_st, (4, m, 2048), torch.bfloat16, "h_st", align_bytes=8)
    _require_output_buffer(x_tok_i8x4, (m, 512), torch.int32, "x_tok_i8x4", align_bytes=4)
    _require_output_buffer(x_tok_sc, (m,), torch.float32, "x_tok_sc", align_bytes=4)
    _require_output_buffer(x_w4_i8x4, (m, 512), torch.int32, "x_w4_i8x4", align_bytes=4)
    _require_output_buffer(x_w4_sc, (m, 16), torch.float32, "x_w4_sc", align_bytes=4)
    _require_output_buffer(x_st_i8x4, (m, 512), torch.int32, "x_st_i8x4", align_bytes=4)
    _require_output_buffer(x_st_sc, (m, 16), torch.float32, "x_st_sc", align_bytes=4)
    if m == 0:
        return
    with _cuda_stream_scope(
        dev,
        stream_ptr,
        h_st,
        y_att,
        hc_mix,
        rms_w,
        x_tok_i8x4,
        x_tok_sc,
        x_w4_i8x4,
        x_w4_sc,
        x_st_i8x4,
        x_st_sc,
    ) as eff_stream:
        y_att_c = _aligned_contiguous(y_att, 8)
        hc_mix_c = _aligned_contiguous(hc_mix, 2)
        rms_w_c = _aligned_contiguous(rms_w, 8)
        rt = _get_fused_glue_runtime(dev)
        rt.launch(
            "ck_hc_res_rmsnorm_triple_quant_d2048",
            (m, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(h_st.data_ptr()),
                ctypes.c_uint64(y_att_c.data_ptr()),
                ctypes.c_uint64(hc_mix_c.data_ptr()),
                ctypes.c_uint64(rms_w_c.data_ptr()),
                ctypes.c_uint64(x_tok_i8x4.data_ptr()),
                ctypes.c_uint64(x_tok_sc.data_ptr()),
                ctypes.c_uint64(x_w4_i8x4.data_ptr()),
                ctypes.c_uint64(x_w4_sc.data_ptr()),
                ctypes.c_uint64(x_st_i8x4.data_ptr()),
                ctypes.c_uint64(x_st_sc.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_float(eps),
            ],
            stream_ptr=eff_stream,
        )


def moe_epilogue_rmsnorm_quant_cpu(
    dn_flat: torch.Tensor,
    tok_row_idx: torch.Tensor,
    y_sh: torch.Tensor,
    rms_w: torch.Tensor,
    h_st: torch.Tensor,
    x_next_i8x4: torch.Tensor,
    x_next_sc: torch.Tensor,
    *,
    topk_weights: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    eps: float = 1e-6,
    stream_ptr: int | None = None,
) -> None:
    """CPU reference for fused Top-8 MoE epilogue + shared expert + residual + RMSNorm + INT8 quant.

    Supports explicit normalized routing weights ``topk_weights [M, 8]`` and optional
    sigmoid-gated shared expert logit ``shared_gate [M]`` (or ``[M, 1]``). When omitted,
    falls back to unweighted uniform ``1/8`` expert averaging and ungated shared add.
    """
    _ = stream_ptr
    if y_sh.ndim != 2 or int(y_sh.shape[1]) != 2048:
        raise ValueError(f"Expected y_sh [M, 2048], got {tuple(y_sh.shape)}")
    m = int(y_sh.shape[0])
    if dn_flat.ndim != 2 or int(dn_flat.shape[1]) != 2048:
        raise ValueError(f"Expected dn_flat [T, 2048], got {tuple(dn_flat.shape)}")
    if tok_row_idx.shape != (m, 8) or tok_row_idx.dtype != torch.int32:
        raise ValueError(f"Expected int32 tok_row_idx {(m, 8)}, got {tuple(tok_row_idx.shape)} {tok_row_idx.dtype}")
    if rms_w.shape != (2048,):
        raise ValueError(f"Expected rms_w (2048,), got {tuple(rms_w.shape)}")
    if h_st.shape != (4, m, 2048):
        raise ValueError(f"Expected h_st {(4, m, 2048)}, got {tuple(h_st.shape)}")
    if x_next_i8x4.shape != (m, 512) or x_next_sc.shape != (m,):
        raise ValueError(
            f"Expected x_next_i8x4 {(m, 512)} and x_next_sc {(m,)}, "
            f"got {tuple(x_next_i8x4.shape)} and {tuple(x_next_sc.shape)}"
        )
    if m == 0:
        return
    total_rows = int(dn_flat.shape[0])
    valid = (tok_row_idx >= 0) & (tok_row_idx < total_rows)
    if total_rows > 0:
        safe_idx = tok_row_idx.long().clamp(0, total_rows - 1)
        gathered = dn_flat.float()[safe_idx] * valid.unsqueeze(-1).float()  # [M, 8, 2048]
    else:
        gathered = torch.zeros((m, 8, 2048), dtype=torch.float32, device=dn_flat.device)
    if topk_weights is not None:
        if topk_weights.shape != (m, 8):
            raise ValueError(f"Expected topk_weights {(m, 8)}, got {tuple(topk_weights.shape)}")
        routed = (gathered * topk_weights.float().unsqueeze(-1)).sum(dim=1)
    else:
        routed = gathered.mean(dim=1)
    sh = y_sh.float()
    if shared_gate is not None:
        sg = shared_gate.float().reshape(-1)
        if sg.shape != (m,):
            raise ValueError(f"Expected shared_gate of length {m}, got {tuple(shared_gate.shape)}")
        sh = sh * torch.sigmoid(sg).unsqueeze(-1)
    delta = routed + sh
    h_new = h_st.float() + delta.unsqueeze(0)
    h_st.copy_(h_new.to(torch.bfloat16))
    h0 = h_new[0]
    inv_rms = 1.0 / torch.sqrt((h0 * h0).mean(dim=-1, keepdim=True) + eps)
    h0_norm = h0 * inv_rms * rms_w.float()
    q, sc = quant_tok_to_i8_cpu(h0_norm)
    x_next_i8x4.copy_(q)
    x_next_sc.copy_(sc)


def moe_epilogue_rmsnorm_quant_cuda(
    dn_flat: torch.Tensor,
    tok_row_idx: torch.Tensor,
    y_sh: torch.Tensor,
    rms_w: torch.Tensor,
    h_st: torch.Tensor,
    x_next_i8x4: torch.Tensor,
    x_next_sc: torch.Tensor,
    *,
    topk_weights: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    eps: float = 1e-6,
    stream_ptr: int | None = None,
) -> None:
    """Launch fused Top-8 MoE epilogue + shared expert + residual + RMSNorm + INT8 quant (``D=2048``).

    Args:
        topk_weights: Optional ``[M, 8]`` normalized routing weights (FP32/BF16/FP16).
            When ``None``, uses unweighted uniform ``0.125`` mean across the 8 routed experts.
        shared_gate: Optional ``[M]`` or ``[M, 1]`` pre-sigmoid shared-expert gate logits
            (applies ``sigmoid(shared_gate) * y_sh``). When ``None``, adds ``y_sh`` ungated.
    """
    dev = assert_same_cuda_device(
        dn_flat, tok_row_idx, y_sh, rms_w, h_st, x_next_i8x4, x_next_sc, topk_weights, shared_gate
    )
    if y_sh.ndim != 2 or int(y_sh.shape[1]) != 2048 or y_sh.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 y_sh [M, 2048], got {tuple(y_sh.shape)} {y_sh.dtype}")
    m = int(y_sh.shape[0])
    if dn_flat.ndim != 2 or int(dn_flat.shape[1]) != 2048 or dn_flat.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 dn_flat [T, 2048], got {tuple(dn_flat.shape)} {dn_flat.dtype}")
    total_rows = int(dn_flat.shape[0])
    if tok_row_idx.shape != (m, 8) or tok_row_idx.dtype != torch.int32:
        raise ValueError(f"Expected int32 tok_row_idx {(m, 8)}, got {tuple(tok_row_idx.shape)} {tok_row_idx.dtype}")
    if rms_w.shape != (2048,) or rms_w.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 rms_w (2048,), got {tuple(rms_w.shape)} {rms_w.dtype}")
    _require_output_buffer(h_st, (4, m, 2048), torch.bfloat16, "h_st", align_bytes=16)
    _require_output_buffer(x_next_i8x4, (m, 512), torch.int32, "x_next_i8x4", align_bytes=8)
    _require_output_buffer(x_next_sc, (m,), torch.float32, "x_next_sc", align_bytes=4)
    if topk_weights is not None and topk_weights.shape != (m, 8):
        raise ValueError(f"Expected topk_weights {(m, 8)}, got {tuple(topk_weights.shape)}")
    if shared_gate is not None and (shared_gate.numel() != m or shared_gate.ndim not in (1, 2)):
        raise ValueError(f"Expected 1D/2D shared_gate with {m} elements, got {tuple(shared_gate.shape)}")
    if m == 0:
        return
    with _cuda_stream_scope(
        dev, stream_ptr, dn_flat, tok_row_idx, y_sh, rms_w, h_st, x_next_i8x4, x_next_sc, topk_weights, shared_gate
    ) as eff_stream:
        dn_c = _aligned_contiguous(dn_flat, 16)
        tri_c = _aligned_contiguous(tok_row_idx, 4)
        y_sh_c = _aligned_contiguous(y_sh, 16)
        rms_c = _aligned_contiguous(rms_w, 16)
        tw_c = _aligned_contiguous(topk_weights, 4, torch.float32) if topk_weights is not None else None
        sg_c = _aligned_contiguous(shared_gate.reshape(m), 4, torch.float32) if shared_gate is not None else None
        rt = _get_fused_glue_runtime(dev)
        rt.launch(
            "ck_moe_epilogue_rmsnorm_quant_d2048",
            (m, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(dn_c.data_ptr()),
                ctypes.c_uint64(tri_c.data_ptr()),
                ctypes.c_uint64(y_sh_c.data_ptr()),
                ctypes.c_uint64(rms_c.data_ptr()),
                ctypes.c_uint64(h_st.data_ptr()),
                ctypes.c_uint64(x_next_i8x4.data_ptr()),
                ctypes.c_uint64(x_next_sc.data_ptr()),
                ctypes.c_uint64(tw_c.data_ptr() if tw_c is not None else 0),
                ctypes.c_uint64(sg_c.data_ptr() if sg_c is not None else 0),
                ctypes.c_int32(m),
                ctypes.c_int32(total_rows),
                ctypes.c_float(eps),
            ],
            stream_ptr=eff_stream,
        )


def gdn_state_ab_bf16_cpu(
    qkvz: torch.Tensor,
    state: torch.Tensor,
    y_out: torch.Tensor | None = None,
    *,
    split64: bool = True,
) -> torch.Tensor:
    """CPU reference for read-only BF16 linear state projection + ``in_proj_ab`` sigmoid gating.

    Computes ``y[m, h, j] = (sum_k q[m, h, k] * state[h, k, j]) * sigmoid(a[m, h]) * (0.5 + 0.5 * sigmoid(b[m, h]))``
    where ``qkvz`` has exact shape ``[M, 6144]`` (``q = qkvz[:, :4096]``, ``a = qkvz[:, 4096:4128]``,
    ``b = qkvz[:, 4128:4160]``) and ``state`` is a read-only ``[32, 128, 128]`` BF16 matrix.

    Note: This is a read-only linear state projection helper, NOT the full Qwen4 FP32
    gated-delta-rule recurrence (which applies L2 normalization, decay, delta update, and
    in-place FP32 state writeback).
    """
    _ = split64
    if qkvz.ndim != 2 or int(qkvz.shape[1]) != 6144 or qkvz.dtype != torch.bfloat16:
        raise ValueError(f"gdn_state_ab_bf16 requires bfloat16 qkvz [M, 6144], got {tuple(qkvz.shape)} {qkvz.dtype}")
    if tuple(state.shape) != (32, 128, 128) or state.dtype != torch.bfloat16:
        raise ValueError(
            f"gdn_state_ab_bf16 requires bfloat16 state (32, 128, 128), got {tuple(state.shape)} {state.dtype}"
        )
    m = int(qkvz.shape[0])
    if y_out is not None and (tuple(y_out.shape) != (m, 4096) or y_out.dtype != torch.bfloat16):
        raise ValueError(f"y_out must be bfloat16 {(m, 4096)}, got {tuple(y_out.shape)} {y_out.dtype}")
    if m == 0:
        return y_out if y_out is not None else torch.empty((0, 4096), dtype=torch.bfloat16, device=qkvz.device)
    q_ref = qkvz[:, :4096].float().reshape(m, 32, 128)
    a_ref = torch.sigmoid(qkvz[:, 4096:4128].float())
    b_ref = 0.5 + 0.5 * torch.sigmoid(qkvz[:, 4128:4160].float())
    out = (torch.einsum("mhk,hkj->mhj", q_ref, state.float()) * (a_ref * b_ref).unsqueeze(-1)).reshape(m, 4096)
    out_bf16 = out.to(torch.bfloat16)
    if y_out is not None:
        y_out.copy_(out_bf16)
        return y_out
    return out_bf16


def gdn_state_ab_bf16_cuda(
    qkvz: torch.Tensor,
    state: torch.Tensor,
    y_out: torch.Tensor | None = None,
    *,
    split64: bool = True,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Launch read-only BF16 linear state projection + ``in_proj_ab`` sigmoid gating.

    Reads ``qkvz [M, 6144]`` BF16 and read-only ``state [32, 128, 128]`` BF16 to compute
    ``y[m, h, j] = (sum_k q[m, h, k] * state[h, k, j]) * sigmoid(a[m, h]) * (0.5 + 0.5 * sigmoid(b[m, h]))``.
    Does NOT perform Qwen4 FP32 gated-delta-rule decay, delta correction, or state writeback.
    """
    dev = assert_same_cuda_device(qkvz, state, y_out)
    if qkvz.ndim != 2 or int(qkvz.shape[1]) != 6144 or qkvz.dtype != torch.bfloat16:
        raise ValueError(f"gdn_state_ab_bf16 requires bfloat16 qkvz [M, 6144], got {tuple(qkvz.shape)} {qkvz.dtype}")
    if tuple(state.shape) != (32, 128, 128) or state.dtype != torch.bfloat16:
        raise ValueError(
            f"gdn_state_ab_bf16 requires bfloat16 state (32, 128, 128), got {tuple(state.shape)} {state.dtype}"
        )
    m = int(qkvz.shape[0])
    if y_out is not None:
        _require_output_buffer(y_out, (m, 4096), torch.bfloat16, "y_out", align_bytes=2)
    with _cuda_stream_scope(dev, stream_ptr, qkvz, state, y_out) as eff_stream:
        if y_out is None:
            y_out = torch.empty((m, 4096), dtype=torch.bfloat16, device=dev)
        if m == 0:
            return y_out
        q_c = _aligned_contiguous(qkvz, 2)
        s_c = _aligned_contiguous(state, 2)
        rt = _get_fused_glue_runtime(dev)
        if split64 and m <= 4:
            rt.launch(
                "ck_gdn_state_ab_bf16_s64",
                (m * 64, 1, 1),
                (64, 1, 1),
                [
                    ctypes.c_uint64(q_c.data_ptr()),
                    ctypes.c_uint64(s_c.data_ptr()),
                    ctypes.c_uint64(y_out.data_ptr()),
                    ctypes.c_int32(m),
                ],
                stream_ptr=eff_stream,
            )
        else:
            rt.launch(
                "ck_gdn_state_ab_bf16",
                (m * 32, 1, 1),
                (128, 1, 1),
                [
                    ctypes.c_uint64(q_c.data_ptr()),
                    ctypes.c_uint64(s_c.data_ptr()),
                    ctypes.c_uint64(y_out.data_ptr()),
                    ctypes.c_int32(m),
                ],
                stream_ptr=eff_stream,
            )
    return y_out


def router_topk8_bf16_cpu(
    logits: torch.Tensor,
    topk_vals: torch.Tensor | None = None,
    topk_idx: torch.Tensor | None = None,
    *,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference for exact Top-8 router selection over ``[M, 256]`` BF16 logits."""
    _ = stream_ptr
    if logits.ndim != 2 or int(logits.shape[1]) != 256:
        raise ValueError(f"router_topk8_bf16 requires logits shape [M, 256], got {tuple(logits.shape)}")
    if logits.dtype != torch.bfloat16:
        raise ValueError(f"router_topk8_bf16 requires bfloat16 logits, got {logits.dtype}")
    m = int(logits.shape[0])
    if topk_vals is not None and (topk_vals.shape != (m, 8) or topk_vals.dtype != torch.float32):
        raise ValueError(f"topk_vals must be float32 {(m, 8)}, got {tuple(topk_vals.shape)} {topk_vals.dtype}")
    if topk_idx is not None and (topk_idx.shape != (m, 8) or topk_idx.dtype != torch.int32):
        raise ValueError(f"topk_idx must be int32 {(m, 8)}, got {tuple(topk_idx.shape)} {topk_idx.dtype}")
    if m == 0:
        vals = topk_vals if topk_vals is not None else torch.empty((0, 8), dtype=torch.float32, device=logits.device)
        idx_i32 = topk_idx if topk_idx is not None else torch.empty((0, 8), dtype=torch.int32, device=logits.device)
        return vals, idx_i32
    vals, idx = torch.topk(logits.float(), k=8, dim=-1, largest=True, sorted=True)
    idx_i32 = idx.to(torch.int32)
    if topk_vals is not None:
        topk_vals.copy_(vals)
        vals = topk_vals
    if topk_idx is not None:
        topk_idx.copy_(idx_i32)
        idx_i32 = topk_idx
    return vals, idx_i32


def router_topk8_bf16_cuda(
    logits: torch.Tensor,
    topk_vals: torch.Tensor | None = None,
    topk_idx: torch.Tensor | None = None,
    *,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch single-CTA exact Top-8 router selection over ``[M, 256]`` BF16 logits."""
    dev = assert_same_cuda_device(logits, topk_vals, topk_idx)
    if logits.ndim != 2 or int(logits.shape[1]) != 256:
        raise ValueError(f"router_topk8_bf16 requires logits shape [M, 256], got {tuple(logits.shape)}")
    if logits.dtype != torch.bfloat16:
        raise ValueError(f"router_topk8_bf16 requires bfloat16 logits, got {logits.dtype}")
    m = int(logits.shape[0])
    if topk_vals is not None and (
        topk_vals.shape != (m, 8) or topk_vals.dtype != torch.float32 or not topk_vals.is_contiguous()
    ):
        raise ValueError(
            f"topk_vals must be contiguous float32 {(m, 8)}, got {tuple(topk_vals.shape)} {topk_vals.dtype}"
        )
    if topk_idx is not None and (
        topk_idx.shape != (m, 8) or topk_idx.dtype != torch.int32 or not topk_idx.is_contiguous()
    ):
        raise ValueError(
            f"topk_idx must be contiguous int32 {(m, 8)}, got {tuple(topk_idx.shape)} {topk_idx.dtype}"
        )
    with _cuda_stream_scope(dev, stream_ptr, logits, topk_vals, topk_idx) as eff_stream:
        l_c = logits.contiguous()
        if topk_vals is None:
            topk_vals = torch.empty((m, 8), dtype=torch.float32, device=dev)
        if topk_idx is None:
            topk_idx = torch.empty((m, 8), dtype=torch.int32, device=dev)
        if m == 0:
            return topk_vals, topk_idx
        rt = _get_fused_glue_runtime(dev)
        rt.launch(
            "ck_router_topk8_bf16",
            (m, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(l_c.data_ptr()),
                ctypes.c_uint64(topk_vals.data_ptr()),
                ctypes.c_uint64(topk_idx.data_ptr()),
                ctypes.c_int32(m),
            ],
            stream_ptr=eff_stream,
        )
    return topk_vals, topk_idx


def swiglu_quant_tok_bf16_i8_cpu(
    gate_up: torch.Tensor,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference for fused SwiGLU + per-token symmetric INT8 quantization."""
    if gate_up.ndim != 2 or gate_up.dtype != torch.bfloat16:
        raise ValueError(f"Expected 2D bfloat16 gate_up [M, 2*H], got {tuple(gate_up.shape)} {gate_up.dtype}")
    width = int(gate_up.shape[1])
    if width % 8 != 0:
        raise ValueError(f"gate_up width 2*H must be a multiple of 8 (H % 4 == 0), got {width}")
    m = int(gate_up.shape[0])
    h = width // 2
    if x_i8x4 is not None and (tuple(x_i8x4.shape) != (m, h // 4) or x_i8x4.dtype != torch.int32):
        raise ValueError(f"x_i8x4 must be int32 {(m, h // 4)}, got {tuple(x_i8x4.shape)} {x_i8x4.dtype}")
    if x_sc is not None and (tuple(x_sc.shape) != (m,) or x_sc.dtype != torch.float32):
        raise ValueError(f"x_sc must be float32 {(m,)}, got {tuple(x_sc.shape)} {x_sc.dtype}")
    if m == 0 or h == 0:
        q = x_i8x4 if x_i8x4 is not None else torch.empty((m, h // 4), dtype=torch.int32, device=gate_up.device)
        sc = x_sc if x_sc is not None else torch.empty((m,), dtype=torch.float32, device=gate_up.device)
        return q, sc
    act = fn.silu(gate_up[:, :h].float()) * gate_up[:, h:].float()
    q, sc = quant_tok_to_i8_cpu(act)
    if x_i8x4 is not None:
        x_i8x4.copy_(q)
        q = x_i8x4
    if x_sc is not None:
        x_sc.copy_(sc)
        sc = x_sc
    return q, sc


def swiglu_quant_tok_bf16_i8_cuda(
    gate_up: torch.Tensor,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
    *,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch single-pass fused SwiGLU + per-token INT8 quant (``H % 4 == 0``, fast path ``H == 512``)."""
    dev = assert_same_cuda_device(gate_up, x_i8x4, x_sc)
    if gate_up.ndim != 2 or gate_up.dtype != torch.bfloat16:
        raise ValueError(f"Expected 2D bfloat16 gate_up [M, 2*H], got {tuple(gate_up.shape)} {gate_up.dtype}")
    width = int(gate_up.shape[1])
    if width % 8 != 0:
        raise ValueError(f"gate_up width 2*H must be a multiple of 8 (H % 4 == 0), got {width}")
    m = int(gate_up.shape[0])
    h = width // 2
    if x_i8x4 is not None:
        _require_output_buffer(x_i8x4, (m, h // 4), torch.int32, "x_i8x4", align_bytes=4)
    if x_sc is not None:
        _require_output_buffer(x_sc, (m,), torch.float32, "x_sc", align_bytes=4)
    with _cuda_stream_scope(dev, stream_ptr, gate_up, x_i8x4, x_sc) as eff_stream:
        if x_i8x4 is None:
            x_i8x4 = torch.empty((m, h // 4), dtype=torch.int32, device=dev)
        if x_sc is None:
            x_sc = torch.empty((m,), dtype=torch.float32, device=dev)
        if m == 0 or h == 0:
            return x_i8x4, x_sc
        gu_c = _aligned_contiguous(gate_up, 8)
        rt = _get_fused_glue_runtime(dev)
        rt.launch(
            "ck_swiglu_quant_tok_bf16_i8",
            (m, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(gu_c.data_ptr()),
                ctypes.c_uint64(x_i8x4.data_ptr()),
                ctypes.c_uint64(x_sc.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(h),
            ],
            stream_ptr=eff_stream,
        )
    return x_i8x4, x_sc


def swiglu_quant_moe_and_shared_cpu(
    moe_gu: torch.Tensor,
    expert_offsets: torch.Tensor,
    moe_i8x4: torch.Tensor,
    moe_sc: torch.Tensor,
    sh_gu: torch.Tensor,
    sh_i8x4: torch.Tensor,
    sh_sc: torch.Tensor,
    k_w4: int,
) -> None:
    """CPU reference for fused MoE SwiGLU-k128-Quant (with selective FWHT-128) + Shared Expert SwiGLU."""
    if moe_gu.ndim != 2 or moe_gu.dtype != torch.bfloat16 or int(moe_gu.shape[1]) % 256 != 0:
        raise ValueError(f"Expected bfloat16 moe_gu [T, 2*K] with K%128==0, got {tuple(moe_gu.shape)} {moe_gu.dtype}")
    if sh_gu.ndim != 2 or sh_gu.dtype != torch.bfloat16 or int(sh_gu.shape[1]) != 1024:
        raise ValueError(f"Expected bfloat16 sh_gu [M, 1024], got {tuple(sh_gu.shape)} {sh_gu.dtype}")
    if expert_offsets.ndim != 1 or expert_offsets.dtype != torch.int32:
        raise ValueError(f"Expected 1D int32 expert_offsets, got {tuple(expert_offsets.shape)} {expert_offsets.dtype}")
    if k_w4 < 0 or (k_w4 > 0 and int(expert_offsets.shape[0]) <= k_w4):
        raise ValueError(f"k_w4={k_w4} out of range for expert_offsets len={int(expert_offsets.shape[0])}")
    t_rows = int(moe_gu.shape[0])
    k = int(moe_gu.shape[1]) // 2
    m = int(sh_gu.shape[0])
    if tuple(moe_i8x4.shape) != (t_rows, k // 4) or moe_i8x4.dtype != torch.int32:
        raise ValueError(f"moe_i8x4 must be int32 {(t_rows, k // 4)}, got {tuple(moe_i8x4.shape)} {moe_i8x4.dtype}")
    if tuple(moe_sc.shape) != (t_rows, k // 128) or moe_sc.dtype != torch.float32:
        raise ValueError(f"moe_sc must be float32 {(t_rows, k // 128)}, got {tuple(moe_sc.shape)} {moe_sc.dtype}")
    if tuple(sh_i8x4.shape) != (m, 128) or sh_i8x4.dtype != torch.int32:
        raise ValueError(f"sh_i8x4 must be int32 {(m, 128)}, got {tuple(sh_i8x4.shape)} {sh_i8x4.dtype}")
    if tuple(sh_sc.shape) != (m,) or sh_sc.dtype != torch.float32:
        raise ValueError(f"sh_sc must be float32 {(m,)}, got {tuple(sh_sc.shape)} {sh_sc.dtype}")
    w4_tok_end = int(expert_offsets[k_w4].item()) if (k_w4 > 0 and expert_offsets.numel() > k_w4) else 0
    w4_tok_end = max(0, min(t_rows, w4_tok_end))
    if t_rows > 0 and k > 0:
        act = fn.silu(moe_gu[:, :k].float()) * moe_gu[:, k:].float()
        if w4_tok_end < t_rows:
            act_rot = act.clone()
            act_rot[w4_tok_end:] = _fwht128_torch(act_rot[w4_tok_end:])
        else:
            act_rot = act
        mq, msc = _quant_k128_torch(act_rot)
        moe_i8x4.copy_(mq)
        moe_sc.copy_(msc)
    if m > 0:
        swiglu_quant_tok_bf16_i8_cpu(sh_gu, sh_i8x4, sh_sc)


def swiglu_quant_moe_and_shared_cuda(
    moe_gu: torch.Tensor,
    expert_offsets: torch.Tensor,
    moe_i8x4: torch.Tensor,
    moe_sc: torch.Tensor,
    sh_gu: torch.Tensor,
    sh_i8x4: torch.Tensor,
    sh_sc: torch.Tensor,
    k_w4: int,
    *,
    stream_ptr: int | None = None,
) -> None:
    """Launch fused MoE SwiGLU-k128-Quant + Shared Expert SwiGLU-Tok-Quant in a single grid."""
    dev = assert_same_cuda_device(moe_gu, expert_offsets, moe_i8x4, moe_sc, sh_gu, sh_i8x4, sh_sc)
    if moe_gu.ndim != 2 or moe_gu.dtype != torch.bfloat16 or int(moe_gu.shape[1]) % 256 != 0:
        raise ValueError(f"Expected bfloat16 moe_gu [T, 2*K] with K%128==0, got {tuple(moe_gu.shape)} {moe_gu.dtype}")
    if sh_gu.ndim != 2 or sh_gu.dtype != torch.bfloat16 or int(sh_gu.shape[1]) != 1024:
        raise ValueError(f"Expected bfloat16 sh_gu [M, 1024], got {tuple(sh_gu.shape)} {sh_gu.dtype}")
    if expert_offsets.ndim != 1 or expert_offsets.dtype != torch.int32:
        raise ValueError(f"Expected 1D int32 expert_offsets, got {tuple(expert_offsets.shape)} {expert_offsets.dtype}")
    if k_w4 < 0 or (k_w4 > 0 and int(expert_offsets.shape[0]) <= k_w4):
        raise ValueError(f"k_w4={k_w4} out of range for expert_offsets len={int(expert_offsets.shape[0])}")
    t_rows = int(moe_gu.shape[0])
    k = int(moe_gu.shape[1]) // 2
    m = int(sh_gu.shape[0])
    _require_output_buffer(moe_i8x4, (t_rows, k // 4), torch.int32, "moe_i8x4", align_bytes=4)
    _require_output_buffer(moe_sc, (t_rows, k // 128), torch.float32, "moe_sc", align_bytes=4)
    _require_output_buffer(sh_i8x4, (m, 128), torch.int32, "sh_i8x4", align_bytes=4)
    _require_output_buffer(sh_sc, (m,), torch.float32, "sh_sc", align_bytes=4)
    grid_x = t_rows * (k // 128) + m
    if grid_x == 0:
        return
    with _cuda_stream_scope(
        dev, stream_ptr, moe_gu, expert_offsets, moe_i8x4, moe_sc, sh_gu, sh_i8x4, sh_sc
    ) as eff_stream:
        moe_gu_c = _aligned_contiguous(moe_gu, 8)
        eoff_c = _aligned_contiguous(expert_offsets, 4)
        sh_gu_c = _aligned_contiguous(sh_gu, 8)
        rt = _get_fused_glue_runtime(dev)
        rt.launch(
            "ck_swiglu_quant_moe_and_shared_bf16",
            (grid_x, 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(moe_gu_c.data_ptr()),
                ctypes.c_uint64(eoff_c.data_ptr()),
                ctypes.c_uint64(moe_i8x4.data_ptr()),
                ctypes.c_uint64(moe_sc.data_ptr()),
                ctypes.c_uint64(sh_gu_c.data_ptr()),
                ctypes.c_uint64(sh_i8x4.data_ptr()),
                ctypes.c_uint64(sh_sc.data_ptr()),
                ctypes.c_int32(t_rows),
                ctypes.c_int32(k_w4),
                ctypes.c_int32(k),
                ctypes.c_int32(m),
            ],
            stream_ptr=eff_stream,
        )


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

_SPLITK_DENSE_PARAMS = {
    "x_i8x4": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "x_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
    "w_i8x4": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "w_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
}

register_nvrtc_op(
    "w8a8_dp4a_splitk_dense",
    cuda_fn=w8a8_dp4a_splitk_dense_cuda,
    cpu_fn=w8a8_dp4a_splitk_dense_cpu,
    cuda_constraints=FunctionConstraints(params=_SPLITK_DENSE_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_SPLITK_DENSE_PARAMS, default_devices={"cpu"}),
)

_GDN_PARAMS = {
    "qkvz": ParamConstraint(dtypes=frozenset({torch.bfloat16}), shape_rules=()),
    "state": ParamConstraint(dtypes=frozenset({torch.bfloat16}), shape_rules=()),
}

register_nvrtc_op(
    "gdn_state_ab_bf16",
    cuda_fn=gdn_state_ab_bf16_cuda,
    cpu_fn=gdn_state_ab_bf16_cpu,
    cuda_constraints=FunctionConstraints(params=_GDN_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_GDN_PARAMS, default_devices={"cpu"}),
)

_ROUTER_PARAMS = {
    "logits": ParamConstraint(dtypes=frozenset({torch.bfloat16}), shape_rules=()),
}

register_nvrtc_op(
    "router_topk8_bf16",
    cuda_fn=router_topk8_bf16_cuda,
    cpu_fn=router_topk8_bf16_cpu,
    cuda_constraints=FunctionConstraints(params=_ROUTER_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_ROUTER_PARAMS, default_devices={"cpu"}),
)

_SWIGLU_QUANT_PARAMS = {
    "gate_up": ParamConstraint(dtypes=frozenset({torch.bfloat16}), shape_rules=()),
}

register_nvrtc_op(
    "swiglu_quant_tok_bf16_i8",
    cuda_fn=swiglu_quant_tok_bf16_i8_cuda,
    cpu_fn=swiglu_quant_tok_bf16_i8_cpu,
    cuda_constraints=FunctionConstraints(params=_SWIGLU_QUANT_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_SWIGLU_QUANT_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "FUSED_GLUE_KERNELS",
    "FUSED_GLUE_SRC",
    "SPLITK_DENSE_KERNELS",
    "SPLITK_DENSE_SRC",
    "_get_fused_glue_runtime",
    "_get_splitk_dense_runtime",
    "choose_splitk_dense_variant",
    "gdn_state_ab_bf16_cpu",
    "gdn_state_ab_bf16_cuda",
    "hc_res_rmsnorm_triple_quant_cpu",
    "hc_res_rmsnorm_triple_quant_cuda",
    "moe_epilogue_rmsnorm_quant_cpu",
    "moe_epilogue_rmsnorm_quant_cuda",
    "quant_tok_to_i8_cpu",
    "quant_tok_to_i8_cuda",
    "router_topk8_bf16_cpu",
    "router_topk8_bf16_cuda",
    "swiglu_quant_moe_and_shared_cpu",
    "swiglu_quant_moe_and_shared_cuda",
    "swiglu_quant_tok_bf16_i8_cpu",
    "swiglu_quant_tok_bf16_i8_cuda",
    "w8a8_dp4a_splitk_dense_cpu",
    "w8a8_dp4a_splitk_dense_cuda",
]
