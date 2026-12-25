# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""True MT=8 single-read KV & Butterfly Reduce-Scatter 64K Split-KV GQA (d=256) kernels.

Header-free NVRTC implementation (``0 B`` register spills and ``0 B`` stack frame
across ``sm_75``, ``sm_86``, ``sm_89``, and ``sm_120``, zero ``__expf``, zero PDL,
CUDA-Graph capture safe):

1. **Register-Stationary ``MT=8`` Q-Tile Reuse:**
   Reads the entire long-context KV cache ONCE across all 8 speculative/batched
   query tokens (keeping packed 16-bit Q and FP32 accumulators in registers with
   zero spills across ``sm_75..sm_120``).
2. **Butterfly Reduce-Scatter (``__shfl_xor_sync``) + Lane-Parallel ``expf``:**
   Reduces all 8 tokens' ``Q·K`` dot products in 9 warp shuffles total (vs 40 naive)
   and computes online softmax (``m_max``, ``l_sum``, IEEE ``expf``) for token
   ``u = lane & (MT - 1)`` in lane ``u``, cutting SFU stalls by up to 8x.
3. **Adaptive Shared Memory:**
   - ``sm >= 80``: ``64 KiB`` opt-in dynamic shared memory (``TILE_K = 64``) for
     ``MT = 8`` FP16/BF16 KV, and high-occupancy ``32 KiB`` static shared memory
     (``TILE_K = 32``) for ``MT = 1, 4``.
   - ``sm_75``: ``32 KiB`` static shared memory (``TILE_K = 32``) across all ``MT``.
4. **``INT8-DP4A`` KV Fast Path (Half KV Footprint):**
   Per-(``kv_head``, token) symmetric INT8 K & V with on-the-fly in-register Q INT8
   quantization, ``2x dp4a`` per token per KV row, and static shared memory that
   fits ``sm_75..sm_120`` without opt-in dynamic smem.
"""
from __future__ import annotations

import contextlib
import ctypes
import math
import threading

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    get_nvrtc_module,
    resolve_cuda_device_index,
)

MT8_BUTTERFLY_GQA_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ float ck_gqa_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t ck_gqa_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ck_gqa_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}
__device__ __forceinline__ uint16_t ck_gqa_f32_to_f16(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}
template <int IO_MODE>
__device__ __forceinline__ float2 ck_gqa_unpack_h16x2(uint32_t p) {
    float2 r;
    if (IO_MODE == 0) {
        r.x = ck_gqa_f16_to_f32((uint16_t)(p & 0xFFFFu));
        r.y = ck_gqa_f16_to_f32((uint16_t)(p >> 16));
    } else {
        r.x = ck_gqa_bf16_to_f32((uint16_t)(p & 0xFFFFu));
        r.y = ck_gqa_bf16_to_f32((uint16_t)(p >> 16));
    }
    return r;
}
__device__ __forceinline__ int32_t ck_gqa_dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ int ck_gqa_q_i8(float v, float inv) {
    int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v * inv)));
    return q & 0xFF;
}
__device__ __forceinline__ int32_t ck_gqa_pack4_i8(float v0, float v1, float v2, float v3, float inv) {
    return (int32_t)(
        ck_gqa_q_i8(v0, inv)
        | (ck_gqa_q_i8(v1, inv) << 8)
        | (ck_gqa_q_i8(v2, inv) << 16)
        | (ck_gqa_q_i8(v3, inv) << 24)
    );
}
__device__ __forceinline__ float ck_gqa_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float ck_gqa_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// Butterfly Reduce-Scatter across 4 tokens (6 shuffles total vs 20 naive).
// Returns full 32-lane sum for token u = (lane & 3).
__device__ __forceinline__ float ck_gqa_bfly_rs4(float d0, float d1, float d2, float d3, int lane) {
    bool b0 = (lane & 1) != 0;
    bool b1 = (lane & 2) != 0;
    float s0 = (b0 ? d1 : d0) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d0 : d1, 1);
    float s1 = (b0 ? d3 : d2) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d2 : d3, 1);
    float v  = (b1 ? s1 : s0) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? s0 : s1, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    return v;
}

// Butterfly Reduce-Scatter across 8 tokens (9 shuffles total vs 40 naive).
// Returns full 32-lane sum for token u = (lane & 7).
__device__ __forceinline__ float ck_gqa_bfly_rs8(
    float d0, float d1, float d2, float d3,
    float d4, float d5, float d6, float d7,
    int lane
) {
    bool b0 = (lane & 1) != 0;
    bool b1 = (lane & 2) != 0;
    bool b2 = (lane & 4) != 0;
    float s0 = (b0 ? d1 : d0) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d0 : d1, 1);
    float s1 = (b0 ? d3 : d2) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d2 : d3, 1);
    float s2 = (b0 ? d5 : d4) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d4 : d5, 1);
    float s3 = (b0 ? d7 : d6) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d6 : d7, 1);
    float t0 = (b1 ? s1 : s0) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? s0 : s1, 2);
    float t1 = (b1 ? s3 : s2) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? s2 : s3, 2);
    float v  = (b2 ? t1 : t0) + __shfl_xor_sync(0xFFFFFFFFu, b2 ? t0 : t1, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    return v;
}

// Integer Butterfly Reduce-Scatter across 8 tokens (for INT8-DP4A KV).
__device__ __forceinline__ int32_t ck_gqa_bfly_rs8_i32(
    int32_t d0, int32_t d1, int32_t d2, int32_t d3,
    int32_t d4, int32_t d5, int32_t d6, int32_t d7,
    int lane
) {
    bool b0 = (lane & 1) != 0;
    bool b1 = (lane & 2) != 0;
    bool b2 = (lane & 4) != 0;
    int32_t s0 = (b0 ? d1 : d0) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d0 : d1, 1);
    int32_t s1 = (b0 ? d3 : d2) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d2 : d3, 1);
    int32_t s2 = (b0 ? d5 : d4) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d4 : d5, 1);
    int32_t s3 = (b0 ? d7 : d6) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d6 : d7, 1);
    int32_t t0 = (b1 ? s1 : s0) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? s0 : s1, 2);
    int32_t t1 = (b1 ? s3 : s2) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? s2 : s3, 2);
    int32_t v  = (b2 ? t1 : t0) + __shfl_xor_sync(0xFFFFFFFFu, b2 ? t0 : t1, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    return v;
}

__device__ __forceinline__ int32_t ck_gqa_bfly_rs4_i32(
    int32_t d0, int32_t d1, int32_t d2, int32_t d3, int lane
) {
    bool b0 = (lane & 1) != 0;
    bool b1 = (lane & 2) != 0;
    int32_t s0 = (b0 ? d1 : d0) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d0 : d1, 1);
    int32_t s1 = (b0 ? d3 : d2) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? d2 : d3, 1);
    int32_t v  = (b1 ? s1 : s0) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? s0 : s1, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    return v;
}

template <int IO_MODE>
__device__ __forceinline__ float ck_gqa_dot_u4_h16(
    uint4 qv, float k0x, float k0y, float k1x, float k1y,
    float k2x, float k2y, float k3x, float k3y
) {
    float2 q0 = ck_gqa_unpack_h16x2<IO_MODE>(qv.x);
    float2 q1 = ck_gqa_unpack_h16x2<IO_MODE>(qv.y);
    float2 q2 = ck_gqa_unpack_h16x2<IO_MODE>(qv.z);
    float2 q3 = ck_gqa_unpack_h16x2<IO_MODE>(qv.w);
    float d = q0.x * k0x;
    d = fmaf(q0.y, k0y, d);
    d = fmaf(q1.x, k1x, d);
    d = fmaf(q1.y, k1y, d);
    d = fmaf(q2.x, k2x, d);
    d = fmaf(q2.y, k2y, d);
    d = fmaf(q3.x, k3x, d);
    d = fmaf(q3.y, k3y, d);
    return d;
}

// =========================================================================
// 1. FP16 / BF16 Cooperative Split-KV GQA d=256 Stage 1 (MT=1, MT=4, MT=8)
//    Grid = (n_splits, H_kv, grid_z), Block = (256, 1, 1) -> 8 warps = up to 8 Q-heads/KV-head.
//    Supports parallel query-grid prefill across blockIdx.z with causal early-exit.
// =========================================================================
template <int IO_MODE, int TILE_K, int USE_DYN_SMEM, int MT>
__device__ __forceinline__ void ck_mt8_gqa_f16_s1_core(
    const uint16_t* __restrict__ Q,        // [M, H_q, 256]
    const uint16_t* __restrict__ K_cache,  // [H_kv, >=ctx, 256], head stride = k_h_stride
    const uint16_t* __restrict__ V_cache,  // [H_kv, >=ctx, 256], head stride = v_h_stride
    float*          __restrict__ part_o,   // [M, H_q, n_splits, 256]
    float*          __restrict__ part_m,   // [M, H_q, n_splits]
    float*          __restrict__ part_l,   // [M, H_q, n_splits]
    int M, int H_q, int H_kv, int ctx, int n_splits, int causal, float scale,
    int64_t k_h_stride, int64_t v_h_stride, const int32_t* __restrict__ kv_len_ptr
) {
    if (kv_len_ptr != 0) {
        const int dev_len = __ldg(kv_len_ptr);
        ctx = (dev_len < 0) ? 0 : ((dev_len < ctx) ? dev_len : ctx);
    }
    const float NEG_INF = -__int_as_float(0x7f800000);
    const int sp = (int)blockIdx.x;
    const int kh = (int)blockIdx.y;
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int gqa = H_q / H_kv;
    const int qh = kh * gqa + wid;
    const bool valid_q = (wid < gqa) && (qh < H_q);

    const int chunk = (ctx + n_splits - 1) / n_splits;
    const int t0 = sp * chunk;
    const int t1 = (t0 + chunk < ctx) ? (t0 + chunk) : ctx;
    const int tn = (t1 > t0) ? (t1 - t0) : 0;

    if (tn <= 0) {
        if (valid_q) {
            for (int mb = (int)blockIdx.z * MT; mb < M; mb += (int)gridDim.z * MT) {
                #pragma unroll
                for (int u = 0; u < MT; ++u) {
                    const int m = mb + u;
                    if (m < M) {
                        int64_t idx = ((int64_t)m * H_q + qh) * n_splits + sp;
                        if (lane == 0) { part_m[idx] = NEG_INF; part_l[idx] = 0.0f; }
                        float* op = part_o + idx * 256LL + lane * 8;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) op[i] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    extern __shared__ uint4 dyn_smem[];
    __shared__ uint4 stat_smem[USE_DYN_SMEM ? 1 : (2 * TILE_K * 32)];
    uint4* sK = USE_DYN_SMEM ? dyn_smem : stat_smem;
    uint4* sV = sK + TILE_K * 32;

    const uint4* K_h = reinterpret_cast<const uint4*>(K_cache + (int64_t)kh * k_h_stride);
    const uint4* V_h = reinterpret_cast<const uint4*>(V_cache + (int64_t)kh * v_h_stride);

    if (MT == 1) {
        for (int m = (int)blockIdx.z; m < M; m += (int)gridDim.z) {
            const int lim_m = causal ? (ctx - M + 1 + m) : ctx;
            if (causal && t0 >= lim_m) {
                if (valid_q) {
                    int64_t idx = ((int64_t)m * H_q + qh) * n_splits + sp;
                    if (lane == 0) { part_m[idx] = NEG_INF; part_l[idx] = 0.0f; }
                    float* op = part_o + idx * 256LL + lane * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) op[i] = 0.0f;
                }
                continue;
            }
            float qf[8], o[8];
            float m_max = NEG_INF, l_sum = 0.0f;
            if (valid_q) {
                uint4 qv = __ldg(reinterpret_cast<const uint4*>(Q + ((int64_t)m * H_q + qh) * 256LL) + lane);
                float2 q0 = ck_gqa_unpack_h16x2<IO_MODE>(qv.x), q1 = ck_gqa_unpack_h16x2<IO_MODE>(qv.y);
                float2 q2 = ck_gqa_unpack_h16x2<IO_MODE>(qv.z), q3 = ck_gqa_unpack_h16x2<IO_MODE>(qv.w);
                qf[0] = q0.x * scale; qf[1] = q0.y * scale; qf[2] = q1.x * scale; qf[3] = q1.y * scale;
                qf[4] = q2.x * scale; qf[5] = q2.y * scale; qf[6] = q3.x * scale; qf[7] = q3.y * scale;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) qf[i] = 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = 0.0f;

            for (int tt = 0; tt < tn; tt += TILE_K) {
                const int k_base = t0 + tt;
                if (causal && k_base >= lim_m) break;
                const int tk_raw = (tn - tt < TILE_K) ? (tn - tt) : TILE_K;
                const int tk = (causal && k_base + tk_raw > lim_m) ? (lim_m - k_base) : tk_raw;
                __syncthreads();
                for (int i = (int)threadIdx.x; i < tk * 32; i += 256) {
                    sK[i] = __ldg(K_h + (int64_t)k_base * 32 + i);
                    sV[i] = __ldg(V_h + (int64_t)k_base * 32 + i);
                }
                __syncthreads();
                if (valid_q) {
                    for (int j = 0; j < tk; j += 8) {
                        float dot[8];
                        float m_blk = NEG_INF;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int lj = (j + r < tk) ? (j + r) : j;
                            uint4 kk = sK[lj * 32 + lane];
                            float2 k0 = ck_gqa_unpack_h16x2<IO_MODE>(kk.x), k1 = ck_gqa_unpack_h16x2<IO_MODE>(kk.y);
                            float2 k2 = ck_gqa_unpack_h16x2<IO_MODE>(kk.z), k3 = ck_gqa_unpack_h16x2<IO_MODE>(kk.w);
                            float d = qf[0] * k0.x;
                            d = fmaf(qf[1], k0.y, d); d = fmaf(qf[2], k1.x, d); d = fmaf(qf[3], k1.y, d);
                            d = fmaf(qf[4], k2.x, d); d = fmaf(qf[5], k2.y, d); d = fmaf(qf[6], k3.x, d);
                            d = fmaf(qf[7], k3.y, d);
                            float ds = ck_gqa_warp_sum(d);
                            if (j + r >= tk) ds = NEG_INF;
                            dot[r] = ds;
                            m_blk = fmaxf(m_blk, ds);
                        }
                        if (m_blk > NEG_INF) {
                            float m_new = fmaxf(m_max, m_blk);
                            float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
                            l_sum *= alpha;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) o[i] *= alpha;
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                if (j + r < tk) {
                                    float p = expf(dot[r] - m_new);
                                    l_sum += p;
                                    uint4 vv = sV[(j + r) * 32 + lane];
                                    float2 v0 = ck_gqa_unpack_h16x2<IO_MODE>(vv.x), v1 = ck_gqa_unpack_h16x2<IO_MODE>(vv.y);
                                    float2 v2 = ck_gqa_unpack_h16x2<IO_MODE>(vv.z), v3 = ck_gqa_unpack_h16x2<IO_MODE>(vv.w);
                                    o[0] = fmaf(p, v0.x, o[0]); o[1] = fmaf(p, v0.y, o[1]);
                                    o[2] = fmaf(p, v1.x, o[2]); o[3] = fmaf(p, v1.y, o[3]);
                                    o[4] = fmaf(p, v2.x, o[4]); o[5] = fmaf(p, v2.y, o[5]);
                                    o[6] = fmaf(p, v3.x, o[6]); o[7] = fmaf(p, v3.y, o[7]);
                                }
                            }
                            m_max = m_new;
                        }
                    }
                }
            }
            if (valid_q) {
                int64_t idx = ((int64_t)m * H_q + qh) * n_splits + sp;
                if (lane == 0) { part_m[idx] = (l_sum > 0.0f) ? m_max : NEG_INF; part_l[idx] = l_sum; }
                float* op = part_o + idx * 256LL + lane * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) op[i] = o[i];
            }
        }
        return;
    }

    const int my_u = lane & (MT - 1);
    for (int mb = (int)blockIdx.z * MT; mb < M; mb += (int)gridDim.z * MT) {
        const int base_lim = causal ? (ctx - M + 1 + mb) : ctx;
        const int max_lim_blk = causal ? (base_lim + MT - 1) : ctx;
        if (causal && t0 >= max_lim_blk) {
            if (valid_q) {
                if (lane < MT && (mb + lane) < M) {
                    int64_t idx = ((int64_t)(mb + lane) * H_q + qh) * n_splits + sp;
                    part_m[idx] = NEG_INF;
                    part_l[idx] = 0.0f;
                }
                #pragma unroll
                for (int u = 0; u < MT; ++u) {
                    const int m = mb + u;
                    if (m < M) {
                        int64_t idx = ((int64_t)m * H_q + qh) * n_splits + sp;
                        float* op = part_o + idx * 256LL + lane * 8;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) op[i] = 0.0f;
                    }
                }
            }
            continue;
        }

        uint4 qp[MT];
        float o[MT][8];
        #pragma unroll
        for (int u = 0; u < MT; ++u) {
            const int m = mb + u;
            if (valid_q && m < M) {
                qp[u] = __ldg(reinterpret_cast<const uint4*>(Q + ((int64_t)m * H_q + qh) * 256LL) + lane);
            } else {
                qp[u] = make_uint4(0u, 0u, 0u, 0u);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[u][i] = 0.0f;
        }
        float m_my = NEG_INF;
        float l_my = 0.0f;

        for (int tt = 0; tt < tn; tt += TILE_K) {
            const int k_base = t0 + tt;
            if (causal && k_base >= max_lim_blk) break;
            const int tk_raw = (tn - tt < TILE_K) ? (tn - tt) : TILE_K;
            const int tk = (causal && k_base + tk_raw > max_lim_blk) ? (max_lim_blk - k_base) : tk_raw;

            __syncthreads();
            for (int i = (int)threadIdx.x; i < tk * 32; i += 256) {
                sK[i] = __ldg(K_h + (int64_t)k_base * 32 + i);
                sV[i] = __ldg(V_h + (int64_t)k_base * 32 + i);
            }
            __syncthreads();

            if (valid_q) {
                for (int j = 0; j < tk; j += 4) {
                    float dot_my[4];
                    float m_blk = NEG_INF;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int lj = (j + r < tk) ? (j + r) : j;
                        uint4 kk = sK[lj * 32 + lane];
                        float2 k0 = ck_gqa_unpack_h16x2<IO_MODE>(kk.x), k1 = ck_gqa_unpack_h16x2<IO_MODE>(kk.y);
                        float2 k2 = ck_gqa_unpack_h16x2<IO_MODE>(kk.z), k3 = ck_gqa_unpack_h16x2<IO_MODE>(kk.w);
                        float ds;
                        if (MT == 4) {
                            float d0 = ck_gqa_dot_u4_h16<IO_MODE>(qp[0], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            float d1 = ck_gqa_dot_u4_h16<IO_MODE>(qp[1], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            float d2 = ck_gqa_dot_u4_h16<IO_MODE>(qp[2], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            float d3 = ck_gqa_dot_u4_h16<IO_MODE>(qp[3], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            ds = ck_gqa_bfly_rs4(d0, d1, d2, d3, lane) * scale;
                        } else {
                            float d0 = ck_gqa_dot_u4_h16<IO_MODE>(qp[0], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            float d1 = ck_gqa_dot_u4_h16<IO_MODE>(qp[1], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            float d2 = ck_gqa_dot_u4_h16<IO_MODE>(qp[2], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            float d3 = ck_gqa_dot_u4_h16<IO_MODE>(qp[3], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            float d4 = ck_gqa_dot_u4_h16<IO_MODE>(qp[4], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            float d5 = ck_gqa_dot_u4_h16<IO_MODE>(qp[5], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            float d6 = ck_gqa_dot_u4_h16<IO_MODE>(qp[6], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            float d7 = ck_gqa_dot_u4_h16<IO_MODE>(qp[7], k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                            ds = ck_gqa_bfly_rs8(d0, d1, d2, d3, d4, d5, d6, d7, lane) * scale;
                        }
                        if ((j + r >= tk) || (causal && ((k_base + j + r) >= (base_lim + my_u)))) {
                            ds = NEG_INF;
                        }
                        dot_my[r] = ds;
                        m_blk = fmaxf(m_blk, ds);
                    }

                    float alpha_my = 1.0f;
                    float p_my[4] = {0.f, 0.f, 0.f, 0.f};
                    if (m_blk > NEG_INF) {
                        float m_new = fmaxf(m_my, m_blk);
                        alpha_my = (l_my > 0.0f) ? expf(m_my - m_new) : 0.0f;
                        l_my *= alpha_my;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            if (dot_my[r] > NEG_INF) {
                                float p = expf(dot_my[r] - m_new);
                                p_my[r] = p;
                                l_my += p;
                            }
                        }
                        m_my = m_new;
                    }

                    #pragma unroll
                    for (int u = 0; u < MT; ++u) {
                        float al = __shfl_sync(0xFFFFFFFFu, alpha_my, u, MT);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) o[u][i] *= al;
                    }

                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (j + r < tk) {
                            uint4 vv = sV[(j + r) * 32 + lane];
                            float2 v0 = ck_gqa_unpack_h16x2<IO_MODE>(vv.x), v1 = ck_gqa_unpack_h16x2<IO_MODE>(vv.y);
                            float2 v2 = ck_gqa_unpack_h16x2<IO_MODE>(vv.z), v3 = ck_gqa_unpack_h16x2<IO_MODE>(vv.w);
                            #pragma unroll
                            for (int u = 0; u < MT; ++u) {
                                float pu = __shfl_sync(0xFFFFFFFFu, p_my[r], u, MT);
                                o[u][0] = fmaf(pu, v0.x, o[u][0]); o[u][1] = fmaf(pu, v0.y, o[u][1]);
                                o[u][2] = fmaf(pu, v1.x, o[u][2]); o[u][3] = fmaf(pu, v1.y, o[u][3]);
                                o[u][4] = fmaf(pu, v2.x, o[u][4]); o[u][5] = fmaf(pu, v2.y, o[u][5]);
                                o[u][6] = fmaf(pu, v3.x, o[u][6]); o[u][7] = fmaf(pu, v3.y, o[u][7]);
                            }
                        }
                    }
                }
            }
        }

        if (valid_q) {
            if (lane < MT && (mb + lane) < M) {
                int64_t idx = ((int64_t)(mb + lane) * H_q + qh) * n_splits + sp;
                part_m[idx] = (l_my > 0.0f) ? m_my : NEG_INF;
                part_l[idx] = l_my;
            }
            #pragma unroll
            for (int u = 0; u < MT; ++u) {
                const int m = mb + u;
                if (m < M) {
                    int64_t idx = ((int64_t)m * H_q + qh) * n_splits + sp;
                    float* op = part_o + idx * 256LL + lane * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) op[i] = o[u][i];
                }
            }
        }
    }
}

// =========================================================================
// 2. INT8-DP4A KV Cooperative Split-KV GQA d=256 Stage 1 (MT=1, 4, 8)
// =========================================================================
template <int IO_MODE, int MT, int TILE_K>
__device__ __forceinline__ void ck_mt8_gqa_i8_s1_core(
    const uint16_t* __restrict__ Q,       // [M, H_q, 256] FP16/BF16
    const int32_t*  __restrict__ K_i8,    // [H_kv, >=ctx, 64] int32 (256 int8), head stride = k_h_stride
    const float*    __restrict__ K_sc,    // [H_kv, >=ctx], head stride = ks_h_stride
    const int32_t*  __restrict__ V_i8,    // [H_kv, >=ctx, 64] int32 (256 int8), head stride = v_h_stride
    const float*    __restrict__ V_sc,    // [H_kv, >=ctx], head stride = vs_h_stride
    float*          __restrict__ part_o,  // [M, H_q, n_splits, 256]
    float*          __restrict__ part_m,  // [M, H_q, n_splits]
    float*          __restrict__ part_l,  // [M, H_q, n_splits]
    int M, int H_q, int H_kv, int ctx, int n_splits, int causal, float scale,
    int64_t k_h_stride, int64_t ks_h_stride, int64_t v_h_stride, int64_t vs_h_stride,
    const int32_t* __restrict__ kv_len_ptr
) {
    if (kv_len_ptr != 0) {
        const int dev_len = __ldg(kv_len_ptr);
        ctx = (dev_len < 0) ? 0 : ((dev_len < ctx) ? dev_len : ctx);
    }
    const float NEG_INF = -__int_as_float(0x7f800000);
    const int sp = (int)blockIdx.x;
    const int kh = (int)blockIdx.y;
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int gqa = H_q / H_kv;
    const int qh = kh * gqa + wid;
    const bool valid_q = (wid < gqa) && (qh < H_q);

    const int chunk = (ctx + n_splits - 1) / n_splits;
    const int t0 = sp * chunk;
    const int t1 = (t0 + chunk < ctx) ? (t0 + chunk) : ctx;
    const int tn = (t1 > t0) ? (t1 - t0) : 0;

    if (tn <= 0) {
        if (valid_q) {
            for (int mb = (int)blockIdx.z * MT; mb < M; mb += (int)gridDim.z * MT) {
                #pragma unroll
                for (int u = 0; u < MT; ++u) {
                    const int m = mb + u;
                    if (m < M) {
                        int64_t idx = ((int64_t)m * H_q + qh) * n_splits + sp;
                        if (lane == 0) { part_m[idx] = NEG_INF; part_l[idx] = 0.0f; }
                        float* op = part_o + idx * 256LL + lane * 8;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) op[i] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    __shared__ uint2 sK[TILE_K * 32];
    __shared__ uint2 sV[TILE_K * 32];
    __shared__ float sKs[TILE_K];
    __shared__ float sVs[TILE_K];

    const uint2* K_h = reinterpret_cast<const uint2*>(K_i8 + (int64_t)kh * k_h_stride);
    const uint2* V_h = reinterpret_cast<const uint2*>(V_i8 + (int64_t)kh * v_h_stride);
    const float* Ks_h = K_sc + (int64_t)kh * ks_h_stride;
    const float* Vs_h = V_sc + (int64_t)kh * vs_h_stride;

    const int my_u = (MT == 1) ? 0 : (lane & (MT - 1));
    for (int mb = (int)blockIdx.z * MT; mb < M; mb += (int)gridDim.z * MT) {
        const int base_lim = causal ? (ctx - M + 1 + mb) : ctx;
        const int max_lim_blk = causal ? (base_lim + MT - 1) : ctx;
        if (causal && t0 >= max_lim_blk) {
            if (valid_q) {
                if (lane < MT && (mb + lane) < M) {
                    int64_t idx = ((int64_t)(mb + lane) * H_q + qh) * n_splits + sp;
                    part_m[idx] = NEG_INF;
                    part_l[idx] = 0.0f;
                }
                #pragma unroll
                for (int u = 0; u < MT; ++u) {
                    const int m = mb + u;
                    if (m < M) {
                        int64_t idx = ((int64_t)m * H_q + qh) * n_splits + sp;
                        float* op = part_o + idx * 256LL + lane * 8;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) op[i] = 0.0f;
                    }
                }
            }
            continue;
        }

        int32_t q_i8_lo[MT], q_i8_hi[MT];
        float q_sc_my = 0.0f;
        float o[MT][8];

        #pragma unroll
        for (int u = 0; u < MT; ++u) {
            const int m = mb + u;
            if (valid_q && m < M) {
                uint4 qv = __ldg(reinterpret_cast<const uint4*>(Q + ((int64_t)m * H_q + qh) * 256LL) + lane);
                float2 q0 = ck_gqa_unpack_h16x2<IO_MODE>(qv.x), q1 = ck_gqa_unpack_h16x2<IO_MODE>(qv.y);
                float2 q2 = ck_gqa_unpack_h16x2<IO_MODE>(qv.z), q3 = ck_gqa_unpack_h16x2<IO_MODE>(qv.w);
                bool lane_nonfinite = !isfinite(q0.x) || !isfinite(q0.y)
                                   || !isfinite(q1.x) || !isfinite(q1.y)
                                   || !isfinite(q2.x) || !isfinite(q2.y)
                                   || !isfinite(q3.x) || !isfinite(q3.y);
                bool row_nonfinite = (__any_sync(0xFFFFFFFFu, lane_nonfinite) != 0);
                if (row_nonfinite) {
                    q_i8_lo[u] = 0;
                    q_i8_hi[u] = 0;
                    if (my_u == u) q_sc_my = __int_as_float(0x7fc00000);
                } else {
                    float am = fmaxf(
                        fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q1.x), fabsf(q1.y))),
                        fmaxf(fmaxf(fabsf(q2.x), fabsf(q2.y)), fmaxf(fabsf(q3.x), fabsf(q3.y)))
                    );
                    am = ck_gqa_warp_max(am);
                    float qsc = (am > 0.0f) ? (am * (1.0f / 127.0f) * scale) : 0.0f;
                    float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    q_i8_lo[u] = ck_gqa_pack4_i8(q0.x, q0.y, q1.x, q1.y, inv);
                    q_i8_hi[u] = ck_gqa_pack4_i8(q2.x, q2.y, q3.x, q3.y, inv);
                    if (my_u == u) q_sc_my = qsc;
                }
            } else {
                q_i8_lo[u] = 0; q_i8_hi[u] = 0;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[u][i] = 0.0f;
        }
        float m_my = NEG_INF;
        float l_my = 0.0f;

        for (int tt = 0; tt < tn; tt += TILE_K) {
            const int k_base = t0 + tt;
            if (causal && k_base >= max_lim_blk) break;
            const int tk_raw = (tn - tt < TILE_K) ? (tn - tt) : TILE_K;
            const int tk = (causal && k_base + tk_raw > max_lim_blk) ? (max_lim_blk - k_base) : tk_raw;

            __syncthreads();
            for (int i = (int)threadIdx.x; i < tk * 32; i += 256) {
                sK[i] = __ldg(K_h + (int64_t)k_base * 32 + i);
                sV[i] = __ldg(V_h + (int64_t)k_base * 32 + i);
            }
            if ((int)threadIdx.x < tk) {
                sKs[threadIdx.x] = __ldg(Ks_h + k_base + (int)threadIdx.x);
                sVs[threadIdx.x] = __ldg(Vs_h + k_base + (int)threadIdx.x);
            }
            __syncthreads();

            if (valid_q) {
                for (int j = 0; j < tk; j += 4) {
                    float dot_my[4];
                    float m_blk = NEG_INF;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int lj = (j + r < tk) ? (j + r) : j;
                        uint2 kk = sK[lj * 32 + lane];
                        int32_t k_lo = (int32_t)kk.x;
                        int32_t k_hi = (int32_t)kk.y;
                        float ds;
                        if (MT == 1) {
                            int32_t id = ck_gqa_dp4a(q_i8_lo[0], k_lo, 0);
                            id = ck_gqa_dp4a(q_i8_hi[0], k_hi, id);
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) id += __shfl_xor_sync(0xFFFFFFFFu, id, off);
                            ds = (float)id * (q_sc_my * sKs[lj]);
                        } else if (MT == 4) {
                            int32_t d0 = ck_gqa_dp4a(q_i8_hi[0], k_hi, ck_gqa_dp4a(q_i8_lo[0], k_lo, 0));
                            int32_t d1 = ck_gqa_dp4a(q_i8_hi[1], k_hi, ck_gqa_dp4a(q_i8_lo[1], k_lo, 0));
                            int32_t d2 = ck_gqa_dp4a(q_i8_hi[2], k_hi, ck_gqa_dp4a(q_i8_lo[2], k_lo, 0));
                            int32_t d3 = ck_gqa_dp4a(q_i8_hi[3], k_hi, ck_gqa_dp4a(q_i8_lo[3], k_lo, 0));
                            int32_t id = ck_gqa_bfly_rs4_i32(d0, d1, d2, d3, lane);
                            ds = (float)id * (q_sc_my * sKs[lj]);
                        } else {
                            int32_t d0 = ck_gqa_dp4a(q_i8_hi[0], k_hi, ck_gqa_dp4a(q_i8_lo[0], k_lo, 0));
                            int32_t d1 = ck_gqa_dp4a(q_i8_hi[1], k_hi, ck_gqa_dp4a(q_i8_lo[1], k_lo, 0));
                            int32_t d2 = ck_gqa_dp4a(q_i8_hi[2], k_hi, ck_gqa_dp4a(q_i8_lo[2], k_lo, 0));
                            int32_t d3 = ck_gqa_dp4a(q_i8_hi[3], k_hi, ck_gqa_dp4a(q_i8_lo[3], k_lo, 0));
                            int32_t d4 = ck_gqa_dp4a(q_i8_hi[4], k_hi, ck_gqa_dp4a(q_i8_lo[4], k_lo, 0));
                            int32_t d5 = ck_gqa_dp4a(q_i8_hi[5], k_hi, ck_gqa_dp4a(q_i8_lo[5], k_lo, 0));
                            int32_t d6 = ck_gqa_dp4a(q_i8_hi[6], k_hi, ck_gqa_dp4a(q_i8_lo[6], k_lo, 0));
                            int32_t d7 = ck_gqa_dp4a(q_i8_hi[7], k_hi, ck_gqa_dp4a(q_i8_lo[7], k_lo, 0));
                            int32_t id = ck_gqa_bfly_rs8_i32(d0, d1, d2, d3, d4, d5, d6, d7, lane);
                            ds = (float)id * (q_sc_my * sKs[lj]);
                        }
                        if ((j + r >= tk) || (causal && ((k_base + j + r) >= (base_lim + my_u)))) {
                            ds = NEG_INF;
                        }
                        dot_my[r] = ds;
                        m_blk = fmaxf(m_blk, ds);
                    }

                    float alpha_my = 1.0f;
                    float p_my[4] = {0.f, 0.f, 0.f, 0.f};
                    if (m_blk > NEG_INF) {
                        float m_new = fmaxf(m_my, m_blk);
                        alpha_my = (l_my > 0.0f) ? expf(m_my - m_new) : 0.0f;
                        l_my *= alpha_my;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            if (dot_my[r] > NEG_INF) {
                                float p = expf(dot_my[r] - m_new);
                                p_my[r] = p;
                                l_my += p;
                            }
                        }
                        m_my = m_new;
                    }

                    if (MT == 1) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) o[0][i] *= alpha_my;
                    } else {
                        #pragma unroll
                        for (int u = 0; u < MT; ++u) {
                            float al = __shfl_sync(0xFFFFFFFFu, alpha_my, u, MT);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) o[u][i] *= al;
                        }
                    }

                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (j + r < tk) {
                            uint2 vv = sV[(j + r) * 32 + lane];
                            float vsc = sVs[j + r];
                            int32_t vlo = (int32_t)vv.x;
                            int32_t vhi = (int32_t)vv.y;
                            float vf0 = (float)((vlo << 24) >> 24);
                            float vf1 = (float)((vlo << 16) >> 24);
                            float vf2 = (float)((vlo <<  8) >> 24);
                            float vf3 = (float)( vlo        >> 24);
                            float vf4 = (float)((vhi << 24) >> 24);
                            float vf5 = (float)((vhi << 16) >> 24);
                            float vf6 = (float)((vhi <<  8) >> 24);
                            float vf7 = (float)( vhi        >> 24);
                            if (MT == 1) {
                                float pu = p_my[r] * vsc;
                                o[0][0] = fmaf(pu, vf0, o[0][0]); o[0][1] = fmaf(pu, vf1, o[0][1]);
                                o[0][2] = fmaf(pu, vf2, o[0][2]); o[0][3] = fmaf(pu, vf3, o[0][3]);
                                o[0][4] = fmaf(pu, vf4, o[0][4]); o[0][5] = fmaf(pu, vf5, o[0][5]);
                                o[0][6] = fmaf(pu, vf6, o[0][6]); o[0][7] = fmaf(pu, vf7, o[0][7]);
                            } else {
                                #pragma unroll
                                for (int u = 0; u < MT; ++u) {
                                    float pu = __shfl_sync(0xFFFFFFFFu, p_my[r], u, MT) * vsc;
                                    o[u][0] = fmaf(pu, vf0, o[u][0]); o[u][1] = fmaf(pu, vf1, o[u][1]);
                                    o[u][2] = fmaf(pu, vf2, o[u][2]); o[u][3] = fmaf(pu, vf3, o[u][3]);
                                    o[u][4] = fmaf(pu, vf4, o[u][4]); o[u][5] = fmaf(pu, vf5, o[u][5]);
                                    o[u][6] = fmaf(pu, vf6, o[u][6]); o[u][7] = fmaf(pu, vf7, o[u][7]);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (valid_q) {
            if (lane < MT && (mb + lane) < M) {
                int64_t idx = ((int64_t)(mb + lane) * H_q + qh) * n_splits + sp;
                part_m[idx] = (l_my > 0.0f) ? m_my : NEG_INF;
                part_l[idx] = l_my;
            }
            #pragma unroll
            for (int u = 0; u < MT; ++u) {
                const int m = mb + u;
                if (m < M) {
                    int64_t idx = ((int64_t)m * H_q + qh) * n_splits + sp;
                    float* op = part_o + idx * 256LL + lane * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) op[i] = o[u][i];
                }
            }
        }
    }
}

// =========================================================================
// 3. Stage 2 Merge (Vectorized, 0 B spills, handles empty splits & extreme logits)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) ck_mt8_gqa_d256_s2_merge(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    uint16_t*    __restrict__ out,
    int M, int H_q, int n_splits, int io_mode
) {
    const int64_t hm = (int64_t)blockIdx.x;
    const int m = (int)(hm / H_q);
    const int h = (int)(hm - (int64_t)m * H_q);
    const int d = (int)threadIdx.x;
    if (h >= H_q || m >= M || d >= 256) return;

    const int64_t base = ((int64_t)m * H_q + h) * n_splits;
    float g_max = -__int_as_float(0x7f800000);
    int any_valid = 0;
    for (int s = 0; s < n_splits; ++s) {
        if (__ldg(part_l + base + s) > 0.0f) {
            float ms = __ldg(part_m + base + s);
            g_max = any_valid ? fmaxf(g_max, ms) : ms;
            any_valid = 1;
        }
    }
    float g_l = 0.0f;
    float acc = 0.0f;
    if (any_valid) {
        for (int s = 0; s < n_splits; ++s) {
            float ls = __ldg(part_l + base + s);
            if (ls > 0.0f) {
                float ms = __ldg(part_m + base + s);
                float w = (ms == g_max) ? 1.0f : expf(ms - g_max);
                g_l += ls * w;
                acc = fmaf(__ldg(part_o + (base + s) * 256LL + d), w, acc);
            }
        }
    }
    float res = (g_l > 0.0f) ? (acc / g_l) : 0.0f;
    int64_t out_idx = ((int64_t)m * H_q + h) * 256LL + d;
    out[out_idx] = (io_mode == 0) ? ck_gqa_f32_to_f16(res) : ck_gqa_f32_to_bf16(res);
}

// =========================================================================
// Exported Kernels (sm>=80 tk64 dyn smem + sm_75 tk32 static smem + INT8-DP4A KV)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_tk64_mt1_bf16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<1, 64, 1, 1>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_tk64_mt4_bf16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<1, 64, 1, 4>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_tk64_mt8_bf16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<1, 64, 1, 8>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_tk64_mt1_f16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<0, 64, 1, 1>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_tk64_mt4_f16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<0, 64, 1, 4>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_tk64_mt8_f16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<0, 64, 1, 8>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 2) ck_mt8_gqa_tk32_mt1_bf16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<1, 32, 0, 1>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 2) ck_mt8_gqa_tk32_mt4_bf16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<1, 32, 0, 4>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_tk32_mt8_bf16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<1, 32, 0, 8>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 2) ck_mt8_gqa_tk32_mt1_f16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<0, 32, 0, 1>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 2) ck_mt8_gqa_tk32_mt4_f16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<0, 32, 0, 4>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_tk32_mt8_f16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t vhs, const int32_t* kvp
) { ck_mt8_gqa_f16_s1_core<0, 32, 0, 8>(Q, K, V, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, vhs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 2) ck_mt8_gqa_i8_mt1_bf16(
    const uint16_t* Q, const int32_t* Ki, const float* Ks, const int32_t* Vi, const float* Vs,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t kshs, int64_t vhs, int64_t vshs, const int32_t* kvp
) { ck_mt8_gqa_i8_s1_core<1, 1, 32>(Q, Ki, Ks, Vi, Vs, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, kshs, vhs, vshs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_i8_mt4_bf16(
    const uint16_t* Q, const int32_t* Ki, const float* Ks, const int32_t* Vi, const float* Vs,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t kshs, int64_t vhs, int64_t vshs, const int32_t* kvp
) { ck_mt8_gqa_i8_s1_core<1, 4, 32>(Q, Ki, Ks, Vi, Vs, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, kshs, vhs, vshs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_i8_mt8_bf16(
    const uint16_t* Q, const int32_t* Ki, const float* Ks, const int32_t* Vi, const float* Vs,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t kshs, int64_t vhs, int64_t vshs, const int32_t* kvp
) { ck_mt8_gqa_i8_s1_core<1, 8, 64>(Q, Ki, Ks, Vi, Vs, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, kshs, vhs, vshs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 2) ck_mt8_gqa_i8_mt1_f16(
    const uint16_t* Q, const int32_t* Ki, const float* Ks, const int32_t* Vi, const float* Vs,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t kshs, int64_t vhs, int64_t vshs, const int32_t* kvp
) { ck_mt8_gqa_i8_s1_core<0, 1, 32>(Q, Ki, Ks, Vi, Vs, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, kshs, vhs, vshs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_i8_mt4_f16(
    const uint16_t* Q, const int32_t* Ki, const float* Ks, const int32_t* Vi, const float* Vs,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t kshs, int64_t vhs, int64_t vshs, const int32_t* kvp
) { ck_mt8_gqa_i8_s1_core<0, 4, 32>(Q, Ki, Ks, Vi, Vs, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, kshs, vhs, vshs, kvp); }

extern "C" __global__ void __launch_bounds__(256, 1) ck_mt8_gqa_i8_mt8_f16(
    const uint16_t* Q, const int32_t* Ki, const float* Ks, const int32_t* Vi, const float* Vs,
    float* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, int c, float sc,
    int64_t khs, int64_t kshs, int64_t vhs, int64_t vshs, const int32_t* kvp
) { ck_mt8_gqa_i8_s1_core<0, 8, 64>(Q, Ki, Ks, Vi, Vs, po, pm, pl, M, Hq, Hkv, ctx, nsp, c, sc, khs, kshs, vhs, vshs, kvp); }

// One block per (query row, head). Eight warps split the visible keys and
// merge in shared memory so decode and verification use the same reduction.
extern "C" __global__ void __launch_bounds__(256, 3) ck_mt8_butterfly_gqa_verify_m(
    const uint4* q, const uint4* k, const uint4* v, uint16_t* out,
    int heads, int group, int capacity, int prefix, const int* prefix_ptr,
    int64_t ks, int64_t vs
) {
    const int row = blockIdx.y, h = blockIdx.x, kh = h / group;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int end = (prefix_ptr ? *prefix_ptr : prefix) + row + 1;
    const int limit = end < capacity ? end : capacity;
    const int idx = row * heads + h;
    uint4 query = q[idx * 32 + lane];
    float acc[8] = {};
    float peak = -__int_as_float(0x7f800000), sum = 0.f;
    for (int t = warp; t < limit; t += 8) {
        uint4 key = k[kh * ks + t * 32 + lane];
        uint4 val = v[kh * vs + t * 32 + lane];
        float2 a = ck_gqa_unpack_h16x2<1>(key.x), b = ck_gqa_unpack_h16x2<1>(key.y);
        float2 c = ck_gqa_unpack_h16x2<1>(key.z), d = ck_gqa_unpack_h16x2<1>(key.w);
        float dot = ck_gqa_dot_u4_h16<1>(query, a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y);
        float score = ck_gqa_warp_sum(dot) * 0.0625f;
        float next = fmaxf(peak, score);
        float scale = expf(peak - next), p = expf(score - next);
        sum = fmaf(scale, sum, p);
        peak = next;
        uint32_t pairs[4] = {val.x, val.y, val.z, val.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vv = ck_gqa_unpack_h16x2<1>(pairs[i]);
            acc[i*2] = fmaf(p, vv.x, scale * acc[i*2]);
            acc[i*2+1] = fmaf(p, vv.y, scale * acc[i*2+1]);
        }
    }
    __shared__ float peaks[8], sums[8], parts[8][256];
    if (lane == 0) { peaks[warp] = peak; sums[warp] = sum; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) parts[warp][lane + i*32] = acc[i];
    __syncthreads();
    float top = peaks[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) top = fmaxf(top, peaks[i]);
    float denom = 0.f, num = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float factor = sums[i] > 0.f ? expf(peaks[i] - top) : 0.f;
        denom = fmaf(factor, sums[i], denom);
        num = fmaf(factor, parts[i][tid], num);
    }
    out[idx*256 + lane*8 + warp] = ck_gqa_f32_to_bf16(denom > 0.f ? num / denom : 0.f);
}
"""

MT8_BUTTERFLY_GQA_KERNELS = (
    "ck_mt8_butterfly_gqa_verify_m",
    "ck_mt8_gqa_tk64_mt1_bf16",
    "ck_mt8_gqa_tk64_mt4_bf16",
    "ck_mt8_gqa_tk64_mt8_bf16",
    "ck_mt8_gqa_tk64_mt1_f16",
    "ck_mt8_gqa_tk64_mt4_f16",
    "ck_mt8_gqa_tk64_mt8_f16",
    "ck_mt8_gqa_tk32_mt1_bf16",
    "ck_mt8_gqa_tk32_mt4_bf16",
    "ck_mt8_gqa_tk32_mt8_bf16",
    "ck_mt8_gqa_tk32_mt1_f16",
    "ck_mt8_gqa_tk32_mt4_f16",
    "ck_mt8_gqa_tk32_mt8_f16",
    "ck_mt8_gqa_i8_mt1_bf16",
    "ck_mt8_gqa_i8_mt4_bf16",
    "ck_mt8_gqa_i8_mt8_bf16",
    "ck_mt8_gqa_i8_mt1_f16",
    "ck_mt8_gqa_i8_mt4_f16",
    "ck_mt8_gqa_i8_mt8_f16",
    "ck_mt8_gqa_d256_s2_merge",
)

_DYN_SMEM_64K_KERNELS = (
    "ck_mt8_gqa_tk64_mt1_bf16",
    "ck_mt8_gqa_tk64_mt4_bf16",
    "ck_mt8_gqa_tk64_mt8_bf16",
    "ck_mt8_gqa_tk64_mt1_f16",
    "ck_mt8_gqa_tk64_mt4_f16",
    "ck_mt8_gqa_tk64_mt8_f16",
)

_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_DYN_SMEM_LOCK = threading.Lock()
_DYN_SMEM_CONFIGURED: set[int] = set()


def _ensure_dynamic_smem(rt: NvrtcModuleRuntime, dev_idx: int) -> None:
    rt_id = id(rt)
    if rt_id in _DYN_SMEM_CONFIGURED:
        return
    with _DYN_SMEM_LOCK:
        if rt_id in _DYN_SMEM_CONFIGURED:
            return
        major, _ = torch.cuda.get_device_capability(dev_idx)
        if major >= 8:
            with torch.cuda.device(dev_idx):
                fn_set = rt.cu.cuFuncSetAttribute
                fn_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
                fn_set.restype = ctypes.c_int
                for kname in _DYN_SMEM_64K_KERNELS:
                    rc = fn_set(rt.funcs[kname], _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536)
                    if rc != 0:
                        raise RuntimeError(
                            f"cuFuncSetAttribute({kname}, MAX_DYNAMIC_SHARED=65536) failed rc={rc}"
                        )
        _DYN_SMEM_CONFIGURED.add(rt_id)


def _get_mt8_gqa_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    dev_idx = resolve_cuda_device_index(device)
    rt = get_nvrtc_module(
        "comfy_kitchen.nvrtc.mt8_butterfly_gqa.v5",
        MT8_BUTTERFLY_GQA_SRC,
        MT8_BUTTERFLY_GQA_KERNELS,
        "mt8_butterfly_gqa_kernels.cu",
        device=dev_idx,
    )
    _ensure_dynamic_smem(rt, dev_idx)
    return rt


def choose_graph_safe_gqa_splits(num_sms: int, h_kv: int = 2, s_cap: int = 0) -> int:
    """Choose a fixed CUDA-Graph-safe split count scaled to GPU SM occupancy."""
    n_sp = max(8, min(64, 2 * (max(1, int(num_sms)) // max(1, int(h_kv)))))
    if s_cap > 0:
        n_sp = min(n_sp, int(s_cap))
    return max(1, n_sp)


def choose_mt8_gqa_splits(
    ctx: int,
    num_sms: int,
    h_kv: int = 2,
    *,
    high_occ: bool = True,
    m: int = 1,
    mt: int = 8,
    q_grid: bool = False,
) -> int:
    """Choose optimal split count: 2 CTAs/SM for high-occupancy tk32/INT8, 1 CTA/SM for tk64.

    When parallel query-grid prefill is active (``q_grid=True`` and ``m > mt``),
    scales ``n_splits`` down to avoid redundant partial workspace traffic while
    keeping SMs saturated across causal triangular work.
    """
    q_tiles = (m + mt - 1) // mt if (q_grid and m > mt) else 1
    if q_tiles > 1:
        mult = 2 if high_occ else 1
        target_blocks = max(num_sms * mult, 64)
        base_blocks = max(1, h_kv * q_tiles)
        sp = max(1, (target_blocks + base_blocks - 1) // base_blocks)
        if ctx >= 4096 and sp < 4:
            sp = min(4, max(1, ctx // 512))
        elif ctx >= 1024 and sp < 2 and q_tiles <= 256:
            sp = 2
        return min(sp, 8, max(1, (ctx + 63) // 64))
    if ctx <= 1024:
        return min(max(8, (num_sms + h_kv - 1) // h_kv), max(1, (ctx + 63) // 64))
    mult = 2 if high_occ else 1
    target = max(32, mult * ((num_sms + h_kv - 1) // h_kv))
    max_sp = max(1, ctx // 256)
    return min(target, max_sp, 192)


def quantize_kv_per_token_i8(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-(kv_head, token) symmetric INT8 quantization for KV cache ``[H_kv, ctx, 256]``."""
    def _quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        am = xf.abs().amax(dim=-1)
        sc = torch.where(am > 0.0, am / 127.0, torch.zeros_like(am))
        inv = torch.where(am > 0.0, 127.0 / am.clamp_min(1e-38), torch.zeros_like(am))
        q = torch.round(xf * inv.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
        return q.view(torch.int32), sc.contiguous()

    k_i8, k_sc = _quant(k)
    v_i8, v_sc = _quant(v)
    return k_i8, k_sc, v_i8, v_sc


def _gqa_fp32_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool, scale: float
) -> torch.Tensor:
    m, h_q, _ = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    h_kv, s = int(k.shape[0]), int(k.shape[1])
    gqa = h_q // h_kv
    qf = q.float()
    kf = k.float().repeat_interleave(gqa, dim=0)
    vf = v.float().repeat_interleave(gqa, dim=0)
    scores = torch.einsum("mhd,hsd->mhs", qf, kf) * scale
    if causal:
        k_idx = torch.arange(s, device=q.device)[None, :]
        q_lim = (s - m + 1) + torch.arange(m, device=q.device)[:, None]
        mask = k_idx >= q_lim
        scores = scores.masked_fill(mask[:, None, :], float("-inf"))
    m_max = scores.amax(dim=-1, keepdim=True)
    safe_m = torch.where(torch.isfinite(m_max), m_max, torch.zeros_like(m_max))
    w = torch.where(torch.isfinite(scores), torch.exp(scores - safe_m), torch.zeros_like(scores))
    denom = w.sum(dim=-1, keepdim=True)
    p = torch.where(denom > 0.0, w / denom.clamp_min(1e-38), torch.zeros_like(w))
    return torch.einsum("mhs,hsd->mhd", p, vf)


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


def _validate_gqa_workspace(
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    m: int,
    h_q: int,
    n_splits: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(workspace, tuple | list) or len(workspace) != 3:
        raise ValueError("workspace must be a 3-tuple of (part_o, part_m, part_l)")
    part_o, part_m, part_l = workspace
    if (
        part_o.shape != (m, h_q, n_splits, 256)
        or part_m.shape != (m, h_q, n_splits)
        or part_l.shape != (m, h_q, n_splits)
        or part_o.dtype != torch.float32
        or part_m.dtype != torch.float32
        or part_l.dtype != torch.float32
        or not (part_o.is_contiguous() and part_m.is_contiguous() and part_l.is_contiguous())
    ):
        raise ValueError(
            f"Invalid workspace shapes/dtypes for MT=8 GQA: got "
            f"({tuple(part_o.shape)} {part_o.dtype}, {tuple(part_m.shape)} {part_m.dtype}, "
            f"{tuple(part_l.shape)} {part_l.dtype}), expected contiguous float32 "
            f"({(m, h_q, n_splits, 256)}, {(m, h_q, n_splits)}, {(m, h_q, n_splits)})"
        )
    return part_o, part_m, part_l


def _prepare_kv_h16_strided(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, head_stride_h16)`` with zero copy when ``[S, 256]`` is contiguous and 16B-aligned."""
    if (
        int(t.stride(2)) == 1
        and int(t.stride(1)) == 256
        and int(t.stride(0)) >= 0
        and (int(t.stride(0)) % 8) == 0
        and (t.data_ptr() & 15) == 0
    ):
        return t, int(t.stride(0))
    tc = t.contiguous()
    if (tc.data_ptr() & 15) != 0:
        tc = tc.clone()
    return tc, int(tc.stride(0))


def mt8_butterfly_gqa_d256_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    q_grid: bool = True,
    kv_len: int | None = None,
    kv_len_tensor: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for FP16/BF16 ``d=256`` Split-KV GQA."""
    _ = (n_splits, workspace, q_grid, stream_ptr)
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("Expected 3D tensors: q[M, H_q, 256], k/v[H_kv, ctx, 256]")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Expected float16 or bfloat16, got {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"Mismatched dtypes: q={q.dtype}, k={k.dtype}, v={v.dtype}")
    m, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    h_kv, s_cap, dk = int(k.shape[0]), int(k.shape[1]), int(k.shape[2])
    if d != 256 or dk != 256 or tuple(v.shape) != (h_kv, s_cap, 256):
        raise ValueError(
            f"Expected head_dim == 256 and matching K/V shapes; "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if kv_len is not None and kv_len_tensor is not None:
        raise ValueError("Specify at most one of kv_len or kv_len_tensor")
    if kv_len_tensor is not None:
        if kv_len_tensor.numel() != 1 or kv_len_tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"kv_len_tensor must be 1-element int32/int64, got {tuple(kv_len_tensor.shape)} {kv_len_tensor.dtype}"
            )
        ctx = max(0, min(s_cap, int(kv_len_tensor.reshape(-1)[0].item())))
    elif kv_len is None:
        ctx = s_cap
    else:
        ctx = int(kv_len)
        if ctx < 0 or ctx > s_cap:
            raise ValueError(f"kv_len={ctx} out of range [0, {s_cap}]")
    if h_kv <= 0 or h_q <= 0 or h_q % h_kv != 0 or (h_q // h_kv) > 8:
        raise ValueError(f"Expected H_q % H_kv == 0 and group_size <= 8, got H_q={h_q}, H_kv={h_kv}")
    if mt_override is not None and mt_override not in (1, 4, 8):
        raise ValueError(f"mt_override must be 1, 4, or 8; got {mt_override}")
    if out is not None and (out.shape != (m, h_q, 256) or out.dtype != q.dtype or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {q.dtype} {(m, h_q, 256)}, got {tuple(out.shape)} {out.dtype}")
    if m == 0 or ctx == 0:
        if out is not None:
            out.zero_()
            return out
        return torch.zeros((m, h_q, 256), dtype=q.dtype, device=q.device)
    sc = (1.0 / math.sqrt(256.0)) if scale is None else float(scale)
    res = _gqa_fp32_reference(q, k[:, :ctx, :], v[:, :ctx, :], causal=causal, scale=sc).to(q.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _launch_mt8_gqa_f16_stage1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    q_grid: bool = True,
    kv_len: int | None = None,
    kv_len_tensor: torch.Tensor | None = None,
    stream_ptr: int | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.device, int, int, int, int, int, int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    ws_tensors = tuple(workspace) if workspace is not None else ()
    dev = assert_same_cuda_device(q, k, v, kv_len_tensor, out, *ws_tensors)
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("Expected 3D tensors: q[M, H_q, 256], k/v[H_kv, ctx, 256]")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Expected float16 or bfloat16, got {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"Mismatched dtypes: q={q.dtype}, k={k.dtype}, v={v.dtype}")

    m, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    h_kv, s_cap, dk = int(k.shape[0]), int(k.shape[1]), int(k.shape[2])
    if d != 256 or dk != 256 or tuple(v.shape) != (h_kv, s_cap, 256):
        raise ValueError(
            f"Expected head_dim == 256 and matching K/V shapes; "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if kv_len is not None and kv_len_tensor is not None:
        raise ValueError("Specify at most one of kv_len or kv_len_tensor")
    if kv_len_tensor is not None:
        if kv_len_tensor.numel() != 1 or kv_len_tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"kv_len_tensor must be 1-element int32/int64, got {tuple(kv_len_tensor.shape)} {kv_len_tensor.dtype}"
            )
        ctx = s_cap
    elif kv_len is None:
        ctx = s_cap
    else:
        ctx = int(kv_len)
        if ctx < 0 or ctx > s_cap:
            raise ValueError(f"kv_len={ctx} out of range [0, {s_cap}]")
    if h_kv <= 0 or h_q <= 0 or h_q % h_kv != 0 or (h_q // h_kv) > 8:
        raise ValueError(f"Expected H_q % H_kv == 0 and group_size <= 8, got H_q={h_q}, H_kv={h_kv}")

    if out is not None and (out.shape != (m, h_q, 256) or out.dtype != q.dtype or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {q.dtype} {(m, h_q, 256)}, got {tuple(out.shape)} {out.dtype}")

    props = torch.cuda.get_device_properties(dev)
    mt = mt_override if mt_override is not None else (1 if m == 1 else (4 if m <= 4 else 8))
    if mt not in (1, 4, 8):
        raise ValueError(f"mt_override must be 1, 4, or 8; got {mt}")
    use_tk64 = (props.major >= 8) and (mt == 8)
    q_grid_active = bool(q_grid) and (m > mt) and (m >= 32 or ctx <= 8192)
    grid_z = min(65535, (m + mt - 1) // mt) if q_grid_active else 1
    if n_splits is None:
        if kv_len_tensor is not None:
            n_splits = choose_graph_safe_gqa_splits(props.multi_processor_count, h_kv, s_cap)
        else:
            n_splits = choose_mt8_gqa_splits(
                ctx, props.multi_processor_count, h_kv, high_occ=(not use_tk64), m=m, mt=mt, q_grid=(grid_z > 1)
            )
    else:
        n_splits = max(1, int(n_splits))
    sc = (1.0 / math.sqrt(256.0)) if scale is None else float(scale)

    if workspace is not None:
        part_o, part_m, part_l = _validate_gqa_workspace(workspace, m, h_q, n_splits)
    else:
        part_o = part_m = part_l = None

    with _cuda_stream_scope(dev, stream_ptr, q, k, v, kv_len_tensor, out, *ws_tensors) as eff_stream:
        if part_o is None or part_m is None or part_l is None:
            part_o = torch.empty((m, h_q, n_splits, 256), dtype=torch.float32, device=dev)
            part_m = torch.empty((m, h_q, n_splits), dtype=torch.float32, device=dev)
            part_l = torch.empty((m, h_q, n_splits), dtype=torch.float32, device=dev)
        if m == 0 or (kv_len_tensor is None and ctx == 0):
            part_o.zero_()
            part_m.fill_(float("-inf"))
            part_l.zero_()
            return dev, m, h_q, h_kv, ctx, n_splits, eff_stream, (part_o, part_m, part_l)

        q_c = q.contiguous()
        if (q_c.data_ptr() & 15) != 0:
            q_c = q_c.clone()
        k_c, k_h_stride = _prepare_kv_h16_strided(k)
        v_c, v_h_stride = _prepare_kv_h16_strided(v)
        if kv_len_tensor is not None:
            kvl_c = (
                kv_len_tensor.reshape(1)
                if (kv_len_tensor.dtype == torch.int32 and kv_len_tensor.is_contiguous())
                else kv_len_tensor.reshape(1).to(torch.int32).contiguous()
            )
        else:
            kvl_c = None

        suf = "bf16" if q_c.dtype == torch.bfloat16 else "f16"
        kname = f"ck_mt8_gqa_{'tk64' if use_tk64 else 'tk32'}_mt{mt}_{suf}"
        smem = 65536 if use_tk64 else 0

        rt = _get_mt8_gqa_runtime(dev)
        rt.launch(
            kname,
            (n_splits, h_kv, grid_z),
            (256, 1, 1),
            [
                ctypes.c_uint64(q_c.data_ptr()),
                ctypes.c_uint64(k_c.data_ptr()),
                ctypes.c_uint64(v_c.data_ptr()),
                ctypes.c_uint64(part_o.data_ptr()),
                ctypes.c_uint64(part_m.data_ptr()),
                ctypes.c_uint64(part_l.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(h_q),
                ctypes.c_int32(h_kv),
                ctypes.c_int32(ctx),
                ctypes.c_int32(n_splits),
                ctypes.c_int32(1 if causal else 0),
                ctypes.c_float(sc),
                ctypes.c_int64(k_h_stride),
                ctypes.c_int64(v_h_stride),
                ctypes.c_uint64(kvl_c.data_ptr() if kvl_c is not None else 0),
            ],
            stream_ptr=eff_stream,
            shared_mem_bytes=smem,
        )
    return dev, m, h_q, h_kv, ctx, n_splits, eff_stream, (part_o, part_m, part_l)


def mt8_butterfly_gqa_d256_stage1_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    q_grid: bool = True,
    kv_len: int | None = None,
    kv_len_tensor: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Stage-1 FP16/BF16 split-KV GQA and return ``(part_o, part_m, part_l)`` partials.

    Supports optional scalar ``kv_len``, device-resident ``kv_len_tensor`` (CUDA-Graph safe,
    zero host sync), and non-contiguous ``[H_kv, S_cap, 256]`` slabs with zero copies.
    """
    _, _, _, _, _, _, _, partials = _launch_mt8_gqa_f16_stage1(
        q,
        k,
        v,
        causal=causal,
        n_splits=n_splits,
        scale=scale,
        workspace=workspace,
        mt_override=mt_override,
        q_grid=q_grid,
        kv_len=kv_len,
        kv_len_tensor=kv_len_tensor,
        stream_ptr=stream_ptr,
    )
    return partials


def mt8_butterfly_gqa_d256_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    q_grid: bool = True,
    kv_len: int | None = None,
    kv_len_tensor: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Launch true ``MT=8`` Butterfly Reduce-Scatter FP16/BF16 Split-KV GQA (``d=256``)."""
    dev, m, h_q, _, ctx, eff_splits, eff_stream, (part_o, part_m, part_l) = _launch_mt8_gqa_f16_stage1(
        q,
        k,
        v,
        causal=causal,
        n_splits=n_splits,
        scale=scale,
        workspace=workspace,
        mt_override=mt_override,
        q_grid=q_grid,
        kv_len=kv_len,
        kv_len_tensor=kv_len_tensor,
        stream_ptr=stream_ptr,
        out=out,
    )
    with _cuda_stream_scope(dev, eff_stream, part_o, part_m, part_l, out) as launch_stream:
        if out is None:
            out = torch.empty((m, h_q, 256), dtype=q.dtype, device=dev)
        if m == 0 or (kv_len_tensor is None and ctx == 0):
            out.zero_()
            return out
        io_mode = 1 if q.dtype == torch.bfloat16 else 0
        rt = _get_mt8_gqa_runtime(dev)
        rt.launch(
            "ck_mt8_gqa_d256_s2_merge",
            (m * h_q, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(part_o.data_ptr()),
                ctypes.c_uint64(part_m.data_ptr()),
                ctypes.c_uint64(part_l.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(h_q),
                ctypes.c_int32(eff_splits),
                ctypes.c_int32(io_mode),
            ],
            stream_ptr=launch_stream,
        )
    return out


mt8_butterfly_gqa_d256_bf16_stage1_cuda = mt8_butterfly_gqa_d256_stage1_cuda
mt8_butterfly_gqa_d256_bf16_cuda = mt8_butterfly_gqa_d256_cuda


def _prepare_kv_i8_strided(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, head_stride_i32)`` with zero copy when ``[S, 64]`` is contiguous and 16B-aligned."""
    if (
        int(t.stride(2)) == 1
        and int(t.stride(1)) == 64
        and int(t.stride(0)) >= 0
        and (int(t.stride(0)) % 4) == 0
        and (t.data_ptr() & 15) == 0
    ):
        return t, int(t.stride(0))
    tc = t.contiguous()
    if (tc.data_ptr() & 15) != 0:
        tc = tc.clone()
    return tc, int(tc.stride(0))


def _prepare_kv_sc_strided(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, head_stride_f32)`` with zero copy when inner dim ``S`` is contiguous."""
    if int(t.stride(1)) == 1 and int(t.stride(0)) >= 0 and (t.data_ptr() & 3) == 0:
        return t, int(t.stride(0))
    tc = t.contiguous()
    if (tc.data_ptr() & 3) != 0:
        tc = tc.clone()
    return tc, int(tc.stride(0))


def mt8_butterfly_gqa_d256_int8_cpu(
    q: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_i8: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    q_grid: bool = True,
    kv_len: int | None = None,
    kv_len_tensor: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for ``INT8-DP4A`` KV ``d=256`` Split-KV GQA (matching on-the-fly Q quant)."""
    _ = (n_splits, workspace, q_grid, stream_ptr)
    if q.ndim != 3 or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Expected 3D float16/bfloat16 q [M, H_q, 256], got {tuple(q.shape)} {q.dtype}")
    m, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if d != 256:
        raise ValueError(f"Expected head_dim == 256, got {d}")
    if k_i8.ndim != 3 or k_i8.dtype != torch.int32 or int(k_i8.shape[2]) != 64:
        raise ValueError(f"Expected 3D int32 k_i8 [H_kv, S, 64], got {tuple(k_i8.shape)} {k_i8.dtype}")
    h_kv, s_cap = int(k_i8.shape[0]), int(k_i8.shape[1])
    if v_i8.shape != (h_kv, s_cap, 64) or v_i8.dtype != torch.int32:
        raise ValueError(f"Expected int32 v_i8 {(h_kv, s_cap, 64)}, got {tuple(v_i8.shape)} {v_i8.dtype}")
    if k_sc.shape != (h_kv, s_cap) or k_sc.dtype != torch.float32:
        raise ValueError(f"Expected float32 k_sc {(h_kv, s_cap)}, got {tuple(k_sc.shape)} {k_sc.dtype}")
    if v_sc.shape != (h_kv, s_cap) or v_sc.dtype != torch.float32:
        raise ValueError(f"Expected float32 v_sc {(h_kv, s_cap)}, got {tuple(v_sc.shape)} {v_sc.dtype}")
    if kv_len is not None and kv_len_tensor is not None:
        raise ValueError("Specify at most one of kv_len or kv_len_tensor")
    if kv_len_tensor is not None:
        if kv_len_tensor.numel() != 1 or kv_len_tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"kv_len_tensor must be 1-element int32/int64, got {tuple(kv_len_tensor.shape)} {kv_len_tensor.dtype}"
            )
        s = max(0, min(s_cap, int(kv_len_tensor.reshape(-1)[0].item())))
    elif kv_len is None:
        s = s_cap
    else:
        s = int(kv_len)
        if s < 0 or s > s_cap:
            raise ValueError(f"kv_len={s} out of range [0, {s_cap}]")
    if h_kv <= 0 or h_q <= 0 or h_q % h_kv != 0 or (h_q // h_kv) > 8:
        raise ValueError(f"Expected H_q % H_kv == 0 and group_size <= 8, got H_q={h_q}, H_kv={h_kv}")
    if mt_override is not None and mt_override not in (1, 4, 8):
        raise ValueError(f"mt_override must be 1, 4, or 8; got {mt_override}")
    if out is not None and (out.shape != (m, h_q, 256) or out.dtype != q.dtype or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {q.dtype} {(m, h_q, 256)}, got {tuple(out.shape)} {out.dtype}")
    if m == 0 or s == 0:
        if out is not None:
            out.zero_()
            return out
        return torch.zeros((m, h_q, 256), dtype=q.dtype, device=q.device)
    sc = (1.0 / math.sqrt(256.0)) if scale is None else float(scale)
    qf = q.float()
    row_nonfinite = ~torch.isfinite(qf).all(dim=-1, keepdim=True)
    qf_safe = torch.where(row_nonfinite, torch.zeros_like(qf), qf)
    qam = qf_safe.abs().amax(dim=-1, keepdim=True)
    qsc = torch.where(qam > 0.0, qam / 127.0, torch.zeros_like(qam))
    qinv = torch.where(qam > 0.0, 127.0 / qam.clamp_min(1e-38), torch.zeros_like(qam))
    q_deq = torch.round(qf_safe * qinv).clamp(-127, 127) * qsc
    q_deq = torch.where(row_nonfinite, torch.full_like(q_deq, float("nan")), q_deq)
    k_deq = k_i8[:, :s, :].contiguous().view(torch.int8).reshape(h_kv, s, 256).float() * k_sc[:, :s].float().unsqueeze(-1)
    v_deq = v_i8[:, :s, :].contiguous().view(torch.int8).reshape(h_kv, s, 256).float() * v_sc[:, :s].float().unsqueeze(-1)
    res = _gqa_fp32_reference(q_deq, k_deq, v_deq, causal=causal, scale=sc).to(q.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _launch_mt8_gqa_i8_stage1(
    q: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_i8: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    q_grid: bool = True,
    force_q_grid: bool = False,
    kv_len: int | None = None,
    kv_len_tensor: torch.Tensor | None = None,
    stream_ptr: int | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.device, int, int, int, int, int, int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    ws_tensors = tuple(workspace) if workspace is not None else ()
    dev = assert_same_cuda_device(q, k_i8, k_sc, v_i8, v_sc, kv_len_tensor, out, *ws_tensors)
    if q.ndim != 3 or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Expected 3D float16/bfloat16 q [M, H_q, 256], got {tuple(q.shape)} {q.dtype}")
    m, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if d != 256:
        raise ValueError(f"Expected head_dim == 256, got {d}")
    if k_i8.ndim != 3 or k_i8.dtype != torch.int32 or int(k_i8.shape[2]) != 64:
        raise ValueError(f"Expected 3D int32 k_i8 [H_kv, S, 64], got {tuple(k_i8.shape)} {k_i8.dtype}")
    h_kv, s_cap = int(k_i8.shape[0]), int(k_i8.shape[1])
    if v_i8.shape != (h_kv, s_cap, 64) or v_i8.dtype != torch.int32:
        raise ValueError(f"Expected int32 v_i8 {(h_kv, s_cap, 64)}, got {tuple(v_i8.shape)} {v_i8.dtype}")
    if k_sc.shape != (h_kv, s_cap) or k_sc.dtype != torch.float32:
        raise ValueError(f"Expected float32 k_sc {(h_kv, s_cap)}, got {tuple(k_sc.shape)} {k_sc.dtype}")
    if v_sc.shape != (h_kv, s_cap) or v_sc.dtype != torch.float32:
        raise ValueError(f"Expected float32 v_sc {(h_kv, s_cap)}, got {tuple(v_sc.shape)} {v_sc.dtype}")
    if kv_len is not None and kv_len_tensor is not None:
        raise ValueError("Specify at most one of kv_len or kv_len_tensor")
    if kv_len_tensor is not None:
        if kv_len_tensor.numel() != 1 or kv_len_tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"kv_len_tensor must be 1-element int32/int64, got {tuple(kv_len_tensor.shape)} {kv_len_tensor.dtype}"
            )
        ctx = s_cap
    elif kv_len is None:
        ctx = s_cap
    else:
        ctx = int(kv_len)
        if ctx < 0 or ctx > s_cap:
            raise ValueError(f"kv_len={ctx} out of range [0, {s_cap}]")
    if h_kv <= 0 or h_q <= 0 or h_q % h_kv != 0 or (h_q // h_kv) > 8:
        raise ValueError(f"Expected H_q % H_kv == 0 and group_size <= 8, got H_q={h_q}, H_kv={h_kv}")
    if out is not None and (out.shape != (m, h_q, 256) or out.dtype != q.dtype or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {q.dtype} {(m, h_q, 256)}, got {tuple(out.shape)} {out.dtype}")

    props = torch.cuda.get_device_properties(dev)
    mt = mt_override if mt_override is not None else (1 if m == 1 else (4 if m <= 4 else 8))
    if mt not in (1, 4, 8):
        raise ValueError(f"mt_override must be 1, 4, or 8; got {mt}")
    q_grid_active = (m > mt) if force_q_grid else (bool(q_grid) and (m > mt) and (m >= 32 or ctx <= 8192))
    grid_z = min(65535, (m + mt - 1) // mt) if q_grid_active else 1

    if n_splits is None:
        if kv_len_tensor is not None:
            # Fixed graph-safe split count scaled to GPU SM occupancy (zero host sync).
            n_splits = choose_graph_safe_gqa_splits(props.multi_processor_count, h_kv, s_cap)
        else:
            n_splits = choose_mt8_gqa_splits(
                ctx, props.multi_processor_count, h_kv, high_occ=(mt != 8), m=m, mt=mt, q_grid=(grid_z > 1)
            )
    else:
        n_splits = max(1, int(n_splits))
    sc = (1.0 / math.sqrt(256.0)) if scale is None else float(scale)

    if workspace is not None:
        part_o, part_m, part_l = _validate_gqa_workspace(workspace, m, h_q, n_splits)
    else:
        part_o = part_m = part_l = None

    with _cuda_stream_scope(dev, stream_ptr, q, k_i8, k_sc, v_i8, v_sc, kv_len_tensor, out, *ws_tensors) as eff_stream:
        if part_o is None or part_m is None or part_l is None:
            part_o = torch.empty((m, h_q, n_splits, 256), dtype=torch.float32, device=dev)
            part_m = torch.empty((m, h_q, n_splits), dtype=torch.float32, device=dev)
            part_l = torch.empty((m, h_q, n_splits), dtype=torch.float32, device=dev)
        if m == 0 or (kv_len_tensor is None and ctx == 0):
            part_o.zero_()
            part_m.fill_(float("-inf"))
            part_l.zero_()
            return dev, m, h_q, h_kv, ctx, n_splits, eff_stream, (part_o, part_m, part_l)

        q_c = q.contiguous()
        if (q_c.data_ptr() & 15) != 0:
            q_c = q_c.clone()
        ki_c, k_h_stride = _prepare_kv_i8_strided(k_i8)
        ks_c, ks_h_stride = _prepare_kv_sc_strided(k_sc)
        vi_c, v_h_stride = _prepare_kv_i8_strided(v_i8)
        vs_c, vs_h_stride = _prepare_kv_sc_strided(v_sc)
        if kv_len_tensor is not None:
            kvl_c = (
                kv_len_tensor.reshape(1)
                if (kv_len_tensor.dtype == torch.int32 and kv_len_tensor.is_contiguous())
                else kv_len_tensor.reshape(1).to(torch.int32).contiguous()
            )
        else:
            kvl_c = None

        suf = "bf16" if q_c.dtype == torch.bfloat16 else "f16"
        kname = f"ck_mt8_gqa_i8_mt{mt}_{suf}"

        rt = _get_mt8_gqa_runtime(dev)
        rt.launch(
            kname,
            (n_splits, h_kv, grid_z),
            (256, 1, 1),
            [
                ctypes.c_uint64(q_c.data_ptr()),
                ctypes.c_uint64(ki_c.data_ptr()),
                ctypes.c_uint64(ks_c.data_ptr()),
                ctypes.c_uint64(vi_c.data_ptr()),
                ctypes.c_uint64(vs_c.data_ptr()),
                ctypes.c_uint64(part_o.data_ptr()),
                ctypes.c_uint64(part_m.data_ptr()),
                ctypes.c_uint64(part_l.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(h_q),
                ctypes.c_int32(h_kv),
                ctypes.c_int32(ctx),
                ctypes.c_int32(n_splits),
                ctypes.c_int32(1 if causal else 0),
                ctypes.c_float(sc),
                ctypes.c_int64(k_h_stride),
                ctypes.c_int64(ks_h_stride),
                ctypes.c_int64(v_h_stride),
                ctypes.c_int64(vs_h_stride),
                ctypes.c_uint64(kvl_c.data_ptr() if kvl_c is not None else 0),
            ],
            stream_ptr=eff_stream,
        )
    return dev, m, h_q, h_kv, ctx, n_splits, eff_stream, (part_o, part_m, part_l)


def mt8_butterfly_gqa_d256_int8_stage1_cuda(
    q: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_i8: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    q_grid: bool = True,
    kv_len: int | None = None,
    kv_len_tensor: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Stage-1 ``INT8-DP4A`` split-KV GQA and return ``(part_o, part_m, part_l)`` partials.

    Supports optional scalar ``kv_len``, device-resident ``kv_len_tensor`` (CUDA-Graph safe,
    zero host sync), and non-contiguous ``[H_kv, S_cap, 64]`` slabs with zero tail copies.
    Composes directly with :func:`gqa_d256_sink_merge_bf16_cuda`.
    """
    _, _, _, _, _, _, _, partials = _launch_mt8_gqa_i8_stage1(
        q,
        k_i8,
        k_sc,
        v_i8,
        v_sc,
        causal=causal,
        n_splits=n_splits,
        scale=scale,
        workspace=workspace,
        mt_override=mt_override,
        q_grid=q_grid,
        kv_len=kv_len,
        kv_len_tensor=kv_len_tensor,
        stream_ptr=stream_ptr,
    )
    return partials


def mt8_butterfly_gqa_d256_int8_cuda(
    q: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_i8: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    q_grid: bool = True,
    kv_len: int | None = None,
    kv_len_tensor: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Launch ``INT8-DP4A`` KV Butterfly Reduce-Scatter Split-KV GQA (``d=256``)."""
    dev, m, h_q, _, ctx, eff_splits, eff_stream, (part_o, part_m, part_l) = _launch_mt8_gqa_i8_stage1(
        q,
        k_i8,
        k_sc,
        v_i8,
        v_sc,
        causal=causal,
        n_splits=n_splits,
        scale=scale,
        workspace=workspace,
        mt_override=mt_override,
        q_grid=q_grid,
        kv_len=kv_len,
        kv_len_tensor=kv_len_tensor,
        stream_ptr=stream_ptr,
        out=out,
    )
    with _cuda_stream_scope(dev, eff_stream, part_o, part_m, part_l, out) as launch_stream:
        if out is None:
            out = torch.empty((m, h_q, 256), dtype=q.dtype, device=dev)
        if m == 0 or (kv_len_tensor is None and ctx == 0):
            out.zero_()
            return out
        io_mode = 1 if q.dtype == torch.bfloat16 else 0
        rt = _get_mt8_gqa_runtime(dev)
        rt.launch(
            "ck_mt8_gqa_d256_s2_merge",
            (m * h_q, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(part_o.data_ptr()),
                ctypes.c_uint64(part_m.data_ptr()),
                ctypes.c_uint64(part_l.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(h_q),
                ctypes.c_int32(eff_splits),
                ctypes.c_int32(io_mode),
            ],
            stream_ptr=launch_stream,
        )
    return out


def qsa_gqa_d256_i8_prefill_stage1_cuda(
    q: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_i8: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    kv_len: int | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Stage-1-only parallel query-grid ``INT8-DP4A`` GQA prefill returning ``(part_o, part_m, part_l)``.

    Skips the final Stage-2 merge so sink-prefix prefill callers can feed partials directly
    into :func:`gqa_d256_sink_merge_bf16_cuda`. Supports strided KV slabs via ``kv_len``.
    """
    _, _, _, _, _, _, _, partials = _launch_mt8_gqa_i8_stage1(
        q,
        k_i8,
        k_sc,
        v_i8,
        v_sc,
        causal=causal,
        n_splits=n_splits,
        scale=scale,
        workspace=workspace,
        mt_override=mt_override,
        q_grid=True,
        force_q_grid=True,
        kv_len=kv_len,
        stream_ptr=stream_ptr,
    )
    return partials


def qsa_gqa_d256_i8_prefill_cpu(
    q: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_i8: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    kv_len: int | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for parallel query-grid ``INT8-DP4A`` GQA prefill (``d=256``)."""
    return mt8_butterfly_gqa_d256_int8_cpu(
        q,
        k_i8,
        k_sc,
        v_i8,
        v_sc,
        causal=causal,
        n_splits=n_splits,
        scale=scale,
        out=out,
        workspace=workspace,
        mt_override=mt_override,
        q_grid=True,
        kv_len=kv_len,
        stream_ptr=stream_ptr,
    )


def qsa_gqa_d256_i8_prefill_cuda(
    q: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_i8: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    causal: bool = True,
    n_splits: int | None = None,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mt_override: int | None = None,
    kv_len: int | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Launch parallel query-grid ``INT8-DP4A`` GQA prefill (``d=256``).

    Partitions query tiles across ``blockIdx.z`` with causal early-exit, empty-split
    handling, zero-copy strided KV slab reading via ``kv_len``, and ``-inf`` partition
    initialization (``0 B`` spills).
    """
    dev, m, h_q, _, ctx, eff_splits, eff_stream, (part_o, part_m, part_l) = _launch_mt8_gqa_i8_stage1(
        q,
        k_i8,
        k_sc,
        v_i8,
        v_sc,
        causal=causal,
        n_splits=n_splits,
        scale=scale,
        workspace=workspace,
        mt_override=mt_override,
        q_grid=True,
        force_q_grid=True,
        kv_len=kv_len,
        stream_ptr=stream_ptr,
        out=out,
    )
    with _cuda_stream_scope(dev, eff_stream, part_o, part_m, part_l, out) as launch_stream:
        if out is None:
            out = torch.empty((m, h_q, 256), dtype=q.dtype, device=dev)
        if m == 0 or ctx == 0:
            out.zero_()
            return out
        io_mode = 1 if q.dtype == torch.bfloat16 else 0
        rt = _get_mt8_gqa_runtime(dev)
        rt.launch(
            "ck_mt8_gqa_d256_s2_merge",
            (m * h_q, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(part_o.data_ptr()),
                ctypes.c_uint64(part_m.data_ptr()),
                ctypes.c_uint64(part_l.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(h_q),
                ctypes.c_int32(eff_splits),
                ctypes.c_int32(io_mode),
            ],
            stream_ptr=launch_stream,
        )
    return out


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

def _verify_gqa_shape(q, k, v, kv_len):
    m, heads, d = q.shape
    kv_heads, capacity, dk = k.shape
    if not 1 <= m <= 8 or heads <= 0 or kv_heads <= 0 or heads % kv_heads:
        raise ValueError("Expected 1..8 rows and an integral number of queries per KV head")
    if d != dk or v.shape != k.shape or q.dtype != k.dtype or v.dtype != k.dtype:
        raise ValueError("Expected matching query and cache head dimensions and dtypes")
    if isinstance(kv_len, torch.Tensor):
        if kv_len.dtype != torch.int32 or kv_len.numel() != 1:
            raise ValueError("Expected a scalar int32 prefix length")
    elif not 0 <= kv_len <= capacity - m:
        raise ValueError("Window exceeds KV capacity")
    return m, heads, d, kv_heads, capacity


def mt8_butterfly_gqa_verify_m_cpu(q, k, v, kv_len):
    """Causal [M,H,D] attention over [Hkv,capacity,D] caches with kv_len prior tokens."""
    m, _, d, _, _ = _verify_gqa_shape(q, k, v, kv_len)
    end = int(kv_len) + m
    return _gqa_fp32_reference(q, k[:, :end], v[:, :end], causal=True, scale=d**-0.5).to(q.dtype)


def mt8_butterfly_gqa_verify_m_cuda(q, k, v, kv_len):
    """Single-launch BF16 verify. The prefix may be a graph-resident int32 scalar."""
    pos = kv_len if isinstance(kv_len, torch.Tensor) else None
    dev = assert_same_cuda_device(q, k, v, pos)
    m, heads, d, kv_heads, capacity = _verify_gqa_shape(q, k, v, kv_len)
    if d != 256 or q.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 queries with head dimension 256")
    q = q.contiguous()
    if q.data_ptr() & 15:
        q = q.clone()
    k, ks = _prepare_kv_h16_strided(k)
    v, vs = _prepare_kv_h16_strided(v)
    out = torch.empty_like(q)
    _get_mt8_gqa_runtime(dev).launch(
        "ck_mt8_butterfly_gqa_verify_m", (heads, m, 1), (256, 1, 1),
        [ctypes.c_uint64(t.data_ptr()) for t in (q, k, v, out)]
        + [ctypes.c_int32(i) for i in (heads, heads // kv_heads, capacity, kv_len if pos is None else 0)]
        + [ctypes.c_uint64(pos.data_ptr() if pos is not None else 0), ctypes.c_int64(ks // 8), ctypes.c_int64(vs // 8)],
        stream_ptr=torch.cuda.current_stream(dev).cuda_stream,
    )
    return out


_GQA_FP16_PARAMS = {
    "q": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
    "k": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
    "v": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
}

register_nvrtc_op(
    "mt8_butterfly_gqa_verify_m",
    cuda_fn=mt8_butterfly_gqa_verify_m_cuda,
    cpu_fn=mt8_butterfly_gqa_verify_m_cpu,
    cuda_constraints=FunctionConstraints(
        params={name: ParamConstraint(dtypes=frozenset({torch.bfloat16}), shape_rules=()) for name in ("q", "k", "v")},
        default_devices={"cuda"},
    ),
    cpu_constraints=FunctionConstraints(
        params={name: ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=())
                for name in ("q", "k", "v")},
        default_devices={"cpu"},
    ),
)

register_nvrtc_op(
    "mt8_butterfly_gqa_d256",
    cuda_fn=mt8_butterfly_gqa_d256_cuda,
    cpu_fn=mt8_butterfly_gqa_d256_cpu,
    cuda_constraints=FunctionConstraints(params=_GQA_FP16_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_GQA_FP16_PARAMS, default_devices={"cpu"}),
)

register_nvrtc_op(
    "mt8_butterfly_gqa_d256_stage1",
    cuda_fn=mt8_butterfly_gqa_d256_stage1_cuda,
    cuda_constraints=FunctionConstraints(params=_GQA_FP16_PARAMS, default_devices={"cuda"}),
)

_GQA_INT8_PARAMS = {
    "q": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
    "k_i8": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "k_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
    "v_i8": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "v_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
}

register_nvrtc_op(
    "mt8_butterfly_gqa_d256_int8",
    cuda_fn=mt8_butterfly_gqa_d256_int8_cuda,
    cpu_fn=mt8_butterfly_gqa_d256_int8_cpu,
    cuda_constraints=FunctionConstraints(params=_GQA_INT8_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_GQA_INT8_PARAMS, default_devices={"cpu"}),
)

register_nvrtc_op(
    "qsa_gqa_d256_i8_prefill",
    cuda_fn=qsa_gqa_d256_i8_prefill_cuda,
    cpu_fn=qsa_gqa_d256_i8_prefill_cpu,
    cuda_constraints=FunctionConstraints(params=_GQA_INT8_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_GQA_INT8_PARAMS, default_devices={"cpu"}),
)

register_nvrtc_op(
    "qsa_gqa_d256_i8_prefill_stage1",
    cuda_fn=qsa_gqa_d256_i8_prefill_stage1_cuda,
    cuda_constraints=FunctionConstraints(params=_GQA_INT8_PARAMS, default_devices={"cuda"}),
)

register_nvrtc_op(
    "mt8_butterfly_gqa_d256_int8_stage1",
    cuda_fn=mt8_butterfly_gqa_d256_int8_stage1_cuda,
    cuda_constraints=FunctionConstraints(params=_GQA_INT8_PARAMS, default_devices={"cuda"}),
)

__all__ = [
    "mt8_butterfly_gqa_verify_m_cpu",
    "mt8_butterfly_gqa_verify_m_cuda",
    "MT8_BUTTERFLY_GQA_KERNELS",
    "MT8_BUTTERFLY_GQA_SRC",
    "_get_mt8_gqa_runtime",
    "choose_graph_safe_gqa_splits",
    "choose_mt8_gqa_splits",
    "mt8_butterfly_gqa_d256_bf16_cuda",
    "mt8_butterfly_gqa_d256_bf16_stage1_cuda",
    "mt8_butterfly_gqa_d256_cpu",
    "mt8_butterfly_gqa_d256_cuda",
    "mt8_butterfly_gqa_d256_int8_cpu",
    "mt8_butterfly_gqa_d256_int8_cuda",
    "mt8_butterfly_gqa_d256_int8_stage1_cuda",
    "mt8_butterfly_gqa_d256_stage1_cuda",
    "qsa_gqa_d256_i8_prefill_cpu",
    "qsa_gqa_d256_i8_prefill_cuda",
    "qsa_gqa_d256_i8_prefill_stage1_cuda",
    "quantize_kv_per_token_i8",
]
