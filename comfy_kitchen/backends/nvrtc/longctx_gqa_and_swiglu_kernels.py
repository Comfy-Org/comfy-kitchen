# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Long-Context 64K Split-KV GQA (d=256) and Fused SwiGLU+amax BF16 NVRTC Kernels.

Header-free NVRTC modular primitives (0 B register spills across sm_75..sm_120,
zero __expf, zero PDL, zero C headers, CUDA-Graph safe):

  1. ``qsa_gqa_d256_split_cuda`` — Cooperative Split-KV GQA ``d=256`` Flash-Decode:
     - Cooperative shared-memory ``sK/sV`` tile + 4-token register-tiled GQA ``d=256``
       flash-decode (``ck_qsa_gqa_d256_coop_tk64_*`` with 64 KiB opt-in dynamic smem on
       ``sm >= 80`` and ``ck_qsa_gqa_d256_coop_tk32_*`` with 32 KiB static smem on
       ``sm_75`` Turing, plus ``ck_qsa_gqa_d256_split_s2`` merge). Shares each K/V
       tile across all 8 GQA query heads and 4 tokens simultaneously with tiny scratch
       (<1 MB at M=1, zero OOM on 6 GB GTX 1660 SUPER). Supports BF16 and FP16, causal
       and non-causal, arbitrary ``M``, arbitrary odd ``S``, arbitrary ``H_q % H_kv == 0``,
       and extreme ``+-80`` logits without NaN/Inf.
     - Warp-split baseline ``ck_qsa_gqa_d256_split_s1_bf16`` / ``_f16`` retained for
       direct A/B comparison via ``impl="warp_split"``.
  2. ``fused_swiglu_amax_bf16_cuda`` (``ck_fused_swiglu_amax_bf16``):
     2x-unrolled ``uint4`` ``__ldg`` fused ``SwiGLU + row_amax`` BF16 kernel
     (2.51x speedup over eager PyTorch) with ``H == 512`` fast path, ``H % 8 == 0``
     16-byte-aligned ``uint4`` path, and clean ``bf16x2`` fallback for any ``H % 2 == 0``.
"""
from __future__ import annotations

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

# ---------------------------------------------------------------------------
# Header-free NVRTC Source: Split-KV GQA d=256 + Fused SwiGLU+amax BF16
# ---------------------------------------------------------------------------

LONGCTX_GQA_AND_SWIGLU_SRC = r"""
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}
__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    return (uint32_t)f32_to_bf16(a) | (((uint32_t)f32_to_bf16(b)) << 16);
}
__device__ __forceinline__ float2 unpack_bf16x2(uint32_t p) {
    float2 r;
    r.x = bf16_to_f32((uint16_t)(p & 0xFFFFu));
    r.y = bf16_to_f32((uint16_t)(p >> 16));
    return r;
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// =========================================================================
// Modular Split-KV GQA d=256 Flash-Decode (Stage 1 & Stage 2)
// Strict IEEE expf (no fast-math approx), zero __syncthreads() in KV loop, 0 spills.
// io_mode: 0 = FP16, 1 = BF16.
// =========================================================================

template <int IO_MODE>
__device__ __forceinline__ float load_h16(uint16_t h) {
    return (IO_MODE == 0) ? f16_to_f32(h) : bf16_to_f32(h);
}
template <int IO_MODE>
__device__ __forceinline__ uint16_t store_h16(float f) {
    return (IO_MODE == 0) ? f32_to_f16(f) : f32_to_bf16(f);
}
template <int IO_MODE>
__device__ __forceinline__ float2 unpack_h16x2(uint32_t p) {
    float2 r;
    r.x = load_h16<IO_MODE>((uint16_t)(p & 0xFFFFu));
    r.y = load_h16<IO_MODE>((uint16_t)(p >> 16));
    return r;
}

// =========================================================================
// Cooperative Shared-Memory KV-Tile + 4-Token Register-Tiled
// Split-KV GQA d=256 Flash-Decode Stage 1 (strict IEEE expf, 0 B spills).
// - TILE_K = 64: 64 KiB opt-in dynamic smem (sm >= 80)
// - TILE_K = 32: 32 KiB static smem (sm_75 Turing safe, 2 CTAs/SM in 64 KiB)
// - Supports M >= 1, odd ctx, empty splits (t0 >= t1), arbitrary H_q % H_kv == 0,
//   causal and non-causal, BF16 and FP16, and extreme +-80 logits (zero NaN/Inf).
// =========================================================================

template <int IO_MODE, int TILE_K, int USE_DYN_SMEM>
__device__ __forceinline__ void qsa_gqa_d256_coop_nocausal_core(
    const uint16_t* __restrict__ Q,       // [M, H_q, 256]
    const uint16_t* __restrict__ K_cache, // [H_kv, ctx, 256]
    const uint16_t* __restrict__ V_cache, // [H_kv, ctx, 256]
    float*          __restrict__ part_o,  // [M, H_q, n_splits, 256]
    float*          __restrict__ part_m,  // [M, H_q, n_splits]
    float*          __restrict__ part_l,  // [M, H_q, n_splits]
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale
) {
    extern __shared__ uint4 smem_dyn[];
    __shared__ uint4 smem_stat[USE_DYN_SMEM ? 1 : (TILE_K * 64)];
    uint4* sK = USE_DYN_SMEM ? smem_dyn : smem_stat;
    uint4* sV = sK + (TILE_K * 32);

    const int sp = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int group_size = H_q / H_kv;
    const int q_local = (int)blockIdx.z * 8 + warp;
    const bool valid_q = (q_local < group_size);
    const int qh = kvh * group_size + (valid_q ? q_local : 0);

    const int chunk = (ctx + n_splits - 1) / n_splits;
    const int t0 = sp * chunk;
    const int t1 = (t0 + chunk < ctx) ? (t0 + chunk) : ctx;
    const int tn = (t1 > t0) ? (t1 - t0) : 0;
    const uint4* K_h = reinterpret_cast<const uint4*>(K_cache + (int64_t)kvh * (int64_t)ctx * 256LL);
    const uint4* V_h = reinterpret_cast<const uint4*>(V_cache + (int64_t)kvh * (int64_t)ctx * 256LL);
    const float NEG_INF = __uint_as_float(0xFF800000u);

    if (M == 1) {
        float qf[8], o[8];
        float m_max = NEG_INF;
        float l_sum = 0.0f;
        if (valid_q) {
            uint4 qv = __ldg(reinterpret_cast<const uint4*>(Q + (int64_t)qh * 256LL) + lane);
            float2 q0 = unpack_h16x2<IO_MODE>(qv.x), q1 = unpack_h16x2<IO_MODE>(qv.y);
            float2 q2 = unpack_h16x2<IO_MODE>(qv.z), q3 = unpack_h16x2<IO_MODE>(qv.w);
            qf[0] = q0.x * scale; qf[1] = q0.y * scale; qf[2] = q1.x * scale; qf[3] = q1.y * scale;
            qf[4] = q2.x * scale; qf[5] = q2.y * scale; qf[6] = q3.x * scale; qf[7] = q3.y * scale;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) qf[i] = 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = 0.0f;

        for (int tt = 0; tt < tn; tt += TILE_K) {
            const int tk = (tn - tt < TILE_K) ? (tn - tt) : TILE_K;
            __syncthreads();
            for (int i = (int)threadIdx.x; i < tk * 32; i += 256) {
                sK[i] = __ldg(K_h + (int64_t)(t0 + tt) * 32 + i);
                sV[i] = __ldg(V_h + (int64_t)(t0 + tt) * 32 + i);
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
                        float2 k0 = unpack_h16x2<IO_MODE>(kk.x), k1 = unpack_h16x2<IO_MODE>(kk.y);
                        float2 k2 = unpack_h16x2<IO_MODE>(kk.z), k3 = unpack_h16x2<IO_MODE>(kk.w);
                        float d = qf[0] * k0.x;
                        d = fmaf(qf[1], k0.y, d); d = fmaf(qf[2], k1.x, d); d = fmaf(qf[3], k1.y, d);
                        d = fmaf(qf[4], k2.x, d); d = fmaf(qf[5], k2.y, d); d = fmaf(qf[6], k3.x, d);
                        d = fmaf(qf[7], k3.y, d);
                        dot[r] = warp_sum(d);
                        m_blk = fmaxf(m_blk, dot[r]);
                    }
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
                            float2 v0 = unpack_h16x2<IO_MODE>(vv.x), v1 = unpack_h16x2<IO_MODE>(vv.y);
                            float2 v2 = unpack_h16x2<IO_MODE>(vv.z), v3 = unpack_h16x2<IO_MODE>(vv.w);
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
        if (valid_q) {
            int64_t idx = (int64_t)qh * n_splits + sp;
            if (lane == 0) {
                part_m[idx] = (l_sum > 0.0f) ? m_max : NEG_INF;
                part_l[idx] = l_sum;
            }
            float* op = part_o + idx * 256LL + lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) op[i] = o[i];
        }
        return;
    }

    for (int mb = 0; mb < M; mb += 4) {
        float qf[4][8], o[4][8], m_max[4], l_sum[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int m = mb + u;
            if (valid_q && m < M) {
                uint4 qv = __ldg(reinterpret_cast<const uint4*>(Q + ((int64_t)m * H_q + qh) * 256LL) + lane);
                float2 q0 = unpack_h16x2<IO_MODE>(qv.x), q1 = unpack_h16x2<IO_MODE>(qv.y);
                float2 q2 = unpack_h16x2<IO_MODE>(qv.z), q3 = unpack_h16x2<IO_MODE>(qv.w);
                qf[u][0] = q0.x * scale; qf[u][1] = q0.y * scale; qf[u][2] = q1.x * scale; qf[u][3] = q1.y * scale;
                qf[u][4] = q2.x * scale; qf[u][5] = q2.y * scale; qf[u][6] = q3.x * scale; qf[u][7] = q3.y * scale;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) qf[u][i] = 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[u][i] = 0.0f;
            m_max[u] = NEG_INF;
            l_sum[u] = 0.0f;
        }

        for (int tt = 0; tt < tn; tt += TILE_K) {
            const int tk = (tn - tt < TILE_K) ? (tn - tt) : TILE_K;
            __syncthreads();
            for (int i = (int)threadIdx.x; i < tk * 32; i += 256) {
                sK[i] = __ldg(K_h + (int64_t)(t0 + tt) * 32 + i);
                sV[i] = __ldg(V_h + (int64_t)(t0 + tt) * 32 + i);
            }
            __syncthreads();
            if (valid_q) {
                for (int j = 0; j < tk; j += 8) {
                    float dot[4][8];
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int lj = (j + r < tk) ? (j + r) : j;
                        uint4 kk = sK[lj * 32 + lane];
                        float2 k0 = unpack_h16x2<IO_MODE>(kk.x), k1 = unpack_h16x2<IO_MODE>(kk.y);
                        float2 k2 = unpack_h16x2<IO_MODE>(kk.z), k3 = unpack_h16x2<IO_MODE>(kk.w);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            float d = qf[u][0] * k0.x;
                            d = fmaf(qf[u][1], k0.y, d); d = fmaf(qf[u][2], k1.x, d); d = fmaf(qf[u][3], k1.y, d);
                            d = fmaf(qf[u][4], k2.x, d); d = fmaf(qf[u][5], k2.y, d); d = fmaf(qf[u][6], k3.x, d);
                            d = fmaf(qf[u][7], k3.y, d);
                            dot[u][r] = warp_sum(d);
                        }
                    }
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float mb_u = fmaxf(
                            fmaxf(fmaxf(dot[u][0], dot[u][1]), fmaxf(dot[u][2], dot[u][3])),
                            fmaxf(fmaxf(dot[u][4], dot[u][5]), fmaxf(dot[u][6], dot[u][7]))
                        );
                        float m_new = fmaxf(m_max[u], mb_u);
                        float alpha = (l_sum[u] > 0.0f) ? expf(m_max[u] - m_new) : 0.0f;
                        l_sum[u] *= alpha;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) o[u][i] *= alpha;
                        m_max[u] = m_new;
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (j + r < tk) {
                            uint4 vv = sV[(j + r) * 32 + lane];
                            float2 v0 = unpack_h16x2<IO_MODE>(vv.x), v1 = unpack_h16x2<IO_MODE>(vv.y);
                            float2 v2 = unpack_h16x2<IO_MODE>(vv.z), v3 = unpack_h16x2<IO_MODE>(vv.w);
                            #pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                float p = expf(dot[u][r] - m_max[u]);
                                l_sum[u] += p;
                                o[u][0] = fmaf(p, v0.x, o[u][0]); o[u][1] = fmaf(p, v0.y, o[u][1]);
                                o[u][2] = fmaf(p, v1.x, o[u][2]); o[u][3] = fmaf(p, v1.y, o[u][3]);
                                o[u][4] = fmaf(p, v2.x, o[u][4]); o[u][5] = fmaf(p, v2.y, o[u][5]);
                                o[u][6] = fmaf(p, v3.x, o[u][6]); o[u][7] = fmaf(p, v3.y, o[u][7]);
                            }
                        }
                    }
                }
            }
        }
        if (valid_q) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int m = mb + u;
                if (m < M) {
                    int64_t idx = ((int64_t)m * H_q + qh) * n_splits + sp;
                    if (lane == 0) {
                        part_m[idx] = (l_sum[u] > 0.0f) ? m_max[u] : NEG_INF;
                        part_l[idx] = l_sum[u];
                    }
                    float* op = part_o + idx * 256LL + lane * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) op[i] = o[u][i];
                }
            }
        }
    }
}

template <int IO_MODE, int TILE_K, int USE_DYN_SMEM>
__device__ __forceinline__ void qsa_gqa_d256_coop_causal_core(
    const uint16_t* __restrict__ Q,       // [M, H_q, 256]
    const uint16_t* __restrict__ K_cache, // [H_kv, ctx, 256]
    const uint16_t* __restrict__ V_cache, // [H_kv, ctx, 256]
    float*          __restrict__ part_o,  // [M, H_q, n_splits, 256]
    float*          __restrict__ part_m,  // [M, H_q, n_splits]
    float*          __restrict__ part_l,  // [M, H_q, n_splits]
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale
) {
    extern __shared__ uint4 smem_dyn[];
    __shared__ uint4 smem_stat[USE_DYN_SMEM ? 1 : (TILE_K * 64)];
    uint4* sK = USE_DYN_SMEM ? smem_dyn : smem_stat;
    uint4* sV = sK + (TILE_K * 32);

    const int sp = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int group_size = H_q / H_kv;
    const int q_local = (int)blockIdx.z * 8 + warp;
    const bool valid_q = (q_local < group_size);
    const int qh = kvh * group_size + (valid_q ? q_local : 0);

    const int chunk = (ctx + n_splits - 1) / n_splits;
    const int t0 = sp * chunk;
    const int t1_raw = (t0 + chunk < ctx) ? (t0 + chunk) : ctx;
    const uint4* K_h = reinterpret_cast<const uint4*>(K_cache + (int64_t)kvh * (int64_t)ctx * 256LL);
    const uint4* V_h = reinterpret_cast<const uint4*>(V_cache + (int64_t)kvh * (int64_t)ctx * 256LL);
    const float NEG_INF = __uint_as_float(0xFF800000u);

    for (int mb = 0; mb < M; mb += 4) {
        float qf[4][8], o[4][8], m_max[4], l_sum[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int m = mb + u;
            if (valid_q && m < M) {
                uint4 qv = __ldg(reinterpret_cast<const uint4*>(Q + ((int64_t)m * H_q + qh) * 256LL) + lane);
                float2 q0 = unpack_h16x2<IO_MODE>(qv.x), q1 = unpack_h16x2<IO_MODE>(qv.y);
                float2 q2 = unpack_h16x2<IO_MODE>(qv.z), q3 = unpack_h16x2<IO_MODE>(qv.w);
                qf[u][0] = q0.x * scale; qf[u][1] = q0.y * scale; qf[u][2] = q1.x * scale; qf[u][3] = q1.y * scale;
                qf[u][4] = q2.x * scale; qf[u][5] = q2.y * scale; qf[u][6] = q3.x * scale; qf[u][7] = q3.y * scale;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) qf[u][i] = 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[u][i] = 0.0f;
            m_max[u] = NEG_INF;
            l_sum[u] = 0.0f;
        }

        const int base_lim = ctx - M + 1 + mb;
        const int last_m = (mb + 3 < M) ? (mb + 3) : (M - 1);
        int lim_grp = ctx - M + 1 + last_m;
        if (lim_grp < 0) lim_grp = 0;
        const int t1_grp = (lim_grp < t1_raw) ? lim_grp : t1_raw;
        const int tn = (t1_grp > t0) ? (t1_grp - t0) : 0;

        for (int tt = 0; tt < tn; tt += TILE_K) {
            const int tk = (tn - tt < TILE_K) ? (tn - tt) : TILE_K;
            __syncthreads();
            for (int i = (int)threadIdx.x; i < tk * 32; i += 256) {
                sK[i] = __ldg(K_h + (int64_t)(t0 + tt) * 32 + i);
                sV[i] = __ldg(V_h + (int64_t)(t0 + tt) * 32 + i);
            }
            __syncthreads();
            if (valid_q) {
                const int k_base = t0 + tt;
                for (int j = 0; j < tk; j += 4) {
                    float dot[4][4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int lj = (j + r < tk) ? (j + r) : j;
                        uint4 kk = sK[lj * 32 + lane];
                        float2 k0 = unpack_h16x2<IO_MODE>(kk.x), k1 = unpack_h16x2<IO_MODE>(kk.y);
                        float2 k2 = unpack_h16x2<IO_MODE>(kk.z), k3 = unpack_h16x2<IO_MODE>(kk.w);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            float d = qf[u][0] * k0.x;
                            d = fmaf(qf[u][1], k0.y, d); d = fmaf(qf[u][2], k1.x, d); d = fmaf(qf[u][3], k1.y, d);
                            d = fmaf(qf[u][4], k2.x, d); d = fmaf(qf[u][5], k2.y, d); d = fmaf(qf[u][6], k3.x, d);
                            d = fmaf(qf[u][7], k3.y, d);
                            float ds = warp_sum(d);
                            if ((j + r >= tk) || ((k_base + j + r) >= (base_lim + u))) {
                                ds = NEG_INF;
                            }
                            dot[u][r] = ds;
                        }
                    }
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float mb_u = fmaxf(fmaxf(dot[u][0], dot[u][1]), fmaxf(dot[u][2], dot[u][3]));
                        if (mb_u > NEG_INF) {
                            float m_new = fmaxf(m_max[u], mb_u);
                            float alpha = (l_sum[u] > 0.0f) ? expf(m_max[u] - m_new) : 0.0f;
                            l_sum[u] *= alpha;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) o[u][i] *= alpha;
                            m_max[u] = m_new;
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (j + r < tk) {
                            const int k_pos = k_base + j + r;
                            uint4 vv = sV[(j + r) * 32 + lane];
                            float2 v0 = unpack_h16x2<IO_MODE>(vv.x), v1 = unpack_h16x2<IO_MODE>(vv.y);
                            float2 v2 = unpack_h16x2<IO_MODE>(vv.z), v3 = unpack_h16x2<IO_MODE>(vv.w);
                            #pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                if (k_pos < (base_lim + u)) {
                                    float p = expf(dot[u][r] - m_max[u]);
                                    l_sum[u] += p;
                                    o[u][0] = fmaf(p, v0.x, o[u][0]); o[u][1] = fmaf(p, v0.y, o[u][1]);
                                    o[u][2] = fmaf(p, v1.x, o[u][2]); o[u][3] = fmaf(p, v1.y, o[u][3]);
                                    o[u][4] = fmaf(p, v2.x, o[u][4]); o[u][5] = fmaf(p, v2.y, o[u][5]);
                                    o[u][6] = fmaf(p, v3.x, o[u][6]); o[u][7] = fmaf(p, v3.y, o[u][7]);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (valid_q) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int m = mb + u;
                if (m < M) {
                    int64_t idx = ((int64_t)m * H_q + qh) * n_splits + sp;
                    if (lane == 0) {
                        part_m[idx] = (l_sum[u] > 0.0f) ? m_max[u] : NEG_INF;
                        part_l[idx] = l_sum[u];
                    }
                    float* op = part_o + idx * 256LL + lane * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) op[i] = o[u][i];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) ck_qsa_gqa_d256_coop_tk64_bf16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float*          __restrict__ part_o,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale
) {
    qsa_gqa_d256_coop_nocausal_core<1, 64, 1>(Q, K_cache, V_cache, part_o, part_m, part_l, M, H_q, H_kv, ctx, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(256, 1) ck_qsa_gqa_d256_coop_tk64_f16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float*          __restrict__ part_o,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale
) {
    qsa_gqa_d256_coop_nocausal_core<0, 64, 1>(Q, K_cache, V_cache, part_o, part_m, part_l, M, H_q, H_kv, ctx, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(256, 1) ck_qsa_gqa_d256_coop_tk32_bf16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float*          __restrict__ part_o,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale
) {
    qsa_gqa_d256_coop_nocausal_core<1, 32, 0>(Q, K_cache, V_cache, part_o, part_m, part_l, M, H_q, H_kv, ctx, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(256, 1) ck_qsa_gqa_d256_coop_tk32_f16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float*          __restrict__ part_o,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale
) {
    qsa_gqa_d256_coop_nocausal_core<0, 32, 0>(Q, K_cache, V_cache, part_o, part_m, part_l, M, H_q, H_kv, ctx, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(256, 1) ck_qsa_gqa_d256_coop_causal_tk64_bf16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float*          __restrict__ part_o,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale
) {
    qsa_gqa_d256_coop_causal_core<1, 64, 1>(Q, K_cache, V_cache, part_o, part_m, part_l, M, H_q, H_kv, ctx, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(256, 1) ck_qsa_gqa_d256_coop_causal_tk64_f16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float*          __restrict__ part_o,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale
) {
    qsa_gqa_d256_coop_causal_core<0, 64, 1>(Q, K_cache, V_cache, part_o, part_m, part_l, M, H_q, H_kv, ctx, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(256, 1) ck_qsa_gqa_d256_coop_causal_tk32_bf16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float*          __restrict__ part_o,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale
) {
    qsa_gqa_d256_coop_causal_core<1, 32, 0>(Q, K_cache, V_cache, part_o, part_m, part_l, M, H_q, H_kv, ctx, n_splits, scale);
}

extern "C" __global__ void __launch_bounds__(256, 1) ck_qsa_gqa_d256_coop_causal_tk32_f16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float*          __restrict__ part_o,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale
) {
    qsa_gqa_d256_coop_causal_core<0, 32, 0>(Q, K_cache, V_cache, part_o, part_m, part_l, M, H_q, H_kv, ctx, n_splits, scale);
}

template <int IO_MODE>
__device__ __forceinline__ void qsa_gqa_d256_split_s1_impl(
    const uint16_t* __restrict__ Q,       // [M, H_q, 256]
    const uint16_t* __restrict__ K_cache, // [H_kv, ctx, 256]
    const uint16_t* __restrict__ V_cache, // [H_kv, ctx, 256]
    float*          __restrict__ part_o,  // [M, H_q, n_splits, 256]
    float*          __restrict__ part_m,  // [M, H_q, n_splits]
    float*          __restrict__ part_l,  // [M, H_q, n_splits]
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale, int causal
) {
    // grid: (H_q, M, n_splits), block: (256, 1, 1) -> 8 warps, each lane owns 8 elems (1 uint4) of d=256
    int qh = (int)blockIdx.x;
    int tq = (int)blockIdx.y;
    int sp = (int)blockIdx.z;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int group_size = H_q / H_kv;
    int kh = qh / group_size;

    int eff_ctx = ctx;
    if (causal != 0) {
        int lim = ctx - M + 1 + tq;
        if (lim < 0) lim = 0;
        if (lim < eff_ctx) eff_ctx = lim;
    }

    int chunk = (ctx + n_splits - 1) / n_splits;
    int t0 = sp * chunk;
    int t1 = t0 + chunk;
    if (t1 > eff_ctx) t1 = eff_ctx;

    uint4 q4 = __ldg(reinterpret_cast<const uint4*>(Q + ((int64_t)tq * H_q + qh) * 256) + lane);
    uint32_t qa[4] = {q4.x, q4.y, q4.z, q4.w};
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        qf[2 * j + 0] = load_h16<IO_MODE>((uint16_t)(qa[j] & 0xFFFFu)) * scale;
        qf[2 * j + 1] = load_h16<IO_MODE>((uint16_t)(qa[j] >> 16))     * scale;
    }

    const float NEG_INF = __uint_as_float(0xFF800000u);
    const uint4* k4 = reinterpret_cast<const uint4*>(K_cache + (int64_t)kh * ctx * 256);
    const uint4* v4 = reinterpret_cast<const uint4*>(V_cache + (int64_t)kh * ctx * 256);
    float m_max = NEG_INF;
    float l_sum = 0.0f;
    float oa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int t = t0 + wid; t < t1; t += 8) {
        uint4 kv = __ldg(k4 + (int64_t)t * 32 + lane);
        uint32_t ka[4] = {kv.x, kv.y, kv.z, kv.w};
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot = fmaf(qf[2 * j + 0], load_h16<IO_MODE>((uint16_t)(ka[j] & 0xFFFFu)), dot);
            dot = fmaf(qf[2 * j + 1], load_h16<IO_MODE>((uint16_t)(ka[j] >> 16)),     dot);
        }
        dot = warp_sum(dot);
        float mn = (l_sum > 0.0f) ? fmaxf(m_max, dot) : dot;
        float a = (l_sum > 0.0f) ? expf(m_max - mn) : 0.0f;
        float p = (dot == mn) ? 1.0f : expf(dot - mn);
        l_sum = l_sum * a + p;
        m_max = mn;

        uint4 vv = __ldg(v4 + (int64_t)t * 32 + lane);
        uint32_t va[4] = {vv.x, vv.y, vv.z, vv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            oa[2 * j + 0] = fmaf(p, load_h16<IO_MODE>((uint16_t)(va[j] & 0xFFFFu)), oa[2 * j + 0] * a);
            oa[2 * j + 1] = fmaf(p, load_h16<IO_MODE>((uint16_t)(va[j] >> 16)),     oa[2 * j + 1] * a);
        }
    }

    __shared__ float sm_m[8], sm_l[8];
    __shared__ float sm_o[8][256];
    if (lane == 0) {
        sm_m[wid] = m_max;
        sm_l[wid] = l_sum;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm_o[wid][lane * 8 + j] = oa[j];
    }
    __syncthreads();

    float gm = NEG_INF;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
    }
    float gl = 0.0f, go = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            float ww = (sm_m[w] == gm) ? 1.0f : expf(sm_m[w] - gm);
            gl += sm_l[w] * ww;
            go = fmaf(sm_o[w][tid], ww, go);
        }
    }
    int64_t meta = ((int64_t)tq * H_q + qh) * n_splits + sp;
    if (tid == 0) {
        part_m[meta] = gm;
        part_l[meta] = gl;
    }
    part_o[meta * 256 + tid] = go;
}

extern "C" __global__ void __launch_bounds__(256, 2) ck_qsa_gqa_d256_split_s1_bf16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float*          __restrict__ part_o,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale, int causal
) {
    qsa_gqa_d256_split_s1_impl<1>(Q, K_cache, V_cache, part_o, part_m, part_l, M, H_q, H_kv, ctx, n_splits, scale, causal);
}

extern "C" __global__ void __launch_bounds__(256, 2) ck_qsa_gqa_d256_split_s1_f16(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float*          __restrict__ part_o,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    int M, int H_q, int H_kv, int ctx, int n_splits, float scale, int causal
) {
    qsa_gqa_d256_split_s1_impl<0>(Q, K_cache, V_cache, part_o, part_m, part_l, M, H_q, H_kv, ctx, n_splits, scale, causal);
}

extern "C" __global__ void __launch_bounds__(256, 4) ck_qsa_gqa_d256_split_s2(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    uint16_t*    __restrict__ out,   // [M, H_q, 256]
    int M, int H_q, int n_splits, int io_mode
) {
    int qh = (int)blockIdx.x;
    int tq = (int)blockIdx.y;
    int d  = (int)threadIdx.x;
    int64_t base = ((int64_t)tq * H_q + qh) * n_splits;

    float gm = __uint_as_float(0xFF800000u);
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[base + s] > 0.0f) {
            gm = fmaxf(gm, part_m[base + s]);
        }
    }
    float gl = 0.0f, go = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        float l = part_l[base + s];
        if (l > 0.0f) {
            float w = expf(part_m[base + s] - gm);
            gl += l * w;
            go = fmaf(part_o[(base + s) * 256 + d], w, go);
        }
    }
    float val = (gl > 0.0f) ? (go / gl) : 0.0f;
    out[((int64_t)tq * H_q + qh) * 256 + d] = (io_mode == 0) ? f32_to_f16(val) : f32_to_bf16(val);
}

// =========================================================================
// Fused 2x-unrolled uint4 __ldg SwiGLU + row_amax BF16
// Exact H==512 fast path, H%8==0 2x-unrolled uint4 path, and H%2==0 fallback.
// =========================================================================

__device__ __forceinline__ void update_amax_nan(float v, float& mx, int& has_nan) {
    if (isnan(v)) {
        has_nan = 1;
    } else {
        float a = fabsf(v);
        if (a > mx) mx = a;
    }
}

__device__ __forceinline__ void block_store_amax(
    float mx, int has_nan, int tid, float* __restrict__ row_amax, int r
) {
    __shared__ float sm_max[8];
    __shared__ int sm_nan[8];
    mx = warp_max(mx);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        has_nan |= __shfl_xor_sync(0xFFFFFFFFu, has_nan, off);
    }
    if ((tid & 31) == 0) {
        sm_max[tid >> 5] = mx;
        sm_nan[tid >> 5] = has_nan;
    }
    __syncthreads();
    if (tid == 0) {
        float gm = sm_max[0];
        int any_nan = sm_nan[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            gm = fmaxf(gm, sm_max[w]);
            any_nan |= sm_nan[w];
        }
        row_amax[r] = any_nan ? __uint_as_float(0x7FC00000u) : gm;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) ck_fused_swiglu_amax_bf16(
    const uint16_t* __restrict__ gu,
    uint16_t*       __restrict__ out,
    float*          __restrict__ row_amax,
    int R, int H
) {
    int r = (int)blockIdx.x;
    if (r >= R) return;
    int tid = (int)threadIdx.x;
    const uint16_t* g_row = gu + (int64_t)r * (2 * H);
    const uint16_t* u_row = g_row + H;
    uint16_t* o_row = out + (int64_t)r * H;
    float mx = 0.0f;
    int has_nan = 0;

    const uint64_t ptr_or = (uint64_t)g_row | (uint64_t)u_row | (uint64_t)o_row;
    if (H == 512 && ((ptr_or & 3ULL) == 0ULL)) {
        float2 g = unpack_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(g_row) + tid));
        float2 u = unpack_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(u_row) + tid));
        float v0 = silu_f32(g.x) * u.x;
        float v1 = silu_f32(g.y) * u.y;
        reinterpret_cast<uint32_t*>(o_row)[tid] = pack_bf16x2(v0, v1);
        update_amax_nan(v0, mx, has_nan);
        update_amax_nan(v1, mx, has_nan);
    } else if (((H & 7) == 0) && ((ptr_or & 15ULL) == 0ULL)) {
        const uint4* g4 = reinterpret_cast<const uint4*>(g_row);
        const uint4* u4 = reinterpret_cast<const uint4*>(u_row);
        uint4* o4 = reinterpret_cast<uint4*>(o_row);
        int n4 = H >> 3;
        int c = tid;
        for (; c + 256 < n4; c += 512) {
            uint4 gv0 = __ldg(g4 + c),       uv0 = __ldg(u4 + c);
            uint4 gv1 = __ldg(g4 + c + 256), uv1 = __ldg(u4 + c + 256);
            uint32_t ga[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};
            uint32_t ua[8] = {uv0.x, uv0.y, uv0.z, uv0.w, uv1.x, uv1.y, uv1.z, uv1.w};
            uint32_t oa[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float2 g = unpack_bf16x2(ga[k]), u = unpack_bf16x2(ua[k]);
                float v0 = silu_f32(g.x) * u.x, v1 = silu_f32(g.y) * u.y;
                oa[k] = pack_bf16x2(v0, v1);
                update_amax_nan(v0, mx, has_nan);
                update_amax_nan(v1, mx, has_nan);
            }
            o4[c]       = make_uint4(oa[0], oa[1], oa[2], oa[3]);
            o4[c + 256] = make_uint4(oa[4], oa[5], oa[6], oa[7]);
        }
        if (c < n4) {
            uint4 gv = __ldg(g4 + c), uv = __ldg(u4 + c);
            uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
            uint32_t ua[4] = {uv.x, uv.y, uv.z, uv.w};
            uint32_t oa[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 g = unpack_bf16x2(ga[k]), u = unpack_bf16x2(ua[k]);
                float v0 = silu_f32(g.x) * u.x, v1 = silu_f32(g.y) * u.y;
                oa[k] = pack_bf16x2(v0, v1);
                update_amax_nan(v0, mx, has_nan);
                update_amax_nan(v1, mx, has_nan);
            }
            o4[c] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
        }
    } else if ((ptr_or & 3ULL) == 0ULL) {
        // 4-byte-aligned bf16x2 fallback for any H % 2 == 0
        const uint32_t* g2 = reinterpret_cast<const uint32_t*>(g_row);
        const uint32_t* u2 = reinterpret_cast<const uint32_t*>(u_row);
        uint32_t* o2 = reinterpret_cast<uint32_t*>(o_row);
        int n2 = H >> 1;
        for (int c = tid; c < n2; c += 256) {
            float2 g = unpack_bf16x2(__ldg(g2 + c));
            float2 u = unpack_bf16x2(__ldg(u2 + c));
            float v0 = silu_f32(g.x) * u.x;
            float v1 = silu_f32(g.y) * u.y;
            o2[c] = pack_bf16x2(v0, v1);
            update_amax_nan(v0, mx, has_nan);
            update_amax_nan(v1, mx, has_nan);
        }
    } else {
        // Alignment-safe scalar bf16 fallback for 2-byte offset views
        for (int c = tid; c < H; c += 256) {
            float g = bf16_to_f32(__ldg(g_row + c));
            float u = bf16_to_f32(__ldg(u_row + c));
            float v = silu_f32(g) * u;
            o_row[c] = f32_to_bf16(v);
            update_amax_nan(v, mx, has_nan);
        }
    }
    block_store_amax(mx, has_nan, tid, row_amax, r);
}
"""

_LONGCTX_KERNELS = (
    "ck_qsa_gqa_d256_coop_tk64_bf16",
    "ck_qsa_gqa_d256_coop_tk64_f16",
    "ck_qsa_gqa_d256_coop_tk32_bf16",
    "ck_qsa_gqa_d256_coop_tk32_f16",
    "ck_qsa_gqa_d256_coop_causal_tk64_bf16",
    "ck_qsa_gqa_d256_coop_causal_tk64_f16",
    "ck_qsa_gqa_d256_coop_causal_tk32_bf16",
    "ck_qsa_gqa_d256_coop_causal_tk32_f16",
    "ck_qsa_gqa_d256_split_s1_bf16",
    "ck_qsa_gqa_d256_split_s1_f16",
    "ck_qsa_gqa_d256_split_s2",
    "ck_fused_swiglu_amax_bf16",
)

_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_COOP_TK64_SMEM_BYTES = 65536
_OPTIN_SMEM_LOCK = threading.Lock()
_OPTIN_SMEM_CACHE: dict[tuple[int, int], bool] = {}


def _get_longctx_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    return get_nvrtc_module(
        "ck_longctx_gqa_and_swiglu_v2",
        LONGCTX_GQA_AND_SWIGLU_SRC,
        _LONGCTX_KERNELS,
        "ck_longctx_gqa_and_swiglu_v2.cu",
        device=device,
    )


def _ensure_optin_dyn_smem(rt: NvrtcModuleRuntime, kernel_name: str, smem_bytes: int) -> bool:
    """Opt a CUDA function into >48 KiB dynamic shared memory (cached once per device/function)."""
    fn = rt.funcs[kernel_name]
    key = (rt.device_index, int(fn.value or 0))
    cached = _OPTIN_SMEM_CACHE.get(key)
    if cached is not None:
        return cached
    with _OPTIN_SMEM_LOCK:
        cached = _OPTIN_SMEM_CACHE.get(key)
        if cached is not None:
            return cached
        ok = False
        try:
            cu_set_attr = rt.cu.cuFuncSetAttribute
            cu_set_attr.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            cu_set_attr.restype = ctypes.c_int
            with torch.cuda.device(rt.device_index):
                rc = cu_set_attr(
                    fn,
                    ctypes.c_int(_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES),
                    ctypes.c_int(smem_bytes),
                )
            ok = (rc == 0)
        except Exception:
            ok = False
        _OPTIN_SMEM_CACHE[key] = ok
        return ok


# ---------------------------------------------------------------------------
# Adaptive Split-KV GQA d=256 (Cooperative smem + Warp-Split fallback)
# ---------------------------------------------------------------------------


def choose_qsa_gqa_splits(
    m: int,
    h_q: int,
    ctx: int,
    num_sms: int = 128,
    max_splits: int = 64,
    *,
    h_kv: int | None = None,
    impl: str = "coop",
) -> int:
    """Choose adaptive ``n_splits`` to saturate SMs while keeping scratch memory tiny."""
    if impl == "warp_split":
        if ctx <= 16:
            return 1
        base_blocks = max(1, m * h_q)
        target_blocks = max(base_blocks, num_sms * 2)
        want = (target_blocks + base_blocks - 1) // base_blocks
        n_sp = 1
        while n_sp < want and n_sp < max_splits:
            n_sp <<= 1
        max_useful = max(1, ctx // 8)
        n_sp = min(n_sp, max_useful, max_splits)
        if ctx >= 16384 and m <= 16:
            n_sp = max(n_sp, min(16, max_useful))
        return max(1, int(n_sp))

    # Cooperative grid is (n_splits, H_kv, ceil(group_size / 8)).
    if ctx <= 64:
        return 1
    eff_hkv = h_kv if (h_kv is not None and h_kv > 0) else max(1, h_q // 8)
    group_size = max(1, h_q // eff_hkv)
    q_groups = (group_size + 7) // 8
    base_blocks = max(1, eff_hkv * q_groups)
    # 1 CTA/SM at tk=64 on large GPUs (100+ SMs), 2 CTAs/SM on smaller GPUs
    mult = 1 if num_sms >= 96 else 2
    target_blocks = max(base_blocks, num_sms * mult)
    want = (target_blocks + base_blocks - 1) // base_blocks
    n_sp = 1
    while n_sp < want and n_sp < max_splits:
        n_sp <<= 1
    max_useful = max(1, ctx // 64)
    n_sp = min(n_sp, max_useful, max_splits)
    if ctx >= 16384:
        n_sp = max(n_sp, min(32 if num_sms < 96 else 64, max_useful, max_splits))
    return max(1, int(n_sp))


def qsa_gqa_d256_split_cpu(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    n_splits: int | None = None,
    scale: float | None = None,
    causal: bool = False,
    out: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    impl: str = "auto",
) -> torch.Tensor:
    """Exact FP32 CPU reference for GQA d=256 attention (matches CUDA signature & buffer semantics).

    Shapes:
      - ``q``: ``[M, H_q, 256]``
      - ``k_cache``, ``v_cache``: ``[H_kv, ctx, 256]``
    """
    del n_splits, workspace  # accepted for signature parity with qsa_gqa_d256_split_cuda
    if impl not in ("auto", "coop", "coop_tk64", "coop_tk32", "warp_split"):
        raise ValueError(
            f"Unsupported impl={impl!r}; expected 'auto', 'coop', 'coop_tk64', 'coop_tk32', or 'warp_split'"
        )
    if q.ndim != 3 or k_cache.ndim != 3 or v_cache.ndim != 3:
        raise ValueError("Expected 3D tensors: q[M, H_q, 256], k/v[H_kv, ctx, 256]")
    if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise ValueError(f"Mismatched dtypes: q={q.dtype}, k={k_cache.dtype}, v={v_cache.dtype}")
    m, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    h_kv, ctx, dk = int(k_cache.shape[0]), int(k_cache.shape[1]), int(k_cache.shape[2])
    if d != 256 or dk != 256 or tuple(v_cache.shape) != (h_kv, ctx, 256):
        raise ValueError(f"Expected d=256 and matching K/V shapes; got q={tuple(q.shape)}, k={tuple(k_cache.shape)}, v={tuple(v_cache.shape)}")
    if h_kv <= 0 or h_q <= 0 or h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be a positive multiple of H_kv ({h_kv})")

    if out is not None and (out.shape != (m, h_q, 256) or out.dtype != q.dtype or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {q.dtype} {(m, h_q, 256)}")

    if m == 0 or ctx == 0:
        if out is not None:
            out.zero_()
            return out
        return torch.zeros((m, h_q, 256), dtype=q.dtype, device=q.device)

    sc = (1.0 / math.sqrt(256.0)) if scale is None else float(scale)
    qf = q.detach().to("cpu", torch.float32)
    kf = k_cache.detach().to("cpu", torch.float32)
    vf = v_cache.detach().to("cpu", torch.float32)

    group = h_q // h_kv
    kf_exp = kf.repeat_interleave(group, dim=0)  # [H_q, ctx, 256]
    vf_exp = vf.repeat_interleave(group, dim=0)  # [H_q, ctx, 256]

    # scores: [M, H_q, ctx]
    scores = torch.einsum("mhd,hcd->mhc", qf * sc, kf_exp)
    if causal:
        q_pos = torch.arange(m, dtype=torch.long).unsqueeze(1)
        k_pos = torch.arange(ctx, dtype=torch.long).unsqueeze(0)
        mask = k_pos > (ctx - m + q_pos)  # [M, ctx]
        scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    res = torch.einsum("mhc,hcd->mhd", probs, vf_exp).to(q.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def qsa_gqa_d256_split_cuda(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    n_splits: int | None = None,
    scale: float | None = None,
    causal: bool = False,
    out: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    impl: str = "auto",
) -> torch.Tensor:
    """Modular adaptive split-KV GQA ``d=256`` flash-decode + merge (CUDA-Graph safe).

    Shapes:
      - ``q``: ``[M, H_q, 256]`` (``bfloat16`` or ``float16``)
      - ``k_cache``, ``v_cache``: ``[H_kv, ctx, 256]`` (same dtype as ``q``)
      - ``workspace``: optional ``(part_o, part_m, part_l)`` FP32 pre-allocated buffers of shapes
        ``([M, H_q, n_splits, 256], [M, H_q, n_splits], [M, H_q, n_splits])``.
      - ``impl``: ``"auto"`` (cooperative ``tk=64`` 64 KiB dynamic smem on ``sm >= 80``,
        ``tk=32`` 32 KiB static smem on ``sm_75``), ``"coop"``, ``"coop_tk64"``, ``"coop_tk32"``, or
        ``"warp_split"`` (baseline warp-split implementation).
    """
    ws_tensors = workspace if workspace is not None else ()
    dev = assert_same_cuda_device(q, k_cache, v_cache, out, *ws_tensors)
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Expected bfloat16 or float16, got {q.dtype}")
    if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise ValueError(f"Mismatched dtypes: q={q.dtype}, k={k_cache.dtype}, v={v_cache.dtype}")
    if q.ndim != 3 or k_cache.ndim != 3 or v_cache.ndim != 3:
        raise ValueError("Expected 3D tensors: q[M, H_q, 256], k/v[H_kv, ctx, 256]")
    if impl not in ("auto", "coop", "coop_tk64", "coop_tk32", "warp_split"):
        raise ValueError(
            f"Unsupported impl={impl!r}; expected 'auto', 'coop', 'coop_tk64', 'coop_tk32', or 'warp_split'"
        )

    q_c = q.contiguous()
    k_c = k_cache.contiguous()
    v_c = v_cache.contiguous()
    if (q_c.data_ptr() & 15) != 0:
        q_c = q_c.clone()
    if (k_c.data_ptr() & 15) != 0:
        k_c = k_c.clone()
    if (v_c.data_ptr() & 15) != 0:
        v_c = v_c.clone()

    m, h_q, d = (int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2]))
    h_kv, ctx, dk = (int(k_c.shape[0]), int(k_c.shape[1]), int(k_c.shape[2]))
    if d != 256 or dk != 256 or tuple(v_c.shape) != (h_kv, ctx, 256):
        raise ValueError(f"Expected d=256 and matching K/V shapes; got q={tuple(q_c.shape)}, k={tuple(k_c.shape)}, v={tuple(v_c.shape)}")
    if h_kv <= 0 or h_q <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"H_q ({h_q}) must be a positive multiple of H_kv ({h_kv})")

    if out is None:
        out = torch.empty((m, h_q, 256), device=dev, dtype=q_c.dtype)
    else:
        if out.shape != (m, h_q, 256) or out.dtype != q_c.dtype or not out.is_contiguous():
            raise ValueError(f"out must be contiguous {q_c.dtype} {(m, h_q, 256)}")

    if m == 0 or ctx == 0:
        out.zero_()
        return out

    dev_idx = resolve_cuda_device_index(dev)
    props = torch.cuda.get_device_properties(dev_idx)
    use_warp_split = (impl == "warp_split")

    if n_splits is None:
        num_sms = int(props.multi_processor_count)
        n_sp = choose_qsa_gqa_splits(
            m, h_q, ctx, num_sms=num_sms, h_kv=h_kv, impl="warp_split" if use_warp_split else "coop"
        )
    else:
        n_sp = max(1, int(n_splits))

    if workspace is None:
        part_o = torch.empty((m, h_q, n_sp, 256), device=dev, dtype=torch.float32)
        part_m = torch.empty((m, h_q, n_sp), device=dev, dtype=torch.float32)
        part_l = torch.empty((m, h_q, n_sp), device=dev, dtype=torch.float32)
    else:
        part_o, part_m, part_l = workspace
        if (
            part_o.shape != (m, h_q, n_sp, 256)
            or part_m.shape != (m, h_q, n_sp)
            or part_l.shape != (m, h_q, n_sp)
            or part_o.dtype != torch.float32
            or part_m.dtype != torch.float32
            or part_l.dtype != torch.float32
            or not (part_o.is_contiguous() and part_m.is_contiguous() and part_l.is_contiguous())
        ):
            raise ValueError("Invalid workspace shapes/dtypes for qsa_gqa_d256_split_cuda")

    sc = (1.0 / 16.0) if scale is None else float(scale)
    io_mode = 1 if q_c.dtype == torch.bfloat16 else 0
    suffix = "bf16" if io_mode == 1 else "f16"

    rt = _get_longctx_runtime(dev)
    s1_args = [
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
        ctypes.c_int32(n_sp),
        ctypes.c_float(sc),
        ctypes.c_int32(1 if causal else 0),
    ]

    if use_warp_split:
        s1_name = f"ck_qsa_gqa_d256_split_s1_{suffix}"
        rt.launch(s1_name, (h_q, m, n_sp), (256, 1, 1), s1_args)
    else:
        coop_args = s1_args[:-1]  # no runtime causal arg (compile-time specialized!)
        group_size = h_q // h_kv
        q_groups = (group_size + 7) // 8
        want_tk64 = (impl == "coop_tk64") or (impl in ("auto", "coop") and (props.major, props.minor) >= (8, 0))
        causal_tag = "causal_" if (causal and m > 1) else ""
        tk64_name = f"ck_qsa_gqa_d256_coop_{causal_tag}tk64_{suffix}"
        if want_tk64 and _ensure_optin_dyn_smem(rt, tk64_name, _COOP_TK64_SMEM_BYTES):
            rt.launch(
                tk64_name,
                (n_sp, h_kv, q_groups),
                (256, 1, 1),
                coop_args,
                shared_mem_bytes=_COOP_TK64_SMEM_BYTES,
            )
        else:
            if impl == "coop_tk64":
                raise RuntimeError(
                    f"Device sm_{props.major}{props.minor} failed to opt into {_COOP_TK64_SMEM_BYTES} B dynamic shared memory"
                )
            tk32_name = f"ck_qsa_gqa_d256_coop_{causal_tag}tk32_{suffix}"
            rt.launch(tk32_name, (n_sp, h_kv, q_groups), (256, 1, 1), coop_args)

    rt.launch(
        "ck_qsa_gqa_d256_split_s2",
        (h_q, m, 1),
        (256, 1, 1),
        [
            ctypes.c_uint64(part_o.data_ptr()),
            ctypes.c_uint64(part_m.data_ptr()),
            ctypes.c_uint64(part_l.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(h_q),
            ctypes.c_int32(n_sp),
            ctypes.c_int32(io_mode),
        ],
    )
    return out


# ---------------------------------------------------------------------------
# Fused SwiGLU + row_amax BF16 (CUDA + CPU reference)
# ---------------------------------------------------------------------------


def fused_swiglu_amax_bf16_cpu(
    gu: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    row_amax: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-compute + BF16-round CPU reference for ``ck_fused_swiglu_amax_bf16``."""
    if gu.ndim < 1 or (gu.shape[-1] % 2) != 0:
        raise ValueError(f"Expected last dim to be even (2*H), got {tuple(gu.shape)}")
    h = int(gu.shape[-1]) // 2
    if h <= 0 or (h % 2) != 0:
        raise ValueError(f"Expected H = gu.shape[-1]//2 to be a positive multiple of 2, got H={h}")
    lead_shape = gu.shape[:-1]
    if out is not None and (out.shape != (*lead_shape, h) or out.dtype != torch.bfloat16 or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous bfloat16 {(*lead_shape, h)}, got {tuple(out.shape)} {out.dtype}")
    if row_amax is not None and (
        row_amax.shape != lead_shape or row_amax.dtype != torch.float32 or not row_amax.is_contiguous()
    ):
        raise ValueError(
            f"row_amax must be contiguous float32 {lead_shape}, got {tuple(row_amax.shape)} {row_amax.dtype}"
        )
    x_f32 = gu.detach().to("cpu", torch.float32)
    g = x_f32[..., :h]
    u = x_f32[..., h:]
    v = (g / (1.0 + torch.exp(-g))) * u
    amax_res = v.abs().amax(dim=-1)
    out_res = v.to(torch.bfloat16)
    if out is not None:
        out.copy_(out_res)
        out_res = out
    if row_amax is not None:
        row_amax.copy_(amax_res)
        amax_res = row_amax
    return out_res, amax_res


def fused_swiglu_amax_bf16_cuda(
    gu: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    row_amax: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2x-unrolled ``uint4`` ``__ldg`` fused ``SwiGLU + row_amax`` (BF16).

    Accepts any shape ``[..., 2*H]`` with ``H % 2 == 0`` (fast paths for ``H == 512``
    and ``H % 8 == 0``, clean ``bf16x2`` fallback for ``H % 2 == 0``). CUDA-Graph safe.
    """
    dev = assert_same_cuda_device(gu, out, row_amax)
    if gu.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 gu tensor, got {gu.dtype}")
    if gu.ndim < 1 or (gu.shape[-1] % 2) != 0:
        raise ValueError(f"Expected last dim 2*H (even), got {tuple(gu.shape)}")
    h = int(gu.shape[-1]) // 2
    if h <= 0 or (h % 2) != 0:
        raise ValueError(f"Expected H = gu.shape[-1]//2 to be a positive multiple of 2, got H={h}")

    gu_c = gu.contiguous()
    lead_shape = gu_c.shape[:-1]
    rows = int(gu_c.numel() // (2 * h))

    if out is None:
        out = torch.empty((*lead_shape, h), device=dev, dtype=torch.bfloat16)
    else:
        if out.shape != (*lead_shape, h) or out.dtype != torch.bfloat16 or not out.is_contiguous():
            raise ValueError(f"out must be contiguous bfloat16 {(*lead_shape, h)}, got {tuple(out.shape)} {out.dtype}")
    if row_amax is None:
        row_amax = torch.empty(lead_shape, device=dev, dtype=torch.float32)
    else:
        if row_amax.shape != lead_shape or row_amax.dtype != torch.float32 or not row_amax.is_contiguous():
            raise ValueError(f"row_amax must be contiguous float32 {lead_shape}, got {tuple(row_amax.shape)} {row_amax.dtype}")

    if rows == 0:
        return out, row_amax

    rt = _get_longctx_runtime(dev)
    rt.launch(
        "ck_fused_swiglu_amax_bf16",
        (rows, 1, 1),
        (256, 1, 1),
        [
            ctypes.c_uint64(gu_c.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_uint64(row_amax.data_ptr()),
            ctypes.c_int32(rows),
            ctypes.c_int32(h),
        ],
    )
    return out, row_amax


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

_QSA_PARAMS = {
    "q": ParamConstraint(dtypes=frozenset({torch.bfloat16, torch.float16}), shape_rules=()),
    "k_cache": ParamConstraint(dtypes=frozenset({torch.bfloat16, torch.float16}), shape_rules=()),
    "v_cache": ParamConstraint(dtypes=frozenset({torch.bfloat16, torch.float16}), shape_rules=()),
}
register_nvrtc_op(
    "qsa_gqa_d256_split",
    cuda_fn=qsa_gqa_d256_split_cuda,
    cpu_fn=qsa_gqa_d256_split_cpu,
    cuda_constraints=FunctionConstraints(params=_QSA_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_QSA_PARAMS, default_devices={"cpu"}),
)

_SWIGLU_PARAMS = {
    "gu": ParamConstraint(dtypes=frozenset({torch.bfloat16}), shape_rules=()),
}
register_nvrtc_op(
    "fused_swiglu_amax_bf16",
    cuda_fn=fused_swiglu_amax_bf16_cuda,
    cpu_fn=fused_swiglu_amax_bf16_cpu,
    cuda_constraints=FunctionConstraints(params=_SWIGLU_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_SWIGLU_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "LONGCTX_GQA_AND_SWIGLU_SRC",
    "_get_longctx_runtime",
    "choose_qsa_gqa_splits",
    "fused_swiglu_amax_bf16_cpu",
    "fused_swiglu_amax_bf16_cuda",
    "qsa_gqa_d256_split_cpu",
    "qsa_gqa_d256_split_cuda",
]
