# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Device-resident 256-expert top-8 MoE routing and compaction NVRTC kernels.

Header-free NVRTC module (``0 B`` register spills and ``0 B`` stack frame across
``sm_75``, ``sm_86``, ``sm_89``, and ``sm_120``, zero ``__expf``, zero PDL,
CUDA-Graph capture safe):

- **Device-Resident Top-8 Dynamic Routing & Compaction**
  (``device_route_compact_256``):
  Zero-host-sync device-side top-8 router softmax + 256-slot histogram +
  deterministic slot compaction into ``(topk_weights, expert_offsets,
  expert_ids, gather_tok_idx, tok_row_idx)``. Supports single-tier routing
  (``n_w4 = 256, cap_st = 0``) as well as partitioned two-tier routing
  (``0 <= n_w4 <= 256``), with a single-CTA path for ``M <= 64`` decode and a
  3-stage parallel histogram/scan/scatter path for ``M > 64`` prefill.
"""
from __future__ import annotations

import contextlib
import ctypes

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    get_nvrtc_module,
    resolve_cuda_device_index,
)

DEVICE_ROUTING_SRC = r"""
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ void ck_route_softmax_row(
    const float* __restrict__ topk_vals,
    float*       __restrict__ topk_weights,
    int m
) {
    float v[8];
    int any_nan = 0;
    int pos_inf_cnt = 0;
    float mx = -__int_as_float(0x7f800000);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float x = __ldg(topk_vals + (int64_t)m * 8LL + k);
        v[k] = x;
        if (isnan(x)) {
            any_nan = 1;
        } else {
            if (x > mx) mx = x;
            if (!isfinite(x) && x > 0.0f) pos_inf_cnt++;
        }
    }
    if (any_nan) {
        float qnan = __uint_as_float(0x7FC00000u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) topk_weights[(int64_t)m * 8LL + k] = qnan;
    } else if (pos_inf_cnt > 0) {
        float w_inf = 1.0f / (float)pos_inf_cnt;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            topk_weights[(int64_t)m * 8LL + k] = (!isfinite(v[k]) && v[k] > 0.0f) ? w_inf : 0.0f;
        }
    } else if (!isfinite(mx)) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) topk_weights[(int64_t)m * 8LL + k] = 0.125f;
    } else {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float e = (v[k] == mx) ? 1.0f : expf(v[k] - mx);
            v[k] = e;
            sum += e;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            topk_weights[(int64_t)m * 8LL + k] = (sum > 0.0f) ? (v[k] / sum) : 0.125f;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) ck_device_route_compact_256(
    const float*   __restrict__ topk_vals,      // [M, 8] FP32
    const int32_t* __restrict__ topk_idx,       // [M, 8] INT32 (global expert ID 0..255)
    const int32_t* __restrict__ tier_slot,      // [256] INT32 (0..n_w4-1 primary, n_w4..255 secondary)
    float*         __restrict__ topk_weights,   // [M, 8] FP32 normalized softmax weights
    int32_t*       __restrict__ expert_offsets, // [cap_w4 + cap_st + 1]
    int32_t*       __restrict__ expert_ids,     // [cap_w4 + cap_st] partition-local IDs
    int32_t*       __restrict__ gather_tok_idx, // [M * 8]
    int32_t*       __restrict__ tok_row_idx,    // [M, 8]
    int M, int n_w4, int cap_w4, int cap_st
) {
    const int tid = (int)threadIdx.x;
    __shared__ int32_t sm_cnt[256];
    __shared__ int32_t sm_off[256];

    sm_cnt[tid] = 0;
    sm_off[tid] = -1;
    __syncthreads();

    // 1. Exact per-token softmax normalization over top-8 router logits (NaN / Inf safe)
    for (int m = tid; m < M; m += 256) {
        ck_route_softmax_row(topk_vals, topk_weights, m);
    }

    // 2. Shared-memory histogram over slot order [0..255] + deterministic gather init
    const int T = M * 8;
    for (int i = tid; i < T; i += 256) {
        gather_tok_idx[i] = 0;
        int e = __ldg(topk_idx + i);
        if (e >= 0 && e < 256) {
            int sl = __ldg(tier_slot + e);
            if (sl >= 0 && sl < 256) {
                atomicAdd(&sm_cnt[sl], 1);
            }
        }
    }
    __syncthreads();

    // 3. Deterministic compaction + prefix sums + token-ordered scatter indices
    if (tid == 0) {
        int w4_b = 0;
        int row_acc = 0;
        for (int sl = 0; sl < n_w4; ++sl) {
            int c = sm_cnt[sl];
            if (c > 0 && w4_b < cap_w4) {
                expert_offsets[w4_b] = row_acc;
                expert_ids[w4_b] = sl;
                sm_off[sl] = row_acc;
                row_acc += c;
                w4_b++;
            }
        }
        for (int b = w4_b; b < cap_w4; ++b) {
            expert_offsets[b] = row_acc;
            expert_ids[b] = 0;
        }
        int st_b = 0;
        for (int sl = n_w4; sl < 256; ++sl) {
            int c = sm_cnt[sl];
            if (c > 0 && st_b < cap_st) {
                expert_offsets[cap_w4 + st_b] = row_acc;
                expert_ids[cap_w4 + st_b] = sl - n_w4;
                sm_off[sl] = row_acc;
                row_acc += c;
                st_b++;
            }
        }
        for (int b = st_b; b < cap_st; ++b) {
            expert_offsets[cap_w4 + b] = row_acc;
            expert_ids[cap_w4 + b] = 0;
        }
        expert_offsets[cap_w4 + cap_st] = row_acc;

        for (int i = 0; i < T; ++i) {
            int m = i >> 3;
            int e = __ldg(topk_idx + i);
            int sl = (e >= 0 && e < 256) ? __ldg(tier_slot + e) : -1;
            int r = (sl >= 0 && sl < 256) ? sm_off[sl] : -1;
            if (r >= 0) {
                sm_off[sl] = r + 1;
                gather_tok_idx[r] = m;
                tok_row_idx[i] = r;
            } else {
                tok_row_idx[i] = -1;
            }
        }
    }
}

// Stage 1 (M > 64 prefill): Parallel softmax + per-block 256-slot histogram + gather zero-init
extern "C" __global__ void __launch_bounds__(256, 2) ck_route_prefill_softmax_hist_256(
    const float*   __restrict__ topk_vals,      // [M, 8]
    const int32_t* __restrict__ topk_idx,       // [M, 8]
    const int32_t* __restrict__ tier_slot,      // [256]
    float*         __restrict__ topk_weights,   // [M, 8]
    int32_t*       __restrict__ gather_tok_idx, // [M * 8]
    int32_t*       __restrict__ block_hist,     // [num_blocks, 256]
    int M, int m_per_blk
) {
    const int blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int m0 = blk * m_per_blk;
    const int m1 = (m0 + m_per_blk < M) ? (m0 + m_per_blk) : M;

    __shared__ int32_t sm_cnt[256];
    sm_cnt[tid] = 0;
    __syncthreads();

    for (int m = m0 + tid; m < m1; m += 256) {
        ck_route_softmax_row(topk_vals, topk_weights, m);
    }

    const int i0 = m0 * 8;
    const int i1 = m1 * 8;
    for (int i = i0 + tid; i < i1; i += 256) {
        gather_tok_idx[i] = 0;
        int e = __ldg(topk_idx + i);
        if (e >= 0 && e < 256) {
            int sl = __ldg(tier_slot + e);
            if (sl >= 0 && sl < 256) {
                atomicAdd(&sm_cnt[sl], 1);
            }
        }
    }
    __syncthreads();
    block_hist[(int64_t)blk * 256LL + tid] = sm_cnt[tid];
}

// Stage 2 (M > 64 prefill): Parallel 256-slot exclusive block scan + compaction
extern "C" __global__ void __launch_bounds__(256, 1) ck_route_prefill_scan_compact_256(
    int32_t* __restrict__ block_hist,     // [num_blocks, 256] in: counts, out: exclusive per-block offsets
    int32_t* __restrict__ slot_base,      // [256] out: base row per slot (-1 if inactive)
    int32_t* __restrict__ expert_offsets, // [cap_w4 + cap_st + 1]
    int32_t* __restrict__ expert_ids,     // [cap_w4 + cap_st]
    int num_blocks, int n_w4, int cap_w4, int cap_st
) {
    const int sl = (int)threadIdx.x;
    __shared__ int32_t sm_cnt[256];

    int running = 0;
    for (int b = 0; b < num_blocks; ++b) {
        int64_t idx = (int64_t)b * 256LL + sl;
        int c = block_hist[idx];
        block_hist[idx] = running;
        running += c;
    }
    sm_cnt[sl] = running;
    slot_base[sl] = -1;
    __syncthreads();

    if (sl == 0) {
        int w4_b = 0;
        int row_acc = 0;
        for (int s = 0; s < n_w4; ++s) {
            int c = sm_cnt[s];
            if (c > 0 && w4_b < cap_w4) {
                expert_offsets[w4_b] = row_acc;
                expert_ids[w4_b] = s;
                slot_base[s] = row_acc;
                row_acc += c;
                w4_b++;
            }
        }
        for (int b = w4_b; b < cap_w4; ++b) {
            expert_offsets[b] = row_acc;
            expert_ids[b] = 0;
        }
        int st_b = 0;
        for (int s = n_w4; s < 256; ++s) {
            int c = sm_cnt[s];
            if (c > 0 && st_b < cap_st) {
                expert_offsets[cap_w4 + st_b] = row_acc;
                expert_ids[cap_w4 + st_b] = s - n_w4;
                slot_base[s] = row_acc;
                row_acc += c;
                st_b++;
            }
        }
        for (int b = st_b; b < cap_st; ++b) {
            expert_offsets[cap_w4 + b] = row_acc;
            expert_ids[cap_w4 + b] = 0;
        }
        expert_offsets[cap_w4 + cap_st] = row_acc;
    }
}

// Stage 3 (M > 64 prefill): Parallel per-block deterministic warp-stable scatter
extern "C" __global__ void __launch_bounds__(256, 2) ck_route_prefill_scatter_256(
    const int32_t* __restrict__ topk_idx,       // [M, 8]
    const int32_t* __restrict__ tier_slot,      // [256]
    const int32_t* __restrict__ block_hist,     // [num_blocks, 256] exclusive offsets
    const int32_t* __restrict__ slot_base,      // [256]
    int32_t*       __restrict__ gather_tok_idx, // [M * 8]
    int32_t*       __restrict__ tok_row_idx,    // [M, 8]
    int M, int m_per_blk
) {
    const int blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int m0 = blk * m_per_blk;
    const int m1 = (m0 + m_per_blk < M) ? (m0 + m_per_blk) : M;

    __shared__ int32_t sm_off[256];
    int sb = __ldg(slot_base + tid);
    sm_off[tid] = (sb >= 0) ? (sb + __ldg(block_hist + (int64_t)blk * 256LL + tid)) : -1;
    __syncthreads();

    if (tid < 32 && m0 < m1) {
        const int lane = tid;
        const uint32_t lt_mask = (1u << lane) - 1u;
        const int i0 = m0 * 8;
        const int i1 = m1 * 8;
        for (int base = i0; base < i1; base += 32) {
            const int i = base + lane;
            const bool active = (i < i1);
            int sl = -1;
            if (active) {
                int e = __ldg(topk_idx + i);
                if (e >= 0 && e < 256) {
                    int cand = __ldg(tier_slot + e);
                    if (cand >= 0 && cand < 256 && sm_off[cand] >= 0) {
                        sl = cand;
                    }
                }
            }
            uint32_t eq_mask = __match_any_sync(0xFFFFFFFFu, sl);
            int base_r = (active && sl >= 0) ? sm_off[sl] : -1;
            __syncwarp(0xFFFFFFFFu);
            if (active) {
                if (sl >= 0) {
                    int rank = __popc(eq_mask & lt_mask);
                    int r = base_r + rank;
                    gather_tok_idx[r] = i >> 3;
                    tok_row_idx[i] = r;
                    int leader = __ffs(eq_mask) - 1;
                    if (lane == leader) {
                        sm_off[sl] = base_r + __popc(eq_mask);
                    }
                } else {
                    tok_row_idx[i] = -1;
                }
            }
            __syncwarp(0xFFFFFFFFu);
        }
    }
}

// =========================================================================
// Fused Top-8 + Softmax + Tier Compaction directly from [M, 256] logits
// Supports FP16 (mode=0), BF16 (mode=1), FP32 (mode=2). 0 B register spills.
// =========================================================================
static __device__ __forceinline__ float ck_route_load_logit(const void* ptr, int64_t idx, int mode) {
    if (mode == 0) {
        uint16_t h = __ldg(reinterpret_cast<const uint16_t*>(ptr) + idx);
        float out;
        asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
        return out;
    }
    if (mode == 1) {
        uint16_t h = __ldg(reinterpret_cast<const uint16_t*>(ptr) + idx);
        return __uint_as_float(((uint32_t)h) << 16);
    }
    return __ldg(reinterpret_cast<const float*>(ptr) + idx);
}

static __device__ __forceinline__ bool ck_route_better(
    float va, int ia, int aa, float vb, int ib, int ab
) {
    if (aa != ab) return aa > ab;
    if (!aa) return false;
    const bool na = isnan(va);
    const bool nb = isnan(vb);
    if (na != nb) return na;
    if (na) return ia < ib;
    if (va != vb) return va > vb;
    return ia < ib;
}

extern "C" __global__ void __launch_bounds__(256, 2) ck_device_topk8_256(
    const void* __restrict__ logits,     // [M, 256] fp16/bf16/fp32
    float*      __restrict__ topk_vals,  // [M, 8] fp32
    int32_t*    __restrict__ topk_idx,   // [M, 8] int32
    int M, int in_mode
) {
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_wv[8];
    __shared__ int32_t sm_wi[8];
    __shared__ int32_t sm_wa[8];
    __shared__ int32_t sm_pick;

    float my_v = ck_route_load_logit(logits, (int64_t)m * 256LL + tid, in_mode);
    int my_act = 1;

    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        float bv = my_v;
        int bi = tid;
        int ba = my_act;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            int oa = __shfl_xor_sync(0xFFFFFFFFu, ba, off);
            if (ck_route_better(ov, oi, oa, bv, bi, ba)) {
                bv = ov; bi = oi; ba = oa;
            }
        }
        if (lane == 0) {
            sm_wv[wid] = bv;
            sm_wi[wid] = bi;
            sm_wa[wid] = ba;
        }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? sm_wv[lane] : 0.0f;
            int wi = (lane < 8) ? sm_wi[lane] : 256;
            int wa = (lane < 8) ? sm_wa[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                int oa = __shfl_xor_sync(0xFFFFFFFFu, wa, off);
                if (ck_route_better(ov, oi, oa, wv, wi, wa)) {
                    wv = ov; wi = oi; wa = oa;
                }
            }
            if (lane == 0) {
                topk_vals[(int64_t)m * 8LL + k] = wv;
                topk_idx[(int64_t)m * 8LL + k] = wi;
                sm_pick = wi;
            }
        }
        __syncthreads();
        if (tid == sm_pick) {
            my_act = 0;
        }
    }
}

static __device__ __forceinline__ uint64_t ck_route_f32_key(float v, int idx) {
    uint32_t u = __float_as_uint(v);
    uint32_t ord;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        ord = 0xFFFFFFFFu;
    } else if ((u & 0x7FFFFFFFu) == 0u) {
        ord = 0x80000000u;
    } else {
        ord = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    }
    return ((uint64_t)ord << 32) | (uint64_t)(uint32_t)(256 - idx);
}

static __device__ __forceinline__ float ck_route_key_to_f32(uint64_t key) {
    uint32_t ord = (uint32_t)(key >> 32);
    if (ord == 0xFFFFFFFFu) return __uint_as_float(0x7FC00000u);
    uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : (~ord);
    return __uint_as_float(u);
}

static __device__ __forceinline__ uint32_t ck_route_bf16_key32(uint16_t raw, int idx) {
    uint32_t u = (uint32_t)raw;
    uint32_t ord;
    if ((u & 0x7FFFu) > 0x7F80u) {
        ord = 0xFFFFu;
    } else if ((u & 0x7FFFu) == 0u) {
        ord = 0x8000u;
    } else {
        ord = ((u & 0x8000u) != 0u) ? (~u & 0xFFFFu) : (u ^ 0x8000u);
    }
    return (ord << 16) | (uint32_t)(256 - idx);
}

static __device__ __forceinline__ float ck_route_key32_to_f32(uint32_t key) {
    uint32_t ord = key >> 16;
    if (ord == 0xFFFFu) return __uint_as_float(0x7FC00000u);
    uint32_t u = ((ord & 0x8000u) != 0u) ? (ord ^ 0x8000u) : (~ord & 0xFFFFu);
    return __uint_as_float(u << 16);
}

// Dedicated M=1 BF16 fast path using 32-bit packed keys (~36 regs vs 60 regs, 0 B spills).
extern "C" __global__ void __launch_bounds__(32, 1) ck_device_route_topk8_compact_256_m1_bf16(
    const uint16_t* __restrict__ logits,        // [1, 256] bf16
    const int32_t*  __restrict__ tier_slot,     // [256] int32
    float*          __restrict__ topk_weights,  // [1, 8] fp32
    int32_t*        __restrict__ expert_offsets,// [cap_w4 + cap_st + 1]
    int32_t*        __restrict__ expert_ids,    // [cap_w4 + cap_st]
    int32_t*        __restrict__ gather_tok_idx,// [8]
    int32_t*        __restrict__ tok_row_idx,   // [1, 8]
    int n_w4, int cap_w4, int cap_st
) {
    const int lane = (int)threadIdx.x;
    const int base = lane << 3;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(logits) + lane);
    uint32_t k0 = ck_route_bf16_key32((uint16_t)(raw.x & 0xFFFFu), base + 0);
    uint32_t k1 = ck_route_bf16_key32((uint16_t)(raw.x >> 16),     base + 1);
    uint32_t k2 = ck_route_bf16_key32((uint16_t)(raw.y & 0xFFFFu), base + 2);
    uint32_t k3 = ck_route_bf16_key32((uint16_t)(raw.y >> 16),     base + 3);
    uint32_t k4 = ck_route_bf16_key32((uint16_t)(raw.z & 0xFFFFu), base + 4);
    uint32_t k5 = ck_route_bf16_key32((uint16_t)(raw.z >> 16),     base + 5);
    uint32_t k6 = ck_route_bf16_key32((uint16_t)(raw.w & 0xFFFFu), base + 6);
    uint32_t k7 = ck_route_bf16_key32((uint16_t)(raw.w >> 16),     base + 7);

    float my_topv = 0.0f;
    int my_tope = -1;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        uint32_t m01 = (k0 > k1) ? k0 : k1;
        uint32_t m23 = (k2 > k3) ? k2 : k3;
        uint32_t m45 = (k4 > k5) ? k4 : k5;
        uint32_t m67 = (k6 > k7) ? k6 : k7;
        uint32_t m03 = (m01 > m23) ? m01 : m23;
        uint32_t m47 = (m45 > m67) ? m45 : m67;
        uint32_t best = (m03 > m47) ? m03 : m47;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            if (o > best) best = o;
        }
        const int win_idx = 256 - (int)(best & 0xFFFFu);
        if (k0 == best) k0 = 0u;
        if (k1 == best) k1 = 0u;
        if (k2 == best) k2 = 0u;
        if (k3 == best) k3 = 0u;
        if (k4 == best) k4 = 0u;
        if (k5 == best) k5 = 0u;
        if (k6 == best) k6 = 0u;
        if (k7 == best) k7 = 0u;
        if (lane == step) {
            my_topv = ck_route_key32_to_f32(best);
            my_tope = win_idx;
        }
    }

    const int is_nan = (lane < 8 && isnan(my_topv)) ? 1 : 0;
    const int is_pinf = (lane < 8 && !isnan(my_topv) && !isfinite(my_topv) && my_topv > 0.0f) ? 1 : 0;
    const uint32_t nan_mask = __ballot_sync(0xFFFFFFFFu, is_nan) & 0xFFu;
    const uint32_t pinf_mask = __ballot_sync(0xFFFFFFFFu, is_pinf) & 0xFFu;
    float mx = (lane < 8 && !is_nan) ? my_topv : -3.402823466e+38f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (ov > mx) mx = ov;
    }
    if (lane < 8) {
        if (nan_mask != 0u) {
            topk_weights[lane] = __uint_as_float(0x7FC00000u);
        } else if (pinf_mask != 0u) {
            const float w_inf = 1.0f / (float)__popc(pinf_mask);
            topk_weights[lane] = is_pinf ? w_inf : 0.0f;
        } else if (!isfinite(mx)) {
            topk_weights[lane] = 0.125f;
        } else {
            float ex = (my_topv == mx) ? 1.0f : expf(my_topv - mx);
            float sum = ex;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xFFu, sum, off);
            }
            topk_weights[lane] = (sum > 0.0f) ? (ex / sum) : 0.125f;
        }
        gather_tok_idx[lane] = 0;
    }

    int sl = -1;
    if (lane < 8 && my_tope >= 0 && my_tope < 256) {
        int cand = __ldg(tier_slot + my_tope);
        if (cand >= 0 && cand < 256) sl = cand;
    }
    int rank = 0;
    int dup = 0;
    const int my_valid = (lane < 8 && sl >= 0) ? 1 : 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int osl = __shfl_sync(0xFFFFFFFFu, sl, j);
        if (my_valid && osl >= 0) {
            if (osl < sl) rank++;
            else if (osl == sl && j < lane) dup = 1;
        }
    }
    int my_row = (my_valid && !dup) ? rank : -1;
    if (lane < 8) tok_row_idx[lane] = my_row;

    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, my_row >= 0);
    const int tot = __popc(valid_mask);
    const int is_w4 = (my_row >= 0 && sl < n_w4) ? 1 : 0;
    const int n_act_w4 = __popc(__ballot_sync(0xFFFFFFFFu, is_w4));
    const int n_act_st = tot - n_act_w4;
    if (my_row >= 0) {
        if (sl < n_w4) {
            if (my_row < cap_w4) {
                expert_offsets[my_row] = my_row;
                expert_ids[my_row] = sl;
            }
        } else {
            int st_idx = my_row - n_act_w4;
            if (st_idx < cap_st) {
                expert_offsets[cap_w4 + st_idx] = my_row;
                expert_ids[cap_w4 + st_idx] = sl - n_w4;
            }
        }
    }
    for (int b = n_act_w4 + lane; b < cap_w4; b += 32) {
        expert_offsets[b] = n_act_w4;
        expert_ids[b] = 0;
    }
    for (int b = n_act_st + lane; b < cap_st; b += 32) {
        expert_offsets[cap_w4 + b] = tot;
        expert_ids[cap_w4 + b] = 0;
    }
    if (lane == 0) {
        expert_offsets[cap_w4 + cap_st] = tot;
    }
}

extern "C" __global__ void __launch_bounds__(32, 1) ck_device_route_topk8_compact_256_m1(
    const void*    __restrict__ logits,         // [1, 256] fp16/bf16/fp32
    const int32_t* __restrict__ tier_slot,      // [256] int32
    float*         __restrict__ topk_weights,   // [1, 8] fp32
    int32_t*       __restrict__ expert_offsets, // [cap_w4 + cap_st + 1]
    int32_t*       __restrict__ expert_ids,     // [cap_w4 + cap_st]
    int32_t*       __restrict__ gather_tok_idx, // [8]
    int32_t*       __restrict__ tok_row_idx,    // [1, 8]
    int n_w4, int cap_w4, int cap_st, int in_mode
) {
    const int lane = (int)threadIdx.x;
    const int base = lane << 3;

    float my_topv = 0.0f;
    int my_tope = -1;

    if (in_mode == 1) {
        // Fast 32-bit packed BF16 key path (half the shfl/compare instructions of uint64_t).
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(logits) + lane);
        uint32_t k0 = ck_route_bf16_key32((uint16_t)(raw.x & 0xFFFFu), base + 0);
        uint32_t k1 = ck_route_bf16_key32((uint16_t)(raw.x >> 16),     base + 1);
        uint32_t k2 = ck_route_bf16_key32((uint16_t)(raw.y & 0xFFFFu), base + 2);
        uint32_t k3 = ck_route_bf16_key32((uint16_t)(raw.y >> 16),     base + 3);
        uint32_t k4 = ck_route_bf16_key32((uint16_t)(raw.z & 0xFFFFu), base + 4);
        uint32_t k5 = ck_route_bf16_key32((uint16_t)(raw.z >> 16),     base + 5);
        uint32_t k6 = ck_route_bf16_key32((uint16_t)(raw.w & 0xFFFFu), base + 6);
        uint32_t k7 = ck_route_bf16_key32((uint16_t)(raw.w >> 16),     base + 7);
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            uint32_t m01 = (k0 > k1) ? k0 : k1;
            uint32_t m23 = (k2 > k3) ? k2 : k3;
            uint32_t m45 = (k4 > k5) ? k4 : k5;
            uint32_t m67 = (k6 > k7) ? k6 : k7;
            uint32_t m03 = (m01 > m23) ? m01 : m23;
            uint32_t m47 = (m45 > m67) ? m45 : m67;
            uint32_t best = (m03 > m47) ? m03 : m47;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, best, off);
                if (o > best) best = o;
            }
            const int win_idx = 256 - (int)(best & 0xFFFFu);
            if (k0 == best) k0 = 0u;
            if (k1 == best) k1 = 0u;
            if (k2 == best) k2 = 0u;
            if (k3 == best) k3 = 0u;
            if (k4 == best) k4 = 0u;
            if (k5 == best) k5 = 0u;
            if (k6 == best) k6 = 0u;
            if (k7 == best) k7 = 0u;
            if (lane == step) {
                my_topv = ck_route_key32_to_f32(best);
                my_tope = win_idx;
            }
        }
    } else {
        float v0, v1, v2, v3, v4, v5, v6, v7;
        if (in_mode == 0) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(logits) + lane);
            uint16_t h0 = (uint16_t)(raw.x & 0xFFFFu), h1 = (uint16_t)(raw.x >> 16);
            uint16_t h2 = (uint16_t)(raw.y & 0xFFFFu), h3 = (uint16_t)(raw.y >> 16);
            uint16_t h4 = (uint16_t)(raw.z & 0xFFFFu), h5 = (uint16_t)(raw.z >> 16);
            uint16_t h6 = (uint16_t)(raw.w & 0xFFFFu), h7 = (uint16_t)(raw.w >> 16);
            asm("cvt.f32.f16 %0, %1;" : "=f"(v0) : "h"(h0));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v1) : "h"(h1));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v2) : "h"(h2));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v3) : "h"(h3));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v4) : "h"(h4));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v5) : "h"(h5));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v6) : "h"(h6));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v7) : "h"(h7));
        } else {
            const float4 fa = __ldg(reinterpret_cast<const float4*>(logits) + (lane << 1));
            const float4 fb = __ldg(reinterpret_cast<const float4*>(logits) + (lane << 1) + 1);
            v0 = fa.x; v1 = fa.y; v2 = fa.z; v3 = fa.w;
            v4 = fb.x; v5 = fb.y; v6 = fb.z; v7 = fb.w;
        }

        uint64_t k0 = ck_route_f32_key(v0, base + 0);
        uint64_t k1 = ck_route_f32_key(v1, base + 1);
        uint64_t k2 = ck_route_f32_key(v2, base + 2);
        uint64_t k3 = ck_route_f32_key(v3, base + 3);
        uint64_t k4 = ck_route_f32_key(v4, base + 4);
        uint64_t k5 = ck_route_f32_key(v5, base + 5);
        uint64_t k6 = ck_route_f32_key(v6, base + 6);
        uint64_t k7 = ck_route_f32_key(v7, base + 7);

        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            uint64_t m01 = (k0 > k1) ? k0 : k1;
            uint64_t m23 = (k2 > k3) ? k2 : k3;
            uint64_t m45 = (k4 > k5) ? k4 : k5;
            uint64_t m67 = (k6 > k7) ? k6 : k7;
            uint64_t m03 = (m01 > m23) ? m01 : m23;
            uint64_t m47 = (m45 > m67) ? m45 : m67;
            uint64_t best = (m03 > m47) ? m03 : m47;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, best, off);
                if (o > best) best = o;
            }
            const int win_idx = 256 - (int)(uint32_t)(best & 0xFFFFFFFFu);
            if (k0 == best) k0 = 0ULL;
            if (k1 == best) k1 = 0ULL;
            if (k2 == best) k2 = 0ULL;
            if (k3 == best) k3 = 0ULL;
            if (k4 == best) k4 = 0ULL;
            if (k5 == best) k5 = 0ULL;
            if (k6 == best) k6 = 0ULL;
            if (k7 == best) k7 = 0ULL;
            if (lane == step) {
                my_topv = ck_route_key_to_f32(best);
                my_tope = win_idx;
            }
        }
    }

    // Parallel warp softmax across lanes 0..7 (exact NaN / +Inf / -Inf handling, 1 expf/lane).
    const int is_nan = (lane < 8 && isnan(my_topv)) ? 1 : 0;
    const int is_pinf = (lane < 8 && !isnan(my_topv) && !isfinite(my_topv) && my_topv > 0.0f) ? 1 : 0;
    const uint32_t nan_mask = __ballot_sync(0xFFFFFFFFu, is_nan) & 0xFFu;
    const uint32_t pinf_mask = __ballot_sync(0xFFFFFFFFu, is_pinf) & 0xFFu;
    float mx = (lane < 8 && !is_nan) ? my_topv : -3.402823466e+38f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        if (ov > mx) mx = ov;
    }
    if (lane < 8) {
        if (nan_mask != 0u) {
            topk_weights[lane] = __uint_as_float(0x7FC00000u);
        } else if (pinf_mask != 0u) {
            const float w_inf = 1.0f / (float)__popc(pinf_mask);
            topk_weights[lane] = is_pinf ? w_inf : 0.0f;
        } else if (!isfinite(mx)) {
            topk_weights[lane] = 0.125f;
        } else {
            float ex = (my_topv == mx) ? 1.0f : expf(my_topv - mx);
            float sum = ex;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xFFu, sum, off);
            }
            topk_weights[lane] = (sum > 0.0f) ? (ex / sum) : 0.125f;
        }
        gather_tok_idx[lane] = 0;
    }

    int sl = -1;
    if (lane < 8 && my_tope >= 0 && my_tope < 256) {
        int cand = __ldg(tier_slot + my_tope);
        if (cand >= 0 && cand < 256) sl = cand;
    }
    int rank = 0;
    int dup = 0;
    const int my_valid = (lane < 8 && sl >= 0) ? 1 : 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int sl_j = __shfl_sync(0xFFFFFFFFu, sl, j);
        if (lane < 8) {
            if (sl_j < sl) rank++;
            else if (sl_j == sl && j != lane) dup = 1;
        }
    }
    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, my_valid);
    const uint32_t dup_mask = __ballot_sync(0xFFFFFFFFu, (lane < 8) && (dup != 0));
    if ((valid_mask & 0xFFu) == 0xFFu && (dup_mask & 0xFFu) == 0u) {
        const uint32_t w4_mask = __ballot_sync(0xFFFFFFFFu, (lane < 8) && (sl < n_w4));
        const int n_w4_act = __popc(w4_mask & 0xFFu);
        const int n_st_act = 8 - n_w4_act;
        const int eff_w4 = (n_w4_act < cap_w4) ? n_w4_act : cap_w4;
        const int eff_st = (n_st_act < cap_st) ? n_st_act : cap_st;
        const int tot_rows = eff_w4 + eff_st;
        if (lane < 8) {
            if (sl < n_w4) {
                if (rank < cap_w4) {
                    expert_offsets[rank] = rank;
                    expert_ids[rank] = sl;
                    tok_row_idx[lane] = rank;
                } else {
                    tok_row_idx[lane] = -1;
                }
            } else {
                const int st_r = rank - n_w4_act;
                if (st_r < cap_st) {
                    const int r = eff_w4 + st_r;
                    expert_offsets[cap_w4 + st_r] = r;
                    expert_ids[cap_w4 + st_r] = sl - n_w4;
                    tok_row_idx[lane] = r;
                } else {
                    tok_row_idx[lane] = -1;
                }
            }
        }
        for (int b = eff_w4 + lane; b < cap_w4; b += 32) {
            expert_offsets[b] = eff_w4;
            expert_ids[b] = 0;
        }
        for (int b = eff_st + lane; b < cap_st; b += 32) {
            expert_offsets[cap_w4 + b] = tot_rows;
            expert_ids[cap_w4 + b] = 0;
        }
        if (lane == 0) {
            expert_offsets[cap_w4 + cap_st] = tot_rows;
        }
    } else {
        __shared__ int32_t sm_sarr[8];
        __shared__ int32_t sm_used[8];
        if (lane < 8) {
            sm_sarr[lane] = sl;
            sm_used[lane] = 0;
        }
        __syncwarp(0xFFFFFFFFu);
        if (lane == 0) {
            int w4_b = 0, st_b = 0, row_acc = 0;
            for (int pass = 0; pass < 2; ++pass) {
                const int lo_s = (pass == 0) ? 0 : n_w4;
                const int hi_s = (pass == 0) ? n_w4 : 256;
                while (true) {
                    int best_s = 256;
                    for (int i = 0; i < 8; ++i) {
                        if (!sm_used[i] && sm_sarr[i] >= lo_s && sm_sarr[i] < hi_s && sm_sarr[i] < best_s) {
                            best_s = sm_sarr[i];
                        }
                    }
                    if (best_s == 256) break;
                    int cnt = 0;
                    for (int i = 0; i < 8; ++i) {
                        if (!sm_used[i] && sm_sarr[i] == best_s) cnt++;
                    }
                    int ok = (pass == 0) ? (w4_b < cap_w4) : (st_b < cap_st);
                    int base_r = row_acc;
                    if (ok) {
                        if (pass == 0) {
                            expert_offsets[w4_b] = row_acc;
                            expert_ids[w4_b] = best_s;
                            w4_b++;
                        } else {
                            expert_offsets[cap_w4 + st_b] = row_acc;
                            expert_ids[cap_w4 + st_b] = best_s - n_w4;
                            st_b++;
                        }
                        row_acc += cnt;
                    }
                    int cur_r = base_r;
                    for (int i = 0; i < 8; ++i) {
                        if (!sm_used[i] && sm_sarr[i] == best_s) {
                            sm_used[i] = 1;
                            tok_row_idx[i] = ok ? cur_r++ : -1;
                        }
                    }
                }
                if (pass == 0) {
                    for (int b = w4_b; b < cap_w4; ++b) {
                        expert_offsets[b] = row_acc;
                        expert_ids[b] = 0;
                    }
                } else {
                    for (int b = st_b; b < cap_st; ++b) {
                        expert_offsets[cap_w4 + b] = row_acc;
                        expert_ids[cap_w4 + b] = 0;
                    }
                }
            }
            for (int i = 0; i < 8; ++i) {
                if (!sm_used[i]) tok_row_idx[i] = -1;
            }
            expert_offsets[cap_w4 + cap_st] = row_acc;
        }
    }
}

// Single-CTA warp-parallel top-8 + softmax + compaction for 2 <= M <= 8
// (eliminates 2nd kernel launch and 256-iteration serial compaction loop; 0 B spills).
extern "C" __global__ void __launch_bounds__(256, 1) ck_device_route_topk8_compact_256_smallm(
    const void*    __restrict__ logits,         // [M, 256] fp16/bf16/fp32
    const int32_t* __restrict__ tier_slot,      // [256] int32
    float*         __restrict__ topk_weights,   // [M, 8] fp32
    int32_t*       __restrict__ expert_offsets, // [cap_w4 + cap_st + 1]
    int32_t*       __restrict__ expert_ids,     // [cap_w4 + cap_st]
    int32_t*       __restrict__ gather_tok_idx, // [M * 8]
    int32_t*       __restrict__ tok_row_idx,    // [M, 8]
    int M, int n_w4, int cap_w4, int cap_st, int in_mode
) {
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int base = lane << 3;
    __shared__ int32_t sm_sl[64];
    __shared__ int32_t sm_sorted_sl[64];

    if (wid < M) {
        const int64_t row_off = (int64_t)wid * 256LL;
        float v0, v1, v2, v3, v4, v5, v6, v7;
        if (in_mode == 1) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(logits) + row_off) + lane);
            v0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
            v1 = __uint_as_float(raw.x & 0xFFFF0000u);
            v2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
            v3 = __uint_as_float(raw.y & 0xFFFF0000u);
            v4 = __uint_as_float((raw.z & 0xFFFFu) << 16);
            v5 = __uint_as_float(raw.z & 0xFFFF0000u);
            v6 = __uint_as_float((raw.w & 0xFFFFu) << 16);
            v7 = __uint_as_float(raw.w & 0xFFFF0000u);
        } else if (in_mode == 0) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(logits) + row_off) + lane);
            uint16_t h0 = (uint16_t)(raw.x & 0xFFFFu), h1 = (uint16_t)(raw.x >> 16);
            uint16_t h2 = (uint16_t)(raw.y & 0xFFFFu), h3 = (uint16_t)(raw.y >> 16);
            uint16_t h4 = (uint16_t)(raw.z & 0xFFFFu), h5 = (uint16_t)(raw.z >> 16);
            uint16_t h6 = (uint16_t)(raw.w & 0xFFFFu), h7 = (uint16_t)(raw.w >> 16);
            asm("cvt.f32.f16 %0, %1;" : "=f"(v0) : "h"(h0));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v1) : "h"(h1));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v2) : "h"(h2));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v3) : "h"(h3));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v4) : "h"(h4));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v5) : "h"(h5));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v6) : "h"(h6));
            asm("cvt.f32.f16 %0, %1;" : "=f"(v7) : "h"(h7));
        } else {
            const float4* fp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(logits) + row_off);
            const float4 fa = __ldg(fp + (lane << 1));
            const float4 fb = __ldg(fp + (lane << 1) + 1);
            v0 = fa.x; v1 = fa.y; v2 = fa.z; v3 = fa.w;
            v4 = fb.x; v5 = fb.y; v6 = fb.z; v7 = fb.w;
        }

        uint64_t k0 = ck_route_f32_key(v0, base + 0);
        uint64_t k1 = ck_route_f32_key(v1, base + 1);
        uint64_t k2 = ck_route_f32_key(v2, base + 2);
        uint64_t k3 = ck_route_f32_key(v3, base + 3);
        uint64_t k4 = ck_route_f32_key(v4, base + 4);
        uint64_t k5 = ck_route_f32_key(v5, base + 5);
        uint64_t k6 = ck_route_f32_key(v6, base + 6);
        uint64_t k7 = ck_route_f32_key(v7, base + 7);

        float my_topv = 0.0f;
        int my_tope = -1;
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            uint64_t m01 = (k0 > k1) ? k0 : k1;
            uint64_t m23 = (k2 > k3) ? k2 : k3;
            uint64_t m45 = (k4 > k5) ? k4 : k5;
            uint64_t m67 = (k6 > k7) ? k6 : k7;
            uint64_t m03 = (m01 > m23) ? m01 : m23;
            uint64_t m47 = (m45 > m67) ? m45 : m67;
            uint64_t best = (m03 > m47) ? m03 : m47;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t ob = __shfl_xor_sync(0xFFFFFFFFu, best, off);
                if (ob > best) best = ob;
            }
            if (lane == step) {
                my_topv = ck_route_key_to_f32(best);
                my_tope = 256 - (int)(uint32_t)(best & 0xFFFFFFFFu);
            }
            if (k0 == best) k0 = 0ULL;
            else if (k1 == best) k1 = 0ULL;
            else if (k2 == best) k2 = 0ULL;
            else if (k3 == best) k3 = 0ULL;
            else if (k4 == best) k4 = 0ULL;
            else if (k5 == best) k5 = 0ULL;
            else if (k6 == best) k6 = 0ULL;
            else if (k7 == best) k7 = 0ULL;
        }

        const bool is_nan = (lane < 8) && isnan(my_topv);
        const bool is_pinf = (lane < 8) && isinf(my_topv) && (my_topv > 0.0f);
        const uint32_t nan_mask = __ballot_sync(0xFFFFFFFFu, is_nan) & 0xFFu;
        const uint32_t pinf_mask = __ballot_sync(0xFFFFFFFFu, is_pinf) & 0xFFu;
        float mx = (lane < 8) ? my_topv : -3.402823466e38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
            if (ov > mx) mx = ov;
        }
        if (lane < 8) {
            float w_out;
            if (nan_mask != 0u) {
                w_out = __uint_as_float(0x7FC00000u);
            } else if (pinf_mask != 0u) {
                const float w_inf = 1.0f / (float)__popc(pinf_mask);
                w_out = is_pinf ? w_inf : 0.0f;
            } else if (!isfinite(mx)) {
                w_out = 0.125f;
            } else {
                float ex = (my_topv == mx) ? 1.0f : expf(my_topv - mx);
                float sum = ex;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xFFu, sum, off);
                }
                w_out = (sum > 0.0f) ? (ex / sum) : 0.125f;
            }
            topk_weights[wid * 8 + lane] = w_out;
            int sl = 256;
            if (my_tope >= 0 && my_tope < 256) {
                int cand = __ldg(tier_slot + my_tope);
                if (cand >= 0 && cand < 256) sl = cand;
            }
            sm_sl[wid * 8 + lane] = sl;
        }
    }
    __syncthreads();

    if (wid == 0) {
        const int T = M * 8;
        for (int idx = lane; idx < T; idx += 32) {
            const int s = sm_sl[idx];
            if (s < 256) {
                int r = 0;
                for (int j = 0; j < T; ++j) {
                    const int sj = sm_sl[j];
                    if (sj < s || (sj == s && j < idx)) r++;
                }
                sm_sorted_sl[r] = s;
                gather_tok_idx[r] = idx >> 3;
                tok_row_idx[idx] = r;
            } else {
                tok_row_idx[idx] = -1;
            }
        }
        __syncwarp(0xFFFFFFFFu);

        if (lane == 0) {
            int n_valid = 0;
            for (int i = 0; i < T; ++i) {
                if (sm_sl[i] < 256) n_valid++;
            }
            int w4_b = 0;
            int st_b = 0;
            int prev_s = -1;
            int w4_end = 0;
            for (int r = 0; r < n_valid; ++r) {
                const int s = sm_sorted_sl[r];
                if (s < n_w4) {
                    if (s != prev_s) {
                        expert_offsets[w4_b] = r;
                        expert_ids[w4_b] = s;
                        w4_b++;
                        prev_s = s;
                    }
                    w4_end = r + 1;
                } else {
                    if (s != prev_s) {
                        expert_offsets[cap_w4 + st_b] = r;
                        expert_ids[cap_w4 + st_b] = s - n_w4;
                        st_b++;
                        prev_s = s;
                    }
                }
            }
            for (int b = w4_b; b < cap_w4; ++b) {
                expert_offsets[b] = w4_end;
                expert_ids[b] = 0;
            }
            for (int b = st_b; b < cap_st; ++b) {
                expert_offsets[cap_w4 + b] = n_valid;
                expert_ids[cap_w4 + b] = 0;
            }
            expert_offsets[cap_w4 + cap_st] = n_valid;
        }
    }
}
"""

DEVICE_ROUTING_KERNELS = (
    "ck_device_route_compact_256",
    "ck_route_prefill_softmax_hist_256",
    "ck_route_prefill_scan_compact_256",
    "ck_route_prefill_scatter_256",
    "ck_device_topk8_256",
    "ck_device_route_topk8_compact_256_m1_bf16",
    "ck_device_route_topk8_compact_256_m1",
    "ck_device_route_topk8_compact_256_smallm",
)


def _get_device_routing_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    dev_idx = resolve_cuda_device_index(device)
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.device_routing_256.v7",
        DEVICE_ROUTING_SRC,
        DEVICE_ROUTING_KERNELS,
        "device_routing_kernels.cu",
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


def _validate_route_compact_args(
    topk_vals: torch.Tensor,
    topk_idx: torch.Tensor,
    tier_slot: torch.Tensor,
    n_w4: int,
    cap_w4: int | None,
    cap_st: int | None,
    topk_weights: torch.Tensor | None,
    expert_offsets: torch.Tensor | None,
    expert_ids: torch.Tensor | None,
    gather_tok_idx: torch.Tensor | None,
    tok_row_idx: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    if topk_vals.ndim != 2 or int(topk_vals.shape[1]) != 8 or topk_vals.dtype != torch.float32:
        raise ValueError(f"Expected float32 topk_vals [M, 8], got {tuple(topk_vals.shape)} {topk_vals.dtype}")
    m = int(topk_vals.shape[0])
    if topk_idx.shape != (m, 8) or topk_idx.dtype != torch.int32:
        raise ValueError(f"Expected int32 topk_idx {(m, 8)}, got {tuple(topk_idx.shape)} {topk_idx.dtype}")
    if tier_slot.shape != (256,) or tier_slot.dtype != torch.int32:
        raise ValueError(f"Expected int32 tier_slot (256,), got {tuple(tier_slot.shape)} {tier_slot.dtype}")
    n_w4_i = int(n_w4)
    if n_w4_i < 0 or n_w4_i > 256:
        raise ValueError(f"n_w4 must be in [0, 256], got {n_w4_i}")
    req_w4 = min(n_w4_i, m * 8)
    req_st = min(256 - n_w4_i, m * 8)
    cap_w4_i = req_w4 if cap_w4 is None else int(cap_w4)
    cap_st_i = req_st if cap_st is None else int(cap_st)
    if cap_w4_i < req_w4 or cap_w4_i > 256:
        raise ValueError(
            f"Insufficient cap_w4={cap_w4_i} for M={m}, n_w4={n_w4_i}; "
            f"requires cap_w4 in [{req_w4}, 256]"
        )
    if cap_st_i < req_st or cap_st_i > 256:
        raise ValueError(
            f"Insufficient cap_st={cap_st_i} for M={m}, n_w4={n_w4_i}; "
            f"requires cap_st in [{req_st}, 256]"
        )
    total_cap = cap_w4_i + cap_st_i

    if topk_weights is not None and (
        topk_weights.shape != (m, 8) or topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous()
    ):
        raise ValueError(
            f"topk_weights must be contiguous float32 {(m, 8)}, got {tuple(topk_weights.shape)} {topk_weights.dtype}"
        )
    if expert_offsets is not None and (
        expert_offsets.shape != (total_cap + 1,)
        or expert_offsets.dtype != torch.int32
        or not expert_offsets.is_contiguous()
    ):
        raise ValueError(
            f"expert_offsets must be contiguous int32 {(total_cap + 1,)}, "
            f"got {tuple(expert_offsets.shape)} {expert_offsets.dtype}"
        )
    if expert_ids is not None and (
        expert_ids.shape != (total_cap,) or expert_ids.dtype != torch.int32 or not expert_ids.is_contiguous()
    ):
        raise ValueError(
            f"expert_ids must be contiguous int32 {(total_cap,)}, got {tuple(expert_ids.shape)} {expert_ids.dtype}"
        )
    if gather_tok_idx is not None and (
        gather_tok_idx.shape != (m * 8,) or gather_tok_idx.dtype != torch.int32 or not gather_tok_idx.is_contiguous()
    ):
        raise ValueError(
            f"gather_tok_idx must be contiguous int32 {(m * 8,)}, "
            f"got {tuple(gather_tok_idx.shape)} {gather_tok_idx.dtype}"
        )
    if tok_row_idx is not None and (
        tok_row_idx.shape != (m, 8) or tok_row_idx.dtype != torch.int32 or not tok_row_idx.is_contiguous()
    ):
        raise ValueError(
            f"tok_row_idx must be contiguous int32 {(m, 8)}, got {tuple(tok_row_idx.shape)} {tok_row_idx.dtype}"
        )
    return m, n_w4_i, cap_w4_i, cap_st_i


def device_route_compact_256_cpu(
    topk_vals: torch.Tensor,
    topk_idx: torch.Tensor,
    tier_slot: torch.Tensor,
    n_w4: int = 256,
    cap_w4: int | None = None,
    cap_st: int | None = None,
    *,
    topk_weights: torch.Tensor | None = None,
    expert_offsets: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    gather_tok_idx: torch.Tensor | None = None,
    tok_row_idx: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU reference for device-resident 256-expert top-8 routing and compaction."""
    _ = stream_ptr
    m, n_w4_i, cap_w4_i, cap_st_i = _validate_route_compact_args(
        topk_vals,
        topk_idx,
        tier_slot,
        n_w4,
        cap_w4,
        cap_st,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    )
    dev = topk_vals.device
    total_cap = cap_w4_i + cap_st_i
    w_out = topk_weights if topk_weights is not None else torch.empty((m, 8), dtype=torch.float32, device=dev)
    off_out = expert_offsets if expert_offsets is not None else torch.empty((total_cap + 1,), dtype=torch.int32, device=dev)
    eid_out = expert_ids if expert_ids is not None else torch.empty((total_cap,), dtype=torch.int32, device=dev)
    g_out = gather_tok_idx if gather_tok_idx is not None else torch.empty((m * 8,), dtype=torch.int32, device=dev)
    tr_out = tok_row_idx if tok_row_idx is not None else torch.empty((m, 8), dtype=torch.int32, device=dev)

    if m > 0:
        vals_f = topk_vals.float()
        any_nan = torch.isnan(vals_f).any(dim=-1)
        pos_inf = torch.isposinf(vals_f)
        pos_inf_cnt = pos_inf.sum(dim=-1)
        finite_any = torch.isfinite(vals_f).any(dim=-1)
        safe_v = torch.where(torch.isnan(vals_f), torch.full_like(vals_f, float("-inf")), vals_f)
        mx = safe_v.amax(dim=-1, keepdim=True)
        ex = torch.where(vals_f == mx, torch.ones_like(vals_f), torch.exp(vals_f - mx))
        s = ex.sum(dim=-1, keepdim=True)
        w_norm = torch.where(s > 0.0, ex / s.clamp_min(1e-38), torch.full_like(vals_f, 0.125))
        w_pinf = torch.where(pos_inf, 1.0 / pos_inf_cnt.clamp_min(1).float().unsqueeze(-1), torch.zeros_like(vals_f))
        w_res = torch.where(
            any_nan.unsqueeze(-1),
            torch.full_like(vals_f, float("nan")),
            torch.where(
                (pos_inf_cnt > 0).unsqueeze(-1),
                w_pinf,
                torch.where(finite_any.unsqueeze(-1), w_norm, torch.full_like(vals_f, 0.125)),
            ),
        )
        w_out.copy_(w_res)

    slot_list = tier_slot.tolist()
    idx_flat = topk_idx.reshape(-1).tolist()
    cnt = [0] * 256
    for e in idx_flat:
        if 0 <= e < 256:
            sl = slot_list[e]
            if 0 <= sl < 256:
                cnt[sl] += 1

    off_list = [0] * (total_cap + 1)
    eid_list = [0] * total_cap
    sm_off = [-1] * 256
    w4_b = 0
    row_acc = 0
    for sl in range(n_w4_i):
        c = cnt[sl]
        if c > 0 and w4_b < cap_w4_i:
            off_list[w4_b] = row_acc
            eid_list[w4_b] = sl
            sm_off[sl] = row_acc
            row_acc += c
            w4_b += 1
    for b in range(w4_b, cap_w4_i):
        off_list[b] = row_acc
        eid_list[b] = 0

    st_b = 0
    for sl in range(n_w4_i, 256):
        c = cnt[sl]
        if c > 0 and st_b < cap_st_i:
            off_list[cap_w4_i + st_b] = row_acc
            eid_list[cap_w4_i + st_b] = sl - n_w4_i
            sm_off[sl] = row_acc
            row_acc += c
            st_b += 1
    for b in range(st_b, cap_st_i):
        off_list[cap_w4_i + b] = row_acc
        eid_list[cap_w4_i + b] = 0
    off_list[total_cap] = row_acc

    g_list = [0] * (m * 8)
    tr_list = [-1] * (m * 8)
    for i, e in enumerate(idx_flat):
        sl = slot_list[e] if (0 <= e < 256) else -1
        r = sm_off[sl] if (0 <= sl < 256) else -1
        if r >= 0:
            sm_off[sl] = r + 1
            g_list[r] = i >> 3
            tr_list[i] = r

    off_out.copy_(torch.tensor(off_list, dtype=torch.int32, device=dev))
    eid_out.copy_(torch.tensor(eid_list, dtype=torch.int32, device=dev))
    if m > 0:
        g_out.copy_(torch.tensor(g_list, dtype=torch.int32, device=dev))
        tr_out.copy_(torch.tensor(tr_list, dtype=torch.int32, device=dev).reshape(m, 8))
    return w_out, off_out, eid_out, g_out, tr_out


def device_route_compact_256_cuda(
    topk_vals: torch.Tensor,
    topk_idx: torch.Tensor,
    tier_slot: torch.Tensor,
    n_w4: int = 256,
    cap_w4: int | None = None,
    cap_st: int | None = None,
    *,
    topk_weights: torch.Tensor | None = None,
    expert_offsets: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    gather_tok_idx: torch.Tensor | None = None,
    tok_row_idx: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch device-resident 256-expert top-8 routing & compaction (zero host syncs, CUDA-Graph safe)."""
    dev = assert_same_cuda_device(
        topk_vals,
        topk_idx,
        tier_slot,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    )
    m, n_w4_i, cap_w4_i, cap_st_i = _validate_route_compact_args(
        topk_vals,
        topk_idx,
        tier_slot,
        n_w4,
        cap_w4,
        cap_st,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    )
    total_cap = cap_w4_i + cap_st_i

    with _cuda_stream_scope(
        dev,
        stream_ptr,
        topk_vals,
        topk_idx,
        tier_slot,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    ) as eff_stream:
        tv_c = topk_vals.contiguous()
        ti_c = topk_idx.contiguous()
        ts_c = tier_slot.contiguous()
        if topk_weights is None:
            topk_weights = torch.empty((m, 8), dtype=torch.float32, device=dev)
        if expert_offsets is None:
            expert_offsets = torch.empty((total_cap + 1,), dtype=torch.int32, device=dev)
        if expert_ids is None:
            expert_ids = torch.empty((total_cap,), dtype=torch.int32, device=dev)
        if gather_tok_idx is None:
            gather_tok_idx = torch.empty((m * 8,), dtype=torch.int32, device=dev)
        if tok_row_idx is None:
            tok_row_idx = torch.empty((m, 8), dtype=torch.int32, device=dev)

        rt = _get_device_routing_runtime(dev)
        if m <= 64:
            rt.launch(
                "ck_device_route_compact_256",
                (1, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(tv_c.data_ptr()),
                    ctypes.c_uint64(ti_c.data_ptr()),
                    ctypes.c_uint64(ts_c.data_ptr()),
                    ctypes.c_uint64(topk_weights.data_ptr()),
                    ctypes.c_uint64(expert_offsets.data_ptr()),
                    ctypes.c_uint64(expert_ids.data_ptr()),
                    ctypes.c_uint64(gather_tok_idx.data_ptr()),
                    ctypes.c_uint64(tok_row_idx.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n_w4_i),
                    ctypes.c_int32(cap_w4_i),
                    ctypes.c_int32(cap_st_i),
                ],
                stream_ptr=eff_stream,
            )
        else:
            num_blocks = min(256, (m + 31) // 32)
            m_per_blk = (m + num_blocks - 1) // num_blocks
            block_hist = torch.empty((num_blocks, 256), dtype=torch.int32, device=dev)
            slot_base = torch.empty((256,), dtype=torch.int32, device=dev)
            rt.launch(
                "ck_route_prefill_softmax_hist_256",
                (num_blocks, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(tv_c.data_ptr()),
                    ctypes.c_uint64(ti_c.data_ptr()),
                    ctypes.c_uint64(ts_c.data_ptr()),
                    ctypes.c_uint64(topk_weights.data_ptr()),
                    ctypes.c_uint64(gather_tok_idx.data_ptr()),
                    ctypes.c_uint64(block_hist.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(m_per_blk),
                ],
                stream_ptr=eff_stream,
            )
            rt.launch(
                "ck_route_prefill_scan_compact_256",
                (1, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(block_hist.data_ptr()),
                    ctypes.c_uint64(slot_base.data_ptr()),
                    ctypes.c_uint64(expert_offsets.data_ptr()),
                    ctypes.c_uint64(expert_ids.data_ptr()),
                    ctypes.c_int32(num_blocks),
                    ctypes.c_int32(n_w4_i),
                    ctypes.c_int32(cap_w4_i),
                    ctypes.c_int32(cap_st_i),
                ],
                stream_ptr=eff_stream,
            )
            rt.launch(
                "ck_route_prefill_scatter_256",
                (num_blocks, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(ti_c.data_ptr()),
                    ctypes.c_uint64(ts_c.data_ptr()),
                    ctypes.c_uint64(block_hist.data_ptr()),
                    ctypes.c_uint64(slot_base.data_ptr()),
                    ctypes.c_uint64(gather_tok_idx.data_ptr()),
                    ctypes.c_uint64(tok_row_idx.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(m_per_blk),
                ],
                stream_ptr=eff_stream,
            )
    return topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx


_LOGIT_DTYPE_TO_MODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}


def _validate_route_topk8_args(
    router_logits: torch.Tensor,
    tier_slot: torch.Tensor,
    n_w4: int,
    cap_w4: int | None,
    cap_st: int | None,
    topk_weights: torch.Tensor | None,
    expert_offsets: torch.Tensor | None,
    expert_ids: torch.Tensor | None,
    gather_tok_idx: torch.Tensor | None,
    tok_row_idx: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    if router_logits.ndim != 2 or int(router_logits.shape[1]) != 256 or router_logits.dtype not in _LOGIT_DTYPE_TO_MODE:
        raise ValueError(
            f"Expected fp16/bf16/fp32 router_logits [M, 256], got {tuple(router_logits.shape)} {router_logits.dtype}"
        )
    m = int(router_logits.shape[0])
    if tier_slot.shape != (256,) or tier_slot.dtype != torch.int32:
        raise ValueError(f"Expected int32 tier_slot (256,), got {tuple(tier_slot.shape)} {tier_slot.dtype}")
    n_w4_i = int(n_w4)
    if n_w4_i < 0 or n_w4_i > 256:
        raise ValueError(f"n_w4 must be in [0, 256], got {n_w4_i}")
    req_w4 = min(n_w4_i, m * 8)
    req_st = min(256 - n_w4_i, m * 8)
    cap_w4_i = req_w4 if cap_w4 is None else int(cap_w4)
    cap_st_i = req_st if cap_st is None else int(cap_st)
    if cap_w4_i < req_w4 or cap_w4_i > 256:
        raise ValueError(
            f"Insufficient cap_w4={cap_w4_i} for M={m}, n_w4={n_w4_i}; requires cap_w4 in [{req_w4}, 256]"
        )
    if cap_st_i < req_st or cap_st_i > 256:
        raise ValueError(
            f"Insufficient cap_st={cap_st_i} for M={m}, n_w4={n_w4_i}; requires cap_st in [{req_st}, 256]"
        )
    total_cap = cap_w4_i + cap_st_i
    if topk_weights is not None and (
        topk_weights.shape != (m, 8) or topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous()
    ):
        raise ValueError(f"topk_weights must be contiguous float32 {(m, 8)}")
    if expert_offsets is not None and (
        expert_offsets.shape != (total_cap + 1,)
        or expert_offsets.dtype != torch.int32
        or not expert_offsets.is_contiguous()
    ):
        raise ValueError(f"expert_offsets must be contiguous int32 {(total_cap + 1,)}")
    if expert_ids is not None and (
        expert_ids.shape != (total_cap,) or expert_ids.dtype != torch.int32 or not expert_ids.is_contiguous()
    ):
        raise ValueError(f"expert_ids must be contiguous int32 {(total_cap,)}")
    if gather_tok_idx is not None and (
        gather_tok_idx.shape != (m * 8,) or gather_tok_idx.dtype != torch.int32 or not gather_tok_idx.is_contiguous()
    ):
        raise ValueError(f"gather_tok_idx must be contiguous int32 {(m * 8,)}")
    if tok_row_idx is not None and (
        tok_row_idx.shape != (m, 8) or tok_row_idx.dtype != torch.int32 or not tok_row_idx.is_contiguous()
    ):
        raise ValueError(f"tok_row_idx must be contiguous int32 {(m, 8)}")
    return m, n_w4_i, cap_w4_i, cap_st_i


def device_route_topk8_compact_256_cpu(
    router_logits: torch.Tensor,
    tier_slot: torch.Tensor,
    n_w4: int = 256,
    cap_w4: int | None = None,
    cap_st: int | None = None,
    *,
    topk_weights: torch.Tensor | None = None,
    expert_offsets: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    gather_tok_idx: torch.Tensor | None = None,
    tok_row_idx: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU reference for fused 256-expert top-8 extraction, softmax, and compaction."""
    _ = stream_ptr
    m, n_w4_i, cap_w4_i, cap_st_i = _validate_route_topk8_args(
        router_logits,
        tier_slot,
        n_w4,
        cap_w4,
        cap_st,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    )
    if m == 0:
        tv = torch.empty((0, 8), dtype=torch.float32, device=router_logits.device)
        ti = torch.empty((0, 8), dtype=torch.int32, device=router_logits.device)
    else:
        vals_f = router_logits.float()
        sorted_v, sorted_i = torch.sort(vals_f, dim=-1, descending=True, stable=True)
        tv = sorted_v[:, :8]
        ti = sorted_i[:, :8].to(torch.int32)
    return device_route_compact_256_cpu(
        tv.contiguous(),
        ti.contiguous(),
        tier_slot,
        n_w4=n_w4_i,
        cap_w4=cap_w4_i,
        cap_st=cap_st_i,
        topk_weights=topk_weights,
        expert_offsets=expert_offsets,
        expert_ids=expert_ids,
        gather_tok_idx=gather_tok_idx,
        tok_row_idx=tok_row_idx,
    )


def device_route_topk8_compact_256_cuda(
    router_logits: torch.Tensor,
    tier_slot: torch.Tensor,
    n_w4: int = 256,
    cap_w4: int | None = None,
    cap_st: int | None = None,
    *,
    topk_weights: torch.Tensor | None = None,
    expert_offsets: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    gather_tok_idx: torch.Tensor | None = None,
    tok_row_idx: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch (M=1) / 2-stage (M>1) fused 256-expert top-8 + softmax + compaction (CUDA-Graph safe)."""
    dev = assert_same_cuda_device(
        router_logits,
        tier_slot,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    )
    m, n_w4_i, cap_w4_i, cap_st_i = _validate_route_topk8_args(
        router_logits,
        tier_slot,
        n_w4,
        cap_w4,
        cap_st,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    )
    total_cap = cap_w4_i + cap_st_i
    with _cuda_stream_scope(
        dev,
        stream_ptr,
        router_logits,
        tier_slot,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    ) as eff_stream:
        rl_c = router_logits.contiguous()
        ts_c = tier_slot.contiguous()
        if topk_weights is None:
            topk_weights = torch.empty((m, 8), dtype=torch.float32, device=dev)
        if expert_offsets is None:
            expert_offsets = torch.empty((total_cap + 1,), dtype=torch.int32, device=dev)
        if expert_ids is None:
            expert_ids = torch.empty((total_cap,), dtype=torch.int32, device=dev)
        if gather_tok_idx is None:
            gather_tok_idx = torch.empty((m * 8,), dtype=torch.int32, device=dev)
        if tok_row_idx is None:
            tok_row_idx = torch.empty((m, 8), dtype=torch.int32, device=dev)

        if m == 0:
            expert_offsets.zero_()
            if total_cap > 0:
                expert_ids.zero_()
            return topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx

        rt = _get_device_routing_runtime(dev)
        in_mode = _LOGIT_DTYPE_TO_MODE[rl_c.dtype]
        if m == 1:
            if (rl_c.data_ptr() & 15) != 0:
                rl_c = rl_c.clone()
            if in_mode == 1:
                rt.launch(
                    "ck_device_route_topk8_compact_256_m1_bf16",
                    (1, 1, 1),
                    (32, 1, 1),
                    [
                        ctypes.c_uint64(rl_c.data_ptr()),
                        ctypes.c_uint64(ts_c.data_ptr()),
                        ctypes.c_uint64(topk_weights.data_ptr()),
                        ctypes.c_uint64(expert_offsets.data_ptr()),
                        ctypes.c_uint64(expert_ids.data_ptr()),
                        ctypes.c_uint64(gather_tok_idx.data_ptr()),
                        ctypes.c_uint64(tok_row_idx.data_ptr()),
                        ctypes.c_int32(n_w4_i),
                        ctypes.c_int32(cap_w4_i),
                        ctypes.c_int32(cap_st_i),
                    ],
                    stream_ptr=eff_stream,
                )
            else:
                rt.launch(
                    "ck_device_route_topk8_compact_256_m1",
                    (1, 1, 1),
                    (32, 1, 1),
                    [
                        ctypes.c_uint64(rl_c.data_ptr()),
                        ctypes.c_uint64(ts_c.data_ptr()),
                        ctypes.c_uint64(topk_weights.data_ptr()),
                        ctypes.c_uint64(expert_offsets.data_ptr()),
                        ctypes.c_uint64(expert_ids.data_ptr()),
                        ctypes.c_uint64(gather_tok_idx.data_ptr()),
                        ctypes.c_uint64(tok_row_idx.data_ptr()),
                        ctypes.c_int32(n_w4_i),
                        ctypes.c_int32(cap_w4_i),
                        ctypes.c_int32(cap_st_i),
                        ctypes.c_int32(in_mode),
                    ],
                    stream_ptr=eff_stream,
                )
            return topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx

        if 2 <= m <= 8 and cap_w4_i >= m * 8 and (n_w4_i == 256 or cap_st_i >= m * 8):
            if (rl_c.data_ptr() & 15) != 0:
                rl_c = rl_c.clone()
            rt.launch(
                "ck_device_route_topk8_compact_256_smallm",
                (1, 1, 1),
                (m * 32, 1, 1),
                [
                    ctypes.c_uint64(rl_c.data_ptr()),
                    ctypes.c_uint64(ts_c.data_ptr()),
                    ctypes.c_uint64(topk_weights.data_ptr()),
                    ctypes.c_uint64(expert_offsets.data_ptr()),
                    ctypes.c_uint64(expert_ids.data_ptr()),
                    ctypes.c_uint64(gather_tok_idx.data_ptr()),
                    ctypes.c_uint64(tok_row_idx.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n_w4_i),
                    ctypes.c_int32(cap_w4_i),
                    ctypes.c_int32(cap_st_i),
                    ctypes.c_int32(in_mode),
                ],
                stream_ptr=eff_stream,
            )
            return topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx

        tv = torch.empty((m, 8), dtype=torch.float32, device=dev)
        ti = torch.empty((m, 8), dtype=torch.int32, device=dev)
        rt.launch(
            "ck_device_topk8_256",
            (m, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(rl_c.data_ptr()),
                ctypes.c_uint64(tv.data_ptr()),
                ctypes.c_uint64(ti.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(in_mode),
            ],
            stream_ptr=eff_stream,
        )
        return device_route_compact_256_cuda(
            tv,
            ti,
            ts_c,
            n_w4=n_w4_i,
            cap_w4=cap_w4_i,
            cap_st=cap_st_i,
            topk_weights=topk_weights,
            expert_offsets=expert_offsets,
            expert_ids=expert_ids,
            gather_tok_idx=gather_tok_idx,
            tok_row_idx=tok_row_idx,
            stream_ptr=eff_stream,
        )


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

_ROUTE_COMPACT_PARAMS = {
    "topk_vals": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
    "topk_idx": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "tier_slot": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
}

register_nvrtc_op(
    "device_route_compact_256",
    cuda_fn=device_route_compact_256_cuda,
    cpu_fn=device_route_compact_256_cpu,
    cuda_constraints=FunctionConstraints(params=_ROUTE_COMPACT_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_ROUTE_COMPACT_PARAMS, default_devices={"cpu"}),
)

_ROUTE_TOPK8_PARAMS = {
    "router_logits": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
    "tier_slot": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
}

register_nvrtc_op(
    "device_route_topk8_compact_256",
    cuda_fn=device_route_topk8_compact_256_cuda,
    cpu_fn=device_route_topk8_compact_256_cpu,
    cuda_constraints=FunctionConstraints(params=_ROUTE_TOPK8_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_ROUTE_TOPK8_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "DEVICE_ROUTING_KERNELS",
    "DEVICE_ROUTING_SRC",
    "_get_device_routing_runtime",
    "device_route_compact_256_cpu",
    "device_route_compact_256_cuda",
    "device_route_topk8_compact_256_cpu",
    "device_route_topk8_compact_256_cuda",
]
