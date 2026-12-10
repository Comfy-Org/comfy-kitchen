# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell (sm_120) header-free NVRTC speculative verification kernel and CPU reference.

Ops registered on ``nvrtc_cuda`` (``min_compute_capability=(12, 0)``, ``{"cuda"}``)
and ``nvrtc_cpu`` (``{"cpu"}``):
  - ``zero_mat_spec_verify``: Two-launch zero-materialization stochastic
    speculative verification with 2-level SMEM top-p histogram and Philox4x32-10
    log-domain acceptance + tile-scan inverse-CDF resampling.
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

import torch

from comfy_kitchen.allocation import allocation_context
from comfy_kitchen.constraints import ExactDims, FunctionConstraints, ParamConstraint, ValidationResult

from . import register_nvrtc_op
from .runtime import assert_same_cuda_device, get_nvrtc_module

_SPEC_VERIFY_MODULE_KEY = "spec_verify_sm120_ops"
_FLOAT_DTYPES = frozenset({torch.float32, torch.float16, torch.bfloat16})

SPEC_VERIFY_NVRTC_KERNELS_SRC = r"""
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float ck_sv_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ float ck_sv_bf16_lo(uint32_t p) {
    return __uint_as_float((p & 0xFFFFu) << 16);
}

__device__ __forceinline__ float ck_sv_bf16_hi(uint32_t p) {
    return __uint_as_float(p & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t ck_sv_bf16_to_ordered_u16(uint16_t h) {
    if (h == 0x8000u) h = 0x0000u;
    return (h & 0x8000u) ? (uint16_t)(~h) : (uint16_t)(h ^ 0x8000u);
}

__device__ __forceinline__ uint16_t ck_sv_ordered_u16_to_bf16(uint16_t ord) {
    return (ord & 0x8000u) ? (uint16_t)(ord ^ 0x8000u) : (uint16_t)(~ord);
}

__device__ __forceinline__ float ck_sv_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float ck_sv_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float ck_philox4x32_10_u0(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1
) {
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(M0, c0);
        uint32_t lo0 = M0 * c0;
        uint32_t hi1 = __umulhi(M1, c2);
        uint32_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return (float)(c0 >> 9) * 0x1p-23f + 0x1p-24f;
}

// =============================================================================
// Zero-materialization fused stochastic speculative verification (2-launch)
// =============================================================================
extern "C" __global__ void __launch_bounds__(1024, 1) ck_specverify_l1_lse_accept_sm120(
    const uint16_t* __restrict__ target_logits,
    const uint16_t* __restrict__ draft_logits,
    const int32_t*  __restrict__ draft_tok_ids,
    const uint8_t*  __restrict__ q_is_sparse_miss,
    uint8_t*        __restrict__ accept_flags,
    float*          __restrict__ accept_prob_out,
    float*          __restrict__ max_p_out,
    float*          __restrict__ log_sum_p_out,
    float*          __restrict__ max_q_out,
    float*          __restrict__ log_sum_q_out,
    float*          __restrict__ thr_p_out,
    float*          __restrict__ thr_strict_p_out,
    int32_t*        __restrict__ tie_max_id_out,
    int32_t  C,
    int32_t  K,
    int32_t  V,
    float    inv_temp,
    double   top_p,
    uint32_t seed_lo,
    uint32_t seed_hi
) {
    if (C <= 0 || K <= 0) return;
    const int blk  = (int)blockIdx.x;
    const int row  = blk / K;
    const int pos  = blk - row * K;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (pos >= K || row >= C) return;

    __shared__ float s_mp[32], s_sp[32], s_mq[32], s_sq[32];
    __shared__ double s_hist[256];
    __shared__ float s_meta[5];
    __shared__ int32_t s_tie_win;
    __shared__ int32_t s_tie_last;
    __shared__ int32_t s_k_need;
    __shared__ int32_t s_icnt[32];
    __shared__ double  s_strict_mass;
    __shared__ double  s_p_cut_f64;
    __shared__ double  s_gsp_f64;

    const float neg_inf = -__int_as_float(0x7f800000);
    const int64_t row_off = ((int64_t)row * K + pos) * (int64_t)V;
    const uint4* tp4 = reinterpret_cast<const uint4*>(target_logits + row_off);
    const uint4* qp4 = reinterpret_cast<const uint4*>(draft_logits + row_off);
    const int V8 = V >> 3;

    float mp = neg_inf, sp = 0.0f;
    float mq = neg_inf, sq = 0.0f;
    for (int i = tid; i < V8; i += 1024) {
        uint4 tv = __ldg(tp4 + i);
        uint4 qv = __ldg(qp4 + i);
        float p0 = ck_sv_bf16_lo(tv.x) * inv_temp, p1 = ck_sv_bf16_hi(tv.x) * inv_temp;
        float p2 = ck_sv_bf16_lo(tv.y) * inv_temp, p3 = ck_sv_bf16_hi(tv.y) * inv_temp;
        float p4 = ck_sv_bf16_lo(tv.z) * inv_temp, p5 = ck_sv_bf16_hi(tv.z) * inv_temp;
        float p6 = ck_sv_bf16_lo(tv.w) * inv_temp, p7 = ck_sv_bf16_hi(tv.w) * inv_temp;
        float pm = fmaxf(fmaxf(fmaxf(p0, p1), fmaxf(p2, p3)), fmaxf(fmaxf(p4, p5), fmaxf(p6, p7)));
        if (pm > mp) { sp *= (sp > 0.0f) ? expf(mp - pm) : 0.0f; mp = pm; }
        if (isfinite(mp)) {
            sp += expf(p0 - mp) + expf(p1 - mp) + expf(p2 - mp) + expf(p3 - mp)
                + expf(p4 - mp) + expf(p5 - mp) + expf(p6 - mp) + expf(p7 - mp);
        }

        float q0 = ck_sv_bf16_lo(qv.x) * inv_temp, q1 = ck_sv_bf16_hi(qv.x) * inv_temp;
        float q2 = ck_sv_bf16_lo(qv.y) * inv_temp, q3 = ck_sv_bf16_hi(qv.y) * inv_temp;
        float q4 = ck_sv_bf16_lo(qv.z) * inv_temp, q5 = ck_sv_bf16_hi(qv.z) * inv_temp;
        float q6 = ck_sv_bf16_lo(qv.w) * inv_temp, q7 = ck_sv_bf16_hi(qv.w) * inv_temp;
        float qm = fmaxf(fmaxf(fmaxf(q0, q1), fmaxf(q2, q3)), fmaxf(fmaxf(q4, q5), fmaxf(q6, q7)));
        if (qm > mq) { sq *= (sq > 0.0f) ? expf(mq - qm) : 0.0f; mq = qm; }
        if (isfinite(mq)) {
            sq += expf(q0 - mq) + expf(q1 - mq) + expf(q2 - mq) + expf(q3 - mq)
                + expf(q4 - mq) + expf(q5 - mq) + expf(q6 - mq) + expf(q7 - mq);
        }
    }

    float w_mp = ck_sv_warp_max(mp);
    float w_sp = ck_sv_warp_sum((sp > 0.0f) ? (sp * expf(mp - w_mp)) : 0.0f);
    float w_mq = ck_sv_warp_max(mq);
    float w_sq = ck_sv_warp_sum((sq > 0.0f) ? (sq * expf(mq - w_mq)) : 0.0f);
    if (lane == 0) { s_mp[wid] = w_mp; s_sp[wid] = w_sp; s_mq[wid] = w_mq; s_sq[wid] = w_sq; }
    __syncthreads();

    if (wid == 0) {
        float bmp = s_mp[lane], bsp = s_sp[lane];
        float bmq = s_mq[lane], bsq = s_sq[lane];
        float gmp = ck_sv_warp_max(bmp);
        float gsp = ck_sv_warp_sum((bsp > 0.0f) ? (bsp * expf(bmp - gmp)) : 0.0f);
        float gmq = ck_sv_warp_max(bmq);
        float gsq = ck_sv_warp_sum((bsq > 0.0f) ? (bsq * expf(bmq - gmq)) : 0.0f);
        if (lane == 0) {
            double gsp_f64 = 0.0;
            for (int w = 0; w < 32; ++w) {
                float bsw = s_sp[w];
                if (bsw > 0.0f) gsp_f64 += (double)bsw * (double)expf(s_mp[w] - gmp);
            }
            double gsp_safe_f64 = (gsp_f64 > 1e-30) ? gsp_f64 : 1e-30;
            float gsp_safe = (float)gsp_safe_f64;
            s_meta[0] = gmp;
            s_meta[1] = logf(gsp_safe);
            s_meta[2] = gmq;
            s_meta[3] = logf(fmaxf(gsq, 1e-30f));
            s_meta[4] = __fdiv_rn(1.0f, gsp_safe);
            s_gsp_f64 = gsp_safe_f64;
        }
    }
    __syncthreads();

    const float max_p     = s_meta[0];
    const float log_sum_p = s_meta[1];
    const float max_q     = s_meta[2];
    const float log_sum_q = s_meta[3];
    const double gsp_f64  = s_gsp_f64;
    float log_sum_p_eff   = log_sum_p;
    float thr_p           = neg_inf;
    float thr_strict_p    = neg_inf;
    int32_t tie_max_id    = -1;

    if (top_p > 0.0 && top_p < 1.0 && isfinite(max_p)) {
        // 2-level 8-bit FP64 radix histogram in unnormalized weight units over exact ordered
        // BF16 keys (0..65535 descending): avoids 1/total_weight division rounding at exact
        // top_p boundaries (e.g. 0.5 * 824 == 412 exact) and discards zero tail mass.
        if (tid < 256) s_hist[tid] = 0.0;
        __syncthreads();
        for (int i = tid; i < V8; i += 1024) {
            uint4 tv = __ldg(tp4 + i);
            uint16_t hs[8] = {
                (uint16_t)(tv.x & 0xFFFFu), (uint16_t)(tv.x >> 16),
                (uint16_t)(tv.y & 0xFFFFu), (uint16_t)(tv.y >> 16),
                (uint16_t)(tv.z & 0xFFFFu), (uint16_t)(tv.z >> 16),
                (uint16_t)(tv.w & 0xFFFFu), (uint16_t)(tv.w >> 16)
            };
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float pu = ck_sv_bf16_to_f32(hs[u]) * inv_temp;
                if (isfinite(pu)) {
                    double w = (double)expf(pu - max_p);
                    if (w > 0.0) {
                        uint32_t rev = 0xFFFFu - (uint32_t)ck_sv_bf16_to_ordered_u16(hs[u]);
                        atomicAdd(&s_hist[rev >> 8], w);
                    }
                }
            }
        }
        __syncthreads();

        __shared__ int32_t s_b_cut;
        if (tid == 0) {
            double total_w = 0.0;
            for (int b = 0; b < 256; ++b) total_w += s_hist[b];
            double total_w_safe = (total_w > 1e-30) ? total_w : 1e-30;
            s_gsp_f64 = total_w_safe;
            double cum = 0.0;
            const double target_w = top_p * total_w_safe;
            int bc = -1;
            int bc_last_nz = -1;
            for (int b = 0; b < 256; ++b) {
                double hb = s_hist[b];
                if (hb > 0.0) {
                    bc_last_nz = b;
                    if (cum + hb >= target_w) {
                        bc = b;
                        break;
                    }
                    cum += hb;
                }
            }
            if (bc < 0) {
                bc = (bc_last_nz >= 0) ? bc_last_nz : 255;
                if (bc_last_nz >= 0) cum -= s_hist[bc_last_nz];
            }
            s_b_cut = bc;
            s_strict_mass = cum;
        }
        __syncthreads();

        const uint32_t bc = (uint32_t)s_b_cut;
        if (tid < 256) s_hist[tid] = 0.0;
        __syncthreads();

        for (int i = tid; i < V8; i += 1024) {
            uint4 tv = __ldg(tp4 + i);
            uint16_t hs[8] = {
                (uint16_t)(tv.x & 0xFFFFu), (uint16_t)(tv.x >> 16),
                (uint16_t)(tv.y & 0xFFFFu), (uint16_t)(tv.y >> 16),
                (uint16_t)(tv.z & 0xFFFFu), (uint16_t)(tv.z >> 16),
                (uint16_t)(tv.w & 0xFFFFu), (uint16_t)(tv.w >> 16)
            };
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float pu = ck_sv_bf16_to_f32(hs[u]) * inv_temp;
                if (isfinite(pu)) {
                    uint32_t rev = 0xFFFFu - (uint32_t)ck_sv_bf16_to_ordered_u16(hs[u]);
                    if ((rev >> 8) == bc) {
                        double w = (double)expf(pu - max_p);
                        if (w > 0.0) atomicAdd(&s_hist[rev & 0xFFu], w);
                    }
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            double cum = s_strict_mass;
            const double target_w = top_p * s_gsp_f64;
            int bf_cut = -1;
            int bf_last_nz = -1;
            for (int bf = 0; bf < 256; ++bf) {
                double hbf = s_hist[bf];
                if (hbf > 0.0) {
                    bf_last_nz = bf;
                    if (cum + hbf >= target_w) {
                        bf_cut = bf;
                        break;
                    }
                    cum += hbf;
                }
            }
            if (bf_cut < 0) {
                bf_cut = (bf_last_nz >= 0) ? bf_last_nz : 255;
                if (bf_last_nz >= 0) cum -= s_hist[bf_last_nz];
            }
            uint16_t cut_ord = (uint16_t)(0xFFFFu - ((bc << 8) | (uint32_t)bf_cut));
            float cut_logit = ck_sv_bf16_to_f32(ck_sv_ordered_u16_to_bf16(cut_ord)) * inv_temp;
            double w_cut = (double)expf(cut_logit - max_p);
            double rem = target_w - cum;
            int32_t k_need = 1;
            if (rem > 0.0 && w_cut > 0.0) {
                double kn = ceil(rem / w_cut);
                if (kn < 1.0) kn = 1.0;
                if (kn > (double)V) kn = (double)V;
                k_need = (int32_t)kn;
            }
            s_meta[0] = cut_logit;
            s_meta[1] = cut_logit;
            s_strict_mass = cum;
            s_p_cut_f64 = w_cut;
            s_k_need = k_need;
            s_tie_win = V;
            s_tie_last = -1;
        }
        __syncthreads();

        thr_p        = s_meta[0];
        thr_strict_p = s_meta[1];
        const int32_t k_need = s_k_need;
        int32_t running_cnt = 0;

        // Deterministic integer-rank prefix scan strictly among tokens tied at the exact cutoff logit.
        for (int tile_base = 0; tile_base < V8; tile_base += 1024) {
            int i = tile_base + tid;
            uint8_t tie_mask = 0u;
            int32_t t_cnt = 0;
            int last_u = -1;
            if (i < V8) {
                uint4 tv = __ldg(tp4 + i);
                float ps[8] = {
                    ck_sv_bf16_lo(tv.x) * inv_temp, ck_sv_bf16_hi(tv.x) * inv_temp,
                    ck_sv_bf16_lo(tv.y) * inv_temp, ck_sv_bf16_hi(tv.y) * inv_temp,
                    ck_sv_bf16_lo(tv.z) * inv_temp, ck_sv_bf16_hi(tv.z) * inv_temp,
                    ck_sv_bf16_lo(tv.w) * inv_temp, ck_sv_bf16_hi(tv.w) * inv_temp
                };
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (ps[u] == thr_p && isfinite(ps[u])) {
                        tie_mask |= (uint8_t)(1u << u);
                        t_cnt += 1;
                        last_u = u;
                    }
                }
                if (last_u >= 0) {
                    atomicMax(&s_tie_last, i * 8 + last_u);
                }
            }
            int32_t w_scan = t_cnt;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int32_t prev = __shfl_up_sync(0xFFFFFFFFu, w_scan, d);
                if (lane >= d) w_scan += prev;
            }
            if (lane == 31) s_icnt[wid] = w_scan;
            __syncthreads();
            if (wid == 0) {
                int32_t b_scan = s_icnt[lane];
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    int32_t prev = __shfl_up_sync(0xFFFFFFFFu, b_scan, d);
                    if (lane >= d) b_scan += prev;
                }
                s_icnt[lane] = b_scan;
            }
            __syncthreads();
            int32_t warp_base = (wid > 0) ? s_icnt[wid - 1] : 0;
            int32_t thr_start = running_cnt + warp_base + (w_scan - t_cnt);
            if (i < V8 && thr_start < k_need && (thr_start + t_cnt) >= k_need) {
                int32_t cnt = thr_start;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if ((tie_mask >> u) & 1u) {
                        cnt += 1;
                        if (cnt == k_need) {
                            atomicMin(&s_tie_win, i * 8 + u);
                            break;
                        }
                    }
                }
            }
            running_cnt += s_icnt[31];
            __syncthreads();
            if (s_tie_win < V) break;
        }
        if (tid == 0) {
            int32_t kept = k_need;
            if (s_tie_win >= V) {
                s_tie_win = (s_tie_last >= 0) ? s_tie_last : (V - 1);
                kept = (running_cnt > 0) ? running_cnt : 1;
            }
            double eff_w = s_strict_mass + (double)kept * s_p_cut_f64;
            s_meta[2] = (float)log((eff_w > 1e-30) ? eff_w : 1e-30);
        }
        __syncthreads();
        tie_max_id    = s_tie_win;
        log_sum_p_eff = s_meta[2];
    }

    if (tid == 0) {
        const int64_t pk_idx = (int64_t)row * K + pos;
        const int32_t dtok = draft_tok_ids[pk_idx];
        const bool sparse_miss = (q_is_sparse_miss != 0) && (q_is_sparse_miss[pk_idx] != 0u);
        uint8_t acc = 0u;
        float acc_prob = 0.0f;

        if (!sparse_miss && dtok >= 0 && dtok < V && isfinite(max_p) && isfinite(log_sum_p_eff) && isfinite(max_q) && isfinite(log_sum_q)) {
            float lp = ck_sv_bf16_to_f32(target_logits[row_off + dtok]) * inv_temp;
            float lq = ck_sv_bf16_to_f32(draft_logits[row_off + dtok]) * inv_temp;
            if (!isnan(lp) && !isnan(lq)) {
                bool in_nuc = (tie_max_id < 0)
                    ? !(isinf(lp) && lp < 0.0f)
                    : (((lp > thr_strict_p) || (lp >= thr_p && dtok <= tie_max_id)) && !(isinf(lp) && lp < 0.0f));
                if (in_nuc) {
                    if (isinf(lq) && lq < 0.0f) {
                        acc = 1u; acc_prob = 1.0f;
                    } else if (isfinite(lp) && isfinite(lq)) {
                        float log_r = ((lp - max_p) - log_sum_p_eff) - ((lq - max_q) - log_sum_q);
                        acc_prob = (log_r >= 0.0f) ? 1.0f : expf(log_r);
                        float u = ck_philox4x32_10_u0((uint32_t)row, (uint32_t)pos, 0u, 0u, seed_lo, seed_hi);
                        acc = (logf(u) < log_r) ? 1u : 0u;
                    }
                }
            }
        }
        accept_flags[pk_idx]     = acc;
        accept_prob_out[pk_idx]  = acc_prob;
        max_p_out[pk_idx]        = max_p;
        log_sum_p_out[pk_idx]    = log_sum_p_eff;
        max_q_out[pk_idx]        = max_q;
        log_sum_q_out[pk_idx]    = log_sum_q;
        thr_p_out[pk_idx]        = thr_p;
        thr_strict_p_out[pk_idx] = thr_strict_p;
        tie_max_id_out[pk_idx]   = tie_max_id;
    }
}

extern "C" __global__ void __launch_bounds__(1024, 1) ck_specverify_l2_ballot_resample_sm120(
    const uint16_t* __restrict__ target_logits,
    const uint16_t* __restrict__ draft_logits,
    const uint8_t*  __restrict__ accept_flags,
    const float*    __restrict__ max_p_in,
    const float*    __restrict__ log_sum_p_in,
    const float*    __restrict__ max_q_in,
    const float*    __restrict__ log_sum_q_in,
    const float*    __restrict__ thr_p_in,
    const float*    __restrict__ thr_strict_p_in,
    const int32_t*  __restrict__ tie_max_id_in,
    int32_t*        __restrict__ acc_count_out,
    int32_t*        __restrict__ resampled_tok,
    int32_t  C,
    int32_t  K,
    int32_t  V,
    float    inv_temp,
    uint32_t seed_lo,
    uint32_t seed_hi
) {
    const int row  = (int)blockIdx.x;
    if (row >= C) return;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_first_rej;
    __shared__ int32_t s_use_fallback_p;
    __shared__ float   s_wsum[32];
    __shared__ float   s_wsum_p[32];
    __shared__ float   s_z_tot;
    __shared__ float   s_target_u;
    __shared__ int32_t s_win_tok;
    __shared__ int32_t s_last_pos_tok;

    if (wid == 0) {
        uint8_t flg = (lane < K) ? accept_flags[(int64_t)row * K + lane] : 1u;
        uint32_t acc_mask = __ballot_sync(0xFFFFFFFFu, flg != 0u);
        uint32_t valid_bits = (K >= 32) ? 0xFFFFFFFFu : ((1u << K) - 1u);
        uint32_t rej_mask = (~acc_mask) & valid_bits;
        int first_rej = (rej_mask != 0u) ? (__ffs((int)rej_mask) - 1) : K;
        if (lane == 0) {
            s_first_rej = first_rej;
            s_use_fallback_p = 0;
            acc_count_out[row] = first_rej;
            s_win_tok = V;
            s_last_pos_tok = -1;
        }
    }
    __syncthreads();

    // When all K draft tokens are accepted, target_logits [C, K, V] has no K+1 bonus row;
    // emit -1 so the caller samples the bonus token from the next-position logits.
    if (s_first_rej >= K) {
        if (tid == 0) {
            resampled_tok[row] = -1;
        }
        return;
    }

    const int rej_pos = s_first_rej;
    const int64_t pk_idx  = (int64_t)row * K + rej_pos;
    const int64_t row_off = pk_idx * (int64_t)V;
    const float max_p        = max_p_in[pk_idx];
    const float log_sum_p    = log_sum_p_in[pk_idx];
    const float max_q        = max_q_in[pk_idx];
    const float log_sum_q    = log_sum_q_in[pk_idx];
    const float thr_p        = thr_p_in[pk_idx];
    const float thr_strict_p = thr_strict_p_in[pk_idx];
    const int32_t tie_max_id = tie_max_id_in[pk_idx];

    const uint4* tp4 = reinterpret_cast<const uint4*>(target_logits + row_off);
    const uint4* qp4 = reinterpret_cast<const uint4*>(draft_logits + row_off);
    const int V8 = V >> 3;

    float z_diff_loc = 0.0f;
    float z_p_loc = 0.0f;
    for (int i = tid; i < V8; i += 1024) {
        uint4 tv = __ldg(tp4 + i);
        uint4 qv = __ldg(qp4 + i);
        float ps[8] = {
            ck_sv_bf16_lo(tv.x) * inv_temp, ck_sv_bf16_hi(tv.x) * inv_temp,
            ck_sv_bf16_lo(tv.y) * inv_temp, ck_sv_bf16_hi(tv.y) * inv_temp,
            ck_sv_bf16_lo(tv.z) * inv_temp, ck_sv_bf16_hi(tv.z) * inv_temp,
            ck_sv_bf16_lo(tv.w) * inv_temp, ck_sv_bf16_hi(tv.w) * inv_temp
        };
        float qs[8] = {
            ck_sv_bf16_lo(qv.x) * inv_temp, ck_sv_bf16_hi(qv.x) * inv_temp,
            ck_sv_bf16_lo(qv.y) * inv_temp, ck_sv_bf16_hi(qv.y) * inv_temp,
            ck_sv_bf16_lo(qv.z) * inv_temp, ck_sv_bf16_hi(qv.z) * inv_temp,
            ck_sv_bf16_lo(qv.w) * inv_temp, ck_sv_bf16_hi(qv.w) * inv_temp
        };
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int32_t tok_id = i * 8 + u;
            bool in_nuc = (tie_max_id < 0)
                ? isfinite(ps[u])
                : (isfinite(ps[u]) && ((ps[u] > thr_strict_p) || (ps[u] >= thr_p && tok_id <= tie_max_id)));
            float pv = in_nuc ? expf((ps[u] - max_p) - log_sum_p) : 0.0f;
            float wv = fmaxf(0.0f, pv - (isfinite(qs[u]) ? expf((qs[u] - max_q) - log_sum_q) : 0.0f));
            z_diff_loc += wv;
            z_p_loc += pv;
        }
    }
    float wz_diff = ck_sv_warp_sum(z_diff_loc);
    float wz_p = ck_sv_warp_sum(z_p_loc);
    if (lane == 0) {
        s_wsum[wid] = wz_diff;
        s_wsum_p[wid] = wz_p;
    }
    __syncthreads();

    if (wid == 0) {
        float gz_diff = ck_sv_warp_sum(s_wsum[lane]);
        float gz_p = ck_sv_warp_sum(s_wsum_p[lane]);
        if (lane == 0) {
            bool fb_p = !(gz_diff > 1e-12f) || !isfinite(gz_diff);
            s_use_fallback_p = fb_p ? 1 : 0;
            s_z_tot = fb_p ? gz_p : gz_diff;
            float u = ck_philox4x32_10_u0((uint32_t)row, (uint32_t)rej_pos, 1u, 0u, seed_lo, seed_hi);
            s_target_u = u * s_z_tot;
        }
    }
    __syncthreads();

    const bool use_fb_p = (s_use_fallback_p != 0);
    const float target_u = s_target_u;
    float running = 0.0f;
    for (int tile_base = 0; tile_base < V8; tile_base += 1024) {
        int i = tile_base + tid;
        float w8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float t_sum = 0.0f;
        int last_pos_u = -1;
        if (i < V8) {
            uint4 tv = __ldg(tp4 + i);
            uint4 qv = use_fb_p ? make_uint4(0u, 0u, 0u, 0u) : __ldg(qp4 + i);
            float ps[8] = {
                ck_sv_bf16_lo(tv.x) * inv_temp, ck_sv_bf16_hi(tv.x) * inv_temp,
                ck_sv_bf16_lo(tv.y) * inv_temp, ck_sv_bf16_hi(tv.y) * inv_temp,
                ck_sv_bf16_lo(tv.z) * inv_temp, ck_sv_bf16_hi(tv.z) * inv_temp,
                ck_sv_bf16_lo(tv.w) * inv_temp, ck_sv_bf16_hi(tv.w) * inv_temp
            };
            float qs[8] = {
                ck_sv_bf16_lo(qv.x) * inv_temp, ck_sv_bf16_hi(qv.x) * inv_temp,
                ck_sv_bf16_lo(qv.y) * inv_temp, ck_sv_bf16_hi(qv.y) * inv_temp,
                ck_sv_bf16_lo(qv.z) * inv_temp, ck_sv_bf16_hi(qv.z) * inv_temp,
                ck_sv_bf16_lo(qv.w) * inv_temp, ck_sv_bf16_hi(qv.w) * inv_temp
            };
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int32_t tok_id = i * 8 + u;
                bool in_nuc = (tie_max_id < 0)
                    ? isfinite(ps[u])
                    : (isfinite(ps[u]) && ((ps[u] > thr_strict_p) || (ps[u] >= thr_p && tok_id <= tie_max_id)));
                float pv = in_nuc ? expf((ps[u] - max_p) - log_sum_p) : 0.0f;
                float wv = use_fb_p ? pv : fmaxf(0.0f, pv - (isfinite(qs[u]) ? expf((qs[u] - max_q) - log_sum_q) : 0.0f));
                w8[u] = wv;
                t_sum += wv;
                if (wv > 0.0f) {
                    last_pos_u = u;
                }
            }
            if (last_pos_u >= 0) {
                atomicMax(&s_last_pos_tok, i * 8 + last_pos_u);
            }
        }
        float w_scan = t_sum;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float prev = __shfl_up_sync(0xFFFFFFFFu, w_scan, d);
            if (lane >= d) w_scan += prev;
        }
        if (lane == 31) s_wsum[wid] = w_scan;
        __syncthreads();
        if (wid == 0) {
            float b_scan = s_wsum[lane];
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float prev = __shfl_up_sync(0xFFFFFFFFu, b_scan, d);
                if (lane >= d) b_scan += prev;
            }
            s_wsum[lane] = b_scan;
        }
        __syncthreads();

        float tile_tot = s_wsum[31];
        float w_excl = (wid > 0) ? s_wsum[wid - 1] : 0.0f;
        float my_end = running + w_excl + w_scan;
        float my_beg = my_end - t_sum;
        if (i < V8 && t_sum > 0.0f && my_end >= target_u) {
            float cur = my_beg;
            int chosen = i * 8 + last_pos_u;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                cur += w8[u];
                if (w8[u] > 0.0f && cur >= target_u) {
                    chosen = i * 8 + u;
                    break;
                }
            }
            atomicMin(&s_win_tok, chosen);
        }
        running += tile_tot;
        __syncthreads();
        if (s_win_tok < V) break;
    }
    if (tid == 0) {
        resampled_tok[row] = (s_win_tok < V) ? s_win_tok : ((s_last_pos_tok >= 0) ? s_last_pos_tok : 0);
    }
}
"""

SPEC_VERIFY_KERNEL_NAMES = (
    "ck_specverify_l1_lse_accept_sm120",
    "ck_specverify_l2_ballot_resample_sm120",
)


def _get_spec_verify_runtime(device: torch.device | int | None = None):
    return get_nvrtc_module(
        _SPEC_VERIFY_MODULE_KEY,
        src=SPEC_VERIFY_NVRTC_KERNELS_SRC,
        kernel_names=SPEC_VERIFY_KERNEL_NAMES,
        prog_name="spec_verify_sm120_ops.cu",
        device=device,
    )


# =============================================================================
# Validation call rules
# =============================================================================


def _zero_mat_spec_verify_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    target_logits = kwargs.get("target_logits")
    draft_logits = kwargs.get("draft_logits")
    draft_tok_ids = kwargs.get("draft_tok_ids")
    if target_logits is None or draft_logits is None or draft_tok_ids is None:
        return ValidationResult.fail("target_logits", "target_logits, draft_logits, and draft_tok_ids must not be None")
    if tuple(target_logits.shape) != tuple(draft_logits.shape):
        return ValidationResult.fail("draft_logits", "target_logits and draft_logits must have identical shapes")
    c, k, v = target_logits.shape
    if c < 1 or k < 1 or k > 32 or v < 8 or v % 8 != 0:
        return ValidationResult.fail("target_logits", f"expected [C>=1, 1<=K<=32, V%8==0], got {tuple(target_logits.shape)}")
    if tuple(draft_tok_ids.shape) != (c, k):
        return ValidationResult.fail("draft_tok_ids", f"expected {(c, k)}, got {tuple(draft_tok_ids.shape)}")
    q_miss = kwargs.get("q_is_sparse_miss")
    if q_miss is not None and tuple(q_miss.shape) != (c, k):
        return ValidationResult.fail("q_is_sparse_miss", f"expected {(c, k)}, got {tuple(q_miss.shape)}")
    temp = kwargs.get("temperature", 1.0)
    if not (isinstance(temp, (int, float)) and math.isfinite(float(temp)) and float(temp) > 0.0):
        return ValidationResult.fail("temperature", f"temperature must be finite and > 0, got {temp!r}")
    return ValidationResult.ok()


# =============================================================================
# CPU reference (registered strictly on nvrtc_cpu / {"cpu"})
# =============================================================================


def _philox4x32_10_u0_py(c0: int, c1: int, c2: int, c3: int, k0: int, k1: int) -> float:
    m0 = 0xD2511F53
    m1 = 0xCD9E8D57
    w0 = 0x9E3779B9
    w1 = 0xBB67AE85
    mask = 0xFFFFFFFF
    c0 &= mask
    c1 &= mask
    c2 &= mask
    c3 &= mask
    k0 &= mask
    k1 &= mask
    for _ in range(10):
        p0 = m0 * c0
        hi0, lo0 = (p0 >> 32) & mask, p0 & mask
        p1 = m1 * c2
        hi1, lo1 = (p1 >> 32) & mask, p1 & mask
        c0 = (hi1 ^ c1 ^ k0) & mask
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask
        c3 = lo0
        k0 = (k0 + w0) & mask
        k1 = (k1 + w1) & mask
    return float(c0 >> 9) * (1.0 / 8388608.0) + (1.0 / 16777216.0)


def _cpu_zero_mat_spec_verify(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    draft_tok_ids: torch.Tensor,
    *,
    q_is_sparse_miss: torch.Tensor | None = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    inv_temp = 1.0 / float(temperature)
    seed_lo = int(seed) & 0xFFFFFFFF
    seed_hi = (int(seed) >> 32) & 0xFFFFFFFF
    c, k, v = target_logits.shape
    tl = target_logits.to(torch.bfloat16).float() * inv_temp
    dl = draft_logits.to(torch.bfloat16).float() * inv_temp

    accept_flags = torch.zeros((c, k), dtype=torch.uint8)
    accept_prob = torch.zeros((c, k), dtype=torch.float32)
    acc_count = torch.zeros((c,), dtype=torch.int32)
    resampled_tok = torch.zeros((c,), dtype=torch.int32)

    for row in range(c):
        first_rej = k
        row_p_probs: list[torch.Tensor] = []
        row_q_probs: list[torch.Tensor] = []
        for pos in range(k):
            p_logits = tl[row, pos]
            p_max = p_logits.max()
            w_p64 = torch.exp((p_logits - p_max)).double()
            total_w = float(w_p64.sum().item())
            p_vec = (w_p64 / max(total_w, 1e-30)).float()
            if 0.0 < float(top_p) < 1.0 and total_w > 0.0:
                _, sorted_idx = torch.sort(p_logits, descending=True, stable=True)
                sorted_w = w_p64[sorted_idx]
                csum = torch.cumsum(sorted_w, dim=-1)
                keep = (csum - sorted_w) < (float(top_p) * total_w)
                keep[0] = True
                masked_w = torch.zeros_like(w_p64)
                masked_w[sorted_idx[keep]] = w_p64[sorted_idx[keep]]
                p_vec = (masked_w / max(float(masked_w.sum().item()), 1e-30)).float()
            q_vec = torch.softmax(dl[row, pos], dim=-1)
            row_p_probs.append(p_vec)
            row_q_probs.append(q_vec)

            dtok = int(draft_tok_ids[row, pos].item())
            miss = q_is_sparse_miss is not None and bool(q_is_sparse_miss[row, pos].item())
            if not miss and 0 <= dtok < v:
                pv = float(p_vec[dtok].item())
                qv = float(q_vec[dtok].item())
                if pv > 0.0:
                    if qv <= 0.0:
                        ap = 1.0
                        acc = 1
                    else:
                        ap = min(1.0, pv / qv)
                        u = _philox4x32_10_u0_py(row, pos, 0, 0, seed_lo, seed_hi)
                        acc = 1 if u < ap else 0
                    accept_prob[row, pos] = ap
                    accept_flags[row, pos] = acc
            if accept_flags[row, pos].item() == 0 and first_rej == k:
                first_rej = pos

        acc_count[row] = first_rej
        if first_rej >= k:
            # All K drafts accepted: no K+1 bonus row in target_logits [C, K, V];
            # return -1 so the caller samples the bonus token from next-position logits.
            resampled_tok[row] = -1
            continue
        rej_pos = first_rej
        p_ref = row_p_probs[rej_pos]
        diff = torch.clamp(p_ref - row_q_probs[rej_pos], min=0.0)
        z = float(diff.sum().item())
        dist = (diff / z) if z > 1e-12 else p_ref
        u_res = _philox4x32_10_u0_py(row, rej_pos, 1, 0, seed_lo, seed_hi)
        cdf = torch.cumsum(dist, dim=-1)
        idx = int(torch.searchsorted(cdf, torch.tensor(u_res, dtype=torch.float32)).item())
        if idx >= v:
            pos_idx = torch.nonzero(dist > 0.0, as_tuple=False).flatten()
            idx = int(pos_idx[-1].item()) if pos_idx.numel() > 0 else (v - 1)
        resampled_tok[row] = min(max(idx, 0), v - 1)

    return {
        "accept_flags": accept_flags,
        "accept_prob": accept_prob,
        "acc_count": acc_count,
        "resampled_tok": resampled_tok,
    }


# =============================================================================
# NVRTC CUDA implementation (registered strictly on nvrtc_cuda, min_cc=(12, 0))
# =============================================================================


def _ensure_aligned_contiguous(t: torch.Tensor, align: int = 16) -> torch.Tensor:
    c = t.contiguous()
    if int(c.data_ptr()) % align != 0:
        c = c.clone()
    return c


def _cuda_zero_mat_spec_verify(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    draft_tok_ids: torch.Tensor,
    *,
    q_is_sparse_miss: torch.Tensor | None = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    dev = assert_same_cuda_device(target_logits, draft_logits, draft_tok_ids, q_is_sparse_miss)
    c, k, v = int(target_logits.shape[0]), int(target_logits.shape[1]), int(target_logits.shape[2])
    tl = _ensure_aligned_contiguous(target_logits.to(torch.bfloat16), 16)
    dl = _ensure_aligned_contiguous(draft_logits.to(torch.bfloat16), 16)
    dt_i64 = draft_tok_ids.to(torch.int64)
    dt = torch.where((dt_i64 < 0) | (dt_i64 >= v), torch.full_like(dt_i64, -1), dt_i64).to(torch.int32).contiguous()
    miss_t = q_is_sparse_miss.ne(0).to(torch.uint8).contiguous() if q_is_sparse_miss is not None else None
    miss_ptr = int(miss_t.data_ptr()) if miss_t is not None else 0
    inv_temp = 1.0 / float(temperature)
    seed_lo = int(seed) & 0xFFFFFFFF
    seed_hi = (int(seed) >> 32) & 0xFFFFFFFF

    with allocation_context():
        accept_flags = torch.empty((c, k), device=dev, dtype=torch.uint8)
        accept_prob = torch.empty((c, k), device=dev, dtype=torch.float32)
        max_p = torch.empty((c, k), device=dev, dtype=torch.float32)
        log_sum_p = torch.empty((c, k), device=dev, dtype=torch.float32)
        max_q = torch.empty((c, k), device=dev, dtype=torch.float32)
        log_sum_q = torch.empty((c, k), device=dev, dtype=torch.float32)
        thr_p = torch.empty((c, k), device=dev, dtype=torch.float32)
        thr_strict_p = torch.empty((c, k), device=dev, dtype=torch.float32)
        tie_max_id = torch.empty((c, k), device=dev, dtype=torch.int32)
        acc_count = torch.empty((c,), device=dev, dtype=torch.int32)
        resampled_tok = torch.empty((c,), device=dev, dtype=torch.int32)

    rt = _get_spec_verify_runtime(dev)
    rt.launch(
        "ck_specverify_l1_lse_accept_sm120",
        grid=(c * k, 1, 1),
        block=(1024, 1, 1),
        args=[
            ctypes.c_void_p(tl.data_ptr()),
            ctypes.c_void_p(dl.data_ptr()),
            ctypes.c_void_p(dt.data_ptr()),
            ctypes.c_void_p(miss_ptr),
            ctypes.c_void_p(accept_flags.data_ptr()),
            ctypes.c_void_p(accept_prob.data_ptr()),
            ctypes.c_void_p(max_p.data_ptr()),
            ctypes.c_void_p(log_sum_p.data_ptr()),
            ctypes.c_void_p(max_q.data_ptr()),
            ctypes.c_void_p(log_sum_q.data_ptr()),
            ctypes.c_void_p(thr_p.data_ptr()),
            ctypes.c_void_p(thr_strict_p.data_ptr()),
            ctypes.c_void_p(tie_max_id.data_ptr()),
            ctypes.c_int32(c),
            ctypes.c_int32(k),
            ctypes.c_int32(v),
            ctypes.c_float(inv_temp),
            ctypes.c_double(float(top_p)),
            ctypes.c_uint32(seed_lo),
            ctypes.c_uint32(seed_hi),
        ],
    )
    rt.launch(
        "ck_specverify_l2_ballot_resample_sm120",
        grid=(c, 1, 1),
        block=(1024, 1, 1),
        args=[
            ctypes.c_void_p(tl.data_ptr()),
            ctypes.c_void_p(dl.data_ptr()),
            ctypes.c_void_p(accept_flags.data_ptr()),
            ctypes.c_void_p(max_p.data_ptr()),
            ctypes.c_void_p(log_sum_p.data_ptr()),
            ctypes.c_void_p(max_q.data_ptr()),
            ctypes.c_void_p(log_sum_q.data_ptr()),
            ctypes.c_void_p(thr_p.data_ptr()),
            ctypes.c_void_p(thr_strict_p.data_ptr()),
            ctypes.c_void_p(tie_max_id.data_ptr()),
            ctypes.c_void_p(acc_count.data_ptr()),
            ctypes.c_void_p(resampled_tok.data_ptr()),
            ctypes.c_int32(c),
            ctypes.c_int32(k),
            ctypes.c_int32(v),
            ctypes.c_float(inv_temp),
            ctypes.c_uint32(seed_lo),
            ctypes.c_uint32(seed_hi),
        ],
    )
    return {
        "accept_flags": accept_flags,
        "accept_prob": accept_prob,
        "acc_count": acc_count,
        "resampled_tok": resampled_tok,
    }


# =============================================================================
# Backend registration (min_compute_capability=(12, 0) on nvrtc_cuda)
# =============================================================================


def _register_all() -> None:
    params = {
        "target_logits": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(3),)),
        "draft_logits": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(3),)),
        "draft_tok_ids": ParamConstraint(dtypes=frozenset({torch.int32, torch.int64}), shape_rules=(ExactDims(2),)),
    }
    register_nvrtc_op(
        "zero_mat_spec_verify",
        cuda_fn=_cuda_zero_mat_spec_verify,
        cpu_fn=_cpu_zero_mat_spec_verify,
        cuda_constraints=FunctionConstraints(
            params=params,
            default_devices={"cuda"},
            min_compute_capability=(12, 0),
            call_rules=(_zero_mat_spec_verify_call_rule,),
        ),
        cpu_constraints=FunctionConstraints(
            params=params,
            default_devices={"cpu"},
            call_rules=(_zero_mat_spec_verify_call_rule,),
        ),
    )


_register_all()
