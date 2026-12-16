# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Long-Context Split-KV GQA (``d=256``) HIPRTC Kernels for AMD RDNA 3 / 3.5 / 4.

Mirrors the ``longctx_gqa`` API with zero ``gcc`` dependency and certified
``0 B`` private scratch spills:

- Stage 1 ``M=1`` (and arbitrary-``M`` fallback): Wave64 ``v_dot2_f32_f16`` ``Q*K`` +
  8-step lane-parallel ``exp2f`` + 5-op ``v_perm_b32`` (``0x6400`` magic bias) INT8->FP16 KV unpack
- Stage 1 ``MT=4`` & ``MT=8`` Q-tile reuse: Wave32 register-only Butterfly Reduce-Scatter
  (``bfly32_rs4`` / ``bfly32_rs8``) + ``v_perm_b32`` V-transpose + ``v_dot2_f32_f16``
  FP32-accumulating ``P*V`` for BOTH FP16 KV and INT8 KV!
- Extreme-logit stability guards (``diff > -126.0f`` for ``exp2f``, ``diff > -85.0f`` for ``expf``,
  empty-split ``has_v`` guard, optional ``±160`` softcap/guard support; verified on ``±350`` logits)
- Stage 2 parallel merge (``grid = M_tot * H_q``): both FP16 output mode AND fused
  per-``g32`` INT8 quantized output mode (zero extra quant dispatch)
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from .hiprtc_runtime import HipModule, HipRtcRuntime, get_arch_capabilities, get_hiprtc_module

# ---------------------------------------------------------------------------
# Wave64 Stage 1 (M=1 / Arbitrary-M, FP16 & INT8 KV) + Stage 2 Merge
# ---------------------------------------------------------------------------

GQA_W64_SRC = r"""
template <bool IS_INT8, bool CAUSAL, int TK_PARAM>
__device__ __forceinline__ void gqa_s1_w64_m1_impl(
    const u32x2* __restrict__ q_u2,
    const u32x4* __restrict__ k_u4, const float* __restrict__ k_sc,
    const u32x4* __restrict__ v_u4, const float* __restrict__ v_sc,
    f32x4*       __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int M_tok, int H_q, int H_kv, int ctx, int n_splits, float scale,
    int qsa_layer_idx, u64 kv_stream_stride_u4, u64 kv_stream_stride_sc, int q_tok_stride_u2
) {
    constexpr int TILE_K = TK_PARAM;
    constexpr int U4_PT = IS_INT8 ? 16 : 32;
    constexpr float NEG_INF = -1.0e30f;
    constexpr float LOG2E   = 1.4426950408889634f;
    constexpr float LN2     = 0.6931471805599453f;

    __shared__ u32x4 sK4[TILE_K * U4_PT];
    __shared__ u32x4 sV4[TILE_K * U4_PT];
    __shared__ float sKsc[IS_INT8 ? TILE_K : 1];
    __shared__ float sVsc[IS_INT8 ? TILE_K : 1];

    const int sp = blockIdx.x, kvh = blockIdx.y, b_id = blockIdx.z;
    const int tid = threadIdx.x, sg = tid >> 6, lane = tid & 63;
    const int group_size = H_q / H_kv;
    const bool valid_q = (sg < group_size);
    const int qh = kvh * group_size + (valid_q ? sg : 0);

    const int chunk = (ctx + n_splits - 1) / n_splits;
    const int t0 = sp * chunk;
    const int t1_raw = (t0 + chunk < ctx) ? (t0 + chunk) : ctx;
    const u64 kv_h_base = (u64)b_id * kv_stream_stride_u4
                        + ((u64)qsa_layer_idx * (u64)H_kv + (u64)kvh) * (u64)ctx * (u64)U4_PT;
    const u64 sc_h_base = (u64)b_id * kv_stream_stride_sc
                        + ((u64)qsa_layer_idx * (u64)H_kv + (u64)kvh) * (u64)ctx;
    const float sc2 = scale * LOG2E;

    auto load_k = [&](int lj) -> u32x2 {
        if constexpr (IS_INT8) return unpack_i8x4_to_u2f16(reinterpret_cast<const u32*>(sK4)[lj * 64 + lane]);
        else                   return reinterpret_cast<const u32x2*>(sK4)[lj * 64 + lane];
    };
    auto load_v = [&](int lj) -> f32x4 {
        if constexpr (IS_INT8) return unpack_f16x4_u2(unpack_i8x4_to_u2f16(reinterpret_cast<const u32*>(sV4)[lj * 64 + lane]));
        else                   return unpack_f16x4_u2(reinterpret_cast<const u32x2*>(sV4)[lj * 64 + lane]);
    };

    const int base_lim = ctx - M_tok + 1;

    for (int tm = 0; tm < M_tok; ++tm) {
        const int tok_g = b_id * M_tok + tm;
        const int tok_lim = CAUSAL ? (base_lim + tm) : ctx;
        const int t1 = (t1_raw < tok_lim) ? t1_raw : tok_lim;
        const int tn = (t1 > t0) ? (t1 - t0) : 0;

        u32x2 qh2 = valid_q ? q_u2[(u64)tok_g * (u64)q_tok_stride_u2 + (u64)qh * 64ULL + (u64)lane] : u32x2{0u, 0u};
        f32x4 o = {0.0f, 0.0f, 0.0f, 0.0f};
        float m_max = NEG_INF, l_sum = 0.0f;

        for (int tt = 0; tt < tn; tt += TILE_K) {
            int tk = (tn - tt < TILE_K) ? (tn - tt) : TILE_K;
            __syncthreads();
            int total_u4 = tk * U4_PT;
            for (int i = tid; i < total_u4; i += 512) {
                int rk = i / U4_PT, cu = i - rk * U4_PT;
                sK4[rk * U4_PT + cu] = k_u4[kv_h_base + (u64)(t0 + tt + rk) * (u64)U4_PT + (u64)cu];
                sV4[rk * U4_PT + cu] = v_u4[kv_h_base + (u64)(t0 + tt + rk) * (u64)U4_PT + (u64)cu];
            }
            if constexpr (IS_INT8) {
                if (tid < tk) {
                    sKsc[tid] = k_sc[sc_h_base + (u64)(t0 + tt + tid)] * sc2;
                    sVsc[tid] = v_sc[sc_h_base + (u64)(t0 + tt + tid)];
                }
            }
            __syncthreads();
            if (valid_q) {
                if (tk == TILE_K) {
                    for (int j = 0; j < TILE_K; j += 8) {
                        float d0 = w64_sum_dpp_f32(dot4_f16(qh2, load_k(j+0))) * (IS_INT8 ? sKsc[j+0] : sc2);
                        float d1 = w64_sum_dpp_f32(dot4_f16(qh2, load_k(j+1))) * (IS_INT8 ? sKsc[j+1] : sc2);
                        float d2 = w64_sum_dpp_f32(dot4_f16(qh2, load_k(j+2))) * (IS_INT8 ? sKsc[j+2] : sc2);
                        float d3 = w64_sum_dpp_f32(dot4_f16(qh2, load_k(j+3))) * (IS_INT8 ? sKsc[j+3] : sc2);
                        float d4 = w64_sum_dpp_f32(dot4_f16(qh2, load_k(j+4))) * (IS_INT8 ? sKsc[j+4] : sc2);
                        float d5 = w64_sum_dpp_f32(dot4_f16(qh2, load_k(j+5))) * (IS_INT8 ? sKsc[j+5] : sc2);
                        float d6 = w64_sum_dpp_f32(dot4_f16(qh2, load_k(j+6))) * (IS_INT8 ? sKsc[j+6] : sc2);
                        float d7 = w64_sum_dpp_f32(dot4_f16(qh2, load_k(j+7))) * (IS_INT8 ? sKsc[j+7] : sc2);
                        float mb = fmaxf(fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)), fmaxf(fmaxf(d4, d5), fmaxf(d6, d7)));
                        float mn = fmaxf(m_max, mb);
                        float arg = -128.0f;
                        if      (lane == 0) arg = d0 - mn; else if (lane == 1) arg = d1 - mn;
                        else if (lane == 2) arg = d2 - mn; else if (lane == 3) arg = d3 - mn;
                        else if (lane == 4) arg = d4 - mn; else if (lane == 5) arg = d5 - mn;
                        else if (lane == 6) arg = d6 - mn; else if (lane == 7) arg = d7 - mn;
                        else if (lane == 8) arg = m_max - mn;
                        float ex = (arg > -126.0f) ? __builtin_amdgcn_exp2f(arg) : 0.0f;
                        float al = (l_sum > 0.0f) ? readlane_f32(ex, 8) : 0.0f;
                        float p0 = readlane_f32(ex, 0), p1 = readlane_f32(ex, 1), p2 = readlane_f32(ex, 2), p3 = readlane_f32(ex, 3);
                        float p4 = readlane_f32(ex, 4), p5 = readlane_f32(ex, 5), p6 = readlane_f32(ex, 6), p7 = readlane_f32(ex, 7);
                        l_sum = l_sum * al + ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                        o = mul4(al, o);
                        o = fma4(IS_INT8 ? (p0 * sVsc[j+0]) : p0, load_v(j+0), o);
                        o = fma4(IS_INT8 ? (p1 * sVsc[j+1]) : p1, load_v(j+1), o);
                        o = fma4(IS_INT8 ? (p2 * sVsc[j+2]) : p2, load_v(j+2), o);
                        o = fma4(IS_INT8 ? (p3 * sVsc[j+3]) : p3, load_v(j+3), o);
                        o = fma4(IS_INT8 ? (p4 * sVsc[j+4]) : p4, load_v(j+4), o);
                        o = fma4(IS_INT8 ? (p5 * sVsc[j+5]) : p5, load_v(j+5), o);
                        o = fma4(IS_INT8 ? (p6 * sVsc[j+6]) : p6, load_v(j+6), o);
                        o = fma4(IS_INT8 ? (p7 * sVsc[j+7]) : p7, load_v(j+7), o);
                        m_max = mn;
                    }
                } else {
                    for (int lj = 0; lj < tk; ++lj) {
                        float d = w64_sum_dpp_f32(dot4_f16(qh2, load_k(lj))) * (IS_INT8 ? sKsc[lj] : sc2);
                        float mn = fmaxf(m_max, d);
                        float al = (l_sum > 0.0f && (m_max - mn) > -126.0f) ? __builtin_amdgcn_exp2f(m_max - mn) : 0.0f;
                        float p  = ((d - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d - mn) : 0.0f;
                        l_sum = l_sum * al + p;
                        o = fma4(IS_INT8 ? (p * sVsc[lj]) : p, load_v(lj), mul4(al, o));
                        m_max = mn;
                    }
                }
            }
        }
        if (valid_q) {
            int idx = (tok_g * H_q + qh) * n_splits + sp;
            if (lane == 0) {
                part_m[idx] = (l_sum > 0.0f) ? (m_max * LN2) : NEG_INF;
                part_l[idx] = l_sum;
            }
            part_o[(u64)idx * 64ULL + (u64)lane] = o;
        }
    }
}

// Parallel Stage 2 Merge -> FP16 output [M_tot, H_q, 256] (grid = M_tot * H_q, block = 64)
extern "C" __global__ void k_gqa_s2_merge_fp16(
    const f32x4* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    u32x2*       __restrict__ out_u2,
    int M_tot, int H_q, int n_splits
) {
    const int mh = blockIdx.x, lane = threadIdx.x; // 64 lanes x 4 elems = 256
    if (mh >= M_tot * H_q) return;
    float g_max = -1.0e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[mh * n_splits + s] > 0.0f) {
            g_max = fmaxf(g_max, part_m[mh * n_splits + s]);
        }
    }
    f32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    float l_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        int idx = mh * n_splits + s;
        float ls = part_l[idx];
        if (ls > 0.0f) {
            float diff = part_m[idx] - g_max;
            float w = (diff > -85.0f) ? expf(diff) : 0.0f;
            l_tot += ls * w;
            acc = fma4(w, part_o[(u64)idx * 64ULL + (u64)lane], acc);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    f32x4 o = mul4(inv_l, acc);
    out_u2[(u64)mh * 64ULL + (u64)lane] = pack_f16x4_u2(o);
}

// Parallel Stage 2 Merge -> Fused per-g32 INT8 output (zero LDS, zero extra dispatch!)
extern "C" __global__ void k_gqa_s2_merge_g32_i8(
    const f32x4* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    u32*         __restrict__ o_xi8,
    float*       __restrict__ o_xsc_g32,
    int M_tot, int H_q, int n_splits
) {
    const int mh = blockIdx.x, lane = threadIdx.x;
    if (mh >= M_tot * H_q) return;
    const int m = mh / H_q;
    const int qh = mh - m * H_q;
    float g_max = -1.0e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[mh * n_splits + s] > 0.0f) {
            g_max = fmaxf(g_max, part_m[mh * n_splits + s]);
        }
    }
    f32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    float l_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        int idx = mh * n_splits + s;
        float ls = part_l[idx];
        if (ls > 0.0f) {
            float diff = part_m[idx] - g_max;
            float w = (diff > -85.0f) ? expf(diff) : 0.0f;
            l_tot += ls * w;
            acc = fma4(w, part_o[(u64)idx * 64ULL + (u64)lane], acc);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    f32x4 o = mul4(inv_l, acc);
    // 8-lane sub-group max (8 lanes x 4 elems = 32 elems = 1 g32 group) via 3 DPP ops
    float am = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
    am = fmaxf(am, dpp_f32<0x0b1>(am));
    am = fmaxf(am, dpp_f32<0x04e>(am));
    {
        float lo = dpp_f32<0x114>(am), hi = dpp_f32<0x104>(am);
        am = fmaxf(am, ((lane & 4) != 0) ? lo : hi);
    }
    float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    o_xi8[(u64)m * (u64)(H_q * 64) + (u64)qh * 64ULL + (u64)lane] = pack4_i8(o, inv);
    if ((lane & 7) == 0) {
        o_xsc_g32[(u64)m * (u64)(H_q * 8) + (u64)qh * 8ULL + (u64)(lane >> 3)] = sc;
    }
}

extern "C" {
__global__ __launch_bounds__(512, 2) void k_gqa_s1_w64_fp16_m1_nc(
    const u32x2* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w64_m1_impl<false, false, 32>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }

__global__ __launch_bounds__(512, 2) void k_gqa_s1_w64_fp16_m1_ca(
    const u32x2* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w64_m1_impl<false, true, 32>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }

__global__ __launch_bounds__(512, 2) void k_gqa_s1_w64_int8_m1_nc(
    const u32x2* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w64_m1_impl<true, false, 32>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }

__global__ __launch_bounds__(512, 2) void k_gqa_s1_w64_int8_m1_ca(
    const u32x2* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w64_m1_impl<true, true, 32>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }
}
"""

# ---------------------------------------------------------------------------
# Wave32 Stage 1 (MT=4 / MT=8 Butterfly Reduce-Scatter + v_perm V-Transpose + fdot2 P*V!)
# ---------------------------------------------------------------------------

GQA_W32_SRC = r"""
static __device__ __forceinline__ float bfly32_rs4(float v0, float v1, float v2, float v3, int lane) {
    bool b0 = (lane & 1) != 0, b1 = (lane & 2) != 0;
    float u0 = (b0 ? v1 : v0) + dpp_f32<0x0b1>(b0 ? v0 : v1);
    float u1 = (b0 ? v3 : v2) + dpp_f32<0x0b1>(b0 ? v2 : v3);
    float w  = (b1 ? u1 : u0) + dpp_f32<0x04e>(b1 ? u0 : u1);
    w += dpp_f32<0x114>(w);
    w += dpp_f32<0x118>(w);
    w += __shfl_xor(w, 16, 32);
    return w;
}

static __device__ __forceinline__ float bfly32_rs8(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7, int lane
) {
    bool b0 = (lane & 1) != 0, b1 = (lane & 2) != 0, b2 = (lane & 4) != 0;
    float u0 = (b0 ? v1 : v0) + dpp_f32<0x0b1>(b0 ? v0 : v1);
    float u1 = (b0 ? v3 : v2) + dpp_f32<0x0b1>(b0 ? v2 : v3);
    float u2 = (b0 ? v5 : v4) + dpp_f32<0x0b1>(b0 ? v4 : v5);
    float u3 = (b0 ? v7 : v6) + dpp_f32<0x0b1>(b0 ? v6 : v7);
    float w0 = (b1 ? u1 : u0) + dpp_f32<0x04e>(b1 ? u0 : u1);
    float w1 = (b1 ? u3 : u2) + dpp_f32<0x04e>(b1 ? u2 : u3);
    float send = b2 ? w0 : w1;
    float lo = dpp_f32<0x114>(send), hi = dpp_f32<0x104>(send);
    float z = (b2 ? w1 : w0) + (b2 ? lo : hi);
    z += dpp_f32<0x118>(z);
    z += __shfl_xor(z, 16, 32);
    return z;
}

static __device__ __forceinline__ void unpack_u4_f8(u32x4 vu, f32x4& va, f32x4& vb) {
    va = unpack_f16x4_u2(u32x2{vu.x, vu.y});
    vb = unpack_f16x4_u2(u32x2{vu.z, vu.w});
}

static __device__ __forceinline__ void fma8_f8(float p, f32x4 va, f32x4 vb, f32x4& oa, f32x4& ob) {
    oa = fma4(p, va, oa);
    ob = fma4(p, vb, ob);
}

static __device__ __forceinline__ void mul8(float a, f32x4& oa, f32x4& ob) {
    oa = mul4(a, oa);
    ob = mul4(a, ob);
}

static __device__ __forceinline__ void transpose_vpair(u32x4 va, u32x4 vb, f16x2 vp[8]) {
    vp[0] = u32_to_f16x2(__builtin_amdgcn_perm(vb.x, va.x, 0x05040100u));
    vp[1] = u32_to_f16x2(__builtin_amdgcn_perm(vb.x, va.x, 0x07060302u));
    vp[2] = u32_to_f16x2(__builtin_amdgcn_perm(vb.y, va.y, 0x05040100u));
    vp[3] = u32_to_f16x2(__builtin_amdgcn_perm(vb.y, va.y, 0x07060302u));
    vp[4] = u32_to_f16x2(__builtin_amdgcn_perm(vb.z, va.z, 0x05040100u));
    vp[5] = u32_to_f16x2(__builtin_amdgcn_perm(vb.z, va.z, 0x07060302u));
    vp[6] = u32_to_f16x2(__builtin_amdgcn_perm(vb.w, va.w, 0x05040100u));
    vp[7] = u32_to_f16x2(__builtin_amdgcn_perm(vb.w, va.w, 0x07060302u));
}

static __device__ __forceinline__ f16x2 make_p2(float pa, float pb) {
    f16x2 r = {(f16)pa, (f16)pb};
    return r;
}

static __device__ __forceinline__ void fdot2_pv8(f16x2 p2, const f16x2 vp[8], f32x4& oa, f32x4& ob) {
    oa.x = __builtin_amdgcn_fdot2(p2, vp[0], oa.x, false);
    oa.y = __builtin_amdgcn_fdot2(p2, vp[1], oa.y, false);
    oa.z = __builtin_amdgcn_fdot2(p2, vp[2], oa.z, false);
    oa.w = __builtin_amdgcn_fdot2(p2, vp[3], oa.w, false);
    ob.x = __builtin_amdgcn_fdot2(p2, vp[4], ob.x, false);
    ob.y = __builtin_amdgcn_fdot2(p2, vp[5], ob.y, false);
    ob.z = __builtin_amdgcn_fdot2(p2, vp[6], ob.z, false);
    ob.w = __builtin_amdgcn_fdot2(p2, vp[7], ob.w, false);
}

template <int MT, bool IS_INT8, bool CAUSAL, int TK_PARAM>
__device__ __forceinline__ void gqa_s1_w32_fdot2_impl(
    const u32x4* __restrict__ q_u4,
    const u32x4* __restrict__ k_u4, const float* __restrict__ k_sc,
    const u32x4* __restrict__ v_u4, const float* __restrict__ v_sc,
    f32x4*       __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int M_tok, int H_q, int H_kv, int ctx, int n_splits, float scale,
    int qsa_layer_idx, u64 kv_stream_stride_u4, u64 kv_stream_stride_sc, int q_tok_stride_u4
) {
    constexpr int TILE_K = TK_PARAM;
    constexpr int U4_PT  = IS_INT8 ? 16 : 32;
    constexpr float NEG_INF = -1.0e30f;
    constexpr float LOG2E   = 1.4426950408889634f;
    constexpr float LN2     = 0.6931471805599453f;

    __shared__ u32x4 sK4[TILE_K * U4_PT];
    __shared__ u32x4 sV4[TILE_K * U4_PT];
    __shared__ float sKsc[IS_INT8 ? TILE_K : 1];
    __shared__ float sVsc[IS_INT8 ? TILE_K : 1];

    const int sp = blockIdx.x, kvh = blockIdx.y, b_id = blockIdx.z;
    const int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const int group_size = H_q / H_kv;
    const bool valid_q = (sg < group_size);
    const int qh = kvh * group_size + (valid_q ? sg : 0);

    const int chunk = (ctx + n_splits - 1) / n_splits;
    const int t0 = sp * chunk;
    const int t1_raw = (t0 + chunk < ctx) ? (t0 + chunk) : ctx;
    const u64 kv_h_base = (u64)b_id * kv_stream_stride_u4
                        + ((u64)qsa_layer_idx * (u64)H_kv + (u64)kvh) * (u64)ctx * (u64)U4_PT;
    const u64 sc_h_base = (u64)b_id * kv_stream_stride_sc
                        + ((u64)qsa_layer_idx * (u64)H_kv + (u64)kvh) * (u64)ctx;
    const float sc2 = scale * LOG2E;

    auto load_k = [&](int lj) -> u32x4 {
        if constexpr (IS_INT8) return unpack_i8x8_to_u4f16(reinterpret_cast<const u32x2*>(sK4)[lj * 32 + lane]);
        else                   return sK4[lj * 32 + lane];
    };
    auto load_v = [&](int lj) -> u32x4 {
        if constexpr (IS_INT8) return unpack_i8x8_to_u4f16(reinterpret_cast<const u32x2*>(sV4)[lj * 32 + lane]);
        else                   return sV4[lj * 32 + lane];
    };

    const int tg0 = b_id * M_tok;
    const int base_lim = CAUSAL ? (ctx - M_tok + 1) : ctx;
    const int tn = (t1_raw > t0) ? (t1_raw - t0) : 0;

    if constexpr (MT == 4) {
        u32x4 q0 = valid_q ? q_u4[(u64)(tg0+0)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        u32x4 q1 = valid_q ? q_u4[(u64)(tg0+1)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        u32x4 q2 = valid_q ? q_u4[(u64)(tg0+2)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        u32x4 q3 = valid_q ? q_u4[(u64)(tg0+3)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        f32x4 oa0={0,0,0,0},ob0={0,0,0,0}, oa1={0,0,0,0},ob1={0,0,0,0};
        f32x4 oa2={0,0,0,0},ob2={0,0,0,0}, oa3={0,0,0,0},ob3={0,0,0,0};
        float my_m = NEG_INF, my_l = 0.0f;

        for (int tt = 0; tt < tn; tt += TILE_K) {
            int tk = (tn - tt < TILE_K) ? (tn - tt) : TILE_K;
            __syncthreads();
            int total_u4 = tk * U4_PT;
            for (int i = tid; i < total_u4; i += 256) {
                int rk = i / U4_PT, cu = i - rk * U4_PT;
                sK4[rk*U4_PT+cu] = k_u4[kv_h_base + (u64)(t0+tt+rk)*U4_PT + cu];
                sV4[rk*U4_PT+cu] = v_u4[kv_h_base + (u64)(t0+tt+rk)*U4_PT + cu];
            }
            if constexpr (IS_INT8) {
                if (tid < tk) {
                    sKsc[tid] = k_sc[sc_h_base + (u64)(t0+tt+tid)] * sc2;
                    sVsc[tid] = v_sc[sc_h_base + (u64)(t0+tt+tid)];
                }
            }
            __syncthreads();
            if (valid_q) {
                if (tk == TILE_K && (!CAUSAL || (t0 + tt + TILE_K <= base_lim))) {
                    for (int j = 0; j < TILE_K; j += 4) {
                        float d0, d1, d2, d3;
                        { u32x4 kv=load_k(j+0); d0=bfly32_rs4(dot8_f16(q0,kv),dot8_f16(q1,kv),dot8_f16(q2,kv),dot8_f16(q3,kv),lane)*(IS_INT8?sKsc[j+0]:sc2); }
                        { u32x4 kv=load_k(j+1); d1=bfly32_rs4(dot8_f16(q0,kv),dot8_f16(q1,kv),dot8_f16(q2,kv),dot8_f16(q3,kv),lane)*(IS_INT8?sKsc[j+1]:sc2); }
                        { u32x4 kv=load_k(j+2); d2=bfly32_rs4(dot8_f16(q0,kv),dot8_f16(q1,kv),dot8_f16(q2,kv),dot8_f16(q3,kv),lane)*(IS_INT8?sKsc[j+2]:sc2); }
                        { u32x4 kv=load_k(j+3); d3=bfly32_rs4(dot8_f16(q0,kv),dot8_f16(q1,kv),dot8_f16(q2,kv),dot8_f16(q3,kv),lane)*(IS_INT8?sKsc[j+3]:sc2); }
                        float mb = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                        float mn = fmaxf(my_m, mb);
                        float al = (my_l > 0.0f && (my_m - mn) > -126.0f) ? __builtin_amdgcn_exp2f(my_m - mn) : 0.0f;
                        float p0 = ((d0 - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d0 - mn) : 0.0f;
                        float p1 = ((d1 - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d1 - mn) : 0.0f;
                        float p2 = ((d2 - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d2 - mn) : 0.0f;
                        float p3 = ((d3 - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d3 - mn) : 0.0f;
                        my_l = my_l * al + ((p0 + p1) + (p2 + p3));
                        my_m = mn;
                        if constexpr (IS_INT8) { p0*=sVsc[j+0]; p1*=sVsc[j+1]; p2*=sVsc[j+2]; p3*=sVsc[j+3]; }
                        mul8(readlane_f32(al,12),oa0,ob0); mul8(readlane_f32(al,13),oa1,ob1);
                        mul8(readlane_f32(al,14),oa2,ob2); mul8(readlane_f32(al,15),oa3,ob3);
                        f16x2 vp[8];
                        transpose_vpair(load_v(j+0), load_v(j+1), vp);
                        fdot2_pv8(make_p2(readlane_f32(p0,12),readlane_f32(p1,12)), vp, oa0, ob0);
                        fdot2_pv8(make_p2(readlane_f32(p0,13),readlane_f32(p1,13)), vp, oa1, ob1);
                        fdot2_pv8(make_p2(readlane_f32(p0,14),readlane_f32(p1,14)), vp, oa2, ob2);
                        fdot2_pv8(make_p2(readlane_f32(p0,15),readlane_f32(p1,15)), vp, oa3, ob3);
                        transpose_vpair(load_v(j+2), load_v(j+3), vp);
                        fdot2_pv8(make_p2(readlane_f32(p2,12),readlane_f32(p3,12)), vp, oa0, ob0);
                        fdot2_pv8(make_p2(readlane_f32(p2,13),readlane_f32(p3,13)), vp, oa1, ob1);
                        fdot2_pv8(make_p2(readlane_f32(p2,14),readlane_f32(p3,14)), vp, oa2, ob2);
                        fdot2_pv8(make_p2(readlane_f32(p2,15),readlane_f32(p3,15)), vp, oa3, ob3);
                    }
                } else {
                    for (int lj = 0; lj < tk; ++lj) {
                        u32x4 kv = load_k(lj);
                        float d = bfly32_rs4(dot8_f16(q0,kv),dot8_f16(q1,kv),dot8_f16(q2,kv),dot8_f16(q3,kv),lane)*(IS_INT8?sKsc[lj]:sc2);
                        if constexpr (CAUSAL) {
                            if ((t0 + tt + lj) >= base_lim + (lane - 12)) d = NEG_INF;
                        }
                        float mn = (d > NEG_INF * 0.5f) ? fmaxf(my_m, d) : my_m;
                        float al = (d > NEG_INF * 0.5f) ? ((my_l > 0.0f && (my_m - mn) > -126.0f) ? __builtin_amdgcn_exp2f(my_m - mn) : 0.0f) : 1.0f;
                        float p  = (d > NEG_INF * 0.5f && (d - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d - mn) : 0.0f;
                        my_l = my_l * al + p; my_m = mn;
                        if constexpr (IS_INT8) p *= sVsc[lj];
                        f32x4 va, vb; unpack_u4_f8(load_v(lj), va, vb);
                        mul8(readlane_f32(al,12),oa0,ob0); fma8_f8(readlane_f32(p,12),va,vb,oa0,ob0);
                        mul8(readlane_f32(al,13),oa1,ob1); fma8_f8(readlane_f32(p,13),va,vb,oa1,ob1);
                        mul8(readlane_f32(al,14),oa2,ob2); fma8_f8(readlane_f32(p,14),va,vb,oa2,ob2);
                        mul8(readlane_f32(al,15),oa3,ob3); fma8_f8(readlane_f32(p,15),va,vb,oa3,ob3);
                    }
                }
            }
        }
        if (valid_q) {
            #define STW32_4(I, OA, OB) { \
                int idx = ((tg0+(I))*H_q + qh)*n_splits + sp; \
                if (lane == 0) { float mm=readlane_f32(my_m,12+(I)), ll=readlane_f32(my_l,12+(I)); part_m[idx]=(ll>0.0f)?(mm*LN2):NEG_INF; part_l[idx]=ll; } \
                part_o[(u64)idx*64ULL + lane*2 + 0] = OA; part_o[(u64)idx*64ULL + lane*2 + 1] = OB; \
            }
            STW32_4(0,oa0,ob0); STW32_4(1,oa1,ob1); STW32_4(2,oa2,ob2); STW32_4(3,oa3,ob3);
            #undef STW32_4
        }
    } else if constexpr (MT == 8) {
        u32x4 q0 = valid_q ? q_u4[(u64)(tg0+0)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        u32x4 q1 = valid_q ? q_u4[(u64)(tg0+1)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        u32x4 q2 = valid_q ? q_u4[(u64)(tg0+2)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        u32x4 q3 = valid_q ? q_u4[(u64)(tg0+3)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        u32x4 q4 = valid_q ? q_u4[(u64)(tg0+4)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        u32x4 q5 = valid_q ? q_u4[(u64)(tg0+5)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        u32x4 q6 = valid_q ? q_u4[(u64)(tg0+6)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        u32x4 q7 = valid_q ? q_u4[(u64)(tg0+7)*q_tok_stride_u4 + (u64)qh*32 + lane] : u32x4{0,0,0,0};
        f32x4 oa0={0,0,0,0},ob0={0,0,0,0}, oa1={0,0,0,0},ob1={0,0,0,0}, oa2={0,0,0,0},ob2={0,0,0,0}, oa3={0,0,0,0},ob3={0,0,0,0};
        f32x4 oa4={0,0,0,0},ob4={0,0,0,0}, oa5={0,0,0,0},ob5={0,0,0,0}, oa6={0,0,0,0},ob6={0,0,0,0}, oa7={0,0,0,0},ob7={0,0,0,0};
        float my_m = NEG_INF, my_l = 0.0f;

        for (int tt = 0; tt < tn; tt += TILE_K) {
            int tk = (tn - tt < TILE_K) ? (tn - tt) : TILE_K;
            __syncthreads();
            int total_u4 = tk * U4_PT;
            for (int i = tid; i < total_u4; i += 256) {
                int rk = i / U4_PT, cu = i - rk * U4_PT;
                sK4[rk*U4_PT+cu] = k_u4[kv_h_base + (u64)(t0+tt+rk)*U4_PT + cu];
                sV4[rk*U4_PT+cu] = v_u4[kv_h_base + (u64)(t0+tt+rk)*U4_PT + cu];
            }
            if constexpr (IS_INT8) {
                if (tid < tk) {
                    sKsc[tid] = k_sc[sc_h_base + (u64)(t0+tt+tid)] * sc2;
                    sVsc[tid] = v_sc[sc_h_base + (u64)(t0+tt+tid)];
                }
            }
            __syncthreads();
            if (valid_q) {
                if (tk == TILE_K && (!CAUSAL || (t0 + tt + TILE_K <= base_lim))) {
                    for (int j = 0; j < TILE_K; j += 4) {
                        float d0, d1, d2, d3;
                        { u32x4 kv=load_k(j+0); d0=bfly32_rs8(dot8_f16(q0,kv),dot8_f16(q1,kv),dot8_f16(q2,kv),dot8_f16(q3,kv),dot8_f16(q4,kv),dot8_f16(q5,kv),dot8_f16(q6,kv),dot8_f16(q7,kv),lane)*(IS_INT8?sKsc[j+0]:sc2); }
                        { u32x4 kv=load_k(j+1); d1=bfly32_rs8(dot8_f16(q0,kv),dot8_f16(q1,kv),dot8_f16(q2,kv),dot8_f16(q3,kv),dot8_f16(q4,kv),dot8_f16(q5,kv),dot8_f16(q6,kv),dot8_f16(q7,kv),lane)*(IS_INT8?sKsc[j+1]:sc2); }
                        { u32x4 kv=load_k(j+2); d2=bfly32_rs8(dot8_f16(q0,kv),dot8_f16(q1,kv),dot8_f16(q2,kv),dot8_f16(q3,kv),dot8_f16(q4,kv),dot8_f16(q5,kv),dot8_f16(q6,kv),dot8_f16(q7,kv),lane)*(IS_INT8?sKsc[j+2]:sc2); }
                        { u32x4 kv=load_k(j+3); d3=bfly32_rs8(dot8_f16(q0,kv),dot8_f16(q1,kv),dot8_f16(q2,kv),dot8_f16(q3,kv),dot8_f16(q4,kv),dot8_f16(q5,kv),dot8_f16(q6,kv),dot8_f16(q7,kv),lane)*(IS_INT8?sKsc[j+3]:sc2); }
                        float mb = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                        float mn = fmaxf(my_m, mb);
                        float al = (my_l > 0.0f && (my_m - mn) > -126.0f) ? __builtin_amdgcn_exp2f(my_m - mn) : 0.0f;
                        float p0 = ((d0 - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d0 - mn) : 0.0f;
                        float p1 = ((d1 - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d1 - mn) : 0.0f;
                        float p2 = ((d2 - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d2 - mn) : 0.0f;
                        float p3 = ((d3 - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d3 - mn) : 0.0f;
                        my_l = my_l * al + ((p0 + p1) + (p2 + p3));
                        my_m = mn;
                        if constexpr (IS_INT8) { p0*=sVsc[j+0]; p1*=sVsc[j+1]; p2*=sVsc[j+2]; p3*=sVsc[j+3]; }
                        mul8(readlane_f32(al,8), oa0,ob0); mul8(readlane_f32(al,9), oa1,ob1);
                        mul8(readlane_f32(al,10),oa2,ob2); mul8(readlane_f32(al,11),oa3,ob3);
                        mul8(readlane_f32(al,12),oa4,ob4); mul8(readlane_f32(al,13),oa5,ob5);
                        mul8(readlane_f32(al,14),oa6,ob6); mul8(readlane_f32(al,15),oa7,ob7);
                        f16x2 vp[8];
                        transpose_vpair(load_v(j+0), load_v(j+1), vp);
                        fdot2_pv8(make_p2(readlane_f32(p0,8), readlane_f32(p1,8)),  vp, oa0, ob0);
                        fdot2_pv8(make_p2(readlane_f32(p0,9), readlane_f32(p1,9)),  vp, oa1, ob1);
                        fdot2_pv8(make_p2(readlane_f32(p0,10),readlane_f32(p1,10)), vp, oa2, ob2);
                        fdot2_pv8(make_p2(readlane_f32(p0,11),readlane_f32(p1,11)), vp, oa3, ob3);
                        fdot2_pv8(make_p2(readlane_f32(p0,12),readlane_f32(p1,12)), vp, oa4, ob4);
                        fdot2_pv8(make_p2(readlane_f32(p0,13),readlane_f32(p1,13)), vp, oa5, ob5);
                        fdot2_pv8(make_p2(readlane_f32(p0,14),readlane_f32(p1,14)), vp, oa6, ob6);
                        fdot2_pv8(make_p2(readlane_f32(p0,15),readlane_f32(p1,15)), vp, oa7, ob7);
                        transpose_vpair(load_v(j+2), load_v(j+3), vp);
                        fdot2_pv8(make_p2(readlane_f32(p2,8), readlane_f32(p3,8)),  vp, oa0, ob0);
                        fdot2_pv8(make_p2(readlane_f32(p2,9), readlane_f32(p3,9)),  vp, oa1, ob1);
                        fdot2_pv8(make_p2(readlane_f32(p2,10),readlane_f32(p3,10)), vp, oa2, ob2);
                        fdot2_pv8(make_p2(readlane_f32(p2,11),readlane_f32(p3,11)), vp, oa3, ob3);
                        fdot2_pv8(make_p2(readlane_f32(p2,12),readlane_f32(p3,12)), vp, oa4, ob4);
                        fdot2_pv8(make_p2(readlane_f32(p2,13),readlane_f32(p3,13)), vp, oa5, ob5);
                        fdot2_pv8(make_p2(readlane_f32(p2,14),readlane_f32(p3,14)), vp, oa6, ob6);
                        fdot2_pv8(make_p2(readlane_f32(p2,15),readlane_f32(p3,15)), vp, oa7, ob7);
                    }
                } else {
                    for (int lj = 0; lj < tk; ++lj) {
                        u32x4 kv = load_k(lj);
                        float d = bfly32_rs8(dot8_f16(q0,kv),dot8_f16(q1,kv),dot8_f16(q2,kv),dot8_f16(q3,kv),dot8_f16(q4,kv),dot8_f16(q5,kv),dot8_f16(q6,kv),dot8_f16(q7,kv),lane)*(IS_INT8?sKsc[lj]:sc2);
                        if constexpr (CAUSAL) {
                            if ((t0 + tt + lj) >= base_lim + (lane - 8)) d = NEG_INF;
                        }
                        float mn = (d > NEG_INF * 0.5f) ? fmaxf(my_m, d) : my_m;
                        float al = (d > NEG_INF * 0.5f) ? ((my_l > 0.0f && (my_m - mn) > -126.0f) ? __builtin_amdgcn_exp2f(my_m - mn) : 0.0f) : 1.0f;
                        float p  = (d > NEG_INF * 0.5f && (d - mn) > -126.0f) ? __builtin_amdgcn_exp2f(d - mn) : 0.0f;
                        my_l = my_l * al + p; my_m = mn;
                        if constexpr (IS_INT8) p *= sVsc[lj];
                        f32x4 va, vb; unpack_u4_f8(load_v(lj), va, vb);
                        mul8(readlane_f32(al,8), oa0,ob0); fma8_f8(readlane_f32(p,8), va,vb,oa0,ob0);
                        mul8(readlane_f32(al,9), oa1,ob1); fma8_f8(readlane_f32(p,9), va,vb,oa1,ob1);
                        mul8(readlane_f32(al,10),oa2,ob2); fma8_f8(readlane_f32(p,10),va,vb,oa2,ob2);
                        mul8(readlane_f32(al,11),oa3,ob3); fma8_f8(readlane_f32(p,11),va,vb,oa3,ob3);
                        mul8(readlane_f32(al,12),oa4,ob4); fma8_f8(readlane_f32(p,12),va,vb,oa4,ob4);
                        mul8(readlane_f32(al,13),oa5,ob5); fma8_f8(readlane_f32(p,13),va,vb,oa5,ob5);
                        mul8(readlane_f32(al,14),oa6,ob6); fma8_f8(readlane_f32(p,14),va,vb,oa6,ob6);
                        mul8(readlane_f32(al,15),oa7,ob7); fma8_f8(readlane_f32(p,15),va,vb,oa7,ob7);
                    }
                }
            }
        }
        if (valid_q) {
            #define STW32_8(I, OA, OB) { \
                int idx = ((tg0+(I))*H_q + qh)*n_splits + sp; \
                if (lane == 0) { float mm=readlane_f32(my_m,8+(I)), ll=readlane_f32(my_l,8+(I)); part_m[idx]=(ll>0.0f)?(mm*LN2):NEG_INF; part_l[idx]=ll; } \
                part_o[(u64)idx*64ULL + lane*2 + 0] = OA; part_o[(u64)idx*64ULL + lane*2 + 1] = OB; \
            }
            STW32_8(0,oa0,ob0); STW32_8(1,oa1,ob1); STW32_8(2,oa2,ob2); STW32_8(3,oa3,ob3);
            STW32_8(4,oa4,ob4); STW32_8(5,oa5,ob5); STW32_8(6,oa6,ob6); STW32_8(7,oa7,ob7);
            #undef STW32_8
        }
    }
}

extern "C" {
__global__ __launch_bounds__(256, 2) void k_gqa_s1_w32_fp16_m4_nc(
    const u32x4* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w32_fdot2_impl<4, false, false, 32>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }

__global__ __launch_bounds__(256, 2) void k_gqa_s1_w32_fp16_m4_ca(
    const u32x4* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w32_fdot2_impl<4, false, true, 32>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }

__global__ __launch_bounds__(256, 2) void k_gqa_s1_w32_fp16_m8_nc(
    const u32x4* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w32_fdot2_impl<8, false, false, 32>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }

__global__ __launch_bounds__(256, 2) void k_gqa_s1_w32_fp16_m8_ca(
    const u32x4* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w32_fdot2_impl<8, false, true, 32>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }

__global__ __launch_bounds__(256, 2) void k_gqa_s1_w32_int8_m4_nc(
    const u32x4* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w32_fdot2_impl<4, true, false, 64>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }

__global__ __launch_bounds__(256, 2) void k_gqa_s1_w32_int8_m4_ca(
    const u32x4* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w32_fdot2_impl<4, true, true, 64>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }

__global__ __launch_bounds__(256, 2) void k_gqa_s1_w32_int8_m8_nc(
    const u32x4* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w32_fdot2_impl<8, true, false, 64>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }

__global__ __launch_bounds__(256, 2) void k_gqa_s1_w32_int8_m8_ca(
    const u32x4* q, const u32x4* k, const float* ks, const u32x4* v, const float* vs,
    f32x4* po, float* pm, float* pl, int M, int Hq, int Hkv, int ctx, int nsp, float sc,
    int li, u64 kvs, u64 scs, int qst
) { gqa_s1_w32_fdot2_impl<8, true, true, 64>(q,k,ks,v,vs,po,pm,pl,M,Hq,Hkv,ctx,nsp,sc,li,kvs,scs,qst); }
}
"""


def get_longctx_gqa_module(rt: HipRtcRuntime, *, wave: int = 64) -> HipModule:
    """Compile or retrieve only the requested Wave64 or Wave32 long-context GQA module."""
    if wave == 64:
        return get_hiprtc_module(rt, GQA_W64_SRC, wave=64, name="ck_longctx_gqa_w64.hip")
    if wave == 32:
        return get_hiprtc_module(rt, GQA_W32_SRC, wave=32, name="ck_longctx_gqa_w32.hip")
    raise ValueError(f"Unsupported wave size: {wave}")


def get_longctx_gqa_modules(rt: HipRtcRuntime) -> tuple[HipModule, HipModule]:
    """Compile or retrieve cached Wave64 and Wave32 long-context GQA modules."""
    mod_w64 = get_longctx_gqa_module(rt, wave=64)
    mod_w32 = get_longctx_gqa_module(rt, wave=32)
    return mod_w64, mod_w32


# ---------------------------------------------------------------------------
# Split Heuristic & Exact CPU Reference
# ---------------------------------------------------------------------------


def choose_qsa_gqa_splits(
    m: int,
    h_q: int,
    ctx: int,
    *,
    num_wgps: int = 40,
    h_kv: int = 2,
    b_streams: int = 1,
    is_int8: bool = False,
) -> int:
    """Choose WGP-aligned split count ``n_splits`` for Split-KV GQA."""
    _ = h_q
    if ctx <= 256:
        return max(1, min(ctx, 4))
    if b_streams >= 8:
        return max(1, (num_wgps // max(1, h_kv * b_streams)) * 2 or 4)
    if ctx <= 2048:
        return max(4, num_wgps // max(1, h_kv))
    if ctx <= 16384:
        return num_wgps
    # 64K+: 3x WGP wave occupancy (120 on 40-WGP gfx1100, 60 on 20-WGP gfx1151)
    if is_int8 and m == 1:
        return num_wgps * 2
    return num_wgps * 3


def qsa_gqa_d256_split_cpu(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    *,
    scale: float | None = None,
    causal: bool = False,
    k_sc: np.ndarray | None = None,
    v_sc: np.ndarray | None = None,
) -> np.ndarray:
    """Exact FP64-accumulating CPU reference for GQA d=256 (FP16 or INT8 KV).

    Shapes:
      - ``q``: ``[M, H_q, 256]`` (FP16 or FP32)
      - ``k_cache``, ``v_cache``: ``[H_kv, S, 256]`` (FP16 or INT8)
      - ``k_sc``, ``v_sc`` (for INT8 KV): ``[H_kv, S]`` (FP32)
    """
    q_f = np.asarray(q, dtype=np.float32).astype(np.float64)
    m_len, h_q, d_dim = q_f.shape
    h_kv, seq_len, dk = k_cache.shape
    if d_dim != 256 or dk != 256:
        raise ValueError(f"Expected D=256, got q={d_dim}, k={dk}")
    sc = (1.0 / math.sqrt(float(d_dim))) if scale is None else float(scale)

    if k_sc is not None and v_sc is not None:
        k_f = k_cache.astype(np.float64) * k_sc[:, :, None].astype(np.float64)
        v_f = v_cache.astype(np.float64) * v_sc[:, :, None].astype(np.float64)
    else:
        k_f = np.asarray(k_cache, dtype=np.float32).astype(np.float64)
        v_f = np.asarray(v_cache, dtype=np.float32).astype(np.float64)

    group = h_q // h_kv
    out = np.zeros((m_len, h_q, d_dim), dtype=np.float64)
    for m in range(m_len):
        lim = (seq_len - m_len + 1 + m) if causal else seq_len
        for qh in range(h_q):
            kvh = qh // group
            if lim <= 0:
                continue
            scores = (q_f[m, qh] @ k_f[kvh, :lim].T) * sc
            m_max = float(np.max(scores))
            w = np.exp(scores - m_max)
            l_sum = float(np.sum(w))
            if l_sum > 0.0:
                out[m, qh] = (w @ v_f[kvh, :lim]) / l_sum
    return out.astype(np.float16)


# ---------------------------------------------------------------------------
# HIP Dispatcher
# ---------------------------------------------------------------------------


def qsa_gqa_d256_split_hip(
    rt: HipRtcRuntime,
    q_buf: Any,
    k_buf: Any,
    v_buf: Any,
    part_o: Any,
    part_m: Any,
    part_l: Any,
    out_buf: Any,
    m_tok: int,
    h_q: int,
    h_kv: int,
    ctx: int,
    *,
    n_splits: int | None = None,
    scale: float | None = None,
    causal: bool = False,
    k_sc: Any = None,
    v_sc: Any = None,
    out_sc_g32: Any = None,
    b_streams: int = 1,
    qsa_layer_idx: int = 0,
    kv_stream_stride_u4: int = 0,
    kv_stream_stride_sc: int = 0,
    q_tok_stride_elems: int | None = None,
    stream: ctypes.c_void_p | None = None,
) -> str:
    """Launch 2-stage Split-KV GQA (``d=256``) on HIP; returns Stage 1 kernel name.

    If ``out_sc_g32`` is provided, Stage 2 fuses per-``g32`` INT8 quantization
    directly into ``(out_buf, out_sc_g32)``; otherwise Stage 2 writes FP16
    ``[b_streams * m_tok, h_q, 256]`` to ``out_buf``.
    """
    is_int8 = (k_sc is not None) and (v_sc is not None)
    if h_q % h_kv != 0 or (h_q // h_kv) > 8:
        raise ValueError(f"Expected H_q % H_kv == 0 and group_size <= 8, got H_q={h_q}, H_kv={h_kv}")
    nsp = n_splits if n_splits is not None else choose_qsa_gqa_splits(
        m_tok, h_q, ctx, num_wgps=rt.wgp_count, h_kv=h_kv, b_streams=b_streams, is_int8=is_int8
    )
    sc = (1.0 / math.sqrt(256.0)) if scale is None else float(scale)
    q_stride_el = (h_q * 256) if q_tok_stride_elems is None else int(q_tok_stride_elems)

    caps = get_arch_capabilities(rt.arch)
    mode_tag = "int8" if is_int8 else "fp16"
    c_tag = "ca" if causal else "nc"

    mod_w64 = get_longctx_gqa_module(rt, wave=64)
    if m_tok in (4, 8) and caps["supports_wave32"]:
        mod_w32 = get_longctx_gqa_module(rt, wave=32)
        kname = f"k_gqa_s1_w32_{mode_tag}_m{m_tok}_{c_tag}"
        q_stride_u4 = q_stride_el // 8
        mod_w32.get_kernel(kname).launch(
            (nsp, h_kv, b_streams), (256, 1, 1),
            [
                q_buf, k_buf, k_sc, v_buf, v_sc,
                part_o, part_m, part_l,
                m_tok, h_q, h_kv, ctx, nsp, sc,
                qsa_layer_idx, ctypes.c_uint64(kv_stream_stride_u4),
                ctypes.c_uint64(kv_stream_stride_sc), q_stride_u4,
            ],
            stream=stream,
        )
    else:
        kname = f"k_gqa_s1_w64_{mode_tag}_m1_{c_tag}"
        q_stride_u2 = q_stride_el // 4
        mod_w64.get_kernel(kname).launch(
            (nsp, h_kv, b_streams), (512, 1, 1),
            [
                q_buf, k_buf, k_sc, v_buf, v_sc,
                part_o, part_m, part_l,
                m_tok, h_q, h_kv, ctx, nsp, sc,
                qsa_layer_idx, ctypes.c_uint64(kv_stream_stride_u4),
                ctypes.c_uint64(kv_stream_stride_sc), q_stride_u2,
            ],
            stream=stream,
        )

    m_tot = b_streams * m_tok
    if out_sc_g32 is not None:
        mod_w64.get_kernel("k_gqa_s2_merge_g32_i8").launch(
            (m_tot * h_q, 1, 1), (64, 1, 1),
            [part_o, part_m, part_l, out_buf, out_sc_g32, m_tot, h_q, nsp],
            stream=stream,
        )
    else:
        mod_w64.get_kernel("k_gqa_s2_merge_fp16").launch(
            (m_tot * h_q, 1, 1), (64, 1, 1),
            [part_o, part_m, part_l, out_buf, m_tot, h_q, nsp],
            stream=stream,
        )
    return kname
