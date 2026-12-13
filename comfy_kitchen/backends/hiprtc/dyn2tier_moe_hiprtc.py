# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic 2-Tier Grouped MoE (NVFP4-E2M1 + st16x256) & Fused SwiGLU-Quant HIPRTC Kernels.

Mirrors the ``dyn2tier_moe_kernels`` API for AMD RDNA 3 / 3.5 / 4 GPUs with zero
``gcc`` dependency and certified ``0 B`` private scratch spills:

- 19-op hardware ``v_perm_b32`` 8-nibble NVFP4-E2M1 -> packed ``s8x4`` dequantization
- ``16 KiB`` L1D-resident ``ih_lut16[8192]`` state-transition LUT for ``st16x256`` tiles
  (eliminates all quarter-rate ``v_mul_lo_u32`` instructions in the inner loop)
- Unified low-VGPR ``M=1`` grouped kernel + ``M=1`` split-K option + unified general ``M>=1``
- Split Wave64 ``W4`` + Wave32 ``st16`` kernels (single-stream or dual-stream launchable)
- Token-deduplicated ``INDIRECT_X`` activation indexing (avoids scatter/gather copy)
- Fused SwiGLU + selective FWHT-128 + per-``k128`` INT8 quantization bridge
  (``swiglu_quant_k128_grouped_i8_hip``), plus optional fused shared-expert SwiGLU-quant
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
# Shared Device Helpers (E4M3, 19-op v_perm_b32 E2M1, ih_lut16)
# ---------------------------------------------------------------------------

MOE_COMMON_DEV = r"""
static __device__ __forceinline__ float e4m3_to_f32(u32 u8v) {
    u32 sign = (u8v & 0x80u) << 24u;
    if ((u8v & 0x7Fu) == 0x7Fu) {
        return bits_to_f32(sign | 0x7FC00000u);
    }
    u32 exp4 = (u8v >> 3u) & 0xFu;
    u32 man3 = u8v & 0x7u;
    u32 f_bits = sign | ((exp4 + 120u) << 23u) | (man3 << 20u);
    float norm = bits_to_f32(f_bits);
    float sub = bits_to_f32(f32_to_bits((float)man3 * 0.001953125f) | sign);
    return (exp4 == 0u) ? sub : norm;
}

// 19-op hardware v_perm_b32 8-nibble E2M1 -> 2x packed s8x4 (bit-exact!)
static __device__ __forceinline__ u32 e2m1_4bytes_vperm(u32 nib4) {
    u32 sel   = nib4 & 0x07070707u;
    u32 pos4  = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);
    u32 neg4  = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);
    u32 s_sel = (nib4 >> 3u) & 0x01010101u;
    u32 mask  = __builtin_amdgcn_perm(0u, 0x0000FF00u, s_sel);
    return (neg4 & mask) | (pos4 & ~mask);
}

static __device__ __forceinline__ void e2m1_8nib_vperm(u32 p32, u32& w_lo, u32& w_hi) {
    u32 ev = e2m1_4bytes_vperm(p32 & 0x0F0F0F0Fu);
    u32 od = e2m1_4bytes_vperm((p32 >> 4u) & 0x0F0F0F0Fu);
    w_lo = __builtin_amdgcn_perm(od, ev, 0x05010400u);
    w_hi = __builtin_amdgcn_perm(od, ev, 0x07030602u);
}

static __device__ __forceinline__ u32 ih_s8x4_lut(const u16* __restrict__ lut16, u32 idx0, u32 idx1) {
    return (u32)lut16[idx0] | ((u32)lut16[idx1] << 16u);
}
"""

# ---------------------------------------------------------------------------
# Wave64 MoE Kernels (SwiGLU+FWHT+Quant, Unified M=1 & Split-K, General, W4)
# ---------------------------------------------------------------------------

MOE_W64_SRC = MOE_COMMON_DEV + r"""
static __device__ __forceinline__ void fwht128_w64(float& v0, float& v1, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    v0 = a0; v1 = a1;
    #pragma unroll
    for (int mask = 1; mask <= 32; mask <<= 1) {
        float o0 = __shfl_xor(v0, mask, 64);
        float o1 = __shfl_xor(v1, mask, 64);
        bool hi = ((lane & mask) != 0);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    const float inv_s = 0.08838834764831845f;
    v0 *= inv_s; v1 *= inv_s;
}

// Fused SwiGLU + selective FWHT-128 + per-k128 INT8 quant (arbitrary K % 128 == 0)
extern "C" __global__ void k_swiglu_quant_k128_grouped_i8(
    const f32x2* __restrict__ gu_in,    // [T, K] f32x2 (row stride = 2*K floats = K f32x2)
    const i32*   __restrict__ exp_off,  // [E_uniq + 1]
    u32*         __restrict__ out_i8x4, // [T, K/4]
    float*       __restrict__ out_sc,   // [T, K/128]
    int T, int K, int k_w4
) {
    const int n_g128 = K >> 7;
    const int k2 = K >> 1;
    const int k4 = K >> 2;
    const int blk = blockIdx.x;
    const int row = blk / n_g128;
    const int g = blk - row * n_g128;
    if (row >= T) return;
    const int lane = threadIdx.x; // 0..63 (1 Wave64 per k128 group)
    const int w4_end = (k_w4 > 0) ? exp_off[k_w4] : 0;

    u64 base = (u64)row * (u64)K + (u64)g * 64ULL + (u64)lane;
    f32x2 gv = gu_in[base];
    f32x2 uv = gu_in[base + (u64)k2];
    float v0 = silu_f(gv.x) * uv.x;
    float v1 = silu_f(gv.y) * uv.y;
    if (row >= w4_end) {
        fwht128_w64(v0, v1, lane);
    }
    float am = w64_max_dpp_f32(fmaxf(fabsf(v0), fabsf(v1)));
    float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    i32 p16 = q_i8(v0 * inv) | (q_i8(v1 * inv) << 8);
    i32 p16_hi = __builtin_amdgcn_mov_dpp(p16, 0x0b1, 0xf, 0xf, true);
    if ((lane & 1) == 0) {
        out_i8x4[(u64)row * (u64)k4 + (u64)g * 32ULL + (u64)(lane >> 1)] = (u32)(p16 | (p16_hi << 16));
    }
    if (lane == 0) {
        out_sc[(u64)row * (u64)n_g128 + (u64)g] = sc;
    }
}

// Fused MoE SwiGLU-FWHT-Quant + Shared-Expert SwiGLU-Quant in ONE dispatch (K=512 fast path)
extern "C" __global__ void k_swiglu_quant_moe_and_shared_512(
    const f32x2* __restrict__ gu_in,
    const i32*   __restrict__ exp_off,
    u32*         __restrict__ x_dn_i8,
    float*       __restrict__ x_dn_sc,
    int T, int k_w4,
    const u16*   __restrict__ sh_gu_h,
    u32*         __restrict__ xi8_sh,
    float*       __restrict__ xsc_sh,
    int M
) {
    const int blk = blockIdx.x, lane = threadIdx.x; // 64 threads = 1 Wave64
    const int moe_blks = T * 4;
    if (blk < moe_blks) {
        const int row = blk >> 2, g = blk & 3;
        const int w4_end = (k_w4 > 0) ? exp_off[k_w4] : 0;
        u64 base = (u64)row * 512ULL + (u64)g * 64ULL + (u64)lane;
        f32x2 gv = gu_in[base], uv = gu_in[base + 256ULL];
        float v0 = silu_f(gv.x) * uv.x, v1 = silu_f(gv.y) * uv.y;
        if (row >= w4_end) fwht128_w64(v0, v1, lane);
        float am = w64_max_dpp_f32(fmaxf(fabsf(v0), fabsf(v1)));
        float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        i32 p16 = q_i8(v0 * inv) | (q_i8(v1 * inv) << 8);
        i32 p16_hi = __builtin_amdgcn_mov_dpp(p16, 0x0b1, 0xf, 0xf, true);
        if ((lane & 1) == 0) x_dn_i8[(u64)row * 128ULL + (u64)g * 32ULL + (u64)(lane >> 1)] = (u32)(p16 | (p16_hi << 16));
        if (lane == 0) x_dn_sc[(u64)row * 4ULL + (u64)g] = sc;
    } else {
        const int t = blk - moe_blks;
        if (t >= M) return;
        float vals[8];
        float mx = 0.0f;
        u64 b = (u64)t * 1024ULL;
        int d0 = lane * 4, d1 = (lane + 64) * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g = f16_bits_to_f32(sh_gu_h[b + d0 + k]);
            float u = f16_bits_to_f32(sh_gu_h[b + 512 + d0 + k]);
            vals[k] = silu_f(g) * u;
            mx = fmaxf(mx, fabsf(vals[k]));
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g = f16_bits_to_f32(sh_gu_h[b + d1 + k]);
            float u = f16_bits_to_f32(sh_gu_h[b + 512 + d1 + k]);
            vals[4 + k] = silu_f(g) * u;
            mx = fmaxf(mx, fabsf(vals[4 + k]));
        }
        mx = w64_max_dpp_f32(mx);
        float sc = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
        float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        if (lane == 0) xsc_sh[t] = sc;
        u64 ob = (u64)t * 128ULL;
        xi8_sh[ob + lane]      = (u32)(q_i8(vals[0]*inv)|(q_i8(vals[1]*inv)<<8)|(q_i8(vals[2]*inv)<<16)|(q_i8(vals[3]*inv)<<24));
        xi8_sh[ob + lane + 64] = (u32)(q_i8(vals[4]*inv)|(q_i8(vals[5]*inv)<<8)|(q_i8(vals[6]*inv)<<16)|(q_i8(vals[7]*inv)<<24));
    }
}

// st16 16-step inner dot helper using 16 KiB L1D ih_lut16[8192]
template <int REM>
static __device__ __forceinline__ void st16_dot16_lut(
    u32 w0, u32 w1, u32 w2, u32 w3, u32 w4,
    const u16* __restrict__ ih_lut16,
    const u32* __restrict__ x_i8x4,
    u64 xb0, u64 xb1, u32& state, i32& id0, i32& id1
) {
    #define ST16_S(S, E) { \
        u32 _b = (E); \
        u32 _i0 = ((state << 5u) | (_b & 0x1Fu)) & 0x1FFFu; \
        u32 _i1 = (((_i0 & 0xFFu) << 5u) | (_b >> 5u)) & 0x1FFFu; \
        state = _i1 & 0xFFu; \
        u32 _w = ih_s8x4_lut(ih_lut16, _i0, _i1); \
        id0 = dot4_i8(_w, x_i8x4[xb0 + (S)], id0); \
        if constexpr (REM >= 2) id1 = dot4_i8(_w, x_i8x4[xb1 + (S)], id1); \
    }
    ST16_S(0,  ((w0>>0u)&0x3FFu));  ST16_S(1,  ((w0>>10u)&0x3FFu)); ST16_S(2,  ((w0>>20u)&0x3FFu)); ST16_S(3,  (((w0>>30u)|(w1<<2u))&0x3FFu));
    ST16_S(4,  ((w1>>8u)&0x3FFu));  ST16_S(5,  ((w1>>18u)&0x3FFu)); ST16_S(6,  (((w1>>28u)|(w2<<4u))&0x3FFu)); ST16_S(7,  ((w2>>6u)&0x3FFu));
    ST16_S(8,  ((w2>>16u)&0x3FFu)); ST16_S(9,  (((w2>>26u)|(w3<<6u))&0x3FFu)); ST16_S(10, ((w3>>4u)&0x3FFu)); ST16_S(11, ((w3>>14u)&0x3FFu));
    ST16_S(12, (((w3>>24u)|(w4<<8u))&0x3FFu)); ST16_S(13, ((w4>>2u)&0x3FFu)); ST16_S(14, ((w4>>12u)&0x3FFu)); ST16_S(15, ((w4>>22u)&0x3FFu));
    #undef ST16_S
}

// Unified Low-VGPR M=1 Grouped MoE (19-op v_perm_b32 W4 + L1D ih_lut16 st16, M=1 split-K across WGs/waves!)
template <bool INDIRECT_X>
__device__ __forceinline__ void moe_unified_m1_impl(
    const u32x4* __restrict__ x_raw_u4, const float* __restrict__ x_raw_sc,
    const u32*   __restrict__ x_fwh_i8, const float* __restrict__ x_fwh_sc,
    const i32*   __restrict__ tok_idx,  const i32*   __restrict__ exp_off, const i32* __restrict__ exp_ids,
    const u32x4* __restrict__ w4_u4,    const u16*   __restrict__ w4_bs,   const float* __restrict__ w4_gs,
    const u32x4* __restrict__ st_u4,    const u16*   __restrict__ ih_lut16,
    float*       __restrict__ y_out,
    int E_uniq, int k_w4, int N, int K, u64 w4_exp_base, u64 st_exp_base
) {
    __shared__ float sm_st[4][17];
    const int n_rt16 = N >> 4, n_k256 = K >> 8, k_st = E_uniq - k_w4;
    const bool two_tile = (n_k256 == 2) && ((n_rt16 & 1) == 0);
    const int st_blks = two_tile ? (k_st * (n_rt16 >> 1)) : (k_st * n_rt16);
    const int blk = blockIdx.x, sg = threadIdx.x >> 6, lane64 = threadIdx.x & 63;
    const int k_u4 = K >> 4, k4 = K >> 2, n_g128 = K >> 7;

    if (blk >= st_blks) {
        const int n_k32 = K >> 5;
        if (n_k32 == 16) {
            int n_rt8 = N >> 3, w4_blk = blk - st_blks, e = w4_blk / n_rt8, rt8 = w4_blk - e * n_rt8;
            if (e >= k_w4 || rt8 >= n_rt8) return;
            int off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
            if (m_e <= 0) return;
            u64 w4_id = w4_exp_base + (u64)exp_ids[e];
            float gs_half = w4_gs[w4_id] * 0.5f;
            int row = rt8 * 8 + sg * 4 + (lane64 >> 4), g32 = lane64 & 15;
            u64 w_idx = (w4_id * (u64)N + (u64)row) * 16ULL + (u64)g32;
            u32x4 p = w4_u4[w_idx]; u32 sb = (u32)w4_bs[w_idx];
            float wsc_lo = e4m3_to_f32(sb & 0xFFu) * gs_half;
            float wsc_hi = e4m3_to_f32(sb >> 8u) * gs_half;
            int sr = INDIRECT_X ? tok_idx[off0] : off0;
            u64 xb = (u64)sr * (u64)k_u4 + (u64)(g32 << 1);
            u32x4 xv0 = x_raw_u4[xb], xv1 = x_raw_u4[xb + 1];
            float xsc_val = x_raw_sc[(u64)sr * (u64)n_g128 + (u64)(g32 >> 2)];
            u32 t0, t1, t2, t3;
            e2m1_8nib_vperm(p.x, t0, t1); e2m1_8nib_vperm(p.y, t2, t3);
            i32 d0 = dot4_i8(t3, xv0.w, dot4_i8(t2, xv0.z, dot4_i8(t1, xv0.y, dot4_i8(t0, xv0.x, 0))));
            e2m1_8nib_vperm(p.z, t0, t1); e2m1_8nib_vperm(p.w, t2, t3);
            i32 d1 = dot4_i8(t3, xv1.w, dot4_i8(t2, xv1.z, dot4_i8(t1, xv1.y, dot4_i8(t0, xv1.x, 0))));
            float acc = sub16_sum_dpp_f32(fmaf((float)d0, wsc_lo * xsc_val, (float)d1 * (wsc_hi * xsc_val)));
            if (g32 == 15) y_out[(u64)off0 * (u64)N + (u64)row] = acc;
        } else {
            int n_rt2 = N >> 1, w4_blk = blk - st_blks, e = w4_blk / n_rt2, rt2 = w4_blk - e * n_rt2;
            if (e >= k_w4 || rt2 >= n_rt2) return;
            int off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
            if (m_e <= 0) return;
            u64 w4_id = w4_exp_base + (u64)exp_ids[e];
            float gs_half = w4_gs[w4_id] * 0.5f;
            int row = rt2 * 2 + sg;
            int sr = INDIRECT_X ? tok_idx[off0] : off0;
            float acc = 0.0f;
            for (int gk = lane64; gk < n_k32; gk += 64) {
                u64 wb = (w4_id * (u64)N + (u64)row) * (u64)n_k32 + (u64)gk;
                u32x4 p = w4_u4[wb]; u32 sb = (u32)w4_bs[wb];
                float wsc_lo = e4m3_to_f32(sb & 0xFFu) * gs_half;
                float wsc_hi = e4m3_to_f32(sb >> 8u) * gs_half;
                u64 xb = (u64)sr * (u64)k_u4 + (u64)(gk << 1);
                u32x4 xv0 = x_raw_u4[xb], xv1 = x_raw_u4[xb + 1];
                float xsc_val = x_raw_sc[(u64)sr * (u64)n_g128 + (u64)(gk >> 2)];
                u32 t0, t1, t2, t3;
                e2m1_8nib_vperm(p.x, t0, t1); e2m1_8nib_vperm(p.y, t2, t3);
                i32 d0 = dot4_i8(t3, xv0.w, dot4_i8(t2, xv0.z, dot4_i8(t1, xv0.y, dot4_i8(t0, xv0.x, 0))));
                e2m1_8nib_vperm(p.z, t0, t1); e2m1_8nib_vperm(p.w, t2, t3);
                i32 d1 = dot4_i8(t3, xv1.w, dot4_i8(t2, xv1.z, dot4_i8(t1, xv1.y, dot4_i8(t0, xv1.x, 0))));
                acc = fmaf((float)d0, wsc_lo * xsc_val, fmaf((float)d1, wsc_hi * xsc_val, acc));
            }
            float tot = w64_sum_dpp_f32(acc);
            if (lane64 == 0) y_out[(u64)off0 * (u64)N + (u64)row] = tot;
        }
    } else {
        int warp32 = sg * 2 + (lane64 >> 5), lane32 = lane64 & 31, r_in_tile = lane32 >> 1, half_k = lane32 & 1;
        int e_st, rt, kb_init, kb_stride;
        if (two_tile) {
            int np = n_rt16 >> 1; e_st = blk / np; int pair = blk - e_st * np;
            if (e_st >= k_st) return;
            rt = pair * 2 + (warp32 >> 1); kb_init = warp32 & 1; kb_stride = 2;
        } else {
            e_st = blk / n_rt16; rt = blk - e_st * n_rt16;
            if (e_st >= k_st || rt >= n_rt16) return;
            kb_init = warp32; kb_stride = 4;
        }
        int e = k_w4 + e_st, off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
        if (m_e <= 0) return;
        u64 st_id = st_exp_base + (u64)exp_ids[e];
        u64 e_tiles_u4 = st_id * (u64)n_rt16 * (u64)n_k256 * 82ULL;
        int sr0 = INDIRECT_X ? tok_idx[off0] : off0;
        float acc0 = 0.0f;
        for (int kb = kb_init; kb < n_k256; kb += kb_stride) {
            u64 src4 = e_tiles_u4 + ((u64)rt * (u64)n_k256 + (u64)kb) * 82ULL;
            u32x4 v0 = st_u4[src4 + lane32], v1 = st_u4[src4 + 32 + lane32], v2 = st_u4[src4 + 64 + (lane32 >> 1)];
            u32x4 sc4 = st_u4[src4 + 80 + (r_in_tile >> 3)];
            u32 sci = (u32)((r_in_tile >> 1) & 3);
            u32 scu = (sci==0)?sc4.x:((sci==1)?sc4.y:((sci==2)?sc4.z:sc4.w));
            float wsc = bf16_to_f32(((r_in_tile & 1) == 0) ? (scu & 0xFFFFu) : (scu >> 16u));
            int g128 = kb * 2 + half_k;
            u64 xb0 = (u64)sr0 * (u64)k4 + (u64)(g128 * 32);
            u32 w8 = ((lane32 & 1) == 0) ? v2.x : v2.z;
            u32 w9 = ((lane32 & 1) == 0) ? v2.y : v2.w;
            u32 state = 0u; i32 id0 = 0, dum = 0;
            st16_dot16_lut<1>(v0.x,v0.y,v0.z,v0.w,v1.x, ih_lut16, x_fwh_i8, xb0, 0, state, id0, dum);
            st16_dot16_lut<1>(v1.y,v1.z,v1.w,w8,w9,     ih_lut16, x_fwh_i8, xb0+16, 0, state, id0, dum);
            acc0 = fmaf((float)id0, wsc * x_fwh_sc[(u64)sr0 * (u64)n_g128 + (u64)g128], acc0);
        }
        float p0 = acc0 + dpp_f32<0x0b1>(acc0);
        if (half_k == 0) sm_st[warp32][r_in_tile] = p0;
        __syncthreads();
        if (two_tile) {
            if ((warp32 == 0 || warp32 == 2) && lane32 < 16) {
                int oc = ((rt & ~1) + (warp32 >> 1)) * 16 + lane32;
                y_out[(u64)off0 * (u64)N + (u64)oc] = sm_st[warp32][lane32] + sm_st[warp32 + 1][lane32];
            }
        } else {
            if (warp32 == 0 && lane32 < 16) {
                int oc = rt * 16 + lane32;
                y_out[(u64)off0 * (u64)N + (u64)oc] = sm_st[0][lane32] + sm_st[1][lane32] + sm_st[2][lane32] + sm_st[3][lane32];
            }
        }
    }
}

// Unified M=1 Split-K2 (2x WG parallelism along K for W4 K>=2048 & st16 K>=2048 when E_uniq is small!)
template <bool INDIRECT_X>
__device__ __forceinline__ void moe_unified_m1_sk_impl(
    const u32x4* __restrict__ x_raw_u4, const float* __restrict__ x_raw_sc,
    const u32*   __restrict__ x_fwh_i8, const float* __restrict__ x_fwh_sc,
    const i32*   __restrict__ tok_idx,  const i32*   __restrict__ exp_off, const i32* __restrict__ exp_ids,
    const u32x4* __restrict__ w4_u4,    const u16*   __restrict__ w4_bs,   const float* __restrict__ w4_gs,
    const u32x4* __restrict__ st_u4,    const u16*   __restrict__ ih_lut16,
    float*       __restrict__ y_out,
    int E_uniq, int k_w4, int N, int K, u64 w4_exp_base, u64 st_exp_base
) {
    __shared__ float sm_w4[2];
    __shared__ float sm_st[4][17];
    const int n_rt16 = N >> 4, n_k256 = K >> 8, k_st = E_uniq - k_w4;
    const int st_blks = k_st * n_rt16;
    const int blk = blockIdx.x, sg = threadIdx.x >> 6, lane64 = threadIdx.x & 63;
    const int k_u4 = K >> 4, k4 = K >> 2, n_g128 = K >> 7;

    if (blk >= st_blks) {
        // 1 row per WG, 2 Wave64s cooperate across K (Intra-WG Split-K2 for W4!)
        const int n_k32 = K >> 5;
        int w4_blk = blk - st_blks;
        int e = w4_blk / N;
        int row = w4_blk - e * N;
        if (e >= k_w4 || row >= N) return;
        int off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
        if (m_e <= 0) return;
        u64 w4_id = w4_exp_base + (u64)exp_ids[e];
        float gs_half = w4_gs[w4_id] * 0.5f;
        int sr = INDIRECT_X ? tok_idx[off0] : off0;
        float acc = 0.0f;
        for (int gk = sg * 64 + lane64; gk < n_k32; gk += 128) {
            u64 wb = (w4_id * (u64)N + (u64)row) * (u64)n_k32 + (u64)gk;
            u32x4 p = w4_u4[wb]; u32 sb = (u32)w4_bs[wb];
            float wsc_lo = e4m3_to_f32(sb & 0xFFu) * gs_half;
            float wsc_hi = e4m3_to_f32(sb >> 8u) * gs_half;
            u64 xb = (u64)sr * (u64)k_u4 + (u64)(gk << 1);
            u32x4 xv0 = x_raw_u4[xb], xv1 = x_raw_u4[xb + 1];
            float xsc_val = x_raw_sc[(u64)sr * (u64)n_g128 + (u64)(gk >> 2)];
            u32 t0, t1, t2, t3;
            e2m1_8nib_vperm(p.x, t0, t1); e2m1_8nib_vperm(p.y, t2, t3);
            i32 d0 = dot4_i8(t3, xv0.w, dot4_i8(t2, xv0.z, dot4_i8(t1, xv0.y, dot4_i8(t0, xv0.x, 0))));
            e2m1_8nib_vperm(p.z, t0, t1); e2m1_8nib_vperm(p.w, t2, t3);
            i32 d1 = dot4_i8(t3, xv1.w, dot4_i8(t2, xv1.z, dot4_i8(t1, xv1.y, dot4_i8(t0, xv1.x, 0))));
            acc = fmaf((float)d0, wsc_lo * xsc_val, fmaf((float)d1, wsc_hi * xsc_val, acc));
        }
        float part = w64_sum_dpp_f32(acc);
        if (lane64 == 0) sm_w4[sg] = part;
        __syncthreads();
        if (sg == 0 && lane64 == 0) y_out[(u64)off0 * (u64)N + (u64)row] = sm_w4[0] + sm_w4[1];
    } else {
        int warp32 = sg * 2 + (lane64 >> 5), lane32 = lane64 & 31, r_in_tile = lane32 >> 1, half_k = lane32 & 1;
        int e_st = blk / n_rt16, rt = blk - e_st * n_rt16;
        if (e_st >= k_st || rt >= n_rt16) return;
        int e = k_w4 + e_st, off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
        if (m_e <= 0) return;
        u64 st_id = st_exp_base + (u64)exp_ids[e];
        u64 e_tiles_u4 = st_id * (u64)n_rt16 * (u64)n_k256 * 82ULL;
        int sr0 = INDIRECT_X ? tok_idx[off0] : off0;
        float acc0 = 0.0f;
        for (int kb = warp32; kb < n_k256; kb += 4) {
            u64 src4 = e_tiles_u4 + ((u64)rt * (u64)n_k256 + (u64)kb) * 82ULL;
            u32x4 v0 = st_u4[src4 + lane32], v1 = st_u4[src4 + 32 + lane32], v2 = st_u4[src4 + 64 + (lane32 >> 1)];
            u32x4 sc4 = st_u4[src4 + 80 + (r_in_tile >> 3)];
            u32 sci = (u32)((r_in_tile >> 1) & 3);
            u32 scu = (sci==0)?sc4.x:((sci==1)?sc4.y:((sci==2)?sc4.z:sc4.w));
            float wsc = bf16_to_f32(((r_in_tile & 1) == 0) ? (scu & 0xFFFFu) : (scu >> 16u));
            int g128 = kb * 2 + half_k;
            u64 xb0 = (u64)sr0 * (u64)k4 + (u64)(g128 * 32);
            u32 w8 = ((lane32 & 1) == 0) ? v2.x : v2.z;
            u32 w9 = ((lane32 & 1) == 0) ? v2.y : v2.w;
            u32 state = 0u; i32 id0 = 0, dum = 0;
            st16_dot16_lut<1>(v0.x,v0.y,v0.z,v0.w,v1.x, ih_lut16, x_fwh_i8, xb0, 0, state, id0, dum);
            st16_dot16_lut<1>(v1.y,v1.z,v1.w,w8,w9,     ih_lut16, x_fwh_i8, xb0+16, 0, state, id0, dum);
            acc0 = fmaf((float)id0, wsc * x_fwh_sc[(u64)sr0 * (u64)n_g128 + (u64)g128], acc0);
        }
        float p0 = acc0 + dpp_f32<0x0b1>(acc0);
        if (half_k == 0) sm_st[warp32][r_in_tile] = p0;
        __syncthreads();
        if (warp32 == 0 && lane32 < 16) {
            int oc = rt * 16 + lane32;
            y_out[(u64)off0 * (u64)N + (u64)oc] = sm_st[0][lane32] + sm_st[1][lane32] + sm_st[2][lane32] + sm_st[3][lane32];
        }
    }
}

// Unified General Grouped MoE (handles arbitrary m_e >= 0, M >= 1, both W4 and st16 in ONE launch!)
template <bool INDIRECT_X>
__device__ __forceinline__ void moe_unified_gen_impl(
    const u32x4* __restrict__ x_raw_u4, const float* __restrict__ x_raw_sc,
    const u32*   __restrict__ x_fwh_i8, const float* __restrict__ x_fwh_sc,
    const i32*   __restrict__ tok_idx,  const i32*   __restrict__ exp_off, const i32* __restrict__ exp_ids,
    const u32x4* __restrict__ w4_u4,    const u16*   __restrict__ w4_bs,   const float* __restrict__ w4_gs,
    const u32x4* __restrict__ st_u4,    const u16*   __restrict__ ih_lut16,
    float*       __restrict__ y_out,
    int E_uniq, int k_w4, int N, int K, u64 w4_exp_base, u64 st_exp_base
) {
    __shared__ float sm_st[4][2][17];
    const int n_rt16 = N >> 4, n_k256 = K >> 8, k_st = E_uniq - k_w4;
    const bool two_tile = (n_k256 == 2) && ((n_rt16 & 1) == 0);
    const int st_blks = two_tile ? (k_st * (n_rt16 >> 1)) : (k_st * n_rt16);
    const int blk = blockIdx.x, sg = threadIdx.x >> 6, lane64 = threadIdx.x & 63;
    const int k_u4 = K >> 4, k4 = K >> 2, n_g128 = K >> 7;

    if (blk >= st_blks) {
        const int n_k32 = K >> 5;
        if (n_k32 == 16) {
            int n_rt8 = N >> 3, w4_blk = blk - st_blks, e = w4_blk / n_rt8, rt8 = w4_blk - e * n_rt8;
            if (e >= k_w4 || rt8 >= n_rt8) return;
            int off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
            if (m_e <= 0) return;
            u64 w4_id = w4_exp_base + (u64)exp_ids[e];
            float gs_half = w4_gs[w4_id] * 0.5f;
            int row = rt8 * 8 + sg * 4 + (lane64 >> 4), g32 = lane64 & 15;
            u64 w_idx = (w4_id * (u64)N + (u64)row) * 16ULL + (u64)g32;
            u32x4 p = w4_u4[w_idx]; u32 sb = (u32)w4_bs[w_idx];
            float wsc_lo = e4m3_to_f32(sb & 0xFFu) * gs_half;
            float wsc_hi = e4m3_to_f32(sb >> 8u) * gs_half;
            u32 a0,a1,a2,a3,b0,b1,b2,b3;
            e2m1_8nib_vperm(p.x,a0,a1); e2m1_8nib_vperm(p.y,a2,a3);
            e2m1_8nib_vperm(p.z,b0,b1); e2m1_8nib_vperm(p.w,b2,b3);
            int g128 = g32 >> 2, x_u4_off = g32 << 1;
            for (int t = 0; t < m_e; ++t) {
                int sr = INDIRECT_X ? tok_idx[off0 + t] : (off0 + t);
                u64 xb = (u64)sr * (u64)k_u4 + (u64)x_u4_off;
                u32x4 xv0 = x_raw_u4[xb], xv1 = x_raw_u4[xb + 1];
                float xsc_val = x_raw_sc[(u64)sr * (u64)n_g128 + (u64)g128];
                i32 d0 = dot4_i8(a3, xv0.w, dot4_i8(a2, xv0.z, dot4_i8(a1, xv0.y, dot4_i8(a0, xv0.x, 0))));
                i32 d1 = dot4_i8(b3, xv1.w, dot4_i8(b2, xv1.z, dot4_i8(b1, xv1.y, dot4_i8(b0, xv1.x, 0))));
                float acc = sub16_sum_dpp_f32(fmaf((float)d0, wsc_lo*xsc_val, (float)d1*(wsc_hi*xsc_val)));
                if (g32 == 15) y_out[(u64)(off0 + t) * (u64)N + (u64)row] = acc;
            }
        } else {
            int n_rt4 = N >> 2, w4_blk = blk - st_blks, e = w4_blk / n_rt4, rt4 = w4_blk - e * n_rt4;
            if (e >= k_w4 || rt4 >= n_rt4) return;
            int off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
            if (m_e <= 0) return;
            u64 w4_id = w4_exp_base + (u64)exp_ids[e];
            float gs_half = w4_gs[w4_id] * 0.5f;
            int row0 = rt4 * 4 + sg * 2, row1 = row0 + 1;
            if (n_k32 == 64) {
                u64 wb0 = (w4_id * (u64)N + (u64)row0) * 64ULL + (u64)lane64;
                u64 wb1 = (w4_id * (u64)N + (u64)row1) * 64ULL + (u64)lane64;
                u32x4 p0 = w4_u4[wb0], p1 = w4_u4[wb1];
                u32 sb0 = (u32)w4_bs[wb0], sb1 = (u32)w4_bs[wb1];
                float w0_lo = e4m3_to_f32(sb0 & 0xFFu)*gs_half, w0_hi = e4m3_to_f32(sb0 >> 8u)*gs_half;
                float w1_lo = e4m3_to_f32(sb1 & 0xFFu)*gs_half, w1_hi = e4m3_to_f32(sb1 >> 8u)*gs_half;
                u32 a0,a1,a2,a3,b0,b1,b2,b3,c0,c1,c2,c3,d0w,d1w,d2w,d3w;
                e2m1_8nib_vperm(p0.x,a0,a1); e2m1_8nib_vperm(p0.y,a2,a3);
                e2m1_8nib_vperm(p0.z,b0,b1); e2m1_8nib_vperm(p0.w,b2,b3);
                e2m1_8nib_vperm(p1.x,c0,c1); e2m1_8nib_vperm(p1.y,c2,c3);
                e2m1_8nib_vperm(p1.z,d0w,d1w); e2m1_8nib_vperm(p1.w,d2w,d3w);
                int g128 = lane64 >> 2, x_u4_off = lane64 << 1;
                for (int t = 0; t < m_e; ++t) {
                    int sr = INDIRECT_X ? tok_idx[off0 + t] : (off0 + t);
                    u64 xb = (u64)sr * (u64)k_u4 + (u64)x_u4_off;
                    u32x4 xv0 = x_raw_u4[xb], xv1 = x_raw_u4[xb + 1];
                    float xsc_val = x_raw_sc[(u64)sr * (u64)n_g128 + (u64)g128];
                    i32 s0_lo = dot4_i8(a3,xv0.w,dot4_i8(a2,xv0.z,dot4_i8(a1,xv0.y,dot4_i8(a0,xv0.x,0))));
                    i32 s0_hi = dot4_i8(b3,xv1.w,dot4_i8(b2,xv1.z,dot4_i8(b1,xv1.y,dot4_i8(b0,xv1.x,0))));
                    i32 s1_lo = dot4_i8(c3,xv0.w,dot4_i8(c2,xv0.z,dot4_i8(c1,xv0.y,dot4_i8(c0,xv0.x,0))));
                    i32 s1_hi = dot4_i8(d3w,xv1.w,dot4_i8(d2w,xv1.z,dot4_i8(d1w,xv1.y,dot4_i8(d0w,xv1.x,0))));
                    float acc0 = w64_sum_dpp_f32(fmaf((float)s0_lo, w0_lo*xsc_val, (float)s0_hi*(w0_hi*xsc_val)));
                    float acc1 = w64_sum_dpp_f32(fmaf((float)s1_lo, w1_lo*xsc_val, (float)s1_hi*(w1_hi*xsc_val)));
                    if (lane64 == 0) {
                        u64 yb = (u64)(off0 + t) * (u64)N;
                        y_out[yb + row0] = acc0;
                        y_out[yb + row1] = acc1;
                    }
                }
            } else {
                for (int t = 0; t < m_e; ++t) {
                    int sr = INDIRECT_X ? tok_idx[off0 + t] : (off0 + t);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    for (int gk = lane64; gk < n_k32; gk += 64) {
                        u64 wb0 = (w4_id * (u64)N + (u64)row0) * (u64)n_k32 + (u64)gk;
                        u64 wb1 = (w4_id * (u64)N + (u64)row1) * (u64)n_k32 + (u64)gk;
                        u32x4 p0 = w4_u4[wb0], p1 = w4_u4[wb1];
                        u32 sb0 = (u32)w4_bs[wb0], sb1 = (u32)w4_bs[wb1];
                        u64 xb = (u64)sr * (u64)k_u4 + (u64)(gk << 1);
                        u32x4 xv0 = x_raw_u4[xb], xv1 = x_raw_u4[xb + 1];
                        float xsc_val = x_raw_sc[(u64)sr * (u64)n_g128 + (u64)(gk >> 2)];
                        u32 t0,t1,t2,t3;
                        e2m1_8nib_vperm(p0.x,t0,t1); e2m1_8nib_vperm(p0.y,t2,t3);
                        i32 s0_lo = dot4_i8(t3,xv0.w,dot4_i8(t2,xv0.z,dot4_i8(t1,xv0.y,dot4_i8(t0,xv0.x,0))));
                        e2m1_8nib_vperm(p0.z,t0,t1); e2m1_8nib_vperm(p0.w,t2,t3);
                        i32 s0_hi = dot4_i8(t3,xv1.w,dot4_i8(t2,xv1.z,dot4_i8(t1,xv1.y,dot4_i8(t0,xv1.x,0))));
                        acc0 = fmaf((float)s0_lo, e4m3_to_f32(sb0&0xFFu)*gs_half*xsc_val,
                                    fmaf((float)s0_hi, e4m3_to_f32(sb0>>8u)*gs_half*xsc_val, acc0));
                        e2m1_8nib_vperm(p1.x,t0,t1); e2m1_8nib_vperm(p1.y,t2,t3);
                        i32 s1_lo = dot4_i8(t3,xv0.w,dot4_i8(t2,xv0.z,dot4_i8(t1,xv0.y,dot4_i8(t0,xv0.x,0))));
                        e2m1_8nib_vperm(p1.z,t0,t1); e2m1_8nib_vperm(p1.w,t2,t3);
                        i32 s1_hi = dot4_i8(t3,xv1.w,dot4_i8(t2,xv1.z,dot4_i8(t1,xv1.y,dot4_i8(t0,xv1.x,0))));
                        acc1 = fmaf((float)s1_lo, e4m3_to_f32(sb1&0xFFu)*gs_half*xsc_val,
                                    fmaf((float)s1_hi, e4m3_to_f32(sb1>>8u)*gs_half*xsc_val, acc1));
                    }
                    float tot0 = w64_sum_dpp_f32(acc0), tot1 = w64_sum_dpp_f32(acc1);
                    if (lane64 == 0) {
                        u64 yb = (u64)(off0 + t) * (u64)N;
                        y_out[yb + row0] = tot0;
                        y_out[yb + row1] = tot1;
                    }
                }
            }
        }
    } else {
        int warp32 = sg * 2 + (lane64 >> 5), lane32 = lane64 & 31, r_in_tile = lane32 >> 1, half_k = lane32 & 1;
        int e_st, rt, kb_init, kb_stride;
        if (two_tile) {
            int np = n_rt16 >> 1; e_st = blk / np; int pair = blk - e_st * np;
            if (e_st >= k_st) return;
            rt = pair * 2 + (warp32 >> 1); kb_init = warp32 & 1; kb_stride = 2;
        } else {
            e_st = blk / n_rt16; rt = blk - e_st * n_rt16;
            if (e_st >= k_st || rt >= n_rt16) return;
            kb_init = warp32; kb_stride = 4;
        }
        int e = k_w4 + e_st, off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
        if (m_e <= 0) return;
        u64 st_id = st_exp_base + (u64)exp_ids[e];
        u64 e_tiles_u4 = st_id * (u64)n_rt16 * (u64)n_k256 * 82ULL;

        for (int t0 = 0; t0 < m_e; t0 += 2) {
            int rem = (m_e - t0 < 2) ? (m_e - t0) : 2;
            int sr0 = INDIRECT_X ? tok_idx[off0 + t0] : (off0 + t0);
            int sr1 = (rem >= 2) ? (INDIRECT_X ? tok_idx[off0 + t0 + 1] : (off0 + t0 + 1)) : sr0;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int kb = kb_init; kb < n_k256; kb += kb_stride) {
                u64 src4 = e_tiles_u4 + ((u64)rt * (u64)n_k256 + (u64)kb) * 82ULL;
                u32x4 v0 = st_u4[src4 + lane32], v1 = st_u4[src4 + 32 + lane32], v2 = st_u4[src4 + 64 + (lane32 >> 1)];
                u32x4 sc4 = st_u4[src4 + 80 + (r_in_tile >> 3)];
                u32 sci = (u32)((r_in_tile >> 1) & 3);
                u32 scu = (sci==0)?sc4.x:((sci==1)?sc4.y:((sci==2)?sc4.z:sc4.w));
                float wsc = bf16_to_f32(((r_in_tile & 1) == 0) ? (scu & 0xFFFFu) : (scu >> 16u));
                int g128 = kb * 2 + half_k;
                u64 xb0 = (u64)sr0 * (u64)k4 + (u64)(g128 * 32);
                u64 xb1 = (u64)sr1 * (u64)k4 + (u64)(g128 * 32);
                u32 w8 = ((lane32 & 1) == 0) ? v2.x : v2.z;
                u32 w9 = ((lane32 & 1) == 0) ? v2.y : v2.w;
                u32 state = 0u; i32 id0 = 0, id1 = 0;
                if (rem == 1) {
                    st16_dot16_lut<1>(v0.x,v0.y,v0.z,v0.w,v1.x, ih_lut16, x_fwh_i8, xb0, 0, state, id0, id1);
                    st16_dot16_lut<1>(v1.y,v1.z,v1.w,w8,w9,     ih_lut16, x_fwh_i8, xb0+16, 0, state, id0, id1);
                    acc0 = fmaf((float)id0, wsc * x_fwh_sc[(u64)sr0 * (u64)n_g128 + (u64)g128], acc0);
                } else {
                    st16_dot16_lut<2>(v0.x,v0.y,v0.z,v0.w,v1.x, ih_lut16, x_fwh_i8, xb0, xb1, state, id0, id1);
                    st16_dot16_lut<2>(v1.y,v1.z,v1.w,w8,w9,     ih_lut16, x_fwh_i8, xb0+16, xb1+16, state, id0, id1);
                    acc0 = fmaf((float)id0, wsc * x_fwh_sc[(u64)sr0 * (u64)n_g128 + (u64)g128], acc0);
                    acc1 = fmaf((float)id1, wsc * x_fwh_sc[(u64)sr1 * (u64)n_g128 + (u64)g128], acc1);
                }
            }
            float p0 = acc0 + dpp_f32<0x0b1>(acc0), p1 = acc1 + dpp_f32<0x0b1>(acc1);
            if (half_k == 0) { sm_st[warp32][0][r_in_tile] = p0; sm_st[warp32][1][r_in_tile] = p1; }
            __syncthreads();
            if (two_tile) {
                if ((warp32 == 0 || warp32 == 2) && lane32 < 16) {
                    int oc = ((rt & ~1) + (warp32 >> 1)) * 16 + lane32;
                    y_out[(u64)(off0 + t0) * (u64)N + (u64)oc] = sm_st[warp32][0][lane32] + sm_st[warp32 + 1][0][lane32];
                    if (rem > 1) y_out[(u64)(off0 + t0 + 1) * (u64)N + (u64)oc] = sm_st[warp32][1][lane32] + sm_st[warp32 + 1][1][lane32];
                }
            } else {
                if (warp32 == 0 && lane32 < 16) {
                    int oc = rt * 16 + lane32;
                    y_out[(u64)(off0 + t0) * (u64)N + (u64)oc] = sm_st[0][0][lane32]+sm_st[1][0][lane32]+sm_st[2][0][lane32]+sm_st[3][0][lane32];
                    if (rem > 1) y_out[(u64)(off0 + t0 + 1) * (u64)N + (u64)oc] = sm_st[0][1][lane32]+sm_st[1][1][lane32]+sm_st[2][1][lane32]+sm_st[3][1][lane32];
                }
            }
            __syncthreads();
        }
    }
}

// Standalone low-VGPR Wave64 W4 tier kernel (pairs with Wave32 st16 kernel)
template <bool INDIRECT_X>
__device__ __forceinline__ void moe_w4_only_impl(
    const u32x4* __restrict__ x_raw_u4, const float* __restrict__ x_raw_sc,
    const i32*   __restrict__ tok_idx,  const i32*   __restrict__ exp_off, const i32* __restrict__ exp_ids,
    const u32x4* __restrict__ w4_u4,    const u16*   __restrict__ w4_bs,   const float* __restrict__ w4_gs,
    float*       __restrict__ y_out,
    int k_w4, int N, int K, u64 w4_exp_base
) {
    const int sg = threadIdx.x >> 6, lane64 = threadIdx.x & 63;
    const int k_u4 = K >> 4, n_g128 = K >> 7, n_k32 = K >> 5;
    if (n_k32 == 16) {
        int n_rt8 = N >> 3, e = blockIdx.x / n_rt8, rt8 = blockIdx.x - e * n_rt8;
        if (e >= k_w4 || rt8 >= n_rt8) return;
        int off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
        if (m_e <= 0) return;
        u64 w4_id = w4_exp_base + (u64)exp_ids[e];
        float gs_half = w4_gs[w4_id] * 0.5f;
        int row = rt8 * 8 + sg * 4 + (lane64 >> 4), g32 = lane64 & 15;
        u64 w_idx = (w4_id * (u64)N + (u64)row) * 16ULL + (u64)g32;
        u32x4 p = w4_u4[w_idx]; u32 sb = (u32)w4_bs[w_idx];
        float wsc_lo = e4m3_to_f32(sb & 0xFFu) * gs_half, wsc_hi = e4m3_to_f32(sb >> 8u) * gs_half;
        u32 a0,a1,a2,a3,b0,b1,b2,b3;
        e2m1_8nib_vperm(p.x,a0,a1); e2m1_8nib_vperm(p.y,a2,a3);
        e2m1_8nib_vperm(p.z,b0,b1); e2m1_8nib_vperm(p.w,b2,b3);
        int g128 = g32 >> 2, x_u4_off = g32 << 1;
        for (int t = 0; t < m_e; ++t) {
            int sr = INDIRECT_X ? tok_idx[off0 + t] : (off0 + t);
            u64 xb = (u64)sr * (u64)k_u4 + (u64)x_u4_off;
            u32x4 xv0 = x_raw_u4[xb], xv1 = x_raw_u4[xb + 1];
            float xsc_val = x_raw_sc[(u64)sr * (u64)n_g128 + (u64)g128];
            i32 d0 = dot4_i8(a3,xv0.w,dot4_i8(a2,xv0.z,dot4_i8(a1,xv0.y,dot4_i8(a0,xv0.x,0))));
            i32 d1 = dot4_i8(b3,xv1.w,dot4_i8(b2,xv1.z,dot4_i8(b1,xv1.y,dot4_i8(b0,xv1.x,0))));
            float acc = sub16_sum_dpp_f32(fmaf((float)d0, wsc_lo*xsc_val, (float)d1*(wsc_hi*xsc_val)));
            if (g32 == 15) y_out[(u64)(off0 + t) * (u64)N + (u64)row] = acc;
        }
    } else {
        int n_rt4 = N >> 2, e = blockIdx.x / n_rt4, rt4 = blockIdx.x - e * n_rt4;
        if (e >= k_w4 || rt4 >= n_rt4) return;
        int off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
        if (m_e <= 0) return;
        u64 w4_id = w4_exp_base + (u64)exp_ids[e];
        float gs_half = w4_gs[w4_id] * 0.5f;
        int row0 = rt4 * 4 + sg * 2, row1 = row0 + 1;
        u64 wb0 = (w4_id * (u64)N + (u64)row0) * (u64)n_k32 + (u64)lane64;
        u64 wb1 = (w4_id * (u64)N + (u64)row1) * (u64)n_k32 + (u64)lane64;
        u32x4 p0 = w4_u4[wb0], p1 = w4_u4[wb1];
        u32 sb0 = (u32)w4_bs[wb0], sb1 = (u32)w4_bs[wb1];
        float w0_lo = e4m3_to_f32(sb0&0xFFu)*gs_half, w0_hi = e4m3_to_f32(sb0>>8u)*gs_half;
        float w1_lo = e4m3_to_f32(sb1&0xFFu)*gs_half, w1_hi = e4m3_to_f32(sb1>>8u)*gs_half;
        u32 a0,a1,a2,a3,b0,b1,b2,b3,c0,c1,c2,c3,d0w,d1w,d2w,d3w;
        e2m1_8nib_vperm(p0.x,a0,a1); e2m1_8nib_vperm(p0.y,a2,a3);
        e2m1_8nib_vperm(p0.z,b0,b1); e2m1_8nib_vperm(p0.w,b2,b3);
        e2m1_8nib_vperm(p1.x,c0,c1); e2m1_8nib_vperm(p1.y,c2,c3);
        e2m1_8nib_vperm(p1.z,d0w,d1w); e2m1_8nib_vperm(p1.w,d2w,d3w);
        int g128 = lane64 >> 2, x_u4_off = lane64 << 1;
        for (int t = 0; t < m_e; ++t) {
            int sr = INDIRECT_X ? tok_idx[off0 + t] : (off0 + t);
            u64 xb = (u64)sr * (u64)k_u4 + (u64)x_u4_off;
            u32x4 xv0 = x_raw_u4[xb], xv1 = x_raw_u4[xb + 1];
            float xsc_val = x_raw_sc[(u64)sr * (u64)n_g128 + (u64)g128];
            i32 s0_lo = dot4_i8(a3,xv0.w,dot4_i8(a2,xv0.z,dot4_i8(a1,xv0.y,dot4_i8(a0,xv0.x,0))));
            i32 s0_hi = dot4_i8(b3,xv1.w,dot4_i8(b2,xv1.z,dot4_i8(b1,xv1.y,dot4_i8(b0,xv1.x,0))));
            i32 s1_lo = dot4_i8(c3,xv0.w,dot4_i8(c2,xv0.z,dot4_i8(c1,xv0.y,dot4_i8(c0,xv0.x,0))));
            i32 s1_hi = dot4_i8(d3w,xv1.w,dot4_i8(d2w,xv1.z,dot4_i8(d1w,xv1.y,dot4_i8(d0w,xv1.x,0))));
            float acc0 = w64_sum_dpp_f32(fmaf((float)s0_lo, w0_lo*xsc_val, (float)s0_hi*(w0_hi*xsc_val)));
            float acc1 = w64_sum_dpp_f32(fmaf((float)s1_lo, w1_lo*xsc_val, (float)s1_hi*(w1_hi*xsc_val)));
            if (lane64 == 0) {
                u64 yb = (u64)(off0 + t) * (u64)N;
                y_out[yb + row0] = acc0;
                y_out[yb + row1] = acc1;
            }
        }
    }
}

extern "C" {
__global__ __launch_bounds__(128, 4) void k_moe_unified_m1_ind(
    const u32x4* xr, const float* xrs, const u32* xf, const float* xfs,
    const i32* ti, const i32* eo, const i32* ei,
    const u32x4* w4u, const u16* w4b, const float* w4g,
    const u32x4* stu, const u16* lut, float* y, int Eu, int kw4, int N, int K, u64 w4b_off, u64 stb_off
) { moe_unified_m1_impl<true>(xr,xrs,xf,xfs,ti,eo,ei,w4u,w4b,w4g,stu,lut,y,Eu,kw4,N,K,w4b_off,stb_off); }

__global__ __launch_bounds__(128, 4) void k_moe_unified_m1_dir(
    const u32x4* xr, const float* xrs, const u32* xf, const float* xfs,
    const i32* ti, const i32* eo, const i32* ei,
    const u32x4* w4u, const u16* w4b, const float* w4g,
    const u32x4* stu, const u16* lut, float* y, int Eu, int kw4, int N, int K, u64 w4b_off, u64 stb_off
) { moe_unified_m1_impl<false>(xr,xrs,xf,xfs,ti,eo,ei,w4u,w4b,w4g,stu,lut,y,Eu,kw4,N,K,w4b_off,stb_off); }

__global__ __launch_bounds__(128, 4) void k_moe_unified_m1_sk_ind(
    const u32x4* xr, const float* xrs, const u32* xf, const float* xfs,
    const i32* ti, const i32* eo, const i32* ei,
    const u32x4* w4u, const u16* w4b, const float* w4g,
    const u32x4* stu, const u16* lut, float* y, int Eu, int kw4, int N, int K, u64 w4b_off, u64 stb_off
) { moe_unified_m1_sk_impl<true>(xr,xrs,xf,xfs,ti,eo,ei,w4u,w4b,w4g,stu,lut,y,Eu,kw4,N,K,w4b_off,stb_off); }

__global__ __launch_bounds__(128, 4) void k_moe_unified_m1_sk_dir(
    const u32x4* xr, const float* xrs, const u32* xf, const float* xfs,
    const i32* ti, const i32* eo, const i32* ei,
    const u32x4* w4u, const u16* w4b, const float* w4g,
    const u32x4* stu, const u16* lut, float* y, int Eu, int kw4, int N, int K, u64 w4b_off, u64 stb_off
) { moe_unified_m1_sk_impl<false>(xr,xrs,xf,xfs,ti,eo,ei,w4u,w4b,w4g,stu,lut,y,Eu,kw4,N,K,w4b_off,stb_off); }

__global__ __launch_bounds__(128, 4) void k_moe_unified_gen_ind(
    const u32x4* xr, const float* xrs, const u32* xf, const float* xfs,
    const i32* ti, const i32* eo, const i32* ei,
    const u32x4* w4u, const u16* w4b, const float* w4g,
    const u32x4* stu, const u16* lut, float* y, int Eu, int kw4, int N, int K, u64 w4b_off, u64 stb_off
) { moe_unified_gen_impl<true>(xr,xrs,xf,xfs,ti,eo,ei,w4u,w4b,w4g,stu,lut,y,Eu,kw4,N,K,w4b_off,stb_off); }

__global__ __launch_bounds__(128, 4) void k_moe_unified_gen_dir(
    const u32x4* xr, const float* xrs, const u32* xf, const float* xfs,
    const i32* ti, const i32* eo, const i32* ei,
    const u32x4* w4u, const u16* w4b, const float* w4g,
    const u32x4* stu, const u16* lut, float* y, int Eu, int kw4, int N, int K, u64 w4b_off, u64 stb_off
) { moe_unified_gen_impl<false>(xr,xrs,xf,xfs,ti,eo,ei,w4u,w4b,w4g,stu,lut,y,Eu,kw4,N,K,w4b_off,stb_off); }

__global__ __launch_bounds__(128, 6) void k_moe_w4_only_ind(
    const u32x4* xr, const float* xrs, const i32* ti, const i32* eo, const i32* ei,
    const u32x4* w4u, const u16* w4b, const float* w4g, float* y, int kw4, int N, int K, u64 w4b_off
) { moe_w4_only_impl<true>(xr,xrs,ti,eo,ei,w4u,w4b,w4g,y,kw4,N,K,w4b_off); }

__global__ __launch_bounds__(128, 6) void k_moe_w4_only_dir(
    const u32x4* xr, const float* xrs, const i32* ti, const i32* eo, const i32* ei,
    const u32x4* w4u, const u16* w4b, const float* w4g, float* y, int kw4, int N, int K, u64 w4b_off
) { moe_w4_only_impl<false>(xr,xrs,ti,eo,ei,w4u,w4b,w4g,y,kw4,N,K,w4b_off); }
}
"""

# ---------------------------------------------------------------------------
# Wave32 st16 MoE Kernel (4 Wave32s/WG, 16 KiB L1D ih_lut16[8192], 0 B spills)
# ---------------------------------------------------------------------------

MOE_ST16_W32_SRC = MOE_COMMON_DEV + r"""
template <int REM>
static __device__ __forceinline__ void st16_w32_dot16(
    u32 w0, u32 w1, u32 w2, u32 w3, u32 w4,
    const u16* __restrict__ ih_lut16,
    const u32* __restrict__ x_i8x4,
    u64 xb0, u64 xb1, u32& state, i32& id0, i32& id1
) {
    #define STW(S, E) { \
        u32 _b = (E); \
        u32 _i0 = ((state << 5u) | (_b & 0x1Fu)) & 0x1FFFu; \
        u32 _i1 = (((_i0 & 0xFFu) << 5u) | (_b >> 5u)) & 0x1FFFu; \
        state = _i1 & 0xFFu; \
        u32 _w = ih_s8x4_lut(ih_lut16, _i0, _i1); \
        id0 = dot4_i8(_w, x_i8x4[xb0 + (S)], id0); \
        if constexpr (REM >= 2) id1 = dot4_i8(_w, x_i8x4[xb1 + (S)], id1); \
    }
    STW(0,  ((w0>>0u)&0x3FFu));  STW(1,  ((w0>>10u)&0x3FFu)); STW(2,  ((w0>>20u)&0x3FFu)); STW(3,  (((w0>>30u)|(w1<<2u))&0x3FFu));
    STW(4,  ((w1>>8u)&0x3FFu));  STW(5,  ((w1>>18u)&0x3FFu)); STW(6,  (((w1>>28u)|(w2<<4u))&0x3FFu)); STW(7,  ((w2>>6u)&0x3FFu));
    STW(8,  ((w2>>16u)&0x3FFu)); STW(9,  (((w2>>26u)|(w3<<6u))&0x3FFu)); STW(10, ((w3>>4u)&0x3FFu)); STW(11, ((w3>>14u)&0x3FFu));
    STW(12, (((w3>>24u)|(w4<<8u))&0x3FFu)); STW(13, ((w4>>2u)&0x3FFu)); STW(14, ((w4>>12u)&0x3FFu)); STW(15, ((w4>>22u)&0x3FFu));
    #undef STW
}

template <bool INDIRECT_X>
__device__ __forceinline__ void moe_st16_w32_impl(
    const u32*   __restrict__ x_fwh_i8, const float* __restrict__ x_fwh_sc,
    const i32*   __restrict__ tok_idx,  const i32*   __restrict__ exp_off, const i32* __restrict__ exp_ids,
    const u32x4* __restrict__ st_u4,    const u16*   __restrict__ ih_lut16,
    float*       __restrict__ y_out,
    int E_uniq, int k_w4, int N, int K, u64 st_exp_base
) {
    __shared__ float sm_st[4][2][17];
    const int n_rt16 = N >> 4, n_k256 = K >> 8, k_st = E_uniq - k_w4;
    const bool two_tile = (n_k256 == 2) && ((n_rt16 & 1) == 0);
    const int warp32 = threadIdx.x >> 5, lane32 = threadIdx.x & 31;
    const int r_in_tile = lane32 >> 1, half_k = lane32 & 1;
    const int k4 = K >> 2, n_g128 = K >> 7;
    int e_st, rt, kb_init, kb_stride;
    if (two_tile) {
        int np = n_rt16 >> 1; e_st = blockIdx.x / np; int pair = blockIdx.x - e_st * np;
        if (e_st >= k_st) return;
        rt = pair * 2 + (warp32 >> 1); kb_init = warp32 & 1; kb_stride = 2;
    } else {
        e_st = blockIdx.x / n_rt16; rt = blockIdx.x - e_st * n_rt16;
        if (e_st >= k_st || rt >= n_rt16) return;
        kb_init = warp32; kb_stride = 4;
    }
    int e = k_w4 + e_st, off0 = exp_off[e], m_e = exp_off[e + 1] - off0;
    if (m_e <= 0) return;
    u64 st_id = st_exp_base + (u64)exp_ids[e];
    u64 e_tiles_u4 = st_id * (u64)n_rt16 * (u64)n_k256 * 82ULL;

    for (int t0 = 0; t0 < m_e; t0 += 2) {
        int rem = (m_e - t0 < 2) ? (m_e - t0) : 2;
        int sr0 = INDIRECT_X ? tok_idx[off0 + t0] : (off0 + t0);
        int sr1 = (rem >= 2) ? (INDIRECT_X ? tok_idx[off0 + t0 + 1] : (off0 + t0 + 1)) : sr0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int kb = kb_init; kb < n_k256; kb += kb_stride) {
            u64 src4 = e_tiles_u4 + ((u64)rt * (u64)n_k256 + (u64)kb) * 82ULL;
            u32x4 v0 = st_u4[src4 + lane32], v1 = st_u4[src4 + 32 + lane32], v2 = st_u4[src4 + 64 + (lane32 >> 1)];
            u32x4 sc4 = st_u4[src4 + 80 + (r_in_tile >> 3)];
            u32 sci = (u32)((r_in_tile >> 1) & 3);
            u32 scu = (sci==0)?sc4.x:((sci==1)?sc4.y:((sci==2)?sc4.z:sc4.w));
            float wsc = bf16_to_f32(((r_in_tile & 1) == 0) ? (scu & 0xFFFFu) : (scu >> 16u));
            int g128 = kb * 2 + half_k;
            u64 xb0 = (u64)sr0 * (u64)k4 + (u64)(g128 * 32);
            u64 xb1 = (u64)sr1 * (u64)k4 + (u64)(g128 * 32);
            u32 w8 = ((lane32 & 1) == 0) ? v2.x : v2.z;
            u32 w9 = ((lane32 & 1) == 0) ? v2.y : v2.w;
            u32 state = 0u; i32 id0 = 0, id1 = 0;
            if (rem == 1) {
                st16_w32_dot16<1>(v0.x,v0.y,v0.z,v0.w,v1.x, ih_lut16, x_fwh_i8, xb0, 0, state, id0, id1);
                st16_w32_dot16<1>(v1.y,v1.z,v1.w,w8,w9,     ih_lut16, x_fwh_i8, xb0+16, 0, state, id0, id1);
                acc0 = fmaf((float)id0, wsc * x_fwh_sc[(u64)sr0 * (u64)n_g128 + (u64)g128], acc0);
            } else {
                st16_w32_dot16<2>(v0.x,v0.y,v0.z,v0.w,v1.x, ih_lut16, x_fwh_i8, xb0, xb1, state, id0, id1);
                st16_w32_dot16<2>(v1.y,v1.z,v1.w,w8,w9,     ih_lut16, x_fwh_i8, xb0+16, xb1+16, state, id0, id1);
                acc0 = fmaf((float)id0, wsc * x_fwh_sc[(u64)sr0 * (u64)n_g128 + (u64)g128], acc0);
                acc1 = fmaf((float)id1, wsc * x_fwh_sc[(u64)sr1 * (u64)n_g128 + (u64)g128], acc1);
            }
        }
        float p0 = acc0 + dpp_f32<0x0b1>(acc0), p1 = acc1 + dpp_f32<0x0b1>(acc1);
        if (half_k == 0) { sm_st[warp32][0][r_in_tile] = p0; sm_st[warp32][1][r_in_tile] = p1; }
        __syncthreads();
        if (two_tile) {
            if ((warp32 == 0 || warp32 == 2) && lane32 < 16) {
                int oc = ((rt & ~1) + (warp32 >> 1)) * 16 + lane32;
                y_out[(u64)(off0 + t0) * (u64)N + (u64)oc] = sm_st[warp32][0][lane32] + sm_st[warp32 + 1][0][lane32];
                if (rem > 1) y_out[(u64)(off0 + t0 + 1) * (u64)N + (u64)oc] = sm_st[warp32][1][lane32] + sm_st[warp32 + 1][1][lane32];
            }
        } else {
            if (warp32 == 0 && lane32 < 16) {
                int oc = rt * 16 + lane32;
                y_out[(u64)(off0 + t0) * (u64)N + (u64)oc] = sm_st[0][0][lane32]+sm_st[1][0][lane32]+sm_st[2][0][lane32]+sm_st[3][0][lane32];
                if (rem > 1) y_out[(u64)(off0 + t0 + 1) * (u64)N + (u64)oc] = sm_st[0][1][lane32]+sm_st[1][1][lane32]+sm_st[2][1][lane32]+sm_st[3][1][lane32];
            }
        }
        __syncthreads();
    }
}

extern "C" {
__global__ __launch_bounds__(128, 6) void k_moe_st16_w32_ind(
    const u32* xf, const float* xfs, const i32* ti, const i32* eo, const i32* ei,
    const u32x4* stu, const u16* lut, float* y, int Eu, int kw4, int N, int K, u64 stb_off
) { moe_st16_w32_impl<true>(xf,xfs,ti,eo,ei,stu,lut,y,Eu,kw4,N,K,stb_off); }

__global__ __launch_bounds__(128, 6) void k_moe_st16_w32_dir(
    const u32* xf, const float* xfs, const i32* ti, const i32* eo, const i32* ei,
    const u32x4* stu, const u16* lut, float* y, int Eu, int kw4, int N, int K, u64 stb_off
) { moe_st16_w32_impl<false>(xf,xfs,ti,eo,ei,stu,lut,y,Eu,kw4,N,K,stb_off); }
}
"""


def get_dyn2tier_moe_module(rt: HipRtcRuntime, *, wave: int = 64) -> HipModule:
    """Compile or retrieve only the requested Wave64 or Wave32 dynamic 2-tier MoE module."""
    if wave == 64:
        return get_hiprtc_module(rt, MOE_W64_SRC, wave=64, name="ck_dyn2tier_moe_w64.hip")
    if wave == 32:
        return get_hiprtc_module(rt, MOE_ST16_W32_SRC, wave=32, name="ck_dyn2tier_moe_w32.hip")
    raise ValueError(f"Unsupported wave size: {wave}")


def get_dyn2tier_moe_modules(rt: HipRtcRuntime) -> tuple[HipModule, HipModule]:
    """Compile or retrieve cached Wave64 and Wave32 dynamic 2-tier MoE modules."""
    mod_w64 = get_dyn2tier_moe_module(rt, wave=64)
    mod_w32 = get_dyn2tier_moe_module(rt, wave=32)
    return mod_w64, mod_w32


# ---------------------------------------------------------------------------
# LUT Builder & Exact CPU References
# ---------------------------------------------------------------------------


def build_ih_lut16() -> np.ndarray:
    """Build the 16 KiB L1D-resident ``ih_lut16[8192]`` state-transition weight LUT."""
    idx = np.arange(8192, dtype=np.uint32)
    m = (idx * np.uint32(0x9E3779B9)) & np.uint32(0xFFFFFFFF)
    h = m ^ (m >> np.uint32(13))
    s2 = (h & np.uint32(0x0F0F0F0F)) + ((h >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
    u6x2 = (s2 & np.uint32(0x00FF00FF)) + ((s2 >> np.uint32(8)) & np.uint32(0x00FF00FF))
    lo = ((u6x2 & np.uint32(0xFF)) + np.uint32(0xE2)) & np.uint32(0xFF)
    hi = (((u6x2 >> np.uint32(16)) & np.uint32(0xFF)) + np.uint32(0xE2)) & np.uint32(0xFF)
    return np.ascontiguousarray((lo | (hi << np.uint32(8))).astype(np.uint16))


def fwht128_cpu(x: np.ndarray) -> np.ndarray:
    """Exact normalized 128-point Fast Walsh-Hadamard Transform along the last dimension."""
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    if orig_shape[-1] % 128 != 0:
        raise ValueError(f"Last dim must be a multiple of 128, got {orig_shape[-1]}")
    v = arr.reshape(-1, 128).copy()
    step = 1
    while step < 128:
        v = v.reshape(-1, 128 // (2 * step), 2, step)
        a = v[:, :, 0, :] + v[:, :, 1, :]
        b = v[:, :, 0, :] - v[:, :, 1, :]
        v = np.stack([a, b], axis=2).reshape(-1, 128)
        step *= 2
    v *= float(1.0 / math.sqrt(128.0))
    return v.reshape(orig_shape)


def quant_act_k128_grouped_i8_cpu(
    x: np.ndarray,
    *,
    apply_fwht: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-k128 symmetric INT8 quantization (optionally after FWHT-128)."""
    x_f = fwht128_cpu(x) if apply_fwht else np.asarray(x, dtype=np.float32)
    m, k = x_f.shape
    n_g = k // 128
    xg = x_f.reshape(m, n_g, 128)
    amax = np.max(np.abs(xg), axis=2)
    sc = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float32)
    inv = np.where(amax > 0.0, 127.0 / amax, 0.0).astype(np.float32)
    q = np.clip(np.rint(xg * inv[:, :, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q.reshape(m, k)), np.ascontiguousarray(sc)


def swiglu_quant_k128_grouped_i8_cpu(
    gu: np.ndarray,
    exp_off: np.ndarray,
    k_w4: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact CPU reference for ``swiglu_quant_k128_grouped_i8_hip``."""
    gu_f = np.asarray(gu, dtype=np.float32)
    t_rows, two_k = gu_f.shape
    k = two_k // 2
    g = gu_f[:, :k]
    u = gu_f[:, k:]
    act = (g / (1.0 + np.exp(-g))) * u
    w4_end = int(exp_off[k_w4]) if k_w4 > 0 else 0
    out_q = np.empty((t_rows, k), dtype=np.int8)
    out_sc = np.empty((t_rows, k // 128), dtype=np.float32)
    if w4_end > 0:
        out_q[:w4_end], out_sc[:w4_end] = quant_act_k128_grouped_i8_cpu(act[:w4_end], apply_fwht=False)
    if w4_end < t_rows:
        out_q[w4_end:], out_sc[w4_end:] = quant_act_k128_grouped_i8_cpu(act[w4_end:], apply_fwht=True)
    return out_q, out_sc


def _e4m3_to_f32_np(u8: np.ndarray) -> np.ndarray:
    u = u8.astype(np.uint32)
    sign = (u & 0x80) << 24
    is_nan = (u & 0x7F) == 0x7F
    exp4 = (u >> 3) & 0xF
    man3 = u & 0x7
    f_bits = (sign | ((exp4 + 120) << 23) | (man3 << 20)).astype(np.uint32)
    norm = f_bits.view(np.float32)
    sub = man3.astype(np.float32) * np.float32(0.001953125)
    sub = np.where(sign != 0, -sub, sub)
    out = np.where(exp4 == 0, sub, norm).astype(np.float32)
    return np.where(is_nan, np.float32(np.nan), out).astype(np.float32)


_E2M1_TABLE_X2 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def _decode_st16_expert_cpu(st_u4_e: np.ndarray, n: int, k: int, lut16: np.ndarray) -> np.ndarray:
    """Decode one expert's st16x256 packed tiles into float32 ``[N, K]`` weights."""
    n_rt16 = n // 16
    n_k256 = k // 256
    tiles = st_u4_e.view(np.uint32).reshape(n_rt16, n_k256, 328)
    w_out = np.zeros((n, k), dtype=np.float32)
    lut_i8 = lut16.view(np.int8).reshape(8192, 2)

    for rt in range(n_rt16):
        for kb in range(n_k256):
            t = tiles[rt, kb]
            sc_u16 = t[320:328].view(np.uint16)
            wsc = (sc_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            for lane32 in range(32):
                r_in = lane32 >> 1
                half_k = lane32 & 1
                v0 = t[lane32 * 4 : lane32 * 4 + 4]
                v1 = t[(32 + lane32) * 4 : (32 + lane32) * 4 + 4]
                v2 = t[(64 + (lane32 >> 1)) * 4 : (64 + (lane32 >> 1)) * 4 + 4]
                w8 = int(v2[0] if (lane32 & 1) == 0 else v2[2])
                w9 = int(v2[1] if (lane32 & 1) == 0 else v2[3])
                words = [int(v0[0]), int(v0[1]), int(v0[2]), int(v0[3]), int(v1[0]),
                         int(v1[1]), int(v1[2]), int(v1[3]), w8, w9]
                row = rt * 16 + r_in
                k_base = kb * 256 + half_k * 128
                scale = float(wsc[r_in])
                state = 0
                for half_idx in range(2):
                    a0, a1, a2, a3, a4 = words[half_idx * 5 : half_idx * 5 + 5]
                    e10 = [
                        (a0 >> 0) & 0x3FF, (a0 >> 10) & 0x3FF, (a0 >> 20) & 0x3FF, ((a0 >> 30) | (a1 << 2)) & 0x3FF,
                        (a1 >> 8) & 0x3FF, (a1 >> 18) & 0x3FF, ((a1 >> 28) | (a2 << 4)) & 0x3FF, (a2 >> 6) & 0x3FF,
                        (a2 >> 16) & 0x3FF, ((a2 >> 26) | (a3 << 6)) & 0x3FF, (a3 >> 4) & 0x3FF, (a3 >> 14) & 0x3FF,
                        ((a3 >> 24) | (a4 << 8)) & 0x3FF, (a4 >> 2) & 0x3FF, (a4 >> 12) & 0x3FF, (a4 >> 22) & 0x3FF,
                    ]
                    for s, b10 in enumerate(e10):
                        idx0 = ((state << 5) | (b10 & 0x1F)) & 0x1FFF
                        idx1 = (((idx0 & 0xFF) << 5) | (b10 >> 5)) & 0x1FFF
                        state = idx1 & 0xFF
                        c = k_base + half_idx * 64 + s * 4
                        w_out[row, c + 0] = float(lut_i8[idx0, 0]) * scale
                        w_out[row, c + 1] = float(lut_i8[idx0, 1]) * scale
                        w_out[row, c + 2] = float(lut_i8[idx1, 0]) * scale
                        w_out[row, c + 3] = float(lut_i8[idx1, 1]) * scale
    return w_out


def dyn2tier_moe_grouped_dp4a_cpu(
    x_raw_i8: np.ndarray,
    x_raw_sc: np.ndarray,
    x_fwh_i8: np.ndarray,
    x_fwh_sc: np.ndarray,
    tok_idx: np.ndarray | None,
    exp_off: np.ndarray,
    exp_ids: np.ndarray,
    w4_packed: np.ndarray,
    w4_bscale: np.ndarray,
    w4_gscale: np.ndarray,
    st_tiles: np.ndarray,
    k_w4: int,
    n: int,
    k: int,
    *,
    indirect_x: bool = True,
    ih_lut16: np.ndarray | None = None,
) -> np.ndarray:
    """Exact CPU reference for dynamic 2-tier grouped MoE (NVFP4-E2M1 + st16x256)."""
    lut16 = ih_lut16 if ih_lut16 is not None else build_ih_lut16()
    e_uniq = len(exp_ids)
    t_rows = int(exp_off[e_uniq])
    y = np.zeros((t_rows, n), dtype=np.float32)
    n_g128 = k // 128

    # Dequantized per-k128 activations
    xr_f = (x_raw_i8.astype(np.float32).reshape(-1, n_g128, 128) * x_raw_sc[:, :, None]).reshape(-1, k)
    xf_f = (x_fwh_i8.astype(np.float32).reshape(-1, n_g128, 128) * x_fwh_sc[:, :, None]).reshape(-1, k)

    # Tier 0: NVFP4-E2M1 experts (0 .. k_w4-1)
    for e in range(k_w4):
        off0, off1 = int(exp_off[e]), int(exp_off[e + 1])
        if off1 <= off0:
            continue
        eid = int(exp_ids[e])
        p_bytes = w4_packed[eid].view(np.uint8).reshape(n, k // 2)
        lo_n = p_bytes & 0xF
        hi_n = (p_bytes >> 4) & 0xF
        w_int = np.empty((n, k), dtype=np.int8)
        e2m1_lut = np.array(_E2M1_TABLE_X2, dtype=np.int8)
        w_int[:, 0::2] = e2m1_lut[lo_n]
        w_int[:, 1::2] = e2m1_lut[hi_n]
        bs_u8 = w4_bscale[eid].view(np.uint8).reshape(n, k // 16)
        bs_f = _e4m3_to_f32_np(bs_u8) * (float(w4_gscale[eid]) * 0.5)
        w_f = (w_int.astype(np.float32).reshape(n, k // 16, 16) * bs_f[:, :, None]).reshape(n, k)
        for slot in range(off0, off1):
            sr = int(tok_idx[slot]) if (indirect_x and tok_idx is not None) else slot
            y[slot] = xr_f[sr] @ w_f.T

    # Tier 1: st16x256 experts (k_w4 .. e_uniq-1)
    for e in range(k_w4, e_uniq):
        off0, off1 = int(exp_off[e]), int(exp_off[e + 1])
        if off1 <= off0:
            continue
        eid = int(exp_ids[e])
        w_f = _decode_st16_expert_cpu(st_tiles[eid], n, k, lut16)
        for slot in range(off0, off1):
            sr = int(tok_idx[slot]) if (indirect_x and tok_idx is not None) else slot
            y[slot] = xf_f[sr] @ w_f.T

    return y


# ---------------------------------------------------------------------------
# HIP Dispatchers
# ---------------------------------------------------------------------------


def swiglu_quant_k128_grouped_i8_hip(
    rt: HipRtcRuntime,
    gu_in: Any,
    exp_off: Any,
    out_i8x4: Any,
    out_sc: Any,
    t_rows: int,
    k: int,
    k_w4: int,
    *,
    shared_gu: Any = None,
    shared_i8x4: Any = None,
    shared_sc: Any = None,
    m_shared: int = 0,
    stream: ctypes.c_void_p | None = None,
) -> None:
    """Launch fused SwiGLU + selective FWHT-128 + per-k128 INT8 quant (optionally fused with shared expert)."""
    if k % 128 != 0:
        raise ValueError(f"K must be a multiple of 128, got K={k}")
    mod_w64 = get_dyn2tier_moe_module(rt, wave=64)
    if shared_gu is not None and k == 512 and m_shared > 0:
        mod_w64.get_kernel("k_swiglu_quant_moe_and_shared_512").launch(
            (t_rows * 4 + m_shared, 1, 1), (64, 1, 1),
            [gu_in, exp_off, out_i8x4, out_sc, t_rows, k_w4, shared_gu, shared_i8x4, shared_sc, m_shared],
            stream=stream,
        )
    else:
        n_g128 = k >> 7
        mod_w64.get_kernel("k_swiglu_quant_k128_grouped_i8").launch(
            (t_rows * n_g128, 1, 1), (64, 1, 1),
            [gu_in, exp_off, out_i8x4, out_sc, t_rows, k, k_w4],
            stream=stream,
        )


def dyn2tier_moe_grouped_dp4a_hip(
    rt: HipRtcRuntime,
    x_raw_u4: Any,
    x_raw_sc: Any,
    x_fwh_i8: Any,
    x_fwh_sc: Any,
    tok_idx: Any,
    exp_off: Any,
    exp_ids: Any,
    w4_u4: Any,
    w4_bs: Any,
    w4_gs: Any,
    st_u4: Any,
    ih_lut16: Any,
    y_out: Any,
    e_uniq: int,
    k_w4: int,
    n: int,
    k: int,
    *,
    indirect_x: bool = True,
    is_m1: bool = False,
    split_k_m1: bool = False,
    mode: str = "auto",
    w4_exp_base: int = 0,
    st_exp_base: int = 0,
    stream: ctypes.c_void_p | None = None,
    stream_st16: ctypes.c_void_p | None = None,
) -> str:
    """Launch dynamic 2-tier grouped MoE on HIP; returns selected dispatch mode."""
    if n % 16 != 0 or k % 256 != 0:
        raise ValueError(f"Expected N % 16 == 0 and K % 256 == 0, got N={n}, K={k}")
    caps = get_arch_capabilities(rt.arch)
    suf = "ind" if indirect_x else "dir"
    n_rt16 = n >> 4
    n_k256 = k >> 8
    k_st = max(0, e_uniq - k_w4)
    two_tile = (n_k256 == 2) and ((n_rt16 & 1) == 0)
    st_blks = (k_st * (n_rt16 >> 1)) if two_tile else (k_st * n_rt16)
    n_k32 = k >> 5

    chosen = mode
    if chosen == "auto":
        if is_m1:
            chosen = "unified_m1_sk" if (split_k_m1 and k >= 2048) else "unified_m1"
        elif caps["supports_wave32"] and (k == 2048 or k == 512):
            chosen = "split_1stream"
        else:
            chosen = "unified_gen"

    if chosen not in ("unified_m1_sk", "unified_m1", "unified_gen", "split_1stream", "split_2stream"):
        raise ValueError(f"Unknown dynamic 2-tier MoE dispatch mode: {chosen!r}")

    if chosen in ("split_1stream", "split_2stream") and k_st > 0 and not caps["supports_wave32"]:
        raise ValueError(
            f"Mode {chosen!r} requires Wave32 st16 kernels which are unsupported on {rt.arch!r}; "
            "use mode='unified_gen' or mode='auto'"
        )

    mod_w64 = get_dyn2tier_moe_module(rt, wave=64)

    if chosen == "unified_m1_sk":
        st_blks_sk = k_st * n_rt16
        w4_blks = k_w4 * n
        grid_x = st_blks_sk + w4_blks
        if grid_x > 0:
            mod_w64.get_kernel(f"k_moe_unified_m1_sk_{suf}").launch(
                (grid_x, 1, 1), (128, 1, 1),
                [
                    x_raw_u4, x_raw_sc, x_fwh_i8, x_fwh_sc,
                    tok_idx, exp_off, exp_ids,
                    w4_u4, w4_bs, w4_gs, st_u4, ih_lut16, y_out,
                    e_uniq, k_w4, n, k, ctypes.c_uint64(w4_exp_base), ctypes.c_uint64(st_exp_base),
                ],
                stream=stream,
            )
        return chosen

    if chosen == "unified_m1":
        w4_blks = (k_w4 * (n >> 3)) if n_k32 == 16 else (k_w4 * (n >> 1))
        grid_x = st_blks + w4_blks
        if grid_x > 0:
            mod_w64.get_kernel(f"k_moe_unified_m1_{suf}").launch(
                (grid_x, 1, 1), (128, 1, 1),
                [
                    x_raw_u4, x_raw_sc, x_fwh_i8, x_fwh_sc,
                    tok_idx, exp_off, exp_ids,
                    w4_u4, w4_bs, w4_gs, st_u4, ih_lut16, y_out,
                    e_uniq, k_w4, n, k, ctypes.c_uint64(w4_exp_base), ctypes.c_uint64(st_exp_base),
                ],
                stream=stream,
            )
        return chosen

    if chosen == "unified_gen":
        w4_blks = (k_w4 * (n >> 3)) if n_k32 == 16 else (k_w4 * (n >> 2))
        grid_x = st_blks + w4_blks
        if grid_x > 0:
            mod_w64.get_kernel(f"k_moe_unified_gen_{suf}").launch(
                (grid_x, 1, 1), (128, 1, 1),
                [
                    x_raw_u4, x_raw_sc, x_fwh_i8, x_fwh_sc,
                    tok_idx, exp_off, exp_ids,
                    w4_u4, w4_bs, w4_gs, st_u4, ih_lut16, y_out,
                    e_uniq, k_w4, n, k, ctypes.c_uint64(w4_exp_base), ctypes.c_uint64(st_exp_base),
                ],
                stream=stream,
            )
        return chosen

    # Split Wave64 W4 + Wave32 st16 (on 1 stream or 2 concurrent streams)
    if k_w4 > 0:
        w4_blks = (k_w4 * (n >> 3)) if n_k32 == 16 else (k_w4 * (n >> 2))
        mod_w64.get_kernel(f"k_moe_w4_only_{suf}").launch(
            (w4_blks, 1, 1), (128, 1, 1),
            [
                x_raw_u4, x_raw_sc, tok_idx, exp_off, exp_ids,
                w4_u4, w4_bs, w4_gs, y_out, k_w4, n, k, ctypes.c_uint64(w4_exp_base),
            ],
            stream=stream,
        )
    if k_st > 0 and st_blks > 0:
        mod_w32 = get_dyn2tier_moe_module(rt, wave=32)
        mod_w32.get_kernel(f"k_moe_st16_w32_{suf}").launch(
            (st_blks, 1, 1), (128, 1, 1),
            [
                x_fwh_i8, x_fwh_sc, tok_idx, exp_off, exp_ids,
                st_u4, ih_lut16, y_out, e_uniq, k_w4, n, k, ctypes.c_uint64(st_exp_base),
            ],
            stream=stream if stream_st16 is None else stream_st16,
        )
    return chosen
