# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""W8A8 ``v_dot4_i32_i8`` Dense / ``lm_head`` & LDS-Staged WMMA 16x16x16 INT8 HIPRTC Kernels.

Mirrors the ``dp4a_dense_kernels`` API for AMD RDNA 3 / 3.5 / 4 GPUs with zero
``gcc`` dependency and certified ``0 B`` private scratch spills:

- Dynamic per-token symmetric INT8 activation quantization (``quant_act_per_token_i8_hip``)
- Intra-WG Split-K4 (``r1_sk4``) & Split-K2 (``r1_sk2``) breaking power-of-2 row-stride
  channel camping on wide-K projections (e.g. ``O_proj [2048 x 4096]``, ``QKVZ``)
- Per-group-32 (``g32``) Intra-WG Split-K4 ``O_proj`` consuming fused quantized outputs
- Wave32 ``1r_2w`` zero-LDS DPP ``sudot4`` (``lm_head``, ``sh_dn``)
- Wave64 ``1r_2w`` zero-LDS DPP ``sudot4`` (``QKVZ`` / ``QKV``)
- Native LDS-staged ``WMMA 16x16x16 INT8`` (``__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32``)
- Arbitrary ``M``, ``N``, and ``K % 4 == 0`` (including odd ``M/N`` and ``K % 16 != 0``)
"""

from __future__ import annotations

import ctypes
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from .hiprtc_runtime import HipModule, HipRtcRuntime, get_arch_capabilities, get_hiprtc_module

# ---------------------------------------------------------------------------
# Wave64 Dense Kernels (Quant, Generic, 1r_2w, Intra-WG Split-K2/K4, g32 SK4)
# ---------------------------------------------------------------------------

DP4A_DENSE_W64_SRC = r"""
// Dynamic per-token symmetric INT8 activation quantizer (FP16 input, any K % 4 == 0)
extern "C" __global__ void k_quant_act_per_token_fp16(
    const u16* __restrict__ x_f16,
    u32*       __restrict__ out_i8x4,
    float*     __restrict__ out_sc,
    int M, int K
) {
    __shared__ float sm_m[4];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x; // 256 threads = 4 Wave64s
    const int sg = tid >> 6;
    const int lane = tid & 63;
    const int k4 = K >> 2;
    const u16* xr = x_f16 + (u64)row * (u64)K;
    u32* orow = out_i8x4 + (u64)row * (u64)k4;

    float mx = 0.0f;
    for (int q = tid; q < k4; q += 256) {
        int c = q << 2;
        float v0 = fabsf(f16_bits_to_f32(xr[c + 0]));
        float v1 = fabsf(f16_bits_to_f32(xr[c + 1]));
        float v2 = fabsf(f16_bits_to_f32(xr[c + 2]));
        float v3 = fabsf(f16_bits_to_f32(xr[c + 3]));
        mx = fmaxf(mx, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
    }
    mx = w64_max_dpp_f32(mx);
    if (lane == 0) sm_m[sg] = mx;
    __syncthreads();
    float gmax = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) out_sc[row] = sc;
    for (int q = tid; q < k4; q += 256) {
        int c = q << 2;
        f32x4 v = {
            f16_bits_to_f32(xr[c + 0]), f16_bits_to_f32(xr[c + 1]),
            f16_bits_to_f32(xr[c + 2]), f16_bits_to_f32(xr[c + 3]),
        };
        orow[q] = pack4_i8(v, inv);
    }
}

// Dynamic per-token symmetric INT8 activation quantizer (FP32 input, any K % 4 == 0)
extern "C" __global__ void k_quant_act_per_token_fp32(
    const float* __restrict__ x_f32,
    u32*         __restrict__ out_i8x4,
    float*       __restrict__ out_sc,
    int M, int K
) {
    __shared__ float sm_m[4];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int sg = tid >> 6;
    const int lane = tid & 63;
    const int k4 = K >> 2;
    const float* xr = x_f32 + (u64)row * (u64)K;
    u32* orow = out_i8x4 + (u64)row * (u64)k4;

    float mx = 0.0f;
    for (int q = tid; q < k4; q += 256) {
        int c = q << 2;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(xr[c + 0]), fabsf(xr[c + 1])),
                             fmaxf(fabsf(xr[c + 2]), fabsf(xr[c + 3]))));
    }
    mx = w64_max_dpp_f32(mx);
    if (lane == 0) sm_m[sg] = mx;
    __syncthreads();
    float gmax = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float sc = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) out_sc[row] = sc;
    for (int q = tid; q < k4; q += 256) {
        int c = q << 2;
        f32x4 v = {xr[c + 0], xr[c + 1], xr[c + 2], xr[c + 3]};
        orow[q] = pack4_i8(v, inv);
    }
}

// Generic arbitrary-(M, N, K % 4 == 0) W8A8-sudot4 kernel (optional FP16 bias)
extern "C" __global__ void k_dp4a_w64_generic(
    const u32*   __restrict__ x_i8x4,
    const float* __restrict__ x_sc,
    const u32*   __restrict__ w_i8x4,
    const float* __restrict__ w_sc,
    const u16*   __restrict__ bias_f16,
    u16*         __restrict__ y_out,
    int M, int N, int K, u64 w_i8x4_off, u64 w_sc_off
) {
    const int wid = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int k4 = K >> 2;
    const int row = blockIdx.x * 2 + wid;
    if (row >= N) return;
    const u32* wr = w_i8x4 + w_i8x4_off + (u64)row * (u64)k4;
    const float ws = w_sc[w_sc_off + (u64)row];
    const float bv = (bias_f16 != nullptr) ? f16_bits_to_f32(bias_f16[row]) : 0.0f;

    for (int m = 0; m < M; ++m) {
        const u32* xr = x_i8x4 + (u64)m * (u64)k4;
        i32 acc = 0;
        for (int q = lane; q < k4; q += 64) {
            acc = dot4_i8(xr[q], wr[q], acc);
        }
        i32 sv = w64_sum_dpp_i32(acc);
        if (lane == 0) {
            y_out[(u64)m * (u64)N + (u64)row] = f32_to_f16_bits(fmaf((float)sv, ws * x_sc[m], bv));
        }
    }
}

// Wave64 1r_2w zero-LDS DPP W8A8-sudot4 (K % 16 == 0, optional FP16 bias)
template <int MT>
__device__ __forceinline__ void dp4a_w64_1r2w_impl(
    const u32x4* __restrict__ x_u4, const float* __restrict__ x_sc,
    const u32x4* __restrict__ w_u4, const float* __restrict__ w_sc,
    const u16*   __restrict__ bias_f16,
    u16*         __restrict__ y_out,
    int M, int N, int K, u64 w_u4_off, u64 w_sc_off
) {
    constexpr int SG = 64;
    const int wid = threadIdx.x >> 6, lane = threadIdx.x & 63, n_u4 = K >> 4;
    const int row = blockIdx.x * 2 + wid;
    if (row >= N) return;
    const u32x4* wr = w_u4 + w_u4_off + (u64)row * (u64)n_u4;
    const float ws = w_sc[w_sc_off + (u64)row];
    const float bv = (bias_f16 != nullptr) ? f16_bits_to_f32(bias_f16[row]) : 0.0f;

    if constexpr (MT == 1) {
        i32 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        int q = lane;
        for (; q + SG < n_u4; q += SG * 2) {
            u32x4 w0 = wr[q], w1 = wr[q + SG], x0 = x_u4[q], x1 = x_u4[q + SG];
            a0 = dot4_i8(x0.x, w0.x, a0); a1 = dot4_i8(x0.y, w0.y, a1);
            a2 = dot4_i8(x0.z, w0.z, a2); a3 = dot4_i8(x0.w, w0.w, a3);
            a0 = dot4_i8(x1.x, w1.x, a0); a1 = dot4_i8(x1.y, w1.y, a1);
            a2 = dot4_i8(x1.z, w1.z, a2); a3 = dot4_i8(x1.w, w1.w, a3);
        }
        for (; q < n_u4; q += SG) {
            u32x4 w0 = wr[q], x0 = x_u4[q];
            a0 = dot4_i8(x0.x, w0.x, a0); a1 = dot4_i8(x0.y, w0.y, a1);
            a2 = dot4_i8(x0.z, w0.z, a2); a3 = dot4_i8(x0.w, w0.w, a3);
        }
        i32 sv = w64_sum_dpp_i32((a0 + a1) + (a2 + a3));
        if (lane == 0) y_out[row] = f32_to_f16_bits(fmaf((float)sv, ws * x_sc[0], bv));
    } else if constexpr (MT == 4) {
        for (int m0 = 0; m0 < M; m0 += 4) {
            int mt = M - m0; if (mt > 4) mt = 4;
            const u32x4* xb = x_u4 + (u64)m0 * (u64)n_u4;
            i32 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (mt == 4) {
                int q = lane;
                for (; q + SG < n_u4; q += SG * 2) {
                    u32x4 w0 = wr[q], w1 = wr[q + SG];
                    #define W64_4_2(I, A) { u32x4 xa=xb[(u64)(I)*n_u4+q], xb2=xb[(u64)(I)*n_u4+q+SG]; \
                        A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); \
                        A=dot4_i8(xb2.x,w1.x,A); A=dot4_i8(xb2.y,w1.y,A); A=dot4_i8(xb2.z,w1.z,A); A=dot4_i8(xb2.w,w1.w,A); }
                    W64_4_2(0,a0); W64_4_2(1,a1); W64_4_2(2,a2); W64_4_2(3,a3);
                    #undef W64_4_2
                }
                for (; q < n_u4; q += SG) {
                    u32x4 w0 = wr[q];
                    #define W64_4_1(I, A) { u32x4 xa=xb[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
                    W64_4_1(0,a0); W64_4_1(1,a1); W64_4_1(2,a2); W64_4_1(3,a3);
                    #undef W64_4_1
                }
            } else {
                for (int q = lane; q < n_u4; q += SG) {
                    u32x4 w0 = wr[q];
                    if (0 < mt) { u32x4 xa=xb[0*n_u4+q]; a0=dot4_i8(xa.x,w0.x,a0); a0=dot4_i8(xa.y,w0.y,a0); a0=dot4_i8(xa.z,w0.z,a0); a0=dot4_i8(xa.w,w0.w,a0); }
                    if (1 < mt) { u32x4 xa=xb[1*n_u4+q]; a1=dot4_i8(xa.x,w0.x,a1); a1=dot4_i8(xa.y,w0.y,a1); a1=dot4_i8(xa.z,w0.z,a1); a1=dot4_i8(xa.w,w0.w,a1); }
                    if (2 < mt) { u32x4 xa=xb[2*n_u4+q]; a2=dot4_i8(xa.x,w0.x,a2); a2=dot4_i8(xa.y,w0.y,a2); a2=dot4_i8(xa.z,w0.z,a2); a2=dot4_i8(xa.w,w0.w,a2); }
                    if (3 < mt) { u32x4 xa=xb[3*n_u4+q]; a3=dot4_i8(xa.x,w0.x,a3); a3=dot4_i8(xa.y,w0.y,a3); a3=dot4_i8(xa.z,w0.z,a3); a3=dot4_i8(xa.w,w0.w,a3); }
                }
            }
            i32 s0=w64_sum_dpp_i32(a0), s1=w64_sum_dpp_i32(a1), s2=w64_sum_dpp_i32(a2), s3=w64_sum_dpp_i32(a3);
            if (lane == 0) {
                if (0 < mt) y_out[(u64)(m0+0)*N+row] = f32_to_f16_bits(fmaf((float)s0, ws*x_sc[m0+0], bv));
                if (1 < mt) y_out[(u64)(m0+1)*N+row] = f32_to_f16_bits(fmaf((float)s1, ws*x_sc[m0+1], bv));
                if (2 < mt) y_out[(u64)(m0+2)*N+row] = f32_to_f16_bits(fmaf((float)s2, ws*x_sc[m0+2], bv));
                if (3 < mt) y_out[(u64)(m0+3)*N+row] = f32_to_f16_bits(fmaf((float)s3, ws*x_sc[m0+3], bv));
            }
        }
    } else if constexpr (MT == 8) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mt = M - m0; if (mt > 8) mt = 8;
            const u32x4* xb = x_u4 + (u64)m0 * (u64)n_u4;
            i32 a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
            if (mt == 8) {
                int q = lane;
                for (; q + SG < n_u4; q += SG * 2) {
                    u32x4 w0 = wr[q], w1 = wr[q + SG];
                    #define W64_8_2(I, A) { u32x4 xa=xb[(u64)(I)*n_u4+q], xb2=xb[(u64)(I)*n_u4+q+SG]; \
                        A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); \
                        A=dot4_i8(xb2.x,w1.x,A); A=dot4_i8(xb2.y,w1.y,A); A=dot4_i8(xb2.z,w1.z,A); A=dot4_i8(xb2.w,w1.w,A); }
                    W64_8_2(0,a0); W64_8_2(1,a1); W64_8_2(2,a2); W64_8_2(3,a3);
                    W64_8_2(4,a4); W64_8_2(5,a5); W64_8_2(6,a6); W64_8_2(7,a7);
                    #undef W64_8_2
                }
                for (; q < n_u4; q += SG) {
                    u32x4 w0 = wr[q];
                    #define W64_8_1(I, A) { u32x4 xa=xb[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
                    W64_8_1(0,a0); W64_8_1(1,a1); W64_8_1(2,a2); W64_8_1(3,a3);
                    W64_8_1(4,a4); W64_8_1(5,a5); W64_8_1(6,a6); W64_8_1(7,a7);
                    #undef W64_8_1
                }
            } else {
                for (int q = lane; q < n_u4; q += SG) {
                    u32x4 w0 = wr[q];
                    #define W64_8_G(I, A) { if ((I) < mt) { u32x4 xa=xb[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); } }
                    W64_8_G(0,a0); W64_8_G(1,a1); W64_8_G(2,a2); W64_8_G(3,a3);
                    W64_8_G(4,a4); W64_8_G(5,a5); W64_8_G(6,a6); W64_8_G(7,a7);
                    #undef W64_8_G
                }
            }
            #define STW64_8(I, A) { i32 _s=w64_sum_dpp_i32(A); if(lane==0 && (I) < mt) y_out[(u64)(m0+(I))*N+row]=f32_to_f16_bits(fmaf((float)_s, ws*x_sc[m0+(I)], bv)); }
            STW64_8(0,a0); STW64_8(1,a1); STW64_8(2,a2); STW64_8(3,a3);
            STW64_8(4,a4); STW64_8(5,a5); STW64_8(6,a6); STW64_8(7,a7);
            #undef STW64_8
        }
    }
}

// Intra-WG Split-K (SK=2 or SK=4) Wave64 W8A8-sudot4 (breaks 4 KiB stride channel camping!)
template <int MT, int SK>
__device__ __forceinline__ void dp4a_w64_r1_sk_impl(
    const u32x4* __restrict__ x_u4, const float* __restrict__ x_sc,
    const u32x4* __restrict__ w_u4, const float* __restrict__ w_sc,
    const u16*   __restrict__ bias_f16,
    u16*         __restrict__ y_out,
    int M, int N, int K, u64 w_u4_off, u64 w_sc_off
) {
    __shared__ i32 sm[SK][16];
    const int row = blockIdx.x;
    if (row >= N) return;
    const int sk_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int k_lane = sk_id * 64 + lane;
    const int k_stride = 64 * SK;
    const int n_u4 = K >> 4;
    const u32x4* wr = w_u4 + w_u4_off + (u64)row * (u64)n_u4;
    const float ws = w_sc[w_sc_off + (u64)row];
    const float bv = (bias_f16 != nullptr) ? f16_bits_to_f32(bias_f16[row]) : 0.0f;

    if constexpr (MT == 1) {
        i32 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int q = k_lane; q < n_u4; q += k_stride) {
            u32x4 w0 = wr[q], x0 = x_u4[q];
            a0 = dot4_i8(x0.x, w0.x, a0); a1 = dot4_i8(x0.y, w0.y, a1);
            a2 = dot4_i8(x0.z, w0.z, a2); a3 = dot4_i8(x0.w, w0.w, a3);
        }
        i32 sv = w64_sum_dpp_i32((a0 + a1) + (a2 + a3));
        if (lane == 0) sm[sk_id][0] = sv;
        __syncthreads();
        if (sk_id == 0 && lane == 0) {
            i32 tot = sm[0][0] + sm[1][0];
            if constexpr (SK == 4) tot += sm[2][0] + sm[3][0];
            y_out[row] = f32_to_f16_bits(fmaf((float)tot, ws * x_sc[0], bv));
        }
    } else if constexpr (MT == 4) {
        i32 a0=0,a1=0,a2=0,a3=0;
        for (int q = k_lane; q < n_u4; q += k_stride) {
            u32x4 w0 = wr[q];
            #define SK4_64(I, A) { u32x4 xa=x_u4[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
            SK4_64(0,a0); SK4_64(1,a1); SK4_64(2,a2); SK4_64(3,a3);
            #undef SK4_64
        }
        i32 s0=w64_sum_dpp_i32(a0), s1=w64_sum_dpp_i32(a1), s2=w64_sum_dpp_i32(a2), s3=w64_sum_dpp_i32(a3);
        if (lane == 0) { sm[sk_id][0]=s0; sm[sk_id][1]=s1; sm[sk_id][2]=s2; sm[sk_id][3]=s3; }
        __syncthreads();
        if (sk_id == 0 && lane < 4) {
            i32 tot = sm[0][lane] + sm[1][lane];
            if constexpr (SK == 4) tot += sm[2][lane] + sm[3][lane];
            y_out[(u64)lane*N + row] = f32_to_f16_bits(fmaf((float)tot, ws*x_sc[lane], bv));
        }
    } else if constexpr (MT == 8) {
        i32 a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
        for (int q = k_lane; q < n_u4; q += k_stride) {
            u32x4 w0 = wr[q];
            #define SK8_64(I, A) { u32x4 xa=x_u4[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
            SK8_64(0,a0); SK8_64(1,a1); SK8_64(2,a2); SK8_64(3,a3);
            SK8_64(4,a4); SK8_64(5,a5); SK8_64(6,a6); SK8_64(7,a7);
            #undef SK8_64
        }
        i32 s[8] = {
            w64_sum_dpp_i32(a0), w64_sum_dpp_i32(a1), w64_sum_dpp_i32(a2), w64_sum_dpp_i32(a3),
            w64_sum_dpp_i32(a4), w64_sum_dpp_i32(a5), w64_sum_dpp_i32(a6), w64_sum_dpp_i32(a7),
        };
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sm[sk_id][i] = s[i];
        }
        __syncthreads();
        if (sk_id == 0 && lane < 8) {
            i32 tot = sm[0][lane] + sm[1][lane];
            if constexpr (SK == 4) tot += sm[2][lane] + sm[3][lane];
            y_out[(u64)lane*N + row] = f32_to_f16_bits(fmaf((float)tot, ws*x_sc[lane], bv));
        }
    } else if constexpr (MT == 16) {
        i32 a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
        i32 b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;
        for (int q = k_lane; q < n_u4; q += k_stride) {
            u32x4 w0 = wr[q];
            #define SK16_64(I, A) { u32x4 xa=x_u4[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
            SK16_64(0,a0); SK16_64(1,a1); SK16_64(2,a2); SK16_64(3,a3);
            SK16_64(4,a4); SK16_64(5,a5); SK16_64(6,a6); SK16_64(7,a7);
            SK16_64(8,b0); SK16_64(9,b1); SK16_64(10,b2); SK16_64(11,b3);
            SK16_64(12,b4); SK16_64(13,b5); SK16_64(14,b6); SK16_64(15,b7);
            #undef SK16_64
        }
        i32 s[16] = {
            w64_sum_dpp_i32(a0), w64_sum_dpp_i32(a1), w64_sum_dpp_i32(a2), w64_sum_dpp_i32(a3),
            w64_sum_dpp_i32(a4), w64_sum_dpp_i32(a5), w64_sum_dpp_i32(a6), w64_sum_dpp_i32(a7),
            w64_sum_dpp_i32(b0), w64_sum_dpp_i32(b1), w64_sum_dpp_i32(b2), w64_sum_dpp_i32(b3),
            w64_sum_dpp_i32(b4), w64_sum_dpp_i32(b5), w64_sum_dpp_i32(b6), w64_sum_dpp_i32(b7),
        };
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) sm[sk_id][i] = s[i];
        }
        __syncthreads();
        if (sk_id == 0 && lane < 16) {
            i32 tot = sm[0][lane] + sm[1][lane];
            if constexpr (SK == 4) tot += sm[2][lane] + sm[3][lane];
            y_out[(u64)lane*N + row] = f32_to_f16_bits(fmaf((float)tot, ws*x_sc[lane], bv));
        }
    }
}

// Intra-WG Split-K4 with per-group-32 activation scales (O_proj K=4096, 4 Wave64s/row, zero loop!)
template <int MT>
__device__ __forceinline__ void dp4a_w64_oproj_sk4_g32_impl(
    const u32x4* __restrict__ x_u4, const float* __restrict__ x_sc_g32,
    const u32x4* __restrict__ w_u4, const float* __restrict__ w_sc,
    u16*         __restrict__ y_out,
    int M, int N, int K, u64 w_u4_off, u64 w_sc_off
) {
    __shared__ float sm[4][16];
    const int wid = threadIdx.x >> 6, lane = threadIdx.x & 63, n_u4 = K >> 4;
    const int n_g32 = K >> 5;
    const int row = blockIdx.x;
    if (row >= N) return;
    const int q_base = wid * 64 + lane;
    const float ws = w_sc[w_sc_off + (u64)row];

    if (MT > 0 && n_u4 == 256 && M == MT) {
        const int g32 = q_base >> 1;
        const u32x4 w0 = w_u4[w_u4_off + (u64)row * 256ULL + (u64)q_base];
        if constexpr (MT == 1) {
            u32x4 x0 = x_u4[q_base];
            i32 a = dot4_i8(x0.w, w0.w, dot4_i8(x0.z, w0.z, dot4_i8(x0.y, w0.y, dot4_i8(x0.x, w0.x, 0))));
            float sv = w64_sum_dpp_f32((float)a * x_sc_g32[g32]);
            if (lane == 0) sm[wid][0] = sv;
            __syncthreads();
            if (wid == 0 && lane == 0) {
                y_out[row] = f32_to_f16_bits(((sm[0][0] + sm[1][0]) + (sm[2][0] + sm[3][0])) * ws);
            }
        } else if constexpr (MT == 16) {
            #pragma unroll
            for (int mb = 0; mb < 16; mb += 4) {
                u32x4 x0 = x_u4[(u64)(mb+0)*256ULL + q_base], x1 = x_u4[(u64)(mb+1)*256ULL + q_base];
                u32x4 x2 = x_u4[(u64)(mb+2)*256ULL + q_base], x3 = x_u4[(u64)(mb+3)*256ULL + q_base];
                float s0 = x_sc_g32[(u64)(mb+0)*128ULL + g32], s1 = x_sc_g32[(u64)(mb+1)*128ULL + g32];
                float s2 = x_sc_g32[(u64)(mb+2)*128ULL + g32], s3 = x_sc_g32[(u64)(mb+3)*128ULL + g32];
                i32 a0 = dot4_i8(x0.w,w0.w,dot4_i8(x0.z,w0.z,dot4_i8(x0.y,w0.y,dot4_i8(x0.x,w0.x,0))));
                i32 a1 = dot4_i8(x1.w,w0.w,dot4_i8(x1.z,w0.z,dot4_i8(x1.y,w0.y,dot4_i8(x1.x,w0.x,0))));
                i32 a2 = dot4_i8(x2.w,w0.w,dot4_i8(x2.z,w0.z,dot4_i8(x2.y,w0.y,dot4_i8(x2.x,w0.x,0))));
                i32 a3 = dot4_i8(x3.w,w0.w,dot4_i8(x3.z,w0.z,dot4_i8(x3.y,w0.y,dot4_i8(x3.x,w0.x,0))));
                float v0 = w64_sum_dpp_f32((float)a0*s0), v1 = w64_sum_dpp_f32((float)a1*s1);
                float v2 = w64_sum_dpp_f32((float)a2*s2), v3 = w64_sum_dpp_f32((float)a3*s3);
                if (lane == 0) { sm[wid][mb+0]=v0; sm[wid][mb+1]=v1; sm[wid][mb+2]=v2; sm[wid][mb+3]=v3; }
            }
            __syncthreads();
            if (wid == 0 && lane < 16) {
                float tot = (sm[0][lane] + sm[1][lane]) + (sm[2][lane] + sm[3][lane]);
                y_out[(u64)lane * (u64)N + row] = f32_to_f16_bits(tot * ws);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                u32x4 x0 = x_u4[(u64)m * 256ULL + q_base];
                i32 a = dot4_i8(x0.w,w0.w,dot4_i8(x0.z,w0.z,dot4_i8(x0.y,w0.y,dot4_i8(x0.x,w0.x,0))));
                float sv = w64_sum_dpp_f32((float)a * x_sc_g32[(u64)m * 128ULL + g32]);
                if (lane == 0) sm[wid][m] = sv;
            }
            __syncthreads();
            if (wid == 0 && lane < MT) {
                float tot = (sm[0][lane] + sm[1][lane]) + (sm[2][lane] + sm[3][lane]);
                y_out[(u64)lane * (u64)N + row] = f32_to_f16_bits(tot * ws);
            }
        }
    } else {
        // General K % 32 == 0 path
        const u32x4* wr = w_u4 + w_u4_off + (u64)row * (u64)n_u4;
        for (int m = 0; m < M; ++m) {
            float acc = 0.0f;
            for (int q = q_base; q < n_u4; q += 256) {
                u32x4 w0 = wr[q], x0 = x_u4[(u64)m * (u64)n_u4 + q];
                i32 a = dot4_i8(x0.w,w0.w,dot4_i8(x0.z,w0.z,dot4_i8(x0.y,w0.y,dot4_i8(x0.x,w0.x,0))));
                acc = fmaf((float)a, x_sc_g32[(u64)m * (u64)n_g32 + (q >> 1)], acc);
            }
            float sv = w64_sum_dpp_f32(acc);
            if (lane == 0) sm[wid][0] = sv;
            __syncthreads();
            if (wid == 0 && lane == 0) {
                y_out[(u64)m * (u64)N + row] = f32_to_f16_bits(((sm[0][0]+sm[1][0])+(sm[2][0]+sm[3][0])) * ws);
            }
            __syncthreads();
        }
    }
}

// 2-row-per-WG Intra-WG Split-K2 for small-N K=2048 projections (e.g. sh_gu [1024x2048]).
// Predicates loads/stores on (row < N) so all waves participate uniformly in __syncthreads().
template <int MT>
__device__ __forceinline__ void dp4a_w64_shgu_sk2_impl(
    const u32x4* __restrict__ x_u4, const float* __restrict__ x_sc,
    const u32x4* __restrict__ w_u4, const float* __restrict__ w_sc,
    u16*         __restrict__ y_out,
    int M, int N, int K, u64 w_u4_off, u64 w_sc_off
) {
    __shared__ i32 sm[2][16];
    const int wid = threadIdx.x >> 6, r_loc = wid >> 1, kh = wid & 1, lane = threadIdx.x & 63;
    const int n_u4 = K >> 4;
    const int row = blockIdx.x * 2 + r_loc;
    const bool valid = (row < N);
    const int q = kh * 64 + lane;
    const u32x4 w0 = valid ? w_u4[w_u4_off + (u64)row * (u64)n_u4 + (u64)q] : u32x4{0u, 0u, 0u, 0u};
    const float ws = valid ? w_sc[w_sc_off + (u64)row] : 0.0f;

    if constexpr (MT == 1) {
        i32 sv = 0;
        if (valid) {
            u32x4 x0 = x_u4[q];
            i32 a = dot4_i8(x0.w,w0.w,dot4_i8(x0.z,w0.z,dot4_i8(x0.y,w0.y,dot4_i8(x0.x,w0.x,0))));
            sv = w64_sum_dpp_i32(a);
            if (kh == 1 && lane == 0) sm[r_loc][0] = sv;
        }
        __syncthreads();
        if (valid && kh == 0 && lane == 0) y_out[row] = f32_to_f16_bits((float)(sv + sm[r_loc][0]) * ws * x_sc[0]);
    } else {
        i32 s[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            s[m] = 0;
            if (valid && m < M) {
                u32x4 x0 = x_u4[(u64)m * (u64)n_u4 + q];
                i32 a = dot4_i8(x0.w,w0.w,dot4_i8(x0.z,w0.z,dot4_i8(x0.y,w0.y,dot4_i8(x0.x,w0.x,0))));
                s[m] = w64_sum_dpp_i32(a);
                if (kh == 1 && lane == 0) sm[r_loc][m] = s[m];
            }
        }
        __syncthreads();
        if (valid && kh == 0 && lane == 0) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    y_out[(u64)m * (u64)N + row] = f32_to_f16_bits((float)(s[m] + sm[r_loc][m]) * ws * x_sc[m]);
                }
            }
        }
    }
}

extern "C" {
__global__ void k_dp4a_w64_1r2w_m1(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_1r2w_impl<1>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_1r2w_m4(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_1r2w_impl<4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_1r2w_m8(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_1r2w_impl<8>(x,xs,w,ws,b,y,M,N,K,wu,wso); }

__global__ void k_dp4a_w64_r1_sk2_m1(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_r1_sk_impl<1,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_r1_sk2_m4(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_r1_sk_impl<4,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_r1_sk2_m8(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_r1_sk_impl<8,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_r1_sk2_m16(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_r1_sk_impl<16,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }

__global__ void k_dp4a_w64_r1_sk4_m1(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_r1_sk_impl<1,4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_r1_sk4_m4(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_r1_sk_impl<4,4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_r1_sk4_m8(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_r1_sk_impl<8,4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_r1_sk4_m16(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_r1_sk_impl<16,4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }

__global__ void k_dp4a_w64_oproj_sk4_g32_gen(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_oproj_sk4_g32_impl<0>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_oproj_sk4_g32_m1(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_oproj_sk4_g32_impl<1>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_oproj_sk4_g32_m4(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_oproj_sk4_g32_impl<4>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_oproj_sk4_g32_m8(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_oproj_sk4_g32_impl<8>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_oproj_sk4_g32_m16(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_oproj_sk4_g32_impl<16>(x,xs,w,ws,y,M,N,K,wu,wso); }

__global__ void k_dp4a_w64_shgu_sk2_m1(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_shgu_sk2_impl<1>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_shgu_sk2_m4(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_shgu_sk2_impl<4>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_shgu_sk2_m8(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_shgu_sk2_impl<8>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w64_shgu_sk2_m16(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w64_shgu_sk2_impl<16>(x,xs,w,ws,y,M,N,K,wu,wso); }
}
"""

# ---------------------------------------------------------------------------
# Wave32 Dense Kernels (1r_2w lm_head, Intra-WG Split-K2/K4, LDS-Staged WMMA)
# ---------------------------------------------------------------------------

DP4A_DENSE_W32_SRC = r"""
template <int MT, int NWAVES>
__device__ __forceinline__ void dp4a_w32_1r_impl(
    const u32x4* __restrict__ x_u4, const float* __restrict__ x_sc,
    const u32x4* __restrict__ w_u4, const float* __restrict__ w_sc,
    const u16*   __restrict__ bias_f16,
    u16*         __restrict__ y_out,
    int M, int N, int K, u64 w_u4_off, u64 w_sc_off
) {
    constexpr int SG = 32;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_u4 = K >> 4;
    const int stride_rows = gridDim.x * NWAVES;

    for (int row = blockIdx.x * NWAVES + wid; row < N; row += stride_rows) {
        const u32x4* wr = w_u4 + w_u4_off + (u64)row * (u64)n_u4;
        const float ws = w_sc[w_sc_off + (u64)row];
        const float bv = (bias_f16 != nullptr) ? f16_bits_to_f32(bias_f16[row]) : 0.0f;

        if constexpr (MT == 1) {
            i32 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int q = lane;
            for (; q + SG < n_u4; q += SG * 2) {
                u32x4 w0 = wr[q], w1 = wr[q + SG], x0 = x_u4[q], x1 = x_u4[q + SG];
                a0 = dot4_i8(x0.x, w0.x, a0); a1 = dot4_i8(x0.y, w0.y, a1);
                a2 = dot4_i8(x0.z, w0.z, a2); a3 = dot4_i8(x0.w, w0.w, a3);
                a0 = dot4_i8(x1.x, w1.x, a0); a1 = dot4_i8(x1.y, w1.y, a1);
                a2 = dot4_i8(x1.z, w1.z, a2); a3 = dot4_i8(x1.w, w1.w, a3);
            }
            for (; q < n_u4; q += SG) {
                u32x4 w0 = wr[q], x0 = x_u4[q];
                a0 = dot4_i8(x0.x, w0.x, a0); a1 = dot4_i8(x0.y, w0.y, a1);
                a2 = dot4_i8(x0.z, w0.z, a2); a3 = dot4_i8(x0.w, w0.w, a3);
            }
            i32 sv = w32_sum_dpp_i32((a0 + a1) + (a2 + a3));
            if (lane == 0) y_out[row] = f32_to_f16_bits(fmaf((float)sv, ws * x_sc[0], bv));
        } else if constexpr (MT == 4) {
            for (int m0 = 0; m0 < M; m0 += 4) {
                int mt = M - m0; if (mt > 4) mt = 4;
                const u32x4* xb = x_u4 + (u64)m0 * (u64)n_u4;
                i32 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                if (mt == 4) {
                    int q = lane;
                    for (; q + SG < n_u4; q += SG * 2) {
                        u32x4 w0 = wr[q], w1 = wr[q + SG];
                        #define W32_4_2(I, A) { u32x4 xa=xb[(u64)(I)*n_u4+q], xb2=xb[(u64)(I)*n_u4+q+SG]; \
                            A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); \
                            A=dot4_i8(xb2.x,w1.x,A); A=dot4_i8(xb2.y,w1.y,A); A=dot4_i8(xb2.z,w1.z,A); A=dot4_i8(xb2.w,w1.w,A); }
                        W32_4_2(0,a0); W32_4_2(1,a1); W32_4_2(2,a2); W32_4_2(3,a3);
                        #undef W32_4_2
                    }
                    for (; q < n_u4; q += SG) {
                        u32x4 w0 = wr[q];
                        #define W32_4_1(I, A) { u32x4 xa=xb[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
                        W32_4_1(0,a0); W32_4_1(1,a1); W32_4_1(2,a2); W32_4_1(3,a3);
                        #undef W32_4_1
                    }
                } else {
                    for (int q = lane; q < n_u4; q += SG) {
                        u32x4 w0 = wr[q];
                        if (0 < mt) { u32x4 xa=xb[0*n_u4+q]; a0=dot4_i8(xa.x,w0.x,a0); a0=dot4_i8(xa.y,w0.y,a0); a0=dot4_i8(xa.z,w0.z,a0); a0=dot4_i8(xa.w,w0.w,a0); }
                        if (1 < mt) { u32x4 xa=xb[1*n_u4+q]; a1=dot4_i8(xa.x,w0.x,a1); a1=dot4_i8(xa.y,w0.y,a1); a1=dot4_i8(xa.z,w0.z,a1); a1=dot4_i8(xa.w,w0.w,a1); }
                        if (2 < mt) { u32x4 xa=xb[2*n_u4+q]; a2=dot4_i8(xa.x,w0.x,a2); a2=dot4_i8(xa.y,w0.y,a2); a2=dot4_i8(xa.z,w0.z,a2); a2=dot4_i8(xa.w,w0.w,a2); }
                        if (3 < mt) { u32x4 xa=xb[3*n_u4+q]; a3=dot4_i8(xa.x,w0.x,a3); a3=dot4_i8(xa.y,w0.y,a3); a3=dot4_i8(xa.z,w0.z,a3); a3=dot4_i8(xa.w,w0.w,a3); }
                    }
                }
                i32 s0=w32_sum_dpp_i32(a0), s1=w32_sum_dpp_i32(a1), s2=w32_sum_dpp_i32(a2), s3=w32_sum_dpp_i32(a3);
                if (lane == 0) {
                    if (0 < mt) y_out[(u64)(m0+0)*N+row] = f32_to_f16_bits(fmaf((float)s0, ws*x_sc[m0+0], bv));
                    if (1 < mt) y_out[(u64)(m0+1)*N+row] = f32_to_f16_bits(fmaf((float)s1, ws*x_sc[m0+1], bv));
                    if (2 < mt) y_out[(u64)(m0+2)*N+row] = f32_to_f16_bits(fmaf((float)s2, ws*x_sc[m0+2], bv));
                    if (3 < mt) y_out[(u64)(m0+3)*N+row] = f32_to_f16_bits(fmaf((float)s3, ws*x_sc[m0+3], bv));
                }
            }
        } else if constexpr (MT == 8) {
            for (int m0 = 0; m0 < M; m0 += 8) {
                int mt = M - m0; if (mt > 8) mt = 8;
                const u32x4* xb = x_u4 + (u64)m0 * (u64)n_u4;
                i32 a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
                if (mt == 8) {
                    int q = lane;
                    for (; q + SG < n_u4; q += SG * 2) {
                        u32x4 w0 = wr[q], w1 = wr[q + SG];
                        #define W32_8_2(I, A) { u32x4 xa=xb[(u64)(I)*n_u4+q], xb2=xb[(u64)(I)*n_u4+q+SG]; \
                            A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); \
                            A=dot4_i8(xb2.x,w1.x,A); A=dot4_i8(xb2.y,w1.y,A); A=dot4_i8(xb2.z,w1.z,A); A=dot4_i8(xb2.w,w1.w,A); }
                        W32_8_2(0,a0); W32_8_2(1,a1); W32_8_2(2,a2); W32_8_2(3,a3);
                        W32_8_2(4,a4); W32_8_2(5,a5); W32_8_2(6,a6); W32_8_2(7,a7);
                        #undef W32_8_2
                    }
                    for (; q < n_u4; q += SG) {
                        u32x4 w0 = wr[q];
                        #define W32_8_1(I, A) { u32x4 xa=xb[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
                        W32_8_1(0,a0); W32_8_1(1,a1); W32_8_1(2,a2); W32_8_1(3,a3);
                        W32_8_1(4,a4); W32_8_1(5,a5); W32_8_1(6,a6); W32_8_1(7,a7);
                        #undef W32_8_1
                    }
                } else {
                    for (int q = lane; q < n_u4; q += SG) {
                        u32x4 w0 = wr[q];
                        #define W32_8_G(I, A) { if ((I) < mt) { u32x4 xa=xb[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); } }
                        W32_8_G(0,a0); W32_8_G(1,a1); W32_8_G(2,a2); W32_8_G(3,a3);
                        W32_8_G(4,a4); W32_8_G(5,a5); W32_8_G(6,a6); W32_8_G(7,a7);
                        #undef W32_8_G
                    }
                }
                #define ST32_8(I, A) { i32 _s=w32_sum_dpp_i32(A); if(lane==0 && (I) < mt) y_out[(u64)(m0+(I))*N+row]=f32_to_f16_bits(fmaf((float)_s, ws*x_sc[m0+(I)], bv)); }
                ST32_8(0,a0); ST32_8(1,a1); ST32_8(2,a2); ST32_8(3,a3);
                ST32_8(4,a4); ST32_8(5,a5); ST32_8(6,a6); ST32_8(7,a7);
                #undef ST32_8
            }
        } else if constexpr (MT == 16) {
            for (int m0 = 0; m0 < M; m0 += 16) {
                int mt = M - m0; if (mt > 16) mt = 16;
                const u32x4* xb = x_u4 + (u64)m0 * (u64)n_u4;
                i32 a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
                i32 b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;
                if (mt == 16) {
                    for (int q = lane; q < n_u4; q += SG) {
                        u32x4 w0 = wr[q];
                        #define W32_16_1(I, A) { u32x4 xa=xb[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
                        W32_16_1(0,a0); W32_16_1(1,a1); W32_16_1(2,a2); W32_16_1(3,a3);
                        W32_16_1(4,a4); W32_16_1(5,a5); W32_16_1(6,a6); W32_16_1(7,a7);
                        W32_16_1(8,b0); W32_16_1(9,b1); W32_16_1(10,b2); W32_16_1(11,b3);
                        W32_16_1(12,b4); W32_16_1(13,b5); W32_16_1(14,b6); W32_16_1(15,b7);
                        #undef W32_16_1
                    }
                } else {
                    for (int q = lane; q < n_u4; q += SG) {
                        u32x4 w0 = wr[q];
                        #define W32_16_G(I, A) { if ((I) < mt) { u32x4 xa=xb[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); } }
                        W32_16_G(0,a0); W32_16_G(1,a1); W32_16_G(2,a2); W32_16_G(3,a3);
                        W32_16_G(4,a4); W32_16_G(5,a5); W32_16_G(6,a6); W32_16_G(7,a7);
                        W32_16_G(8,b0); W32_16_G(9,b1); W32_16_G(10,b2); W32_16_G(11,b3);
                        W32_16_G(12,b4); W32_16_G(13,b5); W32_16_G(14,b6); W32_16_G(15,b7);
                        #undef W32_16_G
                    }
                }
                #define ST32_16(I, A) { i32 _s=w32_sum_dpp_i32(A); if(lane==0 && (I) < mt) y_out[(u64)(m0+(I))*N+row]=f32_to_f16_bits(fmaf((float)_s, ws*x_sc[m0+(I)], bv)); }
                ST32_16(0,a0); ST32_16(1,a1); ST32_16(2,a2); ST32_16(3,a3);
                ST32_16(4,a4); ST32_16(5,a5); ST32_16(6,a6); ST32_16(7,a7);
                ST32_16(8,b0); ST32_16(9,b1); ST32_16(10,b2); ST32_16(11,b3);
                ST32_16(12,b4); ST32_16(13,b5); ST32_16(14,b6); ST32_16(15,b7);
                #undef ST32_16
            }
        }
    }
}

template <int MT, int SK>
__device__ __forceinline__ void dp4a_w32_r1_sk_impl(
    const u32x4* __restrict__ x_u4, const float* __restrict__ x_sc,
    const u32x4* __restrict__ w_u4, const float* __restrict__ w_sc,
    const u16*   __restrict__ bias_f16,
    u16*         __restrict__ y_out,
    int M, int N, int K, u64 w_u4_off, u64 w_sc_off
) {
    __shared__ i32 sm[SK][16];
    const int row = blockIdx.x;
    if (row >= N) return;
    const int sk_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_lane = sk_id * 32 + lane;
    const int k_stride = 32 * SK;
    const int n_u4 = K >> 4;
    const u32x4* wr = w_u4 + w_u4_off + (u64)row * (u64)n_u4;
    const float ws = w_sc[w_sc_off + (u64)row];
    const float bv = (bias_f16 != nullptr) ? f16_bits_to_f32(bias_f16[row]) : 0.0f;

    if constexpr (MT == 1) {
        i32 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int q = k_lane; q < n_u4; q += k_stride) {
            u32x4 w0 = wr[q], x0 = x_u4[q];
            a0 = dot4_i8(x0.x, w0.x, a0); a1 = dot4_i8(x0.y, w0.y, a1);
            a2 = dot4_i8(x0.z, w0.z, a2); a3 = dot4_i8(x0.w, w0.w, a3);
        }
        i32 sv = w32_sum_dpp_i32((a0 + a1) + (a2 + a3));
        if (lane == 0) sm[sk_id][0] = sv;
        __syncthreads();
        if (sk_id == 0 && lane == 0) {
            i32 tot = sm[0][0] + sm[1][0];
            if constexpr (SK == 4) tot += sm[2][0] + sm[3][0];
            y_out[row] = f32_to_f16_bits(fmaf((float)tot, ws * x_sc[0], bv));
        }
    } else if constexpr (MT == 4) {
        i32 a0=0,a1=0,a2=0,a3=0;
        for (int q = k_lane; q < n_u4; q += k_stride) {
            u32x4 w0 = wr[q];
            #define SK4_32(I, A) { u32x4 xa=x_u4[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
            SK4_32(0,a0); SK4_32(1,a1); SK4_32(2,a2); SK4_32(3,a3);
            #undef SK4_32
        }
        i32 s0=w32_sum_dpp_i32(a0), s1=w32_sum_dpp_i32(a1), s2=w32_sum_dpp_i32(a2), s3=w32_sum_dpp_i32(a3);
        if (lane == 0) { sm[sk_id][0]=s0; sm[sk_id][1]=s1; sm[sk_id][2]=s2; sm[sk_id][3]=s3; }
        __syncthreads();
        if (sk_id == 0 && lane < 4) {
            i32 tot = sm[0][lane] + sm[1][lane];
            if constexpr (SK == 4) tot += sm[2][lane] + sm[3][lane];
            y_out[(u64)lane*N + row] = f32_to_f16_bits(fmaf((float)tot, ws*x_sc[lane], bv));
        }
    } else if constexpr (MT == 8) {
        i32 a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
        for (int q = k_lane; q < n_u4; q += k_stride) {
            u32x4 w0 = wr[q];
            #define SK8_32(I, A) { u32x4 xa=x_u4[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
            SK8_32(0,a0); SK8_32(1,a1); SK8_32(2,a2); SK8_32(3,a3);
            SK8_32(4,a4); SK8_32(5,a5); SK8_32(6,a6); SK8_32(7,a7);
            #undef SK8_32
        }
        i32 s[8] = {
            w32_sum_dpp_i32(a0), w32_sum_dpp_i32(a1), w32_sum_dpp_i32(a2), w32_sum_dpp_i32(a3),
            w32_sum_dpp_i32(a4), w32_sum_dpp_i32(a5), w32_sum_dpp_i32(a6), w32_sum_dpp_i32(a7),
        };
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sm[sk_id][i] = s[i];
        }
        __syncthreads();
        if (sk_id == 0 && lane < 8) {
            i32 tot = sm[0][lane] + sm[1][lane];
            if constexpr (SK == 4) tot += sm[2][lane] + sm[3][lane];
            y_out[(u64)lane*N + row] = f32_to_f16_bits(fmaf((float)tot, ws*x_sc[lane], bv));
        }
    } else if constexpr (MT == 16) {
        i32 a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
        i32 b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;
        for (int q = k_lane; q < n_u4; q += k_stride) {
            u32x4 w0 = wr[q];
            #define SK16_32(I, A) { u32x4 xa=x_u4[(u64)(I)*n_u4+q]; A=dot4_i8(xa.x,w0.x,A); A=dot4_i8(xa.y,w0.y,A); A=dot4_i8(xa.z,w0.z,A); A=dot4_i8(xa.w,w0.w,A); }
            SK16_32(0,a0); SK16_32(1,a1); SK16_32(2,a2); SK16_32(3,a3);
            SK16_32(4,a4); SK16_32(5,a5); SK16_32(6,a6); SK16_32(7,a7);
            SK16_32(8,b0); SK16_32(9,b1); SK16_32(10,b2); SK16_32(11,b3);
            SK16_32(12,b4); SK16_32(13,b5); SK16_32(14,b6); SK16_32(15,b7);
            #undef SK16_32
        }
        i32 s[16] = {
            w32_sum_dpp_i32(a0), w32_sum_dpp_i32(a1), w32_sum_dpp_i32(a2), w32_sum_dpp_i32(a3),
            w32_sum_dpp_i32(a4), w32_sum_dpp_i32(a5), w32_sum_dpp_i32(a6), w32_sum_dpp_i32(a7),
            w32_sum_dpp_i32(b0), w32_sum_dpp_i32(b1), w32_sum_dpp_i32(b2), w32_sum_dpp_i32(b3),
            w32_sum_dpp_i32(b4), w32_sum_dpp_i32(b5), w32_sum_dpp_i32(b6), w32_sum_dpp_i32(b7),
        };
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) sm[sk_id][i] = s[i];
        }
        __syncthreads();
        if (sk_id == 0 && lane < 16) {
            i32 tot = sm[0][lane] + sm[1][lane];
            if constexpr (SK == 4) tot += sm[2][lane] + sm[3][lane];
            y_out[(u64)lane*N + row] = f32_to_f16_bits(fmaf((float)tot, ws*x_sc[lane], bv));
        }
    }
}

// Wave32 Intra-WG Split-K4 with per-group-32 activation scales (128 threads/WG, 2 passes on K=4096)
template <int MT>
__device__ __forceinline__ void dp4a_w32_oproj_sk4_g32_impl(
    const u32x4* __restrict__ x_u4, const float* __restrict__ x_sc_g32,
    const u32x4* __restrict__ w_u4, const float* __restrict__ w_sc,
    u16*         __restrict__ y_out,
    int M, int N, int K, u64 w_u4_off, u64 w_sc_off
) {
    __shared__ float sm[4][16];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, n_u4 = K >> 4, n_g32 = K >> 5;
    const int row = blockIdx.x;
    if (row >= N) return;
    const int q0 = wid * 32 + lane;
    const float ws = w_sc[w_sc_off + (u64)row];
    const u32x4* wr = w_u4 + w_u4_off + (u64)row * (u64)n_u4;

    if (MT > 0 && n_u4 == 256 && M == MT) {
        const u32x4 wa = wr[q0], wb = wr[q0 + 128];
        const int ga = q0 >> 1, gb = (q0 + 128) >> 1;
        if constexpr (MT == 1) {
            u32x4 xa = x_u4[q0], xb = x_u4[q0 + 128];
            i32 aa = dot4_i8(xa.w, wa.w, dot4_i8(xa.z, wa.z, dot4_i8(xa.y, wa.y, dot4_i8(xa.x, wa.x, 0))));
            i32 ab = dot4_i8(xb.w, wb.w, dot4_i8(xb.z, wb.z, dot4_i8(xb.y, wb.y, dot4_i8(xb.x, wb.x, 0))));
            float sv = w32_sum_dpp_f32(fmaf((float)aa, x_sc_g32[ga], (float)ab * x_sc_g32[gb]));
            if (lane == 0) sm[wid][0] = sv;
            __syncthreads();
            if (wid == 0 && lane == 0) {
                y_out[row] = f32_to_f16_bits(((sm[0][0] + sm[1][0]) + (sm[2][0] + sm[3][0])) * ws);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                u32x4 xa = x_u4[(u64)m * 256ULL + q0], xb = x_u4[(u64)m * 256ULL + q0 + 128];
                i32 aa = dot4_i8(xa.w, wa.w, dot4_i8(xa.z, wa.z, dot4_i8(xa.y, wa.y, dot4_i8(xa.x, wa.x, 0))));
                i32 ab = dot4_i8(xb.w, wb.w, dot4_i8(xb.z, wb.z, dot4_i8(xb.y, wb.y, dot4_i8(xb.x, wb.x, 0))));
                float sv = w32_sum_dpp_f32(fmaf((float)aa, x_sc_g32[(u64)m * 128ULL + ga], (float)ab * x_sc_g32[(u64)m * 128ULL + gb]));
                if (lane == 0) sm[wid][m] = sv;
            }
            __syncthreads();
            if (wid == 0 && lane < MT) {
                float tot = (sm[0][lane] + sm[1][lane]) + (sm[2][lane] + sm[3][lane]);
                y_out[(u64)lane * (u64)N + row] = f32_to_f16_bits(tot * ws);
            }
        }
    } else {
        for (int m = 0; m < M; ++m) {
            float acc = 0.0f;
            for (int q = q0; q < n_u4; q += 128) {
                u32x4 w0 = wr[q], x0 = x_u4[(u64)m * (u64)n_u4 + q];
                i32 a = dot4_i8(x0.w,w0.w,dot4_i8(x0.z,w0.z,dot4_i8(x0.y,w0.y,dot4_i8(x0.x,w0.x,0))));
                acc = fmaf((float)a, x_sc_g32[(u64)m * (u64)n_g32 + (q >> 1)], acc);
            }
            float sv = w32_sum_dpp_f32(acc);
            if (lane == 0) sm[wid][0] = sv;
            __syncthreads();
            if (wid == 0 && lane == 0) {
                y_out[(u64)m * (u64)N + row] = f32_to_f16_bits(((sm[0][0]+sm[1][0])+(sm[2][0]+sm[3][0])) * ws);
            }
            __syncthreads();
        }
    }
}

extern "C" {
__global__ void k_dp4a_w32_oproj_sk4_g32_gen(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_oproj_sk4_g32_impl<0>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_oproj_sk4_g32_m1(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_oproj_sk4_g32_impl<1>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_oproj_sk4_g32_m4(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_oproj_sk4_g32_impl<4>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_oproj_sk4_g32_m8(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_oproj_sk4_g32_impl<8>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_oproj_sk4_g32_m16(const u32x4* x, const float* xs, const u32x4* w, const float* ws, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_oproj_sk4_g32_impl<16>(x,xs,w,ws,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_1r2w_m1(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_1r_impl<1,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_1r2w_m4(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_1r_impl<4,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_1r2w_m8(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_1r_impl<8,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_1r4w_m16(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_1r_impl<16,4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_1r8w_m1(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_1r_impl<1,8>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_1r4w_m4(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_1r_impl<4,4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }

__global__ void k_dp4a_w32_r1_sk2_m1(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_r1_sk_impl<1,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_r1_sk2_m4(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_r1_sk_impl<4,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_r1_sk2_m8(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_r1_sk_impl<8,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_r1_sk2_m16(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_r1_sk_impl<16,2>(x,xs,w,ws,b,y,M,N,K,wu,wso); }

__global__ void k_dp4a_w32_r1_sk4_m1(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_r1_sk_impl<1,4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_r1_sk4_m4(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_r1_sk_impl<4,4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_r1_sk4_m8(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_r1_sk_impl<8,4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_dp4a_w32_r1_sk4_m16(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { dp4a_w32_r1_sk_impl<16,4>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
}
"""

# Separate RDNA 3/3.5 (gfx11*) WMMA 16x16x16 INT8 module — compiled ONLY on gfx11* targets.
DP4A_WMMA_GFX11_SRC = r"""
template <bool TWO_M>
__device__ __forceinline__ void wmma16_lds_impl(
    const u32x4* __restrict__ x_u4, const float* __restrict__ x_sc,
    const u32x4* __restrict__ w_u4, const float* __restrict__ w_sc,
    const u16*   __restrict__ bias_f16,
    u16*         __restrict__ y_out,
    int M, int N, int K, u64 w_u4_off, u64 w_sc_off
) {
    __shared__ u32x4 smW[64][9];
    __shared__ u32x4 smX[TWO_M ? 32 : 16][9];

    const int tid = threadIdx.x;        // 0..127 (4 Wave32s)
    const int wid = tid >> 5;           // 0..3
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half_w = lane >> 4;
    const int n_u4 = K >> 4;
    const int stride_n = gridDim.x * 64;
    const int r_in = tid >> 3;          // 0..15
    const int c_in = tid & 7;           // 0..7
    const int n_m_tiles = TWO_M ? ((M + 31) >> 5) : ((M + 15) >> 4);

    for (int n0 = blockIdx.x * 64; n0 < N; n0 += stride_n) {
        const int wave_n0 = n0 + wid * 16;
        for (int mt_idx = 0; mt_idx < n_m_tiles; ++mt_idx) {
            const int m_base = mt_idx * (TWO_M ? 32 : 16);
            i32x8 acc0 = {0,0,0,0,0,0,0,0};
            i32x8 acc1 = {0,0,0,0,0,0,0,0};

            for (int ku4 = 0; ku4 < n_u4; ku4 += 8) {
                const int k_rem = (n_u4 - ku4 < 8) ? (n_u4 - ku4) : 8;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int rn = n0 + p * 16 + r_in;
                    u32x4 tmp = {0u, 0u, 0u, 0u};
                    if (rn < N && c_in < k_rem) {
                        tmp = w_u4[w_u4_off + (u64)rn * (u64)n_u4 + (u64)(ku4 + c_in)];
                    }
                    smW[p * 16 + r_in][c_in] = tmp;
                }
                {
                    int rm0 = m_base + r_in;
                    u32x4 tmp = {0u, 0u, 0u, 0u};
                    if (rm0 < M && c_in < k_rem) {
                        tmp = x_u4[(u64)rm0 * (u64)n_u4 + (u64)(ku4 + c_in)];
                    }
                    smX[r_in][c_in] = tmp;
                }
                if constexpr (TWO_M) {
                    int rm1 = m_base + 16 + r_in;
                    u32x4 tmp = {0u, 0u, 0u, 0u};
                    if (rm1 < M && c_in < k_rem) {
                        tmp = x_u4[(u64)rm1 * (u64)n_u4 + (u64)(ku4 + c_in)];
                    }
                    smX[16 + r_in][c_in] = tmp;
                }
                __syncthreads();

                for (int kk = 0; kk < k_rem; ++kk) {
                    u32x4 wv = smW[wid * 16 + l16][kk];
                    i32x4 vb = {(i32)wv.x, (i32)wv.y, (i32)wv.z, (i32)wv.w};
                    u32x4 xv0 = smX[l16][kk];
                    i32x4 va0 = {(i32)xv0.x, (i32)xv0.y, (i32)xv0.z, (i32)xv0.w};
                    acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va0, true, vb, acc0, false);
                    if constexpr (TWO_M) {
                        u32x4 xv1 = smX[16 + l16][kk];
                        i32x4 va1 = {(i32)xv1.x, (i32)xv1.y, (i32)xv1.z, (i32)xv1.w};
                        acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va1, true, vb, acc1, false);
                    }
                }
                __syncthreads();
            }

            const int col_n = wave_n0 + l16;
            if (col_n < N) {
                const float ws = w_sc[w_sc_off + (u64)col_n];
                const float bv = (bias_f16 != nullptr) ? f16_bits_to_f32(bias_f16[col_n]) : 0.0f;
                #define ST_WM(ACC, MBASE, IDX) { \
                    int _rm = (MBASE) + ((IDX) * 2 + half_w); \
                    if (_rm < M) y_out[(u64)_rm * (u64)N + (u64)col_n] = f32_to_f16_bits(fmaf((float)(ACC)[IDX], ws * x_sc[_rm], bv)); \
                }
                ST_WM(acc0, m_base, 0); ST_WM(acc0, m_base, 1); ST_WM(acc0, m_base, 2); ST_WM(acc0, m_base, 3);
                ST_WM(acc0, m_base, 4); ST_WM(acc0, m_base, 5); ST_WM(acc0, m_base, 6); ST_WM(acc0, m_base, 7);
                if constexpr (TWO_M) {
                    ST_WM(acc1, m_base + 16, 0); ST_WM(acc1, m_base + 16, 1); ST_WM(acc1, m_base + 16, 2); ST_WM(acc1, m_base + 16, 3);
                    ST_WM(acc1, m_base + 16, 4); ST_WM(acc1, m_base + 16, 5); ST_WM(acc1, m_base + 16, 6); ST_WM(acc1, m_base + 16, 7);
                }
                #undef ST_WM
            }
        }
    }
}

extern "C" {
__global__ void k_wmma16_lds_m16(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { wmma16_lds_impl<false>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
__global__ void k_wmma16_lds_m32(const u32x4* x, const float* xs, const u32x4* w, const float* ws, const u16* b, u16* y, int M, int N, int K, u64 wu, u64 wso) { wmma16_lds_impl<true>(x,xs,w,ws,b,y,M,N,K,wu,wso); }
}
"""


def get_dp4a_dense_module(rt: HipRtcRuntime, wave: int, *, wmma: bool = False) -> HipModule:
    """Compile or retrieve ONLY the requested dense module (wave64, wave32, or gfx11 WMMA)."""
    caps = get_arch_capabilities(rt.arch)
    if wmma:
        if not caps["supports_wmma_gfx11"]:
            raise ValueError(f"gfx11 WMMA INT8 module is unsupported on architecture {rt.arch!r}")
        return get_hiprtc_module(rt, DP4A_WMMA_GFX11_SRC, wave=32, name="ck_dp4a_wmma_gfx11.hip")
    if wave == 32:
        if not caps["supports_wave32"]:
            raise ValueError(f"Wave32 dense module is unsupported on physical wave64 architecture {rt.arch!r}")
        return get_hiprtc_module(rt, DP4A_DENSE_W32_SRC, wave=32, name="ck_dp4a_dense_w32.hip")
    if wave == 64:
        return get_hiprtc_module(rt, DP4A_DENSE_W64_SRC, wave=64, name="ck_dp4a_dense_w64.hip")
    raise ValueError(f"Unsupported wave size {wave}; expected 32 or 64")


def get_dp4a_dense_modules(rt: HipRtcRuntime) -> tuple[HipModule, HipModule | None]:
    """Compile or retrieve cached Wave64 (and Wave32 on wave32-capable targets) dense modules."""
    caps = get_arch_capabilities(rt.arch)
    mod_w64 = get_dp4a_dense_module(rt, 64)
    mod_w32 = get_dp4a_dense_module(rt, 32) if caps["supports_wave32"] else None
    return mod_w64, mod_w32


# ---------------------------------------------------------------------------
# Exact CPU Reference Helpers
# ---------------------------------------------------------------------------


def quantize_weights_per_channel_i8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 quantization for ``weight [N, K]``."""
    w_f32 = np.asarray(weight, dtype=np.float32)
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {w_f32.shape}")
    amax = np.max(np.abs(w_f32), axis=1)
    w_sc = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float32)
    inv = np.where(amax > 0.0, 127.0 / amax, 0.0).astype(np.float32)
    w_i8 = np.clip(np.rint(w_f32 * inv[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(w_i8), np.ascontiguousarray(w_sc)


def quant_act_per_token_i8_cpu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact CPU reference for dynamic per-token symmetric INT8 activation quantization."""
    x_arr = np.asarray(x)
    if x_arr.ndim != 2:
        raise ValueError(f"Expected 2D x [M, K], got {x_arr.shape}")
    _m, k = x_arr.shape
    if k % 4 != 0:
        raise ValueError(f"K must be a multiple of 4, got K={k}")
    x_f32 = x_arr.astype(np.float32)
    amax = np.max(np.abs(x_f32), axis=1)
    x_sc = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float32)
    inv = np.where(amax > 0.0, 127.0 / amax, 0.0).astype(np.float32)
    x_i8 = np.clip(np.rint(x_f32 * inv[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(x_i8), np.ascontiguousarray(x_sc)


def w8a8_dp4a_dense_cpu(
    x: np.ndarray | None,
    w_i8: np.ndarray,
    w_sc: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    x_i8: np.ndarray | None = None,
    x_sc: np.ndarray | None = None,
    x_sc_g32: np.ndarray | None = None,
) -> np.ndarray:
    """Exact INT32-accumulate + FP32-dequant CPU reference returning FP16 ``[M, N]``."""
    if x_i8 is None:
        if x is None:
            raise ValueError("Provide either x or (x_i8, x_sc/x_sc_g32)")
        x_i8, x_sc = quant_act_per_token_i8_cpu(x)
    w_i32 = np.asarray(w_i8, dtype=np.int32)
    x_i32 = np.asarray(x_i8, dtype=np.int32)
    m, k = x_i32.shape
    n = w_i32.shape[0]
    w_sc_f = np.asarray(w_sc, dtype=np.float32)

    if x_sc_g32 is not None:
        n_g32 = k // 32
        xg = x_i32.reshape(m, n_g32, 32)
        wg = w_i32.reshape(n, n_g32, 32)
        dots = np.einsum("mgk,ngk->mng", xg, wg, optimize=True).astype(np.float32)
        acc = np.sum(dots * np.asarray(x_sc_g32, dtype=np.float32)[:, None, :], axis=2)
        out = acc * w_sc_f[None, :]
    else:
        if x_sc is None:
            raise ValueError("x_sc is required when x_sc_g32 is None")
        dots = (x_i32 @ w_i32.T).astype(np.float32)
        out = dots * (np.asarray(x_sc, dtype=np.float32)[:, None] * w_sc_f[None, :])

    if bias is not None:
        out = out + np.asarray(bias, dtype=np.float16).astype(np.float32)[None, :]
    return out.astype(np.float16)


# ---------------------------------------------------------------------------
# HIP Dispatchers
# ---------------------------------------------------------------------------


def _buffer_nbytes(buf: Any) -> int | None:
    """Return buffer byte capacity for DeviceBuffer / torch.Tensor / ndarray, or None for raw pointers."""
    if buf is None:
        return None
    nbytes = getattr(buf, "nbytes", None)
    if isinstance(nbytes, int):
        return nbytes
    if hasattr(buf, "numel") and hasattr(buf, "element_size"):
        return int(buf.numel()) * int(buf.element_size())
    return None


def _require_buffer_capacity(buf: Any, min_bytes: int, name: str) -> None:
    cap = _buffer_nbytes(buf)
    if cap is not None and cap < min_bytes:
        raise ValueError(f"{name} capacity {cap} bytes is smaller than required {min_bytes} bytes")


def quant_act_per_token_i8_hip(
    rt: HipRtcRuntime,
    x_buf: Any,
    out_i8x4: Any,
    out_sc: Any,
    m: int,
    k: int,
    *,
    input_dtype: str = "fp16",
    stream: ctypes.c_void_p | None = None,
) -> None:
    """Launch dynamic per-token symmetric INT8 activation quantization on HIP."""
    if k % 4 != 0:
        raise ValueError(f"K must be a multiple of 4, got K={k}")
    if input_dtype not in ("fp16", "fp32"):
        raise ValueError(f"Unsupported input_dtype={input_dtype!r}; expected 'fp16' or 'fp32'")
    elem_bytes = 2 if input_dtype == "fp16" else 4
    _require_buffer_capacity(x_buf, m * k * elem_bytes, "x_buf")
    _require_buffer_capacity(out_i8x4, m * k, "out_i8x4")
    _require_buffer_capacity(out_sc, m * 4, "out_sc")
    mod_w64 = get_dp4a_dense_module(rt, 64)
    kname = "k_quant_act_per_token_fp16" if input_dtype == "fp16" else "k_quant_act_per_token_fp32"
    mod_w64.get_kernel(kname).launch(
        (m, 1, 1), (256, 1, 1), [x_buf, out_i8x4, out_sc, m, k], stream=stream
    )


def select_dense_kernel(
    arch: str,
    m: int,
    n: int,
    k: int,
    *,
    mode: str = "auto",
    g32: bool = False,
) -> tuple[int, str, tuple[int, int, int], tuple[int, int, int]]:
    """Select the optimal ``(wave, kernel_name, grid, block)`` for ``(arch, m, n, k)``.

    Enforces architecture wave-size and intrinsic capabilities BEFORE compilation:
      - Physical wave64 architectures (e.g. CDNA ``gfx942``) never select Wave32 or WMMA.
      - ``mode="wmma"`` is gated strictly to ``gfx11*`` (fails closed on ``gfx942`` / ``gfx1201``).
      - Partial ``M`` tiles and non-specialized ``g32`` shapes dispatch safely without overrun.
    """
    caps = get_arch_capabilities(arch)
    has_w32 = bool(caps["supports_wave32"])
    has_wmma = bool(caps["supports_wmma_gfx11"])

    if g32:
        if mode == "wmma":
            raise ValueError("mode='wmma' is incompatible with g32=True")
        if k % 32 != 0:
            raise ValueError(f"g32 mode requires K % 32 == 0, got K={k}")
        if mode == "w32_sk4" and not has_w32:
            raise ValueError(f"mode='w32_sk4' is unsupported on physical wave64 architecture {arch!r}")
        use_w32 = has_w32 and (mode == "w32_sk4" or (mode == "auto" and m == 8))
        tag = f"m{m}" if (m in (1, 4, 8, 16) and k == 4096) else "gen"
        if use_w32:
            return 32, f"k_dp4a_w32_oproj_sk4_g32_{tag}", (n, 1, 1), (128, 1, 1)
        return 64, f"k_dp4a_w64_oproj_sk4_g32_{tag}", (n, 1, 1), (256, 1, 1)

    if mode == "wmma":
        if not has_wmma:
            raise ValueError(f"mode='wmma' (gfx11 INT8 WMMA) is unsupported on architecture {arch!r}")
        if k % 16 != 0:
            raise ValueError(f"mode='wmma' requires K % 16 == 0, got K={k}")
        two_m = m > 16
        kname = "k_wmma16_lds_m32" if two_m else "k_wmma16_lds_m16"
        return 32, kname, ((n + 63) // 64, 1, 1), (128, 1, 1)

    if k % 16 != 0:
        return 64, "k_dp4a_w64_generic", ((n + 1) // 2, 1, 1), (128, 1, 1)

    if mode.startswith("w32_") and not has_w32:
        raise ValueError(f"mode={mode!r} requires Wave32, unsupported on architecture {arch!r}")

    if mode == "w32_1r2w":
        if m == 1:
            return 32, "k_dp4a_w32_1r2w_m1", ((n + 1) // 2, 1, 1), (64, 1, 1)
        if m <= 4:
            return 32, "k_dp4a_w32_1r2w_m4", ((n + 1) // 2, 1, 1), (64, 1, 1)
        if m % 16 == 0:
            return 32, "k_dp4a_w32_1r4w_m16", ((n + 3) // 4, 1, 1), (128, 1, 1)
        if m % 8 == 0:
            return 32, "k_dp4a_w32_1r2w_m8", ((n + 1) // 2, 1, 1), (64, 1, 1)
        return 32, "k_dp4a_w32_1r2w_m4", ((n + 1) // 2, 1, 1), (64, 1, 1)

    if mode == "w64_1r2w":
        if m == 1:
            return 64, "k_dp4a_w64_1r2w_m1", ((n + 1) // 2, 1, 1), (128, 1, 1)
        if m <= 4:
            return 64, "k_dp4a_w64_1r2w_m4", ((n + 1) // 2, 1, 1), (128, 1, 1)
        if m % 8 == 0:
            return 64, "k_dp4a_w64_1r2w_m8", ((n + 1) // 2, 1, 1), (128, 1, 1)
        return 64, "k_dp4a_w64_1r2w_m4", ((n + 1) // 2, 1, 1), (128, 1, 1)

    if mode == "w64_sk4" and m in (1, 4, 8, 16):
        return 64, f"k_dp4a_w64_r1_sk4_m{m}", (n, 1, 1), (256, 1, 1)
    if mode == "w64_sk2" and m in (1, 4, 8, 16):
        return 64, f"k_dp4a_w64_r1_sk2_m{m}", (n, 1, 1), (128, 1, 1)
    if mode == "w32_sk4" and m in (1, 4, 8, 16):
        return 32, f"k_dp4a_w32_r1_sk4_m{m}", (n, 1, 1), (128, 1, 1)
    if mode == "w32_sk2" and m in (1, 4, 8, 16):
        return 32, f"k_dp4a_w32_r1_sk2_m{m}", (n, 1, 1), (64, 1, 1)
    if mode == "w64_shgu_sk2" and m in (1, 4, 8, 16) and k == 2048:
        return 64, f"k_dp4a_w64_shgu_sk2_m{m}", ((n + 1) // 2, 1, 1), (256, 1, 1)

    # Physical wave64 targets (CDNA / gfx9*): strictly Wave64 kernels.
    if not has_w32:
        if m not in (1, 4, 8, 16):
            if m % 8 == 0:
                return 64, "k_dp4a_w64_1r2w_m8", ((n + 1) // 2, 1, 1), (128, 1, 1)
            return 64, "k_dp4a_w64_1r2w_m4", ((n + 1) // 2, 1, 1), (128, 1, 1)
        if k >= 4096:
            return 64, f"k_dp4a_w64_r1_sk4_m{m}", (n, 1, 1), (256, 1, 1)
        if k <= 512:
            if m == 1:
                return 64, "k_dp4a_w64_1r2w_m1", ((n + 1) // 2, 1, 1), (128, 1, 1)
            if m == 8:
                return 64, "k_dp4a_w64_1r2w_m8", ((n + 1) // 2, 1, 1), (128, 1, 1)
            return 64, "k_dp4a_w64_1r2w_m4", ((n + 1) // 2, 1, 1), (128, 1, 1)
        return 64, f"k_dp4a_w64_r1_sk2_m{m}", (n, 1, 1), (128, 1, 1)

    # Auto selection tuned for RDNA 3 / 3.5 / 4 memory-controller geometry:
    if m not in (1, 4, 8, 16):
        if m % 16 == 0:
            return 32, "k_dp4a_w32_1r4w_m16", ((n + 3) // 4, 1, 1), (128, 1, 1)
        if m % 8 == 0:
            return 32, "k_dp4a_w32_1r2w_m8", ((n + 1) // 2, 1, 1), (64, 1, 1)
        return 32, "k_dp4a_w32_1r2w_m4", ((n + 1) // 2, 1, 1), (64, 1, 1)

    # Wide power-of-2 K (e.g. O_proj [2048 x 4096]): Intra-WG Split-K4 breaks channel camping
    if k >= 4096:
        if m == 16:
            return 32, "k_dp4a_w32_r1_sk4_m16", (n, 1, 1), (128, 1, 1)
        return 64, f"k_dp4a_w64_r1_sk4_m{m}", (n, 1, 1), (256, 1, 1)

    # Large vocab lm_head (N >= 65536): Wave32 1r_2w or r1_sk4/sk2
    if n >= 65536:
        if m in (1, 4):
            return 32, f"k_dp4a_w32_r1_sk4_m{m}", (n, 1, 1), (128, 1, 1)
        if m == 8:
            return 64, "k_dp4a_w64_r1_sk2_m8", (n, 1, 1), (128, 1, 1)
        return 32, "k_dp4a_w32_r1_sk2_m16", (n, 1, 1), (64, 1, 1)

    # Small K (e.g. sh_dn K=512): Wave32 1r_2w / multi-wave 1r
    if k <= 512:
        if m == 1:
            return 32, "k_dp4a_w32_1r2w_m1", ((n + 1) // 2, 1, 1), (64, 1, 1)
        if m == 4:
            return 32, "k_dp4a_w32_1r4w_m4", ((n + 3) // 4, 1, 1), (128, 1, 1)
        if m == 8:
            return 32, "k_dp4a_w32_1r2w_m8", ((n + 1) // 2, 1, 1), (64, 1, 1)
        return 32, "k_dp4a_w32_1r4w_m16", ((n + 3) // 4, 1, 1), (128, 1, 1)

    # Medium/wide N with K=2048 (QKVZ, QKV, sh_gu):
    if n <= 1024 and k == 2048:
        if m == 1:
            return 64, "k_dp4a_w64_shgu_sk2_m1", ((n + 1) // 2, 1, 1), (256, 1, 1)
        if m == 4:
            return 64, "k_dp4a_w64_r1_sk2_m4", (n, 1, 1), (128, 1, 1)
        return 32, f"k_dp4a_w32_r1_sk4_m{m}", (n, 1, 1), (128, 1, 1)
    return 32, f"k_dp4a_w32_r1_sk4_m{m}", (n, 1, 1), (128, 1, 1)


def w8a8_dp4a_dense_hip(
    rt: HipRtcRuntime,
    x_i8: Any,
    x_sc: Any,
    w_i8: Any,
    w_sc: Any,
    y_out: Any,
    m: int,
    n: int,
    k: int,
    *,
    bias: Any = None,
    w_u4_off: int = 0,
    w_sc_off: int = 0,
    mode: str = "auto",
    g32: bool = False,
    stream: ctypes.c_void_p | None = None,
) -> str:
    """Launch W8A8 ``v_dot4_i32_i8`` dense GEMM/GEMV on HIP; returns selected kernel name."""
    if k % 4 != 0:
        raise ValueError(f"K must be a multiple of 4, got K={k}")
    # Validate buffer capacities & scale shapes BEFORE compilation/launch.
    _require_buffer_capacity(x_i8, m * k, "x_i8")
    _require_buffer_capacity(y_out, m * n * 2, "y_out")
    if g32:
        if k % 32 != 0:
            raise ValueError(f"g32=True requires K % 32 == 0, got K={k}")
        req_sc = m * (k // 32) * 4
        _require_buffer_capacity(x_sc, req_sc, "x_sc (g32)")
        sc_shape = getattr(x_sc, "shape", None)
        if sc_shape is not None and tuple(sc_shape) != (m, k // 32):
            raise ValueError(f"g32=True requires x_sc shape {(m, k // 32)}, got {tuple(sc_shape)}")
    else:
        _require_buffer_capacity(x_sc, m * 4, "x_sc")
    # Select architecture/wave/kernel BEFORE compiling — match module strictly to resolved kernel!
    wave, kname, grid, block = select_dense_kernel(rt.arch, m, n, k, mode=mode, g32=g32)
    mod = get_dp4a_dense_module(rt, wave, wmma=kname.startswith("k_wmma"))
    kern = mod.get_kernel(kname)

    if g32 or kname.startswith("k_dp4a_w64_shgu_sk2"):
        if bias is not None:
            raise ValueError(f"Kernel {kname} does not accept bias; use mode='w64_sk4' or 'w64_1r2w'")
        kern.launch(
            grid, block,
            [x_i8, x_sc, w_i8, w_sc, y_out, m, n, k, ctypes.c_uint64(w_u4_off), ctypes.c_uint64(w_sc_off)],
            stream=stream,
        )
    elif kname == "k_dp4a_w64_generic":
        kern.launch(
            grid, block,
            [x_i8, x_sc, w_i8, w_sc, bias, y_out, m, n, k, ctypes.c_uint64(w_u4_off * 4), ctypes.c_uint64(w_sc_off)],
            stream=stream,
        )
    else:
        kern.launch(
            grid, block,
            [x_i8, x_sc, w_i8, w_sc, bias, y_out, m, n, k, ctypes.c_uint64(w_u4_off), ctypes.c_uint64(w_sc_off)],
            stream=stream,
        )
    return kname


def w8a8_wmma_dense_hip(
    rt: HipRtcRuntime,
    x_i8: Any,
    x_sc: Any,
    w_i8: Any,
    w_sc: Any,
    y_out: Any,
    m: int,
    n: int,
    k: int,
    *,
    bias: Any = None,
    w_u4_off: int = 0,
    w_sc_off: int = 0,
    stream: ctypes.c_void_p | None = None,
) -> str:
    """Launch native LDS-staged ``WMMA 16x16x16 INT8`` dense kernel on Wave32."""
    if k % 16 != 0:
        raise ValueError(f"WMMA 16x16x16 INT8 requires K % 16 == 0, got K={k}")
    return w8a8_dp4a_dense_hip(
        rt, x_i8, x_sc, w_i8, w_sc, y_out, m, n, k,
        bias=bias, w_u4_off=w_u4_off, w_sc_off=w_sc_off, mode="wmma", stream=stream,
    )
