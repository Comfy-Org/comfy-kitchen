# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Group-32 W8A8-DP4A dense and lm_head NVRTC kernels.

Header-free NVRTC module (``0 B`` register spills and ``0 B`` stack frame across
``sm_75``, ``sm_86``, ``sm_89``, and ``sm_120``, zero ``__expf``, zero PDL,
CUDA-Graph capture safe):

1. **Warp-Per-Group-32 Dynamic Symmetric INT8 Activation Quantizer**
   (``quant_act_g32_i8``):
   One warp quantizes one contiguous group of 32 activations into packed ``int32``
   (4x ``int8``) plus per-group FP32 scale ``x_amax / 127^2`` so weight group
   scales can store raw ``w_amax`` in FP16 without subnormal underflow.
2. **Group-32 W8A8-DP4A Dense GEMM** (``w8a8_g32_dp4a_dense`` and
   ``w8a8_g32_dp4a_dense_prequant``):
   Exact integer ``dp4a`` inner-group-32 dot products with FP32 group-scale
   accumulation, 100% coalesced ``uint4`` loads, weight-stationary ``m0 += 8``
   tiling, shared-activation prequantized projection reuse, and bitwise
   ``M = 1 == M = B`` batch invariance.
"""
from __future__ import annotations

import contextlib
import ctypes
import math

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    get_nvrtc_module,
    resolve_cuda_device_index,
    resolve_prefetch_ring_ptr,
)

W8A8_G32_DENSE_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ float ck_g32_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t ck_g32_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ck_g32_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}
__device__ __forceinline__ uint16_t ck_g32_f32_to_f16(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}
__device__ __forceinline__ int32_t ck_g32_dp4a_s32(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ float ck_g32_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}
__device__ __forceinline__ int ck_g32_quant_i8_safe(float v, float mx, int kind) {
    if (kind == 0) return 0;
    if (kind == 3) {
        if (!isfinite(v)) return (v > 0.0f) ? 127 : ((-127) & 0xFF);
        return 0;
    }
    float scaled = __fdiv_rn(v, mx) * 127.0f;
    int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, scaled)));
    return q & 0xFF;
}
__device__ __forceinline__ void ck_g32_store_out(void* __restrict__ Y, int64_t idx, float val, int out_mode) {
    if (out_mode == 0) {
        reinterpret_cast<uint16_t*>(Y)[idx] = ck_g32_f32_to_f16(val);
    } else if (out_mode == 1) {
        reinterpret_cast<uint16_t*>(Y)[idx] = ck_g32_f32_to_bf16(val);
    } else {
        reinterpret_cast<float*>(Y)[idx] = val;
    }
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

// =========================================================================
// 1. Dynamic Per-Group-32 Symmetric INT8 Activation Quantizer
//    1 warp = 1 group of 32 activations (0 B spills, zero shared memory).
//    in_mode: 0 = FP16, 1 = BF16, 2 = FP32. K must be a multiple of 32.
//    x_sc stores (x_amax / 16129.0f) = (x_amax / 127^2) so w_amax_f16 can
//    store raw w_amax in FP16 127x above FP16 subnormals.
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4) ck_quant_act_g32_i8(
    const void* __restrict__ X,
    int32_t*    __restrict__ X_i8,
    float*      __restrict__ x_sc,
    int M, int n_groups, int in_mode
) {
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int64_t global_g = ((int64_t)blockIdx.x << 2) + wid;
    const int64_t total_g = (int64_t)M * (int64_t)n_groups;
    if (global_g >= total_g) return;

    const int64_t elem_idx = (global_g << 5) + lane;
    float v = 0.0f;
    if (in_mode == 0) {
        v = ck_g32_f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(X) + elem_idx));
    } else if (in_mode == 1) {
        v = ck_g32_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(X) + elem_idx));
    } else {
        v = __ldg(reinterpret_cast<const float*>(X) + elem_idx);
    }

    int has_nan = isnan(v) ? 1 : 0;
    float mx = has_nan ? 0.0f : fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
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

    const int q0 = ck_g32_quant_i8_safe(v, mx, kind);
    const int q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
    const int q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
    const int q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
    if ((lane & 3) == 0) {
        X_i8[(global_g << 3) + (lane >> 2)] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) {
        x_sc[global_g] = sc;
    }
}

// =========================================================================
// 2. Group-32 W8A8-DP4A Dense GEMM
//    Exact int32 DP4A inner-group-32 dot product + FP32 group-scale sum.
//    100% coalesced uint4 loads, weight-stationary m0+=8 loop, 0 B spills,
//    and bitwise batch-invariant (M==1 and M>1 execute identical order).
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_g32_dp4a_dense(
    const int32_t*  __restrict__ X_i8,
    const float*    __restrict__ x_sc,
    const int32_t*  __restrict__ W_i8,
    const uint16_t* __restrict__ w_amax_f16,
    const float*    __restrict__ bias,
    void*           __restrict__ Y,
    int M, int N, int n_groups, int m_chunk, int out_mode,
    unsigned long long ring_ptr
) {
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row0 = (int)blockIdx.x << 2;
    const int row = row0 + wid;

    const int m_start = (int)blockIdx.y * m_chunk;
    if (m_start >= M) return;
    const int m_end = (m_start + m_chunk < M) ? (m_start + m_chunk) : M;

    if (row < N) {
        const int pair = lane >> 1;   // 0..15 (16 groups per warp iteration)
        const int half = lane & 1;    // 0 or 1 (first 16 or second 16 int8s of group)
        const int n_u4 = n_groups << 1;

        const uint4* w_row = reinterpret_cast<const uint4*>(W_i8) + (int64_t)row * n_u4;
        const uint16_t* ws_row = w_amax_f16 + (int64_t)row * n_groups;
        const float b_val = (bias != 0) ? __ldg(bias + row) : 0.0f;

        if (M == 1) {
            const uint4* x_row = reinterpret_cast<const uint4*>(X_i8);
            float acc = 0.0f;
            #pragma unroll 1
            for (int g0 = 0; g0 < n_groups; g0 += 16) {
                const int g = g0 + pair;
                int32_t d = 0;
                if (g < n_groups) {
                    const int u = (g << 1) + half;
                    const uint4 wv = __ldg(w_row + u);
                    const uint4 xv = __ldg(x_row + u);
                    d = ck_g32_dp4a_s32((int32_t)xv.x, (int32_t)wv.x, 0);
                    d = ck_g32_dp4a_s32((int32_t)xv.y, (int32_t)wv.y, d);
                    d = ck_g32_dp4a_s32((int32_t)xv.z, (int32_t)wv.z, d);
                    d = ck_g32_dp4a_s32((int32_t)xv.w, (int32_t)wv.w, d);
                }
                const int32_t d_full = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
                if (half == 0 && g < n_groups) {
                    const float ws = ck_g32_f16_to_f32(__ldg(ws_row + g));
                    const float xs = __ldg(x_sc + g);
                    acc = fmaf((float)d_full, ws * xs, acc);
                }
            }
            const float tot = ck_g32_warp_sum_f32(acc);
            if (lane == 0) {
                ck_g32_store_out(Y, (int64_t)row, tot + b_val, out_mode);
            }
        } else {
            for (int m0 = m_start; m0 < m_end; m0 += 8) {
                const int mt = (m_end - m0 >= 8) ? 8 : (m_end - m0);
                float acc[8];
                #pragma unroll
                for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

                const uint4* xb = reinterpret_cast<const uint4*>(X_i8) + (int64_t)m0 * n_u4;
                const float* xsb = x_sc + (int64_t)m0 * n_groups;

                if (mt == 8) {
                    #pragma unroll 1
                    for (int g0 = 0; g0 < n_groups; g0 += 16) {
                        const int g = g0 + pair;
                        uint4 wv = {0u, 0u, 0u, 0u};
                        float ws = 0.0f;
                        const int u = (g << 1) + half;
                        if (g < n_groups) {
                            wv = __ldg(w_row + u);
                            if (half == 0) {
                                ws = ck_g32_f16_to_f32(__ldg(ws_row + g));
                            }
                        }
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            int32_t d = 0;
                            if (g < n_groups) {
                                const uint4 xv = __ldg(xb + (int64_t)t * n_u4 + u);
                                d = ck_g32_dp4a_s32((int32_t)xv.x, (int32_t)wv.x, 0);
                                d = ck_g32_dp4a_s32((int32_t)xv.y, (int32_t)wv.y, d);
                                d = ck_g32_dp4a_s32((int32_t)xv.z, (int32_t)wv.z, d);
                                d = ck_g32_dp4a_s32((int32_t)xv.w, (int32_t)wv.w, d);
                            }
                            const int32_t d_full = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
                            if (half == 0 && g < n_groups) {
                                const float xs = __ldg(xsb + (int64_t)t * n_groups + g);
                                acc[t] = fmaf((float)d_full, ws * xs, acc[t]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const float tot = ck_g32_warp_sum_f32(acc[t]);
                        if (lane == 0) {
                            ck_g32_store_out(Y, (int64_t)(m0 + t) * N + row, tot + b_val, out_mode);
                        }
                    }
                } else {
                    #pragma unroll 1
                    for (int g0 = 0; g0 < n_groups; g0 += 16) {
                        const int g = g0 + pair;
                        uint4 wv = {0u, 0u, 0u, 0u};
                        float ws = 0.0f;
                        const int u = (g << 1) + half;
                        if (g < n_groups) {
                            wv = __ldg(w_row + u);
                            if (half == 0) {
                                ws = ck_g32_f16_to_f32(__ldg(ws_row + g));
                            }
                        }
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            if (t < mt) {
                                int32_t d = 0;
                                if (g < n_groups) {
                                    const uint4 xv = __ldg(xb + (int64_t)t * n_u4 + u);
                                    d = ck_g32_dp4a_s32((int32_t)xv.x, (int32_t)wv.x, 0);
                                    d = ck_g32_dp4a_s32((int32_t)xv.y, (int32_t)wv.y, d);
                                    d = ck_g32_dp4a_s32((int32_t)xv.z, (int32_t)wv.z, d);
                                    d = ck_g32_dp4a_s32((int32_t)xv.w, (int32_t)wv.w, d);
                                }
                                const int32_t d_full = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
                                if (half == 0 && g < n_groups) {
                                    const float xs = __ldg(xsb + (int64_t)t * n_groups + g);
                                    acc[t] = fmaf((float)d_full, ws * xs, acc[t]);
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if (t < mt) {
                            const float tot = ck_g32_warp_sum_f32(acc[t]);
                            if (lane == 0) {
                                ck_g32_store_out(Y, (int64_t)(m0 + t) * N + row, tot + b_val, out_mode);
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.y == 0) {
        const int rem = N - row0;
        const int rows_in_block = (rem < 4) ? rem : 4;
        if (rows_in_block > 0) {
            ck_prefetch_ring_consume(ring_ptr, (unsigned long long)rows_in_block * (unsigned long long)n_groups * 32ull);
        }
    }
}
// =========================================================================
// 2a. Dedicated Low-Register M=1 Group-32 W8A8-DP4A GEMV
//     1 warp per output row (blockDim.x in {32, 64, 128}), 2x unrolled K loop,
//     0 B spills, 100% bitwise identical to M > 1 batch path.
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 8) ck_w8a8_g32_dp4a_dense_m1(
    const int32_t*  __restrict__ X_i8,
    const float*    __restrict__ x_sc,
    const int32_t*  __restrict__ W_i8,
    const uint16_t* __restrict__ w_amax_f16,
    const float*    __restrict__ bias,
    void*           __restrict__ Y,
    int N, int n_groups, int out_mode,
    unsigned long long ring_ptr
) {
    const int warps_per_cta = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row0 = (int)blockIdx.x * warps_per_cta;
    const int row = row0 + wid;

    if (row < N) {
        const int pair = lane >> 1;
        const int half = lane & 1;
        const int n_u4 = n_groups << 1;

        const uint4* w_row = reinterpret_cast<const uint4*>(W_i8) + (int64_t)row * n_u4;
        const uint16_t* ws_row = w_amax_f16 + (int64_t)row * n_groups;
        const uint4* x_row = reinterpret_cast<const uint4*>(X_i8);
        const float b_val = (bias != 0) ? __ldg(bias + row) : 0.0f;

        float acc = 0.0f;
        if (n_groups == 16) {
            const int u = (pair << 1) + half;
            const uint4 wv = __ldg(w_row + u);
            uint16_t ws_h = 0;
            if (half == 0) ws_h = __ldg(ws_row + pair);
            const uint4 xv = __ldg(x_row + u);
            int32_t d = ck_g32_dp4a_s32((int32_t)xv.x, (int32_t)wv.x, 0);
            d = ck_g32_dp4a_s32((int32_t)xv.y, (int32_t)wv.y, d);
            d = ck_g32_dp4a_s32((int32_t)xv.z, (int32_t)wv.z, d);
            d = ck_g32_dp4a_s32((int32_t)xv.w, (int32_t)wv.w, d);
            const int32_t d_full = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            if (half == 0) {
                acc = (float)d_full * (ck_g32_f16_to_f32(ws_h) * __ldg(x_sc + pair));
            }
            const float tot = ck_g32_warp_sum_f32(acc);
            if (lane == 0) {
                ck_g32_store_out(Y, (int64_t)row, tot + b_val, out_mode);
            }
        } else {
            int g0 = 0;
            #pragma unroll 1
            for (; g0 + 31 < n_groups; g0 += 32) {
                const int ga = g0 + pair;
                const int gb = g0 + 16 + pair;
                const int ua = (ga << 1) + half;
                const int ub = (gb << 1) + half;

                const uint4 wva = __ldg(w_row + ua);
                const uint4 wvb = __ldg(w_row + ub);
                uint16_t wsa_h = 0, wsb_h = 0;
                if (half == 0) {
                    wsa_h = __ldg(ws_row + ga);
                    wsb_h = __ldg(ws_row + gb);
                }
                const uint4 xva = __ldg(x_row + ua);
                const uint4 xvb = __ldg(x_row + ub);

                int32_t da = ck_g32_dp4a_s32((int32_t)xva.x, (int32_t)wva.x, 0);
                da = ck_g32_dp4a_s32((int32_t)xva.y, (int32_t)wva.y, da);
                da = ck_g32_dp4a_s32((int32_t)xva.z, (int32_t)wva.z, da);
                da = ck_g32_dp4a_s32((int32_t)xva.w, (int32_t)wva.w, da);
                const int32_t da_full = da + __shfl_xor_sync(0xFFFFFFFFu, da, 1);

                int32_t db = ck_g32_dp4a_s32((int32_t)xvb.x, (int32_t)wvb.x, 0);
                db = ck_g32_dp4a_s32((int32_t)xvb.y, (int32_t)wvb.y, db);
                db = ck_g32_dp4a_s32((int32_t)xvb.z, (int32_t)wvb.z, db);
                db = ck_g32_dp4a_s32((int32_t)xvb.w, (int32_t)wvb.w, db);
                const int32_t db_full = db + __shfl_xor_sync(0xFFFFFFFFu, db, 1);

                if (half == 0) {
                    const float wsa = ck_g32_f16_to_f32(wsa_h);
                    const float xsa = __ldg(x_sc + ga);
                    const float wsb = ck_g32_f16_to_f32(wsb_h);
                    const float xsb = __ldg(x_sc + gb);
                    acc = fmaf((float)da_full, wsa * xsa, acc);
                    acc = fmaf((float)db_full, wsb * xsb, acc);
                }
            }
            #pragma unroll 1
            for (; g0 < n_groups; g0 += 16) {
                const int g = g0 + pair;
                int32_t d = 0;
                uint16_t ws_h = 0;
                if (g < n_groups) {
                    const int u = (g << 1) + half;
                    const uint4 wv = __ldg(w_row + u);
                    if (half == 0) ws_h = __ldg(ws_row + g);
                    const uint4 xv = __ldg(x_row + u);
                    d = ck_g32_dp4a_s32((int32_t)xv.x, (int32_t)wv.x, 0);
                    d = ck_g32_dp4a_s32((int32_t)xv.y, (int32_t)wv.y, d);
                    d = ck_g32_dp4a_s32((int32_t)xv.z, (int32_t)wv.z, d);
                    d = ck_g32_dp4a_s32((int32_t)xv.w, (int32_t)wv.w, d);
                }
                const int32_t d_full = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
                if (half == 0 && g < n_groups) {
                    const float ws = ck_g32_f16_to_f32(ws_h);
                    const float xs = __ldg(x_sc + g);
                    acc = fmaf((float)d_full, ws * xs, acc);
                }
            }
            const float tot = ck_g32_warp_sum_f32(acc);
            if (lane == 0) {
                ck_g32_store_out(Y, (int64_t)row, tot + b_val, out_mode);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int rem = N - row0;
        const int rows_in_block = (rem < warps_per_cta) ? rem : warps_per_cta;
        if (rows_in_block > 0) {
            ck_prefetch_ring_consume(ring_ptr, (unsigned long long)rows_in_block * (unsigned long long)n_groups * 32ull);
        }
    }
}

// =========================================================================
// 2b. Single-Launch Multi-Projection M=1 Group-32 W8A8-DP4A GEMV (2 or 3 outputs)
//     Shares one quantized (X_i8, x_sc) across 2 or 3 sibling projections in ONE launch
//     (zero weight concatenation, 100% bitwise identical to separate calls, 0 B spills).
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 8) ck_w8a8_g32_dp4a_dense_m1_multi3(
    const int32_t*  __restrict__ X_i8,
    const float*    __restrict__ x_sc,
    const int32_t*  __restrict__ W0, const uint16_t* __restrict__ WS0, const float* __restrict__ B0, void* __restrict__ Y0, int N0,
    const int32_t*  __restrict__ W1, const uint16_t* __restrict__ WS1, const float* __restrict__ B1, void* __restrict__ Y1, int N1,
    const int32_t*  __restrict__ W2, const uint16_t* __restrict__ WS2, const float* __restrict__ B2, void* __restrict__ Y2, int N2,
    int n_groups, int out_mode,
    unsigned long long ring_ptr
) {
    const int warps_per_cta = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row0 = (int)blockIdx.x * warps_per_cta;
    const int g_row = row0 + wid;
    const int total_n = N0 + N1 + N2;

    if (g_row < total_n) {
        const int32_t* W_sel;
        const uint16_t* WS_sel;
        const float* B_sel;
        void* Y_sel;
        int row;
        if (g_row < N0) {
            row = g_row; W_sel = W0; WS_sel = WS0; B_sel = B0; Y_sel = Y0;
        } else if (g_row < N0 + N1) {
            row = g_row - N0; W_sel = W1; WS_sel = WS1; B_sel = B1; Y_sel = Y1;
        } else {
            row = g_row - N0 - N1; W_sel = W2; WS_sel = WS2; B_sel = B2; Y_sel = Y2;
        }

        const int pair = lane >> 1;
        const int half = lane & 1;
        const int n_u4 = n_groups << 1;

        const uint4* w_row = reinterpret_cast<const uint4*>(W_sel) + (int64_t)row * n_u4;
        const uint16_t* ws_row = WS_sel + (int64_t)row * n_groups;
        const uint4* x_row = reinterpret_cast<const uint4*>(X_i8);
        const float b_val = (B_sel != 0) ? __ldg(B_sel + row) : 0.0f;

        float acc = 0.0f;
        int g0 = 0;
        #pragma unroll 1
        for (; g0 + 31 < n_groups; g0 += 32) {
            const int ga = g0 + pair;
            const int gb = g0 + 16 + pair;
            const int ua = (ga << 1) + half;
            const int ub = (gb << 1) + half;

            const uint4 wva = __ldg(w_row + ua);
            const uint4 wvb = __ldg(w_row + ub);
            uint16_t wsa_h = 0, wsb_h = 0;
            if (half == 0) {
                wsa_h = __ldg(ws_row + ga);
                wsb_h = __ldg(ws_row + gb);
            }
            const uint4 xva = __ldg(x_row + ua);
            const uint4 xvb = __ldg(x_row + ub);

            int32_t da = ck_g32_dp4a_s32((int32_t)xva.x, (int32_t)wva.x, 0);
            da = ck_g32_dp4a_s32((int32_t)xva.y, (int32_t)wva.y, da);
            da = ck_g32_dp4a_s32((int32_t)xva.z, (int32_t)wva.z, da);
            da = ck_g32_dp4a_s32((int32_t)xva.w, (int32_t)wva.w, da);
            const int32_t da_full = da + __shfl_xor_sync(0xFFFFFFFFu, da, 1);

            int32_t db = ck_g32_dp4a_s32((int32_t)xvb.x, (int32_t)wvb.x, 0);
            db = ck_g32_dp4a_s32((int32_t)xvb.y, (int32_t)wvb.y, db);
            db = ck_g32_dp4a_s32((int32_t)xvb.z, (int32_t)wvb.z, db);
            db = ck_g32_dp4a_s32((int32_t)xvb.w, (int32_t)wvb.w, db);
            const int32_t db_full = db + __shfl_xor_sync(0xFFFFFFFFu, db, 1);

            if (half == 0) {
                const float wsa = ck_g32_f16_to_f32(wsa_h);
                const float xsa = __ldg(x_sc + ga);
                const float wsb = ck_g32_f16_to_f32(wsb_h);
                const float xsb = __ldg(x_sc + gb);
                acc = fmaf((float)da_full, wsa * xsa, acc);
                acc = fmaf((float)db_full, wsb * xsb, acc);
            }
        }
        #pragma unroll 1
        for (; g0 < n_groups; g0 += 16) {
            const int g = g0 + pair;
            int32_t d = 0;
            uint16_t ws_h = 0;
            if (g < n_groups) {
                const int u = (g << 1) + half;
                const uint4 wv = __ldg(w_row + u);
                if (half == 0) ws_h = __ldg(ws_row + g);
                const uint4 xv = __ldg(x_row + u);
                d = ck_g32_dp4a_s32((int32_t)xv.x, (int32_t)wv.x, 0);
                d = ck_g32_dp4a_s32((int32_t)xv.y, (int32_t)wv.y, d);
                d = ck_g32_dp4a_s32((int32_t)xv.z, (int32_t)wv.z, d);
                d = ck_g32_dp4a_s32((int32_t)xv.w, (int32_t)wv.w, d);
            }
            const int32_t d_full = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            if (half == 0 && g < n_groups) {
                const float ws = ck_g32_f16_to_f32(ws_h);
                const float xs = __ldg(x_sc + g);
                acc = fmaf((float)d_full, ws * xs, acc);
            }
        }
        const float tot = ck_g32_warp_sum_f32(acc);
        if (lane == 0) {
            ck_g32_store_out(Y_sel, (int64_t)row, tot + b_val, out_mode);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int rem = total_n - row0;
        const int rows_in_block = (rem < warps_per_cta) ? rem : warps_per_cta;
        if (rows_in_block > 0) {
            ck_prefetch_ring_consume(ring_ptr, (unsigned long long)rows_in_block * (unsigned long long)n_groups * 32ull);
        }
    }
}

// =========================================================================
// 2c. Dedicated Low-Register Small-M (M in 2..16) Group-32 W8A8-DP4A GEMM
//     Templated per M_VAL (2..5) with 2x K-unrolling, hoisted weight-scale
//     loads, and a branchless n_groups == 16 fast path (0 B spills,
//     100% bitwise identical to M=1).
// =========================================================================
template<int M_VAL>
static __device__ __forceinline__ void ck_g32_smallm_row_body(
    const int32_t*  __restrict__ X_i8,
    const float*    __restrict__ x_sc,
    const uint4*    __restrict__ w_row,
    const uint16_t* __restrict__ ws_row,
    float b_val,
    void*           __restrict__ Y_sel,
    int row, int N_sel, int n_groups, int out_mode, int lane, int first
) {
    const int pair = lane >> 1;
    const int half = lane & 1;
    const int n_u4 = n_groups << 1;
    const uint4* xb = reinterpret_cast<const uint4*>(X_i8);

    float acc[M_VAL];
    #pragma unroll
    for (int t = 0; t < M_VAL; ++t) acc[t] = 0.0f;

    if (n_groups == 16) {
        const int u = (pair << 1) + half;
        const uint4 wv = __ldg(w_row + u);
        float ws = 0.0f;
        if (half == 0) ws = ck_g32_f16_to_f32(__ldg(ws_row + pair));
        #pragma unroll
        for (int t = 0; t < M_VAL; ++t) {
            const uint4 xv = __ldg(xb + (int64_t)t * n_u4 + u);
            int32_t d = ck_g32_dp4a_s32((int32_t)xv.x, (int32_t)wv.x, 0);
            d = ck_g32_dp4a_s32((int32_t)xv.y, (int32_t)wv.y, d);
            d = ck_g32_dp4a_s32((int32_t)xv.z, (int32_t)wv.z, d);
            d = ck_g32_dp4a_s32((int32_t)xv.w, (int32_t)wv.w, d);
            const int32_t df = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            if (half == 0) acc[t] = (float)df * (ws * __ldg(x_sc + (int64_t)t * 16 + pair));
        }
        #pragma unroll
        for (int t = 0; t < M_VAL; ++t) {
            const float tot = ck_g32_warp_sum_f32(acc[t]);
            if (lane == 0) ck_g32_store_out(Y_sel, ((int64_t)t + first) * N_sel + row, tot + b_val, out_mode);
        }
        return;
    }

    int g0 = 0;
    #pragma unroll 1
    for (; g0 + 31 < n_groups; g0 += 32) {
        const int ga = g0 + pair;
        const int gb = g0 + 16 + pair;
        const int ua = (ga << 1) + half;
        const int ub = (gb << 1) + half;

        const uint4 wva = __ldg(w_row + ua);
        const uint4 wvb = __ldg(w_row + ub);
        float wsa = 0.0f, wsb = 0.0f;
        if (half == 0) {
            wsa = ck_g32_f16_to_f32(__ldg(ws_row + ga));
            wsb = ck_g32_f16_to_f32(__ldg(ws_row + gb));
        }
        #pragma unroll
        for (int t = 0; t < M_VAL; ++t) {
            const uint4 xva = __ldg(xb + (int64_t)t * n_u4 + ua);
            int32_t da = ck_g32_dp4a_s32((int32_t)xva.x, (int32_t)wva.x, 0);
            da = ck_g32_dp4a_s32((int32_t)xva.y, (int32_t)wva.y, da);
            da = ck_g32_dp4a_s32((int32_t)xva.z, (int32_t)wva.z, da);
            da = ck_g32_dp4a_s32((int32_t)xva.w, (int32_t)wva.w, da);
            const int32_t dfa = da + __shfl_xor_sync(0xFFFFFFFFu, da, 1);
            if (half == 0) acc[t] = fmaf((float)dfa, wsa * __ldg(x_sc + (int64_t)t * n_groups + ga), acc[t]);
        }
        #pragma unroll
        for (int t = 0; t < M_VAL; ++t) {
            const uint4 xvb = __ldg(xb + (int64_t)t * n_u4 + ub);
            int32_t db = ck_g32_dp4a_s32((int32_t)xvb.x, (int32_t)wvb.x, 0);
            db = ck_g32_dp4a_s32((int32_t)xvb.y, (int32_t)wvb.y, db);
            db = ck_g32_dp4a_s32((int32_t)xvb.z, (int32_t)wvb.z, db);
            db = ck_g32_dp4a_s32((int32_t)xvb.w, (int32_t)wvb.w, db);
            const int32_t dfb = db + __shfl_xor_sync(0xFFFFFFFFu, db, 1);
            if (half == 0) acc[t] = fmaf((float)dfb, wsb * __ldg(x_sc + (int64_t)t * n_groups + gb), acc[t]);
        }
    }
    #pragma unroll 1
    for (; g0 < n_groups; g0 += 16) {
        const int g = g0 + pair;
        const int u = (g << 1) + half;
        uint4 wv = {0u, 0u, 0u, 0u};
        float ws = 0.0f;
        if (g < n_groups) {
            wv = __ldg(w_row + u);
            if (half == 0) ws = ck_g32_f16_to_f32(__ldg(ws_row + g));
        }
        #pragma unroll
        for (int t = 0; t < M_VAL; ++t) {
            int32_t d = 0;
            if (g < n_groups) {
                const uint4 xv = __ldg(xb + (int64_t)t * n_u4 + u);
                d = ck_g32_dp4a_s32((int32_t)xv.x, (int32_t)wv.x, 0);
                d = ck_g32_dp4a_s32((int32_t)xv.y, (int32_t)wv.y, d);
                d = ck_g32_dp4a_s32((int32_t)xv.z, (int32_t)wv.z, d);
                d = ck_g32_dp4a_s32((int32_t)xv.w, (int32_t)wv.w, d);
            }
            const int32_t df = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            if (half == 0 && g < n_groups) {
                acc[t] = fmaf((float)df, ws * __ldg(x_sc + (int64_t)t * n_groups + g), acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < M_VAL; ++t) {
        const float tot = ck_g32_warp_sum_f32(acc[t]);
        if (lane == 0) ck_g32_store_out(Y_sel, ((int64_t)t + first) * N_sel + row, tot + b_val, out_mode);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_g32_dp4a_dense_smallm(
    const int32_t*  __restrict__ X_i8,
    const float*    __restrict__ x_sc,
    const int32_t*  __restrict__ W_i8,
    const uint16_t* __restrict__ w_amax_f16,
    const float*    __restrict__ bias,
    void*           __restrict__ Y,
    int M, int N, int n_groups, int out_mode,
    unsigned long long ring_ptr
) {
    const int warps_per_cta = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row0 = (int)blockIdx.x * warps_per_cta;
    const int row = row0 + wid;
    if (row < N) {
        const int n_u4 = n_groups << 1;
        const uint4* w_row = reinterpret_cast<const uint4*>(W_i8) + (int64_t)row * n_u4;
        const uint16_t* ws_row = w_amax_f16 + (int64_t)row * n_groups;
        const float b_val = (bias != 0) ? __ldg(bias + row) : 0.0f;
        // Balance rows across CTAs so even the last tile reuses each weight.
        const int first = blockIdx.y * M / gridDim.y;
        const int end = (blockIdx.y + 1) * M / gridDim.y;
        X_i8 += first * n_groups * 8;
        x_sc += first * n_groups;
        const int m_tile = end - first;
        if (m_tile == 2) ck_g32_smallm_row_body<2>(X_i8, x_sc, w_row, ws_row, b_val, Y, row, N, n_groups, out_mode, lane, first);
        else if (m_tile == 3) ck_g32_smallm_row_body<3>(X_i8, x_sc, w_row, ws_row, b_val, Y, row, N, n_groups, out_mode, lane, first);
        else if (m_tile == 4) ck_g32_smallm_row_body<4>(X_i8, x_sc, w_row, ws_row, b_val, Y, row, N, n_groups, out_mode, lane, first);
        else ck_g32_smallm_row_body<5>(X_i8, x_sc, w_row, ws_row, b_val, Y, row, N, n_groups, out_mode, lane, first);
    }
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.y == 0) {
        const int rem = N - row0;
        const int rows_in_block = (rem < warps_per_cta) ? rem : warps_per_cta;
        if (rows_in_block > 0) {
            ck_prefetch_ring_consume(ring_ptr, (unsigned long long)rows_in_block * (unsigned long long)n_groups * 32ull);
        }
    }
}

// =========================================================================
// 2d. Single-Launch Multi-Projection Small-M (M in 2..16) Group-32 GEMM
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_g32_dp4a_dense_smallm_multi3(
    const int32_t*  __restrict__ X_i8,
    const float*    __restrict__ x_sc,
    const int32_t*  __restrict__ W0, const uint16_t* __restrict__ WS0, const float* __restrict__ B0, void* __restrict__ Y0, int N0,
    const int32_t*  __restrict__ W1, const uint16_t* __restrict__ WS1, const float* __restrict__ B1, void* __restrict__ Y1, int N1,
    const int32_t*  __restrict__ W2, const uint16_t* __restrict__ WS2, const float* __restrict__ B2, void* __restrict__ Y2, int N2,
    int M, int n_groups, int out_mode,
    unsigned long long ring_ptr
) {
    const int warps_per_cta = (int)(blockDim.x >> 5);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row0 = (int)blockIdx.x * warps_per_cta;
    const int g_row = row0 + wid;
    const int total_n = N0 + N1 + N2;

    if (g_row < total_n) {
        const int32_t* W_sel;
        const uint16_t* WS_sel;
        const float* B_sel;
        void* Y_sel;
        int row;
        int N_sel;
        if (g_row < N0) {
            row = g_row; W_sel = W0; WS_sel = WS0; B_sel = B0; Y_sel = Y0; N_sel = N0;
        } else if (g_row < N0 + N1) {
            row = g_row - N0; W_sel = W1; WS_sel = WS1; B_sel = B1; Y_sel = Y1; N_sel = N1;
        } else {
            row = g_row - N0 - N1; W_sel = W2; WS_sel = WS2; B_sel = B2; Y_sel = Y2; N_sel = N2;
        }
        const int n_u4 = n_groups << 1;
        const uint4* w_row = reinterpret_cast<const uint4*>(W_sel) + (int64_t)row * n_u4;
        const uint16_t* ws_row = WS_sel + (int64_t)row * n_groups;
        const float b_val = (B_sel != 0) ? __ldg(B_sel + row) : 0.0f;
        // Balance rows across CTAs so even the last tile reuses each weight.
        const int first = blockIdx.y * M / gridDim.y;
        const int end = (blockIdx.y + 1) * M / gridDim.y;
        X_i8 += first * n_groups * 8;
        x_sc += first * n_groups;
        const int m_tile = end - first;
        if (m_tile == 2) ck_g32_smallm_row_body<2>(X_i8, x_sc, w_row, ws_row, b_val, Y_sel, row, N_sel, n_groups, out_mode, lane, first);
        else if (m_tile == 3) ck_g32_smallm_row_body<3>(X_i8, x_sc, w_row, ws_row, b_val, Y_sel, row, N_sel, n_groups, out_mode, lane, first);
        else if (m_tile == 4) ck_g32_smallm_row_body<4>(X_i8, x_sc, w_row, ws_row, b_val, Y_sel, row, N_sel, n_groups, out_mode, lane, first);
        else ck_g32_smallm_row_body<5>(X_i8, x_sc, w_row, ws_row, b_val, Y_sel, row, N_sel, n_groups, out_mode, lane, first);
    }
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.y == 0) {
        const int rem = total_n - row0;
        const int rows_in_block = (rem < warps_per_cta) ? rem : warps_per_cta;
        if (rows_in_block > 0) {
            ck_prefetch_ring_consume(ring_ptr, (unsigned long long)rows_in_block * (unsigned long long)n_groups * 32ull);
        }
    }
}
"""

W8A8_G32_DENSE_KERNELS = (
    "ck_quant_act_g32_i8",
    "ck_w8a8_g32_dp4a_dense",
    "ck_w8a8_g32_dp4a_dense_m1",
    "ck_w8a8_g32_dp4a_dense_m1_multi3",
    "ck_w8a8_g32_dp4a_dense_smallm",
    "ck_w8a8_g32_dp4a_dense_smallm_multi3",
)

_DTYPE_TO_MODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}


def _get_w8a8_g32_dense_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    dev_idx = resolve_cuda_device_index(device)
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.w8a8_g32_dense.v8",
        W8A8_G32_DENSE_SRC,
        W8A8_G32_DENSE_KERNELS,
        "w8a8_g32_dense_kernels.cu",
        device=dev_idx,
    )


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        return (0, 0)
    base = int(t.data_ptr())
    lo = 0
    hi = 0
    for sz, st in zip(t.shape, t.stride(), strict=True):
        span = (int(sz) - 1) * int(st)
        if span < 0:
            lo += span
        else:
            hi += span
    es = int(t.element_size())
    return (base + lo * es, base + (hi + 1) * es)


def _tensors_overlap(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None or a.numel() == 0 or b.numel() == 0:
        return False
    if a.device != b.device:
        return False
    a0, a1 = _tensor_byte_span(a)
    b0, b1 = _tensor_byte_span(b)
    return a0 < b1 and b0 < a1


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


def quantize_weights_g32_i8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Per-row, per-group-32 symmetric INT8 weight quantization with FP16 group scales.

    Stores raw ``w_amax`` (clamped to FP16 max) in ``w_amax_f16`` so group scales stay
    127x above FP16 subnormals while preserving full 10-bit mantissa precision.
    Returns ``(w_i8 [N, K] int8, w_amax_f16 [N, K//32] float16, sqnr_db)``.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"K must be a positive multiple of 32, got K={k}")
    n_groups = k // 32

    w_i8 = torch.empty((n, k), dtype=torch.int8, device=weight.device)
    w_amax_f16 = torch.empty((n, n_groups), dtype=torch.float16, device=weight.device)
    sig_acc = 0.0
    err_acc = 0.0

    for r0 in range(0, n, 16384):
        r1 = min(r0 + 16384, n)
        sub_f = weight[r0:r1].float().reshape(r1 - r0, n_groups, 32)
        amax = sub_f.abs().amax(dim=-1)
        amax_h = amax.clamp(max=65504.0).to(torch.float16)
        amax_eff = amax_h.float()
        inv = torch.where(amax_eff > 0.0, 127.0 / amax_eff.clamp_min(1e-38), torch.zeros_like(amax_eff))
        q = torch.round(sub_f * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        deq = q.float() * (amax_eff / 127.0).unsqueeze(-1)
        sig_acc += float(sub_f.pow(2).sum().item())
        err_acc += float((sub_f - deq).pow(2).sum().item())
        w_i8[r0:r1].copy_(q.reshape(r1 - r0, k))
        w_amax_f16[r0:r1].copy_(amax_h)

    sqnr_db = 10.0 * math.log10(max(sig_acc, 1e-12) / max(err_acc, 1e-12))
    return w_i8.contiguous(), w_amax_f16.contiguous(), float(sqnr_db)


def quant_act_g32_i8_cpu(
    x: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference for warp-per-group-32 dynamic symmetric INT8 activation quantizer."""
    _ = stream_ptr
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x [M, K], got {tuple(x.shape)}")
    if x.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported x.dtype={x.dtype}; expected float16, bfloat16, or float32")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"K must be a positive multiple of 32, got K={k}")
    n_groups = k // 32
    if out_i8x4 is not None and (
        out_i8x4.shape != (m, k // 4) or out_i8x4.dtype != torch.int32 or not out_i8x4.is_contiguous()
    ):
        raise ValueError(f"out_i8x4 must be contiguous int32 {(m, k // 4)}, got {tuple(out_i8x4.shape)} {out_i8x4.dtype}")
    if out_sc is not None and (
        out_sc.shape != (m, n_groups) or out_sc.dtype != torch.float32 or not out_sc.is_contiguous()
    ):
        raise ValueError(
            f"out_sc must be contiguous float32 {(m, n_groups)}, got {tuple(out_sc.shape)} {out_sc.dtype}"
        )
    if _tensors_overlap(out_i8x4, out_sc):
        raise ValueError("out_i8x4 and out_sc must not alias overlapping storage")
    if _tensors_overlap(x, out_i8x4) or _tensors_overlap(x, out_sc):
        raise ValueError("quant_act_g32_i8 outputs must not alias input x storage")
    if m == 0:
        q_empty = out_i8x4 if out_i8x4 is not None else torch.empty((0, k // 4), dtype=torch.int32, device=x.device)
        s_empty = out_sc if out_sc is not None else torch.empty((0, n_groups), dtype=torch.float32, device=x.device)
        return q_empty, s_empty

    xg = x.float().reshape(m, n_groups, 32)
    has_nan = torch.isnan(xg).any(dim=-1)
    xg_no_nan = torch.where(torch.isnan(xg), torch.zeros_like(xg), xg)
    am = xg_no_nan.abs().amax(dim=-1)
    has_inf = torch.isinf(am) & ~has_nan
    finite_pos = (~has_nan) & (~has_inf) & (am > 0.0)

    sc = torch.zeros_like(am)
    sc = torch.where(finite_pos, am * (1.0 / 16129.0), sc)
    sc = torch.where(has_inf, am, sc)
    sc = torch.where(has_nan, torch.full_like(am, float("nan")), sc)

    safe_am = torch.where(finite_pos, am, torch.ones_like(am))
    scaled = (xg / safe_am.unsqueeze(-1)) * 127.0
    q_finite = torch.round(torch.clamp(scaled, -127.0, 127.0))
    q_finite = torch.where(finite_pos.unsqueeze(-1), q_finite, torch.zeros_like(q_finite))

    q_inf = torch.where(
        torch.isinf(xg),
        torch.where(xg > 0.0, torch.full_like(xg, 127.0), torch.full_like(xg, -127.0)),
        torch.zeros_like(xg),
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


def quant_act_g32_i8_cuda(
    x: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp-per-group-32 dynamic symmetric INT8 activation quantizer (CUDA NVRTC)."""
    dev = assert_same_cuda_device(x, out_i8x4, out_sc)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x [M, K], got {tuple(x.shape)}")
    if x.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported x.dtype={x.dtype}; expected float16, bfloat16, or float32")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"K must be a positive multiple of 32, got K={k}")
    n_groups = k // 32
    if out_i8x4 is not None and (
        out_i8x4.shape != (m, k // 4) or out_i8x4.dtype != torch.int32 or not out_i8x4.is_contiguous()
    ):
        raise ValueError(f"out_i8x4 must be contiguous int32 {(m, k // 4)}, got {tuple(out_i8x4.shape)} {out_i8x4.dtype}")
    if out_sc is not None and (
        out_sc.shape != (m, n_groups) or out_sc.dtype != torch.float32 or not out_sc.is_contiguous()
    ):
        raise ValueError(
            f"out_sc must be contiguous float32 {(m, n_groups)}, got {tuple(out_sc.shape)} {out_sc.dtype}"
        )
    if _tensors_overlap(out_i8x4, out_sc):
        raise ValueError("out_i8x4 and out_sc must not alias overlapping storage")
    if _tensors_overlap(x, out_i8x4) or _tensors_overlap(x, out_sc):
        raise ValueError("quant_act_g32_i8 outputs must not alias input x storage")

    with _cuda_stream_scope(dev, stream_ptr, x, out_i8x4, out_sc) as eff_stream:
        x_c = x.contiguous()
        if out_i8x4 is None:
            out_i8x4 = torch.empty((m, k // 4), dtype=torch.int32, device=dev)
        if out_sc is None:
            out_sc = torch.empty((m, n_groups), dtype=torch.float32, device=dev)
        if m == 0:
            return out_i8x4, out_sc

        total_g = m * n_groups
        rt = _get_w8a8_g32_dense_runtime(dev)
        rt.launch(
            "ck_quant_act_g32_i8",
            ((total_g + 3) // 4, 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(x_c.data_ptr()),
                ctypes.c_uint64(out_i8x4.data_ptr()),
                ctypes.c_uint64(out_sc.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(n_groups),
                ctypes.c_int32(_DTYPE_TO_MODE[x_c.dtype]),
            ],
            stream_ptr=eff_stream,
        )
    return out_i8x4, out_sc


def _parse_g32_weights(w_i8: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    if w_i8.ndim != 2:
        raise ValueError(f"Expected 2D w_i8, got {tuple(w_i8.shape)}")
    if w_i8.dtype == torch.int8:
        n, k = int(w_i8.shape[0]), int(w_i8.shape[1])
        if k <= 0 or (k % 32) != 0:
            raise ValueError(f"K must be a positive multiple of 32, got K={k}")
        w_c = w_i8.contiguous()
        if (w_c.storage_offset() % 4) != 0:
            w_c = w_c.clone()
        w_i32 = w_c.view(torch.int32)
    elif w_i8.dtype == torch.int32:
        n, k4 = int(w_i8.shape[0]), int(w_i8.shape[1])
        k = k4 * 4
        if k <= 0 or (k % 32) != 0:
            raise ValueError(f"K must be a positive multiple of 32, got K={k}")
        w_i32 = w_i8.contiguous()
    else:
        raise ValueError(f"w_i8 must be int8 or int32, got {w_i8.dtype}")
    return w_i32, n, k


def w8a8_g32_dp4a_dense_cpu(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    w_amax_f16: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for Group-32 W8A8-DP4A dense GEMM."""
    _ = (stream_ptr, ring_ptr)
    w_i32, n, k = _parse_g32_weights(w_i8)
    n_groups = k // 32
    if w_amax_f16.shape != (n, n_groups) or w_amax_f16.dtype != torch.float16:
        raise ValueError(
            f"w_amax_f16 must be float16 {(n, n_groups)}, got {tuple(w_amax_f16.shape)} {w_amax_f16.dtype}"
        )
    if bias is not None and (bias.shape != (n,) or bias.dtype != torch.float32):
        raise ValueError(f"bias must be float32 {(n,)}, got {tuple(bias.shape)} {bias.dtype}")

    if x_i8x4 is None or x_sc is None:
        if x.ndim != 2 or int(x.shape[1]) != k:
            raise ValueError(f"Expected 2D x [M, {k}], got {tuple(x.shape)}")
        x_i8x4, x_sc = quant_act_g32_i8_cpu(x)
    else:
        if x_i8x4.ndim != 2 or x_i8x4.dtype != torch.int32 or int(x_i8x4.shape[1]) != k // 4:
            raise ValueError(
                f"Expected int32 x_i8x4 [M, {k // 4}], got {tuple(x_i8x4.shape)} {x_i8x4.dtype}"
            )
        if x_sc.shape != (int(x_i8x4.shape[0]), n_groups) or x_sc.dtype != torch.float32:
            raise ValueError(
                f"Expected float32 x_sc {(int(x_i8x4.shape[0]), n_groups)}, got {tuple(x_sc.shape)} {x_sc.dtype}"
            )

    m = int(x_i8x4.shape[0])
    target_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else x.dtype)
    if target_dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported out_dtype={target_dtype}")
    if out is not None and (out.shape != (m, n) or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {(m, n)}, got {tuple(out.shape)}")
    if m == 0 or n == 0:
        if out is not None:
            return out
        return torch.empty((m, n), device=x_i8x4.device, dtype=target_dtype)

    xq = x_i8x4.contiguous().view(torch.int8).reshape(m, n_groups, 32).to(torch.int32)
    wq = w_i32.contiguous().view(torch.int8).reshape(n, n_groups, 32).to(torch.int32)
    dots = torch.einsum("mgd,ngd->mng", xq.float(), wq.float())
    scales = x_sc.float().unsqueeze(1) * w_amax_f16.float().unsqueeze(0)
    y = (dots * scales).sum(dim=-1)
    if bias is not None:
        y = y + bias.float().unsqueeze(0)
    y_cast = y.to(target_dtype)
    if out is not None:
        out.copy_(y_cast)
        return out
    return y_cast


def w8a8_g32_dp4a_dense_cuda(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    w_amax_f16: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> torch.Tensor:
    """Group-32 W8A8-DP4A dense GEMM (exact int32 DP4A inner-32 + FP32 group-scale accum)."""
    dev = assert_same_cuda_device(x, w_i8, w_amax_f16, bias, x_i8x4, x_sc, out)
    if w_i8.ndim != 2:
        raise ValueError(f"Expected 2D w_i8, got {tuple(w_i8.shape)}")
    if w_i8.dtype == torch.int8:
        n, k = int(w_i8.shape[0]), int(w_i8.shape[1])
    elif w_i8.dtype == torch.int32:
        n, k = int(w_i8.shape[0]), int(w_i8.shape[1]) * 4
    else:
        raise ValueError(f"w_i8 must be int8 or int32, got {w_i8.dtype}")
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"K must be a positive multiple of 32, got K={k}")
    n_groups = k // 32

    if w_amax_f16.shape != (n, n_groups) or w_amax_f16.dtype != torch.float16:
        raise ValueError(
            f"w_amax_f16 must be float16 {(n, n_groups)}, got {tuple(w_amax_f16.shape)} {w_amax_f16.dtype}"
        )
    if bias is not None and (bias.shape != (n,) or bias.dtype != torch.float32):
        raise ValueError(f"bias must be float32 {(n,)}, got {tuple(bias.shape)} {bias.dtype}")

    if x_i8x4 is None or x_sc is None:
        if x.ndim != 2 or int(x.shape[1]) != k:
            raise ValueError(f"Expected 2D x [M, {k}], got {tuple(x.shape)}")
        m = int(x.shape[0])
    else:
        if x_i8x4.ndim != 2 or x_i8x4.dtype != torch.int32 or int(x_i8x4.shape[1]) != k // 4:
            raise ValueError(
                f"Expected int32 x_i8x4 [M, {k // 4}], got {tuple(x_i8x4.shape)} {x_i8x4.dtype}"
            )
        m = int(x_i8x4.shape[0])
        if x_sc.shape != (m, n_groups) or x_sc.dtype != torch.float32:
            raise ValueError(f"Expected float32 x_sc {(m, n_groups)}, got {tuple(x_sc.shape)} {x_sc.dtype}")

    target_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else x.dtype)
    if target_dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported out_dtype={target_dtype}")
    if out is not None and (out.shape != (m, n) or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {(m, n)}, got {tuple(out.shape)}")

    with _cuda_stream_scope(dev, stream_ptr, x, w_i8, w_amax_f16, bias, x_i8x4, x_sc, out) as eff_stream:
        if out is None:
            out = torch.empty((m, n), device=dev, dtype=target_dtype)
        if m == 0 or n == 0:
            return out

        w_i32, _, _ = _parse_g32_weights(w_i8)
        if (w_i32.data_ptr() & 15) != 0:
            w_i32 = w_i32.clone()
        ws_c = w_amax_f16.contiguous()
        bias_c = bias.contiguous() if bias is not None else None

        if x_i8x4 is None or x_sc is None:
            xi_c, xsc_c = quant_act_g32_i8_cuda(x, stream_ptr=eff_stream)
        else:
            xi_c = x_i8x4.contiguous()
            xsc_c = x_sc.contiguous()
        if (xi_c.data_ptr() & 15) != 0:
            xi_c = xi_c.clone()

        if m <= 8 or n >= 8192:
            m_chunk = m
            grid_y = 1
        else:
            m_chunk = 8
            grid_y = (m + 7) // 8
            if grid_y > 65535:
                m_chunk = (((m + 65534) // 65535 + 7) // 8) * 8
                grid_y = (m + m_chunk - 1) // m_chunk

        eff_ring_ptr = resolve_prefetch_ring_ptr(dev, ring_ptr)
        rt = _get_w8a8_g32_dense_runtime(dev)
        if m == 1:
            if n <= 1024:
                warps_per_cta = 1
            elif n <= 4096:
                warps_per_cta = 2
            else:
                warps_per_cta = 4
            rt.launch(
                "ck_w8a8_g32_dp4a_dense_m1",
                ((n + warps_per_cta - 1) // warps_per_cta, 1, 1),
                (warps_per_cta * 32, 1, 1),
                [
                    ctypes.c_uint64(xi_c.data_ptr()),
                    ctypes.c_uint64(xsc_c.data_ptr()),
                    ctypes.c_uint64(w_i32.data_ptr()),
                    ctypes.c_uint64(ws_c.data_ptr()),
                    ctypes.c_uint64(bias_c.data_ptr() if bias_c is not None else 0),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_int32(n),
                    ctypes.c_int32(n_groups),
                    ctypes.c_int32(_DTYPE_TO_MODE[target_dtype]),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )
        elif 2 <= m <= 16:
            if n <= 1024:
                warps_per_cta = 1
            elif n <= 4096:
                warps_per_cta = 2
            else:
                warps_per_cta = 4
            rt.launch(
                "ck_w8a8_g32_dp4a_dense_smallm",
                ((n + warps_per_cta - 1) // warps_per_cta, (m + 4) // 5, 1),
                (warps_per_cta * 32, 1, 1),
                [
                    ctypes.c_uint64(xi_c.data_ptr()),
                    ctypes.c_uint64(xsc_c.data_ptr()),
                    ctypes.c_uint64(w_i32.data_ptr()),
                    ctypes.c_uint64(ws_c.data_ptr()),
                    ctypes.c_uint64(bias_c.data_ptr() if bias_c is not None else 0),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(n_groups),
                    ctypes.c_int32(_DTYPE_TO_MODE[target_dtype]),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )
        else:
            rt.launch(
                "ck_w8a8_g32_dp4a_dense",
                ((n + 3) // 4, grid_y, 1),
                (128, 1, 1),
                [
                    ctypes.c_uint64(xi_c.data_ptr()),
                    ctypes.c_uint64(xsc_c.data_ptr()),
                    ctypes.c_uint64(w_i32.data_ptr()),
                    ctypes.c_uint64(ws_c.data_ptr()),
                    ctypes.c_uint64(bias_c.data_ptr() if bias_c is not None else 0),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(n_groups),
                    ctypes.c_int32(m_chunk),
                    ctypes.c_int32(_DTYPE_TO_MODE[target_dtype]),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )
    return out


def w8a8_g32_dp4a_dense_prequant_cpu(
    x_i8x4: torch.Tensor,
    x_sc: torch.Tensor,
    w_i8x4: torch.Tensor,
    w_amax: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for Group-32 W8A8-DP4A dense GEMM consuming prequantized ``(x_i8x4, x_sc)``."""
    _ = (stream_ptr, ring_ptr)
    if x_i8x4.ndim != 2:
        raise ValueError(f"Expected 2D x_i8x4, got {tuple(x_i8x4.shape)}")
    if x_i8x4.dtype == torch.int8:
        k = int(x_i8x4.shape[1])
        if k <= 0 or (k % 32) != 0:
            raise ValueError(f"K must be a positive multiple of 32, got K={k}")
        xc = x_i8x4.contiguous()
        if (xc.storage_offset() % 4) != 0:
            xc = xc.clone()
        x_i32 = xc.view(torch.int32)
    elif x_i8x4.dtype == torch.int32:
        x_i32 = x_i8x4
    else:
        raise ValueError(f"x_i8x4 must be int32 or int8, got {x_i8x4.dtype}")
    dummy_x = torch.empty((0,), dtype=out_dtype, device=x_i32.device)
    return w8a8_g32_dp4a_dense_cpu(
        dummy_x,
        w_i8x4,
        w_amax,
        bias=bias,
        x_i8x4=x_i32,
        x_sc=x_sc,
        out=out,
        out_dtype=out_dtype,
    )


def w8a8_g32_dp4a_dense_prequant_cuda(
    x_i8x4: torch.Tensor,
    x_sc: torch.Tensor,
    w_i8x4: torch.Tensor,
    w_amax: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> torch.Tensor:
    """Group-32 W8A8-DP4A dense GEMM consuming shared prequantized ``(x_i8x4, x_sc)`` (zero extra quant launch)."""
    if x_i8x4.ndim != 2:
        raise ValueError(f"Expected 2D x_i8x4, got {tuple(x_i8x4.shape)}")
    if x_i8x4.dtype == torch.int8:
        k = int(x_i8x4.shape[1])
        if k <= 0 or (k % 32) != 0:
            raise ValueError(f"K must be a positive multiple of 32, got K={k}")
        dev = assert_same_cuda_device(x_i8x4, x_sc, w_i8x4, w_amax, bias, out)
        with _cuda_stream_scope(dev, stream_ptr, x_i8x4) as eff_stream:
            xc = x_i8x4.contiguous()
            if (xc.data_ptr() & 15) != 0 or (xc.storage_offset() % 4) != 0:
                xc = xc.clone()
            x_i32 = xc.view(torch.int32)
            dummy_x = torch.empty((0,), dtype=out_dtype, device=dev)
            return w8a8_g32_dp4a_dense_cuda(
                dummy_x,
                w_i8x4,
                w_amax,
                bias=bias,
                x_i8x4=x_i32,
                x_sc=x_sc,
                out=out,
                out_dtype=out_dtype,
                stream_ptr=eff_stream,
                ring_ptr=ring_ptr,
            )
    if x_i8x4.dtype != torch.int32:
        raise ValueError(f"x_i8x4 must be int32 or int8, got {x_i8x4.dtype}")
    dummy_x = torch.empty((0,), dtype=out_dtype, device=x_i8x4.device)
    return w8a8_g32_dp4a_dense_cuda(
        dummy_x,
        w_i8x4,
        w_amax,
        bias=bias,
        x_i8x4=x_i8x4,
        x_sc=x_sc,
        out=out,
        out_dtype=out_dtype,
        stream_ptr=stream_ptr,
        ring_ptr=ring_ptr,
    )


def w8a8_g32_dp4a_dense_prequant_multi_cpu(
    x_i8x4: torch.Tensor,
    x_sc: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    w_amaxes: tuple[torch.Tensor, ...],
    biases: tuple[torch.Tensor | None, ...] | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """CPU reference for multi-projection prequantized Group-32 W8A8-DP4A GEMM."""
    _ = (stream_ptr, ring_ptr)
    if len(weights) != len(w_amaxes) or len(weights) < 1:
        raise ValueError("weights and w_amaxes must be non-empty tuples of equal length")
    b_tup = biases if biases is not None else (None,) * len(weights)
    return tuple(
        w8a8_g32_dp4a_dense_prequant_cpu(x_i8x4, x_sc, w, ws, bias=b, out_dtype=out_dtype)
        for w, ws, b in zip(weights, w_amaxes, b_tup, strict=True)
    )


def w8a8_g32_dp4a_dense_prequant_multi_cuda(
    x_i8x4: torch.Tensor,
    x_sc: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    w_amaxes: tuple[torch.Tensor, ...],
    biases: tuple[torch.Tensor | None, ...] | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Single-launch M=1..16 multi-projection (2 or 3 outputs) Group-32 W8A8-DP4A GEMV."""
    n_proj = len(weights)
    if n_proj != len(w_amaxes) or n_proj < 1:
        raise ValueError("weights and w_amaxes must be non-empty tuples of equal length")
    b_tup = biases if biases is not None else (None,) * n_proj
    if len(b_tup) != n_proj:
        raise ValueError("biases must match length of weights")
    if x_i8x4.ndim != 2 or x_i8x4.dtype != torch.int32 or not (1 <= int(x_i8x4.shape[0]) <= 16) or n_proj not in (2, 3):
        return tuple(
            w8a8_g32_dp4a_dense_prequant_cuda(
                x_i8x4, x_sc, w, ws, bias=b, out_dtype=out_dtype, stream_ptr=stream_ptr, ring_ptr=ring_ptr
            )
            for w, ws, b in zip(weights, w_amaxes, b_tup, strict=True)
        )
    if out_dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported out_dtype={out_dtype}")

    m = int(x_i8x4.shape[0])
    k = int(x_i8x4.shape[1]) * 4
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"K must be a positive multiple of 32, got K={k}")
    n_groups = k // 32
    if x_sc.shape != (m, n_groups) or x_sc.dtype != torch.float32:
        raise ValueError(f"Expected float32 x_sc ({m}, {n_groups}), got {tuple(x_sc.shape)} {x_sc.dtype}")

    dev = assert_same_cuda_device(x_i8x4, x_sc, *weights, *w_amaxes, *b_tup)
    with _cuda_stream_scope(dev, stream_ptr, x_i8x4, x_sc, *weights, *w_amaxes, *b_tup) as eff_stream:
        xi_c = x_i8x4.contiguous()
        if (xi_c.data_ptr() & 15) != 0:
            xi_c = xi_c.clone()
        xsc_c = x_sc.contiguous()

        w_ptrs = [0, 0, 0]
        ws_ptrs = [0, 0, 0]
        b_ptrs = [0, 0, 0]
        y_ptrs = [0, 0, 0]
        n_dims = [0, 0, 0]
        outs: list[torch.Tensor] = []
        keep_refs: list[torch.Tensor] = []

        for idx in range(n_proj):
            w_i32, n_i, k_i = _parse_g32_weights(weights[idx])
            if k_i != k:
                raise ValueError(f"Projection {idx} K={k_i} does not match x K={k}")
            if (w_i32.data_ptr() & 15) != 0:
                w_i32 = w_i32.clone()
            ws_c = w_amaxes[idx].contiguous()
            if ws_c.shape != (n_i, n_groups) or ws_c.dtype != torch.float16:
                raise ValueError(f"Projection {idx} w_amax must be float16 {(n_i, n_groups)}")
            b_c = None
            if b_tup[idx] is not None:
                b_c = b_tup[idx].contiguous()
                if b_c.shape != (n_i,) or b_c.dtype != torch.float32:
                    raise ValueError(f"Projection {idx} bias must be float32 {(n_i,)}")
                keep_refs.append(b_c)
            y_i = torch.empty((m, n_i), device=dev, dtype=out_dtype)
            keep_refs.extend((w_i32, ws_c))
            outs.append(y_i)
            w_ptrs[idx] = w_i32.data_ptr()
            ws_ptrs[idx] = ws_c.data_ptr()
            b_ptrs[idx] = b_c.data_ptr() if b_c is not None else 0
            y_ptrs[idx] = y_i.data_ptr()
            n_dims[idx] = n_i

        total_n = n_dims[0] + n_dims[1] + n_dims[2]
        if total_n > 0:
            eff_ring_ptr = resolve_prefetch_ring_ptr(dev, ring_ptr)
            warps_per_cta = 1 if total_n <= 1024 else (2 if total_n <= 4096 else 4)
            rt = _get_w8a8_g32_dense_runtime(dev)
            if m == 1:
                rt.launch(
                    "ck_w8a8_g32_dp4a_dense_m1_multi3",
                    ((total_n + warps_per_cta - 1) // warps_per_cta, 1, 1),
                    (warps_per_cta * 32, 1, 1),
                    [
                        ctypes.c_uint64(xi_c.data_ptr()),
                        ctypes.c_uint64(xsc_c.data_ptr()),
                        ctypes.c_uint64(w_ptrs[0]), ctypes.c_uint64(ws_ptrs[0]), ctypes.c_uint64(b_ptrs[0]), ctypes.c_uint64(y_ptrs[0]), ctypes.c_int32(n_dims[0]),
                        ctypes.c_uint64(w_ptrs[1]), ctypes.c_uint64(ws_ptrs[1]), ctypes.c_uint64(b_ptrs[1]), ctypes.c_uint64(y_ptrs[1]), ctypes.c_int32(n_dims[1]),
                        ctypes.c_uint64(w_ptrs[2]), ctypes.c_uint64(ws_ptrs[2]), ctypes.c_uint64(b_ptrs[2]), ctypes.c_uint64(y_ptrs[2]), ctypes.c_int32(n_dims[2]),
                        ctypes.c_int32(n_groups),
                        ctypes.c_int32(_DTYPE_TO_MODE[out_dtype]),
                        ctypes.c_uint64(eff_ring_ptr),
                    ],
                    stream_ptr=eff_stream,
                )
            else:
                rt.launch(
                    "ck_w8a8_g32_dp4a_dense_smallm_multi3",
                    ((total_n + warps_per_cta - 1) // warps_per_cta, (m + 4) // 5, 1),
                    (warps_per_cta * 32, 1, 1),
                    [
                        ctypes.c_uint64(xi_c.data_ptr()),
                        ctypes.c_uint64(xsc_c.data_ptr()),
                        ctypes.c_uint64(w_ptrs[0]), ctypes.c_uint64(ws_ptrs[0]), ctypes.c_uint64(b_ptrs[0]), ctypes.c_uint64(y_ptrs[0]), ctypes.c_int32(n_dims[0]),
                        ctypes.c_uint64(w_ptrs[1]), ctypes.c_uint64(ws_ptrs[1]), ctypes.c_uint64(b_ptrs[1]), ctypes.c_uint64(y_ptrs[1]), ctypes.c_int32(n_dims[1]),
                        ctypes.c_uint64(w_ptrs[2]), ctypes.c_uint64(ws_ptrs[2]), ctypes.c_uint64(b_ptrs[2]), ctypes.c_uint64(y_ptrs[2]), ctypes.c_int32(n_dims[2]),
                        ctypes.c_int32(m),
                        ctypes.c_int32(n_groups),
                        ctypes.c_int32(_DTYPE_TO_MODE[out_dtype]),
                        ctypes.c_uint64(eff_ring_ptr),
                    ],
                    stream_ptr=eff_stream,
                )
    return tuple(outs)


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

_QUANT_G32_PARAMS = {
    "x": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
}

register_nvrtc_op(
    "quant_act_g32_i8",
    cuda_fn=quant_act_g32_i8_cuda,
    cpu_fn=quant_act_g32_i8_cpu,
    cuda_constraints=FunctionConstraints(params=_QUANT_G32_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_QUANT_G32_PARAMS, default_devices={"cpu"}),
)

_G32_DENSE_PARAMS = {
    "x": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
    "w_i8": ParamConstraint(dtypes=frozenset({torch.int8, torch.int32}), shape_rules=()),
    "w_amax_f16": ParamConstraint(dtypes=frozenset({torch.float16}), shape_rules=()),
}

register_nvrtc_op(
    "w8a8_g32_dp4a_dense",
    cuda_fn=w8a8_g32_dp4a_dense_cuda,
    cpu_fn=w8a8_g32_dp4a_dense_cpu,
    cuda_constraints=FunctionConstraints(params=_G32_DENSE_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_G32_DENSE_PARAMS, default_devices={"cpu"}),
)

_G32_DENSE_PREQUANT_PARAMS = {
    "x_i8x4": ParamConstraint(dtypes=frozenset({torch.int32, torch.int8}), shape_rules=()),
    "x_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
    "w_i8x4": ParamConstraint(dtypes=frozenset({torch.int8, torch.int32}), shape_rules=()),
    "w_amax": ParamConstraint(dtypes=frozenset({torch.float16}), shape_rules=()),
}

register_nvrtc_op(
    "w8a8_g32_dp4a_dense_prequant",
    cuda_fn=w8a8_g32_dp4a_dense_prequant_cuda,
    cpu_fn=w8a8_g32_dp4a_dense_prequant_cpu,
    cuda_constraints=FunctionConstraints(params=_G32_DENSE_PREQUANT_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_G32_DENSE_PREQUANT_PARAMS, default_devices={"cpu"}),
)

_G32_DENSE_PREQUANT_MULTI_PARAMS = {
    "x_i8x4": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "x_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
}

register_nvrtc_op(
    "w8a8_g32_dp4a_dense_prequant_multi",
    cuda_fn=w8a8_g32_dp4a_dense_prequant_multi_cuda,
    cpu_fn=w8a8_g32_dp4a_dense_prequant_multi_cpu,
    cuda_constraints=FunctionConstraints(params=_G32_DENSE_PREQUANT_MULTI_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_G32_DENSE_PREQUANT_MULTI_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "W8A8_G32_DENSE_KERNELS",
    "W8A8_G32_DENSE_SRC",
    "_get_w8a8_g32_dense_runtime",
    "quant_act_g32_i8_cpu",
    "quant_act_g32_i8_cuda",
    "quantize_weights_g32_i8",
    "w8a8_g32_dp4a_dense_cpu",
    "w8a8_g32_dp4a_dense_cuda",
    "w8a8_g32_dp4a_dense_prequant_cpu",
    "w8a8_g32_dp4a_dense_prequant_cuda",
    "w8a8_g32_dp4a_dense_prequant_multi_cpu",
    "w8a8_g32_dp4a_dense_prequant_multi_cuda",
]
