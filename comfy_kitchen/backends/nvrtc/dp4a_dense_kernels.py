# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Universal sm_75..sm_120 W8A8-DP4A Dense/lm_head Kernels & 1-ms sm_75 Sub-SKU Probe.

Hardware-grounded modular primitives (header-free NVRTC, 0 B register spills across
sm_75..sm_120, zero __expf, zero PDL, CUDA-Graph safe):

  1. ``detect_sm75_subarch(device)`` & ``probe_hmma_vs_hfma2(device)``:
     1-ms cached ``HMMA (mma.sync.aligned.m16n8k8) vs HFMA2 (fma.rn.f16x2)`` microprobe
     that distinguishes Turing Tensor-Core SKUs (``"sm_75_tc"``: TU102/TU104/TU106/T4)
     from non-Tensor-Core Turing SKUs (``"sm_75_notc"``: TU116/TU117 GTX 16-series,
     where cuBLAS FP16 traps HMMA emulation at ~0.56 TFLOPS while native DP4A hits
     21.24 TOPS).
  2. ``quant_act_per_token_i8_cuda``:
     Dynamic per-token symmetric INT8 activation quantizer (FP16 / BF16 / FP32 input).
  3. ``w8a8_dp4a_dense_cuda`` (unified ``ck_w8a8_dp4a_dense_unified`` +
     weight-stationary ``ck_w8a8_dp4a_dense_tm8`` / ``ck_w8a8_dp4a_dense_tm16``):
     - Unified ``m0 += 8`` L1-weight-resident loop with 2x-unrolled ``q += 64``
       ``uint4`` prefetch, ``M==1`` 4-accumulator ILP fast path, and explicit
       ``q < n_u4`` K-tail & ``row < N`` guards (0 B stack frame and 0 B spills
       across sm_75..sm_120).
"""
from __future__ import annotations

import ctypes
import threading
import time
from typing import Any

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
# Header-free NVRTC Source 1: 1-ms HMMA vs HFMA2 sub-SKU microprobe (sm_75+)
# ---------------------------------------------------------------------------

SM75_PROBE_SRC = r"""
typedef unsigned int uint32_t;

extern "C" __global__ void __launch_bounds__(128, 4) ck_probe_hmma_m16n8k8(
    float* __restrict__ out,
    int iters
) {
    int tid = (int)threadIdx.x;
    uint32_t a0 = 0x3C003C00u ^ (uint32_t)(tid & 1);
    uint32_t a1 = 0x3C003C00u;
    uint32_t b0 = 0x3C003C00u;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%8, %9}, {%10}, {%0, %1, %2, %3};\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%4, %5, %6, %7}, {%8, %9}, {%10}, {%4, %5, %6, %7};\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%8, %9}, {%10}, {%0, %1, %2, %3};\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
            "{%4, %5, %6, %7}, {%8, %9}, {%10}, {%4, %5, %6, %7};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3),
              "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
            : "r"(a0), "r"(a1), "r"(b0)
        );
    }
    if (blockIdx.x == 0 && tid == 0) {
        out[0] = d0 + d1 + d2 + d3 + e0 + e1 + e2 + e3;
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) ck_probe_hfma2(
    uint32_t* __restrict__ out,
    int iters
) {
    int tid = (int)threadIdx.x;
    uint32_t a = 0x3C003C00u;  // (1.0h, 1.0h)
    uint32_t b = 0x38003800u;  // (0.5h, 0.5h)
    uint32_t c0 = (uint32_t)(tid & 1) ? 0x34003400u : 0x30003000u;
    uint32_t c1 = 0x34003400u;
    uint32_t c2 = 0x30003000u;
    uint32_t c3 = 0x34003400u;
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "fma.rn.f16x2 %0, %4, %5, %0;\n"
            "fma.rn.f16x2 %1, %4, %5, %1;\n"
            "fma.rn.f16x2 %2, %4, %5, %2;\n"
            "fma.rn.f16x2 %3, %4, %5, %3;\n"
            "fma.rn.f16x2 %0, %4, %5, %0;\n"
            "fma.rn.f16x2 %1, %4, %5, %1;\n"
            "fma.rn.f16x2 %2, %4, %5, %2;\n"
            "fma.rn.f16x2 %3, %4, %5, %3;\n"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
            : "r"(a), "r"(b)
        );
    }
    if (blockIdx.x == 0 && tid == 0) {
        out[0] = c0 ^ c1 ^ c2 ^ c3;
    }
}
"""

_SM75_PROBE_KERNELS = ("ck_probe_hmma_m16n8k8", "ck_probe_hfma2")

# ---------------------------------------------------------------------------
# Header-free NVRTC Source 2: Compile-time unrolled W8A8-DP4A Dense + Quantizer
# ---------------------------------------------------------------------------

DP4A_DENSE_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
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

__device__ __forceinline__ int quant_round_i8_safe(float v, float gmax, float inv, int row_kind) {
    // row_kind: 0 = zero/NaN -> 0; 1 = normal finite -> v * inv; 2 = tiny finite -> (v / gmax) * 127;
    //           3 = +/-Inf present -> +/-127 for Inf, 0 for finite.
    if (row_kind == 0) return 0;
    if (row_kind == 3) {
        if (!isfinite(v)) return (v > 0.0f) ? 127 : ((-127) & 0xFF);
        return 0;
    }
    float scaled = (row_kind == 2) ? ((v / gmax) * 127.0f) : (v * inv);
    float q = rintf(fmaxf(-127.0f, fminf(127.0f, scaled)));
    return ((int)q) & 0xFF;
}

// Dynamic per-token symmetric INT8 quantizer.
// in_mode: 0 = FP16, 1 = BF16, 2 = FP32. K must be a multiple of 4.
extern "C" __global__ void __launch_bounds__(256, 4) ck_quant_tok_to_i8(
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

    float mx = 0.0f;
    int has_nan = 0;
    if (in_mode == 0) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(X) + (int64_t)t * K;
        for (int d = tid; d < K; d += 256) {
            float raw = f16_to_f32(__ldg(row + d));
            if (isnan(raw)) has_nan = 1;
            else {
                float v = fabsf(raw);
                if (v > mx) mx = v;
            }
        }
    } else if (in_mode == 1) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(X) + (int64_t)t * K;
        for (int d = tid; d < K; d += 256) {
            float raw = bf16_to_f32(__ldg(row + d));
            if (isnan(raw)) has_nan = 1;
            else {
                float v = fabsf(raw);
                if (v > mx) mx = v;
            }
        }
    } else {
        const float* row = reinterpret_cast<const float*>(X) + (int64_t)t * K;
        for (int d = tid; d < K; d += 256) {
            float raw = __ldg(row + d);
            if (isnan(raw)) has_nan = 1;
            else {
                float v = fabsf(raw);
                if (v > mx) mx = v;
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

    float sc = 0.0f;
    float inv = 0.0f;
    int row_kind = 0;
    if (row_nan) {
        sc = __uint_as_float(0x7FC00000u);
        row_kind = 0;
    } else if (!isfinite(gmax)) {
        sc = gmax;
        row_kind = 3;
    } else if (gmax > 0.0f) {
        sc = gmax / 127.0f;
        if (gmax > 1e-30f) {
            inv = 127.0f / gmax;
            row_kind = 1;
        } else {
            row_kind = 2;
        }
    }
    if (tid == 0) x_sc[t] = sc;

    int K4 = K >> 2;
    int32_t* out = X_i8 + (int64_t)t * K4;
    if (in_mode == 0) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(X) + (int64_t)t * K;
        for (int q = tid; q < K4; q += 256) {
            int d = q << 2;
            int b0 = quant_round_i8_safe(f16_to_f32(__ldg(row + d + 0)), gmax, inv, row_kind);
            int b1 = quant_round_i8_safe(f16_to_f32(__ldg(row + d + 1)), gmax, inv, row_kind);
            int b2 = quant_round_i8_safe(f16_to_f32(__ldg(row + d + 2)), gmax, inv, row_kind);
            int b3 = quant_round_i8_safe(f16_to_f32(__ldg(row + d + 3)), gmax, inv, row_kind);
            out[q] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    } else if (in_mode == 1) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(X) + (int64_t)t * K;
        for (int q = tid; q < K4; q += 256) {
            int d = q << 2;
            int b0 = quant_round_i8_safe(bf16_to_f32(__ldg(row + d + 0)), gmax, inv, row_kind);
            int b1 = quant_round_i8_safe(bf16_to_f32(__ldg(row + d + 1)), gmax, inv, row_kind);
            int b2 = quant_round_i8_safe(bf16_to_f32(__ldg(row + d + 2)), gmax, inv, row_kind);
            int b3 = quant_round_i8_safe(bf16_to_f32(__ldg(row + d + 3)), gmax, inv, row_kind);
            out[q] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    } else {
        const float* row = reinterpret_cast<const float*>(X) + (int64_t)t * K;
        for (int q = tid; q < K4; q += 256) {
            int d = q << 2;
            int b0 = quant_round_i8_safe(__ldg(row + d + 0), gmax, inv, row_kind);
            int b1 = quant_round_i8_safe(__ldg(row + d + 1), gmax, inv, row_kind);
            int b2 = quant_round_i8_safe(__ldg(row + d + 2), gmax, inv, row_kind);
            int b3 = quant_round_i8_safe(__ldg(row + d + 3), gmax, inv, row_kind);
            out[q] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
}

__device__ __forceinline__ int64_t warp_sum_i64(int64_t s) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t lo = (uint32_t)s;
        uint32_t hi = (uint32_t)((unsigned long long)s >> 32);
        lo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
        hi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
        s += (int64_t)(((unsigned long long)hi << 32) | (unsigned long long)lo);
    }
    return s;
}

// Compile-time unrolled weight-stationary W8A8-DP4A GEMM core.
// Every accumulator acc[0..TM-1] is statically indexed -> 0 B stack frame & 0 B register spills!
// out_mode: 0 = FP16, 1 = BF16, 2 = FP32. K4 = K / 4, K must be a multiple of 16.
template <int TM>
__device__ __forceinline__ void dp4a_dense_ws_core(
    const int32_t* __restrict__ X_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ W_i8,
    const float*   __restrict__ w_sc,
    const float*   __restrict__ bias,
    void*          __restrict__ Y,
    int M, int N, int K4, int out_mode
) {
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = ((int)blockIdx.x << 2) + wid;
    int m0 = (int)blockIdx.y * TM;
    int m_cnt = M - m0;
    if (m_cnt > TM) m_cnt = TM;
    if (row >= N || m_cnt <= 0) return;

    int acc[TM];
    #pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0;

    int n_u4 = K4 >> 2;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_i8 + (int64_t)row * K4);
    const uint4* x_base = reinterpret_cast<const uint4*>(X_i8 + (int64_t)m0 * K4);

    if (m_cnt == TM) {
        for (int q = lane; q < n_u4; q += 32) {
            uint4 wv = __ldg(w_row + q);
            #pragma unroll
            for (int t = 0; t < TM; ++t) {
                uint4 xv = __ldg(x_base + (int64_t)t * n_u4 + q);
                int s = acc[t];
                s = __dp4a((int)xv.x, (int)wv.x, s);
                s = __dp4a((int)xv.y, (int)wv.y, s);
                s = __dp4a((int)xv.z, (int)wv.z, s);
                s = __dp4a((int)xv.w, (int)wv.w, s);
                acc[t] = s;
            }
        }
    } else {
        for (int q = lane; q < n_u4; q += 32) {
            uint4 wv = __ldg(w_row + q);
            #pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t < m_cnt) {
                    uint4 xv = __ldg(x_base + (int64_t)t * n_u4 + q);
                    int s = acc[t];
                    s = __dp4a((int)xv.x, (int)wv.x, s);
                    s = __dp4a((int)xv.y, (int)wv.y, s);
                    s = __dp4a((int)xv.z, (int)wv.z, s);
                    s = __dp4a((int)xv.w, (int)wv.w, s);
                    acc[t] = s;
                }
            }
        }
    }

    float ws = w_sc[row];
    float b_val = (bias != 0) ? bias[row] : 0.0f;
    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < m_cnt) {
            int64_t sv = warp_sum_i64((int64_t)acc[t]);
            if (lane == 0) {
                float val = fmaf((float)sv * ws, x_sc[m0 + t], b_val);
                int64_t out_idx = (int64_t)(m0 + t) * N + row;
                if (out_mode == 0) {
                    reinterpret_cast<uint16_t*>(Y)[out_idx] = f32_to_f16(val);
                } else if (out_mode == 1) {
                    reinterpret_cast<uint16_t*>(Y)[out_idx] = f32_to_bf16(val);
                } else {
                    reinterpret_cast<float*>(Y)[out_idx] = val;
                }
            }
        }
    }
}

// Compile-time unrolled tile_m = 8 (optimal for M <= 8; reads W once per 8 tokens)
extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_dp4a_dense_tm8(
    const int32_t* __restrict__ X_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ W_i8,
    const float*   __restrict__ w_sc,
    const float*   __restrict__ bias,
    void*          __restrict__ Y,
    int M, int N, int K4, int out_mode
) {
    dp4a_dense_ws_core<8>(X_i8, x_sc, W_i8, w_sc, bias, Y, M, N, K4, out_mode);
}

// Compile-time unrolled tile_m = 16 (weight-stationary across 16 tokens; (128, 2) prevents cu132 sm_120 spill)
extern "C" __global__ void __launch_bounds__(128, 2) ck_w8a8_dp4a_dense_tm16(
    const int32_t* __restrict__ X_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ W_i8,
    const float*   __restrict__ w_sc,
    const float*   __restrict__ bias,
    void*          __restrict__ Y,
    int M, int N, int K4, int out_mode
) {
    dp4a_dense_ws_core<16>(X_i8, x_sc, W_i8, w_sc, bias, Y, M, N, K4, out_mode);
}

__device__ __forceinline__ int32_t dp4a_s32(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void store_dp4a_out(void* __restrict__ Y, int64_t idx, float val, int out_mode) {
    if (out_mode == 0) {
        reinterpret_cast<uint16_t*>(Y)[idx] = f32_to_f16(val);
    } else if (out_mode == 1) {
        reinterpret_cast<uint16_t*>(Y)[idx] = f32_to_bf16(val);
    } else {
        reinterpret_cast<float*>(Y)[idx] = val;
    }
}

// Unified m0+=8 L1-weight-resident loop + 2x-unrolled q+=64 uint4 prefetch +
// M==1 4-accumulator ILP fast path + explicit q < n_u4 K-tail & row < N guards.
// 0 B stack frame & 0 B register spills across sm_75..sm_120; bitwise identical to tm8/tm16.
extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_dp4a_dense_unified(
    const int32_t* __restrict__ X_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ W_i8,
    const float*   __restrict__ w_sc,
    const float*   __restrict__ bias,
    void*          __restrict__ Y,
    int M, int N, int K4, int out_mode
) {
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row = ((int)blockIdx.x << 2) + wid;
    if (row >= N) return;

    const int n_u4 = K4 >> 2;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_i8 + (int64_t)row * K4);
    const float ws = __ldg(w_sc + row);
    const float b_val = (bias != 0) ? __ldg(bias + row) : 0.0f;
    const int64_t yb = (int64_t)row;

    if (M == 1) {
        const uint4* x_row = reinterpret_cast<const uint4*>(X_i8);
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        int q = lane;
        #pragma unroll 1
        for (; q + 32 < n_u4; q += 64) {
            uint4 wv0 = __ldg(w_row + q);
            uint4 wv1 = __ldg(w_row + q + 32);
            uint4 xv0 = __ldg(x_row + q);
            uint4 xv1 = __ldg(x_row + q + 32);
            a0 = dp4a_s32((int32_t)xv0.x, (int32_t)wv0.x, a0);
            a1 = dp4a_s32((int32_t)xv0.y, (int32_t)wv0.y, a1);
            a2 = dp4a_s32((int32_t)xv0.z, (int32_t)wv0.z, a2);
            a3 = dp4a_s32((int32_t)xv0.w, (int32_t)wv0.w, a3);
            a0 = dp4a_s32((int32_t)xv1.x, (int32_t)wv1.x, a0);
            a1 = dp4a_s32((int32_t)xv1.y, (int32_t)wv1.y, a1);
            a2 = dp4a_s32((int32_t)xv1.z, (int32_t)wv1.z, a2);
            a3 = dp4a_s32((int32_t)xv1.w, (int32_t)wv1.w, a3);
        }
        for (; q < n_u4; q += 32) {
            uint4 wv = __ldg(w_row + q);
            uint4 xv = __ldg(x_row + q);
            a0 = dp4a_s32((int32_t)xv.x, (int32_t)wv.x, a0);
            a1 = dp4a_s32((int32_t)xv.y, (int32_t)wv.y, a1);
            a2 = dp4a_s32((int32_t)xv.z, (int32_t)wv.z, a2);
            a3 = dp4a_s32((int32_t)xv.w, (int32_t)wv.w, a3);
        }
        int64_t sv = warp_sum_i64(((int64_t)a0 + (int64_t)a1) + ((int64_t)a2 + (int64_t)a3));
        if (lane == 0) {
            float val = fmaf((float)sv * ws, __ldg(x_sc), b_val);
            store_dp4a_out(Y, yb, val, out_mode);
        }
        return;
    }

    const int64_t xk = (int64_t)n_u4;
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mt = (M - m0 >= 8) ? 8 : (M - m0);
        int32_t acc[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0;
        const uint4* xb = reinterpret_cast<const uint4*>(X_i8 + (int64_t)m0 * K4);

        if (mt == 8) {
            int q = lane;
            #pragma unroll 1
            for (; q + 32 < n_u4; q += 64) {
                uint4 wv0 = __ldg(w_row + q);
                uint4 wv1 = __ldg(w_row + q + 32);
                const uint4* x0 = xb + q;
                const uint4* x1 = xb + q + 32;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    uint4 xv0 = __ldg(x0 + (int64_t)t * xk);
                    uint4 xv1 = __ldg(x1 + (int64_t)t * xk);
                    acc[t] = dp4a_s32((int32_t)xv0.x, (int32_t)wv0.x, acc[t]);
                    acc[t] = dp4a_s32((int32_t)xv0.y, (int32_t)wv0.y, acc[t]);
                    acc[t] = dp4a_s32((int32_t)xv0.z, (int32_t)wv0.z, acc[t]);
                    acc[t] = dp4a_s32((int32_t)xv0.w, (int32_t)wv0.w, acc[t]);
                    acc[t] = dp4a_s32((int32_t)xv1.x, (int32_t)wv1.x, acc[t]);
                    acc[t] = dp4a_s32((int32_t)xv1.y, (int32_t)wv1.y, acc[t]);
                    acc[t] = dp4a_s32((int32_t)xv1.z, (int32_t)wv1.z, acc[t]);
                    acc[t] = dp4a_s32((int32_t)xv1.w, (int32_t)wv1.w, acc[t]);
                }
            }
            for (; q < n_u4; q += 32) {
                uint4 wv = __ldg(w_row + q);
                const uint4* x0 = xb + q;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    uint4 xv = __ldg(x0 + (int64_t)t * xk);
                    acc[t] = dp4a_s32((int32_t)xv.x, (int32_t)wv.x, acc[t]);
                    acc[t] = dp4a_s32((int32_t)xv.y, (int32_t)wv.y, acc[t]);
                    acc[t] = dp4a_s32((int32_t)xv.z, (int32_t)wv.z, acc[t]);
                    acc[t] = dp4a_s32((int32_t)xv.w, (int32_t)wv.w, acc[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                int64_t sv = warp_sum_i64((int64_t)acc[t]);
                if (lane == 0) {
                    float val = fmaf((float)sv * ws, __ldg(x_sc + m0 + t), b_val);
                    store_dp4a_out(Y, (int64_t)(m0 + t) * N + yb, val, out_mode);
                }
            }
        } else {
            int q = lane;
            #pragma unroll 1
            for (; q + 32 < n_u4; q += 64) {
                uint4 wv0 = __ldg(w_row + q);
                uint4 wv1 = __ldg(w_row + q + 32);
                const uint4* x0 = xb + q;
                const uint4* x1 = xb + q + 32;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < mt) {
                        uint4 xv0 = __ldg(x0 + (int64_t)t * xk);
                        uint4 xv1 = __ldg(x1 + (int64_t)t * xk);
                        acc[t] = dp4a_s32((int32_t)xv0.x, (int32_t)wv0.x, acc[t]);
                        acc[t] = dp4a_s32((int32_t)xv0.y, (int32_t)wv0.y, acc[t]);
                        acc[t] = dp4a_s32((int32_t)xv0.z, (int32_t)wv0.z, acc[t]);
                        acc[t] = dp4a_s32((int32_t)xv0.w, (int32_t)wv0.w, acc[t]);
                        acc[t] = dp4a_s32((int32_t)xv1.x, (int32_t)wv1.x, acc[t]);
                        acc[t] = dp4a_s32((int32_t)xv1.y, (int32_t)wv1.y, acc[t]);
                        acc[t] = dp4a_s32((int32_t)xv1.z, (int32_t)wv1.z, acc[t]);
                        acc[t] = dp4a_s32((int32_t)xv1.w, (int32_t)wv1.w, acc[t]);
                    }
                }
            }
            for (; q < n_u4; q += 32) {
                uint4 wv = __ldg(w_row + q);
                const uint4* x0 = xb + q;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < mt) {
                        uint4 xv = __ldg(x0 + (int64_t)t * xk);
                        acc[t] = dp4a_s32((int32_t)xv.x, (int32_t)wv.x, acc[t]);
                        acc[t] = dp4a_s32((int32_t)xv.y, (int32_t)wv.y, acc[t]);
                        acc[t] = dp4a_s32((int32_t)xv.z, (int32_t)wv.z, acc[t]);
                        acc[t] = dp4a_s32((int32_t)xv.w, (int32_t)wv.w, acc[t]);
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < mt) {
                    int64_t sv = warp_sum_i64((int64_t)acc[t]);
                    if (lane == 0) {
                        float val = fmaf((float)sv * ws, __ldg(x_sc + m0 + t), b_val);
                        store_dp4a_out(Y, (int64_t)(m0 + t) * N + yb, val, out_mode);
                    }
                }
            }
        }
    }
}
"""

_DP4A_DENSE_KERNELS = (
    "ck_quant_tok_to_i8",
    "ck_w8a8_dp4a_dense_unified",
    "ck_w8a8_dp4a_dense_tm8",
    "ck_w8a8_dp4a_dense_tm16",
)

_DTYPE_TO_MODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}

_PROBE_LOCK = threading.Lock()
_SM75_SUBARCH_CACHE: dict[int, str] = {}
_SM75_PROBE_DETAILS_CACHE: dict[int, dict[str, Any]] = {}


def _get_probe_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    return get_nvrtc_module(
        "ck_sm75_subarch_probe_v1",
        SM75_PROBE_SRC,
        _SM75_PROBE_KERNELS,
        "ck_sm75_subarch_probe_v1.cu",
        device=device,
    )


def _get_dp4a_dense_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    return get_nvrtc_module(
        "ck_dp4a_dense_kernels_v2",
        DP4A_DENSE_SRC,
        _DP4A_DENSE_KERNELS,
        "ck_dp4a_dense_kernels_v2.cu",
        device=device,
    )


def probe_hmma_vs_hfma2(device: torch.device | int | None = None) -> dict[str, Any]:
    """Run the 1-ms cached HMMA vs HFMA2 microprobe on any sm_75+ CUDA device.

    Returns a telemetry dict with ``subarch``, ``hmma_tflops``, ``hfma2_tflops``,
    ``ratio_hmma_over_hfma2``, ``probe_ms``, and ``sm``.
    On ``sm_75``:
      - ``TU116/117`` (GTX 16-series, no Tensor Cores): ``ratio ~ 0.095 < 1.0`` -> ``"sm_75_notc"``
      - ``TU102/104/106/T4`` (RTX 20-series / T4, Tensor Cores): ``ratio ~ 4.0 > 1.0`` -> ``"sm_75_tc"``
    """
    dev_idx = resolve_cuda_device_index(device)
    cached = _SM75_PROBE_DETAILS_CACHE.get(dev_idx)
    if cached is not None:
        return dict(cached)

    with _PROBE_LOCK:
        cached = _SM75_PROBE_DETAILS_CACHE.get(dev_idx)
        if cached is not None:
            return dict(cached)

        dev = torch.device("cuda", dev_idx)
        props = torch.cuda.get_device_properties(dev_idx)
        sm = f"sm_{props.major}{props.minor}"
        if (props.major, props.minor) < (7, 5):
            info = {
                "sm": sm,
                "gpu_name": props.name,
                "subarch": sm,
                "has_tensor_cores": False,
                "hmma_tflops": 0.0,
                "hfma2_tflops": 0.0,
                "ratio_hmma_over_hfma2": 0.0,
                "probe_ms": 0.0,
            }
            _SM75_PROBE_DETAILS_CACHE[dev_idx] = info
            return dict(info)

        rt = _get_probe_runtime(dev_idx)
        blocks = max(1, int(props.multi_processor_count) * 4)
        threads = 128
        warps_total = blocks * (threads // 32)
        threads_total = blocks * threads

        hmma_iters = 128  # 4 MMAs/iter -> 512 MMAs/warp -> ~0.36 ms on TU116, ~0.025 ms on TC GPUs
        hfma2_iters = 2048  # 8 fma.rn.f16x2/iter -> 16384 HFMA2/thread -> ~0.07 ms on TU116

        out_f32 = torch.zeros(1, device=dev, dtype=torch.float32)
        out_u32 = torch.zeros(1, device=dev, dtype=torch.int32)

        with torch.cuda.device(dev_idx):
            stream = int(torch.cuda.current_stream(dev_idx).cuda_stream)
            # Single tiny warmup to avoid cold-launch skew
            rt.launch(
                "ck_probe_hmma_m16n8k8",
                (blocks, 1, 1),
                (threads, 1, 1),
                [ctypes.c_uint64(out_f32.data_ptr()), ctypes.c_int32(4)],
                stream_ptr=stream,
            )
            rt.launch(
                "ck_probe_hfma2",
                (blocks, 1, 1),
                (threads, 1, 1),
                [ctypes.c_uint64(out_u32.data_ptr()), ctypes.c_int32(16)],
                stream_ptr=stream,
            )
            torch.cuda.synchronize(dev_idx)

            t0_wall = time.perf_counter()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            rt.launch(
                "ck_probe_hmma_m16n8k8",
                (blocks, 1, 1),
                (threads, 1, 1),
                [ctypes.c_uint64(out_f32.data_ptr()), ctypes.c_int32(hmma_iters)],
                stream_ptr=stream,
            )
            e1.record()
            rt.launch(
                "ck_probe_hfma2",
                (blocks, 1, 1),
                (threads, 1, 1),
                [ctypes.c_uint64(out_u32.data_ptr()), ctypes.c_int32(hfma2_iters)],
                stream_ptr=stream,
            )
            e2.record()
            torch.cuda.synchronize(dev_idx)
            wall_ms = (time.perf_counter() - t0_wall) * 1000.0

        hmma_ms = max(e0.elapsed_time(e1), 1e-4)
        hfma2_ms = max(e1.elapsed_time(e2), 1e-4)
        # FLOPs: mma.sync.m16n8k8 = 2*16*8*8 = 2048 FLOPs/warp/inst; 4 insts/iter
        hmma_flops = float(warps_total) * float(hmma_iters * 4) * 2048.0
        # FLOPs: fma.rn.f16x2 = 4 FLOPs/thread/inst; 8 insts/iter
        hfma2_flops = float(threads_total) * float(hfma2_iters * 8) * 4.0

        hmma_tflops = hmma_flops / (hmma_ms * 1e9)
        hfma2_tflops = hfma2_flops / (hfma2_ms * 1e9)
        ratio = hmma_tflops / max(hfma2_tflops, 1e-6)

        if (props.major, props.minor) == (7, 5):
            has_tc = ratio >= 0.5
            subarch = "sm_75_tc" if has_tc else "sm_75_notc"
        else:
            has_tc = props.major >= 8
            subarch = sm

        info = {
            "sm": sm,
            "gpu_name": props.name,
            "subarch": subarch,
            "has_tensor_cores": has_tc,
            "hmma_tflops": round(hmma_tflops, 3),
            "hfma2_tflops": round(hfma2_tflops, 3),
            "ratio_hmma_over_hfma2": round(ratio, 4),
            "hmma_ms": round(hmma_ms, 4),
            "hfma2_ms": round(hfma2_ms, 4),
            "probe_ms": round(wall_ms, 3),
            "probe_max_spill_bytes": rt.max_spill_bytes,
        }
        _SM75_PROBE_DETAILS_CACHE[dev_idx] = info
        return dict(info)


def detect_sm75_subarch(device: torch.device | int | None = None) -> str:
    """1-ms cached sub-SKU detector distinguishing ``"sm_75_tc"`` vs ``"sm_75_notc"`` (TU116/117).

    For non-``sm_75`` GPUs, returns ``"sm_<major><minor>"`` immediately (0.0 ms).
    For ``sm_75`` GPUs, runs the cached ``HMMA vs HFMA2`` microprobe and returns
    ``"sm_75_notc"`` on TU116/117 (e.g. GTX 1660 SUPER) or ``"sm_75_tc"`` on TU102/104/106/T4.
    """
    dev_idx = resolve_cuda_device_index(device)
    cached = _SM75_SUBARCH_CACHE.get(dev_idx)
    if cached is not None:
        return cached

    major, minor = torch.cuda.get_device_capability(dev_idx)
    if (major, minor) != (7, 5):
        subarch = f"sm_{major}{minor}"
        _SM75_SUBARCH_CACHE[dev_idx] = subarch
        return subarch

    info = probe_hmma_vs_hfma2(dev_idx)
    subarch = str(info["subarch"])
    _SM75_SUBARCH_CACHE[dev_idx] = subarch
    return subarch


# ---------------------------------------------------------------------------
# Weight quantizer helper & CPU references
# ---------------------------------------------------------------------------


# Maximum K guaranteed safe against per-lane int32 DP4A accumulator overflow even for worst-case
# int8 (-128 * -128 = 16384): each of the 32 warp lanes accumulates at most ceil(K / 512) groups
# of 16 products (8191 * 16 * 16384 = 2,147,221,504 <= 2^31 - 1; 8192 groups would overflow),
# and cross-lane reduction is performed in int64.
_MAX_SAFE_DP4A_K = 4_193_792


def _quantize_rows_i8_cpu_core(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Consistent finite/tiny/zero/NaN/Inf symmetric per-row INT8 quantizer."""
    has_nan = torch.isnan(x_f32).any(dim=1)
    x_no_nan = torch.where(torch.isnan(x_f32), torch.zeros_like(x_f32), x_f32)
    amax = x_no_nan.abs().amax(dim=1)
    has_inf = torch.isinf(amax) & ~has_nan
    finite_pos = (~has_nan) & (~has_inf) & (amax > 0.0)

    sc = torch.zeros_like(amax)
    sc = torch.where(finite_pos, amax / 127.0, sc)
    sc = torch.where(has_inf, amax, sc)
    sc = torch.where(has_nan, torch.full_like(amax, float("nan")), sc)

    safe_amax = torch.where(finite_pos, amax, torch.ones_like(amax))
    scaled = (x_f32 / safe_amax.unsqueeze(1)) * 127.0
    q_finite = torch.round(torch.clamp(scaled, -127.0, 127.0))
    q_finite = torch.where(finite_pos.unsqueeze(1), q_finite, torch.zeros_like(q_finite))

    q_inf = torch.where(
        torch.isinf(x_f32),
        torch.where(x_f32 > 0.0, torch.full_like(x_f32, 127.0), torch.full_like(x_f32, -127.0)),
        torch.zeros_like(x_f32),
    )
    q_all = torch.where(has_inf.unsqueeze(1), q_inf, q_finite)
    q_all = torch.where(has_nan.unsqueeze(1), torch.zeros_like(q_all), q_all)
    return q_all.to(torch.int8).contiguous(), sc.contiguous()


def quantize_weights_per_channel_i8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 quantization for ``W [N, K]``.

    Returns ``(w_i8 [N, K] int8, w_sc [N] float32)``.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
    w_f32 = weight.detach().to(torch.float32)
    return _quantize_rows_i8_cpu_core(w_f32)


def quant_act_per_token_i8_cpu(
    x: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference for dynamic per-token symmetric INT8 activation quantization."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x [M, K], got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or k % 4 != 0:
        raise ValueError(f"K must be a positive multiple of 4, got K={k}")
    if out_i8x4 is not None and (
        out_i8x4.shape != (m, k // 4) or out_i8x4.dtype != torch.int32 or not out_i8x4.is_contiguous()
    ):
        raise ValueError(
            f"out_i8x4 must be contiguous int32 {(m, k // 4)}, got {tuple(out_i8x4.shape)} {out_i8x4.dtype}"
        )
    if out_sc is not None and (
        out_sc.shape != (m,) or out_sc.dtype != torch.float32 or not out_sc.is_contiguous()
    ):
        raise ValueError(f"out_sc must be contiguous float32 {(m,)}, got {tuple(out_sc.shape)} {out_sc.dtype}")
    if m == 0:
        res_i8 = out_i8x4 if out_i8x4 is not None else torch.empty((0, k // 4), dtype=torch.int32)
        res_sc = out_sc if out_sc is not None else torch.empty((0,), dtype=torch.float32)
        return res_i8, res_sc
    x_f32 = x.detach().to(device="cpu", dtype=torch.float32)
    q_i8, x_sc = _quantize_rows_i8_cpu_core(x_f32)
    q_i32 = q_i8.view(torch.int32)
    if out_i8x4 is not None:
        out_i8x4.copy_(q_i32)
        q_i32 = out_i8x4
    if out_sc is not None:
        out_sc.copy_(x_sc)
        x_sc = out_sc
    return q_i32, x_sc


def w8a8_dp4a_dense_cpu(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    w_sc: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    tile_m: str | int = "auto",
) -> torch.Tensor:
    """Exact CPU FP32 reference matching ``w8a8_dp4a_dense_cuda`` signature and semantics."""
    if tile_m not in ("auto", "unified", 8, 16):
        raise ValueError(f"tile_m must be 'auto', 'unified', 8, or 16; got {tile_m!r}")
    if x_i8x4 is None or x_sc is None:
        x_i8x4, x_sc = quant_act_per_token_i8_cpu(x)
    x_q = x_i8x4.detach().to("cpu").contiguous().view(torch.int8).to(torch.int32)
    w_q = w_i8.detach().to("cpu").contiguous().view(torch.int8).to(torch.int32)
    if w_q.ndim == 2 and x_q.shape[1] != w_q.shape[1]:
        raise ValueError(f"K mismatch: x_q={tuple(x_q.shape)} vs w_q={tuple(w_q.shape)}")
    m, n = int(x_q.shape[0]), int(w_q.shape[0])
    target_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else x.dtype)
    if out is not None and out_dtype is not None and out.dtype != out_dtype:
        raise ValueError(f"out.dtype={out.dtype} does not match out_dtype={out_dtype}")
    if out is not None and (out.shape != (m, n) or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {(m, n)}, got {tuple(out.shape)}")
    if m == 0 or n == 0:
        if out is not None:
            return out
        return torch.empty((m, n), dtype=target_dtype, device=x.device)
    dot_i64 = torch.matmul(x_q.to(torch.int64), w_q.to(torch.int64).t())
    y = (
        dot_i64.to(torch.float32)
        * w_sc.detach().to("cpu", torch.float32).unsqueeze(0)
        * x_sc.detach().to("cpu", torch.float32).unsqueeze(1)
    )
    if bias is not None:
        y = y + bias.detach().to("cpu", torch.float32).unsqueeze(0)
    res = y.to(target_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


# ---------------------------------------------------------------------------
# CUDA Launchers (CUDA-Graph safe, zero hidden syncs)
# ---------------------------------------------------------------------------


def quant_act_per_token_i8_cuda(
    x: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token symmetric INT8 activation quantizer (CUDA-Graph safe)."""
    dev = assert_same_cuda_device(x, out_i8x4, out_sc)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x [M, K], got {tuple(x.shape)}")
    if x.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported dtype {x.dtype}; expected float16, bfloat16, or float32")
    x_c = x.contiguous()
    m, k = int(x_c.shape[0]), int(x_c.shape[1])
    if k <= 0 or (k % 4) != 0:
        raise ValueError(f"K must be a positive multiple of 4, got K={k}")

    if out_i8x4 is None:
        out_i8x4 = torch.empty((m, k // 4), device=dev, dtype=torch.int32)
    else:
        if out_i8x4.shape != (m, k // 4) or out_i8x4.dtype != torch.int32 or not out_i8x4.is_contiguous():
            raise ValueError(f"out_i8x4 must be contiguous int32 {(m, k // 4)}, got {tuple(out_i8x4.shape)} {out_i8x4.dtype}")
    if out_sc is None:
        out_sc = torch.empty((m,), device=dev, dtype=torch.float32)
    else:
        if out_sc.shape != (m,) or out_sc.dtype != torch.float32 or not out_sc.is_contiguous():
            raise ValueError(f"out_sc must be contiguous float32 {(m,)}, got {tuple(out_sc.shape)} {out_sc.dtype}")

    if m == 0:
        return out_i8x4, out_sc

    rt = _get_dp4a_dense_runtime(dev)
    rt.launch(
        "ck_quant_tok_to_i8",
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
    )
    return out_i8x4, out_sc


def w8a8_dp4a_dense_cuda(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    w_sc: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    tile_m: str | int = "auto",
) -> torch.Tensor:
    """Compile-time unrolled weight-stationary W8A8-DP4A dense / ``lm_head`` GEMM.

    Args:
        x: ``[M, K]`` input activations in ``float16``, ``bfloat16``, or ``float32``
           (ignored if ``x_i8x4`` and ``x_sc`` are provided, except for default ``out_dtype``).
        w_i8: ``[N, K]`` ``int8`` (or packed ``[N, K//4]`` ``int32``) contiguous weights.
        w_sc: ``[N]`` ``float32`` per-output-channel weight scales.
        bias: Optional ``[N]`` ``float32`` bias.
        x_i8x4, x_sc: Optional pre-quantized activations ``[M, K//4] int32`` and ``[M] float32``.
        out: Optional pre-allocated ``[M, N]`` output buffer (CUDA-Graph safe).
        out_dtype: Output dtype (``float16``, ``bfloat16``, or ``float32``; defaults to ``x.dtype``).
        tile_m: ``"auto"`` (unified kernel on ``sm >= 89`` and all ``M <= 8``; ``tm16`` on
           ``sm < 89`` for ``M > 8``), ``"unified"``, ``8``, or ``16``.
    """
    dev = assert_same_cuda_device(x, w_i8, w_sc, bias, x_i8x4, x_sc, out)
    if w_i8.dtype == torch.int8:
        if w_i8.ndim != 2:
            raise ValueError(f"Expected 2D int8 w_i8 [N, K], got {tuple(w_i8.shape)}")
        n, k = int(w_i8.shape[0]), int(w_i8.shape[1])
        if k <= 0 or (k % 16) != 0:
            raise ValueError(f"K must be a positive multiple of 16, got K={k}")
        if k > _MAX_SAFE_DP4A_K:
            raise ValueError(f"K={k} exceeds safe int32 per-lane DP4A limit ({_MAX_SAFE_DP4A_K})")
        w_c = w_i8.contiguous()
        if (w_c.data_ptr() & 15) != 0 or (w_c.storage_offset() & 3) != 0:
            w_c = w_c.clone()
        w_i32 = w_c.view(torch.int32)
        k4 = k // 4
    elif w_i8.dtype == torch.int32:
        if w_i8.ndim != 2:
            raise ValueError(f"Expected 2D int32 packed w_i8 [N, K//4], got {tuple(w_i8.shape)}")
        n, k4 = int(w_i8.shape[0]), int(w_i8.shape[1])
        k = k4 * 4
        if k4 <= 0 or (k4 % 4) != 0:
            raise ValueError(f"K (= K4*4) must be a positive multiple of 16, got K={k}")
        if k > _MAX_SAFE_DP4A_K:
            raise ValueError(f"K={k} exceeds safe int32 per-lane DP4A limit ({_MAX_SAFE_DP4A_K})")
        w_i32 = w_i8.contiguous()
        if (w_i32.data_ptr() & 15) != 0:
            w_i32 = w_i32.clone()
    else:
        raise ValueError(f"w_i8 must be int8 or packed int32, got {w_i8.dtype}")

    w_sc_c = w_sc.contiguous()
    if w_sc_c.shape != (n,) or w_sc_c.dtype != torch.float32:
        raise ValueError(f"w_sc must be float32 {(n,)}, got {tuple(w_sc_c.shape)} {w_sc_c.dtype}")

    bias_ptr = 0
    if bias is not None:
        bias_c = bias.contiguous()
        if bias_c.shape != (n,) or bias_c.dtype != torch.float32:
            raise ValueError(f"bias must be float32 {(n,)}, got {tuple(bias_c.shape)} {bias_c.dtype}")
        bias_ptr = bias_c.data_ptr()

    if x_i8x4 is None or x_sc is None:
        if x.shape[1] != k:
            raise ValueError(f"x.shape[1]={x.shape[1]} does not match weight K={k}")
        x_i8x4, x_sc = quant_act_per_token_i8_cuda(x)
    else:
        x_i8x4 = x_i8x4.contiguous()
        x_sc = x_sc.contiguous()
        if x_i8x4.ndim != 2 or x_i8x4.shape[1] != k4 or x_i8x4.dtype != torch.int32:
            raise ValueError(f"x_i8x4 must be int32 [M, {k4}], got {tuple(x_i8x4.shape)} {x_i8x4.dtype}")
        if x_sc.shape != (x_i8x4.shape[0],) or x_sc.dtype != torch.float32:
            raise ValueError(f"x_sc must be float32 {(x_i8x4.shape[0],)}, got {tuple(x_sc.shape)} {x_sc.dtype}")
    if (x_i8x4.data_ptr() & 15) != 0:
        x_i8x4 = x_i8x4.clone()

    m = int(x_i8x4.shape[0])
    if out is not None and out_dtype is not None and out.dtype != out_dtype:
        raise ValueError(f"out.dtype={out.dtype} does not match out_dtype={out_dtype}")
    target_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else x.dtype)
    if target_dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported out_dtype {target_dtype}; expected float16, bfloat16, or float32")

    if out is None:
        out = torch.empty((m, n), device=dev, dtype=target_dtype)
    else:
        if out.shape != (m, n) or not out.is_contiguous():
            raise ValueError(f"out must be contiguous {(m, n)}, got {tuple(out.shape)}")

    if m == 0 or n == 0:
        return out

    if tile_m == "unified":
        kernel_name = "ck_w8a8_dp4a_dense_unified"
        grid = ((n + 3) // 4, 1, 1)
    elif tile_m == "auto":
        # Hardware-grounded Pareto dispatch:
        # - Unified m0+=8 + q+=64 prefetch kernel wins everywhere on Ada/Blackwell (sm >= 89) and for M <= 8 on all arches.
        # - On Turing/Ampere (sm < 89, smaller L1/L2) at M > 8, tm16 (114 regs) reads W once across 16 tokens (+9-15%).
        major, minor = torch.cuda.get_device_capability(dev)
        if m > 8 and (major, minor) < (8, 9):
            kernel_name = "ck_w8a8_dp4a_dense_tm16"
            grid = ((n + 3) // 4, (m + 15) // 16, 1)
        else:
            kernel_name = "ck_w8a8_dp4a_dense_unified"
            grid = ((n + 3) // 4, 1, 1)
    elif tile_m in (8, 16):
        tm = int(tile_m)
        kernel_name = "ck_w8a8_dp4a_dense_tm8" if tm == 8 else "ck_w8a8_dp4a_dense_tm16"
        grid = ((n + 3) // 4, (m + tm - 1) // tm, 1)
    else:
        raise ValueError(f"tile_m must be 'auto', 'unified', 8, or 16; got {tile_m!r}")

    rt = _get_dp4a_dense_runtime(dev)
    rt.launch(
        kernel_name,
        grid,
        (128, 1, 1),
        [
            ctypes.c_uint64(x_i8x4.data_ptr()),
            ctypes.c_uint64(x_sc.data_ptr()),
            ctypes.c_uint64(w_i32.data_ptr()),
            ctypes.c_uint64(w_sc_c.data_ptr()),
            ctypes.c_uint64(bias_ptr),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(n),
            ctypes.c_int32(k4),
            ctypes.c_int32(_DTYPE_TO_MODE[target_dtype]),
        ],
    )
    return out


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

_DENSE_PARAMS = {
    "x": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
    "w_i8": ParamConstraint(dtypes=frozenset({torch.int8, torch.int32}), shape_rules=()),
    "w_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
}

register_nvrtc_op(
    "w8a8_dp4a_dense",
    cuda_fn=w8a8_dp4a_dense_cuda,
    cpu_fn=w8a8_dp4a_dense_cpu,
    cuda_constraints=FunctionConstraints(params=_DENSE_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_DENSE_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "DP4A_DENSE_SRC",
    "SM75_PROBE_SRC",
    "_get_dp4a_dense_runtime",
    "_get_probe_runtime",
    "detect_sm75_subarch",
    "probe_hmma_vs_hfma2",
    "quant_act_per_token_i8_cpu",
    "quant_act_per_token_i8_cuda",
    "quantize_weights_per_channel_i8",
    "w8a8_dp4a_dense_cpu",
    "w8a8_dp4a_dense_cuda",
]
