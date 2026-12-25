# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact FP32 Qwen4 Gated DeltaNet (GDN) decode and speculative verification kernels.

Header-free NVRTC module (``0 B`` register spills and ``0 B`` local memory across
``sm_75``, ``sm_86``, ``sm_89``, and ``sm_120``, zero ``__expf``, zero PDL,
zero host syncs, CUDA-Graph capture safe):

1. **Exact FP32 Qwen4 GDN Single-Token Decode** (``qwen4_gdn_decode_f32``):
   Computes exact FP32 L2 normalization on Q/K (with ``D_k^-0.5`` scaling on Q),
   ``g_t = exp(-exp(A_log) * softplus(a + dt_bias))``, ``beta_t = sigmoid(b)``,
   direct key-head-to-value-head mapping ``kh = vh // (H_v // H_k)`` (zero
   ``repeat_interleave`` materialization), and fused FP32 recurrent state read,
   decay, key-memory projection, delta correction, query readout, and in-place
   FP32 state writeback in a single kernel launch.
2. **Fused Causal Depthwise Conv1d Step + SiLU** (``qwen4_gdn_conv1d_step_bf16``):
   Updates ``conv_state [B, C, K-1]`` in-place and computes the SiLU-activated
   single-token depthwise convolution output in one kernel launch (supporting
   any ``1 <= K <= 8`` and BF16/FP16/FP32 activations).
3. Read-only causal verification and accepted-prefix commit. Each row retains
   its projected input for the convolution shift, normalized key, beta-weighted
   residual and exponential decay. No recurrent matrices are saved.
"""
from __future__ import annotations

import contextlib
import ctypes
import math

import torch
import torch.nn.functional as fn

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    get_nvrtc_module,
    resolve_cuda_device_index,
    resolve_prefetch_ring_ptr,
)

QWEN4_GDN_NVRTC_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ float ck_qgdn_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t ck_qgdn_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ck_qgdn_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}
__device__ __forceinline__ uint16_t ck_qgdn_f32_to_f16(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}
__device__ __forceinline__ float ck_qgdn_load(const void* __restrict__ ptr, int64_t idx, int mode) {
    if (mode == 0) return ck_qgdn_f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    if (mode == 1) return ck_qgdn_bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    return __ldg(reinterpret_cast<const float*>(ptr) + idx);
}
__device__ __forceinline__ void ck_qgdn_store(void* __restrict__ ptr, int64_t idx, float val, int mode) {
    if (mode == 0) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = ck_qgdn_f32_to_f16(val);
    } else if (mode == 1) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = ck_qgdn_f32_to_bf16(val);
    } else {
        reinterpret_cast<float*>(ptr)[idx] = val;
    }
}
__device__ __forceinline__ float ck_qgdn_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}
__device__ __forceinline__ float ck_qgdn_softplus(float x) {
    // Matches PyTorch F.softplus(x, beta=1, threshold=20).
    return (x > 20.0f) ? x : log1pf(expf(x));
}
__device__ __forceinline__ float ck_qgdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
static __device__ __forceinline__ void ck_prefetch_ring_consume_masked(
    unsigned long long ring_ptr, unsigned int mask, unsigned long long bytes) {
    if (ring_ptr != 0ull) {
        asm volatile(
            "{\n\t"
            ".reg .s32 %%en;\n\t"
            ".reg .u32 %%cr, %%m;\n\t"
            ".reg .pred %%p1, %%p2;\n\t"
            "ld.volatile.global.s32 %%en, [%0+12];\n\t"
            "setp.ne.s32 %%p1, %%en, 0;\n\t"
            "@!%%p1 bra done_%=;\n\t"
            "ld.volatile.global.u32 %%cr, [%0+44];\n\t"
            "and.b32 %%m, %%cr, %1;\n\t"
            "setp.ne.u32 %%p2, %%m, 0;\n\t"
            "@%%p2 red.global.add.u64 [%0+56], %2;\n\t"
            "done_%=:\n\t"
            "}\n\t"
            :: "l"(ring_ptr), "r"(mask), "l"(bytes) : "memory");
    }
}

// =========================================================================
// 1. Exact FP32 Qwen4 GDN Single-Token Decode
//    Grid = (B * H_v * ((D_v + 31) / 32), 1, 1), Block = (32, 1, 1).
//    Each warp owns one (b, vh) head and 32 contiguous columns j of D_v.
//    Direct key-head mapping kh = vh / (H_v / H_k) eliminates repeat_interleave.
// =========================================================================
extern "C" __global__ void __launch_bounds__(32, 16) ck_qwen4_gdn_decode_f32(
    const void*  __restrict__ Q,       // [B, H_k, D_k]
    const void*  __restrict__ K,       // [B, H_k, D_k]
    const void*  __restrict__ V,       // [B, H_v, D_v]
    const void*  __restrict__ A,       // [B, H_v]
    const void*  __restrict__ B_in,    // [B, H_v]
    const void*  __restrict__ A_log,   // [H_v]
    const void*  __restrict__ dt_bias, // [H_v]
    float*       __restrict__ state,   // [B, H_v, D_k, D_v] FP32 (in-place updated)
    void*        __restrict__ out,     // [B, H_v, D_v]
    int B, int H_k, int H_v, int D_k, int D_v,
    int qkv_mode, int ab_mode, int param_mode, int out_mode,
    int reset_state, float eps,
    unsigned long long ring_ptr
) {
    const int n_vtiles = (D_v + 31) >> 5;
    const int blk = (int)blockIdx.x;
    const int bh = blk / n_vtiles;
    const int vtile = blk - bh * n_vtiles;
    if (bh >= B * H_v) return;

    const int b = bh / H_v;
    const int vh = bh - b * H_v;
    const int rep = H_v / H_k;
    const int kh = vh / rep;
    const int lane = (int)threadIdx.x;
    const int j = (vtile << 5) + lane;

    __shared__ float sm_q[256];
    __shared__ float sm_k[256];

    const int64_t qk_base = ((int64_t)b * H_k + kh) * (int64_t)D_k;
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int i = lane; i < D_k; i += 32) {
        float qv = ck_qgdn_load(Q, qk_base + i, qkv_mode);
        float kv = ck_qgdn_load(K, qk_base + i, qkv_mode);
        sm_q[i] = qv;
        sm_k[i] = kv;
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }
    q_sq = ck_qgdn_warp_sum(q_sq);
    k_sq = ck_qgdn_warp_sum(k_sq);

    const float q_scale = (1.0f / sqrtf(q_sq + eps)) * (1.0f / sqrtf((float)D_k));
    const float k_scale = 1.0f / sqrtf(k_sq + eps);
    for (int i = lane; i < D_k; i += 32) {
        sm_q[i] *= q_scale;
        sm_k[i] *= k_scale;
    }

    float g_t = 0.0f;
    float beta_t = 0.0f;
    if (lane == 0) {
        const float a_val = ck_qgdn_load(A, (int64_t)b * H_v + vh, ab_mode);
        const float b_val = ck_qgdn_load(B_in, (int64_t)b * H_v + vh, ab_mode);
        const float alog_val = ck_qgdn_load(A_log, (int64_t)vh, param_mode);
        const float dtb_val = ck_qgdn_load(dt_bias, (int64_t)vh, param_mode);
        const float g_decay = -expf(alog_val);
        g_t = expf(g_decay * ck_qgdn_softplus(a_val + dtb_val));
        beta_t = ck_qgdn_sigmoid(b_val);
    }
    g_t = __shfl_sync(0xFFFFFFFFu, g_t, 0);
    beta_t = __shfl_sync(0xFFFFFFFFu, beta_t, 0);
    __syncwarp(0xFFFFFFFFu);

    if (j < D_v) {
        const int64_t v_idx = ((int64_t)b * H_v + vh) * (int64_t)D_v + j;
        const float v_j = ck_qgdn_load(V, v_idx, qkv_mode);
        float* st_col = state + (((int64_t)b * H_v + vh) * (int64_t)D_k) * (int64_t)D_v + j;

        // Pass 1: decay state and project along k_t -> kv_mem_j
        float kv_mem = 0.0f;
        if (!reset_state) {
            #pragma unroll 4
            for (int i = 0; i < D_k; ++i) {
                const float s_dec = st_col[(int64_t)i * D_v] * g_t;
                kv_mem = fmaf(s_dec, sm_k[i], kv_mem);
            }
        }

        const float delta_j = (v_j - kv_mem) * beta_t;

        // Pass 2: exact FP32 delta state writeback + query readout out_j
        float out_j = 0.0f;
        if (!reset_state) {
            #pragma unroll 4
            for (int i = 0; i < D_k; ++i) {
                const int64_t off = (int64_t)i * D_v;
                const float s_new = fmaf(sm_k[i], delta_j, st_col[off] * g_t);
                st_col[off] = s_new;
                out_j = fmaf(s_new, sm_q[i], out_j);
            }
        } else {
            #pragma unroll 4
            for (int i = 0; i < D_k; ++i) {
                const int64_t off = (int64_t)i * D_v;
                const float s_new = sm_k[i] * delta_j;
                st_col[off] = s_new;
                out_j = fmaf(s_new, sm_q[i], out_j);
            }
        }

        ck_qgdn_store(out, v_idx, out_j, out_mode);
    }
    __syncwarp(0xFFFFFFFFu);
    if (lane == 0) {
        const int j0 = vtile << 5;
        const int rem = D_v - j0;
        const int cols_in_tile = (rem < 32) ? rem : 32;
        if (cols_in_tile > 0) {
            ck_prefetch_ring_consume_masked(
                ring_ptr, 2u, (unsigned long long)D_k * (unsigned long long)cols_in_tile * 4ull);
        }
    }
}

// =========================================================================
// 1b. Single-Pass Register-Cached FP32 Qwen4 GDN Decode (D_k == 128, D_v % 16 == 0)
//     Grid = (B * H_v * (D_v / 16), 1, 1), Block = (256, 1, 1) = 16 cols x 16 k-slices.
//     Each thread holds 8 state rows in explicit registers (0 B spills), reading and
//     writing the [D_k, D_v] FP32 state matrix ONCE instead of twice.
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_gdn_decode_f32_k128(
    const void*  __restrict__ Q,       // [B, H_k, 128]
    const void*  __restrict__ K,       // [B, H_k, 128]
    const void*  __restrict__ V,       // [B, H_v, D_v]
    const void*  __restrict__ A,       // [B, H_v]
    const void*  __restrict__ B_in,    // [B, H_v]
    const void*  __restrict__ A_log,   // [H_v]
    const void*  __restrict__ dt_bias, // [H_v]
    float*       __restrict__ state,   // [B, H_v, 128, D_v] FP32 (in-place updated)
    void*        __restrict__ out,     // [B, H_v, D_v]
    int B, int H_k, int H_v, int D_v,
    int qkv_mode, int ab_mode, int param_mode, int out_mode,
    int reset_state, float eps,
    unsigned long long ring_ptr
) {
    const int n_vtiles = D_v >> 4;
    const int blk = (int)blockIdx.x;
    const int bh = blk / n_vtiles;
    const int vtile = blk - bh * n_vtiles;
    if (bh >= B * H_v) return;

    const int b = bh / H_v;
    const int vh = bh - b * H_v;
    const int kh = vh / (H_v / H_k);
    const int tid = (int)threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int j = (vtile << 4) + tx;

    __shared__ float sm_q[128];
    __shared__ float sm_k[128];
    __shared__ float sm_red[16][17];
    __shared__ float sm_delta[16];
    __shared__ float sm_gb[2];

    if (tid < 32) {
        const int lane = tid;
        const int64_t qk_base = ((int64_t)b * H_k + kh) * 128LL;
        const float q0 = ck_qgdn_load(Q, qk_base + lane, qkv_mode);
        const float q1 = ck_qgdn_load(Q, qk_base + lane + 32, qkv_mode);
        const float q2 = ck_qgdn_load(Q, qk_base + lane + 64, qkv_mode);
        const float q3 = ck_qgdn_load(Q, qk_base + lane + 96, qkv_mode);
        const float k0 = ck_qgdn_load(K, qk_base + lane, qkv_mode);
        const float k1 = ck_qgdn_load(K, qk_base + lane + 32, qkv_mode);
        const float k2 = ck_qgdn_load(K, qk_base + lane + 64, qkv_mode);
        const float k3 = ck_qgdn_load(K, qk_base + lane + 96, qkv_mode);

        float q_sq = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
        float k_sq = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
        q_sq = ck_qgdn_warp_sum(q_sq);
        k_sq = ck_qgdn_warp_sum(k_sq);

        const float q_scale = (1.0f / sqrtf(q_sq + eps)) * 0.08838834764831845f; // 1/sqrt(128)
        const float k_scale = 1.0f / sqrtf(k_sq + eps);
        sm_q[lane]      = q0 * q_scale;
        sm_q[lane + 32] = q1 * q_scale;
        sm_q[lane + 64] = q2 * q_scale;
        sm_q[lane + 96] = q3 * q_scale;
        sm_k[lane]      = k0 * k_scale;
        sm_k[lane + 32] = k1 * k_scale;
        sm_k[lane + 64] = k2 * k_scale;
        sm_k[lane + 96] = k3 * k_scale;

        if (lane == 0) {
            const float a_val = ck_qgdn_load(A, (int64_t)b * H_v + vh, ab_mode);
            const float b_val = ck_qgdn_load(B_in, (int64_t)b * H_v + vh, ab_mode);
            const float alog_val = ck_qgdn_load(A_log, (int64_t)vh, param_mode);
            const float dtb_val = ck_qgdn_load(dt_bias, (int64_t)vh, param_mode);
            const float g_decay = -expf(alog_val);
            sm_gb[0] = expf(g_decay * ck_qgdn_softplus(a_val + dtb_val));
            sm_gb[1] = ck_qgdn_sigmoid(b_val);
        }
    }
    __syncthreads();

    const float g_t = sm_gb[0];
    const float beta_t = sm_gb[1];
    const int64_t st_stride = (int64_t)D_v;
    float* st_col = state + ((int64_t)bh * 128LL) * st_stride + j;

    const int i0 = ty;
    const int i1 = ty + 16;
    const int i2 = ty + 32;
    const int i3 = ty + 48;
    const int i4 = ty + 64;
    const int i5 = ty + 80;
    const int i6 = ty + 96;
    const int i7 = ty + 112;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    float kv_part = 0.0f;

    if (!reset_state) {
        s0 = st_col[(int64_t)i0 * st_stride] * g_t;
        s1 = st_col[(int64_t)i1 * st_stride] * g_t;
        s2 = st_col[(int64_t)i2 * st_stride] * g_t;
        s3 = st_col[(int64_t)i3 * st_stride] * g_t;
        s4 = st_col[(int64_t)i4 * st_stride] * g_t;
        s5 = st_col[(int64_t)i5 * st_stride] * g_t;
        s6 = st_col[(int64_t)i6 * st_stride] * g_t;
        s7 = st_col[(int64_t)i7 * st_stride] * g_t;
        kv_part = fmaf(s0, sm_k[i0], kv_part);
        kv_part = fmaf(s1, sm_k[i1], kv_part);
        kv_part = fmaf(s2, sm_k[i2], kv_part);
        kv_part = fmaf(s3, sm_k[i3], kv_part);
        kv_part = fmaf(s4, sm_k[i4], kv_part);
        kv_part = fmaf(s5, sm_k[i5], kv_part);
        kv_part = fmaf(s6, sm_k[i6], kv_part);
        kv_part = fmaf(s7, sm_k[i7], kv_part);
    }

    sm_red[ty][tx] = kv_part;
    __syncthreads();

    if (tid < 16) {
        float kv_mem = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            kv_mem += sm_red[r][tx];
        }
        const int64_t v_idx = (int64_t)bh * st_stride + j;
        const float v_j = ck_qgdn_load(V, v_idx, qkv_mode);
        sm_delta[tx] = (v_j - kv_mem) * beta_t;
    }
    __syncthreads();

    const float delta_j = sm_delta[tx];
    s0 = fmaf(sm_k[i0], delta_j, s0);
    s1 = fmaf(sm_k[i1], delta_j, s1);
    s2 = fmaf(sm_k[i2], delta_j, s2);
    s3 = fmaf(sm_k[i3], delta_j, s3);
    s4 = fmaf(sm_k[i4], delta_j, s4);
    s5 = fmaf(sm_k[i5], delta_j, s5);
    s6 = fmaf(sm_k[i6], delta_j, s6);
    s7 = fmaf(sm_k[i7], delta_j, s7);

    st_col[(int64_t)i0 * st_stride] = s0;
    st_col[(int64_t)i1 * st_stride] = s1;
    st_col[(int64_t)i2 * st_stride] = s2;
    st_col[(int64_t)i3 * st_stride] = s3;
    st_col[(int64_t)i4 * st_stride] = s4;
    st_col[(int64_t)i5 * st_stride] = s5;
    st_col[(int64_t)i6 * st_stride] = s6;
    st_col[(int64_t)i7 * st_stride] = s7;

    float out_part = fmaf(s0, sm_q[i0], 0.0f);
    out_part = fmaf(s1, sm_q[i1], out_part);
    out_part = fmaf(s2, sm_q[i2], out_part);
    out_part = fmaf(s3, sm_q[i3], out_part);
    out_part = fmaf(s4, sm_q[i4], out_part);
    out_part = fmaf(s5, sm_q[i5], out_part);
    out_part = fmaf(s6, sm_q[i6], out_part);
    out_part = fmaf(s7, sm_q[i7], out_part);

    sm_red[ty][tx] = out_part;
    __syncthreads();

    if (tid < 16) {
        float out_j = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            out_j += sm_red[r][tx];
        }
        const int64_t v_idx = (int64_t)bh * st_stride + j;
        ck_qgdn_store(out, v_idx, out_j, out_mode);
    }
    if (tid == 0) {
        ck_prefetch_ring_consume_masked(ring_ptr, 2u, 128ull * 16ull * 4ull);
    }
}

// =========================================================================
// 2. Fused Single-Token Causal Depthwise Conv1d Step + In-Place Shift + SiLU
//    Grid = ((B * C + 255) / 256, 1, 1), Block = (256, 1, 1).
//    Supports kernel_size K in [1..8] (hist_len = K - 1 in [0..7]).
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_gdn_conv1d_step(
    const void* __restrict__ x_cur,      // [B, C]
    void*       __restrict__ conv_state, // [B, C, hist_len] (in-place shifted)
    const void* __restrict__ conv_w,     // [C, K]
    const void* __restrict__ conv_b,     // [C] or nullptr
    void*       __restrict__ out,        // [B, C]
    int B, int C, int K,
    int x_mode, int state_mode, int w_mode, int b_mode
) {
    const int64_t bc = (int64_t)blockIdx.x * 256LL + (int64_t)threadIdx.x;
    const int64_t total = (int64_t)B * (int64_t)C;
    if (bc >= total) return;

    const int c = (int)(bc % C);
    const int hist_len = K - 1;
    const float x_val = ck_qgdn_load(x_cur, bc, x_mode);
    const int64_t w_base = (int64_t)c * (int64_t)K;

    float acc = (conv_b != 0) ? ck_qgdn_load(conv_b, (int64_t)c, b_mode) : 0.0f;
    if (hist_len > 0) {
        const int64_t st_base = bc * (int64_t)hist_len;
        float h_prev = ck_qgdn_load(conv_state, st_base, state_mode);
        acc = fmaf(h_prev, ck_qgdn_load(conv_w, w_base, w_mode), acc);
        for (int t = 1; t < hist_len; ++t) {
            float h_next = ck_qgdn_load(conv_state, st_base + t, state_mode);
            acc = fmaf(h_next, ck_qgdn_load(conv_w, w_base + t, w_mode), acc);
            ck_qgdn_store(conv_state, st_base + (t - 1), h_next, state_mode);
        }
        ck_qgdn_store(conv_state, st_base + (hist_len - 1), x_val, state_mode);
    }
    acc = fmaf(x_val, ck_qgdn_load(conv_w, w_base + hist_len, w_mode), acc);

    // Exact FP32 SiLU activation
    const float y = acc / (1.0f + expf(-acc));
    ck_qgdn_store(out, bc, y, x_mode);
}

// Each block carries the same 16 columns and 16 row groups as decode.
// Read each causal convolution window directly from history and projected rows.
__device__ __forceinline__ float ck_gdn_conv(
    const uint16_t* x, const uint16_t* hist, const uint16_t* w,
    int c, int t, int C, int L
) {
    float acc = 0.0f;
    for (int i = 0; i <= L; ++i) {
        const int p = t + i;
        const uint16_t val = p < L ? hist[c * L + p] : x[(p - L) * C + c];
        acc = fmaf(ck_qgdn_bf16_to_f32(val), ck_qgdn_bf16_to_f32(w[c * (L + 1) + i]), acc);
    }
    return ck_qgdn_bf16_to_f32(ck_qgdn_f32_to_bf16(acc / (1.0f + expf(-acc))));
}

__device__ __forceinline__ void ck_gdn_normalize(float* data, float eps, float scale) {
    const int i = threadIdx.x & 31;
    float a = data[i], b = data[i+32], c = data[i+64], d = data[i+96];
    float sq = fmaf(a, a, fmaf(b, b, fmaf(c, c, d*d)));
    float f = (1.0f / sqrtf(ck_qgdn_warp_sum(sq) + eps)) * scale;
    data[i] = a*f; data[i+32] = b*f; data[i+64] = c*f; data[i+96] = d*f;
}

extern "C" __global__ void __launch_bounds__(256, 2) ck_qwen4_gdn_verify_causal_m(
    const uint16_t* x, const uint16_t* a, const uint16_t* b,
    const void* alog, const void* bias, const uint16_t* w,
    const uint16_t* hist, const float* state, uint16_t* y,
    float* keys, float* updates, float* decay,
    int M, int Hk, int Hv, int D, int L, int param_mode, float eps
) {
    const int h = blockIdx.y, kh = h / (Hv / Hk);
    const int tid = threadIdx.x, col = tid & 15, row = tid >> 4;
    const int j = blockIdx.x * 16 + col, C = 256 * Hk + Hv * D;
    __shared__ float q[128], k[128], v[16], red[16][17], delta[16], gb[2];
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) s[r] = state[(h * 128 + row + 16*r) * D + j];

    for (int t = 0; t < M; ++t) {
        const int hv = t * Hv + h, vi = hv * D + j;
        if (tid < 128) {
            q[tid] = ck_gdn_conv(x, hist, w, kh * 128 + tid, t, C, L);
        } else {
            k[tid - 128] = ck_gdn_conv(x, hist, w, (Hk + kh) * 128 + tid - 128, t, C, L);
        }
        if (tid < 16) v[col] = ck_gdn_conv(x, hist, w, Hk * 256 + h * D + j, t, C, L);
        if (tid == 32) {
            float g = -expf(ck_qgdn_load(alog, h, param_mode));
            gb[0] = expf(g * ck_qgdn_softplus(ck_qgdn_bf16_to_f32(a[hv]) + ck_qgdn_load(bias, h, param_mode)));
            gb[1] = ck_qgdn_sigmoid(ck_qgdn_bf16_to_f32(b[hv]));
            if (blockIdx.x == 0) decay[hv] = gb[0];
        }
        __syncthreads();
        if (tid < 32) ck_gdn_normalize(q, eps, 0.08838834764831845f);
        if (tid >= 32 && tid < 64) ck_gdn_normalize(k, eps, 1.0f);
        __syncthreads();
        if (blockIdx.x == 0 && h % (Hv / Hk) == 0 && tid < 128)
            keys[(t * Hk + kh) * 128 + tid] = k[tid];

        float kv = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r] *= gb[0];
            kv = fmaf(s[r], k[row + 16*r], kv);
        }
        red[row][col] = kv;
        __syncthreads();
        if (tid < 16) {
            float mem = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) mem += red[r][col];
            delta[col] = (v[col] - mem) * gb[1];
            updates[vi] = delta[col];
        }
        __syncthreads();
        float out = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r] = fmaf(k[row + 16*r], delta[col], s[r]);
            out = fmaf(s[r], q[row + 16*r], out);
        }
        red[row][col] = out;
        __syncthreads();
        if (tid < 16) {
            float sum = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) sum += red[r][col];
            y[vi] = ck_qgdn_f32_to_bf16(sum);
        }
        __syncthreads();
    }
}

// The value residual already includes beta. Reuse it to skip the dot product
// and all inter-thread reductions during commit.
extern "C" __global__ void __launch_bounds__(256, 3) ck_qwen4_gdn_commit_prefix(
    const uint16_t* x, const float* keys, const float* updates, const float* decay,
    uint16_t* hist, float* state, int n, int Hk, int Hv, int D, int L
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int size = Hv * 128 * D;
    if (i >= size) {
        const int c = i - size, C = Hk * 256 + Hv * D;
        if (c < C) {
            for (int t = 0; t < L; ++t) {
                int p = t + n;
                hist[c * L + t] = p < L ? hist[c * L + p] : x[(p - L) * C + c];
            }
        }
        return;
    }
    const int h = i / (128 * D), k = (h / (Hv / Hk)) * 128 + (i / D) % 128;
    float s = state[i];
    for (int t = 0; t < n; ++t) {
        int hv = t * Hv + h;
        s = fmaf(keys[t * Hk * 128 + k], updates[hv * D + i % D], __fmul_rn(s, decay[hv]));
    }
    state[i] = s;
}
"""

QWEN4_GDN_KERNELS = (
    "ck_qwen4_gdn_verify_causal_m",
    "ck_qwen4_gdn_commit_prefix",
    "ck_qwen4_gdn_decode_f32",
    "ck_qwen4_gdn_decode_f32_k128",
    "ck_qwen4_gdn_conv1d_step",
)

_DTYPE_TO_MODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}


def _get_qwen4_gdn_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    dev_idx = resolve_cuda_device_index(device)
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.qwen4_gdn.v4",
        QWEN4_GDN_NVRTC_SRC,
        QWEN4_GDN_KERNELS,
        "qwen4_gdn_kernels.cu",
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


def _normalize_gdn_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor | None,
    out_dtype: torch.dtype | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    int,
    int,
    int,
    bool,
    torch.dtype,
]:
    if q.dtype not in _DTYPE_TO_MODE or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"Expected matching float16/bfloat16/float32 q/k/v, got {q.dtype}, {k.dtype}, {v.dtype}")
    if a.dtype not in _DTYPE_TO_MODE or b.dtype != a.dtype:
        raise ValueError(f"Expected matching float16/bfloat16/float32 a/b, got {a.dtype}, {b.dtype}")
    if a_log.dtype not in _DTYPE_TO_MODE or dt_bias.dtype != a_log.dtype:
        raise ValueError(f"Expected matching float16/bfloat16/float32 a_log/dt_bias, got {a_log.dtype}, {dt_bias.dtype}")
    if state.dtype != torch.float32:
        raise ValueError(f"qwen4_gdn_decode_f32 requires float32 recurrent state, got {state.dtype}")

    squeeze_seq = False
    if q.ndim == 4:
        if int(q.shape[1]) != 1:
            raise ValueError(f"qwen4_gdn_decode_f32 is single-token decode (seq_len=1), got q={tuple(q.shape)}")
        q_3 = q[:, 0]
        squeeze_seq = True
    elif q.ndim == 3:
        q_3 = q
    else:
        raise ValueError(f"Expected 3D [B, H_k, D_k] or 4D [B, 1, H_k, D_k] q, got {tuple(q.shape)}")

    if k.ndim == 4 and int(k.shape[1]) == 1:
        k_3 = k[:, 0]
    elif k.ndim == 3:
        k_3 = k
    else:
        raise ValueError(f"Expected 3D/4D single-token k, got {tuple(k.shape)}")

    if v.ndim == 4 and int(v.shape[1]) == 1:
        v_3 = v[:, 0]
    elif v.ndim == 3:
        v_3 = v
    else:
        raise ValueError(f"Expected 3D/4D single-token v, got {tuple(v.shape)}")

    if a.ndim == 3 and int(a.shape[1]) == 1:
        a_2 = a[:, 0]
    elif a.ndim == 2:
        a_2 = a
    else:
        raise ValueError(f"Expected 2D [B, H_v] or 3D [B, 1, H_v] a, got {tuple(a.shape)}")

    if b.ndim == 3 and int(b.shape[1]) == 1:
        b_2 = b[:, 0]
    elif b.ndim == 2:
        b_2 = b
    else:
        raise ValueError(f"Expected 2D [B, H_v] or 3D [B, 1, H_v] b, got {tuple(b.shape)}")

    batch, h_k, d_k = int(q_3.shape[0]), int(q_3.shape[1]), int(q_3.shape[2])
    if tuple(k_3.shape) != (batch, h_k, d_k):
        raise ValueError(f"k shape {tuple(k_3.shape)} does not match q {(batch, h_k, d_k)}")
    if int(v_3.shape[0]) != batch:
        raise ValueError(f"v batch {int(v_3.shape[0])} does not match q batch {batch}")
    h_v, d_v = int(v_3.shape[1]), int(v_3.shape[2])
    if h_k <= 0 or h_v <= 0 or (h_v % h_k) != 0:
        raise ValueError(f"Expected positive H_v divisible by H_k, got H_k={h_k}, H_v={h_v}")
    if d_k <= 0 or d_k > 256 or d_v <= 0:
        raise ValueError(f"Expected 1 <= D_k <= 256 and D_v >= 1, got D_k={d_k}, D_v={d_v}")
    if tuple(a_2.shape) != (batch, h_v) or tuple(b_2.shape) != (batch, h_v):
        raise ValueError(f"Expected a/b shape {(batch, h_v)}, got a={tuple(a_2.shape)}, b={tuple(b_2.shape)}")
    if tuple(a_log.shape) != (h_v,) or tuple(dt_bias.shape) != (h_v,):
        raise ValueError(f"Expected a_log/dt_bias shape {(h_v,)}, got {tuple(a_log.shape)}, {tuple(dt_bias.shape)}")
    if tuple(state.shape) != (batch, h_v, d_k, d_v) or not state.is_contiguous():
        raise ValueError(
            f"state must be contiguous float32 {(batch, h_v, d_k, d_v)}, "
            f"got {tuple(state.shape)} contiguous={state.is_contiguous()}"
        )

    eff_out_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else v.dtype)
    if eff_out_dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported out_dtype={eff_out_dtype}")
    exp_out_shape = (batch, 1, h_v, d_v) if squeeze_seq else (batch, h_v, d_v)
    if out is not None and (tuple(out.shape) != exp_out_shape or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {eff_out_dtype} {exp_out_shape}, got {tuple(out.shape)}")

    return q_3, k_3, v_3, a_2, b_2, batch, h_k, h_v, d_k, d_v, squeeze_seq, eff_out_dtype


def qwen4_gdn_decode_f32_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    *,
    eps: float = 1e-6,
    reset_state: bool = False,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> torch.Tensor:
    """Exact FP32 CPU reference matching Qwen4 GatedDeltaNet single-token decode."""
    _ = (stream_ptr, ring_ptr)
    q_3, k_3, v_3, a_2, b_2, batch, h_k, h_v, d_k, d_v, squeeze_seq, eff_out_dtype = _normalize_gdn_inputs(
        q, k, v, a, b, a_log, dt_bias, state, out, out_dtype
    )
    exp_out_shape = (batch, 1, h_v, d_v) if squeeze_seq else (batch, h_v, d_v)
    if batch == 0:
        if out is not None:
            return out
        return torch.empty(exp_out_shape, dtype=eff_out_dtype, device=v.device)

    rep = h_v // h_k
    qf = q_3.float()
    kf = k_3.float()
    if rep != 1:
        qf = qf.repeat_interleave(rep, dim=1)
        kf = kf.repeat_interleave(rep, dim=1)
    q_t = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + float(eps)) * (1.0 / math.sqrt(float(d_k)))
    k_t = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + float(eps))
    v_t = v_3.float()

    g_decay = -a_log.float().exp()
    g_t = (g_decay.unsqueeze(0) * fn.softplus(a_2.float() + dt_bias.float().unsqueeze(0))).exp()
    beta_t = torch.sigmoid(b_2.float())

    if reset_state:
        st = torch.zeros_like(state)
    else:
        st = state.float() * g_t[..., None, None]
    kv_mem = (st * k_t[..., :, None]).sum(dim=-2)
    delta = (v_t - kv_mem) * beta_t[..., None]
    st = st + k_t[..., :, None] * delta[..., None, :]
    out_t = (st * q_t[..., :, None]).sum(dim=-2)
    state.copy_(st)

    res = out_t.unsqueeze(1) if squeeze_seq else out_t
    res_cast = res.to(eff_out_dtype)
    if out is not None:
        out.copy_(res_cast)
        return out
    return res_cast


def qwen4_gdn_decode_f32_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    *,
    eps: float = 1e-6,
    reset_state: bool = False,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    stream_ptr: int | None = None,
    ring_ptr: int | None = None,
) -> torch.Tensor:
    """Single-launch exact FP32 Qwen4 GDN single-token decode (updates ``state`` in-place, ``0 B`` spills)."""
    dev = assert_same_cuda_device(q, k, v, a, b, a_log, dt_bias, state, out)
    q_3, k_3, v_3, a_2, b_2, batch, h_k, h_v, d_k, d_v, squeeze_seq, eff_out_dtype = _normalize_gdn_inputs(
        q, k, v, a, b, a_log, dt_bias, state, out, out_dtype
    )
    exp_out_shape = (batch, 1, h_v, d_v) if squeeze_seq else (batch, h_v, d_v)
    with _cuda_stream_scope(dev, stream_ptr, q, k, v, a, b, a_log, dt_bias, state, out) as eff_stream:
        if out is None:
            out = torch.empty(exp_out_shape, dtype=eff_out_dtype, device=dev)
        if batch == 0:
            return out
        q_c = q_3.contiguous()
        k_c = k_3.contiguous()
        v_c = v_3.contiguous()
        a_c = a_2.contiguous()
        b_c = b_2.contiguous()
        al_c = a_log.contiguous()
        dt_c = dt_bias.contiguous()

        eff_ring_ptr = resolve_prefetch_ring_ptr(dev, ring_ptr)
        rt = _get_qwen4_gdn_runtime(dev)
        if d_k == 128 and (d_v % 16) == 0:
            n_vtiles = d_v // 16
            grid_x = batch * h_v * n_vtiles
            rt.launch(
                "ck_qwen4_gdn_decode_f32_k128",
                (grid_x, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(q_c.data_ptr()),
                    ctypes.c_uint64(k_c.data_ptr()),
                    ctypes.c_uint64(v_c.data_ptr()),
                    ctypes.c_uint64(a_c.data_ptr()),
                    ctypes.c_uint64(b_c.data_ptr()),
                    ctypes.c_uint64(al_c.data_ptr()),
                    ctypes.c_uint64(dt_c.data_ptr()),
                    ctypes.c_uint64(state.data_ptr()),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_int32(batch),
                    ctypes.c_int32(h_k),
                    ctypes.c_int32(h_v),
                    ctypes.c_int32(d_v),
                    ctypes.c_int32(_DTYPE_TO_MODE[q_c.dtype]),
                    ctypes.c_int32(_DTYPE_TO_MODE[a_c.dtype]),
                    ctypes.c_int32(_DTYPE_TO_MODE[al_c.dtype]),
                    ctypes.c_int32(_DTYPE_TO_MODE[eff_out_dtype]),
                    ctypes.c_int32(1 if reset_state else 0),
                    ctypes.c_float(float(eps)),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )
        else:
            n_vtiles = (d_v + 31) // 32
            grid_x = batch * h_v * n_vtiles
            rt.launch(
                "ck_qwen4_gdn_decode_f32",
                (grid_x, 1, 1),
                (32, 1, 1),
                [
                    ctypes.c_uint64(q_c.data_ptr()),
                    ctypes.c_uint64(k_c.data_ptr()),
                    ctypes.c_uint64(v_c.data_ptr()),
                    ctypes.c_uint64(a_c.data_ptr()),
                    ctypes.c_uint64(b_c.data_ptr()),
                    ctypes.c_uint64(al_c.data_ptr()),
                    ctypes.c_uint64(dt_c.data_ptr()),
                    ctypes.c_uint64(state.data_ptr()),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_int32(batch),
                    ctypes.c_int32(h_k),
                    ctypes.c_int32(h_v),
                    ctypes.c_int32(d_k),
                    ctypes.c_int32(d_v),
                    ctypes.c_int32(_DTYPE_TO_MODE[q_c.dtype]),
                    ctypes.c_int32(_DTYPE_TO_MODE[a_c.dtype]),
                    ctypes.c_int32(_DTYPE_TO_MODE[al_c.dtype]),
                    ctypes.c_int32(_DTYPE_TO_MODE[eff_out_dtype]),
                    ctypes.c_int32(1 if reset_state else 0),
                    ctypes.c_float(float(eps)),
                    ctypes.c_uint64(eff_ring_ptr),
                ],
                stream_ptr=eff_stream,
            )
    return out


def _normalize_conv1d_step_inputs(
    x_cur: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, bool]:
    if x_cur.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported x_cur.dtype={x_cur.dtype}; expected float16, bfloat16, or float32")
    if conv_state.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported conv_state.dtype={conv_state.dtype}")
    if conv_w.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported conv_w.dtype={conv_w.dtype}")
    if conv_b is not None and conv_b.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported conv_b.dtype={conv_b.dtype}")

    squeeze_seq = False
    if x_cur.ndim == 3:
        if int(x_cur.shape[1]) != 1:
            raise ValueError(f"qwen4_gdn_conv1d_step_bf16 expects single-token [B, 1, C] or [B, C], got {tuple(x_cur.shape)}")
        x_2 = x_cur[:, 0]
        squeeze_seq = True
    elif x_cur.ndim == 2:
        x_2 = x_cur
    else:
        raise ValueError(f"Expected 2D [B, C] or 3D [B, 1, C] x_cur, got {tuple(x_cur.shape)}")

    batch, c_dim = int(x_2.shape[0]), int(x_2.shape[1])
    if conv_w.ndim == 3 and int(conv_w.shape[1]) == 1:
        w_2 = conv_w[:, 0, :]
    elif conv_w.ndim == 2:
        w_2 = conv_w
    else:
        raise ValueError(f"Expected conv_w [C, 1, K] or [C, K], got {tuple(conv_w.shape)}")
    if int(w_2.shape[0]) != c_dim:
        raise ValueError(f"conv_w channels {int(w_2.shape[0])} != x_cur channels {c_dim}")
    k_sz = int(w_2.shape[1])
    if k_sz < 1 or k_sz > 8:
        raise ValueError(f"Expected 1 <= kernel_size <= 8, got K={k_sz}")
    hist_len = k_sz - 1
    if tuple(conv_state.shape) != (batch, c_dim, hist_len) or not conv_state.is_contiguous():
        raise ValueError(
            f"conv_state must be contiguous {(batch, c_dim, hist_len)}, "
            f"got {tuple(conv_state.shape)} contiguous={conv_state.is_contiguous()}"
        )
    if conv_b is not None and tuple(conv_b.shape) != (c_dim,):
        raise ValueError(f"Expected conv_b shape {(c_dim,)}, got {tuple(conv_b.shape)}")
    exp_out_shape = (batch, 1, c_dim) if squeeze_seq else (batch, c_dim)
    if out is not None and (tuple(out.shape) != exp_out_shape or out.dtype != x_cur.dtype or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {x_cur.dtype} {exp_out_shape}, got {tuple(out.shape)} {out.dtype}")
    return x_2, w_2, batch, c_dim, k_sz, squeeze_seq


def qwen4_gdn_conv1d_step_bf16_cpu(
    x_cur: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for fused single-token causal depthwise conv1d step + SiLU (updates ``conv_state`` in-place)."""
    _ = stream_ptr
    x_2, w_2, batch, c_dim, k_sz, squeeze_seq = _normalize_conv1d_step_inputs(x_cur, conv_state, conv_w, conv_b, out)
    exp_out_shape = (batch, 1, c_dim) if squeeze_seq else (batch, c_dim)
    if batch == 0 or c_dim == 0:
        if out is not None:
            return out
        return torch.empty(exp_out_shape, dtype=x_cur.dtype, device=x_cur.device)

    hist_len = k_sz - 1
    xf = x_2.float()
    wf = w_2.float()
    if hist_len > 0:
        st_f = conv_state.float()
        win = torch.cat([st_f, xf.unsqueeze(-1)], dim=-1)  # [B, C, K]
        conv_state.copy_(win[:, :, 1:].to(conv_state.dtype))
    else:
        win = xf.unsqueeze(-1)
    acc = (win * wf.unsqueeze(0)).sum(dim=-1)
    if conv_b is not None:
        acc = acc + conv_b.float().unsqueeze(0)
    y = fn.silu(acc)
    res = (y.unsqueeze(1) if squeeze_seq else y).to(x_cur.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def qwen4_gdn_conv1d_step_bf16_cuda(
    x_cur: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Single-launch fused causal depthwise conv1d step + in-place state shift + SiLU (``0 B`` spills)."""
    dev = assert_same_cuda_device(x_cur, conv_state, conv_w, conv_b, out)
    x_2, w_2, batch, c_dim, k_sz, squeeze_seq = _normalize_conv1d_step_inputs(x_cur, conv_state, conv_w, conv_b, out)
    exp_out_shape = (batch, 1, c_dim) if squeeze_seq else (batch, c_dim)
    with _cuda_stream_scope(dev, stream_ptr, x_cur, conv_state, conv_w, conv_b, out) as eff_stream:
        if out is None:
            out = torch.empty(exp_out_shape, dtype=x_cur.dtype, device=dev)
        if batch == 0 or c_dim == 0:
            return out
        x_c = x_2.contiguous()
        w_c = w_2.contiguous()
        b_c = conv_b.contiguous() if conv_b is not None else None
        total = batch * c_dim
        rt = _get_qwen4_gdn_runtime(dev)
        rt.launch(
            "ck_qwen4_gdn_conv1d_step",
            ((total + 255) // 256, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(x_c.data_ptr()),
                ctypes.c_uint64(conv_state.data_ptr()),
                ctypes.c_uint64(w_c.data_ptr()),
                ctypes.c_uint64(b_c.data_ptr() if b_c is not None else 0),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(batch),
                ctypes.c_int32(c_dim),
                ctypes.c_int32(k_sz),
                ctypes.c_int32(_DTYPE_TO_MODE[x_c.dtype]),
                ctypes.c_int32(_DTYPE_TO_MODE[conv_state.dtype]),
                ctypes.c_int32(_DTYPE_TO_MODE[w_c.dtype]),
                ctypes.c_int32(_DTYPE_TO_MODE[b_c.dtype] if b_c is not None else 0),
            ],
            stream_ptr=eff_stream,
        )
    return out


# ---------------------------------------------------------------------------
# Causal verification and accepted-prefix commit
# ---------------------------------------------------------------------------


def _verify_dims(x, conv_state, state):
    batch, m, channels = x.shape
    bs, hv, dk, dv = state.shape
    if min(hv, dk, dv) <= 0:
        raise ValueError("Head counts and dimensions must be positive")
    hk, rem = divmod(channels - hv * dv, 2 * dk)
    if batch != bs or not 2 <= m <= 8 or hk <= 0 or rem or hv % hk:
        raise ValueError("Expected 2..8 projected rows with grouped query/key heads matching state")
    if state.dtype != torch.float32 or conv_state.shape[:2] != (batch, channels) or conv_state.ndim != 3:
        raise ValueError("Expected FP32 recurrent state and [B, C, history] convolution state")
    return batch, m, hk, hv, dk, dv, conv_state.shape[-1]


def qwen4_gdn_verify_causal_m_cpu(x, a, b, a_log, dt_bias, conv_w, conv_state, state, *, eps=1e-6):
    """Read-only verification of projected [B, M, C] rows. Return outputs and compact commit inputs."""
    batch, m, hk, hv, dk, dv, length = _verify_dims(x, conv_state, state)
    windows = torch.cat((conv_state, x.transpose(1, 2)), -1).float().unfold(-1, length + 1, 1)
    weights = conv_w.reshape(1, x.shape[-1], 1, length + 1).float()
    mixed = fn.silu((windows * weights).sum(-1)).to(x.dtype).transpose(1, 2)
    q, k, v = mixed.float().split((hk * dk, hk * dk, hv * dv), dim=-1)
    q, k = (t.reshape(batch, m, hk, dk) for t in (q, k))
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + eps) * (dk ** -0.5)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + eps)
    v = v.reshape(batch, m, hv, dv)
    decay = (-a_log.float().exp() * fn.softplus(a.float() + dt_bias.float())).exp()
    beta = b.float().sigmoid()
    outputs, updates = [], []
    for t in range(m):
        kt = k[:, t].repeat_interleave(hv // hk, dim=1).unsqueeze(-1)
        qt = q[:, t].repeat_interleave(hv // hk, dim=1).unsqueeze(-1)
        state = state * decay[:, t, :, None, None]
        delta = (v[:, t] - (state * kt).sum(-2)) * beta[:, t, :, None]
        state = state + kt * delta.unsqueeze(-2)
        outputs.append((state * qt).sum(-2))
        updates.append(delta)
    return torch.stack(outputs, 1).to(x.dtype), (x, k, torch.stack(updates, 1), decay)


def qwen4_gdn_commit_prefix_cpu(conv_state, state, inputs, n_accept):
    x, k, updates, decay = inputs
    _, m, hk, hv, _, _, length = _verify_dims(x, conv_state, state)
    if not 1 <= n_accept <= m:
        raise ValueError("Accepted prefix must be in [1, M]")
    for t in range(n_accept):
        kt = k[:, t].repeat_interleave(hv // hk, dim=1).unsqueeze(-1)
        state.mul_(decay[:, t, :, None, None]).add_(kt * updates[:, t, :, None, :])
    if length:
        tail = torch.cat((conv_state[..., n_accept:], x[:, max(0, n_accept - length):n_accept].transpose(1, 2)), -1)
        conv_state.copy_(tail)


def _cuda_verify_dims(x, conv_state, state):
    batch, m, hk, hv, dk, dv, length = _verify_dims(x, conv_state, state)
    if batch != 1 or dk != 128 or dv % 16 or length > 7:
        raise ValueError("Expected batch 1, Dk=128, Dv divisible by 16 and convolution width <= 8")
    if x.dtype != torch.bfloat16 or conv_state.dtype != x.dtype:
        raise ValueError("Expected BF16 projections and convolution history")
    if not state.is_contiguous() or not conv_state.is_contiguous():
        raise ValueError("Cache tensors must be contiguous")
    return m, hk, hv, dv, length


def qwen4_gdn_verify_causal_m_cuda(x, a, b, a_log, dt_bias, conv_w, conv_state, state, *, eps=1e-6):
    dev = assert_same_cuda_device(x, a, b, a_log, dt_bias, conv_w, conv_state, state)
    m, hk, hv, dv, length = _cuda_verify_dims(x, conv_state, state)
    if a.shape != (1, m, hv) or b.shape != a.shape or a.dtype != x.dtype or b.dtype != x.dtype:
        raise ValueError("Expected BF16 gates [1, M, Hv]")
    if conv_w.numel() != x.shape[-1] * (length + 1) or conv_w.dtype != x.dtype:
        raise ValueError("Expected BF16 depthwise weights matching convolution history")
    if a_log.numel() != hv or dt_bias.numel() != hv or a_log.dtype != dt_bias.dtype or a_log.dtype not in _DTYPE_TO_MODE:
        raise ValueError("Expected matching decay parameters per value head")
    x, a, b, a_log, dt_bias, conv_w = (t.contiguous() for t in (x, a, b, a_log, dt_bias, conv_w))
    out = x.new_empty((1, m, hv, dv))
    keys = state.new_empty((1, m, hk, 128))
    updates = state.new_empty(out.shape)
    decay = state.new_empty(a.shape)
    args = (x, a, b, a_log, dt_bias, conv_w, conv_state, state, out, keys, updates, decay)
    _get_qwen4_gdn_runtime(dev).launch(
        "ck_qwen4_gdn_verify_causal_m", (dv // 16, hv, 1), (256, 1, 1),
        [ctypes.c_uint64(t.data_ptr()) for t in args]
        + [ctypes.c_int32(i) for i in (m, hk, hv, dv, length, _DTYPE_TO_MODE[a_log.dtype])]
        + [ctypes.c_float(eps)],
        stream_ptr=torch.cuda.current_stream(dev).cuda_stream,
    )
    return out, (x, keys, updates, decay)


def qwen4_gdn_commit_prefix_cuda(conv_state, state, inputs, n_accept):
    """Apply the first n_accept updates in place, including the current target token."""
    x, keys, updates, decay = inputs
    dev = assert_same_cuda_device(*inputs, conv_state, state)
    m, hk, hv, dv, length = _cuda_verify_dims(x, conv_state, state)
    if not 1 <= n_accept <= m:
        raise ValueError("Accepted prefix must be in [1, M]")
    if keys.shape != (1, m, hk, 128) or updates.shape != (1, m, hv, dv) or decay.shape != (1, m, hv):
        raise ValueError("Commit inputs must match the verified window")
    if not x.is_contiguous() or any(t.dtype != torch.float32 or not t.is_contiguous() for t in inputs[1:]):
        raise ValueError("Expected contiguous projections and FP32 updates")
    count = state.numel() + (x.shape[-1] if length else 0)
    _get_qwen4_gdn_runtime(dev).launch(
        "ck_qwen4_gdn_commit_prefix", ((count + 255) // 256, 1, 1), (256, 1, 1),
        [ctypes.c_uint64(t.data_ptr()) for t in (*inputs, conv_state, state)]
        + [ctypes.c_int32(i) for i in (n_accept, hk, hv, dv, length)],
        stream_ptr=torch.cuda.current_stream(dev).cuda_stream,
    )


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

for _name, _cuda, _cpu in (
    ("qwen4_gdn_verify_causal_m", qwen4_gdn_verify_causal_m_cuda, qwen4_gdn_verify_causal_m_cpu),
    ("qwen4_gdn_commit_prefix", qwen4_gdn_commit_prefix_cuda, qwen4_gdn_commit_prefix_cpu),
):
    _params = {"state": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=())}
    register_nvrtc_op(
        _name, cuda_fn=_cuda, cpu_fn=_cpu,
        cuda_constraints=FunctionConstraints(params=_params, default_devices={"cuda"}),
        cpu_constraints=FunctionConstraints(params=_params, default_devices={"cpu"}),
    )


_QWEN4_GDN_DECODE_PARAMS = {
    "q": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
    "k": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
    "v": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
    "state": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
}

register_nvrtc_op(
    "qwen4_gdn_decode_f32",
    cuda_fn=qwen4_gdn_decode_f32_cuda,
    cpu_fn=qwen4_gdn_decode_f32_cpu,
    cuda_constraints=FunctionConstraints(params=_QWEN4_GDN_DECODE_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_QWEN4_GDN_DECODE_PARAMS, default_devices={"cpu"}),
)

_QWEN4_GDN_CONV1D_PARAMS = {
    "x_cur": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
    "conv_state": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
    "conv_w": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
}

register_nvrtc_op(
    "qwen4_gdn_conv1d_step_bf16",
    cuda_fn=qwen4_gdn_conv1d_step_bf16_cuda,
    cpu_fn=qwen4_gdn_conv1d_step_bf16_cpu,
    cuda_constraints=FunctionConstraints(params=_QWEN4_GDN_CONV1D_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_QWEN4_GDN_CONV1D_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "qwen4_gdn_verify_causal_m_cpu",
    "qwen4_gdn_verify_causal_m_cuda",
    "qwen4_gdn_commit_prefix_cpu",
    "qwen4_gdn_commit_prefix_cuda",
    "QWEN4_GDN_KERNELS",
    "QWEN4_GDN_NVRTC_SRC",
    "_get_qwen4_gdn_runtime",
    "qwen4_gdn_conv1d_step_bf16_cpu",
    "qwen4_gdn_conv1d_step_bf16_cuda",
    "qwen4_gdn_decode_f32_cpu",
    "qwen4_gdn_decode_f32_cuda",
]
