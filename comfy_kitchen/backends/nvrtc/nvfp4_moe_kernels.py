# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-tier grouped NVFP4-E2M1 MoE NVRTC kernels and workspace helpers.

Header-free NVRTC module (``0 B`` register spills and ``0 B`` stack frame across
``sm_75``, ``sm_86``, ``sm_89``, and ``sm_120``, zero ``__expf``, zero PDL,
CUDA-Graph capture safe):

1. **Per-K128 Activation Quantizer** (``quant_act_k128_i8``):
   Quantizes ``[M, K]`` FP16/BF16/FP32 activations into packed symmetric INT8
   ``x_i8x4 [M, K // 4]`` (``int32``) and per-128-channel FP32 scale
   ``x_scale [M, K // 128]``.
2. **Fused SwiGLU + Per-K128 INT8 Quantizer** (``swiglu_quant_k128_grouped_i8``):
   Reads ``gate_up [M, 2 * K]`` (FP16/BF16/FP32), computes exact FP32
   ``silu(gate) * up`` in registers, and writes packed symmetric INT8
   ``(x_i8x4 [M, K // 4], x_scale [M, K // 128])`` directly to HBM in one launch.
3. **Single-Tier Grouped NVFP4-E2M1 Weight-Stationary DP4A MoE**
   (``nvfp4_moe_grouped_dp4a_ws``):
   Executes all active NVFP4-E2M1 experts in one launch with 128-bit ``uint4``
   weight loads, ``__byte_perm`` E2M1 nibble decode, ``dp4a.s32.s32`` inner
   products, FP8 E4M3FN per-16-element block scales, and FP32 per-expert global
   scales. Supports single-token ``M = 1`` broadcast decode, 1-to-1 per-slot
   execution, and variable-``m_e`` CSR grouped prefill.
4. **Occupancy-dependent grouped MoE** (``nvfp4_moe_grouped_occupancy``):
   Reuses the same CSR launch and INT8 activations, selecting integer MMA
   for populated groups. Supports optional in-place 64-byte interleaving.
"""
from __future__ import annotations

import contextlib
import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint
from comfy_kitchen.float_utils import from_blocked, swap_nibbles, to_blocked

from . import register_nvrtc_op
from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    get_nvrtc_module,
    resolve_cuda_device_index,
)

NVFP4_LINEAR_LAYOUT = "nvfp4_linear_lo_first"
NVFP4_COMFY_LAYOUT = "nvfp4_comfy_hi_first_blocked"

_NVFP4_MOE_MODULE_KEY = "comfy_kitchen.nvrtc.nvfp4_moe_grouped_dp4a_ws.v5"

_DTYPE_TO_MODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}


def _i32(v: int, name: str) -> int:
    iv = int(v)
    if iv < -(1 << 31) or iv > (1 << 31) - 1:
        raise ValueError(f"{name}={iv} exceeds int32 kernel argument range")
    return iv


def _aligned_contiguous(
    t: torch.Tensor,
    align_bytes: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    out = t.to(dtype).contiguous() if (dtype is not None and t.dtype != dtype) else t.contiguous()
    if out.numel() > 0 and (out.data_ptr() & (align_bytes - 1)) != 0:
        out = out.clone()
    return out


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


NVFP4_MOE_NVRTC_SRC = r"""
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef long long int64_t;

static __device__ __forceinline__ float ck_w4_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

static __device__ __forceinline__ uint16_t ck_w4_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float ck_w4_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

static __device__ __forceinline__ float ck_w4_e4m3_to_f32(uint32_t u8) {
#if __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t)(u8 & 0xFFu)));
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"((uint16_t)(h2 & 0xFFFFu)));
    return out;
#else
    uint32_t sign = (u8 & 0x80u) << 24;
    if ((u8 & 0x7Fu) == 0x7Fu) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    uint32_t exp4 = (u8 >> 3) & 0xFu;
    uint32_t man3 = u8 & 0x7u;
    uint32_t f_bits = sign | ((exp4 + 120u) << 23) | (man3 << 20);
    float norm = __uint_as_float(f_bits);
    float sub = __uint_as_float(__float_as_uint((float)man3 * 0.001953125f) | sign);
    return (exp4 == 0u) ? sub : norm;
#endif
}

static __device__ __forceinline__ void ck_w4_e4m3x2_to_f32x2(uint16_t sb, float& s0, float& s1) {
#if __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(sb));
    asm("cvt.f32.f16 %0, %1;" : "=f"(s0) : "h"((uint16_t)(h2 & 0xFFFFu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(s1) : "h"((uint16_t)(h2 >> 16)));
#else
    s0 = ck_w4_e4m3_to_f32((uint32_t)(sb & 0xFFu));
    s1 = ck_w4_e4m3_to_f32((uint32_t)(sb >> 8));
#endif
}

static __device__ __forceinline__ int32_t ck_w4_dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ float ck_w4_silu_mul(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

static __device__ __forceinline__ int ck_w4_quant_i8_safe(float v, float am, int kind) {
    if (kind == 0) return 0;
    if (kind == 3) {
        if (!isfinite(v)) return (v > 0.0f) ? 127 : ((-127) & 0xFF);
        return 0;
    }
    float scaled = __fdiv_rn(v, am) * 127.0f;
    int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, scaled)));
    return q & 0xFF;
}

static __device__ __forceinline__ int32_t ck_w4_e2m1_4nib_to_s8x4(uint32_t p16) {
    uint32_t p_mag = p16 & 0x7777u;
    uint32_t pos4 = __byte_perm(0x03020100u, 0x0C080604u, p_mag);
    uint32_t neg4 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, p_mag);
    uint32_t mask = __byte_perm(0x0000FF00u, 0u, (p16 >> 3) & 0x1111u);
    return (int32_t)((neg4 & mask) | (pos4 & ~mask));
}

template<bool OUT_BF16>
static __device__ __forceinline__ void ck_w4_store_y(void* y_out, int64_t idx, float val) {
    if (OUT_BF16) {
        reinterpret_cast<uint16_t*>(y_out)[idx] = ck_w4_f32_to_bf16(val);
    } else {
        reinterpret_cast<float*>(y_out)[idx] = val;
    }
}

static __device__ __forceinline__ void ck_w4_load_4f(
    const void* __restrict__ ptr, int64_t offset, int in_mode,
    float& v0, float& v1, float& v2, float& v3
) {
    if (in_mode == 0) {
        uint2 u = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ptr) + offset));
        v0 = ck_w4_f16_to_f32((uint16_t)(u.x & 0xFFFFu));
        v1 = ck_w4_f16_to_f32((uint16_t)(u.x >> 16));
        v2 = ck_w4_f16_to_f32((uint16_t)(u.y & 0xFFFFu));
        v3 = ck_w4_f16_to_f32((uint16_t)(u.y >> 16));
    } else if (in_mode == 1) {
        uint2 u = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ptr) + offset));
        v0 = ck_w4_bf16_to_f32((uint16_t)(u.x & 0xFFFFu));
        v1 = ck_w4_bf16_to_f32((uint16_t)(u.x >> 16));
        v2 = ck_w4_bf16_to_f32((uint16_t)(u.y & 0xFFFFu));
        v3 = ck_w4_bf16_to_f32((uint16_t)(u.y >> 16));
    } else {
        float4 f = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + offset));
        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
    }
}

static __device__ __forceinline__ void ck_w4_warp_quant_k128(
    float v0, float v1, float v2, float v3,
    int32_t* __restrict__ x_i8x4,
    float* __restrict__ x_sc,
    int row, int g, int n_g128, int K, int lane
) {
    int has_nan = (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) ? 1 : 0;
    float am = 0.0f;
    if (!isnan(v0)) am = fmaxf(am, fabsf(v0));
    if (!isnan(v1)) am = fmaxf(am, fabsf(v1));
    if (!isnan(v2)) am = fmaxf(am, fabsf(v2));
    if (!isnan(v3)) am = fmaxf(am, fabsf(v3));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, am, off);
        if (ov > am) am = ov;
        has_nan |= __shfl_xor_sync(0xFFFFFFFFu, has_nan, off);
    }

    float sc = 0.0f;
    int kind = 0;
    if (has_nan) {
        sc = __uint_as_float(0x7FC00000u);
        kind = 0;
    } else if (!isfinite(am)) {
        sc = am;
        kind = 3;
    } else if (am > 0.0f) {
        sc = am * (1.0f / 127.0f);
        kind = 1;
    }

    int32_t packed = ck_w4_quant_i8_safe(v0, am, kind)
                   | (ck_w4_quant_i8_safe(v1, am, kind) << 8)
                   | (ck_w4_quant_i8_safe(v2, am, kind) << 16)
                   | (ck_w4_quant_i8_safe(v3, am, kind) << 24);
    x_i8x4[(int64_t)row * (int64_t)(K >> 2) + (int64_t)(g * 32 + lane)] = packed;
    if (lane == 0) {
        x_sc[(int64_t)row * (int64_t)n_g128 + (int64_t)g] = sc;
    }
}

// 1. Per-k128 symmetric INT8 activation quantizer (FP16 / BF16 / FP32 input)
extern "C" __global__ void __launch_bounds__(32, 8)
ck_nvfp4_quant_act_k128_i8(
    const void* __restrict__ x_in,   // [M, K]
    int32_t*    __restrict__ x_i8x4, // [M, K/4]
    float*      __restrict__ x_sc,   // [M, K/128]
    int32_t M,
    int32_t K,
    int32_t in_mode
) {
    const int n_g128 = K >> 7;
    const int grp_idx = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int row = grp_idx / n_g128;
    const int g = grp_idx - row * n_g128;
    if (row >= M || g >= n_g128) return;

    const int64_t offset = (int64_t)row * (int64_t)K + (int64_t)(g * 128 + lane * 4);
    float v0, v1, v2, v3;
    ck_w4_load_4f(x_in, offset, in_mode, v0, v1, v2, v3);
    ck_w4_warp_quant_k128(v0, v1, v2, v3, x_i8x4, x_sc, row, g, n_g128, K, lane);
}

// 2. Fused SwiGLU + per-k128 symmetric INT8 quantizer (FP16 / BF16 / FP32 gate_up [M, 2*K])
extern "C" __global__ void __launch_bounds__(32, 8)
ck_nvfp4_swiglu_quant_k128_i8(
    const void* __restrict__ gate_up, // [M, 2*K]
    int32_t*    __restrict__ x_i8x4,  // [M, K/4]
    float*      __restrict__ x_sc,    // [M, K/128]
    int32_t M,
    int32_t K,
    int32_t in_mode
) {
    const int n_g128 = K >> 7;
    const int grp_idx = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int row = grp_idx / n_g128;
    const int g = grp_idx - row * n_g128;
    if (row >= M || g >= n_g128) return;

    const int k0 = g * 128 + lane * 4;
    const int64_t row_base = (int64_t)row * (int64_t)(K << 1);
    float g0, g1, g2, g3, u0, u1, u2, u3;
    ck_w4_load_4f(gate_up, row_base + k0, in_mode, g0, g1, g2, g3);
    ck_w4_load_4f(gate_up, row_base + K + k0, in_mode, u0, u1, u2, u3);

    float v0 = ck_w4_silu_mul(g0, u0);
    float v1 = ck_w4_silu_mul(g1, u1);
    float v2 = ck_w4_silu_mul(g2, u2);
    float v3 = ck_w4_silu_mul(g3, u3);
    ck_w4_warp_quant_k128(v0, v1, v2, v3, x_i8x4, x_sc, row, g, n_g128, K, lane);
}

// 3. Single-tier grouped NVFP4-E2M1 weight-stationary DP4A MoE GEMM/GEMV
//    Grid = (E_active * (N / 8), 1, 1), Block = (128, 1, 1).
//    Supports:
//      - CSR grouped prefill/decode when expert_offsets != nullptr
//      - 1-to-1 per-slot decode when expert_offsets == nullptr && x_broadcast == 0
//      - Single-token M=1 broadcast decode when expert_offsets == nullptr && x_broadcast != 0
extern "C" __global__ void ck_nvfp4_interleave_64b(
    uint16_t* data, int64_t chunks, int inverse
) {
    int lane = threadIdx.x & 31;
    int src = inverse ? (lane % 4) * 8 + lane / 4 : (lane % 8) * 4 + lane / 8;
    for (int64_t c = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
         c < chunks; c += gridDim.x * blockDim.x / 32) {
        uint16_t* p = data + c * 32 + lane;
        uint32_t v = *p;
        *p = (uint16_t)__shfl_sync(0xffffffffu, v, src);
    }
}

// Recover two adjacent blocks for DP4A from the four interleaved lane vectors.
static __device__ __forceinline__ uint4 ck_w4_load32(const uint4* base, int g, bool interleaved) {
    if (!interleaved) return __ldg(base + g);
    const uint32_t* p = (const uint32_t*)(base + (g & ~3)) + (g & 3);
    uint32_t a = __ldg(p), b = __ldg(p + 4), c = __ldg(p + 8), d = __ldg(p + 12);
    return make_uint4(__byte_perm(a,b,0x5410), __byte_perm(c,d,0x5410),
                      __byte_perm(a,b,0x7632), __byte_perm(c,d,0x7632));
}

#if __CUDA_ARCH__ >= 750
// Put the two K16 blocks on the diagonal of A. The upper and lower eight
// output rows then have independent integer dots, each with its own scale.
static __device__ __forceinline__ void ck_w4_mma_pair(
    uint32_t packed, int x0, int x1, int& d0, int& d1, int& d2, int& d3
) {
    int a = ck_w4_e2m1_4nib_to_s8x4(packed & 0xffffu);
    int b = ck_w4_e2m1_4nib_to_s8x4(packed >> 16);
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%8,%8,%5}, {%6,%7}, {%8,%8,%8,%8};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a), "r"(b), "r"(x0), "r"(x1), "r"(0));
#else
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(x0), "r"(0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};"
        : "=r"(d2), "=r"(d3) : "r"(b), "r"(x1), "r"(0));
#endif
}

template<bool OUT_BF16>
static __device__ __forceinline__ void ck_w4_mma_tile(
    const int32_t* xi, const float* xs, const uint32_t* wq, const uint8_t* bs,
    float gs_half, void* y, int first, int count, int col, int N, int groups, int scale_shift, bool interleaved
) {
    // Four warps split K for an 8-channel by 8-token output tile.
    __shared__ float2 partial[4][32];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = lane / 4, part = lane % 4;
    for (int t = 0; t < count; t += 8) {
        int token = first + t;
        int valid = count - t;
        int64_t xrow = (int64_t)(token + (row < valid ? row : 0)) * groups;
        float acc0 = 0.f, acc1 = 0.f;
        for (int g = warp; g < groups; g += 4) {
            int64_t wg = (int64_t)row * groups + g;
            const uint16_t* p = (const uint16_t*)(wq + wg * 16);
            uint4 v;
            if (interleaved) {
                v = __ldg((const uint4*)p + part);
            } else {
                p += part;
                v = make_uint4(p[0] | ((uint32_t)p[4] << 16), p[8] | ((uint32_t)p[12] << 16),
                               p[16] | ((uint32_t)p[20] << 16), p[24] | ((uint32_t)p[28] << 16));
            }
            const int32_t* x = xi + (xrow + g) * 32 + part;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                int64_t scale_idx = ((xrow + g) * 4 + h) >> scale_shift;
                float scale = __ldg(xs + scale_idx) * gs_half;
                float s0 = __shfl_sync(0xffffffffu, scale, part * 8);
                float s1 = __shfl_sync(0xffffffffu, scale, part * 8 + 4);
                uint32_t packed = h == 0 ? v.x : h == 1 ? v.y : h == 2 ? v.z : v.w;
                int d0, d1, d2, d3;
                ck_w4_mma_pair(packed, __ldg(x + h * 8), __ldg(x + h * 8 + 4), d0, d1, d2, d3);
                float lo, hi;
                ck_w4_e4m3x2_to_f32x2(__ldg((const uint16_t*)bs + wg * 4 + h), lo, hi);
                acc0 = fmaf((float)d0, lo * s0, acc0);
                acc1 = fmaf((float)d1, lo * s1, acc1);
                acc0 = fmaf((float)d2, hi * s0, acc0);
                acc1 = fmaf((float)d3, hi * s1, acc1);
            }
        }
        partial[warp][lane] = make_float2(acc0, acc1);
        __syncthreads();
        if (warp == 0 && part * 2 < valid) {
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                acc0 += partial[w][lane].x;
                acc1 += partial[w][lane].y;
            }
            int64_t dst = (int64_t)(token + part * 2) * N + col + row;
            ck_w4_store_y<OUT_BF16>(y, dst, acc0);
            if (part * 2 + 1 < valid) ck_w4_store_y<OUT_BF16>(y, dst + N, acc1);
        }
        __syncthreads();
    }
}
#endif

template<bool OUT_BF16>
static __device__ __forceinline__ void ck_nvfp4_moe_grouped_ws_body(
    const int32_t*  __restrict__ x_i8x4,         // [T_x, K/4]
    const float*    __restrict__ x_sc,           // [T_x, K/32 or K/128]
    const int32_t*  __restrict__ expert_offsets, // [E_active + 1] or nullptr
    const int32_t*  __restrict__ expert_ids,     // [E_active] or nullptr
    const uint32_t* __restrict__ W4_qdata,       // [E_slab, N, K/8]
    const uint8_t*  __restrict__ W4_bscale,      // [E_slab, N, K/16]
    const float*    __restrict__ W4_gscale,      // [E_slab]
    void*           __restrict__ y_out,          // [T_out, N] float32 or bf16
    int32_t E_active,
    int32_t N,
    int32_t K,
    int32_t T_x,
    int32_t T_out,
    int32_t E_slab,
    int32_t x_broadcast, int32_t scale_shift, int32_t mma_min_rows, int32_t interleaved
) {
    const int n_rt8  = N >> 3;
    const int blk    = (int)blockIdx.x;
    const int e      = blk / n_rt8;
    const int rt8    = blk - e * n_rt8;
    if (e >= E_active || rt8 >= n_rt8) return;

    int x_row0, y_row0, m_e;
    if (expert_offsets != nullptr) {
        const int off0 = __ldg(expert_offsets + e);
        const int off1 = __ldg(expert_offsets + e + 1);
        m_e = off1 - off0;
        x_row0 = off0;
        y_row0 = off0;
    } else {
        m_e = 1;
        x_row0 = (x_broadcast != 0) ? 0 : e;
        y_row0 = e;
    }
    if (m_e <= 0 || x_row0 < 0 || x_row0 + m_e > T_x || y_row0 < 0 || y_row0 + m_e > T_out) return;

    const int w4_id = (expert_ids != nullptr) ? __ldg(expert_ids + e) : e;
    if (w4_id < 0 || w4_id >= E_slab) return;

    const int warp   = (int)(threadIdx.x >> 5);
    const int lane   = (int)(threadIdx.x & 31);
    const int k4     = K >> 2;
    const int n_scales = (K >> 5) >> scale_shift;
    const int n_k32  = K >> 5;
    const float gs_half = __ldg(W4_gscale + w4_id) * 0.5f;

#if __CUDA_ARCH__ >= 750
    // Uniform per CTA. Re-evaluate CSR occupancy on every graph replay.
    if (mma_min_rows >= 2 && m_e >= mma_min_rows) {
        const int n_g128 = K >> 7;
        int64_t base = ((int64_t)w4_id * N + rt8 * 8) * n_g128;
        ck_w4_mma_tile<OUT_BF16>(x_i8x4, x_sc, W4_qdata + base * 16, W4_bscale + base * 8,
                                 gs_half, y_out, x_row0, m_e, rt8 * 8, N, n_g128, scale_shift, interleaved);
        return;
    }
#endif

    if (n_k32 <= 16) {
        // Half-warp 128-bit uint4 path for K <= 512: weights stay in registers across all m_e tokens
        const int row_hw = rt8 * 8 + warp * 2 + (lane >> 4);
        const int g32 = lane & 15;
        const uint4* wr_hw = reinterpret_cast<const uint4*>(W4_qdata) + ((int64_t)w4_id * N + row_hw) * (int64_t)n_k32;
        const uint16_t* sr_hw = reinterpret_cast<const uint16_t*>(W4_bscale) + ((int64_t)w4_id * N + row_hw) * (int64_t)n_k32;
        const bool active = (g32 < n_k32);
        uint4 p = active ? ck_w4_load32(wr_hw, g32, interleaved) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sb = active ? (uint32_t)__ldg(sr_hw + g32) : 0u;
        float wsc_lo = active ? ck_w4_e4m3_to_f32(sb & 0xFFu) : 0.0f;
        float wsc_hi = active ? ck_w4_e4m3_to_f32(sb >> 8) : 0.0f;
        int32_t a0 = ck_w4_e2m1_4nib_to_s8x4(p.x & 0xFFFFu);
        int32_t a1 = ck_w4_e2m1_4nib_to_s8x4(p.x >> 16);
        int32_t a2 = ck_w4_e2m1_4nib_to_s8x4(p.y & 0xFFFFu);
        int32_t a3 = ck_w4_e2m1_4nib_to_s8x4(p.y >> 16);
        int32_t b0 = ck_w4_e2m1_4nib_to_s8x4(p.z & 0xFFFFu);
        int32_t b1 = ck_w4_e2m1_4nib_to_s8x4(p.z >> 16);
        int32_t b2 = ck_w4_e2m1_4nib_to_s8x4(p.w & 0xFFFFu);
        int32_t b3 = ck_w4_e2m1_4nib_to_s8x4(p.w >> 16);
        const int scale_idx = g32 >> scale_shift;
        const int g16_lo = g32 << 1;

        for (int t = 0; t < m_e; ++t) {
            float acc = 0.0f;
            if (active) {
                const int4* xr_i4 = reinterpret_cast<const int4*>(x_i8x4 + (int64_t)(x_row0 + t) * (int64_t)k4);
                float xsc_val = __ldg(x_sc + (int64_t)(x_row0 + t) * (int64_t)n_scales + scale_idx) * gs_half;
                int4 xv0 = __ldg(xr_i4 + g16_lo);
                int32_t d0 = ck_w4_dp4a(a0, xv0.x, 0);
                d0 = ck_w4_dp4a(a1, xv0.y, d0);
                d0 = ck_w4_dp4a(a2, xv0.z, d0);
                d0 = ck_w4_dp4a(a3, xv0.w, d0);
                acc = fmaf((float)d0, wsc_lo * xsc_val, acc);
                int4 xv1 = __ldg(xr_i4 + g16_lo + 1);
                int32_t d1 = ck_w4_dp4a(b0, xv1.x, 0);
                d1 = ck_w4_dp4a(b1, xv1.y, d1);
                d1 = ck_w4_dp4a(b2, xv1.z, d1);
                d1 = ck_w4_dp4a(b3, xv1.w, d1);
                acc = fmaf((float)d1, wsc_hi * xsc_val, acc);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            }
            if ((lane & 15) == 0) {
                ck_w4_store_y<OUT_BF16>(y_out, (int64_t)(y_row0 + t) * (int64_t)N + row_hw, acc);
            }
        }
    } else {
        // Full-warp 128-bit uint4 2-row weight-stationary path for K > 512
        const int row0 = rt8 * 8 + warp * 2;
        const int row1 = row0 + 1;
        const uint4* wr0_u4 = reinterpret_cast<const uint4*>(W4_qdata) + ((int64_t)w4_id * N + row0) * (int64_t)n_k32;
        const uint4* wr1_u4 = reinterpret_cast<const uint4*>(W4_qdata) + ((int64_t)w4_id * N + row1) * (int64_t)n_k32;
        const uint16_t* sr0_u16 = reinterpret_cast<const uint16_t*>(W4_bscale) + ((int64_t)w4_id * N + row0) * (int64_t)n_k32;
        const uint16_t* sr1_u16 = reinterpret_cast<const uint16_t*>(W4_bscale) + ((int64_t)w4_id * N + row1) * (int64_t)n_k32;

        if (m_e == 1) {
            const int4* xr0 = reinterpret_cast<const int4*>(x_i8x4 + (int64_t)x_row0 * (int64_t)k4);
            const float* xs0 = x_sc + (int64_t)x_row0 * (int64_t)n_scales;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int g32 = lane; g32 < n_k32; g32 += 32) {
                uint4 p0 = ck_w4_load32(wr0_u4, g32, interleaved);
                uint4 p1 = ck_w4_load32(wr1_u4, g32, interleaved);
                uint32_t sb0 = (uint32_t)__ldg(sr0_u16 + g32);
                uint32_t sb1 = (uint32_t)__ldg(sr1_u16 + g32);
                float xsc_val = __ldg(xs0 + (g32 >> scale_shift)) * gs_half;

                int4 xv0 = __ldg(xr0 + (g32 << 1));
                float wsc0_lo = ck_w4_e4m3_to_f32(sb0 & 0xFFu);
                float wsc1_lo = ck_w4_e4m3_to_f32(sb1 & 0xFFu);
                int32_t d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.x & 0xFFFFu), xv0.x, 0);
                d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.x >> 16),      xv0.y, d0);
                d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.y & 0xFFFFu), xv0.z, d0);
                d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.y >> 16),      xv0.w, d0);
                acc0 = fmaf((float)d0, wsc0_lo * xsc_val, acc0);

                int32_t d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p1.x & 0xFFFFu), xv0.x, 0);
                d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p1.x >> 16),      xv0.y, d1);
                d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p1.y & 0xFFFFu), xv0.z, d1);
                d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p1.y >> 16),      xv0.w, d1);
                acc1 = fmaf((float)d1, wsc1_lo * xsc_val, acc1);

                int4 xv1 = __ldg(xr0 + (g32 << 1) + 1);
                float wsc0_hi = ck_w4_e4m3_to_f32(sb0 >> 8);
                float wsc1_hi = ck_w4_e4m3_to_f32(sb1 >> 8);
                int32_t e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.z & 0xFFFFu), xv1.x, 0);
                e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.z >> 16),      xv1.y, e0);
                e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.w & 0xFFFFu), xv1.z, e0);
                e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.w >> 16),      xv1.w, e0);
                acc0 = fmaf((float)e0, wsc0_hi * xsc_val, acc0);

                int32_t e1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p1.z & 0xFFFFu), xv1.x, 0);
                e1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p1.z >> 16),      xv1.y, e1);
                e1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p1.w & 0xFFFFu), xv1.z, e1);
                e1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p1.w >> 16),      xv1.w, e1);
                acc1 = fmaf((float)e1, wsc1_hi * xsc_val, acc1);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
                acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
            }
            if (lane == 0) {
                int64_t y_base = (int64_t)y_row0 * (int64_t)N;
                ck_w4_store_y<OUT_BF16>(y_out, y_base + row0, acc0);
                ck_w4_store_y<OUT_BF16>(y_out, y_base + row1, acc1);
            }
        } else if (m_e == 2) {
            const int4* xr0 = reinterpret_cast<const int4*>(x_i8x4 + (int64_t)x_row0 * (int64_t)k4);
            const int4* xr1 = reinterpret_cast<const int4*>(x_i8x4 + (int64_t)(x_row0 + 1) * (int64_t)k4);
            const float* xs0 = x_sc + (int64_t)x_row0 * (int64_t)n_scales;
            const float* xs1 = x_sc + (int64_t)(x_row0 + 1) * (int64_t)n_scales;
            float acc0_0 = 0.0f, acc0_1 = 0.0f, acc1_0 = 0.0f, acc1_1 = 0.0f;
            for (int g32 = lane; g32 < n_k32; g32 += 32) {
                uint4 p0 = ck_w4_load32(wr0_u4, g32, interleaved);
                uint4 p1 = ck_w4_load32(wr1_u4, g32, interleaved);
                uint32_t sb0 = (uint32_t)__ldg(sr0_u16 + g32);
                uint32_t sb1 = (uint32_t)__ldg(sr1_u16 + g32);
                int scale_idx = g32 >> scale_shift;
                float xsc0 = __ldg(xs0 + scale_idx) * gs_half;
                float xsc1 = __ldg(xs1 + scale_idx) * gs_half;

                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t p0a = (h == 0) ? p0.x : p0.z;
                    uint32_t p0b = (h == 0) ? p0.y : p0.w;
                    uint32_t p1a = (h == 0) ? p1.x : p1.z;
                    uint32_t p1b = (h == 0) ? p1.y : p1.w;
                    float wsc0 = ck_w4_e4m3_to_f32((h == 0) ? (sb0 & 0xFFu) : (sb0 >> 8));
                    float wsc1 = ck_w4_e4m3_to_f32((h == 0) ? (sb1 & 0xFFu) : (sb1 >> 8));
                    int32_t a0 = ck_w4_e2m1_4nib_to_s8x4(p0a & 0xFFFFu);
                    int32_t a1 = ck_w4_e2m1_4nib_to_s8x4(p0a >> 16);
                    int32_t a2 = ck_w4_e2m1_4nib_to_s8x4(p0b & 0xFFFFu);
                    int32_t a3 = ck_w4_e2m1_4nib_to_s8x4(p0b >> 16);
                    int32_t b0 = ck_w4_e2m1_4nib_to_s8x4(p1a & 0xFFFFu);
                    int32_t b1 = ck_w4_e2m1_4nib_to_s8x4(p1a >> 16);
                    int32_t b2 = ck_w4_e2m1_4nib_to_s8x4(p1b & 0xFFFFu);
                    int32_t b3 = ck_w4_e2m1_4nib_to_s8x4(p1b >> 16);

                    int g16 = (g32 << 1) + h;
                    int4 xv0 = __ldg(xr0 + g16);
                    int32_t d0 = ck_w4_dp4a(a0, xv0.x, 0);
                    d0 = ck_w4_dp4a(a1, xv0.y, d0);
                    d0 = ck_w4_dp4a(a2, xv0.z, d0);
                    d0 = ck_w4_dp4a(a3, xv0.w, d0);
                    acc0_0 = fmaf((float)d0, wsc0 * xsc0, acc0_0);
                    int32_t d1 = ck_w4_dp4a(b0, xv0.x, 0);
                    d1 = ck_w4_dp4a(b1, xv0.y, d1);
                    d1 = ck_w4_dp4a(b2, xv0.z, d1);
                    d1 = ck_w4_dp4a(b3, xv0.w, d1);
                    acc1_0 = fmaf((float)d1, wsc1 * xsc0, acc1_0);

                    int4 xv1 = __ldg(xr1 + g16);
                    int32_t e0 = ck_w4_dp4a(a0, xv1.x, 0);
                    e0 = ck_w4_dp4a(a1, xv1.y, e0);
                    e0 = ck_w4_dp4a(a2, xv1.z, e0);
                    e0 = ck_w4_dp4a(a3, xv1.w, e0);
                    acc0_1 = fmaf((float)e0, wsc0 * xsc1, acc0_1);
                    int32_t e1 = ck_w4_dp4a(b0, xv1.x, 0);
                    e1 = ck_w4_dp4a(b1, xv1.y, e1);
                    e1 = ck_w4_dp4a(b2, xv1.z, e1);
                    e1 = ck_w4_dp4a(b3, xv1.w, e1);
                    acc1_1 = fmaf((float)e1, wsc1 * xsc1, acc1_1);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, off);
                acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, off);
                acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, off);
                acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, off);
            }
            if (lane == 0) {
                int64_t y0 = (int64_t)y_row0 * (int64_t)N;
                int64_t y1 = (int64_t)(y_row0 + 1) * (int64_t)N;
                ck_w4_store_y<OUT_BF16>(y_out, y0 + row0, acc0_0);
                ck_w4_store_y<OUT_BF16>(y_out, y0 + row1, acc1_0);
                ck_w4_store_y<OUT_BF16>(y_out, y1 + row0, acc0_1);
                ck_w4_store_y<OUT_BF16>(y_out, y1 + row1, acc1_1);
            }
        } else {
            for (int t = 0; t < m_e; t += 4) {
                const int rem = (m_e - t < 4) ? (m_e - t) : 4;
                const int32_t* x_t = x_i8x4 + (int64_t)(x_row0 + t) * (int64_t)k4;
                const float* xsc_t = x_sc + (int64_t)(x_row0 + t) * (int64_t)n_scales;
                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                for (int g32 = lane; g32 < n_k32; g32 += 32) {
                    uint4 p0 = ck_w4_load32(wr0_u4, g32, interleaved);
                    uint4 p1 = ck_w4_load32(wr1_u4, g32, interleaved);
                    uint32_t sb0 = (uint32_t)__ldg(sr0_u16 + g32);
                    uint32_t sb1 = (uint32_t)__ldg(sr1_u16 + g32);
                    int scale_idx = g32 >> scale_shift;

                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t p0a = (h == 0) ? p0.x : p0.z;
                        uint32_t p0b = (h == 0) ? p0.y : p0.w;
                        uint32_t p1a = (h == 0) ? p1.x : p1.z;
                        uint32_t p1b = (h == 0) ? p1.y : p1.w;
                        float wsc0 = ck_w4_e4m3_to_f32((h == 0) ? (sb0 & 0xFFu) : (sb0 >> 8));
                        float wsc1 = ck_w4_e4m3_to_f32((h == 0) ? (sb1 & 0xFFu) : (sb1 >> 8));
                        int32_t a0 = ck_w4_e2m1_4nib_to_s8x4(p0a & 0xFFFFu);
                        int32_t a1 = ck_w4_e2m1_4nib_to_s8x4(p0a >> 16);
                        int32_t a2 = ck_w4_e2m1_4nib_to_s8x4(p0b & 0xFFFFu);
                        int32_t a3 = ck_w4_e2m1_4nib_to_s8x4(p0b >> 16);
                        int32_t b0 = ck_w4_e2m1_4nib_to_s8x4(p1a & 0xFFFFu);
                        int32_t b1 = ck_w4_e2m1_4nib_to_s8x4(p1a >> 16);
                        int32_t b2 = ck_w4_e2m1_4nib_to_s8x4(p1b & 0xFFFFu);
                        int32_t b3 = ck_w4_e2m1_4nib_to_s8x4(p1b >> 16);
                        int g16 = (g32 << 1) + h;
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (m < rem) {
                                const int4* xr_i4 = reinterpret_cast<const int4*>(x_t + (int64_t)m * k4);
                                int4 xv = __ldg(xr_i4 + g16);
                                float xsc_val = __ldg(xsc_t + (int64_t)m * n_scales + scale_idx) * gs_half;
                                int32_t d0 = ck_w4_dp4a(a0, xv.x, 0);
                                d0 = ck_w4_dp4a(a1, xv.y, d0);
                                d0 = ck_w4_dp4a(a2, xv.z, d0);
                                d0 = ck_w4_dp4a(a3, xv.w, d0);
                                acc0[m] = fmaf((float)d0, wsc0 * xsc_val, acc0[m]);
                                int32_t d1 = ck_w4_dp4a(b0, xv.x, 0);
                                d1 = ck_w4_dp4a(b1, xv.y, d1);
                                d1 = ck_w4_dp4a(b2, xv.z, d1);
                                d1 = ck_w4_dp4a(b3, xv.w, d1);
                                acc1[m] = fmaf((float)d1, wsc1 * xsc_val, acc1[m]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < rem) {
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], off);
                            acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], off);
                        }
                        if (lane == 0) {
                            int64_t y_base = (int64_t)(y_row0 + t + m) * (int64_t)N;
                            ck_w4_store_y<OUT_BF16>(y_out, y_base + row0, acc0[m]);
                            ck_w4_store_y<OUT_BF16>(y_out, y_base + row1, acc1[m]);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 6)
ck_nvfp4_moe_grouped_dp4a_ws_f32(
    const int32_t* xi, const float* xs, const int32_t* eoff, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, void* y,
    int32_t E_active, int32_t N, int32_t K, int32_t T_x, int32_t T_out,
    int32_t E_slab, int32_t x_broadcast, int32_t scale_shift, int32_t mma_min_rows, int32_t interleaved
) {
    ck_nvfp4_moe_grouped_ws_body<false>(
        xi, xs, eoff, eids, wq, wbs, wgs, y, E_active, N, K, T_x, T_out, E_slab, x_broadcast, scale_shift, mma_min_rows, interleaved
    );
}

extern "C" __global__ void __launch_bounds__(128, 6)
ck_nvfp4_moe_grouped_dp4a_ws_bf16(
    const int32_t* xi, const float* xs, const int32_t* eoff, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, void* y,
    int32_t E_active, int32_t N, int32_t K, int32_t T_x, int32_t T_out,
    int32_t E_slab, int32_t x_broadcast, int32_t scale_shift, int32_t mma_min_rows, int32_t interleaved
) {
    ck_nvfp4_moe_grouped_ws_body<true>(
        xi, xs, eoff, eids, wq, wbs, wgs, y, E_active, N, K, T_x, T_out, E_slab, x_broadcast, scale_shift, mma_min_rows, interleaved
    );
}
// Dedicated low-register M=1 NVFP4-E2M1 DP4A MoE kernels:
//   - ck_nvfp4_moe_m1_k512_ws_body: half-warp per row for K <= 512 (down_proj), ~32 regs.
//   - ck_nvfp4_moe_m1_ws_body: 1-row-per-warp with 2x K-unrolling for K > 512 (gate_up),
//     doubling active warps/SM while halving register pressure vs 2-row-per-warp.
template<bool OUT_BF16, int scale_shift>
static __device__ __forceinline__ void ck_nvfp4_moe_m1_k512_ws_body(
    const int32_t*  __restrict__ x_i8x4,
    const float*    __restrict__ x_sc,
    const int32_t*  __restrict__ expert_ids,
    const uint32_t* __restrict__ W4_qdata,
    const uint8_t*  __restrict__ W4_bscale,
    const float*    __restrict__ W4_gscale,
    void*           __restrict__ y_out,
    int32_t E_active,
    int32_t N,
    int32_t K,
    int32_t T_x,
    int32_t T_out,
    int32_t E_slab,
    int32_t x_broadcast
) {
    const int warps_per_cta = (int)(blockDim.x >> 5);
    const int rows_per_cta  = warps_per_cta << 1;
    const int n_tiles       = N / rows_per_cta;
    const int blk           = (int)blockIdx.x;
    const int e             = blk / n_tiles;
    const int tile          = blk - e * n_tiles;
    if (e >= E_active || tile >= n_tiles) return;

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int x_row = x_broadcast ? 0 : e;
    const int y_row = e;
    if (x_row >= T_x || y_row >= T_out) return;

    const int w4_id = (expert_ids != 0) ? __ldg(expert_ids + e) : e;
    if (w4_id < 0 || w4_id >= E_slab) return;

    const int k4 = K >> 2;
    const int n_scales = (K >> 5) >> scale_shift;
    const int n_k32 = K >> 5;
    const float gs_half = __ldg(W4_gscale + w4_id) * 0.5f;
    const int4* xr0 = reinterpret_cast<const int4*>(x_i8x4 + (int64_t)x_row * (int64_t)k4);
    const float* xs0 = x_sc + (int64_t)x_row * (int64_t)n_scales;

    const int row_hw = tile * rows_per_cta + warp * 2 + (lane >> 4);
    const int g32 = lane & 15;
    float acc = 0.0f;
    if (g32 < n_k32) {
        const uint4* wr_hw = reinterpret_cast<const uint4*>(W4_qdata) + ((int64_t)w4_id * N + row_hw) * (int64_t)n_k32;
        const uint16_t* sr_hw = reinterpret_cast<const uint16_t*>(W4_bscale) + ((int64_t)w4_id * N + row_hw) * (int64_t)n_k32;
        const uint4 p = __ldg(wr_hw + g32);
        const uint16_t sb = __ldg(sr_hw + g32);
        const float xsc_val = __ldg(xs0 + (g32 >> scale_shift)) * gs_half;
        const int g16_lo = g32 << 1;
        const int4 xv0 = __ldg(xr0 + g16_lo);
        const int4 xv1 = __ldg(xr0 + g16_lo + 1);
        float s0, s1;
        ck_w4_e4m3x2_to_f32x2(sb, s0, s1);

        int32_t d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p.x & 0xFFFFu), xv0.x, 0);
        d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p.x >> 16), xv0.y, d0);
        d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p.y & 0xFFFFu), xv0.z, d0);
        d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p.y >> 16), xv0.w, d0);
        acc = fmaf((float)d0, s0 * xsc_val, acc);

        int32_t d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p.z & 0xFFFFu), xv1.x, 0);
        d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p.z >> 16), xv1.y, d1);
        d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p.w & 0xFFFFu), xv1.z, d1);
        d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p.w >> 16), xv1.w, d1);
        acc = fmaf((float)d1, s1 * xsc_val, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if ((lane & 15) == 0) {
        ck_w4_store_y<OUT_BF16>(y_out, (int64_t)y_row * (int64_t)N + row_hw, acc);
    }
}

template<bool OUT_BF16, int scale_shift>
static __device__ __forceinline__ void ck_nvfp4_moe_m1_ws_body(
    const int32_t*  __restrict__ x_i8x4,
    const float*    __restrict__ x_sc,
    const int32_t*  __restrict__ expert_ids,
    const uint32_t* __restrict__ W4_qdata,
    const uint8_t*  __restrict__ W4_bscale,
    const float*    __restrict__ W4_gscale,
    void*           __restrict__ y_out,
    int32_t E_active,
    int32_t N,
    int32_t K,
    int32_t T_x,
    int32_t T_out,
    int32_t E_slab,
    int32_t x_broadcast
) {
    const int warps_per_cta = (int)(blockDim.x >> 5);
    const int n_tiles       = N / warps_per_cta;
    const int blk           = (int)blockIdx.x;
    const int e             = blk / n_tiles;
    const int tile          = blk - e * n_tiles;
    if (e >= E_active || tile >= n_tiles) return;

    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int x_row = x_broadcast ? 0 : e;
    const int y_row = e;
    if (x_row >= T_x || y_row >= T_out) return;

    const int w4_id = (expert_ids != 0) ? __ldg(expert_ids + e) : e;
    if (w4_id < 0 || w4_id >= E_slab) return;

    const int k4 = K >> 2;
    const int n_scales = (K >> 5) >> scale_shift;
    const int n_k32 = K >> 5;
    const float gs_half = __ldg(W4_gscale + w4_id) * 0.5f;
    const int4* xr0 = reinterpret_cast<const int4*>(x_i8x4 + (int64_t)x_row * (int64_t)k4);
    const float* xs0 = x_sc + (int64_t)x_row * (int64_t)n_scales;

    const int row = tile * warps_per_cta + warp;
    const uint4* wr_u4 = reinterpret_cast<const uint4*>(W4_qdata) + ((int64_t)w4_id * N + row) * (int64_t)n_k32;
    const uint16_t* sr_u16 = reinterpret_cast<const uint16_t*>(W4_bscale) + ((int64_t)w4_id * N + row) * (int64_t)n_k32;

    float acc = 0.0f;
    int g32 = lane;
    #pragma unroll 1
    for (; g32 + 32 < n_k32; g32 += 64) {
        const uint4 pa = __ldg(wr_u4 + g32);
        const uint4 pb = __ldg(wr_u4 + g32 + 32);
        const uint16_t sba = __ldg(sr_u16 + g32);
        const uint16_t sbb = __ldg(sr_u16 + g32 + 32);

        const float xsc_a = __ldg(xs0 + (g32 >> scale_shift)) * gs_half;
        const int4 xva0 = __ldg(xr0 + (g32 << 1));
        const int4 xva1 = __ldg(xr0 + (g32 << 1) + 1);
        float s0, s1;
        ck_w4_e4m3x2_to_f32x2(sba, s0, s1);
        int32_t d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pa.x & 0xFFFFu), xva0.x, 0);
        d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pa.x >> 16), xva0.y, d0);
        d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pa.y & 0xFFFFu), xva0.z, d0);
        d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pa.y >> 16), xva0.w, d0);
        acc = fmaf((float)d0, s0 * xsc_a, acc);
        int32_t e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pa.z & 0xFFFFu), xva1.x, 0);
        e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pa.z >> 16), xva1.y, e0);
        e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pa.w & 0xFFFFu), xva1.z, e0);
        e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pa.w >> 16), xva1.w, e0);
        acc = fmaf((float)e0, s1 * xsc_a, acc);

        const int g32b = g32 + 32;
        const float xsc_b = __ldg(xs0 + (g32b >> scale_shift)) * gs_half;
        const int4 xvb0 = __ldg(xr0 + (g32b << 1));
        const int4 xvb1 = __ldg(xr0 + (g32b << 1) + 1);
        ck_w4_e4m3x2_to_f32x2(sbb, s0, s1);
        int32_t d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pb.x & 0xFFFFu), xvb0.x, 0);
        d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pb.x >> 16), xvb0.y, d1);
        d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pb.y & 0xFFFFu), xvb0.z, d1);
        d1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pb.y >> 16), xvb0.w, d1);
        acc = fmaf((float)d1, s0 * xsc_b, acc);
        int32_t e1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pb.z & 0xFFFFu), xvb1.x, 0);
        e1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pb.z >> 16), xvb1.y, e1);
        e1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pb.w & 0xFFFFu), xvb1.z, e1);
        e1 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(pb.w >> 16), xvb1.w, e1);
        acc = fmaf((float)e1, s1 * xsc_b, acc);
    }
    if (g32 < n_k32) {
        const uint4 p0 = __ldg(wr_u4 + g32);
        const uint16_t sb0 = __ldg(sr_u16 + g32);
        const float xsc_val = __ldg(xs0 + (g32 >> scale_shift)) * gs_half;
        const int4 xv0 = __ldg(xr0 + (g32 << 1));
        const int4 xv1 = __ldg(xr0 + (g32 << 1) + 1);
        float s0, s1;
        ck_w4_e4m3x2_to_f32x2(sb0, s0, s1);
        int32_t d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.x & 0xFFFFu), xv0.x, 0);
        d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.x >> 16), xv0.y, d0);
        d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.y & 0xFFFFu), xv0.z, d0);
        d0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.y >> 16), xv0.w, d0);
        acc = fmaf((float)d0, s0 * xsc_val, acc);
        int32_t e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.z & 0xFFFFu), xv1.x, 0);
        e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.z >> 16), xv1.y, e0);
        e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.w & 0xFFFFu), xv1.z, e0);
        e0 = ck_w4_dp4a(ck_w4_e2m1_4nib_to_s8x4(p0.w >> 16), xv1.w, e0);
        acc = fmaf((float)e0, s1 * xsc_val, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        ck_w4_store_y<OUT_BF16>(y_out, (int64_t)y_row * (int64_t)N + row, acc);
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
ck_nvfp4_moe_m1_k512_dp4a_ws_f32(
    const int32_t* xi, const float* xs, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, void* y,
    int32_t E_active, int32_t N, int32_t K, int32_t T_x, int32_t T_out,
    int32_t E_slab, int32_t x_broadcast
) {
    ck_nvfp4_moe_m1_k512_ws_body<false, 2>(
        xi, xs, eids, wq, wbs, wgs, y, E_active, N, K, T_x, T_out, E_slab, x_broadcast
    );
}

extern "C" __global__ void __launch_bounds__(128, 8)
ck_nvfp4_moe_m1_k512_dp4a_ws_bf16(
    const int32_t* xi, const float* xs, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, void* y,
    int32_t E_active, int32_t N, int32_t K, int32_t T_x, int32_t T_out,
    int32_t E_slab, int32_t x_broadcast
) {
    ck_nvfp4_moe_m1_k512_ws_body<true, 2>(
        xi, xs, eids, wq, wbs, wgs, y, E_active, N, K, T_x, T_out, E_slab, x_broadcast
    );
}

extern "C" __global__ void __launch_bounds__(128, 8)
ck_nvfp4_moe_m1_dp4a_ws_f32(
    const int32_t* xi, const float* xs, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, void* y,
    int32_t E_active, int32_t N, int32_t K, int32_t T_x, int32_t T_out,
    int32_t E_slab, int32_t x_broadcast
) {
    ck_nvfp4_moe_m1_ws_body<false, 2>(
        xi, xs, eids, wq, wbs, wgs, y, E_active, N, K, T_x, T_out, E_slab, x_broadcast
    );
}

extern "C" __global__ void __launch_bounds__(128, 8)
ck_nvfp4_moe_m1_dp4a_ws_bf16(
    const int32_t* xi, const float* xs, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, void* y,
    int32_t E_active, int32_t N, int32_t K, int32_t T_x, int32_t T_out,
    int32_t E_slab, int32_t x_broadcast
) {
    ck_nvfp4_moe_m1_ws_body<true, 2>(
        xi, xs, eids, wq, wbs, wgs, y, E_active, N, K, T_x, T_out, E_slab, x_broadcast
    );
}
extern "C" __global__ void __launch_bounds__(128, 8)
ck_nvfp4_moe_m1_k512_g32_dp4a_ws_f32(
    const int32_t* xi, const float* xs, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, void* y,
    int32_t E_active, int32_t N, int32_t K, int32_t T_x, int32_t T_out,
    int32_t E_slab, int32_t x_broadcast
) {
    ck_nvfp4_moe_m1_k512_ws_body<false, 0>(
        xi, xs, eids, wq, wbs, wgs, y, E_active, N, K, T_x, T_out, E_slab, x_broadcast
    );
}

extern "C" __global__ void __launch_bounds__(128, 8)
ck_nvfp4_moe_m1_k512_g32_dp4a_ws_bf16(
    const int32_t* xi, const float* xs, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, void* y,
    int32_t E_active, int32_t N, int32_t K, int32_t T_x, int32_t T_out,
    int32_t E_slab, int32_t x_broadcast
) {
    ck_nvfp4_moe_m1_k512_ws_body<true, 0>(
        xi, xs, eids, wq, wbs, wgs, y, E_active, N, K, T_x, T_out, E_slab, x_broadcast
    );
}

extern "C" __global__ void __launch_bounds__(128, 8)
ck_nvfp4_moe_m1_g32_dp4a_ws_f32(
    const int32_t* xi, const float* xs, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, void* y,
    int32_t E_active, int32_t N, int32_t K, int32_t T_x, int32_t T_out,
    int32_t E_slab, int32_t x_broadcast
) {
    ck_nvfp4_moe_m1_ws_body<false, 0>(
        xi, xs, eids, wq, wbs, wgs, y, E_active, N, K, T_x, T_out, E_slab, x_broadcast
    );
}

extern "C" __global__ void __launch_bounds__(128, 8)
ck_nvfp4_moe_m1_g32_dp4a_ws_bf16(
    const int32_t* xi, const float* xs, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, void* y,
    int32_t E_active, int32_t N, int32_t K, int32_t T_x, int32_t T_out,
    int32_t E_slab, int32_t x_broadcast
) {
    ck_nvfp4_moe_m1_ws_body<true, 0>(
        xi, xs, eids, wq, wbs, wgs, y, E_active, N, K, T_x, T_out, E_slab, x_broadcast
    );
}
"""

NVFP4_MOE_KERNEL_NAMES = (
    "ck_nvfp4_interleave_64b",
    "ck_nvfp4_quant_act_k128_i8",
    "ck_nvfp4_swiglu_quant_k128_i8",
    "ck_nvfp4_moe_grouped_dp4a_ws_f32",
    "ck_nvfp4_moe_grouped_dp4a_ws_bf16",
    "ck_nvfp4_moe_m1_k512_dp4a_ws_f32",
    "ck_nvfp4_moe_m1_k512_dp4a_ws_bf16",
    "ck_nvfp4_moe_m1_dp4a_ws_f32",
    "ck_nvfp4_moe_m1_dp4a_ws_bf16",
    "ck_nvfp4_moe_m1_k512_g32_dp4a_ws_f32",
    "ck_nvfp4_moe_m1_k512_g32_dp4a_ws_bf16",
    "ck_nvfp4_moe_m1_g32_dp4a_ws_f32",
    "ck_nvfp4_moe_m1_g32_dp4a_ws_bf16",
)


def _get_nvfp4_moe_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    dev_idx = resolve_cuda_device_index(device)
    return get_nvrtc_module(
        _NVFP4_MOE_MODULE_KEY,
        src=NVFP4_MOE_NVRTC_SRC,
        kernel_names=NVFP4_MOE_KERNEL_NAMES,
        prog_name="nvfp4_moe_grouped_dp4a_ws.cu",
        device=dev_idx,
    )


@dataclass
class Nvfp4MoeWorkspace:
    """Pre-allocated CUDA-Graph-safe workspace for single-tier NVFP4-E2M1 MoE layers."""

    x_i8x4: torch.Tensor
    x_scale: torch.Tensor
    gate_up_out: torch.Tensor
    act_i8x4: torch.Tensor
    act_scale: torch.Tensor
    down_out: torch.Tensor

    def slice_rows(self, num_in_rows: int, num_out_rows: int | None = None) -> dict[str, torch.Tensor]:
        """Return contiguous row-sliced views without allocating device memory."""
        n_in = int(num_in_rows)
        n_out = n_in if num_out_rows is None else int(num_out_rows)
        if n_in < 0 or n_in > int(self.x_i8x4.shape[0]):
            raise ValueError(f"num_in_rows={n_in} exceeds workspace capacity {int(self.x_i8x4.shape[0])}")
        if n_out < 0 or n_out > int(self.gate_up_out.shape[0]):
            raise ValueError(f"num_out_rows={n_out} exceeds workspace capacity {int(self.gate_up_out.shape[0])}")
        return {
            "x_i8x4": self.x_i8x4[:n_in],
            "x_scale": self.x_scale[:n_in],
            "gate_up_out": self.gate_up_out[:n_out],
            "act_i8x4": self.act_i8x4[:n_out],
            "act_scale": self.act_scale[:n_out],
            "down_out": self.down_out[:n_out],
        }


def allocate_nvfp4_moe_workspace(
    max_rows: int,
    hidden_dim: int,
    inter_dim: int,
    *,
    device: torch.device | str = "cuda",
    out_dtype: torch.dtype = torch.bfloat16,
    gate_up_dtype: torch.dtype | None = None,
) -> Nvfp4MoeWorkspace:
    """Allocate reusable buffers for an NVFP4-E2M1 MoE gate_up -> SwiGLU -> down pipeline."""
    if max_rows < 0:
        raise ValueError(f"max_rows must be >= 0, got {max_rows}")
    if hidden_dim <= 0 or (hidden_dim % 128) != 0:
        raise ValueError(f"hidden_dim must be a positive multiple of 128, got {hidden_dim}")
    if inter_dim <= 0 or (inter_dim % 128) != 0:
        raise ValueError(f"inter_dim must be a positive multiple of 128, got {inter_dim}")
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Unsupported out_dtype={out_dtype}; expected float32 or bfloat16")
    gu_dtype = out_dtype if gate_up_dtype is None else gate_up_dtype
    if gu_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Unsupported gate_up_dtype={gu_dtype}; expected float32 or bfloat16")

    dev = torch.device(device)
    return Nvfp4MoeWorkspace(
        x_i8x4=torch.empty((max_rows, hidden_dim // 4), dtype=torch.int32, device=dev),
        x_scale=torch.empty((max_rows, hidden_dim // 128), dtype=torch.float32, device=dev),
        gate_up_out=torch.empty((max_rows, 2 * inter_dim), dtype=gu_dtype, device=dev),
        act_i8x4=torch.empty((max_rows, inter_dim // 4), dtype=torch.int32, device=dev),
        act_scale=torch.empty((max_rows, inter_dim // 128), dtype=torch.float32, device=dev),
        down_out=torch.empty((max_rows, hidden_dim), dtype=out_dtype, device=dev),
    )


def _dequant_nvfp4_ref(
    w4_qdata: torch.Tensor,
    w4_block_scale: torch.Tensor,
    w4_global_scale: torch.Tensor,
) -> torch.Tensor:
    """Exact reference dequantization of packed NVFP4 E2M1 [E, N, K/2] uint8 -> [E, N, K] float32."""
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=w4_qdata.device)
    lo = w4_qdata & 0x0F
    hi = (w4_qdata >> 4) & 0x0F
    nibs = torch.stack([lo, hi], dim=-1).reshape(w4_qdata.shape[0], w4_qdata.shape[1], -1)
    mag = lut[(nibs & 0x07).long()]
    sgn = torch.where((nibs & 0x08) != 0, -1.0, 1.0)
    vals = (mag * sgn).reshape(w4_qdata.shape[0], w4_qdata.shape[1], -1, 16)
    bs_fp8 = w4_block_scale.view(torch.float8_e4m3fn) if w4_block_scale.dtype == torch.uint8 else w4_block_scale
    return (vals * bs_fp8.float().unsqueeze(-1) * w4_global_scale.float()[:, None, None, None]).reshape(
        w4_qdata.shape[0], w4_qdata.shape[1], -1
    )


def convert_comfy_nvfp4_to_linear(
    qdata: torch.Tensor | Sequence[torch.Tensor],
    block_scales: torch.Tensor | Sequence[torch.Tensor],
    per_tensor_scale: torch.Tensor | Sequence[torch.Tensor],
    *,
    hi_first: bool = True,
    blocked_scales: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert ComfyUI NVFP4 weights to linear low-nibble-first NVFP4 layout.

    Returns ``(w4_qdata [E, N, K//2] uint8, w4_block_scale [E, N, K//16] float8_e4m3fn,
    w4_global_scale [E] float32)``.
    """
    if isinstance(qdata, Sequence) and not isinstance(qdata, torch.Tensor):
        if not isinstance(block_scales, Sequence) or isinstance(block_scales, torch.Tensor):
            raise ValueError("When qdata is a sequence, block_scales must also be a sequence")
        if len(qdata) != len(block_scales):
            raise ValueError(f"Mismatched expert counts: qdata={len(qdata)} vs block_scales={len(block_scales)}")
        if len(qdata) == 0:
            raise ValueError("Expected at least one expert tensor")
        if isinstance(per_tensor_scale, Sequence) and not isinstance(per_tensor_scale, torch.Tensor):
            if len(per_tensor_scale) != len(qdata):
                raise ValueError(
                    f"Mismatched per_tensor_scale count: {len(per_tensor_scale)} vs {len(qdata)}"
                )
            gs_list = [s.reshape(()).to(torch.float32) for s in per_tensor_scale]
        else:
            gs_t = per_tensor_scale.to(torch.float32).reshape(-1)
            if gs_t.numel() == 1:
                gs_list = [gs_t.reshape(()) for _ in range(len(qdata))]
            elif gs_t.numel() == len(qdata):
                gs_list = [gs_t[i].reshape(()) for i in range(len(qdata))]
            else:
                raise ValueError(f"Incompatible per_tensor_scale shape {tuple(per_tensor_scale.shape)}")
        out_q, out_bs, out_gs = [], [], []
        for q_i, bs_i, gs_i in zip(qdata, block_scales, gs_list, strict=True):
            cq, cbs, cgs = convert_comfy_nvfp4_to_linear(
                q_i, bs_i, gs_i, hi_first=hi_first, blocked_scales=blocked_scales
            )
            out_q.append(cq[0])
            out_bs.append(cbs[0])
            out_gs.append(cgs[0])
        return (
            torch.stack(out_q, dim=0).contiguous(),
            torch.stack(out_bs, dim=0).contiguous(),
            torch.stack(out_gs, dim=0).contiguous(),
        )

    assert isinstance(qdata, torch.Tensor)
    assert isinstance(block_scales, torch.Tensor)
    assert isinstance(per_tensor_scale, torch.Tensor)
    if qdata.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 qdata, got {qdata.dtype}")
    if block_scales.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError(f"Expected float8_e4m3fn or uint8 block_scales, got {block_scales.dtype}")
    if qdata.ndim == 2:
        q_3d = qdata.unsqueeze(0)
        bs_3d = block_scales.unsqueeze(0)
    elif qdata.ndim == 3:
        q_3d = qdata
        bs_3d = block_scales
    else:
        raise ValueError(f"Expected 2D [N, K/2] or 3D [E, N, K/2] qdata, got {tuple(qdata.shape)}")

    e_num, n, k_half = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    k = k_half * 2
    if k % 16 != 0:
        raise ValueError(f"Expected K divisible by 16 for NVFP4 block scales, got K={k}")
    if int(bs_3d.shape[0]) != e_num:
        raise ValueError(f"Expert count mismatch: qdata E={e_num} vs block_scales E={int(bs_3d.shape[0])}")

    q_out = swap_nibbles(q_3d).contiguous() if hi_first else q_3d.contiguous()
    bs_fp8 = bs_3d.view(torch.float8_e4m3fn) if bs_3d.dtype == torch.uint8 else bs_3d
    num_k_blocks = k // 16
    if blocked_scales:
        bs_list = [from_blocked(bs_fp8[e], num_rows=n, num_cols=num_k_blocks) for e in range(e_num)]
        bs_out = torch.stack(bs_list, dim=0).contiguous()
    else:
        if tuple(bs_fp8.shape) != (e_num, n, num_k_blocks):
            raise ValueError(
                f"Expected linear block_scales {(e_num, n, num_k_blocks)}, got {tuple(bs_fp8.shape)}"
            )
        bs_out = bs_fp8.contiguous()

    gs_flat = per_tensor_scale.to(device=q_out.device, dtype=torch.float32).reshape(-1)
    if gs_flat.numel() == 1:
        gs_out = gs_flat.expand(e_num).contiguous()
    elif gs_flat.numel() == e_num:
        gs_out = gs_flat.contiguous()
    else:
        raise ValueError(
            f"Expected per_tensor_scale with 1 or {e_num} elements, got {tuple(per_tensor_scale.shape)}"
        )

    return q_out, bs_out, gs_out


def convert_linear_to_comfy_nvfp4(
    w4_qdata: torch.Tensor,
    w4_block_scale: torch.Tensor,
    w4_global_scale: torch.Tensor,
    *,
    hi_first: bool = True,
    blocked_scales: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert linear low-nibble-first NVFP4 weights back to ComfyUI NVFP4 layout."""
    if w4_qdata.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 w4_qdata, got {w4_qdata.dtype}")
    if w4_block_scale.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError(f"Expected float8_e4m3fn or uint8 w4_block_scale, got {w4_block_scale.dtype}")
    squeeze_2d = w4_qdata.ndim == 2
    if squeeze_2d:
        q_3d = w4_qdata.unsqueeze(0)
        bs_3d = w4_block_scale.unsqueeze(0)
    elif w4_qdata.ndim == 3:
        q_3d = w4_qdata
        bs_3d = w4_block_scale
    else:
        raise ValueError(f"Expected 2D or 3D w4_qdata, got {tuple(w4_qdata.shape)}")

    e_num, n, k_half = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    k = k_half * 2
    if k % 16 != 0:
        raise ValueError(f"Expected K divisible by 16, got K={k}")
    num_k_blocks = k // 16
    if tuple(bs_3d.shape) != (e_num, n, num_k_blocks):
        raise ValueError(
            f"Expected linear w4_block_scale {(e_num, n, num_k_blocks)}, got {tuple(bs_3d.shape)}"
        )

    q_out = swap_nibbles(q_3d).contiguous() if hi_first else q_3d.contiguous()
    bs_fp8 = bs_3d.view(torch.float8_e4m3fn) if bs_3d.dtype == torch.uint8 else bs_3d
    if blocked_scales:
        bs_out = torch.stack([to_blocked(bs_fp8[e], flatten=False) for e in range(e_num)], dim=0).contiguous()
    else:
        bs_out = bs_fp8.contiguous()

    gs_flat = w4_global_scale.to(device=q_out.device, dtype=torch.float32).reshape(-1)
    if gs_flat.numel() == 1:
        gs_out = gs_flat.expand(e_num).contiguous()
    elif gs_flat.numel() == e_num:
        gs_out = gs_flat.contiguous()
    else:
        raise ValueError(f"Expected w4_global_scale with 1 or {e_num} elements, got {tuple(w4_global_scale.shape)}")

    if squeeze_2d:
        return q_out[0], bs_out[0], gs_out[0]
    return q_out, bs_out, gs_out


def _quant_k128_cpu_core(
    xf: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = int(xf.shape[0]), int(xf.shape[1])
    n_g128 = k // 128
    if m == 0:
        q_empty = out_i8x4 if out_i8x4 is not None else torch.empty((0, k // 4), dtype=torch.int32, device=xf.device)
        s_empty = out_scale if out_scale is not None else torch.empty((0, n_g128), dtype=torch.float32, device=xf.device)
        return q_empty, s_empty

    xg = xf.reshape(m, n_g128, 128)
    has_nan = torch.isnan(xg).any(dim=-1)
    xg_no_nan = torch.where(torch.isnan(xg), torch.zeros_like(xg), xg)
    am = xg_no_nan.abs().amax(dim=-1)
    has_inf = torch.isinf(am) & ~has_nan
    finite_pos = (~has_nan) & (~has_inf) & (am > 0.0)

    sc = torch.zeros_like(am)
    sc = torch.where(finite_pos, am * (1.0 / 127.0), sc)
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
    if out_scale is not None:
        out_scale.copy_(sc_c)
        sc_c = out_scale
    return q_i32, sc_c


def _validate_k128_quant_outputs(
    inp: torch.Tensor,
    m: int,
    k: int,
    out_i8x4: torch.Tensor | None,
    out_scale: torch.Tensor | None,
) -> None:
    if out_i8x4 is not None and (
        out_i8x4.shape != (m, k // 4) or out_i8x4.dtype != torch.int32 or not out_i8x4.is_contiguous()
    ):
        raise ValueError(f"out_i8x4 must be contiguous int32 {(m, k // 4)}, got {tuple(out_i8x4.shape)} {out_i8x4.dtype}")
    if out_scale is not None and (
        out_scale.shape != (m, k // 128) or out_scale.dtype != torch.float32 or not out_scale.is_contiguous()
    ):
        raise ValueError(
            f"out_scale must be contiguous float32 {(m, k // 128)}, got {tuple(out_scale.shape)} {out_scale.dtype}"
        )
    if _tensors_overlap(out_i8x4, out_scale):
        raise ValueError("out_i8x4 and out_scale must not alias overlapping storage")
    if _tensors_overlap(inp, out_i8x4) or _tensors_overlap(inp, out_scale):
        raise ValueError("quantization outputs must not alias input storage")


def quant_act_k128_i8_cpu(
    x: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference for per-k128 symmetric INT8 activation quantizer."""
    _ = stream_ptr
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x [M, K], got {tuple(x.shape)}")
    if x.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported x.dtype={x.dtype}; expected float16, bfloat16, or float32")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or (k % 128) != 0:
        raise ValueError(f"Expected K to be a positive multiple of 128, got K={k}")
    _validate_k128_quant_outputs(x, m, k, out_i8x4, out_scale)
    return _quant_k128_cpu_core(x.float(), out_i8x4=out_i8x4, out_scale=out_scale)


def quant_act_k128_i8_cuda(
    x: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-k128 symmetric INT8 activation quantizer (CUDA NVRTC, 0 B spills)."""
    dev = assert_same_cuda_device(x, out_i8x4, out_scale)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x [M, K], got {tuple(x.shape)}")
    if x.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported x.dtype={x.dtype}; expected float16, bfloat16, or float32")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or (k % 128) != 0:
        raise ValueError(f"Expected K to be a positive multiple of 128, got K={k}")
    _validate_k128_quant_outputs(x, m, k, out_i8x4, out_scale)

    with _cuda_stream_scope(dev, stream_ptr, x, out_i8x4, out_scale) as eff_stream:
        if out_i8x4 is None:
            out_i8x4 = torch.empty((m, k // 4), dtype=torch.int32, device=dev)
        if out_scale is None:
            out_scale = torch.empty((m, k // 128), dtype=torch.float32, device=dev)
        if m == 0:
            return out_i8x4, out_scale

        x_c = _aligned_contiguous(x, 16)
        rt = _get_nvfp4_moe_runtime(dev)
        rt.launch(
            "ck_nvfp4_quant_act_k128_i8",
            (_i32(m * (k // 128), "grid_x"), 1, 1),
            (32, 1, 1),
            [
                ctypes.c_uint64(x_c.data_ptr()),
                ctypes.c_uint64(out_i8x4.data_ptr()),
                ctypes.c_uint64(out_scale.data_ptr()),
                ctypes.c_int32(_i32(m, "M")),
                ctypes.c_int32(_i32(k, "K")),
                ctypes.c_int32(_DTYPE_TO_MODE[x_c.dtype]),
            ],
            stream_ptr=eff_stream,
        )
    return out_i8x4, out_scale


def swiglu_quant_k128_grouped_i8_cpu(
    gate_up: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference for fused SwiGLU -> per-k128 symmetric INT8 quantizer."""
    _ = stream_ptr
    if gate_up.ndim != 2:
        raise ValueError(f"Expected 2D gate_up [M, 2*K], got {tuple(gate_up.shape)}")
    if gate_up.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported gate_up.dtype={gate_up.dtype}; expected float16, bfloat16, or float32")
    m, k2 = int(gate_up.shape[0]), int(gate_up.shape[1])
    if k2 <= 0 or (k2 % 256) != 0:
        raise ValueError(f"Expected 2*K to be a positive multiple of 256 (K%128==0), got 2*K={k2}")
    k = k2 // 2
    _validate_k128_quant_outputs(gate_up, m, k, out_i8x4, out_scale)
    if m == 0:
        return _quant_k128_cpu_core(
            torch.empty((0, k), dtype=torch.float32, device=gate_up.device),
            out_i8x4=out_i8x4,
            out_scale=out_scale,
        )
    gf, uf = gate_up.float().chunk(2, dim=-1)
    y = torch.nn.functional.silu(gf) * uf
    return _quant_k128_cpu_core(y, out_i8x4=out_i8x4, out_scale=out_scale)


def swiglu_quant_k128_grouped_i8_cuda(
    gate_up: torch.Tensor,
    *,
    out_i8x4: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused SwiGLU -> per-k128 symmetric INT8 quantizer (CUDA NVRTC, 0 B spills)."""
    dev = assert_same_cuda_device(gate_up, out_i8x4, out_scale)
    if gate_up.ndim != 2:
        raise ValueError(f"Expected 2D gate_up [M, 2*K], got {tuple(gate_up.shape)}")
    if gate_up.dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported gate_up.dtype={gate_up.dtype}; expected float16, bfloat16, or float32")
    m, k2 = int(gate_up.shape[0]), int(gate_up.shape[1])
    if k2 <= 0 or (k2 % 256) != 0:
        raise ValueError(f"Expected 2*K to be a positive multiple of 256 (K%128==0), got 2*K={k2}")
    k = k2 // 2
    _validate_k128_quant_outputs(gate_up, m, k, out_i8x4, out_scale)

    with _cuda_stream_scope(dev, stream_ptr, gate_up, out_i8x4, out_scale) as eff_stream:
        if out_i8x4 is None:
            out_i8x4 = torch.empty((m, k // 4), dtype=torch.int32, device=dev)
        if out_scale is None:
            out_scale = torch.empty((m, k // 128), dtype=torch.float32, device=dev)
        if m == 0:
            return out_i8x4, out_scale

        gu_c = _aligned_contiguous(gate_up, 16)
        rt = _get_nvfp4_moe_runtime(dev)
        rt.launch(
            "ck_nvfp4_swiglu_quant_k128_i8",
            (_i32(m * (k // 128), "grid_x"), 1, 1),
            (32, 1, 1),
            [
                ctypes.c_uint64(gu_c.data_ptr()),
                ctypes.c_uint64(out_i8x4.data_ptr()),
                ctypes.c_uint64(out_scale.data_ptr()),
                ctypes.c_int32(_i32(m, "M")),
                ctypes.c_int32(_i32(k, "K")),
                ctypes.c_int32(_DTYPE_TO_MODE[gu_c.dtype]),
            ],
            stream_ptr=eff_stream,
        )
    return out_i8x4, out_scale


def _validate_nvfp4_moe_args(
    x_i8x4: torch.Tensor,
    x_scale: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_block_scale: torch.Tensor,
    w4_global_scale: torch.Tensor,
    expert_ids: torch.Tensor | None,
    out: torch.Tensor | None,
    expert_offsets: torch.Tensor | None,
    out_dtype: torch.dtype | None,
) -> tuple[int, int, int, int, int, int, bool, torch.dtype]:
    if x_i8x4.ndim != 2 or x_i8x4.dtype != torch.int32:
        raise ValueError(f"Expected 2D int32 x_i8x4 [M, K//4], got {tuple(x_i8x4.shape)} {x_i8x4.dtype}")
    t_x, k4 = int(x_i8x4.shape[0]), int(x_i8x4.shape[1])
    k = k4 * 4
    if k <= 0 or (k % 128) != 0:
        raise ValueError(f"Expected K to be a positive multiple of 128, got K={k}")
    if x_scale.shape not in ((t_x, k // 128), (t_x, k // 32)) or x_scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(
            f"Expected floating x_scale {(t_x, k // 128)} or {(t_x, k // 32)}, got {tuple(x_scale.shape)} {x_scale.dtype}"
        )

    if w4_qdata.ndim != 3 or w4_qdata.dtype != torch.uint8:
        raise ValueError(
            f"Expected 3D uint8 w4_qdata [E, N, K//2], got {tuple(w4_qdata.shape)} {w4_qdata.dtype}"
        )
    e_slab, n, k_half = int(w4_qdata.shape[0]), int(w4_qdata.shape[1]), int(w4_qdata.shape[2])
    if k_half != k // 2:
        raise ValueError(f"w4_qdata K//2={k_half} does not match x_i8x4 K//2={k // 2}")
    if n < 0 or (n % 8) != 0:
        raise ValueError(f"Expected N divisible by 8, got N={n}")
    if w4_block_scale.shape != (e_slab, n, k // 16) or w4_block_scale.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError(
            f"Expected float8_e4m3fn/uint8 w4_block_scale {(e_slab, n, k // 16)}, "
            f"got {tuple(w4_block_scale.shape)} {w4_block_scale.dtype}"
        )
    if w4_global_scale.shape != (e_slab,) or w4_global_scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(
            f"Expected 1D floating w4_global_scale {(e_slab,)}, "
            f"got {tuple(w4_global_scale.shape)} {w4_global_scale.dtype}"
        )

    if expert_offsets is not None:
        if expert_offsets.ndim != 1 or expert_offsets.dtype != torch.int32 or int(expert_offsets.shape[0]) < 1:
            raise ValueError(
                f"Expected 1D int32 expert_offsets [E_active + 1], "
                f"got {tuple(expert_offsets.shape)} {expert_offsets.dtype}"
            )
        e_active = int(expert_offsets.shape[0]) - 1
        if expert_ids is not None and (
            expert_ids.ndim != 1 or int(expert_ids.shape[0]) != e_active or expert_ids.dtype != torch.int32
        ):
            raise ValueError(
                f"Expected 1D int32 expert_ids ({e_active},), "
                f"got {tuple(expert_ids.shape)} {expert_ids.dtype}"
            )
        t_out = t_x
        x_broadcast = False
    else:
        if expert_ids is None:
            e_active = t_x
        else:
            if expert_ids.ndim != 1 or expert_ids.dtype != torch.int32:
                raise ValueError(
                    f"Expected 1D int32 expert_ids [E_active], got {tuple(expert_ids.shape)} {expert_ids.dtype}"
                )
            e_active = int(expert_ids.shape[0])
        if e_active == 0:
            t_out = 0
            x_broadcast = False
        elif t_x == e_active:
            t_out = e_active
            x_broadcast = False
        elif t_x == 1:
            t_out = e_active
            x_broadcast = True
        else:
            raise ValueError(
                f"Without expert_offsets, x_i8x4 rows M={t_x} must equal 1 (single-token broadcast) "
                f"or len(expert_ids)={e_active}"
            )

    if expert_ids is None and e_active > e_slab:
        raise ValueError(f"Implicit expert_ids requires E_slab={e_slab} >= E_active={e_active}")

    eff_dtype = out.dtype if out is not None else (torch.float32 if out_dtype is None else out_dtype)
    if eff_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Unsupported out_dtype={eff_dtype}; expected float32 or bfloat16")
    if out is not None:
        if out.shape != (t_out, n) or not out.is_contiguous():
            raise ValueError(f"out must be contiguous {(t_out, n)}, got {tuple(out.shape)}")
        if (
            _tensors_overlap(out, x_i8x4)
            or _tensors_overlap(out, x_scale)
            or _tensors_overlap(out, w4_qdata)
            or _tensors_overlap(out, w4_block_scale)
            or _tensors_overlap(out, w4_global_scale)
        ):
            raise ValueError("out must not alias any input tensor storage")

    return e_active, n, k, t_x, t_out, e_slab, x_broadcast, eff_dtype


def interleave_nvfp4_64b_(qdata: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Opt-in load-time transpose of each 64 B from [8 blocks, 4 lanes] to [4, 8].

    Mutates only packed weights. Keep scales linear and pass interleaved=True to
    both projections using this layout. Undo before using a linear-only reader.
    """
    if (
        qdata.ndim != 3 or qdata.dtype != torch.uint8 or not qdata.is_contiguous()
        or qdata.shape[-1] % 64 or qdata.data_ptr() % 16
    ):
        raise ValueError("Expected contiguous, 16-byte aligned uint8 [E, N, K/2] with K divisible by 128")
    if not qdata.numel():
        return qdata
    if qdata.is_cuda:
        chunks = qdata.numel() // 64
        _get_nvfp4_moe_runtime(qdata.device).launch(
            "ck_nvfp4_interleave_64b",
            (min(4096, (chunks + 7) // 8), 1, 1),
            (256, 1, 1),
            [ctypes.c_uint64(qdata.data_ptr()), ctypes.c_int64(chunks), ctypes.c_int32(inverse)],
            stream_ptr=torch.cuda.current_stream(qdata.device).cuda_stream,
        )
    else:
        rows, cols = (4, 8) if inverse else (8, 4)
        for chunk in qdata.view(-1, rows, cols, 2).split(4096):
            chunk.copy_(chunk.transpose(1, 2).contiguous().view_as(chunk))
    return qdata


def _check_mma_min_rows(mma_min_rows: int) -> int:
    if not isinstance(mma_min_rows, int) or mma_min_rows < 2:
        raise ValueError("mma_min_rows must be an integer >= 2")
    return _i32(mma_min_rows, "mma_min_rows")


def plan_moe_expert_occupancy(
    expert_offsets: torch.Tensor, mma_min_rows: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fixed-size DP4A and MMA masks for CSR slots, excluding empty slots.

    The CUDA kernel fuses these predicates with its offset loads to avoid an
    extra launch and temporary masks on each projection.
    """
    if expert_offsets.ndim != 1 or expert_offsets.dtype != torch.int32 or expert_offsets.numel() == 0:
        raise ValueError("Expected a nonempty 1D int32 expert_offsets tensor")
    rows = expert_offsets[1:] - expert_offsets[:-1]
    mma = rows >= _check_mma_min_rows(mma_min_rows)
    return (rows > 0) & ~mma, mma


def _grouped_int8_ref(x, xs, q, bs, gs, mma):
    """Integer dot products per block, with the factor of two from E2M1 decoding."""
    n = q.shape[0]
    codes = torch.stack((q & 15, q >> 4), dim=-1).reshape(n, -1, 16)
    lut = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.int32)
    w = lut[codes.long()]
    a = x.reshape(x.shape[0], -1, 16).int()
    if mma:
        # Match the two diagonal K16 fragments in each K32 MMA.
        pairs = w.reshape(n, -1, 2, 16)
        diagonal = torch.zeros(n, pairs.shape[1], 2, 32, dtype=torch.int32)
        diagonal[:, :, 0, :16] = pairs[:, :, 0]
        diagonal[:, :, 1, 16:] = pairs[:, :, 1]
        lhs = diagonal.transpose(0, 1).flatten(1, 2)
        rhs = a.reshape(a.shape[0], -1, 32).permute(1, 2, 0)
        dots = torch.bmm(lhs, rhs).permute(2, 1, 0).reshape(a.shape[0], n, 2, -1).transpose(2, 3).flatten(2)
    else:
        dots = torch.stack([(w * row).view(n, -1, 4, 4).sum(-1).sum(-1) for row in a])
    scales = xs.float().repeat_interleave(w.size(1) // xs.size(1), dim=1) * (gs.float() * 0.5)
    return (dots.float() * (bs.view(torch.float8_e4m3fn).float() * scales[:, None])).sum(-1)


def nvfp4_moe_grouped_dp4a_ws_cpu(
    x_i8x4: torch.Tensor,
    x_scale: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_block_scale: torch.Tensor,
    w4_global_scale: torch.Tensor,
    expert_ids: torch.Tensor | None,
    out: torch.Tensor | None = None,
    *,
    expert_offsets: torch.Tensor | None = None,
    mma_min_rows: int | None = None,
    interleaved: bool = False,
    out_dtype: torch.dtype | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference matching ``nvfp4_moe_grouped_dp4a_ws_cuda``."""
    _ = stream_ptr
    e_active, n, k, t_x, t_out, e_slab, x_broadcast, eff_dtype = _validate_nvfp4_moe_args(
        x_i8x4, x_scale, w4_qdata, w4_block_scale, w4_global_scale, expert_ids, out, expert_offsets, out_dtype
    )
    y_f32 = torch.zeros((t_out, n), dtype=torch.float32, device=x_i8x4.device)
    if e_active == 0 or t_out == 0 or n == 0:
        if out is not None:
            out.zero_()
            return out
        return y_f32.to(eff_dtype)

    xq = x_i8x4.contiguous().view(torch.int8).reshape(t_x, x_scale.shape[1], -1)
    if interleaved:
        w4_qdata = interleave_nvfp4_64b_(w4_qdata.contiguous().clone(), inverse=True)
    use_mma = None
    if expert_offsets is not None and mma_min_rows is not None:
        _, use_mma = plan_moe_expert_occupancy(expert_offsets, mma_min_rows)
    else:
        x_deq = (xq * x_scale.float().unsqueeze(-1)).reshape(t_x, k)
        w4_f = _dequant_nvfp4_ref(w4_qdata, w4_block_scale, w4_global_scale)
    ids = expert_ids.tolist() if expert_ids is not None else None

    if expert_offsets is not None:
        offs = expert_offsets.tolist()
        for e in range(e_active):
            off0, off1 = int(offs[e]), int(offs[e + 1])
            if off0 < 0 or off1 < off0 or off1 > t_x:
                raise ValueError(f"expert_offsets[{e}:{e + 2}]=({off0}, {off1}) out of bounds for M={t_x}")
            if off1 == off0:
                continue
            wid = int(ids[e]) if ids is not None else e
            if wid < 0 or wid >= e_slab:
                raise ValueError(f"expert_id={wid} out of range [0, {e_slab})")
            if use_mma is None:
                y_f32[off0:off1] = x_deq[off0:off1] @ w4_f[wid].t()
            else:
                y_f32[off0:off1] = _grouped_int8_ref(
                    xq[off0:off1], x_scale[off0:off1], w4_qdata[wid], w4_block_scale[wid],
                    w4_global_scale[wid], use_mma[e],
                )
    else:
        for e in range(e_active):
            wid = int(ids[e]) if ids is not None else e
            if wid < 0 or wid >= e_slab:
                raise ValueError(f"expert_id={wid} out of range [0, {e_slab})")
            x_row = x_deq[0:1] if x_broadcast else x_deq[e : e + 1]
            y_f32[e : e + 1] = x_row @ w4_f[wid].t()

    y_cast = y_f32.to(eff_dtype)
    if out is not None:
        out.copy_(y_cast)
        return out
    return y_cast


def nvfp4_moe_grouped_dp4a_ws_cuda(
    x_i8x4: torch.Tensor,
    x_scale: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_block_scale: torch.Tensor,
    w4_global_scale: torch.Tensor,
    expert_ids: torch.Tensor | None,
    out: torch.Tensor | None = None,
    *,
    expert_offsets: torch.Tensor | None = None,
    mma_min_rows: int | None = None,
    interleaved: bool = False,
    out_dtype: torch.dtype | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Single-tier grouped NVFP4-E2M1 weight-stationary DP4A MoE GEMM/GEMV (CUDA NVRTC).

    Tensor contract:
      - ``x_i8x4``: ``[M, K // 4]`` ``int32`` packed symmetric INT8 activations
      - ``x_scale``: ``[M, K // group_size]`` FP32 dequantization scales (group size 32 or 128)
      - ``w4_qdata``: ``[E, N, K // 2]`` ``uint8`` packed NVFP4-E2M1 nibbles (low-nibble-first)
      - ``w4_block_scale``: ``[E, N, K // 16]`` ``float8_e4m3fn`` (or ``uint8`` view)
      - ``w4_global_scale``: ``[E]`` ``float32`` per-expert global scale
      - ``expert_ids``: ``[E_active]`` ``int32`` active expert indices in ``[0, E)`` (or ``None``)
      - ``out``: optional pre-allocated contiguous ``[M_out, N]`` ``float32`` / ``bfloat16`` buffer
      - ``mma_min_rows``: minimum CSR occupancy for INT8 MMA (None keeps DP4A)
      - ``interleaved``: weights were repacked using ``interleave_nvfp4_64b_``
      - ``expert_offsets``: optional ``[E_active + 1]`` ``int32`` CSR offsets for grouped ``M > 1`` prefill
    """
    dev = assert_same_cuda_device(
        x_i8x4, x_scale, w4_qdata, w4_block_scale, w4_global_scale, expert_ids, out, expert_offsets
    )
    e_active, n, k, t_x, t_out, e_slab, x_broadcast, eff_dtype = _validate_nvfp4_moe_args(
        x_i8x4, x_scale, w4_qdata, w4_block_scale, w4_global_scale, expert_ids, out, expert_offsets, out_dtype
    )

    with _cuda_stream_scope(
        dev,
        stream_ptr,
        x_i8x4,
        x_scale,
        w4_qdata,
        w4_block_scale,
        w4_global_scale,
        expert_ids,
        out,
        expert_offsets,
    ) as eff_stream:
        if out is None:
            out = torch.zeros((t_out, n), dtype=eff_dtype, device=dev)
        if e_active == 0 or t_out == 0 or n == 0:
            return out

        x_i8x4_c = _aligned_contiguous(x_i8x4, 16)
        x_sc_c = _aligned_contiguous(x_scale, 4, torch.float32)
        eoff_c = _aligned_contiguous(expert_offsets, 4) if expert_offsets is not None else None
        eids_c = _aligned_contiguous(expert_ids, 4) if expert_ids is not None else None
        w4_q_c = _aligned_contiguous(w4_qdata, 16)
        w4_bs_c = _aligned_contiguous(w4_block_scale, 4)
        w4_gs_c = _aligned_contiguous(w4_global_scale, 4, torch.float32)

        # Each DP4A tile covers 32 channels. Four adjacent tiles share a K128 scale.
        scale_shift = 0 if x_scale.shape[1] == k // 32 else 2
        rt = _get_nvfp4_moe_runtime(dev)
        if eoff_c is None and not interleaved:
            blk_x = 128
            if k <= 512:
                rows_per_cta = (blk_x // 32) * 2
                grid_x = e_active * (n // rows_per_cta)
                kname = (
                    "ck_nvfp4_moe_m1_k512_dp4a_ws_bf16"
                    if eff_dtype == torch.bfloat16
                    else "ck_nvfp4_moe_m1_k512_dp4a_ws_f32"
                )
            else:
                rows_per_cta = blk_x // 32
                grid_x = e_active * (n // rows_per_cta)
                kname = (
                    "ck_nvfp4_moe_m1_dp4a_ws_bf16"
                    if eff_dtype == torch.bfloat16
                    else "ck_nvfp4_moe_m1_dp4a_ws_f32"
                )
            if scale_shift == 0:
                kname = kname.replace("_dp4a_ws_", "_g32_dp4a_ws_")
            rt.launch(
                kname,
                (_i32(grid_x, "grid_x"), 1, 1),
                (blk_x, 1, 1),
                [
                    ctypes.c_uint64(x_i8x4_c.data_ptr()),
                    ctypes.c_uint64(x_sc_c.data_ptr()),
                    ctypes.c_uint64(eids_c.data_ptr() if eids_c is not None else 0),
                    ctypes.c_uint64(w4_q_c.data_ptr()),
                    ctypes.c_uint64(w4_bs_c.data_ptr()),
                    ctypes.c_uint64(w4_gs_c.data_ptr()),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_int32(_i32(e_active, "E_active")),
                    ctypes.c_int32(_i32(n, "N")),
                    ctypes.c_int32(_i32(k, "K")),
                    ctypes.c_int32(_i32(t_x, "T_x")),
                    ctypes.c_int32(_i32(t_out, "T_out")),
                    ctypes.c_int32(_i32(e_slab, "E_slab")),
                    ctypes.c_int32(1 if x_broadcast else 0),
                ],
                stream_ptr=eff_stream,
            )
        else:
            threshold = 0 if mma_min_rows is None else _check_mma_min_rows(mma_min_rows)
            grid_x = e_active * (n // 8)
            kname = (
                "ck_nvfp4_moe_grouped_dp4a_ws_bf16"
                if eff_dtype == torch.bfloat16
                else "ck_nvfp4_moe_grouped_dp4a_ws_f32"
            )
            rt.launch(
                kname,
                (_i32(grid_x, "grid_x"), 1, 1),
                (128, 1, 1),
                [
                    ctypes.c_uint64(x_i8x4_c.data_ptr()),
                    ctypes.c_uint64(x_sc_c.data_ptr()),
                    ctypes.c_uint64(eoff_c.data_ptr() if eoff_c is not None else 0),
                    ctypes.c_uint64(eids_c.data_ptr() if eids_c is not None else 0),
                    ctypes.c_uint64(w4_q_c.data_ptr()),
                    ctypes.c_uint64(w4_bs_c.data_ptr()),
                    ctypes.c_uint64(w4_gs_c.data_ptr()),
                    ctypes.c_uint64(out.data_ptr()),
                    ctypes.c_int32(_i32(e_active, "E_active")),
                    ctypes.c_int32(_i32(n, "N")),
                    ctypes.c_int32(_i32(k, "K")),
                    ctypes.c_int32(_i32(t_x, "T_x")),
                    ctypes.c_int32(_i32(t_out, "T_out")),
                    ctypes.c_int32(_i32(e_slab, "E_slab")),
                    ctypes.c_int32(1 if x_broadcast else 0),
                    ctypes.c_int32(scale_shift),
                    ctypes.c_int32(threshold),
                    ctypes.c_int32(interleaved),
                ],
                stream_ptr=eff_stream,
            )
    return out


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

_QUANT_K128_PARAMS = {
    "x": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
}

register_nvrtc_op(
    "quant_act_k128_i8",
    cuda_fn=quant_act_k128_i8_cuda,
    cpu_fn=quant_act_k128_i8_cpu,
    cuda_constraints=FunctionConstraints(params=_QUANT_K128_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_QUANT_K128_PARAMS, default_devices={"cpu"}),
)

_SWIGLU_K128_PARAMS = {
    "gate_up": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}), shape_rules=()),
}

register_nvrtc_op(
    "swiglu_quant_k128_grouped_i8",
    cuda_fn=swiglu_quant_k128_grouped_i8_cuda,
    cpu_fn=swiglu_quant_k128_grouped_i8_cpu,
    cuda_constraints=FunctionConstraints(params=_SWIGLU_K128_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_SWIGLU_K128_PARAMS, default_devices={"cpu"}),
)

_NVFP4_MOE_PARAMS = {
    "x_i8x4": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "x_scale": ParamConstraint(dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}), shape_rules=()),
    "w4_qdata": ParamConstraint(dtypes=frozenset({torch.uint8}), shape_rules=()),
    "w4_block_scale": ParamConstraint(dtypes=frozenset({torch.float8_e4m3fn, torch.uint8}), shape_rules=()),
    "w4_global_scale": ParamConstraint(dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}), shape_rules=()),
}

register_nvrtc_op(
    "nvfp4_moe_grouped_dp4a_ws",
    cuda_fn=nvfp4_moe_grouped_dp4a_ws_cuda,
    cpu_fn=nvfp4_moe_grouped_dp4a_ws_cpu,
    cuda_constraints=FunctionConstraints(params=_NVFP4_MOE_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_NVFP4_MOE_PARAMS, default_devices={"cpu"}),
)


def _grouped_occupancy(project, x_i8x4, x_scale, w4_qdata, *args, mma_min_rows=None, **kwargs):
    # Sixteen top-8 tokens give 128 routes. Most non-singleton groups
    # in a 256-expert bank are pairs. CSR lengths stay on the device.
    if mma_min_rows is None:
        mma_min_rows = 2 if x_i8x4.shape[0] == 128 and w4_qdata.shape[0] == 256 else 4
    return project(x_i8x4, x_scale, w4_qdata, *args, mma_min_rows=mma_min_rows, **kwargs)


register_nvrtc_op(
    "nvfp4_moe_grouped_occupancy",
    cuda_fn=partial(_grouped_occupancy, nvfp4_moe_grouped_dp4a_ws_cuda),
    cpu_fn=partial(_grouped_occupancy, nvfp4_moe_grouped_dp4a_ws_cpu),
    cuda_constraints=FunctionConstraints(params=_NVFP4_MOE_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_NVFP4_MOE_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "NVFP4_COMFY_LAYOUT",
    "NVFP4_LINEAR_LAYOUT",
    "NVFP4_MOE_KERNEL_NAMES",
    "NVFP4_MOE_NVRTC_SRC",
    "Nvfp4MoeWorkspace",
    "_dequant_nvfp4_ref",
    "_get_nvfp4_moe_runtime",
    "allocate_nvfp4_moe_workspace",
    "convert_comfy_nvfp4_to_linear",
    "convert_linear_to_comfy_nvfp4",
    "interleave_nvfp4_64b_",
    "plan_moe_expert_occupancy",
    "nvfp4_moe_grouped_dp4a_ws_cpu",
    "nvfp4_moe_grouped_dp4a_ws_cuda",
    "quant_act_k128_i8_cpu",
    "quant_act_k128_i8_cuda",
    "swiglu_quant_k128_grouped_i8_cpu",
    "swiglu_quant_k128_grouped_i8_cuda",
]
