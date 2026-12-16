# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic 2-Tier MoE (Exact NVFP4-E2M1 + FWHT-128 st16x256) Weight-Stationary NVRTC kernels.

NVFP4 layout contract:
  - ComfyUI standard NVFP4 (``NVFP4_COMFY_LAYOUT``):
      * ``qdata``: ``uint8`` packed with ``hi_first=True`` (even index in high nibble ``[7:4]``,
        odd index in low nibble ``[3:0]``).
      * ``block_scales``: cuBLAS blocked/swizzled ``float8_e4m3fn`` layout from ``to_blocked()``.
      * ``per_tensor_scale``: FP32 global scale factor (``val * block_scale * global_scale``).
  - Dyn2Tier linear NVFP4 (``NVFP4_DYN2TIER_LAYOUT``):
      * ``w4_qdata``: ``[E, N, K // 2]`` ``uint8`` packed with ``hi_first=False`` (even index in
        low nibble ``[3:0]``, odd index in high nibble ``[7:4]``).
      * ``w4_bscale``: ``[E, N, K // 16]`` linear (unswizzled) ``float8_e4m3fn`` (or raw ``uint8``
        E4M3FN bytes; reserved NaN patterns ``0x7f``/``0xff`` decode explicitly to NaN).
      * ``w4_gscale``: ``[E]`` FP32 global scale factor (``val * block_scale * global_scale``).
  - Use ``convert_comfy_nvfp4_to_dyn2tier`` / ``convert_dyn2tier_to_comfy_nvfp4`` at checkpoint
    load/save boundaries to convert cleanly between the two contracts.

Directly executes checkpoints packed in the Dynamic 2-Tier format (`dyn_2tier_w4_st16_v1`):
  - Single-launch fused CTA-uniform kernels with LPT (Longest-Processing-Time-First) CTA ordering
    (`st16x256` CTAs scheduled first, shorter `8`-row `NVFP4` CTAs backfill behind to eliminate
    wave-quantization tail stalls on high-SM GPUs):
      1. `M == 1` Hybrid-Precision Fast Path (`ck_quant_act_st16_fwht_i8` + `ck_dyn2tier_moe_hybrid_m1`):
           * `e < k_w4` (hot NVFP4 E2M1 experts): runs directly on FULL-PRECISION (`A16`/FP32)
             activations — ZERO activation quantization noise on unrotated outlier channels,
             coalesced `uint2` loads, 2-row `x`-reuse, branchless 9-op PRMT E2M1 LUT, 8 rows/CTA.
           * `e >= k_w4` (cold st16x256 experts): runs in-register FWHT-128 + per-k128 INT8 DP4A
             (49 dB SQNR even on 100x outliers) with vectorized `uint4` super-tile loads and
             100%-warp-utilization 2-tile packing for K == 512.
      2. `M == 1` Pure-A16 Path (`ck_dyn2tier_moe_a16_m1`): available directly when strict zero-A8
         mode is requested for both tiers.
      3. `M >= 2` Wave-Balanced Weight-Stationary DP4A Path (`ck_quant_act_k128_dual_i8` +
         `ck_dyn2tier_moe_dp4a_ws_m{1,2,4,8}`):
           * Wave-balanced 8-row NVFP4 CTAs (coalesced `uint2` + `int4` + PRMT LUT + 2-row x-reuse
             for M<=4) paired with 16-row (or 32-row at K==512) uint4 Split-K st16x256 CTAs.
"""
from __future__ import annotations

import ctypes
import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .nvfp4_moe_kernels import (
    _dequant_nvfp4_ref,
    convert_comfy_nvfp4_to_linear as convert_comfy_nvfp4_to_dyn2tier,  # noqa: F401
    convert_linear_to_comfy_nvfp4 as convert_dyn2tier_to_comfy_nvfp4,  # noqa: F401
    swiglu_quant_k128_grouped_i8_cpu as _nvfp4_swiglu_quant_k128_i8_cpu,
    swiglu_quant_k128_grouped_i8_cuda as _nvfp4_swiglu_quant_k128_i8_cuda,
)
from .runtime import assert_same_cuda_device, get_nvrtc_module

NVFP4_DYN2TIER_LAYOUT = "nvfp4_e2m1_lo_first_linear_e4m3_v1"
NVFP4_COMFY_LAYOUT = "nvfp4_e2m1_hi_first_blocked_e4m3_v1"

_DYN2TIER_MODULE_KEY = "comfy_kitchen.nvrtc.dyn2tier_moe_nvfp4_fwht128.v6"


def _i32(v: int, name: str) -> int:
    iv = int(v)
    if iv < 0 or iv > 0x7FFFFFFF:
        raise ValueError(f"{name}={iv} exceeds int32 range [0, 2^31-1]")
    return iv


def _aligned_contiguous(
    t: torch.Tensor, align_bytes: int, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Return a contiguous tensor whose base pointer is aligned to ``align_bytes``."""
    out = t if dtype is None or t.dtype == dtype else t.to(dtype)
    if not out.is_contiguous():
        out = out.contiguous()
    if out.numel() > 0 and align_bytes > 1 and (out.data_ptr() % align_bytes) != 0:
        out = out.clone()
    return out


DYN2TIER_MOE_NVRTC_SRC = r"""
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef long long int64_t;

static __device__ __forceinline__ float ck_d2_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

// Exact IEEE/OCP FP8 E4M3FN -> float32 (explicit 0x7f/0xff NaN, zero LUT, zero headers).
static __device__ __forceinline__ float ck_d2_e4m3_to_f32(uint32_t u8) {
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
}

static __device__ __forceinline__ int32_t ck_d2_dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ int32_t ck_d2_round_clamp_i8(float v) {
    int32_t q = __float2int_rn(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

// Fast PRMT branchless 4-nibble exact 2x E2M1 -> signed int8x4 in {-12,-8,-6,-4,-3,-2,-1,0,+1,+2,+3,+4,+6,+8,+12}.
static __device__ __forceinline__ int32_t ck_d2_e2m1_4nib_to_s8x4(uint32_t p16) {
    uint32_t p_mag = p16 & 0x7777u;
    uint32_t pos4 = __byte_perm(0x03020100u, 0x0C080604u, p_mag);
    uint32_t neg4 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, p_mag);
    uint32_t s_lo = ((p16 & 0x0008u) >> 3)
                  | ((p16 & 0x0080u) << 1)
                  | ((p16 & 0x0800u) << 5)
                  | ((p16 & 0x8000u) << 9);
    uint32_t mask = s_lo * 0xFFu;
    return (int32_t)((neg4 & mask) | (pos4 & ~mask));
}

static __device__ __forceinline__ float ck_d2_dot_s8x4_f4(int32_t w4, float4 xv) {
    float f0 = (float)((w4 << 24) >> 24);
    float f1 = (float)((w4 << 16) >> 24);
    float f2 = (float)((w4 <<  8) >> 24);
    float f3 = (float)(w4 >> 24);
    float s = f0 * xv.x;
    s = fmaf(f1, xv.y, s);
    s = fmaf(f2, xv.z, s);
    s = fmaf(f3, xv.w, s);
    return s;
}

// In-register 128-element Fast Walsh-Hadamard Transform across 1 warp (4 floats/lane, orthogonal).
static __device__ __forceinline__ void ck_d2_warp_fwht128(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        bool hi = ((lane & mask) != 0);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    const float inv_s = 0.08838834764831845f; // 1 / sqrt(128)
    v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
}

// Exact Irwin-Hall Gaussian 2-sample codebook matching st16x256 Viterbi encoder (signed int8 in [-30..+30]).
static __device__ __forceinline__ uint32_t ck_d2_ih_u6x2(uint32_t idx13) {
    uint32_t m  = (idx13 & 0x1FFFu) * 0x9E3779B9u;
    uint32_t h  = m ^ (m >> 13);
    uint32_t s2 = (h & 0x0F0F0F0Fu) + ((h >> 4) & 0x0F0F0F0Fu);
    return (s2 & 0x00FF00FFu) + ((s2 >> 8) & 0x00FF00FFu);
}

static __device__ __forceinline__ int32_t ck_d2_ih_s8x4(uint32_t idx0, uint32_t idx1) {
    uint32_t a = ck_d2_ih_u6x2(idx0) + 0x00E200E2u;
    uint32_t b = ck_d2_ih_u6x2(idx1) + 0x00E200E2u;
    return (int32_t)__byte_perm(a, b, 0x6420u);
}

static __device__ __forceinline__ uint32_t ck_d2_st16_get_b10(const uint32_t ws[10], int s) {
    int bit = s * 10;
    int wi = bit >> 5;
    int sh = bit & 31;
    uint32_t lo = ws[wi] >> sh;
    if (sh <= 22) return lo & 0x3FFu;
    return (lo | (ws[wi + 1] << (32 - sh))) & 0x3FFu;
}

static __device__ __forceinline__ void ck_d2_load_st16_ws(
    const uint32_t* __restrict__ src, int lane, uint32_t ws[10]
) {
    uint4 v0 = __ldg(reinterpret_cast<const uint4*>(src + lane * 4));
    uint4 v1 = __ldg(reinterpret_cast<const uint4*>(src + 128 + lane * 4));
    uint2 v2 = __ldg(reinterpret_cast<const uint2*>(src + 256 + lane * 2));
    ws[0] = v0.x; ws[1] = v0.y; ws[2] = v0.z; ws[3] = v0.w;
    ws[4] = v1.x; ws[5] = v1.y; ws[6] = v1.z; ws[7] = v1.w;
    ws[8] = v2.x; ws[9] = v2.y;
}

// 1a. Standalone FWHT-128 float32 transform (for strict pure-A16 M==1 path)
extern "C" __global__ void __launch_bounds__(32, 8)
ck_fwht128_f32(
    const float* __restrict__ x_in,   // [k_st, K]
    float*       __restrict__ x_out,  // [k_st, K]
    int32_t k_st,
    int32_t K
) {
    const int n_g128 = K >> 7;
    const int grp_idx = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int e = grp_idx / n_g128;
    const int g = grp_idx - e * n_g128;
    if (e >= k_st || g >= n_g128) return;
    const int64_t off = (int64_t)e * (int64_t)K + (int64_t)(g * 128 + lane * 4);
    float4 xv = __ldg(reinterpret_cast<const float4*>(x_in + off));
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
    ck_d2_warp_fwht128(v0, v1, v2, v3, lane);
    *reinterpret_cast<float4*>(x_out + off) = make_float4(v0, v1, v2, v3);
}

// 1b. st16-only FWHT-128 + per-k128 INT8 quantizer (for M==1 Hybrid fast path: zero work on W4 experts!)
extern "C" __global__ void __launch_bounds__(32, 8)
ck_quant_act_st16_fwht_i8(
    const float* __restrict__ x_st_f32,   // [k_st, K] (starts at x[k_w4])
    int32_t*     __restrict__ x_st_i8x4,  // [k_st, K/4]
    float*       __restrict__ x_st_sc,    // [k_st, K/128]
    int32_t k_st,
    int32_t K
) {
    const int n_g128 = K >> 7;
    const int grp_idx = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int e = grp_idx / n_g128;
    const int g = grp_idx - e * n_g128;
    if (e >= k_st || g >= n_g128) return;

    const float4 xv = __ldg(reinterpret_cast<const float4*>(x_st_f32 + (int64_t)e * (int64_t)K + g * 128 + lane * 4));
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
    ck_d2_warp_fwht128(v0, v1, v2, v3, lane);

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }
    float sc = 0.0f, inv_sc = 0.0f;
    if (am > 0.0f) { sc = am * (1.0f / 127.0f); inv_sc = 127.0f / am; }

    int32_t packed = (ck_d2_round_clamp_i8(v0 * inv_sc) & 0xFF)
                   | ((ck_d2_round_clamp_i8(v1 * inv_sc) & 0xFF) << 8)
                   | ((ck_d2_round_clamp_i8(v2 * inv_sc) & 0xFF) << 16)
                   | ((ck_d2_round_clamp_i8(v3 * inv_sc) & 0xFF) << 24);
    x_st_i8x4[(int64_t)e * (int64_t)(K >> 2) + (int64_t)(g * 32 + lane)] = packed;
    if (lane == 0) x_st_sc[(int64_t)e * (int64_t)n_g128 + (int64_t)g] = sc;
}

// 1c. Dual-mode per-k128 symmetric INT8 activation quantizer (e<k_w4 unrotated, e>=k_w4 FWHT-128)
extern "C" __global__ void __launch_bounds__(32, 8)
ck_quant_act_k128_dual_i8(
    const float* __restrict__ x_f32,   // [E_act, M, K]
    int32_t*     __restrict__ x_i8x4,  // [E_act, M, K/4]
    float*       __restrict__ x_sc,    // [E_act, M, K/128]
    int32_t E_act,
    int32_t k_w4,
    int32_t M,
    int32_t K
) {
    const int n_g128 = K >> 7;
    const int grp_idx = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int row = grp_idx / n_g128;
    const int g = grp_idx - row * n_g128;
    const int e = row / M;
    if (e >= E_act || g >= n_g128) return;

    const int k0 = g * 128 + lane * 4;
    const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32 + (int64_t)row * (int64_t)K + k0));
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
    if (e >= k_w4) ck_d2_warp_fwht128(v0, v1, v2, v3, lane);

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }
    float sc = 0.0f, inv_sc = 0.0f;
    if (am > 0.0f) { sc = am * (1.0f / 127.0f); inv_sc = 127.0f / am; }

    int32_t packed = (ck_d2_round_clamp_i8(v0 * inv_sc) & 0xFF)
                   | ((ck_d2_round_clamp_i8(v1 * inv_sc) & 0xFF) << 8)
                   | ((ck_d2_round_clamp_i8(v2 * inv_sc) & 0xFF) << 16)
                   | ((ck_d2_round_clamp_i8(v3 * inv_sc) & 0xFF) << 24);
    x_i8x4[(int64_t)row * (int64_t)(K >> 2) + (int64_t)(g * 32 + lane)] = packed;
    if (lane == 0) x_sc[(int64_t)row * (int64_t)n_g128 + (int64_t)g] = sc;
}

// =========================================================================
// 2. Single-Launch Fused M == 1 Hybrid Kernel:
//    - W4 CTAs (blk < w4_blks): exact A16 (FP32) activations, 8 rows/CTA, 2-row x-reuse, uint2 + PRMT
//    - st16 CTAs (blk >= w4_blks): FWHT-128 A8-DP4A (49 dB), uint4 loads, 2-tile packing at K==512
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 6)
ck_dyn2tier_moe_hybrid_m1(
    const float*    __restrict__ x_f32,       // [E_act, 1, K] (W4 uses x_f32[:k_w4])
    const int32_t*  __restrict__ x_st_i8x4,   // [k_st, K/4] (FWHT-128 rotated int8 for st16)
    const float*    __restrict__ x_st_sc,     // [k_st, K/128]
    const uint32_t* __restrict__ W4_qdata,    // [k_w4, N, K/8]
    const uint8_t*  __restrict__ W4_bscale,   // [k_w4, N, K/16]
    const float*    __restrict__ W4_gscale,   // [k_w4]
    const uint32_t* __restrict__ Tiles,       // [k_st, N/16, K/256, 328]
    float*          __restrict__ y_out,       // [E_act, 1, N]
    int32_t E_act,
    int32_t k_w4,
    int32_t N,
    int32_t K
) {
    __shared__ float smem[4][16];
    const int n_rt8  = N >> 3;
    const int n_rt16 = N >> 4;
    const int n_k256_g = K >> 8;
    const int k_st_g = E_act - k_w4;
    const bool two_tile_g = (n_k256_g == 2) && ((n_rt16 & 1) == 0);
    const int st_blks = two_tile_g ? (k_st_g * (n_rt16 >> 1)) : (k_st_g * n_rt16);
    const int blk = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);

    if (blk >= st_blks) {
        const int w4_blk = blk - st_blks;
        const int e = w4_blk / n_rt8;
        const int rt8 = w4_blk - e * n_rt8;
        if (e >= k_w4 || rt8 >= n_rt8) return;
        const int row0 = rt8 * 8 + warp * 2;
        const int row1 = row0 + 1;
        const int n_k16 = K >> 4;
        const float gs_half = W4_gscale[e] * 0.5f;

        const uint2* wr0 = reinterpret_cast<const uint2*>(W4_qdata) + ((int64_t)e * N + row0) * (int64_t)n_k16;
        const uint2* wr1 = reinterpret_cast<const uint2*>(W4_qdata) + ((int64_t)e * N + row1) * (int64_t)n_k16;
        const uint8_t* sr0 = W4_bscale + ((int64_t)e * N + row0) * (int64_t)n_k16;
        const uint8_t* sr1 = W4_bscale + ((int64_t)e * N + row1) * (int64_t)n_k16;
        const float4* x_f4 = reinterpret_cast<const float4*>(x_f32 + (int64_t)e * (int64_t)K);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int g16 = lane; g16 < n_k16; g16 += 32) {
            float4 x0 = __ldg(x_f4 + g16 * 4 + 0);
            float4 x1 = __ldg(x_f4 + g16 * 4 + 1);
            float4 x2 = __ldg(x_f4 + g16 * 4 + 2);
            float4 x3 = __ldg(x_f4 + g16 * 4 + 3);

            uint2 p0 = __ldg(wr0 + g16);
            uint2 p1 = __ldg(wr1 + g16);
            float wsc0 = ck_d2_e4m3_to_f32((uint32_t)__ldg(sr0 + g16)) * gs_half;
            float wsc1 = ck_d2_e4m3_to_f32((uint32_t)__ldg(sr1 + g16)) * gs_half;

            float d0 = ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p0.x & 0xFFFFu), x0)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p0.x >> 16),      x1)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p0.y & 0xFFFFu), x2)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p0.y >> 16),      x3);
            acc0 = fmaf(d0, wsc0, acc0);

            float d1 = ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p1.x & 0xFFFFu), x0)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p1.x >> 16),      x1)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p1.y & 0xFFFFu), x2)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p1.y >> 16),      x3);
            acc1 = fmaf(d1, wsc1, acc1);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
        }
        if (lane == 0) {
            y_out[(int64_t)e * (int64_t)N + row0] = acc0;
            y_out[(int64_t)e * (int64_t)N + row1] = acc1;
        }
    } else {
        const int n_k256 = K >> 8;
        const int k4 = K >> 2;
        const int n_g128 = K >> 7;
        const int r_in_tile = lane >> 1;
        const int half = lane & 1;
        const int st_blk = blk;
        const int k_st = E_act - k_w4;

        const bool two_tile = (n_k256 == 2) && ((n_rt16 & 1) == 0);
        int e_st, rt, kb_init, kb_stride;
        if (two_tile) {
            const int n_pairs = n_rt16 >> 1;
            e_st = st_blk / n_pairs;
            const int pair = st_blk - e_st * n_pairs;
            if (e_st >= k_st) return;
            rt = pair * 2 + (warp >> 1);
            kb_init = warp & 1;
            kb_stride = 2;
        } else {
            e_st = st_blk / n_rt16;
            rt = st_blk - e_st * n_rt16;
            if (e_st >= k_st || rt >= n_rt16) return;
            kb_init = warp;
            kb_stride = 4;
        }

        const int32_t* x_e = x_st_i8x4 + (int64_t)e_st * (int64_t)k4;
        const float* xsc_e = x_st_sc + (int64_t)e_st * (int64_t)n_g128;
        const uint32_t* e_tiles = Tiles + (int64_t)e_st * (int64_t)n_rt16 * (int64_t)n_k256 * 328LL;

        float acc = 0.0f;
        for (int kb = kb_init; kb < n_k256; kb += kb_stride) {
            const uint32_t* src = e_tiles + ((int64_t)rt * (int64_t)n_k256 + (int64_t)kb) * 328LL;
            uint32_t ws[10];
            ck_d2_load_st16_ws(src, lane, ws);
            const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(src + 320);
            float wsc = ck_d2_bf16_to_f32(__ldg(sc_ptr + r_in_tile));

            int32_t idot = 0;
            uint32_t state = 0u;
            const int g128 = kb * 2 + half;
            const int k4_base = g128 * 32;
            #pragma unroll
            for (int s = 0; s < 32; ++s) {
                uint32_t b10 = ck_d2_st16_get_b10(ws, s);
                uint32_t idx0 = (state << 5) | (b10 & 0x1Fu);
                uint32_t idx1 = ((idx0 & 0xFFu) << 5) | (b10 >> 5);
                state = idx1 & 0xFFu;
                int32_t w4 = ck_d2_ih_s8x4(idx0, idx1);
                idot = ck_d2_dp4a(w4, __ldg(x_e + k4_base + s), idot);
            }
            acc = fmaf((float)idot, wsc * __ldg(xsc_e + g128), acc);
        }
        float part = acc + __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (half == 0) smem[warp][r_in_tile] = part;
        __syncthreads();
        const int e = k_w4 + e_st;
        if (two_tile) {
            if ((warp == 0 || warp == 2) && lane < 16) {
                int rt_out = (rt & ~1) + (warp >> 1);
                y_out[(int64_t)e * (int64_t)N + (int64_t)(rt_out * 16 + lane)] =
                    smem[warp][lane] + smem[warp + 1][lane];
            }
        } else {
            if (warp == 0 && lane < 16) {
                y_out[(int64_t)e * (int64_t)N + (int64_t)(rt * 16 + lane)] =
                    smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
            }
        }
    }
}

// =========================================================================
// 3. Single-Launch Fused M == 1 Pure-A16 Kernel (zero A8 noise on BOTH tiers)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 6)
ck_dyn2tier_moe_a16_m1(
    const float*    __restrict__ x_f32,       // [E_act, 1, K]
    const float*    __restrict__ x_st_rot,    // [k_st, K] (pre-FWHT-128 rotated)
    const uint32_t* __restrict__ W4_qdata,    // [k_w4, N, K/8]
    const uint8_t*  __restrict__ W4_bscale,   // [k_w4, N, K/16]
    const float*    __restrict__ W4_gscale,   // [k_w4]
    const uint32_t* __restrict__ Tiles,       // [k_st, N/16, K/256, 328]
    float*          __restrict__ y_out,       // [E_act, 1, N]
    int32_t E_act,
    int32_t k_w4,
    int32_t N,
    int32_t K
) {
    __shared__ float smem[4][16];
    const int n_rt8  = N >> 3;
    const int n_rt16 = N >> 4;
    const int n_k256_g = K >> 8;
    const int k_st_g = E_act - k_w4;
    const bool two_tile_g = (n_k256_g == 2) && ((n_rt16 & 1) == 0);
    const int st_blks = two_tile_g ? (k_st_g * (n_rt16 >> 1)) : (k_st_g * n_rt16);
    const int blk = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);

    if (blk >= st_blks) {
        const int w4_blk = blk - st_blks;
        const int e = w4_blk / n_rt8;
        const int rt8 = w4_blk - e * n_rt8;
        if (e >= k_w4 || rt8 >= n_rt8) return;
        const int row0 = rt8 * 8 + warp * 2;
        const int row1 = row0 + 1;
        const int n_k16 = K >> 4;
        const float gs_half = W4_gscale[e] * 0.5f;

        const uint2* wr0 = reinterpret_cast<const uint2*>(W4_qdata) + ((int64_t)e * N + row0) * (int64_t)n_k16;
        const uint2* wr1 = reinterpret_cast<const uint2*>(W4_qdata) + ((int64_t)e * N + row1) * (int64_t)n_k16;
        const uint8_t* sr0 = W4_bscale + ((int64_t)e * N + row0) * (int64_t)n_k16;
        const uint8_t* sr1 = W4_bscale + ((int64_t)e * N + row1) * (int64_t)n_k16;
        const float4* x_f4 = reinterpret_cast<const float4*>(x_f32 + (int64_t)e * (int64_t)K);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int g16 = lane; g16 < n_k16; g16 += 32) {
            float4 x0 = __ldg(x_f4 + g16 * 4 + 0);
            float4 x1 = __ldg(x_f4 + g16 * 4 + 1);
            float4 x2 = __ldg(x_f4 + g16 * 4 + 2);
            float4 x3 = __ldg(x_f4 + g16 * 4 + 3);

            uint2 p0 = __ldg(wr0 + g16);
            uint2 p1 = __ldg(wr1 + g16);
            float wsc0 = ck_d2_e4m3_to_f32((uint32_t)__ldg(sr0 + g16)) * gs_half;
            float wsc1 = ck_d2_e4m3_to_f32((uint32_t)__ldg(sr1 + g16)) * gs_half;

            float d0 = ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p0.x & 0xFFFFu), x0)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p0.x >> 16),      x1)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p0.y & 0xFFFFu), x2)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p0.y >> 16),      x3);
            acc0 = fmaf(d0, wsc0, acc0);

            float d1 = ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p1.x & 0xFFFFu), x0)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p1.x >> 16),      x1)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p1.y & 0xFFFFu), x2)
                     + ck_d2_dot_s8x4_f4(ck_d2_e2m1_4nib_to_s8x4(p1.y >> 16),      x3);
            acc1 = fmaf(d1, wsc1, acc1);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
        }
        if (lane == 0) {
            y_out[(int64_t)e * (int64_t)N + row0] = acc0;
            y_out[(int64_t)e * (int64_t)N + row1] = acc1;
        }
    } else {
        const int n_k256 = K >> 8;
        const int r_in_tile = lane >> 1;
        const int half = lane & 1;
        const int st_blk = blk;
        const int k_st = E_act - k_w4;

        const bool two_tile = (n_k256 == 2) && ((n_rt16 & 1) == 0);
        int e_st, rt, kb_init, kb_stride;
        if (two_tile) {
            const int n_pairs = n_rt16 >> 1;
            e_st = st_blk / n_pairs;
            const int pair = st_blk - e_st * n_pairs;
            if (e_st >= k_st) return;
            rt = pair * 2 + (warp >> 1);
            kb_init = warp & 1;
            kb_stride = 2;
        } else {
            e_st = st_blk / n_rt16;
            rt = st_blk - e_st * n_rt16;
            if (e_st >= k_st || rt >= n_rt16) return;
            kb_init = warp;
            kb_stride = 4;
        }

        const uint32_t* e_tiles = Tiles + (int64_t)e_st * (int64_t)n_rt16 * (int64_t)n_k256 * 328LL;
        const float4* x_e_f4 = reinterpret_cast<const float4*>(x_st_rot + (int64_t)e_st * (int64_t)K);

        float acc = 0.0f;
        for (int kb = kb_init; kb < n_k256; kb += kb_stride) {
            const uint32_t* src = e_tiles + ((int64_t)rt * (int64_t)n_k256 + (int64_t)kb) * 328LL;
            uint32_t ws[10];
            ck_d2_load_st16_ws(src, lane, ws);
            const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(src + 320);
            float wsc = ck_d2_bf16_to_f32(__ldg(sc_ptr + r_in_tile));

            const float4* xf = x_e_f4 + (kb * 2 + half) * 32;
            float sub = 0.0f;
            uint32_t state = 0u;
            #pragma unroll
            for (int s = 0; s < 32; ++s) {
                uint32_t b10 = ck_d2_st16_get_b10(ws, s);
                uint32_t idx0 = (state << 5) | (b10 & 0x1Fu);
                uint32_t idx1 = ((idx0 & 0xFFu) << 5) | (b10 >> 5);
                state = idx1 & 0xFFu;
                uint32_t u0 = ck_d2_ih_u6x2(idx0);
                uint32_t u1 = ck_d2_ih_u6x2(idx1);
                float4 xv = __ldg(xf + s);
                sub = fmaf((float)((int)(u0 & 0xFFFFu) - 30), xv.x, sub);
                sub = fmaf((float)((int)(u0 >> 16)     - 30), xv.y, sub);
                sub = fmaf((float)((int)(u1 & 0xFFFFu) - 30), xv.z, sub);
                sub = fmaf((float)((int)(u1 >> 16)     - 30), xv.w, sub);
            }
            acc = fmaf(sub, wsc, acc);
        }
        float part = acc + __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (half == 0) smem[warp][r_in_tile] = part;
        __syncthreads();
        const int e = k_w4 + e_st;
        if (two_tile) {
            if ((warp == 0 || warp == 2) && lane < 16) {
                int rt_out = (rt & ~1) + (warp >> 1);
                y_out[(int64_t)e * (int64_t)N + (int64_t)(rt_out * 16 + lane)] =
                    smem[warp][lane] + smem[warp + 1][lane];
            }
        } else {
            if (warp == 0 && lane < 16) {
                y_out[(int64_t)e * (int64_t)N + (int64_t)(rt * 16 + lane)] =
                    smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
            }
        }
    }
}

// =========================================================================
// 4. Single-Launch Fused Wave-Balanced Weight-Stationary DP4A Kernel (M=1,2,4,8)
//    - W4 CTAs: 8 rows/CTA, uint2 + int4 + PRMT LUT (2-row x-reuse for M<=4!)
//    - st16 CTAs: uint4 super-tile loads + 2-tile packing at K==512
// =========================================================================
template<int M_TILE>
static __device__ __forceinline__ void ck_dyn2tier_ws_body(
    const int32_t*  __restrict__ x_i8x4,
    const float*    __restrict__ x_sc,
    const uint32_t* __restrict__ W4_qdata,
    const uint8_t*  __restrict__ W4_bscale,
    const float*    __restrict__ W4_gscale,
    const uint32_t* __restrict__ Tiles,
    float*          __restrict__ y_out,
    int32_t E_act,
    int32_t k_w4,
    int32_t M_total,
    int32_t m_off,
    int32_t N,
    int32_t K
) {
    __shared__ float smem[4][M_TILE][16];
    const int n_rt8  = N >> 3;
    const int n_rt16 = N >> 4;
    const int n_k256_g = K >> 8;
    const int k_st_g = E_act - k_w4;
    const bool two_tile_g = (n_k256_g == 2) && ((n_rt16 & 1) == 0);
    const int st_blks = two_tile_g ? (k_st_g * (n_rt16 >> 1)) : (k_st_g * n_rt16);
    const int blk = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int k4 = K >> 2;
    const int n_g128 = K >> 7;

    if (blk >= st_blks) {
        const int w4_blk = blk - st_blks;
        const int e = w4_blk / n_rt8;
        const int rt8 = w4_blk - e * n_rt8;
        if (e >= k_w4 || rt8 >= n_rt8) return;
        const int n_k16 = K >> 4;
        const float gs_half = W4_gscale[e] * 0.5f;
        const int32_t* x_e = x_i8x4 + ((int64_t)e * M_total + m_off) * (int64_t)k4;
        const float* xsc_e = x_sc + ((int64_t)e * M_total + m_off) * (int64_t)n_g128;

        if (M_TILE <= 4) {
            const int row0 = rt8 * 8 + warp * 2;
            const int row1 = row0 + 1;
            const uint2* wr0 = reinterpret_cast<const uint2*>(W4_qdata) + ((int64_t)e * N + row0) * (int64_t)n_k16;
            const uint2* wr1 = reinterpret_cast<const uint2*>(W4_qdata) + ((int64_t)e * N + row1) * (int64_t)n_k16;
            const uint8_t* sr0 = W4_bscale + ((int64_t)e * N + row0) * (int64_t)n_k16;
            const uint8_t* sr1 = W4_bscale + ((int64_t)e * N + row1) * (int64_t)n_k16;
            float acc0[M_TILE], acc1[M_TILE];
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

            for (int g16 = lane; g16 < n_k16; g16 += 32) {
                uint2 p0 = __ldg(wr0 + g16);
                uint2 p1 = __ldg(wr1 + g16);
                float wsc0 = ck_d2_e4m3_to_f32((uint32_t)__ldg(sr0 + g16)) * gs_half;
                float wsc1 = ck_d2_e4m3_to_f32((uint32_t)__ldg(sr1 + g16)) * gs_half;
                int g128 = g16 >> 3;
                int32_t a0 = ck_d2_e2m1_4nib_to_s8x4(p0.x & 0xFFFFu);
                int32_t a1 = ck_d2_e2m1_4nib_to_s8x4(p0.x >> 16);
                int32_t a2 = ck_d2_e2m1_4nib_to_s8x4(p0.y & 0xFFFFu);
                int32_t a3 = ck_d2_e2m1_4nib_to_s8x4(p0.y >> 16);
                int32_t b0 = ck_d2_e2m1_4nib_to_s8x4(p1.x & 0xFFFFu);
                int32_t b1 = ck_d2_e2m1_4nib_to_s8x4(p1.x >> 16);
                int32_t b2 = ck_d2_e2m1_4nib_to_s8x4(p1.y & 0xFFFFu);
                int32_t b3 = ck_d2_e2m1_4nib_to_s8x4(p1.y >> 16);
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    const int4* xr_i4 = reinterpret_cast<const int4*>(x_e + (int64_t)m * k4);
                    int4 xv = __ldg(xr_i4 + g16);
                    float xsc_val = __ldg(xsc_e + (int64_t)m * n_g128 + g128);
                    int32_t d0 = ck_d2_dp4a(a0, xv.x, 0);
                    d0 = ck_d2_dp4a(a1, xv.y, d0);
                    d0 = ck_d2_dp4a(a2, xv.z, d0);
                    d0 = ck_d2_dp4a(a3, xv.w, d0);
                    acc0[m] = fmaf((float)d0, wsc0 * xsc_val, acc0[m]);
                    int32_t d1 = ck_d2_dp4a(b0, xv.x, 0);
                    d1 = ck_d2_dp4a(b1, xv.y, d1);
                    d1 = ck_d2_dp4a(b2, xv.z, d1);
                    d1 = ck_d2_dp4a(b3, xv.w, d1);
                    acc1[m] = fmaf((float)d1, wsc1 * xsc_val, acc1[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], off);
                    acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], off);
                }
                if (lane == 0) {
                    y_out[((int64_t)e * M_total + (m_off + m)) * (int64_t)N + row0] = acc0[m];
                    y_out[((int64_t)e * M_total + (m_off + m)) * (int64_t)N + row1] = acc1[m];
                }
            }
        } else {
            #pragma unroll
            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                const int row = rt8 * 8 + warp * 2 + r_sub;
                const uint2* wr_u2 = reinterpret_cast<const uint2*>(W4_qdata) + ((int64_t)e * N + row) * (int64_t)n_k16;
                const uint8_t* sr = W4_bscale + ((int64_t)e * N + row) * (int64_t)n_k16;
                float acc[M_TILE];
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

                for (int g16 = lane; g16 < n_k16; g16 += 32) {
                    uint2 p = __ldg(wr_u2 + g16);
                    float wsc = ck_d2_e4m3_to_f32((uint32_t)__ldg(sr + g16)) * gs_half;
                    int g128 = g16 >> 3;
                    int32_t w0 = ck_d2_e2m1_4nib_to_s8x4(p.x & 0xFFFFu);
                    int32_t w1 = ck_d2_e2m1_4nib_to_s8x4(p.x >> 16);
                    int32_t w2 = ck_d2_e2m1_4nib_to_s8x4(p.y & 0xFFFFu);
                    int32_t w3 = ck_d2_e2m1_4nib_to_s8x4(p.y >> 16);
                    #pragma unroll
                    for (int m = 0; m < M_TILE; ++m) {
                        const int4* xr_i4 = reinterpret_cast<const int4*>(x_e + (int64_t)m * k4);
                        int4 xv = __ldg(xr_i4 + g16);
                        float xsc_val = __ldg(xsc_e + (int64_t)m * n_g128 + g128);
                        int32_t dot = ck_d2_dp4a(w0, xv.x, 0);
                        dot = ck_d2_dp4a(w1, xv.y, dot);
                        dot = ck_d2_dp4a(w2, xv.z, dot);
                        dot = ck_d2_dp4a(w3, xv.w, dot);
                        acc[m] = fmaf((float)dot, wsc * xsc_val, acc[m]);
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
                    }
                    if (lane == 0) {
                        y_out[((int64_t)e * M_total + (m_off + m)) * (int64_t)N + row] = acc[m];
                    }
                }
            }
        }
    } else {
        const int n_k256 = K >> 8;
        const int r_in_tile = lane >> 1;
        const int half = lane & 1;
        const int st_blk = blk;
        const int k_st = E_act - k_w4;

        const bool two_tile = (n_k256 == 2) && ((n_rt16 & 1) == 0);
        int e_st, rt, kb_init, kb_stride;
        if (two_tile) {
            const int n_pairs = n_rt16 >> 1;
            e_st = st_blk / n_pairs;
            const int pair = st_blk - e_st * n_pairs;
            if (e_st >= k_st) return;
            rt = pair * 2 + (warp >> 1);
            kb_init = warp & 1;
            kb_stride = 2;
        } else {
            e_st = st_blk / n_rt16;
            rt = st_blk - e_st * n_rt16;
            if (e_st >= k_st || rt >= n_rt16) return;
            kb_init = warp;
            kb_stride = 4;
        }

        const int e = k_w4 + e_st;
        const int32_t* x_e = x_i8x4 + ((int64_t)e * M_total + m_off) * (int64_t)k4;
        const float* xsc_e = x_sc + ((int64_t)e * M_total + m_off) * (int64_t)n_g128;
        const uint32_t* e_tiles = Tiles + (int64_t)e_st * (int64_t)n_rt16 * (int64_t)n_k256 * 328LL;

        float acc[M_TILE];
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

        for (int kb = kb_init; kb < n_k256; kb += kb_stride) {
            const uint32_t* src = e_tiles + ((int64_t)rt * (int64_t)n_k256 + (int64_t)kb) * 328LL;
            uint32_t ws[10];
            ck_d2_load_st16_ws(src, lane, ws);
            const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(src + 320);
            float wsc = ck_d2_bf16_to_f32(__ldg(sc_ptr + r_in_tile));

            int32_t idot[M_TILE];
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) idot[m] = 0;

            uint32_t state = 0u;
            const int g128 = kb * 2 + half;
            const int k4_base = g128 * 32;
            #pragma unroll
            for (int s = 0; s < 32; ++s) {
                uint32_t b10 = ck_d2_st16_get_b10(ws, s);
                uint32_t idx0 = (state << 5) | (b10 & 0x1Fu);
                uint32_t idx1 = ((idx0 & 0xFFu) << 5) | (b10 >> 5);
                state = idx1 & 0xFFu;
                int32_t w4 = ck_d2_ih_s8x4(idx0, idx1);
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    int32_t xv = __ldg(x_e + (int64_t)m * k4 + k4_base + s);
                    idot[m] = ck_d2_dp4a(w4, xv, idot[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                float xsc_val = __ldg(xsc_e + (int64_t)m * n_g128 + g128);
                acc[m] = fmaf((float)idot[m], wsc * xsc_val, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            float part = acc[m] + __shfl_xor_sync(0xFFFFFFFFu, acc[m], 1);
            if (half == 0) smem[warp][m][r_in_tile] = part;
        }
        __syncthreads();
        if (two_tile) {
            if ((warp == 0 || warp == 2) && lane < 16) {
                int rt_out = (rt & ~1) + (warp >> 1);
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    y_out[((int64_t)e * M_total + (m_off + m)) * (int64_t)N + (int64_t)(rt_out * 16 + lane)] =
                        smem[warp][m][lane] + smem[warp + 1][m][lane];
                }
            }
        } else {
            if (warp == 0 && lane < 16) {
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    y_out[((int64_t)e * M_total + (m_off + m)) * (int64_t)N + (int64_t)(rt * 16 + lane)] =
                        smem[0][m][lane] + smem[1][m][lane] + smem[2][m][lane] + smem[3][m][lane];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 6)
ck_dyn2tier_moe_dp4a_ws_m1(
    const int32_t* xi, const float* xs, const uint32_t* wq, const uint8_t* wbs, const float* wgs,
    const uint32_t* t, float* y, int32_t E, int32_t kw, int32_t Mt, int32_t moff, int32_t N, int32_t K
) { ck_dyn2tier_ws_body<1>(xi, xs, wq, wbs, wgs, t, y, E, kw, Mt, moff, N, K); }

extern "C" __global__ void __launch_bounds__(128, 6)
ck_dyn2tier_moe_dp4a_ws_m2(
    const int32_t* xi, const float* xs, const uint32_t* wq, const uint8_t* wbs, const float* wgs,
    const uint32_t* t, float* y, int32_t E, int32_t kw, int32_t Mt, int32_t moff, int32_t N, int32_t K
) { ck_dyn2tier_ws_body<2>(xi, xs, wq, wbs, wgs, t, y, E, kw, Mt, moff, N, K); }

extern "C" __global__ void __launch_bounds__(128, 4)
ck_dyn2tier_moe_dp4a_ws_m4(
    const int32_t* xi, const float* xs, const uint32_t* wq, const uint8_t* wbs, const float* wgs,
    const uint32_t* t, float* y, int32_t E, int32_t kw, int32_t Mt, int32_t moff, int32_t N, int32_t K
) { ck_dyn2tier_ws_body<4>(xi, xs, wq, wbs, wgs, t, y, E, kw, Mt, moff, N, K); }

extern "C" __global__ void __launch_bounds__(128, 4)
ck_dyn2tier_moe_dp4a_ws_m8(
    const int32_t* xi, const float* xs, const uint32_t* wq, const uint8_t* wbs, const float* wgs,
    const uint32_t* t, float* y, int32_t E, int32_t kw, int32_t Mt, int32_t moff, int32_t N, int32_t K
) { ck_dyn2tier_ws_body<8>(xi, xs, wq, wbs, wgs, t, y, E, kw, Mt, moff, N, K); }
"""

DYN2TIER_MOE_KERNEL_NAMES = (
    "ck_fwht128_f32",
    "ck_quant_act_st16_fwht_i8",
    "ck_quant_act_k128_dual_i8",
    "ck_dyn2tier_moe_hybrid_m1",
    "ck_dyn2tier_moe_a16_m1",
    "ck_dyn2tier_moe_dp4a_ws_m1",
    "ck_dyn2tier_moe_dp4a_ws_m2",
    "ck_dyn2tier_moe_dp4a_ws_m4",
    "ck_dyn2tier_moe_dp4a_ws_m8",
)


def _get_dyn2tier_runtime(device: torch.device | int | None = None):
    return get_nvrtc_module(
        _DYN2TIER_MODULE_KEY,
        src=DYN2TIER_MOE_NVRTC_SRC,
        kernel_names=DYN2TIER_MOE_KERNEL_NAMES,
        prog_name="dyn2tier_moe_nvfp4_fwht128_v6.cu",
        device=device,
    )


def _fwht128_cpu_ref(x: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal 128-point FWHT along last dim (matches ck_d2_warp_fwht128)."""
    orig = x.shape
    v = x.float().reshape(-1, orig[-1] // 128, 128)
    h = 1
    while h < 128:
        v = v.reshape(-1, 128 // (2 * h), 2, h)
        a = v[..., 0, :]
        b = v[..., 1, :]
        v = torch.stack([a + b, a - b], dim=-2).reshape(-1, 128)
        h *= 2
    return (v * (1.0 / (128.0 ** 0.5))).reshape(orig)


def _validate_weights(
    w4_qdata: torch.Tensor,
    w4_bscale: torch.Tensor,
    w4_gscale: torch.Tensor,
    st16_tiles: torch.Tensor,
    e_act: int,
    k_w4: int,
    k: int,
    ref_tensor: torch.Tensor,
) -> int:
    if k % 256 != 0:
        raise ValueError(f"Expected K divisible by 256, got K={k}")
    if not (0 <= k_w4 <= e_act):
        raise ValueError(f"k_w4={k_w4} out of range [0, {e_act}]")
    k_st = e_act - k_w4
    if k_w4 > 0:
        if w4_qdata.ndim != 3 or w4_qdata.dtype != torch.uint8:
            raise ValueError(
                f"Expected 3D uint8 w4_qdata [k_w4, N, K/2], got {tuple(w4_qdata.shape)} {w4_qdata.dtype}"
            )
        if w4_bscale.ndim != 3 or w4_bscale.dtype not in (torch.float8_e4m3fn, torch.uint8):
            raise ValueError(
                f"Expected 3D float8_e4m3fn/uint8 w4_bscale [k_w4, N, K/16], "
                f"got {tuple(w4_bscale.shape)} {w4_bscale.dtype}"
            )
        if w4_gscale.ndim != 1 or w4_gscale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(
                f"Expected 1D floating w4_gscale [k_w4], got {tuple(w4_gscale.shape)} {w4_gscale.dtype}"
            )
        n = int(w4_qdata.shape[1])
        if ref_tensor.is_cuda:
            assert_same_cuda_device(ref_tensor, w4_qdata, w4_bscale, w4_gscale)
        if w4_qdata.shape != (k_w4, n, k // 2) or w4_bscale.shape != (k_w4, n, k // 16) or w4_gscale.shape != (k_w4,):
            raise ValueError(f"NVFP4 shape mismatch: q={tuple(w4_qdata.shape)} bs={tuple(w4_bscale.shape)} gs={tuple(w4_gscale.shape)}")
    else:
        if st16_tiles.ndim != 4 or st16_tiles.dtype not in (torch.int32, torch.uint32):
            raise ValueError(
                f"Expected 4D int32/uint32 st16_tiles [k_st, N/16, K/256, 328], "
                f"got {tuple(st16_tiles.shape)} {st16_tiles.dtype}"
            )
        n = int(st16_tiles.shape[1]) * 16
        if ref_tensor.is_cuda:
            assert_same_cuda_device(ref_tensor, st16_tiles)
    if k_st > 0:
        if st16_tiles.ndim != 4 or st16_tiles.dtype not in (torch.int32, torch.uint32):
            raise ValueError(
                f"Expected 4D int32/uint32 st16_tiles [k_st, N/16, K/256, 328], "
                f"got {tuple(st16_tiles.shape)} {st16_tiles.dtype}"
            )
        if ref_tensor.is_cuda:
            assert_same_cuda_device(ref_tensor, st16_tiles)
        if st16_tiles.shape != (k_st, n // 16, k // 256, 328):
            raise ValueError(f"st16_tiles shape mismatch: got {tuple(st16_tiles.shape)}, expected {(k_st, n // 16, k // 256, 328)}")
    if n % 16 != 0:
        raise ValueError(f"Expected N divisible by 16, got N={n}")
    return n


def _fused_grid_x(e_act: int, k_w4: int, n: int, k: int) -> int:
    k_st = e_act - k_w4
    n_rt8 = n // 8
    n_rt16 = n // 16
    n_k256 = k // 256
    st_blks = k_st * (n_rt16 // 2) if (n_k256 == 2 and (n_rt16 % 2 == 0)) else k_st * n_rt16
    return k_w4 * n_rt8 + st_blks


def quant_act_k128_dual_i8_cuda(x: torch.Tensor, k_w4: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch dual-mode per-k128 INT8 quantizer: e<k_w4 unrotated, e>=k_w4 FWHT-128 rotated."""
    if not x.is_cuda:
        raise ValueError("quant_act_k128_dual_i8_cuda requires a CUDA tensor")
    if x.ndim != 3 or x.shape[-1] % 128 != 0:
        raise ValueError(f"Expected 3D [E_act, M, K] with K%128==0, got {tuple(x.shape)}")
    e_act, m, k = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if not (0 <= k_w4 <= e_act):
        raise ValueError(f"k_w4={k_w4} out of range [0, {e_act}]")
    with torch.cuda.device(x.device):
        x_f32 = _aligned_contiguous(x, 16, torch.float32)
        x_i8x4 = torch.empty((e_act, m, k // 4), dtype=torch.int32, device=x.device)
        x_sc = torch.empty((e_act, m, k // 128), dtype=torch.float32, device=x.device)
        if e_act == 0 or m == 0 or k == 0:
            return x_i8x4, x_sc
        mod = _get_dyn2tier_runtime(x.device)
        mod.launch(
            "ck_quant_act_k128_dual_i8",
            (_i32(e_act * m * (k // 128), "grid_x"), 1, 1),
            (32, 1, 1),
            [
                ctypes.c_uint64(x_f32.data_ptr()),
                ctypes.c_uint64(x_i8x4.data_ptr()),
                ctypes.c_uint64(x_sc.data_ptr()),
                ctypes.c_int32(_i32(e_act, "E_act")),
                ctypes.c_int32(_i32(k_w4, "k_w4")),
                ctypes.c_int32(_i32(m, "M")),
                ctypes.c_int32(_i32(k, "K")),
            ],
        )
    return x_i8x4, x_sc


def quant_act_k128_dual_i8_cpu(x: torch.Tensor, k_w4: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference for dual-mode per-k128 INT8 quantizer (FWHT-128 on e >= k_w4)."""
    if x.ndim != 3 or x.shape[-1] % 128 != 0:
        raise ValueError(f"Expected 3D [E_act, M, K] with K%128==0, got {tuple(x.shape)}")
    e_act, m, k = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    xf = x.float().clone()
    if k_w4 < e_act:
        xf[k_w4:] = _fwht128_cpu_ref(xf[k_w4:])
    xg = xf.reshape(e_act, m, k // 128, 128)
    am = xg.abs().amax(dim=-1)
    sc = torch.where(am > 0.0, am / 127.0, torch.zeros_like(am))
    inv_sc = torch.where(am > 0.0, 127.0 / am.clamp_min(1e-38), torch.zeros_like(am))
    q = torch.round(xg * inv_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    x_i8x4 = q.reshape(e_act, m, k // 4, 4).contiguous().view(torch.int32).reshape(e_act, m, k // 4)
    return x_i8x4, sc


def dyn2tier_moe_hybrid_m1_cuda(
    x: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_bscale: torch.Tensor,
    w4_gscale: torch.Tensor,
    st16_tiles: torch.Tensor,
    k_w4: int,
) -> torch.Tensor:
    """Single-launch M == 1 Hybrid GEMV: A16 (exact FP32) on NVFP4 + FWHT-128 DP4A (49 dB) on st16."""
    if not x.is_cuda:
        raise ValueError("dyn2tier_moe_hybrid_m1_cuda requires a CUDA tensor")
    if x.ndim != 3 or int(x.shape[1]) != 1:
        raise ValueError(f"Expected 3D x [E_act, 1, K], got {tuple(x.shape)}")
    e_act, k = int(x.shape[0]), int(x.shape[2])
    n = _validate_weights(w4_qdata, w4_bscale, w4_gscale, st16_tiles, e_act, k_w4, k, x)
    k_st = e_act - k_w4

    with torch.cuda.device(x.device):
        x_f32 = _aligned_contiguous(x, 16, torch.float32)
        y_out = torch.empty((e_act, 1, n), dtype=torch.float32, device=x.device)
        if e_act == 0 or n == 0:
            return y_out

        mod = _get_dyn2tier_runtime(x.device)
        if k_st > 0:
            x_st_i8x4 = torch.empty((k_st, k // 4), dtype=torch.int32, device=x.device)
            x_st_sc = torch.empty((k_st, k // 128), dtype=torch.float32, device=x.device)
            x_st_ptr = x_f32.data_ptr() + k_w4 * k * 4
            mod.launch(
                "ck_quant_act_st16_fwht_i8",
                (_i32(k_st * (k // 128), "grid_x"), 1, 1),
                (32, 1, 1),
                [
                    ctypes.c_uint64(x_st_ptr),
                    ctypes.c_uint64(x_st_i8x4.data_ptr()),
                    ctypes.c_uint64(x_st_sc.data_ptr()),
                    ctypes.c_int32(_i32(k_st, "k_st")),
                    ctypes.c_int32(_i32(k, "K")),
                ],
            )
        else:
            x_st_i8x4 = torch.empty((0,), dtype=torch.int32, device=x.device)
            x_st_sc = torch.empty((0,), dtype=torch.float32, device=x.device)

        w4_q_c = _aligned_contiguous(w4_qdata, 16)
        w4_bs_c = _aligned_contiguous(w4_bscale, 4)
        w4_gs_c = _aligned_contiguous(w4_gscale, 4, torch.float32)
        st_c = _aligned_contiguous(st16_tiles, 16)

        mod.launch(
            "ck_dyn2tier_moe_hybrid_m1",
            (_i32(_fused_grid_x(e_act, k_w4, n, k), "grid_x"), 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(x_f32.data_ptr()),
                ctypes.c_uint64(x_st_i8x4.data_ptr()),
                ctypes.c_uint64(x_st_sc.data_ptr()),
                ctypes.c_uint64(w4_q_c.data_ptr()),
                ctypes.c_uint64(w4_bs_c.data_ptr()),
                ctypes.c_uint64(w4_gs_c.data_ptr()),
                ctypes.c_uint64(st_c.data_ptr()),
                ctypes.c_uint64(y_out.data_ptr()),
                ctypes.c_int32(_i32(e_act, "E_act")),
                ctypes.c_int32(_i32(k_w4, "k_w4")),
                ctypes.c_int32(_i32(n, "N")),
                ctypes.c_int32(_i32(k, "K")),
            ],
        )
    return y_out


def dyn2tier_moe_a16_m1_cuda(
    x: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_bscale: torch.Tensor,
    w4_gscale: torch.Tensor,
    st16_tiles: torch.Tensor,
    k_w4: int,
) -> torch.Tensor:
    """Single-launch M == 1 strict Pure-A16 Dynamic 2-Tier MoE GEMV (zero A8 noise on both tiers)."""
    if not x.is_cuda:
        raise ValueError("dyn2tier_moe_a16_m1_cuda requires a CUDA tensor")
    if x.ndim != 3 or int(x.shape[1]) != 1:
        raise ValueError(f"Expected 3D x [E_act, 1, K], got {tuple(x.shape)}")
    e_act, k = int(x.shape[0]), int(x.shape[2])
    n = _validate_weights(w4_qdata, w4_bscale, w4_gscale, st16_tiles, e_act, k_w4, k, x)
    k_st = e_act - k_w4

    with torch.cuda.device(x.device):
        x_f32 = _aligned_contiguous(x, 16, torch.float32)
        y_out = torch.empty((e_act, 1, n), dtype=torch.float32, device=x.device)
        if e_act == 0 or n == 0:
            return y_out

        mod = _get_dyn2tier_runtime(x.device)
        if k_st > 0:
            x_st_rot = torch.empty((k_st, k), dtype=torch.float32, device=x.device)
            x_st_ptr = x_f32.data_ptr() + k_w4 * k * 4
            mod.launch(
                "ck_fwht128_f32",
                (_i32(k_st * (k // 128), "grid_x"), 1, 1),
                (32, 1, 1),
                [
                    ctypes.c_uint64(x_st_ptr),
                    ctypes.c_uint64(x_st_rot.data_ptr()),
                    ctypes.c_int32(_i32(k_st, "k_st")),
                    ctypes.c_int32(_i32(k, "K")),
                ],
            )
        else:
            x_st_rot = torch.empty((0,), dtype=torch.float32, device=x.device)

        w4_q_c = _aligned_contiguous(w4_qdata, 16)
        w4_bs_c = _aligned_contiguous(w4_bscale, 4)
        w4_gs_c = _aligned_contiguous(w4_gscale, 4, torch.float32)
        st_c = _aligned_contiguous(st16_tiles, 16)

        mod.launch(
            "ck_dyn2tier_moe_a16_m1",
            (_i32(_fused_grid_x(e_act, k_w4, n, k), "grid_x"), 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(x_f32.data_ptr()),
                ctypes.c_uint64(x_st_rot.data_ptr()),
                ctypes.c_uint64(w4_q_c.data_ptr()),
                ctypes.c_uint64(w4_bs_c.data_ptr()),
                ctypes.c_uint64(w4_gs_c.data_ptr()),
                ctypes.c_uint64(st_c.data_ptr()),
                ctypes.c_uint64(y_out.data_ptr()),
                ctypes.c_int32(_i32(e_act, "E_act")),
                ctypes.c_int32(_i32(k_w4, "k_w4")),
                ctypes.c_int32(_i32(n, "N")),
                ctypes.c_int32(_i32(k, "K")),
            ],
        )
    return y_out


def dyn2tier_moe_dp4a_ws_cuda(
    x: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_bscale: torch.Tensor,
    w4_gscale: torch.Tensor,
    st16_tiles: torch.Tensor,
    k_w4: int,
    *,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
    m1_mode: str = "hybrid",
) -> torch.Tensor:
    """Single-launch Wave-Balanced Weight-Stationary Dynamic 2-Tier MoE GEMV (NVFP4 + FWHT-128 st16x256).

    Smart dispatch at M == 1 (when pre-quantized `x_i8x4`/`x_sc` are not passed):
      - `m1_mode="hybrid"` (default): A16 on hot NVFP4 experts (zero outlier quant noise) +
        FWHT-128 A8-DP4A on cold st16 experts (49 dB SQNR, fastest single-launch path).
      - `m1_mode="a16"`: strict FP32 activations on both tiers.
      - `m1_mode="a8"`: per-k128 INT8 DP4A on both tiers.
    At M >= 2 (or when `x_i8x4`/`x_sc` are passed): single-launch Weight-Stationary DP4A (`M=1,2,4,8`).
    """
    if x_i8x4 is None and x_sc is None and x.ndim == 3 and int(x.shape[1]) == 1:
        if m1_mode == "hybrid":
            return dyn2tier_moe_hybrid_m1_cuda(x, w4_qdata, w4_bscale, w4_gscale, st16_tiles, k_w4)
        if m1_mode == "a16":
            return dyn2tier_moe_a16_m1_cuda(x, w4_qdata, w4_bscale, w4_gscale, st16_tiles, k_w4)

    if x_i8x4 is None or x_sc is None:
        x_i8x4, x_sc = quant_act_k128_dual_i8_cuda(x, k_w4=k_w4)
    if x_i8x4.ndim != 3 or x_i8x4.dtype != torch.int32:
        raise ValueError(f"Expected 3D int32 x_i8x4 [E_act, M, K/4], got {tuple(x_i8x4.shape)} {x_i8x4.dtype}")
    e_act, m_total, k4 = int(x_i8x4.shape[0]), int(x_i8x4.shape[1]), int(x_i8x4.shape[2])
    k = k4 * 4
    if x_sc.shape != (e_act, m_total, k // 128) or x_sc.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(
            f"Expected floating x_sc {(e_act, m_total, k // 128)}, got {tuple(x_sc.shape)} {x_sc.dtype}"
        )
    n = _validate_weights(w4_qdata, w4_bscale, w4_gscale, st16_tiles, e_act, k_w4, k, x_i8x4)
    assert_same_cuda_device(x_i8x4, x_sc)

    with torch.cuda.device(x_i8x4.device):
        x_i8x4_c = _aligned_contiguous(x_i8x4, 16)
        x_sc_c = _aligned_contiguous(x_sc, 4, torch.float32)
        w4_q_c = _aligned_contiguous(w4_qdata, 16)
        w4_bs_c = _aligned_contiguous(w4_bscale, 4)
        w4_gs_c = _aligned_contiguous(w4_gscale, 4, torch.float32)
        st_c = _aligned_contiguous(st16_tiles, 16)

        y_out = torch.empty((e_act, m_total, n), dtype=torch.float32, device=x_i8x4.device)
        if e_act == 0 or m_total == 0 or n == 0:
            return y_out

        mod = _get_dyn2tier_runtime(x_i8x4.device)
        grid = (_i32(_fused_grid_x(e_act, k_w4, n, k), "grid_x"), 1, 1)
        m_off = 0
        while m_off < m_total:
            rem = m_total - m_off
            if rem >= 8:
                step, kname = 8, "ck_dyn2tier_moe_dp4a_ws_m8"
            elif rem >= 4:
                step, kname = 4, "ck_dyn2tier_moe_dp4a_ws_m4"
            elif rem >= 2:
                step, kname = 2, "ck_dyn2tier_moe_dp4a_ws_m2"
            else:
                step, kname = 1, "ck_dyn2tier_moe_dp4a_ws_m1"
            mod.launch(
                kname,
                grid,
                (128, 1, 1),
                [
                    ctypes.c_uint64(x_i8x4_c.data_ptr()),
                    ctypes.c_uint64(x_sc_c.data_ptr()),
                    ctypes.c_uint64(w4_q_c.data_ptr()),
                    ctypes.c_uint64(w4_bs_c.data_ptr()),
                    ctypes.c_uint64(w4_gs_c.data_ptr()),
                    ctypes.c_uint64(st_c.data_ptr()),
                    ctypes.c_uint64(y_out.data_ptr()),
                    ctypes.c_int32(_i32(e_act, "E_act")),
                    ctypes.c_int32(_i32(k_w4, "k_w4")),
                    ctypes.c_int32(_i32(m_total, "M_total")),
                    ctypes.c_int32(_i32(m_off, "m_off")),
                    ctypes.c_int32(_i32(n, "N")),
                    ctypes.c_int32(_i32(k, "K")),
                ],
            )
            m_off += step
    return y_out


def _dequant_st16_tiles_ref(st16_tiles: torch.Tensor, *, inverse_fwht: bool = False) -> torch.Tensor:
    """Exact vectorized Irwin-Hall decode of st16x256 super-tiles [E, N/16, K/256, 328] -> [E, N, K] float32."""
    import numpy as np

    with np.errstate(over="ignore"):
        t = st16_tiles.detach().cpu().numpy().view(np.uint32)
        e_num, n_rt, n_k256, _ = t.shape
        n, k = n_rt * 16, n_k256 * 256
        sc_u16 = t[..., 320:328].view(np.uint16)
        scales = (sc_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

        ws = np.empty((e_num, n_rt, n_k256, 32, 10), dtype=np.uint32)
        ws[..., 0:4] = t[..., 0:128].reshape(e_num, n_rt, n_k256, 32, 4)
        ws[..., 4:8] = t[..., 128:256].reshape(e_num, n_rt, n_k256, 32, 4)
        ws[..., 8:10] = t[..., 256:320].reshape(e_num, n_rt, n_k256, 32, 2)

        state = np.zeros((e_num, n_rt, n_k256, 32), dtype=np.uint32)
        decoded = np.empty((e_num, n_rt, n_k256, 32, 128), dtype=np.float32)
        c_mul = np.uint32(0x9E3779B9)
        for s in range(32):
            bit = s * 10
            wi = bit >> 5
            sh = bit & 31
            lo = ws[..., wi] >> np.uint32(sh)
            if sh <= 22:
                b10 = lo & np.uint32(0x3FF)
            else:
                b10 = (lo | (ws[..., wi + 1] << np.uint32(32 - sh))) & np.uint32(0x3FF)
            idx0 = ((state << np.uint32(5)) | (b10 & np.uint32(0x1F))) & np.uint32(0x1FFF)
            idx1 = (((idx0 & np.uint32(0xFF)) << np.uint32(5)) | (b10 >> np.uint32(5))) & np.uint32(0x1FFF)
            state = idx1 & np.uint32(0xFF)

            for sub_i, idx in ((0, idx0), (2, idx1)):
                m = idx * c_mul
                h = m ^ (m >> np.uint32(13))
                s2 = (h & np.uint32(0x0F0F0F0F)) + ((h >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
                u6 = (s2 & np.uint32(0x00FF00FF)) + ((s2 >> np.uint32(8)) & np.uint32(0x00FF00FF))
                v0 = (u6 & np.uint32(0xFFFF)).astype(np.int32) - 30
                v1 = ((u6 >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.int32) - 30
                decoded[..., s * 4 + sub_i + 0] = v0.astype(np.float32)
                decoded[..., s * 4 + sub_i + 1] = v1.astype(np.float32)

        decoded = decoded.reshape(e_num, n_rt, n_k256, 16, 2, 128) * scales[..., :, None, None]
        out = np.transpose(decoded, (0, 1, 3, 2, 4, 5)).reshape(e_num, n, k)
    res = torch.from_numpy(out).to(st16_tiles.device)
    return _fwht128_cpu_ref(res.cpu()).to(st16_tiles.device) if inverse_fwht else res


def dyn2tier_moe_a16_m1_cpu(
    x: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_bscale: torch.Tensor,
    w4_gscale: torch.Tensor,
    st16_tiles: torch.Tensor,
    k_w4: int,
) -> torch.Tensor:
    """Exact CPU reference matching dyn2tier_moe_a16_m1_cuda (FP32 activations, zero A8 noise)."""
    e_act, m_total = int(x.shape[0]), int(x.shape[1])
    n = int(w4_qdata.shape[1]) if k_w4 > 0 else int(st16_tiles.shape[1]) * 16
    xf = x.float()
    y_out = torch.empty((e_act, m_total, n), dtype=torch.float32, device=x.device)
    if k_w4 > 0:
        w4_f = _dequant_nvfp4_ref(w4_qdata, w4_bscale, w4_gscale)
        y_out[:k_w4] = torch.bmm(xf[:k_w4], w4_f.transpose(1, 2))
    if e_act - k_w4 > 0:
        x_rot = _fwht128_cpu_ref(xf[k_w4:])
        st_f = _dequant_st16_tiles_ref(st16_tiles, inverse_fwht=False)
        y_out[k_w4:] = torch.bmm(x_rot, st_f.transpose(1, 2))
    return y_out


def dyn2tier_moe_hybrid_m1_cpu(
    x: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_bscale: torch.Tensor,
    w4_gscale: torch.Tensor,
    st16_tiles: torch.Tensor,
    k_w4: int,
) -> torch.Tensor:
    """Exact CPU reference matching dyn2tier_moe_hybrid_m1_cuda (A16 on NVFP4 + FWHT-128 A8 on st16)."""
    e_act, m_total, k = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    n = int(w4_qdata.shape[1]) if k_w4 > 0 else int(st16_tiles.shape[1]) * 16
    xf = x.float()
    y_out = torch.empty((e_act, m_total, n), dtype=torch.float32, device=x.device)
    if k_w4 > 0:
        w4_f = _dequant_nvfp4_ref(w4_qdata, w4_bscale, w4_gscale)
        y_out[:k_w4] = torch.bmm(xf[:k_w4], w4_f.transpose(1, 2))
    if e_act - k_w4 > 0:
        xi_st, xs_st = quant_act_k128_dual_i8_cpu(xf[k_w4:], k_w4=0)
        xq = xi_st.contiguous().view(torch.int8).reshape(e_act - k_w4, m_total, k // 128, 128).float()
        x_deq = (xq * xs_st.float().unsqueeze(-1)).reshape(e_act - k_w4, m_total, k)
        st_f = _dequant_st16_tiles_ref(st16_tiles, inverse_fwht=False)
        y_out[k_w4:] = torch.bmm(x_deq, st_f.transpose(1, 2))
    return y_out


def dyn2tier_moe_dp4a_ws_cpu(
    x: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_bscale: torch.Tensor,
    w4_gscale: torch.Tensor,
    st16_tiles: torch.Tensor,
    k_w4: int,
    *,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
    m1_mode: str = "hybrid",
) -> torch.Tensor:
    """Exact CPU reference matching dyn2tier_moe_dp4a_ws_cuda."""
    if x_i8x4 is None and x_sc is None and x.ndim == 3 and int(x.shape[1]) == 1:
        if m1_mode == "hybrid":
            return dyn2tier_moe_hybrid_m1_cpu(x, w4_qdata, w4_bscale, w4_gscale, st16_tiles, k_w4)
        if m1_mode == "a16":
            return dyn2tier_moe_a16_m1_cpu(x, w4_qdata, w4_bscale, w4_gscale, st16_tiles, k_w4)
    if x_i8x4 is None or x_sc is None:
        x_i8x4, x_sc = quant_act_k128_dual_i8_cpu(x, k_w4=k_w4)
    e_act, m_total, k4 = x_i8x4.shape
    k = k4 * 4
    xq = x_i8x4.contiguous().view(torch.int8).reshape(e_act, m_total, k // 128, 128).float()
    x_deq = (xq * x_sc.float().unsqueeze(-1)).reshape(e_act, m_total, k)
    n = int(w4_qdata.shape[1]) if k_w4 > 0 else int(st16_tiles.shape[1]) * 16
    y_out = torch.empty((e_act, m_total, n), dtype=torch.float32, device=x_i8x4.device)
    if k_w4 > 0:
        w4_f = _dequant_nvfp4_ref(w4_qdata, w4_bscale, w4_gscale)
        y_out[:k_w4] = torch.bmm(x_deq[:k_w4], w4_f.transpose(1, 2))
    if e_act - k_w4 > 0:
        st_f = _dequant_st16_tiles_ref(st16_tiles, inverse_fwht=False)
        y_out[k_w4:] = torch.bmm(x_deq[k_w4:], st_f.transpose(1, 2))
    return y_out


register_nvrtc_op(
    "quant_act_k128_dual_i8",
    cuda_fn=quant_act_k128_dual_i8_cuda,
    cpu_fn=quant_act_k128_dual_i8_cpu,
    cuda_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cuda"},
    ),
    cpu_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cpu"},
    ),
)

register_nvrtc_op(
    "dyn2tier_moe_a16_m1",
    cuda_fn=dyn2tier_moe_a16_m1_cuda,
    cpu_fn=dyn2tier_moe_a16_m1_cpu,
    cuda_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cuda"},
    ),
    cpu_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cpu"},
    ),
)

register_nvrtc_op(
    "dyn2tier_moe_hybrid_m1",
    cuda_fn=dyn2tier_moe_hybrid_m1_cuda,
    cpu_fn=dyn2tier_moe_hybrid_m1_cpu,
    cuda_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cuda"},
    ),
    cpu_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cpu"},
    ),
)

register_nvrtc_op(
    "dyn2tier_moe_dp4a_ws",
    cuda_fn=dyn2tier_moe_dp4a_ws_cuda,
    cpu_fn=dyn2tier_moe_dp4a_ws_cpu,
    cuda_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cuda"},
    ),
    cpu_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cpu"},
    ),
)


# =============================================================================
# Single-Launch Variable-m_e Grouped Dynamic 2-Tier MoE Kernels (v7-grouped)
# =============================================================================
_DYN2TIER_GROUPED_MODULE_KEY = "comfy_kitchen.nvrtc.dyn2tier_moe_grouped_nvfp4_fwht128.v2"

DYN2TIER_MOE_GROUPED_NVRTC_SRC = r"""
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef long long int64_t;

static __device__ __forceinline__ float ck_d2g_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

static __device__ __forceinline__ uint16_t ck_d2g_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float ck_d2g_e4m3_to_f32(uint32_t u8) {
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
}

static __device__ __forceinline__ int32_t ck_d2g_dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ int32_t ck_d2g_round_clamp_i8(float v) {
    int32_t q = __float2int_rn(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

static __device__ __forceinline__ float ck_d2g_silu_mul(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

static __device__ __forceinline__ int32_t ck_d2g_e2m1_4nib_to_s8x4(uint32_t p16) {
    uint32_t p_mag = p16 & 0x7777u;
    uint32_t pos4 = __byte_perm(0x03020100u, 0x0C080604u, p_mag);
    uint32_t neg4 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, p_mag);
    uint32_t s_lo = ((p16 & 0x0008u) >> 3)
                  | ((p16 & 0x0080u) << 1)
                  | ((p16 & 0x0800u) << 5)
                  | ((p16 & 0x8000u) << 9);
    uint32_t mask = s_lo * 0xFFu;
    return (int32_t)((neg4 & mask) | (pos4 & ~mask));
}

static __device__ __forceinline__ void ck_d2g_warp_fwht128(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        bool hi = ((lane & mask) != 0);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    const float inv_s = 0.08838834764831845f; // 1 / sqrt(128)
    v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
}

static __device__ __forceinline__ uint32_t ck_d2g_ih_u6x2(uint32_t idx13) {
    uint32_t m  = (idx13 & 0x1FFFu) * 0x9E3779B9u;
    uint32_t h  = m ^ (m >> 13);
    uint32_t s2 = (h & 0x0F0F0F0Fu) + ((h >> 4) & 0x0F0F0F0Fu);
    return (s2 & 0x00FF00FFu) + ((s2 >> 8) & 0x00FF00FFu);
}

static __device__ __forceinline__ int32_t ck_d2g_ih_s8x4(uint32_t idx0, uint32_t idx1) {
    uint32_t a = ck_d2g_ih_u6x2(idx0) + 0x00E200E2u;
    uint32_t b = ck_d2g_ih_u6x2(idx1) + 0x00E200E2u;
    return (int32_t)__byte_perm(a, b, 0x6420u);
}

static __device__ __forceinline__ uint32_t ck_d2g_st16_get_b10(const uint32_t ws[10], int s) {
    int bit = s * 10;
    int wi = bit >> 5;
    int sh = bit & 31;
    uint32_t lo = ws[wi] >> sh;
    if (sh <= 22) return lo & 0x3FFu;
    return (lo | (ws[wi + 1] << (32 - sh))) & 0x3FFu;
}

static __device__ __forceinline__ void ck_d2g_load_st16_ws(
    const uint32_t* __restrict__ src, int lane, uint32_t ws[10]
) {
    uint4 v0 = __ldg(reinterpret_cast<const uint4*>(src + lane * 4));
    uint4 v1 = __ldg(reinterpret_cast<const uint4*>(src + 128 + lane * 4));
    uint2 v2 = __ldg(reinterpret_cast<const uint2*>(src + 256 + lane * 2));
    ws[0] = v0.x; ws[1] = v0.y; ws[2] = v0.z; ws[3] = v0.w;
    ws[4] = v1.x; ws[5] = v1.y; ws[6] = v1.z; ws[7] = v1.w;
    ws[8] = v2.x; ws[9] = v2.y;
}

template<bool OUT_BF16>
static __device__ __forceinline__ void ck_d2g_store_y(void* y_out, int64_t idx, float val) {
    if (OUT_BF16) {
        reinterpret_cast<uint16_t*>(y_out)[idx] = ck_d2g_f32_to_bf16(val);
    } else {
        reinterpret_cast<float*>(y_out)[idx] = val;
    }
}

// 1a. Single-launch grouped activation quantizer (FP32 input):
//     row < expert_offsets[k_w4] -> unrotated per-k128 INT8 (NVFP4 tier)
//     row >= expert_offsets[k_w4] -> in-register FWHT-128 + per-k128 INT8 (st16 tier)
extern "C" __global__ void __launch_bounds__(32, 8)
ck_quant_act_k128_grouped_i8(
    const float*   __restrict__ x_f32,          // [T, K]
    const int32_t* __restrict__ expert_offsets, // [E_uniq + 1]
    int32_t*       __restrict__ x_i8x4,         // [T, K/4]
    float*         __restrict__ x_sc,           // [T, K/128]
    int32_t T,
    int32_t k_w4,
    int32_t K
) {
    const int n_g128 = K >> 7;
    const int grp_idx = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int row = grp_idx / n_g128;
    const int g = grp_idx - row * n_g128;
    if (row >= T || g >= n_g128) return;

    int w4_tok_end = (k_w4 > 0 && expert_offsets != nullptr) ? __ldg(expert_offsets + k_w4) : 0;
    if (w4_tok_end < 0) w4_tok_end = 0;
    if (w4_tok_end > T) w4_tok_end = T;
    const int k0 = g * 128 + lane * 4;
    const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32 + (int64_t)row * (int64_t)K + k0));
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
    if (row >= w4_tok_end) ck_d2g_warp_fwht128(v0, v1, v2, v3, lane);

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }
    float sc = 0.0f, inv_sc = 0.0f;
    if (am > 0.0f) { sc = am * (1.0f / 127.0f); inv_sc = 127.0f / am; }

    int32_t packed = (ck_d2g_round_clamp_i8(v0 * inv_sc) & 0xFF)
                   | ((ck_d2g_round_clamp_i8(v1 * inv_sc) & 0xFF) << 8)
                   | ((ck_d2g_round_clamp_i8(v2 * inv_sc) & 0xFF) << 16)
                   | ((ck_d2g_round_clamp_i8(v3 * inv_sc) & 0xFF) << 24);
    x_i8x4[(int64_t)row * (int64_t)(K >> 2) + (int64_t)(g * 32 + lane)] = packed;
    if (lane == 0) x_sc[(int64_t)row * (int64_t)n_g128 + (int64_t)g] = sc;
}

// 1b. Single-launch grouped activation quantizer (BF16 input, zero FP32 cast buffer!)
extern "C" __global__ void __launch_bounds__(32, 8)
ck_quant_act_k128_grouped_bf16_i8(
    const uint16_t* __restrict__ x_bf16,         // [T, K]
    const int32_t*  __restrict__ expert_offsets, // [E_uniq + 1]
    int32_t*        __restrict__ x_i8x4,         // [T, K/4]
    float*          __restrict__ x_sc,           // [T, K/128]
    int32_t T,
    int32_t k_w4,
    int32_t K
) {
    const int n_g128 = K >> 7;
    const int grp_idx = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int row = grp_idx / n_g128;
    const int g = grp_idx - row * n_g128;
    if (row >= T || g >= n_g128) return;

    int w4_tok_end = (k_w4 > 0 && expert_offsets != nullptr) ? __ldg(expert_offsets + k_w4) : 0;
    if (w4_tok_end < 0) w4_tok_end = 0;
    if (w4_tok_end > T) w4_tok_end = T;
    const int k0 = g * 128 + lane * 4;
    const uint2 xb = __ldg(reinterpret_cast<const uint2*>(x_bf16 + (int64_t)row * (int64_t)K + k0));
    float v0 = ck_d2g_bf16_to_f32((uint16_t)(xb.x & 0xFFFFu));
    float v1 = ck_d2g_bf16_to_f32((uint16_t)(xb.x >> 16));
    float v2 = ck_d2g_bf16_to_f32((uint16_t)(xb.y & 0xFFFFu));
    float v3 = ck_d2g_bf16_to_f32((uint16_t)(xb.y >> 16));
    if (row >= w4_tok_end) ck_d2g_warp_fwht128(v0, v1, v2, v3, lane);

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }
    float sc = 0.0f, inv_sc = 0.0f;
    if (am > 0.0f) { sc = am * (1.0f / 127.0f); inv_sc = 127.0f / am; }

    int32_t packed = (ck_d2g_round_clamp_i8(v0 * inv_sc) & 0xFF)
                   | ((ck_d2g_round_clamp_i8(v1 * inv_sc) & 0xFF) << 8)
                   | ((ck_d2g_round_clamp_i8(v2 * inv_sc) & 0xFF) << 16)
                   | ((ck_d2g_round_clamp_i8(v3 * inv_sc) & 0xFF) << 24);
    x_i8x4[(int64_t)row * (int64_t)(K >> 2) + (int64_t)(g * 32 + lane)] = packed;
    if (lane == 0) x_sc[(int64_t)row * (int64_t)n_g128 + (int64_t)g] = sc;
}

// 1c. Single-launch fused SwiGLU -> per-k128 INT8 / FWHT-128 quantizer (FP32 gate_up [T, 2*K]):
//     Eliminates standalone SwiGLU launch + [T, K] intermediate HBM write/read round-trip.
//     row < expert_offsets[k_w4]  -> silu(gate)*up -> unrotated per-k128 INT8 (NVFP4 tier)
//     row >= expert_offsets[k_w4] -> silu(gate)*up -> in-register FWHT-128 -> per-k128 INT8 (st16 tier)
extern "C" __global__ void __launch_bounds__(32, 8)
ck_dyn2tier_swiglu_quant_k128_grouped_i8(
    const float*   __restrict__ gate_up,        // [T, 2*K]
    const int32_t* __restrict__ expert_offsets, // [E_uniq + 1]
    int32_t*       __restrict__ x_i8x4,         // [T, K/4]
    float*         __restrict__ x_sc,           // [T, K/128]
    int32_t T,
    int32_t k_w4,
    int32_t K
) {
    const int n_g128 = K >> 7;
    const int grp_idx = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int row = grp_idx / n_g128;
    const int g = grp_idx - row * n_g128;
    if (row >= T || g >= n_g128) return;

    int w4_tok_end = (k_w4 > 0 && expert_offsets != nullptr) ? __ldg(expert_offsets + k_w4) : 0;
    if (w4_tok_end < 0) w4_tok_end = 0;
    if (w4_tok_end > T) w4_tok_end = T;
    const int k0 = g * 128 + lane * 4;
    const int64_t row_base = (int64_t)row * (int64_t)(K << 1);
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate_up + row_base + k0));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(gate_up + row_base + K + k0));
    float v0 = ck_d2g_silu_mul(gv.x, uv.x);
    float v1 = ck_d2g_silu_mul(gv.y, uv.y);
    float v2 = ck_d2g_silu_mul(gv.z, uv.z);
    float v3 = ck_d2g_silu_mul(gv.w, uv.w);
    if (row >= w4_tok_end) ck_d2g_warp_fwht128(v0, v1, v2, v3, lane);

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }
    float sc = 0.0f, inv_sc = 0.0f;
    if (am > 0.0f) { sc = am * (1.0f / 127.0f); inv_sc = 127.0f / am; }

    int32_t packed = (ck_d2g_round_clamp_i8(v0 * inv_sc) & 0xFF)
                   | ((ck_d2g_round_clamp_i8(v1 * inv_sc) & 0xFF) << 8)
                   | ((ck_d2g_round_clamp_i8(v2 * inv_sc) & 0xFF) << 16)
                   | ((ck_d2g_round_clamp_i8(v3 * inv_sc) & 0xFF) << 24);
    x_i8x4[(int64_t)row * (int64_t)(K >> 2) + (int64_t)(g * 32 + lane)] = packed;
    if (lane == 0) x_sc[(int64_t)row * (int64_t)n_g128 + (int64_t)g] = sc;
}

// 1d. Single-launch fused SwiGLU -> per-k128 INT8 / FWHT-128 quantizer (BF16 gate_up [T, 2*K]):
extern "C" __global__ void __launch_bounds__(32, 8)
ck_dyn2tier_swiglu_quant_k128_grouped_bf16_i8(
    const uint16_t* __restrict__ gate_up,        // [T, 2*K]
    const int32_t*  __restrict__ expert_offsets, // [E_uniq + 1]
    int32_t*        __restrict__ x_i8x4,         // [T, K/4]
    float*          __restrict__ x_sc,           // [T, K/128]
    int32_t T,
    int32_t k_w4,
    int32_t K
) {
    const int n_g128 = K >> 7;
    const int grp_idx = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int row = grp_idx / n_g128;
    const int g = grp_idx - row * n_g128;
    if (row >= T || g >= n_g128) return;

    int w4_tok_end = (k_w4 > 0 && expert_offsets != nullptr) ? __ldg(expert_offsets + k_w4) : 0;
    if (w4_tok_end < 0) w4_tok_end = 0;
    if (w4_tok_end > T) w4_tok_end = T;
    const int k0 = g * 128 + lane * 4;
    const int64_t row_base = (int64_t)row * (int64_t)(K << 1);
    const uint2 gb = __ldg(reinterpret_cast<const uint2*>(gate_up + row_base + k0));
    const uint2 ub = __ldg(reinterpret_cast<const uint2*>(gate_up + row_base + K + k0));
    float v0 = ck_d2g_silu_mul(ck_d2g_bf16_to_f32((uint16_t)(gb.x & 0xFFFFu)), ck_d2g_bf16_to_f32((uint16_t)(ub.x & 0xFFFFu)));
    float v1 = ck_d2g_silu_mul(ck_d2g_bf16_to_f32((uint16_t)(gb.x >> 16)),      ck_d2g_bf16_to_f32((uint16_t)(ub.x >> 16)));
    float v2 = ck_d2g_silu_mul(ck_d2g_bf16_to_f32((uint16_t)(gb.y & 0xFFFFu)), ck_d2g_bf16_to_f32((uint16_t)(ub.y & 0xFFFFu)));
    float v3 = ck_d2g_silu_mul(ck_d2g_bf16_to_f32((uint16_t)(gb.y >> 16)),      ck_d2g_bf16_to_f32((uint16_t)(ub.y >> 16)));
    if (row >= w4_tok_end) ck_d2g_warp_fwht128(v0, v1, v2, v3, lane);

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }
    float sc = 0.0f, inv_sc = 0.0f;
    if (am > 0.0f) { sc = am * (1.0f / 127.0f); inv_sc = 127.0f / am; }

    int32_t packed = (ck_d2g_round_clamp_i8(v0 * inv_sc) & 0xFF)
                   | ((ck_d2g_round_clamp_i8(v1 * inv_sc) & 0xFF) << 8)
                   | ((ck_d2g_round_clamp_i8(v2 * inv_sc) & 0xFF) << 16)
                   | ((ck_d2g_round_clamp_i8(v3 * inv_sc) & 0xFF) << 24);
    x_i8x4[(int64_t)row * (int64_t)(K >> 2) + (int64_t)(g * 32 + lane)] = packed;
    if (lane == 0) x_sc[(int64_t)row * (int64_t)n_g128 + (int64_t)g] = sc;
}

// =========================================================================
// 2. Single-Launch Variable-m_e Grouped Weight-Stationary DP4A Kernel
//    - LPT CTA scheduling: st16x256 CTAs first (blk < st_blks), 8-row NVFP4 backfill
//    - CSR expert_offsets[E_uniq+1] + optional indirect expert_ids[E_uniq]
//    - Zero wasted work on m_e == 0, fast specialized m_e == 1 / m_e == 2 / chunk-4 loops
//    - Vectorized 128-bit uint4 + 2-tile K==512 on st16, 128-bit uint4 + uint16_t bscale
//      + int4 + PRMT on NVFP4 (half-warp K<=512 weight-in-reg + full-warp 2-row K>=1024), 0 spills
//    - On-device dynamic bounds checks for expert_offsets and tier-local expert_ids (graph-safe)
// =========================================================================
template<bool OUT_BF16>
static __device__ __forceinline__ void ck_dyn2tier_grouped_ws_body(
    const int32_t*  __restrict__ x_i8x4,         // [T, K/4]
    const float*    __restrict__ x_sc,           // [T, K/128]
    const int32_t*  __restrict__ expert_offsets, // [E_uniq + 1]
    const int32_t*  __restrict__ expert_ids,     // [E_uniq] or nullptr
    const uint32_t* __restrict__ W4_qdata,       // [E_w4_slab, N, K/8]
    const uint8_t*  __restrict__ W4_bscale,      // [E_w4_slab, N, K/16]
    const float*    __restrict__ W4_gscale,      // [E_w4_slab]
    const uint32_t* __restrict__ Tiles,          // [E_st_slab, N/16, K/256, 328]
    void*           __restrict__ y_out,          // [T, N] float32 or bf16
    int32_t E_uniq,
    int32_t k_w4,
    int32_t N,
    int32_t K,
    int32_t T,
    int32_t E_w4_slab,
    int32_t E_st_slab
) {
    __shared__ float smem[4][4][16];
    const int n_rt8    = N >> 3;
    const int n_rt16   = N >> 4;
    const int n_k256_g = K >> 8;
    const int k_st_g   = E_uniq - k_w4;
    const bool two_tile_g = (n_k256_g == 2) && ((n_rt16 & 1) == 0);
    const int st_blks  = two_tile_g ? (k_st_g * (n_rt16 >> 1)) : (k_st_g * n_rt16);
    const int blk      = (int)blockIdx.x;
    const int warp     = (int)(threadIdx.x >> 5);
    const int lane     = (int)(threadIdx.x & 31);
    const int k4       = K >> 2;
    const int n_g128   = K >> 7;

    if (blk >= st_blks) {
        const int w4_blk = blk - st_blks;
        const int e      = w4_blk / n_rt8;
        const int rt8    = w4_blk - e * n_rt8;
        if (e >= k_w4 || rt8 >= n_rt8) return;

        const int off0 = __ldg(expert_offsets + e);
        const int off1 = __ldg(expert_offsets + e + 1);
        const int m_e  = off1 - off0;
        if (m_e <= 0 || off0 < 0 || off1 > T) return;

        const int w4_id = (expert_ids != nullptr) ? __ldg(expert_ids + e) : e;
        if (w4_id < 0 || w4_id >= E_w4_slab) return;
        const int n_k32 = K >> 5;
        const float gs_half = __ldg(W4_gscale + w4_id) * 0.5f;

        if (n_k32 <= 16) {
            // Half-warp 128-bit uint4 path for K <= 512 (100% warp active at K == 512 down_proj):
            // lanes 0..15 compute row0, lanes 16..31 compute row1; weights stay in registers across all m_e tokens!
            const int row_hw = rt8 * 8 + warp * 2 + (lane >> 4);
            const int g32 = lane & 15;
            const uint4* wr_hw = reinterpret_cast<const uint4*>(W4_qdata) + ((int64_t)w4_id * N + row_hw) * (int64_t)n_k32;
            const uint16_t* sr_hw = reinterpret_cast<const uint16_t*>(W4_bscale) + ((int64_t)w4_id * N + row_hw) * (int64_t)n_k32;
            const bool active = (g32 < n_k32);
            uint4 p = active ? __ldg(wr_hw + g32) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sb = active ? (uint32_t)__ldg(sr_hw + g32) : 0u;
            float wsc_lo = active ? ck_d2g_e4m3_to_f32(sb & 0xFFu) * gs_half : 0.0f;
            float wsc_hi = active ? ck_d2g_e4m3_to_f32(sb >> 8) * gs_half : 0.0f;
            int32_t a0 = ck_d2g_e2m1_4nib_to_s8x4(p.x & 0xFFFFu);
            int32_t a1 = ck_d2g_e2m1_4nib_to_s8x4(p.x >> 16);
            int32_t a2 = ck_d2g_e2m1_4nib_to_s8x4(p.y & 0xFFFFu);
            int32_t a3 = ck_d2g_e2m1_4nib_to_s8x4(p.y >> 16);
            int32_t b0 = ck_d2g_e2m1_4nib_to_s8x4(p.z & 0xFFFFu);
            int32_t b1 = ck_d2g_e2m1_4nib_to_s8x4(p.z >> 16);
            int32_t b2 = ck_d2g_e2m1_4nib_to_s8x4(p.w & 0xFFFFu);
            int32_t b3 = ck_d2g_e2m1_4nib_to_s8x4(p.w >> 16);
            const int g128 = g32 >> 2;
            const int g16_lo = g32 << 1;

            for (int t = 0; t < m_e; ++t) {
                float acc = 0.0f;
                if (active) {
                    const int4* xr_i4 = reinterpret_cast<const int4*>(x_i8x4 + (int64_t)(off0 + t) * (int64_t)k4);
                    float xsc_val = __ldg(x_sc + (int64_t)(off0 + t) * (int64_t)n_g128 + g128);
                    int4 xv0 = __ldg(xr_i4 + g16_lo);
                    int32_t d0 = ck_d2g_dp4a(a0, xv0.x, 0);
                    d0 = ck_d2g_dp4a(a1, xv0.y, d0);
                    d0 = ck_d2g_dp4a(a2, xv0.z, d0);
                    d0 = ck_d2g_dp4a(a3, xv0.w, d0);
                    acc = fmaf((float)d0, wsc_lo * xsc_val, acc);
                    int4 xv1 = __ldg(xr_i4 + g16_lo + 1);
                    int32_t d1 = ck_d2g_dp4a(b0, xv1.x, 0);
                    d1 = ck_d2g_dp4a(b1, xv1.y, d1);
                    d1 = ck_d2g_dp4a(b2, xv1.z, d1);
                    d1 = ck_d2g_dp4a(b3, xv1.w, d1);
                    acc = fmaf((float)d1, wsc_hi * xsc_val, acc);
                }
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
                }
                if ((lane & 15) == 0) {
                    ck_d2g_store_y<OUT_BF16>(y_out, (int64_t)(off0 + t) * (int64_t)N + row_hw, acc);
                }
            }
        } else {
            // Full-warp 128-bit uint4 2-row weight-stationary path for K >= 1024 (gate_up_proj):
            // 32 nibbles + 2x FP8 bscales per coalesced __ldg, sharing x_sc across both 16-weight halves.
            const int row0 = rt8 * 8 + warp * 2;
            const int row1 = row0 + 1;
            const uint4* wr0_u4 = reinterpret_cast<const uint4*>(W4_qdata) + ((int64_t)w4_id * N + row0) * (int64_t)n_k32;
            const uint4* wr1_u4 = reinterpret_cast<const uint4*>(W4_qdata) + ((int64_t)w4_id * N + row1) * (int64_t)n_k32;
            const uint16_t* sr0_u16 = reinterpret_cast<const uint16_t*>(W4_bscale) + ((int64_t)w4_id * N + row0) * (int64_t)n_k32;
            const uint16_t* sr1_u16 = reinterpret_cast<const uint16_t*>(W4_bscale) + ((int64_t)w4_id * N + row1) * (int64_t)n_k32;

            if (m_e == 1) {
                const int4* xr0 = reinterpret_cast<const int4*>(x_i8x4 + (int64_t)off0 * (int64_t)k4);
                const float* xs0 = x_sc + (int64_t)off0 * (int64_t)n_g128;
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int g32 = lane; g32 < n_k32; g32 += 32) {
                    uint4 p0 = __ldg(wr0_u4 + g32);
                    uint4 p1 = __ldg(wr1_u4 + g32);
                    uint32_t sb0 = (uint32_t)__ldg(sr0_u16 + g32);
                    uint32_t sb1 = (uint32_t)__ldg(sr1_u16 + g32);
                    float xsc_val = __ldg(xs0 + (g32 >> 2)) * gs_half;

                    int4 xv0 = __ldg(xr0 + (g32 << 1));
                    float wsc0_lo = ck_d2g_e4m3_to_f32(sb0 & 0xFFu);
                    float wsc1_lo = ck_d2g_e4m3_to_f32(sb1 & 0xFFu);
                    int32_t d0 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p0.x & 0xFFFFu), xv0.x, 0);
                    d0 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p0.x >> 16),      xv0.y, d0);
                    d0 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p0.y & 0xFFFFu), xv0.z, d0);
                    d0 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p0.y >> 16),      xv0.w, d0);
                    acc0 = fmaf((float)d0, wsc0_lo * xsc_val, acc0);

                    int32_t d1 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p1.x & 0xFFFFu), xv0.x, 0);
                    d1 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p1.x >> 16),      xv0.y, d1);
                    d1 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p1.y & 0xFFFFu), xv0.z, d1);
                    d1 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p1.y >> 16),      xv0.w, d1);
                    acc1 = fmaf((float)d1, wsc1_lo * xsc_val, acc1);

                    int4 xv1 = __ldg(xr0 + (g32 << 1) + 1);
                    float wsc0_hi = ck_d2g_e4m3_to_f32(sb0 >> 8);
                    float wsc1_hi = ck_d2g_e4m3_to_f32(sb1 >> 8);
                    int32_t e0 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p0.z & 0xFFFFu), xv1.x, 0);
                    e0 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p0.z >> 16),      xv1.y, e0);
                    e0 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p0.w & 0xFFFFu), xv1.z, e0);
                    e0 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p0.w >> 16),      xv1.w, e0);
                    acc0 = fmaf((float)e0, wsc0_hi * xsc_val, acc0);

                    int32_t e1 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p1.z & 0xFFFFu), xv1.x, 0);
                    e1 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p1.z >> 16),      xv1.y, e1);
                    e1 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p1.w & 0xFFFFu), xv1.z, e1);
                    e1 = ck_d2g_dp4a(ck_d2g_e2m1_4nib_to_s8x4(p1.w >> 16),      xv1.w, e1);
                    acc1 = fmaf((float)e1, wsc1_hi * xsc_val, acc1);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
                    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
                }
                if (lane == 0) {
                    int64_t y_base = (int64_t)off0 * (int64_t)N;
                    ck_d2g_store_y<OUT_BF16>(y_out, y_base + row0, acc0);
                    ck_d2g_store_y<OUT_BF16>(y_out, y_base + row1, acc1);
                }
            } else if (m_e == 2) {
                const int4* xr0 = reinterpret_cast<const int4*>(x_i8x4 + (int64_t)off0 * (int64_t)k4);
                const int4* xr1 = reinterpret_cast<const int4*>(x_i8x4 + (int64_t)(off0 + 1) * (int64_t)k4);
                const float* xs0 = x_sc + (int64_t)off0 * (int64_t)n_g128;
                const float* xs1 = x_sc + (int64_t)(off0 + 1) * (int64_t)n_g128;
                float acc0_0 = 0.0f, acc0_1 = 0.0f, acc1_0 = 0.0f, acc1_1 = 0.0f;
                for (int g32 = lane; g32 < n_k32; g32 += 32) {
                    uint4 p0 = __ldg(wr0_u4 + g32);
                    uint4 p1 = __ldg(wr1_u4 + g32);
                    uint32_t sb0 = (uint32_t)__ldg(sr0_u16 + g32);
                    uint32_t sb1 = (uint32_t)__ldg(sr1_u16 + g32);
                    int g128 = g32 >> 2;
                    float xsc0 = __ldg(xs0 + g128) * gs_half;
                    float xsc1 = __ldg(xs1 + g128) * gs_half;

                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t p0a = (h == 0) ? p0.x : p0.z;
                        uint32_t p0b = (h == 0) ? p0.y : p0.w;
                        uint32_t p1a = (h == 0) ? p1.x : p1.z;
                        uint32_t p1b = (h == 0) ? p1.y : p1.w;
                        float wsc0 = ck_d2g_e4m3_to_f32((h == 0) ? (sb0 & 0xFFu) : (sb0 >> 8));
                        float wsc1 = ck_d2g_e4m3_to_f32((h == 0) ? (sb1 & 0xFFu) : (sb1 >> 8));
                        int32_t a0 = ck_d2g_e2m1_4nib_to_s8x4(p0a & 0xFFFFu);
                        int32_t a1 = ck_d2g_e2m1_4nib_to_s8x4(p0a >> 16);
                        int32_t a2 = ck_d2g_e2m1_4nib_to_s8x4(p0b & 0xFFFFu);
                        int32_t a3 = ck_d2g_e2m1_4nib_to_s8x4(p0b >> 16);
                        int32_t b0 = ck_d2g_e2m1_4nib_to_s8x4(p1a & 0xFFFFu);
                        int32_t b1 = ck_d2g_e2m1_4nib_to_s8x4(p1a >> 16);
                        int32_t b2 = ck_d2g_e2m1_4nib_to_s8x4(p1b & 0xFFFFu);
                        int32_t b3 = ck_d2g_e2m1_4nib_to_s8x4(p1b >> 16);

                        int g16 = (g32 << 1) + h;
                        int4 xv0 = __ldg(xr0 + g16);
                        int32_t d0 = ck_d2g_dp4a(a0, xv0.x, 0);
                        d0 = ck_d2g_dp4a(a1, xv0.y, d0);
                        d0 = ck_d2g_dp4a(a2, xv0.z, d0);
                        d0 = ck_d2g_dp4a(a3, xv0.w, d0);
                        acc0_0 = fmaf((float)d0, wsc0 * xsc0, acc0_0);
                        int32_t d1 = ck_d2g_dp4a(b0, xv0.x, 0);
                        d1 = ck_d2g_dp4a(b1, xv0.y, d1);
                        d1 = ck_d2g_dp4a(b2, xv0.z, d1);
                        d1 = ck_d2g_dp4a(b3, xv0.w, d1);
                        acc1_0 = fmaf((float)d1, wsc1 * xsc0, acc1_0);

                        int4 xv1 = __ldg(xr1 + g16);
                        int32_t e0 = ck_d2g_dp4a(a0, xv1.x, 0);
                        e0 = ck_d2g_dp4a(a1, xv1.y, e0);
                        e0 = ck_d2g_dp4a(a2, xv1.z, e0);
                        e0 = ck_d2g_dp4a(a3, xv1.w, e0);
                        acc0_1 = fmaf((float)e0, wsc0 * xsc1, acc0_1);
                        int32_t e1 = ck_d2g_dp4a(b0, xv1.x, 0);
                        e1 = ck_d2g_dp4a(b1, xv1.y, e1);
                        e1 = ck_d2g_dp4a(b2, xv1.z, e1);
                        e1 = ck_d2g_dp4a(b3, xv1.w, e1);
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
                    int64_t y0 = (int64_t)off0 * (int64_t)N;
                    int64_t y1 = (int64_t)(off0 + 1) * (int64_t)N;
                    ck_d2g_store_y<OUT_BF16>(y_out, y0 + row0, acc0_0);
                    ck_d2g_store_y<OUT_BF16>(y_out, y0 + row1, acc1_0);
                    ck_d2g_store_y<OUT_BF16>(y_out, y1 + row0, acc0_1);
                    ck_d2g_store_y<OUT_BF16>(y_out, y1 + row1, acc1_1);
                }
            } else {
                // Chunked 4-token 2-row 128-bit uint4 weight-stationary sweep (m_e = 3..16+, 0 spills!)
                for (int t = 0; t < m_e; t += 4) {
                    const int rem = (m_e - t < 4) ? (m_e - t) : 4;
                    const int32_t* x_t = x_i8x4 + (int64_t)(off0 + t) * (int64_t)k4;
                    const float* xsc_t = x_sc + (int64_t)(off0 + t) * (int64_t)n_g128;
                    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                    for (int g32 = lane; g32 < n_k32; g32 += 32) {
                        uint4 p0 = __ldg(wr0_u4 + g32);
                        uint4 p1 = __ldg(wr1_u4 + g32);
                        uint32_t sb0 = (uint32_t)__ldg(sr0_u16 + g32);
                        uint32_t sb1 = (uint32_t)__ldg(sr1_u16 + g32);
                        int g128 = g32 >> 2;

                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            uint32_t p0a = (h == 0) ? p0.x : p0.z;
                            uint32_t p0b = (h == 0) ? p0.y : p0.w;
                            uint32_t p1a = (h == 0) ? p1.x : p1.z;
                            uint32_t p1b = (h == 0) ? p1.y : p1.w;
                            float wsc0 = ck_d2g_e4m3_to_f32((h == 0) ? (sb0 & 0xFFu) : (sb0 >> 8)) * gs_half;
                            float wsc1 = ck_d2g_e4m3_to_f32((h == 0) ? (sb1 & 0xFFu) : (sb1 >> 8)) * gs_half;
                            int32_t a0 = ck_d2g_e2m1_4nib_to_s8x4(p0a & 0xFFFFu);
                            int32_t a1 = ck_d2g_e2m1_4nib_to_s8x4(p0a >> 16);
                            int32_t a2 = ck_d2g_e2m1_4nib_to_s8x4(p0b & 0xFFFFu);
                            int32_t a3 = ck_d2g_e2m1_4nib_to_s8x4(p0b >> 16);
                            int32_t b0 = ck_d2g_e2m1_4nib_to_s8x4(p1a & 0xFFFFu);
                            int32_t b1 = ck_d2g_e2m1_4nib_to_s8x4(p1a >> 16);
                            int32_t b2 = ck_d2g_e2m1_4nib_to_s8x4(p1b & 0xFFFFu);
                            int32_t b3 = ck_d2g_e2m1_4nib_to_s8x4(p1b >> 16);
                            int g16 = (g32 << 1) + h;
                            #pragma unroll
                            for (int m = 0; m < 4; ++m) {
                                if (m < rem) {
                                    const int4* xr_i4 = reinterpret_cast<const int4*>(x_t + (int64_t)m * k4);
                                    int4 xv = __ldg(xr_i4 + g16);
                                    float xsc_val = __ldg(xsc_t + (int64_t)m * n_g128 + g128);
                                    int32_t d0 = ck_d2g_dp4a(a0, xv.x, 0);
                                    d0 = ck_d2g_dp4a(a1, xv.y, d0);
                                    d0 = ck_d2g_dp4a(a2, xv.z, d0);
                                    d0 = ck_d2g_dp4a(a3, xv.w, d0);
                                    acc0[m] = fmaf((float)d0, wsc0 * xsc_val, acc0[m]);
                                    int32_t d1 = ck_d2g_dp4a(b0, xv.x, 0);
                                    d1 = ck_d2g_dp4a(b1, xv.y, d1);
                                    d1 = ck_d2g_dp4a(b2, xv.z, d1);
                                    d1 = ck_d2g_dp4a(b3, xv.w, d1);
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
                                int64_t y_base = (int64_t)(off0 + t + m) * (int64_t)N;
                                ck_d2g_store_y<OUT_BF16>(y_out, y_base + row0, acc0[m]);
                                ck_d2g_store_y<OUT_BF16>(y_out, y_base + row1, acc1[m]);
                            }
                        }
                    }
                }
            }
        }
    } else {
        const int n_k256    = K >> 8;
        const int r_in_tile = lane >> 1;
        const int half      = lane & 1;
        const int st_blk    = blk;
        const int k_st      = E_uniq - k_w4;

        const bool two_tile = (n_k256 == 2) && ((n_rt16 & 1) == 0);
        int e_st, rt, kb_init, kb_stride;
        if (two_tile) {
            const int n_pairs = n_rt16 >> 1;
            e_st = st_blk / n_pairs;
            const int pair = st_blk - e_st * n_pairs;
            if (e_st >= k_st) return;
            rt = pair * 2 + (warp >> 1);
            kb_init = warp & 1;
            kb_stride = 2;
        } else {
            e_st = st_blk / n_rt16;
            rt = st_blk - e_st * n_rt16;
            if (e_st >= k_st || rt >= n_rt16) return;
            kb_init = warp;
            kb_stride = 4;
        }

        const int e    = k_w4 + e_st;
        const int off0 = __ldg(expert_offsets + e);
        const int off1 = __ldg(expert_offsets + e + 1);
        const int m_e  = off1 - off0;
        if (m_e <= 0 || off0 < 0 || off1 > T) return;

        const int st_id = (expert_ids != nullptr) ? __ldg(expert_ids + e) : e_st;
        if (st_id < 0 || st_id >= E_st_slab) return;
        const uint32_t* e_tiles = Tiles + (int64_t)st_id * (int64_t)n_rt16 * (int64_t)n_k256 * 328LL;

        if (m_e == 1) {
            const int32_t* x_e = x_i8x4 + (int64_t)off0 * (int64_t)k4;
            const float* xsc_e = x_sc + (int64_t)off0 * (int64_t)n_g128;
            float acc = 0.0f;
            for (int kb = kb_init; kb < n_k256; kb += kb_stride) {
                const uint32_t* src = e_tiles + ((int64_t)rt * (int64_t)n_k256 + (int64_t)kb) * 328LL;
                uint32_t ws[10];
                ck_d2g_load_st16_ws(src, lane, ws);
                const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(src + 320);
                float wsc = ck_d2g_bf16_to_f32(__ldg(sc_ptr + r_in_tile));

                int32_t idot = 0;
                uint32_t state = 0u;
                const int g128 = kb * 2 + half;
                const int k4_base = g128 * 32;
                #pragma unroll
                for (int s = 0; s < 32; ++s) {
                    uint32_t b10 = ck_d2g_st16_get_b10(ws, s);
                    uint32_t idx0 = (state << 5) | (b10 & 0x1Fu);
                    uint32_t idx1 = ((idx0 & 0xFFu) << 5) | (b10 >> 5);
                    state = idx1 & 0xFFu;
                    int32_t w4 = ck_d2g_ih_s8x4(idx0, idx1);
                    idot = ck_d2g_dp4a(w4, __ldg(x_e + k4_base + s), idot);
                }
                acc = fmaf((float)idot, wsc * __ldg(xsc_e + g128), acc);
            }
            float part = acc + __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
            if (half == 0) smem[warp][0][r_in_tile] = part;
            __syncthreads();
            if (two_tile) {
                if ((warp == 0 || warp == 2) && lane < 16) {
                    int rt_out = (rt & ~1) + (warp >> 1);
                    ck_d2g_store_y<OUT_BF16>(
                        y_out,
                        (int64_t)off0 * (int64_t)N + (int64_t)(rt_out * 16 + lane),
                        smem[warp][0][lane] + smem[warp + 1][0][lane]
                    );
                }
            } else {
                if (warp == 0 && lane < 16) {
                    ck_d2g_store_y<OUT_BF16>(
                        y_out,
                        (int64_t)off0 * (int64_t)N + (int64_t)(rt * 16 + lane),
                        smem[0][0][lane] + smem[1][0][lane] + smem[2][0][lane] + smem[3][0][lane]
                    );
                }
            }
        } else if (m_e == 2) {
            const int32_t* x0 = x_i8x4 + (int64_t)off0 * (int64_t)k4;
            const int32_t* x1 = x_i8x4 + (int64_t)(off0 + 1) * (int64_t)k4;
            const float* xs0 = x_sc + (int64_t)off0 * (int64_t)n_g128;
            const float* xs1 = x_sc + (int64_t)(off0 + 1) * (int64_t)n_g128;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int kb = kb_init; kb < n_k256; kb += kb_stride) {
                const uint32_t* src = e_tiles + ((int64_t)rt * (int64_t)n_k256 + (int64_t)kb) * 328LL;
                uint32_t ws[10];
                ck_d2g_load_st16_ws(src, lane, ws);
                const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(src + 320);
                float wsc = ck_d2g_bf16_to_f32(__ldg(sc_ptr + r_in_tile));

                int32_t idot0 = 0, idot1 = 0;
                uint32_t state = 0u;
                const int g128 = kb * 2 + half;
                const int k4_base = g128 * 32;
                #pragma unroll
                for (int s = 0; s < 32; ++s) {
                    uint32_t b10 = ck_d2g_st16_get_b10(ws, s);
                    uint32_t idx0 = (state << 5) | (b10 & 0x1Fu);
                    uint32_t idx1 = ((idx0 & 0xFFu) << 5) | (b10 >> 5);
                    state = idx1 & 0xFFu;
                    int32_t w4 = ck_d2g_ih_s8x4(idx0, idx1);
                    idot0 = ck_d2g_dp4a(w4, __ldg(x0 + k4_base + s), idot0);
                    idot1 = ck_d2g_dp4a(w4, __ldg(x1 + k4_base + s), idot1);
                }
                acc0 = fmaf((float)idot0, wsc * __ldg(xs0 + g128), acc0);
                acc1 = fmaf((float)idot1, wsc * __ldg(xs1 + g128), acc1);
            }
            float p0 = acc0 + __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
            float p1 = acc1 + __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
            if (half == 0) {
                smem[warp][0][r_in_tile] = p0;
                smem[warp][1][r_in_tile] = p1;
            }
            __syncthreads();
            if (two_tile) {
                if ((warp == 0 || warp == 2) && lane < 16) {
                    int rt_out = (rt & ~1) + (warp >> 1);
                    int64_t col = (int64_t)(rt_out * 16 + lane);
                    ck_d2g_store_y<OUT_BF16>(y_out, (int64_t)off0 * (int64_t)N + col, smem[warp][0][lane] + smem[warp + 1][0][lane]);
                    ck_d2g_store_y<OUT_BF16>(y_out, (int64_t)(off0 + 1) * (int64_t)N + col, smem[warp][1][lane] + smem[warp + 1][1][lane]);
                }
            } else {
                if (warp == 0 && lane < 16) {
                    int64_t col = (int64_t)(rt * 16 + lane);
                    ck_d2g_store_y<OUT_BF16>(y_out, (int64_t)off0 * (int64_t)N + col, smem[0][0][lane] + smem[1][0][lane] + smem[2][0][lane] + smem[3][0][lane]);
                    ck_d2g_store_y<OUT_BF16>(y_out, (int64_t)(off0 + 1) * (int64_t)N + col, smem[0][1][lane] + smem[1][1][lane] + smem[2][1][lane] + smem[3][1][lane]);
                }
            }
        } else {
            // Chunked 4-token st16x256 weight-stationary sweep (handles m_e = 3..16+ cleanly, 0 spills!)
            for (int t = 0; t < m_e; t += 4) {
                const int rem = (m_e - t < 4) ? (m_e - t) : 4;
                const int32_t* x_t = x_i8x4 + (int64_t)(off0 + t) * (int64_t)k4;
                const float* xsc_t = x_sc + (int64_t)(off0 + t) * (int64_t)n_g128;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                for (int kb = kb_init; kb < n_k256; kb += kb_stride) {
                    const uint32_t* src = e_tiles + ((int64_t)rt * (int64_t)n_k256 + (int64_t)kb) * 328LL;
                    uint32_t ws[10];
                    ck_d2g_load_st16_ws(src, lane, ws);
                    const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(src + 320);
                    float wsc = ck_d2g_bf16_to_f32(__ldg(sc_ptr + r_in_tile));

                    int32_t idot[4] = {0, 0, 0, 0};
                    uint32_t state = 0u;
                    const int g128 = kb * 2 + half;
                    const int k4_base = g128 * 32;
                    const int32_t* x_kb = x_t + k4_base;
                    #pragma unroll 1
                    for (int s = 0; s < 32; ++s) {
                        uint32_t b10 = ck_d2g_st16_get_b10(ws, s);
                        uint32_t idx0 = (state << 5) | (b10 & 0x1Fu);
                        uint32_t idx1 = ((idx0 & 0xFFu) << 5) | (b10 >> 5);
                        state = idx1 & 0xFFu;
                        int32_t w4 = ck_d2g_ih_s8x4(idx0, idx1);
                        idot[0] = ck_d2g_dp4a(w4, __ldg(x_kb + s), idot[0]);
                        if (rem > 1) idot[1] = ck_d2g_dp4a(w4, __ldg(x_kb + k4 + s), idot[1]);
                        if (rem > 2) idot[2] = ck_d2g_dp4a(w4, __ldg(x_kb + 2 * k4 + s), idot[2]);
                        if (rem > 3) idot[3] = ck_d2g_dp4a(w4, __ldg(x_kb + 3 * k4 + s), idot[3]);
                    }
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < rem) {
                            float xsc_val = __ldg(xsc_t + (int64_t)m * n_g128 + g128);
                            acc[m] = fmaf((float)idot[m], wsc * xsc_val, acc[m]);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < rem) {
                        float part = acc[m] + __shfl_xor_sync(0xFFFFFFFFu, acc[m], 1);
                        if (half == 0) smem[warp][m][r_in_tile] = part;
                    }
                }
                __syncthreads();
                if (two_tile) {
                    if ((warp == 0 || warp == 2) && lane < 16) {
                        int rt_out = (rt & ~1) + (warp >> 1);
                        int64_t col = (int64_t)(rt_out * 16 + lane);
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (m < rem) {
                                ck_d2g_store_y<OUT_BF16>(
                                    y_out,
                                    (int64_t)(off0 + t + m) * (int64_t)N + col,
                                    smem[warp][m][lane] + smem[warp + 1][m][lane]
                                );
                            }
                        }
                    }
                } else {
                    if (warp == 0 && lane < 16) {
                        int64_t col = (int64_t)(rt * 16 + lane);
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            if (m < rem) {
                                ck_d2g_store_y<OUT_BF16>(
                                    y_out,
                                    (int64_t)(off0 + t + m) * (int64_t)N + col,
                                    smem[0][m][lane] + smem[1][m][lane] + smem[2][m][lane] + smem[3][m][lane]
                                );
                            }
                        }
                    }
                }
                if (t + 4 < m_e) __syncthreads();
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 6)
ck_dyn2tier_moe_grouped_dp4a_ws(
    const int32_t* xi, const float* xs, const int32_t* eoff, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, const uint32_t* t,
    void* y, int32_t E_uniq, int32_t kw, int32_t N, int32_t K,
    int32_t T, int32_t E_w4_slab, int32_t E_st_slab
) {
    ck_dyn2tier_grouped_ws_body<false>(
        xi, xs, eoff, eids, wq, wbs, wgs, t, y, E_uniq, kw, N, K, T, E_w4_slab, E_st_slab
    );
}

extern "C" __global__ void __launch_bounds__(128, 6)
ck_dyn2tier_moe_grouped_dp4a_ws_bf16(
    const int32_t* xi, const float* xs, const int32_t* eoff, const int32_t* eids,
    const uint32_t* wq, const uint8_t* wbs, const float* wgs, const uint32_t* t,
    void* y, int32_t E_uniq, int32_t kw, int32_t N, int32_t K,
    int32_t T, int32_t E_w4_slab, int32_t E_st_slab
) {
    ck_dyn2tier_grouped_ws_body<true>(
        xi, xs, eoff, eids, wq, wbs, wgs, t, y, E_uniq, kw, N, K, T, E_w4_slab, E_st_slab
    );
}
"""

DYN2TIER_MOE_GROUPED_KERNEL_NAMES = (
    "ck_quant_act_k128_grouped_i8",
    "ck_quant_act_k128_grouped_bf16_i8",
    "ck_dyn2tier_swiglu_quant_k128_grouped_i8",
    "ck_dyn2tier_swiglu_quant_k128_grouped_bf16_i8",
    "ck_dyn2tier_moe_grouped_dp4a_ws",
    "ck_dyn2tier_moe_grouped_dp4a_ws_bf16",
)


def _get_dyn2tier_grouped_runtime(device: torch.device | int | None = None):
    return get_nvrtc_module(
        _DYN2TIER_GROUPED_MODULE_KEY,
        src=DYN2TIER_MOE_GROUPED_NVRTC_SRC,
        kernel_names=DYN2TIER_MOE_GROUPED_KERNEL_NAMES,
        prog_name="dyn2tier_moe_grouped_nvfp4_fwht128_v2.cu",
        device=device,
    )


def _validate_grouped_weights(
    w4_qdata: torch.Tensor,
    w4_bscale: torch.Tensor,
    w4_gscale: torch.Tensor,
    st16_tiles: torch.Tensor,
    e_uniq: int,
    k_w4: int,
    k: int,
    ref_tensor: torch.Tensor,
    has_expert_ids: bool,
) -> int:
    if k % 256 != 0:
        raise ValueError(f"Expected K divisible by 256, got K={k}")
    if not (0 <= k_w4 <= e_uniq):
        raise ValueError(f"k_w4={k_w4} out of range [0, {e_uniq}]")
    k_st = e_uniq - k_w4
    if k_w4 > 0:
        if w4_qdata.ndim != 3 or w4_qdata.dtype != torch.uint8:
            raise ValueError(
                f"Expected 3D uint8 w4_qdata [E_w4, N, K/2], got {tuple(w4_qdata.shape)} {w4_qdata.dtype}"
            )
        if w4_bscale.ndim != 3 or w4_bscale.dtype not in (torch.float8_e4m3fn, torch.uint8):
            raise ValueError(
                f"Expected 3D float8_e4m3fn/uint8 w4_bscale [E_w4, N, K/16], "
                f"got {tuple(w4_bscale.shape)} {w4_bscale.dtype}"
            )
        if w4_gscale.ndim != 1 or w4_gscale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(
                f"Expected 1D floating w4_gscale [E_w4], got {tuple(w4_gscale.shape)} {w4_gscale.dtype}"
            )
        n = int(w4_qdata.shape[1])
        e_w4_slab = int(w4_qdata.shape[0])
        if ref_tensor.is_cuda:
            assert_same_cuda_device(ref_tensor, w4_qdata, w4_bscale, w4_gscale)
        if not has_expert_ids and e_w4_slab < k_w4:
            raise ValueError(f"NVFP4 slab E_w4={e_w4_slab} < k_w4={k_w4}")
        if (
            w4_qdata.shape != (e_w4_slab, n, k // 2)
            or w4_bscale.shape != (e_w4_slab, n, k // 16)
            or w4_gscale.shape != (e_w4_slab,)
        ):
            raise ValueError(
                f"NVFP4 shape mismatch: q={tuple(w4_qdata.shape)} "
                f"bs={tuple(w4_bscale.shape)} gs={tuple(w4_gscale.shape)}"
            )
    elif k_st > 0:
        if st16_tiles.ndim != 4 or st16_tiles.dtype not in (torch.int32, torch.uint32):
            raise ValueError(
                f"Expected 4D int32/uint32 st16_tiles [E_st, N/16, K/256, 328], "
                f"got {tuple(st16_tiles.shape)} {st16_tiles.dtype}"
            )
        n = int(st16_tiles.shape[1]) * 16
        if ref_tensor.is_cuda:
            assert_same_cuda_device(ref_tensor, st16_tiles)
    else:
        if w4_qdata.ndim == 3 and int(w4_qdata.shape[1]) > 0:
            n = int(w4_qdata.shape[1])
        elif st16_tiles.ndim == 4 and int(st16_tiles.shape[1]) > 0:
            n = int(st16_tiles.shape[1]) * 16
        else:
            n = 0
    if k_st > 0:
        if st16_tiles.ndim != 4 or st16_tiles.dtype not in (torch.int32, torch.uint32):
            raise ValueError(
                f"Expected 4D int32/uint32 st16_tiles [E_st, N/16, K/256, 328], "
                f"got {tuple(st16_tiles.shape)} {st16_tiles.dtype}"
            )
        e_st_slab = int(st16_tiles.shape[0])
        if ref_tensor.is_cuda:
            assert_same_cuda_device(ref_tensor, st16_tiles)
        if not has_expert_ids and e_st_slab < k_st:
            raise ValueError(f"st16 slab E_st={e_st_slab} < k_st={k_st}")
        if st16_tiles.shape != (e_st_slab, n // 16, k // 256, 328):
            raise ValueError(
                f"st16_tiles shape mismatch: got {tuple(st16_tiles.shape)}, "
                f"expected {(e_st_slab, n // 16, k // 256, 328)}"
            )
    if n % 16 != 0:
        raise ValueError(f"Expected N divisible by 16, got N={n}")
    return n


def quant_act_k128_grouped_i8_cuda(
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    k_w4: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch grouped per-k128 INT8 quantizer: rows < offsets[k_w4] unrotated, >= FWHT-128 rotated."""
    if not x.is_cuda:
        raise ValueError("quant_act_k128_grouped_i8_cuda requires a CUDA tensor")
    if x.ndim != 2 or int(x.shape[1]) % 128 != 0:
        raise ValueError(f"Expected 2D [T, K] with K%128==0, got {tuple(x.shape)}")
    if expert_offsets.ndim != 1 or expert_offsets.dtype != torch.int32:
        raise ValueError(f"Expected 1D int32 expert_offsets, got {tuple(expert_offsets.shape)} {expert_offsets.dtype}")
    assert_same_cuda_device(x, expert_offsets)
    e_uniq = int(expert_offsets.shape[0]) - 1
    if e_uniq < 0 or not (0 <= k_w4 <= e_uniq):
        raise ValueError(f"k_w4={k_w4} out of range [0, {e_uniq}]")
    t_rows, k = int(x.shape[0]), int(x.shape[1])
    with torch.cuda.device(x.device):
        x_i8x4 = torch.empty((t_rows, k // 4), dtype=torch.int32, device=x.device)
        x_sc = torch.empty((t_rows, k // 128), dtype=torch.float32, device=x.device)
        if t_rows == 0 or k == 0:
            return x_i8x4, x_sc

        eoff_c = _aligned_contiguous(expert_offsets, 4)
        mod = _get_dyn2tier_grouped_runtime(x.device)
        if x.dtype == torch.bfloat16:
            x_c = _aligned_contiguous(x, 16)
            kname = "ck_quant_act_k128_grouped_bf16_i8"
        else:
            x_c = _aligned_contiguous(x, 16, torch.float32)
            kname = "ck_quant_act_k128_grouped_i8"
        mod.launch(
            kname,
            (_i32(t_rows * (k // 128), "grid_x"), 1, 1),
            (32, 1, 1),
            [
                ctypes.c_uint64(x_c.data_ptr()),
                ctypes.c_uint64(eoff_c.data_ptr()),
                ctypes.c_uint64(x_i8x4.data_ptr()),
                ctypes.c_uint64(x_sc.data_ptr()),
                ctypes.c_int32(_i32(t_rows, "T")),
                ctypes.c_int32(_i32(k_w4, "k_w4")),
                ctypes.c_int32(_i32(k, "K")),
            ],
        )
    return x_i8x4, x_sc


def quant_act_k128_grouped_i8_cpu(
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    k_w4: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference for grouped per-k128 INT8 quantizer (FWHT-128 on rows >= offsets[k_w4])."""
    if x.ndim != 2 or int(x.shape[1]) % 128 != 0:
        raise ValueError(f"Expected 2D [T, K] with K%128==0, got {tuple(x.shape)}")
    t_rows, k = int(x.shape[0]), int(x.shape[1])
    if t_rows == 0:
        return (
            torch.empty((0, k // 4), dtype=torch.int32, device=x.device),
            torch.empty((0, k // 128), dtype=torch.float32, device=x.device),
        )
    xf = x.float().clone()
    w4_tok_end = int(expert_offsets[k_w4].item()) if k_w4 > 0 else 0
    if w4_tok_end < t_rows:
        xf[w4_tok_end:] = _fwht128_cpu_ref(xf[w4_tok_end:])
    xg = xf.reshape(t_rows, k // 128, 128)
    am = xg.abs().amax(dim=-1)
    sc = torch.where(am > 0.0, am / 127.0, torch.zeros_like(am))
    inv_sc = torch.where(am > 0.0, 127.0 / am.clamp_min(1e-38), torch.zeros_like(am))
    q = torch.round(xg * inv_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    x_i8x4 = q.reshape(t_rows, k // 4, 4).contiguous().view(torch.int32).reshape(t_rows, k // 4)
    return x_i8x4, sc


def dyn2tier_swiglu_quant_k128_grouped_i8_cuda(
    gate_up: torch.Tensor,
    expert_offsets: torch.Tensor,
    k_w4: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused SwiGLU -> per-k128 INT8 / FWHT-128 quantizer for 2-tier grouped MoE.

    Takes `gate_up` `[T, 2 * K]` (BF16 or FP32, `K % 128 == 0`), computes exact FP32
    `silu(gate) * up` in registers, applies warp `FWHT-128` for rows `>= expert_offsets[k_w4]`,
    and writes per-k128 symmetric INT8 `(x_i8x4 [T, K/4], x_sc [T, K/128])` directly to HBM
    with zero D2H sync (100% CUDA Graph safe). Delegates pure W4-only batches (`k_w4 == e_uniq`)
    to `nvfp4_moe_kernels.swiglu_quant_k128_grouped_i8_cuda`.
    """
    if not gate_up.is_cuda:
        raise ValueError("dyn2tier_swiglu_quant_k128_grouped_i8_cuda requires a CUDA tensor")
    if gate_up.ndim != 2 or int(gate_up.shape[1]) % 256 != 0:
        raise ValueError(f"Expected 2D [T, 2*K] with K%128==0 (2*K%256==0), got {tuple(gate_up.shape)}")
    if expert_offsets.ndim != 1 or expert_offsets.dtype != torch.int32:
        raise ValueError(f"Expected 1D int32 expert_offsets, got {tuple(expert_offsets.shape)} {expert_offsets.dtype}")
    assert_same_cuda_device(gate_up, expert_offsets)
    e_uniq = int(expert_offsets.shape[0]) - 1
    if e_uniq < 0 or not (0 <= k_w4 <= e_uniq):
        raise ValueError(f"k_w4={k_w4} out of range [0, {e_uniq}]")
    if k_w4 == e_uniq:
        return _nvfp4_swiglu_quant_k128_i8_cuda(gate_up)
    t_rows, k2 = int(gate_up.shape[0]), int(gate_up.shape[1])
    k = k2 // 2
    with torch.cuda.device(gate_up.device):
        x_i8x4 = torch.empty((t_rows, k // 4), dtype=torch.int32, device=gate_up.device)
        x_sc = torch.empty((t_rows, k // 128), dtype=torch.float32, device=gate_up.device)
        if t_rows == 0 or k == 0:
            return x_i8x4, x_sc

        eoff_c = _aligned_contiguous(expert_offsets, 4)
        mod = _get_dyn2tier_grouped_runtime(gate_up.device)
        if gate_up.dtype == torch.bfloat16:
            gu_c = _aligned_contiguous(gate_up, 16)
            kname = "ck_dyn2tier_swiglu_quant_k128_grouped_bf16_i8"
        else:
            gu_c = _aligned_contiguous(gate_up, 16, torch.float32)
            kname = "ck_dyn2tier_swiglu_quant_k128_grouped_i8"
        mod.launch(
            kname,
            (_i32(t_rows * (k // 128), "grid_x"), 1, 1),
            (32, 1, 1),
            [
                ctypes.c_uint64(gu_c.data_ptr()),
                ctypes.c_uint64(eoff_c.data_ptr()),
                ctypes.c_uint64(x_i8x4.data_ptr()),
                ctypes.c_uint64(x_sc.data_ptr()),
                ctypes.c_int32(_i32(t_rows, "T")),
                ctypes.c_int32(_i32(k_w4, "k_w4")),
                ctypes.c_int32(_i32(k, "K")),
            ],
        )
    return x_i8x4, x_sc


def dyn2tier_swiglu_quant_k128_grouped_i8_cpu(
    gate_up: torch.Tensor,
    expert_offsets: torch.Tensor,
    k_w4: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference for fused SwiGLU -> 2-tier grouped per-k128 INT8 / FWHT-128 quantizer."""
    if gate_up.ndim != 2 or int(gate_up.shape[1]) % 256 != 0:
        raise ValueError(f"Expected 2D [T, 2*K] with K%128==0 (2*K%256==0), got {tuple(gate_up.shape)}")
    e_uniq = int(expert_offsets.shape[0]) - 1
    if k_w4 == e_uniq:
        return _nvfp4_swiglu_quant_k128_i8_cpu(gate_up)
    t_rows, k2 = int(gate_up.shape[0]), int(gate_up.shape[1])
    k = k2 // 2
    if t_rows == 0 or k == 0:
        return (
            torch.empty((0, k // 4), dtype=torch.int32, device=gate_up.device),
            torch.empty((0, k // 128), dtype=torch.float32, device=gate_up.device),
        )
    gf, uf = gate_up.float().chunk(2, dim=-1)
    y = torch.nn.functional.silu(gf) * uf
    return quant_act_k128_grouped_i8_cpu(y, expert_offsets, k_w4=k_w4)


def dyn2tier_moe_grouped_dp4a_ws_cuda(
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_bscale: torch.Tensor,
    w4_gscale: torch.Tensor,
    st16_tiles: torch.Tensor,
    k_w4: int,
    *,
    expert_ids: torch.Tensor | None = None,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Single-launch variable-m_e grouped Dynamic 2-Tier MoE GEMV (NVFP4 + FWHT-128 st16x256).

    Executes all `E_uniq = len(expert_offsets) - 1` active experts in ONE CUDA launch with LPT CTA
    scheduling (st16x256 first, 8-row NVFP4 backfill), variable per-expert token counts
    `m_e = expert_offsets[e+1] - expert_offsets[e]`, optional indirect `expert_ids[E_uniq]`,
    and zero host-device synchronization (100% CUDA Graph capture safe).
    """
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Unsupported out_dtype={out_dtype}; expected float32 or bfloat16")
    if expert_offsets.ndim != 1 or expert_offsets.dtype != torch.int32:
        raise ValueError(f"Expected 1D int32 expert_offsets, got {tuple(expert_offsets.shape)} {expert_offsets.dtype}")
    e_uniq = int(expert_offsets.shape[0]) - 1
    if e_uniq < 0:
        raise ValueError("expert_offsets must have length >= 1")
    if expert_ids is not None and (
        expert_ids.ndim != 1 or int(expert_ids.shape[0]) != e_uniq or expert_ids.dtype != torch.int32
    ):
        raise ValueError(
            f"Expected 1D int32 expert_ids of length {e_uniq}, "
            f"got {tuple(expert_ids.shape)} {expert_ids.dtype}"
        )

    if x_i8x4 is None or x_sc is None:
        x_i8x4, x_sc = quant_act_k128_grouped_i8_cuda(x, expert_offsets, k_w4=k_w4)
    if x_i8x4.ndim != 2 or x_i8x4.dtype != torch.int32:
        raise ValueError(f"Expected 2D int32 x_i8x4 [T, K/4], got {tuple(x_i8x4.shape)} {x_i8x4.dtype}")
    t_rows, k4 = int(x_i8x4.shape[0]), int(x_i8x4.shape[1])
    k = k4 * 4
    if x_sc.shape != (t_rows, k // 128) or x_sc.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Expected floating x_sc {(t_rows, k // 128)}, got {tuple(x_sc.shape)} {x_sc.dtype}")
    n = _validate_grouped_weights(
        w4_qdata, w4_bscale, w4_gscale, st16_tiles, e_uniq, k_w4, k, x_i8x4, has_expert_ids=(expert_ids is not None)
    )
    assert_same_cuda_device(x_i8x4, x_sc, expert_offsets)
    if expert_ids is not None:
        assert_same_cuda_device(x_i8x4, expert_ids)

    with torch.cuda.device(x_i8x4.device):
        y_out = torch.zeros((t_rows, n), dtype=out_dtype, device=x_i8x4.device)
        if e_uniq == 0 or t_rows == 0 or n == 0:
            return y_out

        x_i8x4_c = _aligned_contiguous(x_i8x4, 16)
        x_sc_c = _aligned_contiguous(x_sc, 4, torch.float32)
        eoff_c = _aligned_contiguous(expert_offsets, 4)
        eids_c = _aligned_contiguous(expert_ids, 4) if expert_ids is not None else None
        eids_ptr = eids_c.data_ptr() if eids_c is not None else 0
        w4_q_c = _aligned_contiguous(w4_qdata, 16)
        w4_bs_c = _aligned_contiguous(w4_bscale, 4)
        w4_gs_c = _aligned_contiguous(w4_gscale, 4, torch.float32)
        st_c = _aligned_contiguous(st16_tiles, 16)

        k_st = e_uniq - k_w4
        e_w4_slab = int(w4_q_c.shape[0]) if k_w4 > 0 else 0
        e_st_slab = int(st_c.shape[0]) if k_st > 0 else 0

        grid_x = _fused_grid_x(e_uniq, k_w4, n, k)
        if grid_x == 0:
            return y_out

        mod = _get_dyn2tier_grouped_runtime(x_i8x4.device)
        kname = (
            "ck_dyn2tier_moe_grouped_dp4a_ws_bf16"
            if out_dtype == torch.bfloat16
            else "ck_dyn2tier_moe_grouped_dp4a_ws"
        )
        mod.launch(
            kname,
            (_i32(grid_x, "grid_x"), 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(x_i8x4_c.data_ptr()),
                ctypes.c_uint64(x_sc_c.data_ptr()),
                ctypes.c_uint64(eoff_c.data_ptr()),
                ctypes.c_uint64(eids_ptr),
                ctypes.c_uint64(w4_q_c.data_ptr()),
                ctypes.c_uint64(w4_bs_c.data_ptr()),
                ctypes.c_uint64(w4_gs_c.data_ptr()),
                ctypes.c_uint64(st_c.data_ptr()),
                ctypes.c_uint64(y_out.data_ptr()),
                ctypes.c_int32(_i32(e_uniq, "E_uniq")),
                ctypes.c_int32(_i32(k_w4, "k_w4")),
                ctypes.c_int32(_i32(n, "N")),
                ctypes.c_int32(_i32(k, "K")),
                ctypes.c_int32(_i32(t_rows, "T")),
                ctypes.c_int32(_i32(e_w4_slab, "E_w4_slab")),
                ctypes.c_int32(_i32(e_st_slab, "E_st_slab")),
            ],
        )
    return y_out


def dyn2tier_moe_grouped_dp4a_ws_cpu(
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    w4_qdata: torch.Tensor,
    w4_bscale: torch.Tensor,
    w4_gscale: torch.Tensor,
    st16_tiles: torch.Tensor,
    k_w4: int,
    *,
    expert_ids: torch.Tensor | None = None,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact CPU reference matching dyn2tier_moe_grouped_dp4a_ws_cuda."""
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Unsupported out_dtype={out_dtype}; expected float32 or bfloat16")
    if expert_offsets.ndim != 1 or expert_offsets.dtype != torch.int32:
        raise ValueError(f"Expected 1D int32 expert_offsets, got {tuple(expert_offsets.shape)} {expert_offsets.dtype}")
    e_uniq = int(expert_offsets.shape[0]) - 1
    if e_uniq < 0:
        raise ValueError("expert_offsets must have length >= 1")
    if expert_ids is not None and (
        expert_ids.ndim != 1 or int(expert_ids.shape[0]) != e_uniq or expert_ids.dtype != torch.int32
    ):
        raise ValueError(
            f"Expected 1D int32 expert_ids of length {e_uniq}, "
            f"got {tuple(expert_ids.shape)} {expert_ids.dtype}"
        )
    if x_i8x4 is None or x_sc is None:
        x_i8x4, x_sc = quant_act_k128_grouped_i8_cpu(x, expert_offsets, k_w4=k_w4)
    if x_i8x4.ndim != 2 or x_i8x4.dtype != torch.int32:
        raise ValueError(f"Expected 2D int32 x_i8x4 [T, K/4], got {tuple(x_i8x4.shape)} {x_i8x4.dtype}")
    t_rows, k4 = int(x_i8x4.shape[0]), int(x_i8x4.shape[1])
    k = k4 * 4
    if x_sc.shape != (t_rows, k // 128) or x_sc.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Expected floating x_sc {(t_rows, k // 128)}, got {tuple(x_sc.shape)} {x_sc.dtype}")
    k_st = e_uniq - k_w4
    n = _validate_grouped_weights(
        w4_qdata, w4_bscale, w4_gscale, st16_tiles, e_uniq, k_w4, k, x_i8x4, has_expert_ids=(expert_ids is not None)
    )
    y_out = torch.zeros((t_rows, n), dtype=torch.float32, device=x_i8x4.device)
    if e_uniq == 0 or t_rows == 0 or n == 0:
        return y_out.to(out_dtype)

    xq = x_i8x4.contiguous().view(torch.int8).reshape(t_rows, k // 128, 128).float()
    x_deq = (xq * x_sc.float().unsqueeze(-1)).reshape(t_rows, k)

    w4_f = _dequant_nvfp4_ref(w4_qdata, w4_bscale, w4_gscale) if k_w4 > 0 else None
    st_f = _dequant_st16_tiles_ref(st16_tiles, inverse_fwht=False) if k_st > 0 else None

    offs = expert_offsets.tolist()
    ids = expert_ids.tolist() if expert_ids is not None else None
    for e in range(e_uniq):
        off0, off1 = int(offs[e]), int(offs[e + 1])
        if off0 < 0 or off1 < off0 or off1 > t_rows:
            raise ValueError(f"expert_offsets[{e}:{e + 2}]=({off0}, {off1}) out of bounds for T={t_rows}")
        if off1 == off0:
            continue
        if e < k_w4:
            wid = int(ids[e]) if ids is not None else e
            if wid < 0 or wid >= int(w4_qdata.shape[0]):
                raise ValueError(f"NVFP4 tier-local expert_id={wid} out of range [0, {int(w4_qdata.shape[0])})")
            y_out[off0:off1] = x_deq[off0:off1] @ w4_f[wid].t()
        else:
            sid = int(ids[e]) if ids is not None else (e - k_w4)
            if sid < 0 or sid >= int(st16_tiles.shape[0]):
                raise ValueError(f"st16 tier-local expert_id={sid} out of range [0, {int(st16_tiles.shape[0])})")
            y_out[off0:off1] = x_deq[off0:off1] @ st_f[sid].t()
    return y_out.to(out_dtype)


register_nvrtc_op(
    "quant_act_k128_grouped_i8",
    cuda_fn=quant_act_k128_grouped_i8_cuda,
    cpu_fn=quant_act_k128_grouped_i8_cpu,
    cuda_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cuda"},
    ),
    cpu_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cpu"},
    ),
)

register_nvrtc_op(
    "dyn2tier_swiglu_quant_k128_grouped_i8",
    cuda_fn=dyn2tier_swiglu_quant_k128_grouped_i8_cuda,
    cpu_fn=dyn2tier_swiglu_quant_k128_grouped_i8_cpu,
    cuda_constraints=FunctionConstraints(
        params={"gate_up": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cuda"},
    ),
    cpu_constraints=FunctionConstraints(
        params={"gate_up": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cpu"},
    ),
)

register_nvrtc_op(
    "dyn2tier_moe_grouped_dp4a_ws",
    cuda_fn=dyn2tier_moe_grouped_dp4a_ws_cuda,
    cpu_fn=dyn2tier_moe_grouped_dp4a_ws_cpu,
    cuda_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cuda"},
    ),
    cpu_constraints=FunctionConstraints(
        params={"x": ParamConstraint(dtypes={torch.float32, torch.float16, torch.bfloat16})},
        default_devices={"cpu"},
    ),
)
