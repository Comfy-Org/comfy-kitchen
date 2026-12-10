# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic 2-Tier MoE (Exact NVFP4-E2M1-A8 + FWHT-128 st16x256-A8 DP4A) Weight-Stationary NVRTC kernels.

Directly executes checkpoints packed by `pack_dyn2tier_moe_safetensors.py` (`dyn_2tier_w4_st16_v1`):
  1. Single-launch dual-mode per-128-channel symmetric INT8 activation quantizer
     (`ck_quant_act_k128_dual_i8`):
       - Warps with e < k_w4: unrotated per-k128 symmetric INT8 for NVFP4 E2M1 experts.
       - Warps with e >= k_w4: in-register 5-butterfly FWHT-128 rotation BEFORE per-k128 INT8
         quantization (exact match to st16x256 Viterbi encoder + flattens activation outliers).
  2. Single-launch CTA-uniform Weight-Stationary Dynamic 2-Tier MoE GEMV (`M in {1,2,4,8}`, tiled
     for any arbitrary M >= 1):
       - e < k_w4: Exact NVFP4 E2M1 via __dp4a! Uses exact 2x integer half-steps
         {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12} (zero rounding error!) with UE4M3 block-16
         scales + per-expert global_scale * 0.5f.
       - e >= k_w4: Split-K st16x256-A8 via __dp4a directly on the exact Irwin-Hall Gaussian
         int8x4 trellis codebook ([-30..+30], zero LUTs, zero spills).
"""
from __future__ import annotations

import ctypes

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import assert_same_cuda_device, get_nvrtc_module

_DYN2TIER_MODULE_KEY = "comfy_kitchen.nvrtc.dyn2tier_moe_nvfp4_fwht128.v2"


def _i32(v: int, name: str) -> int:
    iv = int(v)
    if iv < 0 or iv > 0x7FFFFFFF:
        raise ValueError(f"{name}={iv} exceeds int32 range [0, 2^31-1]")
    return iv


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

// Exact IEEE-style FP8 E4M3FN (unsigned/non-negative block scale) -> float32 (zero LUT, zero headers).
static __device__ __forceinline__ float ck_d2_e4m3_to_f32(uint32_t u8) {
    uint32_t sign = (u8 & 0x80u) << 24;
    uint32_t exp4 = (u8 >> 3) & 0xFu;
    uint32_t man3 = u8 & 0x7u;
    if (exp4 == 0u) {
        // Subnormal: (-1)^s * 2^-6 * (man3 / 8) = man3 * 2^-9
        float v = (float)man3 * 0.001953125f;
        return sign ? -v : v;
    }
    // Normal: exp_f32 = exp4 - 7 + 127 = exp4 + 120
    uint32_t f_bits = sign | ((exp4 + 120u) << 23) | (man3 << 20);
    return __uint_as_float(f_bits);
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

// Exact 2x integer E2M1 nibble decode -> signed int8 in {-12,-8,-6,-4,-3,-2,-1,0,+1,+2,+3,+4,+6,+8,+12}.
// Bit-exact: (int8)(2 * E2M1(nib)) -> multiply final scale by 0.5f!
static __device__ __forceinline__ int32_t ck_d2_e2m1_2x_s8(uint32_t nib) {
    // 8 magnitudes * 2 = {0, 1, 2, 3, 4, 6, 8, 12} packed in 32-bit constant (4 bits each)
    uint32_t mag2 = (0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu;
    int32_t v = (nib & 8u) ? -(int32_t)mag2 : (int32_t)mag2;
    return v & 0xFF;
}

static __device__ __forceinline__ int32_t ck_d2_e2m1_4nib_to_s8x4(uint32_t p16) {
    int32_t b0 = ck_d2_e2m1_2x_s8((p16 >>  0) & 0xFu);
    int32_t b1 = ck_d2_e2m1_2x_s8((p16 >>  4) & 0xFu);
    int32_t b2 = ck_d2_e2m1_2x_s8((p16 >>  8) & 0xFu);
    int32_t b3 = ck_d2_e2m1_2x_s8((p16 >> 12) & 0xFu);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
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
    uint32_t a = ck_d2_ih_u6x2(idx0) + 0x00E200E2u; // subtract 30 mod 256 per 16-bit lane -> signed int8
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

// 1. Single-launch dual-mode per-k128 symmetric INT8 activation quantizer (zero-safe, 1 warp / 128-group).
//    e < k_w4:  unrotated (for NVFP4 E2M1 experts)
//    e >= k_w4: in-register FWHT-128 rotated (exact match to st16x256 Viterbi + crushes outliers!)
// Grid: (E_act * M * (K/128), 1, 1), Block: (32, 1, 1)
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
    const float* xr = x_f32 + (int64_t)row * (int64_t)K + k0;
    float v0 = __ldg(xr + 0);
    float v1 = __ldg(xr + 1);
    float v2 = __ldg(xr + 2);
    float v3 = __ldg(xr + 3);

    if (e >= k_w4) {
        ck_d2_warp_fwht128(v0, v1, v2, v3, lane);
    }

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }

    float sc = 0.0f;
    float inv_sc = 0.0f;
    if (am > 0.0f) {
        sc = am * (1.0f / 127.0f);
        inv_sc = 127.0f / am;
    }

    int32_t q0 = ck_d2_round_clamp_i8(v0 * inv_sc) & 0xFF;
    int32_t q1 = ck_d2_round_clamp_i8(v1 * inv_sc) & 0xFF;
    int32_t q2 = ck_d2_round_clamp_i8(v2 * inv_sc) & 0xFF;
    int32_t q3 = ck_d2_round_clamp_i8(v3 * inv_sc) & 0xFF;
    int32_t packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);

    x_i8x4[(int64_t)row * (int64_t)(K >> 2) + (int64_t)(g * 32 + lane)] = packed;
    if (lane == 0) {
        x_sc[(int64_t)row * (int64_t)n_g128 + (int64_t)g] = sc;
    }
}

// 2. Single-launch CTA-uniform Weight-Stationary Dynamic 2-Tier MoE GEMV:
//    e < k_w4:  Exact NVFP4 E2M1 (2x int8 DP4A) + UE4M3 block-16 scales + per-expert global_scale
//    e >= k_w4: Split-K st16x256-A8 (Irwin-Hall Gaussian int8x4 DP4A in FWHT-128 domain)
template<int M_TILE>
static __device__ __forceinline__ void ck_dyn2tier_ws_body(
    const int32_t*  __restrict__ x_i8x4,     // [E_act, M_total, K/4]
    const float*    __restrict__ x_sc,       // [E_act, M_total, K/128]
    const uint32_t* __restrict__ W4_qdata,   // [k_w4, N, K/8] uint32 view of packed NVFP4 uint8 [k_w4, N, K/2]
    const uint8_t*  __restrict__ W4_bscale,  // [k_w4, N, K/16] FP8 E4M3FN block-16 scales
    const float*    __restrict__ W4_gscale,  // [k_w4] float32 per-expert global scales
    const uint32_t* __restrict__ Tiles,      // [E_act - k_w4, N/16, K/256, 328] st16x256 super-tiles
    float*          __restrict__ y_out,      // [E_act, M_total, N]
    int32_t E_act,
    int32_t k_w4,
    int32_t M_total,
    int32_t m_off,
    int32_t N,
    int32_t K
) {
    const int n_rt = N >> 4;
    const int blk = (int)blockIdx.x;
    const int e = blk / n_rt;
    const int rt = blk - e * n_rt;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    if (e >= E_act || rt >= n_rt) return;

    const int k4 = K >> 2;
    const int n_g128 = K >> 7;
    const int32_t* x_e = x_i8x4 + ((int64_t)e * M_total + m_off) * (int64_t)k4;
    const float* xsc_e = x_sc + ((int64_t)e * M_total + m_off) * (int64_t)n_g128;

    if (e < k_w4) {
        // CTA-uniform Exact NVFP4 E2M1 DP4A path: 4 warps each own 4 rows of the 16-row tile.
        const int k8 = K >> 3;
        const float gs_half = W4_gscale[e] * 0.5f; // 0.5x cancels exact 2x E2M1 int8 encoding
        #pragma unroll
        for (int r_sub = 0; r_sub < 4; ++r_sub) {
            const int row = rt * 16 + warp * 4 + r_sub;
            const uint32_t* wr = W4_qdata + ((int64_t)e * N + row) * (int64_t)k8;
            const uint8_t* sr = W4_bscale + ((int64_t)e * N + row) * (int64_t)(K >> 4);
            float acc[M_TILE];
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

            for (int i = lane; i < k8; i += 32) {
                uint32_t p = __ldg(wr + i);
                float wsc = ck_d2_e4m3_to_f32((uint32_t)__ldg(sr + (i >> 1))) * gs_half;
                int g128 = i >> 4;
                int32_t w0 = ck_d2_e2m1_4nib_to_s8x4(p & 0xFFFFu);
                int32_t w1 = ck_d2_e2m1_4nib_to_s8x4(p >> 16);
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    const int32_t* xr = x_e + (int64_t)m * k4;
                    float xsc_val = __ldg(xsc_e + (int64_t)m * n_g128 + g128);
                    int32_t x0 = __ldg(xr + i * 2 + 0);
                    int32_t x1 = __ldg(xr + i * 2 + 1);
                    int32_t dot = ck_d2_dp4a(w0, x0, 0);
                    dot = ck_d2_dp4a(w1, x1, dot);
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
    } else {
        // CTA-uniform Split-K st16x256-A8 (Irwin-Hall Gaussian DP4A in FWHT-128 domain).
        __shared__ float smem[4][M_TILE][16];
        const int e_st = e - k_w4;
        const int n_k256 = K >> 8;
        const int r_in_tile = lane >> 1;
        const int half = lane & 1;
        const uint32_t* e_tiles = Tiles + (int64_t)e_st * (int64_t)n_rt * (int64_t)n_k256 * 328LL;

        float acc[M_TILE];
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

        for (int kb = warp; kb < n_k256; kb += 4) {
            const uint32_t* src = e_tiles + ((int64_t)rt * (int64_t)n_k256 + (int64_t)kb) * 328LL;
            uint32_t ws[10];
            ws[0] = __ldg(src + lane * 4 + 0); ws[1] = __ldg(src + lane * 4 + 1);
            ws[2] = __ldg(src + lane * 4 + 2); ws[3] = __ldg(src + lane * 4 + 3);
            ws[4] = __ldg(src + 128 + lane * 4 + 0); ws[5] = __ldg(src + 128 + lane * 4 + 1);
            ws[6] = __ldg(src + 128 + lane * 4 + 2); ws[7] = __ldg(src + 128 + lane * 4 + 3);
            ws[8] = __ldg(src + 256 + lane * 2 + 0); ws[9] = __ldg(src + 256 + lane * 2 + 1);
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
        if (warp == 0 && lane < 16) {
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                y_out[((int64_t)e * M_total + (m_off + m)) * (int64_t)N + (int64_t)(rt * 16 + lane)] =
                    smem[0][m][lane] + smem[1][m][lane] + smem[2][m][lane] + smem[3][m][lane];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4)
ck_dyn2tier_moe_dp4a_ws_m1(
    const int32_t* xi, const float* xs, const uint32_t* wq, const uint8_t* wbs, const float* wgs,
    const uint32_t* t, float* y, int32_t E, int32_t kw, int32_t Mt, int32_t moff, int32_t N, int32_t K
) { ck_dyn2tier_ws_body<1>(xi, xs, wq, wbs, wgs, t, y, E, kw, Mt, moff, N, K); }

extern "C" __global__ void __launch_bounds__(128, 4)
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
    "ck_quant_act_k128_dual_i8",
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
        prog_name="dyn2tier_moe_nvfp4_fwht128.cu",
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


def quant_act_k128_dual_i8_cuda(x: torch.Tensor, k_w4: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch dual-mode per-k128 INT8 quantizer: e<k_w4 unrotated, e>=k_w4 FWHT-128 rotated."""
    if not x.is_cuda:
        raise ValueError("quant_act_k128_dual_i8_cuda requires a CUDA tensor")
    if x.ndim != 3 or x.shape[-1] % 128 != 0:
        raise ValueError(f"Expected 3D [E_act, M, K] with K%128==0, got {tuple(x.shape)}")
    E_act, M, K = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if not (0 <= k_w4 <= E_act):
        raise ValueError(f"k_w4={k_w4} out of range [0, {E_act}]")
    x_f32 = x.float().contiguous()
    x_i8x4 = torch.empty((E_act, M, K // 4), dtype=torch.int32, device=x.device)
    x_sc = torch.empty((E_act, M, K // 128), dtype=torch.float32, device=x.device)
    if E_act == 0 or M == 0 or K == 0:
        return x_i8x4, x_sc
    mod = _get_dyn2tier_runtime(x.device)
    mod.launch(
        "ck_quant_act_k128_dual_i8",
        (_i32(E_act * M * (K // 128), "grid_x"), 1, 1),
        (32, 1, 1),
        [
            ctypes.c_uint64(x_f32.data_ptr()),
            ctypes.c_uint64(x_i8x4.data_ptr()),
            ctypes.c_uint64(x_sc.data_ptr()),
            ctypes.c_int32(_i32(E_act, "E_act")),
            ctypes.c_int32(_i32(k_w4, "k_w4")),
            ctypes.c_int32(_i32(M, "M")),
            ctypes.c_int32(_i32(K, "K")),
        ],
    )
    return x_i8x4, x_sc


def quant_act_k128_dual_i8_cpu(x: torch.Tensor, k_w4: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference for dual-mode per-k128 INT8 quantizer (FWHT-128 on e >= k_w4)."""
    if x.ndim != 3 or x.shape[-1] % 128 != 0:
        raise ValueError(f"Expected 3D [E_act, M, K] with K%128==0, got {tuple(x.shape)}")
    E_act, M, K = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    xf = x.float().clone()
    if k_w4 < E_act:
        xf[k_w4:] = _fwht128_cpu_ref(xf[k_w4:])
    xg = xf.reshape(E_act, M, K // 128, 128)
    am = xg.abs().amax(dim=-1)
    sc = torch.where(am > 0.0, am / 127.0, torch.zeros_like(am))
    inv_sc = torch.where(am > 0.0, 127.0 / am.clamp_min(1e-38), torch.zeros_like(am))
    q = torch.round(xg * inv_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    x_i8x4 = q.reshape(E_act, M, K // 4, 4).contiguous().view(torch.int32).reshape(E_act, M, K // 4)
    return x_i8x4, sc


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
) -> torch.Tensor:
    """Single-launch Weight-Stationary Dynamic 2-Tier MoE GEMV (Exact NVFP4-E2M1 + FWHT-128 st16x256).

    Args:
        x: [E_act, M, K] float32/bf16/fp16 activations.
        w4_qdata: [k_w4, N, K/2] uint8 packed NVFP4 E2M1 nibbles (2 nibbles/byte, exact packer layout).
        w4_bscale: [k_w4, N, K/16] float8_e4m3fn (or uint8 view) block-16 scales.
        w4_gscale: [k_w4] float32 per-expert global scales.
        st16_tiles: [E_act - k_w4, N/16, K/256, 328] int32 packed st16x256 super-tiles.
        k_w4: number of leading NVFP4 experts in [0, E_act].
    """
    if x_i8x4 is None or x_sc is None:
        x_i8x4, x_sc = quant_act_k128_dual_i8_cuda(x, k_w4=k_w4)
    if x_i8x4.ndim != 3:
        raise ValueError(f"Expected 3D x_i8x4 [E_act, M, K/4], got {tuple(x_i8x4.shape)}")
    E_act, M_total, k4 = int(x_i8x4.shape[0]), int(x_i8x4.shape[1]), int(x_i8x4.shape[2])
    K = k4 * 4
    if K % 256 != 0:
        raise ValueError(f"Expected K divisible by 256, got K={K}")
    if not (0 <= k_w4 <= E_act):
        raise ValueError(f"k_w4={k_w4} out of range [0, {E_act}]")
    k_st = E_act - k_w4

    if k_w4 > 0:
        N = int(w4_qdata.shape[1])
        assert_same_cuda_device(x_i8x4, x_sc, w4_qdata, w4_bscale, w4_gscale)
        if w4_qdata.shape != (k_w4, N, K // 2) or w4_bscale.shape != (k_w4, N, K // 16) or w4_gscale.shape != (k_w4,):
            raise ValueError(f"NVFP4 shape mismatch: q={tuple(w4_qdata.shape)} bs={tuple(w4_bscale.shape)} gs={tuple(w4_gscale.shape)}")
    else:
        N = int(st16_tiles.shape[1]) * 16
        assert_same_cuda_device(x_i8x4, x_sc, st16_tiles)

    if k_st > 0:
        assert_same_cuda_device(x_i8x4, st16_tiles)
        if st16_tiles.shape != (k_st, N // 16, K // 256, 328):
            raise ValueError(f"st16_tiles shape mismatch: got {tuple(st16_tiles.shape)}, expected {(k_st, N // 16, K // 256, 328)}")
    if N % 16 != 0:
        raise ValueError(f"Expected N divisible by 16, got N={N}")

    x_i8x4_c = x_i8x4.contiguous()
    x_sc_c = x_sc.float().contiguous()
    w4_q_c = w4_qdata.contiguous()
    w4_bs_c = w4_bscale.contiguous()
    w4_gs_c = w4_gscale.float().contiguous()
    st_c = st16_tiles.contiguous()

    y_out = torch.empty((E_act, M_total, N), dtype=torch.float32, device=x_i8x4.device)
    if E_act == 0 or M_total == 0 or N == 0:
        return y_out

    mod = _get_dyn2tier_runtime(x_i8x4.device)
    grid = (_i32(E_act * (N // 16), "grid_x"), 1, 1)
    m_off = 0
    while m_off < M_total:
        rem = M_total - m_off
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
                ctypes.c_int32(_i32(E_act, "E_act")),
                ctypes.c_int32(_i32(k_w4, "k_w4")),
                ctypes.c_int32(_i32(M_total, "M_total")),
                ctypes.c_int32(_i32(m_off, "m_off")),
                ctypes.c_int32(_i32(N, "N")),
                ctypes.c_int32(_i32(K, "K")),
            ],
        )
        m_off += step
    return y_out


def _dequant_nvfp4_ref(w4_qdata: torch.Tensor, w4_bscale: torch.Tensor, w4_gscale: torch.Tensor) -> torch.Tensor:
    """Exact reference dequantization of packed NVFP4 E2M1 [E, N, K/2] uint8 -> [E, N, K] float32."""
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=w4_qdata.device)
    lo = w4_qdata & 0x0F
    hi = (w4_qdata >> 4) & 0x0F
    nibs = torch.stack([lo, hi], dim=-1).reshape(w4_qdata.shape[0], w4_qdata.shape[1], -1)
    mag = lut[(nibs & 0x07).long()]
    sgn = torch.where((nibs & 0x08) != 0, -1.0, 1.0)
    vals = (mag * sgn).reshape(w4_qdata.shape[0], w4_qdata.shape[1], -1, 16)
    return (vals * w4_bscale.float().unsqueeze(-1) * w4_gscale.float()[:, None, None, None]).reshape(
        w4_qdata.shape[0], w4_qdata.shape[1], -1
    )


def _dequant_st16_tiles_ref(st16_tiles: torch.Tensor, *, inverse_fwht: bool = False) -> torch.Tensor:
    """Exact vectorized Irwin-Hall decode of st16x256 super-tiles [E, N/16, K/256, 328] -> [E, N, K] float32.

    If `inverse_fwht=False` (default), returns weights in the FWHT-128 domain (for direct dot with
    FWHT-128 rotated activations). If `inverse_fwht=True`, applies orthogonal FWHT-128 back to
    original weight space.
    """
    import numpy as np

    with np.errstate(over="ignore"):
        t = st16_tiles.detach().cpu().numpy().view(np.uint32)
        E, n_rt, n_k256, _ = t.shape
        N, K = n_rt * 16, n_k256 * 256
        sc_u16 = t[..., 320:328].view(np.uint16)
        scales = (sc_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

        ws = np.empty((E, n_rt, n_k256, 32, 10), dtype=np.uint32)
        ws[..., 0:4] = t[..., 0:128].reshape(E, n_rt, n_k256, 32, 4)
        ws[..., 4:8] = t[..., 128:256].reshape(E, n_rt, n_k256, 32, 4)
        ws[..., 8:10] = t[..., 256:320].reshape(E, n_rt, n_k256, 32, 2)

        state = np.zeros((E, n_rt, n_k256, 32), dtype=np.uint32)
        decoded = np.empty((E, n_rt, n_k256, 32, 128), dtype=np.float32)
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

        decoded = decoded.reshape(E, n_rt, n_k256, 16, 2, 128) * scales[..., :, None, None]
        out = np.transpose(decoded, (0, 1, 3, 2, 4, 5)).reshape(E, N, K)
    res = torch.from_numpy(out).to(st16_tiles.device)
    return _fwht128_cpu_ref(res.cpu()).to(st16_tiles.device) if inverse_fwht else res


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
) -> torch.Tensor:
    """Exact CPU reference matching dyn2tier_moe_dp4a_ws_cuda (NVFP4 + FWHT-128 st16x256)."""
    if x_i8x4 is None or x_sc is None:
        x_i8x4, x_sc = quant_act_k128_dual_i8_cpu(x, k_w4=k_w4)
    E_act, M_total, k4 = x_i8x4.shape
    K = k4 * 4
    xq = x_i8x4.contiguous().view(torch.int8).reshape(E_act, M_total, K // 128, 128).float()
    x_deq = (xq * x_sc.float().unsqueeze(-1)).reshape(E_act, M_total, K)
    N = int(w4_qdata.shape[1]) if k_w4 > 0 else int(st16_tiles.shape[1]) * 16
    y_out = torch.empty((E_act, M_total, N), dtype=torch.float32, device=x_i8x4.device)
    if k_w4 > 0:
        w4_f = _dequant_nvfp4_ref(w4_qdata, w4_bscale, w4_gscale)
        y_out[:k_w4] = torch.bmm(x_deq[:k_w4], w4_f.transpose(1, 2))
    if E_act - k_w4 > 0:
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
