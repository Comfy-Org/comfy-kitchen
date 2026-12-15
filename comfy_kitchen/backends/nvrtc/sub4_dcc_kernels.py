# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Header-free NVRTC CUDA kernels and CPU references for sub-4-bit and DCC codecs.

Ops registered on ``nvrtc_cuda`` (``{"cuda"}``) and ``nvrtc_cpu`` (``{"cpu"}``):
  - ``zplane_bf16_gemv``: 12+4 bit-exact lossless BF16 DCC GEMV
  - ``e5m2_dcc_gemv``: 6+2 FP8 E5M2 DCC GEMV
  - ``e2m1_shift_unpack`` / ``e2m1_gemv``: Zero-I2F Ada/Ampere E2M1 FP4 shift-unpack & GEMV
  - ``llvq_tetra48_gemv``: 48-centroid lattice vector quantization GEMV
  - ``st16x256_trellis_gemv``: Contiguous 1,312-byte st16x256 trellis super-tile GEMV
"""

from __future__ import annotations

import ctypes
from typing import Any

import torch

from comfy_kitchen.allocation import allocation_context
from comfy_kitchen.constraints import ExactDims, FunctionConstraints, ParamConstraint, ValidationResult

from . import register_nvrtc_op
from .runtime import assert_same_cuda_device, get_nvrtc_module, safe_int

_SUB4_MODULE_KEY = "sub4_dcc_codecs"
_FLOAT_DTYPES = frozenset({torch.float32, torch.float16, torch.bfloat16})

SUB4_DCC_NVRTC_KERNELS_SRC = r"""
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float ck_s4_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

// Pure integer shift/bit E2M1 FP4 unpack (0 F2I.*F16, 0 LUT loads, 0 spills).
__device__ __forceinline__ float ck_s4_unpack_e2m1(uint32_t code) {
    uint32_t sign = (code & 8u) << 28;
    uint32_t mag = code & 7u;
    uint32_t bits = 0u;
    if (mag == 1u) {
        bits = 0x3F000000u;
    } else if (mag >= 2u) {
        uint32_t exp_bits = ((mag >> 1) + 126u) << 23;
        uint32_t mant_bits = (mag & 1u) << 22;
        bits = exp_bits | mant_bits;
    }
    return __uint_as_float(sign | bits);
}

// Exact integer-bit E5M2 byte -> FP32 decode (0 F2I, header-free).
__device__ __forceinline__ float ck_s4_decode_e5m2(uint32_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t ex = (b >> 2) & 31u;
    uint32_t mant = b & 3u;
    float v;
    if (ex == 0u) {
        v = __fmul_rn((float)mant, 1.52587890625e-05f);
    } else if (ex == 31u) {
        v = __uint_as_float(mant ? 0x7FC00000u : 0x7F800000u);
    } else {
        v = __uint_as_float(((ex + 112u) << 23) | (mant << 21));
    }
    return sign ? -v : v;
}

// 1. Zero-Plane 12+4 bit-exact lossless BF16 DCC GEMV (flattened (M, n_block) on blockIdx.x).
extern "C" __global__ void __launch_bounds__(256)
ck_zplane_bf16_gemv_f32(
    const float*   __restrict__ x,
    const int16_t* __restrict__ hi12,
    const uint8_t* __restrict__ lo4,
    float*         __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K
) {
    if (M <= 0 || N <= 0) return;
    int32_t n_blocks = (N + (int32_t)blockDim.x - 1) / (int32_t)blockDim.x;
    int32_t blk = (int32_t)blockIdx.x;
    int32_t m = blk / n_blocks;
    int32_t n_blk = blk - m * n_blocks;
    int32_t n = n_blk * (int32_t)blockDim.x + (int32_t)threadIdx.x;
    if (m >= M || n >= N) return;
    const float* x_row = x + (uint64_t)m * (uint64_t)K;
    const int16_t* h_row = hi12 + (uint64_t)n * (uint64_t)K;
    const uint8_t* l_row = lo4 + (uint64_t)n * (uint64_t)(K >> 1);
    float acc = 0.0f;
    for (int32_t k = 0; k < K; ++k) {
        uint32_t hi = ((uint32_t)(uint16_t)h_row[k]) & 0xFFFu;
        uint32_t b = (uint32_t)l_row[k >> 1];
        uint32_t lo = (k & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
        float w = __uint_as_float(((hi << 4) | lo) << 16);
        acc = __fadd_rn(acc, __fmul_rn(x_row[k], w));
    }
    y[(uint64_t)m * (uint64_t)N + (uint64_t)n] = acc;
}

// 2. Zero-Plane 6+2 E5M2 DCC GEMV (flattened (M, n_block) on blockIdx.x).
extern "C" __global__ void __launch_bounds__(256)
ck_e5m2_dcc_gemv_f32(
    const float*   __restrict__ x,
    const uint8_t* __restrict__ hi6,
    const uint8_t* __restrict__ lo2,
    const float*   __restrict__ row_scales,
    float*         __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K
) {
    if (M <= 0 || N <= 0) return;
    int32_t n_blocks = (N + (int32_t)blockDim.x - 1) / (int32_t)blockDim.x;
    int32_t blk = (int32_t)blockIdx.x;
    int32_t m = blk / n_blocks;
    int32_t n_blk = blk - m * n_blocks;
    int32_t n = n_blk * (int32_t)blockDim.x + (int32_t)threadIdx.x;
    if (m >= M || n >= N) return;
    const float* x_row = x + (uint64_t)m * (uint64_t)K;
    const uint8_t* h_row = hi6 + (uint64_t)n * (uint64_t)K;
    const uint8_t* l_row = lo2 + (uint64_t)n * (uint64_t)(K >> 2);
    float acc = 0.0f;
    for (int32_t k = 0; k < K; ++k) {
        uint32_t hi = ((uint32_t)h_row[k]) & 0x3Fu;
        uint32_t lo = (((uint32_t)l_row[k >> 2]) >> ((k & 3) * 2)) & 3u;
        float w = ck_s4_decode_e5m2((hi << 2) | lo);
        acc = __fadd_rn(acc, __fmul_rn(x_row[k], w));
    }
    float sc = (row_scales != 0) ? row_scales[n] : 1.0f;
    y[(uint64_t)m * (uint64_t)N + (uint64_t)n] = __fmul_rn(acc, sc);
}

// 3a. E2M1 shift-unpack -> FP32 dense [N, K] (lo_first nibble packing: (c1 << 4) | c0).
extern "C" __global__ void __launch_bounds__(256, 2)
ck_e2m1_shift_unpack_f32(
    const uint8_t* __restrict__ w_packed,
    const float*   __restrict__ scales,
    float*         __restrict__ out,
    int32_t N,
    int32_t K,
    int32_t group_size
) {
    int32_t half_k = K >> 1;
    int64_t total_bytes = (int64_t)N * (int64_t)half_k;
    int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= total_bytes) return;

    int32_t row = (int32_t)(idx / half_k);
    int32_t b = (int32_t)(idx - (int64_t)row * (int64_t)half_k);
    int32_t k0 = b << 1;
    int32_t num_groups = K / group_size;
    float sc0 = scales[(uint64_t)row * (uint64_t)num_groups + (uint64_t)(k0 / group_size)];
    float sc1 = scales[(uint64_t)row * (uint64_t)num_groups + (uint64_t)((k0 + 1) / group_size)];
    uint8_t packed = w_packed[idx];
    uint64_t out_off = (uint64_t)row * (uint64_t)K + (uint64_t)k0;
    out[out_off] = ck_s4_unpack_e2m1((uint32_t)(packed & 0x0Fu)) * sc0;
    out[out_off + 1u] = ck_s4_unpack_e2m1((uint32_t)((packed >> 4) & 0x0Fu)) * sc1;
}

// 3b. E2M1 shift-unpack fused GEMV (flattened (M, n_block) on blockIdx.x, 8 warps = 8 rows per block).
extern "C" __global__ void __launch_bounds__(256, 2)
ck_e2m1_gemv_f32(
    const float*   __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const float*   __restrict__ scales,
    float*         __restrict__ y_out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size
) {
    if (M <= 0 || N <= 0) return;
    int32_t warp_in_block = (int32_t)(threadIdx.x >> 5);
    int32_t lane = (int32_t)(threadIdx.x & 31);
    int32_t n_blocks = (N + 7) >> 3;
    int32_t blk = (int32_t)blockIdx.x;
    int32_t m = blk / n_blocks;
    int32_t n_blk = blk - m * n_blocks;
    int32_t row = n_blk * 8 + warp_in_block;
    if (row >= N || m >= M) return;

    int32_t half_k = K >> 1;
    int32_t num_groups = K / group_size;
    const float* x_row = x + (uint64_t)m * (uint64_t)K;
    const uint8_t* w_row = w_packed + (uint64_t)row * (uint64_t)half_k;
    const float* s_row = scales + (uint64_t)row * (uint64_t)num_groups;

    float acc = 0.0f;
    for (int32_t b = lane; b < half_k; b += 32) {
        uint8_t packed = w_row[b];
        int32_t k0 = b << 1;
        float sc0 = s_row[k0 / group_size];
        float sc1 = s_row[(k0 + 1) / group_size];
        float w0 = ck_s4_unpack_e2m1((uint32_t)(packed & 0x0Fu)) * sc0;
        float w1 = ck_s4_unpack_e2m1((uint32_t)((packed >> 4) & 0x0Fu)) * sc1;
        acc += x_row[k0] * w0 + x_row[k0 + 1] * w1;
    }
    for (int32_t off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        y_out[(uint64_t)m * (uint64_t)N + (uint64_t)row] = acc;
    }
}

// 4. LLVQ-Tetra48 lattice GEMV (flattened (M, n_block) on blockIdx.x, 8 rows per block).
extern "C" __global__ void __launch_bounds__(256, 2)
ck_llvq_tetra48_gemv_f32(
    const float*   __restrict__ x,
    const int32_t* __restrict__ codes,
    const float*   __restrict__ scales,
    const float*   __restrict__ codebook,
    float*         __restrict__ y_out,
    int32_t M,
    int32_t N,
    int32_t G,
    int32_t D_lat,
    int32_t cb_size
) {
    if (M <= 0 || N <= 0) return;
    int32_t warp_in_block = (int32_t)(threadIdx.x >> 5);
    int32_t lane = (int32_t)(threadIdx.x & 31);
    int32_t n_blocks = (N + 7) >> 3;
    int32_t blk = (int32_t)blockIdx.x;
    int32_t m = blk / n_blocks;
    int32_t n_blk = blk - m * n_blocks;
    int32_t row = n_blk * 8 + warp_in_block;
    if (row >= N || m >= M) return;

    int32_t K = G * D_lat;
    const float* x_row = x + (uint64_t)m * (uint64_t)K;
    const int32_t* c_row = codes + (uint64_t)row * (uint64_t)G;
    const float* s_row = scales + (uint64_t)row * (uint64_t)G;

    float acc = 0.0f;
    for (int32_t g = lane; g < G; g += 32) {
        int32_t cid = c_row[g];
        if (cid < 0) cid = 0;
        if (cid >= cb_size) cid = cb_size - 1;
        float sc = s_row[g];
        const float* cb_vec = codebook + (uint64_t)cid * (uint64_t)D_lat;
        int32_t k_base = g * D_lat;
        float g_acc = 0.0f;
        for (int32_t d = 0; d < D_lat; ++d) {
            float w = __fmul_rn(cb_vec[d], sc);
            g_acc = __fadd_rn(g_acc, __fmul_rn(x_row[k_base + d], w));
        }
        acc += g_acc;
    }
    for (int32_t off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        y_out[(uint64_t)m * (uint64_t)N + (uint64_t)row] = acc;
    }
}

// 5. Real st16x256 contiguous super-tile trellis decoder & GEMV (Ada/Blackwell portable, 0 spills).
__device__ __forceinline__ uint32_t ck_s4_trellis_ih_s8x4(uint32_t idx0, uint32_t idx1) {
    uint32_t m0 = idx0 * 0x9E3779B9u;
    uint32_t h0 = m0 ^ (m0 >> 13);
    uint32_t s0 = (h0 & 0x0F0F0F0Fu) + ((h0 >> 4) & 0x0F0F0F0Fu);
    uint32_t a  = (s0 + (s0 >> 8)) + 0x00E200E2u;
    uint32_t m1 = idx1 * 0x9E3779B9u;
    uint32_t h1 = m1 ^ (m1 >> 13);
    uint32_t s1 = (h1 & 0x0F0F0F0Fu) + ((h1 >> 4) & 0x0F0F0F0Fu);
    uint32_t b  = (s1 + (s1 >> 8)) + 0x00E200E2u;
    return __byte_perm(a, b, 0x6420u);
}

__device__ __forceinline__ uint32_t ck_s4_st16_get_b10(const uint32_t* ws, int s) {
    const int bp = s * 10;
    const int wi = bp >> 5;
    const int sh = bp & 31;
    uint32_t cur = ws[wi];
    uint32_t nxt = (wi + 1 < 10) ? ws[wi + 1] : 0u;
    return __funnelshift_r(cur, nxt, sh) & 0x3FFu;
}

// Pack W_t25[N, K/128, 10] u32 + S_g256[N, K/256] bf16 -> Tiles[N/16, K/256, 328] u32.
extern "C" __global__ void __launch_bounds__(128, 4)
ck_st16x256_pack_tiles(
    const uint32_t* __restrict__ W_t25,
    const uint16_t* __restrict__ S_g256,
    uint32_t*       __restrict__ Tiles_out,
    int32_t N,
    int32_t K
) {
    int n_rt = N >> 4;
    int n_k256 = K >> 8;
    int n_blk128 = K >> 7;
    int64_t tot_tiles = (int64_t)n_rt * (int64_t)n_k256;
    int64_t tid_w = (int64_t)blockIdx.x * 4LL + ((int64_t)threadIdx.x >> 5);
    if (tid_w >= tot_tiles) return;
    int lane = (int)threadIdx.x & 31;

    int kb = (int)(tid_w % n_k256);
    int rt = (int)(tid_w / n_k256);

    int r_in_tile = lane >> 1;
    int half = lane & 1;
    int row = rt * 16 + r_in_tile;
    int b128 = kb * 2 + half;

    const uint32_t* wp = W_t25 + ((int64_t)row * n_blk128 + b128) * 10LL;
    uint32_t* dst = Tiles_out + tid_w * 328LL;
    dst[      lane * 4 + 0] = wp[0];
    dst[      lane * 4 + 1] = wp[1];
    dst[      lane * 4 + 2] = wp[2];
    dst[      lane * 4 + 3] = wp[3];
    dst[128 + lane * 4 + 0] = wp[4];
    dst[128 + lane * 4 + 1] = wp[5];
    dst[128 + lane * 4 + 2] = wp[6];
    dst[128 + lane * 4 + 3] = wp[7];
    dst[256 + lane * 2 + 0] = wp[8];
    dst[256 + lane * 2 + 1] = wp[9];
    if (lane < 16) {
        uint16_t* sc_dst = reinterpret_cast<uint16_t*>(dst + 320);
        sc_dst[lane] = S_g256[(int64_t)(rt * 16 + lane) * n_k256 + kb];
    }
}

// st16x256 trellis super-tile GEMV: y[m, n] = sum_k x[m, k] * decode_st16x256(Tiles)[n, k].
// Grid: (M * (N/16), 1, 1), Block: (32, 1, 1) — 1 warp owns 16 output rows (2 lanes per row = two 128-K halves).
extern "C" __global__ void __launch_bounds__(32, 8)
ck_st16x256_trellis_gemv_f32(
    const float*    __restrict__ x,
    const uint32_t* __restrict__ Tiles,
    float*          __restrict__ y_out,
    int32_t M,
    int32_t N,
    int32_t K
) {
    const int n_rt = N >> 4;
    if (M <= 0 || n_rt <= 0) return;
    const int blk = (int)blockIdx.x;
    const int m = blk / n_rt;
    const int rt = blk - m * n_rt;
    const int lane = (int)threadIdx.x;
    if (m >= M || rt >= n_rt) return;

    const int n_k256 = K >> 8;
    const int r_in_tile = lane >> 1;
    const int half = lane & 1;
    const float* x_row = x + (int64_t)m * (int64_t)K;

    float acc = 0.0f;
    for (int kb = 0; kb < n_k256; ++kb) {
        const uint32_t* src = Tiles + ((int64_t)rt * (int64_t)n_k256 + (int64_t)kb) * 328LL;
        uint32_t ws[10];
        ws[0] = __ldg(src + lane * 4 + 0);
        ws[1] = __ldg(src + lane * 4 + 1);
        ws[2] = __ldg(src + lane * 4 + 2);
        ws[3] = __ldg(src + lane * 4 + 3);
        ws[4] = __ldg(src + 128 + lane * 4 + 0);
        ws[5] = __ldg(src + 128 + lane * 4 + 1);
        ws[6] = __ldg(src + 128 + lane * 4 + 2);
        ws[7] = __ldg(src + 128 + lane * 4 + 3);
        ws[8] = __ldg(src + 256 + lane * 2 + 0);
        ws[9] = __ldg(src + 256 + lane * 2 + 1);
        const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(src + 320);
        float sc = ck_s4_bf16_to_f32(__ldg(sc_ptr + r_in_tile));

        uint32_t state = 0u;
        int k_base = kb * 256 + half * 128;
        #pragma unroll
        for (int s = 0; s < 32; ++s) {
            uint32_t b10 = ck_s4_st16_get_b10(ws, s);
            uint32_t idx0 = (state << 5) | (b10 & 0x1Fu);
            uint32_t idx1 = ((idx0 & 0xFFu) << 5) | (b10 >> 5);
            state = idx1 & 0xFFu;
            uint32_t w4 = ck_s4_trellis_ih_s8x4(idx0, idx1);
            int k0 = k_base + s * 4;
            acc = fmaf(__fmul_rn((float)((int8_t)(w4 & 0xFFu)), sc), x_row[k0 + 0], acc);
            acc = fmaf(__fmul_rn((float)((int8_t)((w4 >> 8) & 0xFFu)), sc), x_row[k0 + 1], acc);
            acc = fmaf(__fmul_rn((float)((int8_t)((w4 >> 16) & 0xFFu)), sc), x_row[k0 + 2], acc);
            acc = fmaf(__fmul_rn((float)((int8_t)((w4 >> 24) & 0xFFu)), sc), x_row[k0 + 3], acc);
        }
    }

    float total = acc + __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (half == 0) {
        y_out[(int64_t)m * (int64_t)N + (int64_t)(rt * 16 + r_in_tile)] = total;
    }
}
"""

SUB4_DCC_KERNEL_NAMES = (
    "ck_zplane_bf16_gemv_f32",
    "ck_e5m2_dcc_gemv_f32",
    "ck_e2m1_shift_unpack_f32",
    "ck_e2m1_gemv_f32",
    "ck_llvq_tetra48_gemv_f32",
    "ck_st16x256_pack_tiles",
    "ck_st16x256_trellis_gemv_f32",
)


def _get_sub4_runtime(device: torch.device | int | None = None):
    return get_nvrtc_module(
        _SUB4_MODULE_KEY,
        src=SUB4_DCC_NVRTC_KERNELS_SRC,
        kernel_names=SUB4_DCC_KERNEL_NAMES,
        prog_name="sub4_dcc_codecs.cu",
        device=device,
    )


# =============================================================================
# Bit-exact plane splitting / merging and trellis packing helpers
# =============================================================================


def zplane_split_bf16(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a BF16 tensor [..., K] (even K) into 12-bit hi and packed 4-bit lo planes."""
    if w.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 tensor, got {w.dtype}")
    if w.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even, got {w.shape[-1]}")
    bits = w.contiguous().view(torch.uint16).to(torch.int32)
    hi12 = ((bits >> 4) & 0xFFF).to(torch.int16)
    lo = (bits & 0xF).to(torch.uint8)
    lo_packed = (lo[..., 0::2] | (lo[..., 1::2] << 4)).contiguous()
    return hi12.contiguous(), lo_packed


def zplane_merge_bf16(hi12: torch.Tensor, lo4: torch.Tensor) -> torch.Tensor:
    """Reconstruct a bit-exact BF16 tensor from (hi12, lo4) planes."""
    hi = hi12.to(torch.int32) & 0xFFF
    lo_even = (lo4 & 0xF).to(torch.int32)
    lo_odd = ((lo4 >> 4) & 0xF).to(torch.int32)
    lo = torch.stack((lo_even, lo_odd), dim=-1).reshape(hi.shape)
    bits = ((hi << 4) | lo).to(torch.uint16)
    return bits.contiguous().view(torch.bfloat16)


def e5m2_split_planes(w_e5m2_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split raw E5M2 uint8 bytes [..., K] (K % 4 == 0) into (hi6, packed lo2) planes."""
    if w_e5m2_u8.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 tensor of E5M2 bytes, got {w_e5m2_u8.dtype}")
    if w_e5m2_u8.shape[-1] % 4 != 0:
        raise ValueError(f"Last dimension must be divisible by 4, got {w_e5m2_u8.shape[-1]}")
    raw = w_e5m2_u8.contiguous()
    hi6 = ((raw >> 2) & 0x3F).contiguous()
    lo = raw & 0x3
    lo_packed = (
        lo[..., 0::4]
        | (lo[..., 1::4] << 2)
        | (lo[..., 2::4] << 4)
        | (lo[..., 3::4] << 6)
    ).contiguous()
    return hi6, lo_packed


def e5m2_merge_planes(hi6: torch.Tensor, lo2: torch.Tensor) -> torch.Tensor:
    """Reconstruct raw E5M2 uint8 bytes from (hi6, lo2) planes."""
    lo0 = lo2 & 0x3
    lo1 = (lo2 >> 2) & 0x3
    lo2_ = (lo2 >> 4) & 0x3
    lo3 = (lo2 >> 6) & 0x3
    lo = torch.stack((lo0, lo1, lo2_, lo3), dim=-1).reshape(hi6.shape)
    return (((hi6 & 0x3F) << 2) | lo).to(torch.uint8).contiguous()


def st16x256_pack_tiles(w_t25: torch.Tensor, s_g256: torch.Tensor) -> torch.Tensor:
    """Pack ``w_t25 [N, K/128, 10]`` (int32/uint32) and ``s_g256 [N, K/256]`` (bf16) into ``[N/16, K/256, 328]``."""
    n, n_blk128, ten = w_t25.shape
    if n % 16 != 0 or n_blk128 % 2 != 0 or ten != 10:
        raise ValueError(f"Expected w_t25 [N%16==0, (K/128)%2==0, 10], got {tuple(w_t25.shape)}")
    k = n_blk128 * 128
    n_rt = n // 16
    n_k256 = k // 256
    if tuple(s_g256.shape) != (n, n_k256):
        raise ValueError(f"Expected s_g256 {(n, n_k256)}, got {tuple(s_g256.shape)}")

    if w_t25.is_cuda:
        dev = assert_same_cuda_device(w_t25, s_g256)
        wc = w_t25.to(torch.int32).contiguous()
        sc = s_g256.to(torch.bfloat16).contiguous()
        with allocation_context():
            tiles = torch.empty((n_rt, n_k256, 328), device=dev, dtype=torch.int32)
        tot_tiles = n_rt * n_k256
        rt = _get_sub4_runtime(dev)
        rt.launch(
            "ck_st16x256_pack_tiles",
            grid=((tot_tiles + 3) // 4, 1, 1),
            block=(128, 1, 1),
            args=[
                ctypes.c_void_p(wc.data_ptr()),
                ctypes.c_void_p(sc.data_ptr()),
                ctypes.c_void_p(tiles.data_ptr()),
                ctypes.c_int32(n),
                ctypes.c_int32(k),
            ],
        )
        return tiles

    wc = w_t25.to(torch.int32).contiguous()
    sc_u16 = s_g256.to(torch.bfloat16).contiguous().view(torch.uint16).to(torch.int32)
    tiles = torch.zeros((n_rt, n_k256, 328), dtype=torch.int32)
    for rt_i in range(n_rt):
        for kb in range(n_k256):
            for lane in range(32):
                r_in_tile = lane >> 1
                half = lane & 1
                wp = wc[rt_i * 16 + r_in_tile, kb * 2 + half]
                tiles[rt_i, kb, lane * 4 : lane * 4 + 4] = wp[0:4]
                tiles[rt_i, kb, 128 + lane * 4 : 128 + lane * 4 + 4] = wp[4:8]
                tiles[rt_i, kb, 256 + lane * 2 : 256 + lane * 2 + 2] = wp[8:10]
            for p in range(8):
                lo = int(sc_u16[rt_i * 16 + 2 * p, kb].item()) & 0xFFFF
                hi = int(sc_u16[rt_i * 16 + 2 * p + 1, kb].item()) & 0xFFFF
                packed = (hi << 16) | lo
                if packed >= 0x80000000:
                    packed -= 0x100000000
                tiles[rt_i, kb, 320 + p] = packed
    return tiles


# =============================================================================
# Validation call rules
# =============================================================================


def _zplane_bf16_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    x, hi12, lo4 = kwargs.get("x"), kwargs.get("hi12"), kwargs.get("lo4")
    if x is None or hi12 is None or lo4 is None:
        return ValidationResult.fail("x", "x, hi12, and lo4 must not be None")
    m, k = x.shape
    n, hk = hi12.shape
    if m < 1 or n < 1 or k < 2 or k % 2 != 0 or hk != k:
        return ValidationResult.fail("hi12", f"expected K even and matching x {(m, k)}, got hi12 {(n, hk)}")
    if tuple(lo4.shape) != (n, k // 2):
        return ValidationResult.fail("lo4", f"expected {(n, k // 2)}, got {tuple(lo4.shape)}")
    return ValidationResult.ok()


def _e5m2_dcc_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    x, hi6, lo2 = kwargs.get("x"), kwargs.get("hi6"), kwargs.get("lo2")
    if x is None or hi6 is None or lo2 is None:
        return ValidationResult.fail("x", "x, hi6, and lo2 must not be None")
    m, k = x.shape
    n, hk = hi6.shape
    if m < 1 or n < 1 or k < 4 or k % 4 != 0 or hk != k:
        return ValidationResult.fail("hi6", f"expected K%4==0 and matching x {(m, k)}, got hi6 {(n, hk)}")
    if tuple(lo2.shape) != (n, k // 4):
        return ValidationResult.fail("lo2", f"expected {(n, k // 4)}, got {tuple(lo2.shape)}")
    row_scales = kwargs.get("row_scales")
    if row_scales is not None and tuple(row_scales.shape) != (n,):
        return ValidationResult.fail("row_scales", f"expected {(n,)}, got {tuple(row_scales.shape)}")
    return ValidationResult.ok()


def _e2m1_unpack_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    w_packed, scales = kwargs.get("w_packed"), kwargs.get("scales")
    gs, gs_err = safe_int(kwargs.get("group_size", 16), "group_size")
    if gs_err is not None:
        return gs_err
    assert gs is not None
    if w_packed is None or scales is None:
        return ValidationResult.fail("w_packed", "w_packed and scales must not be None")
    n, half_k = w_packed.shape
    k = half_k * 2
    if n < 1 or k < 2 or gs < 2 or k % gs != 0:
        return ValidationResult.fail("group_size", f"K={k} must be divisible by group_size={gs}")
    if tuple(scales.shape) != (n, k // gs):
        return ValidationResult.fail("scales", f"expected {(n, k // gs)}, got {tuple(scales.shape)}")
    return ValidationResult.ok()


def _e2m1_gemv_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    res = _e2m1_unpack_call_rule(kwargs)
    if not res.success:
        return res
    x = kwargs.get("x")
    w_packed = kwargs.get("w_packed")
    if x is None:
        return ValidationResult.fail("x", "x must not be None")
    k = int(w_packed.shape[1]) * 2
    if int(x.shape[0]) < 1 or int(x.shape[1]) != k:
        return ValidationResult.fail("x", f"expected x [M>=1, {k}], got {tuple(x.shape)}")
    return ValidationResult.ok()


def _llvq_tetra48_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    x, codes, scales, codebook = (
        kwargs.get("x"),
        kwargs.get("codes"),
        kwargs.get("scales"),
        kwargs.get("codebook"),
    )
    if x is None or codes is None or scales is None or codebook is None:
        return ValidationResult.fail("x", "x, codes, scales, and codebook must not be None")
    m, k = x.shape
    n, g = codes.shape
    cb_size, d_lat = codebook.shape
    if m < 1 or n < 1 or g < 1 or cb_size < 1 or d_lat < 1:
        return ValidationResult.fail("codes", "dimensions must be positive")
    if k != g * d_lat:
        return ValidationResult.fail("x", f"K={k} != G*D_lat={g * d_lat}")
    if tuple(scales.shape) != (n, g):
        return ValidationResult.fail("scales", f"expected {(n, g)}, got {tuple(scales.shape)}")
    return ValidationResult.ok()


def _st16x256_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    x, tiles = kwargs.get("x"), kwargs.get("tiles")
    if x is None or tiles is None:
        return ValidationResult.fail("x", "x and tiles must not be None")
    if tiles.ndim != 3 or int(tiles.shape[2]) != 328:
        return ValidationResult.fail("tiles", f"expected tiles [N/16, K/256, 328], got {tuple(tiles.shape)}")
    m, k = x.shape
    n_rt, n_k256, _ = tiles.shape
    if m < 1 or n_rt < 1 or n_k256 < 1 or k != n_k256 * 256:
        return ValidationResult.fail("x", f"expected x [M>=1, {n_k256 * 256}], got {tuple(x.shape)}")
    return ValidationResult.ok()


# =============================================================================
# CPU references (registered strictly on nvrtc_cpu / {"cpu"})
# =============================================================================

_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _decode_e5m2_bytes_cpu(raw_u8: torch.Tensor) -> torch.Tensor:
    b = raw_u8.to(torch.int32)
    negative = ((b >> 7) & 1) != 0
    ex = (b >> 2) & 31
    mant = b & 3
    sub = mant.float() * (2.0**-16)
    norm = torch.ldexp(1.0 + mant.float() * 0.25, ex - 15)
    val = torch.where(ex == 0, sub, norm)
    val = torch.where((ex == 31) & (mant == 0), torch.full_like(val, float("inf")), val)
    val = torch.where((ex == 31) & (mant != 0), torch.full_like(val, float("nan")), val)
    return torch.where(negative, -val, val)


def _cpu_zplane_bf16_gemv(x: torch.Tensor, hi12: torch.Tensor, lo4: torch.Tensor) -> torch.Tensor:
    w_bf16 = zplane_merge_bf16(hi12, lo4)
    return (x.float() @ w_bf16.float().t()).contiguous()


def _cpu_e5m2_dcc_gemv(
    x: torch.Tensor,
    hi6: torch.Tensor,
    lo2: torch.Tensor,
    *,
    row_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    raw = e5m2_merge_planes(hi6, lo2)
    w = _decode_e5m2_bytes_cpu(raw)
    y = x.float() @ w.t()
    if row_scales is not None:
        y = y * row_scales.float().unsqueeze(0)
    return y.contiguous()


def _cpu_e2m1_shift_unpack(
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 16,
) -> torch.Tensor:
    n, half_k = w_packed.shape
    k = half_k * 2
    lo = (w_packed & 0xF).to(torch.long)
    hi = ((w_packed >> 4) & 0xF).to(torch.long)
    vals = torch.stack((_E2M1_TABLE[lo], _E2M1_TABLE[hi]), dim=-1).reshape(n, k)
    sc = scales.float().repeat_interleave(group_size, dim=-1)
    return (vals * sc).contiguous()


def _cpu_e2m1_gemv(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 16,
) -> torch.Tensor:
    w = _cpu_e2m1_shift_unpack(w_packed, scales, group_size=group_size)
    return (x.float() @ w.t()).contiguous()


def _cpu_llvq_tetra48_gemv(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
) -> torch.Tensor:
    cb_size, d_lat = codebook.shape
    c_clamped = codes.to(torch.long).clamp(0, cb_size - 1)
    w = codebook.float()[c_clamped] * scales.float().unsqueeze(-1)  # [N, G, D_lat]
    w_flat = w.reshape(codes.shape[0], codes.shape[1] * d_lat)
    return (x.float() @ w_flat.t()).contiguous()


def _trellis_ih_s8x4_py(idx0: int, idx1: int) -> tuple[int, int, int, int]:
    mask = 0xFFFFFFFF
    m0 = (idx0 * 0x9E3779B9) & mask
    h0 = m0 ^ (m0 >> 13)
    s0 = ((h0 & 0x0F0F0F0F) + ((h0 >> 4) & 0x0F0F0F0F)) & mask
    a = ((s0 + (s0 >> 8)) + 0x00E200E2) & mask
    m1 = (idx1 * 0x9E3779B9) & mask
    h1 = m1 ^ (m1 >> 13)
    s1 = ((h1 & 0x0F0F0F0F) + ((h1 >> 4) & 0x0F0F0F0F)) & mask
    b = ((s1 + (s1 >> 8)) + 0x00E200E2) & mask
    # __byte_perm(a, b, 0x6420): byte 0 of a, byte 2 of a, byte 0 of b, byte 2 of b
    bytes_u8 = (a & 0xFF, (a >> 16) & 0xFF, b & 0xFF, (b >> 16) & 0xFF)
    return tuple((v - 256) if v >= 128 else v for v in bytes_u8)


def _st16_get_b10_py(ws: list[int], s: int) -> int:
    bp = s * 10
    wi = bp >> 5
    sh = bp & 31
    cur = ws[wi] & 0xFFFFFFFF
    nxt = (ws[wi + 1] & 0xFFFFFFFF) if (wi + 1 < 10) else 0
    combined = (nxt << 32) | cur
    return (combined >> sh) & 0x3FF


def _decode_st16x256_dense_cpu(tiles: torch.Tensor) -> torch.Tensor:
    n_rt, n_k256, _ = tiles.shape
    n = n_rt * 16
    k = n_k256 * 256
    t_i32 = tiles.to(torch.int32).contiguous()
    w_dense = torch.zeros((n, k), dtype=torch.float32)
    for rt_i in range(n_rt):
        for kb in range(n_k256):
            row_words = [int(v) & 0xFFFFFFFF for v in t_i32[rt_i, kb].tolist()]
            sc_u16: list[int] = []
            for p in range(8):
                word = row_words[320 + p]
                sc_u16.append(word & 0xFFFF)
                sc_u16.append((word >> 16) & 0xFFFF)
            sc_f32 = torch.tensor(sc_u16, dtype=torch.uint16).view(torch.bfloat16).float().tolist()
            for lane in range(32):
                r_in_tile = lane >> 1
                half = lane & 1
                ws = [
                    row_words[lane * 4 + 0],
                    row_words[lane * 4 + 1],
                    row_words[lane * 4 + 2],
                    row_words[lane * 4 + 3],
                    row_words[128 + lane * 4 + 0],
                    row_words[128 + lane * 4 + 1],
                    row_words[128 + lane * 4 + 2],
                    row_words[128 + lane * 4 + 3],
                    row_words[256 + lane * 2 + 0],
                    row_words[256 + lane * 2 + 1],
                ]
                sc = sc_f32[r_in_tile]
                state = 0
                row_idx = rt_i * 16 + r_in_tile
                k_base = kb * 256 + half * 128
                for s in range(32):
                    b10 = _st16_get_b10_py(ws, s)
                    idx0 = (state << 5) | (b10 & 0x1F)
                    idx1 = ((idx0 & 0xFF) << 5) | (b10 >> 5)
                    state = idx1 & 0xFF
                    w0, w1, w2, w3 = _trellis_ih_s8x4_py(idx0, idx1)
                    k0 = k_base + s * 4
                    w_dense[row_idx, k0 + 0] = w0 * sc
                    w_dense[row_idx, k0 + 1] = w1 * sc
                    w_dense[row_idx, k0 + 2] = w2 * sc
                    w_dense[row_idx, k0 + 3] = w3 * sc
    return w_dense


def _cpu_st16x256_trellis_gemv(x: torch.Tensor, tiles: torch.Tensor) -> torch.Tensor:
    w_dense = _decode_st16x256_dense_cpu(tiles)
    return (x.float() @ w_dense.t()).contiguous()


# =============================================================================
# NVRTC CUDA implementations (registered strictly on nvrtc_cuda / {"cuda"})
# =============================================================================


def _cuda_zplane_bf16_gemv(x: torch.Tensor, hi12: torch.Tensor, lo4: torch.Tensor) -> torch.Tensor:
    dev = assert_same_cuda_device(x, hi12, lo4)
    xf = x.to(torch.float32).contiguous()
    hc = hi12.to(torch.int16).contiguous()
    lc = lo4.to(torch.uint8).contiguous()
    m, k = int(xf.shape[0]), int(xf.shape[1])
    n = int(hc.shape[0])
    with allocation_context():
        y = torch.empty((m, n), device=dev, dtype=torch.float32)
    rt = _get_sub4_runtime(dev)
    rt.launch(
        "ck_zplane_bf16_gemv_f32",
        grid=(m * ((n + 255) // 256), 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(xf.data_ptr()),
            ctypes.c_void_p(hc.data_ptr()),
            ctypes.c_void_p(lc.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(n),
            ctypes.c_int32(k),
        ],
    )
    return y


def _cuda_e5m2_dcc_gemv(
    x: torch.Tensor,
    hi6: torch.Tensor,
    lo2: torch.Tensor,
    *,
    row_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    dev = assert_same_cuda_device(x, hi6, lo2, row_scales)
    xf = x.to(torch.float32).contiguous()
    hc = hi6.to(torch.uint8).contiguous()
    lc = lo2.to(torch.uint8).contiguous()
    sc = row_scales.to(torch.float32).contiguous() if row_scales is not None else None
    m, k = int(xf.shape[0]), int(xf.shape[1])
    n = int(hc.shape[0])
    with allocation_context():
        y = torch.empty((m, n), device=dev, dtype=torch.float32)
    rt = _get_sub4_runtime(dev)
    rt.launch(
        "ck_e5m2_dcc_gemv_f32",
        grid=(m * ((n + 255) // 256), 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(xf.data_ptr()),
            ctypes.c_void_p(hc.data_ptr()),
            ctypes.c_void_p(lc.data_ptr()),
            ctypes.c_void_p(sc.data_ptr() if sc is not None else 0),
            ctypes.c_void_p(y.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(n),
            ctypes.c_int32(k),
        ],
    )
    return y


def _cuda_e2m1_shift_unpack(
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 16,
) -> torch.Tensor:
    dev = assert_same_cuda_device(w_packed, scales)
    wc = w_packed.to(torch.uint8).contiguous()
    sc = scales.to(torch.float32).contiguous()
    n, half_k = int(wc.shape[0]), int(wc.shape[1])
    k = half_k * 2
    total_bytes = n * half_k
    with allocation_context():
        out = torch.empty((n, k), device=dev, dtype=torch.float32)
    rt = _get_sub4_runtime(dev)
    rt.launch(
        "ck_e2m1_shift_unpack_f32",
        grid=((total_bytes + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(wc.data_ptr()),
            ctypes.c_void_p(sc.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int32(n),
            ctypes.c_int32(k),
            ctypes.c_int32(int(group_size)),
        ],
    )
    return out


def _cuda_e2m1_gemv(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 16,
) -> torch.Tensor:
    dev = assert_same_cuda_device(x, w_packed, scales)
    xf = x.to(torch.float32).contiguous()
    wc = w_packed.to(torch.uint8).contiguous()
    sc = scales.to(torch.float32).contiguous()
    m, k = int(xf.shape[0]), int(xf.shape[1])
    n = int(wc.shape[0])
    with allocation_context():
        y = torch.empty((m, n), device=dev, dtype=torch.float32)
    rt = _get_sub4_runtime(dev)
    rt.launch(
        "ck_e2m1_gemv_f32",
        grid=(m * ((n + 7) // 8), 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(xf.data_ptr()),
            ctypes.c_void_p(wc.data_ptr()),
            ctypes.c_void_p(sc.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(n),
            ctypes.c_int32(k),
            ctypes.c_int32(int(group_size)),
        ],
    )
    return y


def _cuda_llvq_tetra48_gemv(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
) -> torch.Tensor:
    dev = assert_same_cuda_device(x, codes, scales, codebook)
    xf = x.to(torch.float32).contiguous()
    sc = scales.to(torch.float32).contiguous()
    cb = codebook.to(torch.float32).contiguous()
    cb_size, d_lat = int(cb.shape[0]), int(cb.shape[1])
    cc = codes.to(torch.int64).clamp(0, cb_size - 1).to(torch.int32).contiguous()
    m = int(xf.shape[0])
    n, g = int(cc.shape[0]), int(cc.shape[1])
    with allocation_context():
        y = torch.empty((m, n), device=dev, dtype=torch.float32)
    rt = _get_sub4_runtime(dev)
    rt.launch(
        "ck_llvq_tetra48_gemv_f32",
        grid=(m * ((n + 7) // 8), 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(xf.data_ptr()),
            ctypes.c_void_p(cc.data_ptr()),
            ctypes.c_void_p(sc.data_ptr()),
            ctypes.c_void_p(cb.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(n),
            ctypes.c_int32(g),
            ctypes.c_int32(d_lat),
            ctypes.c_int32(cb_size),
        ],
    )
    return y


def _cuda_st16x256_trellis_gemv(x: torch.Tensor, tiles: torch.Tensor) -> torch.Tensor:
    dev = assert_same_cuda_device(x, tiles)
    xf = x.to(torch.float32).contiguous()
    tc = tiles.contiguous()
    m, k = int(xf.shape[0]), int(xf.shape[1])
    n_rt = int(tc.shape[0])
    n = n_rt * 16
    with allocation_context():
        y = torch.empty((m, n), device=dev, dtype=torch.float32)
    rt = _get_sub4_runtime(dev)
    rt.launch(
        "ck_st16x256_trellis_gemv_f32",
        grid=(m * n_rt, 1, 1),
        block=(32, 1, 1),
        args=[
            ctypes.c_void_p(xf.data_ptr()),
            ctypes.c_void_p(tc.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(n),
            ctypes.c_int32(k),
        ],
    )
    return y


# =============================================================================
# Backend registration
# =============================================================================


def _register_all() -> None:
    specs = [
        (
            "zplane_bf16_gemv",
            _cuda_zplane_bf16_gemv,
            _cpu_zplane_bf16_gemv,
            {
                "x": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "hi12": ParamConstraint(dtypes=frozenset({torch.int16}), shape_rules=(ExactDims(2),)),
                "lo4": ParamConstraint(dtypes=frozenset({torch.uint8}), shape_rules=(ExactDims(2),)),
            },
            _zplane_bf16_call_rule,
        ),
        (
            "e5m2_dcc_gemv",
            _cuda_e5m2_dcc_gemv,
            _cpu_e5m2_dcc_gemv,
            {
                "x": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "hi6": ParamConstraint(dtypes=frozenset({torch.uint8}), shape_rules=(ExactDims(2),)),
                "lo2": ParamConstraint(dtypes=frozenset({torch.uint8}), shape_rules=(ExactDims(2),)),
            },
            _e5m2_dcc_call_rule,
        ),
        (
            "e2m1_shift_unpack",
            _cuda_e2m1_shift_unpack,
            _cpu_e2m1_shift_unpack,
            {
                "w_packed": ParamConstraint(dtypes=frozenset({torch.uint8}), shape_rules=(ExactDims(2),)),
                "scales": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
            },
            _e2m1_unpack_call_rule,
        ),
        (
            "e2m1_gemv",
            _cuda_e2m1_gemv,
            _cpu_e2m1_gemv,
            {
                "x": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "w_packed": ParamConstraint(dtypes=frozenset({torch.uint8}), shape_rules=(ExactDims(2),)),
                "scales": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
            },
            _e2m1_gemv_call_rule,
        ),
        (
            "llvq_tetra48_gemv",
            _cuda_llvq_tetra48_gemv,
            _cpu_llvq_tetra48_gemv,
            {
                "x": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "codes": ParamConstraint(dtypes=frozenset({torch.int32, torch.uint8, torch.int64}), shape_rules=(ExactDims(2),)),
                "scales": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "codebook": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
            },
            _llvq_tetra48_call_rule,
        ),
        (
            "st16x256_trellis_gemv",
            _cuda_st16x256_trellis_gemv,
            _cpu_st16x256_trellis_gemv,
            {
                "x": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "tiles": ParamConstraint(dtypes=frozenset({torch.int32, torch.uint32}), shape_rules=(ExactDims(3),)),
            },
            _st16x256_call_rule,
        ),
    ]
    for name, cuda_fn, cpu_fn, params, rule in specs:
        register_nvrtc_op(
            name,
            cuda_fn=cuda_fn,
            cpu_fn=cpu_fn,
            cuda_constraints=FunctionConstraints(params=params, default_devices={"cuda"}, call_rules=(rule,)),
            cpu_constraints=FunctionConstraints(params=params, default_devices={"cpu"}, call_rules=(rule,)),
        )


_register_all()
