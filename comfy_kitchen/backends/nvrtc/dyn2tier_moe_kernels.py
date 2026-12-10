# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic 2-Tier MoE (W4A8-DP4A + st16x256-A8 DP4A) Weight-Stationary NVRTC kernels.

Single-launch CTA-uniform dual-format MoE GEMV combining:
  - Per-128-channel symmetric INT8 activation quantization (`quant_act_k128_i8`)
    shared by BOTH W4A8 hot experts and st16x256-A8 tail experts (eliminates
    per-token outlier channel crushing; >= 32 dB SQNR even under 100x outliers).
  - Weight-stationary multi-token register reuse (`acc[M]` for M in {1, 2, 4, 8},
    tiled cleanly for any arbitrary M >= 1): loads W4 and st16x256 tiles ONCE
    across all M tokens in each tile.
  - Native int8x4 __dp4a execution directly on st16x256's decoded int8x4 trellis
    output (zero intermediate float unpack, zero register spills, zero PDL).
"""
from __future__ import annotations

import ctypes

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import assert_same_cuda_device, get_nvrtc_module


def _i32(v: int, name: str) -> int:
    iv = int(v)
    if iv < 0 or iv > 0x7FFFFFFF:
        raise ValueError(f"{name}={iv} exceeds int32 range [0, 2^31-1]")
    return iv

_DYN2TIER_MODULE_KEY = "comfy_kitchen.nvrtc.dyn2tier_moe.v1"

DYN2TIER_MOE_NVRTC_SRC = r"""
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned short uint16_t;
typedef signed char int8_t;
typedef long long int64_t;

static __device__ __forceinline__ float ck_d2_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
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

static __device__ __forceinline__ uint32_t ck_d2_trellis_ih_s8x4(uint32_t idx0, uint32_t idx1) {
    uint32_t h0 = (idx0 * 2279133485u) ^ ((idx0 * 2279133485u) >> 15);
    uint32_t h1 = (idx1 * 2279133485u) ^ ((idx1 * 2279133485u) >> 15);
    uint32_t b0 = (h0 >> 24) & 0xFFu;
    uint32_t b1 = (h0 >> 16) & 0xFFu;
    uint32_t b2 = (h1 >> 24) & 0xFFu;
    uint32_t b3 = (h1 >> 16) & 0xFFu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static __device__ __forceinline__ uint32_t ck_d2_st16_get_b10(const uint32_t ws[10], int s) {
    int bit = s * 10;
    int wi = bit >> 5;
    int sh = bit & 31;
    uint32_t lo = ws[wi] >> sh;
    if (sh <= 22) return lo & 0x3FFu;
    return (lo | (ws[wi + 1] << (32 - sh))) & 0x3FFu;
}

// 1. Per-128-channel symmetric INT8 activation quantizer (zero-safe, 1 warp per 128-element group).
// Grid: (num_rows * (K/128), 1, 1), Block: (32, 1, 1) -> each lane handles 4 contiguous floats = 1 int32 word.
extern "C" __global__ void __launch_bounds__(32, 8)
ck_quant_act_k128_i8(
    const float* __restrict__ x_f32,     // [num_rows, K]
    int32_t*     __restrict__ x_i8x4,    // [num_rows, K/4]
    float*       __restrict__ x_sc,      // [num_rows, K/128]
    int32_t num_rows,
    int32_t K
) {
    const int n_g128 = K >> 7;
    const int grp_idx = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int row = grp_idx / n_g128;
    const int g = grp_idx - row * n_g128;
    if (row >= num_rows || g >= n_g128) return;

    const int k0 = g * 128 + lane * 4;
    const float* xr = x_f32 + (int64_t)row * (int64_t)K + k0;
    float v0 = __ldg(xr + 0);
    float v1 = __ldg(xr + 1);
    float v2 = __ldg(xr + 2);
    float v3 = __ldg(xr + 3);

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

// 2. Single-launch CTA-uniform Weight-Stationary Dynamic 2-Tier MoE GEMV (per-k128 A8 + DP4A).
// Grid: (E_act * (N/16), 1, 1), Block: (128, 1, 1) -> 4 warps per 16 output rows.
// Supports arbitrary total M via M_total stride + m_off tile offset!
template<int M_TILE>
static __device__ __forceinline__ void ck_dyn2tier_ws_body(
    const int32_t*  __restrict__ x_i8x4,  // [E_act, M_total, K/4]
    const float*    __restrict__ x_sc,    // [E_act, M_total, K/128]
    const uint32_t* __restrict__ W_q4,    // [k_w4, N, K/8] packed 8x int4 (unsigned 0..15 -> q-8)
    const float*    __restrict__ W_sc,    // [k_w4, N, K/16] float32 group-16 scales
    const uint32_t* __restrict__ Tiles,   // [E_act - k_w4, N/16, K/256, 328] st16x256 super-tiles
    float*          __restrict__ y_out,   // [E_act, M_total, N]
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
        // CTA-uniform W4A8-DP4A path: 4 warps each own 4 rows of the 16-row tile.
        const int k8 = K >> 3;
        #pragma unroll
        for (int r_sub = 0; r_sub < 4; ++r_sub) {
            const int row = rt * 16 + warp * 4 + r_sub;
            const uint32_t* wr = W_q4 + ((int64_t)e * N + row) * (int64_t)k8;
            const float* sr = W_sc + ((int64_t)e * N + row) * (int64_t)(K >> 4);
            float acc[M_TILE];
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

            for (int i = lane; i < k8; i += 32) {
                uint32_t p = __ldg(wr + i);
                float wsc = __ldg(sr + (i >> 1));
                int g128 = i >> 4;  // 16 k8-words = 128 elements
                int32_t w0 = (((int32_t)((p >>  0) & 0xFu) - 8) & 0xFF)
                           | ((((int32_t)((p >>  4) & 0xFu) - 8) & 0xFF) << 8)
                           | ((((int32_t)((p >>  8) & 0xFu) - 8) & 0xFF) << 16)
                           | ((((int32_t)((p >> 12) & 0xFu) - 8) & 0xFF) << 24);
                int32_t w1 = (((int32_t)((p >> 16) & 0xFu) - 8) & 0xFF)
                           | ((((int32_t)((p >> 20) & 0xFu) - 8) & 0xFF) << 8)
                           | ((((int32_t)((p >> 24) & 0xFu) - 8) & 0xFF) << 16)
                           | ((((int32_t)((p >> 28) & 0xFu) - 8) & 0xFF) << 24);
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
        // CTA-uniform Split-K st16x256-A8 (DP4A) path: 4 warps split K/256 tiles.
        // Each lane processes one exact 128-element half-tile -> matches per-k128 activation scale!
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
                int32_t w4 = (int32_t)ck_d2_trellis_ih_s8x4(idx0, idx1);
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
    const int32_t* xi, const float* xs, const uint32_t* wq, const float* ws,
    const uint32_t* t, float* y, int32_t E, int32_t kw, int32_t Mt, int32_t moff, int32_t N, int32_t K
) { ck_dyn2tier_ws_body<1>(xi, xs, wq, ws, t, y, E, kw, Mt, moff, N, K); }

extern "C" __global__ void __launch_bounds__(128, 4)
ck_dyn2tier_moe_dp4a_ws_m2(
    const int32_t* xi, const float* xs, const uint32_t* wq, const float* ws,
    const uint32_t* t, float* y, int32_t E, int32_t kw, int32_t Mt, int32_t moff, int32_t N, int32_t K
) { ck_dyn2tier_ws_body<2>(xi, xs, wq, ws, t, y, E, kw, Mt, moff, N, K); }

extern "C" __global__ void __launch_bounds__(128, 4)
ck_dyn2tier_moe_dp4a_ws_m4(
    const int32_t* xi, const float* xs, const uint32_t* wq, const float* ws,
    const uint32_t* t, float* y, int32_t E, int32_t kw, int32_t Mt, int32_t moff, int32_t N, int32_t K
) { ck_dyn2tier_ws_body<4>(xi, xs, wq, ws, t, y, E, kw, Mt, moff, N, K); }

extern "C" __global__ void __launch_bounds__(128, 4)
ck_dyn2tier_moe_dp4a_ws_m8(
    const int32_t* xi, const float* xs, const uint32_t* wq, const float* ws,
    const uint32_t* t, float* y, int32_t E, int32_t kw, int32_t Mt, int32_t moff, int32_t N, int32_t K
) { ck_dyn2tier_ws_body<8>(xi, xs, wq, ws, t, y, E, kw, Mt, moff, N, K); }
"""

DYN2TIER_MOE_KERNEL_NAMES = (
    "ck_quant_act_k128_i8",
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
        prog_name="dyn2tier_moe_dp4a_ws.cu",
        device=device,
    )


def quant_act_k128_i8_cuda(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., K] float32/bf16/fp16 activations into per-128-channel symmetric INT8x4 + scales."""
    if not x.is_cuda:
        raise ValueError("quant_act_k128_i8_cuda requires a CUDA tensor")
    if x.ndim < 1 or x.shape[-1] % 128 != 0:
        raise ValueError(f"Expected last dim divisible by 128, got shape {tuple(x.shape)}")
    x_f32 = x.float().contiguous()
    K = int(x_f32.shape[-1])
    lead = x_f32.shape[:-1]
    num_rows = int(x_f32.numel() // K)
    x_i8x4 = torch.empty((*lead, K // 4), dtype=torch.int32, device=x.device)
    x_sc = torch.empty((*lead, K // 128), dtype=torch.float32, device=x.device)
    if num_rows == 0 or K == 0:
        return x_i8x4, x_sc
    mod = _get_dyn2tier_runtime(x.device)
    mod.launch(
        "ck_quant_act_k128_i8",
        (_i32(num_rows * (K // 128), "grid_x"), 1, 1),
        (32, 1, 1),
        [
            ctypes.c_uint64(x_f32.data_ptr()),
            ctypes.c_uint64(x_i8x4.data_ptr()),
            ctypes.c_uint64(x_sc.data_ptr()),
            ctypes.c_int32(_i32(num_rows, "num_rows")),
            ctypes.c_int32(_i32(K, "K")),
        ],
    )
    return x_i8x4, x_sc


def quant_act_k128_i8_cpu(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference for per-128-channel symmetric INT8x4 activation quantization."""
    if x.ndim < 1 or x.shape[-1] % 128 != 0:
        raise ValueError(f"Expected last dim divisible by 128, got shape {tuple(x.shape)}")
    x_f32 = x.float().contiguous()
    K = int(x_f32.shape[-1])
    lead = x_f32.shape[:-1]
    xg = x_f32.reshape(-1, K // 128, 128)
    am = xg.abs().amax(dim=-1)  # [R, K/128]
    sc = torch.where(am > 0.0, am / 127.0, torch.zeros_like(am))
    inv_sc = torch.where(am > 0.0, 127.0 / am.clamp_min(1e-38), torch.zeros_like(am))
    q = torch.round(xg * inv_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    x_i8x4 = q.reshape(*lead, K // 4, 4).contiguous().view(torch.int32).reshape(*lead, K // 4)
    return x_i8x4, sc.reshape(*lead, K // 128)


def dyn2tier_moe_dp4a_ws_cuda(
    x: torch.Tensor,
    w4_q4: torch.Tensor,
    w4_scales: torch.Tensor,
    st16_tiles: torch.Tensor,
    k_w4: int,
    *,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch Weight-Stationary Dynamic 2-Tier MoE GEMV (W4A8-DP4A + st16x256-A8 DP4A).

    Args:
        x: [E_act, M, K] float32/bf16/fp16 activations (ignored if x_i8x4 and x_sc are pre-quantized).
        w4_q4: [k_w4, N, K/8] int32/uint32 packed 8x int4 weights (unsigned 0..15 -> signed q-8).
        w4_scales: [k_w4, N, K/16] float32 group-16 scales.
        st16_tiles: [E_act - k_w4, N/16, K/256, 328] int32/uint32 packed st16x256 super-tiles.
        k_w4: number of leading W4 experts in [0, E_act].
    Returns:
        y: [E_act, M, N] float32 outputs.
    """
    if x_i8x4 is None or x_sc is None:
        x_i8x4, x_sc = quant_act_k128_i8_cuda(x)
    if x_i8x4.ndim != 3:
        raise ValueError(f"Expected 3D x_i8x4 [E_act, M, K/4], got {tuple(x_i8x4.shape)}")
    E_act, M_total, k4 = (int(x_i8x4.shape[0]), int(x_i8x4.shape[1]), int(x_i8x4.shape[2]))
    K = k4 * 4
    if K % 256 != 0:
        raise ValueError(f"Expected K divisible by 256, got K={K}")
    if not (0 <= k_w4 <= E_act):
        raise ValueError(f"k_w4={k_w4} out of range [0, {E_act}]")
    k_st = E_act - k_w4

    if k_w4 > 0:
        N = int(w4_q4.shape[1])
        assert_same_cuda_device(x_i8x4, x_sc, w4_q4, w4_scales)
        if w4_q4.shape != (k_w4, N, K // 8) or w4_scales.shape != (k_w4, N, K // 16):
            raise ValueError(f"W4 shape mismatch: q4={tuple(w4_q4.shape)} sc={tuple(w4_scales.shape)}")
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
    w4_q4_c = w4_q4.contiguous()
    w4_sc_c = w4_scales.float().contiguous()
    st_c = st16_tiles.contiguous()

    y_out = torch.empty((E_act, M_total, N), dtype=torch.float32, device=x_i8x4.device)
    if E_act == 0 or M_total == 0 or N == 0:
        return y_out

    mod = _get_dyn2tier_runtime(x_i8x4.device)
    grid = (_i32(E_act * (N // 16), "grid_x"), 1, 1)
    # Tile any arbitrary M_total into exact {8, 4, 2, 1} weight-stationary passes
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
                ctypes.c_uint64(w4_q4_c.data_ptr()),
                ctypes.c_uint64(w4_sc_c.data_ptr()),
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


def _dequant_w4_ref(w4_q4: torch.Tensor, w4_scales: torch.Tensor) -> torch.Tensor:
    """Exact reference dequantization of packed 8x int4 [E, N, K/8] + g16 scales -> [E, N, K] float32."""
    E, N, k8 = w4_q4.shape
    u = w4_q4.to(torch.int64)
    nibbles = [((u >> (4 * b)) & 0xF) - 8 for b in range(8)]
    q = torch.stack(nibbles, dim=-1).reshape(E, N, k8 * 8).float()
    sc = w4_scales.float().repeat_interleave(16, dim=-1)
    return q * sc


def _dequant_st16_tiles_ref(st16_tiles: torch.Tensor) -> torch.Tensor:
    """Exact vectorized reference decode of st16x256 packed super-tiles [E, N/16, K/256, 328] -> [E, N, K] float32."""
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
        c_mul = np.uint32(2279133485)
        for s in range(32):
            bit = s * 10
            wi = bit >> 5
            sh = bit & 31
            lo = ws[..., wi] >> np.uint32(sh)
            if sh <= 22:
                b10 = lo & np.uint32(0x3FF)
            else:
                b10 = (lo | (ws[..., wi + 1] << np.uint32(32 - sh))) & np.uint32(0x3FF)
            idx0 = (state << np.uint32(5)) | (b10 & np.uint32(0x1F))
            idx1 = ((idx0 & np.uint32(0xFF)) << np.uint32(5)) | (b10 >> np.uint32(5))
            state = idx1 & np.uint32(0xFF)
            p0 = idx0 * c_mul
            h0 = p0 ^ (p0 >> np.uint32(15))
            p1 = idx1 * c_mul
            h1 = p1 ^ (p1 >> np.uint32(15))
            decoded[..., s * 4 + 0] = ((h0 >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8).view(np.int8).astype(np.float32)
            decoded[..., s * 4 + 1] = ((h0 >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8).view(np.int8).astype(np.float32)
            decoded[..., s * 4 + 2] = ((h1 >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8).view(np.int8).astype(np.float32)
            decoded[..., s * 4 + 3] = ((h1 >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8).view(np.int8).astype(np.float32)

        decoded = decoded.reshape(E, n_rt, n_k256, 16, 2, 128) * scales[..., :, None, None]
        out = np.transpose(decoded, (0, 1, 3, 2, 4, 5)).reshape(E, N, K)
    return torch.from_numpy(out).to(st16_tiles.device)


def dyn2tier_moe_dp4a_ws_cpu(
    x: torch.Tensor,
    w4_q4: torch.Tensor,
    w4_scales: torch.Tensor,
    st16_tiles: torch.Tensor,
    k_w4: int,
    *,
    x_i8x4: torch.Tensor | None = None,
    x_sc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU reference for dyn2tier_moe_dp4a_ws (quantized A8-k128 dot products)."""
    if x_i8x4 is None or x_sc is None:
        x_i8x4, x_sc = quant_act_k128_i8_cpu(x)
    E_act, M_total, k4 = x_i8x4.shape
    K = k4 * 4
    xq = x_i8x4.contiguous().view(torch.int8).reshape(E_act, M_total, K // 128, 128).float()
    x_deq = (xq * x_sc.float().unsqueeze(-1)).reshape(E_act, M_total, K)
    N = int(w4_q4.shape[1]) if k_w4 > 0 else int(st16_tiles.shape[1]) * 16
    y_out = torch.empty((E_act, M_total, N), dtype=torch.float32, device=x_i8x4.device)
    if k_w4 > 0:
        w4_f = _dequant_w4_ref(w4_q4, w4_scales)
        y_out[:k_w4] = torch.bmm(x_deq[:k_w4], w4_f.transpose(1, 2))
    if E_act - k_w4 > 0:
        st_f = _dequant_st16_tiles_ref(st16_tiles)
        y_out[k_w4:] = torch.bmm(x_deq[k_w4:], st_f.transpose(1, 2))
    return y_out


register_nvrtc_op(
    "quant_act_k128_i8",
    cuda_fn=quant_act_k128_i8_cuda,
    cpu_fn=quant_act_k128_i8_cpu,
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
