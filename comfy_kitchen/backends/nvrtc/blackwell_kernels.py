# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell (sm_120) header-free NVRTC CUDA kernels and CPU references.

Ops registered on ``nvrtc_cuda`` (``min_compute_capability=(12, 0)``, ``{"cuda"}``)
and ``nvrtc_cpu`` (``{"cpu"}``):
  - ``bf16_hc_zerofence_proj``: Zero-fence 8-split native BF16 hyper-connection
    projection (W_down + W_inj + SiLU reduction, 0 ``__threadfence``).
  - ``prefill_moe_16kb_gemm``: 16 KB-SMEM (10,880 B) tile-scheduled prefill MoE
    GEMM with in-register trellis decode and BF16 Tensor Core MMA.
  - ``sliding_window_splitkv_attn``: 64-CTA 32-split online-softmax Tensor Core
    sliding-window attention with optional circular ring-buffer KV addressing.
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

import torch

from comfy_kitchen.allocation import allocation_context
from comfy_kitchen.constraints import ExactDims, FunctionConstraints, ParamConstraint, ValidationResult

from . import register_nvrtc_op
from .runtime import assert_same_cuda_device, get_nvrtc_module, safe_int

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
            for p_idx in range(8):
                word = row_words[320 + p_idx]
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


_BW_MODULE_KEY = "blackwell_sm120_ops"
_FLOAT_DTYPES = frozenset({torch.float32, torch.float16, torch.bfloat16})

BF16_HC_SPLITS: int = 8
BF16_HC_K_DIM: int = 8192
BF16_HC_DOWN_ROWS: int = 256
BF16_HC_INJ_ROWS: int = 4
BF16_HC_PAD_ROWS: int = 272

PREFILL_MOE_16KB_SMEM_BYTES: int = 10880
PREFILL_MOE_16KB_TILE_M: int = 16

SPLITKV_SWA_SPLITS: int = 32
SPLITKV_SWA_HEAD_DIM: int = 128
SPLITKV_SWA_Q_HEADS: int = 16
SPLITKV_SWA_KV_HEADS: int = 2
SPLITKV_SWA_MAX_L: int = 8

BLACKWELL_NVRTC_KERNELS_SRC = r"""
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

struct ck_u32x8_t {
    uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
};

__device__ __forceinline__ ck_u32x8_t ck_ld_v8_evf(const void* ptr) {
    ck_u32x8_t r;
    asm volatile(
        "ld.global.L1::evict_first.L2::evict_first.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(r.v0), "=r"(r.v1), "=r"(r.v2), "=r"(r.v3),
          "=r"(r.v4), "=r"(r.v5), "=r"(r.v6), "=r"(r.v7)
        : "l"(ptr)
    );
    return r;
}

__device__ __forceinline__ float ck_bw_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ float ck_bw_bf16_lo(uint32_t p) {
    return __uint_as_float((p & 0xFFFFu) << 16);
}

__device__ __forceinline__ float ck_bw_bf16_hi(uint32_t p) {
    return __uint_as_float(p & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t ck_bw_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t ck_bw_f32x2_to_bf16x2(float a, float b) {
    return (uint32_t)ck_bw_f32_to_bf16(a) | (((uint32_t)ck_bw_f32_to_bf16(b)) << 16);
}

__device__ __forceinline__ float ck_bw_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ck_bw_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void ck_bw_mma_bf16_16816(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// =============================================================================
// 1. Zero-fence 8-split native BF16 hyper-connection projection
//    W_down [256, 8192] + W_inj [4, 8192] packed into [272, 8192].
// =============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) ck_bf16_hc_zerofence_sk8_sm120(
    const uint16_t* __restrict__ xn_bf16,
    const uint16_t* __restrict__ w_dn_inj_bf16,
    float*          __restrict__ part_out,
    int32_t M
) {
    __align__(16) __shared__ uint32_t sm_w[16][132];
    __align__(16) __shared__ uint32_t sm_x[16][132];
    __shared__ float sm_p[4][16][17];
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, tig = lane & 3;
    const int rbase = (int)blockIdx.x * 16;
    const int sp = (int)blockIdx.y;
    const int m_base = (int)blockIdx.z * 16;
    const int m_loc = M - m_base;
    if (rbase >= 272 || sp >= 8 || m_loc <= 0) return;
    const int m_cnt = (m_loc > 16) ? 16 : m_loc;
    const int n_tiles_m = (m_cnt > 8) ? 2 : 1;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    const int w_r = lane >> 4, w_c = lane & 15;
    const int ks0 = wid * 4;

    #pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
        const int k_u32 = (sp * 4 + sub) * 128;
        for (int t = wid; t < m_cnt; t += 4) {
            const uint4* xp4 = reinterpret_cast<const uint4*>(
                xn_bf16 + (int64_t)(m_base + t) * 8192LL + (int64_t)(k_u32 * 2)
            );
            uint4 v = xp4[lane];
            sm_x[t][lane * 4 + 0] = v.x;
            sm_x[t][lane * 4 + 1] = v.y;
            sm_x[t][lane * 4 + 2] = v.z;
            sm_x[t][lane * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int rs = 0; rs < 2; ++rs) {
            int rl = wid * 4 + rs * 2 + w_r;
            ck_u32x8_t wv = ck_ld_v8_evf(
                reinterpret_cast<const ck_u32x8_t*>(
                    w_dn_inj_bf16 + (int64_t)(rbase + rl) * 8192LL + (int64_t)(k_u32 * 2)
                ) + w_c
            );
            uint32_t* dst = &sm_w[rl][w_c * 8];
            dst[0] = wv.v0; dst[1] = wv.v1; dst[2] = wv.v2; dst[3] = wv.v3;
            dst[4] = wv.v4; dst[5] = wv.v5; dst[6] = wv.v6; dst[7] = wv.v7;
        }
        __syncthreads();

        #pragma unroll
        for (int k_i = 0; k_i < 4; ++k_i) {
            int ku = (ks0 + k_i) * 8 + tig;
            uint32_t a0 = sm_w[grp][ku],     a1 = sm_w[grp + 8][ku];
            uint32_t a2 = sm_w[grp][ku + 4], a3 = sm_w[grp + 8][ku + 4];
            uint32_t b0 = (grp < m_cnt) ? sm_x[grp][ku] : 0u;
            uint32_t b1 = (grp < m_cnt) ? sm_x[grp][ku + 4] : 0u;
            ck_bw_mma_bf16_16816(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
            if (n_tiles_m > 1) {
                uint32_t b2 = (grp + 8 < m_cnt) ? sm_x[grp + 8][ku] : 0u;
                uint32_t b3 = (grp + 8 < m_cnt) ? sm_x[grp + 8][ku + 4] : 0u;
                ck_bw_mma_bf16_16816(d10, d11, d12, d13, a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    int ca = tig * 2, cb = tig * 2 + 1, cc = 8 + tig * 2, cd = 8 + tig * 2 + 1;
    if (ca < m_cnt) { sm_p[wid][ca][grp] = d00; sm_p[wid][ca][grp + 8] = d02; }
    if (cb < m_cnt) { sm_p[wid][cb][grp] = d01; sm_p[wid][cb][grp + 8] = d03; }
    if (n_tiles_m > 1) {
        if (cc < m_cnt) { sm_p[wid][cc][grp] = d10; sm_p[wid][cc][grp + 8] = d12; }
        if (cd < m_cnt) { sm_p[wid][cd][grp] = d11; sm_p[wid][cd][grp + 8] = d13; }
    }
    __syncthreads();

    for (int idx = tid; idx < m_cnt * 16; idx += 128) {
        int t = idx >> 4, r = idx & 15;
        float tot = ((sm_p[0][t][r] + sm_p[1][t][r]) + sm_p[2][t][r]) + sm_p[3][t][r];
        part_out[((int64_t)sp * M + (m_base + t)) * 272LL + (rbase + r)] = tot;
    }
}

extern "C" __global__ void __launch_bounds__(160, 8) ck_bf16_hc_zerofence_reduce8_sm120(
    const float* __restrict__ part_in,
    uint32_t*    __restrict__ hc_lo_u32,
    float*       __restrict__ inj_out,
    int32_t M,
    int32_t write_inj,
    float scale
) {
    int m = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (m >= M) return;
    if (tid < 128) {
        int r2 = tid * 2;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float* pp = part_in + ((int64_t)s * M + m) * 272 + r2;
            a0 += pp[0];
            a1 += pp[1];
        }
        hc_lo_u32[(int64_t)m * 128 + tid] = ck_bw_f32x2_to_bf16x2(
            ck_bw_silu_f32(a0 * scale), ck_bw_silu_f32(a1 * scale)
        );
    } else if (write_inj && tid < 132) {
        int r = 256 + (tid - 128);
        float a = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            a += part_in[((int64_t)s * M + m) * 272 + r];
        }
        inj_out[(int64_t)m * 4 + (tid - 128)] = a * scale;
    }
}

// =============================================================================
// 2. 16 KB-SMEM tile-scheduled prefill MoE GEMM (10,880 B SMEM <= 16 KB)
// =============================================================================
__device__ __forceinline__ uint32_t ck_trellis_ih_s8x4(uint32_t idx0, uint32_t idx1) {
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

__device__ __forceinline__ uint32_t ck_st16_get_b10(const uint32_t* ws, int s) {
    const int bp = s * 10;
    const int wi = bp >> 5;
    const int sh = bp & 31;
    uint32_t cur = ws[wi];
    uint32_t nxt = (wi + 1 < 10) ? ws[wi + 1] : 0u;
    return __funnelshift_r(cur, nxt, sh) & 0x3FFu;
}

extern "C" __global__ void __launch_bounds__(128, 2) ck_prefill_moe_16kb_gemm_sm120(
    const uint16_t* __restrict__ X_sorted,
    const uint32_t* __restrict__ Tiles,
    const int32_t*  __restrict__ work_e,
    const int32_t*  __restrict__ work_row0,
    const int32_t*  __restrict__ work_mcnt,
    uint16_t*       __restrict__ Y_out,
    int32_t N,
    int32_t K,
    int32_t num_work
) {
    __align__(16) __shared__ uint32_t sm_x[16][34];    // 2,176 B
    __align__(16) __shared__ uint32_t sm_w[4][16][34]; // 8,704 B -> Total 10,880 B <= 16 KB

    const int n_blk = (int)blockIdx.x;
    const int w_idx = (int)blockIdx.y;
    if (w_idx >= num_work) return;

    const int eid   = work_e[w_idx];
    const int row0  = work_row0[w_idx];
    const int m_cnt = work_mcnt[w_idx];
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int grp   = lane >> 2;
    const int tig   = lane & 3;

    const int rt = n_blk * 4 + wid;
    const int n_rt = N >> 4;
    const int n_k256 = K >> 8;
    const int n_tiles_m = (m_cnt > 8) ? 2 : 1;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;

    const int r_in_tile = lane >> 1;
    const int half = lane & 1;

    for (int kb = 0; kb < n_k256; ++kb) {
        const int64_t tile_id = ((int64_t)eid * n_rt + rt) * n_k256 + kb;
        const uint32_t* src = Tiles + tile_id * 328LL;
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
        float sc = ck_bw_bf16_to_f32(__ldg(sc_ptr + r_in_tile));

        uint32_t st_in = 0u;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int k_off = kb * 256 + kc * 64;
            for (int t = wid; t < m_cnt; t += 4) {
                sm_x[t][lane] = reinterpret_cast<const uint32_t*>(
                    X_sorted + (int64_t)(row0 + t) * K + k_off
                )[lane];
            }
            int target_half = kc >> 1;
            int s0 = (kc & 1) * 16;
            if (half == target_half) {
                uint32_t* dst_w = &sm_w[wid][r_in_tile][0];
                #pragma unroll
                for (int ds = 0; ds < 16; ++ds) {
                    int s = s0 + ds;
                    uint32_t b10 = ck_st16_get_b10(ws, s);
                    uint32_t b5_0 = b10 & 0x1Fu;
                    uint32_t b5_1 = b10 >> 5;
                    uint32_t idx0 = (st_in << 5) | b5_0;
                    uint32_t idx1 = ((idx0 & 0xFFu) << 5) | b5_1;
                    st_in = ((b10 & 7u) << 5) | (b10 >> 5);
                    uint32_t w4 = ck_trellis_ih_s8x4(idx0, idx1);
                    uint32_t p0 = ck_bw_f32x2_to_bf16x2(
                        (float)((int8_t)(w4 & 0xFFu)) * sc,
                        (float)((int8_t)((w4 >> 8) & 0xFFu)) * sc
                    );
                    uint32_t p1 = ck_bw_f32x2_to_bf16x2(
                        (float)((int8_t)((w4 >> 16) & 0xFFu)) * sc,
                        (float)((int8_t)((w4 >> 24) & 0xFFu)) * sc
                    );
                    dst_w[ds * 2 + 0] = p0;
                    dst_w[ds * 2 + 1] = p1;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ku = ks * 8 + tig;
                uint32_t a0 = sm_w[wid][grp][ku],     a1 = sm_w[wid][grp + 8][ku];
                uint32_t a2 = sm_w[wid][grp][ku + 4], a3 = sm_w[wid][grp + 8][ku + 4];
                uint32_t b0 = (grp < m_cnt) ? sm_x[grp][ku] : 0u;
                uint32_t b1 = (grp < m_cnt) ? sm_x[grp][ku + 4] : 0u;
                ck_bw_mma_bf16_16816(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
                if (n_tiles_m > 1) {
                    uint32_t b2 = (grp + 8 < m_cnt) ? sm_x[grp + 8][ku] : 0u;
                    uint32_t b3 = (grp + 8 < m_cnt) ? sm_x[grp + 8][ku + 4] : 0u;
                    ck_bw_mma_bf16_16816(d10, d11, d12, d13, a0, a1, a2, a3, b2, b3);
                }
            }
            __syncthreads();
        }
    }

    const int n_out = rt * 16;
    int ca = tig * 2, cb = tig * 2 + 1, cc = 8 + tig * 2, cd = 8 + tig * 2 + 1;
    if (ca < m_cnt) {
        Y_out[(int64_t)(row0 + ca) * N + n_out + grp]     = ck_bw_f32_to_bf16(d00);
        Y_out[(int64_t)(row0 + ca) * N + n_out + grp + 8] = ck_bw_f32_to_bf16(d02);
    }
    if (cb < m_cnt) {
        Y_out[(int64_t)(row0 + cb) * N + n_out + grp]     = ck_bw_f32_to_bf16(d01);
        Y_out[(int64_t)(row0 + cb) * N + n_out + grp + 8] = ck_bw_f32_to_bf16(d03);
    }
    if (n_tiles_m > 1) {
        if (cc < m_cnt) {
            Y_out[(int64_t)(row0 + cc) * N + n_out + grp]     = ck_bw_f32_to_bf16(d10);
            Y_out[(int64_t)(row0 + cc) * N + n_out + grp + 8] = ck_bw_f32_to_bf16(d12);
        }
        if (cd < m_cnt) {
            Y_out[(int64_t)(row0 + cd) * N + n_out + grp]     = ck_bw_f32_to_bf16(d11);
            Y_out[(int64_t)(row0 + cd) * N + n_out + grp + 8] = ck_bw_f32_to_bf16(d13);
        }
    }
}

// =============================================================================
// 3. Split-KV sliding-window attention (64-CTA 32-split online-softmax merge)
// =============================================================================
extern "C" __global__ void __launch_bounds__(128, 2) ck_swa_splitkv64_sm120(
    const uint16_t* __restrict__ q_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t*  __restrict__ base_pos_ptr,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    float*          __restrict__ part_o,
    int32_t L,
    int32_t ring_cap,
    int32_t sw_window,
    int32_t use_ring
) {
    __align__(16) __shared__ uint32_t sm_q[64][68];
    __align__(16) __shared__ uint32_t sm_kv[16][68];
    __align__(16) __shared__ uint32_t sm_vt[128][9];

    const int sp   = (int)blockIdx.x;
    const int kh   = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int tig  = lane & 3;

    const int base_pos = base_pos_ptr[0];
    int win_end = base_pos + L;
    if (!use_ring && win_end > ring_cap) win_end = ring_cap;
    int win_start = base_pos - sw_window + 1;
    if (win_start < 0) win_start = 0;
    const int total_kv = win_end - win_start;
    const int kv_per_sp = (total_kv + 31) >> 5;
    const int ks_start = win_start + sp * kv_per_sp;
    int ks_end = ks_start + kv_per_sp;
    if (ks_end > win_end) ks_end = win_end;

    const float sc = 0.08838834764831845f * 1.4426950408889634f;
    for (int qr = wid; qr < 64; qr += 4) {
        int tq = qr >> 3;
        int qh = kh * 8 + (qr & 7);
        if (tq < L) {
            uint2 qv = reinterpret_cast<const uint2*>(q_in + ((int64_t)tq * 16 + qh) * 128)[lane];
            sm_q[qr][lane * 2 + 0] = ck_bw_f32x2_to_bf16x2(ck_bw_bf16_lo(qv.x) * sc, ck_bw_bf16_hi(qv.x) * sc);
            sm_q[qr][lane * 2 + 1] = ck_bw_f32x2_to_bf16x2(ck_bw_bf16_lo(qv.y) * sc, ck_bw_bf16_hi(qv.y) * sc);
        } else {
            sm_q[qr][lane * 2 + 0] = 0u;
            sm_q[qr][lane * 2 + 1] = 0u;
        }
    }
    __syncthreads();

    const int q_r0 = wid * 16 + grp;
    const int q_r1 = q_r0 + 8;
    const int tq0 = q_r0 >> 3;
    const int tq1 = q_r1 >> 3;
    const int qpos0 = base_pos + tq0;
    const int qpos1 = base_pos + tq1;
    const int tstart0 = (qpos0 - sw_window + 1 > 0) ? (qpos0 - sw_window + 1) : 0;
    const int tstart1 = (qpos1 - sw_window + 1 > 0) ? (qpos1 - sw_window + 1) : 0;
    int tend0 = qpos0 + 1;
    int tend1 = qpos1 + 1;
    if (!use_ring) {
        if (tend0 > ring_cap) tend0 = ring_cap;
        if (tend1 > ring_cap) tend1 = ring_cap;
    }

    const float neg_inf = -__int_as_float(0x7f800000);
    float m0 = neg_inf, l0 = 0.0f;
    float m1 = neg_inf, l1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) { o0[j] = 0.0f; o1[j] = 0.0f; o2[j] = 0.0f; o3[j] = 0.0f; }

    const uint16_t* k_base = k_cache + (int64_t)kh * ring_cap * 128LL;
    const uint16_t* v_base = v_cache + (int64_t)kh * ring_cap * 128LL;

    for (int t0 = ks_start; t0 < ks_end; t0 += 16) {
        int tc = ks_end - t0;
        if (tc > 16) tc = 16;

        for (int r = wid; r < 16; r += 4) {
            if (r < tc) {
                int slot = use_ring ? ((t0 + r) % ring_cap) : (t0 + r);
                uint2 kv = reinterpret_cast<const uint2*>(k_base + (int64_t)slot * 128LL)[lane];
                sm_kv[r][lane * 2 + 0] = kv.x;
                sm_kv[r][lane * 2 + 1] = kv.y;
            } else {
                sm_kv[r][lane * 2 + 0] = 0u;
                sm_kv[r][lane * 2 + 1] = 0u;
            }
        }
        __syncthreads();

        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        #pragma unroll
        for (int kstep = 0; kstep < 8; ++kstep) {
            int ku = kstep * 8 + tig;
            uint32_t a0 = sm_q[q_r0][ku],     a1 = sm_q[q_r1][ku];
            uint32_t a2 = sm_q[q_r0][ku + 4], a3 = sm_q[q_r1][ku + 4];
            uint32_t b00 = sm_kv[grp][ku],     b01 = sm_kv[grp][ku + 4];
            uint32_t b10 = sm_kv[grp + 8][ku], b11 = sm_kv[grp + 8][ku + 4];
            ck_bw_mma_bf16_16816(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
            ck_bw_mma_bf16_16816(s10, s11, s12, s13, a0, a1, a2, a3, b10, b11);
        }

        int kv_c0 = t0 + tig * 2;
        int kv_c1 = kv_c0 + 1;
        int kv_c2 = t0 + 8 + tig * 2;
        int kv_c3 = kv_c2 + 1;

        bool v00 = (tq0 < L) && (kv_c0 < t0 + tc) && (kv_c0 >= tstart0) && (kv_c0 < tend0);
        bool v01 = (tq0 < L) && (kv_c1 < t0 + tc) && (kv_c1 >= tstart0) && (kv_c1 < tend0);
        bool v10 = (tq0 < L) && (kv_c2 < t0 + tc) && (kv_c2 >= tstart0) && (kv_c2 < tend0);
        bool v11 = (tq0 < L) && (kv_c3 < t0 + tc) && (kv_c3 >= tstart0) && (kv_c3 < tend0);

        bool v02 = (tq1 < L) && (kv_c0 < t0 + tc) && (kv_c0 >= tstart1) && (kv_c0 < tend1);
        bool v03 = (tq1 < L) && (kv_c1 < t0 + tc) && (kv_c1 >= tstart1) && (kv_c1 < tend1);
        bool v12 = (tq1 < L) && (kv_c2 < t0 + tc) && (kv_c2 >= tstart1) && (kv_c2 < tend1);
        bool v13 = (tq1 < L) && (kv_c3 < t0 + tc) && (kv_c3 >= tstart1) && (kv_c3 < tend1);

        if (!v00) s00 = neg_inf; if (!v01) s01 = neg_inf;
        if (!v10) s10 = neg_inf; if (!v11) s11 = neg_inf;
        if (!v02) s02 = neg_inf; if (!v03) s03 = neg_inf;
        if (!v12) s12 = neg_inf; if (!v13) s13 = neg_inf;

        float tm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));

        float tm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        float mn0 = fmaxf(m0, tm0);
        float mn1 = fmaxf(m1, tm1);
        float a_r0 = (l0 > 0.0f) ? ck_bw_ex2(m0 - mn0) : 0.0f;
        float a_r1 = (l1 > 0.0f) ? ck_bw_ex2(m1 - mn1) : 0.0f;

        float p00 = v00 ? ck_bw_ex2(s00 - mn0) : 0.0f;
        float p01 = v01 ? ck_bw_ex2(s01 - mn0) : 0.0f;
        float p10 = v10 ? ck_bw_ex2(s10 - mn0) : 0.0f;
        float p11 = v11 ? ck_bw_ex2(s11 - mn0) : 0.0f;

        float p02 = v02 ? ck_bw_ex2(s02 - mn1) : 0.0f;
        float p03 = v03 ? ck_bw_ex2(s03 - mn1) : 0.0f;
        float p12 = v12 ? ck_bw_ex2(s12 - mn1) : 0.0f;
        float p13 = v13 ? ck_bw_ex2(s13 - mn1) : 0.0f;

        float ls0 = (p00 + p01) + (p10 + p11);
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);

        float ls1 = (p02 + p03) + (p12 + p13);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);

        float l0_prev = l0 * a_r0;
        float l1_prev = l1 * a_r1;
        l0 = l0_prev + ls0;
        l1 = l1_prev + ls1;
        float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float sc_o0 = l0_prev * inv_l0;
        float sc_o1 = l1_prev * inv_l1;
        m0 = mn0;
        m1 = mn1;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o0[j] *= sc_o0; o1[j] *= sc_o0;
            o2[j] *= sc_o1; o3[j] *= sc_o1;
        }

        __syncthreads();
        for (int r = wid; r < 16; r += 4) {
            if (r < tc) {
                int slot = use_ring ? ((t0 + r) % ring_cap) : (t0 + r);
                uint2 vv = reinterpret_cast<const uint2*>(v_base + (int64_t)slot * 128LL)[lane];
                sm_kv[r][lane * 2 + 0] = vv.x;
                sm_kv[r][lane * 2 + 1] = vv.y;
            } else {
                sm_kv[r][lane * 2 + 0] = 0u;
                sm_kv[r][lane * 2 + 1] = 0u;
            }
        }
        __syncthreads();

        const uint16_t* sm_kv_u16 = reinterpret_cast<const uint16_t*>(&sm_kv[0][0]);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint16_t v_lo = sm_kv_u16[(p * 2 + 0) * 136 + tid];
            uint16_t v_hi = sm_kv_u16[(p * 2 + 1) * 136 + tid];
            sm_vt[tid][p] = ck_bw_f32x2_to_bf16x2(
                ck_bw_bf16_to_f32(v_lo) * 0.5f,
                ck_bw_bf16_to_f32(v_hi) * 0.5f
            );
        }
        __syncthreads();

        uint32_t pa0 = ck_bw_f32x2_to_bf16x2(p00 * inv_l0, p01 * inv_l0);
        uint32_t pa1 = ck_bw_f32x2_to_bf16x2(p02 * inv_l1, p03 * inv_l1);
        uint32_t pa2 = ck_bw_f32x2_to_bf16x2(p10 * inv_l0, p11 * inv_l0);
        uint32_t pa3 = ck_bw_f32x2_to_bf16x2(p12 * inv_l1, p13 * inv_l1);

        float p_bf16_sum0 = (ck_bw_bf16_lo(pa0) + ck_bw_bf16_hi(pa0))
                          + (ck_bw_bf16_lo(pa2) + ck_bw_bf16_hi(pa2));
        p_bf16_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_bf16_sum0, 1);
        p_bf16_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_bf16_sum0, 2);

        float p_bf16_sum1 = (ck_bw_bf16_lo(pa1) + ck_bw_bf16_hi(pa1))
                          + (ck_bw_bf16_lo(pa3) + ck_bw_bf16_hi(pa3));
        p_bf16_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_bf16_sum1, 1);
        p_bf16_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_bf16_sum1, 2);

        float tot_w0 = sc_o0 + p_bf16_sum0;
        float tot_w1 = sc_o1 + p_bf16_sum1;
        float inv_tw0 = (tot_w0 > 0.0f) ? (1.0f / tot_w0) : 0.0f;
        float inv_tw1 = (tot_w1 > 0.0f) ? (1.0f / tot_w1) : 0.0f;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t vb0 = sm_vt[j * 8 + grp][tig];
            uint32_t vb1 = sm_vt[j * 8 + grp][tig + 4];
            ck_bw_mma_bf16_16816(o0[j], o1[j], o2[j], o3[j], pa0, pa1, pa2, pa3, vb0, vb1);
            o0[j] *= inv_tw0;
            o1[j] *= inv_tw0;
            o2[j] *= inv_tw1;
            o3[j] *= inv_tw1;
        }
        __syncthreads();
    }

    const int64_t ml_base = ((int64_t)kh * 32LL + sp) * 64LL;
    if (tig == 0) {
        part_m[ml_base + q_r0] = m0;
        part_l[ml_base + q_r0] = l0;
        part_m[ml_base + q_r1] = m1;
        part_l[ml_base + q_r1] = l1;
    }
    const int64_t o_base0 = (ml_base + q_r0) * 128LL;
    const int64_t o_base1 = (ml_base + q_r1) * 128LL;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int c = j * 8 + tig * 2;
        part_o[o_base0 + c + 0] = o0[j] * 2.0f;
        part_o[o_base0 + c + 1] = o1[j] * 2.0f;
        part_o[o_base1 + c + 0] = o2[j] * 2.0f;
        part_o[o_base1 + c + 1] = o3[j] * 2.0f;
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) ck_swa_splitkv_reduce32_sm120(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    uint16_t*    __restrict__ out,
    int32_t L
) {
    int qh = (int)blockIdx.x;
    int tq = (int)blockIdx.y;
    int d  = (int)threadIdx.x;
    if (qh >= 16 || tq >= L || d >= 128) return;
    int kh = qh >> 3;
    int qr = tq * 8 + (qh & 7);

    const float neg_inf = -__int_as_float(0x7f800000);
    float gm = neg_inf;
    #pragma unroll
    for (int s = 0; s < 32; ++s) {
        int64_t idx = ((int64_t)kh * 32LL + s) * 64LL + qr;
        if (part_l[idx] > 0.0f) {
            gm = fmaxf(gm, part_m[idx]);
        }
    }
    float gl = 0.0f;
    #pragma unroll
    for (int s = 0; s < 32; ++s) {
        int64_t idx = ((int64_t)kh * 32LL + s) * 64LL + qr;
        float ls = part_l[idx];
        if (ls > 0.0f) {
            gl += ls * ck_bw_ex2(part_m[idx] - gm);
        }
    }
    float inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    float go = 0.0f;
    #pragma unroll
    for (int s = 0; s < 32; ++s) {
        int64_t idx = ((int64_t)kh * 32LL + s) * 64LL + qr;
        float ls = part_l[idx];
        if (ls > 0.0f) {
            float ws = (ls * ck_bw_ex2(part_m[idx] - gm)) * inv_gl;
            go = fmaf(part_o[idx * 128LL + d], ws, go);
        }
    }
    out[((int64_t)tq * 16 + qh) * 128 + d] = ck_bw_f32_to_bf16(go);
}
"""

BLACKWELL_KERNEL_NAMES = (
    "ck_bf16_hc_zerofence_sk8_sm120",
    "ck_bf16_hc_zerofence_reduce8_sm120",
    "ck_prefill_moe_16kb_gemm_sm120",
    "ck_swa_splitkv64_sm120",
    "ck_swa_splitkv_reduce32_sm120",
)


def _get_blackwell_runtime(device: torch.device | int | None = None):
    return get_nvrtc_module(
        _BW_MODULE_KEY,
        src=BLACKWELL_NVRTC_KERNELS_SRC,
        kernel_names=BLACKWELL_KERNEL_NAMES,
        prog_name="blackwell_sm120_ops.cu",
        device=device,
    )


def build_prefill_moe_16kb_worklist(
    expert_counts: list[int] | tuple[int, ...] | torch.Tensor,
    tile_m: int = PREFILL_MOE_16KB_TILE_M,
) -> tuple[list[int], list[int], list[int]]:
    """Build 16-row worklist ``(work_expert, work_row_start, work_row_count)``."""
    if int(tile_m) < 1:
        raise ValueError("tile_m must be >= 1")
    counts = expert_counts.tolist() if isinstance(expert_counts, torch.Tensor) else list(expert_counts)
    we: list[int] = []
    wr: list[int] = []
    wm: list[int] = []
    cur = 0
    for e_idx, cnt_raw in enumerate(counts):
        cnt = int(cnt_raw)
        if cnt < 0:
            raise ValueError(f"negative expert count {cnt} at expert {e_idx}")
        r0 = 0
        while r0 < cnt:
            mc = min(int(tile_m), cnt - r0)
            we.append(e_idx)
            wr.append(cur + r0)
            wm.append(mc)
            r0 += mc
        cur += cnt
    return we, wr, wm


# =============================================================================
# Validation call rules
# =============================================================================


def _bf16_hc_zerofence_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    xn = kwargs.get("xn")
    w_dn = kwargs.get("w_dn")
    w_inj = kwargs.get("w_inj")
    splits, sp_err = safe_int(kwargs.get("splits", BF16_HC_SPLITS), "splits")
    if sp_err is not None:
        return sp_err
    assert splits is not None
    if xn is None or w_dn is None or w_inj is None:
        return ValidationResult.fail("xn", "xn, w_dn, and w_inj must not be None")
    m, k = xn.shape
    if m < 1 or k < 1 or splits < 1 or k % splits != 0:
        return ValidationResult.fail("xn", f"K={k} must be divisible by splits={splits}")
    if w_dn.shape[1] != k or w_inj.shape[1] != k:
        return ValidationResult.fail("w_dn", f"K mismatch: xn K={k}, w_dn={tuple(w_dn.shape)}, w_inj={tuple(w_inj.shape)}")
    if xn.is_cuda and (
        k != BF16_HC_K_DIM
        or w_dn.shape[0] != BF16_HC_DOWN_ROWS
        or w_inj.shape[0] != BF16_HC_INJ_ROWS
        or splits != BF16_HC_SPLITS
    ):
        return ValidationResult.fail(
            "xn",
            f"CUDA sm_120 kernel requires K={BF16_HC_K_DIM}, w_dn=({BF16_HC_DOWN_ROWS}, {BF16_HC_K_DIM}), "
            f"w_inj=({BF16_HC_INJ_ROWS}, {BF16_HC_K_DIM}), splits={BF16_HC_SPLITS}",
        )
    return ValidationResult.ok()


def _prefill_moe_16kb_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    x_sorted = kwargs.get("x_sorted")
    weights = kwargs.get("weights")
    expert_counts = kwargs.get("expert_counts")
    if x_sorted is None or weights is None or expert_counts is None:
        return ValidationResult.fail("x_sorted", "x_sorted, weights, and expert_counts must not be None")
    tile_m, tm_err = safe_int(kwargs.get("tile_m", PREFILL_MOE_16KB_TILE_M), "tile_m")
    if tm_err is not None:
        return tm_err
    assert tile_m is not None
    if tile_m < 1 or tile_m > PREFILL_MOE_16KB_TILE_M:
        return ValidationResult.fail("tile_m", f"tile_m must be in [1, {PREFILL_MOE_16KB_TILE_M}], got {tile_m}")
    counts = expert_counts.tolist() if isinstance(expert_counts, torch.Tensor) else list(expert_counts)
    if any(int(c) < 0 for c in counts):
        return ValidationResult.fail("expert_counts", "expert_counts must be non-negative")
    if sum(int(c) for c in counts) != int(x_sorted.shape[0]):
        return ValidationResult.fail("expert_counts", f"sum(expert_counts) != x_sorted.shape[0] ({x_sorted.shape[0]})")
    num_work = sum((int(c) + tile_m - 1) // tile_m for c in counts if int(c) > 0)
    if num_work > 65535:
        return ValidationResult.fail("expert_counts", f"num_work={num_work} exceeds CUDA grid.y limit 65535")
    if x_sorted.is_cuda:
        # CUDA sm_120 kernel consumes packed st16x256 tiles [E, N/16, K/256, 328] uint32/int32
        if weights.dtype not in (torch.int32, torch.uint32):
            return ValidationResult.fail(
                "weights",
                f"CUDA sm_120 kernel requires int32/uint32 st16x256 tiles, got {weights.dtype}",
            )
        if weights.ndim != 4 or int(weights.shape[0]) != len(counts) or int(weights.shape[3]) != 328:
            return ValidationResult.fail(
                "weights",
                f"CUDA sm_120 kernel expects packed st16x256 tiles [{len(counts)}, N/16, K/256, 328], got {tuple(weights.shape)}",
            )
        n_out = int(weights.shape[1]) * 16
        k_in = int(weights.shape[2]) * 256
        if n_out % 64 != 0 or k_in != int(x_sorted.shape[1]):
            return ValidationResult.fail("weights", f"N={n_out} must be divisible by 64 and K={k_in} == {x_sorted.shape[1]}")
    else:
        if weights.ndim == 4:
            if weights.dtype not in (torch.int32, torch.uint32):
                return ValidationResult.fail("weights", f"packed st16x256 tiles require int32/uint32, got {weights.dtype}")
            if int(weights.shape[0]) != len(counts) or int(weights.shape[3]) != 328:
                return ValidationResult.fail(
                    "weights",
                    f"packed st16x256 tiles expect [{len(counts)}, N/16, K/256, 328], got {tuple(weights.shape)}",
                )
            n_out = int(weights.shape[1]) * 16
            k_in = int(weights.shape[2]) * 256
            if n_out % 64 != 0 or k_in != int(x_sorted.shape[1]):
                return ValidationResult.fail("weights", f"N={n_out} must be divisible by 64 and K={k_in} == {x_sorted.shape[1]}")
        elif weights.ndim == 3:
            if weights.dtype not in _FLOAT_DTYPES:
                return ValidationResult.fail("weights", f"dense CPU weights require float dtype, got {weights.dtype}")
            if int(weights.shape[0]) != len(counts) or int(weights.shape[2]) != int(x_sorted.shape[1]):
                return ValidationResult.fail(
                    "weights",
                    f"CPU dense weights expect [{len(counts)}, N, {x_sorted.shape[1]}], got {tuple(weights.shape)}",
                )
        else:
            return ValidationResult.fail(
                "weights",
                f"expected 4-D st16x256 tiles or 3-D dense [E, N, K] weights, got {tuple(weights.shape)}",
            )
    return ValidationResult.ok()


def _swa_splitkv_call_rule(kwargs: dict[str, Any]) -> ValidationResult:
    q = kwargs.get("q")
    k_cache = kwargs.get("k_cache")
    v_cache = kwargs.get("v_cache")
    if q is None or k_cache is None or v_cache is None:
        return ValidationResult.fail("q", "q, k_cache, and v_cache must not be None")
    if tuple(k_cache.shape) != tuple(v_cache.shape):
        return ValidationResult.fail("v_cache", f"k_cache {tuple(k_cache.shape)} != v_cache {tuple(v_cache.shape)}")
    sw_window, sw_err = safe_int(kwargs.get("sw_window", 2048), "sw_window")
    if sw_err is not None:
        return sw_err
    assert sw_window is not None
    if sw_window < 1:
        return ValidationResult.fail("sw_window", f"sw_window must be >= 1, got {sw_window}")
    use_ring = bool(kwargs.get("use_ring", False))
    if q.is_cuda:
        if q.ndim != 3 or int(q.shape[0]) < 1 or int(q.shape[0]) > SPLITKV_SWA_MAX_L:
            return ValidationResult.fail("q", f"CUDA sm_120 kernel expects q [L<=8, 16, 128], got {tuple(q.shape)}")
        if int(q.shape[1]) != SPLITKV_SWA_Q_HEADS or int(q.shape[2]) != SPLITKV_SWA_HEAD_DIM:
            return ValidationResult.fail("q", f"CUDA sm_120 kernel expects 16 heads x 128 dim, got {tuple(q.shape)}")
        if k_cache.ndim != 3 or int(k_cache.shape[0]) != SPLITKV_SWA_KV_HEADS or int(k_cache.shape[2]) != SPLITKV_SWA_HEAD_DIM:
            return ValidationResult.fail("k_cache", f"CUDA sm_120 kernel expects [2, ring_cap, 128], got {tuple(k_cache.shape)}")
    else:
        if q.ndim != 3 or k_cache.ndim != 3 or int(q.shape[2]) != int(k_cache.shape[2]):
            return ValidationResult.fail("q", "q [L, Hq, D] and k_cache [Hkv, S, D] must be 3D with matching D")
        if int(q.shape[0]) < 1:
            return ValidationResult.fail("q", f"L must be >= 1, got {q.shape[0]}")
        if int(q.shape[1]) % int(k_cache.shape[0]) != 0:
            return ValidationResult.fail("q", "Hq must be divisible by Hkv")
    l_len = int(q.shape[0])
    ring_cap = int(k_cache.shape[1])
    if ring_cap < 1:
        return ValidationResult.fail("k_cache", f"ring_cap must be >= 1, got {ring_cap}")
    if use_ring and ring_cap < sw_window + l_len - 1:
        return ValidationResult.fail(
            "k_cache",
            f"use_ring=True requires ring_cap ({ring_cap}) >= sw_window + L - 1 ({sw_window + l_len - 1}) to avoid ring aliasing",
        )
    return ValidationResult.ok()


# =============================================================================
# CPU references (registered strictly on nvrtc_cpu / {"cpu"})
# =============================================================================


def _cpu_bf16_hc_zerofence_proj(
    xn: torch.Tensor,
    w_dn: torch.Tensor,
    w_inj: torch.Tensor,
    *,
    scale: float = 0.25,
    splits: int = BF16_HC_SPLITS,
) -> tuple[torch.Tensor, torch.Tensor]:
    xf = xn.to(torch.bfloat16).float()
    wd = w_dn.to(torch.bfloat16).float()
    wi = w_inj.to(torch.bfloat16).float()
    k = xf.shape[1]
    chunk = k // splits
    dn_acc = torch.zeros((xf.shape[0], wd.shape[0]), dtype=torch.float32)
    inj_acc = torch.zeros((xf.shape[0], wi.shape[0]), dtype=torch.float32)
    for sp in range(splits):
        k0 = sp * chunk
        k1 = k0 + chunk
        dn_acc = dn_acc + (xf[:, k0:k1] @ wd[:, k0:k1].t())
        inj_acc = inj_acc + (xf[:, k0:k1] @ wi[:, k0:k1].t())
    dn_scaled = dn_acc * float(scale)
    dn_out = (dn_scaled / (1.0 + torch.exp(-dn_scaled))).to(torch.bfloat16)
    inj_out = inj_acc * float(scale)
    return dn_out, inj_out


def _cpu_prefill_moe_16kb_gemm(
    x_sorted: torch.Tensor,
    weights: torch.Tensor,
    expert_counts: list[int] | tuple[int, ...] | torch.Tensor,
    *,
    tile_m: int = PREFILL_MOE_16KB_TILE_M,
) -> torch.Tensor:
    we, wr, wm = build_prefill_moe_16kb_worklist(expert_counts, tile_m=tile_m)
    xf = x_sorted.to(torch.bfloat16).float()
    if weights.ndim == 4:
        n_out = int(weights.shape[1]) * 16
        out = torch.zeros((int(xf.shape[0]), n_out), dtype=torch.float32)
        decoded_cache: dict[int, torch.Tensor] = {}
        for eid, r0, mc in zip(we, wr, wm, strict=True):
            w_e = decoded_cache.get(eid)
            if w_e is None:
                # Match CUDA sm_120 kernel's BF16 rounding of decoded (w * sc)
                w_e = _decode_st16x256_dense_cpu(weights[eid]).to(torch.bfloat16).float()
                decoded_cache[eid] = w_e
            out[r0 : r0 + mc] = xf[r0 : r0 + mc] @ w_e.t()
        return out.to(torch.bfloat16)
    wf = weights.to(torch.bfloat16).float()
    n_out = int(wf.shape[1])
    out = torch.zeros((int(xf.shape[0]), n_out), dtype=torch.float32)
    for eid, r0, mc in zip(we, wr, wm, strict=True):
        out[r0 : r0 + mc] = xf[r0 : r0 + mc] @ wf[eid].t()
    return out.to(torch.bfloat16)


def _cpu_sliding_window_splitkv_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    base_pos: int = 0,
    sw_window: int = 2048,
    use_ring: bool = False,
) -> torch.Tensor:
    qf = q.to(torch.bfloat16).float()
    kf = k_cache.to(torch.bfloat16).float()
    vf = v_cache.to(torch.bfloat16).float()
    l_len, hq, d = qf.shape
    hkv, ring_cap, _ = kf.shape
    groups = hq // hkv
    scale = 1.0 / math.sqrt(float(d))
    out = torch.zeros((l_len, hq, d), dtype=torch.float32)
    for tq in range(l_len):
        qpos = int(base_pos) + tq
        tstart = max(0, qpos - int(sw_window) + 1)
        tend = qpos + 1 if use_ring else min(qpos + 1, ring_cap)
        if tend <= tstart:
            continue
        slots = [(t % ring_cap) if use_ring else t for t in range(tstart, tend)]
        slot_idx = torch.tensor(slots, dtype=torch.long)
        for h in range(hq):
            kh = h // groups
            k_win = kf[kh, slot_idx]  # [W, D]
            v_win = vf[kh, slot_idx]  # [W, D]
            scores = (qf[tq, h] @ k_win.t()) * scale
            probs = torch.softmax(scores, dim=-1)
            out[tq, h] = probs @ v_win
    return out.to(torch.bfloat16)


# =============================================================================
# NVRTC CUDA implementations (registered strictly on nvrtc_cuda, min_cc=(12, 0))
# =============================================================================


def _ensure_aligned_contiguous(t: torch.Tensor, align: int = 16) -> torch.Tensor:
    c = t.contiguous()
    if int(c.data_ptr()) % align != 0:
        c = c.clone()
    return c


def _cuda_bf16_hc_zerofence_proj(
    xn: torch.Tensor,
    w_dn: torch.Tensor,
    w_inj: torch.Tensor,
    *,
    scale: float = 0.25,
    splits: int = BF16_HC_SPLITS,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ = splits
    dev = assert_same_cuda_device(xn, w_dn, w_inj)
    m = int(xn.shape[0])
    xn_bf16 = _ensure_aligned_contiguous(xn.to(torch.bfloat16), 16)
    with allocation_context():
        w_cat = torch.zeros((BF16_HC_PAD_ROWS, BF16_HC_K_DIM), device=dev, dtype=torch.bfloat16)
        w_cat[:BF16_HC_DOWN_ROWS] = w_dn.to(torch.bfloat16)
        w_cat[BF16_HC_DOWN_ROWS : BF16_HC_DOWN_ROWS + BF16_HC_INJ_ROWS] = w_inj.to(torch.bfloat16)
        part_out = torch.empty((BF16_HC_SPLITS, m, BF16_HC_PAD_ROWS), device=dev, dtype=torch.float32)
        dn_out = torch.empty((m, BF16_HC_DOWN_ROWS), device=dev, dtype=torch.bfloat16)
        inj_out = torch.empty((m, BF16_HC_INJ_ROWS), device=dev, dtype=torch.float32)

    rt = _get_blackwell_runtime(dev)
    rt.launch(
        "ck_bf16_hc_zerofence_sk8_sm120",
        grid=(BF16_HC_PAD_ROWS // 16, BF16_HC_SPLITS, (m + 15) // 16),
        block=(128, 1, 1),
        args=[
            ctypes.c_void_p(xn_bf16.data_ptr()),
            ctypes.c_void_p(w_cat.data_ptr()),
            ctypes.c_void_p(part_out.data_ptr()),
            ctypes.c_int32(m),
        ],
    )
    rt.launch(
        "ck_bf16_hc_zerofence_reduce8_sm120",
        grid=(m, 1, 1),
        block=(160, 1, 1),
        args=[
            ctypes.c_void_p(part_out.data_ptr()),
            ctypes.c_void_p(dn_out.data_ptr()),
            ctypes.c_void_p(inj_out.data_ptr()),
            ctypes.c_int32(m),
            ctypes.c_int32(1),
            ctypes.c_float(float(scale)),
        ],
    )
    return dn_out, inj_out


def _cuda_prefill_moe_16kb_gemm(
    x_sorted: torch.Tensor,
    weights: torch.Tensor,
    expert_counts: list[int] | tuple[int, ...] | torch.Tensor,
    *,
    tile_m: int = PREFILL_MOE_16KB_TILE_M,
) -> torch.Tensor:
    dev = assert_same_cuda_device(x_sorted, weights)
    we, wr, wm = build_prefill_moe_16kb_worklist(expert_counts, tile_m=tile_m)
    num_work = len(we)
    n_out = int(weights.shape[1]) * 16
    k_in = int(weights.shape[2]) * 256
    x_bf16 = _ensure_aligned_contiguous(x_sorted.to(torch.bfloat16), 16)
    tiles_c = _ensure_aligned_contiguous(weights, 16)
    with allocation_context():
        work_e = torch.tensor(we, device=dev, dtype=torch.int32)
        work_r = torch.tensor(wr, device=dev, dtype=torch.int32)
        work_m = torch.tensor(wm, device=dev, dtype=torch.int32)
        y_out = torch.empty((int(x_bf16.shape[0]), n_out), device=dev, dtype=torch.bfloat16)

    if num_work > 0:
        rt = _get_blackwell_runtime(dev)
        rt.launch(
            "ck_prefill_moe_16kb_gemm_sm120",
            grid=(n_out // 64, num_work, 1),
            block=(128, 1, 1),
            args=[
                ctypes.c_void_p(x_bf16.data_ptr()),
                ctypes.c_void_p(tiles_c.data_ptr()),
                ctypes.c_void_p(work_e.data_ptr()),
                ctypes.c_void_p(work_r.data_ptr()),
                ctypes.c_void_p(work_m.data_ptr()),
                ctypes.c_void_p(y_out.data_ptr()),
                ctypes.c_int32(n_out),
                ctypes.c_int32(k_in),
                ctypes.c_int32(num_work),
            ],
        )
    return y_out


def _cuda_sliding_window_splitkv_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    base_pos: int = 0,
    sw_window: int = 2048,
    use_ring: bool = False,
) -> torch.Tensor:
    dev = assert_same_cuda_device(q, k_cache, v_cache)
    l_len = int(q.shape[0])
    ring_cap = int(k_cache.shape[1])
    q_bf16 = _ensure_aligned_contiguous(q.to(torch.bfloat16), 16)
    k_bf16 = _ensure_aligned_contiguous(k_cache.to(torch.bfloat16), 16)
    v_bf16 = _ensure_aligned_contiguous(v_cache.to(torch.bfloat16), 16)
    with allocation_context():
        pos_t = torch.tensor([int(base_pos)], device=dev, dtype=torch.int32)
        part_m = torch.empty((SPLITKV_SWA_KV_HEADS, SPLITKV_SWA_SPLITS, 64), device=dev, dtype=torch.float32)
        part_l = torch.empty((SPLITKV_SWA_KV_HEADS, SPLITKV_SWA_SPLITS, 64), device=dev, dtype=torch.float32)
        part_o = torch.empty((SPLITKV_SWA_KV_HEADS, SPLITKV_SWA_SPLITS, 64, SPLITKV_SWA_HEAD_DIM), device=dev, dtype=torch.float32)
        out = torch.empty((l_len, SPLITKV_SWA_Q_HEADS, SPLITKV_SWA_HEAD_DIM), device=dev, dtype=torch.bfloat16)

    rt = _get_blackwell_runtime(dev)
    rt.launch(
        "ck_swa_splitkv64_sm120",
        grid=(SPLITKV_SWA_SPLITS, SPLITKV_SWA_KV_HEADS, 1),
        block=(128, 1, 1),
        args=[
            ctypes.c_void_p(q_bf16.data_ptr()),
            ctypes.c_void_p(k_bf16.data_ptr()),
            ctypes.c_void_p(v_bf16.data_ptr()),
            ctypes.c_void_p(pos_t.data_ptr()),
            ctypes.c_void_p(part_m.data_ptr()),
            ctypes.c_void_p(part_l.data_ptr()),
            ctypes.c_void_p(part_o.data_ptr()),
            ctypes.c_int32(l_len),
            ctypes.c_int32(ring_cap),
            ctypes.c_int32(int(sw_window)),
            ctypes.c_int32(1 if use_ring else 0),
        ],
    )
    rt.launch(
        "ck_swa_splitkv_reduce32_sm120",
        grid=(SPLITKV_SWA_Q_HEADS, l_len, 1),
        block=(128, 1, 1),
        args=[
            ctypes.c_void_p(part_m.data_ptr()),
            ctypes.c_void_p(part_l.data_ptr()),
            ctypes.c_void_p(part_o.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int32(l_len),
        ],
    )
    return out


# =============================================================================
# Backend registration (min_compute_capability=(12, 0) on nvrtc_cuda)
# =============================================================================


def _register_all() -> None:
    specs = [
        (
            "bf16_hc_zerofence_proj",
            _cuda_bf16_hc_zerofence_proj,
            _cpu_bf16_hc_zerofence_proj,
            {
                "xn": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "w_dn": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "w_inj": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
            },
            _bf16_hc_zerofence_call_rule,
        ),
        (
            "prefill_moe_16kb_gemm",
            _cuda_prefill_moe_16kb_gemm,
            _cpu_prefill_moe_16kb_gemm,
            {
                "x_sorted": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(2),)),
                "weights": ParamConstraint(dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.uint32})),
            },
            _prefill_moe_16kb_call_rule,
        ),
        (
            "sliding_window_splitkv_attn",
            _cuda_sliding_window_splitkv_attn,
            _cpu_sliding_window_splitkv_attn,
            {
                "q": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(3),)),
                "k_cache": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(3),)),
                "v_cache": ParamConstraint(dtypes=_FLOAT_DTYPES, shape_rules=(ExactDims(3),)),
            },
            _swa_splitkv_call_rule,
        ),
    ]
    for name, cuda_fn, cpu_fn, params, rule in specs:
        register_nvrtc_op(
            name,
            cuda_fn=cuda_fn,
            cpu_fn=cpu_fn,
            cuda_constraints=FunctionConstraints(
                params=params,
                default_devices={"cuda"},
                min_compute_capability=(12, 0),
                call_rules=(rule,),
            ),
            cpu_constraints=FunctionConstraints(
                params=params,
                default_devices={"cpu"},
                call_rules=(rule,),
            ),
        )


_register_all()
