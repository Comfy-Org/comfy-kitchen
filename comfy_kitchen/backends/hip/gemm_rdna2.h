// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Native RDNA2 (gfx1030-gfx1036, wave32) outer-product integer dot-product GEMM & GEMV engine.
//
// Uses RDNA2's hardware v_dot4c_i32_i8 (__builtin_amdgcn_sdot4, ~83 TOPS on RX 6800 XT)
// for INT8 and W4A8/W6A8/W3A8/W5A8, and v_dot8_i32_i4 (__builtin_amdgcn_sdot8, ~166 TOPS)
// for ConvRot W4A4.
//
// Layout & Bank-Conflict-Free LDS Design (128x128x64B tile, 256 threads = 8 waves, 8x8 thread tile):
//   - Double-buffered LDS: sA[2][16][128] + sB[2][16][128] int32 = 32.0 KiB exact.
//   - XOR swizzle: col_swz = row ^ ((k4 & 12) << 1) (multiples of 8).
//     * Global->LDS (uint4 loads -> 4x ds_write_b32): 0 bank conflicts across wave32.
//     * LDS->Reg (4x ds_read_b128): preserves 16B alignment, 0 bank conflicts, 4-way/8-way broadcast.
//   - Compute-to-LDS ratio: 4x ds_read_b128 feed 64x v_dot4c_i32_i8 (or 64x v_dot8_i32_i4).
//   - Single workgroup LDS barrier per K-block via double-buffering + software-pipelined prefetch.
//   - K-block stagger when kbytes % 4096 == 0 (bit-exact under int32 addition) + grouped M-supertile.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

#include "device_arch.h"
#include "epilogue.h"
#include "gemm_wmma.h"
#include "mma.h"

namespace comfy::hip_backend {

__forceinline__ __device__ void rdna2_lds_barrier() {
#if defined(__clang_major__) && __clang_major__ >= 18
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__forceinline__ __device__ void rdna2_sched_barrier() {
#if defined(__clang_major__) && __clang_major__ >= 15
    __builtin_amdgcn_sched_barrier(0);
#endif
}

struct Rdna2DotInt8 {
    static __forceinline__ __device__ int dot(int a, int b, int c) {
        return dot4_i8(a, b, c);
    }
};

struct Rdna2DotInt4 {
    static __forceinline__ __device__ int dot(int a, int b, int c) {
        return dot8_i4(a, b, c);
    }
};

// Store 4 consecutive outputs cleanly (vectorized when in-bounds and aligned).
template <typename OutT>
__forceinline__ __device__ void rdna2_store4(OutT* dst, float v0, float v1, float v2, float v3) {
    if constexpr (std::is_same_v<OutT, __bf16>) {
        struct alignas(8) Bf16x4 { __bf16 v[4]; };
        Bf16x4 pack = {{static_cast<__bf16>(v0), static_cast<__bf16>(v1),
                        static_cast<__bf16>(v2), static_cast<__bf16>(v3)}};
        *reinterpret_cast<Bf16x4*>(dst) = pack;
    } else if constexpr (std::is_same_v<OutT, __half>) {
        struct alignas(8) F16x4 { __half v[4]; };
        F16x4 pack = {{__float2half(v0), __float2half(v1),
                       __float2half(v2), __float2half(v3)}};
        *reinterpret_cast<F16x4*>(dst) = pack;
    } else {
        *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
    }
}

template <typename OutT>
__forceinline__ __device__ OutT rdna2_cast_out(float v) {
    if constexpr (std::is_same_v<OutT, __half>) {
        return __float2half(v);
    } else {
        return static_cast<OutT>(v);
    }
}

// =============================================================================
// Multi-row RDNA2 GEMV (M <= 8): one streaming pass over weight B serves all M rows.
// =============================================================================
constexpr int kRdna2GemvMaxM = 8;
constexpr int kRdna2GemvWaves = 8;

template <typename DotOp, typename OutT, typename Epi>
__global__ __launch_bounds__(kWave * kRdna2GemvWaves) void gemv_rdna2_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, OutT* __restrict__ C,
    int M, int N, int kbytes, int ldc, Epi epi) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * kRdna2GemvWaves + (threadIdx.x >> 5);
    if (col >= N) return;

    const uint8_t* __restrict__ brow = B + static_cast<int64_t>(col) * kbytes;
    int acc[kRdna2GemvMaxM];
    #pragma unroll
    for (int m = 0; m < kRdna2GemvMaxM; ++m) acc[m] = 0;

    for (int kb = lane * 16; kb < kbytes; kb += kWave * 16) {
        const uint4 bv = *reinterpret_cast<const uint4*>(brow + kb);
        #pragma unroll
        for (int m = 0; m < kRdna2GemvMaxM; ++m) {
            if (m < M) {
                const uint4 av = *reinterpret_cast<const uint4*>(
                    A + static_cast<int64_t>(m) * kbytes + kb);
                acc[m] = DotOp::dot(static_cast<int>(av.x), static_cast<int>(bv.x), acc[m]);
                acc[m] = DotOp::dot(static_cast<int>(av.y), static_cast<int>(bv.y), acc[m]);
                acc[m] = DotOp::dot(static_cast<int>(av.z), static_cast<int>(bv.z), acc[m]);
                acc[m] = DotOp::dot(static_cast<int>(av.w), static_cast<int>(bv.w), acc[m]);
            }
        }
    }

    epi.init();
    #pragma unroll
    for (int m = 0; m < kRdna2GemvMaxM; ++m) {
        if (m < M) {
            const int sum = wave_reduce_sum(acc[m]);
            if (lane == 0) {
                C[static_cast<int64_t>(m) * ldc + col] =
                    rdna2_cast_out<OutT>(epi(m, col, static_cast<float>(sum)));
            }
        }
    }
}

// =============================================================================
// Large RDNA2 Compute-Bound GEMM: BM=128, BN=128, BKB=64, 256 threads (8x8 tile)
// 32.0 KiB double-buffered XOR-swizzled LDS, 0 bank conflicts, 0 VGPR spills.
// =============================================================================
template <typename DotOp, typename Epi, typename OutT>
__global__ __launch_bounds__(256, 2) void gemm_rdna2_128x128_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, OutT* __restrict__ C,
    int M, int N, int kbytes, int ldc, Epi epi) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BKB = 64;
    constexpr int BK4 = BKB / 4;  // 16 int32 K-steps per tile
    constexpr bool kNoBias = std::is_same_v<Epi, EpiRowwiseNoBias>;

    __shared__ __align__(16) int32_t sA[2][BK4][BM];
    __shared__ __align__(16) int32_t sB[2][BK4][BN];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 1;  // 0..3 (32 rows/warp -> 128)
    const int wn = warp & 1;   // 0..1 (64 cols/warp -> 128)
    const int lm = lane & 3;   // 0..3 (2x4 rows/thread)
    const int ln = lane >> 2;  // 0..7 (2x4 cols/thread)

    // Grouped block swizzle along M for L2 / Infinity-Cache B-tile reuse.
    constexpr int kGroupM = 4;
    const int blocks_n = gridDim.x;
    const int blocks_m = gridDim.y;
    const int bid = blockIdx.y * blocks_n + blockIdx.x;
    const int per_group = kGroupM * blocks_n;
    const int group = bid / per_group;
    const int idx_in_group = bid - group * per_group;
    const int group_rows = min(kGroupM, blocks_m - group * kGroupM);
    const int bm = group * kGroupM + idx_in_group % group_rows;
    const int bn = idx_in_group / group_rows;

    const int m0 = bm * BM;
    const int n0 = bn * BN;

    // Global tile loader coordinates: 4 consecutive lanes read one 64B cache line.
    const int k_chunk = tid & 3;
    const int r0_ld = tid >> 2;       // 0..63
    const int r1_ld = r0_ld + 64;     // 64..127
    const int k_off_ld = k_chunk * 16;
    const int swz_ld = k_chunk << 3;  // 0, 8, 16, 24
    const int r0_swz = r0_ld ^ swz_ld;
    const int r1_swz = r1_ld ^ swz_ld;

    const int gm0 = m0 + r0_ld;
    const int gm1 = m0 + r1_ld;
    const int gn0 = n0 + r0_ld;
    const int gn1 = n0 + r1_ld;
    const bool m0_ok = gm0 < M;
    const bool m1_ok = gm1 < M;
    const bool n0_ok = gn0 < N;
    const bool n1_ok = gn1 < N;

    const uint8_t* a_ptr0 = A + static_cast<int64_t>(min(gm0, M - 1)) * kbytes;
    const uint8_t* a_ptr1 = A + static_cast<int64_t>(min(gm1, M - 1)) * kbytes;
    const uint8_t* b_ptr0 = B + static_cast<int64_t>(min(gn0, N - 1)) * kbytes;
    const uint8_t* b_ptr1 = B + static_cast<int64_t>(min(gn1, N - 1)) * kbytes;

    auto load_tile = [&](int kb, uint4& ra0, uint4& ra1, uint4& rb0, uint4& rb1) {
        const int gk = kb + k_off_ld;
        const bool k_ok = gk < kbytes;
        ra0 = (m0_ok && k_ok) ? *reinterpret_cast<const uint4*>(a_ptr0 + gk) : make_uint4(0, 0, 0, 0);
        ra1 = (m1_ok && k_ok) ? *reinterpret_cast<const uint4*>(a_ptr1 + gk) : make_uint4(0, 0, 0, 0);
        rb0 = (n0_ok && k_ok) ? *reinterpret_cast<const uint4*>(b_ptr0 + gk) : make_uint4(0, 0, 0, 0);
        rb1 = (n1_ok && k_ok) ? *reinterpret_cast<const uint4*>(b_ptr1 + gk) : make_uint4(0, 0, 0, 0);
    };

    auto store_tile = [&](int buf, const uint4& ra0, const uint4& ra1,
                          const uint4& rb0, const uint4& rb1) {
        const int k4_base = k_chunk << 2;
        sA[buf][k4_base + 0][r0_swz] = static_cast<int32_t>(ra0.x);
        sA[buf][k4_base + 1][r0_swz] = static_cast<int32_t>(ra0.y);
        sA[buf][k4_base + 2][r0_swz] = static_cast<int32_t>(ra0.z);
        sA[buf][k4_base + 3][r0_swz] = static_cast<int32_t>(ra0.w);
        sA[buf][k4_base + 0][r1_swz] = static_cast<int32_t>(ra1.x);
        sA[buf][k4_base + 1][r1_swz] = static_cast<int32_t>(ra1.y);
        sA[buf][k4_base + 2][r1_swz] = static_cast<int32_t>(ra1.z);
        sA[buf][k4_base + 3][r1_swz] = static_cast<int32_t>(ra1.w);

        sB[buf][k4_base + 0][r0_swz] = static_cast<int32_t>(rb0.x);
        sB[buf][k4_base + 1][r0_swz] = static_cast<int32_t>(rb0.y);
        sB[buf][k4_base + 2][r0_swz] = static_cast<int32_t>(rb0.z);
        sB[buf][k4_base + 3][r0_swz] = static_cast<int32_t>(rb0.w);
        sB[buf][k4_base + 0][r1_swz] = static_cast<int32_t>(rb1.x);
        sB[buf][k4_base + 1][r1_swz] = static_cast<int32_t>(rb1.y);
        sB[buf][k4_base + 2][r1_swz] = static_cast<int32_t>(rb1.z);
        sB[buf][k4_base + 3][r1_swz] = static_cast<int32_t>(rb1.w);
    };

    const int nk = (kbytes + BKB - 1) / BKB;
    // Stagger K-block start for 4 KiB-aligned row strides to eliminate L2 slice camping.
    // int32 addition is associative and commutative, so the sum is bit-identical.
    const int rot = (nk > 0 && kbytes % 4096 == 0) ? ((bid & 15) * 4) % nk : 0;
    auto kb_at = [&](int t) {
        const int s = t + rot;
        return (s < nk ? s : s - nk) * BKB;
    };

    int32_t acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    const int m_lo = wm * 32 + lm * 4;
    const int m_hi = m_lo + 16;
    const int n_lo = wn * 64 + ln * 4;
    const int n_hi = n_lo + 32;

    // Rolled by-2 k4 loop: keeps <= 32 VGPRs live for LDS operands (64 acc + 32 a/b +
    // 16 global prefetch + ~12 addr <= 128 VGPRs, ScratchSize = 0) while hiding LDS
    // read latency of step k4+1 behind the 64 sdot ops of step k4.
    auto compute_tile = [&](int buf) {
        #pragma nounroll
        for (int k4 = 0; k4 < BK4; k4 += 2) {
            const int swz = (k4 & 12) << 1;
            const int ma0 = m_lo ^ swz;
            const int ma1 = m_hi ^ swz;
            const int nb0 = n_lo ^ swz;
            const int nb1 = n_hi ^ swz;

            const int4 a0_0 = *reinterpret_cast<const int4*>(&sA[buf][k4 + 0][ma0]);
            const int4 a1_0 = *reinterpret_cast<const int4*>(&sA[buf][k4 + 0][ma1]);
            const int4 b0_0 = *reinterpret_cast<const int4*>(&sB[buf][k4 + 0][nb0]);
            const int4 b1_0 = *reinterpret_cast<const int4*>(&sB[buf][k4 + 0][nb1]);

            const int4 a0_1 = *reinterpret_cast<const int4*>(&sA[buf][k4 + 1][ma0]);
            const int4 a1_1 = *reinterpret_cast<const int4*>(&sA[buf][k4 + 1][ma1]);
            const int4 b0_1 = *reinterpret_cast<const int4*>(&sB[buf][k4 + 1][nb0]);
            const int4 b1_1 = *reinterpret_cast<const int4*>(&sB[buf][k4 + 1][nb1]);

            rdna2_sched_barrier();
            const int32_t av0[8] = {a0_0.x, a0_0.y, a0_0.z, a0_0.w, a1_0.x, a1_0.y, a1_0.z, a1_0.w};
            const int32_t bv0[8] = {b0_0.x, b0_0.y, b0_0.z, b0_0.w, b1_0.x, b1_0.y, b1_0.z, b1_0.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = DotOp::dot(av0[i], bv0[j], acc[i][j]);
                }
            }

            const int32_t av1[8] = {a0_1.x, a0_1.y, a0_1.z, a0_1.w, a1_1.x, a1_1.y, a1_1.z, a1_1.w};
            const int32_t bv1[8] = {b0_1.x, b0_1.y, b0_1.z, b0_1.w, b1_1.x, b1_1.y, b1_1.z, b1_1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = DotOp::dot(av1[i], bv1[j], acc[i][j]);
                }
            }
            rdna2_sched_barrier();
        }
    };

    if (nk > 0) {
        uint4 ra0, ra1, rb0, rb1;
        load_tile(kb_at(0), ra0, ra1, rb0, rb1);
        store_tile(0, ra0, ra1, rb0, rb1);
        rdna2_lds_barrier();

        for (int t = 0; t + 1 < nk; ++t) {
            const int buf = t & 1;
            const int nbuf = buf ^ 1;
            load_tile(kb_at(t + 1), ra0, ra1, rb0, rb1);
            compute_tile(buf);
            store_tile(nbuf, ra0, ra1, rb0, rb1);
            rdna2_lds_barrier();
        }
        compute_tile((nk - 1) & 1);
    }

    // Epilogue: load column scale & bias once into registers, evaluate strict
    // (acc * row_scale) * col_scale + bias order matching EpiRowwise.
    float col_scale[8], col_bias[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = n0 + (j < 4 ? (n_lo + j) : (n_hi + (j - 4)));
        if constexpr (kNoBias) {
            col_scale[j] = col < N ? epi.scale_b[col] : 0.0f;
            col_bias[j] = 0.0f;
        } else {
            col_scale[j] = col < N ? epi.scale_b[col * epi.scale_b_stride] : 0.0f;
            col_bias[j] = (col < N && epi.bias) ? load_scalar(epi.bias, epi.bias_code, col) : 0.0f;
        }
    }

    const bool c_aligned = (reinterpret_cast<uintptr_t>(C) & (sizeof(OutT) * 4 - 1)) == 0;
    const bool full_n_lo = c_aligned && (n0 + n_lo + 4 <= N) && ((ldc & 3) == 0);
    const bool full_n_hi = c_aligned && (n0 + n_hi + 4 <= N) && ((ldc & 3) == 0);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = m0 + (i < 4 ? (m_lo + i) : (m_hi + (i - 4)));
        if (row >= M) continue;
        const float row_scale = epi.scale_a[row];
        OutT* crow = C + static_cast<int64_t>(row) * ldc;

        float out_v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = static_cast<float>(acc[i][j]) * row_scale;
            v *= col_scale[j];
            if constexpr (!kNoBias) v += col_bias[j];
            out_v[j] = v;
        }

        if (full_n_lo) {
            rdna2_store4(crow + n0 + n_lo, out_v[0], out_v[1], out_v[2], out_v[3]);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + n_lo + j;
                if (col < N) crow[col] = rdna2_cast_out<OutT>(out_v[j]);
            }
        }
        if (full_n_hi) {
            rdna2_store4(crow + n0 + n_hi, out_v[4], out_v[5], out_v[6], out_v[7]);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + n_hi + j;
                if (col < N) crow[col] = rdna2_cast_out<OutT>(out_v[4 + j]);
            }
        }
    }
}

// =============================================================================
// Medium / Skinny RDNA2 GEMM: BM=64, BN=64, BKB=64, 256 threads (4x4 tile)
// 16.0 KiB double-buffered XOR-swizzled LDS, high occupancy on smaller/skinny grids.
// =============================================================================
template <typename DotOp, typename Epi, typename OutT>
__global__ __launch_bounds__(256, 4) void gemm_rdna2_64x64_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, OutT* __restrict__ C,
    int M, int N, int kbytes, int ldc, Epi epi) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BKB = 64;
    constexpr int BK4 = BKB / 4;
    constexpr bool kNoBias = std::is_same_v<Epi, EpiRowwiseNoBias>;

    __shared__ __align__(16) int32_t sA[2][BK4][BM];
    __shared__ __align__(16) int32_t sB[2][BK4][BN];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 1;  // 0..3 (16 rows/warp -> 64)
    const int wn = warp & 1;   // 0..1 (32 cols/warp -> 64)
    const int lm = lane & 3;   // 0..3 (4 rows/thread)
    const int ln = lane >> 2;  // 0..7 (4 cols/thread)

    constexpr int kGroupM = 4;
    const int blocks_n = gridDim.x;
    const int blocks_m = gridDim.y;
    const int bid = blockIdx.y * blocks_n + blockIdx.x;
    const int per_group = kGroupM * blocks_n;
    const int group = bid / per_group;
    const int idx_in_group = bid - group * per_group;
    const int group_rows = min(kGroupM, blocks_m - group * kGroupM);
    const int bm = group * kGroupM + idx_in_group % group_rows;
    const int bn = idx_in_group / group_rows;

    const int m0 = bm * BM;
    const int n0 = bn * BN;

    const int k_chunk = tid & 3;
    const int r_ld = tid >> 2;        // 0..63
    const int k_off_ld = k_chunk * 16;
    const int swz_ld = k_chunk << 3;
    const int r_swz = r_ld ^ swz_ld;

    const int gm = m0 + r_ld;
    const int gn = n0 + r_ld;
    const bool m_ok = gm < M;
    const bool n_ok = gn < N;
    const uint8_t* a_ptr = A + static_cast<int64_t>(min(gm, M - 1)) * kbytes;
    const uint8_t* b_ptr = B + static_cast<int64_t>(min(gn, N - 1)) * kbytes;

    auto load_tile = [&](int kb, uint4& ra, uint4& rb) {
        const int gk = kb + k_off_ld;
        const bool k_ok = gk < kbytes;
        ra = (m_ok && k_ok) ? *reinterpret_cast<const uint4*>(a_ptr + gk) : make_uint4(0, 0, 0, 0);
        rb = (n_ok && k_ok) ? *reinterpret_cast<const uint4*>(b_ptr + gk) : make_uint4(0, 0, 0, 0);
    };

    auto store_tile = [&](int buf, const uint4& ra, const uint4& rb) {
        const int k4_base = k_chunk << 2;
        sA[buf][k4_base + 0][r_swz] = static_cast<int32_t>(ra.x);
        sA[buf][k4_base + 1][r_swz] = static_cast<int32_t>(ra.y);
        sA[buf][k4_base + 2][r_swz] = static_cast<int32_t>(ra.z);
        sA[buf][k4_base + 3][r_swz] = static_cast<int32_t>(ra.w);
        sB[buf][k4_base + 0][r_swz] = static_cast<int32_t>(rb.x);
        sB[buf][k4_base + 1][r_swz] = static_cast<int32_t>(rb.y);
        sB[buf][k4_base + 2][r_swz] = static_cast<int32_t>(rb.z);
        sB[buf][k4_base + 3][r_swz] = static_cast<int32_t>(rb.w);
    };

    const int nk = (kbytes + BKB - 1) / BKB;
    const int rot = (nk > 0 && kbytes % 4096 == 0) ? ((bid & 15) * 4) % nk : 0;
    auto kb_at = [&](int t) {
        const int s = t + rot;
        return (s < nk ? s : s - nk) * BKB;
    };

    int32_t acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0;

    const int m_lo = wm * 16 + lm * 4;
    const int n_lo = wn * 32 + ln * 4;

    auto compute_tile = [&](int buf) {
        #pragma nounroll
        for (int k4 = 0; k4 < BK4; k4 += 2) {
            const int swz = (k4 & 12) << 1;
            const int ma = m_lo ^ swz;
            const int nb = n_lo ^ swz;

            const int4 a0 = *reinterpret_cast<const int4*>(&sA[buf][k4 + 0][ma]);
            const int4 b0 = *reinterpret_cast<const int4*>(&sB[buf][k4 + 0][nb]);
            const int4 a1 = *reinterpret_cast<const int4*>(&sA[buf][k4 + 1][ma]);
            const int4 b1 = *reinterpret_cast<const int4*>(&sB[buf][k4 + 1][nb]);

            rdna2_sched_barrier();
            const int32_t av0[4] = {a0.x, a0.y, a0.z, a0.w};
            const int32_t bv0[4] = {b0.x, b0.y, b0.z, b0.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = DotOp::dot(av0[i], bv0[j], acc[i][j]);
                }
            }

            const int32_t av1[4] = {a1.x, a1.y, a1.z, a1.w};
            const int32_t bv1[4] = {b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = DotOp::dot(av1[i], bv1[j], acc[i][j]);
                }
            }
            rdna2_sched_barrier();
        }
    };

    if (nk > 0) {
        uint4 ra, rb;
        load_tile(kb_at(0), ra, rb);
        store_tile(0, ra, rb);
        rdna2_lds_barrier();

        for (int t = 0; t + 1 < nk; ++t) {
            const int buf = t & 1;
            const int nbuf = buf ^ 1;
            load_tile(kb_at(t + 1), ra, rb);
            compute_tile(buf);
            store_tile(nbuf, ra, rb);
            rdna2_lds_barrier();
        }
        compute_tile((nk - 1) & 1);
    }

    float col_scale[4], col_bias[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = n0 + n_lo + j;
        if constexpr (kNoBias) {
            col_scale[j] = col < N ? epi.scale_b[col] : 0.0f;
            col_bias[j] = 0.0f;
        } else {
            col_scale[j] = col < N ? epi.scale_b[col * epi.scale_b_stride] : 0.0f;
            col_bias[j] = (col < N && epi.bias) ? load_scalar(epi.bias, epi.bias_code, col) : 0.0f;
        }
    }

    const bool c_aligned = (reinterpret_cast<uintptr_t>(C) & (sizeof(OutT) * 4 - 1)) == 0;
    const bool full_n = c_aligned && (n0 + n_lo + 4 <= N) && ((ldc & 3) == 0);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m0 + m_lo + i;
        if (row >= M) continue;
        const float row_scale = epi.scale_a[row];
        OutT* crow = C + static_cast<int64_t>(row) * ldc;

        float out_v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = static_cast<float>(acc[i][j]) * row_scale;
            v *= col_scale[j];
            if constexpr (!kNoBias) v += col_bias[j];
            out_v[j] = v;
        }

        if (full_n) {
            rdna2_store4(crow + n0 + n_lo, out_v[0], out_v[1], out_v[2], out_v[3]);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + n_lo + j;
                if (col < N) crow[col] = rdna2_cast_out<OutT>(out_v[j]);
            }
        }
    }
}

template <typename DotOp, typename Epi, typename OutT>
void launch_gemm_rdna2(const uint8_t* A, const uint8_t* B, OutT* C, int M, int N, int kbytes,
                       int ldc, Epi epi, hipStream_t stream) {
    if (M <= kRdna2GemvMaxM) {
        dim3 grid((N + kRdna2GemvWaves - 1) / kRdna2GemvWaves);
        gemv_rdna2_kernel<DotOp, OutT, Epi>
            <<<grid, kWave * kRdna2GemvWaves, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
        return;
    }

    const int blocks_128 = ((M + 127) / 128) * ((N + 127) / 128);
    const int wgps = device_wgp_count();
    const bool skinny = (M <= 64 || N <= 64);

    if (!skinny && blocks_128 >= wgps) {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        gemm_rdna2_128x128_kernel<DotOp, Epi, OutT>
            <<<grid, 256, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        gemm_rdna2_64x64_kernel<DotOp, Epi, OutT>
            <<<grid, 256, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
    }
}

}  // namespace comfy::hip_backend
