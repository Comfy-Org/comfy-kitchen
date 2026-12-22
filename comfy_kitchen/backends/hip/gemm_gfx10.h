// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Tiled VALU GEMM for RDNA2 (gfx103x), which has no matrix cores. INT8 uses
// v_dot4_i32_i8 and INT4 uses v_dot8_i32_i4.
//
// Computes C[M, N] = epilogue(A[M, K] @ B[N, K]^T). B is the weight in (N, K)
// row-major form, matching torch linear; C is written with row stride ldc so a
// caller can target a slice of a wider output (ldc == N for a whole GEMM).
//
// 128x128 tiles, 256 threads, a 16x4 output block per thread, over
// double-buffered 64-wide k slices in LDS.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "epilogue.h"

namespace comfy::hip_backend {

// INT8 VALU block tile, shared with the launcher in ops/gemm_int8.hip.
constexpr int kInt8BM = 128;
constexpr int kInt8BN = 128;
constexpr int kInt8Threads = 256;

// Row padding for the int8 A staging buffer, in bytes. Zero: B is staged
// chunk-major (no alignment constraint on B), and unpadded A makes the staging
// writes one contiguous 512-byte run per warp.
constexpr int kInt8Pad = 0;

// Row padding for the int4 A staging buffer, in bytes. A 64-value k-tile is
// 32 bytes per row, so rows stay 16-byte aligned at pad 0 (ds_read_b128 leaves
// a misaligned address undefined).
constexpr int kInt4Pad = 0;

#if defined(__GFX10__)

// ===========================================================================
// INT8 GEMM: C[M, N] = A[M, K] @ B[N, K]^T
// 128x128 tile, 256 threads, 16x4 per thread, BK 64, double buffered.
// B is staged chunk-major so 16-byte lane reads are conflict-free.
// ===========================================================================

template <typename OutT>
__global__ __launch_bounds__(kInt8Threads) void gemm_int8_valu_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    EpiRowwise epi,
    OutT* __restrict__ C,
    int M, int N, int K, int ldc) {

    constexpr int TM = 16;     // rows per thread
    constexpr int TN = 4;      // cols per thread
    constexpr int BM = kInt8BM;
    constexpr int BN = kInt8BN;
    constexpr int BK = 64;
    constexpr int THREADS = kInt8Threads;
    constexpr int STRIDE = BK + kInt8Pad;
    constexpr int VPR = BK / 16;          // 16-byte chunks per row per k-tile
    constexpr int CHUNKS = BK / 16;
    constexpr int A_SIZE = BM * STRIDE;
    // B is staged chunk-major: B_buf[buf][chunk * BN + row][0..15].
    constexpr int B_SIZE = BN * BK;
    // Double buffered: 2 * (128*64 + 128*64) = 32768 B, half the 64 KiB
    // per-block LDS limit.
    constexpr int NBUFFERS = 2;
    static_assert((BM / TM) * (BN / TN) == THREADS,
                  "thread tile and block tile must cover the block exactly");
    // Over 64 KiB per block the compiler silently demotes shared arrays to local
    // memory, so assert the footprint.
    static_assert(NBUFFERS * (A_SIZE + B_SIZE) <= 64 * 1024,
                  "int8 LDS footprint exceeds 64 KiB and will spill to local");
    // Chunk-major B is addressed as (chunk * BN + row) * 16, so it needs only BN
    // and 16-byte granularity; row-major would need STRIDE % 16 == 0.
    static_assert((BN * 16) % 16 == 0 && VPR == CHUNKS, "chunk-major B layout");

    __shared__ int8_t A_buf[NBUFFERS][A_SIZE];
    __shared__ int8_t B_buf[NBUFFERS][B_SIZE];

    const int tid = threadIdx.x;
    // TX = 32 puts one warp entirely inside one row-group, which matters below.
    const int trow = tid / (BN / TN);
    const int tcol = tid % (BN / TN);
    const int orow = trow * TM;
    const int ocol = tcol * TN;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    int acc[TM][TN] = {};

    // Helper: load a tile from global to shared memory buffer. Out-of-range
    // elements are zero-filled so the compute loop needs no mask; K must be a
    // multiple of 16 for the 16-byte staging reads.
    auto load_tile = [&](int buf_idx, int k0) {
        for (int i = tid; i < BM * VPR; i += THREADS) {
            const int r = i / VPR;
            const int c = i % VPR;
            const int gk = k0 + c * 16;
            int4 val = make_int4(0, 0, 0, 0);
            if (m0 + r < M && gk + 15 < K)
                val = *reinterpret_cast<const int4*>(A + static_cast<int64_t>(m0 + r) * K + gk);
            *reinterpret_cast<int4*>(&A_buf[buf_idx][r * STRIDE + c * 16]) = val;
        }
        for (int i = tid; i < BN * VPR; i += THREADS) {
            const int r = i / VPR;
            const int c = i % VPR;
            const int gk = k0 + c * 16;
            int4 val = make_int4(0, 0, 0, 0);
            if (n0 + r < N && gk + 15 < K)
                val = *reinterpret_cast<const int4*>(B + static_cast<int64_t>(n0 + r) * K + gk);
            *reinterpret_cast<int4*>(&B_buf[buf_idx][(c * BN + r) * 16]) = val;
        }
    };

    // Helper: compute one k-tile from shared memory. Each field of the a-vector
    // pairs with the same field of the b-vector: fields select the K-range, not
    // the output column. The chunk loop is unrolled by 1 so only one 16-byte
    // k-chunk of av/bv is live at a time, keeping register pressure down.
    auto compute_tile = [&](int buf_idx) {
        const int8_t* Ac = &A_buf[buf_idx][0];
        const int8_t* Bc = &B_buf[buf_idx][0];
        #pragma unroll 1
        for (int c = 0; c < CHUNKS; ++c) {
            const int k = c * 16;
            int4 av[TM], bv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                av[i] = *reinterpret_cast<const int4*>(&Ac[(orow + i) * STRIDE + k]);
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                bv[j] = *reinterpret_cast<const int4*>(&Bc[(c * BN + ocol + j) * 16]);
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = __builtin_amdgcn_sdot4(av[i].x, bv[j].x, acc[i][j], true);
                    acc[i][j] = __builtin_amdgcn_sdot4(av[i].y, bv[j].y, acc[i][j], true);
                    acc[i][j] = __builtin_amdgcn_sdot4(av[i].z, bv[j].z, acc[i][j], true);
                    acc[i][j] = __builtin_amdgcn_sdot4(av[i].w, bv[j].w, acc[i][j], true);
                }
            }
        }
    };

    // Prologue: fill NBUFFERS-1 slices ahead. The prefetch distance must be
    // NBUFFERS-1: with NBUFFERS == 2 a distance of 2 wraps to the buffer being
    // read and silently corrupts the result.
    #pragma unroll 1
    for (int p = 0; p < NBUFFERS - 1; ++p)
        if (p * BK < K) load_tile(p, p * BK);
    __syncthreads();

    constexpr int PREFETCH = NBUFFERS - 1;
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int next_buf = (buf + 1) % NBUFFERS;
        const int prefetch_buf = (buf + PREFETCH) % NBUFFERS;
        const int kprefetch = k0 + PREFETCH * BK;

        // Issue the load for a slice PREFETCH ahead to overlap the compute; the
        // barrier after compute protects the next iteration's prefetch.
        if (kprefetch < K) {
            load_tile(prefetch_buf, kprefetch);
        }

        compute_tile(buf);

        __syncthreads();
        buf = next_buf;
    }

    // Epilogue: write the TM x TN outputs with scaling and bias
    #pragma unroll
    for (int ri = 0; ri < TM; ri++) {
        const int row = m0 + orow + ri;
        if (row >= M) continue;
        #pragma unroll
        for (int ci = 0; ci < TN; ci++) {
            const int col = n0 + ocol + ci;
            if (col >= N) continue;
            C[static_cast<int64_t>(row) * ldc + col] = static_cast<OutT>(epi(row, col, static_cast<float>(acc[ri][ci])));
        }
    }
}

// ===========================================================================
// INT4 GEMM on VALU: C[M, N] = (A[M, K] @ B[N, K]^T) * epilogue
// A and B are signed int4 packed two per byte, low nibble = even k (matching
// ops/convrot_w4a4.hip). v_dot8_i32_i4 does eight products per instruction.
// Distinct from convrot_w4a4_linear, which is WMMA-only.
// ===========================================================================
__device__ __forceinline__ int dot8_i4(int a, int b, int c) {
    int r;
    asm("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

template <typename OutT>
__global__ __launch_bounds__(kInt8Threads) void gemm_int4_valu_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    EpiRowwise epi,
    OutT* __restrict__ C,
    int M, int N, int K, int ldc) {

    constexpr int TM = 16;
    constexpr int TN = 4;
    constexpr int BM = kInt8BM;
    constexpr int BN = kInt8BN;
    constexpr int BK = 64;                 // k-values per tile, i.e. 32 bytes
    constexpr int THREADS = kInt8Threads;
    // A 16-byte LDS read is 32 k-values, so a BK=64 tile is CPR=2 chunks.
    constexpr int CPR = BK / 32;
    constexpr int ROWB = BK / 2;           // bytes per row per k-tile
    constexpr int STRIDE = ROWB + kInt4Pad;
    constexpr int VPR = CPR;               // 16-byte chunks per row per k-tile
    constexpr int B_SIZE = CPR * BN * 16;  // chunk-major, no padding term
    constexpr int A_SIZE = BM * STRIDE;
    constexpr int NBUFFERS = 2;
    static_assert((BM / TM) * (BN / TN) == THREADS, "thread tile and block tile must agree");
    static_assert(NBUFFERS * (A_SIZE + B_SIZE) <= 64 * 1024, "int4 LDS footprint would spill");
    static_assert(BK % 32 == 0, "a chunk must be a whole number of 16-byte reads");

    __shared__ int8_t A_buf[NBUFFERS][A_SIZE];
    __shared__ int8_t B_buf[NBUFFERS][B_SIZE];

    const int tid = threadIdx.x;
    const int trow = tid / (BN / TN);
    const int tcol = tid % (BN / TN);
    const int orow = trow * TM;
    const int ocol = tcol * TN;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int K2 = K / 2;                  // bytes per operand row

    int acc[TM][TN] = {};

    auto load_tile = [&](int buf_idx, int k0) {
        for (int i = tid; i < BM * VPR; i += THREADS) {
            const int r = i / VPR;
            const int c = i % VPR;
            const int gk = k0 / 2 + c * 16;
            int4 val = make_int4(0, 0, 0, 0);
            if (m0 + r < M && gk + 15 < K2)
                val = *reinterpret_cast<const int4*>(A + static_cast<int64_t>(m0 + r) * K2 + gk);
            *reinterpret_cast<int4*>(&A_buf[buf_idx][r * STRIDE + c * 16]) = val;
        }
        for (int i = tid; i < BN * VPR; i += THREADS) {
            const int r = i / VPR;
            const int c = i % VPR;
            const int gk = k0 / 2 + c * 16;
            int4 val = make_int4(0, 0, 0, 0);
            if (n0 + r < N && gk + 15 < K2)
                val = *reinterpret_cast<const int4*>(B + static_cast<int64_t>(n0 + r) * K2 + gk);
            *reinterpret_cast<int4*>(&B_buf[buf_idx][(c * BN + r) * 16]) = val;
        }
    };

    auto compute_tile = [&](int buf_idx) {
        #pragma unroll 1
        for (int c = 0; c < CPR; ++c) {
            int4 av[TM], bv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                av[i] = *reinterpret_cast<const int4*>(&A_buf[buf_idx][(orow + i) * STRIDE + c * 16]);
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                bv[j] = *reinterpret_cast<const int4*>(&B_buf[buf_idx][(c * BN + ocol + j) * 16]);
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = dot8_i4(av[i].x, bv[j].x, acc[i][j]);
                    acc[i][j] = dot8_i4(av[i].y, bv[j].y, acc[i][j]);
                    acc[i][j] = dot8_i4(av[i].z, bv[j].z, acc[i][j]);
                    acc[i][j] = dot8_i4(av[i].w, bv[j].w, acc[i][j]);
                }
            }
        }
    };

    #pragma unroll 1
    for (int p = 0; p < NBUFFERS - 1; ++p)
        if (p * BK < K) load_tile(p, p * BK);
    __syncthreads();

    constexpr int PREFETCH = NBUFFERS - 1;
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int next_buf = (buf + 1) % NBUFFERS;
        const int prefetch_buf = (buf + PREFETCH) % NBUFFERS;
        const int kprefetch = k0 + PREFETCH * BK;
        if (kprefetch < K) {
            load_tile(prefetch_buf, kprefetch);
        }
        compute_tile(buf);
        __syncthreads();
        buf = next_buf;
    }

    #pragma unroll
    for (int ri = 0; ri < TM; ri++) {
        const int row = m0 + orow + ri;
        if (row >= M) continue;
        #pragma unroll
        for (int ci = 0; ci < TN; ci++) {
            const int col = n0 + ocol + ci;
            if (col >= N) continue;
            C[static_cast<int64_t>(row) * ldc + col] = static_cast<OutT>(epi(row, col, static_cast<float>(acc[ri][ci])));
        }
    }
}

// ===========================================================================
#else  // !__GFX10__

// No v_dot4_i32_i8 / v_dot8_i32_i4 on this target. comfy_is_gfx10() keeps the
// launches off these devices; trap rather than return a wrong answer if one
// ever runs. See the note at the top of this file.
template <typename OutT>
__global__ __launch_bounds__(256) void gemm_int8_valu_kernel(
    const int8_t*, const int8_t*, EpiRowwise, OutT*, int, int, int, int) {
    __builtin_trap();
}

// v_dot8_i32_i4 is gfx10-only as well, so the binding must refuse to launch
// here rather than let this stub run.
template <typename OutT>
__global__ __launch_bounds__(256) void gemm_int4_valu_kernel(
    const int8_t*, const int8_t*, EpiRowwise, OutT*, int, int, int, int) {
    __builtin_trap();
}

#endif  // __GFX10__

}  // namespace comfy::hip_backend

// Launch entry points for both tiles are in ops/gemm_int8.hip.
