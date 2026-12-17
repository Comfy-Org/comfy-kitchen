// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Tiled VALU GEMM for RDNA2 (gfx103x), which has no matrix cores. INT8 uses
// v_dot4_i32_i8 and INT4 uses v_dot8_i32_i4.
//
// Computes C[M, N] = epilogue(A[M, K] @ B[N, K]^T). The B operand is the weight
// in its natural (N, K) row-major form, matching torch linear. C is written with
// row stride ldc, so a caller splitting N into column chunks can point at a slice
// of a wider output; ldc == N for a whole GEMM.
//
// Algorithm: register-tiled GEMM. Both tiles are 128x128 with 256 threads, each
// owning a 16x4 output block, over double-buffered 64-wide k slices in LDS.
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

// Every kernel in this file needs a gfx10-only dot instruction --
// v_dot4_i32_i8 for INT8 (__builtin_amdgcn_sdot4) and v_dot8_i32_i4 for INT4
// (inline asm) -- and clang rejects the first with "needs target feature
// dot1-insts" on every other target, while gfx11/gfx12 spell dot4 as
// __builtin_amdgcn_sudot4. They are therefore compiled in the gfx10 device pass
// only (__GFX10__), the one pass that runs them; ops/gemm_int8.hip launches them
// behind comfy_is_gfx10().
//
// The other passes still need the symbols, because the launcher is host code
// and a fat binary is linked per architecture: a kernel defined in no pass
// leaves the host reference unresolved instead of declining to run. So each
// pass gets a trapping definition, as mma.h does for the WMMA policies.

// INT8 VALU block tile. Defined here rather than inside the kernel so the
// launcher in ops/gemm_int8.hip derives its grid from the same values. They were
// independent copies of 128/64; when the kernel was retuned to 256/128 the
// launcher's copy would have kept launching 128x64 grids over a 256x128 kernel,
// computing a quarter of the output per block and leaving three quarters of it
// unwritten. That is a wrong-answer bug rather than a slowdown, so the tile now
// has exactly one definition.
constexpr int kInt8BM = 128;
constexpr int kInt8BN = 128;
constexpr int kInt8Threads = 256;

// Row padding for the int8 A staging buffer, in bytes. Zero: B is staged
// chunk-major (see gemm_int8_valu_kernel), which drops the alignment constraint
// on B entirely, and A is better off unpadded because the staging writes become
// one contiguous 512-byte run per warp instead of eight 64-byte runs.
constexpr int kInt8Pad = 0;

// Row padding for the int4 A staging buffer, in bytes. A k-tile of 64 k-values is
// 32 bytes per row, so a row still starts 16-byte aligned at pad 0; clang emits
// ds_read_b128 regardless of alignment and the ISA leaves a misaligned address
// undefined.
constexpr int kInt4Pad = 0;

#if defined(__GFX10__)

// ===========================================================================
// INT8 GEMM (double-buffered): C[M, N] = A[M, K] @ B[N, K]^T
// Thread tile 16x4 over a 128x128 block, 256 threads, BK 64, double buffered.
//
// The tile is chosen by occupancy, not by arithmetic intensity: gfx10 allocates
// its 512-entry per-SIMD register file in whole waves, so waves/SIMD is
// floor(512 / VGPRs) with no partial credit. 64 accumulators (16x4) keep the
// kernel under 160 VGPRs and give three waves per SIMD; 128 accumulators cannot be
// scheduled under that budget, and 256 spill outright. A 256-thread block also
// keeps the block small enough that several fit, which is what having those waves
// is worth.
//
// B is staged chunk-major rather than row-major because on gfx10 a 16-byte lane
// read is serviced in phases of eight lanes, and a phase is conflict-free only
// when consecutive lanes are 16 bytes apart. Row-major cannot satisfy that at any
// pitch that also keeps the int4 staging store 16-byte aligned; storing chunk c
// of row r at (c * BN + r) * 16 does, with no constraint on the pitch. The A side
// needs no change: with TX = 32 the whole warp shares trow and therefore shares
// the A address, and an LDS broadcast is free.
//
// The grid is one block per tile, NOT a persistent walk: a fixed grid of
// min(tiles, wgps * blocks_per_cu) gives the hardware's own block scheduler no
// tiles to overlap, so consecutive tiles run back to back on one CU with a
// barrier between them.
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
    // B is staged chunk-major: B_buf[buf][chunk * BN + row][0..15]. See the note
    // on the layout below for why that is worth the separate layout and why
    // padding cannot achieve the same thing. Its footprint has no padding term at
    // all.
    constexpr int B_SIZE = BN * BK;
    // Double buffered: 2 * (128*64 + 128*64) = 32768 B, half the 64 KiB per-block
    // limit. A third buffer would also fit, but the extra 16 KiB of LDS per block
    // does not repay its prefetch distance.
    constexpr int NBUFFERS = 2;
    static_assert((BM / TM) * (BN / TN) == THREADS,
                  "thread tile and block tile must cover the block exactly");
    // Over 64 KiB per block the compiler demotes the shared arrays to local
    // memory and reports no error: the kernel still compiles, still runs, and is
    // just slow. Assert the footprint rather than trusting it.
    static_assert(NBUFFERS * (A_SIZE + B_SIZE) <= 64 * 1024,
                  "int8 LDS footprint exceeds 64 KiB and will spill to local");
    // Chunk-major B is addressed as (chunk * BN + row) * 16, so it needs BN and
    // 16-byte granularity, nothing else. Row-major would need STRIDE % 16 == 0 for
    // the int4 staging store, which is what kInt8Pad used to have to guarantee.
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

    // Helper: load a tile from global to shared memory buffer.
    //
    // Out-of-range elements are written as zero rather than skipped, so the compute
    // loop needs no mask: the tail of the last k tile is zero-filled. The launcher
    // requires K to be a multiple of 16, which is what the 16-byte staging reads
    // need.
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

    // Helper: compute one k-tile from shared memory.
    //
    // For each output (row, col), every field of the a-vector pairs with the
    // matching field of the b-vector: the field selects the K-range, not the
    // output column. Written as a nest over the compile-time TM/TN/4 rather
    // than spelled out per (row, col, field) -- the compiler unrolls all three
    // loops, so this is the same v_dot4_i32_i8 sequence the flat version emitted.
    //
    // The chunk loop is "#pragma unroll 1": one 16-byte k-chunk's worth of
    // av/bv is live at a time instead of all four. That is what keeps the
    // register file from deciding the occupancy -- see the note on the tile.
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

    // Prologue: fill NBUFFERS-1 slices ahead, so slice k0 is always resident when
    // the loop reaches it. The prefetch distance is NBUFFERS-1, never 2: with
    // NBUFFERS == 2 a distance of 2 resolves to (buf + 2) % 2 == buf, i.e. the
    // prefetch writes the slice the compute is reading and every element comes
    // out wrong. That is not a slowdown, it is a silent wrong answer, and it is
    // the reason the distance is written as NBUFFERS-1 rather than as a literal.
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

        // Issue the load for a slice PREFETCH ahead, so it overlaps the compute
        // below. The barrier between them is what makes that safe, and the
        // barrier after the compute is what makes the *next* iteration's
        // prefetch safe against this iteration's reads.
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
// INT4 GEMM on VALU: C[M, N] = (A[M, K] @ B[N, K]^T) * scale_a[row] * scale_b[col]
//
// A and B are signed int4 packed two per byte, low nibble = even k, which is the
// layout ops/convrot_w4a4.hip's quantized weights already use. The tile is the
// int8 tile above with one change: v_dot8_i32_i4 does eight 4x4-bit products per
// instruction against v_dot4_i32_i8's four and retires at the same rate, so a
// k-tile needs half the dot instructions and half the ds_read_b128 for the same
// arithmetic. LDS therefore holds half the bytes per row and the chunk count per
// k-tile halves with it.
//
// Not the same entry point as convrot_w4a4_linear: that one is WMMA-only (MmaInt4
// traps without matrix cores) and this one needs none.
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
// launches off these devices; trap rather than return a plausible wrong answer
// if one ever runs. See the note at the top of this file for why the stubs have
// to exist at all.
template <typename OutT>
__global__ __launch_bounds__(256) void gemm_int8_valu_kernel(
    const int8_t*, const int8_t*, EpiRowwise, OutT*, int, int, int, int) {
    __builtin_trap();
}

// v_dot8_i32_i4 is gfx10-only for the same reason: the stub below is what a
// build for another target gets, so the binding has to refuse to launch here
// rather than let this run.
template <typename OutT>
__global__ __launch_bounds__(256) void gemm_int4_valu_kernel(
    const int8_t*, const int8_t*, EpiRowwise, OutT*, int, int, int, int) {
    __builtin_trap();
}

#endif  // __GFX10__

}  // namespace comfy::hip_backend

// The launch entry points for both tiles are in ops/gemm_int8.hip, next to the
// host code that derives their grids from the tile constants above.
