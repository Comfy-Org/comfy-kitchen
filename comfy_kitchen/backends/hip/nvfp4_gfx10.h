// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// NVFP4 scaled GEMM on RDNA2 (gfx103x), which has no matrix cores. It is the
// __GFX10__ arm of ops/nvfp4.hip's launch_scaled_mm_nvfp4_kernel, reached
// behind comfy_is_gfx10(); other targets get traps.
//
// E2M1 nibbles decode to doubled int8 (nvfp4_utils.h) and accumulate with
// v_dot4_i32_i8; the e4m3 block scale is applied once per 16-element block.
// A GEMV handles M <= 4, a tiled GEMM the larger M.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>

#include "epilogue.h"
#include "fp8_utils.h"
#include "mma.h"
#include "nvfp4_utils.h"

namespace comfy::hip_backend {

// GEMV launch geometry, outside the __GFX10__ arm because ops/nvfp4.hip's host
// launcher never sees __GFX10__.
constexpr int kGemvThreads = 512;

// Columns per block.
constexpr int kGemvCols = 32;

// NVFP4 blocks one lane owns per column per iteration: fits one 16-byte load,
// and the scale pair is one half of a four-block group.
constexpr int kGemvLaneBlocks = 2;

#if defined(__GFX10__)

constexpr int kGemvWarps = kGemvThreads / kWave;

// Bytes one wave reads per GEMV iteration, and therefore the elements and NVFP4
// blocks it covers.
template <int LANEB>
constexpr int gemv_iter_bytes() {
    return kWave * LANEB * 8;
}
template <int LANEB>
constexpr int gemv_iter_elems() {
    return gemv_iter_bytes<LANEB>() * 2;
}
template <int LANEB>
constexpr int gemv_iter_blocks() {
    return gemv_iter_elems<LANEB>() / kNvfp4Block;
}
// An iteration must advance a whole number of four-block scale groups, or the group's
// contribution to the scale offset below would not be a whole kScaleGroupStride step.
static_assert(gemv_iter_blocks<kGemvLaneBlocks>() % 4 == 0,
              "an iteration must advance a whole number of four-block scale groups");
// A lane's blocks must fit inside ONE four-block scale group, so that they are one
// dword read rather than LANEB byte reads, and so that (kb_local & 3) is constant
// across the lane's run. 4 is the largest that fits.
static_assert(kGemvLaneBlocks <= 4 && (4 % kGemvLaneBlocks) == 0,
              "a lane's blocks must fit inside one four-block scale group");
// And a lane's run must be exactly one 16-byte load, which is the widest gfx10 has and
// the only width at which the warp's accesses coalesce.
static_assert(kGemvLaneBlocks * 8 <= 16,
              "a lane's run must fit in one 16-byte load to coalesce");

// Activation elements staged in LDS per GEMV chunk, a whole number of iterations.
// MMAX=1 gets 8192 so K=5120 fits in one chunk; larger MMAX halves it.
template <int MMAX, int LANEB>
constexpr int gemv_kc() {
    constexpr int one = gemv_iter_elems<LANEB>();
    constexpr int base = (MMAX == 1) ? 8192 : ((MMAX <= 2) ? 4096 : 2048);
    return base < one ? one : ((base / one) * one);
}

// Four signed int8 products accumulated into one int32. gfx10-only (clang rejects
// it with "needs target feature dot1-insts" elsewhere), hence __GFX10__.
__forceinline__ __device__ int nvfp4_dot4(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, true);
}

// The LANEB*8 bytes at `p` covering NVALS whole NVFP4 blocks, zero-filled past them.
// Only the last iteration of the last chunk passes NVALS < LANEB; the staged
// activation is zero past the same point, so the loop can stay unconditional. A
// block is always whole (8 bytes) -- a partial read would run past the weight buffer.
template <int LANEB>
__forceinline__ __device__ void nvfp4_load_blocks(const uint8_t* p, int nvals, uint2* out) {
    #pragma unroll
    for (int q = 0; q < LANEB; ++q) {
        out[q] = (q < nvals) ? *reinterpret_cast<const uint2*>(p + q * 8)
                             : make_uint2(0u, 0u);
    }
}

// ---------------------------------------------------------------------------
// GEMV: C[M, N] = (a @ b.T) * (tsa * tsb) + bias[n], for M <= MMAX
// ---------------------------------------------------------------------------
// a is (M, K/2) and b is (N, K/2) packed nibbles, high nibble = even column;
// sa/sb are the e4m3 block scales in the layout nvfp4_scale_offset indexes.
template <typename OutT, int MMAX, int COLS, int LANEB>
__global__ __launch_bounds__(kGemvThreads) void nvfp4_gemv_valu_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ sa, const uint8_t* __restrict__ sb,
    OutT* __restrict__ C, int M, int N, int K, int a_blocks, int b_blocks, int ldc,
    EpiTensorwise epi) {

    constexpr int KC = gemv_kc<MMAX, LANEB>();
    constexpr int kChunks = KC / kNvfp4Block;  // NVFP4 blocks staged per chunk
    constexpr int kColsPerWarp = COLS / kGemvWarps;
    static_assert(COLS % kGemvWarps == 0, "the warps must divide the columns");

    __shared__ __align__(16) uint16_t lut[kE2m1I8ByteLutSize];
    // The activation, decoded: one int8 per element, in the same pair-swapped
    // order the weight decode produces, so v_dot4 pairs matching k values.
    __shared__ __align__(16) int8_t Ads[MMAX * KC];
    // Its block scales, widened to float with the 1/4 that undoes the doubling
    // folded in. Indexed [m][block within the chunk].
    __shared__ __align__(16) float Asc[MMAX * kChunks];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWave - 1);
    const int warp = tid / kWave;

    e2m1_init_i8_byte_lut(lut, tid, kGemvThreads);
    // Required in both kernels: they decode during staging, so lut[] is read before
    // any other barrier and a thread could otherwise index an entry another thread
    // has not written yet.
    __syncthreads();

    const int kbytes = K / 2;
    const int col_base = static_cast<int>(blockIdx.x) * COLS;
    const int cols = min(COLS, N - col_base);

    float acc[kColsPerWarp][MMAX] = {};

    for (int kb_base = 0; kb_base < a_blocks; kb_base += kChunks) {
        const int nblk = min(kChunks, a_blocks - kb_base);

        // Stage this chunk of the activation and its scales. Rows at or past M stage
        // as zero: the compute loop reads all MMAX rows, and 0 * NaN is NaN.
        for (int m = 0; m < MMAX; ++m) {
            const bool live = m < M;
            int8_t* adst = Ads + m * KC;
            float* asdst = Asc + m * kChunks;
            for (int j = tid; j < kChunks; j += kGemvThreads) {
                const int kb = kb_base + j;
                uint2 raw = make_uint2(0u, 0u);
                if (live && kb < a_blocks) {
                    raw = *reinterpret_cast<const uint2*>(
                        A + static_cast<int64_t>(m) * kbytes + kb * 8);
                }
                // One NVFP4 block is 8 packed bytes = 4 dwords of int8; dword t
                // holds elements [4t, 4t+4).
                uint32_t d[4];
                d[0] = e2m1x2_to_i8x4(raw.x & 0xFFFFu, lut);
                d[1] = e2m1x2_to_i8x4(raw.x >> 16, lut);
                d[2] = e2m1x2_to_i8x4(raw.y & 0xFFFFu, lut);
                d[3] = e2m1x2_to_i8x4(raw.y >> 16, lut);
                *reinterpret_cast<uint4*>(adst + j * kNvfp4Block) =
                    make_uint4(d[0], d[1], d[2], d[3]);
                asdst[j] = (live && kb < a_blocks)
                               ? kNvfp4Double * fp8_to_float(
                                     sa[nvfp4_scale_offset(m, kb, a_blocks)])
                               : 0.0f;
            }
        }
        // One barrier covers the table, the activation and its scales: everything
        // staged above is read only below it.
        __syncthreads();

        // ceil: an iteration always covers gemv_iter_blocks blocks, and masked
        // lanes beyond the end still run so a short chunk produces output.
        const int iters =
            (nblk + gemv_iter_blocks<LANEB>() - 1) / gemv_iter_blocks<LANEB>();
        #pragma unroll 1
        for (int it = 0; it < iters; ++it) {
            // Warp-uniform: false only on the last iteration of the last chunk, and
            // only when K is not a whole number of iterations.
            const bool full = (it + 1) * gemv_iter_blocks<LANEB>() <= nblk;
            const int kb_local = it * gemv_iter_blocks<LANEB>() + lane * LANEB;
            const int elem_off = it * gemv_iter_elems<LANEB>() + lane * LANEB * 16;

            // Hoist this lane's activation window (independent of the column)
            // out of the column loop to avoid repeated LDS loads.
            uint32_t av[MMAX][LANEB * 4];
            float asc[MMAX][LANEB];
            #pragma unroll
            for (int m = 0; m < MMAX; ++m) {
                const int8_t* arow = Ads + m * KC + elem_off;
                #pragma unroll
                for (int q = 0; q < LANEB; ++q) {
                    const uint4 t = *reinterpret_cast<const uint4*>(arow + q * 16);
                    av[m][q * 4 + 0] = t.x;
                    av[m][q * 4 + 1] = t.y;
                    av[m][q * 4 + 2] = t.z;
                    av[m][q * 4 + 3] = t.w;
                    asc[m][q] = Asc[m * kChunks + kb_local + q];
                }
            }

            #pragma unroll
            for (int ci = 0; ci < kColsPerWarp; ++ci) {
                const int c = warp + ci * kGemvWarps;
                if (c >= cols) continue;
                const int col = col_base + c;
                const uint8_t* __restrict__ b = B + static_cast<int64_t>(col) * kbytes;
                // Block scales for this column, for the lane's LANEB blocks. Offset
                // is base(col, kb_base) + (kb_local >> 2) * kScaleGroupStride +
                // (kb_local & 3); the middle term places the lane's group within the
                // chunk and must not be dropped.
                const int sb_off = nvfp4_scale_offset(col, kb_base, b_blocks) +
                                   (kb_local >> 2) * kScaleGroupStride + (kb_local & 3);
                const int kbyte = (kb_base + kb_local) * 8;
                const int nvals = min(LANEB, nblk - kb_local);

                uint2 raw[LANEB];
                uint32_t sbraw = 0;
                if (full) {
                    #pragma unroll
                    for (int q = 0; q < LANEB; ++q) {
                        raw[q] = *reinterpret_cast<const uint2*>(b + kbyte + q * 8);
                    }
                    // (kb_local & 3) is 0 or 2, so the lane's scale bytes sit in one
                    // four-block group. Reading the group dword requires
                    // nvfp4_scale_elems to round extents up to 128 rows / 4 blocks.
                    const int sb_grp = sb_off & ~3;
                    const int sb_idx = sb_off & 3;
                    sbraw = *reinterpret_cast<const uint32_t*>(sb + sb_grp);
                    sbraw >>= 8 * sb_idx;
                } else {
                    nvfp4_load_blocks<LANEB>(b + kbyte, nvals, raw);
                    #pragma unroll
                    for (int j = 0; j < LANEB; ++j) {
                        if (j < nvals) {
                            sbraw |= static_cast<uint32_t>(sb[sb_off + j]) << (8 * j);
                        }
                    }
                }

                // One NVFP4 block is 8 packed bytes = 4 dwords of int8; dword t
                // holds elements [4t, 4t+4) on both sides.
                uint32_t d[LANEB][4];
                #pragma unroll
                for (int q = 0; q < LANEB; ++q) {
                    d[q][0] = e2m1x2_to_i8x4(raw[q].x & 0xFFFFu, lut);
                    d[q][1] = e2m1x2_to_i8x4(raw[q].x >> 16, lut);
                    d[q][2] = e2m1x2_to_i8x4(raw[q].y & 0xFFFFu, lut);
                    d[q][3] = e2m1x2_to_i8x4(raw[q].y >> 16, lut);
                }

                #pragma unroll
                for (int m = 0; m < MMAX; ++m) {
                    #pragma unroll
                    for (int q = 0; q < LANEB; ++q) {
                        int p = 0;
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            p = nvfp4_dot4(av[m][q * 4 + t], d[q][t], p);
                        }
                        const float sq = fp8_to_float(
                            static_cast<uint8_t>((sbraw >> (8 * q)) & 0xFFu));
                        acc[ci][m] = nvfp4_block_acc(acc[ci][m], p, asc[m][q], sq);
                    }
                }
            }
        }
        __syncthreads();
    }

    epi.init();
    #pragma unroll
    for (int ci = 0; ci < kColsPerWarp; ++ci) {
        const int c = warp + ci * kGemvWarps;
        if (c >= cols) continue;
        const int col = col_base + c;
        const float bias = epi.col_bias(col);
        // EpiTensorwise::row_scale ignores the row and returns the tensor alpha;
        // col_scale is 1.0f for this policy. Hoisted because OutT* may alias the
        // scale pointer, so loads inside the loop would be re-issued per element.
        const float rs = epi.row_scale(0);
        const float cs = epi.col_scale(0);
        // Cross-lane reduction: every lane holds a partial sum for the same output
        // element (lane L has blocks L*2, L*2+1 of the iteration). The shuffle must
        // run outside the lane guard, since __shfl_xor reads the partner lane's
        // register; all lanes end with the total and only lane 0 stores.
        float sum[MMAX];
        #pragma unroll
        for (int m = 0; m < MMAX; ++m) {
            if (m >= M) continue;
            sum[m] = wave_reduce_sum(acc[ci][m]);
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MMAX; ++m) {
                if (m >= M) continue;
                C[static_cast<int64_t>(m) * ldc + col] =
                    static_cast<OutT>(epi(m, col, sum[m], rs, cs, bias));
            }
        }
    }
}

// ===========================================================================
// Tiled VALU GEMM, for M above the GEMV's reach
// ===========================================================================
// BM x BN x BK, TM x TN per thread, THREADS threads, double buffered. Geometry
// matches gemm_int8_valu_kernel (gemm_gfx10.h); staging decodes packed nibbles
// to int8. BK is in elements and a multiple of 16.
template <typename OutT, int BM, int BN, int BK, int TM, int TN, int THREADS>
__global__ __launch_bounds__(THREADS) void nvfp4_gemm_valu_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ sa, const uint8_t* __restrict__ sb,
    OutT* __restrict__ C, int M, int N, int K, int a_blocks, int b_blocks, int ldc,
    EpiTensorwise epi) {

    constexpr int kChunks = BK / kNvfp4Block;  // NVFP4 blocks per staged row
    constexpr int kBuffers = 2;
    constexpr int kThreads = THREADS;
    static_assert(BK % kNvfp4Block == 0, "BK must be a whole number of NVFP4 blocks");
    static_assert((BM / TM) * (BN / TN) == kThreads,
                  "the thread tile must cover the block exactly");

    __shared__ __align__(16) uint16_t lut[kE2m1I8ByteLutSize];
    __shared__ __align__(16) int8_t A_buf[kBuffers][BM * BK];
    // Chunk-major, as gemm_int8_valu_kernel's B: avoids the bank conflict with no
    // padding term.
    __shared__ __align__(16) int8_t B_buf[kBuffers][kChunks * BN * kNvfp4Block];
    // Block scales for the staged tile, widened to float once during staging
    // (the A-side carries the 1/4).
    __shared__ __align__(16) float Asc[kBuffers][BM * kChunks];
    __shared__ __align__(16) float Bsc[kBuffers][BN * kChunks];

    static_assert(kBuffers * (BM * BK + kChunks * BN * kNvfp4Block) +
                          kBuffers * (BM + BN) * kChunks * (int)sizeof(float) <=
                      64 * 1024,
                  "LDS footprint exceeds 64 KiB and will spill to local");

    const int tid = static_cast<int>(threadIdx.x);
    // TX puts a whole warp inside one row group, making A-side LDS reads broadcasts.
    constexpr int TX = BN / TN;
    const int trow = tid / TX;
    const int tcol = tid % TX;
    const int orow = trow * TM;
    const int ocol = tcol * TN;

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int kbytes = K / 2;

    e2m1_init_i8_byte_lut(lut, tid, kThreads);
    // Required: this kernel decodes during staging and reads lut[] before any other
    // barrier (see nvfp4_gemv_valu_kernel).
    __syncthreads();

    float acc[TM][TN] = {};

    // Load one BK-deep slice of both operands, decoded, plus their block scales.
    // Out-of-range rows and the K tail stage as zero: the compute loop reads them
    // unconditionally, and 0 * NaN is NaN.
    auto load_tile = [&](int buf, int k0) {
        const int kb0 = k0 / kNvfp4Block;
        for (int i = tid; i < BM * kChunks; i += kThreads) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const int kb = kb0 + c;
            const bool live = (m0 + r < M) && (kb < a_blocks);
            uint2 raw = make_uint2(0u, 0u);
            if (live) {
                raw = *reinterpret_cast<const uint2*>(
                    A + static_cast<int64_t>(m0 + r) * kbytes + kb * 8);
            }
            uint32_t d[4];
            d[0] = e2m1x2_to_i8x4(raw.x & 0xFFFFu, lut);
            d[1] = e2m1x2_to_i8x4(raw.x >> 16, lut);
            d[2] = e2m1x2_to_i8x4(raw.y & 0xFFFFu, lut);
            d[3] = e2m1x2_to_i8x4(raw.y >> 16, lut);
            int8_t* dst = A_buf[buf] + r * BK + c * kNvfp4Block;
            *reinterpret_cast<uint4*>(dst) = make_uint4(d[0], d[1], d[2], d[3]);
            Asc[buf][r * kChunks + c] =
                live ? kNvfp4Double *
                            fp8_to_float(sa[nvfp4_scale_offset(m0 + r, kb, a_blocks)])
                      : 0.0f;
        }
        for (int i = tid; i < BN * kChunks; i += kThreads) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const int kb = kb0 + c;
            const bool live = (n0 + r < N) && (kb < b_blocks);
            uint2 raw = make_uint2(0u, 0u);
            if (live) {
                raw = *reinterpret_cast<const uint2*>(
                    B + static_cast<int64_t>(n0 + r) * kbytes + kb * 8);
            }
            uint32_t d[4];
            d[0] = e2m1x2_to_i8x4(raw.x & 0xFFFFu, lut);
            d[1] = e2m1x2_to_i8x4(raw.x >> 16, lut);
            d[2] = e2m1x2_to_i8x4(raw.y & 0xFFFFu, lut);
            d[3] = e2m1x2_to_i8x4(raw.y >> 16, lut);
            // Chunk-major: chunk c of row r at (c * BN + r).
            int8_t* dst = B_buf[buf] + (c * BN + r) * kNvfp4Block;
            *reinterpret_cast<uint4*>(dst) = make_uint4(d[0], d[1], d[2], d[3]);
            Bsc[buf][r * kChunks + c] =
                live ? fp8_to_float(sb[nvfp4_scale_offset(n0 + r, kb, b_blocks)]) : 0.0f;
        }
    };

    #pragma unroll 1
    for (int p = 0; p < kBuffers - 1; ++p) {
        if (p * BK < K) load_tile(p, p * BK);
    }
    __syncthreads();

    constexpr int kPrefetch = kBuffers - 1;
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int nb = 1 - buf;
        const int kp = k0 + kPrefetch * BK;
        // Issue the next slice's global reads before the current slice's math; the
        // barrier between them is what makes that safe.
        if (kp < K) load_tile(nb, kp);
        {
            // One 16-element block per step: four v_dot4, then the block scale is
            // applied to the accumulator once.
            #pragma unroll 1
            for (int c = 0; c < kChunks; ++c) {
                uint32_t av[TM][4];
                uint32_t bv[TN][4];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const uint4 v = *reinterpret_cast<const uint4*>(
                        A_buf[buf] + (orow + i) * BK + c * kNvfp4Block);
                    av[i][0] = v.x; av[i][1] = v.y; av[i][2] = v.z; av[i][3] = v.w;
                }
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const uint4 v = *reinterpret_cast<const uint4*>(
                        B_buf[buf] + (c * BN + ocol + j) * kNvfp4Block);
                    bv[j][0] = v.x; bv[j][1] = v.y; bv[j][2] = v.z; bv[j][3] = v.w;
                }
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float sa_sc = Asc[buf][(orow + i) * kChunks + c];
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        int p = 0;
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) p = nvfp4_dot4(av[i][t], bv[j][t], p);
                        acc[i][j] = nvfp4_block_acc(
                            acc[i][j], p, sa_sc, Bsc[buf][(ocol + j) * kChunks + c]);
                    }
                }
            }
        }
        __syncthreads();
        buf = nb;
    }

    epi.init();
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = m0 + orow + i;
        if (row >= M) continue;
        const float rs = epi.row_scale(row);
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 + ocol + j;
            if (col >= N) continue;
            C[static_cast<int64_t>(row) * ldc + col] = static_cast<OutT>(
                epi(row, col, acc[i][j], rs, epi.col_scale(col), epi.col_bias(col)));
        }
    }
}

#else  // !__GFX10__

// v_dot4_i32_i8 is gfx10-only, so other targets trap rather than return a wrong
// answer. The launcher reaches these behind comfy_is_gfx10(). Templated to avoid
// link collisions and launch_bounds must match the launcher's block size.
template <typename OutT, int MMAX, int COLS, int LANEB>
__global__ __launch_bounds__(kGemvThreads) void nvfp4_gemv_valu_kernel(
    const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, OutT*, int, int, int,
    int, int, int, EpiTensorwise) {
    __builtin_trap();
}

template <typename OutT, int BM, int BN, int BK, int TM, int TN, int THREADS>
__global__ __launch_bounds__(THREADS) void nvfp4_gemm_valu_kernel(
    const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, OutT*, int, int, int,
    int, int, int, EpiTensorwise) {
    __builtin_trap();
}

#endif  // __GFX10__

}  // namespace comfy::hip_backend
