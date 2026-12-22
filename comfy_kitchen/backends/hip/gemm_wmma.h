// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Tiled WMMA GEMM core, shared by the fp8, int8, int4 and fp16 paths and the fp16
// conv3d on both gfx11 and gfx12.
//
// Computes C[M, N] = epilogue(A[M, K] @ B[N, K]^T). The B operand is the weight
// in its natural (N, K) row-major form, matching torch linear. C is written with
// row stride ldc, so a caller splitting N into column chunks can point at a slice
// of a wider output; ldc == N for a whole GEMM.
//
// The tile loop is byte-addressed: LDS holds raw rows, and how many bytes of a
// row one MMA consumes (Mma::kStepBytes) and how a lane reads its fragment out of
// them (Mma::load) belong to the policy, which is where the two architectures
// differ. See mma.h.
//
// The K loop is software-pipelined: the next tile's global loads are issued into
// registers before the current tile's math.
#pragma once

#include <atomic>
#include <type_traits>

#include "device_arch.h"
#include "launchers.h"  // comfy_small_igpu
#include "mma.h"

namespace comfy::hip_backend {

// Default LDS row padding for a tile staged through TileStager. Policies may
// override it with Mma::kLdsPad (see mma.h).
constexpr int kLdsPad = 8;

// Staging for one ROWS x BKB byte tile. load() issues only the global reads, so
// the caller can place the tile's math between load() and store().
//
// kbytes is the source row length in bytes (K for 8-bit types, K/2 for int4) and
// is a multiple of 16, so a 16-byte chunk starting inside a row also ends inside
// it. Out-of-range rows and the K tail are zero-filled.
//
// PAD is the LDS row padding and must match the policy's fragment read
// (Mma::kLdsPad).
template <int ROWS, int BKB, int THREADS, int PAD = kLdsPad, bool COALESCED_STAGING = false>
struct TileStager {
    static constexpr int kChunksPerRow = BKB / 16;
    static constexpr int kChunks = ROWS * kChunksPerRow;
    static constexpr int kPerThread = kChunks / THREADS;
    static constexpr int kStride = BKB + PAD;
    // Both divisions truncate, and either remainder would leave part of the tile
    // unwritten in LDS for the math to then read as stale.
    static_assert(BKB % 16 == 0, "BKB must be a whole number of 16-byte chunks");
    static_assert(kChunks % THREADS == 0, "THREADS must divide the tile's 16-byte chunks");
    static_assert(PAD % 16 == 0 || PAD % 16 == 8,
                  "PAD must keep every chunk at least 8-byte aligned");

    uint4 regs[kPerThread];

    __forceinline__ __device__ void load(const uint8_t* __restrict__ src, int row0, int rows_total,
                                         int kbyte0, int kbytes) {
        const int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            // A thread-strided assignment makes every load instruction cover
            // consecutive 16-byte chunks across a wave. The thread-major
            // order stays the default; COALESCED_STAGING opts in.
            const int c = COALESCED_STAGING ? tid + i * THREADS
                                             : tid * kPerThread + i;
            const int grow = row0 + c / kChunksPerRow;
            const int gk = kbyte0 + (c % kChunksPerRow) * 16;

            regs[i] = (grow < rows_total && gk < kbytes)
                          ? *reinterpret_cast<const uint4*>(
                                src + static_cast<int64_t>(grow) * kbytes + gk)
                          : make_uint4(0, 0, 0, 0);
        }
    }

    // Load one physically contiguous [ROWS, BKB] activation tile. The caller
    // supplies A as [M_tile, K_tile, ROWS, BKB], so the wave-coalesced chunk
    // assignment becomes a dense global-memory span instead of touching four
    // K-strided rows per wave instruction.
    __forceinline__ __device__ void load_contiguous(
        const uint8_t* __restrict__ tile) {
        const int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int c = COALESCED_STAGING ? tid + i * THREADS
                                             : tid * kPerThread + i;
            const uint8_t* const p = tile + static_cast<int64_t>(c) * 16;
            regs[i] = *reinterpret_cast<const uint4*>(p);
        }
    }

    // Same, for an operand whose rows are gathered rather than stored contiguously:
    // Src::chunk(row, kbyte) returns those 16 bytes, and neither is out of range.
    template <typename Src>
    __forceinline__ __device__ void load(const Src& src, int row0, int rows_total, int kbyte0,
                                         int kbytes) {
        const int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int c = tid * kPerThread + i;
            const int grow = row0 + c / kChunksPerRow;
            const int gk = kbyte0 + (c % kChunksPerRow) * 16;

            regs[i] = (grow < rows_total && gk < kbytes) ? src.chunk(grow, gk)
                                                         : make_uint4(0, 0, 0, 0);
        }
    }

    __forceinline__ __device__ void store(uint8_t* __restrict__ lds) const {
        const int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int c = COALESCED_STAGING ? tid + i * THREADS
                                             : tid * kPerThread + i;
            uint8_t* dst = lds + (c / kChunksPerRow) * kStride + (c % kChunksPerRow) * 16;
            if constexpr (PAD % 16 == 0) {
                // Every row starts on a 16-byte boundary, so the whole 16-byte
                // chunk goes out in one store instead of two.
                *reinterpret_cast<uint4*>(dst) = regs[i];
            } else {
                // 8-byte stores: a PAD of 8 puts the row bases on a dword but not
                // a 16-byte boundary.
                *reinterpret_cast<uint2*>(dst) = make_uint2(regs[i].x, regs[i].y);
                *reinterpret_cast<uint2*>(dst + 8) = make_uint2(regs[i].z, regs[i].w);
            }
        }
    }
};

// A is the raw operand rows, or a TileStager source that gathers them. Only the
// pointer form carries __restrict__.
template <typename T>
struct GemmOperandA {
    using type = T;
};
template <>
struct GemmOperandA<const uint8_t*> {
    using type = const uint8_t* __restrict__;
};

// Epi is a functor: float operator()(int row, int col, float acc) const.
template <typename Mma, typename Epi, typename OutT,
          int BM, int BN, int BKB, int WARPS_M, int WARPS_N, int TM, int TN,
          typename ASrc = const uint8_t*,
          bool COALESCED_STAGING = false, bool TILED_A = false>
__global__ __launch_bounds__(WARPS_M* WARPS_N* kWave) void gemm_wmma_kernel(
    typename GemmOperandA<ASrc>::type A, const uint8_t* __restrict__ B, OutT* __restrict__ C,
    int M, int N, int kbytes, int ldc, Epi epi) {

    constexpr int kThreads = WARPS_M * WARPS_N * kWave;
    constexpr int kPad = Mma::kLdsPad;
    constexpr int kStride = BKB + kPad;
    constexpr int kStepBytes = Mma::kStepBytes;
    constexpr int kSteps = BKB / kStepBytes;

    // The fragment reads below index As by wm * (TM * 16) + i * 16 + row, which
    // reaches WARPS_M * TM * 16 - 1, and Bs likewise. The warp grid has to tile the
    // block exactly: a smaller product leaves part of the tile unread, a larger one
    // walks off the end of the LDS array.
    static_assert(BM == WARPS_M * TM * 16, "the M warp grid must tile BM exactly");
    static_assert(BN == WARPS_N * TN * 16, "the N warp grid must tile BN exactly");
    // A partial K-step would read past the tile's bytes in LDS.
    static_assert(BKB % kStepBytes == 0, "BKB must be a whole number of MMA K-steps");
    // A policy whose fragment is a whole 128-bit K-step declares a 16-byte pad
    // precisely so the read below is one ds_read_b128; that is only legal if
    // every row base is 16-byte aligned, which needs the stride to be too.
    static_assert(kPad % 16 != 0 || kStride % 16 == 0,
                  "a 16-byte LDS pad requires a 16-byte-aligned row stride");
    // The kernel computes its own stride and hands the pad to TileStager, which
    // computes one of its own. Nothing else ties the two together, and a drift
    // between them writes the tile at one stride and reads it at another.
    static_assert(TileStager<BM, BKB, kThreads, kPad>::kStride == kStride,
                  "the staging stride and the read stride must be the same");

    // Byte arrays, but every access is a uint2/v2i/v4i reinterpret at a multiple
    // of 8 from the base, so the base itself has to be at least 8-byte aligned.
    // uint8_t alone only promises 1.
    __shared__ __align__(16) uint8_t As[BM * kStride];
    __shared__ __align__(16) uint8_t Bs[BN * kStride];

    const int tid = threadIdx.x;
    const int lane = tid % kWave;
    const int warp = tid / kWave;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;

    // Grouped block ordering for L2 locality: consecutive blocks advance along M
    // within a group of kGroupM block-rows, so concurrently resident blocks share
    // the same B columns.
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

    typename Mma::Acc acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = Mma::zero();

    const int row = frag_row(lane);

    TileStager<BM, BKB, kThreads, kPad, COALESCED_STAGING> sa;
    TileStager<BN, BKB, kThreads, kPad, COALESCED_STAGING> sb;

    if constexpr (TILED_A) {
        const int64_t tile = static_cast<int64_t>(bm) * (kbytes / BKB);
        sa.load_contiguous(A + tile * BM * BKB);
    } else {
        sa.load(A, m0, M, 0, kbytes);
    }
    sb.load(B, n0, N, 0, kbytes);
    sa.store(As);
    sb.store(Bs);
    __syncthreads();

    for (int kb0 = 0; kb0 < kbytes; kb0 += BKB) {
        const int knext = kb0 + BKB;
        const bool has_next = knext < kbytes;

        // Prefetch the next tile's global reads ahead of the current tile's math.
        if (has_next) {
            if constexpr (TILED_A) {
                const int64_t tile =
                    static_cast<int64_t>(bm) * (kbytes / BKB) + knext / BKB;
                sa.load_contiguous(A + tile * BM * BKB);
            } else {
                sa.load(A, m0, M, knext, kbytes);
            }
            sb.load(B, n0, N, knext, kbytes);
        }

        // Register-level pipeline over K-steps: the LDS reads for step kk+1 are
        // issued before the MMAs of step kk.
        typename Mma::Frag af[2][TM];
        typename Mma::Frag bf[2][TN];

        #pragma unroll
        for (int i = 0; i < TM; ++i)
            af[0][i] = Mma::load(As, wm * (TM * 16) + i * 16 + row, 0, kStride, lane);
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            bf[0][j] = Mma::load(Bs, wn * (TN * 16) + j * 16 + row, 0, kStride, lane);

        #pragma unroll
        for (int kk = 0; kk < kSteps; ++kk) {
            const int cur = kk & 1;
            const int nxt = cur ^ 1;

            if (kk + 1 < kSteps) {
                const int kbyte = (kk + 1) * kStepBytes;
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    af[nxt][i] =
                        Mma::load(As, wm * (TM * 16) + i * 16 + row, kbyte, kStride, lane);
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    bf[nxt][j] =
                        Mma::load(Bs, wn * (TN * 16) + j * 16 + row, kbyte, kStride, lane);
            }

            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = Mma::mma(af[cur][i], bf[cur][j], acc[i][j]);
        }

        if (has_next) {
            __syncthreads();  // all warps have finished reading the current tile
            sa.store(As);
            sb.store(Bs);
            __syncthreads();
        }
    }

    epi.init();

    // Row-major writeback: the TN column tiles of one accumulator row cover
    // TN*16 consecutive columns, keeping the stores of an iteration contiguous.
    const int col_lane = acc_col(lane);
    if constexpr (Mma::kHoistEpi) {
        // int8: hoist the per-row and per-column operands. The stores
        // go through OutT*, so without this the compiler must assume they alias
        // the scale / bias pointers and re-issues every load per element.
        float col_scale[TN], col_bias_v[TN];
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
            col_scale[j] = (col < N) ? epi.col_scale(col) : 0.0f;
            col_bias_v[j] = (col < N) ? epi.col_bias(col) : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);
                if (r >= M) continue;
                const float rs = epi.row_scale(r);
                OutT* crow = C + static_cast<int64_t>(r) * ldc;
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
                    if (col >= N) continue;
                    crow[col] = static_cast<OutT>(epi(r, col, Mma::get(acc[i][j], e), rs,
                                                     col_scale[j], col_bias_v[j]));
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);
                if (r >= M) continue;
                OutT* crow = C + static_cast<int64_t>(r) * ldc;
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
                    if (col >= N) continue;
                    crow[col] = static_cast<OutT>(epi(r, col, Mma::get(acc[i][j], e)));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tile selection, shared by the fp8 and int8 launchers.
// ---------------------------------------------------------------------------

// Launcher-known policy facts used by the tile heuristic. These cannot be read
// from Mma in host code because the host pass compiles the no-WMMA stub.
//   kstep32: 16-bit operands, so a K-step consumes 32 bytes.
//   frag128: the fragment read is a whole 128-bit K-step (gfx11 int8).
struct GemmPolicy {
    bool kstep32 = false;
    bool frag128 = false;
};

// hipDeviceAttributeMultiprocessorCount reports WGPs on RDNA, not CUs, and a
// workgroup schedules onto a WGP, so WGPs are the unit the grid-coverage test
// needs. Cached per ordinal to keep the query off the launch path; the fallback
// only mis-sizes that test, never a result.
inline int device_wgp_count() {
    constexpr int kMaxDevices = 16;
    // A GEMM can be launched from several host threads at once. Racing threads
    // write the same value and nothing is published through the cache, so relaxed.
    static std::atomic<int> cache[kMaxDevices] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDevices) return 16;
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        if (hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
            n <= 0) {
            n = 16;
        }
        cache[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

// Workgroups of Kernel at kThreads resident on one WGP, limited by its VGPR and
// LDS use. Cached per ordinal like device_wgp_count; the fallback of two keeps
// the default schedules.
template <auto Kernel, int kThreads>
inline int resident_blocks() {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDevices) return 2;
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &n, reinterpret_cast<const void*>(Kernel), kThreads, 0) != hipSuccess ||
            n <= 0) {
            n = 2;
        }
        cache[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

// Pick and launch a tile for C[M, N] = A[M, K] @ B[N, K]^T, selecting on grid
// coverage, K depth and warp grid. 128x128 has the best arithmetic intensity but
// wastes the device when it yields fewer blocks than there are WGPs; BKB=128
// halves the LDS round trips per K element once K amortizes the coarser tail.
// The thresholds are tuned on RDNA4 and govern tile choice only, never
// correctness. kbytes is bytes of K, equal to K only for the 8-bit policies, so
// an int4 caller passing K/2 fires at twice the K these read as.
template <typename Mma, typename Epi, typename OutT, typename ASrc = const uint8_t*>
void launch_gemm_wmma(ASrc A, const uint8_t* B, OutT* C, int M, int N, int kbytes,
                      int ldc, Epi epi, hipStream_t stream, GemmPolicy policy = {}) {
    const int wgps = device_wgp_count();
    const int blocks_128 = ((M + 127) / 128) * ((N + 127) / 128);

    // Zero padding the block count cannot see. At M <= 64 the 128-row tile is at
    // least half empty, and the finer 64x64 grid recovers the wasted MMAs.
    // On the small iGPU also switch when 64x64 saves enough padded area.
    bool padding_waste = false;
    if (comfy_small_igpu()) {
        const int64_t padded64 = static_cast<int64_t>((M + 63) / 64) * 64 *
                                 ((N + 63) / 64) * 64;
        const int64_t padded128 = static_cast<int64_t>((M + 127) / 128) * 128 *
                                  ((N + 127) / 128) * 128;
        padding_waste = padded64 * 115 < padded128 * 100;
    }
    const bool skinny = (M <= 64 || N <= 64) || padding_waste;

    // Small-iGPU tile schedule. Other architectures keep the upstream path.
    if (!skinny && comfy_small_igpu()) {
        if (policy.kstep32 && kbytes >= 2048) {
            if (kbytes <= 4096) {
                constexpr int BM = 64, BN = 64, BKB = 128;
                dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 2, 2, 2, 2, ASrc>
                    <<<grid, 128, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
            } else {
                constexpr int BM = 128, BN = 128, BKB = 128;
                dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 4, 2, 2, ASrc>
                    <<<grid, 512, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
            }
        } else if (kbytes >= 4096) {
            if (policy.frag128) {
                constexpr int BM = 128, BN = 128, BKB = 128;
                dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 2, 2, 4, 4, ASrc>
                    <<<grid, 128, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
            } else {
                constexpr int BM = 128, BN = 128, BKB = 128;
                dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 4, 2, 2, ASrc>
                    <<<grid, 512, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
            }
        } else if (blocks_128 >= wgps) {
            constexpr int BM = 128, BN = 128, BKB = 64;
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 4, 2, 2, ASrc>
                <<<grid, 512, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
        } else {
            constexpr int BM = 64, BN = 64, BKB = 64;
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 2, 2, 2, 2, ASrc>
                <<<grid, 128, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
        }
    } else if (!skinny && blocks_128 >= wgps) {
        if (kbytes >= 4096) {
            constexpr int BM = 128, BN = 128, BKB = 128;
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            // With few blocks per WGP there is nothing to interleave across, so
            // the 16-wave grid hides latency within a block instead. The same
            // holds when the 8-wave kernel fits only once per WGP (gfx1170).
            constexpr auto kEightWave =
                gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 2, 2, 4, ASrc>;
            if (blocks_128 <= 4 * wgps ||
                (use_nonduplicated_wmma_schedule() &&
                 resident_blocks<kEightWave, 256>() < 2)) {
                gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 4, 2, 2, ASrc>
                    <<<grid, 512, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
            } else {
                gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 2, 2, 4, ASrc>
                    <<<grid, 256, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
            }
        } else {
            constexpr int BM = 128, BN = 128, BKB = 64;
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 2, 2, 4, ASrc>
                <<<grid, 256, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
        }
    } else if (kbytes >= 2048) {
        constexpr int BM = 64, BN = 64, BKB = 128;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 2, 2, 2, 2, ASrc>
            <<<grid, 128, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
    } else {
        constexpr int BM = 64, BN = 64, BKB = 64;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 2, 2, 2, 2, ASrc>
            <<<grid, 128, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
    }
}

}  // namespace comfy::hip_backend
