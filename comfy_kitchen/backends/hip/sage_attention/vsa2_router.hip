// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// VSA2 router (backends/eager/vsa2_attn.py, router_scores): Q and K mean-pooled
// over 2 x 2 x 2 windows (16 per 4 x 4 x 8 tile), each query window's softmax
// over every key window, pooled to tile pairs without storing the window scores.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_common.h"

namespace comfy::hip_backend::sol {
namespace {

constexpr int HD = kHeadDim;
constexpr int G = 16;      // windows per tile
constexpr int ROWS = 128;  // rows per tile
constexpr int CH = HD / 8; // 16-byte chunks per row
constexpr int kMeanThreads = 256;

// One block per (tile, batch item, q or k); thread (head, chunk) walks the tile's
// rows window by window. Means go out in fp16 (bf16 rounding flips real tile
// pairs away from the top-k threshold), saturated to its range.
__forceinline__ __device__ _Float16 to_h_sat(float x) {
    return static_cast<_Float16>(fminf(fmaxf(x, -65504.f), 65504.f));
}

template <typename T>
__global__ __launch_bounds__(kMeanThreads) void vsa2_window_means_kernel(
    const T* __restrict__ q, const T* __restrict__ k,
    const int32_t* __restrict__ rows,   // [prefix_rows + N_v * 128] input row at each layout row, -1 for padding
    const int16_t* __restrict__ order,  // [N_v, 128] tile rows sorted by window, padding last
    const int16_t* __restrict__ start,  // [N_v, 17] each window's first entry in order
    _Float16* __restrict__ out,         // [2, B*H, N_v*16, 128]: q means, then k means
    int rows_per_item, int H, int prefix_rows, int NV) {
    __shared__ int32_t sRow[ROWS];  // input rows of the tile, by window
    __shared__ int16_t sStart[G + 1];
    const int n = blockIdx.x, b = blockIdx.y, which = blockIdx.z;
    const T* x = which ? k : q;
    if (threadIdx.x < ROWS)
        sRow[threadIdx.x] = rows[prefix_rows + n * ROWS + order[n * ROWS + threadIdx.x]];
    if (threadIdx.x <= G) sStart[threadIdx.x] = start[n * (G + 1) + threadIdx.x];
    __syncthreads();
    const int64_t row0 = static_cast<int64_t>(b) * rows_per_item;
    for (int idx = threadIdx.x; idx < H * CH; idx += kMeanThreads) {
        const int h = idx / CH, c = idx % CH;
        _Float16* dst =
            out + (((static_cast<int64_t>(which) * gridDim.y + b) * H + h) * NV + n) * G * HD + c * 8;
        for (int w = 0; w < G; ++w) {
            float acc[8] = {};
            const int s0 = sStart[w], s1 = sStart[w + 1];
            for (int p = s0; p < s1; ++p) {
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(x + ((row0 + sRow[p]) * H + h) * HD + c * 8);
                const T* e = reinterpret_cast<const T*>(&raw);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += static_cast<float>(e[i]);
            }
            const float inv = s1 > s0 ? 1.0f / static_cast<float>(s1 - s0) : 0.0f;
            __attribute__((aligned(16))) _Float16 o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = to_h_sat(acc[i] * inv);
            *reinterpret_cast<uint4*>(dst + w * HD) = *reinterpret_cast<const uint4*>(o);
        }
    }
}

constexpr int RW = 8;  // waves per block, one query tile (16 windows = one WMMA M tile) each
constexpr int KT = 4;  // key tiles per staged buffer
constexpr int kRouterThreads = RW * kWave;
constexpr int kLdK = HD + 8;  // fp16 elements: rows stay 16-byte aligned, banks staggered

// grid (ceil(N_v / RW), B*H). The key windows stream through LDS twice. Sweep 1:
// each lane keeps a running max and sum for its accumulator rows over its own
// key columns, merged across the half-wave once at the end. Sweep 2 adds
// exp(s - lse) of the live query windows per key tile. Scores are in the log2
// domain. Accumulator element e is query window acc_row(lane, e) against key
// window lane % 16.
__global__ __launch_bounds__(kRouterThreads) void vsa2_router_kernel(
    const _Float16* __restrict__ qw, const _Float16* __restrict__ kw,  // [B*H, N_v*16, 128]
    const int32_t* __restrict__ live,  // [N_v] bit j: window j of the tile holds a token
    float* __restrict__ scores,        // [B*H, N_v, N_v]
    int NV, float scale_log2) {
    __shared__ __attribute__((aligned(16))) _Float16 sK[KT * G * kLdK];
    const int tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;
    const int col = lane % 16;
    const int bh = blockIdx.y, a = blockIdx.x * RW + wave;
    const bool active = a < NV;
    const int64_t NW = static_cast<int64_t>(NV) * G;
    const _Float16* kbase = kw + bh * NW * HD;

    typename MmaF16::Frag qa[HD / 16];
    uint32_t qlive = 0;  // bit e: accumulator row e is a live query window
    if (active) {
        const _Float16* qrow = qw + (bh * NW + static_cast<int64_t>(a) * G + col) * HD;
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) qa[kk] = load_frag_16bit<MmaF16>(qrow + kk * 16, lane);
        const int m = live[a];
#pragma unroll
        for (int e = 0; e < 8; ++e) qlive |= static_cast<uint32_t>((m >> acc_row(lane, e)) & 1) << e;
    } else {
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) qa[kk] = typename MmaF16::Frag{};
    }

    float M[8], L[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        M[e] = kNeg;   // finite under -ffast-math; exp2f(kNeg - m) is 0
        L[e] = 0.f;
    }
    float mine = 0.f;  // this lane's key tile of the current 32 (sweep 2)
    const int NS = (NV + KT - 1) / KT;  // staged buffers per sweep
    for (int it = 0; it < 2 * NS; ++it) {
        const int64_t r0 = static_cast<int64_t>(it % NS) * KT * G;
        __syncthreads();
        for (int idx = tid; idx < KT * G * CH; idx += kRouterThreads) {
            const int r = idx / CH, c = idx % CH;
            if (r0 + r < NW)
                *reinterpret_cast<uint4*>(sK + r * kLdK + c * 8) =
                    *reinterpret_cast<const uint4*>(kbase + (r0 + r) * HD + c * 8);
        }
        __syncthreads();
        if (it == NS) {  // merge the column partials, then the log-sum-exp of each query window
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const float mo = __shfl_xor(M[e], o, kWave), lo = __shfl_xor(L[e], o, kWave);
                    const float mn = fmaxf(M[e], mo);
                    L[e] = L[e] * exp2f(M[e] - mn) + lo * exp2f(mo - mn);
                    M[e] = mn;
                }
                M[e] += log2f(fmaxf(L[e], 1e-30f));
            }
        }
        if (!active) continue;
        const bool pool = it >= NS;
        for (int j = 0; j < KT; ++j) {
            const int t = (it % NS) * KT + j;
            if (t >= NV) break;
            typename MmaF16::Acc acc = MmaF16::zero();
            const _Float16* krow = sK + (j * G + col) * kLdK;
#pragma unroll
            for (int kk = 0; kk < HD / 16; ++kk)
                acc = MmaF16::mma(qa[kk], load_frag_16bit<MmaF16>(krow + kk * 16, lane), acc);
            const bool klive = (live[t] >> col) & 1;
            if (!pool) {
                if (klive) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float s = acc[e] * scale_log2;
                        if (s > M[e]) {
                            L[e] = L[e] * exp2f(M[e] - s) + 1.f;
                            M[e] = s;
                        } else {
                            L[e] += exp2f(s - M[e]);
                        }
                    }
                }
            } else {
                float p = 0.f;
                if (klive) {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if ((qlive >> e) & 1) p += exp2f(acc[e] * scale_log2 - M[e]);
                }
                p = wave_reduce_sum(p);
                if (lane == (t & 31)) mine = p;
                if ((t & 31) == 31 || t == NV - 1) {
                    const int base = t & ~31;
                    if (base + lane <= t)
                        scores[(static_cast<int64_t>(bh) * NV + a) * NV + base + lane] =
                            mine * (1.0f / (G * G));
                }
            }
        }
    }
}

void check_launch(const char* who) {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        throw std::runtime_error(std::string(who) + ": kernel launch failed: " +
                                 hipGetErrorString(err));
}

}  // namespace
}  // namespace comfy::hip_backend::sol

using namespace comfy::hip_backend::sol;

// q, k: (B, T, H, 128) contiguous, read through rows. means: [2, B*H, N_v*16, 128] fp16 scratch.
extern "C" void launch_vsa2_router(const void* q, const void* k, const void* rows, const void* order,
                                   const void* start, const void* live, void* means, void* scores,
                                   int B, int T, int H, int prefix_rows, int NV, float scale_log2,
                                   int elem, hipStream_t stream) {
    const dim3 mgrid(NV, B, 2);
    auto* mean = static_cast<_Float16*>(means);
    if (elem == kSolFp16)
        vsa2_window_means_kernel<_Float16><<<mgrid, kMeanThreads, 0, stream>>>(
            static_cast<const _Float16*>(q), static_cast<const _Float16*>(k),
            static_cast<const int32_t*>(rows), static_cast<const int16_t*>(order),
            static_cast<const int16_t*>(start), mean, T, H, prefix_rows, NV);
    else
        vsa2_window_means_kernel<__bf16><<<mgrid, kMeanThreads, 0, stream>>>(
            static_cast<const __bf16*>(q), static_cast<const __bf16*>(k),
            static_cast<const int32_t*>(rows), static_cast<const int16_t*>(order),
            static_cast<const int16_t*>(start), mean, T, H, prefix_rows, NV);
    check_launch("vsa2_router (window means)");
    const dim3 rgrid((NV + RW - 1) / RW, B * H);
    vsa2_router_kernel<<<rgrid, kRouterThreads, 0, stream>>>(
        mean, mean + static_cast<int64_t>(B) * H * NV * G * HD, static_cast<const int32_t*>(live),
        static_cast<float*>(scores), NV, scale_log2);
    check_launch("vsa2_router");
}
