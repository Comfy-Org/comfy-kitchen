/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// VSA2 router (backends/eager/vsa2_attn.py, router_scores): Q and K mean-pooled
// over 2 x 2 x 2 windows (16 per 4 x 4 x 8 tile), each query window's softmax
// over every key window, pooled to tile pairs without storing the window scores.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_layout.cuh"

namespace {
using namespace sol;

constexpr int HD = HEAD_DIM;
constexpr int G = 16;           // windows per tile
constexpr int ROWS = 128;       // rows per tile
constexpr int CH = HD / 8;      // 16-byte chunks per row
constexpr int MEAN_THREADS = 256;

// One CTA per (tile, batch item, q or k); thread (head, chunk) walks the tile's
// rows window by window. Means go out in fp16 (bf16 rounding flips real tile
// pairs away from the top-k threshold), saturated to its range.

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    lo = fminf(fmaxf(lo, -65504.f), 65504.f);
    hi = fminf(fmaxf(hi, -65504.f), 65504.f);
    __half2 p = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&p);
}
template <typename T>
__global__ void __launch_bounds__(MEAN_THREADS) vsa2_window_means_kernel(
    const T* __restrict__ q, const T* __restrict__ k,
    const int32_t* __restrict__ rows,    // [prefix_rows + N_v * 128] input row at each layout row, -1 for padding
    const int16_t* __restrict__ order,   // [N_v, 128] tile rows sorted by window, padding last
    const int16_t* __restrict__ start,   // [N_v, 17] each window's first entry in order
    __half* __restrict__ out,            // [2, B*H, N_v*16, 128]: q means, then k means
    int rows_per_item, int H, int prefix_rows, int NV) {
    __shared__ int32_t sRow[ROWS];       // input rows of the tile, by window
    __shared__ int16_t sStart[G + 1];
    const int n = blockIdx.x, b = blockIdx.y, which = blockIdx.z;
    const T* x = which ? k : q;
    if (threadIdx.x < ROWS)
        sRow[threadIdx.x] = rows[prefix_rows + n * ROWS + order[n * ROWS + threadIdx.x]];
    if (threadIdx.x <= G) sStart[threadIdx.x] = start[n * (G + 1) + threadIdx.x];
    __syncthreads();
    const int64_t row0 = (int64_t)b * rows_per_item;
    for (int idx = threadIdx.x; idx < H * CH; idx += MEAN_THREADS) {
        const int h = idx / CH, c = idx % CH;
        __half* dst = out + ((((int64_t)which * gridDim.y + b) * H + h) * NV + n) * G * HD + c * 8;
        for (int w = 0; w < G; ++w) {
            float acc[8] = {};
            const int s0 = sStart[w], s1 = sStart[w + 1];
            for (int p = s0; p < s1; ++p) {
                const uint4 raw = *reinterpret_cast<const uint4*>(x + ((row0 + sRow[p]) * H + h) * HD + c * 8);
                const T* e = reinterpret_cast<const T*>(&raw);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += to_f32(e[i]);
            }
            const float inv = s1 > s0 ? 1.0f / (float)(s1 - s0) : 0.0f;
            uint4 o;
            o.x = pack_h2(acc[0] * inv, acc[1] * inv);
            o.y = pack_h2(acc[2] * inv, acc[3] * inv);
            o.z = pack_h2(acc[4] * inv, acc[5] * inv);
            o.w = pack_h2(acc[6] * inv, acc[7] * inv);
            *reinterpret_cast<uint4*>(dst + w * HD) = o;
        }
    }
}

constexpr int RW = 8;                 // warps per CTA, one query tile (16 windows = one m16 tile) each
constexpr int KT = 4;                 // key tiles per staged buffer
constexpr int RTHREADS = RW * 32;

__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
#if SOL_SUPPORTED_ARCH
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
#endif
}

__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, const uint32_t* b) {
#if SOL_SM80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#elif __CUDA_ARCH__ == 750
    comfy::turing::mma_f16(d, a, b);
#endif
}

// grid (ceil(N_v / RW), B*H). The key windows stream through shared memory twice
// (16-byte chunk c of row r stored at c ^ (r & 7)): sweep 1 keeps each query
// window's running max and sum, sweep 2 adds exp(s - lse) of the live query
// windows per key tile. Scores are in the log2 domain.
__global__ void __launch_bounds__(RTHREADS) vsa2_router_kernel(
    const __half* __restrict__ qw, const __half* __restrict__ kw,   // [B*H, N_v*16, 128]
    const int32_t* __restrict__ live,   // [N_v] bit j: window j of the tile holds a token
    float* __restrict__ scores,         // [B*H, N_v, N_v]
    int NV, float scale_log2) {
#if SOL_SUPPORTED_ARCH
    __shared__ __align__(16) __half sK[2][KT * G * HD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int bh = blockIdx.y, a = blockIdx.x * RW + warp;
    const bool active = a < NV;
    const int64_t NW = (int64_t)NV * G;
    const __half* kbase = kw + bh * NW * HD;

    // A fragments of the query tile's 16 windows: rows g and g + 8, columns 2qd (+8) of each k16 step
    uint32_t qa[HD / 16][4] = {};
    bool qlive[2] = {false, false};
    if (active) {
        const __half* r0 = qw + (bh * NW + a * G + g) * HD + qd * 2;
        const __half* r1 = r0 + 8 * HD;
        #pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
            qa[kk][0] = *reinterpret_cast<const uint32_t*>(r0 + kk * 16);
            qa[kk][1] = *reinterpret_cast<const uint32_t*>(r1 + kk * 16);
            qa[kk][2] = *reinterpret_cast<const uint32_t*>(r0 + kk * 16 + 8);
            qa[kk][3] = *reinterpret_cast<const uint32_t*>(r1 + kk * 16 + 8);
        }
        const int m = live[a];
        qlive[0] = (m >> g) & 1;
        qlive[1] = (m >> (g + 8)) & 1;
    }

    const int NS = (NV + KT - 1) / KT;   // staged buffers per sweep
    auto stage = [&](int it, int buf) {
        const int64_t r0 = (int64_t)(it % NS) * KT * G;
        for (int idx = tid; idx < KT * G * CH; idx += RTHREADS) {
            const int r = idx / CH, c = idx % CH;
            if (r0 + r < NW)
                cp_async16(&sK[buf][r * HD + ((c ^ (r & 7)) << 3)], kbase + (r0 + r) * HD + c * 8);
        }
        cp_commit();
    };

    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.f, 0.f};
    float mine = 0.f;   // this lane's key tile of the current 32 (sweep 2)
    stage(0, 0);
    for (int it = 0; it < 2 * NS; ++it) {
        if (it + 1 < 2 * NS) {
            stage(it + 1, (it + 1) & 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        if (it == NS) {   // log-sum-exp of each query window
            M[0] += log2f(L[0]);
            M[1] += log2f(L[1]);
        }
        if (active) {
            const bool pool = it >= NS;
            const __half* sb = sK[it & 1];
            for (int j = 0; j < KT; ++j) {
                const int t = (it % NS) * KT + j;
                if (t >= NV) break;
                float acc[2][4] = {};
                #pragma unroll
                for (int kk = 0; kk < HD / 16; ++kk) {
                    // x4: rows 0-7 / 8-15 of the key tile, k-chunks 2kk / 2kk + 1 -> B fragments of both n8 halves
                    const int r = j * G + (lane & 7) + ((lane >> 4) << 3);
                    const int c = 2 * kk + ((lane >> 3) & 1);
                    uint32_t bf[4];
                    ldsm_x4(bf, sb + r * HD + ((c ^ (r & 7)) << 3));
                    mma_f16(acc[0], qa[kk], bf);
                    mma_f16(acc[1], qa[kk], bf + 2);
                }
                const int km = __ldg(live + t);
                float s[2][4];
                #pragma unroll
                for (int rr = 0; rr < 2; ++rr)
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int nt = e >> 1, cc = e & 1;
                        s[rr][e] = (km >> (nt * 8 + qd * 2 + cc)) & 1 ? acc[nt][rr * 2 + cc] * scale_log2 : -INFINITY;
                    }
                if (!pool) {
                    #pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        float mx = fmaxf(fmaxf(s[rr][0], s[rr][1]), fmaxf(s[rr][2], s[rr][3]));
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                        const float mn = fmaxf(M[rr], mx);
                        const float base = mn == -INFINITY ? 0.f : mn;   // no live key window yet
                        float sum = exp2f(s[rr][0] - base) + exp2f(s[rr][1] - base)
                                  + exp2f(s[rr][2] - base) + exp2f(s[rr][3] - base);
                        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                        L[rr] = L[rr] * exp2f(M[rr] - base) + sum;
                        M[rr] = mn;
                    }
                } else {
                    float p = 0.f;
                    #pragma unroll
                    for (int rr = 0; rr < 2; ++rr)
                        if (qlive[rr])
                            p += exp2f(s[rr][0] - M[rr]) + exp2f(s[rr][1] - M[rr])
                               + exp2f(s[rr][2] - M[rr]) + exp2f(s[rr][3] - M[rr]);
                    #pragma unroll
                    for (int o = 1; o < 32; o <<= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
                    if (lane == (t & 31)) mine = p;
                    if ((t & 31) == 31 || t == NV - 1) {
                        const int base = t & ~31;
                        if (base + lane <= t)
                            scores[((int64_t)bh * NV + a) * NV + base + lane] = mine * (1.0f / (G * G));
                    }
                }
            }
        }
        __syncthreads();
    }
#endif
}

void check_launch(const char* who) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(who) + ": kernel launch failed: " + cudaGetErrorString(err));
}

}  // namespace

// q, k: (B, T, H, 128) contiguous, read through rows. means: [2, B*H, N_v*16, 128] fp16 scratch.
extern "C" void launch_vsa2_router(
    const void* q, const void* k, const void* rows, const void* order, const void* start, const void* live,
    void* means, void* scores, int B, int T, int H, int prefix_rows, int NV, float scale_log2,
    int elem, cudaStream_t stream)
{
    const dim3 mgrid(NV, B, 2);
    auto* mean = (__half*)means;
    if (elem == SOL_FP16)
        vsa2_window_means_kernel<__half><<<mgrid, MEAN_THREADS, 0, stream>>>(
            (const __half*)q, (const __half*)k, (const int32_t*)rows, (const int16_t*)order,
            (const int16_t*)start, mean, T, H, prefix_rows, NV);
    else
        vsa2_window_means_kernel<__nv_bfloat16><<<mgrid, MEAN_THREADS, 0, stream>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const int32_t*)rows, (const int16_t*)order,
            (const int16_t*)start, mean, T, H, prefix_rows, NV);
    check_launch("vsa2_router (window means)");
    const dim3 rgrid((NV + RW - 1) / RW, B * H);
    vsa2_router_kernel<<<rgrid, RTHREADS, 0, stream>>>(
        mean, mean + (int64_t)B * H * NV * G * HD, (const int32_t*)live, (float*)scores, NV, scale_log2);
    check_launch("vsa2_router");
}
