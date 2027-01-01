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
// V quantize + transpose: the exact kernel's PV B operand needs consecutive
// KEYS per channel, so V is stored [B*H][block][D][64] int8 (sol::vt_at) via
// shared memory, with sol::perm_d applied to the key axis per 64-block (on the
// phase-1 smem row index, which keeps phase 2 a plain word copy).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "sol_layout.cuh"

namespace {
using namespace sol;

constexpr int HD = HEAD_DIM;
constexpr int NTHREADS = 256;
constexpr int TOKENS = HD > 128 ? 128 : 256;   // per CTA: their rows must fit the static smem
constexpr int LDS_PAD = HD + 16;   // must be a multiple of 16: phase 1 writes uint4

template <int TT, typename E>
__global__ void vquant_transpose(const E* __restrict__ v,
                                 const float* __restrict__ vsc,
                                 int8_t* __restrict__ vT, int8_t* __restrict__ vRow,
                                 int T, int Tp, int H,
                                 int64_t sb, int64_t st, int64_t sh,
                                 const int32_t* __restrict__ ord) {   // [B*H, T] row order, or null
    __shared__ __align__(16) int8_t sV[TT * LDS_PAD];
    __shared__ float s_inv_vsc[HD];
    const int bh = blockIdx.y, head = bh % H, batch = bh / H;
    const int t0 = blockIdx.x * TT;

    for (int d = threadIdx.x; d < HD; d += NTHREADS)
        s_inv_vsc[d] = 1.f / vsc[(size_t)bh * HD + d];
    __syncthreads();

    // phase 1: coalesced read (D contiguous) -> smem rows
    const bool row_aligned =
        ((reinterpret_cast<uintptr_t>(v) % 16) == 0) &&
        ((sb * (int64_t)sizeof(E)) % 16 == 0) &&
        ((st * (int64_t)sizeof(E)) % 16 == 0) &&
        ((sh * (int64_t)sizeof(E)) % 16 == 0);
    for (int idx = threadIdx.x; idx < TT * (HD / 16); idx += NTHREADS) {
        const int t = idx / (HD / 16), c16 = (idx % (HD / 16)) * 16;
        __align__(16) int8_t out[16];
        const int64_t row = t0 + t >= T ? -1 : ord ? ord[(size_t)bh * T + t0 + t] : t0 + t;
        if (row >= 0) {   // -1: past the end or an empty slot of the order
            const E* src = v + batch * sb + row * st + head * sh + c16;
            if (row_aligned) {
                if constexpr (sizeof(E) == 2) {
                    const uint4 r0 = *reinterpret_cast<const uint4*>(src);
                    const uint4 r1 = *reinterpret_cast<const uint4*>(src + 8);
                    const E* e0 = reinterpret_cast<const E*>(&r0);
                    const E* e1 = reinterpret_cast<const E*>(&r1);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        out[j] = q8(to_f32(e0[j]), s_inv_vsc[c16 + j]);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        out[8 + j] = q8(to_f32(e1[j]), s_inv_vsc[c16 + 8 + j]);
                } else {
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float4 rf = *reinterpret_cast<const float4*>(src + g * 4);
                        const float vals[4] = {rf.x, rf.y, rf.z, rf.w};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            out[g * 4 + j] = q8(vals[j], s_inv_vsc[c16 + g * 4 + j]);
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    out[j] = q8(to_f32(src[j]), s_inv_vsc[c16 + j]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) out[j] = 0;
        }
        if (vRow && t0 + t < Tp)   // row-major copy for the gathered token tiles (token routing)
            *reinterpret_cast<uint4*>(vRow + ((int64_t)bh * Tp + t0 + t) * HD + c16) = *reinterpret_cast<uint4*>(out);
        // perm_d on the key axis, per 64-block
        const int tp = (t / 64) * 64 + perm_d(t % 64);
        *reinterpret_cast<uint4*>(sV + tp * LDS_PAD + c16) = *reinterpret_cast<uint4*>(out);
    }
    __syncthreads();

    // phase 2: 4x4 byte register transposes -> each channel's 4 keys as one word of its block's tile
    int8_t* dst0 = vT + (int64_t)bh * HD * Tp;
    for (int idx = threadIdx.x; idx < (HD / 4) * (TT / 4); idx += NTHREADS) {
        const int cg = idx / (TT / 4), tg = (idx % (TT / 4)) * 4;
        if (t0 + tg >= Tp) continue;
        uint32_t r[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            r[j] = *reinterpret_cast<const uint32_t*>(sV + (tg + j) * LDS_PAD + cg * 4);
        // r[j] = channels 4cg..+3 of token tg+j  ->  w[i] = channel 4cg+i over tokens tg..+3
        uint32_t w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = (uint32_t)((r[0] >> (i * 8)) & 0xffu)
                 | (uint32_t)(((r[1] >> (i * 8)) & 0xffu) << 8)
                 | (uint32_t)(((r[2] >> (i * 8)) & 0xffu) << 16)
                 | (uint32_t)(((r[3] >> (i * 8)) & 0xffu) << 24);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            *reinterpret_cast<uint32_t*>(dst0 + vt_at((t0 + tg) >> 6, cg * 4 + i) + (tg & 63)) = w[i];
    }
}

}  // namespace

void launch_sol_vtranspose(const void* v, const void* vsc, void* vT, void* vRow,
                           int B, int T, int Tp, int H,
                           int64_t sb, int64_t st, int64_t sh,
                           int elem, cudaStream_t stream, const void* ord) {
    dim3 grid((T + TOKENS - 1) / TOKENS, B * H);
    if (elem == sol::SOL_FP32)
        vquant_transpose<TOKENS, float><<<grid, NTHREADS, 0, stream>>>(
            (const float*)v, (const float*)vsc, (int8_t*)vT, (int8_t*)vRow, T, Tp, H, sb, st, sh,
            (const int32_t*)ord);
    else if (elem == sol::SOL_FP16)
        vquant_transpose<TOKENS, __half><<<grid, NTHREADS, 0, stream>>>(
            (const __half*)v, (const float*)vsc, (int8_t*)vT, (int8_t*)vRow, T, Tp, H, sb, st, sh,
            (const int32_t*)ord);
    else
        vquant_transpose<TOKENS, __nv_bfloat16><<<grid, NTHREADS, 0, stream>>>(
            (const __nv_bfloat16*)v, (const float*)vsc, (int8_t*)vT, (int8_t*)vRow, T, Tp, H, sb, st, sh,
            (const int32_t*)ord);
}

