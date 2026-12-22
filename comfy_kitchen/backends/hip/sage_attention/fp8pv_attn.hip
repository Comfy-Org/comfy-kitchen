// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// INT8 QK / FP8 PV attention for gfx12 (RDNA4), head_dim 128, no mask.
//
// gfx12 has FP8 WMMA that accumulates straight into FP32, so P and V run as
// e4m3 and O needs no per-tile INT32 -> FP32 conversion. int8_attn.hip's U8 P x
// INT8 V product cannot do that and pays an extra FMA per O element per tile.
//
// Q and K come from the same quantizers as the INT8 kernel (quant_qk_int8.hip),
// so the layouts are:
//
//   Q, K:    int8 [B, H, L, 128] head-major, Hadamard-rotated, K anchored
//   q_scale: one float per query row,        [B, H_q, padded_Lq]
//   k_scale: one float per 16 adjacent keys, [B, H_kv, padded_Lk / 16]
//   V:       e4m3 [B * H_kv * 128, padded_Lk], one scale per channel, tail zero
//
// The main loop is schedule sensitive: three LDS buffers with split barriers
// and four s_setprio phases keep the QK WMMA, softmax VALU and PV WMMA of
// different waves overlapped. Changing the order of operations in process_tile
// costs more than any local simplification gains.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "sage_common.h"

namespace comfy::hip_backend::sage {
namespace {

using int32x2_t = int __attribute__((ext_vector_type(2)));
using int32x8_t = int __attribute__((ext_vector_type(8)));
using float32x8_t = float __attribute__((ext_vector_type(8)));

constexpr int kWarp = 32;
constexpr int kWmma = 16;
constexpr int kWmmaLaneK = 8;
constexpr int kBlockM = 512;
constexpr int kBlockN = 32;
constexpr int kHeadDim = 128;
constexpr int kRowsPerWave = 32;
constexpr int kRowGroups = kRowsPerWave / kWmma;
constexpr int kBlockSize = (kBlockM / kRowsPerWave) * kWarp;
constexpr int kKThreadsPerRow = kHeadDim / 16;
constexpr int kLoadItems = kBlockN * kKThreadsPerRow;
constexpr int kVChunksPerRow = kBlockN / 16;
constexpr int kScoreAccs = 2;
constexpr int kScoreVals = kScoreAccs * 8;
constexpr int kQkSteps = kHeadDim / kWmma;
constexpr int kDChunks = kHeadDim / kWmma;
constexpr int kPvSteps = kBlockN / kWmma;
constexpr int kLdsPad = 8;
constexpr int kKStride = kHeadDim + kLdsPad;
constexpr int kVStride = kBlockN + kLdsPad;
constexpr int kLdsKTile = kBlockN * kKStride;
constexpr int kLdsVTile = kHeadDim * kVStride;
constexpr int kLdsBuffers = 3;
constexpr int kLdsVBase = kLdsBuffers * kLdsKTile;

// P is shifted so its largest value is 2^8.807 = 448, the e4m3 maximum.
constexpr float kFp8POffset = 8.807f;
constexpr float kFp8E4m3Max = 448.0f;
// Four FP8 e4m3fn 1.0 values (0x38 each), used with dot4 to sum packed P.
constexpr int32_t kFp8Ones4 = 0x38383838;
// -inf would not survive -ffast-math; this is far below any real score.
constexpr float kNegBig = -1.0e30f;

#if defined(COMFY_MMA_GFX12)

__device__ __forceinline__ int32x2_t pack_i8x8(const int8_t* p) {
    int32x2_t out;
    out[0] = *reinterpret_cast<const int32_t*>(p);
    out[1] = *reinterpret_cast<const int32_t*>(p + 4);
    return out;
}

__device__ __forceinline__ int32x2_t pack_fp8_prob(const float p[8]) {
    int32_t lo = 0, hi = 0;
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[0], p[1], lo, false);
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[2], p[3], lo, true);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[4], p[5], hi, false);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[6], p[7], hi, true);
    int32x2_t out;
    out[0] = lo;
    out[1] = hi;
    return out;
}

__device__ __forceinline__ void lds_barrier_signal() {
    asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1");
}

__device__ __forceinline__ void lds_barrier_wait() { asm volatile("s_barrier_wait -1"); }

#endif  // COMFY_MMA_GFX12

template <typename OutT>
__global__ __launch_bounds__(kBlockSize, 2) void fp8pv_attn_kernel(
    const int8_t* __restrict__ Q, const int8_t* __restrict__ K, const int8_t* __restrict__ V,
    const float* __restrict__ QScale, const float* __restrict__ KScale,
    const float* __restrict__ VScale, OutT* __restrict__ O, int q_len, int kv_len,
    int padded_q, int padded_k, int q_heads, int kv_heads, float sm_scale) {
#if defined(COMFY_MMA_GFX12)
    __shared__ int8_t lds[kLdsBuffers * (kLdsKTile + kLdsVTile)];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWarp;
    const int lane = tid % kWarp;
    const int lane16 = lane % 16;
    const int klane = lane / 16;

    const int q_tiles = (q_len + kBlockM - 1) / kBlockM;
    const int block_id = static_cast<int>(blockIdx.x);
    const int blocks_per_batch = q_tiles * q_heads;
    const int batch_idx = block_id / blocks_per_batch;
    const int rem = block_id % blocks_per_batch;
    const int head_idx = rem / q_tiles;
    const int q_tile_idx = rem % q_tiles;
    const int q_start = q_tile_idx * kBlockM;
    const int kv_head = head_idx / (q_heads / kv_heads);
    const int64_t q_bh = static_cast<int64_t>(batch_idx) * q_heads + head_idx;
    const int64_t kv_bh = static_cast<int64_t>(batch_idx) * kv_heads + kv_head;

    int q_row[kRowGroups];
    bool q_ok[kRowGroups];
#pragma unroll
    for (int rg = 0; rg < kRowGroups; ++rg) {
        q_row[rg] = q_start + wave_id * kRowsPerWave + rg * kWmma + lane16;
        q_ok[rg] = q_row[rg] < q_len;
    }

    int32x2_t q_frags[kRowGroups][kQkSteps];
#pragma unroll
    for (int rg = 0; rg < kRowGroups; ++rg) {
        const int q_safe = q_ok[rg] ? q_row[rg] : 0;
#pragma unroll
        for (int ks = 0; ks < kQkSteps; ++ks) {
            const int q_col = ks * kWmma + klane * kWmmaLaneK;
            int8_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (q_ok[rg]) {
                *reinterpret_cast<int64_t*>(tmp) = *reinterpret_cast<const int64_t*>(
                    Q + (q_bh * q_len + q_safe) * kHeadDim + q_col);
            }
            q_frags[rg][ks] = pack_i8x8(tmp);
        }
    }

    // sm_scale and log2(e) ride along with the query scale; exp2 is applied below.
    float q_lane_scale[kRowGroups];
#pragma unroll
    for (int rg = 0; rg < kRowGroups; ++rg) {
        q_lane_scale[rg] =
            (q_ok[rg] ? QScale[q_bh * padded_q + q_row[rg]] : 1.0f) * (sm_scale * kLog2e);
    }

    float m_running[kRowGroups], l_running[kRowGroups];
    float32x8_t o_acc[kRowGroups][kDChunks];
#pragma unroll
    for (int rg = 0; rg < kRowGroups; ++rg) {
        m_running[rg] = kNegBig;
        l_running[rg] = 0.f;
#pragma unroll
        for (int dc = 0; dc < kDChunks; ++dc) o_acc[rg][dc] = (float32x8_t){0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int k_row = tid / kKThreadsPerRow;
    const int k_col = (tid % kKThreadsPerRow) * 16;
    const int d_row = tid / kVChunksPerRow;
    const int v_off = (tid % kVChunksPerRow) * 16;
    const int8_t* k_head = K + kv_bh * kv_len * kHeadDim;
    const int8_t* v_base = V + (kv_bh * kHeadDim + d_row) * static_cast<int64_t>(padded_k) + v_off;
    const int k_lds_off = k_row * kKStride + k_col;
    const int v_lds_off = kLdsVBase + d_row * kVStride + v_off;

    // K has no padding rows, so the tail tile reads a real row instead; its
    // scores are masked.
    auto k_ptr = [&](int tile) -> const int8_t* {
        const int row = min(tile + k_row, kv_len - 1);
        return k_head + static_cast<int64_t>(row) * kHeadDim + k_col;
    };
    auto safe_tile = [&](int tile) -> int { return tile < padded_k ? tile : 0; };

    int4 k_pref = make_int4(0, 0, 0, 0);
    int4 v_pref = make_int4(0, 0, 0, 0);
    if (tid < kLoadItems) {
        int4 k0 = *reinterpret_cast<const int4*>(k_ptr(0));
        int4 v0 = *reinterpret_cast<const int4*>(v_base);
        *reinterpret_cast<int4*>(lds + k_lds_off) = k0;
        *reinterpret_cast<int4*>(lds + v_lds_off) = v0;
        k_pref = *reinterpret_cast<const int4*>(k_ptr(kBlockN));
        v_pref = *reinterpret_cast<const int4*>(v_base + safe_tile(kBlockN));
    }
    // A use outside the loop makes the compiler wait for the Q loads after the
    // K/V prologue loads rather than inside the loop.
#pragma unroll
    for (int rg = 0; rg < kRowGroups; ++rg)
#pragma unroll
        for (int ks = 0; ks < kQkSteps; ++ks) asm volatile("" ::"v"(q_frags[rg][ks]));
    asm volatile("" ::"v"(q_lane_scale[0]), "v"(q_lane_scale[1]));
    lds_barrier_signal();

    const float* k_scale_base = KScale + kv_bh * (padded_k / 16);

    auto process_tile = [&](int kv_start, int cur, int nxt, auto tail_tag) {
        constexpr bool kMaskTail = decltype(tail_tag)::value;
        lds_barrier_wait();
        __builtin_amdgcn_s_setprio(3);
        if (tid < kLoadItems) {
            *reinterpret_cast<int4*>(lds + nxt * kLdsKTile + k_lds_off) = k_pref;
            *reinterpret_cast<int4*>(lds + nxt * kLdsVTile + v_lds_off) = v_pref;
            k_pref = *reinterpret_cast<const int4*>(k_ptr(kv_start + 2 * kBlockN));
            v_pref = *reinterpret_cast<const int4*>(v_base + safe_tile(kv_start + 2 * kBlockN));
        }
        lds_barrier_signal();

        const int8_t* k_lds = lds + cur * kLdsKTile;
        const int8_t* v_lds = lds + kLdsVBase + cur * kLdsVTile;

        int32x8_t s_acc[kRowGroups][kScoreAccs];
#pragma unroll
        for (int rg = 0; rg < kRowGroups; ++rg)
#pragma unroll
            for (int i = 0; i < kScoreAccs; ++i) s_acc[rg][i] = (int32x8_t){0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll
        for (int ks = 0; ks < kQkSteps; ++ks) {
            const int k_col_q = ks * kWmma + klane * kWmmaLaneK;
            int8_t ka[8], kb[8];
            *reinterpret_cast<int64_t*>(ka) =
                *reinterpret_cast<const int64_t*>(k_lds + lane16 * kKStride + k_col_q);
            *reinterpret_cast<int64_t*>(kb) =
                *reinterpret_cast<const int64_t*>(k_lds + (lane16 + 16) * kKStride + k_col_q);
            const int32x2_t pk_a = pack_i8x8(ka);
            const int32x2_t pk_b = pack_i8x8(kb);
#pragma unroll
            for (int rg = 0; rg < kRowGroups; ++rg) {
                s_acc[rg][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, pk_a, true, q_frags[rg][ks], s_acc[rg][0], false);
                s_acc[rg][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, pk_b, true, q_frags[rg][ks], s_acc[rg][1], false);
            }
        }

        // Accumulator 0 holds keys 0-15 of the tile and accumulator 1 keys 16-31,
        // one k_scale each; scaling per accumulator keeps the per-element work at
        // the single fma that v_exp_f32 needs anyway.
        const float2 ks2 = *reinterpret_cast<const float2*>(k_scale_base + kv_start / 16);
        float score_scale[kRowGroups][kScoreAccs];
#pragma unroll
        for (int rg = 0; rg < kRowGroups; ++rg) {
            score_scale[rg][0] = q_lane_scale[rg] * ks2.x;
            score_scale[rg][1] = q_lane_scale[rg] * ks2.y;
        }

        float raw[kRowGroups][kScoreVals];
        float local_max[kRowGroups];
#pragma unroll
        for (int rg = 0; rg < kRowGroups; ++rg) {
#pragma unroll
            for (int st = 0; st < kScoreAccs; ++st)
#pragma unroll
                for (int item = 0; item < 8; ++item)
                    raw[rg][st * 8 + item] = static_cast<float>(s_acc[rg][st][item]);
            if constexpr (kMaskTail) {
#pragma unroll
                for (int item = 0; item < kScoreVals; ++item)
                    if (kv_start + (item / 8) * 16 + klane * 8 + item % 8 >= kv_len)
                        raw[rg][item] = kNegBig;
            }
            // Scales are positive, so the maximum can be taken before scaling.
            float mx0 = raw[rg][0], mx1 = raw[rg][8];
#pragma unroll
            for (int i = 1; i < 8; ++i) {
                mx0 = fmaxf(mx0, raw[rg][i]);
                mx1 = fmaxf(mx1, raw[rg][8 + i]);
            }
            local_max[rg] = fmaxf(mx0 * score_scale[rg][0], mx1 * score_scale[rg][1]);
        }
        const float peer_max0 = __shfl_xor(local_max[0], 16, kWarp);
        const float peer_max1 = __shfl_xor(local_max[1], 16, kWarp);
        local_max[0] = fmaxf(local_max[0], peer_max0);
        local_max[1] = fmaxf(local_max[1], peer_max1);

        __builtin_amdgcn_s_setprio(2);

        float corr[kRowGroups], local_sum[kRowGroups];
        int32x2_t p_frags[kRowGroups][kPvSteps];
#pragma unroll
        for (int rg = 0; rg < kRowGroups; ++rg) {
            const float row_max = local_max[rg] - kFp8POffset;
            const float m_new = fmaxf(m_running[rg], row_max);
            corr[rg] = __builtin_amdgcn_exp2f(m_running[rg] - m_new);
            const float neg_m = -m_new;
            m_running[rg] = m_new;
            float p_vals[kScoreVals];
#pragma unroll
            for (int i = 0; i < kScoreVals; ++i) {
                float p = __builtin_amdgcn_exp2f(fmaf(raw[rg][i], score_scale[rg][i / 8], neg_m));
                if constexpr (kMaskTail) {
                    if (kv_start + (i / 8) * 16 + klane * 8 + i % 8 >= kv_len) p = 0.f;
                }
                // Clamp before e4m3 conversion so very large logits (where
                // local_max - kFp8POffset rounds down) cannot exceed 448 and
                // turn into e4m3 NaN.
                p_vals[i] = fminf(p, kFp8E4m3Max);
            }
            // Accumulate the row sum from the packed e4m3 probabilities that
            // PV WMMA actually multiplies, keeping numerator and denominator
            // consistent even when subnormal probabilities flush to zero.
            float lsum = 0.f;
#pragma unroll
            for (int pks = 0; pks < kPvSteps; ++pks) {
                const int32x2_t pf = pack_fp8_prob(&p_vals[pks * 8]);
                p_frags[rg][pks] = pf;
                lsum = __builtin_amdgcn_dot4_f32_fp8_fp8(pf[0], kFp8Ones4, lsum);
                lsum = __builtin_amdgcn_dot4_f32_fp8_fp8(pf[1], kFp8Ones4, lsum);
            }
            local_sum[rg] = lsum;
        }
        const float peer_sum0 = __shfl_xor(local_sum[0], 16, kWarp);
        const float peer_sum1 = __shfl_xor(local_sum[1], 16, kWarp);

#pragma unroll
        for (int rg = 0; rg < kRowGroups; ++rg) {
            if (corr[rg] != 1.f) {
#pragma unroll
                for (int dc = 0; dc < kDChunks; ++dc)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o_acc[rg][dc][i] *= corr[rg];
            }
        }

        __builtin_amdgcn_s_setprio(1);
        l_running[0] = corr[0] * l_running[0] + (local_sum[0] + peer_sum0);
        l_running[1] = corr[1] * l_running[1] + (local_sum[1] + peer_sum1);

        int32x2_t v_frag[kDChunks][kPvSteps];
#pragma unroll
        for (int dc = 0; dc < kDChunks; ++dc) {
            const int d_pos = dc * kWmma + lane16;
#pragma unroll
            for (int pks = 0; pks < kPvSteps; ++pks) {
                const int token_pos = pks * kWmma + klane * kWmmaLaneK;
                int8_t vb[8];
                *reinterpret_cast<int64_t*>(vb) =
                    *reinterpret_cast<const int64_t*>(v_lds + d_pos * kVStride + token_pos);
                v_frag[dc][pks] = pack_i8x8(vb);
            }
#pragma unroll
            for (int rg = 0; rg < kRowGroups; ++rg)
                o_acc[rg][dc] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    v_frag[dc][0], p_frags[rg][0], o_acc[rg][dc]);
        }
#pragma unroll
        for (int dc = 0; dc < kDChunks; ++dc) {
            if (dc == 3) __builtin_amdgcn_s_setprio(0);
#pragma unroll
            for (int rg = 0; rg < kRowGroups; ++rg)
                o_acc[rg][dc] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    v_frag[dc][1], p_frags[rg][1], o_acc[rg][dc]);
        }
    };

    const int full_end = (kv_len / kBlockN) * kBlockN;
    int cur = 0;
    for (int tile_start = 0; tile_start < full_end; tile_start += kBlockN) {
        const int nxt = (cur + 1 == kLdsBuffers) ? 0 : (cur + 1);
        process_tile(tile_start, cur, nxt, std::false_type{});
        cur = nxt;
    }
    if (full_end < kv_len) {
        const int nxt = (cur + 1 == kLdsBuffers) ? 0 : (cur + 1);
        process_tile(full_end, cur, nxt, std::true_type{});
    }
    __builtin_amdgcn_s_setprio(0);

#pragma unroll
    for (int rg = 0; rg < kRowGroups; ++rg) {
        if (!q_ok[rg]) continue;
        const float inv_l = 1.f / l_running[rg];
#pragma unroll
        for (int dc = 0; dc < kDChunks; ++dc) {
            const int d_col = dc * kWmma + klane * 8;
            const float* vs = VScale + kv_bh * kHeadDim + d_col;
            const float4 vs_lo = *reinterpret_cast<const float4*>(vs);
            const float4 vs_hi = *reinterpret_cast<const float4*>(vs + 4);
            const float vsv[8] = {vs_lo.x, vs_lo.y, vs_lo.z, vs_lo.w,
                                  vs_hi.x, vs_hi.y, vs_hi.z, vs_hi.w};
            __attribute__((aligned(16))) OutT outv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) outv[i] = static_cast<OutT>(o_acc[rg][dc][i] * inv_l * vsv[i]);
            *reinterpret_cast<uint4*>(O + (q_bh * q_len + q_row[rg]) * kHeadDim + d_col) =
                *reinterpret_cast<const uint4*>(outv);
        }
    }
#else
    (void)Q;
    (void)K;
    (void)V;
    (void)QScale;
    (void)KScale;
    (void)VScale;
    (void)O;
    (void)q_len;
    (void)kv_len;
    (void)padded_q;
    (void)padded_k;
    (void)q_heads;
    (void)kv_heads;
    (void)sm_scale;
    __builtin_trap();
#endif  // COMFY_MMA_GFX12
}

template <typename OutT>
void launch_typed(const void* q, const void* k, const void* v, void* o, const void* q_scale,
                  const void* k_scale, const void* v_scale, int batch, int q_len, int kv_len,
                  int padded_q, int padded_k, int q_heads, int kv_heads, float sm_scale,
                  hipStream_t stream) {
    const int q_tiles = (q_len + kBlockM - 1) / kBlockM;
    const int64_t blocks = static_cast<int64_t>(batch) * q_heads * q_tiles;
    fp8pv_attn_kernel<OutT><<<static_cast<unsigned>(blocks), kBlockSize, 0, stream>>>(
        static_cast<const int8_t*>(q), static_cast<const int8_t*>(k),
        static_cast<const int8_t*>(v), static_cast<const float*>(q_scale),
        static_cast<const float*>(k_scale), static_cast<const float*>(v_scale),
        static_cast<OutT*>(o), q_len, kv_len, padded_q, padded_k, q_heads, kv_heads, sm_scale);
}

}  // namespace
}  // namespace comfy::hip_backend::sage

using namespace comfy::hip_backend::sage;

extern "C" void launch_sage_fp8pv_attn(const void* q, const void* k, const void* v, void* o,
                                       const void* q_scale, const void* k_scale,
                                       const void* v_scale, int batch, int q_len, int kv_len,
                                       int padded_q, int padded_k, int q_heads, int kv_heads,
                                       float sm_scale, int output_dtype_code,
                                       hipStream_t stream) {
    // Check the IEEE-754 bit pattern directly so -ffast-math cannot fold away
    // the non-finite / NaN guards.
    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &sm_scale, sizeof(scale_bits));
    if (scale_bits == 0u || scale_bits >= 0x7f800000u) {
        throw std::runtime_error("sage fp8pv attention: sm_scale must be positive and finite");
    }
    // Q, K, V and v_scale are read 16 bytes at a time, O is stored 16 bytes at a time,
    // and k_scale is read 8 bytes (float2) at a time.
    if (reinterpret_cast<uintptr_t>(q) % 16 != 0 || reinterpret_cast<uintptr_t>(k) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(v) % 16 != 0 || reinterpret_cast<uintptr_t>(o) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(v_scale) % 16 != 0) {
        throw std::runtime_error(
            "sage fp8pv attention: q, k, v, o and v_scale base pointers must be 16-byte aligned");
    }
    if (reinterpret_cast<uintptr_t>(k_scale) % 8 != 0) {
        throw std::runtime_error(
            "sage fp8pv attention: k_scale base pointer must be 8-byte aligned");
    }
    if (padded_k % kBlockN != 0 || padded_k < kv_len) {
        throw std::runtime_error("sage fp8pv attention: padded key length must be a multiple of 32");
    }
    if (output_dtype_code == 1) {
        launch_typed<__half>(q, k, v, o, q_scale, k_scale, v_scale, batch, q_len, kv_len, padded_q,
                             padded_k, q_heads, kv_heads, sm_scale, stream);
    } else {
        launch_typed<__bf16>(q, k, v, o, q_scale, k_scale, v_scale, batch, q_len, kv_len, padded_q,
                             padded_k, q_heads, kv_heads, sm_scale, stream);
    }
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("sage fp8pv attention kernel launch failed: ") +
                                 hipGetErrorString(error));
    }
}
