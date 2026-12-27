// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Native RDNA2 (gfx1030-gfx1036, wave32) Pure-INT8 SageAttention.
//
// Uses RDNA2's hardware v_dot4c_i32_i8 (__builtin_amdgcn_sdot4) for S = Q @ K^T and
// v_dot4_u32_u8 (__builtin_amdgcn_udot4) with the exact integer bias-shift identity:
//     sum_k p_u8[k] * v_s8[k] = sum_k p_u8[k] * (v_s8[k] ^ 0x80) - 128 * sum_k p_u8[k]
// for O = P_u8 @ V_s8, preserving full 8-bit unsigned probability precision (0..255)
// bit-exact with RDNA3/RDNA4/CUDA WMMA INT8 attention.
//
// Geometry (wave32, lane = (lq << 3) | lk, lq in 0..3, lk in 0..7):
//   - Dense D=64/128: BQ=128 (8 waves, 16 Q/wave, 4 Q/lane), BK=64 (8 K/lane), 26/42 KiB LDS
//   - Dense D=256:    BQ=64  (8 waves,  8 Q/wave, 2 Q/lane), BK=64 (8 K/lane), 38 KiB LDS (shared K/V)
//
// Rolled-by-2 inner dot loops + XOR-swizzled LDS guarantee 0 bank conflicts and ScratchSize = 0.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../device_arch.h"
#include "../mma.h"
#include "sage_common.h"

namespace comfy::hip_backend::sage {

__forceinline__ __device__ void rdna2_attn_lds_barrier() {
#if defined(__clang_major__) && __clang_major__ >= 18
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__forceinline__ __device__ void rdna2_attn_sched_barrier() {
#if defined(__clang_major__) && __clang_major__ >= 15
    __builtin_amdgcn_sched_barrier(0);
#endif
}

template <typename OutT>
__forceinline__ __device__ void rdna2_attn_store4(OutT* dst, float v0, float v1, float v2,
                                                  float v3) {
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

__forceinline__ __device__ uint32_t rdna2_pack_u8x4_f32(float p0, float p1, float p2, float p3) {
#if defined(COMFY_DOT_RDNA2)
    uint32_t w = __builtin_amdgcn_cvt_pk_u8_f32(p0, 0, 0u);
    w = __builtin_amdgcn_cvt_pk_u8_f32(p1, 1, w);
    w = __builtin_amdgcn_cvt_pk_u8_f32(p2, 2, w);
    w = __builtin_amdgcn_cvt_pk_u8_f32(p3, 3, w);
    return w;
#else
    return prob_to_u8(p0) | (prob_to_u8(p1) << 8) | (prob_to_u8(p2) << 16) |
           (prob_to_u8(p3) << 24);
#endif
}

__forceinline__ __device__ uint32_t rdna2_sad_u8(uint32_t packed, uint32_t acc) {
#if defined(COMFY_DOT_RDNA2)
    return __builtin_amdgcn_sad_u8(packed, 0u, acc);
#else
    return acc + (packed & 0xFFu) + ((packed >> 8) & 0xFFu) + ((packed >> 16) & 0xFFu) +
           ((packed >> 24) & 0xFFu);
#endif
}

__forceinline__ __device__ float rdna2_subwarp8_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 4, 8));
    v = fmaxf(v, __shfl_xor(v, 2, 8));
    v = fmaxf(v, __shfl_xor(v, 1, 8));
    return v;
}

__forceinline__ __device__ uint32_t rdna2_subwarp8_sum_u32(uint32_t v) {
    v += static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 4, 8));
    v += static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 2, 8));
    v += static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), 1, 8));
    return v;
}

template <int HD, int BQ, int BK, int WAVES, MaskMode kMask, typename OutT>
__global__ __launch_bounds__(WAVES * 32, 2) void int8_attn_rdna2_kernel(
    const int8_t* __restrict__ q, const int8_t* __restrict__ k, const int8_t* __restrict__ v,
    OutT* __restrict__ o, const float* __restrict__ q_scale, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, const void* __restrict__ mask, int64_t mask_stride_b,
    int64_t mask_stride_h, int64_t mask_stride_q, int64_t mask_stride_k, int mask_dtype_code,
    int qo_len, int kv_len, int qo_len_padded, int k_groups_per_head, int num_kv_groups,
    int64_t q_stride_b, int64_t q_stride_h, int64_t k_stride_b, int64_t k_stride_h,
    int64_t v_stride_b, int64_t v_stride_h, int64_t v_stride_d, int64_t o_stride_b,
    int64_t o_stride_h, int64_t o_stride_n, float sm_scale) {

    static_assert(HD == 64 || HD == 128 || HD == 256);
    static_assert(BK == 64);
    static_assert(BQ == 64 || BQ == 128);
    constexpr int kThreads = WAVES * 32;
    constexpr int MQ = BQ / WAVES;    // 16 or 8 queries per wave
    constexpr int QM = MQ / 4;        // 4 or 2 queries per lane
    constexpr int K4 = BK / 4;        // 16
    constexpr int KN = BK / 8;        // 8 keys per lane
    constexpr int D4 = HD / 4;        // 16, 32, or 64
    constexpr int DP = HD / 64;       // 1, 2, or 4 passes of 64 output channels (8 dims/lane/pass)
    constexpr int kPStride = MQ + 4;  // 20 (MQ=16) or 12 (MQ=8): 16B aligned, conflict-free sP
    constexpr bool kShareKV = (HD == 256);  // keeps LDS <= 38 KiB for D=256

    constexpr bool kPreparedKey = (kMask == MaskMode::kPreparedKey);
    constexpr bool kPreparedDenseBool = (kMask == MaskMode::kPreparedDenseBool);
    constexpr bool kPreparedDenseBF16 =
        (kMask == MaskMode::kPreparedDenseBF16 || kMask == MaskMode::kPreparedDenseBF16Short);
    constexpr bool kPreparedDenseF16 =
        (kMask == MaskMode::kPreparedDenseF16 || kMask == MaskMode::kPreparedDenseF16Short);
    constexpr bool kPreparedDense16 = kPreparedDenseBF16 || kPreparedDenseF16;
    constexpr bool kPreparedDense =
        (kMask == MaskMode::kPreparedDense || kPreparedDenseBool || kPreparedDense16);
    constexpr bool kDirectKey = (kMask == MaskMode::kDirectKey);
    constexpr bool kPrepared = kPreparedKey || kPreparedDense || kDirectKey;
    constexpr bool kCustomMask = (kMask != MaskMode::kNone);
    constexpr bool kRawCustomMask = (kMask == MaskMode::kCustom);
    constexpr bool kNaturalUnits = kPreparedDense16 || kRawCustomMask;

    // Bank-conflict-free XOR-swizzled LDS tiles + wave-private sP (no barrier needed).
    __shared__ __align__(16) int32_t sQ[D4][BQ];
    union KVShared {
        int32_t sK[D4][BK];
        uint32_t sV[K4][HD];
    };
    __shared__ __align__(16) KVShared kv_union[1];
    __shared__ __align__(16) uint32_t sV_sep[kShareKV ? 1 : K4][kShareKV ? 1 : HD];
    __shared__ __align__(16) uint32_t sP[WAVES][K4][kPStride];
    __shared__ __align__(16) float smem_mask[kDirectKey ? kMaxDirectKeyLength : 1];
    __shared__ int smem_mask_valid[kDirectKey ? kMaxDirectKeyLength / 32 : 1];

    int32_t (*sK)[BK] = kv_union[0].sK;
    uint32_t (*sV)[HD];
    if constexpr (kShareKV) {
        sV = kv_union[0].sV;
    } else {
        sV = sV_sep;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int lq = lane >> 3;         // 0..3
    const int lk = lane & 7;          // 0..7

    int query_block = blockIdx.x;
    int head = blockIdx.y;
    if constexpr (kPreparedDense) {
        constexpr int query_group = 4;
        const int block = blockIdx.y * gridDim.x + blockIdx.x;
        const int base_query = (block / (query_group * gridDim.y)) * query_group;
        const int group_size = imin(query_group, gridDim.x - base_query);
        const int within_group = block % (query_group * gridDim.y);
        head = within_group / group_size;
        query_block = base_query + within_group % group_size;
    }
    const int batch = blockIdx.z;
    const int num_qo_heads = gridDim.y;
    const int kv_head = head / num_kv_groups;
    const int block_q = query_block * BQ;

    const int8_t* q_head =
        q + static_cast<int64_t>(batch) * q_stride_b + static_cast<int64_t>(head) * q_stride_h;
    const int8_t* k_head =
        k + static_cast<int64_t>(batch) * k_stride_b + static_cast<int64_t>(kv_head) * k_stride_h;
    const int8_t* v_head =
        v + static_cast<int64_t>(batch) * v_stride_b + static_cast<int64_t>(kv_head) * v_stride_h;

    const float* key_mask = nullptr;
    const uint32_t* dense_bool_mask = nullptr;
    const uint16_t* dense_half_mask = nullptr;
    if constexpr (kDirectKey) {
        key_mask = smem_mask;
        const int64_t row = static_cast<int64_t>(batch) * mask_stride_b +
                            static_cast<int64_t>(head) * mask_stride_h;
        for (int key = tid; key < kMaxDirectKeyLength; key += kThreads) {
            float bias = 0.0f;
            const bool keep =
                key < kv_len &&
                mask_keep(mask, row + static_cast<int64_t>(key) * mask_stride_k, mask_dtype_code,
                          bias);
            smem_mask[key] = keep ? bias * kLog2e : __uint_as_float(0xff800000u);
            const int valid = __any(keep);
            if (lane == 0) smem_mask_valid[key / 32] = valid;
        }
    } else if constexpr (kPreparedDenseBool) {
        dense_bool_mask = static_cast<const uint32_t*>(mask) +
                          static_cast<int64_t>(batch) * mask_stride_b +
                          static_cast<int64_t>(head) * mask_stride_h;
    } else if constexpr (kPreparedDense16) {
        dense_half_mask = static_cast<const uint16_t*>(mask) +
                          static_cast<int64_t>(batch) * mask_stride_b +
                          static_cast<int64_t>(head) * mask_stride_h;
    } else if constexpr (kPrepared) {
        key_mask = static_cast<const float*>(mask) +
                   static_cast<int64_t>(batch) * mask_stride_b +
                   static_cast<int64_t>(head) * mask_stride_h;
    }

    // Load Q[block_q .. block_q + BQ - 1][0 .. HD - 1] once into XOR-swizzled sQ[D4][BQ].
    constexpr int kUnitsD = HD / 16;  // 4 (D=64), 8 (D=128), 16 (D=256)
    #pragma unroll
    for (int idx = tid; idx < BQ * kUnitsD; idx += kThreads) {
        const int qr = idx / kUnitsD;
        const int unit = idx % kUnitsD;
        const int gq = block_q + qr;
        const uint4 val = (gq < qo_len)
                              ? *reinterpret_cast<const uint4*>(
                                    q_head + static_cast<int64_t>(gq) * HD + unit * 16)
                              : make_uint4(0u, 0u, 0u, 0u);
        const int d4_base = unit << 2;
        const int qr_swz = qr ^ ((unit & 3) << 3);
        sQ[d4_base + 0][qr_swz] = static_cast<int32_t>(val.x);
        sQ[d4_base + 1][qr_swz] = static_cast<int32_t>(val.y);
        sQ[d4_base + 2][qr_swz] = static_cast<int32_t>(val.z);
        sQ[d4_base + 3][qr_swz] = static_cast<int32_t>(val.w);
    }
    rdna2_attn_lds_barrier();

    if constexpr (!kNaturalUnits) sm_scale *= kLog2e;

    const float* q_scale_head =
        q_scale + (static_cast<int64_t>(batch) * num_qo_heads + head) * qo_len_padded;
    const float* k_scale_head =
        k_scale +
        (static_cast<int64_t>(batch) * (num_qo_heads / num_kv_groups) + kv_head) *
            k_groups_per_head;

    const int q_local_base = wave * MQ + lq * QM;
    int q_idx[QM];
    float q_sc[QM];
    float m_run[QM];
    float d_run[QM];
    bool row_valid[QM];
    bool row_init[QM];
    #pragma unroll
    for (int qi = 0; qi < QM; ++qi) {
        q_idx[qi] = block_q + q_local_base + qi;
        q_sc[qi] = sm_scale * q_scale_head[imin(q_idx[qi], qo_len_padded - 1)];
        m_run[qi] = kMaskedScore;
        d_run[qi] = 1.0f;
        row_valid[qi] = !kCustomMask;
        row_init[qi] = false;
    }

    // Running FP32 output accumulators: QM * DP * 8 VGPRs (<= 64 VGPRs for all D=64/128/256).
    float o_acc[QM][DP][8];
    #pragma unroll
    for (int qi = 0; qi < QM; ++qi)
        #pragma unroll
        for (int dp = 0; dp < DP; ++dp)
            #pragma unroll
            for (int dj = 0; dj < 8; ++dj) o_acc[qi][dp][dj] = 0.0f;

    const int num_kv_blocks = (kv_len + BK - 1) / BK;

    constexpr int kUnitsV = BK / 16;  // 4 (BK=64)

    auto load_k_tile = [&](int kb0, bool check_bounds) {
        #pragma unroll
        for (int idx = tid; idx < BK * kUnitsD; idx += kThreads) {
            const int kr = idx / kUnitsD;
            const int unit = idx % kUnitsD;
            const int gk = kb0 + kr;
            const uint4 val = (!check_bounds || gk < kv_len)
                                  ? *reinterpret_cast<const uint4*>(
                                        k_head + static_cast<int64_t>(gk) * HD + unit * 16)
                                  : make_uint4(0u, 0u, 0u, 0u);
            const int d4_base = unit << 2;
            const int kr_swz = kr ^ ((unit & 3) << 3);
            sK[d4_base + 0][kr_swz] = static_cast<int32_t>(val.x);
            sK[d4_base + 1][kr_swz] = static_cast<int32_t>(val.y);
            sK[d4_base + 2][kr_swz] = static_cast<int32_t>(val.z);
            sK[d4_base + 3][kr_swz] = static_cast<int32_t>(val.w);
        }
    };

    auto load_v_tile = [&](int kb0) {
        // V is already transposed [HD][padded_kv_len] and zero-padded by quant_v_int8.
        // XOR with 0x80808080 converts signed int8 (-128..127) to unsigned uint8 (0..255)
        // = v + 128 so udot4(p_u8, v_u8) computes exact sum(p*v) + 128*sum(p).
        #pragma unroll
        for (int idx = tid; idx < HD * kUnitsV; idx += kThreads) {
            const int dr = idx / kUnitsV;
            const int unit = idx % kUnitsV;
            const uint4 val = *reinterpret_cast<const uint4*>(
                v_head + static_cast<int64_t>(dr) * v_stride_d + kb0 + unit * 16);
            const int k4_base = unit << 2;
            const int dr_swz = dr ^ ((unit & 3) << 3);
            sV[k4_base + 0][dr_swz] = val.x ^ 0x80808080u;
            sV[k4_base + 1][dr_swz] = val.y ^ 0x80808080u;
            sV[k4_base + 2][dr_swz] = val.z ^ 0x80808080u;
            sV[k4_base + 3][dr_swz] = val.w ^ 0x80808080u;
        }
    };

    const int k_lo = lk * 4;
    const int k_hi = 32 + lk * 4;

    auto process_tile = [&](auto boundary_tag, int k_blk) {
        constexpr bool kBoundary = decltype(boundary_tag)::value;
        const int kb0 = k_blk * BK;

        load_k_tile(kb0, kBoundary);
        if constexpr (!kShareKV) {
            load_v_tile(kb0);
        }
        rdna2_attn_lds_barrier();

        // 1) Score matmul: S[QM][KN] = Q[QM, HD] @ K[KN, HD]^T via software-pipelined sdot4.
        int32_t s_acc[QM][KN];
        #pragma unroll
        for (int qi = 0; qi < QM; ++qi)
            #pragma unroll
            for (int kj = 0; kj < KN; ++kj) s_acc[qi][kj] = 0;

        auto load_qk_step = [&](int d4, int32_t* qv, int32_t* kv) {
            const int swz = (d4 & 12) << 1;
            const int qa = q_local_base ^ swz;
            const int ka0 = k_lo ^ swz;
            const int ka1 = k_hi ^ swz;
            if constexpr (QM == 4) {
                const int4 q0 = *reinterpret_cast<const int4*>(&sQ[d4][qa]);
                qv[0] = q0.x; qv[1] = q0.y; qv[2] = q0.z; qv[3] = q0.w;
            } else {
                const int2 q0 = *reinterpret_cast<const int2*>(&sQ[d4][qa]);
                qv[0] = q0.x; qv[1] = q0.y;
            }
            const int4 k0_lo = *reinterpret_cast<const int4*>(&sK[d4][ka0]);
            kv[0] = k0_lo.x; kv[1] = k0_lo.y; kv[2] = k0_lo.z; kv[3] = k0_lo.w;
            if constexpr (KN == 8) {
                const int4 k0_hi = *reinterpret_cast<const int4*>(&sK[d4][ka1]);
                kv[4] = k0_hi.x; kv[5] = k0_hi.y; kv[6] = k0_hi.z; kv[7] = k0_hi.w;
            }
        };

        #pragma nounroll
        for (int d4 = 0; d4 < D4; d4 += 2) {
            int32_t qv0[QM], kv0[KN];
            int32_t qv1[QM], kv1[KN];
            load_qk_step(d4 + 0, qv0, kv0);
            load_qk_step(d4 + 1, qv1, kv1);
            rdna2_attn_sched_barrier();
            #pragma unroll
            for (int qi = 0; qi < QM; ++qi)
                #pragma unroll
                for (int kj = 0; kj < KN; ++kj) s_acc[qi][kj] = dot4_i8(qv0[qi], kv0[kj], s_acc[qi][kj]);
            #pragma unroll
            for (int qi = 0; qi < QM; ++qi)
                #pragma unroll
                for (int kj = 0; kj < KN; ++kj) s_acc[qi][kj] = dot4_i8(qv1[qi], kv1[kj], s_acc[qi][kj]);
            rdna2_attn_sched_barrier();
        }

        if constexpr (kShareKV) {
            rdna2_attn_lds_barrier();
            load_v_tile(kb0);
        }

        // 2) Online Softmax + U8 probability quantization.
        // Each 4-key quad (k_lo = lk*4..+3, k_hi = 32+lk*4..+3) lies inside one 16-key k_scale group.
        const int k_grp_base = k_blk * (BK / 16);
        const float ks0 = k_scale_head[k_grp_base + (lk >> 2)];
        const float ks1 = (KN == 8) ? k_scale_head[k_grp_base + 2 + (lk >> 2)] : 0.0f;

        uint32_t p_lo[QM];
        uint32_t p_hi[QM];
        int32_t tile_sum_p[QM];
        float tile_scale[QM];

        #pragma unroll
        for (int qi = 0; qi < QM; ++qi) {
            const float sc0 = q_sc[qi] * ks0;
            const float sc1 = q_sc[qi] * ks1;
            const int gq = q_idx[qi];

            float scores[KN];
            uint8_t keep_mask = 0xffu;
            if constexpr (!kBoundary) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) scores[e] = static_cast<float>(s_acc[qi][e]) * sc0;
                if constexpr (KN == 8) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e)
                        scores[4 + e] = static_cast<float>(s_acc[qi][4 + e]) * sc1;
                }
            } else if constexpr (kPreparedKey || kDirectKey) {
                const float4 b0 = *reinterpret_cast<const float4*>(key_mask + kb0 + k_lo);
                const float bv0[4] = {b0.x, b0.y, b0.z, b0.w};
                #pragma unroll
                for (int e = 0; e < 4; ++e)
                    scores[e] = fmaf(static_cast<float>(s_acc[qi][e]), sc0, bv0[e]);
                if constexpr (KN == 8) {
                    const float4 b1 = *reinterpret_cast<const float4*>(key_mask + kb0 + k_hi);
                    const float bv1[4] = {b1.x, b1.y, b1.z, b1.w};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e)
                        scores[4 + e] = fmaf(static_cast<float>(s_acc[qi][4 + e]), sc1, bv1[e]);
                }
            } else if constexpr (kPreparedDense) {
                const int q_clamped = imin(gq, qo_len - 1);
                const int q16_tile = q_clamped >> 4;
                const int q_loc = q_clamped & 15;
                const int64_t tile_idx = static_cast<int64_t>(q16_tile) * num_kv_blocks + k_blk;
                const int fk0 = lk >> 2;
                const int kh = (lk >> 1) & 1;
                const int ke0 = (lk & 1) * 4;
                if constexpr (kPreparedDenseBool) {
                    const uint32_t bits = dense_bool_mask[tile_idx * 32 + q_loc + kh * 16];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float b = bool_mask_bias(bits, fk0 * 8 + ke0 + e);
                        scores[e] = fmaf(static_cast<float>(s_acc[qi][e]), sc0, b);
                    }
                    if constexpr (KN == 8) {
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float b = bool_mask_bias(bits, (2 + fk0) * 8 + ke0 + e);
                            scores[4 + e] = fmaf(static_cast<float>(s_acc[qi][4 + e]), sc1, b);
                        }
                    }
                } else if constexpr (kPreparedDense16) {
                    const int64_t idx0 = tile_idx * 1024 + fk0 * 256 + kh * 128 + q_loc * 8 + ke0;
                    const uint2 w0 = *reinterpret_cast<const uint2*>(dense_half_mask + idx0);
                    const uint32_t pw0[2] = {w0.x, w0.y};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        float b;
                        if constexpr (kPreparedDenseBF16) {
                            b = __uint_as_float((e & 1) ? (pw0[e >> 1] & 0xffff0000u)
                                                        : (pw0[e >> 1] << 16));
                        } else {
                            const uint16_t hbits =
                                static_cast<uint16_t>(pw0[e >> 1] >> ((e & 1) * 16));
                            b = __half2float(*reinterpret_cast<const __half*>(&hbits));
                        }
                        scores[e] = fmaf(static_cast<float>(s_acc[qi][e]), sc0, b);
                    }
                    if constexpr (KN == 8) {
                        const int64_t idx1 =
                            tile_idx * 1024 + (2 + fk0) * 256 + kh * 128 + q_loc * 8 + ke0;
                        const uint2 w1 = *reinterpret_cast<const uint2*>(dense_half_mask + idx1);
                        const uint32_t pw1[2] = {w1.x, w1.y};
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            float b;
                            if constexpr (kPreparedDenseBF16) {
                                b = __uint_as_float((e & 1) ? (pw1[e >> 1] & 0xffff0000u)
                                                            : (pw1[e >> 1] << 16));
                            } else {
                                const uint16_t hbits =
                                    static_cast<uint16_t>(pw1[e >> 1] >> ((e & 1) * 16));
                                b = __half2float(*reinterpret_cast<const __half*>(&hbits));
                            }
                            scores[4 + e] = fmaf(static_cast<float>(s_acc[qi][4 + e]), sc1, b);
                        }
                    }
                } else {
                    const int64_t idx0 = tile_idx * 1024 + fk0 * 256 + kh * 128 + q_loc * 8 + ke0;
                    const float4 b0 = *reinterpret_cast<const float4*>(key_mask + idx0);
                    const float bv0[4] = {b0.x, b0.y, b0.z, b0.w};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e)
                        scores[e] = fmaf(static_cast<float>(s_acc[qi][e]), sc0, bv0[e]);
                    if constexpr (KN == 8) {
                        const int64_t idx1 =
                            tile_idx * 1024 + (2 + fk0) * 256 + kh * 128 + q_loc * 8 + ke0;
                        const float4 b1 = *reinterpret_cast<const float4*>(key_mask + idx1);
                        const float bv1[4] = {b1.x, b1.y, b1.z, b1.w};
                        #pragma unroll
                        for (int e = 0; e < 4; ++e)
                            scores[4 + e] = fmaf(static_cast<float>(s_acc[qi][4 + e]), sc1, bv1[e]);
                    }
                }
            } else {
                // Boundary tail or custom arbitrary 4D mask. Track kept keys explicitly so
                // dropped/padded keys never participate in the max or probability sums,
                // even when kept FP32 biases are arbitrarily negative.
                keep_mask = 0u;
                int64_t mask_row = 0;
                if constexpr (kCustomMask) {
                    mask_row = static_cast<int64_t>(batch) * mask_stride_b +
                               static_cast<int64_t>(head) * mask_stride_h +
                               static_cast<int64_t>(imin(gq, qo_len - 1)) * mask_stride_q;
                }
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int key = kb0 + k_lo + e;
                    float sc = static_cast<float>(s_acc[qi][e]) * sc0;
                    bool keep = key < kv_len;
                    if constexpr (kCustomMask) {
                        keep = keep && gq < qo_len;
                        if (keep) {
                            float bias;
                            keep = mask_keep(
                                mask, mask_row + static_cast<int64_t>(key) * mask_stride_k,
                                mask_dtype_code, bias);
                            sc += kNaturalUnits ? bias : (bias * kLog2e);
                        }
                    }
                    if (keep) keep_mask |= static_cast<uint8_t>(1u << e);
                    scores[e] = sc;
                }
                if constexpr (KN == 8) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int key = kb0 + k_hi + e;
                        float sc = static_cast<float>(s_acc[qi][4 + e]) * sc1;
                        bool keep = key < kv_len;
                        if constexpr (kCustomMask) {
                            keep = keep && gq < qo_len;
                            if (keep) {
                                float bias;
                                keep = mask_keep(
                                    mask, mask_row + static_cast<int64_t>(key) * mask_stride_k,
                                    mask_dtype_code, bias);
                                sc += kNaturalUnits ? bias : (bias * kLog2e);
                            }
                        }
                        if (keep) keep_mask |= static_cast<uint8_t>(1u << (4 + e));
                        scores[4 + e] = sc;
                    }
                }
            }

            constexpr bool kTrackedKeep =
                kBoundary && !(kPreparedDense || kPreparedKey || kDirectKey);
            float tile_m;
            bool valid_tile = true;
            if constexpr (kTrackedKeep) {
                float local_m = kMaskedScore;
                bool any_kept = false;
                #pragma unroll
                for (int e = 0; e < KN; ++e) {
                    if ((keep_mask >> e) & 1u) {
                        local_m = any_kept ? fmaxf(local_m, scores[e]) : scores[e];
                        any_kept = true;
                    }
                }
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float other_m = __shfl_xor(local_m, off, 8);
                    const int other_k = __shfl_xor(any_kept ? 1 : 0, off, 8);
                    if (other_k) {
                        local_m = any_kept ? fmaxf(local_m, other_m) : other_m;
                        any_kept = true;
                    }
                }
                valid_tile = any_kept;
                tile_m = valid_tile ? local_m : kMaskedScore;
            } else {
                float local_m = scores[0];
                #pragma unroll
                for (int e = 1; e < KN; ++e) local_m = fmaxf(local_m, scores[e]);
                tile_m = rdna2_subwarp8_max(local_m);
                if constexpr (kBoundary && (kPreparedDense || kPreparedKey || kDirectKey)) {
                    uint32_t bits = __float_as_uint(tile_m);
                    asm volatile("" : "+v"(bits));
                    valid_tile = (bits & 0x7f800000u) != 0x7f800000u;
                    tile_m = valid_tile ? __uint_as_float(bits) : kMaskedScore;
                }
            }
            if constexpr (kCustomMask) {
                row_valid[qi] = row_valid[qi] || valid_tile;
            }

            const float local_tile_m = tile_m;
            float neg_m = 0.0f;
            if constexpr (kNaturalUnits) {
                // Keep m_run in natural units and scale score differences by kLog2e so
                // extreme finite BF16/FP32 biases (e.g. bf16.min ~= -3.39e38) never
                // overflow bias * kLog2e or tile_m * kLog2e to -inf.
                constexpr float kNaturalHeadroom = kSoftmaxHeadroom / kLog2e;
                const bool first_valid = !row_init[qi] && valid_tile;
                const float m_prev = m_run[qi];
                const bool update_max = first_valid || (valid_tile && (local_tile_m > m_prev));
                const float next_m = update_max ? (local_tile_m + kNaturalHeadroom) : m_prev;
                if (__any(update_max)) {
                    const float o_scale =
                        first_valid ? 0.0f
                                    : softmax_exp2(fmaxf(m_prev - next_m, -256.0f) * kLog2e);
                    d_run[qi] = first_valid ? 0.0f : (d_run[qi] * o_scale);
                    #pragma unroll
                    for (int dp = 0; dp < DP; ++dp)
                        #pragma unroll
                        for (int dj = 0; dj < 8; ++dj) o_acc[qi][dp][dj] *= o_scale;
                }
                tile_scale[qi] =
                    valid_tile
                        ? softmax_exp2(fmaxf(local_tile_m - next_m, -256.0f) * kLog2e)
                        : 0.0f;
                m_run[qi] = next_m;
                if (first_valid) row_init[qi] = true;
            } else {
                tile_m -= kProbU8Offset;
                const bool first_valid = !row_init[qi] && valid_tile;
                const float m_prev = m_run[qi];
                const bool update_max = first_valid || (valid_tile && (tile_m > m_prev));
                const float next_m = update_max ? (tile_m + kSoftmaxHeadroom) : m_prev;
                if (__any(update_max)) {
                    const float o_scale = first_valid ? 0.0f : softmax_exp2(m_prev - next_m);
                    d_run[qi] = first_valid ? 0.0f : (d_run[qi] * o_scale);
                    #pragma unroll
                    for (int dp = 0; dp < DP; ++dp)
                        #pragma unroll
                        for (int dj = 0; dj < 8; ++dj) o_acc[qi][dp][dj] *= o_scale;
                }
                tile_scale[qi] = valid_tile ? softmax_exp2(tile_m - next_m) : 0.0f;
                m_run[qi] = next_m;
                if (first_valid) row_init[qi] = true;
                neg_m = -tile_m;
            }

            float pv_f[KN];
            #pragma unroll
            for (int e = 0; e < KN; ++e) {
                if constexpr (kTrackedKeep && kNaturalUnits) {
                    pv_f[e] = ((keep_mask >> e) & 1u)
                                  ? softmax_exp2(fmaf(fmaxf(scores[e] - local_tile_m, -256.0f),
                                                      kLog2e, kProbU8Offset))
                                  : 0.0f;
                } else if constexpr (kTrackedKeep) {
                    // Unmasked tail tile: use the same scores[e] + neg_m formulation as
                    // interior tiles so extreme scales weight boundary and interior keys identically.
                    pv_f[e] = ((keep_mask >> e) & 1u) ? softmax_exp2(scores[e] + neg_m) : 0.0f;
                } else if constexpr (kNaturalUnits) {
                    pv_f[e] = softmax_exp2(
                        fmaf(fmaxf(scores[e] - local_tile_m, -256.0f), kLog2e, kProbU8Offset));
                } else {
                    pv_f[e] = softmax_exp2(scores[e] + neg_m);
                }
            }
            p_lo[qi] = rdna2_pack_u8x4_f32(pv_f[0], pv_f[1], pv_f[2], pv_f[3]);
            uint32_t s_p = rdna2_sad_u8(p_lo[qi], 0u);
            if constexpr (KN == 8) {
                p_hi[qi] = rdna2_pack_u8x4_f32(pv_f[4], pv_f[5], pv_f[6], pv_f[7]);
                s_p = rdna2_sad_u8(p_hi[qi], s_p);
            } else {
                p_hi[qi] = 0u;
            }
            const uint32_t sum_p = rdna2_subwarp8_sum_u32(s_p);
            tile_sum_p[qi] = static_cast<int32_t>(sum_p);
            d_run[qi] = fmaf(static_cast<float>(sum_p), tile_scale[qi], d_run[qi]);
            rdna2_attn_sched_barrier();
        }

        // Store wave-private P_u8[K4][MQ] in LDS (lockstep within wave32 -> no s_barrier).
        // Replaces 128 ds_bpermute_b32 shuffles with single 8-way-broadcast ds_read_b128s.
        if constexpr (QM == 4) {
            *reinterpret_cast<uint4*>(&sP[wave][lk][lq * 4]) =
                make_uint4(p_lo[0], p_lo[1], p_lo[2], p_lo[3]);
            if constexpr (KN == 8) {
                *reinterpret_cast<uint4*>(&sP[wave][8 + lk][lq * 4]) =
                    make_uint4(p_hi[0], p_hi[1], p_hi[2], p_hi[3]);
            }
        } else {
            *reinterpret_cast<uint2*>(&sP[wave][lk][lq * 2]) = make_uint2(p_lo[0], p_lo[1]);
            if constexpr (KN == 8) {
                *reinterpret_cast<uint2*>(&sP[wave][8 + lk][lq * 2]) =
                    make_uint2(p_hi[0], p_hi[1]);
            }
        }
        // Ensure wave-local sP stores are ordered before broadcast reads.
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

        if constexpr (kShareKV) {
            rdna2_attn_lds_barrier();
        }

        // 3) Value matmul: O[QM, HD] += (P_u8[QM, BK] @ (V_s8[BK, HD] + 128) - 128 * sum_p) * tile_scale.
        // Broadcast ds_read_b128 on wave-private sP + conflict-free ds_read_b128 on sV,
        // software-pipelined k4 += 2 -> 0 ds_bpermute, 0 bank conflicts, 0 VGPR spills.
        #pragma unroll
        for (int dp = 0; dp < DP; ++dp) {
            const int d0 = dp * 64 + lk * 4;
            const int d1 = dp * 64 + 32 + lk * 4;
            uint32_t pv[QM][8];
            #pragma unroll
            for (int qi = 0; qi < QM; ++qi)
                #pragma unroll
                for (int dj = 0; dj < 8; ++dj) pv[qi][dj] = 0u;

            auto load_pv64 = [&](int k4, uint32_t* pw, uint32_t* vv) {
                const int swz = (k4 & 12) << 1;
                if constexpr (QM == 4) {
                    const uint4 p4 = *reinterpret_cast<const uint4*>(&sP[wave][k4][lq * 4]);
                    pw[0] = p4.x; pw[1] = p4.y; pw[2] = p4.z; pw[3] = p4.w;
                } else {
                    const uint2 p2 = *reinterpret_cast<const uint2*>(&sP[wave][k4][lq * 2]);
                    pw[0] = p2.x; pw[1] = p2.y;
                }
                const uint4 v_lo = *reinterpret_cast<const uint4*>(&sV[k4][d0 ^ swz]);
                const uint4 v_hi = *reinterpret_cast<const uint4*>(&sV[k4][d1 ^ swz]);
                vv[0] = v_lo.x; vv[1] = v_lo.y; vv[2] = v_lo.z; vv[3] = v_lo.w;
                vv[4] = v_hi.x; vv[5] = v_hi.y; vv[6] = v_hi.z; vv[7] = v_hi.w;
            };

            #pragma nounroll
            for (int k4 = 0; k4 < K4; k4 += 2) {
                uint32_t pw0[QM], vv0[8];
                uint32_t pw1[QM], vv1[8];
                load_pv64(k4 + 0, pw0, vv0);
                load_pv64(k4 + 1, pw1, vv1);
                rdna2_attn_sched_barrier();
                #pragma unroll
                for (int qi = 0; qi < QM; ++qi)
                    #pragma unroll
                    for (int dj = 0; dj < 8; ++dj) pv[qi][dj] = dot4_u8(pw0[qi], vv0[dj], pv[qi][dj]);
                #pragma unroll
                for (int qi = 0; qi < QM; ++qi)
                    #pragma unroll
                    for (int dj = 0; dj < 8; ++dj) pv[qi][dj] = dot4_u8(pw1[qi], vv1[dj], pv[qi][dj]);
                rdna2_attn_sched_barrier();
            }

            #pragma unroll
            for (int qi = 0; qi < QM; ++qi) {
                const int32_t bias_sub = tile_sum_p[qi] << 7;
                const float ts = tile_scale[qi];
                #pragma unroll
                for (int dj = 0; dj < 8; ++dj) {
                    const int32_t exact_pv = static_cast<int32_t>(pv[qi][dj]) - bias_sub;
                    o_acc[qi][dp][dj] = fmaf(static_cast<float>(exact_pv), ts, o_acc[qi][dp][dj]);
                }
            }
            rdna2_attn_sched_barrier();
        }
        rdna2_attn_lds_barrier();
    };

    if constexpr (kDirectKey) {
        for (int iter = 0; iter < num_kv_blocks; ++iter) {
            if (!(smem_mask_valid[iter * 2] | smem_mask_valid[iter * 2 + 1])) continue;
            process_tile(std::true_type{}, iter);
        }
    } else if constexpr (kPreparedKey) {
        for (int iter = 0; iter < num_kv_blocks; ++iter) {
            const uint32_t bits = __float_as_uint(key_mask[num_kv_blocks * BK + iter]);
            if (bits == 0xff800000u) continue;
            process_tile(std::true_type{}, iter);
        }
    } else if constexpr (kCustomMask) {
        for (int iter = 0; iter < num_kv_blocks; ++iter) {
            process_tile(std::true_type{}, iter);
        }
    } else {
        const int interior = (sm_scale >= 0.0f) ? (kv_len / BK) : 0;
        int iter = 0;
        for (; iter < interior; ++iter) process_tile(std::false_type{}, iter);
        for (; iter < num_kv_blocks; ++iter) process_tile(std::true_type{}, iter);
    }

    // 4) Final normalization & coalesced 4-element store.
    if constexpr (kCustomMask) {
        #pragma unroll
        for (int qi = 0; qi < QM; ++qi) {
            int any = row_valid[qi] ? 1 : 0;
            any |= __shfl_xor(any, 4, 8);
            any |= __shfl_xor(any, 2, 8);
            any |= __shfl_xor(any, 1, 8);
            row_valid[qi] = any != 0;
        }
    }

    const float* v_scale_head =
        v_scale + (static_cast<int64_t>(batch) * (num_qo_heads / num_kv_groups) + kv_head) * HD;

    float vsc_lo[DP][4], vsc_hi[DP][4];
    #pragma unroll
    for (int dp = 0; dp < DP; ++dp) {
        const float4 lo = *reinterpret_cast<const float4*>(v_scale_head + dp * 64 + lk * 4);
        const float4 hi = *reinterpret_cast<const float4*>(v_scale_head + dp * 64 + 32 + lk * 4);
        vsc_lo[dp][0] = lo.x; vsc_lo[dp][1] = lo.y; vsc_lo[dp][2] = lo.z; vsc_lo[dp][3] = lo.w;
        vsc_hi[dp][0] = hi.x; vsc_hi[dp][1] = hi.y; vsc_hi[dp][2] = hi.z; vsc_hi[dp][3] = hi.w;
    }

    #pragma unroll
    for (int qi = 0; qi < QM; ++qi) {
        const int gq = q_idx[qi];
        if (gq >= qo_len) continue;
        const float inv_d = row_valid[qi] ? (1.0f / d_run[qi]) : 0.0f;
        OutT* row = o + static_cast<int64_t>(batch) * o_stride_b +
                    static_cast<int64_t>(head) * o_stride_h +
                    static_cast<int64_t>(gq) * o_stride_n;
        #pragma unroll
        for (int dp = 0; dp < DP; ++dp) {
            rdna2_attn_store4<OutT>(
                row + dp * 64 + lk * 4,
                o_acc[qi][dp][0] * vsc_lo[dp][0] * inv_d,
                o_acc[qi][dp][1] * vsc_lo[dp][1] * inv_d,
                o_acc[qi][dp][2] * vsc_lo[dp][2] * inv_d,
                o_acc[qi][dp][3] * vsc_lo[dp][3] * inv_d);
            rdna2_attn_store4<OutT>(
                row + dp * 64 + 32 + lk * 4,
                o_acc[qi][dp][4] * vsc_hi[dp][0] * inv_d,
                o_acc[qi][dp][5] * vsc_hi[dp][1] * inv_d,
                o_acc[qi][dp][6] * vsc_hi[dp][2] * inv_d,
                o_acc[qi][dp][7] * vsc_hi[dp][3] * inv_d);
        }
    }
}

template <int HD, MaskMode kMask, typename OutT>
void launch_rdna2_dense_one(
    const int8_t* q, const int8_t* k, const int8_t* v, OutT* o, const float* q_scale,
    const float* k_scale, const float* v_scale, const void* mask, int64_t mask_stride_b,
    int64_t mask_stride_h, int64_t mask_stride_q, int64_t mask_stride_k, int mask_dtype_code,
    int batch, int qo_len, int kv_len, int qo_len_padded, int num_qo_heads,
    int k_groups_per_head, int num_kv_groups, int64_t q_stride_b, int64_t q_stride_h,
    int64_t k_stride_b, int64_t k_stride_h, int64_t v_stride_b, int64_t v_stride_h,
    int64_t v_stride_d, int64_t o_stride_b, int64_t o_stride_h, int64_t o_stride_n,
    float sm_scale, hipStream_t stream) {

    constexpr int BQ = (HD == 256) ? 64 : 128;
    constexpr int BK = 64;
    constexpr int WAVES = 8;
    const dim3 grid(div_ceil_host(qo_len, BQ), num_qo_heads, batch);
    int8_attn_rdna2_kernel<HD, BQ, BK, WAVES, kMask, OutT>
        <<<grid, WAVES * 32, 0, stream>>>(
            q, k, v, o, q_scale, k_scale, v_scale, mask, mask_stride_b, mask_stride_h,
            mask_stride_q, mask_stride_k, mask_dtype_code, qo_len, kv_len, qo_len_padded,
            k_groups_per_head, num_kv_groups, q_stride_b, q_stride_h, k_stride_b, k_stride_h,
            v_stride_b, v_stride_h, v_stride_d, o_stride_b, o_stride_h, o_stride_n, sm_scale);
}

inline void launch_sage_int8_attn_rdna2(
    const int8_t* qi, const int8_t* ki, const int8_t* vi, void* o, const float* qs,
    const float* ks, const float* vs, const void* mask, int64_t mask_stride_b,
    int64_t mask_stride_h, int64_t mask_stride_q, int64_t mask_stride_k, int mask_dtype_code,
    int batch, int qo_len, int kv_len, int qo_len_padded, int num_qo_heads, int num_kv_groups,
    int head_dim, int k_groups_per_head, int64_t q_stride_b, int64_t q_stride_h,
    int64_t k_stride_b, int64_t k_stride_h, int64_t v_stride_b, int64_t v_stride_h,
    int64_t v_stride_d, int64_t o_stride_b, int64_t o_stride_h, int64_t o_stride_n,
    float sm_scale, int output_dtype_code, hipStream_t stream) {

#define RDNA2_SAGE_LAUNCH(HD, MM, OUT)                                                            \
    launch_rdna2_dense_one<HD, MM, OUT>(                                                          \
        qi, ki, vi, static_cast<OUT*>(o), qs, ks, vs, mask, mask_stride_b, mask_stride_h,         \
        mask_stride_q, mask_stride_k, mask_dtype_code, batch, qo_len, kv_len, qo_len_padded,      \
        num_qo_heads, k_groups_per_head, num_kv_groups, q_stride_b, q_stride_h, k_stride_b,       \
        k_stride_h, v_stride_b, v_stride_h, v_stride_d, o_stride_b, o_stride_h, o_stride_n,       \
        sm_scale, stream)

#define RDNA2_SAGE_OUT(HD, MM)                                                                    \
    do {                                                                                          \
        if (output_dtype_code == 1) {                                                             \
            RDNA2_SAGE_LAUNCH(HD, MM, __half);                                                    \
        } else {                                                                                  \
            RDNA2_SAGE_LAUNCH(HD, MM, __bf16);                                                    \
        }                                                                                         \
    } while (0)

#define RDNA2_SAGE_MASK(HD)                                                                       \
    do {                                                                                          \
        if (mask != nullptr && mask_dtype_code == 8) {                                            \
            if (qo_len <= 256) { RDNA2_SAGE_OUT(HD, MaskMode::kPreparedDenseBF16Short); }         \
            else { RDNA2_SAGE_OUT(HD, MaskMode::kPreparedDenseBF16); }                            \
        } else if (mask != nullptr && mask_dtype_code == 9) {                                     \
            if (qo_len <= 256) { RDNA2_SAGE_OUT(HD, MaskMode::kPreparedDenseF16Short); }          \
            else { RDNA2_SAGE_OUT(HD, MaskMode::kPreparedDenseF16); }                             \
        } else if (mask != nullptr && mask_dtype_code == 7) {                                     \
            RDNA2_SAGE_OUT(HD, MaskMode::kPreparedDenseBool);                                     \
        } else if (mask != nullptr && mask_dtype_code == 5) {                                     \
            RDNA2_SAGE_OUT(HD, MaskMode::kPreparedDense);                                         \
        } else if (mask != nullptr && mask_dtype_code == 4) {                                     \
            RDNA2_SAGE_OUT(HD, MaskMode::kPreparedKey);                                           \
        } else if (mask != nullptr) {                                                             \
            if (HD <= 128 && (mask_stride_q == 0 || qo_len == 1) && qo_len <= 256 &&              \
                kv_len > 64 && kv_len <= kMaxDirectKeyLength) {                                   \
                RDNA2_SAGE_OUT(HD, MaskMode::kDirectKey);                                         \
            } else {                                                                              \
                RDNA2_SAGE_OUT(HD, MaskMode::kCustom);                                            \
            }                                                                                     \
        } else {                                                                                  \
            RDNA2_SAGE_OUT(HD, MaskMode::kNone);                                                  \
        }                                                                                         \
    } while (0)

    switch (head_dim) {
        case 64: RDNA2_SAGE_MASK(64); break;
        case 128: RDNA2_SAGE_MASK(128); break;
        case 256: RDNA2_SAGE_MASK(256); break;
        default:
            throw std::runtime_error("sage int8 attention (RDNA2): unsupported head_dim " +
                                     std::to_string(head_dim));
    }

#undef RDNA2_SAGE_MASK
#undef RDNA2_SAGE_OUT
#undef RDNA2_SAGE_LAUNCH
}

}  // namespace comfy::hip_backend::sage
