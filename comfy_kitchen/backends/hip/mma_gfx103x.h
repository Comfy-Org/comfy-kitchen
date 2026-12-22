// SPDX-FileCopyrightText: Copyright (c) 2024 SageAttention team.
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#else
#error "mma_gfx10.h is only intended for ROCm/HIP."
#endif

#include <cstdint>
#include <type_traits>

namespace sageattn_gfx10 {

// Q/K quantizer scale granularity and the factor folding softmax's base-2
// conversion into Q's scale. Outside the __GFX10__ guard because the tile body
// below and the non-gated quantizer both need them on every arch.
constexpr int MIN_BLK_Q = 32;
constexpr int MIN_BLK_K = 16;
constexpr float kLog2e = 1.4426950408889634f;

typedef _Float16 v4h __attribute__((ext_vector_type(4)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int sdot4_i32_i8(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, true);
}

__device__ __forceinline__ float fdot2_f32_f16(unsigned a, unsigned b, float c) {
    return __builtin_amdgcn_fdot2(
        *reinterpret_cast<const v2h*>(&a), *reinterpret_cast<const v2h*>(&b), c, true);
}

__device__ __forceinline__ int load_i8_quad(const int8_t* p) {
    return *reinterpret_cast<const int*>(p);
}

__device__ __forceinline__ int8_t gfx10_q8_round(float x) {
    x += (x >= 0.0f) ? 0.5f : -0.5f;
    int i = static_cast<int>(x);
    if (i > 127) i = 127;
    if (i < -128) i = -128;
    return static_cast<int8_t>(i);
}

__device__ __forceinline__ int gfx10_q8_pack(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<int>(a) & 0xff) | ((static_cast<int>(b) & 0xff) << 8) |
           ((static_cast<int>(c) & 0xff) << 16) | ((static_cast<int>(d) & 0xff) << 24);
}

__device__ __forceinline__ float gfx10_q8_2f(unsigned raw_half, bool bf16) {
    if (bf16) {
        __hip_bfloat16 b = *reinterpret_cast<const __hip_bfloat16*>(&raw_half);
        return __bfloat162float(b);
    }
    __half h = *reinterpret_cast<const __half*>(&raw_half);
    return __half2float(h);
}

template <typename ODT> __device__ __forceinline__ ODT gfx10_out_convert(float v);
template <> __device__ __forceinline__ __half gfx10_out_convert<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __hip_bfloat16 gfx10_out_convert<__hip_bfloat16>(float v) { return __float2bfloat16(v); }

// ---------------------------------------------------------------------------
// Attention masks
//
// Representations are shared with the WMMA backend: the same
// sage_prepare_key_mask / sage_prepare_dense_mask producers fill them. A
// dropped key is never evaluated, and a fully masked row yields exact zero.
//
// Dense layouts pack a 16-query by 64-key tile into 1024 slots (or 32 keep-bit
// words) in the WMMA accumulator's key order:
//   dense value slot = q_local * 8 + (k % 8) + ((k / 8 % 2) << 7) + (k / 16 << 8)
//   dense keep word  = q_local + 16 * (k / 8 % 2), bit (k / 16) * 8 + (k % 8)
// ---------------------------------------------------------------------------
// Values match sage_attention.py and the WMMA backend's MaskMode; plain ints
// because the mode is a template argument.
namespace MaskMode {
constexpr int kNone = 0;
constexpr int kRaw = 2;
constexpr int kPreparedKey = 4;
constexpr int kPreparedDense = 5;
constexpr int kPreparedDenseBool = 7;
constexpr int kPreparedDenseBF16 = 8;
constexpr int kPreparedDenseF16 = 9;
}  // namespace MaskMode

// Producer tile dims (64 keys, 16 queries for dense), shared with WMMA.
constexpr int kGfx10TileK = 64;
constexpr int kGfx10TileQ = 16;
constexpr int kGfx10DenseSlot = 1024;
constexpr int kGfx10BoolWord = 32;

// Stand-in for a dropped key's score; only reaches fmaxf, so any finite value
// below every real score works.
constexpr float kGfx10MaskedScore = -3.0e38f;

// -ffast-math implies -ffinite-math-only, which lets the optimizer delete a
// float branch testing for this sentinel, so the test runs on raw bits. Same
// rule as mask_keep() in sage_attention/int8_attn.hip.
__device__ __forceinline__ bool gfx10_bits_dropped(uint32_t bits, uint32_t exponent) {
    return (bits & exponent) == exponent;
}

// Reads one raw (unprepared) mask element. False means dropped; otherwise bias
// is in natural units and the caller scales it.
__device__ __forceinline__ bool gfx10_raw_mask_bias(
    const void* mask, int64_t offset, int dtype_code, float& bias) {
    if (dtype_code == 3) {
        bias = 0.0f;
        return static_cast<const uint8_t*>(mask)[offset] != 0;
    }
    if (dtype_code == 0) {
        const uint32_t bits = static_cast<const uint32_t*>(mask)[offset];
        if (gfx10_bits_dropped(bits, 0x7F800000u)) return false;
        bias = __uint_as_float(bits);
        return true;
    }
    const uint16_t bits = static_cast<const uint16_t*>(mask)[offset];
    if (dtype_code == 1) {
        if (gfx10_bits_dropped(bits, 0x7C00u)) return false;
        bias = __half2float(*reinterpret_cast<const __half*>(&bits));
        return true;
    }
    if (gfx10_bits_dropped(bits, 0x7F80u)) return false;
    bias = static_cast<float>(*reinterpret_cast<const __bf16*>(&bits));
    return true;
}

// 16-bit dense biases stay in natural units, matching the raw 16-bit read.
template <bool Bf16>
__device__ __forceinline__ bool gfx10_dense16_mask_bias(uint16_t bits, float& bias) {
    const uint16_t exponent = Bf16 ? 0x7F80u : 0x7C00u;
    if (gfx10_bits_dropped(bits, exponent)) return false;
    bias = Bf16 ? static_cast<float>(__uint_as_float(static_cast<uint32_t>(bits) << 16))
                : __half2float(*reinterpret_cast<const __half*>(&bits));
    return true;
}

__device__ __forceinline__ bool gfx10_dense32_mask_bias(uint32_t bits, float& bias) {
    if (gfx10_bits_dropped(bits, 0x7F800000u)) return false;
    bias = __uint_as_float(bits);
    return true;
}

// Index of a (batch, head, query, key-tile) inside a prepared mask; prepared
// buffers are contiguous, so the pitch follows from the tile counts.
__device__ __forceinline__ int64_t gfx10_mask_row(
    int64_t batch, int64_t head, int64_t mask_batch, int64_t mask_heads,
    int64_t q_tiles, int64_t k_tiles, int64_t q_index, int64_t k_index) {
    const int64_t b = (mask_batch == 1) ? 0 : batch;
    const int64_t h = (mask_heads == 1) ? 0 : head;
    return ((b * mask_heads + h) * q_tiles + (q_index / kGfx10TileQ)) * k_tiles +
           (k_index / kGfx10TileK);
}

// One (query, key) lookup against any shared representation. `bias` is written
// only when kept, in the base-two log domain the softmax runs in.
__device__ __forceinline__ bool gfx10_mask_lookup(
    int mode, const void* mask, int dtype_code,
    int64_t stride_b, int64_t stride_h, int64_t stride_q, int64_t stride_k,
    int64_t batch, int64_t head, int64_t q_index, int64_t k_index,
    int64_t mask_batch, int64_t mask_heads, int64_t q_tiles, int64_t k_tiles,
    int64_t k_row_pitch, float log2e, float& bias) {
    switch (mode) {
        case MaskMode::kRaw: {
            // Clamp batch/head to the mask's own extents so a broadcast
            // [1,1,...] mask does not read past its row; the strides already
            // encode the broadcast.
            const int64_t mb = (mask_batch == 1) ? 0 : batch;
            const int64_t mh = (mask_heads == 1) ? 0 : head;
            const bool keep = gfx10_raw_mask_bias(
                mask,
                mb * stride_b + mh * stride_h + q_index * stride_q + k_index * stride_k,
                dtype_code, bias);
            if (keep) bias *= log2e;
            return keep;
        }
        case MaskMode::kPreparedKey: {
            // One row per (batch, head): k_tiles * 64 key biases followed by one
            // descriptor per tile (-inf if the tile kept nothing, so an empty
            // tile is one test to skip). Clamp batch/head to the mask's extents
            // so a broadcast mask does not read past its row.
            const int64_t mb = (mask_batch == 1) ? 0 : batch;
            const int64_t mh = (mask_heads == 1) ? 0 : head;
            const float* row = static_cast<const float*>(mask) +
                               (mb * mask_heads + mh) * k_row_pitch;
            const int64_t tile = k_index / kGfx10TileK;
            if (gfx10_bits_dropped(__float_as_uint(row[k_tiles * kGfx10TileK + tile]),
                                   0x7F800000u)) {
                return false;
            }
            return gfx10_dense32_mask_bias(
                __float_as_uint(row[tile * kGfx10TileK + (k_index % kGfx10TileK)]), bias);
        }
        case MaskMode::kPreparedDenseBool: {
            // 32 words per tile; word = q_local + 16 * (k/8 % 2),
            // bit = (k/16) * 8 + k%8.
            const int64_t k_local = k_index % kGfx10TileK;
            const int64_t word =
                gfx10_mask_row(batch, head, mask_batch, mask_heads, q_tiles, k_tiles,
                               q_index, k_index) * kGfx10BoolWord +
                (q_index % kGfx10TileQ) + 16 * ((k_local / 8) % 2);
            const int bit = static_cast<int>((k_local / 16) * 8 + (k_local % 8));
            if ((static_cast<const uint32_t*>(mask)[word] >> bit) & 1u) {
                bias = 0.0f;
                return true;
            }
            return false;
        }
        default: {
            // 1024 slots per tile; slot = q_local * 8 + (k%8) +
            // ((k/8%2) << 7) + (k/16 << 8).
            const int64_t k_local = k_index % kGfx10TileK;
            const int64_t slot =
                gfx10_mask_row(batch, head, mask_batch, mask_heads, q_tiles, k_tiles,
                               q_index, k_index) * kGfx10DenseSlot +
                (q_index % kGfx10TileQ) * 8 + (k_local % 8) + ((k_local / 8 % 2) << 7) +
                ((k_local / 16) << 8);
            if (mode == MaskMode::kPreparedDenseBF16) {
                const bool keep = gfx10_dense16_mask_bias<true>(
                    static_cast<const uint16_t*>(mask)[slot], bias);
                if (keep) bias *= log2e;
                return keep;
            }
            if (mode == MaskMode::kPreparedDenseF16) {
                const bool keep = gfx10_dense16_mask_bias<false>(
                    static_cast<const uint16_t*>(mask)[slot], bias);
                if (keep) bias *= log2e;
                return keep;
            }
            // The fp32 producer already scaled by log2(e) when it packed.
            return gfx10_dense32_mask_bias(static_cast<const uint32_t*>(mask)[slot], bias);
        }
    }
}

// MaskMode selects a mask representation and, for kRaw, the operand dtype. A
// template parameter so lookups cost no branch in the register-bound inner loop.
template <int HD, bool ISC, int BN, int BM, typename ODT, int TM = 2, bool INQ = false,
          int MASK = MaskMode::kNone, int MASK_DTYPE = 0>
__global__ __attribute__((amdgpu_waves_per_eu(2))) __launch_bounds__(BM, 1) void attn_kernel_i8q_f16pv_tiled_pv(
    const int8_t* __restrict__ q, const int8_t* __restrict__ k,
    const __half* __restrict__ v, ODT* __restrict__ out,
    const float* __restrict__ q_scale, const float* __restrict__ k_scale,
    int64_t batch, int64_t qo_len, int64_t kv_len,
    int64_t q_heads, int64_t kv_heads,
    int64_t q_stride_b, int64_t q_stride_n, int64_t q_stride_h,
    int64_t k_stride_b, int64_t k_stride_n, int64_t k_stride_h,
    int64_t v_stride_b, int64_t v_stride_n, int64_t v_stride_h,
    int64_t o_stride_b, int64_t o_stride_n, int64_t o_stride_h,
    int64_t qs_stride_b, int64_t qs_stride_h,
    int64_t ks_stride_b, int64_t ks_stride_h,
    const void* __restrict__ q_fp, int q_src_bf16, float sm_scale_log2e,
    const void* __restrict__ mask = nullptr,
    int64_t mask_stride_b = 0, int64_t mask_stride_h = 0,
    int64_t mask_stride_q = 0, int64_t mask_stride_k = 0,
    int64_t mask_batch = 1, int64_t mask_heads = 1, int64_t mask_q_tiles = 1,
    int64_t mask_k_tiles = 1, int64_t mask_k_row_pitch = 0) {
#if defined(__GFX10__)
    constexpr bool kMasked = MASK != MaskMode::kNone;
    constexpr int QUADS = HD / 4;
    constexpr int NTHREAD = BM;
    constexpr int K_STRIDE = HD;
    constexpr int V_STRIDE = BN;
    constexpr int KS_TOTAL = BN * K_STRIDE;
    constexpr int VS_TOTAL = HD * V_STRIDE;
    constexpr int VDSW = 8;

    constexpr int TD = HD / TM;
    constexpr int NROWG = BM / TM;
    constexpr int NDMG = HD / TD;
    static_assert(NROWG * NDMG == NTHREAD, "lane tiling must fill the block");
    static_assert(NROWG * NDMG == BM, "lane tiling must fill the block");
    static_assert(BN % 2 == 0, "BN must be even");
    static_assert(KS_TOTAL * 2 + VS_TOTAL * 2 * (int)sizeof(__half)
                  + BM * BN * (int)sizeof(__half)
                  + BM * 2 * (int)sizeof(float) <= 49152, "LDS budget");

    __shared__ __attribute__((aligned(32))) int8_t k_buf[2][KS_TOTAL];
    __shared__ __attribute__((aligned(32))) __half v_buf[2][VS_TOTAL];
    __shared__ __attribute__((aligned(32))) __half p_buf[BN * BM];
    __shared__ __attribute__((aligned(32))) float alpha_buf[BM];
    __shared__ __attribute__((aligned(32))) float l_buf[BM];

    const int tid = threadIdx.x;
    const int64_t m = blockIdx.x * BM + tid;
    // NTHREAD == BM, so this is `m % BM` without the 64-bit modulo.
    const int mloc = tid;
    const int64_t b = blockIdx.z;
    const int64_t h = blockIdx.y;
    const int64_t kvh = h / (q_heads / kv_heads);
    const bool valid = (m < qo_len) && (h < q_heads);

    float qsv;
    int q_reg[QUADS];
    if constexpr (INQ) {
        #pragma unroll
        for (int dq = 0; dq < QUADS; ++dq) q_reg[dq] = 0;
        const int64_t qb = b * q_stride_b + h * q_stride_h;
        float row_amax = 1e-7f;
        if (valid) {
            const char* qrow = reinterpret_cast<const char*>(q_fp) + (qb + m * q_stride_n) * 2;
            constexpr int NW = HD / 2;
            #pragma unroll
            for (int x = 0; x < NW; ++x) {
                const unsigned u = reinterpret_cast<const unsigned*>(qrow)[x];
                const float f0 = gfx10_q8_2f(u & 0xffffu, q_src_bf16 != 0);
                const float f1 = gfx10_q8_2f(u >> 16, q_src_bf16 != 0);
                row_amax = fmaxf(row_amax, fabsf(f0));
                row_amax = fmaxf(row_amax, fabsf(f1));
            }
        }

        #pragma unroll
        for (int sh = 1; sh < 32; sh <<= 1)
            row_amax = fmaxf(row_amax, __shfl_xor(row_amax, sh));
        qsv = valid ? (row_amax * (1.0f / 127.0f) * sm_scale_log2e) : 0.0f;
        if (valid) {
            const char* qrow = reinterpret_cast<const char*>(q_fp) + (qb + m * q_stride_n) * 2;
            constexpr int NW = HD / 2;
            const float iscale = 127.0f / row_amax;
            #pragma unroll
            for (int dq = 0; dq < QUADS; ++dq) {
                const unsigned a = reinterpret_cast<const unsigned*>(qrow)[2 * dq];
                const unsigned b_ = reinterpret_cast<const unsigned*>(qrow)[2 * dq + 1];
                const float f0 = gfx10_q8_2f(a & 0xffffu, q_src_bf16 != 0);
                const float f1 = gfx10_q8_2f(a >> 16, q_src_bf16 != 0);
                const float f2 = gfx10_q8_2f(b_ & 0xffffu, q_src_bf16 != 0);
                const float f3 = gfx10_q8_2f(b_ >> 16, q_src_bf16 != 0);
                q_reg[dq] = gfx10_q8_pack(
                    gfx10_q8_round(f0 * iscale), gfx10_q8_round(f1 * iscale),
                    gfx10_q8_round(f2 * iscale), gfx10_q8_round(f3 * iscale));
            }
        } else {
            qsv = 0.0f;
        }
    } else {
        qsv = valid
            ? q_scale[b * qs_stride_b + h * qs_stride_h + static_cast<int>(m / MIN_BLK_Q)] : 0.0f;
        if (valid) {
            const int64_t qb = b * q_stride_b + h * q_stride_h;
            const int8_t* qrow = q + qb + m * q_stride_n;
            #pragma unroll
            for (int dq = 0; dq < QUADS / 4; ++dq) {
                const int4 val = *reinterpret_cast<const int4*>(qrow + dq * 16);
                q_reg[dq * 4 + 0] = val.x;
                q_reg[dq * 4 + 1] = val.y;
                q_reg[dq * 4 + 2] = val.z;
                q_reg[dq * 4 + 3] = val.w;
            }
        } else {
            #pragma unroll
            for (int dq = 0; dq < QUADS; ++dq) q_reg[dq] = 0;
        }
    }

    float acc[TM][TD];
    float row_m = -3.0e38f, row_l = 0.0f;
    #pragma unroll
    for (int u = 0; u < TM; ++u)
        #pragma unroll
        for (int dd = 0; dd < TD; ++dd) acc[u][dd] = 0.0f;

    auto stage_kv = [&](int dst, int64_t kb0) {
        #pragma unroll 1
        for (int i = tid; i < BN * QUADS / 4; i += NTHREAD) {
            const int r = i / (QUADS / 4), ck4 = i % (QUADS / 4);
            const int64_t n = kb0 + r;
            int4 val = make_int4(0, 0, 0, 0);
            if (n < kv_len) {
                const int8_t* src = k + b * k_stride_b + kvh * k_stride_h + n * k_stride_n + ck4 * 16;
                val = *reinterpret_cast<const int4*>(src);
            }
            *reinterpret_cast<int4*>(&k_buf[dst][r * K_STRIDE + ck4 * 16]) = val;
        }
        #pragma unroll 1
        for (int u = 0; u < (HD * BN / VDSW) / NTHREAD; ++u) {
            const int slot = tid + u * NTHREAD;
            if (slot < HD * BN / VDSW) {

                const int n_local = slot % BN;
                const int dg = slot / BN;
                const int64_t n = kb0 + n_local;
                if ((dg * VDSW) < HD) {
                    if (n < kv_len) {
                        const __half* src = v + b * v_stride_b + kvh * v_stride_n + n * v_stride_h + dg * VDSW;
                        int4 val = *reinterpret_cast<const int4*>(src);
                        #pragma unroll
                        for (int jj = 0; jj < VDSW; ++jj)
                            v_buf[dst][(dg * VDSW + jj) * V_STRIDE + n_local] = reinterpret_cast<__half*>(&val)[jj];
                    } else {
                        #pragma unroll
                        for (int jj = 0; jj < VDSW; ++jj)
                            v_buf[dst][(dg * VDSW + jj) * V_STRIDE + n_local] = __half{0};
                    }
                }
            }
        }
    };

    stage_kv(0, 0);
    __syncthreads();

    const int64_t kb_lim = ISC ? min(kv_len, min(qo_len, blockIdx.x * static_cast<int64_t>(BM) + BM)) : kv_len;

    #pragma unroll 1
    for (int64_t kb = 0; kb < kb_lim; kb += BN) {
        const int buf = static_cast<int>((kb / BN) & 1);
        const int64_t nb = kb + BN;

        if (nb < kb_lim) {
            stage_kv(buf ^ 1, nb);
        }

        float scr[BN];
        // Whether each key survives the mask, kept as a flag rather than a
        // score sentinel: under -ffast-math a float compare against a sentinel
        // can be folded away, while a bool stays observable.
        bool keep_b[BN];
        // k_scale is indexed by n / MIN_BLK_K; a key tile spans at most
        // BN / MIN_BLK_K (1 or 2) groups, so load them once per tile. The
        // trailing partial tile (ks_full false) takes the per-key path, since
        // its last group can be one past the end of the scale buffer.
        const bool ks_full = (kb + BN) <= kv_len;
        const int ks_grp0 = static_cast<int>(kb / MIN_BLK_K);
        float ks_c0 = 0.0f, ks_c1 = 0.0f;
        if (ks_full) {
            ks_c0 = k_scale[b * ks_stride_b + kvh * ks_stride_h + ks_grp0];
            if (BN > MIN_BLK_K) ks_c1 = k_scale[b * ks_stride_b + kvh * ks_stride_h + ks_grp0 + 1];
        }
        {
            #pragma unroll
            for (int j0 = 0; j0 < BN; j0 += 4) {
                int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                #pragma unroll
                for (int dq = 0; dq < QUADS; dq += 4) {
                    const int4 k0 = *reinterpret_cast<const int4*>(&k_buf[buf][(j0 + 0) * K_STRIDE + dq * 4]);
                    const int4 k1 = *reinterpret_cast<const int4*>(&k_buf[buf][(j0 + 1) * K_STRIDE + dq * 4]);
                    const int4 k2 = *reinterpret_cast<const int4*>(&k_buf[buf][(j0 + 2) * K_STRIDE + dq * 4]);
                    const int4 k3 = *reinterpret_cast<const int4*>(&k_buf[buf][(j0 + 3) * K_STRIDE + dq * 4]);
                    s0 = sdot4_i32_i8(q_reg[dq + 0], k0.x, s0); s0 = sdot4_i32_i8(q_reg[dq + 1], k0.y, s0);
                    s0 = sdot4_i32_i8(q_reg[dq + 2], k0.z, s0); s0 = sdot4_i32_i8(q_reg[dq + 3], k0.w, s0);
                    s1 = sdot4_i32_i8(q_reg[dq + 0], k1.x, s1); s1 = sdot4_i32_i8(q_reg[dq + 1], k1.y, s1);
                    s1 = sdot4_i32_i8(q_reg[dq + 2], k1.z, s1); s1 = sdot4_i32_i8(q_reg[dq + 3], k1.w, s1);
                    s2 = sdot4_i32_i8(q_reg[dq + 0], k2.x, s2); s2 = sdot4_i32_i8(q_reg[dq + 1], k2.y, s2);
                    s2 = sdot4_i32_i8(q_reg[dq + 2], k2.z, s2); s2 = sdot4_i32_i8(q_reg[dq + 3], k2.w, s2);
                    s3 = sdot4_i32_i8(q_reg[dq + 0], k3.x, s3); s3 = sdot4_i32_i8(q_reg[dq + 1], k3.y, s3);
                    s3 = sdot4_i32_i8(q_reg[dq + 2], k3.z, s3); s3 = sdot4_i32_i8(q_reg[dq + 3], k3.w, s3);
                }
                for (int tj = 0; tj < 4; ++tj) {
                    int s = (tj == 0) ? s0 : (tj == 1) ? s1 : (tj == 2) ? s2 : s3;
                    const int64_t n = kb + j0 + tj;
                    bool keep = valid && !(ISC && n > m) && (n < kv_len);
                    float bias = 0.0f;
                    if (keep && kMasked) {
                        keep = gfx10_mask_lookup(
                            MASK, mask, MASK_DTYPE, mask_stride_b, mask_stride_h,
                            mask_stride_q, mask_stride_k, b, h, m, n, mask_batch,
                            mask_heads, mask_q_tiles, mask_k_tiles, mask_k_row_pitch,
                            kLog2e, bias);
                    }
                    // Only a kept key is scaled: the last tile's padding can
                    // address a group past the end of k_scale.
                    float sc = 0.0f;
                    if (keep) {
                        // (kb + j0 + tj) / MIN_BLK_K; kb is a multiple of BN,
                        // so this equals the original expression.
                        const int g = (j0 + tj) / MIN_BLK_K;
                        const float ksj = ks_full
                            ? (g == 0 ? ks_c0 : ks_c1)
                            : k_scale[b * ks_stride_b + kvh * ks_stride_h + ks_grp0 + g];
                        // Round the scale product before adding the bias rather
                        // than folding into an fma, so a zero-bias mask rounds
                        // the same as one whose bias comes from memory (see
                        // test_hip_compact_dense_bool_matches_float_bias).
                        const float scaled = static_cast<float>(s) * (qsv * ksj);
                        // Bias is in the base-two log domain, matching exp2.
                        sc = scaled + bias;
                    }
                    scr[j0 + tj] = sc;
                    // Both arrays are written on every path: keep_b is
                    // uninitialized per tile, and a stale flag would resurrect
                    // a dropped key with the previous tile's score.
                    keep_b[j0 + tj] = keep;
                }
            }
        }

        float P_al = 1.0f;
        {
            // A dropped key must not raise the running max: a sentinel leaking
            // in would push every real score to -inf.
            float lm = kGfx10MaskedScore;
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                if (keep_b[j]) lm = fmaxf(lm, scr[j]);
            }
            float gm = fmaxf(row_m, lm);
            float alpha = (row_l > 0.0f) ? exp2f(row_m - gm) : 0.0f;
            P_al = alpha;
            row_m = gm;
            row_l *= alpha;
            // Sum the fp16 probabilities that fdot2 consumes, not the fp32
            // values, so the denominator is rounded like the numerator.
            float ps = 0.0f;
            #pragma unroll
            for (int j = 0; j < BN; ++j) {
                // Dropped keys contribute nothing; a fully masked row keeps
                // row_l at 0 and writes a clean zero.
                const __half p16 = __float2half(keep_b[j] ? exp2f(scr[j] - row_m) : 0.0f);
                p_buf[j * BM + mloc] = p16;
                ps += __half2float(p16);
            }
            row_l += ps;
        }
        alpha_buf[mloc] = P_al;
        l_buf[mloc] = row_l;

        __syncthreads();

        {
            const int rg = tid % NROWG;
            const int dgo = tid / NROWG;
            const int r0 = rg * TM;
            #pragma unroll
            for (int u = 0; u < TM; ++u) {
                const float al = alpha_buf[r0 + u];
                #pragma unroll
                for (int dd = 0; dd < TD; ++dd) acc[u][dd] *= al;
            }
            #pragma unroll
            for (int kp = 0; kp < BN / 2; ++kp) {
                const int k = kp * 2;
                unsigned pp[TM];
                #pragma unroll
                for (int up = 0; up < TM / 2; ++up) {

                    const unsigned pk0 = *reinterpret_cast<const unsigned*>(&p_buf[k * BM + r0 + up * 2]);
                    const unsigned pk1 = *reinterpret_cast<const unsigned*>(&p_buf[(k + 1) * BM + r0 + up * 2]);
                    pp[up * 2]     = (pk0 & 0xffffu) | ((pk1 & 0xffffu) << 16);
                    pp[up * 2 + 1] = (pk0 >> 16)      | (pk1 & 0xffff0000u);
                }
                #pragma unroll
                for (int dd = 0; dd < TD; ++dd) {
                    const int d = dgo * TD + dd;
                    const unsigned vv = *reinterpret_cast<const unsigned*>(&v_buf[buf][d * V_STRIDE + k]);
                    #pragma unroll
                    for (int u = 0; u < TM; ++u)
                        acc[u][dd] = fdot2_f32_f16(pp[u], vv, acc[u][dd]);
                }
            }
        }

        __syncthreads();
    }

    {
        const int rg = tid % NROWG;
        const int dgo = tid / NROWG;
        const int r0 = rg * TM;
        #pragma unroll
        for (int u = 0; u < TM; ++u) {
            const int64_t row = blockIdx.x * BM + r0 + u;
            if ((row < qo_len) && (h < q_heads)) {
                // A fully masked row has l == 0 (acc already zero); guard the
                // reciprocal so 0 * inf is not NaN.
                const float l = l_buf[r0 + u];
                const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
                const int64_t base = b * o_stride_b + row * o_stride_n + h * o_stride_h;
                #pragma unroll
                for (int dd = 0; dd < TD; ++dd)
                    out[base + dgo * TD + dd] = gfx10_out_convert<ODT>(acc[u][dd] * inv);
            }
        }
    }
#endif
}

}
