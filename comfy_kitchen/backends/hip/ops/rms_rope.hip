// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Fused RMSNorm + RoPE. Same operand layout as ops/apply_rope.hip. The norm
// reduces over head_dim, the last axis in both the BHND and BNHD layouts, so the
// kernel never has to know which of dim1/dim2 is the sequence.
//
// One block per row, as in ops/adaln.hip, but sized to one row rather than
// adaln's 256 threads: rows are short and numerous, so a wider block would idle.
// The row is re-read for the rotation rather than held in registers, which keeps
// head_dim unbounded.
//
// The normalized value is rounded to x's dtype before the rotation reads it back.
// That is the unfused contract, which every other backend matches.
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "../hadamard.h"   // load_in / dtype codes
#include "../rope_math.h"  // rope_combine / rope_store / round_to

namespace comfy::hip_backend {

constexpr int kRmsRopeThreads = 64;

// q_scale and k_scale need not share x's dtype, so they carry their own code.
// k is optional: rms_rope1 passes nullptr for it.
template <typename T>
__global__ __launch_bounds__(kRmsRopeThreads) void rms_rope_kernel(
    const void* __restrict__ q, const void* __restrict__ k,
    const void* __restrict__ freqs, const void* __restrict__ q_scale,
    const void* __restrict__ k_scale, T* __restrict__ q_out, T* __restrict__ k_out,
    int64_t dim1, int64_t dim2, int head_dim, int rot_dim,
    int64_t fb, int64_t fd1, int64_t fd2,
    int64_t sx_b, int64_t sx_d1, int64_t sx_d2, int64_t sx_d,
    int64_t so_b, int64_t so_d1, int64_t so_d2, int64_t so_d,
    int64_t sf_b, int64_t sf_d1, int64_t sf_d2, int64_t sf_d, int64_t sf_rot,
    int64_t sf_pair,
    int x_code, int f_code, int s_code, float epsilon, bool split_half) {

    __shared__ float red_q[kRmsRopeThreads];
    __shared__ float red_k[kRmsRopeThreads];

    const int t = threadIdx.x;
    const int64_t row = blockIdx.x;
    const int64_t d2 = row % dim2;
    const int64_t d1 = (row / dim2) % dim1;
    const int64_t b = row / (dim2 * dim1);

    // Inputs keep their own strides so a qkv slice is read in place; the outputs
    // are freshly allocated, so they carry their own set.
    const int64_t xoff = b * sx_b + d1 * sx_d1 + d2 * sx_d2;
    const int64_t ooff = b * so_b + d1 * so_d1 + d2 * so_d2;
    const bool has_k = k != nullptr;

    float sq_q = 0.0f;
    float sq_k = 0.0f;
    for (int i = t; i < head_dim; i += kRmsRopeThreads) {
        const float v = load_in(q, xoff + i * sx_d, x_code);
        sq_q += v * v;
        if (has_k) {
            const float w = load_in(k, xoff + i * sx_d, x_code);
            sq_k += w * w;
        }
    }

    red_q[t] = sq_q;
    red_k[t] = sq_k;
    __syncthreads();
    for (int s = kRmsRopeThreads / 2; s > 0; s >>= 1) {
        if (t < s) {
            red_q[t] += red_q[t + s];
            red_k[t] += red_k[t + s];
        }
        __syncthreads();
    }

    const float inv_d = 1.0f / static_cast<float>(head_dim);
    const float rrms_q = rsqrtf(red_q[0] * inv_d + epsilon);
    const float rrms_k = has_k ? rsqrtf(red_k[0] * inv_d + epsilon) : 0.0f;

    const int64_t foff_row = (fb == 1 ? 0 : b) * sf_b + (fd1 == 1 ? 0 : d1) * sf_d1 +
                             (fd2 == 1 ? 0 : d2) * sf_d2;

    // Rotation covers the first rot_dim dims, in split-half pairs (p, p + rot_dim/2);
    // the reduction above always spans the full head_dim.
    const int n_pairs = rot_dim / 2;
    for (int p = t; p < n_pairs; p += kRmsRopeThreads) {
        const int64_t ia = split_half ? p : 2 * p;
        const int64_t ib = split_half ? p + n_pairs : 2 * p + 1;
        const int64_t ia_in = xoff + ia * sx_d;
        const int64_t ib_in = xoff + ib * sx_d;
        const int64_t ia_out = ooff + ia * so_d;
        const int64_t ib_out = ooff + ib * so_d;

        const int64_t foff = foff_row + static_cast<int64_t>(p) * sf_d;
        const float f00 = load_in(freqs, foff, f_code);
        const float f01 = load_in(freqs, foff + sf_pair, f_code);
        const float f10 = load_in(freqs, foff + sf_rot, f_code);
        const float f11 = load_in(freqs, foff + sf_rot + sf_pair, f_code);

        const float sa = load_in(q_scale, ia, s_code);
        const float sb = load_in(q_scale, ib, s_code);
        const float qa = round_to<T>(load_in(q, ia_in, x_code) * rrms_q * sa);
        const float qb = round_to<T>(load_in(q, ib_in, x_code) * rrms_q * sb);
        rope_store<T>(q_out, ia_out, rope_combine(f00, qa, f01, qb, f_code));
        rope_store<T>(q_out, ib_out, rope_combine_b(f10, qa, f11, qb, f_code, split_half));

        if (has_k) {
            const float ta = load_in(k_scale, ia, s_code);
            const float tb = load_in(k_scale, ib, s_code);
            const float ka = round_to<T>(load_in(k, ia_in, x_code) * rrms_k * ta);
            const float kb = round_to<T>(load_in(k, ib_in, x_code) * rrms_k * tb);
            rope_store<T>(k_out, ia_out, rope_combine(f00, ka, f01, kb, f_code));
            rope_store<T>(k_out, ib_out, rope_combine_b(f10, ka, f11, kb, f_code, split_half));
        }
    }

    // Dims past rot_dim are normalized and scaled but never rotated. The store
    // rounds to T, which is the single rounding eager's rms_norm applies. Empty
    // when rot_dim == head_dim.
    for (int d = rot_dim + t; d < head_dim; d += kRmsRopeThreads) {
        const int64_t in = xoff + d * sx_d;
        const int64_t out = ooff + d * so_d;
        rope_store<T>(q_out, out, load_in(q, in, x_code) * rrms_q * load_in(q_scale, d, s_code));
        if (has_k) {
            rope_store<T>(k_out, out, load_in(k, in, x_code) * rrms_k * load_in(k_scale, d, s_code));
        }
    }
}

// On wave32 RDNA, a 128-wide head fits one wave that reproduces the 64-thread
// kernel's reduction tree while several independent
// rows share a workgroup. This removes all workgroup barriers and reduction LDS.
__device__ __forceinline__ float rms_rope_ordered_fmac(float accumulator, float value) {
    asm volatile("v_fmac_f32_e32 %0, %1, %1" : "+v"(accumulator) : "v"(value));
    return accumulator;
}

__device__ __forceinline__ float rms_rope_ordered_add(float lhs, float rhs) {
    float result;
    asm volatile("v_add_f32_e32 %0, %1, %2" : "=v"(result) : "v"(lhs), "v"(rhs));
    return result;
}

// Specialize the common BF16 Q/K, FP32-frequency, BF16-scale, interleaved
// contract so uniform runtime type branches disappear from the hot loop.
template <bool STATIC_BF16_TYPES>
__device__ __forceinline__ float rms_rope_load_x(
    const void* ptr, int64_t index, int code) {
    if constexpr (STATIC_BF16_TYPES) {
        return static_cast<float>(static_cast<const __bf16*>(ptr)[index]);
    }
    return load_in(ptr, index, code);
}

template <bool STATIC_BF16_TYPES>
__device__ __forceinline__ float rms_rope_load_freq(
    const void* ptr, int64_t index, int code) {
    if constexpr (STATIC_BF16_TYPES) {
        return static_cast<const float*>(ptr)[index];
    }
    return load_in(ptr, index, code);
}

template <bool STATIC_BF16_TYPES>
__device__ __forceinline__ float rms_rope_load_scale(
    const void* ptr, int64_t index, int code) {
    if constexpr (STATIC_BF16_TYPES) {
        return static_cast<float>(static_cast<const __bf16*>(ptr)[index]);
    }
    return load_in(ptr, index, code);
}

template <typename T, int ROWS_PER_BLOCK, bool STATIC_BF16_TYPES = false>
__global__ __launch_bounds__(ROWS_PER_BLOCK * 32) void rms_rope_wave32_128_kernel(
    const void* __restrict__ q, const void* __restrict__ k,
    const void* __restrict__ freqs, const void* __restrict__ q_scale,
    const void* __restrict__ k_scale, T* __restrict__ q_out, T* __restrict__ k_out,
    int64_t rows, int64_t dim1, int64_t dim2, int rot_dim,
    int64_t fb, int64_t fd1, int64_t fd2,
    int64_t sx_b, int64_t sx_d1, int64_t sx_d2, int64_t sx_d,
    int64_t so_b, int64_t so_d1, int64_t so_d2, int64_t so_d,
    int64_t sf_b, int64_t sf_d1, int64_t sf_d2, int64_t sf_d, int64_t sf_rot,
    int64_t sf_pair,
    int x_code, int f_code, int s_code, float epsilon, bool split_half) {

    constexpr int kHeadDim = 128;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK + wave;
    if (row >= rows) return;

    const int64_t d2 = row % dim2;
    const int64_t d1 = (row / dim2) % dim1;
    const int64_t b = row / (dim2 * dim1);
    const int64_t xoff = b * sx_b + d1 * sx_d1 + d2 * sx_d2;
    const int64_t ooff = b * so_b + d1 * so_d1 + d2 * so_d2;
    const bool has_k = k != nullptr;

    // Match the original 64-thread reduction association exactly. Each old
    // thread first sums d and d+64; its s=32 partner owns d+32 and d+96.
    const int dims[4] = {lane, lane + 64, lane + 32, lane + 96};
    float sq_q_lo = 0.0f;
    float sq_q_hi = 0.0f;
    float sq_k_lo = 0.0f;
    float sq_k_hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float qv = rms_rope_load_x<STATIC_BF16_TYPES>(
            q, xoff + static_cast<int64_t>(dims[i]) * sx_d, x_code);
        sq_q_lo = rms_rope_ordered_fmac(sq_q_lo, qv);
        if (has_k) {
            const float kv = rms_rope_load_x<STATIC_BF16_TYPES>(
                k, xoff + static_cast<int64_t>(dims[i]) * sx_d, x_code);
            sq_k_lo = rms_rope_ordered_fmac(sq_k_lo, kv);
        }
    }
    #pragma unroll
    for (int i = 2; i < 4; ++i) {
        const float qv = rms_rope_load_x<STATIC_BF16_TYPES>(
            q, xoff + static_cast<int64_t>(dims[i]) * sx_d, x_code);
        sq_q_hi = rms_rope_ordered_fmac(sq_q_hi, qv);
        if (has_k) {
            const float kv = rms_rope_load_x<STATIC_BF16_TYPES>(
                k, xoff + static_cast<int64_t>(dims[i]) * sx_d, x_code);
            sq_k_hi = rms_rope_ordered_fmac(sq_k_hi, kv);
        }
    }

    float sq_q = rms_rope_ordered_add(sq_q_lo, sq_q_hi);
    float sq_k = rms_rope_ordered_add(sq_k_lo, sq_k_hi);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_q = rms_rope_ordered_add(sq_q, __shfl_xor(sq_q, off, 32));
        sq_k = rms_rope_ordered_add(sq_k, __shfl_xor(sq_k, off, 32));
    }
    // Only lane zero's butterfly association is identical to red_[qk][0] in
    // the reference down-tree. Broadcast that result so compiler scheduling of
    // the other lanes cannot create rare one-ULP normalization differences.
    sq_q = __shfl(sq_q, 0, 32);
    sq_k = __shfl(sq_k, 0, 32);

    const float rrms_q = rsqrtf(sq_q * (1.0f / kHeadDim) + epsilon);
    const float rrms_k = has_k ? rsqrtf(sq_k * (1.0f / kHeadDim) + epsilon) : 0.0f;
    const int64_t foff_row = (fb == 1 ? 0 : b) * sf_b +
                             (fd1 == 1 ? 0 : d1) * sf_d1 +
                             (fd2 == 1 ? 0 : d2) * sf_d2;

    const int n_pairs = rot_dim / 2;
    for (int p = lane; p < n_pairs; p += 32) {
        const int64_t ia = STATIC_BF16_TYPES ? 2 * p : (split_half ? p : 2 * p);
        const int64_t ib = STATIC_BF16_TYPES ? 2 * p + 1
                                               : (split_half ? p + n_pairs : 2 * p + 1);
        const int64_t ia_in = xoff + ia * sx_d;
        const int64_t ib_in = xoff + ib * sx_d;
        const int64_t ia_out = ooff + ia * so_d;
        const int64_t ib_out = ooff + ib * so_d;
        const int64_t foff = foff_row + static_cast<int64_t>(p) * sf_d;
        const float f00 = rms_rope_load_freq<STATIC_BF16_TYPES>(freqs, foff, f_code);
        const float f01 = rms_rope_load_freq<STATIC_BF16_TYPES>(freqs, foff + sf_pair, f_code);
        const float f10 = rms_rope_load_freq<STATIC_BF16_TYPES>(freqs, foff + sf_rot, f_code);
        const float f11 = rms_rope_load_freq<STATIC_BF16_TYPES>(
            freqs, foff + sf_rot + sf_pair, f_code);

        const float sa = rms_rope_load_scale<STATIC_BF16_TYPES>(q_scale, ia, s_code);
        const float sb = rms_rope_load_scale<STATIC_BF16_TYPES>(q_scale, ib, s_code);
        const float qa = round_to<T>(
            rms_rope_load_x<STATIC_BF16_TYPES>(q, ia_in, x_code) * rrms_q * sa);
        const float qb = round_to<T>(
            rms_rope_load_x<STATIC_BF16_TYPES>(q, ib_in, x_code) * rrms_q * sb);
        rope_store<T>(q_out, ia_out,
                      rope_combine(f00, qa, f01, qb, f_code));
        rope_store<T>(q_out, ib_out,
                      rope_combine_b(f10, qa, f11, qb, f_code, split_half));

        if (has_k) {
            const float ta = rms_rope_load_scale<STATIC_BF16_TYPES>(k_scale, ia, s_code);
            const float tb = rms_rope_load_scale<STATIC_BF16_TYPES>(k_scale, ib, s_code);
            const float ka = round_to<T>(
                rms_rope_load_x<STATIC_BF16_TYPES>(k, ia_in, x_code) * rrms_k * ta);
            const float kb = round_to<T>(
                rms_rope_load_x<STATIC_BF16_TYPES>(k, ib_in, x_code) * rrms_k * tb);
            rope_store<T>(k_out, ia_out,
                          rope_combine(f00, ka, f01, kb, f_code));
            rope_store<T>(k_out, ib_out,
                          rope_combine_b(f10, ka, f11, kb, f_code, split_half));
        }
    }

    for (int d = rot_dim + lane; d < kHeadDim; d += 32) {
        const int64_t in = xoff + static_cast<int64_t>(d) * sx_d;
        const int64_t out = ooff + static_cast<int64_t>(d) * so_d;
        rope_store<T>(q_out, out,
                      rms_rope_load_x<STATIC_BF16_TYPES>(q, in, x_code) * rrms_q *
                          rms_rope_load_scale<STATIC_BF16_TYPES>(q_scale, d, s_code));
        if (has_k) {
            rope_store<T>(k_out, out,
                          rms_rope_load_x<STATIC_BF16_TYPES>(k, in, x_code) * rrms_k *
                              rms_rope_load_scale<STATIC_BF16_TYPES>(k_scale, d, s_code));
        }
    }
}

inline bool use_rms_rope_wave32_schedule() {
    static const bool selected = [] {
        int device = 0;
        hipDeviceProp_t properties{};
        return hipGetDevice(&device) == hipSuccess &&
            hipGetDeviceProperties(&properties, device) == hipSuccess &&
            properties.warpSize == 32;
    }();
    return selected;
}

// Vectorized path: half/bf16 x with a contiguous head_dim of 64, 128 or 256,
// full rotation and contiguous fp32 [.., rot/2, 2, 2] freqs, for both split-half
// and interleaved pairs. TPR = head_dim / 8 lanes share a row: each lane holds 4
// pairs of q (and k when HasK) in registers, so x is read once, and the norm
// reduces with shuffles. The per-element math and rounding are rms_rope_kernel's;
// only the order of the fp32 square sum differs.
// q_out may alias q (the in-place variant): every lane loads its elements before it
// stores them, and stores no others.
constexpr int kRmsRopeVecThreads = 256;

// 8-byte accesses to half/bf16 storage go through memcpy, not a uint2 lvalue, so no
// access breaks strict aliasing; the alignment the callers already guarantee keeps them
// single 8-byte loads and stores.
template <typename T>
__forceinline__ __device__ void load4(const void* p, int64_t i, float (&o)[4]) {
    T e[4];
    __builtin_memcpy(e, __builtin_assume_aligned(static_cast<const T*>(p) + i, 8), sizeof(e));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (std::is_same_v<T, __half>) {
            o[j] = __half2float(e[j]);
        } else {
            o[j] = static_cast<float>(e[j]);
        }
    }
}

template <typename T>
__forceinline__ __device__ void store4(T* p, int64_t i, const float (&v)[4]) {
    T e[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (std::is_same_v<T, __half>) {
            e[j] = __float2half(v[j]);
        } else {
            e[j] = static_cast<__bf16>(v[j]);
        }
    }
    __builtin_memcpy(__builtin_assume_aligned(p + i, 8), e, sizeof(e));
}

__forceinline__ __device__ void load_freq_mat(
    const void* freqs, int64_t idx, int f_code, float (&m)[4]) {
    if (f_code == 0) {
        const float4 v = *reinterpret_cast<const float4*>(static_cast<const float*>(freqs) + idx);
        m[0] = v.x;
        m[1] = v.y;
        m[2] = v.z;
        m[3] = v.w;
    } else if (f_code == 1) {
        __half e[4];
        __builtin_memcpy(e, __builtin_assume_aligned(static_cast<const __half*>(freqs) + idx, 8), sizeof(e));
        m[0] = __half2float(e[0]);
        m[1] = __half2float(e[1]);
        m[2] = __half2float(e[2]);
        m[3] = __half2float(e[3]);
    } else {
        __bf16 e[4];
        __builtin_memcpy(e, __builtin_assume_aligned(static_cast<const __bf16*>(freqs) + idx, 8), sizeof(e));
        m[0] = static_cast<float>(e[0]);
        m[1] = static_cast<float>(e[1]);
        m[2] = static_cast<float>(e[2]);
        m[3] = static_cast<float>(e[3]);
    }
}

template <typename T, int TPR, bool SplitHalf, bool HasK, bool PartialRot = false>
__global__ __launch_bounds__(kRmsRopeVecThreads) void rms_rope_vec_kernel(
    const void* q, const void* k, const void* __restrict__ freqs,
    const void* __restrict__ q_scale, const void* __restrict__ k_scale, T* q_out, T* k_out,
    int64_t rows, int64_t dim1, int64_t dim2, int rot_dim, int64_t fb, int64_t fd1, int64_t fd2,
    int64_t sx_b, int64_t sx_d1, int64_t sx_d2, int64_t so_b, int64_t so_d1, int64_t so_d2,
    int64_t sf_b, int64_t sf_d1, int64_t sf_d2, int f_code, int s_code, float epsilon) {

    static_assert(!PartialRot || SplitHalf);
    constexpr int kHalf = TPR * 4;
    const int lane = threadIdx.x % TPR;
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * (kRmsRopeVecThreads / TPR) + threadIdx.x / TPR;
    if (row >= rows) return;  // a row's lanes are contiguous, so they leave together

    const int64_t d2 = row % dim2;
    const int64_t d1 = (row / dim2) % dim1;
    const int64_t b = row / (dim2 * dim1);
    const int half_rot = PartialRot ? (rot_dim >> 1) : kHalf;
    const int rot_lanes = half_rot >> 2;
    const bool do_rot = PartialRot ? (lane < rot_lanes) : true;
    const int off_a = SplitHalf
        ? (PartialRot ? (do_rot ? (4 * lane) : (rot_dim + 8 * (lane - rot_lanes))) : (4 * lane))
        : (8 * lane);
    const int off_b = SplitHalf
        ? (PartialRot ? (do_rot ? (off_a + half_rot) : (off_a + 4)) : (off_a + kHalf))
        : (off_a + 4);
    const int64_t x_row = b * sx_b + d1 * sx_d1 + d2 * sx_d2;
    const int64_t o_row = b * so_b + d1 * so_d1 + d2 * so_d2;

    float qa[4], qb[4];
    float ka[4], kb[4];
    if constexpr (SplitHalf) {
        load4<T>(q, x_row + off_a, qa);
        load4<T>(q, x_row + off_b, qb);
        if constexpr (HasK) {
            load4<T>(k, x_row + off_a, ka);
            load4<T>(k, x_row + off_b, kb);
        }
    } else {
        float q0[4], q1[4];
        load4<T>(q, x_row + off_a, q0);
        load4<T>(q, x_row + off_b, q1);
        qa[0] = q0[0]; qb[0] = q0[1];
        qa[1] = q0[2]; qb[1] = q0[3];
        qa[2] = q1[0]; qb[2] = q1[1];
        qa[3] = q1[2]; qb[3] = q1[3];
        if constexpr (HasK) {
            float k0[4], k1[4];
            load4<T>(k, x_row + off_a, k0);
            load4<T>(k, x_row + off_b, k1);
            ka[0] = k0[0]; kb[0] = k0[1];
            ka[1] = k0[2]; kb[1] = k0[3];
            ka[2] = k1[0]; kb[2] = k1[1];
            ka[3] = k1[2]; kb[3] = k1[3];
        }
    }

    float sq_q = 0.0f;
    float sq_k = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sq_q += qa[j] * qa[j] + qb[j] * qb[j];
        if constexpr (HasK) {
            sq_k += ka[j] * ka[j] + kb[j] * kb[j];
        }
    }
#pragma unroll
    for (int off = TPR / 2; off > 0; off >>= 1) {
        sq_q += __shfl_xor(sq_q, off, TPR);
        if constexpr (HasK) {
            sq_k += __shfl_xor(sq_k, off, TPR);
        }
    }
    constexpr float inv_d = 1.0f / static_cast<float>(TPR * 8);
    const float rrms_q = rsqrtf(sq_q * inv_d + epsilon);
    const float rrms_k = HasK ? rsqrtf(sq_k * inv_d + epsilon) : 0.0f;

    // One 2x2 matrix (4 elements) per pair: (f00, f01, f10, f11).
    const int64_t f_base = (fb == 1 ? 0 : b) * sf_b + (fd1 == 1 ? 0 : d1) * sf_d1 +
                           (fd2 == 1 ? 0 : d2) * sf_d2 + static_cast<int64_t>(4 * lane) * 4;

    // Reuse out_a/out_b between q and k to keep VGPR occupancy high; freqs is
    // broadcast across heads so the second read hits L1/scalar cache.
    float out_a[4], out_b[4];
    if (do_rot) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float fr[4];
            load_freq_mat(freqs, f_base + j * 4, f_code, fr);
            const int ia = SplitHalf ? (off_a + j) : (8 * lane + 2 * j);
            const int ib = SplitHalf ? (off_b + j) : (ia + 1);
            const float na = round_to<T>(qa[j] * rrms_q * load_in(q_scale, ia, s_code));
            const float nb = round_to<T>(qb[j] * rrms_q * load_in(q_scale, ib, s_code));
            out_a[j] = rope_combine(fr[0], na, fr[1], nb, f_code);
            out_b[j] = rope_combine_b(fr[2], na, fr[3], nb, f_code, SplitHalf);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out_a[j] = qa[j] * rrms_q * load_in(q_scale, off_a + j, s_code);
            out_b[j] = qb[j] * rrms_q * load_in(q_scale, off_b + j, s_code);
        }
    }
    if constexpr (SplitHalf) {
        store4<T>(q_out, o_row + off_a, out_a);
        store4<T>(q_out, o_row + off_b, out_b);
    } else {
        const float qo0[4] = {out_a[0], out_b[0], out_a[1], out_b[1]};
        const float qo1[4] = {out_a[2], out_b[2], out_a[3], out_b[3]};
        store4<T>(q_out, o_row + off_a, qo0);
        store4<T>(q_out, o_row + off_b, qo1);
    }
    if constexpr (HasK) {
        if (do_rot) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float fr[4];
                load_freq_mat(freqs, f_base + j * 4, f_code, fr);
                const int ia = SplitHalf ? (off_a + j) : (8 * lane + 2 * j);
                const int ib = SplitHalf ? (off_b + j) : (ia + 1);
                const float kna = round_to<T>(ka[j] * rrms_k * load_in(k_scale, ia, s_code));
                const float knb = round_to<T>(kb[j] * rrms_k * load_in(k_scale, ib, s_code));
                out_a[j] = rope_combine(fr[0], kna, fr[1], knb, f_code);
                out_b[j] = rope_combine_b(fr[2], kna, fr[3], knb, f_code, SplitHalf);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out_a[j] = ka[j] * rrms_k * load_in(k_scale, off_a + j, s_code);
                out_b[j] = kb[j] * rrms_k * load_in(k_scale, off_b + j, s_code);
            }
        }
        if constexpr (SplitHalf) {
            store4<T>(k_out, o_row + off_a, out_a);
            store4<T>(k_out, o_row + off_b, out_b);
        } else {
            const float ko0[4] = {out_a[0], out_b[0], out_a[1], out_b[1]};
            const float ko1[4] = {out_a[2], out_b[2], out_a[3], out_b[3]};
            store4<T>(k_out, o_row + off_a, ko0);
            store4<T>(k_out, o_row + off_b, ko1);
        }
    }
}

}  // namespace comfy::hip_backend

extern "C" void launch_rms_rope_kernel(
    const void* q, const void* k, const void* freqs, const void* q_scale, const void* k_scale,
    void* q_out, void* k_out,
    int64_t batch, int64_t dim1, int64_t dim2, int64_t head_dim, int64_t rot_dim,
    int64_t fb, int64_t fd1, int64_t fd2,
    int64_t sx_b, int64_t sx_d1, int64_t sx_d2, int64_t sx_d,
    int64_t so_b, int64_t so_d1, int64_t so_d2, int64_t so_d,
    int64_t sf_b, int64_t sf_d1, int64_t sf_d2, int64_t sf_d, int64_t sf_rot, int64_t sf_pair,
    int x_code, int f_code, int s_code, float epsilon, bool split_half, hipStream_t stream) {

    using namespace comfy::hip_backend;

    const int64_t rows = batch * dim1 * dim2;
    // A zero-block launch is hipErrorInvalidConfiguration, and head_dim == 0 would
    // divide by zero in the reduction.
    if (rows == 0 || head_dim == 0) return;
    // One block per row, and gridDim.x is 32-bit.
    if (rows > 0xffffffffLL) {
        throw std::runtime_error("rms_rope: too many rows for a single grid");
    }
    // 0 rotates everything; anything else is a partial-rotary prefix.
    const int64_t rot = rot_dim > 0 ? rot_dim : head_dim;
    if (rot % 2 != 0 || rot > head_dim) {
        throw std::runtime_error("rms_rope: rot_dim must be even and <= head_dim");
    }

    const bool wave32_schedule = use_rms_rope_wave32_schedule();
    const bool static_bf16_types = wave32_schedule &&
        x_code == 2 && f_code == 0 && s_code == 2 && !split_half;

    // For paired interleaved BF16 head_dim=128 with BF16 scale, the 1-wave-per-row
    // static-type kernel keeps lower VGPR pressure than holding both Q and K in
    // 16-lane vector registers; single-operand (k == nullptr, e.g. GQA) and all
    // split-half / partial split-half / fp32-scale / half / HD=64,256 cases use
    // rms_rope_vec_kernel.
    const bool prefer_wave32_interleaved_pair =
        static_bf16_types && head_dim == 128 && k != nullptr;

    // 8-byte lane chunks of x and 8/16-byte freqs pairs; a stride only has to keep that
    // alignment along a dimension that is actually indexed.
    const auto stride_ok = [](int64_t size, int64_t stride, int64_t mult) {
        return size == 1 || stride % mult == 0;
    };
    const auto aligned = [](const void* p, uintptr_t a) {
        return p == nullptr || reinterpret_cast<uintptr_t>(p) % a == 0;
    };
    const bool partial_rot = rot < head_dim;
    const uintptr_t freq_align = (f_code == 0) ? 16 : 8;
    if (!prefer_wave32_interleaved_pair &&
        (x_code == 1 || x_code == 2) && (f_code == 0 || f_code == 1 || f_code == 2) &&
        (!partial_rot || (split_half && rot % 8 == 0)) &&
        (head_dim == 64 || head_dim == 128 || head_dim == 256) && sx_d == 1 && so_d == 1 &&
        sf_d == 4 && sf_rot == 2 && sf_pair == 1 && stride_ok(batch, sx_b, 4) &&
        stride_ok(dim1, sx_d1, 4) && stride_ok(dim2, sx_d2, 4) && stride_ok(batch, so_b, 4) &&
        stride_ok(dim1, so_d1, 4) && stride_ok(dim2, so_d2, 4) && stride_ok(fb, sf_b, 4) &&
        stride_ok(fd1, sf_d1, 4) && stride_ok(fd2, sf_d2, 4) && aligned(q, 8) && aligned(k, 8) &&
        aligned(q_out, 8) && aligned(k_out, 8) && aligned(freqs, freq_align)) {
#define CK_RMS_ROPE_VEC(T, TPR, SH, HASK, PARTIAL)                                             \
    rms_rope_vec_kernel<T, TPR, SH, HASK, PARTIAL>                                             \
        <<<static_cast<unsigned int>((rows + kRmsRopeVecThreads / TPR - 1) /                   \
                                     (kRmsRopeVecThreads / TPR)),                              \
           kRmsRopeVecThreads, 0, stream>>>(                                                   \
            q, k, freqs, q_scale, k_scale, static_cast<T*>(q_out), static_cast<T*>(k_out),     \
            rows, dim1, dim2, static_cast<int>(rot), fb, fd1, fd2, sx_b, sx_d1, sx_d2, so_b,   \
            so_d1, so_d2, sf_b, sf_d1, sf_d2, f_code, s_code, epsilon)
#define CK_RMS_ROPE_VEC_K(T, TPR, SH, PARTIAL)       \
    if (k != nullptr) {                              \
        CK_RMS_ROPE_VEC(T, TPR, SH, true, PARTIAL);  \
    } else {                                         \
        CK_RMS_ROPE_VEC(T, TPR, SH, false, PARTIAL); \
    }
#define CK_RMS_ROPE_VEC_SH(T, TPR)                 \
    if (split_half) {                              \
        if (partial_rot) {                         \
            CK_RMS_ROPE_VEC_K(T, TPR, true, true); \
        } else {                                   \
            CK_RMS_ROPE_VEC_K(T, TPR, true, false);\
        }                                          \
    } else {                                       \
        CK_RMS_ROPE_VEC_K(T, TPR, false, false);   \
    }
#define CK_RMS_ROPE_VEC_HD(T)               \
    if (head_dim == 64) {                   \
        CK_RMS_ROPE_VEC_SH(T, 8);           \
    } else if (head_dim == 128) {           \
        CK_RMS_ROPE_VEC_SH(T, 16);          \
    } else {                                \
        CK_RMS_ROPE_VEC_SH(T, 32);          \
    }
        if (x_code == 1) {
            CK_RMS_ROPE_VEC_HD(__half);
        } else {
            CK_RMS_ROPE_VEC_HD(__bf16);
        }
#undef CK_RMS_ROPE_VEC_HD
#undef CK_RMS_ROPE_VEC_SH
#undef CK_RMS_ROPE_VEC_K
#undef CK_RMS_ROPE_VEC
        return;
    }

#define CK_RMS_ROPE_WAVE32_LAUNCH(T, ROWS, STATIC_TYPES)                                       \
    rms_rope_wave32_128_kernel<T, ROWS, STATIC_TYPES>                                          \
        <<<static_cast<unsigned int>((rows + ROWS - 1) / ROWS), ROWS * 32, 0, stream>>>(       \
            q, k, freqs, q_scale, k_scale, static_cast<T*>(q_out), static_cast<T*>(k_out),     \
            rows, dim1, dim2, static_cast<int>(rot), fb, fd1, fd2, sx_b, sx_d1, sx_d2, sx_d,  \
            so_b, so_d1, so_d2, so_d, sf_b, sf_d1, sf_d2, sf_d, sf_rot, sf_pair, x_code,      \
            f_code, s_code, epsilon, split_half)

    if (head_dim == 128 && static_bf16_types) {
        CK_RMS_ROPE_WAVE32_LAUNCH(__bf16, 8, true);
        return;
    }

#define CK_RMS_ROPE_LAUNCH(T)                                                                  \
    do {                                                                                        \
        if (head_dim == 128 && wave32_schedule) {                                              \
            CK_RMS_ROPE_WAVE32_LAUNCH(T, 8, false);                                            \
        } else {                                                                                \
            rms_rope_kernel<T>                                                                  \
                <<<static_cast<unsigned int>(rows), kRmsRopeThreads, 0, stream>>>(             \
                    q, k, freqs, q_scale, k_scale, static_cast<T*>(q_out),                     \
                    static_cast<T*>(k_out), dim1, dim2, static_cast<int>(head_dim),            \
                    static_cast<int>(rot), fb, fd1, fd2, sx_b, sx_d1, sx_d2, sx_d, so_b,      \
                    so_d1, so_d2, so_d, sf_b, sf_d1, sf_d2, sf_d, sf_rot, sf_pair, x_code,    \
                    f_code, s_code, epsilon, split_half);                                      \
        }                                                                                       \
    } while (0)

    if (x_code == 0) {
        CK_RMS_ROPE_LAUNCH(float);
    } else if (x_code == 1) {
        CK_RMS_ROPE_LAUNCH(__half);
    } else if (x_code == 2) {
        CK_RMS_ROPE_LAUNCH(__bf16);
    } else {
        throw std::runtime_error("rms_rope: unsupported input dtype");
    }
#undef CK_RMS_ROPE_LAUNCH
#undef CK_RMS_ROPE_WAVE32_LAUNCH
}
