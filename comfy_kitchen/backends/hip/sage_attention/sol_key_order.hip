// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Row-order planner (backends/hip/__init__.py, _key_order_from_carriers): the map from keys
// to 16 grouping features, and the tree that halves the rows along them. Same algorithm as
// the CUDA backend's sol_key_order.cu on 16x16x16 WMMAs, in natural row and channel order.
// Built once, for every head width. Sums over rows are integers and ties break by position,
// so an order repeats bit for bit.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "../launchers.h"
#include "sol_common.h"

namespace comfy::hip_backend::sol {
namespace {

constexpr int R = 16;
constexpr int BLK = kBlock;

// gfx12 splits a K-step over the half-waves, gfx11 gives both halves all of it.
constexpr int kFragBytes = sizeof(MmaInt8::Frag);
constexpr bool kHalfFrag = kFragBytes == 8;

__forceinline__ __device__ int iround(float x) { return static_cast<int>(rintf(x)); }

// The lanes of a wave run in lockstep: ordering their LDS accesses only takes the compiler.
__forceinline__ __device__ void wave_fence() { __atomic_signal_fence(__ATOMIC_SEQ_CST); }

// The value on lane ^ 1 (0xB1) or lane ^ 2 (0x4E), and on lane ^ 16.
template <int Ctrl>
__forceinline__ __device__ uint32_t quad_swap(uint32_t v) {
    return __builtin_amdgcn_update_dpp(0u, v, Ctrl, 0xf, 0xf, true);
}
__forceinline__ __device__ uint32_t half_swap(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false);
}
__forceinline__ __device__ float half_swap(float v) {
    return __builtin_bit_cast(float, half_swap(__builtin_bit_cast(uint32_t, v)));
}

// Sum over the lanes before this one, in runs of `lanes`.
__forceinline__ __device__ uint32_t wave_prefix(uint32_t v, int lane, int lanes = 32) {
    uint32_t end = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up(end, o, 32);
        if ((lane & (lanes - 1)) >= o) end += y;
    }
    return end - v;
}

__forceinline__ __device__ uint32_t ballot32(bool v) { return static_cast<uint32_t>(__ballot(v)); }
__forceinline__ __device__ int first_lane(uint32_t mask) { return (__ffs(mask) - 1) & 31; }

// This lane's share of the sum of an int8 fragment; frag_total completes it.
__forceinline__ __device__ int frag_sum(const MmaInt8::Frag& f, int acc) {
#pragma unroll
    for (int w = 0; w < kFragBytes / 4; ++w) acc = dot4_i8(f[w], 0x01010101, acc);
    return acc;
}
__forceinline__ __device__ int frag_total(int sum) {
    return kHalfFrag ? sum + static_cast<int>(half_swap(static_cast<uint32_t>(sum))) : sum;
}

// Row i of a sample that takes one row from every run of `step`, at golden-ratio offsets: a
// fixed offset would meet the same columns of every video frame.
__forceinline__ __device__ int sample_row(int i, int step) {
    return i * step + static_cast<int>((static_cast<uint64_t>(static_cast<uint32_t>(i) * 2654435769u) *
                                        static_cast<uint32_t>(step)) >> 32);
}

// ---- feature basis ----
// M, the covariance of a sample of the int8 queries, is the metric the keys are compared in, S
// the second moment of a sample of the int8 keys with their mean added back. W spans the leading
// subspace of M S and is orthonormal in M^-1, so a^T W W^T b is a^T M b within it. Two steps of
// subspace iteration on pairs (Z, W = M Z), whose M^-1 products are Z^T W: no factorization of
// M. Rows enter by their int8 bytes, their scales do not matter here.

constexpr int kBasisThreads = 256, kBasisWaves = kBasisThreads / kWave, kBasisDMax = 256;
constexpr int kBasisParts = 3, kBasisPairs = 6;           // pairs of channel groups per wave
constexpr int kBasisQueries = 4096, kBasisKeys = 1024;    // rows sampled, up to twice as many
constexpr int kMomentPad = kHalfFrag ? 8 : 16;            // spreads the channels over the LDS banks

// Sums of x x^T and of x over a third of a sample of x's rows: out [D + 1, D] int32, the last
// row the sums of x. Grid (kBasisParts, B*H). LDS: two tiles of rows, [channel][row].
__global__ __launch_bounds__(kBasisThreads) void second_moments(
    const int8_t* __restrict__ q8, int64_t q_head, int64_t q_row, int nq,
    const int8_t* __restrict__ k8, int64_t k_head, int64_t k_row, int nk, int d,
    int32_t* __restrict__ out) {
    __shared__ __attribute__((aligned(16))) int8_t sT[2][16384 + kBasisDMax * 16];
    const int tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave, r = frag_row(lane);
    const int C = d / 16, pairs = C * (C + 1) / 2;
    const int rows = imin(16384 / d / 32, 8) * 32, ld = rows + kMomentPad;
    const int r4 = tid / C, c16 = tid % C * 16;
    out += (static_cast<size_t>(blockIdx.y) * kBasisParts + blockIdx.x) * 2 * (d + 1) * d;
    for (int side = 0; side < 2; ++side, out += (d + 1) * d) {
        const int8_t* x = side ? k8 + blockIdx.y * k_head : q8 + blockIdx.y * q_head;
        const int64_t x_row = side ? k_row : q_row;
        const int n = side ? nk : nq, step = imax(1, n / (side ? kBasisKeys : kBasisQueries));
        const int count = n / step, all = (count + rows - 1) / rows;
        const int first = all * static_cast<int>(blockIdx.x) / kBasisParts;
        const int tiles = all * static_cast<int>(blockIdx.x + 1) / kBasisParts - first;
        auto stage = [&](int t) {   // a thread stages 4 rows x 16 channels of a tile
            if (t >= tiles || r4 * 4 >= rows) return;
            uint32_t from[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = (first + t) * rows + r4 * 4 + i;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (row < count)
                    v = *reinterpret_cast<const uint4*>(x + sample_row(row, step) * x_row + c16);
                from[i][0] = v.x;
                from[i][1] = v.y;
                from[i][2] = v.z;
                from[i][3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int sh = 8 * (i & 3);
                const uint32_t w = ((from[0][i >> 2] >> sh) & 0xffu) |
                                   ((from[1][i >> 2] >> sh) & 0xffu) << 8 |
                                   ((from[2][i >> 2] >> sh) & 0xffu) << 16 |
                                   ((from[3][i >> 2] >> sh) & 0xffu) << 24;
                *reinterpret_cast<uint32_t*>(&sT[t & 1][(c16 + i) * ld + r4 * 4]) = w;
            }
        };
        for (int p0 = wave; p0 < pairs + wave; p0 += kBasisWaves * kBasisPairs) {
            // a wave's pairs (I, J) of 16-channel groups, I <= J; the first C are the diagonal ones
            int I[kBasisPairs], J[kBasisPairs], sum[kBasisPairs];
            MmaInt8::Acc acc[kBasisPairs];
#pragma unroll
            for (int s = 0; s < kBasisPairs; ++s) {
                int p = p0 + s * kBasisWaves;
                const bool live = p < pairs;
                I[s] = live ? p : -1;
                J[s] = p;
                if (live && p >= C) {
                    p -= C;
                    int i = 0;
                    for (; p >= C - 1 - i; ++i) p -= C - 1 - i;
                    I[s] = i;
                    J[s] = i + 1 + p;
                }
                sum[s] = 0;
                acc[s] = MmaInt8::zero();
            }
            stage(0);
            __syncthreads();
            for (int t = 0; t < tiles; ++t) {
                const int8_t* tile = sT[t & 1];
                for (int kt = 0; kt < rows; kt += 16) {
#pragma unroll
                    for (int s = 0; s < kBasisPairs; ++s) {
                        if (I[s] < 0) continue;
                        const auto b = MmaInt8::load_aligned(tile, J[s] * 16 + r, kt, ld, lane);
                        if (I[s] == J[s]) {
                            acc[s] = MmaInt8::mma(b, b, acc[s]);
                            sum[s] = frag_sum(b, sum[s]);
                        } else {
                            acc[s] = MmaInt8::mma(
                                MmaInt8::load_aligned(tile, I[s] * 16 + r, kt, ld, lane), b, acc[s]);
                        }
                    }
                }
                stage(t + 1);
                __syncthreads();
            }
#pragma unroll
            for (int s = 0; s < kBasisPairs; ++s) {
                if (I[s] < 0) continue;
                const int c = J[s] * 16 + acc_col(lane);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = I[s] * 16 + acc_row(lane, e);
                    out[row * d + c] = acc[s][e];
                    if (I[s] != J[s]) out[c * d + row] = acc[s][e];
                }
                if (I[s] == J[s]) {
                    const int v = frag_total(sum[s]);
                    if (lane < 16) out[d * d + c] = v;
                }
            }
        }
        __syncthreads();
    }
}

struct BasisLds {
    float Z[kBasisDMax][R], W[kBasisDMax][R];
    float part[kBasisWaves][R][R], B[R][R], rinv[R], diag[kBasisDMax], mean[kBasisDMax];
    int32_t sums[kBasisDMax];
    int col[R];
};

__forceinline__ __device__ void add_scaled(float4& y, float a, const float4& x) {
    y.x = fmaf(a, x.x, y.x);
    y.y = fmaf(a, x.y, y.y);
    y.z = fmaf(a, x.z, y.z);
    y.w = fmaf(a, x.w, y.w);
}

// dst = G src, G [D, D] symmetric; a thread owns 2 x 4 elements
__forceinline__ __device__ void basis_product(const float* G, const float (*src)[R],
                                              float (*dst)[R], int d, int tid) {
    for (int e = tid; e < d * 2; e += kBasisThreads) {
        const int r = e / 4 * 2, c = e % 4 * 4;
        float4 acc[2] = {};
        for (int k = 0; k < d; ++k) {
            const float2 a = *reinterpret_cast<const float2*>(G + k * d + r);
            const float4 q = *reinterpret_cast<const float4*>(&src[k][c]);
            add_scaled(acc[0], a.x, q);
            add_scaled(acc[1], a.y, q);
        }
        *reinterpret_cast<float4*>(&dst[r][c]) = acc[0];
        *reinterpret_cast<float4*>(&dst[r + 1][c]) = acc[1];
    }
    __syncthreads();
}

// Z, W -> Z T, W T with (Z T)^T (W T) = I: the Cholesky factor of Z^T W, inverted into every row
// of both. A column with nothing of its own left (1e-6 of its square) becomes zero.
__forceinline__ __device__ void basis_orthonormalize(BasisLds& S, int d, int tid) {
    const int wave = tid / kWave, lane = tid % kWave;
    {   // a lane sums 4 x 4 products over d / 16 rows
        const int i = lane & 12, j = (lane & 3) * 4;
        float4 acc[4] = {};
        for (int r = wave * 2 + (lane >> 4); r < d; r += 16) {
            const float4 z = *reinterpret_cast<const float4*>(&S.Z[r][i]);
            const float4 w = *reinterpret_cast<const float4*>(&S.W[r][j]);
            add_scaled(acc[0], z.x, w);
            add_scaled(acc[1], z.y, w);
            add_scaled(acc[2], z.z, w);
            add_scaled(acc[3], z.w, w);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float4& a = acc[e];
            a.x += half_swap(a.x);
            a.y += half_swap(a.y);
            a.z += half_swap(a.z);
            a.w += half_swap(a.w);
            if (lane < 16) *reinterpret_cast<float4*>(&S.part[wave][i + e][j]) = a;
        }
    }
    __syncthreads();
    if (tid < R * R) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < kBasisWaves; ++w) v += S.part[w][tid / R][tid % R];
        S.B[tid / R][tid % R] = v;
    }
    __syncthreads();
    if (tid < R) {   // lane c holds column c; row j of the factor replaces B's
        float b[R];
#pragma unroll
        for (int i = 0; i < R; ++i) b[i] = S.B[i][lane];
        const float own = b[lane];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float root = b[j] > 1e-6f * own ? rsqrtf(fmaxf(b[j], 1e-37f)) : 0.f;
            const float inv = __shfl(root, j, 16), r = b[j] * inv;
            if (lane == j) S.rinv[j] = inv;
            S.B[j][lane] = r;
            wave_fence();
#pragma unroll
            for (int i = j + 1; i < R; ++i) b[i] = fmaf(-S.B[j][i], r, b[i]);
            wave_fence();
        }
    }
    __syncthreads();
    for (int e = tid; e < 2 * d; e += kBasisThreads) {
        float* row = e < d ? S.Z[e] : S.W[e - d];
        float a[R];
#pragma unroll
        for (int j = 0; j < R; ++j) a[j] = row[j];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            a[j] *= S.rinv[j];
#pragma unroll
            for (int i = j + 1; i < R; ++i) a[i] = fmaf(-S.B[j][i], a[j], a[i]);
        }
#pragma unroll
        for (int j = 0; j < R; ++j) row[j] = a[j];
    }
    __syncthreads();
}

// One workgroup per head. moments: second_moments' parts, M and S are built in the first one's
// place. dir8 [BH, 16, D] int8 times dsc [BH, 16] is W^T; kmean [BH, D] is the mean taken off the
// int8 keys, in their units, doff [BH, 16] is kmean W.
__global__ __launch_bounds__(kBasisThreads) void key_basis(
    int32_t* __restrict__ moments, int queries, int keys, const float* __restrict__ kmean, int d,
    int8_t* __restrict__ dir8, float* __restrict__ dsc, float* __restrict__ doff) {
    __shared__ __attribute__((aligned(16))) BasisLds S;
    const int tid = threadIdx.x, h = blockIdx.x, side = (d + 1) * d;
    moments += static_cast<size_t>(h) * kBasisParts * 2 * side;
    auto total = [&](int e) {
        int32_t v = 0;
#pragma unroll
        for (int p = 0; p < kBasisParts; ++p) v += moments[p * 2 * side + e];
        return v;
    };
    if (tid < d) {
        S.sums[tid] = total(d * d + tid);
        S.mean[tid] = kmean[static_cast<size_t>(h) * d + tid];
    }
    __syncthreads();
    // the covariance in 64 bits: exact however large the mean is
    const float fq = 1.f / (127.f * 127.f * static_cast<float>(queries) * static_cast<float>(queries));
    const float fk = 1.f / (127.f * 127.f * static_cast<float>(keys));
    for (int e = tid; e < d * d; e += kBasisThreads) {
        const int64_t c = static_cast<int64_t>(total(e)) * queries -
                          static_cast<int64_t>(S.sums[e / d]) * S.sums[e % d];
        const float s = fmaf(static_cast<float>(keys) * S.mean[e / d], S.mean[e % d],
                             static_cast<float>(total(side + e)));
        moments[e] = __builtin_bit_cast(int32_t, static_cast<float>(c) * fq);
        moments[side + e] = __builtin_bit_cast(int32_t, s * fk);
    }
    __syncthreads();
    const float* M = reinterpret_cast<const float*>(moments);
    const float* K = M + side;

    // start: Z = the unit vectors of the 16 channels with the most of trace(M S)
    if (tid < d) S.diag[tid] = M[tid * d + tid] * K[tid * d + tid];
    __syncthreads();
    if (tid < d) {
        const float own = S.diag[tid];
        int rank = 0;
        for (int i = 0; i < d; ++i) rank += S.diag[i] > own || (S.diag[i] == own && i < tid);
        if (rank < R) S.col[rank] = tid;
    }
    __syncthreads();
    for (int e = tid; e < d * R; e += kBasisThreads) {
        const int r = e / R, c = S.col[e % R];
        S.Z[r][e % R] = r == c ? 1.f : 0.f;
        S.W[r][e % R] = M[c * d + r];
    }
    __syncthreads();
    basis_orthonormalize(S, d, tid);
#pragma unroll 1
    for (int it = 0; it < 2; ++it) {
        basis_product(K, S.W, S.Z, d, tid);
        basis_product(M, S.Z, S.W, d, tid);
        basis_orthonormalize(S, d, tid);
    }

    if (tid < R) {
        float top = 0.f, off = 0.f;
        for (int r = 0; r < d; ++r) {
            const float w = S.W[r][tid];
            top = fmaxf(top, fabsf(w));
            off = fmaf(S.mean[r], w, off);
        }
        S.diag[tid] = top > 1e-20f ? 127.f / fmaxf(top, 1e-20f) : 0.f;
        dsc[h * R + tid] = top * (1.f / 127.f);
        doff[h * R + tid] = off;
    }
    __syncthreads();
    for (int e = tid; e < R * d / 4; e += kBasisThreads) {
        const int c = e / (d / 4), r = e % (d / 4) * 4;
        uint32_t w = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            w |= static_cast<uint32_t>(static_cast<uint8_t>(iround(S.W[r + i][c] * S.diag[c]))) << (8 * i);
        *reinterpret_cast<uint32_t*>(dir8 + (static_cast<size_t>(h) * R + c) * d + r) = w;
    }
}

// ---- the rows' covariance and its principal directions, in one wave's registers ----

// A symmetric 16 x 16 matrix the way a WMMA accumulator holds it: lane c has rows acc_row(lane, e)
// of column c, which are also the K-slice of row c its next operand fragment takes.
using Spread = MmaBf16::Acc;

// The entry at `row` of this lane's column, or zero on the half-wave without it.
__forceinline__ __device__ float entry(const Spread& m, int lane, int row) {
    float v = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) v = acc_row(lane, e) == row ? m[e] : v;
    return v;
}

__forceinline__ __device__ MmaBf16::Frag symmetric_frag(const Spread& m, float f, int lane) {
    MmaBf16::Frag a{};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float own = m[e] * f;
        if constexpr (MmaBf16::kFragElems == 8) {
            a[e] = static_cast<__bf16>(own);
        } else {   // the half-waves hold alternate rows
            const float other = half_swap(own);
            a[2 * e] = static_cast<__bf16>(lane < 16 ? own : other);
            a[2 * e + 1] = static_cast<__bf16>(lane < 16 ? other : own);
        }
    }
    return a;
}

// Entry lane % 16 of the unit eigenvector of the largest eigenvalue: a column of m^32, by repeated
// squaring. It is the column with the largest diagonal entry, where v is at least 1/4: the row
// sums vanish when v's entries cancel. A trace of 1 is at least 16^-7 after three squarings, so
// every other step can go without normalizing.
__forceinline__ __device__ float principal(const Spread& m, int lane) {
    const int c = lane % 16;
    Spread p = m;
#pragma unroll
    for (int it = 0; it < 5; ++it) {
        const float f = it % 3 ? 1.f : 1.f / fmaxf(wave_reduce_sum(entry(p, lane, c)), 1e-30f);
        const MmaBf16::Frag a = symmetric_frag(p, f, lane);
        p = MmaBf16::mma(a, a, MmaBf16::zero());
    }
    const float d = entry(p, lane, c);
    float top = d;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) top = fmaxf(top, __shfl_xor(top, o, 32));
    const int column = first_lane(ballot32(d == top)) % 16;
    float v = entry(p, lane, column);
    v += half_swap(v);
    return v * rsqrtf(fmaxf(0.5f * wave_reduce_sum(v * v), 1e-30f));
}

// Second moments of int8 rows: a WMMA accumulator of x^T x, and the sum of column lane % 16.
struct Moments {
    MmaInt8::Acc c;
    int s;
};

// Adds 16 rows; row(i) points to row i's 16 bytes. A lane loads 4 channels of every fourth row of
// its fragment and the WMMA wants one channel of them all: a 4 x 4 byte transpose per word.
template <typename F>
__forceinline__ __device__ void add_moments(Moments& m, int lane, F row) {
    const int c = lane % 16, i0 = (kHalfFrag ? 8 * (lane / 16) : 0) + (c & 3);
    MmaInt8::Frag f;
#pragma unroll
    for (int w = 0; w < kFragBytes / 4; ++w) {
        uint32_t a = *reinterpret_cast<const uint32_t*>(row(i0 + 4 * w) + (c & 12));
        uint32_t y = quad_swap<0x4E>(a);
        a = c & 2 ? (y >> 16) | (a & 0xffff0000u) : (a & 0xffffu) | (y << 16);
        y = quad_swap<0xB1>(a);
        a = c & 1 ? ((y >> 8) & 0x00ff00ffu) | (a & 0xff00ff00u)
                  : (a & 0x00ff00ffu) | ((y & 0x00ff00ffu) << 8);
        f[w] = static_cast<int>(a);
    }
    m.c = MmaInt8::mma(f, f, m.c);
    m.s = frag_sum(f, m.s);
}

// m.s: complete (frag_total)
__forceinline__ __device__ Spread covariance(const Moments& m, int rows, int lane) {
    const float s = static_cast<float>(m.s), inv = 1.f / static_cast<float>(rows);
    Spread c;
#pragma unroll
    for (int e = 0; e < 8; ++e)
        c[e] = (static_cast<float>(m.c[e]) - s * __shfl(s, acc_row(lane, e), 32) * inv) * inv;
    return c;
}

// One split direction: its int8 entries, and the map from a row's int8 score to bins over +- 1.5
// standard deviations (a median is at most one from the mean).
struct Split {
    int dir[R / 4];
    int centre, scale;   // scale: bins per unit of score, in 2^-16, at most one
};

// Writes the split along the rows' principal direction v and returns (1 - v v^T) c (1 - v v^T).
__forceinline__ __device__ Spread principal_split(const Spread& c, const Moments& m, int rows,
                                                  int bins, int lane, Split& out) {
    const float v = principal(c, lane);
    float at[8], u = 0.f;   // v at the lane's rows; u = c v
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        at[e] = __shfl(v, acc_row(lane, e), 32);
        u = fmaf(c[e], at[e], u);
    }
    u += half_swap(u);
    const float variance = 0.5f * wave_reduce_sum(u * v);
    const int d8 = iround(v * 127.f);
    const int score = wave_reduce_sum(lane < 16 ? d8 * m.s : 0);
    if (lane < 16) reinterpret_cast<int8_t*>(out.dir)[lane] = static_cast<int8_t>(d8);
    if (lane == 0) {
        out.centre = iround(static_cast<float>(score) / static_cast<float>(rows));
        const float per_unit =
            static_cast<float>(bins) * (1.f / (3.f * 127.f)) * rsqrtf(fmaxf(variance, 1e-10f));
        out.scale = iround(fminf(per_unit * 65536.f, 64000.f));   // score_bin's product fits an int
    }
    Spread left;
#pragma unroll
    for (int e = 0; e < 8; ++e)
        left[e] = c[e] + variance * v * at[e] - v * __shfl(u, acc_row(lane, e), 32) - u * at[e];
    return left;
}

__forceinline__ __device__ int score_bin(const uint4& row, const int (&dir)[R / 4], int centre,
                                         int scale, int bins) {
    int s = dot4_i8(static_cast<int>(row.x), dir[0], 0);
    s = dot4_i8(static_cast<int>(row.y), dir[1], s);
    s = dot4_i8(static_cast<int>(row.z), dir[2], s);
    s = dot4_i8(static_cast<int>(row.w), dir[3], s);
    return imin(imax((((s - centre) * scale) >> 16) + bins / 2, 0), bins - 1);   // |s| <= 129^2
}

// ---- grouping tree, upper levels ----
// A node is an aligned window of `size` slots whose rows are a prefix; it is halved `levels` times
// at exact capacity, each level along its next principal direction: rows below the median keep the
// left half, those in its bin go by position. src: row per slot, or null for the identity; dst gets
// the children's rows, and row n (the padding row) in the slots past them. Two workgroups per
// (node, head) halve every other run of 32 rows each, along the same directions: their medians
// agree to a sampling error, and each fills its half of every child.

constexpr int kTopThreads = 512, kTopWaves = kTopThreads / kWave;
constexpr int kTopLevels = 5, kTopNodes = 1 << kTopLevels;
constexpr int kTopKeys = 1024, kTopSamples = 2048;

struct TopLds {
    uint32_t hist[kTopWaves][kTopKeys / 2];     // per wave, 16-bit counts by node << bits | bin
    int32_t moments[32][9];                     // per lane, summed over the waves
    Split split[kTopLevels];
    uint32_t cut[kTopNodes / 2];                // node << bits | the median's bin
    uint32_t ties[kTopWaves][kTopNodes / 2];    // how many of the wave's rows in that bin go left; kAll: every one
    uint32_t at[kTopWaves][kTopNodes];          // places taken: of those ties, then of a child's slots
};

// The lanes of a wave that name one of `1 << BITS` nodes take consecutive places from its counter,
// in lane order.
template <int BITS>
__forceinline__ __device__ uint32_t take_place(uint32_t* counter, bool take, uint32_t node, int lane) {
    uint32_t peers = ballot32(take);
#pragma unroll
    for (int b = 0; b < BITS; ++b) {
        const bool set = (node >> b) & 1u;
        const uint32_t with = ballot32(set);
        peers &= set ? with : ~with;
    }
    uint32_t at = 0u;
    if (take) at = counter[node] + __builtin_popcount(peers & ((1u << lane) - 1u));
    wave_fence();
    if (take) atomicAdd(&counter[node], 1u);
    wave_fence();
    return at;
}

__global__ __launch_bounds__(kTopThreads) void group_top(
    const int8_t* __restrict__ feat, const int32_t* __restrict__ src, int32_t* __restrict__ dst,
    uint32_t* __restrict__ words, int n, int size, int total, int levels) {
    constexpr uint32_t kAll = 0xffffffffu;
    __shared__ __attribute__((aligned(16))) TopLds S;
    const int tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;
    const int part = blockIdx.x & 1, p0 = static_cast<int>(blockIdx.x >> 1) * size;
    const int all = imin(n - p0, size), cap = size / 2;
    const int bits = imin(8, 11 - levels), bins = 1 << bits;
    const size_t slot0 = static_cast<size_t>(blockIdx.y) * total + p0;
    feat += static_cast<size_t>(blockIdx.y) * (n + 1) * R;
    if (src) src += slot0;
    dst += slot0;
    words += slot0 + part * cap;
    for (int p = imax(all, 0) + (tid * 2 + part); p < size; p += kTopThreads * 2) dst[p] = n;
    if (all <= 0) return;
    // this workgroup's rows: of every 64 slots the first or second half, a ragged last run split evenly
    const int tail = all & 63, m = (all >> 6) * 32 + (part ? tail >> 1 : (tail + 1) >> 1);
    auto slot_of = [&](int i) {
        const int run = i >> 5;
        return run * 64 + (i & 31) + (part ? (run < all >> 6 ? 32 : (tail + 1) >> 1) : 0);
    };
    auto clear_hist = [&] {
        for (int e = tid; e < kTopWaves * kTopKeys / 8; e += kTopThreads)
            reinterpret_cast<uint4*>(S.hist)[e] = make_uint4(0u, 0u, 0u, 0u);
    };
    auto count_key = [&](uint32_t key) {
        atomicAdd(&S.hist[wave][key >> 1], 1u << (16 * (key & 1)));
    };
    auto counted = [&](int w, uint32_t key) {
        return (S.hist[w][key >> 1] >> (16 * (key & 1))) & 0xffffu;
    };

    // directions, from a sample of the whole node
    if (tid < 32 * 9) S.moments[tid / 9][tid % 9] = 0;
    clear_hist();
    __syncthreads();
    const int step = (all + kTopSamples - 1) / kTopSamples, samples = all / step;   // rounded up: to the last row
    {
        Moments acc{MmaInt8::zero(), 0};
        for (int run = wave; run < kTopSamples / 16; run += kTopWaves) {
            add_moments(acc, lane, [&](int i) {
                i += run * 16;
                int row = n;
                if (i < samples) {
                    row = sample_row(i, step);
                    if (src) row = src[row];
                }
                return feat + static_cast<size_t>(row) * R;
            });
        }
#pragma unroll
        for (int e = 0; e < 9; ++e) atomicAdd(&S.moments[lane][e], e < 8 ? acc.c[e & 7] : acc.s);
    }
    __syncthreads();
    if (wave == 0) {
        Moments sum;
#pragma unroll
        for (int e = 0; e < 8; ++e) sum.c[e] = S.moments[lane][e];
        sum.s = frag_total(S.moments[lane][8]);
        Spread c = covariance(sum, samples, lane);
#pragma unroll 1
        for (int k = 0; k < levels; ++k) c = principal_split(c, sum, samples, bins, lane, S.split[k]);
    }
    __syncthreads();

    // words: a row's bin per level, the first on top. A level replaces its bin by the child, so
    // word >> shift is always node << bits | bin.
    const int share = (m + kTopThreads - 1) / kTopThreads * 32;   // rows per wave
    const int i0 = wave * share + lane, i2 = wave * share + share, i1 = imin(m, i2);   // every lane loops to i2
    for (int i = i0; i < i1; i += 32) {
        const int p = slot_of(i);
        const uint4 row = *reinterpret_cast<const uint4*>(feat + static_cast<size_t>(src ? src[p] : p) * R);
        uint32_t word = 0;
#pragma unroll 1
        for (int k = 0; k < levels; ++k) {
            const Split& s = S.split[k];
            word = word << bits | static_cast<uint32_t>(score_bin(row, s.dir, s.centre, s.scale, bins));
        }
        words[i] = word;
        count_key(word >> (bits * (levels - 1)));
    }

#pragma unroll 1
    for (int level = 0; level < levels; ++level) {
        const int w = cap >> level, half = w / 2, shift = bits * (levels - 1 - level);
        __syncthreads();
        if (wave < 1 << level) {   // the node's median, and which waves' ties go left
            const int own = bins / 32;
            uint32_t cut = bins, left = 0;   // every row goes left
            if (m - wave * w > half) {
                uint32_t count[8], sum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    count[k] = 0;
                    if (k >= own) continue;
#pragma unroll
                    for (int v = 0; v < kTopWaves; ++v)
                        count[k] += counted(v, (wave << bits) + lane * own + k);
                    sum += count[k];
                }
                uint32_t below = wave_prefix(sum, lane);
                const uint32_t goal = half;
                const bool here = below <= goal && goal < below + sum;
                cut = lane * own;
                bool past = !here;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    past |= below + count[k] > goal;
                    if (!past) {
                        below += count[k];
                        ++cut;
                    }
                }
                const int from = first_lane(ballot32(here));
                cut = __shfl(cut, from, 32);
                left = goal - __shfl(below, from, 32);
            }
            const uint32_t key = (wave << bits) + cut;
            const uint32_t mine = cut < static_cast<uint32_t>(bins) && lane < kTopWaves ? counted(lane, key) : 0u;
            const uint32_t before = wave_prefix(mine, lane);
            if (lane < kTopWaves) {
                S.ties[lane][wave] = left >= before + mine ? kAll : left <= before ? 0u : left - before;
                S.at[lane][wave] = 0u;
            }
            if (lane == 0) S.cut[wave] = key;
        }
        __syncthreads();
        clear_hist();
        __syncthreads();
        const bool last = level + 1 == levels;
        for (int i = i0; i < i2; i += 32) {
            const uint32_t word = i < i1 ? words[i] : 0u, key = word >> shift, node = key >> bits;
            const uint32_t cut = S.cut[node], ties = key == cut && i < i1 ? S.ties[wave][node] : 0u;
            bool left = key < cut || ties == kAll;
            const bool ranked = ties != 0u && ties != kAll;   // in at most one wave per node
            if (ballot32(ranked)) {
                const uint32_t at = take_place<kTopLevels - 1>(S.at[wave], ranked, node, lane);
                if (ranked) left = at < ties;
            }
            if (i < i1) {
                const uint32_t child = 2 * node + !left;
                const uint32_t next = child << shift | (word & ((1u << shift) - 1u));
                words[i] = next;
                count_key(last ? child : next >> (shift - bits));
            }
        }
    }
    __syncthreads();
    // places: a child's slots hold part 0's rows, then part 1's
    {
        const int child = wave * 2 + (lane >> 4), w = lane & 15, slots = cap >> levels;
        const uint32_t mine = child < 1 << levels ? counted(w, child) : 0u;
        const uint32_t before = wave_prefix(mine, lane, 16);
        const int other =
            part ? imin(imax((all >> 6) * 32 + ((tail + 1) >> 1) - child * slots, 0), slots) : 0;
        S.at[w][child] = child * (size >> levels) + other + before;
    }
    __syncthreads();
    for (int i = i0; i < i2; i += 32) {
        const int p = slot_of(i);
        const uint32_t at = take_place<kTopLevels>(S.at[wave], i < i1, i < i1 ? words[i] : 0u, lane);
        if (i < i1) dst[at] = src ? src[p] : p;
    }
}

// ---- grouping tree, last levels ----
// One workgroup per (node, head), nodes of at most kLeafRows slots. Aligned windows of that size ..
// 128 slots (the node's rows stay a prefix) are each split at exact capacity along their rows'
// principal direction, rows in the median's bin by position, each half in its old sequence. perm:
// row per slot, or null for the identity; the rows go to order [B*H, T] from position `start` on,
// as sequence positions.

constexpr int kLeafThreads = 256, kLeafWaves = kLeafThreads / kWave, kLeafOwn = 8;
constexpr int kLeafRows = kLeafThreads * kLeafOwn, kLeafBins = 128;

struct LeafLds {
    uint16_t pos[kLeafRows];                          // slot at each position
    uint32_t hist[kLeafRows / 128][kLeafBins / 2];    // per window, 16-bit bins
    Split split[kLeafRows / 128];                     // per window
    int cut[kLeafRows / 128], ties[kLeafRows / 128];  // the median's bin, how many of its rows go left
    uint32_t count[kLeafWaves];                       // rows below the median's bin, rows in it << 16
    alignas(16) int8_t F[(kLeafRows + 1) * R];        // by slot, then the padding's zeros; `size` + 1 rows allocated
};

__global__ __launch_bounds__(kLeafThreads) void group_leaves(
    const int8_t* __restrict__ feat, const int32_t* __restrict__ perm, int32_t* __restrict__ order,
    int n, int size, int total, int T, int start) {
    extern __shared__ __attribute__((aligned(16))) unsigned char raw[];
    LeafLds& S = *reinterpret_cast<LeafLds*>(raw);
    const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    const int p0 = blockIdx.x * size, m = imin(n - p0, size);
    if (perm) perm += static_cast<size_t>(blockIdx.y) * total + p0;
    order += static_cast<size_t>(blockIdx.y) * T + start + p0;
    auto put = [&](int p, int slot) { order[p] = start + (perm ? perm[slot] : slot); };
    if (m <= BLK) {
        if (tid < m) put(tid, tid);
        return;
    }
    feat += static_cast<size_t>(blockIdx.y) * (n + 1) * R;
    for (int j = tid; j < kLeafRows; j += kLeafThreads) {
        S.pos[j] = static_cast<uint16_t>(j < m ? j : size);
        if (j < m)
            *reinterpret_cast<uint4*>(&S.F[j * R]) =
                *reinterpret_cast<const uint4*>(feat + static_cast<size_t>(perm ? perm[j] : j) * R);
    }
    if (tid < R) S.F[size * R + tid] = 0;
    __syncthreads();

    const int q0 = tid * kLeafOwn;   // a lane owns 8 consecutive positions
    int W = kLeafRows;
    while (W / 2 >= size) W /= 2;
#pragma unroll 1
    for (; W > BLK; W >>= 1) {
        const int windows = kLeafRows / W;
        auto rows_of = [&](int i) { return imin(m - i * W, W); };
        for (int i = wave; i < windows; i += kLeafWaves) {
            const int rows = rows_of(i);
            if (rows <= W / 2) continue;
            Moments acc{MmaInt8::zero(), 0};
            for (int a = i * W; a < i * W + rows; a += 16)
                add_moments(acc, lane, [&](int e) { return S.F + S.pos[a + e] * R; });
            acc.s = frag_total(acc.s);
            principal_split(covariance(acc, rows, lane), acc, rows, kLeafBins, lane, S.split[i]);
        }
        __syncthreads();
        const int win = q0 / W, a = win * W;
        int slot[kLeafOwn], bin[kLeafOwn];
        {
            const Split s = S.split[win];
            const uint4 at = *reinterpret_cast<const uint4*>(S.pos + q0);
            const uint32_t pair[4] = {at.x, at.y, at.z, at.w};
#pragma unroll
            for (int k = 0; k < kLeafOwn; ++k) {
                slot[k] = (pair[k >> 1] >> (16 * (k & 1))) & 0xffffu;
                bin[k] = score_bin(*reinterpret_cast<const uint4*>(S.F + slot[k] * R), s.dir, s.centre,
                                   s.scale, kLeafBins);
            }
        }
        for (int e = tid; e < windows * kLeafBins / 2; e += kLeafThreads)
            S.hist[e / (kLeafBins / 2)][e % (kLeafBins / 2)] = 0u;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kLeafOwn; ++k)
            if (q0 + k < m) atomicAdd(&S.hist[win][bin[k] >> 1], 1u << (16 * (bin[k] & 1)));
        __syncthreads();
        for (int i = wave; i < windows; i += kLeafWaves) {
            if (rows_of(i) <= W / 2) {
                if (lane == 0) {
                    S.cut[i] = kLeafBins;
                    S.ties[i] = 0;
                }
                continue;
            }
            const uint32_t h0 = S.hist[i][lane * 2], h1 = S.hist[i][lane * 2 + 1];
            const int count[4] = {static_cast<int>(h0 & 0xffffu), static_cast<int>(h0 >> 16),
                                  static_cast<int>(h1 & 0xffffu), static_cast<int>(h1 >> 16)};
            const int sum = count[0] + count[1] + count[2] + count[3];
            int ties = W / 2 - static_cast<int>(wave_prefix(sum, lane)), b = 0;
            if (ties >= 0 && ties < sum) {
                bool past = false;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    past |= ties < count[k];
                    if (!past) {
                        ties -= count[k];
                        ++b;
                    }
                }
                S.cut[i] = lane * 4 + b;
                S.ties[i] = ties;
            }
        }
        __syncthreads();
        // stable partition
        const int cut = S.cut[win], ties = S.ties[win];
        const int span = imin(W / kLeafOwn, 32);   // a window's lanes in a wave
        uint32_t own = 0;
#pragma unroll
        for (int k = 0; k < kLeafOwn; ++k)
            if (q0 + k < m) own += bin[k] < cut ? 1u : bin[k] == cut ? 1u << 16 : 0u;
        uint32_t before = wave_prefix(own, lane, span);
        if (lane == 31) S.count[wave] = before + own;
        __syncthreads();
        if (span == 32)
            for (int w = a / (32 * kLeafOwn); w < wave; ++w) before += S.count[w];
#pragma unroll
        for (int k = 0; k < kLeafOwn; ++k) {
            const int x = q0 + k - a, below = before & 0xffffu, tied = before >> 16;
            const int lefts = below + imin(tied, ties);
            if (q0 + k < m) {
                const bool in = bin[k] == cut, left = bin[k] < cut || (in && tied < ties);
                S.pos[a + (left ? lefts : W / 2 + x - lefts)] = static_cast<uint16_t>(slot[k]);
                before += in ? 1u << 16 : bin[k] < cut ? 1u : 0u;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < kLeafOwn; ++k)
        if (q0 + k < m) put(q0 + k, S.pos[q0 + k]);
}

void check_launch(const char* op) {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        throw std::runtime_error(std::string(op) + ": kernel launch failed: " + hipGetErrorString(err));
}

void check_heads(const char* op, int bh) {
    if (bh <= 0 || bh > 65535)   // gridDim.y
        throw std::runtime_error(std::string(op) + ": batch * num_heads must be in [1, 65535], got " +
                                 std::to_string(bh));
}

}  // namespace
// ---- raw entries: basis rows and grouping features from the unprocessed tensors ----
//
// A fused run plans on the producer's int8 carriers (_key_order_from_carriers). The standalone
// sol_key_order has no carriers, and sampling and projecting them with eager torch ops costs
// more than the whole tree below: the kernels are a rounding, not a bottleneck. These are the
// carrier-free counterparts. sample_quant reproduces the old sample()'s arithmetic
// (rint(x * 127 / max(amax, 1e-20)), off by a quantization step only where -ffast-math's
// reciprocal changes a rounding boundary); group_features_raw quantizes each key row to
// int8 - what the carriers feed the projections - whose scale cancels in the
// renormalization.

template <typename E>
__global__ __launch_bounds__(kBasisThreads) void sample_quant(
    const E* __restrict__ x, int64_t sB, int64_t sT, int64_t sH, int h, int start, int step,
    int count, int d, int8_t* __restrict__ out) {
    // One wave per sampled row; a lane covers ceil(d / 128) uint2 chunks of 4 elements.
    const int lane = threadIdx.x & 31;
    const int i = (blockIdx.x * kBasisThreads + threadIdx.x) >> 5;
    if (i >= count)
        return;
    const int bh = blockIdx.y;
    const E* src = x + static_cast<int64_t>(bh / h) * sB +
                   static_cast<int64_t>(start + sample_row(i, step)) * sT +
                   static_cast<int64_t>(bh % h) * sH;
    float v[8];
    int n = 0;
    float amax = 0.f;
    for (int c = lane; c < d / 4; c += 32) {
        uint2 u = *reinterpret_cast<const uint2*>(src + c * 4);
        const E* e = reinterpret_cast<const E*>(&u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[n] = static_cast<float>(e[j]);
            amax = fmaxf(amax, fabsf(v[n]));
            ++n;
        }
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float s = 127.f / fmaxf(amax, 1e-20f);
    int8_t* dst = out + (static_cast<size_t>(bh) * count + i) * d;
    for (int c = lane, j = 0; c < d / 4; c += 32, j += 4) {
        uint32_t word = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b)
            word |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
                        rintf(v[j + b] * s)))) << (8 * b);
        *reinterpret_cast<uint32_t*>(dst + c * 4) = word;
    }
}

template <typename E>
__global__ __launch_bounds__(64) void group_features_raw(
    const E* __restrict__ k, int64_t sB, int64_t sT, int64_t sH, int h, int start, int n,
    const int8_t* __restrict__ dir8, const float* __restrict__ dsc, int d, int r1,
    int8_t* __restrict__ feat) {
    // 32 rows per block, two waves of 16: quantize into an int8 tile, then one lane per
    // (row, 8 directions) pair dots it against the 16 directions - the keys enter as int8
    // bytes, their scales do not matter here.
    extern __shared__ __attribute__((aligned(16))) int8_t lds[];
    __shared__ __attribute__((aligned(16))) int8_t sF[32 * R];
    const int Dp = d + 4;   // rows 4-byte aligned and a bank apart
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int bh = blockIdx.y;
    const int wrow = blockIdx.x * 32 + w * 16;
    int8_t* sK = lds + static_cast<size_t>(w) * 16 * Dp;
    const int64_t hbase = static_cast<int64_t>(bh / h) * sB + static_cast<int64_t>(bh % h) * sH;

    for (int p = 0; p < 16; ++p) {
        if (wrow + p >= n)
            break;
        const E* src = k + hbase + static_cast<int64_t>(start + wrow + p) * sT;
        float v[8], amax = 0.f;
        int nc = 0;
        for (int c = lane; c < d / 4; c += 32) {
            uint2 u = *reinterpret_cast<const uint2*>(src + c * 4);
            const E* e = reinterpret_cast<const E*>(&u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[nc] = static_cast<float>(e[j]);
                amax = fmaxf(amax, fabsf(v[nc]));
                ++nc;
            }
        }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        const float s = 127.f / fmaxf(amax, 1e-20f);
        for (int c = lane, j = 0; c < d / 4; c += 32, j += 4) {
            uint32_t word = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b)
                word |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
                            rintf(v[j + b] * s)))) << (8 * b);
            *reinterpret_cast<uint32_t*>(sK + p * Dp + c * 4) = word;
        }
    }
    __syncthreads();

    const int row = lane >> 1, dir0 = (lane & 1) * 8;
    const int8_t* drow = dir8 + (static_cast<size_t>(bh) * 16 + dir0) * d;
    int acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0;
    for (int c = 0; c < d / 4; ++c) {
        const uint32_t kv = *reinterpret_cast<const uint32_t*>(sK + row * Dp + c * 4);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            // RDNA has no dp4a; four byte-extractions per word do the same work.
            const uint32_t dv = __ldg(reinterpret_cast<const uint32_t*>(drow + j * d + c * 4));
#pragma unroll
            for (int b = 0; b < 4; ++b)
                acc[j] += static_cast<int>(static_cast<int8_t>(kv >> (8 * b))) *
                          static_cast<int>(static_cast<int8_t>(dv >> (8 * b)));
        }
    }
    float f[8], nrm = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        f[j] = static_cast<float>(acc[j]) * dsc[static_cast<size_t>(bh) * 16 + dir0 + j];
        nrm += f[j] * f[j];
    }
    nrm += __shfl_xor(nrm, 1, 32);   // the row's 16 features sit on its lane pair
    const float rs = rsqrtf(fmaxf(nrm, 1e-24f));
#pragma unroll
    for (int j = 0; j < 8; ++j)
        sF[w * 16 * R + row * R + dir0 + j] =
            static_cast<int8_t>(static_cast<int>(rintf(f[j] * rs * 127.f)));
    __syncthreads();

    const int grow = blockIdx.x * 32 + (threadIdx.x >> 1);
    if (grow < n)
        *reinterpret_cast<uint2*>(feat + (static_cast<size_t>(bh) * r1 + grow) * R +
                                  (threadIdx.x & 1) * 8) =
            reinterpret_cast<const uint2*>(sF)[threadIdx.x];
}

}  // namespace comfy::hip_backend::sol

using namespace comfy::hip_backend::sol;

// q8 [BH, nq, D] and k8 [BH, nk, D] int8 by strides in bytes; kmean [BH, D] fp32; scratch
// [BH, 6, D + 1, D] int32 -> dir8 [BH, 16, D] int8, dsc and doff [BH, 16] fp32
extern "C" void sol_key_basis(const void* q8, int64_t q_head, int64_t q_row, int nq, const void* k8,
                              int64_t k_head, int64_t k_row, int nk, const void* kmean, int bh,
                              int head_dim, void* scratch, void* dir8, void* dsc, void* doff,
                              hipStream_t stream) {
    check_heads("sol_key_basis", bh);
    second_moments<<<dim3(kBasisParts, bh), kBasisThreads, 0, stream>>>(
        static_cast<const int8_t*>(q8), q_head, q_row, nq, static_cast<const int8_t*>(k8), k_head,
        k_row, nk, head_dim, static_cast<int32_t*>(scratch));
    check_launch("sol_key_basis");
    auto sampled = [](int n, int want) { return n / (n / want > 1 ? n / want : 1); };
    key_basis<<<bh, kBasisThreads, 0, stream>>>(
        static_cast<int32_t*>(scratch), sampled(nq, kBasisQueries), sampled(nk, kBasisKeys),
        static_cast<const float*>(kmean), head_dim, static_cast<int8_t*>(dir8),
        static_cast<float*>(dsc), static_cast<float*>(doff));
    check_launch("sol_key_basis");
}

// raw (B, T, H, D) rows by element strides -> int8 [BH, count, D]: row i of out is
// x[bh / h, start + sample_row(i, step), bh % h, :] quantized per row.
extern "C" void sol_key_sample_quant(const void* x, int elem, int64_t sB, int64_t sT, int64_t sH,
                                     int h, int start, int step, int count, int bh, int head_dim,
                                     void* out, hipStream_t stream) {
    check_heads("sol_key_sample_quant", bh);
    const dim3 grid((count + kBasisWaves - 1) / kBasisWaves, bh);
    if (elem == kSolFp16)
        sample_quant<_Float16><<<grid, kBasisThreads, 0, stream>>>(
            static_cast<const _Float16*>(x), sB, sT, sH, h, start, step, count, head_dim,
            static_cast<int8_t*>(out));
    else
        sample_quant<__bf16><<<grid, kBasisThreads, 0, stream>>>(
            static_cast<const __bf16*>(x), sB, sT, sH, h, start, step, count, head_dim,
            static_cast<int8_t*>(out));
    check_launch("sol_key_sample_quant");
}

// raw (B, T, H, D) keys -> feat [BH, r1, 16] int8 rows [0, n) of the grouped window:
// each key row, unit-normalized in the 16 directions of dir8 (int8 [BH, 16, D] times dsc
// [BH, 16]), x127. Rows [n, r1) belong to the caller.
extern "C" void sol_key_features(const void* k, int elem, int64_t sB, int64_t sT, int64_t sH,
                                 int h, int start, int n, int r1, const void* dir8,
                                 const void* dsc, int bh, int head_dim, void* feat,
                                 hipStream_t stream) {
    check_heads("sol_key_features", bh);
    if (n <= 0 || r1 < n)
        throw std::runtime_error("sol_key_features: 0 < n <= r1 required");
    const dim3 grid((n + 31) / 32, bh);
    const int lds = 32 * (head_dim + 4);
    if (elem == kSolFp16)
        group_features_raw<_Float16><<<grid, 64, lds, stream>>>(
            static_cast<const _Float16*>(k), sB, sT, sH, h, start, n,
            static_cast<const int8_t*>(dir8), static_cast<const float*>(dsc), head_dim, r1,
            static_cast<int8_t*>(feat));
    else
        group_features_raw<__bf16><<<grid, 64, lds, stream>>>(
            static_cast<const __bf16*>(k), sB, sT, sH, h, start, n,
            static_cast<const int8_t*>(dir8), static_cast<const float*>(dsc), head_dim, r1,
            static_cast<int8_t*>(feat));
    check_launch("sol_key_features");
}

// feat [BH, n + 1, 16] int8, row n zero; src (null: the identity) and dst [BH, total] int32, nodes
// of `size` slots; scratch [BH, total] uint32
extern "C" void sol_group_top(const void* feat, const void* src, void* dst, void* scratch, int bh,
                              int n, int size, int total, int levels, hipStream_t stream) {
    check_heads("sol_group_top", bh);
    if (size >= 1 << 21)   // a wave's 16-bit counts
        throw std::runtime_error("sol_group_top: nodes have fewer than 2^21 slots");
    group_top<<<dim3(total / size * 2, bh), kTopThreads, 0, stream>>>(
        static_cast<const int8_t*>(feat), static_cast<const int32_t*>(src),
        static_cast<int32_t*>(dst), static_cast<uint32_t*>(scratch), n, size, total, levels);
    check_launch("sol_group_top");
}

// perm null: one node per head. order [BH, T] int32; size: at most kLeafRows
extern "C" void sol_group_leaves(const void* feat, const void* perm, void* order, int bh, int n,
                                 int size, int total, int T, int start, hipStream_t stream) {
    check_heads("sol_group_leaves", bh);
    if (size > kLeafRows)
        throw std::runtime_error("sol_group_leaves: nodes have at most " + std::to_string(kLeafRows) +
                                 " slots");
    const size_t lds = offsetof(LeafLds, F) + static_cast<size_t>(size + 1) * R;   // small nodes: more workgroups fit
    group_leaves<<<dim3(total / size, bh), kLeafThreads, lds, stream>>>(
        static_cast<const int8_t*>(feat), static_cast<const int32_t*>(perm),
        static_cast<int32_t*>(order), n, size, total, T, start);
    check_launch("sol_group_leaves");
}
