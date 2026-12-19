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

// Row-order planner (backends/cuda/__init__.py, _key_order_from_carriers): the map from keys to 16 grouping features,
// and the tree that halves the rows along them. Built once, for every head width. Sums over rows are integers and
// ties break by position, so an order repeats bit for bit.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_layout.cuh"

namespace {
using namespace sol;

constexpr int R = 16, BLK = BLOCK;

__device__ __forceinline__ float warp_sum(float v, int first = 1) {
    for (int o = first; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Row i of a sample that takes one row from every run of `step`, at golden-ratio offsets: a fixed offset would
// meet the same columns of every video frame.
__host__ __device__ __forceinline__ int sample_row(int i, int step) {
    return i * step + (int)(((uint64_t)((uint32_t)i * 2654435769u) * (uint32_t)step) >> 32);
}

// ---- feature basis ----
// M, the covariance of a sample of the int8 queries, is the metric the keys are compared in, S the second moment of
// a sample of the int8 keys with their mean added back. W spans the leading subspace of M S and is orthonormal in
// M^-1, so a^T W W^T b is a^T M b within it. Two steps of subspace iteration on pairs (Z, W = M Z), whose M^-1
// products are Z^T W: no factorization of M. Rows enter by their int8 bytes, their scales do not matter here.

constexpr int BASIS_THREADS = 320, BASIS_WARPS = BASIS_THREADS / 32, BASIS_DMAX = 256, BASIS_PARTS = 3;
constexpr int BASIS_QUERIES = 4096, BASIS_KEYS = 1024;   // rows sampled, up to twice as many

// Sums of x x^T and of x over a third of a sample of x's rows: out [D + 1, D] int32, the last row the sums of x.
// Grid (BASIS_PARTS, B*H). smem: two tiles of rows, [four rows][channel] words of a byte per row.
__global__ void __launch_bounds__(BASIS_THREADS)
second_moments(const int8_t* __restrict__ q8, int64_t q_head, int64_t q_row, int nq,
               const int8_t* __restrict__ k8, int64_t k_head, int64_t k_row, int nk, int d, int32_t* __restrict__ out) {
#if SOL_SUPPORTED_ARCH
    __shared__ __align__(16) uint32_t S[2][10240 / 2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
    const int C = d / 32, pairs = C * (C + 1) / 2, ld = d + 8;                 // ld: four rows on distinct banks
    const int rows = min(16384 / d / 32, 8) * 32, r4 = tid / (d / 16), c16 = tid % (d / 16) * 16;
    out += ((size_t)blockIdx.y * BASIS_PARTS + blockIdx.x) * 2 * (d + 1) * d;
    for (int side = 0; side < 2; ++side, out += (d + 1) * d) {
        const int8_t* x = side ? k8 + blockIdx.y * k_head : q8 + blockIdx.y * q_head;
        const int64_t x_row = side ? k_row : q_row;
        const int n = side ? nk : nq, step = max(1, n / (side ? BASIS_KEYS : BASIS_QUERIES)), count = n / step;
        const int all = (count + rows - 1) / rows, first = all * blockIdx.x / BASIS_PARTS;
        const int tiles = all * (blockIdx.x + 1) / BASIS_PARTS - first;
        auto stage = [&](int t) {                         // a thread stages 4 rows x 16 channels of a tile
            if (t >= tiles || r4 * 4 >= rows) return;
            uint32_t from[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = (first + t) * rows + r4 * 4 + i;
                *reinterpret_cast<uint4*>(from[i]) = r < count
                    ? *reinterpret_cast<const uint4*>(x + sample_row(r, step) * x_row + c16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {                 // 4 x 4 bytes transposed
                const uint32_t a = from[0][i], b = from[1][i], c = from[2][i], e = from[3][i];
                const uint32_t p = __byte_perm(a, b, 0x5140), q = __byte_perm(c, e, 0x5140);
                const uint32_t u = __byte_perm(a, b, 0x7362), v = __byte_perm(c, e, 0x7362);
                reinterpret_cast<uint4*>(&S[t & 1][r4 * ld + c16])[i] =
                    make_uint4(__byte_perm(p, q, 0x5410), __byte_perm(p, q, 0x7632),
                               __byte_perm(u, v, 0x5410), __byte_perm(u, v, 0x7632));
            }
        };
        #pragma unroll 1
        for (int p0 = warp; p0 < pairs + warp; p0 += BASIS_WARPS) {
            // a warp's pair (I, J) of 32-channel groups, I <= J; the first C are the diagonal ones
            const bool live = p0 < pairs;
            int I = p0, J = p0;
            if (I >= C) {
                int p = I - C;
                for (I = 0; live && p >= C - 1 - I; ++I) p -= C - 1 - I;
                J = I + 1 + p;
            }
            int32_t acc[2][4][4] = {}, sum[2][4] = {};
            stage(0);
            __syncthreads();
            for (int t = 0; t < tiles; ++t) {
                if (live)
                    #pragma unroll 1
                    for (int run = 0; run < rows / 32; ++run) {
                        const uint32_t* row = S[t & 1] + (run * 8 + qd) * ld + g;
                        uint32_t a[2][4], b[2][4];
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const int at = (e >> 1) * 4 * ld + 16 * h + 8 * (e & 1);
                                a[h][e] = row[at + 32 * I];
                                b[h][e] = row[at + 32 * J];
                            }
                        const uint32_t ones[2] = {0x01010101u, 0x01010101u};
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const uint32_t f[2] = {b[e >> 1][e & 1], b[e >> 1][2 + (e & 1)]};
                                mma_s8(acc[h][e], a[h], f);
                            }
                            if (I == J) mma_s8(sum[h], a[h], ones);
                        }
                    }
                stage(t + 1);
                __syncthreads();
            }
            if (!live) continue;
            #pragma unroll
            for (int e = 0; e < 32; ++e) {
                const int r = 32 * I + 16 * (e >> 4) + 8 * ((e >> 1) & 1) + g;
                const int c = 32 * J + 8 * ((e >> 2) & 3) + 2 * qd + (e & 1);
                const int32_t v = acc[e >> 4][(e >> 2) & 3][e & 3];
                out[r * d + c] = v;
                if (I != J) out[c * d + r] = v;
            }
            if (I == J && qd == 0)
                #pragma unroll
                for (int e = 0; e < 4; ++e)
                    out[d * d + 32 * I + 16 * (e >> 1) + 8 * (e & 1) + g] = sum[e >> 1][2 * (e & 1)];
        }
        __syncthreads();
    }
#endif
}

struct BasisSmem {
    float Z[BASIS_DMAX][R], W[BASIS_DMAX][R];
    float part[8][R][R], B[R][R], rinv[R], diag[BASIS_DMAX], mean[BASIS_DMAX];
    int col[R];
};

__device__ __forceinline__ void add_scaled(float4& y, float a, const float4& x) {
    y.x = fmaf(a, x.x, y.x); y.y = fmaf(a, x.y, y.y); y.z = fmaf(a, x.z, y.z); y.w = fmaf(a, x.w, y.w);
}

// dst = G src, G [D, D] symmetric; a thread owns 2 x 4 elements
__device__ __noinline__ void basis_product(const float* G, const float (*src)[R], float (*dst)[R], int d, int tid) {
    for (int e = tid; e < d * 2; e += BASIS_THREADS) {
        const int r = e / 4 * 2, c = e % 4 * 4;
        float4 acc[2] = {};
        #pragma unroll 16
        for (int k = 0; k < d; ++k) {
            const float2 a = *reinterpret_cast<const float2*>(G + k * d + r);
            const float4 q = *reinterpret_cast<const float4*>(&src[k][c]);
            add_scaled(acc[0], a.x, q); add_scaled(acc[1], a.y, q);
        }
        *reinterpret_cast<float4*>(&dst[r][c]) = acc[0]; *reinterpret_cast<float4*>(&dst[r + 1][c]) = acc[1];
    }
    __syncthreads();
}

// Z, W -> Z T, W T with (Z T)^T (W T) = I: the Cholesky factor of Z^T W, inverted into every row of both. A column
// with nothing of its own left (1e-6 of its square) becomes zero.
__device__ __noinline__ void basis_orthonormalize(BasisSmem& S, int d, int tid) {
    const int warp = tid >> 5, lane = tid & 31;
    if (warp < 8) {                                      // a lane sums 4 x 4 products over d / 16 rows
        const int i = lane & 12, j = (lane & 3) * 4;
        float4 acc[4] = {};
        for (int r = warp * 2 + (lane >> 4); r < d; r += 16) {
            const float4 z = *reinterpret_cast<const float4*>(&S.Z[r][i]);
            const float4 w = *reinterpret_cast<const float4*>(&S.W[r][j]);
            add_scaled(acc[0], z.x, w); add_scaled(acc[1], z.y, w);
            add_scaled(acc[2], z.z, w); add_scaled(acc[3], z.w, w);
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float4& a = acc[e];
            a.x += __shfl_xor_sync(0xffffffffu, a.x, 16); a.y += __shfl_xor_sync(0xffffffffu, a.y, 16);
            a.z += __shfl_xor_sync(0xffffffffu, a.z, 16); a.w += __shfl_xor_sync(0xffffffffu, a.w, 16);
            if (lane < 16) *reinterpret_cast<float4*>(&S.part[warp][i + e][j]) = a;
        }
    }
    __syncthreads();
    if (tid < R * R) {
        float v = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) v += S.part[w][0][tid];
        S.B[0][tid] = v;
    }
    __syncthreads();
    if (tid < R) {                                       // lane c holds column c; row j of the factor replaces B's
        float b[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) b[i] = S.B[i][lane];
        const float own = b[lane];
        #pragma unroll
        for (int j = 0; j < R; ++j) {
            const float inv = __shfl_sync(0xffffu, b[j] > 1e-6f * own ? rsqrtf(b[j]) : 0.f, j), r = b[j] * inv;
            if (lane == j) S.rinv[j] = inv;
            S.B[j][lane] = r;
            __syncwarp(0xffffu);
            #pragma unroll
            for (int i = j + 1; i < R; ++i) b[i] = fmaf(-S.B[j][i], r, b[i]);
        }
    }
    __syncthreads();
    for (int e = tid; e < 2 * d; e += BASIS_THREADS) {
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

// One block per head. moments: second_moments' parts, M and S are built in the first one's place. dir8 [BH, 16, D]
// int8 times dsc [BH, 16] is W^T; kmean [BH, D] is the mean taken off the int8 keys, in their units, doff [BH, 16]
// is kmean W.
__global__ void __launch_bounds__(BASIS_THREADS)
key_basis(int32_t* __restrict__ moments, int queries, int keys, const float* __restrict__ kmean, int d,
          int8_t* __restrict__ dir8, float* __restrict__ dsc, float* __restrict__ doff) {
#if SOL_SUPPORTED_ARCH
    __shared__ __align__(16) BasisSmem S;
    const int tid = threadIdx.x, h = blockIdx.x, side = (d + 1) * d;
    moments += (size_t)h * BASIS_PARTS * 2 * side;
    float *const M = reinterpret_cast<float*>(moments), *const K = M + side;
    auto total = [&](int e) {
        int32_t v = 0;
        #pragma unroll
        for (int p = 0; p < BASIS_PARTS; ++p) v += moments[p * 2 * side + e];
        return v;
    };
    // the covariance in 64 bits: exact however large the mean is
    if (tid < d) {
        reinterpret_cast<int32_t*>(S.diag)[tid] = total(d * d + tid);
        S.mean[perm_d(tid)] = kmean[(size_t)h * d + tid];            // the carriers' channel order
    }
    __syncthreads();
    const float fq = 1.f / (127.f * 127.f * (float)queries * (float)queries), fk = 1.f / (127.f * 127.f * (float)keys);
    #pragma unroll 4
    for (int e = tid; e < d * d; e += BASIS_THREADS) {
        const int32_t* sum = reinterpret_cast<const int32_t*>(S.diag);
        M[e] = (float)((int64_t)total(e) * queries - (int64_t)sum[e / d] * sum[e % d]) * fq;
        K[e] = fmaf((float)keys * S.mean[e / d], S.mean[e % d], (float)total(side + e)) * fk;
    }
    __syncthreads();

    // start: Z = the unit vectors of the 16 channels with the most of trace(M S)
    if (tid < d) S.diag[tid] = M[tid * d + tid] * K[tid * d + tid];
    __syncthreads();
    if (tid < d) {
        int rank = 0;
        for (int i = 0; i < d; ++i) rank += S.diag[i] > S.diag[tid] || (S.diag[i] == S.diag[tid] && i < tid);
        if (rank < R) S.col[rank] = tid;
    }
    __syncthreads();
    for (int e = tid; e < d * R; e += BASIS_THREADS) {
        const int r = e / R, c = S.col[e % R];
        S.Z[r][e % R] = r == c ? 1.f : 0.f;
        S.W[r][e % R] = M[c * d + r];
    }
    __syncthreads();
    basis_orthonormalize(S, d, tid);
    for (int it = 0; it < 2; ++it) {
        basis_product(K, S.W, S.Z, d, tid);
        basis_product(M, S.Z, S.W, d, tid);
        basis_orthonormalize(S, d, tid);
    }

    if (tid < R) {
        float top = 0.f, off = 0.f;
        #pragma unroll 16
        for (int r = 0; r < d; ++r) {
            const float w = S.W[r][tid];
            top = fmaxf(top, fabsf(w));
            off = fmaf(S.mean[r], w, off);
        }
        __syncwarp(0xffffu);
        S.diag[tid] = top > 1e-20f ? 127.f / top : 0.f;
        dsc[h * R + tid] = top / 127.f;
        doff[h * R + tid] = off;
    }
    __syncthreads();
    for (int e = tid; e < R * d / 4; e += BASIS_THREADS) {
        const int c = e / (d / 4), r = e % (d / 4) * 4;
        uint32_t w = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            w |= (uint32_t)(uint8_t)(int8_t)__float2int_rn(S.W[r + i][c] * S.diag[c]) << (8 * i);
        *reinterpret_cast<uint32_t*>(dir8 + ((size_t)h * R + c) * d + r) = w;
    }
#endif
}

// ---- the rows' covariance and its principal directions, in one warp's registers ----

// A symmetric 16 x 16 matrix the way two m16n8k16 accumulators hold it: lane (g, qd) has rows g and g + 8 (e >> 1),
// columns 2 qd and 2 qd + 1 (e & 1), + 8 in the second half. Its square is two MMAs and no data moves.
struct Spread { float e[2][4]; };

// The entries of a vector at a lane's columns, from its entries y at the lane's rows.
__device__ __forceinline__ void at_columns(const float (&y)[2], int qd, float (&c)[2][2]) {
    #pragma unroll
    for (int h = 0; h < 2; ++h)
        #pragma unroll
        for (int x = 0; x < 2; ++x) c[h][x] = __shfl_sync(0xffffffffu, y[h], (2 * qd + x) * 4);
}

// This lane's diagonal entries, g and g + 8, or zeros.
__device__ __forceinline__ void diagonal(const Spread& m, int g, int qd, float (&d)[2]) {
    d[0] = g >> 1 == qd ? m.e[0][g & 1] : 0.f;
    d[1] = g >> 1 == qd ? m.e[1][2 + (g & 1)] : 0.f;
}

// The unit eigenvector v of the largest eigenvalue, at the lane's rows: a column of m^32, by repeated squaring. It is
// the column with the largest diagonal entry, where v is at least 1/4: the row sums vanish when v's entries cancel.
// A trace of 1 is at least 16^-7 after three squarings, so every other step can go without.
__device__ __forceinline__ void principal(const Spread& m, int g, int qd, float (&v)[2]) {
    Spread p = m;
    float d[2];
    #pragma unroll 1
    for (int it = 0; it < 5; ++it) {
        diagonal(p, g, qd, d);
        const float f = it % 3 ? 1.f : 1.f / fmaxf(warp_sum(d[0] + d[1]), 1e-30f);
        uint32_t a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = pack_bf2(p.e[i >> 1][2 * (i & 1)] * f, p.e[i >> 1][2 * (i & 1) + 1] * f);
        const uint32_t b[2][2] = {{a[0], a[2]}, {a[1], a[3]}};
        p = {};
        mma_bf16(p.e[0], a, b[0]);
        mma_bf16(p.e[1], a, b[1]);
    }
    diagonal(p, g, qd, d);
    float top = fmaxf(d[0], d[1]);
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    const int at = __ffs(__ballot_sync(0xffffffffu, g >> 1 == qd && fmaxf(d[0], d[1]) == top)) - 1;
    const int column = __shfl_sync(0xffffffffu, d[0] == top ? g : g + 8, at & 31);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {             // one of the four lanes with this row has the column
        const float even = column & 8 ? p.e[1][2 * h] : p.e[0][2 * h];
        const float odd = column & 8 ? p.e[1][2 * h + 1] : p.e[0][2 * h + 1];
        v[h] = __shfl_sync(0xffffffffu, column & 1 ? odd : even, g * 4 + (column >> 1 & 3));
    }
    const float f = rsqrtf(fmaxf(warp_sum(v[0] * v[0] + v[1] * v[1], 4), 1e-30f));
    v[0] *= f; v[1] *= f;
}

// Second moments of int8 rows on MMAs: 8 x 4 entries of x^T x and the sums of columns g, g + 8 per lane.
struct Moments { int32_t c[2][4], s[2]; };

// Adds 32 rows; row(i) points to row i's 16 bytes. A lane loads 4 channels of rows 4 qd + (g & 3) and that + 16; the
// MMA wants a channel of 4 rows, a 4 x 4 byte transpose over the lanes that differ in g & 3. Every exchange moves
// half of a word, so two words share a shuffle.
template <typename F>
__device__ __forceinline__ void add_moments(Moments& m, int g, int qd, F row) {
    const int8_t *const r0 = row(4 * qd + (g & 3)) + (g & 4), *const r1 = row(16 + 4 * qd + (g & 3)) + (g & 4);
    uint32_t a[4] = {*reinterpret_cast<const uint32_t*>(r0), *reinterpret_cast<const uint32_t*>(r0 + 8),
                     *reinterpret_cast<const uint32_t*>(r1), *reinterpret_cast<const uint32_t*>(r1 + 8)};
    #pragma unroll
    for (int i = 0; i < 4; i += 2) {
        const uint32_t odd = g & 1, high = g >> 1 & 1;
        uint32_t y = __shfl_xor_sync(0xffffffffu, __byte_perm(a[i], a[i + 1], odd ? 0x6420 : 0x7531), 4);
        a[i] = odd ? __byte_perm(a[i], y, 0x3514) : __byte_perm(a[i], y, 0x5240);
        a[i + 1] = odd ? __byte_perm(a[i + 1], y, 0x3716) : __byte_perm(a[i + 1], y, 0x7260);
        y = __shfl_xor_sync(0xffffffffu, __byte_perm(a[i], a[i + 1], high ? 0x5410 : 0x7632), 8);
        a[i] = high ? __byte_perm(a[i], y, 0x3254) : __byte_perm(a[i], y, 0x5410);
        a[i + 1] = high ? __byte_perm(a[i + 1], y, 0x3276) : __byte_perm(a[i + 1], y, 0x7610);
    }
    const uint32_t b[2][2] = {{a[0], a[2]}, {a[1], a[3]}}, ones[2] = {0x01010101u, 0x01010101u};
    int32_t s[4] = {0, 0, 0, 0};
    mma_s8(m.c[0], a, b[0]);
    mma_s8(m.c[1], a, b[1]);
    mma_s8(s, a, ones);
    m.s[0] += s[0]; m.s[1] += s[2];
}

__device__ __forceinline__ Spread covariance(const Moments& m, int rows, int qd) {
    const float s[2] = {(float)m.s[0], (float)m.s[1]};
    float t[2][2];
    at_columns(s, qd, t);
    const float n = (float)rows;
    Spread c;
    #pragma unroll
    for (int e = 0; e < 8; ++e)
        c.e[e >> 2][e & 3] = ((float)m.c[e >> 2][e & 3] - s[(e >> 1) & 1] * t[e >> 2][e & 1] / n) / n;
    return c;
}

// One split direction: its int8 entries, and the map from a row's int8 score to bins over +- 1.5 standard deviations
// (a median is at most one from the mean).
struct Split { int8_t dir[R]; int centre, scale; };     // scale: bins per unit of score, in 2^-16, at most one

// Writes the split along the rows' principal direction v and returns (1 - v v^T) c (1 - v v^T).
__device__ __forceinline__ Spread principal_split(const Spread& c, const Moments& m, int rows, int bins, int lane,
                                                   Split& out) {
    const int g = lane >> 2, qd = lane & 3;
    float v[2], u[2], vc[2][2], uc[2][2];
    principal(c, g, qd, v);
    at_columns(v, qd, vc);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {                                          // u = c v
        u[r] = c.e[0][2 * r] * vc[0][0] + c.e[0][2 * r + 1] * vc[0][1]
             + c.e[1][2 * r] * vc[1][0] + c.e[1][2 * r + 1] * vc[1][1];
        u[r] += __shfl_xor_sync(0xffffffffu, u[r], 1);
        u[r] += __shfl_xor_sync(0xffffffffu, u[r], 2);
    }
    const float variance = warp_sum(u[0] * v[0] + u[1] * v[1], 4);
    const int d0 = __float2int_rn(v[0] * 127.f), d1 = __float2int_rn(v[1] * 127.f);
    const float mean = warp_sum((float)d0 * (float)m.s[0] + (float)d1 * (float)m.s[1], 4) / (float)rows;
    if (lane % 4 == 0) { out.dir[g] = (int8_t)d0; out.dir[g + 8] = (int8_t)d1; }
    if (lane == 0) {
        out.centre = __float2int_rn(mean);
        const float per_unit = (float)bins / (3.f * 127.f) * rsqrtf(fmaxf(variance, 1e-10f));
        out.scale = min(__float2int_rn(per_unit * 65536.f), 64000);   // score_bin's product fits an int
    }
    at_columns(u, qd, uc);
    Spread left;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int h = e >> 2, r = (e >> 1) & 1, x = e & 1;
        left.e[h][e & 3] = c.e[h][e & 3] + variance * v[r] * vc[h][x] - v[r] * uc[h][x] - u[r] * vc[h][x];
    }
    return left;
}

__device__ __forceinline__ int score_bin(int score, int centre, int scale, int bins) {
    return min(max((((score - centre) * scale) >> 16) + bins / 2, 0), bins - 1);   // |score| <= 129^2
}

// 32 rows' scores come from one MMA whose rows hold two feature rows each (k < 16, k >= 16): which of the warp's
// four rows sharing g goes where, so that lane (g, qd) finds its own score in element qd.
__device__ __forceinline__ int row_at(int e) { return (e & 1) * 2 + (e >> 1); }

// ---- grouping tree, upper levels ----
// A node is an aligned window of `size` slots whose rows are a prefix; it is halved `levels` times at exact capacity,
// each level along its next principal direction: rows below the median keep the left half, those in its bin go by
// position. src: row per slot, or null for the identity; dst gets the children's rows, and row n (the padding row) in
// the slots past them. Two blocks per (node, head) halve every other run of 32 rows each, along the same directions:
// their medians agree to a sampling error, and each fills its half of every child.

constexpr int TOP_THREADS = 512, TOP_WARPS = TOP_THREADS / 32, TOP_LEVELS = 5, TOP_NODES = 1 << TOP_LEVELS;
constexpr int TOP_KEYS = 1024, TOP_SAMPLES = 2048;

struct TopSmem {
    uint32_t hist[TOP_WARPS][TOP_KEYS / 2];       // per warp, 16-bit counts by node << bits | bin
    int32_t moments[32][10];                      // per lane, summed over the warps
    Split split[TOP_LEVELS];
    uint32_t cut[TOP_NODES / 2];                  // node << bits | the median's bin
    uint32_t ties[TOP_WARPS][TOP_NODES / 2];      // how many of the warp's rows in that bin go left; ALL: every one
    uint32_t at[TOP_WARPS][TOP_NODES];            // places taken: of those ties, then of a child's slots
};

__device__ __forceinline__ uint32_t warp_prefix(uint32_t v, int lane, int lanes = 32) {   // of the lanes before
    uint32_t end = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, end, o);
        if ((lane & (lanes - 1)) >= o) end += y;
    }
    return end - v;
}

// The lanes of a warp that name one of `nodes` nodes take consecutive places from its counter, in lane order.
template <int BITS>
__device__ __forceinline__ uint32_t take_place(uint32_t* counter, bool take, uint32_t node, int lane) {
    uint32_t peers = __ballot_sync(0xffffffffu, take);
    #pragma unroll
    for (int b = 0; b < BITS; ++b) {
        const bool set = node >> b & 1;
        const uint32_t with = __ballot_sync(0xffffffffu, set);
        peers &= set ? with : ~with;
    }
    const uint32_t at = take ? counter[node] + __popc(peers & ((1u << lane) - 1u)) : 0u;
    __syncwarp();
    if (take) atomicAdd(&counter[node], 1u);
    __syncwarp();
    return at;
}

__global__ void __launch_bounds__(TOP_THREADS)
group_top(const int8_t* __restrict__ feat, const int32_t* __restrict__ src, int32_t* __restrict__ dst,
          uint32_t* __restrict__ words, int n, int size, int total, int levels) {
#if SOL_SUPPORTED_ARCH
    constexpr uint32_t ALL = 0xffffffffu;
    __shared__ __align__(16) TopSmem S;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3;
    const int part = blockIdx.x & 1, p0 = (blockIdx.x >> 1) * size, all = min(n - p0, size), cap = size / 2;
    const int bits = min(8, 11 - levels), bins = 1 << bits;
    const size_t slot0 = (size_t)blockIdx.y * total + p0;
    feat += (size_t)blockIdx.y * (n + 1) * R;
    if (src) src += slot0;
    dst += slot0;
    words += slot0 + part * cap;
    for (int p = max(all, 0) + (tid * 2 + part); p < size; p += TOP_THREADS * 2) dst[p] = n;
    if (all <= 0) return;
    // this block's rows: of every 64 slots the first or second half, a ragged last run split evenly
    const int tail = all & 63, m = (all >> 6) * 32 + (part ? tail >> 1 : (tail + 1) >> 1);
    auto slot_of = [&](int i) {
        const int run = i >> 5;
        return run * 64 + (i & 31) + (part ? (run < all >> 6 ? 32 : (tail + 1) >> 1) : 0);
    };
    auto clear_hist = [&] {
        for (int e = tid; e < TOP_WARPS * TOP_KEYS / 8; e += TOP_THREADS)
            reinterpret_cast<uint4*>(S.hist[0])[e] = make_uint4(0u, 0u, 0u, 0u);
    };
    auto count_key = [&](uint32_t key) { atomicAdd(&S.hist[warp][key >> 1], 1u << (16 * (key & 1))); };
    auto counted = [&](int w, uint32_t key) { return S.hist[w][key >> 1] >> (16 * (key & 1)) & 0xffffu; };

    // directions, from a sample of the whole node
    for (int e = tid; e < 320; e += TOP_THREADS) S.moments[0][e] = 0;
    clear_hist();
    __syncthreads();
    const int step = (all + TOP_SAMPLES - 1) / TOP_SAMPLES, samples = all / step;   // rounded up: to the last row
    {
        Moments acc = {};
        #pragma unroll
        for (int run = warp; run < TOP_SAMPLES / 32; run += TOP_WARPS)
            add_moments(acc, g, qd, [&](int i) {
                i += run * 32;
                const int p = sample_row(i, step);
                return feat + (size_t)(i >= samples ? n : src ? src[p] : p) * R;
            });
        #pragma unroll
        for (int e = 0; e < 10; ++e) atomicAdd(&S.moments[lane][e], e < 8 ? acc.c[e >> 2][e & 3] : acc.s[e - 8]);
    }
    __syncthreads();
    if (warp == 0) {
        Moments sum;
        #pragma unroll
        for (int e = 0; e < 10; ++e) (e < 8 ? sum.c[e >> 2][e & 3] : sum.s[e - 8]) = S.moments[lane][e];
        Spread c = covariance(sum, samples, qd);
        for (int k = 0; k < levels; ++k) c = principal_split(c, sum, samples, bins, lane, S.split[k]);
    }
    __syncthreads();

    // words: a row's bin per level, the first on top. A level replaces its bin by the child, so word >> shift is
    // always node << bits | bin.
    const int share = (m + TOP_THREADS - 1) / TOP_THREADS * 32;   // rows per warp
    const int i0 = warp * share + lane, i2 = warp * share + share, i1 = min(m, i2);   // every lane loops to i2
    {
        uint32_t f[3][2] = {};                    // directions 2 k, 2 k + 1 as columns of B
        const bool high = (g >> 1) & 1;
        int centre[TOP_LEVELS], scale[TOP_LEVELS];
        #pragma unroll
        for (int k = 0; k < TOP_LEVELS; ++k) { centre[k] = S.split[k].centre; scale[k] = S.split[k].scale; }
        #pragma unroll
        for (int k = 0; k < 3; ++k)
            if (2 * k + (g & 1) < levels) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(&S.split[2 * k + (g & 1)].dir[qd * 4]);
                f[k][0] = high ? 0u : w; f[k][1] = high ? w : 0u;
            }
        for (int i = i0; i < i2; i += 32) {
            uint32_t a[4], word = 0;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int j = i - qd + row_at(e), p = slot_of(j);
                a[e] = j >= i1 ? 0u
                    : *reinterpret_cast<const uint32_t*>(feat + (size_t)(src ? src[p] : p) * R + qd * 4);
            }
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (2 * k >= levels) break;
                int32_t c[4] = {0, 0, 0, 0};
                mma_s8(c, a, f[k]);
                #pragma unroll
                for (int x = 0; x < 2; ++x) {
                    const int l = 2 * k + x;
                    if (l < levels)
                        word = word << bits | (uint32_t)score_bin(c[(qd & 2) + x], centre[l], scale[l], bins);
                }
            }
            if (i >= i1) continue;
            words[i] = word;
            count_key(word >> (bits * (levels - 1)));
        }
    }

    for (int level = 0; level < levels; ++level) {
        const int w = cap >> level, half = w / 2, shift = bits * (levels - 1 - level);
        __syncthreads();
        if (warp < 1 << level) {                  // the node's median, and which warps' ties go left
            const int own = bins / 32;
            uint32_t cut = bins, left = 0;        // every row goes left
            if (m - warp * w > half) {
                uint32_t count[8], sum = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    count[k] = 0;
                    if (k >= own) continue;
                    #pragma unroll
                    for (int v = 0; v < TOP_WARPS; ++v) count[k] += counted(v, (warp << bits) + lane * own + k);
                    sum += count[k];
                }
                uint32_t below = warp_prefix(sum, lane);
                const bool here = below <= (uint32_t)half && (uint32_t)half < below + sum;
                cut = lane * own;
                bool past = !here;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    past |= below + count[k] > (uint32_t)half;
                    if (!past) { below += count[k]; ++cut; }
                }
                const int from = __ffs(__ballot_sync(0xffffffffu, here)) - 1;
                cut = __shfl_sync(0xffffffffu, cut, from);
                left = half - __shfl_sync(0xffffffffu, below, from);
            }
            const uint32_t key = (warp << bits) + cut;
            const uint32_t mine = cut < (uint32_t)bins && lane < TOP_WARPS ? counted(lane, key) : 0u;
            const uint32_t before = warp_prefix(mine, lane);
            if (lane < TOP_WARPS) {
                S.ties[lane][warp] = left >= before + mine ? ALL : left <= before ? 0u : left - before;
                S.at[lane][warp] = 0u;
            }
            if (lane == 0) S.cut[warp] = key;
        }
        __syncthreads();
        clear_hist();
        __syncthreads();
        const bool last = level + 1 == levels;
        for (int i = i0; i < i2; i += 32) {
            const uint32_t word = i < i1 ? words[i] : 0u, key = word >> shift, node = key >> bits, cut = S.cut[node];
            const uint32_t ties = key == cut && i < i1 ? S.ties[warp][node] : 0u;
            bool left = key < cut || ties == ALL;
            const bool ranked = ties != 0u && ties != ALL;       // in at most one warp per node
            if (__ballot_sync(0xffffffffu, ranked)) {
                const uint32_t at = take_place<TOP_LEVELS - 1>(S.at[warp], ranked, node, lane);
                if (ranked) left = at < ties;
            }
            if (i >= i1) continue;
            const uint32_t child = 2 * node + !left, next = child << shift | (word & ((1u << shift) - 1u));
            words[i] = next;
            count_key(last ? child : next >> (shift - bits));
        }
    }
    __syncthreads();
    // places: a child's slots hold part 0's rows, then part 1's
    {
        const int child = warp * 2 + (lane >> 4), w = lane & 15, slots = cap >> levels;
        const uint32_t mine = child < 1 << levels ? counted(w, child) : 0u, before = warp_prefix(mine, lane, 16);
        const int other = part ? min(max((all >> 6) * 32 + ((tail + 1) >> 1) - child * slots, 0), slots) : 0;
        S.at[w][child] = child * (size >> levels) + other + before;
    }
    __syncthreads();
    for (int i = i0; i < i2; i += 32) {
        const int p = slot_of(i);
        const uint32_t at = take_place<TOP_LEVELS>(S.at[warp], i < i1, i < i1 ? words[i] : 0u, lane);
        if (i < i1) dst[at] = src ? src[p] : p;
    }
#endif
}

// ---- grouping tree, last levels ----
// One block per (node, head), nodes of at most LEAF_ROWS slots. Aligned windows of that size .. 128 slots (the
// node's rows stay a prefix) are each split at exact capacity along their rows' principal direction, rows in the
// median's bin by position, each half in its old sequence. perm: row per slot, or null for the identity; the rows
// go to order [B*H, T] from position `start` on, as sequence positions (stored: rows of the carriers, whose blocks
// are in perm_key order).

constexpr int LEAF_THREADS = 256, LEAF_WARPS = LEAF_THREADS / 32, LEAF_OWN = 8, LEAF_ROWS = LEAF_THREADS * LEAF_OWN;
constexpr int LEAF_BINS = 128;

struct LeafSmem {
    uint16_t pos[LEAF_ROWS];                      // slot at each position
    uint32_t hist[LEAF_ROWS / 128][LEAF_BINS / 2];   // per window, 16-bit bins
    Split split[LEAF_ROWS / 128];                 // per window
    int cut[LEAF_ROWS / 128], ties[LEAF_ROWS / 128];     // the median's bin, how many of its rows go left
    uint32_t count[LEAF_WARPS];                   // rows below the median's bin, rows in it << 16
    __align__(16) int8_t F[(LEAF_ROWS + 1) * R];  // by slot, then the padding's zeros; `size` + 1 rows allocated
};

__global__ void __launch_bounds__(LEAF_THREADS)
group_leaves(const int8_t* __restrict__ feat, const int32_t* __restrict__ perm, int32_t* __restrict__ order,
             int n, int size, int total, int T, int start, bool stored) {
#if SOL_SUPPORTED_ARCH
    extern __shared__ __align__(16) uint8_t raw[];
    LeafSmem& S = *reinterpret_cast<LeafSmem*>(raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
    const int p0 = blockIdx.x * size, m = min(n - p0, size);
    if (perm) perm += (size_t)blockIdx.y * total + p0;
    order += (size_t)blockIdx.y * T + start + p0;
    auto put = [&](int p, int slot) {
        const int row = perm ? perm[slot] : slot;
        order[p] = start + (stored ? (row & ~(BLK - 1)) + perm_key(row & (BLK - 1)) : row);
    };
    if (m <= BLK) {
        if (tid < m) put(tid, tid);
        return;
    }
    feat += (size_t)blockIdx.y * (n + 1) * R;
    for (int j = tid; j < LEAF_ROWS; j += LEAF_THREADS) {
        S.pos[j] = (uint16_t)(j < m ? j : size);
        if (j < m)
            *reinterpret_cast<uint4*>(&S.F[j * R]) =
                *reinterpret_cast<const uint4*>(feat + (size_t)(perm ? perm[j] : j) * R);
    }
    if (tid < R) S.F[size * R + tid] = 0;
    __syncthreads();

    // A lane owns 8 consecutive positions. Place `l` in the warp: 2 g + (qd & 1), the second half for qd >= 2.
    const int l = (qd >> 1) * 16 + 2 * g + (qd & 1), q0 = (warp * 32 + l) * LEAF_OWN;
    auto lane_of = [](int l) { return (l >> 1 & 7) * 4 + (l >> 4 & 1) * 2 + (l & 1); };
    int W = LEAF_ROWS;
    while (W / 2 >= size) W /= 2;
    #pragma unroll 1
    for (; W > BLK; W >>= 1) {
        const int windows = LEAF_ROWS / W;
        auto rows_of = [&](int i) { return min(m - i * W, W); };
        for (int i = warp; i < windows; i += LEAF_WARPS) {
            const int rows = rows_of(i);
            if (rows <= W / 2) continue;
            Moments acc = {};
            for (const uint16_t* at = S.pos + i * W; at < S.pos + i * W + rows; at += 32)
                add_moments(acc, g, qd, [&](int e) { return S.F + at[e] * R; });
            principal_split(covariance(acc, rows, qd), acc, rows, LEAF_BINS, lane, S.split[i]);
        }
        __syncthreads();
        // bins
        const int win = q0 / W, a = win * W;
        const int centre = S.split[win].centre, scale = S.split[win].scale;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(&S.split[(warp * 256 + (g >> 2) * 128) / W].dir[qd * 4]);
        const uint32_t f[2] = {g & 1 ? 0u : w, g & 1 ? w : 0u};
        uint4 at[4];                              // the slots of the four lanes sharing g
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int place = (row_at(e) >> 1) * 16 + 2 * g + (row_at(e) & 1);
            at[e] = *reinterpret_cast<const uint4*>(S.pos + (warp * 32 + place) * LEAF_OWN);
        }
        int slot[LEAF_OWN], bin[LEAF_OWN];
        #pragma unroll
        for (int k = 0; k < LEAF_OWN; ++k) {
            uint32_t x[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t pair = k < 2 ? at[e].x : k < 4 ? at[e].y : k < 6 ? at[e].z : at[e].w;
                const int s = k & 1 ? pair >> 16 : pair & 0xffffu;
                x[e] = *reinterpret_cast<const uint32_t*>(&S.F[s * R + qd * 4]);
                if (row_at(e) == qd) slot[k] = s;
            }
            int32_t c[4] = {0, 0, 0, 0};
            mma_s8(c, x, f);
            bin[k] = score_bin(qd == 0 ? c[0] : qd == 1 ? c[1] : qd == 2 ? c[2] : c[3], centre, scale, LEAF_BINS);
        }
        for (int e = tid; e < windows * LEAF_BINS / 2; e += LEAF_THREADS) S.hist[0][e] = 0u;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < LEAF_OWN; ++k)
            if (q0 + k < m) atomicAdd(&S.hist[win][bin[k] >> 1], 1u << (16 * (bin[k] & 1)));
        __syncthreads();
        for (int i = warp; i < windows; i += LEAF_WARPS) {
            if (rows_of(i) <= W / 2) {
                if (lane == 0) { S.cut[i] = LEAF_BINS; S.ties[i] = 0; }
                continue;
            }
            const uint32_t h0 = S.hist[i][lane * 2], h1 = S.hist[i][lane * 2 + 1];
            const int count[4] = {(int)(h0 & 0xffffu), (int)(h0 >> 16), (int)(h1 & 0xffffu), (int)(h1 >> 16)};
            const int sum = count[0] + count[1] + count[2] + count[3];
            int ties = W / 2 - (int)warp_prefix(sum, lane), b = 0;
            if (ties >= 0 && ties < sum) {
                bool past = false;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    past |= ties < count[k];
                    if (!past) { ties -= count[k]; ++b; }
                }
                S.cut[i] = lane * 4 + b; S.ties[i] = ties;
            }
        }
        __syncthreads();
        // stable partition
        const int cut = S.cut[win], ties = S.ties[win], span = min(W / LEAF_OWN, 32);   // a window's lanes in a warp
        uint32_t own = 0;
        #pragma unroll
        for (int k = 0; k < LEAF_OWN; ++k)
            if (q0 + k < m) own += bin[k] < cut ? 1u : bin[k] == cut ? 1u << 16 : 0u;
        uint32_t before = own;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_sync(0xffffffffu, before, lane_of((l - o) & 31));
            if (l % span >= o) before += y;
        }
        if (l == 31) S.count[warp] = before;
        before -= own;
        __syncthreads();
        if (span == 32)
            for (int w = a / (32 * LEAF_OWN); w < warp; ++w) before += S.count[w];
        #pragma unroll
        for (int k = 0; k < LEAF_OWN; ++k) {
            const int x = q0 + k - a, below = before & 0xffffu, tied = before >> 16, lefts = below + min(tied, ties);
            if (q0 + k >= m) break;
            const bool in = bin[k] == cut, left = bin[k] < cut || (in && tied < ties);
            S.pos[a + (left ? lefts : W / 2 + x - lefts)] = (uint16_t)slot[k];
            before += in ? 1u << 16 : bin[k] < cut ? 1u : 0u;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int k = 0; k < LEAF_OWN; ++k)
        if (q0 + k < m) put(q0 + k, S.pos[q0 + k]);
#endif
}

void check_launch(const char* op) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": kernel launch failed: " + cudaGetErrorString(err));
}

}  // namespace

// q8 [BH, nq, D] and k8 [BH, nk, D] int8 by strides in bytes, channels stored at perm_d; kmean [BH, D] fp32 in logical
// order; scratch [BH, 6, D + 1, D] int32 -> dir8 [BH, 16, D] int8 (stored order), dsc and doff [BH, 16] fp32
extern "C" void sol_key_basis(const void* q8, int64_t q_head, int64_t q_row, int nq, const void* k8, int64_t k_head,
                              int64_t k_row, int nk, const void* kmean, int bh, int head_dim, void* scratch,
                              void* dir8, void* dsc, void* doff, cudaStream_t stream) {
    second_moments<<<dim3(BASIS_PARTS, bh), BASIS_THREADS, 0, stream>>>(
        (const int8_t*)q8, q_head, q_row, nq, (const int8_t*)k8, k_head, k_row, nk, head_dim, (int32_t*)scratch);
    check_launch("sol_key_basis");
    auto sampled = [](int n, int want) { return n / max(1, n / want); };
    key_basis<<<bh, BASIS_THREADS, 0, stream>>>(
        (int32_t*)scratch, sampled(nq, BASIS_QUERIES), sampled(nk, BASIS_KEYS), (const float*)kmean, head_dim,
        (int8_t*)dir8, (float*)dsc, (float*)doff);
    check_launch("sol_key_basis");
}

// feat [BH, n + 1, 16] int8, row n zero; src (null: the identity) and dst [BH, total] int32, nodes of `size` slots;
// scratch [BH, total] uint32
extern "C" void sol_group_top(const void* feat, const void* src, void* dst, void* scratch, int bh, int n, int size,
                              int total, int levels, cudaStream_t stream) {
    if (size >= 1 << 21)   // a warp's 16-bit counts
        throw std::runtime_error("sol_group_top: nodes have fewer than 2^21 slots");
    group_top<<<dim3(total / size * 2, bh), TOP_THREADS, 0, stream>>>(
        (const int8_t*)feat, (const int32_t*)src, (int32_t*)dst, (uint32_t*)scratch, n, size, total, levels);
    check_launch("sol_group_top");
}

// perm null: one node per head. order [BH, T] int32; size: at most LEAF_ROWS
extern "C" void sol_group_leaves(const void* feat, const void* perm, void* order, int bh, int n, int size, int total,
                                 int T, int start, bool stored, cudaStream_t stream) {
    if (size > LEAF_ROWS)
        throw std::runtime_error("sol_group_leaves: nodes have at most " + std::to_string(LEAF_ROWS) + " slots");
    const size_t smem = offsetof(LeafSmem, F) + (size_t)(size + 1) * R;   // more blocks fit an SM when nodes are small
    group_leaves<<<dim3(total / size, bh), LEAF_THREADS, smem, stream>>>(
        (const int8_t*)feat, (const int32_t*)perm, (int32_t*)order, n, size, total, T, start, stored);
    check_launch("sol_group_leaves");
}
