// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Exact BF16 attention for 128- and 256-wide heads on gfx11 WMMA (RDNA3 / RDNA3.5, wave32).
//
// Built around the 256-wide head, which is where the generic flash kernels fall off: an
// FP32 output tile of 16 queries x 256 channels is already 128 VGPRs per lane, and a Q
// tile held next to it in registers would be another 128. On gfx1151 split Q between
// LDS and registers shared across half-waves: 32 VGPRs instead of 128, with room
// for eight waves to reuse K and V. The smaller head keeps Q entirely in registers.
//
// * Transposed products. S^T = K Q^T and O^T = V^T P^T, so a WMMA accumulator lane holds
//   one query: the row max and row sum are per-lane plus one cross-half exchange, and
//   the P^T operand is built from the S^T accumulator in registers.
// * One workgroup = W waves = 16W queries. LDS holds any resident Q fragment-major,
//   one BN=32 key tile and its V^T. D=256: W=8 on gfx1151, 4 elsewhere, 64 KiB.
//   D=128: W=8, 16 KiB on gfx1151, 48 KiB elsewhere.
// * K and V^T are staged through registers one tile ahead: K during the S product, V
//   during the PV product, each written to LDS behind the barrier that frees it.
// * V^T stores each 16-key group as its 8 even keys then its 8 odd keys. That is the
//   order in which the S^T accumulator holds them per half-wave, so P^T needs four
//   cross-half permutes and no byte shuffles.
// * Global reads go through buffer descriptors spanning one head's rows: every lane
//   keeps one constant VGPR offset, the row and tile advance in SGPRs, and rows past
//   the end read as zero through the descriptor's range check (no clamps, no branches).
//   The tail tile's scores are masked to -inf, so those zero rows carry no weight.
// * Softmax is FP32, rescaled every tile; P is rounded to BF16 (RNE) for the PV product
//   while the denominator sums the FP32 probabilities, as the flash kernels do.
//
// q, k, v are [B, H(k), L, D] with any batch/head/row strides that are multiples of
// 8 elements and a unit channel stride; GQA maps query head h to KV head h / (H / Hk).
// The output is written token-major, o[b, l, h*D + c], with caller-supplied batch
// and row strides.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "../device_arch.h"
#include "../launchers.h"
#include "architecture_config.h"

namespace comfy::hip_backend {
namespace {

#if defined(COMFY_MMA_GFX11)
typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

#define BFA_FENCE() __builtin_amdgcn_sched_barrier(0)
#define BFA_GROUP(mask, n) __builtin_amdgcn_sched_group_barrier(mask, n, 0)
constexpr int kSchedWmma = 0x008;
constexpr int kSchedDsRead = 0x100;

// Two floats to packed BF16, round to nearest even (inputs are finite or zero).
__device__ __forceinline__ uint32_t pack_bf16_rne(float lo, float hi) {
    uint32_t a = __float_as_uint(lo), b = __float_as_uint(hi);
    a = a + 0x7FFFu + ((a >> 16) & 1u);
    b = b + 0x7FFFu + ((b >> 16) & 1u);
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
}

// The value lane l ^ 16 holds.
__device__ __forceinline__ int cross_half(int v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ float cross_half(float v) {
    return __int_as_float(cross_half(__float_as_int(v)));
}

// A raw buffer over `rows` rows of `stride` elements: [0, (rows - 1) * stride * 2 + row)
// bytes. The host checks that every offset this kernel forms fits in 32 bits.
template <int kRowBytes>
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rows_rsrc(const __bf16* base, int rows,
                                                           int64_t stride) {
    const int64_t extent = static_cast<int64_t>(rows - 1) * stride * 2 + kRowBytes;
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<__bf16*>(base), static_cast<short>(0),
                                             static_cast<int>(static_cast<uint32_t>(extent)),
                                             0x31004000);
}
__device__ __forceinline__ v4i load16(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    return __builtin_bit_cast(v4i, __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, 0));
}
#endif

// D: head width. W: waves per workgroup (16 queries each). BN: keys per tile.
template <int D, int W, int BN>
struct Bf16AttentionTile {
#if defined(__gfx1151__)
    static constexpr bool kRegisterQ = D == 128;
#else
    static constexpr bool kRegisterQ = false;
#endif
    static constexpr int kThreads = 32 * W;
    static constexpr int kBlockM = 16 * W;
    static constexpr int kRowBytes = 2 * D;
    static constexpr int kChunks = D / 8;          // 16-byte chunks per row
    static constexpr int kSlices = D / 16;         // 16-channel WMMA slices
    static constexpr int kKeyTiles = BN / 16;
    static constexpr int kVRowBytes = 2 * BN;      // one V^T row: one channel across the tile
    static constexpr int kVChunks = BN / 8;
    static constexpr int kKRowsPerPass = kThreads / kChunks;
    static constexpr int kKChunksPerThread = BN * kChunks / kThreads;
    // A K chunk's swizzle depends on its row mod 8: passes that are 8 rows apart share it.
    static constexpr int kKStoreBases = kKRowsPerPass >= 8 ? 1 : 8 / kKRowsPerPass;
    static constexpr int kKeyPairs = BN / 2;
    static constexpr int kVChunksPerPass = kThreads / kKeyPairs;
    static constexpr int kVUnitsPerThread = kKeyPairs * kChunks / kThreads;
    static constexpr bool kSplitQ = D == 256 && W == 8;
    static constexpr int kQLdsSlices = kRegisterQ ? 0 : (kSplitQ ? kSlices / 2 : kSlices);
    static constexpr int kQBytes = kBlockM * kQLdsSlices * 32;
    static constexpr int kLdsBytes = kQBytes + BN * kRowBytes + D * kVRowBytes;
    static_assert(kThreads % kChunks == 0 && kKChunksPerThread * kThreads == BN * kChunks,
                  "K staging split");
    static_assert(kKChunksPerThread % kKStoreBases == 0, "K store bases");
    static_assert(kThreads % kKeyPairs == 0 && kVUnitsPerThread * kThreads == kKeyPairs * kChunks,
                  "V staging split");
    static_assert((kVChunksPerPass * 4) % kVChunks == 0,
                  "the V^T store swizzle must repeat across passes");
    static_assert(kBlockM % kKRowsPerPass == 0, "Q staging split");
    static_assert((kVChunks & (kVChunks - 1)) == 0 && kSlices >= 2, "tile shape");
    static_assert(kLdsBytes <= 65536, "LDS");
};

template <int D, int W, int BN>
__global__ __launch_bounds__(32 * W) void bf16_attention_kernel(
    const __bf16* __restrict__ Q, const __bf16* __restrict__ K, const __bf16* __restrict__ V,
    __bf16* __restrict__ O, int heads, int group, int q_len, int kv_len, int64_t sqb, int64_t sqh,
    int64_t sql, int64_t skb, int64_t skh, int64_t skl, int64_t svb, int64_t svh, int64_t svl,
    int64_t sob, int64_t sol, float scale_log2) {
#if defined(COMFY_MMA_GFX11)
    using T = Bf16AttentionTile<D, W, BN>;
    constexpr int kRowBytes = T::kRowBytes, kVRowBytes = T::kVRowBytes, kVChunks = T::kVChunks;
    constexpr int kKeyTiles = T::kKeyTiles, kSlices = T::kSlices, kBlockM = T::kBlockM;
    constexpr int kKRows = T::kKRowsPerPass, kKBases = T::kKStoreBases;
    constexpr int kVPass = T::kVChunksPerPass;

    __shared__ __attribute__((aligned(16))) char sQ[T::kRegisterQ ? 1 : T::kQBytes];
    __shared__ __attribute__((aligned(16))) char sK[BN * kRowBytes];
    __shared__ __attribute__((aligned(16))) char sV[D * kVRowBytes];

    const int tid = threadIdx.x, lane = tid & 31, half = lane >> 4, r16 = lane & 15;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    // With token-major K/V, consecutive blocks on the same head can saturate
    // one set of cache channels. Skew by up to three heads, retaining K/V reuse.
    const int bh = T::kRegisterQ ? (blockIdx.y + blockIdx.x % 4) % gridDim.y : blockIdx.y;
    const int b = bh / heads, head = bh % heads, kv_head = head / group;
    const int q0 = blockIdx.x * kBlockM;

    const auto rq = rows_rsrc<kRowBytes>(Q + b * sqb + head * sqh + static_cast<int64_t>(q0) * sql,
                                         min(kBlockM, q_len - q0), sql);
    const auto rk = rows_rsrc<kRowBytes>(K + b * skb + kv_head * skh, kv_len, skl);
    const auto rv = rows_rsrc<kRowBytes>(V + b * svb + kv_head * svh, kv_len, svl);
    const uint32_t q_row = static_cast<uint32_t>(sql) * 2u;
    const uint32_t k_row = static_cast<uint32_t>(skl) * 2u;
    const uint32_t v_row = static_cast<uint32_t>(svl) * 2u;

    // sK rows: 16-byte chunk c = 8a + j of row r sits at r*kRowBytes + 128a + 16*(j ^ (r & 7)).
    int k_off[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) k_off[j] = r16 * kRowBytes + ((j ^ (r16 & 7)) << 4);
    // sV rows (one channel each): chunk c of row r sits at r*kVRowBytes + 16*(c ^ ((r >> 1) % n)).
    int v_off[kVChunks];
#pragma unroll
    for (int c = 0; c < kVChunks; ++c)
        v_off[c] = r16 * kVRowBytes + ((c ^ ((r16 >> 1) & (kVChunks - 1))) << 4);
    // Fragment-major: every Q read is one wave-local base plus an immediate.
    const int q_base = wave * T::kQLdsSlices * 512 + r16 * 16;

    auto k_frag = [&](int kt, int dt) {
        const int c0 = 2 * dt, c1 = 2 * dt + 1;
        const char* base = sK + kt * 16 * kRowBytes;
        const v4i x = *reinterpret_cast<const v4i*>(base + k_off[c0 & 7] + 128 * (c0 >> 3));
        const v4i y = *reinterpret_cast<const v4i*>(base + k_off[c1 & 7] + 128 * (c1 >> 3));
        const v8i r = {x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]};
        return __builtin_bit_cast(v16bf, r);
    };
    v16bf q_reg[kSlices];
    v4i q_half[kSlices / 2];
    auto q_frag = [&](int dt) {
        if constexpr (T::kRegisterQ) return q_reg[dt];
        if constexpr (T::kSplitQ) {
            if (dt >= T::kQLdsSlices) {
                v8i r;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int own = q_half[dt - T::kQLdsSlices][i];
                    const int other = cross_half(own);
                    r[i] = half ? other : own;
                    r[i + 4] = half ? own : other;
                }
                return __builtin_bit_cast(v16bf, r);
            }
        }
        const v4i x = *reinterpret_cast<const v4i*>(sQ + q_base + dt * 512);
        const v4i y = *reinterpret_cast<const v4i*>(sQ + q_base + dt * 512 + 256);
        const v8i r = {x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]};
        return __builtin_bit_cast(v16bf, r);
    };

    // K staging: rows row0 + m*kKRows of the tile, chunk ch.
    const int row0 = tid / T::kChunks, ch = tid % T::kChunks;
    const uint32_t k_voff = static_cast<uint32_t>(row0) * k_row + ch * 16;
    int k_st[kKBases];
#pragma unroll
    for (int p = 0; p < kKBases; ++p) {
        const int row = row0 + p * kKRows;
        k_st[p] = row * kRowBytes + 128 * (ch >> 3) + (((ch & 7) ^ (row & 7)) << 4);
    }
    // V staging unit: keys ka and ka + 2 of channel chunk c0 + m*kVPass, stored at key
    // positions pos and pos + 1 (even keys of a 16-key group first, then its odd keys).
    const int ps = tid % T::kKeyPairs, c0 = tid / T::kKeyPairs;
    const int grp = ps >> 3, par = (ps >> 2) & 1, jj = 2 * (ps & 3);
    const int ka = grp * 16 + 2 * jj + par, pos = grp * 16 + par * 8 + jj;
    const uint32_t v_voff = static_cast<uint32_t>(ka) * v_row + c0 * 16;
    const int kc = pos >> 3, kbyte = (pos & 7) * 2;
    int v_st[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v_st[i] = (c0 * 8 + 2 * i) * kVRowBytes + ((kc ^ ((c0 * 4 + i) & (kVChunks - 1))) << 4) +
                  kbyte;

    v4i k_stage[T::kKChunksPerThread];
    v4i v_stage_a[T::kVUnitsPerThread], v_stage_b[T::kVUnitsPerThread];
    auto load_k = [&](int k0) {
#pragma unroll
        for (int m = 0; m < T::kKChunksPerThread; ++m)
            k_stage[m] = load16(rk, k_voff, static_cast<uint32_t>(k0 + m * kKRows) * k_row);
    };
    // The store addresses are re-derived per call (the empty asm pins them in place): hoisted
    // out of the key loop, one address per staged chunk would take that many VGPRs and spill.
    auto store_k = [&]() {
        int kb[kKBases];
#pragma unroll
        for (int p = 0; p < kKBases; ++p) {
            kb[p] = k_st[p];
            __asm__ volatile("" : "+v"(kb[p]));
        }
#pragma unroll
        for (int m = 0; m < T::kKChunksPerThread; ++m)
            *reinterpret_cast<v4i*>(sK + kb[m % kKBases] + (m - m % kKBases) * kKRows * kRowBytes) =
                k_stage[m];
    };
    auto load_v = [&](int k0) {
#pragma unroll
        for (int m = 0; m < T::kVUnitsPerThread; ++m) {
            v_stage_a[m] = load16(rv, v_voff, static_cast<uint32_t>(k0) * v_row + m * kVPass * 16);
            v_stage_b[m] =
                load16(rv, v_voff, static_cast<uint32_t>(k0 + 2) * v_row + m * kVPass * 16);
        }
    };
    auto store_v = [&]() {
        int vb[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            vb[i] = v_st[i];
            __asm__ volatile("" : "+v"(vb[i]));
        }
#pragma unroll
        for (int m = 0; m < T::kVUnitsPerThread; ++m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t x = v_stage_a[m][i], y = v_stage_b[m][i];
                char* p = sV + vb[i] + m * kVPass * 8 * kVRowBytes;
                *reinterpret_cast<uint32_t*>(p) = __builtin_amdgcn_perm(y, x, 0x05040100u);
                *reinterpret_cast<uint32_t*>(p + kVRowBytes) =
                    __builtin_amdgcn_perm(y, x, 0x07060302u);
            }
        }
    };

    if constexpr (T::kRegisterQ) {
        // Both half-waves need the same fragment on gfx11. Read once per
        // lane here, rather than twice from LDS for every 32 keys.
        const uint32_t off = (wave * 16 + r16) * q_row;
#pragma unroll
        for (int dt = 0; dt < kSlices; ++dt) {
            const v4i x = load16(rq, off, dt * 32);
            const v4i y = load16(rq, off, dt * 32 + 16);
            const v8i r = {x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]};
            q_reg[dt] = __builtin_bit_cast(v16bf, r);
        }
    } else if constexpr (T::kSplitQ) {
        // Each half-wave owns eight channels per fragment. Duplicate only
        // at WMMA issue, not for the lifetime of the key loop.
        const uint32_t off = (wave * 16 + r16) * q_row + half * 16;
#pragma unroll
        for (int dt = 0; dt < T::kQLdsSlices; ++dt)
            *reinterpret_cast<v4i*>(sQ + q_base + dt * 512 + half * 256) =
                load16(rq, off, dt * 32);
#pragma unroll
        for (int dt = T::kQLdsSlices; dt < kSlices; ++dt)
            q_half[dt - T::kQLdsSlices] = load16(rq, off, dt * 32);
    } else {
        const uint32_t qv = static_cast<uint32_t>(row0) * q_row + ch * 16;
#pragma unroll
        for (int n = 0; n < kBlockM / kKRows; ++n) {
            const int row = row0 + n * kKRows;
            *reinterpret_cast<v4i*>(sQ + (row >> 4) * 16 * kRowBytes + ch * 256 +
                                    (row & 15) * 16) =
                load16(rq, qv, static_cast<uint32_t>(n * kKRows) * q_row);
        }
    }
    load_k(0);
    store_k();
    load_v(0);
    store_v();
    __syncthreads();

    v8f o[kSlices];
#pragma unroll
    for (int ct = 0; ct < kSlices; ++ct) o[ct] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m_run = -INFINITY, l_run = 0.f;

    const int tiles = (kv_len + BN - 1) / BN;
    for (int t = 0; t < tiles; ++t) {
        const int k0 = t * BN;
        const bool more = t + 1 < tiles;
        if (more) load_k(k0 + BN);
        BFA_FENCE();

        // S^T = K Q^T: lane (half, r16) holds query r16, keys kt*16 + 2e + half.
        v8f s[kKeyTiles];
#pragma unroll
        for (int kt = 0; kt < kKeyTiles; ++kt) s[kt] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int dt = 0; dt < kSlices; ++dt) {
            const v16bf qf = q_frag(dt);
#pragma unroll
            for (int kt = 0; kt < kKeyTiles; ++kt)
                s[kt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k_frag(kt, dt), qf, s[kt]);
        }
        // One fragment set of lookahead: deeper prefetch costs registers that spill.
        constexpr int reads = 2 * (kKeyTiles + (T::kQLdsSlices != 0));
        BFA_GROUP(kSchedDsRead, reads);
#pragma unroll
        for (int dt = 0; dt < kSlices - 1; ++dt) {
            BFA_GROUP(kSchedWmma, kKeyTiles);
            if (dt + 1 < T::kQLdsSlices)
                BFA_GROUP(kSchedDsRead, reads);
            else
                BFA_GROUP(kSchedDsRead, 2 * kKeyTiles);
        }
        BFA_GROUP(kSchedWmma, kKeyTiles);
        BFA_FENCE();

        if (k0 + BN > kv_len) {
#pragma unroll
            for (int kt = 0; kt < kKeyTiles; ++kt)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (k0 + kt * 16 + 2 * e + half >= kv_len) s[kt][e] = -INFINITY;
        }
        float mx = s[0][0];
#pragma unroll
        for (int kt = 0; kt < kKeyTiles; ++kt)
#pragma unroll
            for (int e = 0; e < 8; ++e) mx = fmaxf(mx, s[kt][e]);
        mx = fmaxf(mx, cross_half(mx)) * scale_log2;
        const float m_new = fmaxf(m_run, mx);
        const float alpha = __builtin_amdgcn_exp2f(m_run - m_new);
        m_run = m_new;
        l_run *= alpha;
        if (!(T::kRegisterQ || T::kSplitQ) || __any(alpha != 1.f)) {
#pragma unroll
            for (int ct = 0; ct < kSlices; ++ct) o[ct] *= alpha;
        }
        uint32_t pk[kKeyTiles][4];
#pragma unroll
        for (int kt = 0; kt < kKeyTiles; ++kt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float p0 =
                    __builtin_amdgcn_exp2f(__builtin_fmaf(s[kt][2 * i], scale_log2, -m_run));
                const float p1 =
                    __builtin_amdgcn_exp2f(__builtin_fmaf(s[kt][2 * i + 1], scale_log2, -m_run));
                l_run += p0 + p1;
                pk[kt][i] = pack_bf16_rne(p0, p1);
            }
        }
        BFA_FENCE();
        __syncthreads();  // every wave is done reading sK
        if (more) {
            store_k();
            load_v(k0 + BN);
        }
        BFA_FENCE();

        // O^T += V^T P^T. A P^T fragment row is 16 keys of one query: the lane's own
        // even (half 0) or odd (half 1) keys plus the other half's, matching sV's order.
#pragma unroll
        for (int ks = 0; ks < kKeyTiles; ++ks) {
            v8i pf;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int other = cross_half(static_cast<int>(pk[ks][i]));
                pf[i] = half ? other : static_cast<int>(pk[ks][i]);
                pf[4 + i] = half ? static_cast<int>(pk[ks][i]) : other;
            }
            const v16bf pb = __builtin_bit_cast(v16bf, pf);
            BFA_FENCE();
#pragma unroll
            for (int ct = 0; ct < kSlices; ++ct) {
                const char* vb = sV + ct * 16 * kVRowBytes;
                const v4i a0 = *reinterpret_cast<const v4i*>(vb + v_off[2 * ks]);
                const v4i a1 = *reinterpret_cast<const v4i*>(vb + v_off[2 * ks + 1]);
                const v8i av = {a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]};
                o[ct] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    __builtin_bit_cast(v16bf, av), pb, o[ct]);
            }
            BFA_GROUP(kSchedDsRead, 4);
#pragma unroll
            for (int ct = 0; ct < kSlices - 2; ++ct) {
                BFA_GROUP(kSchedWmma, 1);
                BFA_GROUP(kSchedDsRead, 2);
            }
            BFA_GROUP(kSchedWmma, 2);
            BFA_FENCE();
        }
        __syncthreads();  // every wave is done reading sV
        if (more) store_v();
    }

    // Epilogue: lane (half, r16) holds channels ct*16 + 2e + half of query r16. Trade
    // halves so each lane owns 8 consecutive channels, then store 16 bytes.
    l_run += cross_half(l_run);
    const float inv = 1.f / l_run;
    const int q = q0 + wave * 16 + r16;
    if (q < q_len) {
        __bf16* orow = O + b * sob + static_cast<int64_t>(q) * sol + head * D;
#pragma unroll
        for (int ct = 0; ct < kSlices; ++ct) {
            float give[4], got[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) give[i] = half ? o[ct][i] : o[ct][4 + i];
#pragma unroll
            for (int i = 0; i < 4; ++i) got[i] = cross_half(give[i]);
            float c[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float own = half ? o[ct][4 + i] : o[ct][i];
                c[2 * i] = (half ? got[i] : own) * inv;
                c[2 * i + 1] = (half ? own : got[i]) * inv;
            }
            const v4i w = {static_cast<int>(pack_bf16_rne(c[0], c[1])),
                           static_cast<int>(pack_bf16_rne(c[2], c[3])),
                           static_cast<int>(pack_bf16_rne(c[4], c[5])),
                           static_cast<int>(pack_bf16_rne(c[6], c[7]))};
            *reinterpret_cast<v4i*>(orow + ct * 16 + half * 8) = w;
        }
    }
#endif
}

bool select_gfx11(int device) {
    hipDeviceProp_t properties{};
    return hipGetDeviceProperties(&properties, device) == hipSuccess &&
           std::strncmp(properties.gcnArchName, "gfx11", 5) == 0;
}

// Read adjacent heads, not adjacent tokens: a token pitch of 8 KiB can
// otherwise funnel a whole workgroup's reads through the same channels.
__global__ void pack_bf16_heads(const uint4* src, uint4* dst, int heads, int64_t row_stride) {
    const int head = blockIdx.y * 16 + threadIdx.x / 16;
    const int chunk = threadIdx.x % 16;
    if (head < heads) {
        const int64_t token = blockIdx.x;
        dst[(int64_t(head) * gridDim.x + token) * 16 + chunk] =
            src[token * row_stride + head * 16 + chunk];
    }
}

// grid.y carries batch * heads; a larger batch goes out in slices that fit it.
constexpr int64_t kMaxGridY = 65535;

template <int D, int W, int BN>
void launch(const __bf16* q, const __bf16* k, const __bf16* v, __bf16* out, int batch, int heads,
            int kv_heads, int q_len, int kv_len, const int64_t* st, float scale_log2,
            hipStream_t stream) {
    using T = Bf16AttentionTile<D, W, BN>;
    const int per_launch = static_cast<int>(std::min<int64_t>(batch, kMaxGridY / heads));
    for (int b0 = 0; b0 < batch; b0 += per_launch) {
        const int n = std::min(per_launch, batch - b0);
        const dim3 grid((q_len + T::kBlockM - 1) / T::kBlockM, n * heads);
        bf16_attention_kernel<D, W, BN><<<grid, T::kThreads, 0, stream>>>(
            q + b0 * st[0], k + b0 * st[3], v + b0 * st[6], out + b0 * st[9], heads,
            heads / kv_heads, q_len, kv_len, st[0], st[1], st[2], st[3], st[4], st[5], st[6],
            st[7], st[8], st[9], st[10], scale_log2);
    }
}

}  // namespace
}  // namespace comfy::hip_backend

extern "C" void launch_pack_bf16_heads(const void* src, void* dst, int heads, int length,
                                       int64_t row_stride, hipStream_t stream) {
    comfy::hip_backend::pack_bf16_heads<<<dim3(length, (heads + 15) / 16), 256, 0, stream>>>(
        static_cast<const uint4*>(src), static_cast<uint4*>(dst), heads, row_stride / 8);
}

extern "C" int bf16_attention_block_rows(int head_dim) {
    using namespace comfy::hip_backend;
    switch (head_dim) {
        case 128: return Bf16AttentionTile<128, 8, 32>::kBlockM;
        case 256: return cached_device_query<select_gfx1151>() ? Bf16AttentionTile<256, 8, 32>::kBlockM
                                                              : Bf16AttentionTile<256, 4, 32>::kBlockM;
        default: return 0;
    }
}

extern "C" int launch_bf16_attention(const void* q, const void* k, const void* v, void* out,
                                     int head_dim, int batch, int heads, int kv_heads, int q_len,
                                     int kv_len, int64_t q_batch_stride, int64_t q_head_stride,
                                     int64_t q_row_stride, int64_t k_batch_stride,
                                     int64_t k_head_stride, int64_t k_row_stride,
                                     int64_t v_batch_stride, int64_t v_head_stride,
                                     int64_t v_row_stride, int64_t o_batch_stride,
                                     int64_t o_row_stride, float scale, hipStream_t stream) {
    using namespace comfy::hip_backend;
    // The kernel body is compiled for gfx11 only; anywhere else it is an empty stub.
    if (!cached_device_query<select_gfx11>()) return -1;
    if (q_len <= 0 || kv_len <= 0 || batch <= 0 || heads <= 0) return 0;
    if (heads > kMaxGridY || kv_heads <= 0 || heads % kv_heads != 0) return -2;
    const int64_t st[11] = {q_batch_stride, q_head_stride, q_row_stride, k_batch_stride,
                            k_head_stride,  k_row_stride,  v_batch_stride, v_head_stride,
                            v_row_stride,   o_batch_stride, o_row_stride};
    const auto* qp = static_cast<const __bf16*>(q);
    const auto* kp = static_cast<const __bf16*>(k);
    const auto* vp = static_cast<const __bf16*>(v);
    auto* op = static_cast<__bf16*>(out);
    const float scale_log2 = scale * 1.4426950408889634f;
    switch (head_dim) {
        case 128:
            launch<128, 8, 32>(qp, kp, vp, op, batch, heads, kv_heads, q_len, kv_len, st,
                               scale_log2, stream);
            return 0;
        case 256:
            if (cached_device_query<select_gfx1151>())
                launch<256, 8, 32>(qp, kp, vp, op, batch, heads, kv_heads, q_len, kv_len, st,
                                   scale_log2, stream);
            else
                launch<256, 4, 32>(qp, kp, vp, op, batch, heads, kv_heads, q_len, kv_len, st,
                                   scale_log2, stream);
            return 0;
        default:
            return -3;
    }
}
