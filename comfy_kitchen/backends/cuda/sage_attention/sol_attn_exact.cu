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

// Sol-Attn exact branch: each query block walks its routed key-block list,
// resuming the online softmax (o/m/l) from route's handover.
//
// All-INT8 MMA. The PV A operand wants 4 consecutive keys per lane where the
// score C layout gives 2; sol::perm_key (applied host-side to K and its
// scales) makes the repack free: score n-tiles (4kk, 4kk+1) hold lane q's
// logical keys 32kk+4q..+3. The K tile and the K scales are indexed by PHYSICAL slot,
// the V^T tile by LOGICAL key. K scales/bias are read straight from global ((ks, bias)
// of an adjacent column pair is one aligned 16 B load). Inputs are padded to
// Tp so the cp.async copies run unconditionally. The V scale and the 1/255 P
// scale are constant across key blocks and fold into the epilogue.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdint>

#include "sol_layout.cuh"

namespace {
using namespace sol;

constexpr int HD = HEAD_DIM, BQ = BLOCK, BK = BLOCK;
constexpr int NWARP = BQ / 16, NTHREADS = NWARP * 32;
constexpr int KC = TILE_KC, NKT = TILE_NKT, NT = TILE_NT;   // tile shapes: sol_layout.cuh
constexpr int LDK = TILE_LDK, LDV = TILE_LDV;               // K / V^T tile row strides, XOR-swizzled
constexpr int TILE_B = BK * LDK > HD * LDV ? BK * LDK : HD * LDV;   // bytes of a staged tile, K or V^T
// Staged tiles per block; occupancy beats depth here. Four (two K, two V^T) are what three blocks per SM leave
// room for up to head_dim 128. At 256 four are 64 KB, one block per SM where the registers allow two: three fit.
constexpr int NBUF = HD > 128 ? 3 : 4;
constexpr int SMEM = HD > 128 ? NBUF * TILE_B : 0;   // tiles past the static limit: sized at launch

// qi:  [B,T,H,D] int8
// qs:  [B,T,H] f32
// kiP: [B*H,Tp,D] int8 (perm_key + perm_d)   ksb: [B*H,Tp] float2 = (ks, bias)
// vTi: [B*H][block][D][64] int8 (vt_at; perm_d on keys, no perm_key)   vsc: [B*H,D] f32
// Held to 3 blocks/SM on sm_120, Ada and Ampere. Unbounded, the sm_89 and sm_80 builds take 220+ registers
// and fit only 2; the bound costs them an 8-48 B spill and is still faster (a 3080: 3.5-7% per call).
// Head_dim 64 fits 4 blocks in 128 registers without a spill (sm_120: 2% per call); a fourth block costs
// head_dim 96 1-2% and, on three tile buffers, 128 20%. Hopper and sm_100 stay unbounded.
#if SOL_HEAD_DIM <= 128 && defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900) || __CUDA_ARCH__ >= 1200)
#define SOL_EXACT_BOUNDS __launch_bounds__(NTHREADS, HD == 64 ? 4 : 3)
#else
#define SOL_EXACT_BOUNDS __launch_bounds__(NTHREADS)
#endif

// ORDERED (carriers in a row order: q rows and output through it, the summary tail's tiles) is its own
// instantiation: in the one kernel it costs the raster paths ~1%.
template <typename TOut, bool ORDERED, bool WRITE_LSE>
__global__ void SOL_EXACT_BOUNDS sol_exact_kernel(
    const int8_t* __restrict__ qi, const float* __restrict__ qs,
    const int8_t* __restrict__ kiP, const float2* __restrict__ ksb,
    const int8_t* __restrict__ vTi, const float* __restrict__ vsc,
    const uint16_t* __restrict__ blk_idx, const int32_t* __restrict__ blk_cnt,
    const __nv_bfloat16* __restrict__ o_part, const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const int8_t* __restrict__ vRow,          // [B*H,Tp,D] int8, row-major (token tiles)
    const uint32_t* __restrict__ tok_idx, const int32_t* __restrict__ tok_cnt, int n_tok,
    TOut* __restrict__ out,
    int T, int Tp, int H, int NTB, float scale_log2,
    const int32_t* __restrict__ ord,   // ORDERED: [B*H, T] row order of the carriers (output goes back through it)
    const int32_t* __restrict__ q_ord, // ORDERED: ord when the q carriers were left in source row order, else null
    // summary tail (all null without it)
    const int8_t* __restrict__ sum_k,       // [B*H,NPAD,D] int8 summary keys (perm_d)
    const float2* __restrict__ sum_sb,      // [B*H,NPAD] (ks, log2 mass)
    const int8_t* __restrict__ sum_vT,      // [B*H][group][D][64] int8 summary V (vt_at), block n at perm_d(perm_key(n & 63)) of its group
    const uint32_t* __restrict__ sum_bits,  // [B*H,NQ,ceil(NTB/32)] unrouted blocks per query block
    int NPAD, float* __restrict__ lse, const float* __restrict__ kmean)
{
#if SOL_SUPPORTED_ARCH
#if SOL_HEAD_DIM > 128
    extern __shared__ __align__(16) int8_t sT[];
#else
    __shared__ __align__(16) int8_t sT[NBUF * TILE_B];
#endif
#define BUF(b)  (sT + (size_t)(b) * TILE_B)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, qd = lane & 3;
    const int q_block = blockIdx.x, bh = blockIdx.y;
    const int batch = bh / H, head = bh % H;
    const int64_t bh_base = (int64_t)batch * T * H * HD + (int64_t)head * HD;
    const int64_t bh_s    = (int64_t)batch * T * H + head;
    const int64_t vT_base = (int64_t)bh * HD * Tp;
    const int64_t vsc_base = (int64_t)bh * HD;
    const int64_t kp_base = (int64_t)bh * Tp;   // pre-permuted K is [B*H, Tp, D]
    const int64_t kd_base = (int64_t)bh * Tp * HD;

    const int q_row0 = q_block * BQ + warp * 16 + g;

    uint32_t qa[KC][4];
    float qsc[2];
    {
        int r0 = min(q_row0, T - 1), r1 = min(q_row0 + 8, T - 1);
        if (ORDERED && q_ord) { r0 = q_ord[(int64_t)bh * T + r0]; r1 = q_ord[(int64_t)bh * T + r1]; }
        const int8_t* p0 = qi + bh_base + (int64_t)r0 * H * HD;
        const int8_t* p1 = qi + bh_base + (int64_t)r1 * H * HD;
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            const int c0 = kc * 32 + qd * 8;      // perm_d put a0 and a2 side by side
            const uint2 a0 = *reinterpret_cast<const uint2*>(p0 + c0);
            const uint2 a1 = *reinterpret_cast<const uint2*>(p1 + c0);
            qa[kc][0] = a0.x; qa[kc][2] = a0.y;
            qa[kc][1] = a1.x; qa[kc][3] = a1.y;
        }
        qsc[0] = qs[bh_s + (int64_t)r0 * H] * scale_log2;
        qsc[1] = qs[bh_s + (int64_t)r1 * H] * scale_log2;
    }

    const uint16_t* my_idx = blk_idx + (int64_t)(bh * gridDim.x + q_block) * NTB;
    const int n_blocks = blk_cnt[bh * gridDim.x + q_block];

    // resume route's state: one (o, m, l) per (b, h, query block)
    float o_acc[NT][4];
    float m_r[2], l_r[2], c_r[2];   // c_r: scale o_acc / l_r are carried in
    {
        const int64_t qb_s = (int64_t)bh * gridDim.x + q_block;
        const __nv_bfloat16* orow = o_part + qb_s * HD;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + qd * 2;
            const float v0 = __bfloat162float(orow[c]);
            const float v1 = __bfloat162float(orow[c + 1]);
            o_acc[nt][0] = v0; o_acc[nt][2] = v0;
            o_acc[nt][1] = v1; o_acc[nt][3] = v1;
        }
        m_r[0] = m_r[1] = m_part[qb_s];
        c_r[0] = c_r[1] = m_part[qb_s];
        l_r[0] = l_r[1] = l_part[qb_s];
    }

    // Staging: thread tid copies the 16-byte chunks tid + NTHREADS * i (i < CPT) of the K tile and of the V^T
    // tile, each a contiguous run of the source. The swizzles repeat every pass (KROWS K rows / 32 V^T rows),
    // so the destinations advance at a constant stride and a tile costs two base pointers. Head_dim 96 is the
    // exception: a K pass ends mid-row there, and each K chunk keeps its own offset.
    constexpr int KCH = HD / 16, CPT = HD / 32;   // 16 B chunks per K row; chunks per thread and tile
    constexpr int KROWS = NTHREADS / KCH;         // K rows per pass, when it is whole rows
    constexpr bool K_STRIDE = KROWS * KCH == NTHREADS;
    static_assert(NTHREADS == 128 && BK * KCH == CPT * NTHREADS, "staging assumes HD / 32 chunks per thread");
    int sk_off[CPT];   // only [0] is live under K_STRIDE
    #pragma unroll
    for (int i = 0; i < CPT; ++i) {
        const unsigned c = tid + i * NTHREADS, r = c / KCH;   // unsigned: shifts at a power-of-two width
        sk_off[i] = r * LDK + (((c % KCH) ^ swz_k(r)) << 4);
    }
    const int sv_off = (tid >> 2) * LDV + (((tid & 3) ^ swz_v(tid >> 2)) << 4);   // + i * 32 * LDV
    const int8_t* const k_src0 = kiP + kd_base + tid * 16;                        // + block * BK * HD + i * NTHREADS * 16
    const int8_t* const v_src0 = vTi + vT_base + tid * 16;                        // + block * HD * BK + i * 32 * BK
    auto stage_k = [&](int kbi, int buf) {   // kbi is a block id
        const int8_t* src = k_src0 + (int64_t)kbi * BK * HD;
        #pragma unroll
        for (int i = 0; i < CPT; ++i)
            cp_async16(BUF(buf) + (K_STRIDE ? sk_off[0] + i * KROWS * LDK : sk_off[i]), src + i * NTHREADS * 16);
    };
    auto stage_v = [&](int kbi, int buf) {
        const int8_t* src = v_src0 + (int64_t)kbi * HD * BK;
        #pragma unroll
        for (int i = 0; i < CPT; ++i) cp_async16(BUF(buf) + sv_off + i * 32 * LDV, src + i * 32 * BK);
    };

    // The tiles' halves K(0), V(0), K(1), V(1), ... go through the buffers in rotation: half i sits in buffer
    // i % NBUF and is requested once half i - NBUF has been read, which leaves NBUF - 2 later requests in flight
    // when it is waited for. A tile's K is read in its first half (scores) and its V in the second (P.V), so
    // with four buffers a half has one and a half tiles to land, with three half a tile.
    static_assert(NBUF == 3 || NBUF == 4, "the requests below name the halves of three or four buffers");
    int kbi0 = n_blocks > 0 ? my_idx[0] : 0;   // block of tile kb
    int kbi1 = n_blocks > 1 ? my_idx[1] : 0;   // block of tile kb + 1
    auto request = [&](int half, int kbi) {   // half 2t is tile t's K, 2t + 1 its V^T; kbi is the tile's block
        if (half >> 1 < n_blocks) {
            if (half & 1) stage_v(kbi, half % NBUF);
            else stage_k(kbi, half % NBUF);
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < NBUF - 1; ++i) request(i, i < 2 ? kbi0 : kbi1);

    auto compute_tile = [&](const float2* kb_src) {   // K in buffer 0, V^T in buffer 1
        int32_t s_acc[NKT][4];
        tile_qk(BUF(0), qa, g, qd, s_acc);
        float p_val[NKT][4];
        float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};   // floor: 2^-20 under the running max
        bool has[2] = {true, true};                         // routed blocks always hold live keys
        tile_scores<true>(s_acc, kb_src, qsc, qd, p_val, bmax);
        tile_softmax_pv<false>(p_val, bmax, has, BUF(1), g, qd, m_r, l_r, c_r, o_acc);
    };

    for (int kb = 0; kb < n_blocks; ++kb) {
        const int kbi2 = kb + 2 < n_blocks ? my_idx[kb + 2] : 0;   // read half a tile before its use
        cp_wait<NBUF - 2>();   // K(kb) has landed
        __syncthreads();       // ... for every thread, and no one still reads V(kb - 1)
        int32_t s_acc[NKT][4];
        tile_qk(BUF(2 * kb % NBUF), qa, g, qd, s_acc);
        request(2 * kb + NBUF - 1, kbi1);   // into V(kb - 1)'s buffer: V(kb + 1) of four, K(kb + 1) of three
        float p_val[NKT][4];
        float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};   // floor: 2^-20 under the running max
        bool has[2] = {true, true};                         // routed blocks always hold live keys
        tile_scores<true>(s_acc, ksb + kp_base + (int64_t)kbi0 * BK, qsc, qd, p_val, bmax);
        cp_wait<NBUF - 2>();   // V(kb) has landed
        __syncthreads();       // ... for every thread, and no one still reads K(kb)
        tile_softmax_pv<false>(p_val, bmax, has, BUF((2 * kb + 1) % NBUF), g, qd, m_r, l_r, c_r, o_acc);
        request(2 * kb + NBUF, NBUF == 4 ? kbi2 : kbi1);   // into K(kb)'s buffer: K(kb + 2) of four, V(kb + 1) of three
        kbi0 = kbi1;
        kbi1 = kbi2;
    }

    // token tiles: the listed tokens gathered into the block layout
    if (n_tok > 0) {
        cp_wait<0>();
        __syncthreads();
        // (scale, bias) go in an idle tile buffer: more static smem would cost a CTA/SM
        float2* sKsb = reinterpret_cast<float2*>(BUF(2));
        const int NG = (gridDim.x + TOK_GROUP - 1) / TOK_GROUP;   // one list per group
        const int64_t qs_tok = (int64_t)bh * NG + q_block / TOK_GROUP;
        const int n_sel = min(tok_cnt[qs_tok], n_tok);
        const uint32_t* my_tok = tok_idx + qs_tok * n_tok;
        constexpr int VEC = HD / 16;
        for (int ti = 0; ti < (n_sel + BK - 1) / BK; ++ti) {
            const int nvalid = min(BK, n_sel - ti * BK);
            for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {
                const int p = idx / VEC, c16 = idx % VEC, jj = perm_key(p);
                int8_t* dst = BUF(0) + p * LDK + ((c16 ^ swz_k(p)) << 4);
                if (jj < nvalid) {
                    const uint32_t t = my_tok[ti * BK + jj];
                    cp_async16(dst, kiP + kd_base + ((int64_t)(t >> 6) * BK + perm_key_inv(t & 63)) * HD + c16 * 16);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < BK) {
                const int jj = perm_key(tid);
                float2 kb = make_float2(0.f, NEG);
                if (jj < nvalid) {
                    const uint32_t t = my_tok[ti * BK + jj];
                    kb = ksb[kp_base + (int64_t)(t >> 6) * BK + perm_key_inv(t & 63)];
                }
                sKsb[tid] = kb;
            }
            for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {
                const int j = idx / VEC, c16 = idx % VEC, kp = perm_d(j);
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (j < nvalid)
                    raw = *reinterpret_cast<const uint4*>(
                        vRow + ((int64_t)bh * Tp + my_tok[ti * BK + j]) * HD + c16 * 16);
                const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int c = c16 * 16 + i;
                    BUF(1)[c * LDV + (((kp >> 4) ^ swz_v(c)) << 4) + (kp & 15)] = (int8_t)b[i];
                }
            }
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            compute_tile(sKsb);
            __syncthreads();
        }
    }

    // summary tiles: 64 key blocks per tile, each one virtual key whose bias carries the block's mass,
    // scored by every row with its own query
    if (ORDERED && sum_bits) {
        cp_wait<0>();
        __syncthreads();
        float2* sKsb = reinterpret_cast<float2*>(BUF(2));   // as the token tiles: no smem to spare
        const uint32_t* my_bits = sum_bits + ((int64_t)bh * gridDim.x + q_block) * ((NTB + 31) >> 5);
        constexpr int VEC = HD / 16;
        for (int base = 0; base < NTB; base += BK) {
            const uint32_t w0 = my_bits[base >> 5], w1 = base + 32 < NTB ? my_bits[(base >> 5) + 1] : 0u;
            if (!(w0 | w1)) continue;   // nothing of this group is in the tail (same for the whole CTA)
            for (int idx = tid; idx < BK * VEC; idx += NTHREADS) {
                const int p = idx / VEC, c16 = idx % VEC;
                cp_async16(BUF(0) + p * LDK + ((c16 ^ swz_k(p)) << 4),
                           sum_k + ((int64_t)bh * NPAD + base + p) * HD + c16 * 16);
            }
            for (int idx = tid; idx < HD * 4; idx += NTHREADS) {
                const int c = idx >> 2, part = idx & 3;
                cp_async16(BUF(1) + c * LDV + ((part ^ swz_v(c)) << 4),
                           sum_vT + (int64_t)bh * HD * NPAD + vt_at(base / BK, c) + part * 16);
            }
            if (tid < BK)
                sKsb[tid] = (((tid < 32 ? w0 : w1) >> (tid & 31)) & 1u)
                    ? sum_sb[(int64_t)bh * NPAD + base + tid] : make_float2(0.f, NEG);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            compute_tile(sKsb);
            __syncthreads();
        }
    }

    // l is zero only when a row got no mass from either branch; zeros are right there
    const float inv0 = 1.f / fmaxf(l_r[0], 1e-30f);
    const float inv1 = 1.f / fmaxf(l_r[1], 1e-30f);
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = q_row0 + rr * 8;
        if (r >= T) continue;
        const int o = ORDERED ? ord[(int64_t)bh * T + r] : r;
        if (o < 0) continue;   // an empty slot of the order
        if constexpr (WRITE_LSE) {
            const int8_t* qrow = qi + bh_base + (int64_t)r * H * HD;
            float shift = 0.f;
            #pragma unroll
            for (int d = qd; d < HD; d += 4)
                shift = fmaf((float)qrow[perm_d(d)], kmean[(int64_t)bh * HD + d], shift);
            const unsigned quad = 0xfu << (lane & ~3);
            shift += __shfl_xor_sync(quad, shift, 1);
            shift += __shfl_xor_sync(quad, shift, 2);
            // l is scaled by 255 and carried relative to c, the last tile maximum.
            // Undo key centering before putting this partition in the natural-log score domain.
            if (qd == 0)
                lse[(int64_t)bh * T + o] = l_r[rr] > 0.f
                    ? (c_r[rr] + log2f(l_r[rr] / 255.f) + shift * qsc[rr]) * 0.6931471805599453f
                    : -CUDART_INF_F;
        }
        const float inv = rr ? inv1 : inv0;
        TOut* orow = out + bh_base + (int64_t)o * H * HD;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + qd * 2;
            orow[c]     = from_f32<TOut>(o_acc[nt][rr * 2]     * inv * vsc[vsc_base + c]);
            orow[c + 1] = from_f32<TOut>(o_acc[nt][rr * 2 + 1] * inv * vsc[vsc_base + c + 1]);
        }
    }
#endif  // SOL_SUPPORTED_ARCH
}

}  // namespace

void launch_sol_exact(
    const void* qi, const void* qs, const void* kiP, const void* ksb,
    const void* vTi, const void* vsc,
    const void* blk_idx, const void* blk_cnt,
    const void* o_part, const void* m_part, const void* l_part,
    const void* vRow, const void* tok_idx, const void* tok_cnt, int n_tok, void* out,
    int B, int T, int Tp, int H, int NQ, int NTB,
    float scale_log2, int elem, cudaStream_t stream, const void* ord, const void* q_ord,
    const void* sum_k, const void* sum_sb, const void* sum_vT, const void* sum_bits, int NPAD,
    float* lse, const float* kmean)
{
    dim3 grid(NQ, B * H);
#define SOLX_LAUNCH(TOut, ORD, LSE)                                                         \
    allow_smem(sol_exact_kernel<TOut, ORD, LSE>, SMEM);                                     \
    sol_exact_kernel<TOut, ORD, LSE><<<grid, NTHREADS, SMEM, stream>>>(                     \
        (const int8_t*)qi, (const float*)qs, (const int8_t*)kiP, (const float2*)ksb,   \
        (const int8_t*)vTi, (const float*)vsc,                                         \
        (const uint16_t*)blk_idx, (const int32_t*)blk_cnt,                             \
        (const __nv_bfloat16*)o_part, (const float*)m_part, (const float*)l_part,     \
        (const int8_t*)vRow, (const uint32_t*)tok_idx, (const int32_t*)tok_cnt, n_tok, \
        (TOut*)out, T, Tp, H, NTB, scale_log2, (const int32_t*)ord, (const int32_t*)q_ord, \
        (const int8_t*)sum_k, (const float2*)sum_sb, (const int8_t*)sum_vT,            \
        (const uint32_t*)sum_bits, NPAD, lse, kmean)
    if (lse) {
        if (elem == sol::SOL_FP32) { SOLX_LAUNCH(float, true, true); }
        else if (elem == sol::SOL_FP16) { SOLX_LAUNCH(__half, true, true); }
        else { SOLX_LAUNCH(__nv_bfloat16, true, true); }
    } else if (ord) {
        if (elem == sol::SOL_FP32) { SOLX_LAUNCH(float, true, false); }
        else if (elem == sol::SOL_FP16) { SOLX_LAUNCH(__half, true, false); }
        else { SOLX_LAUNCH(__nv_bfloat16, true, false); }
    } else {
        if (elem == sol::SOL_FP32) { SOLX_LAUNCH(float, false, false); }
        else if (elem == sol::SOL_FP16) { SOLX_LAUNCH(__half, false, false); }
        else { SOLX_LAUNCH(__nv_bfloat16, false, false); }
    }
#undef SOLX_LAUNCH
}

