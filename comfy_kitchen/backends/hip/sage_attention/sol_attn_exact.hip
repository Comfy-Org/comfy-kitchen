// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Sol-Attn exact branch: each query block walks its routed key-block list, then
// the token list sol_attn_token.hip left for its group, resuming the online
// softmax (o / m / l) from the handover.
//
// All-INT8, and transposed like int8_attn.hip: S^T = K @ Q^T puts one query on a
// lane with eight keys in its accumulator, so the softmax is scalar per lane and
// P^T is already the u8 A operand of O^T = V^T @ P^T. That is what the CUDA source
// buys with sol::perm_key instead; neither the keys nor the channels are permuted
// here. K's (scale, bias) pairs are staged alongside the tile because the key index
// is half-wave uniform, so every lane of a half reads the same pair.
//
// The u8 P scale and the per-channel V scale are constant across key blocks and
// fold into the epilogue; l sums the packed bytes so numerator and denominator
// quantize identically.
#include <hip/hip_runtime.h>

#include <cstdint>

#include "sol_common.h"

namespace comfy::hip_backend::sol {
namespace {

constexpr int HD = kHeadDim;
constexpr int BQ = kBlock;  // queries per workgroup: one query block
constexpr int BK = kBlock;  // keys per routed block
constexpr int NWAVE = BQ / 16, kThreads = NWAVE * 32;
constexpr int DT = HD / 16;  // contraction tiles for S = K Q^T
constexpr int KT = BK / 16;  // score key tiles
// At 256 a full row of output accumulators spills: the grid's z halves split the channels, each
// recomputing the scores (identical, so m and l agree) for its own 128.
constexpr int kSplit = HD > 128 ? 2 : 1;
constexpr int HO = HD / kSplit;  // output channels per workgroup
constexpr int NT = HO / 16;      // output channel tiles

#if defined(COMFY_MMA_GFX11)
constexpr int kLdsPad = 16;
#else
constexpr int kLdsPad = 8;
#endif
constexpr int kStrideK = HD + kLdsPad;
constexpr int kStrideV = BK + kLdsPad;

// qi:  [B,T,H,D] int8                  qs:  [B,T,H] f32
// ki:  [B*H,Tp,D] int8                 ksb: [B*H,Tp] float2 = (ks, bias)
// vT:  [B*H][block][D][64] int8 (vt_at)    vsc: [B*H,D] f32
// ORDERED (carriers in a row order: q rows and output through it, the summary tail's
// tiles) is its own instantiation, so the raster paths carry none of it.
template <typename TOut, bool ORDERED>
__global__ __launch_bounds__(kThreads) void sol_exact_kernel(
    const int8_t* __restrict__ qi, const float* __restrict__ qs, const int8_t* __restrict__ ki,
    const float2* __restrict__ ksb, const int8_t* __restrict__ vT, const float* __restrict__ vsc,
    const uint16_t* __restrict__ blk_idx, const int32_t* __restrict__ blk_cnt,
    const __bf16* __restrict__ o_part, const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const int8_t* __restrict__ vRow,  // [B*H, Tp, D] int8, row-major (gathered token tiles)
    const uint32_t* __restrict__ tok_idx, const int32_t* __restrict__ tok_cnt, int n_tok,
    TOut* __restrict__ out, int T, int Tp, int H, int NTB, float scale_log2,
    const int32_t* __restrict__ ord,    // ORDERED: [B*H, T] row order of the carriers
    const int32_t* __restrict__ q_ord,  // ORDERED: ord when the q carriers are in source row order
    // summary tail (all null without it)
    const int8_t* __restrict__ sum_k,       // [B*H,NPAD,D] int8 summary keys
    const float2* __restrict__ sum_sb,      // [B*H,NPAD] (ks, log2 mass)
    const int8_t* __restrict__ sum_vT,      // [B*H,D,NPAD] int8 summary V
    const uint32_t* __restrict__ sum_bits,  // [B*H,NQ,ceil(NTB/32)] unrouted blocks per query block
    int NPAD, float* __restrict__ lse) {
    __shared__ __attribute__((aligned(16))) int8_t sK[BK * kStrideK];
    __shared__ __attribute__((aligned(16))) int8_t sVt[HO * kStrideV];
    __shared__ float2 sKsb[BK];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int r = frag_row(lane);
    const int q_block = blockIdx.x, bh = blockIdx.y, c0 = blockIdx.z * HO;
    const int batch = bh / H, head = bh % H;
    const int64_t bh_base = static_cast<int64_t>(batch) * T * H * HD + static_cast<int64_t>(head) * HD;
    const int64_t bh_s = static_cast<int64_t>(batch) * T * H + head;
    const int64_t vT_base = static_cast<int64_t>(bh) * HD * Tp;
    const int64_t vsc_base = static_cast<int64_t>(bh) * HD;
    const int64_t kp_base = static_cast<int64_t>(bh) * Tp;
    const int64_t kd_base = static_cast<int64_t>(bh) * Tp * HD;

    const int q_row = q_block * BQ + wave * 16 + r;
    int q_clamped = imin(q_row, T - 1);
    if (ORDERED && q_ord) q_clamped = q_ord[static_cast<int64_t>(bh) * T + q_clamped];

    typename MmaInt8::Frag q_frag[DT];
    {
        const int8_t* qrow = qi + bh_base + static_cast<int64_t>(q_clamped) * H * HD;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) q_frag[dt] = MmaInt8::load_aligned(qrow, 0, dt * 16, 0, lane);
    }
    const float qsc = qs[bh_s + static_cast<int64_t>(q_clamped) * H] * scale_log2;

    const size_t qb_s = static_cast<size_t>(bh) * gridDim.x + q_block;
    const uint16_t* my_idx = blk_idx + qb_s * NTB;
    const int n_blocks = blk_cnt[qb_s];

    // resume route's state: one (o, m, l) per (b, h, query block)
    float o_acc[NT][8];
    {
        const __bf16* orow = o_part + qb_s * HD + c0;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) load_o_tile<__bf16>(orow, nt * 16, o_acc[nt], lane);
    }
    float m_r = m_part[qb_s], l_r = l_part[qb_s], c_r = m_r;   // c_r: scale o_acc / l_r are carried in

    // A staged tile is the same shape either way, so both walks end in this body.
    auto compute_tile = [&]() {
        typename MmaInt8::Acc s_acc[KT];
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            s_acc[kt] = MmaInt8::zero();
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                s_acc[kt] = MmaInt8::mma(
                    MmaInt8::load_aligned(sK, kt * 16 + r, dt * 16, kStrideK, lane), q_frag[dt],
                    s_acc[kt]);
            }
        }

        float p_val[KT][8];
        // P is quantized against the block max (floored 2^-20 under the running
        // max) so every block gets the full u8 range
        float bmax = m_r - 20.f;
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float2 kb2 = sKsb[kt * 16 + acc_row(lane, e)];
                // A dead key carries a zero scale and a kNeg bias, so its score is kNeg.
                const float s = fmaf(static_cast<float>(s_acc[kt][e]), qsc * kb2.x, kb2.y);
                p_val[kt][e] = s;
                bmax = fmaxf(bmax, s);
            }
        }
        bmax = fmaxf(bmax, swap_half_wave(bmax));
        const float alpha = exp2f(c_r - bmax);
        c_r = bmax;
        m_r = fmaxf(m_r, bmax);

        // u8 P scale folded into the exponent (+log2 255); l carries it too
        const float m_off = bmax - kProbU8Offset;
        typename MmaInt8::Frag p_frag[KT];
        uint32_t li = 0u;
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t packed[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                packed[e] = prob_to_u8(exp2f(p_val[kt][e] - m_off));
                li += packed[e];
            }
            p_frag[kt] = pack_prob_frag(packed, lane);
        }
        li += swap_half_wave_b32(li);
        l_r = fmaf(l_r, alpha, static_cast<float>(li));

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            typename MmaInt8::Acc partial = MmaInt8::zero();
#pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                partial = MmaInt8::mma_ub(
                    MmaInt8::load_aligned(sVt, nt * 16 + r, kt * 16, kStrideV, lane), p_frag[kt],
                    partial);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_acc[nt][e] = fmaf(o_acc[nt][e], alpha, static_cast<float>(partial[e]));
            }
        }
    };

    for (int kb = 0; kb < n_blocks; ++kb) {
        const int64_t k0 = static_cast<int64_t>(my_idx[kb]) * BK;

        __syncthreads();
        for (int idx = tid; idx < BK * (HD / 8); idx += kThreads) {
            const int p = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8;
            *reinterpret_cast<uint2*>(sK + p * kStrideK + c8) =
                *reinterpret_cast<const uint2*>(ki + kd_base + (k0 + p) * HD + c8);
        }
        for (int idx = tid; idx < HO * (BK / 8); idx += kThreads) {
            const int c = idx / (BK / 8), part = (idx % (BK / 8)) * 8;
            *reinterpret_cast<uint2*>(sVt + c * kStrideV + part) = *reinterpret_cast<const uint2*>(
                vT + vT_base + vt_at(my_idx[kb], c0 + c) + part);
        }
        for (int idx = tid; idx < BK; idx += kThreads) sKsb[idx] = ksb[kp_base + k0 + idx];
        __syncthreads();
        compute_tile();
    }

    // No perm_key here, so a listed token id indexes ki / ksb / vRow directly.
    if (n_tok > 0) {
        const int NG = (gridDim.x + kTokGroup - 1) / kTokGroup;   // one list per group
        const size_t qs_tok = static_cast<size_t>(bh) * NG + q_block / kTokGroup;
        const int n_sel = imin(tok_cnt[qs_tok], n_tok);
        const uint32_t* my_tok = tok_idx + qs_tok * n_tok;
        for (int ti = 0; ti < (n_sel + BK - 1) / BK; ++ti) {
            const int nvalid = imin(BK, n_sel - ti * BK);
            __syncthreads();
            for (int idx = tid; idx < BK * (HD / 8); idx += kThreads) {
                const int p = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8;
                uint2 val = make_uint2(0u, 0u);
                if (p < nvalid) {
                    val = *reinterpret_cast<const uint2*>(
                        ki + kd_base + static_cast<int64_t>(my_tok[ti * BK + p]) * HD + c8);
                }
                *reinterpret_cast<uint2*>(sK + p * kStrideK + c8) = val;
            }
            // a padded slot carries a zero scale and a kNeg bias, like a dead key
            for (int idx = tid; idx < BK; idx += kThreads) {
                sKsb[idx] = idx < nvalid ? ksb[kp_base + my_tok[ti * BK + idx]]
                                         : make_float2(0.f, kNeg);
            }
            // V^T wants keys contiguous per channel, so an arbitrary token set has
            // to come from the row-major copy and be scattered byte by byte
            for (int idx = tid; idx < (HO / 16) * BK; idx += kThreads) {
                const int c16 = (idx / BK) * 16, p = idx % BK;
                __attribute__((aligned(16))) int8_t raw[16] = {0};
                if (p < nvalid) {
                    *reinterpret_cast<uint4*>(raw) = *reinterpret_cast<const uint4*>(
                        vRow + (static_cast<int64_t>(bh) * Tp + my_tok[ti * BK + p]) * HD + c0 + c16);
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) sVt[(c16 + i) * kStrideV + p] = raw[i];
            }
            __syncthreads();
            compute_tile();
        }
    }

    // summary tiles: 64 key blocks per tile, each one virtual key whose bias carries the
    // block's mass, scored by every row with its own query
    if (ORDERED && sum_bits) {
        const uint32_t* my_bits = sum_bits + qb_s * ((NTB + 31) >> 5);
        for (int base = 0; base < NTB; base += BK) {
            const uint32_t w0 = my_bits[base >> 5];
            const uint32_t w1 = base + 32 < NTB ? my_bits[(base >> 5) + 1] : 0u;
            if (!(w0 | w1)) continue;   // nothing of this group is in the tail (uniform)
            __syncthreads();
            for (int idx = tid; idx < BK * (HD / 8); idx += kThreads) {
                const int p = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8;
                *reinterpret_cast<uint2*>(sK + p * kStrideK + c8) = *reinterpret_cast<const uint2*>(
                    sum_k + (static_cast<int64_t>(bh) * NPAD + base + p) * HD + c8);
            }
            for (int idx = tid; idx < HO * (BK / 8); idx += kThreads) {
                const int c = idx / (BK / 8), part = (idx % (BK / 8)) * 8;
                *reinterpret_cast<uint2*>(sVt + c * kStrideV + part) = *reinterpret_cast<const uint2*>(
                    sum_vT + (static_cast<int64_t>(bh) * HD + c0 + c) * NPAD + base + part);
            }
            for (int idx = tid; idx < BK; idx += kThreads) {
                sKsb[idx] = (((idx < 32 ? w0 : w1) >> (idx & 31)) & 1u)
                                ? sum_sb[static_cast<int64_t>(bh) * NPAD + base + idx]
                                : make_float2(0.f, kNeg);
            }
            __syncthreads();
            compute_tile();
        }
    }

    if (q_row >= T) return;
    // l is zero only when a row got no mass from either branch; zeros are right there
    const float inv = 1.f / fmaxf(l_r, 1e-30f);
    const int o_row = ORDERED ? ord[static_cast<int64_t>(bh) * T + q_row] : q_row;
    if (o_row < 0) return;   // an empty slot of the order
    // Both half waves and both channel splits carry the same denominator.
    // Undo its u8 scale, restore the log2 shift from prep_q and convert to ln.
    if (lse && lane < 16 && blockIdx.z == 0) {
        const size_t idx = static_cast<size_t>(bh) * T + o_row;
        lse[idx] = l_r > 0.f && m_r > kTileMasked
                       ? (lse[idx] + c_r + log2f(l_r) - kProbU8Offset) * 0.6931471805599453f
                       : -INFINITY;
    }
    TOut* orow = out + bh_base + static_cast<int64_t>(o_row) * H * HD + c0;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        float vals[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            vals[e] = o_acc[nt][e] * inv * vsc[vsc_base + c0 + nt * 16 + acc_row(lane, e)];
        }
        store_o_tile<TOut>(orow, nt * 16, vals, lane);
    }
}

}  // namespace
}  // namespace comfy::hip_backend::sol

using namespace comfy::hip_backend::sol;

void launch_sol_exact(const void* qi, const void* qs, const void* ki, const void* ksb,
                      const void* vT, const void* vsc, const void* blk_idx, const void* blk_cnt,
                      const void* o_part, const void* m_part, const void* l_part,
                      const void* vRow, const void* tok_idx, const void* tok_cnt, int n_tok,
                      void* out, int B, int T, int Tp, int H, int NQ, int NTB, float scale_log2,
                      int elem, hipStream_t stream, const void* ord, const void* q_ord,
                      const void* sum_k, const void* sum_sb, const void* sum_vT,
                      const void* sum_bits, int NPAD, float* lse) {
    dim3 grid(NQ, B * H, kSplit);
#define SOLX_LAUNCH(TOut, ORD)                                                               \
    sol_exact_kernel<TOut, ORD><<<grid, kThreads, 0, stream>>>(                              \
        static_cast<const int8_t*>(qi), static_cast<const float*>(qs),                       \
        static_cast<const int8_t*>(ki), static_cast<const float2*>(ksb),                     \
        static_cast<const int8_t*>(vT), static_cast<const float*>(vsc),                      \
        static_cast<const uint16_t*>(blk_idx), static_cast<const int32_t*>(blk_cnt),         \
        static_cast<const __bf16*>(o_part), static_cast<const float*>(m_part),               \
        static_cast<const float*>(l_part), static_cast<const int8_t*>(vRow),                 \
        static_cast<const uint32_t*>(tok_idx), static_cast<const int32_t*>(tok_cnt), n_tok,  \
        static_cast<TOut*>(out), T, Tp, H, NTB, scale_log2,                                  \
        static_cast<const int32_t*>(ord), static_cast<const int32_t*>(q_ord),                \
        static_cast<const int8_t*>(sum_k), static_cast<const float2*>(sum_sb),               \
        static_cast<const int8_t*>(sum_vT), static_cast<const uint32_t*>(sum_bits), NPAD, lse)
    if (ord) {
        if (elem == kSolFp16) {
            SOLX_LAUNCH(_Float16, true);
        } else {
            SOLX_LAUNCH(__bf16, true);
        }
    } else if (elem == kSolFp16) {
        SOLX_LAUNCH(_Float16, false);
    } else {
        SOLX_LAUNCH(__bf16, false);
    }
#undef SOLX_LAUNCH
}
