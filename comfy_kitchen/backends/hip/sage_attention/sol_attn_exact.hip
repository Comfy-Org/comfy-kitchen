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

__forceinline__ __device__ float sol_exp2(float x) {
#if defined(COMFY_MMA_GFX12)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

// qi:  [B,T,H,D] int8                  qs:  [B,T,H] f32
// ki:  [B*H,Tp,D] int8                 ksb: [B*H,Tp] float2 = (ks, bias)
// vT:  [B*H][block][D][64] int8 (vt_at)    vsc: [B*H,D] f32
// ORDERED (carriers in a row order: q rows and output through it, the summary tail's
// tiles) is its own instantiation, so the raster paths carry none of it. So is
// HasTok (a token list follows the routed blocks); ORDERED never has one.
template <typename TOut, bool ORDERED, bool HasTok>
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
    int NPAD) {
    // gfx12 at 128 channels without token routing: unpadded K and V^T tiles, XOR-swizzled
    // so the fragment loads stay conflict-free, with the next block's global loads issued
    // under the current block's PV WMMAs. Token tiles are scattered byte by byte and keep
    // the padded layout; the swizzle needs at least eight 16-byte units per K row.
#if defined(COMFY_MMA_GFX12)
    constexpr bool kSwizzle = !HasTok && HD == 128;
#else
    constexpr bool kSwizzle = false;
#endif
    constexpr int kSK = kSwizzle ? HD : kStrideK;
    constexpr int kSV = kSwizzle ? BK : kStrideV;
    __shared__ __attribute__((aligned(16))) int8_t sK[BK * kSK];
    __shared__ __attribute__((aligned(16))) int8_t sVt[HO * kSV];
    // the swizzled walk reads (scale, bias) from global; the summary tail still stages it
    __shared__ float2 sKsb[kSwizzle && !ORDERED ? 1 : BK];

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
    // Swizzled tiles: per thread, kKTrips 16-byte units of K and kVTrips of V^T.
    constexpr int kUnitsK = HD / 16;
    constexpr int kKTrips = (BK * kUnitsK) / kThreads;
    constexpr int kUnitsV = BK / 16;
    constexpr int kVTrips = (HO * kUnitsV) / kThreads;
    static_assert(!kSwizzle || ((BK * kUnitsK) % kThreads == 0 && (HO * kUnitsV) % kThreads == 0));
    // A block's V^T tile is HD x 64 contiguous bytes (vt_at), so both walks are contiguous.
    const int64_t k_step_swiz = static_cast<int64_t>(kThreads / kUnitsK) * HD;
    const int64_t v_step_swiz = static_cast<int64_t>(kThreads) * 16;
    const int8_t* k_base_swiz =
        ki + kd_base + static_cast<int64_t>(tid / kUnitsK) * HD + (tid % kUnitsK) * 16;
    const int8_t* v_base_swiz = vT + vT_base + vt_at(0, c0) + static_cast<int64_t>(tid) * 16;
    auto load_kv_swiz = [&](int64_t blk, uint4* k_reg, uint4* v_reg) {
        const int8_t* k_src = k_base_swiz + blk * BK * HD;
        const int8_t* v_src = v_base_swiz + vt_at(blk, 0);
#pragma unroll
        for (int i = 0; i < kKTrips; ++i) {
            k_reg[i] = *reinterpret_cast<const uint4*>(k_src + i * k_step_swiz);
        }
#pragma unroll
        for (int i = 0; i < kVTrips; ++i) {
            v_reg[i] = *reinterpret_cast<const uint4*>(v_src + i * v_step_swiz);
        }
    };
    // K row p, 16-byte unit u lands at unit u ^ ((p & 15) >> 1) with its halves swapped
    // on odd rows; V^T row c, unit u at u ^ ((c >> 2) & 3), halves swapped when c & 2.
    // compute_tile reads them back with the matching 8-byte chunk index.
    auto store_kv_swiz = [&](const uint4* k_reg, const uint4* v_reg) {
#pragma unroll
        for (int i = 0; i < kKTrips; ++i) {
            const int idx = tid + i * kThreads;
            const int row = idx / kUnitsK, unit = idx % kUnitsK;
            const uint4 val = k_reg[i];
            const int u_swiz = unit ^ ((row & 15) >> 1);
            const uint4 sv = (row & 1) ? uint4{val.z, val.w, val.x, val.y} : val;
            *reinterpret_cast<uint4*>(sK + row * kSK + u_swiz * 16) = sv;
        }
#pragma unroll
        for (int i = 0; i < kVTrips; ++i) {
            const int idx = tid + i * kThreads;
            const int row = idx / kUnitsV, unit = idx % kUnitsV;
            const uint4 val = v_reg[i];
            const int u_swiz = unit ^ ((row >> 2) & 3);
            const uint4 sv = (row & 2) ? uint4{val.z, val.w, val.x, val.y} : val;
            *reinterpret_cast<uint4*>(sVt + row * kSV + u_swiz * 16) = sv;
        }
    };

    // ksb_tile: the tile's (scale, bias) pairs. With prefetch_next, block blk_next's K and
    // V^T global loads go out right before the PV WMMAs, so their latency hides under them.
    auto compute_tile = [&](const float2* ksb_tile, bool prefetch_next, int64_t blk_next,
                            uint4* k_next, uint4* v_next) {
        // Integer accumulators start at 1.5 * 2^23, so one float subtract converts them.
        // Exact while every sum stays inside +-2^22: QK <= 128*127*127 and
        // PV <= 64*255*127 do.
        constexpr bool kBiasCvt = kSwizzle;
        constexpr int32_t kIntBias = 0x4B400000;  // 12582912.0f = 1.5 * 2^23
        constexpr float kFloatBias = 12582912.0f;
        const typename MmaInt8::Acc bias_acc = {
            kIntBias, kIntBias, kIntBias, kIntBias, kIntBias, kIntBias, kIntBias, kIntBias};

        typename MmaInt8::Acc s_acc[KT];
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            s_acc[kt] = kBiasCvt ? bias_acc : MmaInt8::zero();
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                typename MmaInt8::Frag kf;
                if constexpr (kSwizzle) {
                    const int row = kt * 16 + r;
                    const int chunk8 = (dt * 2 + (lane >> 4)) ^ r;
                    kf = *reinterpret_cast<const decltype(kf)*>(sK + row * kSK + chunk8 * 8);
                } else {
                    kf = MmaInt8::load_aligned(sK, kt * 16 + r, dt * 16, kSK, lane);
                }
                s_acc[kt] = MmaInt8::mma(kf, q_frag[dt], s_acc[kt]);
            }
            if ((kt + 1) % 2 == 0) __builtin_amdgcn_sched_barrier(0);
        }

        float p_val[KT][8];
        // P is quantized against the block max (floored 2^-20 under the running
        // max) so every block gets the full u8 range
        float bmax = m_r - 20.f;
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float2 kb2 = ksb_tile[kt * 16 + acc_row(lane, e)];
                const float sf = kBiasCvt ? (__int_as_float(s_acc[kt][e]) - kFloatBias)
                                          : static_cast<float>(s_acc[kt][e]);
                // A dead key carries a zero scale and a kNeg bias, so its score is kNeg.
                const float s = fmaf(sf, qsc * kb2.x, kb2.y);
                p_val[kt][e] = s;
                bmax = fmaxf(bmax, s);
            }
        }
        bmax = fmaxf(bmax, swap_half_wave(bmax));
        // The rescale keeps exp2f, so a subnormal alpha rounds as before; the hardware
        // exp2 below only feeds u8 probabilities, where a subnormal is 0 either way.
        const float alpha = exp2f(c_r - bmax);
        c_r = bmax;
        m_r = fmaxf(m_r, bmax);

        // u8 P scale folded into the exponent (+log2 255); l carries it too
        const float m_off = bmax - kProbU8Offset;
        typename MmaInt8::Frag p_frag[KT];
        uint32_t li = 0u;
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
#if defined(COMFY_MMA_GFX12)
            // v_cvt_pk_u8_f32 packs four bytes, v_sad_u8 sums them
            uint32_t packed_lo = 0u, packed_hi = 0u;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = sol_exp2(p_val[kt][e] - m_off);
                if (e < 4) {
                    packed_lo = __builtin_amdgcn_cvt_pk_u8_f32(p, e, packed_lo);
                } else {
                    packed_hi = __builtin_amdgcn_cvt_pk_u8_f32(p, e - 4, packed_hi);
                }
            }
            p_frag[kt] = MmaInt8::Frag{static_cast<int>(packed_lo), static_cast<int>(packed_hi)};
            li = __builtin_amdgcn_sad_u8(packed_hi, 0u, __builtin_amdgcn_sad_u8(packed_lo, 0u, li));
#else
            uint32_t packed[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                packed[e] = prob_to_u8(sol_exp2(p_val[kt][e] - m_off));
                li += packed[e];
            }
            p_frag[kt] = pack_prob_frag(packed, lane);
#endif
        }
        li += swap_half_wave_b32(li);
        l_r = fmaf(l_r, alpha, static_cast<float>(li));

        if constexpr (kSwizzle) {
            if (prefetch_next) load_kv_swiz(blk_next, k_next, v_next);
            __builtin_amdgcn_sched_barrier(0);
        }

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            typename MmaInt8::Acc partial = kBiasCvt ? bias_acc : MmaInt8::zero();
#pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                typename MmaInt8::Frag vf;
                if constexpr (kSwizzle) {
                    const int row = nt * 16 + r;
                    const int chunk8 = (kt * 2 + (lane >> 4)) ^ (r >> 1);
                    vf = *reinterpret_cast<const decltype(vf)*>(sVt + row * kSV + chunk8 * 8);
                } else {
                    vf = MmaInt8::load_aligned(sVt, nt * 16 + r, kt * 16, kSV, lane);
                }
                partial = MmaInt8::mma_ub(vf, p_frag[kt], partial);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float pf = kBiasCvt ? (__int_as_float(partial[e]) - kFloatBias)
                                          : static_cast<float>(partial[e]);
                o_acc[nt][e] = fmaf(o_acc[nt][e], alpha, pf);
            }
            if ((nt + 1) % 2 == 0) __builtin_amdgcn_sched_barrier(0);
        }
    };

    if constexpr (kSwizzle) {
        if (n_blocks > 0) {
            uint4 k_reg[kKTrips], v_reg[kVTrips];
            int64_t blk = my_idx[0];
            load_kv_swiz(blk, k_reg, v_reg);
            for (int kb = 0; kb < n_blocks; ++kb) {
                store_kv_swiz(k_reg, v_reg);
                __barrier(__CLK_LOCAL_MEM_FENCE);
                const bool has_next = kb + 1 < n_blocks;
                const int64_t blk_next = has_next ? static_cast<int64_t>(my_idx[kb + 1]) : 0;
                compute_tile(ksb + kp_base + blk * BK, has_next, blk_next, k_reg, v_reg);
                blk = blk_next;
                __barrier(__CLK_LOCAL_MEM_FENCE);
            }
        }
    } else {
        for (int kb = 0; kb < n_blocks; ++kb) {
            const int64_t blk = my_idx[kb], k0 = blk * BK;
            __barrier(__CLK_LOCAL_MEM_FENCE);
            // Zero-based trip counts keep every global load out of per-trip exec branches,
            // so the compiler issues a tile's loads together before the LDS stores.
            constexpr int kKUnits = BK * (HD / 8);
            constexpr int kVUnits = HO * (BK / 8);
            static_assert(kKUnits % kThreads == 0 && kVUnits % kThreads == 0);
            // the tile's BK key rows and its HO channel rows are each one contiguous run
            const int8_t* k_src = ki + kd_base + k0 * HD + static_cast<int64_t>(tid) * 8;
#pragma unroll
            for (int i = 0; i < kKUnits / kThreads; ++i) {
                const int idx = tid + i * kThreads;
                const int p = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8;
                *reinterpret_cast<uint2*>(sK + p * kSK + c8) =
                    *reinterpret_cast<const uint2*>(k_src + i * kThreads * 8);
            }
            const int8_t* v_src = vT + vT_base + vt_at(blk, c0) + static_cast<int64_t>(tid) * 8;
#pragma unroll
            for (int i = 0; i < kVUnits / kThreads; ++i) {
                const int idx = tid + i * kThreads;
                const int c = idx / (BK / 8), part = (idx % (BK / 8)) * 8;
                *reinterpret_cast<uint2*>(sVt + c * kSV + part) =
                    *reinterpret_cast<const uint2*>(v_src + i * kThreads * 8);
            }
            if (tid < BK) sKsb[tid] = ksb[kp_base + k0 + tid];
            __barrier(__CLK_LOCAL_MEM_FENCE);
            compute_tile(sKsb, false, 0, nullptr, nullptr);
        }
    }

    // No perm_key here, so a listed token id indexes ki / ksb / vRow directly.
    if (HasTok && n_tok > 0) {
        const int NG = (gridDim.x + kTokGroup - 1) / kTokGroup;   // one list per group
        const size_t qs_tok = static_cast<size_t>(bh) * NG + q_block / kTokGroup;
        const int n_sel = imin(tok_cnt[qs_tok], n_tok);
        const uint32_t* my_tok = tok_idx + qs_tok * n_tok;
        for (int ti = 0; ti < (n_sel + BK - 1) / BK; ++ti) {
            const int nvalid = imin(BK, n_sel - ti * BK);
            __barrier(__CLK_LOCAL_MEM_FENCE);
            for (int idx = tid; idx < BK * (HD / 8); idx += kThreads) {
                const int p = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8;
                uint2 val = make_uint2(0u, 0u);
                if (p < nvalid) {
                    val = *reinterpret_cast<const uint2*>(
                        ki + kd_base + static_cast<int64_t>(my_tok[ti * BK + p]) * HD + c8);
                }
                *reinterpret_cast<uint2*>(sK + p * kSK + c8) = val;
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
                for (int i = 0; i < 16; ++i) sVt[(c16 + i) * kSV + p] = raw[i];
            }
            __barrier(__CLK_LOCAL_MEM_FENCE);
            compute_tile(sKsb, false, 0, nullptr, nullptr);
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
            __barrier(__CLK_LOCAL_MEM_FENCE);
            if constexpr (kSwizzle) {
                // same tile layout as the routed walk; summary V^T rows are NPAD apart
                uint4 k_reg[kKTrips], v_reg[kVTrips];
                const int8_t* k_src = sum_k + (static_cast<int64_t>(bh) * NPAD + base) * HD +
                                      static_cast<int64_t>(tid / kUnitsK) * HD +
                                      (tid % kUnitsK) * 16;
                const int8_t* v_src =
                    sum_vT + (static_cast<int64_t>(bh) * HD + c0 + tid / kUnitsV) * NPAD + base +
                    (tid % kUnitsV) * 16;
                const int64_t v_step = static_cast<int64_t>(kThreads / kUnitsV) * NPAD;
#pragma unroll
                for (int i = 0; i < kKTrips; ++i) {
                    k_reg[i] = *reinterpret_cast<const uint4*>(k_src + i * k_step_swiz);
                }
#pragma unroll
                for (int i = 0; i < kVTrips; ++i) {
                    v_reg[i] = *reinterpret_cast<const uint4*>(v_src + i * v_step);
                }
                store_kv_swiz(k_reg, v_reg);
            } else {
                for (int idx = tid; idx < BK * (HD / 8); idx += kThreads) {
                    const int p = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8;
                    *reinterpret_cast<uint2*>(sK + p * kSK + c8) = *reinterpret_cast<const uint2*>(
                        sum_k + (static_cast<int64_t>(bh) * NPAD + base + p) * HD + c8);
                }
                for (int idx = tid; idx < HO * (BK / 8); idx += kThreads) {
                    const int c = idx / (BK / 8), part = (idx % (BK / 8)) * 8;
                    *reinterpret_cast<uint2*>(sVt + c * kSV + part) = *reinterpret_cast<const uint2*>(
                        sum_vT + (static_cast<int64_t>(bh) * HD + c0 + c) * NPAD + base + part);
                }
            }
            for (int idx = tid; idx < BK; idx += kThreads) {
                sKsb[idx] = (((idx < 32 ? w0 : w1) >> (idx & 31)) & 1u)
                                ? sum_sb[static_cast<int64_t>(bh) * NPAD + base + idx]
                                : make_float2(0.f, kNeg);
            }
            __barrier(__CLK_LOCAL_MEM_FENCE);
            compute_tile(sKsb, false, 0, nullptr, nullptr);
        }
    }

    if (q_row >= T) return;
    // l is zero only when a row got no mass from either branch; zeros are right there
    const float inv = 1.f / fmaxf(l_r, 1e-30f);
    const int o_row = ORDERED ? ord[static_cast<int64_t>(bh) * T + q_row] : q_row;
    if (o_row < 0) return;   // an empty slot of the order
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
                      const void* sum_bits, int NPAD) {
    dim3 grid(NQ, B * H, kSplit);
#define SOLX_LAUNCH(TOut, ORD, TOK)                                                          \
    sol_exact_kernel<TOut, ORD, TOK><<<grid, kThreads, 0, stream>>>(                         \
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
        static_cast<const int8_t*>(sum_vT), static_cast<const uint32_t*>(sum_bits), NPAD)
    // sol_attn rejects a row order with token routing
    if (ord) {
        if (elem == kSolFp16) {
            SOLX_LAUNCH(_Float16, true, false);
        } else {
            SOLX_LAUNCH(__bf16, true, false);
        }
    } else if (n_tok > 0) {
        if (elem == kSolFp16) {
            SOLX_LAUNCH(_Float16, false, true);
        } else {
            SOLX_LAUNCH(__bf16, false, true);
        }
    } else if (elem == kSolFp16) {
        SOLX_LAUNCH(_Float16, false, false);
    } else {
        SOLX_LAUNCH(__bf16, false, false);
    }
#undef SOLX_LAUNCH
}
