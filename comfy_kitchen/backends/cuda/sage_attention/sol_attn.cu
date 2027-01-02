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

// Sol-Attn (arXiv 2607.24027) orchestration over one caller-allocated workspace:
//   preprocess  quantize Q/K/V, pool K/V per block, routing threshold
//   vtranspose  INT8 V^T for the exact stage's PV operand
//   route       choose the routed blocks; approximate tail from the centroids
//   exact       walk each routed list, resuming route's online softmax
// Entry paths: `launch_sol_attn` (post-rope q/k/v) or the chunked producer
// (`sol_producer_begin/chunk`, then `launch_sol_attn_core`). sm_75+, tuned
// for sm_120; tensors are (B, T, H, HEAD_DIM) bf16 or fp16 (the chunked producer
// takes bf16 only). On the q/k/v path k and v may be longer than q (seq_len
// queries, key_len keys): the query-side stages take one, the key-side
// stages the other.

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_layout.cuh"

// Sibling-TU launchers. C++ linkage on purpose: a drifted prototype fails to
// link instead of corrupting at runtime.
void launch_sol_preprocess(const void*, const void*, const void*, void*, void*, void*,
                           void*, void*, void*, void*, void*, void*, void*, void*, void*,
                           void*, const void*, const void*, const void*, const void*,
                           int, int, int, int, int, int, int, int,
                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           int64_t, int64_t, int64_t, float, float, int, cudaStream_t);
size_t sol_preprocess_scratch_bytes(int, int, int);
void launch_sol_producer(const void*, const void*, const void*, const void*,
                         const void*, const void*, void*, void*, void*, void*,
                         void*, void*, void*, void*, void*, void*, void*, void*,
                         const void*, float, int, bool, int, int, int, int, int, int, int,
                         cudaStream_t, float*);
void launch_sol_finish(void*, void*, void*, void*, const void*, const void*, void*,
                       const void*, int, int, int, int, int, int, float, float,
                       cudaStream_t);
void launch_sol_vtranspose(const void*, const void*, void*, void*, int, int, int, int,
                           int64_t, int64_t, int64_t, int, cudaStream_t, const void*);
void launch_sol_route(const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, void*, void*, void*, void*, void*, void*,
                      void*, const void*, int,
                      int, int, int, int, int, int, int, int, int, int, int, int,
                      float, cudaStream_t, int, const void*);
void launch_sol_topk_threshold(const void*, void*, int, int, int, int, int, int, cudaStream_t);
void launch_sol_topk_select(void*, void*, void*, void*, void*, void*,
                            int, int, int, int, int, int, int, int, cudaStream_t);
void launch_sol_exact(const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*, int, void*,
                      int, int, int, int, int, int, float, int, cudaStream_t, const void*, const void*,
                      const void*, const void*, const void*, const void*, int);
void launch_sol_summary(const void*, const void*, const void*, const void*, void*, void*, void*, void*,
                        int, int, int, int, int, int, int, float, cudaStream_t);
void launch_sol_group_features(const void*, const void*, const void*, const void*, const void*, void*,
                               int, int, int, int, int, cudaStream_t);
void launch_sol_reorder(const void*, const void*, const void*, const void*, const void*,
                        void*, void*, void*, void*, void*, void*, void*, void*,
                        const void*, const void*, const void*, const void*, const void*, int,
                        int, int, int, int, int, int, int, cudaStream_t);
void launch_sol_token(const void*, const void*, const void*, void*, void*, void*, void*,
                      const void*, const void*, const void*, void*, void*,
                      void*, void*, void*, void*, void*, void*, void*, void*, void*,
                      int, int, int, int, int, int, int, int, int, float, cudaStream_t);
int sol_token_splits(int, int, int);

namespace {

constexpr int HD = sol::HEAD_DIM;
constexpr int BLK = sol::BLOCK;

// Slots start on 128 B lines (the workspace is a CUDA allocation, so it does too): a tile that starts
// mid-line costs the exact kernel a fifth fetch and twice the shared-memory writes per copy.
inline size_t align_slot(size_t n) { return (n + 127u) & ~(size_t)127u; }

// One warp computes the centroid dot product for each pair of query and key blocks.
__global__ void pooled_scores(const float* q, const float* k, const float* center,
                              __half* scores, size_t pairs, int nq, int nk, int npad, float scale) {
    const size_t pair = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (pair >= pairs) return;
    const int bh = pair / (size_t(nq) * nk);
    const float* qr = q + (pair / nk) * HD;
    const float* kr = k + (size_t(bh) * npad + pair % nk) * HD;
    const int lane = threadIdx.x % 32;
    float sum = 0.f;
    for (int d = lane; d < HD; d += 32) sum = fmaf(qr[d], kr[d] - center[size_t(bh) * HD + d], sum);
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane) scores[pair] = __float2half(sum * scale);
}

struct PeakInput {
    const float* dots = nullptr;    // staged [H, T] unscaled post-RoPE Q.K
    const void *q = nullptr, *k = nullptr;   // direct inputs, strided BTHD
    int64_t qb = 0, qt = 0, qh = 0, kb = 0, kt = 0, kh = 0;
};

#if SOL_HEAD_DIM == 128
__global__ void key_owners(const int32_t* order, int* owner, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T) return;
    const size_t base = (size_t)blockIdx.y * T;
    const int t = order[base + i];
    if ((unsigned)t < (unsigned)T) owner[base + t] = i / BLK;
}

// Raise only the scores of blocks that share source tokens. Work in the
// centered, base-2 units of the existing INT8 route, before FP16 selection.
template<class E>
__global__ void spark_diag_max(PeakInput src, const int32_t* order, const int* owner,
                               const float* qmean, const float* center, __half* scores,
                               int T, int H, int NQ, int NTB, float scale_log2) {
    const int bh = blockIdx.y, qb = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const size_t row = (size_t)bh * NQ + qb, base = (size_t)bh * T;
    const int len = min(BLK, T - qb * BLK);
    __shared__ int block[BLK];
    __shared__ float peaks[BLK], shift;
    if (!warp) {
        float dot = 0.f;
        for (int d = lane; d < HD; d += 32)
            dot = fmaf(qmean[row * HD + d], center[(size_t)bh * HD + d], dot);
        for (int s = 16; s; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s);
        if (!lane) shift = dot * scale_log2;
    }
    for (int i = warp; i < len; i += blockDim.x / 32) {
        const int t = order[base + qb * BLK + i];
        if ((unsigned)t >= (unsigned)T) {
            if (!lane) block[i] = -1;
            continue;
        }
        if (!lane) block[i] = owner[base + t];
        float dot = 0.f;
        if (src.dots) {
            if (!lane) dot = src.dots[base + t];
        } else {
            const E* q = static_cast<const E*>(src.q) + (bh / H) * src.qb + t * src.qt + (bh % H) * src.qh;
            const E* k = static_cast<const E*>(src.k) + (bh / H) * src.kb + t * src.kt + (bh % H) * src.kh;
            #pragma unroll
            for (int d = 2 * lane; d < HD; d += 64) {
                dot = fmaf(sol::to_f32(q[d]), sol::to_f32(k[d]), dot);
                dot = fmaf(sol::to_f32(q[d + 1]), sol::to_f32(k[d + 1]), dot);
            }
            for (int s = 16; s; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s);
        }
        // Scale before the max: a negative scale reverses the order of raw dots.
        if (!lane) peaks[i] = dot * scale_log2;
    }
    __syncthreads();
    if (tid >= len) return;
    const int kb = block[tid];
    if ((unsigned)kb >= (unsigned)NTB) return;
    // Only the first occurrence writes. Duplicate owners may span warps.
    float peak = peaks[tid];
    for (int j = 0; j < len; ++j) {
        if (block[j] != kb) continue;
        if (j < tid) return;
        peak = fmaxf(peak, peaks[j]);
    }
    __half& score = scores[row * NTB + kb];
    score = __float2half(fmaxf(__half2float(score), peak - shift - 12.f));
}
#endif

// Workspace carve-up, a function of the shape and the token budget; exported by sol_attn_plan.
struct Plan {
    int Tp, NTB, NPAD, NQ;   // padded key tokens, key blocks (and padded), query blocks
    size_t qiP, qs, kiP, ksb, vTi, vsc, kciP, kcs, vcT, thr, cen8, cens;
    size_t idx, cnt, oPart, mPart, lPart, statsV, qmean, vRow, tokIdx, tokCnt, tokRef, tokHist, tokBits;
    size_t tokTiles, tokTileCnt, gCen8, gCens, gRef, gBits;
    size_t tokPartO, tokPartM, tokPartL, skiP, sksb, svT, scratch;
    size_t total;
    // raster k / v rows staged for sol_attn_reorder: offsets into their own buffer of `stage` bytes, which the
    // caller releases once the carriers are regrouped (the output then takes its place)
    size_t rkiP, rksb, rvRow, stage;

    Plan(int B, int T, int Tk, int H, int n_tok) {
        NTB = (Tk + BLK - 1) / BLK;
        Tp = NTB * BLK;
        NPAD = ((NTB + 63) / 64) * 64;      // route reads pooled keys in 64-block groups
        NQ = (T + BLK - 1) / BLK;
        const size_t bh = (size_t)B * H, tok = (size_t)B * T * H;
        size_t o = 0;
        auto take = [&](size_t bytes) { const size_t s = o; o = align_slot(o + bytes); return s; };
        qiP     = take(tok * HD);
        qs      = take(tok * sizeof(float));
        kiP     = take(bh * Tp * HD);
        ksb     = take(bh * Tp * 2 * sizeof(float));
        vTi     = take(bh * HD * Tp);
        vsc     = take(bh * HD * sizeof(float));
        kciP    = take(bh * NPAD * HD);
        kcs     = take(bh * NPAD * sizeof(float));
        vcT     = take(bh * HD * NPAD * sizeof(uint16_t));
        thr     = take(bh * NQ * sizeof(float));
        idx     = take(bh * NQ * NTB * sizeof(uint16_t));   // the only T^2 term
        cnt     = take(bh * NQ * sizeof(int32_t));
        cen8    = take(bh * NQ * HD);
        cens    = take(bh * NQ * sizeof(float));
        // route -> exact handover: one (o, m, l) per (b, h, query block)
        oPart   = take(bh * NQ * HD * sizeof(uint16_t));
        mPart   = take(bh * NQ * sizeof(float));
        lPart   = take(bh * NQ * sizeof(float));
        statsV  = take(bh * HD * sizeof(float));   // producer vamax accumulator
        qmean   = take(bh * NQ * HD * sizeof(float));     // f32 query-block means (coarse branch, token routing)
        // token routing (empty at n_tok 0)
        const size_t on = n_tok > 0 ? 1 : 0;
        const size_t NG = (NQ + sol::TOK_GROUP - 1) / sol::TOK_GROUP, W = (NTB + 31) / 32;
        vRow    = take(on * bh * Tp * HD);
        tokRef  = take(on * bh * NQ * sizeof(float));             // per query block (route)
        tokBits = take(bh * NQ * W * sizeof(uint32_t));        // also the summary tail's mask
        gCen8   = take(on * bh * NG * HD);                         // per group
        gCens   = take(on * bh * NG * sizeof(float));
        gRef    = take(on * bh * NG * sizeof(float));
        gBits   = take(on * bh * NG * W * sizeof(uint32_t));
        tokIdx  = take(on * bh * NG * n_tok * sizeof(uint32_t));
        tokCnt  = take(on * bh * NG * sizeof(int32_t));
        tokHist = take(on * bh * NG * sol::TOK_HIST_BINS * sizeof(uint32_t));
        const size_t groups = (size_t)((NG + BLK - 1) / BLK) * bh;   // CTAs of 64 rows
        tokTiles = take(on * groups * NTB * sizeof(uint16_t));
        tokTileCnt = take(on * groups * sizeof(int32_t));
        const size_t parts = (size_t)sol_token_splits(B, H, (int)NG) * bh * NG;
        tokPartO = take(on * parts * HD * sizeof(uint16_t));   // bf16 partial o
        tokPartM = take(on * parts * sizeof(float));
        tokPartL = take(on * parts * sizeof(float));
        // summary tail: one virtual key per key block
        skiP    = take(bh * NPAD * HD);
        sksb    = take(bh * NPAD * 2 * sizeof(float));
        svT     = take(bh * HD * NPAD);
        scratch = take(sol_preprocess_scratch_bytes(B, H, NPAD));
        total = o;
        o = 0;
        rkiP    = take(bh * Tp * HD);
        rksb    = take(bh * Tp * 2 * sizeof(float));
        rvRow   = take(bh * Tp * HD);
        stage = o;
    }
};

void validate_token_aug(int n_tok) {
    if (n_tok < 0 || n_tok > sol::NTOK_MAX || n_tok % BLK)
        throw std::runtime_error("sol_attn: token_aug must be a multiple of 64 up to "
                                 + std::to_string(sol::NTOK_MAX) + ", got " + std::to_string(n_tok));
}

void validate_shape(int batch, int seq_len, int key_len, int num_heads) {
    // a zero extent is a zero divisor in the Plan
    if (batch <= 0 || seq_len <= 0 || key_len <= 0 || num_heads <= 0)
        throw std::runtime_error("sol_attn: batch, the query and key lengths and num_heads must be positive");
    if ((max(seq_len, key_len) + BLK - 1) / BLK > 65535)
        throw std::runtime_error("sol_attn: sequence too long for 16-bit block ids");
    // gridDim.y for every stage.
    if ((int64_t)batch * num_heads > 65535)
        throw std::runtime_error("sol_attn: batch * num_heads exceeds the 65535 grid limit");
}

// Throws if a launch since the last check was rejected, so the error is reported by the op that caused it.
void check_launch(const char* op) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": kernel launch failed: " + cudaGetErrorString(err));
}

// route + exact over a populated workspace. The launch check covers every
// stage launched before it; without it a rejected launch leaves route's
// handover values in `out`. route == 0: the caller wrote the routed lists and
// their handover states into the workspace.
void run_route_exact(const Plan& p, char* w, void* out,
                     const void* blen, int tail, int route,
                     int batch, int seq_len, int key_len, int num_heads,
                     int sink_start, int sink_end, int sink_q_start, int sink_q_end,
                     int q_offset, float scale_log2, int elem, int n_tok, cudaStream_t stream,
                     const void* ord,    // K/V order, shared with Q unless query_order is set
                     bool q_raster,      // under ord: the q carriers are in source row order (producer path)
                     int topk_count, const void* query_order, PeakInput peaks)
{
    if (tail < 0 || tail > 2)
        throw std::runtime_error("sol_attn: tail must be 0, 1 or 2, got " + std::to_string(tail));
    if (ord && (n_tok || (blen && route) || key_len != seq_len))
        throw std::runtime_error("sol_attn: a row order takes no token_aug or longer k, and block_len only unrouted");
    // tail 2: every unrouted key block reaches each row as one summary key, in the exact kernel's
    // ordered instantiation only
    const bool summary = tail == 2;
    if (summary && !ord) throw std::runtime_error("sol_attn: the per-row tail (tail 2) needs a row order");
    if (summary)
        launch_sol_summary(w + p.kiP, w + p.ksb, w + p.vTi, w + p.qmean, w + p.scratch,
                           w + p.skiP, w + p.sksb, w + p.svT,
                           batch, seq_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ, scale_log2, stream);
    // always-exact band, relative to the query block: the key blocks holding its
    // own tokens (query i is key q_offset + i) and the 64 tokens on either side;
    // under a shared order only its own block. Independent groups bypass
    // the band and select from the scores pass directly.
    const int diag_lo = ord ? 0 : q_offset / BLK - 1, diag_span = ord ? 0 : 2 + (q_offset % BLK != 0);
    // top-k: a scores pass of route, then each query block's k-th largest score replaces its tau threshold
    const void* thr = w + p.thr;
    // One warp computes each block-pair centroid score before selecting the
    // top-k threshold. The FP32 input path keeps close rankings off the INT8 grid.
    struct RankScores {
        __half* data = nullptr;
        cudaStream_t stream;
        ~RankScores() { if (data) cudaFreeAsync(data, stream); }
    } scores{nullptr, stream};
    if (topk_count >= 0) {
        if (elem == sol::SOL_FP32) {
            const size_t pairs = size_t(batch) * num_heads * p.NQ * p.NTB;
            const auto status = cudaMallocAsync(&scores.data, pairs * sizeof(__half), stream);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            const float* kc = reinterpret_cast<const float*>(w + p.scratch);
            const float* center = kc + size_t(batch) * num_heads * p.NPAD * HD;
            pooled_scores<<<(pairs + 3) / 4, 128, 0, stream>>>(
                reinterpret_cast<const float*>(w + p.qmean), kc, center, scores.data,
                pairs, p.NQ, p.NTB, p.NPAD, scale_log2);
        } else {
            launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
                         thr, w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart, nullptr, nullptr,
                         blen, tail, batch, key_len, num_heads, p.NTB, p.NPAD, p.NQ,
                         sink_start, sink_end, sink_q_start, sink_q_end, diag_lo, diag_span,
                         scale_log2, stream, 1, nullptr);
        }
        if (query_order) {
#if SOL_HEAD_DIM == 128
            const int bh = batch * num_heads;
            if (peaks.q || peaks.dots) {
                // oPart is unused until selection. Its 128 BF16 values per
                // query block fit 64 int32 source-token owners exactly.
                static_assert(HD * sizeof(__half) == BLK * sizeof(int));
                int* owner = reinterpret_cast<int*>(w + p.oPart);
                key_owners<<<dim3((seq_len + 255) / 256, bh), 256, 0, stream>>>(
                    static_cast<const int32_t*>(ord), owner, seq_len);
                const float* center = reinterpret_cast<const float*>(w + p.scratch) + (size_t)bh * p.NPAD * HD;
                auto correct = elem == sol::SOL_FP16 ? spark_diag_max<__half> : spark_diag_max<__nv_bfloat16>;
                correct<<<dim3(p.NQ, bh), 256, 0, stream>>>(
                    peaks, static_cast<const int32_t*>(query_order), owner,
                    reinterpret_cast<const float*>(w + p.qmean), center, reinterpret_cast<__half*>(w + p.idx),
                    seq_len, num_heads, p.NQ, p.NTB, scale_log2);
            }
            launch_sol_topk_select(w + p.idx, w + p.cnt, w + p.tokBits, w + p.oPart, w + p.mPart, w + p.lPart,
                                   bh, p.NTB, p.NQ, topk_count, sink_start, sink_end, sink_q_start, sink_q_end, stream);
#else
            throw std::runtime_error("sol_attn: independent routing requires D=128");
#endif
        } else {
            const void* ranked = scores.data ? static_cast<const void*>(scores.data) : w + p.idx;
            launch_sol_topk_threshold(ranked, w + p.thr, batch * num_heads, p.NTB, p.NQ,
                                      topk_count, sink_start, sink_end, stream);
        }
    }
    // with token routing (or the summary tail) route also flags the unrouted blocks
    if (route && !query_order)
        launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
                     thr, w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     n_tok ? w + p.tokRef : nullptr, n_tok || summary ? w + p.tokBits : nullptr,
                     blen, tail, batch, key_len, num_heads, p.NTB, p.NPAD, p.NQ,
                     sink_start, sink_end, sink_q_start, sink_q_end, diag_lo, diag_span,
                     scale_log2, stream, 0, scores.data);
    if (n_tok)
        launch_sol_token(w + p.qmean, w + p.tokRef, w + p.tokBits,
                         w + p.gCen8, w + p.gCens, w + p.gRef, w + p.gBits,
                         w + p.kiP, w + p.ksb, w + p.vTi, w + p.tokTiles, w + p.tokTileCnt,
                         w + p.tokHist, w + p.tokIdx, w + p.tokCnt,
                         w + p.tokPartO, w + p.tokPartM, w + p.tokPartL,
                         w + p.oPart, w + p.mPart, w + p.lPart,
                         batch, p.Tp, num_heads, p.NQ, p.NTB, n_tok, tail,
                         sink_q_start, sink_q_end, scale_log2, stream);
    const void* q_ord = query_order ? query_order : ord;
    launch_sol_exact(w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb, w + p.vTi, w + p.vsc,
                     w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     w + p.vRow, w + p.tokIdx, w + p.tokCnt, n_tok, out,
                     batch, seq_len, p.Tp, num_heads, p.NQ, p.NTB,
                     scale_log2, elem, stream, q_ord, q_raster ? q_ord : nullptr,
                     summary ? w + p.skiP : nullptr, summary ? w + p.sksb : nullptr,
                     summary ? w + p.svT : nullptr, summary ? w + p.tokBits : nullptr, p.NPAD);
    check_launch("sol_attn");
}

}  // namespace

// Plan dims and slot offsets, in the order sol_attn_plan_names lists them.
#if SOL_HEAD_DIM == 128
extern "C" const char* const sol_attn_plan_names[] = {
    "Tp", "NTB", "NPAD", "NQ", "HD",
    "qiP", "qs", "kiP", "ksb", "vTi", "vsc", "kciP", "kcs", "vcT", "thr", "cen8", "cens",
    "idx", "cnt", "oPart", "mPart", "lPart", "statsV", "qmean",
    "vRow", "tokIdx", "tokCnt", "tokRef", "tokHist", "tokBits", "tokTiles", "tokTileCnt",
    "gCen8", "gCens", "gRef", "gBits", "tokPartO", "tokPartM", "tokPartL",
    "skiP", "sksb", "svT", "scratch", "rkiP", "rksb", "rvRow", "stage", "total", nullptr,
};
#endif
// Writes the values into out[0..count) and returns count; writes nothing if
// cap < count, so a caller with a fixed buffer can detect a grown Plan.
extern "C" int sol_attn_plan(int batch, int seq_len, int key_len, int num_heads, int n_tok,
                             int64_t* out, int cap) {
    validate_shape(batch, seq_len, key_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, key_len, num_heads, n_tok);
    const int64_t v[] = {
        p.Tp, p.NTB, p.NPAD, p.NQ, HD,
        (int64_t)p.qiP, (int64_t)p.qs, (int64_t)p.kiP, (int64_t)p.ksb, (int64_t)p.vTi,
        (int64_t)p.vsc, (int64_t)p.kciP, (int64_t)p.kcs, (int64_t)p.vcT, (int64_t)p.thr,
        (int64_t)p.cen8, (int64_t)p.cens, (int64_t)p.idx, (int64_t)p.cnt, (int64_t)p.oPart,
        (int64_t)p.mPart, (int64_t)p.lPart, (int64_t)p.statsV, (int64_t)p.qmean,
        (int64_t)p.vRow, (int64_t)p.tokIdx, (int64_t)p.tokCnt, (int64_t)p.tokRef, (int64_t)p.tokHist,
        (int64_t)p.tokBits, (int64_t)p.tokTiles, (int64_t)p.tokTileCnt,
        (int64_t)p.gCen8, (int64_t)p.gCens, (int64_t)p.gRef, (int64_t)p.gBits,
        (int64_t)p.tokPartO, (int64_t)p.tokPartM, (int64_t)p.tokPartL,
        (int64_t)p.skiP, (int64_t)p.sksb, (int64_t)p.svT, (int64_t)p.scratch,
        (int64_t)p.rkiP, (int64_t)p.rksb, (int64_t)p.rvRow, (int64_t)p.stage, (int64_t)p.total,
    };
    const int count = (int)(sizeof(v) / sizeof(v[0]));
    if (cap >= count)
        for (int i = 0; i < count; ++i) out[i] = v[i];
    return count;
}

// ---- chunked producer path ----
extern "C" void sol_producer_begin(void* workspace, int batch, int seq_len,
                                   int num_heads, int n_tok, cudaStream_t stream) {
    validate_shape(batch, seq_len, seq_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const size_t bh = (size_t)batch * num_heads;
    // route reads vcT's pad columns; statsV is an atomicMax accumulator
    cudaMemsetAsync(w + p.vcT, 0, bh * HD * p.NPAD * sizeof(uint16_t), stream);
    cudaMemsetAsync(w + p.statsV, 0, bh * HD * sizeof(float), stream);
}

extern "C" void sol_producer_chunk(
    void* workspace, const void* qkv, const void* fab,
    const void* qw, const void* kw, const void* kmean, const void* vscale,
    const void* blen, float rope_eps, int rot_dim, bool split_half, int t0, int M,
    int batch, int seq_len, int num_heads, int n_tok, cudaStream_t stream,
    void* staging,   // sol_attn_reorder follows: k / V rows go to this buffer (Plan::stage bytes), else null
    float* diag_scores)
{
    validate_token_aug(n_tok);
    if (!split_half && HD / 32 % 2)   // norm_rope_rows: a lane must hold whole pairs
        throw std::runtime_error("sol_producer_chunk: head_dim " + std::to_string(HD)
                                 + " takes split-half rope pairs only");
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    char* s = reinterpret_cast<char*>(staging);
    launch_sol_producer(qkv, fab, qw, kw, kmean, vscale,
                        w + p.qiP, w + p.qs,
                        s ? s + p.rkiP : w + p.kiP, s ? s + p.rksb : w + p.ksb,
                        s ? nullptr : w + p.vTi, s ? s + p.rvRow : (n_tok ? w + p.vRow : nullptr),
                        w + p.vcT, w + p.scratch,
                        w + p.cen8, w + p.cens, w + p.qmean, w + p.statsV,
                        blen, rope_eps, rot_dim, split_half, t0, M, seq_len, p.Tp, num_heads,
                        p.NPAD, p.NQ, stream, diag_scores);
}

// Planner features for whole blocks of staged keys or raster queries.
// Queries live in the main workspace. Their positive row scale cancels
// when normalizing each feature vector, and they have no centering offset.
extern "C" void sol_group_features(const void* staging, const void* dir8, const void* dsc, const void* doff,
                                   void* feat, int batch, int seq_len, int num_heads,
                                   int b0, int nblocks, cudaStream_t stream, bool queries)
{
    validate_shape(batch, seq_len, seq_len, num_heads);
    const Plan p(batch, seq_len, seq_len, num_heads, 0);
    if (b0 < 0 || nblocks <= 0 || (b0 + nblocks) * BLK > seq_len)
        throw std::runtime_error("sol_group_features: blocks must be whole blocks of the sequence");
    const char* s = reinterpret_cast<const char*>(staging);
    launch_sol_group_features(s + (queries ? p.qiP : p.rkiP), queries ? nullptr : s + p.rksb,
                              dir8, dsc, doff, feat, batch * num_heads, p.Tp, b0, nblocks, nblocks * BLK + 1, stream);
    check_launch("sol_group_features");
}

// The staged raster carriers -> the kernels' carriers and block statistics in `order`, for
// launch_sol_attn_core with the same order; `staging` is free again once this has run.
// kmean / vscale: what the producer quantized with.
extern "C" void sol_attn_reorder(void* workspace, const void* staging, const void* order,
                                 const void* kmean, const void* vscale,
                                 int batch, int seq_len, int num_heads, cudaStream_t stream,
                                 const void* vfac,   // per-chunk V scale / vscale [chunks, B*H, HD], or null
                                 int vfac_rows, const void* query_order)
{
    validate_shape(batch, seq_len, seq_len, num_heads);
    const Plan p(batch, seq_len, seq_len, num_heads, 0);
    char* w = reinterpret_cast<char*>(workspace);
    const char* s = reinterpret_cast<const char*>(staging);
    launch_sol_reorder(w + p.qiP, w + p.qs, s + p.rkiP, s + p.rksb, s + p.rvRow,
                       w + p.kiP, w + p.ksb, w + p.vTi, w + p.vcT, w + p.scratch,
                       w + p.cen8, w + p.cens, w + p.qmean, order, query_order ? query_order : order,
                       kmean, vscale, vfac, vfac_rows,
                       batch, seq_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ, stream);
    check_launch("sol_attn_reorder");
}

// vscale: the [B*H, HD] f32 scale the producer quantized V with.
// kmean_next / vamax_out ([B*H, HD] f32) receive this step's statistics.
extern "C" void launch_sol_attn_core(
    void* workspace, void* out, const void* vscale, void* kmean_next, void* vamax_out,
    const void* blen, int tail,
    int batch, int seq_len, int num_heads,
    float tau, float scale,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end,
    int n_tok, cudaStream_t stream,
    const void* order,   // [B*H, T] int32 row order of the carriers (sol_attn_reorder), or nullptr
    int topk_count, const void* query_order, const float* diag_scores)
{
    validate_shape(batch, seq_len, seq_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    const size_t stats_bytes = (size_t)batch * num_heads * HD * sizeof(float);
    cudaMemcpyAsync(w + p.vsc, vscale, stats_bytes, cudaMemcpyDeviceToDevice, stream);
    launch_sol_finish(w + p.scratch, w + p.kciP, w + p.kcs, w + p.thr,
                      w + p.cen8, w + p.cens, kmean_next, blen,
                      batch, seq_len, num_heads, p.NTB, p.NPAD, p.NQ,
                      tau, scale_log2, stream);
    run_route_exact(p, w, out, blen, tail, 1, batch, seq_len, seq_len, num_heads,
                    sink_start, sink_end, sink_q_start, sink_q_end, 0, scale_log2,
                    sol::SOL_BF16, n_tok, stream, order, true, topk_count, query_order, {diag_scores});
    cudaMemcpyAsync(vamax_out, w + p.statsV, stats_bytes, cudaMemcpyDeviceToDevice, stream);
}

extern "C" void launch_sol_attn(
    const void* q, const void* k, const void* v, void* out, void* workspace,
    int batch, int seq_len, int key_len, int num_heads, int head_dim, int elem,
    float tau, float scale, const void* key_bias,
    const void* blen, int tail, int route,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end, int q_offset,
    int64_t qs_b, int64_t qs_t, int64_t qs_h,
    int64_t ks_b, int64_t ks_t, int64_t ks_h,
    int64_t vs_b, int64_t vs_t, int64_t vs_h,
    int n_tok, cudaStream_t stream,
    const void* order,   // [B*H, T] int32 per-head row order (source row per position, -1: empty), or nullptr
    int topk_count, const void* query_order, bool diag_max)
{
    if (head_dim != HD)
        throw std::runtime_error("sol_attn: built for head_dim " + std::to_string(HD) + ", got "
                                 + std::to_string(head_dim));
    validate_shape(batch, seq_len, key_len, num_heads);
    validate_token_aug(n_tok);

    const Plan p(batch, seq_len, key_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    launch_sol_preprocess(q, k, v, w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb,
                          w + p.kciP, w + p.kcs, w + p.vcT, w + p.thr,
                          w + p.cen8, w + p.cens, w + p.vsc, w + p.qmean, w + p.scratch,
                          key_bias, blen, order, query_order ? query_order : order,
                          batch, seq_len, key_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ,
                          qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h,
                          tau, scale_log2, elem, stream);
    launch_sol_vtranspose(v, w + p.vsc, w + p.vTi, n_tok ? w + p.vRow : nullptr, batch, key_len, p.Tp, num_heads,
                          vs_b, vs_t, vs_h, elem, stream, order);
    run_route_exact(p, w, out, blen, tail, route, batch, seq_len, key_len, num_heads,
                    sink_start, sink_end, sink_q_start, sink_q_end, q_offset, scale_log2, elem, n_tok, stream,
                    order, false, topk_count, query_order,
                    {nullptr, diag_max ? q : nullptr, k, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h});
}
