// SPDX-License-Identifier: BSD-3-Clause
// Adapted from FlashAttention's split-KV forward loop, Copyright (c) 2024, Tri Dao.
#pragma once

#include "../flash/flash_fwd_kernel.h"

namespace flash {

struct DecodeParams {
    const void* __restrict__ q_ptr;
    const void* __restrict__ k_ptr;
    const void* __restrict__ v_ptr;
    const int* __restrict__ kv_lengths;
    void* __restrict__ o_ptr;
    void* __restrict__ oaccum_ptr;
    float* __restrict__ softmax_lse_ptr;
    float* __restrict__ softmax_lseaccum_ptr;
    int64_t q_batch_stride, q_row_stride, q_head_stride;
    int64_t k_batch_stride, k_row_stride, k_head_stride;
    int64_t o_batch_stride, o_row_stride, o_head_stride;
    int b, h, h_h_k_ratio, seqlen_q, seqlen_k, d_rounded, num_splits, window;
    float scale_softmax, scale_softmax_log2;
    bool unpadded_lse;
};

template<typename Traits, bool Is_causal, bool Ring, bool Split>
__device__ void compute_decode(const DecodeParams& p) {
    using Element = typename Traits::Element;
    constexpr int BM = Traits::kBlockM, BN = Traits::kBlockN, D = Traits::kHeadDim;
    const int batch = Split ? blockIdx.z / p.h : blockIdx.y;
    const int head = Split ? blockIdx.z % p.h : blockIdx.z;
    const int split = Split ? blockIdx.y : 0;
    const int m_block = blockIdx.x;
    const int end = p.kv_lengths[batch];
    const int length = max(0, min(end, p.seqlen_k));
    const int per_split = cute::ceil_div(cute::ceil_div(p.seqlen_k, BN), p.num_splits);
    const int first = split * per_split;
    const int last = min(cute::ceil_div(length, BN), (split + 1) * per_split);
    const int row_start = m_block * BM;
    const int64_t q_base = batch * p.q_batch_stride + head * p.q_head_stride;
    const int64_t k_base = batch * p.k_batch_stride + (head / p.h_h_k_ratio) * p.k_head_stride;
    const int64_t o_base = batch * p.o_batch_stride + head * p.o_head_stride;
    const int64_t lse_base = ((split * p.b + batch) * p.h + head) * p.seqlen_q;
    const int64_t accum_base = lse_base * D;
    if (first >= last) {
        for (int i = threadIdx.x; i < BM * D; i += Traits::kNThreads) {
            const int row = row_start + i / D, col = i % D;
            if (row < p.seqlen_q) {
                if constexpr (Split) static_cast<float*>(p.oaccum_ptr)[accum_base + row * D + col] = 0.f;
                else static_cast<Element*>(p.o_ptr)[o_base + row * p.o_row_stride + col] = Element(0.f);
            }
        }
        for (int row = row_start + threadIdx.x; row < min(row_start + BM, p.seqlen_q); row += Traits::kNThreads) {
            static_cast<float*>(Split ? p.softmax_lseaccum_ptr : p.softmax_lse_ptr)[lse_base + row] = -INFINITY;
        }
        return;
    }

    extern __shared__ char smem_[];
    auto sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(smem_)), typename Traits::SmemLayoutQ{});
    auto sK = make_tensor(sQ.data() + size(sQ), typename Traits::SmemLayoutKV{});
    auto sV = make_tensor(sK.data() + size(sK), typename Traits::SmemLayoutKV{});
    auto sVt = make_tensor(sV.data(), typename Traits::SmemLayoutVtransposed{});
    auto sVt_plain = make_tensor(sV.data().get(), typename Traits::SmemLayoutVtransposedNoSwizzle{});
    auto gQ = make_tensor(make_gmem_ptr(static_cast<const Element*>(p.q_ptr) + q_base + row_start * p.q_row_stride),
                         Shape<Int<BM>, Int<D>>{}, make_stride(p.q_row_stride, _1{}));
    auto gK = make_tensor(make_gmem_ptr(static_cast<const Element*>(p.k_ptr) + k_base + (last - 1) * BN * p.k_row_stride),
                         Shape<Int<BN>, Int<D>>{}, make_stride(p.k_row_stride, _1{}));
    auto gV = make_tensor(make_gmem_ptr(static_cast<const Element*>(p.v_ptr) + k_base + (last - 1) * BN * p.k_row_stride),
                         Shape<Int<BN>, Int<D>>{}, make_stride(p.k_row_stride, _1{}));
    typename Traits::GmemTiledCopyQKV copy_qkv;
    auto copy_thread = copy_qkv.get_thread_slice(threadIdx.x);
    auto tQgQ = copy_thread.partition_S(gQ);
    auto tQsQ = copy_thread.partition_D(sQ);
    auto tKgK = copy_thread.partition_S(gK);
    auto tKsK = copy_thread.partition_D(sK);
    auto tVgV = copy_thread.partition_S(gV);
    auto tVsV = copy_thread.partition_D(sV);
    auto cQ = make_identity_tensor(Shape<Int<BM>, Int<D>>{});
    auto cKV = make_identity_tensor(Shape<Int<BN>, Int<D>>{});
    auto tQcQ = copy_thread.partition_S(cQ);
    auto tKVcKV = copy_thread.partition_S(cKV);
    auto predicate = make_tensor<bool>(make_shape(size<2>(tQsQ)));
    FLASH_NAMESPACE::copy<false, true>(copy_qkv, tQgQ, tQsQ, tQcQ, predicate, p.seqlen_q - row_start);
    FLASH_NAMESPACE::copy<false, true>(copy_qkv, tKgK, tKsK, tKVcKV, predicate, length - (last - 1) * BN);
    cute::cp_async_fence();

    typename Traits::TiledMma mma;
    auto mma_thread = mma.get_thread_slice(threadIdx.x);
    auto rQ = mma_thread.partition_fragment_A(sQ);
    auto rK = mma_thread.partition_fragment_B(sK);
    auto rVt = mma_thread.partition_fragment_B(sVt_plain);
    auto copy_Q = make_tiled_copy_A(typename Traits::SmemCopyAtom{}, mma);
    auto copy_K = make_tiled_copy_B(typename Traits::SmemCopyAtom{}, mma);
    auto copy_V = make_tiled_copy_B(typename Traits::SmemCopyAtomTransposed{}, mma);
    auto thread_Q = copy_Q.get_thread_slice(threadIdx.x);
    auto thread_K = copy_K.get_thread_slice(threadIdx.x);
    auto thread_V = copy_V.get_thread_slice(threadIdx.x);
    auto tSsQ = thread_Q.partition_S(sQ);
    auto tSsK = thread_K.partition_S(sK);
    auto tOsVt = thread_V.partition_S(sVt);
    auto acc_o = partition_fragment_C(mma, Shape<Int<BM>, Int<D>>{});
    clear(acc_o);
    FLASH_NAMESPACE::Softmax<2 * size<1>(acc_o)> softmax;
    const int cut = Ring ? (end - 1) % p.seqlen_k : 0;
    for (int block = last - 1; block >= first; --block) {
        FLASH_NAMESPACE::cp_async_wait<0>();
        __syncthreads();
        if (block == last - 1) {
            FLASH_NAMESPACE::copy<false, true, true>(copy_qkv, tVgV, tVsV, tKVcKV, predicate, length - block * BN);
        } else {
            FLASH_NAMESPACE::copy<true, true>(copy_qkv, tVgV, tVsV, tKVcKV, predicate);
        }
        cute::cp_async_fence();
        auto scores = partition_fragment_C(mma, Shape<Int<BM>, Int<BN>>{});
        clear(scores);
        FLASH_NAMESPACE::gemm(scores, rQ, rK, tSsQ, tSsK, mma, copy_Q, copy_K, thread_Q, thread_K);
        if constexpr (Ring) {
            auto coords = mma_thread.partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
            #pragma unroll
            for (int i = 0; i < size(scores); ++i) {
                const int slot = block * BN + get<1>(coords(i));
                const int age = cut - slot + (slot > cut ? p.seqlen_k : 0);
                const int position = end - 1 - age;
                const int limit = Is_causal ? end - p.seqlen_q + row_start + get<0>(coords(i)) + 1 : end;
                if (slot >= length || position < 0 || position >= limit || position < limit - p.window) scores(i) = -INFINITY;
            }
        } else {
            FLASH_NAMESPACE::Mask<Is_causal, false, false> mask(length, p.seqlen_q, -1, 0);
            if ((block + 1) * BN > length - (Is_causal ? p.seqlen_q - 1 : 0)) {
                mask.template apply_mask<Is_causal, false>(
                    scores, block * BN, row_start + (threadIdx.x / 32) * 16 + (threadIdx.x % 32) / 4, Traits::kNWarps * 16);
            }
        }
        FLASH_NAMESPACE::cp_async_wait<0>();
        __syncthreads();
        if (block > first) {
            tKgK.data() = tKgK.data() + (-int(BN * p.k_row_stride));
            FLASH_NAMESPACE::copy<true, true>(copy_qkv, tKgK, tKsK, tKVcKV, predicate);
            cute::cp_async_fence();
        }
        if (block == last - 1) softmax.template softmax_rescale_o<true, true>(scores, acc_o, p.scale_softmax_log2);
        else softmax.template softmax_rescale_o<false, true>(scores, acc_o, p.scale_softmax_log2);
        auto probability = FLASH_NAMESPACE::convert_type<Element>(scores);
        auto rP = make_tensor(probability.data(), FLASH_NAMESPACE::convert_layout_acc_Aregs<typename Traits::TiledMma>(probability.layout()));
        FLASH_NAMESPACE::gemm_rs(acc_o, rP, rVt, tOsVt, mma, copy_V, thread_V);
        tVgV.data() = tVgV.data() + (-int(BN * p.k_row_stride));
    }
    auto lse = softmax.template normalize_softmax_lse<false, Split>(acc_o, p.scale_softmax);
    auto coords = mma_thread.partition_C(make_identity_tensor(Shape<Int<BM>, Int<D>>{}));
    #pragma unroll
    for (int i = 0; i < size(acc_o); ++i) {
        const int row = row_start + get<0>(coords(i)), col = get<1>(coords(i));
        if (row < p.seqlen_q) {
            if constexpr (Split) static_cast<float*>(p.oaccum_ptr)[accum_base + row * D + col] = acc_o(i);
            else static_cast<Element*>(p.o_ptr)[o_base + row * p.o_row_stride + col] = Element(acc_o(i));
        }
    }
    auto rows = logical_divide(coords, Shape<_2>{})(make_coord(0, _), _, 0);
    if (get<1>(rows(0)) == 0) {
        #pragma unroll
        for (int i = 0; i < size(lse); ++i) {
            const int row = row_start + get<0>(rows(i));
            if (row < p.seqlen_q) static_cast<float*>(Split ? p.softmax_lseaccum_ptr : p.softmax_lse_ptr)[lse_base + row] = lse(i);
        }
    }
}

} // namespace flash
