// SPDX-License-Identifier: BSD-3-Clause
// Adapted from FlashAttention's split-KV forward loop, Copyright (c) 2024, Tri Dao.
#pragma once

#ifndef M_LOG2E
#define M_LOG2E 1.4426950408889634074
#endif
#include "../flash/flash_fwd_kernel.h"

namespace flash {

// Decode and Torus have different KV traversal, padding and output layouts.
// The shared-memory layout and pipelined Tensor Core math are identical.
template<class Traits>
struct AttentionTile {
    using Element = typename Traits::Element;
    static constexpr int BM = Traits::kBlockM, BN = Traits::kBlockN, D = Traits::kHeadDim;
    Element* smem;
    typename Traits::TiledMma mma;

    __device__ auto query() const {
        return make_tensor(make_smem_ptr(smem), typename Traits::SmemLayoutQ{});
    }
    __device__ auto key() const {
        return make_tensor(query().data() + size(query()), typename Traits::SmemLayoutKV{});
    }
    __device__ auto value() const {
        return make_tensor(key().data() + size(key()), typename Traits::SmemLayoutKV{});
    }
    __device__ auto output() const {
        return partition_fragment_C(mma, Shape<Int<BM>, Int<D>>{});
    }

    // The caller has issued copies for Q and the first K. Steps follow the
    // caller's traversal order. Wait for V before overwriting the K tile.
    template<bool KeepQ, bool CheckInf, bool Split = false, class Acc, class LoadV, class Mask, class LoadK>
    __device__ __forceinline__ auto run(int steps, float scale, float scale_log2, Acc& acc,
                                        LoadV load_v, Mask mask, LoadK load_k) const {
        auto sVt = make_tensor(value().data(), typename Traits::SmemLayoutVtransposed{});
        auto sVt_plain = make_tensor(value().data().get(), typename Traits::SmemLayoutVtransposedNoSwizzle{});
        auto lane = mma.get_thread_slice(threadIdx.x);
        auto rQ = lane.partition_fragment_A(query());
        auto rK = lane.partition_fragment_B(key());
        auto rV = lane.partition_fragment_B(sVt_plain);
        auto copy_Q = make_tiled_copy_A(typename Traits::SmemCopyAtom{}, mma);
        auto copy_K = make_tiled_copy_B(typename Traits::SmemCopyAtom{}, mma);
        auto copy_V = make_tiled_copy_B(typename Traits::SmemCopyAtomTransposed{}, mma);
        auto thread_Q = copy_Q.get_thread_slice(threadIdx.x);
        auto thread_K = copy_K.get_thread_slice(threadIdx.x);
        auto thread_V = copy_V.get_thread_slice(threadIdx.x);
        auto tQ = thread_Q.partition_S(query());
        auto tK = thread_K.partition_S(key());
        auto tV = thread_V.partition_S(sVt);
        clear(acc);
        FLASH_NAMESPACE::Softmax<2 * decltype(size<1>(acc))::value> softmax;
        cute::cp_async_fence();
        for (int step = 0; step < steps;) {
            FLASH_NAMESPACE::cp_async_wait<0>();
            __syncthreads();
            if constexpr (KeepQ) {
                if (!step) cute::copy(copy_Q, tQ, thread_Q.retile_D(rQ));
            }
            load_v(step);
            cute::cp_async_fence();
            auto scores = partition_fragment_C(mma, Shape<Int<BM>, Int<BN>>{});
            clear(scores);
            FLASH_NAMESPACE::gemm<KeepQ>(scores, rQ, rK, tQ, tK, mma, copy_Q, copy_K, thread_Q, thread_K);
            // A partial tile can end a padded window. Resume at the next live tile.
            const int next = mask(step, scores);

            FLASH_NAMESPACE::cp_async_wait<0>();
            __syncthreads();
            if (next < steps) {
                load_k(next);
                cute::cp_async_fence();
            }
            if (!step) softmax.template softmax_rescale_o<true, CheckInf>(scores, acc, scale_log2);
            else softmax.template softmax_rescale_o<false, CheckInf>(scores, acc, scale_log2);
            auto probability = FLASH_NAMESPACE::convert_type<Element>(scores);
            auto rP = make_tensor(probability.data(),
                FLASH_NAMESPACE::convert_layout_acc_Aregs<typename Traits::TiledMma>(probability.layout()));
            FLASH_NAMESPACE::gemm_rs(acc, rP, rV, tV, mma, copy_V, thread_V);
            step = next;
        }
        return softmax.template normalize_softmax_lse<false, Split>(acc, scale);
    }
};

}  // namespace flash
