// SPDX-License-Identifier: BSD-3-Clause
// Uses Kitchen's FlashAttention helpers (Copyright (c) 2024, Tri Dao).
#pragma once

#ifndef M_LOG2E
#define M_LOG2E 1.4426950408889634074
#endif

#include "../flash/flash_fwd_kernel.h"

namespace torus {

// Each CTA owns 64 query rows. Keep consecutive windows of the same head
// adjacent in the grid so they can reuse V and the four K rotations in L2.
template<bool Ragged>
__global__ void attend(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       __nv_bfloat16* out, const int* valid, int nx, int tiles, int text) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace cute;
    using Element = cutlass::bfloat16_t;
    using Traits = Flash_fwd_kernel_traits<128, 64, 64, 4, Element>;
    constexpr size_t area = 64 * 128;
    const int image = gridDim.x;
    const int window = blockIdx.x / tiles;
    const int wy = window / nx, wx = window % nx;
    const int prefix = (text + 63) / 64;
    const size_t q_offset = (size_t(blockIdx.y) * image + blockIdx.x) * area;
    const size_t k_stride = 4 * image + (image / tiles) * prefix;
    const Element* keys = reinterpret_cast<const Element*>(k) + blockIdx.y * k_stride * area;
    const Element* values = reinterpret_cast<const Element*>(v) + size_t(blockIdx.y) * (image + prefix) * area;
    // The keys are partitioned at the wrap boundaries. Only the two
    // comparisons below depend on the query window. Text has its own shift.
    auto key_tile = [&](int j) {
        if (j >= image) return 4 * image + window * prefix + j - image;
        const int row = nx * tiles;
        int state = 2 * (j < (wy + 1) * row) + (j % row < (wx + 1) * tiles);
        return state * image + j;
    };

    extern __shared__ char storage[];
    auto sq = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(storage)), Traits::SmemLayoutQ{});
    auto sk = make_tensor(sq.data() + area, Traits::SmemLayoutKV{});
    auto sv = make_tensor(sk.data() + area, Traits::SmemLayoutKV{});
    auto svt = make_tensor(sv.data(), Traits::SmemLayoutVtransposed{});
    auto svt_plain = make_tensor(sv.data().get(), Traits::SmemLayoutVtransposedNoSwizzle{});
    Traits::GmemTiledCopyQKV load;
    auto loader = load.get_thread_slice(threadIdx.x);
    auto stage = [&](const Element* ptr, auto dst) {
        auto src = make_tensor(make_gmem_ptr(ptr), cute::Shape<_64, _128>{}, Stride<_128, _1>{});
        cute::copy(load, loader.partition_S(src), loader.partition_D(dst));
    };
    stage(reinterpret_cast<const Element*>(q) + q_offset, sq);
    stage(keys + key_tile(0) * area, sk);
    cp_async_fence();

    Traits::TiledMma mma;
    auto lane = mma.get_thread_slice(threadIdx.x);
    auto rq = lane.partition_fragment_A(sq);
    auto rk = lane.partition_fragment_B(sk);
    auto rv = lane.partition_fragment_B(svt_plain);
    auto copy_q = make_tiled_copy_A(Traits::SmemCopyAtom{}, mma);
    auto copy_k = make_tiled_copy_B(Traits::SmemCopyAtom{}, mma);
    auto copy_v = make_tiled_copy_B(Traits::SmemCopyAtomTransposed{}, mma);
    auto tq = copy_q.get_thread_slice(threadIdx.x);
    auto tk = copy_k.get_thread_slice(threadIdx.x);
    auto tv = copy_v.get_thread_slice(threadIdx.x);
    auto acc = partition_fragment_C(mma, cute::Shape<_64, _128>{});
    clear(acc);
    FLASH_NAMESPACE::Softmax<2 * size<1>(acc)> softmax;
    FLASH_NAMESPACE::cp_async_wait<0>();
    __syncthreads();
    cute::copy(copy_q, tq.partition_S(sq), tq.retile_D(rq));

    const int total = image + prefix;
    for (int j = 0; j < total; ++j) {
        if (j) {
            FLASH_NAMESPACE::cp_async_wait<0>();
            __syncthreads();
        }
        stage(values + j * area, sv);
        cp_async_fence();
        auto scores = partition_fragment_C(mma, cute::Shape<_64, _64>{});
        clear(scores);
        FLASH_NAMESPACE::gemm<true>(scores, rq, rk, tq.partition_S(sq), tk.partition_S(sk),
                                    mma, copy_q, copy_k, tq, tk);

        int count = 64;
        if (j >= image) count = text - (j - image) * 64;
        else if constexpr (Ragged) {
            // Short windows can end before this tile starts. CuTe coordinates
            // are unsigned, so clamp a fully padded tile to zero valid keys.
            count = max(0, valid[j / tiles] - (j % tiles) * 64);
        }
        if (count < 64) {
            auto cols = lane.partition_C(make_identity_tensor(cute::Shape<_64, _64>{}));
            #pragma unroll
            for (int i = 0; i < size(scores); ++i) {
                if (get<1>(cols(i)) >= count) scores(i) = -INFINITY;
            }
        }
        FLASH_NAMESPACE::cp_async_wait<0>();
        __syncthreads();
        if (j + 1 < total) {
            stage(keys + key_tile(j + 1) * area, sk);
            cp_async_fence();
        }
        constexpr float scale = 0.12751743082459868f;  // log2(e) / sqrt(128)
        if (!j) softmax.softmax_rescale_o<true>(scores, acc, scale);
        else softmax.softmax_rescale_o<false>(scores, acc, scale);
        auto p = FLASH_NAMESPACE::convert_type<Element>(scores);
        auto rp = make_tensor(p.data(), FLASH_NAMESPACE::convert_layout_acc_Aregs<Traits::TiledMma>(p.layout()));
        FLASH_NAMESPACE::gemm_rs(acc, rp, rv, tv.partition_S(svt), mma, copy_v, tv);
    }
    softmax.normalize_softmax_lse(acc, 1.f);
    auto coords = lane.partition_C(make_identity_tensor(cute::Shape<_64, _128>{}));
    auto* dst = reinterpret_cast<Element*>(out) + q_offset;
    #pragma unroll
    for (int i = 0; i < size(acc); ++i) {
        dst[get<0>(coords(i)) * 128 + get<1>(coords(i))] = Element(acc(i));
    }
#endif
}

inline void attention(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                      __nv_bfloat16* out, const int* valid, int heads, int ny, int nx,
                      int tiles, int text, cudaStream_t stream) {
    auto kernel = valid ? attend<true> : attend<false>;
    dim3 grid(ny * nx * tiles, heads);
    kernel<<<grid, 128, 3 * 64 * 128 * sizeof(__nv_bfloat16), stream>>>(q, k, v, out, valid, nx, tiles, text);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace torus
