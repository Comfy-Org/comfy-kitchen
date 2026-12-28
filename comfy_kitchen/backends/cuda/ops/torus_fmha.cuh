// SPDX-License-Identifier: BSD-3-Clause
// Uses Kitchen's FlashAttention helpers (Copyright (c) 2024, Tri Dao).
#pragma once

#include "flash_tile.cuh"

namespace torus {

constexpr int kTile = 64;
template<int D>
using TorusTraits = Flash_fwd_kernel_traits<D, kTile, kTile, 4, cutlass::bfloat16_t>;

// Each CTA owns 64 query rows. Keep consecutive windows of the same head
// adjacent in the grid so they can reuse V and the four K rotations in L2.
template<int D, bool Ragged>
__global__ void attend(__nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const int* valid, int nx, int tiles, int text) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace cute;
    using Element = cutlass::bfloat16_t;
    using Traits = TorusTraits<D>;
    constexpr size_t area = kTile * D;
    const int image = gridDim.x;
    const int window = blockIdx.x / tiles;
    const int wy = window / nx, wx = window % nx;
    const int prefix = (text + kTile - 1) / kTile;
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
    flash::AttentionTile<Traits> tile{reinterpret_cast<Element*>(storage)};
    typename Traits::GmemTiledCopyQKV load;
    auto loader = load.get_thread_slice(threadIdx.x);
    auto stage = [&](const Element* ptr, auto dst) {
        auto src = make_tensor(make_gmem_ptr(ptr), cute::Shape<Int<kTile>, Int<D>>{}, Stride<Int<D>, _1>{});
        cute::copy(load, loader.partition_S(src), loader.partition_D(dst));
    };
    auto load_k = [&](int j) { stage(keys + key_tile(j) * area, tile.key()); };
    auto load_v = [&](int j) { stage(values + j * area, tile.value()); };
    auto mask = [&](int j, auto& scores) {
        int count = kTile;
        if (j >= image) count = text - (j - image) * kTile;
        else if constexpr (Ragged) count = max(0, valid[j / tiles] - (j % tiles) * kTile);
        if (count < kTile) {
            FLASH_NAMESPACE::Mask<false, false, false> tail(count, kTile, -1, 0);
            tail.apply_mask<false, false>(scores, 0, 0, 0);
        }
    };

    // Each CTA owns a disjoint packed Q tile. Once loaded into registers
    // its original storage is free for the result, before the final scatter.
    auto* dst = reinterpret_cast<Element*>(q) + q_offset;
    stage(dst, tile.query());
    load_k(0);
    auto acc = tile.output();
    const float scale = rsqrtf(float(D));
    tile.template run<true, false>(image + prefix, scale, scale * float(M_LOG2E), acc, load_v, mask, load_k);
    auto lane = tile.mma.get_thread_slice(threadIdx.x);
    auto coords = lane.partition_C(make_identity_tensor(cute::Shape<Int<kTile>, Int<D>>{}));
    #pragma unroll
    for (int i = 0; i < size(acc); ++i) {
        dst[get<0>(coords(i)) * D + get<1>(coords(i))] = Element(acc(i));
    }
#endif
}

template<int D>
inline void attention(__nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                      const int* valid, int heads, int ny, int nx,
                      int tiles, int text, cudaStream_t stream) {
    using Traits = TorusTraits<D>;
    auto kernel = valid ? attend<D, true> : attend<D, false>;
    if constexpr (Traits::kSmemSize > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Traits::kSmemSize));
    }
    dim3 grid(ny * nx * tiles, heads);
    kernel<<<grid, Traits::kNThreads, Traits::kSmemSize, stream>>>(q, k, v, valid, nx, tiles, text);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace torus
