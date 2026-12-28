// SPDX-License-Identifier: BSD-3-Clause
// Uses Kitchen's FlashAttention helpers (Copyright (c) 2024, Tri Dao).
#pragma once

#include "flash_tile.cuh"

namespace torus {

constexpr int kTile = 64;

// Packed K strides in units of one image. An unwrapped axis has stride zero.
struct KeyStates {
    int x, y;
    explicit KeyStates(int ny, int nx) : x(nx > 1), y(ny > 1 ? 1 + x : 0) {}
    __host__ __device__ int count() const { return 1 + x + y; }
};

struct Output {
    void* data;
    const int* positions;
    int tokens, heads, start;
};

template<int D>
using TorusTraits = Flash_fwd_kernel_traits<D, kTile, kTile, 4, cutlass::bfloat16_t>;

// Each CTA owns 64 query rows. Keep consecutive windows of the same head
// adjacent in the grid so they can reuse V and the packed K rotations in L2.
template<int D, bool Ragged>
__global__ void attend(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const int2* valid, int nx, int tiles, int text, KeyStates states, Output out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace cute;
    using Element = cutlass::bfloat16_t;
    using Traits = TorusTraits<D>;
    constexpr size_t area = kTile * D;
    const int image = gridDim.x;
    const int window = blockIdx.x / tiles;
    if (Ragged && (blockIdx.x % tiles) * kTile >= valid[window].x) return;
    const int wy = window / nx, wx = window % nx;
    const int prefix = (text + kTile - 1) / kTile;
    const size_t q_offset = (size_t(blockIdx.y) * image + blockIdx.x) * area;
    const int text_base = states.count() * image;
    const size_t k_stride = text_base + (image / tiles) * prefix;
    const Element* keys = reinterpret_cast<const Element*>(k) + blockIdx.y * k_stride * area;
    const Element* values = reinterpret_cast<const Element*>(v) + size_t(blockIdx.y) * (image + prefix) * area;
    // The keys are partitioned at the wrap boundaries. Only the two
    // comparisons below depend on the query window. Text has its own shift.
    auto key_tile = [&](int j) {
        if (j >= image) return text_base + window * prefix + j - image;
        const int row = nx * tiles;
        const int state = states.y * (j < (wy + 1) * row) + states.x * (j % row < (wx + 1) * tiles);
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
        int next = j + 1, count = kTile;
        if (j >= image) count = text - (j - image) * kTile;
        else if constexpr (Ragged) {
            const int win = j / tiles;
            count = valid[win].y - (j % tiles) * kTile;
            if (count <= kTile) next = (win + 1) * tiles;
        }
        if (count < kTile) {
            FLASH_NAMESPACE::Mask<false, false, false> tail(count, kTile, -1, 0);
            tail.apply_mask<false, false>(scores, 0, 0, 0);
        }
        return next;
    };

    stage(reinterpret_cast<const Element*>(q) + q_offset, tile.query());
    load_k(0);
    auto acc = tile.output();
    const float scale = rsqrtf(float(D));
    // At D=256 the output alone occupies 128 registers per lane. Reload Q from shared memory.
    tile.template run<D != 256, false>(image + prefix, scale, scale * float(M_LOG2E), acc, load_v, mask, load_k);
    auto lane = tile.mma.get_thread_slice(threadIdx.x);
    auto coords = lane.partition_C(make_identity_tensor(cute::Shape<Int<kTile>, Int<D>>{}));
    // Each lane owns adjacent column pairs in two token rows.
    const int h = out.start + blockIdx.y;
    auto* dst = static_cast<__nv_bfloat162*>(out.data);
    #pragma unroll
    for (int i = 0; i < size(acc); i += 2) {
        const int token = out.positions[blockIdx.x * kTile + get<0>(coords(i))];
        if (!Ragged || token >= 0) {
            const size_t row = (size_t(h / out.heads) * out.tokens + token) * out.heads + h % out.heads;
            dst[row * (D / 2) + get<1>(coords(i)) / 2] = __floats2bfloat162_rn(acc(i), acc(i + 1));
        }
    }
#endif
}

template<int D>
inline void attention(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                      const int2* valid, int heads, int ny, int nx,
                      int tiles, int text, Output out, cudaStream_t stream) {
    using Traits = TorusTraits<D>;
    auto kernel = valid ? attend<D, true> : attend<D, false>;
    if constexpr (Traits::kSmemSize > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Traits::kSmemSize));
    }
    dim3 grid(ny * nx * tiles, heads);
    kernel<<<grid, Traits::kNThreads, Traits::kSmemSize, stream>>>(
        q, k, v, valid, nx, tiles, text, KeyStates(ny, nx), out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace torus
