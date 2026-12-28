// SPDX-License-Identifier: Apache-2.0
#include "torus.h"
#include "utils.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <stdexcept>
#include "torus_fmha.cuh"

namespace torus {
namespace {

using Pair = __nv_bfloat162;
constexpr int kRows = 4;

struct Layout {
    int windows, pitch, image, pad, keys, values, chunk, pairs;
    size_t bytes_per_head;

    explicit Layout(Shape s) : pairs(s.dim / 2) {
        const int rows = (s.height + s.blocks_y - 1) / s.blocks_y;
        const int cols = (s.width + s.blocks_x - 1) / s.blocks_x;
        windows = s.blocks_y * s.blocks_x;
        pitch = (rows * cols + kTile - 1) / kTile * kTile;
        image = pitch * windows;
        pad = (s.text + kTile - 1) / kTile * kTile;
        keys = 4 * image + windows * pad;
        if (keys > (1 << 20))
            throw std::invalid_argument("Torus attention exceeds the per-head packing limit");
        values = image + pad;
        bytes_per_head = (image + keys + values) * pairs * sizeof(Pair);
        // All windows of a head reuse its packed KV. Split large batches
        // into balanced passes while keeping at least one full head.
        const int heads = s.batch * s.heads;
        const int capacity = std::max(1, int((256u << 20) / bytes_per_head));
        const int passes = (heads + capacity - 1) / capacity;
        chunk = (heads + passes - 1) / passes;
    }
};

struct Axis {
    int query, queries, key, keys, shift;
};

__device__ __forceinline__ Axis axis(int n, int blocks, int i, int phase) {
    const int a = i * n / blocks, b = (i + 1) * n / blocks;
    const int shift = (a + b) / 2 + phase - n / 2;
    // Partition the keys at *changes* of the period offset. Start at the
    // last window's boundary so the partition stays ordered across the seam.
    const int prev = (i ? i - 1 : blocks - 1) * n / blocks;
    const int begin = (prev + (i ? a : n)) / 2 + phase - n / 2 + (i ? n : 0);
    return {a, b - a, begin, n + shift - begin, shift};
}

struct Rotations {
    const float4 *y, *x;

    __device__ __forceinline__ Pair apply(Pair input, int iy, int ix) const {
        const float4 a = y[iy * blockDim.x + threadIdx.x];
        const float4 b = x[ix * blockDim.x + threadIdx.x];
        const float2 f = __bfloat1622float2(input);
        const float co = a.x * b.x + a.y * b.z;
        const float si = a.z * b.x + a.w * b.z;
        return __floats2bfloat162_rn(f.x * co - f.y * si, f.x * si + f.y * co);
    }
};

__global__ void pack_kv(const Pair* k, const Pair* v, Pair* keys, Pair* values,
                        int* valid, Shape s, Layout l, Rotations rope) {
    const int win = blockIdx.y, head = blockIdx.z, col = threadIdx.x;
    const int row = blockIdx.x * kRows + threadIdx.y;
    const Axis y = axis(s.height, s.blocks_y, win / s.blocks_x, s.phase_y);
    const Axis x = axis(s.width, s.blocks_x, win % s.blocks_x, s.phase_x);
    const size_t base = size_t(head) * (s.text + s.height * s.width);
    keys += size_t(head) * l.keys * l.pairs + col;
    values += size_t(head) * l.values * l.pairs + col;

    if (row >= l.pitch) {
        const int t = row - l.pitch;
        const size_t src = (base + t) * l.pairs + col;
        const size_t dst = 4 * l.image + win * l.pad + t;
        keys[dst * l.pairs] = t < s.text ? rope.apply(k[src], y.shift + s.height, x.shift + s.width)
                                        : __float2bfloat162_rn(0.f);
        if (!win) values[(l.image + t) * l.pairs] = t < s.text ? v[src] : __float2bfloat162_rn(0.f);
        return;
    }

    const int count = y.keys * x.keys;
    if (valid && !head && !row && !col) valid[win] = count;
    const int iy = y.key + row / x.keys, ix = x.key + row % x.keys;
    const int by = iy >= s.height, bx = ix >= s.width;
    const size_t src = (base + s.text + (iy - by * s.height) * s.width + ix - bx * s.width) * l.pairs + col;
    const int dst = win * l.pitch + row;
    values[dst * l.pairs] = row < count ? v[src] : __float2bfloat162_rn(0.f);
    const Pair key = row < count ? k[src] : __float2bfloat162_rn(0.f);
    // Each axis crosses a given key at most once while visiting the windows.
    // The attention loop selects one of these four wrapped versions per tile.
    #pragma unroll
    for (int state = 0; state < 4; ++state) {
        keys[(state * l.image + dst) * l.pairs] = rope.apply(
            key, (by + state / 2) * s.height, (bx + state % 2) * s.width);
    }
}

template<bool Scatter>
__global__ void reorder(const Pair* src, Pair* dst, Shape s, Layout l, Rotations rope, int offset) {
    const int win = blockIdx.y, head = blockIdx.z, col = threadIdx.x;
    const int row = blockIdx.x * kRows + threadIdx.y;
    const Axis y = axis(s.height, s.blocks_y, win / s.blocks_x, s.phase_y);
    const Axis x = axis(s.width, s.blocks_x, win % s.blocks_x, s.phase_x);
    const size_t packed = ((size_t(head) * l.windows + win) * l.pitch + row) * l.pairs + col;
    if (row >= y.queries * x.queries) {
        if constexpr (!Scatter) dst[packed] = __float2bfloat162_rn(0.f);
        return;
    }

    const int iy = y.query + row / x.queries + s.phase_y;
    const int ix = x.query + row % x.queries + s.phase_x;
    const bool by = iy >= s.height, bx = ix >= s.width;
    const int p = (iy - by * s.height) * s.width + ix - bx * s.width;
    if constexpr (Scatter) {
        const int h = head + offset;
        const size_t token = size_t(h / s.heads) * s.height * s.width + p;
        dst[(token * s.heads + h % s.heads) * l.pairs + col] = src[packed];
    } else {
        const size_t token = size_t(head + offset) * s.height * s.width + p;
        Pair q = src[token * l.pairs + col];
        // ComfyUI rounds to BF16 after each axis when both seams are crossed.
        if (by) q = rope.apply(q, 2 * s.height, s.width);
        if (bx) q = rope.apply(q, s.height, 2 * s.width);
        dst[packed] = q;
    }
}

}  // namespace

size_t workspace_size(Shape s) {
    const Layout l(s);
    return l.chunk * l.bytes_per_head + l.windows * sizeof(int);
}

void launch(const void* q, const void* k, const void* v, const float* rope_y, const float* rope_x,
            void* out, void* workspace, Shape s, cudaStream_t stream) {
    const Layout l(s);
    const Rotations rope{reinterpret_cast<const float4*>(rope_y), reinterpret_cast<const float4*>(rope_x)};
    auto* queries = static_cast<Pair*>(workspace);
    auto* keys = queries + size_t(l.chunk) * l.image * l.pairs;
    auto* values = keys + size_t(l.chunk) * l.keys * l.pairs;
    int* valid = l.image == s.height * s.width ? nullptr :
        reinterpret_cast<int*>(values + size_t(l.chunk) * l.values * l.pairs);
    const dim3 threads(l.pairs, kRows);
    const auto run = s.dim == 64 ? attention<64> : s.dim == 96 ? attention<96> :
                     s.dim == 128 ? attention<128> : attention<256>;
    for (int start = 0; start < s.batch * s.heads; start += l.chunk) {
        const int count = std::min(l.chunk, s.batch * s.heads - start);
        const dim3 grid(l.pitch / kRows, l.windows, count);
        const dim3 kv_grid((l.pitch + l.pad) / kRows, l.windows, count);
        const size_t base = size_t(start) * (s.text + s.height * s.width) * l.pairs;
        pack_kv<<<kv_grid, threads, 0, stream>>>(static_cast<const Pair*>(k) + base,
            static_cast<const Pair*>(v) + base, keys, values, valid, s, l, rope);
        reorder<false><<<grid, threads, 0, stream>>>(static_cast<const Pair*>(q), queries, s, l, rope, start);
        CUDA_CHECK(cudaGetLastError());
        run(reinterpret_cast<__nv_bfloat16*>(queries),
            reinterpret_cast<const __nv_bfloat16*>(keys),
            reinterpret_cast<const __nv_bfloat16*>(values), valid, count,
            s.blocks_y, s.blocks_x, l.pitch / kTile, s.text, stream);
        reorder<true><<<grid, threads, 0, stream>>>(queries, static_cast<Pair*>(out), s, l, rope, start);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace torus
