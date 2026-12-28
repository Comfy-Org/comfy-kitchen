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
    KeyStates states;
    int windows, pitch, image, pad, keys, values, chunk, pairs;
    size_t bytes_per_head;

    explicit Layout(Shape s) : states(s.blocks_y, s.blocks_x), pairs(s.dim / 2) {
        const int rows = (s.height + s.blocks_y - 1) / s.blocks_y;
        const int cols = (s.width + s.blocks_x - 1) / s.blocks_x;
        windows = s.blocks_y * s.blocks_x;
        pitch = (rows * cols + kTile - 1) / kTile * kTile;
        image = pitch * windows;
        pad = (s.text + kTile - 1) / kTile * kTile;
        keys = states.count() * image + windows * pad;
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

__global__ void pack(const Pair* q, const Pair* k, const Pair* v, Pair* queries, Pair* keys, Pair* values,
                     int2* valid, int* positions, Shape s, Layout l, Rotations rope) {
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
        const size_t dst = l.states.count() * l.image + win * l.pad + t;
        keys[dst * l.pairs] = t < s.text ? rope.apply(k[src], y.shift + s.height, x.shift + s.width)
                                        : __float2bfloat162_rn(0.f);
        if (!win) values[(l.image + t) * l.pairs] = t < s.text ? v[src] : __float2bfloat162_rn(0.f);
        return;
    }

    const int dst = win * l.pitch + row;
    // Q and K are partitioned at different boundaries and can have different tails.
    const int nq = y.queries * x.queries, nk = y.keys * x.keys;
    if (valid && !head && !row && !col) valid[win] = make_int2(nq, nk);
    {
        const bool live = row < nq;
        const int iy = y.query + row / x.queries + s.phase_y;
        const int ix = x.query + row % x.queries + s.phase_x;
        const bool by = iy >= s.height, bx = ix >= s.width;
        const int p = (iy - by * s.height) * s.width + ix - bx * s.width;
        if (!head && !col) positions[dst] = live ? p : -1;
        const size_t token = size_t(head) * s.height * s.width + p;
        Pair query = live ? q[token * l.pairs + col] : __float2bfloat162_rn(0.f);
        // Keep the BF16 rounding at each seam.
        if (by) query = rope.apply(query, 2 * s.height, s.width);
        if (bx) query = rope.apply(query, s.height, 2 * s.width);
        queries[(size_t(head) * l.image + dst) * l.pairs + col] = query;
    }

    const int iy = y.key + row / x.keys, ix = x.key + row % x.keys;
    const int by = iy >= s.height, bx = ix >= s.width;
    const size_t src = (base + s.text + (iy - by * s.height) * s.width + ix - bx * s.width) * l.pairs + col;
    values[dst * l.pairs] = row < nk ? v[src] : __float2bfloat162_rn(0.f);
    const Pair key = row < nk ? k[src] : __float2bfloat162_rn(0.f);
    // Each axis crosses a given key at most once while visiting the windows.
    // An unwrapped axis always uses its unshifted (high-bit) rotation.
    #pragma unroll
    for (int state = 0; state < 4; ++state) {
        const int ybit = state / 2, xbit = state % 2;
        if ((!ybit && !l.states.y) || (!xbit && !l.states.x)) continue;
        const int slot = ybit * l.states.y + xbit * l.states.x;
        keys[(slot * l.image + dst) * l.pairs] = rope.apply(
            key, (by + ybit) * s.height, (bx + xbit) * s.width);
    }
}

}  // namespace

bool is_available() {
    // A newer GPU can JIT compute_75 PTX, where the attention body is compiled out.
    cudaFuncAttributes attr;
    return cudaFuncGetAttributes(&attr, attend<64, false>) == cudaSuccess && attr.ptxVersion >= 80;
}

size_t workspace_size(Shape s) {
    const Layout l(s);
    return l.chunk * l.bytes_per_head + l.windows * sizeof(int2) + l.image * sizeof(int);
}

void launch(const void* q, const void* k, const void* v, const float* rope_y, const float* rope_x,
            void* out, void* workspace, Shape s, cudaStream_t stream) {
    const Layout l(s);
    const Rotations rope{reinterpret_cast<const float4*>(rope_y), reinterpret_cast<const float4*>(rope_x)};
    auto* queries = static_cast<Pair*>(workspace);
    auto* keys = queries + size_t(l.chunk) * l.image * l.pairs;
    auto* values = keys + size_t(l.chunk) * l.keys * l.pairs;
    auto* lengths = reinterpret_cast<int2*>(values + size_t(l.chunk) * l.values * l.pairs);
    auto* valid = l.image == s.height * s.width ? nullptr : lengths;
    auto* positions = reinterpret_cast<int*>(lengths + l.windows);
    const dim3 threads(l.pairs, kRows);
    const auto run = s.dim == 64 ? attention<64> : s.dim == 96 ? attention<96> :
                     s.dim == 128 ? attention<128> : attention<256>;
    for (int start = 0; start < s.batch * s.heads; start += l.chunk) {
        const int count = std::min(l.chunk, s.batch * s.heads - start);
        const dim3 grid((l.pitch + l.pad) / kRows, l.windows, count);
        const size_t base = size_t(start) * (s.text + s.height * s.width) * l.pairs;
        pack<<<grid, threads, 0, stream>>>(
            static_cast<const Pair*>(q) + size_t(start) * s.height * s.width * l.pairs,
            static_cast<const Pair*>(k) + base, static_cast<const Pair*>(v) + base,
            queries, keys, values, valid, positions, s, l, rope);
        CUDA_CHECK(cudaGetLastError());
        run(reinterpret_cast<const __nv_bfloat16*>(queries),
            reinterpret_cast<const __nv_bfloat16*>(keys),
            reinterpret_cast<const __nv_bfloat16*>(values), valid, count,
            s.blocks_y, s.blocks_x, l.pitch / kTile, s.text,
            {out, positions, s.height * s.width, s.heads, start}, stream);
    }
}

}  // namespace torus
