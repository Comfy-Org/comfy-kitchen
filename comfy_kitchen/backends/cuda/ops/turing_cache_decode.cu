// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>

namespace {
constexpr int width = 128;
struct Cache {
  int heads, kv_heads, rows, capacity, dim, splits;
  int64_t qb, qh, qr, kb, kh, kr;
  bool causal;
};

template <typename T, int D>
__global__ void decode(const T *q, const T *k, const T *v, const int *lengths,
                       T *out, float *lse, float *split_lse, float *split_out,
                       Cache s) {
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int h = blockIdx.y / s.rows, row = blockIdx.y % s.rows, b = blockIdx.z;
  const int kv = h / (s.heads / s.kv_heads);
  const int prefix = min(max(lengths[b], 0), s.capacity);
  const int limit = s.causal ? max(0, prefix - s.rows + row + 1) : prefix;
  const int chunk = (s.capacity + s.splits - 1) / s.splits;
  const int begin = blockIdx.x * chunk, end = min(begin + chunk, limit);
  q += b * s.qb + h * s.qh + row * s.qr;
  k += b * s.kb + kv * s.kh;
  v += b * s.kb + kv * s.kh;
  float query[D / 32], accum[D / 32] = {};
#pragma unroll
  for (int d = 0; d < D / 32; d++)
    query[d] = float(q[lane + 32 * d]) * rsqrtf(float(D));
  __shared__ float scores[width], warp_values[4], reduced[4][D];
  float maximum = -CUDART_INF_F, denom = 0.f;
  for (int start = begin; start < end; start += width) {
    for (int key = warp; key < width; key += 4) {
      float dot = 0.f;
      if (start + key < end) {
        const T *key_ptr = k + int64_t(start + key) * s.kr;
#pragma unroll
        for (int d = 0; d < D / 32; d++)
          dot = fmaf(query[d], float(key_ptr[lane + 32 * d]), dot);
      }
#pragma unroll
      for (int delta = 16; delta; delta /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, delta);
      if (lane == 0)
        scores[key] = start + key < end ? dot : -CUDART_INF_F;
    }
    __syncthreads();
    float m = scores[tid];
#pragma unroll
    for (int delta = 16; delta; delta /= 2)
      m = fmaxf(m, __shfl_down_sync(0xffffffff, m, delta));
    if (lane == 0)
      warp_values[warp] = m;
    __syncthreads();
    m = fmaxf(maximum, fmaxf(fmaxf(warp_values[0], warp_values[1]),
                             fmaxf(warp_values[2], warp_values[3])));
    const float previous = __expf(maximum - m);
    maximum = m;
    float prob = __expf(scores[tid] - m);
    scores[tid] = prob;
#pragma unroll
    for (int delta = 16; delta; delta /= 2)
      prob += __shfl_down_sync(0xffffffff, prob, delta);
    __syncthreads();
    if (lane == 0)
      warp_values[warp] = prob;
    __syncthreads();
    denom = denom * previous + ((warp_values[0] + warp_values[1]) +
                                (warp_values[2] + warp_values[3]));
#pragma unroll
    for (int d = 0; d < D / 32; d++)
      accum[d] *= previous;
    for (int key = start + warp; key < min(end, start + width); key += 4) {
      const T *value = v + int64_t(key) * s.kr;
#pragma unroll
      for (int d = 0; d < D / 32; d++)
        accum[d] =
            fmaf(scores[key - start], float(value[lane + 32 * d]), accum[d]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int d = 0; d < D / 32; d++)
    reduced[warp][lane + 32 * d] = accum[d];
  __syncthreads();
  const int64_t idx = (int64_t(b) * s.heads + h) * s.rows + row;
  const int64_t part = idx * s.splits + blockIdx.x;
  const int64_t dest = ((int64_t(b) * s.rows + row) * s.heads + h) * D;
  if (tid == 0)
    (s.splits == 1 ? lse : split_lse)[s.splits == 1 ? idx : part] =
        denom > 0 ? maximum + logf(denom) : -CUDART_INF_F;
  for (int d = tid; d < D; d += width) {
    const float val = denom > 0 ? ((reduced[0][d] + reduced[1][d]) +
                                   (reduced[2][d] + reduced[3][d])) /
                                      denom
                                : 0.f;
    if (s.splits == 1)
      out[dest + d] = static_cast<T>(val);
    else
      split_out[part * D + d] = val;
  }
}
template <typename T>
__global__ void combine(const float *partial, const float *partial_lse, T *out,
                        float *lse, Cache s) {
  const int d = threadIdx.x, h = blockIdx.y, row = blockIdx.x, b = blockIdx.z;
  const int64_t idx = (int64_t(b) * s.heads + h) * s.rows + row;
  partial_lse += idx * s.splits;
  partial += idx * s.splits * s.dim;
  float m = -CUDART_INF_F, norm = 0.f, val = 0.f;
  for (int i = 0; i < s.splits; ++i)
    m = fmaxf(m, partial_lse[i]);
  if (m != -CUDART_INF_F) {
    for (int i = 0; i < s.splits; ++i) {
      const float p = __expf(partial_lse[i] - m);
      norm += p;
      val = fmaf(p, partial[i * s.dim + d], val);
    }
  }
  if (d == 0)
    lse[idx] = norm > 0 ? m + logf(norm) : -CUDART_INF_F;
  out[((int64_t(b) * s.rows + row) * s.heads + h) * s.dim + d] =
      static_cast<T>(norm > 0 ? val / norm : 0.f);
}
} // namespace
extern "C" void launch_turing_cache_decode(
    const void *q, const void *k, const void *v, const int *lengths, void *out,
    float *lse, float *partial_lse, float *partial, int batch, int heads,
    int kv_heads, int rows, int capacity, int dim, int splits, int64_t qb,
    int64_t qh, int64_t qr, int64_t kb, int64_t kh, int64_t kr, bool causal,
    int dtype, cudaStream_t stream) {
  const Cache s{heads, kv_heads, rows, capacity, dim, splits, qb,
                qh,    qr,       kb,   kh,       kr,  causal};
  dim3 grid(splits, heads * rows, batch);
  const auto launch = [&]<typename T>() {
#define DECODE(D)                                                              \
  decode<T, D><<<grid, width, 0, stream>>>(                                    \
      static_cast<const T *>(q), static_cast<const T *>(k),                    \
      static_cast<const T *>(v), lengths, static_cast<T *>(out), lse,          \
      partial_lse, partial, s)
    if (dim == 64) {
      DECODE(64);
    } else if (dim == 128) {
      DECODE(128);
    } else {
      DECODE(256);
    }
#undef DECODE
    if (splits > 1)
      combine<<<dim3(rows, heads, batch), dim, 0, stream>>>(
          partial, partial_lse, static_cast<T *>(out), lse, s);
  };
  if (dtype == 0)
    launch.template operator()<float>();
  else
    launch.template operator()<half>();
  auto err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
}

namespace {
struct MergeStrides {
  int64_t qb, qh, qr, kb, kh, kr, vb, vh, vr, ob, orow, mb, mr;
};
template <typename T>
__global__ void tree_merge(const T *prefix, const float *lse, const T *q,
                           const T *k, const T *v, const int *mask, T *out,
                           int heads, int kv_heads, int rows, MergeStrides s) {
  const int lane = threadIdx.x, h = blockIdx.x, r = blockIdx.y, b = blockIdx.z;
  const int kh = h / (heads / kv_heads);
  q += b * s.qb + h * s.qh + r * s.qr;
  k += b * s.kb + kh * s.kh;
  v += b * s.vb + kh * s.vh;
  prefix += b * s.ob + r * s.orow + h * 256;
  out += b * s.mb + r * s.mr + h * 256;
  const int visible = mask[r];
  const float prev = lse[(int64_t(b) * heads + h) * rows + r];
  float scores[16], maximum = prev, query[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    query[i] = float(q[lane + i * 32]);
  for (int t = 0; t < rows; ++t) {
    float dot = 0.f;
    if (visible & (1 << t)) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        dot = fmaf(query[i], float(k[t * s.kr + lane + i * 32]), dot);
#pragma unroll
      for (int offset = 16; offset; offset /= 2)
        dot += __shfl_xor_sync(0xffffffff, dot, offset);
      dot *= 0.0625f;
    } else
      dot = -CUDART_INF_F;
    scores[t] = dot;
    maximum = fmaxf(maximum, dot);
  }
  float weight = prev == -CUDART_INF_F ? 0.f : __expf(prev - maximum);
  float denom = weight, accum[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    accum[i] = float(prefix[lane + i * 32]) * weight;
  for (int t = 0; t < rows; ++t)
    if (visible & (1 << t)) {
      const float p = __expf(scores[t] - maximum);
      denom += p;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        accum[i] = fmaf(p, float(v[t * s.vr + lane + i * 32]), accum[i]);
    }
#pragma unroll
  for (int i = 0; i < 8; ++i)
    out[lane + i * 32] = static_cast<T>(denom > 0.f ? accum[i] / denom : 0.f);
}
} // namespace
extern "C" void launch_turing_tree_merge(
    const void *out, const float *lse, const void *q, const void *k,
    const void *v, const int *mask, void *merged, int batch, int rows,
    int heads, int kv_heads, int64_t qb, int64_t qh, int64_t qr, int64_t kb,
    int64_t kh, int64_t kr, int64_t vb, int64_t vh, int64_t vr, int64_t ob,
    int64_t orow, int64_t mb, int64_t mr, int dtype, cudaStream_t stream) {
  const MergeStrides s{qb, qh, qr, kb, kh, kr, vb, vh, vr, ob, orow, mb, mr};
  const auto launch = [&]<typename T>() {
    tree_merge<<<dim3(heads, rows, batch), 32, 0, stream>>>(
        static_cast<const T *>(out), lse, static_cast<const T *>(q),
        static_cast<const T *>(k), static_cast<const T *>(v), mask,
        static_cast<T *>(merged), heads, kv_heads, rows, s);
  };
  if (dtype == 0)
    launch.template operator()<float>();
  else
    launch.template operator()<half>();
  const auto err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
}
