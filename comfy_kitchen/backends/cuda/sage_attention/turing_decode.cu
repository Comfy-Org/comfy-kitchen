// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>
#include <type_traits>

namespace {
constexpr int keys_per_block = 128;
constexpr int threads = 128;

__device__ float warp_sum(float value) {
#pragma unroll
  for (int delta = 16; delta; delta /= 2)
    value += __shfl_down_sync(0xffffffff, value, delta);
  return value;
}

// Sum the same byte weights that DP4A multiplies by V. The factor of 255
// cancels in the quotient, including when we merge multiple key tiles.
__device__ int probability_byte(float score, float maximum) {
  return __float2int_rn(__expf(score - maximum) * 255.f);
}

struct DecodeShape {
  int queries, keys, q_heads, kv_heads, dim, cta_k, splits;
  int q_seq, k_seq, v_channel, out_seq;
  int64_t q_batch, q_head, k_batch, k_head, v_batch, v_head, out_batch,
      out_head;
};

// Each warp owns a query and reuses the same K/V tile with seven other
// warps. Transpose four-byte words into shared memory so lanes computing
// adjacent scores (or output channels) read adjacent words.
template <typename Out>
__global__ void short_d64(const int8_t *q, const int8_t *k, const int8_t *v,
                          const float *qs, const float *ks, const float *vs,
                          Out *out, DecodeShape s, float scale) {
  constexpr int rows = 8;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int qi = blockIdx.x * rows + warp, h = blockIdx.y, b = blockIdx.z;
  const int kh = h / (s.q_heads / s.kv_heads);
  k += b * s.k_batch + kh * s.k_head;
  v += b * s.v_batch + kh * s.v_head;
  __shared__ int key_words[16][129], value_words[32][65];
  __shared__ uint8_t prob[rows][128];
  for (int i = tid; i < 2048; i += rows * 32) {
    key_words[i % 16][i / 16] =
        reinterpret_cast<const int *>(k + (i / 16) * s.k_seq)[i % 16];
    value_words[i % 32][i / 32] =
        reinterpret_cast<const int *>(v + (i / 32) * s.v_channel)[i % 32];
  }
  __syncthreads();
  if (qi >= s.queries) return;
  const int *query = reinterpret_cast<const int *>(q + b * s.q_batch + h * s.q_head + qi * s.q_seq);
  const int word = query[lane % 16];
  int dots[4] = {};
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int qw = __shfl_sync(0xffffffff, word, i);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      dots[j] = __dp4a(qw, key_words[i][j * 32 + lane], dots[j]);
  }
  const float qfactor = scale * qs[(int64_t(b) * s.q_heads + h) * 32 + (qi / 32) * 8 + qi % 8];
  ks += (int64_t(b) * s.kv_heads + kh) * 8;
  float scores[4], mx = -CUDART_INF_F;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    scores[j] = dots[j] * qfactor * ks[(j / 2) * 4 + (lane % 8) / 2];
    mx = fmaxf(mx, scores[j]);
  }
#pragma unroll
  for (int delta = 16; delta; delta /= 2)
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, delta));
  const int w = lane % 16;
  const int shuffled = (lane & 16) | (w & 1) | ((w & 8) >> 2) | ((w & 6) << 1);
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int p = probability_byte(scores[j], mx);
    sum += p;
    prob[warp][j * 32 + shuffled] = static_cast<uint8_t>(p);
  }
  sum = __shfl_sync(0xffffffff, warp_sum(sum), 0);
  __syncwarp();
  const uint32_t pw = reinterpret_cast<const uint32_t *>(prob[warp])[lane];
  int acc[2] = {};
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const uint32_t p4 = __shfl_sync(0xffffffff, pw, i);
#pragma unroll
    for (int j = 0; j < 2; ++j)
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(acc[j]) : "r"(p4), "r"(value_words[i][j * 32 + lane]));
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int d = j * 32 + lane;
    float value = acc[j] / sum * vs[(int64_t(b) * s.kv_heads + kh) * 64 + d];
    if constexpr (std::is_same_v<Out, float>)
      value = __bfloat162float(__float2bfloat16_rn(value));
    out[b * s.out_batch + h * s.out_head + qi * s.out_seq + d] = static_cast<Out>(value);
  }
}

template <int D>
__global__ void score_splits(const int8_t *q, const int8_t *k, const int8_t *v,
                             const float *q_scale, const float *k_scale,
                             float *partial, DecodeShape s, float scale) {
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int qi = blockIdx.y % s.queries, h = blockIdx.y / s.queries;
  const int b = blockIdx.z, kh = h / (s.q_heads / s.kv_heads);
  const int first = blockIdx.x * keys_per_block;
  q += b * s.q_batch + h * s.q_head + qi * s.q_seq;
  k += b * s.k_batch + kh * s.k_head;
  v += b * s.v_batch + kh * s.v_head;
  const int q_groups = ((s.queries + 127) / 128) * (D == 256 ? 64 : 32);
  const float q_factor =
      scale * q_scale[(b * s.q_heads + h) * q_groups + qi % 8];
  k_scale +=
      int64_t(b * s.kv_heads + kh) * ((s.keys + s.cta_k - 1) / s.cta_k) * 4;
  __shared__ float scores[keys_per_block];
  __shared__ uint8_t probabilities[keys_per_block];
  __shared__ float reductions[4];

  constexpr int words = D / 4;
  int q_words[(words + 31) / 32];
#pragma unroll
  for (int i = 0; i < (words + 31) / 32; ++i)
    q_words[i] = lane + i * 32 < words
                     ? reinterpret_cast<const int *>(q)[lane + i * 32]
                     : 0;
  for (int t = warp; t < keys_per_block; t += 4) {
    const int key = first + t;
    int dot = 0;
    if (key < s.keys) {
      const int *row =
          reinterpret_cast<const int *>(k + int64_t(key) * s.k_seq);
#pragma unroll
      for (int i = 0; i < (words + 31) / 32; ++i)
        if (lane + i * 32 < words)
          dot = __dp4a(q_words[i], row[lane + i * 32], dot);
    }
#pragma unroll
    for (int delta = 16; delta; delta /= 2)
      dot += __shfl_down_sync(0xffffffff, dot, delta);
    if (lane == 0)
      scores[t] =
          key < s.keys
              ? dot * q_factor * k_scale[(key / s.cta_k) * 4 + (key % 8) / 2]
              : -CUDART_INF_F;
  }
  __syncthreads();
  float m = scores[tid];
#pragma unroll
  for (int delta = 16; delta; delta /= 2)
    m = fmaxf(m, __shfl_down_sync(0xffffffff, m, delta));
  if (lane == 0)
    reductions[warp] = m;
  __syncthreads();
  m = fmaxf(fmaxf(reductions[0], reductions[1]),
            fmaxf(reductions[2], reductions[3]));
  const int p = probability_byte(scores[tid], m);
  // Match the shuffled 16-token groups emitted by quant_v_int8.
  const int w = tid % 16;
  const int index =
      (tid & ~15) | (w & 1) | ((w & 8) >> 2) | ((w & 2) << 1) | ((w & 4) << 1);
  probabilities[index] = static_cast<uint8_t>(p);
  const float sum = warp_sum(p);
  __syncthreads();
  if (lane == 0)
    reductions[warp] = sum;
  __syncthreads();
  partial +=
      ((int64_t(b * s.q_heads + h) * s.queries + qi) * s.splits + blockIdx.x) *
      (D + 2);
  if (tid == 0) {
    partial[D] = m;
    partial[D + 1] =
        reductions[0] + reductions[1] + reductions[2] + reductions[3];
  }
  const uint32_t p4 = reinterpret_cast<const uint32_t *>(probabilities)[lane];
  for (int d = warp; d < D; d += 4) {
    const int offset = first + lane * 4;
    const int v4 = offset < s.v_channel
                       ? *reinterpret_cast<const int *>(
                             v + int64_t(d) * s.v_channel + offset)
                       : 0;
    int value;
    asm("dp4a.u32.s32 %0, %1, %2, 0;" : "=r"(value) : "r"(p4), "r"(v4));
#pragma unroll
    for (int delta = 16; delta; delta /= 2)
      value += __shfl_down_sync(0xffffffff, value, delta);
    if (lane == 0)
      partial[d] = value;
  }
}

// Eight lanes cover a D128 dot product with one 16-byte load each. The
// same groups then read a whole 128-key probability tile per output channel.
__global__ void score_d128_vector(const int8_t *q, const int8_t *k, const int8_t *v,
    const float *qs, const float *ks, float *partial, DecodeShape s, float scale) {
  const int tid = threadIdx.x, lane = tid % 8, group = tid / 8;
  const int qi = blockIdx.y % s.queries, h = blockIdx.y / s.queries, b = blockIdx.z;
  const int kh = h / (s.q_heads / s.kv_heads), first = blockIdx.x * keys_per_block;
  const int4 query = reinterpret_cast<const int4 *>(q + b * s.q_batch + h * s.q_head + qi * s.q_seq)[lane];
  k += b * s.k_batch + kh * s.k_head;
  v += b * s.v_batch + kh * s.v_head;
  const float qfactor = qs[(int64_t(b) * s.q_heads + h) * 32 + qi] * scale;
  ks += (int64_t(b) * s.kv_heads + kh) * ((s.keys + s.cta_k - 1) / s.cta_k) * 4;
  __shared__ float scores[128], warps[4];
  __shared__ __align__(16) uint8_t probabilities[128];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = i * 32 + group, key = first + idx;
    int dot = 0;
    if (key < s.keys) {
      const int4 kw = reinterpret_cast<const int4 *>(k + int64_t(key) * s.k_seq)[lane];
      dot = __dp4a(query.x, kw.x, dot);
      dot = __dp4a(query.y, kw.y, dot);
      dot = __dp4a(query.z, kw.z, dot);
      dot = __dp4a(query.w, kw.w, dot);
    }
#pragma unroll
    for (int d = 4; d; d /= 2) dot += __shfl_down_sync(0xffffffff, dot, d, 8);
    if (!lane) scores[idx] = key < s.keys ? dot * qfactor * ks[(key / s.cta_k) * 4 + (key % 8) / 2] : -CUDART_INF_F;
  }
  __syncthreads();
  if (tid < 128) {
    float mx = scores[tid];
#pragma unroll
    for (int d = 16; d; d /= 2) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, d));
    if (tid % 32 == 0) warps[tid / 32] = mx;
  }
  __syncthreads();
  const float mx = fmaxf(fmaxf(warps[0], warps[1]), fmaxf(warps[2], warps[3]));
  float sum = 0.f;
  if (tid < 128) {
    const int w = tid % 16;
    const int dst = (tid & ~15) | (w & 1) | ((w & 8) >> 2) | ((w & 6) << 1);
    const int prob = probability_byte(scores[tid], mx);
    probabilities[dst] = static_cast<uint8_t>(prob);
    sum = warp_sum(prob);
  }
  __syncthreads();
  if (tid < 128 && tid % 32 == 0) warps[tid / 32] = sum;
  __syncthreads();
  partial += ((int64_t(b * s.q_heads + h) * s.queries + qi) * s.splits + blockIdx.x) * 130;
  if (!tid) {
    partial[128] = mx;
    partial[129] = warps[0] + warps[1] + warps[2] + warps[3];
  }
  const uint4 pw = reinterpret_cast<const uint4 *>(probabilities)[lane];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = i * 32 + group;
    int value = 0;
    if (first + lane * 16 < s.v_channel) {
      const int4 vw = reinterpret_cast<const int4 *>(v + int64_t(d) * s.v_channel + first)[lane];
      asm("dp4a.u32.s32 %0,%1,%2,%0;" : "+r"(value) : "r"(pw.x), "r"(vw.x));
      asm("dp4a.u32.s32 %0,%1,%2,%0;" : "+r"(value) : "r"(pw.y), "r"(vw.y));
      asm("dp4a.u32.s32 %0,%1,%2,%0;" : "+r"(value) : "r"(pw.z), "r"(vw.z));
      asm("dp4a.u32.s32 %0,%1,%2,%0;" : "+r"(value) : "r"(pw.w), "r"(vw.w));
    }
#pragma unroll
    for (int delta = 4; delta; delta /= 2) value += __shfl_down_sync(0xffffffff, value, delta, 8);
    if (!lane) partial[d] = value;
  }
}

template <typename Out>
__global__ void merge_splits(const float *partial, const float *v_scale,
                             Out *out, DecodeShape s) {
  const int d = threadIdx.x, qi = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
  const int kh = h / (s.q_heads / s.kv_heads);
  partial +=
      (int64_t(b * s.q_heads + h) * s.queries + qi) * s.splits * (s.dim + 2);
  float m = -CUDART_INF_F;
  for (int i = 0; i < s.splits; i++)
    m = fmaxf(m, partial[i * (s.dim + 2) + s.dim]);
  float sum = 0.f, value = 0.f;
  for (int i = 0; i < s.splits; i++) {
    const float *row = partial + i * (s.dim + 2);
    const float weight = __expf(row[s.dim] - m);
    sum = fmaf(row[s.dim + 1], weight, sum);
    value = fmaf(row[d], weight, value);
  }
  value = value / sum * v_scale[(int64_t(b) * s.kv_heads + kh) * s.dim + d];
  if constexpr (std::is_same_v<Out, float>)
    value = __bfloat162float(__float2bfloat16_rn(value));
  out[b * s.out_batch + h * s.out_head + qi * s.out_seq + d] = static_cast<Out>(value);
}
} // namespace

extern "C" bool launch_turing_short_int8(
    const int8_t *q, const int8_t *k, const int8_t *v, void *out,
    const float *qs, const float *ks, const float *vs, int batch, int queries,
    int keys, int q_heads, int kv_heads, int dim, int cta_k, int64_t qb, int qn,
    int64_t qh, int64_t kb, int kn, int64_t kh, int64_t vb, int64_t vh, int vd,
    int64_t ob, int on, int64_t oh, float scale, int out_dtype,
    cudaStream_t stream) {
  const int splits = (keys + keys_per_block - 1) / keys_per_block;
  const DecodeShape s{queries, keys, q_heads, kv_heads, dim, cta_k, splits,
                      qn,      kn,   vd,      on,       qb,  qh,    kb,
                      kh,      vb,   vh,      ob,       oh};
  if (dim == 64 && keys == 128 && queries >= 8) {
    const dim3 grid((queries + 7) / 8, q_heads, batch);
    if (out_dtype == 0)
      short_d64<<<grid, 256, 0, stream>>>(q, k, v, qs, ks, vs, static_cast<float *>(out), s, scale);
    else if (out_dtype == 1)
      short_d64<<<grid, 256, 0, stream>>>(q, k, v, qs, ks, vs, static_cast<half *>(out), s, scale);
    else
      short_d64<<<grid, 256, 0, stream>>>(q, k, v, qs, ks, vs, static_cast<nv_bfloat16 *>(out), s, scale);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    return true;
  }
  float *partial = nullptr;
  cudaError_t err = cudaMallocAsync(&partial,
                                    size_t(batch) * q_heads * queries * splits *
                                        (dim + 2) * sizeof(float),
                                    stream);
  if (err == cudaErrorMemoryAllocation || err == cudaErrorNotSupported) {
    cudaGetLastError();
    return false;  // Let the caller use the workspace-free attention kernel.
  }
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
  const dim3 grid(splits, queries * q_heads, batch);
  if (dim == 64)
    score_splits<64>
        <<<grid, threads, 0, stream>>>(q, k, v, qs, ks, partial, s, scale);
  else if (dim == 128 && keys >= 1024 &&
      ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v) |
        qb | qh | kb | kh | vb | vh | kn | vd | (queries > 1 ? qn : 0)) & 15) == 0)
    score_d128_vector<<<grid, 256, 0, stream>>>(q, k, v, qs, ks, partial, s, scale);
  else if (dim == 128)
    score_splits<128>
        <<<grid, threads, 0, stream>>>(q, k, v, qs, ks, partial, s, scale);
  else
    score_splits<256>
        <<<grid, threads, 0, stream>>>(q, k, v, qs, ks, partial, s, scale);
  const dim3 output_grid(queries, q_heads, batch);
  if (out_dtype == 0)
    merge_splits<<<output_grid, dim, 0, stream>>>(partial, vs, static_cast<float *>(out), s);
  else if (out_dtype == 1)
    merge_splits<<<output_grid, dim, 0, stream>>>(partial, vs,
                                                  static_cast<half *>(out), s);
  else
    merge_splits<<<output_grid, dim, 0, stream>>>(
        partial, vs, static_cast<nv_bfloat16 *>(out), s);
  err = cudaGetLastError();
  const cudaError_t released = cudaFreeAsync(partial, stream);
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
  if (released != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(released));
  return true;
}
