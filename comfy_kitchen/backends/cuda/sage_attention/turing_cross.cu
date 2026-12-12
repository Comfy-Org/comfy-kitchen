// SPDX-License-Identifier: Apache-2.0
#include "qk_int_sv_i8_cuda.cuh"
#include <stdexcept>

namespace {
constexpr int dim = 256;
constexpr int query_tile = 32;
constexpr int keys_per_split = 1024;

template<MaskMode mode>
__global__ void cross_partials(int8_t *q, int8_t *k, int8_t *v, float *qs, float *ks,
    const float *mask, const float *tiles, int64_t mask_batch, int64_t mask_head,
    half *parts, float *lse, int rows, int keys, int heads, int kv_heads, int splits, float scale) {
#if __CUDA_ARCH__ >= 750
  const int bh = blockIdx.z / splits, split = blockIdx.z % splits;
  const int b = bh / heads, h = bh % heads, kvh = b * kv_heads + h / (heads / kv_heads);
  const int qr = blockIdx.x * query_tile, first = split * keys_per_split;
  const int live_q = min(query_tile, rows - qr), live_k = min(keys_per_split, keys - first);
  const int padded = (keys + 63) / 64 * 64;
  const int64_t part_row = int64_t(blockIdx.z) * rows + qr;
  const int64_t mask_offset = b * mask_batch + h * mask_head;
  // The attention body uses page-relative addresses with grid.y == 1.
  // Both tile origins are aligned to the original Q/K scale groups.
  qk_int_sv_i8_attn_body<false, query_tile, 64, 16, 64, dim, DataType::kInt8,
      QuantGranularity::kPerThread, QuantGranularity::kPerThread, float, false,
      half, ComputeUnit::kCudaCore, mode, true, false, false, false, true, false, uint32_t, true>(
      q + (int64_t(bh) * rows + qr) * dim, k + (int64_t(kvh) * keys + first) * dim,
      v + int64_t(kvh) * dim * padded + first, parts + part_row * dim, lse + part_row,
      qs + int64_t(bh) * ((rows + 127) / 128) * 64 + qr / 16 * 8,
      ks + int64_t(kvh) * (padded / 64) * 4 + first / 64 * 4, nullptr, nullptr,
      mask ? mask + mask_offset + first : nullptr, 0, 0, 0, 1, 0, live_q, live_k, 1,
      0, dim, 0, 0, dim, 0, 0, 0, padded, 0, dim, 0, scale,
      tiles ? tiles + mask_offset + first / 128 : nullptr);
#endif
}

template<typename Out>
__global__ void combine_cross(const half *parts, const float *lse, const float *vs,
    Out *out, int rows, int heads, int kv_heads, int splits) {
  const int bh = blockIdx.x / rows, row = blockIdx.x % rows, d = threadIdx.x;
  const int kvh = bh / heads * kv_heads + (bh % heads) / (heads / kv_heads);
  const int64_t base = int64_t(bh) * splits * rows + row;
  float mx = -CUDART_INF_F;
  for (int split = 0; split < splits; ++split)
    mx = fmaxf(mx, lse[base + split * rows]);
  float sum = 0.f, value = 0.f;
  for (int split = 0; split < splits; ++split) {
    const int64_t at = base + split * rows;
    const float w = exp2f(lse[at] - mx);
    sum += w;
    value = fmaf(w, __half2float(parts[at * dim + d]), value);
  }
  value = sum > 0.f ? value / sum * vs[int64_t(kvh) * dim + d] : 0.f;
  if constexpr (std::is_same_v<Out, float>)
    value = __bfloat162float(__float2bfloat16_rn(value));
  out[int64_t(blockIdx.x) * dim + d] = static_cast<Out>(value);
}
} // namespace

extern "C" bool launch_turing_cross_int8(int8_t *q, int8_t *k, int8_t *v, void *out,
    float *qs, float *ks, const float *vs, int batch, int heads, int kv_heads,
    int rows, int keys, int dtype, float scale, const float *mask, const float *tiles,
    int64_t mask_batch, int64_t mask_head, cudaStream_t stream) {
  const int splits = (keys + keys_per_split - 1) / keys_per_split;
  const int64_t groups = int64_t(batch) * heads * splits;
  const size_t count = groups * rows;
  const size_t bytes = count * (dim * sizeof(half) + sizeof(float));
  if (groups > 65535 || bytes > 32 * 1024 * 1024) return false;
  void *scratch = nullptr;
  auto err = cudaMallocAsync(&scratch, bytes, stream);
  if (err == cudaErrorMemoryAllocation || err == cudaErrorNotSupported) {
    cudaGetLastError();
    return false;
  }
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  auto *parts = static_cast<half *>(scratch);
  float *lse = reinterpret_cast<float *>(parts + count * dim);
  auto kernel = mask ? cross_partials<MaskMode::kPreparedKey> : cross_partials<MaskMode::kNone>;
  constexpr size_t smem = (query_tile + 2 * 64) * dim;
  kernel<<<dim3((rows + query_tile - 1) / query_tile, 1, groups), dim3(32, 2), smem, stream>>>(
      q, k, v, qs, ks, mask, tiles, mask_batch, mask_head, parts, lse, rows, keys, heads, kv_heads, splits, scale);
  const int blocks = batch * heads * rows;
  if (dtype == 0)
    combine_cross<<<blocks, dim, 0, stream>>>(parts, lse, vs, static_cast<float *>(out), rows, heads, kv_heads, splits);
  else if (dtype == 1)
    combine_cross<<<blocks, dim, 0, stream>>>(parts, lse, vs, static_cast<half *>(out), rows, heads, kv_heads, splits);
  else
    combine_cross<<<blocks, dim, 0, stream>>>(parts, lse, vs, static_cast<nv_bfloat16 *>(out), rows, heads, kv_heads, splits);
  err = cudaGetLastError();
  const auto released = cudaFreeAsync(scratch, stream);
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  if (released != cudaSuccess) throw std::runtime_error(cudaGetErrorString(released));
  return true;
}
