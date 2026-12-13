// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>
#include <type_traits>

extern "C" bool cublas_gemm_int8_supports_shape(int64_t, int64_t, int64_t, int64_t);
extern "C" void launch_cublas_gemm_int8_kernel(const void *, const void *,
                                               void *, int64_t, int64_t,
                                               int64_t, void *, int64_t,
                                               cudaStream_t);

namespace {
constexpr int threads = 128;
template <bool maximum, int warps>
__device__ float block_reduce(float x, float (&warp_values)[warps]) {
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int step = 16; step; step /= 2) {
    const float other = __shfl_xor_sync(0xffffffff, x, step);
    x = maximum ? fmaxf(x, other) : x + other;
  }
  if (lane == 0)
    warp_values[threadIdx.x / 32] = x;
  __syncthreads();
  float result = warp_values[0];
#pragma unroll
  for (int i = 1; i < warps; ++i)
    result = maximum ? fmaxf(result, warp_values[i]) : result + warp_values[i];
  __syncthreads();
  return result;
}

// A row-wide maximum can round thousands of small weights to zero. Cap the
// INT8 range at 32 times the mean instead and accumulate any excess in FP32.
// Since the probabilities sum to one, at most n / 32 entries need correction.
constexpr int clip = 32;
struct Excess {
  int key;
  float value;
};
struct Row {
  int count;
  float scale;
};

template <int block, int items = 0>
__global__ void __launch_bounds__(block) quantize_probabilities(int32_t *dots, const float *qs,
    const float *ks, const float *bias, int8_t *packed, Row *norm, Excess *extra,
    int rows, int length, int n, int cta_k, int dim, float scale) {
  const int row = blockIdx.x, tid = threadIdx.x;
  packed += row * n;
  if (row >= rows) {
    for (int i = tid; i < n / 4; i += block)
      reinterpret_cast<int *>(packed)[i] = 0;
    return;
  }
  dots += row * n;
  extra += row * (n / clip);
  const float factor = qs[(row / (dim == 256 ? 16 : 32)) * 8 + row % 8] * scale;
  // Fixed-size dense rows fit in registers. For long and ragged cross
  // attention reuse the QK buffer instead of spilling a padded row.
  constexpr bool full = items != 0;
  const int count_per_thread = full ? items : (n + block - 1 - tid) / block;
  float values[full ? items : 1];
  __shared__ float warps[block / 32];
  float mx = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < count_per_thread; ++i) {
    const int j = i * block + tid;
    float x = -CUDART_INF_F;
    if (full || j < length) {
      x = dots[j] * factor * ks[(j / cta_k) * 4 + (j % 8) / 2];
      if (!full && bias) x += bias[j];
    }
    mx = fmaxf(mx, x);
    if constexpr (full) values[i] = x;
    else dots[j] = __float_as_int(x);
  }
  mx = block_reduce<true>(mx, warps);
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < count_per_thread; ++i) {
    const int j = i * block + tid;
    const float x = full ? values[i] : __int_as_float(dots[j]);
    const float p = mx == -CUDART_INF_F ? 0.f : __expf(x - mx);
    sum += p;
    if constexpr (full) values[i] = p;
    else dots[j] = __float_as_int(p);
  }
  sum = block_reduce<false>(sum, warps);
  const float limit = fminf(1.f, sum * clip / n);
  const float inv = limit > 0.f ? 255.f / limit : 0.f;

  // Use a prefix sum for a deterministic order across warps.
  int count = 0;
#pragma unroll
  for (int i = 0; i < count_per_thread; ++i)
    count += (full ? values[i] : __int_as_float(dots[i * block + tid])) > limit;
  const int lane = tid % 32, warp = tid / 32;
  int prefix = count;
#pragma unroll
  for (int step = 1; step < 32; step *= 2) {
    const int prior = __shfl_up_sync(0xffffffff, prefix, step);
    if (lane >= step) prefix += prior;
  }
  __shared__ int counts[block / 32];
  if (lane == 31) counts[warp] = prefix;
  __syncthreads();
  int offset = prefix - count;
  for (int i = 0; i < warp; ++i) offset += counts[i];

  // Normalize by the weights actually used in PV so constant V stays constant.
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < count_per_thread; ++i) {
    const int j = i * block + tid;
    const float p = full ? values[i] : __int_as_float(dots[j]);
    const int dst = (j & ~14) | ((j & 8) >> 2) | ((j & 6) << 1);
    const int code = __float2int_rn(fminf(p, limit) * inv);
    packed[dst] = static_cast<int8_t>(code - 128);
    total += code;
    if (p > limit) {
      const float excess = (p - limit) * inv;
      extra[offset++] = {dst, excess};
      total += excess;
    }
  }
  total = block_reduce<false>(total, warps);
  if (tid == block - 1)
    norm[row] = {offset, total > 0.f ? 1.f / total : 0.f};
}

// cuBLASLt takes signed operands. Restoring the P zero point requires just
// one sum per V channel, shared by every query in this head.
__global__ void value_sums(const int8_t *v, int32_t *sums, int keys) {
  const int d = blockIdx.x;
  const int *words = reinterpret_cast<const int *>(v + int64_t(d) * keys);
  int sum = 0;
  for (int i = threadIdx.x; i < keys / 4; i += threads)
    sum = __dp4a(words[i], 0x01010101, sum);
  __shared__ float warps[4];
  float total = block_reduce<false>(float(sum), warps);
  if (threadIdx.x == 0)
    sums[d] = int(total) * 128;
}
template <typename Out>
__global__ void store_values(const int32_t *pv, const int32_t *correction,
                             const Row *norm, const Excess *extra, const int8_t *v,
                             const float *vs, Out *out, int rows, int dim, int n) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * dim) {
    const int d = index % dim;
    const Row row = norm[index / dim];
    extra += (index / dim) * (n / clip);
    float value = float(pv[index] + correction[d]);
    for (int i = 0; i < row.count; ++i)
      value = fmaf(extra[i].value, float(v[d * n + extra[i].key]), value);
    value *= row.scale * vs[d];
    if constexpr (std::is_same_v<Out, float>)
      value = __bfloat162float(__float2bfloat16_rn(value));
    out[index] = static_cast<Out>(value);
  }
}

struct Scratch {
  void *data;
  cudaStream_t stream;
  explicit Scratch(size_t size, cudaStream_t s) : data(nullptr), stream(s) {
    const auto err = cudaMallocAsync(&data, size, stream);
    if (err == cudaErrorMemoryAllocation || err == cudaErrorNotSupported) {
      cudaGetLastError();
      return;
    }
    if (err != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(err));
  }
  ~Scratch() {
    if (data)
      cudaFreeAsync(data, stream);
  }
};
} // namespace

extern "C" bool
launch_turing_dense_int8(const int8_t *q, const int8_t *k, const int8_t *v,
                         void *out, const float *qs, const float *ks,
                         const float *vs, int batch, int qheads, int kvheads,
                         int rows, int keys, int dim, int cta_k, int dtype,
                         float scale, const float *bias, int64_t bias_batch,
                         int64_t bias_head, cudaStream_t stream) {
  constexpr size_t blas_bytes = 4 * 1024 * 1024;
  const int m = (rows + 31) / 32 * 32, n = (keys + cta_k - 1) / cta_k * cta_k;
  if (!cublas_gemm_int8_supports_shape(m, n, dim, blas_bytes) ||
      !cublas_gemm_int8_supports_shape(m, dim, n, blas_bytes)) return false;
  const size_t pairs = size_t(m) * n;
  const size_t qbytes = rows == m ? 0 : size_t(m) * dim,
               kbytes = keys == n ? 0 : size_t(n) * dim;
  Scratch scratch(blas_bytes + pairs * 5 +
                      sizeof(int32_t) * (size_t(m) * dim + dim) + m * sizeof(Row) +
                      (pairs / clip) * sizeof(Excess) + qbytes + kbytes,
                  stream);
  if (!scratch.data)
    return false;
  char *base = static_cast<char *>(scratch.data);
  int32_t *dots = reinterpret_cast<int32_t *>(base + blas_bytes);
  int8_t *probabilities = reinterpret_cast<int8_t *>(dots + pairs);
  int32_t *pv = reinterpret_cast<int32_t *>(probabilities + pairs);
  int32_t *correction = pv + size_t(m) * dim;
  Row *norm = reinterpret_cast<Row *>(correction + dim);
  Excess *extra = reinterpret_cast<Excess *>(norm + m);
  int8_t *qpad = reinterpret_cast<int8_t *>(extra + pairs / clip);
  int8_t *kpad = qpad + qbytes;
  auto check = [](cudaError_t err) {
    if (err != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(err));
  };
  if (qbytes)
    check(cudaMemsetAsync(qpad + size_t(rows) * dim, 0, size_t(m - rows) * dim,
                          stream));
  if (kbytes)
    check(cudaMemsetAsync(kpad + size_t(keys) * dim, 0, size_t(n - keys) * dim,
                          stream));
  const int qblocks = (rows + 127) / 128;
  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < qheads; ++h) {
      const int qh = b * qheads + h, kh = b * kvheads + h / (qheads / kvheads);
      const int8_t *qh_data = q + int64_t(qh) * rows * dim;
      const int8_t *kh_data = k + int64_t(kh) * keys * dim;
      const int8_t *vh = v + int64_t(kh) * dim * n;
      const bool new_kv = h % (qheads / kvheads) == 0;
      if (qbytes) {
        check(cudaMemcpyAsync(qpad, qh_data, size_t(rows) * dim,
                              cudaMemcpyDeviceToDevice, stream));
        qh_data = qpad;
      }
      if (kbytes) {
        if (new_kv)
          check(cudaMemcpyAsync(kpad, kh_data, size_t(keys) * dim,
                                cudaMemcpyDeviceToDevice, stream));
        kh_data = kpad;
      }
      const float *qscale = qs + int64_t(qh) * qblocks * (dim == 256 ? 64 : 32);
      const float *kscale = ks + int64_t(kh) * (n / cta_k) * 4;
      launch_cublas_gemm_int8_kernel(qh_data, kh_data, dots, m, n, dim, base,
                                     blas_bytes, stream);
      const float *head_bias = bias ? bias + b * bias_batch + h * bias_head : nullptr;
      auto quantize = [&]<int block, int items = 0>() {
        quantize_probabilities<block, items><<<m, block, 0, stream>>>(
            dots, qscale, kscale, head_bias, probabilities, norm, extra, rows, keys, n, cta_k, dim, scale);
      };
      if (dim == 256) {
        quantize.template operator()<512>();
      } else {
        switch (n) {
          case 512: quantize.template operator()<128, 4>(); break;
          case 1024: quantize.template operator()<128, 8>(); break;
          case 2048: quantize.template operator()<128, 16>(); break;
          case 4096: quantize.template operator()<128, 32>(); break;
          default: return false;
        }
      }
      if (new_kv)
        value_sums<<<dim, threads, 0, stream>>>(vh, correction, n);
      launch_cublas_gemm_int8_kernel(probabilities, vh, pv, m, dim, n, base,
                                     blas_bytes, stream);
      const int64_t offset = int64_t(qh) * rows * dim;
      const int blocks = (rows * dim + 255) / 256;
      const float *vs_head = vs + int64_t(kh) * dim;
      if (dtype == 0)
        store_values<<<blocks, 256, 0, stream>>>(
            pv, correction, norm, extra, vh, vs_head, static_cast<float *>(out) + offset, rows, dim, n);
      else if (dtype == 1)
        store_values<<<blocks, 256, 0, stream>>>(
            pv, correction, norm, extra, vh, vs_head, static_cast<half *>(out) + offset,
            rows, dim, n);
      else
        store_values<<<blocks, 256, 0, stream>>>(
            pv, correction, norm, extra, vh, vs_head,
            static_cast<nv_bfloat16 *>(out) + offset, rows, dim, n);
    }
  }
  check(cudaGetLastError());
  return true;
}

namespace {
__global__ void expand_bf16(const nv_bfloat16* src, float* dst, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(gridDim.x) * blockDim.x)
    dst[i] = __bfloat162float(src[i]);
}
}

extern "C" void launch_sage_expand_bf16(const void* src, float* dst, size_t count, cudaStream_t stream) {
  const size_t blocks = (count + 255) / 256;
  expand_bf16<<<blocks < 65535 ? blocks : 65535, 256, 0, stream>>>(
      static_cast<const nv_bfloat16*>(src), dst, count);
}
