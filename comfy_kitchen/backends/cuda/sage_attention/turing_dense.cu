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
template <bool maximum>
__device__ float block_reduce(float x, float *warp_values) {
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int step = 16; step; step /= 2) {
    const float other = __shfl_xor_sync(0xffffffff, x, step);
    x = maximum ? fmaxf(x, other) : x + other;
  }
  if (lane == 0)
    warp_values[threadIdx.x / 32] = x;
  __syncthreads();
  const float a = warp_values[0], b = warp_values[1], c = warp_values[2],
              d = warp_values[3];
  __syncthreads();
  return maximum ? fmaxf(fmaxf(a, b), fmaxf(c, d)) : (a + b) + (c + d);
}

template <int keys>
__global__ void quantize_probabilities(const int32_t *dots, const float *qs,
                                       const float *ks, int8_t *packed,
                                       float *norm, int cta_k, float scale) {
  constexpr int count = keys / threads;
  const int row = blockIdx.x, tid = threadIdx.x;
  const float qscale = qs[(row / 32) * 8 + row % 8] * scale;
  float values[count], maximum = -CUDART_INF_F;
  __shared__ float warps[4];
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const int col = i * threads + tid;
    values[i] =
        dots[row * keys + col] * qscale * ks[(col / cta_k) * 4 + (col % 8) / 2];
    maximum = fmaxf(maximum, values[i]);
  }
  maximum = block_reduce<true>(maximum, warps);
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const int col = i * threads + tid;
    const int w = col % 16;
    const int shuffled = (col & ~15) | (w & 1) | ((w & 8) >> 2) |
                         ((w & 2) << 1) | ((w & 4) << 1);
    const float p = __expf(values[i] - maximum);
    sum += p;
    packed[row * keys + shuffled] =
        static_cast<int8_t>(__float2int_rn(p * 255.f) - 128);
  }
  sum = block_reduce<false>(sum, warps);
  if (tid == 0)
    norm[row] = 1.f / (255.f * sum);
}

// A partial key tile can contain both excluded keys and an additive prefix
// mask. One CTA owns the row maximum and denominator across all real keys.
__global__ void quantize_long_probabilities(const int32_t *dots,
                                            const float *qs, const float *ks,
                                            const float *bias, int8_t *packed,
                                            float *norm, int rows, int keys,
                                            int padded, int cta_k, int dim,
                                            float scale) {
  const int row = blockIdx.x, tid = threadIdx.x;
  packed += size_t(row) * padded;
  if (row >= rows) {
    // cuBLAS reads the padded operand. These rows never reach the output.
    for (int word = tid; word < padded / 4; word += threads)
      reinterpret_cast<int *>(packed)[word] = 0;
    return;
  }
  const float factor = qs[(row / (dim == 256 ? 16 : 32)) * 8 + row % 8] * scale;
  dots += size_t(row) * padded;
  __shared__ float warps[4];
  float mx = -CUDART_INF_F;
  for (int col = tid; col < keys; col += threads) {
    const float x = dots[col] * factor * ks[(col / cta_k) * 4 + (col % 8) / 2] +
                    (bias ? bias[col] : 0.f);
    mx = fmaxf(mx, x);
  }
  mx = block_reduce<true>(mx, warps);
  float sum = 0.f;
  for (int col = tid; col < padded; col += threads) {
    float p = 0.f;
    if (col < keys && mx != -CUDART_INF_F) {
      float x = dots[col] * factor * ks[(col / cta_k) * 4 + (col % 8) / 2] +
                (bias ? bias[col] : 0.f);
      p = __expf(x - mx);
      sum += p;
    }
    const int w = col % 16;
    const int dst = (col & ~15) | (w & 1) | ((w & 8) >> 2) | ((w & 2) << 1) |
                    ((w & 4) << 1);
    packed[dst] = static_cast<int8_t>(__float2int_rn(p * 255.f) - 128);
  }
  sum = block_reduce<false>(sum, warps);
  if (tid == 0)
    norm[row] = sum > 0.f ? 1.f / (255.f * sum) : 0.f;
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
                             const float *norm, const float *vs, Out *out,
                             int rows, int dim) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * dim) {
    const int d = index % dim;
    float value = (pv[index] + correction[d]) * norm[index / dim] * vs[d];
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
                      sizeof(int32_t) * (size_t(m) * dim + dim + m) + qbytes +
                      kbytes,
                  stream);
  if (!scratch.data)
    return false;
  char *base = static_cast<char *>(scratch.data);
  int32_t *dots = reinterpret_cast<int32_t *>(base + blas_bytes);
  int8_t *probabilities = reinterpret_cast<int8_t *>(dots + pairs);
  int32_t *pv = reinterpret_cast<int32_t *>(probabilities + pairs);
  int32_t *correction = pv + size_t(m) * dim;
  float *norm = reinterpret_cast<float *>(correction + dim);
  int8_t *qpad = reinterpret_cast<int8_t *>(norm + m);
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
      if (dim == 256 || bias || keys != n ||
          (n != 512 && n != 1024 && n != 2048 && n != 4096)) {
        quantize_long_probabilities<<<m, threads, 0, stream>>>(
            dots, qscale, kscale,
            bias ? bias + b * bias_batch + h * bias_head : nullptr,
            probabilities, norm, rows, keys, n, cta_k, dim, scale);
      } else {
#define SOFTMAX(N)                                                             \
  quantize_probabilities<N><<<m, threads, 0, stream>>>(                        \
      dots, qscale, kscale, probabilities, norm, cta_k, scale)
        switch (n) {
        case 512:
          SOFTMAX(512);
          break;
        case 1024:
          SOFTMAX(1024);
          break;
        case 2048:
          SOFTMAX(2048);
          break;
        default:
          SOFTMAX(4096);
          break;
        }
#undef SOFTMAX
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
            pv, correction, norm, vs_head, static_cast<float *>(out) + offset, rows, dim);
      else if (dtype == 1)
        store_values<<<blocks, 256, 0, stream>>>(
            pv, correction, norm, vs_head, static_cast<half *>(out) + offset,
            rows, dim);
      else
        store_values<<<blocks, 256, 0, stream>>>(
            pv, correction, norm, vs_head,
            static_cast<nv_bfloat16 *>(out) + offset, rows, dim);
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
