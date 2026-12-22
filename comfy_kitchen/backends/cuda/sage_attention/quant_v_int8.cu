// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Fused V -> signed INT8 quantization with per-channel scaling.
// Output layout [B,H,D,padded_N] with INT8 MMA 16-element permutation and
// per-row scale.
//
// One thread block per (b, h, d_tile) with D_TILE=8 d-channels. Short K uses
// 128 threads so it does not launch idle warps; longer K uses 512 threads.
// Large D128 half/bfloat16 inputs use 1024 threads on SM120.
// Threads cooperate along N with vectorized 128-bit loads, warp-shuffle absmax
// reduction, and reverse Pass 2 iteration for L2 cache reuse. Pass 1 uses 4×
// manual unroll for memory-level parallelism at low occupancy.
//
// Pass 2 iterates over linear source indices (coalesced 128-bit reads) and
// applies the inverse permutation to compute the destination write index,
// avoiding the scattered-read pattern of iterating over destination indices.

#include "dtype_dispatch.cuh"
#include "float_utils.cuh"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

constexpr int kDTile = 8;

// INT8 MMA 16-element inverse permutation.
// Forward: fwd(j) maps bit pattern {b3,b2,b1,b0} → {b1,b3,b2,b0}.
// Inverse: inv(s) maps {b3,b2,b1,b0} → {b2,b0,b3,b1}.
__device__ __forceinline__ int inv_perm16(int w) {
  return (w & 1) | (((w >> 3) & 1) << 1) | (((w >> 1) & 1) << 2) |
         (((w >> 2) & 1) << 3);
}

template <typename T>
__device__ __forceinline__ void load_tile(const T *ptr, float *out_vals) {
  if constexpr (std::is_same_v<T, float>) {
    float4 v0 = *reinterpret_cast<const float4 *>(ptr);
    float4 v1 = *reinterpret_cast<const float4 *>(ptr + 4);
    out_vals[0] = v0.x;
    out_vals[1] = v0.y;
    out_vals[2] = v0.z;
    out_vals[3] = v0.w;
    out_vals[4] = v1.x;
    out_vals[5] = v1.y;
    out_vals[6] = v1.z;
    out_vals[7] = v1.w;
  } else {
    const T *loaded = comfy::load_f16x8(ptr);
#pragma unroll
    for (int i = 0; i < kDTile; ++i) {
      out_vals[i] = static_cast<float>(loaded[i]);
    }
  }
}

template <typename T, int THREADS, bool paged = false>
__global__ void
quant_v_int8_kernel(const T *__restrict__ v, int8_t *__restrict__ out,
                   float *__restrict__ scale_out, int N, int padded_N, int H,
                   int D, int64_t sb, int64_t sh, int64_t sn,
                   int pages = 0, const int64_t* position = nullptr, bool initialize = false) {
  const int d_tiles = D / kDTile;
  const int d_tile = blockIdx.x % d_tiles;
  const int bh = blockIdx.x / d_tiles;
  const int h = bh % H;
  const int b = bh / H;
  const int d0 = d_tile * kDTile;

  if constexpr (paged) {
    const int length = static_cast<int>(position[0]);
    const int page = initialize ? blockIdx.y : max(0, (length - 1) / padded_N - 1) + blockIdx.y;
    if (page >= pages || page * padded_N >= length) return;
    N = min(padded_N, length - page * padded_N);
    const int source_row = initialize ? page * padded_N : page * padded_N % (sh / sn);
    v += static_cast<int64_t>(source_row) * sn;
    const int64_t offset = (static_cast<int64_t>(b) * (pages - 1) + page) * H * D;
    out += offset * padded_N;
    scale_out += offset;
  }
  const T *base = v + b * sb + h * sh + d0;
  constexpr int WARPS = THREADS / 32;

  // ── Pass 1: per-channel absmax (threads cooperate over N) ──────────
  float mx[kDTile];
#pragma unroll
  for (int i = 0; i < kDTile; ++i)
    mx[i] = 0.f;

  // 4× unrolled: issue 4 independent 128-bit loads per iteration
  // so the memory controller can overlap them (critical at ≤50% occupancy).
  int n = threadIdx.x;
  const int N_body = N - 3 * THREADS;
  for (; n < N_body; n += 4 * THREADS) {
    float t0[kDTile], t1[kDTile], t2[kDTile], t3[kDTile];
    load_tile(base + (int64_t)n * sn, t0);
    load_tile(base + (int64_t)(n + THREADS) * sn, t1);
    load_tile(base + (int64_t)(n + 2 * THREADS) * sn, t2);
    load_tile(base + (int64_t)(n + 3 * THREADS) * sn, t3);
#pragma unroll
    for (int di = 0; di < kDTile; ++di) {
      float a = fabsf(t0[di]);
      float b = fabsf(t1[di]);
      float c = fabsf(t2[di]);
      float d = fabsf(t3[di]);
      mx[di] = fmaxf(mx[di], fmaxf(fmaxf(a, b), fmaxf(c, d)));
    }
  }
  for (; n < N; n += THREADS) {
    float tmp[kDTile];
    load_tile(base + (int64_t)n * sn, tmp);
#pragma unroll
    for (int di = 0; di < kDTile; ++di)
      mx[di] = fmaxf(mx[di], fabsf(tmp[di]));
  }

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

#pragma unroll
  for (int di = 0; di < kDTile; ++di)
    mx[di] = comfy::warp_reduce_fmax(mx[di]);

  // Cross-warp reduction
  __shared__ float warp_mx[kDTile][WARPS];
  __shared__ float inv_sc_sh[kDTile];

  if (lane == 0) {
#pragma unroll
    for (int di = 0; di < kDTile; ++di)
      warp_mx[di][warp] = mx[di];
  }
  __syncthreads();

  if (threadIdx.x < kDTile) {
    float val = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w)
      val = fmaxf(val, warp_mx[threadIdx.x][w]);

    float sc = fmaxf(val * (1.f / 127.f), 1e-12f);
    scale_out[(b * H + h) * D + d0 + threadIdx.x] = sc;
    inv_sc_sh[threadIdx.x] = 1.f / sc;
  }
  __syncthreads();

  float inv_sc[kDTile];
#pragma unroll
  for (int di = 0; di < kDTile; ++di)
    inv_sc[di] = inv_sc_sh[di];

  // ── Pass 2: quantize + permute (reverse for L2 reuse) ──────────────
  // Iterate over LINEAR source indices (coalesced reads from v) and compute
  // the permuted destination index for the INT8 MMA layout.
  const int64_t out_row = static_cast<int64_t>((b * H + h) * D + d0);

  for (int src = N - 1 - threadIdx.x; src >= 0; src -= THREADS) {
    const int w = src & 15;
    const int dst = (src & ~15) | inv_perm16(w);

    float tmp[kDTile];
    load_tile(base + (int64_t)src * sn, tmp);
#pragma unroll
    for (int di = 0; di < kDTile; ++di) {
      out[(out_row + di) * padded_N + dst] =
          comfy::float_to_int8_rn(tmp[di] * inv_sc[di]);
    }
  }

  // Zero-fill padding region [N, padded_N) with the same inverse permutation
  // so that the layout matches the eager reference for partial 16-element groups.
  for (int src = N + threadIdx.x; src < padded_N; src += THREADS) {
    const int w = src & 15;
    const int dst = (src & ~15) | inv_perm16(w);
#pragma unroll
    for (int di = 0; di < kDTile; ++di)
      out[(out_row + di) * padded_N + dst] = 0;
  }
}

// At 2K keys the values of an eight-channel tile fit in registers.
// Quantize the saved rows after the block-wide maximum, avoiding a second
// global read and a partial-max workspace for the medium D128 cache.
template <typename T>
__global__ void quant_v_2048(const T *v, int8_t *out, float *scales, int heads,
                            int64_t sb, int64_t sh, int64_t sn) {
  constexpr int threads = 256, count = 2048 / threads;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int bh = blockIdx.x / 16, d0 = (blockIdx.x % 16) * kDTile;
  v += (bh / heads) * sb + (bh % heads) * sh + d0;
  out += (int64_t(bh) * 128 + d0) * 2048;
  float values[count][kDTile], maxima[kDTile] = {};
#pragma unroll
  for (int i = 0; i < count; ++i) {
    load_tile(v + int64_t(i * threads + tid) * sn, values[i]);
#pragma unroll
    for (int d = 0; d < kDTile; ++d) maxima[d] = fmaxf(maxima[d], fabsf(values[i][d]));
  }
  __shared__ float partial[kDTile][8], inverse[kDTile];
#pragma unroll
  for (int d = 0; d < kDTile; ++d) {
    const float mx = comfy::warp_reduce_fmax(maxima[d]);
    if (!lane) partial[d][warp] = mx;
  }
  __syncthreads();
  if (tid < kDTile) {
    float mx = partial[tid][0];
#pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, partial[tid][w]);
    const float scale = fmaxf(mx * (1.f / 127.f), 1e-12f);
    scales[int64_t(bh) * 128 + d0 + tid] = scale;
    inverse[tid] = 1.f / scale;
  }
  __syncthreads();
  const int shuffled = (tid & ~15) | inv_perm16(tid & 15);
#pragma unroll
  for (int d = 0; d < kDTile; ++d) {
    const float inv = inverse[d];
#pragma unroll
    for (int i = 0; i < count; ++i)
      out[d * 2048 + i * threads + shuffled] = comfy::float_to_int8_rn(values[i][d] * inv);
  }
}

// Tile sequence and channels so both the BTHD input and the transposed output
// have coalesced transactions. Reduce absolute maxima over sequence tiles first.
constexpr int v_rows = 128;
constexpr int v_cols = 32;
// First reduce each 128-row tile. Then a single CTA per head/channel
// group reduces the partial maxima, independently of the number of output tiles.
template <typename T, bool final>
__global__ void reduce_v_max(const T* v, float* out, int heads, int length,
    int dim, int64_t sb, int64_t sh, int64_t sn) {
  const int lane = threadIdx.x % v_cols, warp = threadIdx.x / v_cols;
  const int bh = blockIdx.y, d = blockIdx.z * v_cols + lane;
  const T* src = v + (bh / heads) * sb + (bh % heads) * sh + d;
  const int first = blockIdx.x * v_rows;
  const int end = final ? length : min(first + v_rows, length);
  float mx = 0.f;
  for (int i = first + warp; i < end; i += 8)
    mx = fmaxf(mx, fabsf(float(src[int64_t(i) * sn])));

  __shared__ float maxima[8][v_cols];
  maxima[warp][lane] = mx;
  __syncthreads();
  if (warp == 0) {
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, maxima[w][lane]);
    if constexpr (final) mx = fmaxf(mx * (1.f / 127.f), 1e-12f);
    out[(int64_t(bh) * gridDim.x + blockIdx.x) * dim + d] = mx;
  }
}

template <typename T>
__global__ void quant_v_turing(const T* v, int8_t* out, const float* scales,
    int heads, int length, int padded, int dim, int64_t sb, int64_t sh, int64_t sn) {
  const int lane = threadIdx.x % v_cols, warp = threadIdx.x / v_cols;
  const int bh = blockIdx.y, d0 = blockIdx.z * v_cols, first = blockIdx.x * v_rows;
  const T* src = v + (bh / heads) * sb + (bh % heads) * sh + d0 + lane;
  const float inv = 1.f / scales[int64_t(bh) * dim + d0 + lane];
  __shared__ int8_t tile[v_cols][v_rows + 4];
  for (int i = warp; i < v_rows; i += 8) {
    const float x = first + i < length ? float(src[int64_t(first + i) * sn]) : 0.f;
    tile[lane][(i & ~15) | inv_perm16(i & 15)] = comfy::float_to_int8_rn(x * inv);
  }
  __syncthreads();
  if (first + lane * 4 < padded) {
    for (int ch = warp; ch < v_cols; ch += 8) {
      int8_t* dst = out + (int64_t(bh) * dim + d0 + ch) * padded + first;
      reinterpret_cast<int*>(dst)[lane] = reinterpret_cast<const int*>(tile[ch])[lane];
    }
  }
}

} // namespace

extern "C" void launch_quant_v_int8_kernel(const void *v, void *out, void *scale,
                                          int B, int H, int N, int D,
                                          int padded_N, int64_t sb, int64_t sh,
                                          int64_t sn, int input_dtype_code,
                                          cudaStream_t stream) {
  // An extent of one forms no offset, and PyTorch rewrites such a stride to 1 on
  // the way through DLPack (ATen/DLConvertor.cpp, gh-83069) on 2.9 and older, so
  // policing it would reject a tensor the caller has no way to hand over
  // differently.
  const size_t element_size = input_dtype_code == 0 ? sizeof(float) : sizeof(half);
  const auto stride_ok = [element_size](int64_t stride, int extent) {
    return extent < 2 || (static_cast<size_t>(stride) * element_size) % 16 == 0;
  };
  if (reinterpret_cast<uintptr_t>(v) % 16 != 0 || !stride_ok(sb, B) ||
      !stride_ok(sh, H) || !stride_ok(sn, N)) {
    throw std::runtime_error(
        "quant_v_int8: V base pointer and B/H/N strides must be 16-byte aligned");
  }
  if (D <= 0 || D % kDTile != 0) {
    throw std::runtime_error("quant_v_int8: head_dim must be a positive multiple of 8");
  }

  // A single CTA per channel tile can scan medium FP16 D128 caches faster
  // than writing partial maxima and rereading the input in a second launch.
  if (N == 2048 && padded_N == N && D == 128) {
    int device, major, minor;
    if (cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major == 7 &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess && minor == 5) {
      DISPATCH_FP_DTYPE(input_dtype_code, T, [&] {
        quant_v_2048<T><<<B * H * 16, 256, 0, stream>>>(
            static_cast<const T *>(v), static_cast<int8_t *>(out), static_cast<float *>(scale), H, sb, sh, sn);
      });
      const auto err = cudaGetLastError();
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
      return;
    }
  }
  const bool single_pass = input_dtype_code == 1 && N <= 2048 && D == 128;
  if (N >= 1024 && !single_pass &&
      D % v_cols == 0 && int64_t(B) * H <= 65535) {
    int device = 0, major = 0;
    if (cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major == 7) {
      const int tiles = (padded_N + v_rows - 1) / v_rows;
      float* partial = nullptr;
      const size_t bytes = size_t(B) * H * tiles * D * sizeof(float);
      if (cudaMallocAsync(&partial, bytes, stream) == cudaSuccess) {
        const dim3 grid(tiles, B * H, D / v_cols);
        DISPATCH_FP_DTYPE(input_dtype_code, T, [&] {
          reduce_v_max<T, false><<<grid, 256, 0, stream>>>(
              static_cast<const T*>(v), partial, H, N, D, sb, sh, sn);
          reduce_v_max<float, true><<<dim3(1, B * H, D / v_cols), 256, 0, stream>>>(
              partial, static_cast<float*>(scale), 1, tiles, D, int64_t(tiles) * D, 0, D);
          quant_v_turing<T><<<grid, 256, 0, stream>>>(
              static_cast<const T*>(v), static_cast<int8_t*>(out), static_cast<const float*>(scale),
              H, N, padded_N, D, sb, sh, sn);
        });
        const cudaError_t status = cudaGetLastError();
        const cudaError_t released = cudaFreeAsync(partial, stream);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        if (released != cudaSuccess) throw std::runtime_error(cudaGetErrorString(released));
        return;
      }
      // A workspace allocation can decline under memory pressure.
      cudaGetLastError();
    }
  }

  const int blocks = B * H * (D / kDTile);

  // Long D128 rows benefit from more concurrent loads on SM120.
  // Keep smaller tensors and other layouts on their existing schedules.
  const bool contiguous = sn == D &&
      (H == 1 || sh == static_cast<int64_t>(N) * D) &&
      (B == 1 || sb == static_cast<int64_t>(H) * N * D);
  const bool token_major = sh == D &&
      (sn == static_cast<int64_t>(H) * D || sn == static_cast<int64_t>(3) * H * D) &&
      (B == 1 || sb == static_cast<int64_t>(N) * sn);
  const bool large_input = D == 128 && N >= 12288 && B * H >= 32 &&
      input_dtype_code != comfy::DTYPE_CODE_FLOAT32 && (contiguous || token_major) &&
      static_cast<int64_t>(B) * H * N * D * element_size >= 128 * 1024 * 1024;
  bool wide_block = false;
  if (large_input) {
    int device;
    cudaError_t status = cudaGetDevice(&device);
    static thread_local int cached_device = -1;
    static thread_local bool cached_sm120 = false;
    if (status == cudaSuccess && device != cached_device) {
      int major, minor;
      status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
      if (status == cudaSuccess)
        status = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
      if (status == cudaSuccess) {
        cached_sm120 = major == 12 && minor == 0;
        cached_device = device;
      }
    }
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("quant_v_int8 device query failed: ") +
                               cudaGetErrorString(status));
    wide_block = cached_sm120;
  }

  DISPATCH_FP_DTYPE(input_dtype_code, T, [&] {
    if (N <= 256) {
      quant_v_int8_kernel<T, 128><<<blocks, 128, 0, stream>>>(
          static_cast<const T *>(v), static_cast<int8_t *>(out),
          static_cast<float *>(scale), N, padded_N, H, D, sb, sh, sn);
    } else if (wide_block) {
      quant_v_int8_kernel<T, 1024><<<blocks, 1024, 0, stream>>>(
          static_cast<const T *>(v), static_cast<int8_t *>(out),
          static_cast<float *>(scale), N, padded_N, H, D, sb, sh, sn);
    } else {
      quant_v_int8_kernel<T, 512><<<blocks, 512, 0, stream>>>(
          static_cast<const T *>(v), static_cast<int8_t *>(out),
          static_cast<float *>(scale), N, padded_N, H, D, sb, sh, sn);
    }
  });

  cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string("quant_v_int8 kernel launch failed: ") +
                             cudaGetErrorString(error));
  }
}

extern "C" void launch_int8_decode_quant_v(
    const void* v, int8_t* out, float* scales, const int64_t* position,
    int B, int H, int capacity, int pages, int page_size, bool initialize, cudaStream_t stream) {
  quant_v_int8_kernel<__nv_bfloat16, 128, true><<<dim3(B * H * 32, initialize ? pages : 2), 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(v), out, scales, page_size, page_size, H, 256,
      static_cast<int64_t>(H) * capacity * 256, static_cast<int64_t>(capacity) * 256, 256,
      pages, position, initialize);
}
