// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Optimized INT8 per-thread quantization for Q and K (SageAttention).
//
// All tensors assumed contiguous [B, H, L, D] (HND layout).
// Two-kernel launch: Q and K in separate kernels for better I-cache
// utilization, with a fused fallback for non-standard tile configs.
//   Q path: warp-per-group, single-pass, vectorized float2 loads / int32
//   stores. K path: warp-per-group, single-pass, vectorized loads / stores.
//   No __syncthreads anywhere – pure warp-level reductions.
//
// Block / warp tile sizes and alignment are template parameters so the
// compiler can constant-fold address arithmetic (divisions, modulos) and
// eliminate dead scalar-fallback code when C is a multiple of 4.
//
#include "dtype_dispatch.cuh"
#include "float_utils.cuh"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

using comfy::quant_int8_rcp;
using comfy::store4_i8;
using comfy::warp_reduce_fmax;

namespace {

template <typename T>
struct VectorLoader4;

template <>
struct VectorLoader4<half> {
  __forceinline__ __device__ static void load(const half* ptr, float* out) {
    float2 raw = __ldg(reinterpret_cast<const float2 *>(ptr));
    const half *vals = reinterpret_cast<const half *>(&raw);
    out[0] = static_cast<float>(vals[0]);
    out[1] = static_cast<float>(vals[1]);
    out[2] = static_cast<float>(vals[2]);
    out[3] = static_cast<float>(vals[3]);
  }
};

template <>
struct VectorLoader4<nv_bfloat16> {
  __forceinline__ __device__ static void load(const nv_bfloat16* ptr, float* out) {
    float2 raw = __ldg(reinterpret_cast<const float2 *>(ptr));
    const nv_bfloat16 *vals = reinterpret_cast<const nv_bfloat16 *>(&raw);
    out[0] = static_cast<float>(vals[0]);
    out[1] = static_cast<float>(vals[1]);
    out[2] = static_cast<float>(vals[2]);
    out[3] = static_cast<float>(vals[3]);
  }
};

template <>
struct VectorLoader4<float> {
  __forceinline__ __device__ static void load(const float* ptr, float* out) {
    float4 raw = __ldg(reinterpret_cast<const float4 *>(ptr));
    out[0] = raw.x;
    out[1] = raw.y;
    out[2] = raw.z;
    out[3] = raw.w;
  }
};

__forceinline__ __device__ void convrot4(float *values) {
  const float x0 = values[0];
  const float x1 = values[1];
  const float x2 = values[2];
  const float x3 = values[3];
  const float a0 = x0 + x1;
  const float a1 = x0 - x1;
  const float a2 = x2 + x3;
  const float a3 = x2 - x3;
  values[0] = (a0 + a2) * 0.5f;
  values[1] = (a1 + a3) * 0.5f;
  values[2] = (a0 - a2) * 0.5f;
  values[3] = (a1 - a3) * 0.5f;
}

// A fixed random diagonal makes the following Hadamard a randomized
// orthogonal transform instead of aligning every row to the same structured
// basis. Q and K use the same signs, so their exact dot product is unchanged.
// Flip the IEEE sign bit directly: this is exact and avoids an FP multiply.
__forceinline__ __device__ void apply_convrot_sign128(float *values,
                                                      const int lane) {
  constexpr uint32_t signs_0 = 0x1035997bu;
  constexpr uint32_t signs_1 = 0x8087f5eeu;
  constexpr uint32_t signs_2 = 0xee2e4e1au;
  constexpr uint32_t signs_3 = 0x71132418u;
  const uint32_t signs =
      lane < 8    ? signs_0
      : lane < 16 ? signs_1
      : lane < 24 ? signs_2
                  : signs_3;
  const int shift = (lane & 7) * 4;
#pragma unroll
  for (int channel = 0; channel < 4; ++channel) {
    const uint32_t flip = ((signs >> (shift + channel)) & 1u) ^ 1u;
    values[channel] =
        __uint_as_float(__float_as_uint(values[channel]) ^ (flip << 31));
  }
}

// Apply a normalized Walsh-Hadamard H64 to one 64-channel half-warp group.
// H4 covers the four adjacent channels owned by each lane; four shuffle
// butterflies cover the remaining 16-lane dimension. This uses half as many
// shuffles as evaluating H4 x H4 x H4 directly.
__forceinline__ __device__ void convrot64(float *values) {
  convrot4(values);
  const int half_lane = threadIdx.x & 15;
  const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;

#pragma unroll
  for (int bit = 1; bit < 16; bit <<= 1) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float other = __shfl_xor_sync(mask, values[c], bit, 16);
      values[c] =
          (half_lane & bit) ? other - values[c] : values[c] + other;
    }
  }

#pragma unroll
  for (int c = 0; c < 4; ++c)
    values[c] *= 0.25f;
}

// Apply a normalized Walsh-Hadamard H128 across all four-channel warp groups.
__forceinline__ __device__ void convrot128_plain(float *values) {
  convrot4(values);
  const int lane = threadIdx.x & 31;

#pragma unroll
  for (int bit = 1; bit < 32; bit <<= 1) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float other = __shfl_xor_sync(0xffffffffu, values[c], bit);
      values[c] = (lane & bit) ? other - values[c] : values[c] + other;
    }
  }

#pragma unroll
  for (int c = 0; c < 4; ++c)
    values[c] *= 0.1767766952966369f;
}

__forceinline__ __device__ void convrot128(float *values) {
  apply_convrot_sign128(values, threadIdx.x & 31);
  convrot128_plain(values);
}

// ---------------------------------------------------------------------------
// Q processing device function
// ---------------------------------------------------------------------------
#pragma nv_diag_suppress 1056
template <typename T, int NR, int BLKQ, int WARPQ, int CHANNEL_TILES,
          int ROTATION, bool ALIGNED4>
__forceinline__ __device__ void
process_q(const T *__restrict__ in, int8_t *__restrict__ out,
          float *__restrict__ sc_buf, const int oblk, const int L,
          const int C, const int64_t stride_n) {
  constexpr int NSUB = BLKQ / WARPQ;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;

#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const int otld = wid * 2 + g;
    const int base = (oblk / NSUB) * BLKQ + (oblk % NSUB) * WARPQ + otld;

    float v[CHANNEL_TILES * NR * 4];
    float mx = 0.f;

#pragma unroll
    for (int i = 0; i < CHANNEL_TILES * NR * 4; ++i)
      v[i] = 0.f;

#pragma unroll
    for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
      const int ch = tile * 128 + (lane << 2);
      const int tile_base = tile * NR * 4;
      if (ALIGNED4 || ch + 3 < C) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const int n = base + j * 8;
          const int vi = tile_base + j * 4;
          if (n < L) {
            VectorLoader4<T>::load(&in[(int64_t)n * stride_n + ch], &v[vi]);
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[vi]), fabsf(v[vi + 1])),
                                 fmaxf(fabsf(v[vi + 2]), fabsf(v[vi + 3]))));
          }
        }
      } else if (ch < C) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const int n = base + j * 8;
          const int vi = tile_base + j * 4;
          if (n < L) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              v[vi + c] =
                  (ch + c < C)
                      ? static_cast<float>(
                            __ldg(&in[(int64_t)n * stride_n + ch + c]))
                      : 0.f;
              mx = fmaxf(mx, fabsf(v[vi + c]));
            }
          }
        }
      }
    }

    if constexpr (ROTATION != 0) {
#pragma unroll
      for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          if constexpr (ROTATION == 128)
            convrot128(&v[(tile * NR + j) * 4]);
          else if constexpr (ROTATION == 129)
            convrot128_plain(&v[(tile * NR + j) * 4]);
          else if constexpr (ROTATION == 64)
            convrot64(&v[(tile * NR + j) * 4]);
          else
            convrot4(&v[(tile * NR + j) * 4]);
        }
      }
      mx = 0.f;
#pragma unroll
      for (int j = 0; j < CHANNEL_TILES * NR * 4; ++j)
        mx = fmaxf(mx, fabsf(v[j]));
    }

    mx = warp_reduce_fmax(mx);
    const float sc = mx / 127.f + 1e-7f;
    const float inv_sc = 1.f / sc;

    if (lane == 0)
      sc_buf[oblk * 8 + otld] = sc;

#pragma unroll
    for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
      const int ch = tile * 128 + (lane << 2);
      const int tile_base = tile * NR * 4;
      if (ALIGNED4 || ch + 3 < C) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const int n = base + j * 8;
          const int vi = tile_base + j * 4;
          if (n < L) {
            store4_i8(&out[(int64_t)n * C + ch],
                      quant_int8_rcp(v[vi], inv_sc),
                      quant_int8_rcp(v[vi + 1], inv_sc),
                      quant_int8_rcp(v[vi + 2], inv_sc),
                      quant_int8_rcp(v[vi + 3], inv_sc));
          }
        }
      } else if (ch < C) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const int n = base + j * 8;
          const int vi = tile_base + j * 4;
          if (n < L) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              if (ch + c < C)
                out[(int64_t)n * C + ch + c] =
                    quant_int8_rcp(v[vi + c], inv_sc);
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// K processing device function
//
// When anchor_index is nonnegative, subtracts that key vector from every key.
// The shift is exactly softmax-invariant and happens before abs-max reduction,
// rotation, and quantization.
// ---------------------------------------------------------------------------
template <typename T, int NL, int WARPK, int CHANNEL_TILES, int ROTATION,
          bool ALIGNED4>
__forceinline__ __device__ void
process_k(const T *__restrict__ in, int8_t *__restrict__ out,
          float *__restrict__ sc_buf, const int oblk, const int L, const int C,
          const int anchor_index, const int64_t stride_n) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int otld = wid;

  float bias[CHANNEL_TILES * 4];
#pragma unroll
  for (int i = 0; i < CHANNEL_TILES * 4; ++i)
    bias[i] = 0.f;

  if (anchor_index >= 0) {
#pragma unroll
    for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
      const int ch = tile * 128 + (lane << 2);
      const int64_t anchor_offset =
          (int64_t)anchor_index * stride_n + ch;
      if (ALIGNED4 || ch + 3 < C) {
        VectorLoader4<T>::load(&in[anchor_offset], &bias[tile * 4]);
      } else if (ch < C) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
          bias[tile * 4 + c] =
              (ch + c < C)
                  ? static_cast<float>(__ldg(&in[anchor_offset + c]))
                  : 0.f;
      }
    }
  }

  float v[CHANNEL_TILES * 2 * NL * 4];
  float mx = 0.f;

#pragma unroll
  for (int i = 0; i < CHANNEL_TILES * 2 * NL * 4; ++i)
    v[i] = 0.f;

#pragma unroll
  for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
    const int ch = tile * 128 + (lane << 2);
    const int tile_base = tile * 2 * NL * 4;
    if (ALIGNED4 || ch + 3 < C) {
#pragma unroll
      for (int j = 0; j < NL; ++j) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n = oblk * WARPK + j * 8 + otld * 2 + p;
          const int vi = tile_base + (j * 2 + p) * 4;
          if (n < L) {
            VectorLoader4<T>::load(&in[(int64_t)n * stride_n + ch], &v[vi]);
#pragma unroll
            for (int c = 0; c < 4; ++c)
              v[vi + c] -= bias[tile * 4 + c];
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[vi]), fabsf(v[vi + 1])),
                                 fmaxf(fabsf(v[vi + 2]), fabsf(v[vi + 3]))));
          }
        }
      }
    } else if (ch < C) {
#pragma unroll
      for (int j = 0; j < NL; ++j) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n = oblk * WARPK + j * 8 + otld * 2 + p;
          const int vi = tile_base + (j * 2 + p) * 4;
          if (n < L) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              v[vi + c] =
                  (ch + c < C)
                      ? static_cast<float>(
                            __ldg(&in[(int64_t)n * stride_n + ch + c])) -
                            bias[tile * 4 + c]
                      : 0.f;
              mx = fmaxf(mx, fabsf(v[vi + c]));
            }
          }
        }
      }
    }
  }

  if constexpr (ROTATION != 0) {
#pragma unroll
    for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
#pragma unroll
      for (int j = 0; j < 2 * NL; ++j) {
        if constexpr (ROTATION == 128)
          convrot128(&v[(tile * 2 * NL + j) * 4]);
        else if constexpr (ROTATION == 129)
          convrot128_plain(&v[(tile * 2 * NL + j) * 4]);
        else if constexpr (ROTATION == 64)
          convrot64(&v[(tile * 2 * NL + j) * 4]);
        else
          convrot4(&v[(tile * 2 * NL + j) * 4]);
      }
    }
    mx = 0.f;
#pragma unroll
    for (int j = 0; j < CHANNEL_TILES * 2 * NL * 4; ++j)
      mx = fmaxf(mx, fabsf(v[j]));
  }

  mx = warp_reduce_fmax(mx);
  const float sc = mx / 127.f + 1e-7f;
  const float inv_sc = 1.f / sc;

  if (lane == 0)
    sc_buf[oblk * 4 + otld] = sc;

#pragma unroll
  for (int tile = 0; tile < CHANNEL_TILES; ++tile) {
    const int ch = tile * 128 + (lane << 2);
    const int tile_base = tile * 2 * NL * 4;
    if (ALIGNED4 || ch + 3 < C) {
#pragma unroll
      for (int j = 0; j < NL; ++j) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n = oblk * WARPK + j * 8 + otld * 2 + p;
          const int vi = tile_base + (j * 2 + p) * 4;
          if (n < L) {
            store4_i8(&out[(int64_t)n * C + ch],
                      quant_int8_rcp(v[vi], inv_sc),
                      quant_int8_rcp(v[vi + 1], inv_sc),
                      quant_int8_rcp(v[vi + 2], inv_sc),
                      quant_int8_rcp(v[vi + 3], inv_sc));
          }
        }
      }
    } else if (ch < C) {
#pragma unroll
      for (int j = 0; j < NL; ++j) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n = oblk * WARPK + j * 8 + otld * 2 + p;
          const int vi = tile_base + (j * 2 + p) * 4;
          if (n < L) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              if (ch + c < C)
                out[(int64_t)n * C + ch + c] =
                    quant_int8_rcp(v[vi + c], inv_sc);
            }
          }
        }
      }
    }
  }
}
#pragma nv_diag_default 1056

// ---------------------------------------------------------------------------
// Model-independent K stabilization detector
//
// Samples nine evenly spaced keys per (batch, head), selects the sampled key
// that minimizes residual energy, and enables centering only when that anchor
// reduces sampled energy without increasing sampled abs-max by more than
// 12.5%. The output is an absolute sequence index, or -1 when the original K
// range is preferable. No host synchronization is required.
// ---------------------------------------------------------------------------
constexpr int CENTER_DETECT_THREADS = 128;
constexpr int CENTER_SAMPLES = 9;
constexpr int CENTER_MAX_CHANNELS = 256;

template <typename T>
__global__ __launch_bounds__(CENTER_DETECT_THREADS) void detect_k_anchor(
    const T *__restrict__ k_in, int *__restrict__ anchor_indices, const int Lk,
    const int C, const int H_kv, const int64_t stride_b,
    const int64_t stride_h, const int64_t stride_n) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int64_t bh_offset =
      (int64_t)b * stride_b + (int64_t)h * stride_h;

  __shared__ float samples[CENTER_SAMPLES * CENTER_MAX_CHANNELS];
  __shared__ float warp_original_energy[4];
  __shared__ float warp_original_max[4];
  __shared__ float warp_candidate_distance[CENTER_SAMPLES][4];
  __shared__ float warp_best_energy[4];
  __shared__ float warp_best_max[4];
  __shared__ int selected_candidate;

  for (int index = tid; index < CENTER_SAMPLES * C;
       index += CENTER_DETECT_THREADS) {
    const int sample = index / C;
    const int channel = index - sample * C;
    const int row = sample * (Lk - 1) / (CENTER_SAMPLES - 1);
    samples[index] = static_cast<float>(
        __ldg(&k_in[bh_offset + (int64_t)row * stride_n + channel]));
  }
  __syncthreads();

  float original_energy = 0.f;
  float original_max = 0.f;
  float candidate_distance[CENTER_SAMPLES];
#pragma unroll
  for (int candidate = 0; candidate < CENTER_SAMPLES; ++candidate) {
    candidate_distance[candidate] = 0.f;
  }

  for (int channel = tid; channel < C; channel += CENTER_DETECT_THREADS) {
    float channel_sum = 0.f;
#pragma unroll
    for (int sample = 0; sample < CENTER_SAMPLES; ++sample) {
      const float value = samples[sample * C + channel];
      original_energy = fmaf(value, value, original_energy);
      original_max = fmaxf(original_max, fabsf(value));
      channel_sum += value;
    }
#pragma unroll
    for (int candidate = 0; candidate < CENTER_SAMPLES; ++candidate) {
      const float distance =
          CENTER_SAMPLES * samples[candidate * C + channel] - channel_sum;
      candidate_distance[candidate] =
          fmaf(distance, distance, candidate_distance[candidate]);
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    original_energy +=
        __shfl_down_sync(0xffffffffu, original_energy, offset);
    original_max = fmaxf(
        original_max, __shfl_down_sync(0xffffffffu, original_max, offset));
#pragma unroll
    for (int candidate = 0; candidate < CENTER_SAMPLES; ++candidate) {
      candidate_distance[candidate] += __shfl_down_sync(
          0xffffffffu, candidate_distance[candidate], offset);
    }
  }

  if (lane == 0) {
    warp_original_energy[warp] = original_energy;
    warp_original_max[warp] = original_max;
#pragma unroll
    for (int candidate = 0; candidate < CENTER_SAMPLES; ++candidate) {
      warp_candidate_distance[candidate][warp] =
          candidate_distance[candidate];
    }
  }
  __syncthreads();

  if (tid == 0) {
    int best_candidate = 0;
    float best_distance = 3.402823466e+38F;
#pragma unroll
    for (int candidate = 0; candidate < CENTER_SAMPLES; ++candidate) {
      float distance = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        distance += warp_candidate_distance[candidate][w];
      }
      if (distance < best_distance) {
        best_candidate = candidate;
        best_distance = distance;
      }
    }
    selected_candidate = best_candidate;
  }
  __syncthreads();

  float best_energy = 0.f;
  float best_max = 0.f;
  for (int channel = tid; channel < C; channel += CENTER_DETECT_THREADS) {
    const float anchor = samples[selected_candidate * C + channel];
#pragma unroll
    for (int sample = 0; sample < CENTER_SAMPLES; ++sample) {
      const float residual = samples[sample * C + channel] - anchor;
      best_energy = fmaf(residual, residual, best_energy);
      best_max = fmaxf(best_max, fabsf(residual));
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    best_energy += __shfl_down_sync(0xffffffffu, best_energy, offset);
    best_max = fmaxf(
        best_max, __shfl_down_sync(0xffffffffu, best_max, offset));
  }
  if (lane == 0) {
    warp_best_energy[warp] = best_energy;
    warp_best_max[warp] = best_max;
  }
  __syncthreads();

  if (tid == 0) {
    float total_original_energy = 0.f;
    float total_original_max = 0.f;
    float total_best_energy = 0.f;
    float total_best_max = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      total_original_energy += warp_original_energy[w];
      total_original_max =
          fmaxf(total_original_max, warp_original_max[w]);
      total_best_energy += warp_best_energy[w];
      total_best_max = fmaxf(total_best_max, warp_best_max[w]);
    }

    const bool improves_range =
        total_best_energy < total_original_energy &&
        total_best_max <= total_original_max * 1.125f;
    anchor_indices[b * H_kv + h] =
        improves_range
            ? selected_candidate * (Lk - 1) / (CENTER_SAMPLES - 1)
            : -1;
  }
}

// ---------------------------------------------------------------------------
// Standalone Q kernel
// ---------------------------------------------------------------------------
template <typename T, int NR, int BLKQ, int WARPQ, int CHANNEL_TILES,
          int ROTATION, bool ALIGNED4>
__global__ __launch_bounds__(128, 4) void quant_q_kernel(
    const T *__restrict__ q_in, int8_t *__restrict__ q_out,
    float *__restrict__ q_sb, const int Lq, const int C, const int H_q,
    const int q_sc_per_h, const int64_t stride_b, const int64_t stride_h,
    const int64_t stride_n) {
  const int oblk = blockIdx.x;
  const int h = blockIdx.y, b = blockIdx.z;
  const int64_t in_bh = (int64_t)b * stride_b + (int64_t)h * stride_h;
  const int64_t out_bh = ((int64_t)b * H_q + h) * Lq * C;
  const int64_t sbh = ((int64_t)b * H_q + h) * q_sc_per_h;
  process_q<T, NR, BLKQ, WARPQ, CHANNEL_TILES, ROTATION, ALIGNED4>(
      q_in + in_bh, q_out + out_bh, q_sb + sbh, oblk, Lq, C, stride_n);
}

// ---------------------------------------------------------------------------
// Standalone K kernel
// ---------------------------------------------------------------------------
template <typename T, int NL, int WARPK, int CHANNEL_TILES, int ROTATION,
          bool ALIGNED4>
__global__ __launch_bounds__(128, 4) void quant_k_kernel(
    const T *__restrict__ k_in, int8_t *__restrict__ k_out,
    float *__restrict__ k_sb, const int *__restrict__ anchor_indices,
    const int Lk, const int C,
    const int H_kv, const int k_sc_per_h, const int64_t stride_b,
    const int64_t stride_h, const int64_t stride_n) {
  const int oblk = blockIdx.x;
  const int h = blockIdx.y, b = blockIdx.z;
  const int64_t in_bh = (int64_t)b * stride_b + (int64_t)h * stride_h;
  const int64_t out_bh = ((int64_t)b * H_kv + h) * Lk * C;
  const int64_t sbh = ((int64_t)b * H_kv + h) * k_sc_per_h;
  const int anchor_index = __ldg(&anchor_indices[b * H_kv + h]);
  process_k<T, NL, WARPK, CHANNEL_TILES, ROTATION, ALIGNED4>(
      k_in + in_bh, k_out + out_bh, k_sb + sbh, oblk, Lk, C, anchor_index,
      stride_n);
}

// Generalized 8-warp-per-scale-group K quantizer (avoids register spills on wide
// head_dim=256 tiles by keeping only WARPK/32 rows per warp in registers).
template <typename T, int WARPK, int CHANNEL_TILES, int ROTATION>
__global__ __launch_bounds__(256) void quant_k_wide_kernel(
    const T *__restrict__ k_in, int8_t *__restrict__ k_out,
    float *__restrict__ k_sb, const int *__restrict__ anchor_indices,
    const int Lk, const int C, const int H_kv, const int k_sc_per_h,
    const int64_t stride_b, const int64_t stride_h, const int64_t stride_n) {
  const int bh = blockIdx.z * H_kv + blockIdx.y;
  const int tile = blockIdx.x / 4, group = blockIdx.x % 4;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  k_in += (int64_t)blockIdx.z * stride_b + (int64_t)blockIdx.y * stride_h;
  k_out += (int64_t)bh * Lk * C;
  const int anchor = __ldg(&anchor_indices[bh]);
  constexpr int ROWS = WARPK / 32;
  float values[CHANNEL_TILES][ROWS][4];
  float mx = 0.f;
#pragma unroll
  for (int ct = 0; ct < CHANNEL_TILES; ++ct) {
    const int channel = ct * 128 + (lane << 2);
    float bias[4] = {0.f, 0.f, 0.f, 0.f};
    if (anchor >= 0) {
      VectorLoader4<T>::load(k_in + (int64_t)anchor * stride_n + channel, bias);
    }
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
      const int i = j * 8 + warp;
      const int row = tile * WARPK + (i >> 1) * 8 + group * 2 + (i & 1);
      float *v = values[ct][j];
      if (row < Lk) {
        VectorLoader4<T>::load(k_in + (int64_t)row * stride_n + channel, v);
#pragma unroll
        for (int c = 0; c < 4; ++c) v[c] -= bias[c];
        if constexpr (ROTATION == 128) convrot128(v);
        else if constexpr (ROTATION == 129) convrot128_plain(v);
        else if constexpr (ROTATION == 64) convrot64(v);
        else convrot4(v);
#pragma unroll
        for (int c = 0; c < 4; ++c) mx = fmaxf(mx, fabsf(v[c]));
      }
    }
  }
  __shared__ float maxima[8];
  mx = warp_reduce_fmax(mx);
  if (lane == 0) maxima[warp] = mx;
  __syncthreads();
  mx = warp_reduce_fmax(maxima[lane & 7]);
  const float scale = mx / 127.f + 1e-7f;
  if (threadIdx.x == 0) {
    k_sb[(int64_t)bh * k_sc_per_h + blockIdx.x] = scale;
  }
  const float inv_scale = 1.f / scale;
#pragma unroll
  for (int j = 0; j < ROWS; ++j) {
    const int i = j * 8 + warp;
    const int row = tile * WARPK + (i >> 1) * 8 + group * 2 + (i & 1);
    if (row < Lk) {
#pragma unroll
      for (int ct = 0; ct < CHANNEL_TILES; ++ct) {
        const float *v = values[ct][j];
        store4_i8(k_out + (int64_t)row * C + ct * 128 + (lane << 2),
                  quant_int8_rcp(v[0], inv_scale),
                  quant_int8_rcp(v[1], inv_scale),
                  quant_int8_rcp(v[2], inv_scale),
                  quant_int8_rcp(v[3], inv_scale));
      }
    }
  }
}

// A scale covers two keys out of every eight in a tile. Share that group
// across eight warps so a Turing warp keeps only two or four rows in registers.
template <typename T, int D, int Tile>
__global__ void quant_k_turing(const T *in, int8_t *out, float *scales,
                               const int *anchors, int length, int heads,
                               int64_t sb, int64_t sh, int64_t sn) {
  const int bh = blockIdx.z * heads + blockIdx.y;
  const int tile = blockIdx.x / 4, group = blockIdx.x % 4;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  in += blockIdx.z * sb + blockIdx.y * sh;
  out += int64_t(bh) * length * D;
  const int anchor = anchors[bh];
  constexpr int rows = Tile / 32;
  float values[D / 128][rows][4];
  float mx = 0.f;
#pragma unroll
  for (int half = 0; half < D / 128; ++half) {
    const int channel = half * 128 + lane * 4;
    float bias[4] = {};
    if (anchor >= 0) VectorLoader4<T>::load(in + int64_t(anchor) * sn + channel, bias);
#pragma unroll
    for (int j = 0; j < rows; ++j) {
      const int i = j * 8 + warp;
      const int row = tile * Tile + (i / 2) * 8 + group * 2 + i % 2;
      float *v = values[half][j];
      if (row < length) {
        VectorLoader4<T>::load(in + int64_t(row) * sn + channel, v);
#pragma unroll
        for (int c = 0; c < 4; ++c) v[c] -= bias[c];
        if constexpr (D == 128) convrot128(v);
        else convrot128_plain(v);
#pragma unroll
        for (int c = 0; c < 4; ++c) mx = fmaxf(mx, fabsf(v[c]));
      }
    }
  }
  __shared__ float maxima[8];
  mx = warp_reduce_fmax(mx);
  if (lane == 0) maxima[warp] = mx;
  __syncthreads();
  mx = warp_reduce_fmax(maxima[lane % 8]);
  const float scale = mx / 127.f + 1e-7f;
  if (threadIdx.x == 0) scales[int64_t(bh) * gridDim.x + blockIdx.x] = scale;
  const float inv_scale = 1.f / scale;
#pragma unroll
  for (int j = 0; j < rows; ++j) {
    const int i = j * 8 + warp;
    const int row = tile * Tile + (i / 2) * 8 + group * 2 + i % 2;
    if (row < length) {
#pragma unroll
      for (int half = 0; half < D / 128; ++half) {
        const float *v = values[half][j];
        store4_i8(out + int64_t(row) * D + half * 128 + lane * 4,
                  quant_int8_rcp(v[0], inv_scale), quant_int8_rcp(v[1], inv_scale),
                  quant_int8_rcp(v[2], inv_scale), quant_int8_rcp(v[3], inv_scale));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Fused Q+K kernel – fallback for non-standard tile configs.
// blockIdx.x < q_oblk_count  →  Q path
// blockIdx.x >= q_oblk_count →  K path
// ---------------------------------------------------------------------------
template <typename T, int NR, int NL, int BLKQ, int WARPQ, int BLKK, int WARPK,
          int CHANNEL_TILES, int ROTATION, bool ALIGNED4>
__global__ __launch_bounds__(128, 3) void quant_qk_fused(
    const T *__restrict__ q_in, int8_t *__restrict__ q_out,
    float *__restrict__ q_sb, const T *__restrict__ k_in,
    int8_t *__restrict__ k_out, float *__restrict__ k_sb,
    const int *__restrict__ anchor_indices,
    const int Lq, const int Lk, const int C, const int q_oblk_count,
    const int H_q, const int H_kv, const int q_sc_per_h, const int k_sc_per_h,
    const int64_t q_stride_b, const int64_t q_stride_h,
    const int64_t q_stride_n, const int64_t k_stride_b,
    const int64_t k_stride_h, const int64_t k_stride_n) {
  const int h = blockIdx.y, b = blockIdx.z;

  if (blockIdx.x < (unsigned)q_oblk_count) {
    if (h >= H_q)
      return;
    const int64_t in_bh = (int64_t)b * q_stride_b + (int64_t)h * q_stride_h;
    const int64_t out_bh = ((int64_t)b * H_q + h) * Lq * C;
    const int64_t sbh = ((int64_t)b * H_q + h) * q_sc_per_h;
    process_q<T, NR, BLKQ, WARPQ, CHANNEL_TILES, ROTATION, ALIGNED4>(
        q_in + in_bh, q_out + out_bh, q_sb + sbh, blockIdx.x, Lq, C,
        q_stride_n);
  } else {
    if (h >= H_kv)
      return;
    const int64_t in_bh = (int64_t)b * k_stride_b + (int64_t)h * k_stride_h;
    const int64_t out_bh = ((int64_t)b * H_kv + h) * Lk * C;
    const int64_t sbh = ((int64_t)b * H_kv + h) * k_sc_per_h;
    const int anchor_index = __ldg(&anchor_indices[b * H_kv + h]);
    process_k<T, NL, WARPK, CHANNEL_TILES, ROTATION, ALIGNED4>(
        k_in + in_bh, k_out + out_bh, k_sb + sbh,
        (int)blockIdx.x - q_oblk_count, Lk, C, anchor_index, k_stride_n);
  }
}

} // namespace

extern "C" void launch_quant_qk_per_thread_int8(
    const void *q, void *q_int8, void *q_scale, const void *k, void *k_int8,
    void *k_scale, int B, int H_q, int Lq, int H_kv, int Lk, int C, int BLKQ,
    int WARPQ, int BLKK, int WARPK, int64_t q_stride_b, int64_t q_stride_h,
    int64_t q_stride_n, int64_t k_stride_b, int64_t k_stride_h,
    int64_t k_stride_n, int input_dtype_code, void *anchor_indices,
    cudaStream_t stream) {
  if (C != 64 && C != 128 && C != 256) {
    throw std::runtime_error(
        "quant_qk_per_thread_int8: padded head_dim must be 64, 128, or 256");
  }
  const int expected_warpq = C == 256 ? 16 : 32;
  if (BLKQ != 128 || WARPQ != expected_warpq ||
      (BLKK != 64 && BLKK != 128) || WARPK != BLKK ||
      (C == 64 && BLKK != 64)) {
    throw std::runtime_error(
        "quant_qk_per_thread_int8: unsupported block/warp configuration");
  }
  if (!anchor_indices) {
    throw std::runtime_error(
        "quant_qk_per_thread_int8: anchor_indices scratch is required");
  }
  // An extent of one is exempt: its index is always zero, so the stride never
  // reaches an address, and PyTorch rewrites such a stride to 1 on the way
  // through DLPack (ATen/DLConvertor.cpp, gh-83069) on 2.9 and older, which no
  // caller can prevent.
  const size_t element_size = input_dtype_code == 0 ? sizeof(float) : sizeof(half);
  const size_t vector_size = 4 * element_size;
  const auto stride_ok = [](int64_t stride, int extent) {
    return extent < 2 || (stride > 0 && stride % 4 == 0);
  };
  const auto is_vector_aligned = [vector_size, &stride_ok](const void *ptr, int64_t stride_b,
                                                            int64_t stride_h, int64_t stride_n,
                                                            int extent_b, int extent_h,
                                                            int extent_n) {
    return reinterpret_cast<uintptr_t>(ptr) % vector_size == 0 &&
           stride_ok(stride_b, extent_b) && stride_ok(stride_h, extent_h) &&
           stride_ok(stride_n, extent_n);
  };
  if (!is_vector_aligned(q, q_stride_b, q_stride_h, q_stride_n, B, H_q, Lq) ||
      !is_vector_aligned(k, k_stride_b, k_stride_h, k_stride_n, B, H_kv, Lk)) {
    throw std::runtime_error(
        "quant_qk_per_thread_int8: Q/K base pointers and B/H/N strides must preserve 4-element alignment");
  }

  const int q_oblk = (Lq + BLKQ - 1) / BLKQ * (BLKQ / WARPQ);
  const int k_oblk = (Lk + BLKK - 1) / BLKK * (BLKK / WARPK);
  const int q_sc_per_h = q_oblk * 8;
  const int k_sc_per_h = k_oblk * 4;
  auto *anchor_ptr = static_cast<int *>(anchor_indices);
  dim3 gd(H_kv, B);
  DISPATCH_FP_DTYPE(input_dtype_code, T, [&] {
    detect_k_anchor<T><<<gd, CENTER_DETECT_THREADS, 0, stream>>>(
        (const T *)k, anchor_ptr, Lk, C, H_kv, k_stride_b, k_stride_h,
        k_stride_n);
  });
  cudaError_t anchor_error = cudaGetLastError();
  if (anchor_error != cudaSuccess) {
    throw std::runtime_error(std::string("detect_k_anchor kernel launch failed: ") +
                             cudaGetErrorString(anchor_error));
  }

  const bool cache_keys = C == 128 && BLKK == 128 && Lq <= 4 && Lk >= 2048;
  const bool cross_keys = C == 256 && BLKK == 64 && Lq <= 256 && Lk >= 4096;
  if (cache_keys || cross_keys) {
    int device, major, minor;
    if (cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major == 7 &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess && minor == 5) {
      const dim3 gq(q_oblk, H_q, B), gk(k_oblk * 4, H_kv, B);
      DISPATCH_FP_DTYPE(input_dtype_code, T, [&] {
        if (cache_keys) {
          quant_q_kernel<T, 4, 128, 32, 1, 128, true><<<gq, 128, 0, stream>>>(
              static_cast<const T *>(q), static_cast<int8_t *>(q_int8), static_cast<float *>(q_scale),
              Lq, C, H_q, q_sc_per_h, q_stride_b, q_stride_h, q_stride_n);
          quant_k_turing<T, 128, 128><<<gk, 256, 0, stream>>>(
              static_cast<const T *>(k), static_cast<int8_t *>(k_int8), static_cast<float *>(k_scale),
              anchor_ptr, Lk, H_kv, k_stride_b, k_stride_h, k_stride_n);
        } else {
          quant_q_kernel<T, 2, 128, 16, 2, 129, true><<<gq, 128, 0, stream>>>(
              static_cast<const T *>(q), static_cast<int8_t *>(q_int8), static_cast<float *>(q_scale),
              Lq, C, H_q, q_sc_per_h, q_stride_b, q_stride_h, q_stride_n);
          quant_k_turing<T, 256, 64><<<gk, 256, 0, stream>>>(
              static_cast<const T *>(k), static_cast<int8_t *>(k_int8), static_cast<float *>(k_scale),
              anchor_ptr, Lk, H_kv, k_stride_b, k_stride_h, k_stride_n);
        }
      });
      const auto status = cudaGetLastError();
      if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
      return;
    }
  }

#define LAUNCH_SPLIT(T, NR, NL, BQ, WQ, BK, WK, CT, ROT, A4)                   \
  do {                                                                         \
    dim3 gq(q_oblk, H_q, B);                                                   \
    quant_q_kernel<T, NR, BQ, WQ, CT, ROT, A4>                                 \
        <<<gq, 128, 0, stream>>>((const T *)q, (int8_t *)q_int8,               \
                                 (float *)q_scale, Lq, C, H_q, q_sc_per_h,     \
                                 q_stride_b, q_stride_h, q_stride_n);           \
    cudaError_t q_error = cudaGetLastError();                                   \
    if (q_error != cudaSuccess)                                                 \
      throw std::runtime_error(std::string("quant_q kernel launch failed: ") + \
                               cudaGetErrorString(q_error));                    \
    dim3 gk(k_oblk * 4, H_kv, B);                                              \
    quant_k_wide_kernel<T, WK, CT, ROT>                                        \
        <<<gk, 256, 0, stream>>>(                                              \
        (const T *)k, (int8_t *)k_int8, (float *)k_scale, anchor_ptr, Lk, C,   \
        H_kv, k_sc_per_h, k_stride_b, k_stride_h, k_stride_n);                 \
    cudaError_t k_error = cudaGetLastError();                                   \
    if (k_error != cudaSuccess)                                                 \
      throw std::runtime_error(std::string("quant_k kernel launch failed: ") + \
                               cudaGetErrorString(k_error));                    \
  } while (0)

#define LAUNCH_FUSED(T, NR, NL, BQ, WQ, BK, WK, CT, ROT, A4)                   \
  do {                                                                         \
    const int H_max = H_q > H_kv ? H_q : H_kv;                                 \
    dim3 g(q_oblk + k_oblk, H_max, B);                                         \
    quant_qk_fused<T, NR, NL, BQ, WQ, BK, WK, CT, ROT, A4>                     \
        <<<g, 128, 0, stream>>>(                                                \
        (const T *)q, (int8_t *)q_int8, (float *)q_scale, (const T *)k,        \
        (int8_t *)k_int8, (float *)k_scale, anchor_ptr, Lq, Lk, C,             \
        q_oblk, H_q, H_kv, q_sc_per_h, k_sc_per_h, q_stride_b, q_stride_h,     \
        q_stride_n, k_stride_b, k_stride_h, k_stride_n);                       \
    cudaError_t qk_error = cudaGetLastError();                                  \
    if (qk_error != cudaSuccess)                                                \
      throw std::runtime_error(                                                 \
          std::string("quant_qk fused kernel launch failed: ") +              \
          cudaGetErrorString(qk_error));                                        \
  } while (0)

#define LAUNCH_C64(T, ROT)                                                      \
  LAUNCH_FUSED(T, 4, 8, 128, 32, 64, 64, 1, ROT, false)

#define LAUNCH_C128_CTA64(T, ROT)                                              \
  LAUNCH_FUSED(T, 4, 8, 128, 32, 64, 64, 1, ROT, true)

#define LAUNCH_C128_CTA128(T, ROT)                                             \
  LAUNCH_FUSED(T, 4, 16, 128, 32, 128, 128, 1, ROT, true)

#define LAUNCH_C256_CTA64(T, ROT)                                              \
  LAUNCH_SPLIT(T, 2, 8, 128, 16, 64, 64, 2, ROT, true)

#define LAUNCH_C256_CTA128(T, ROT)                                             \
  LAUNCH_SPLIT(T, 2, 16, 128, 16, 128, 128, 2, ROT, true)

// Dispatch head dimension and CTA shape before rotation. The previous
// LAUNCH_SELECTED macro put runtime shape checks inside every rotation/dtype
// branch, which made NVCC instantiate all eight tile configurations at every
// call site even though only these five configurations can reach the kernel.
#define DISPATCH_C64(T, LAUNCHER)                                              \
  do {                                                                         \
    if (Lk <= 256) {                                                           \
      LAUNCHER(T, 4);                                                          \
    } else {                                                                   \
      LAUNCHER(T, 64);                                                         \
    }                                                                          \
  } while (0)

#define DISPATCH_C128(T, LAUNCHER)                                             \
  do {                                                                         \
    if (Lk <= 256) {                                                           \
      LAUNCHER(T, 4);                                                          \
    } else {                                                                   \
      LAUNCHER(T, 128);                                                        \
    }                                                                          \
  } while (0)

#define DISPATCH_C256(T, LAUNCHER)                                             \
  do {                                                                         \
    if (Lk <= 256) {                                                           \
      LAUNCHER(T, 4);                                                          \
    } else {                                                                   \
      LAUNCHER(T, 129);                                                        \
    }                                                                          \
  } while (0)

#define DO(T)                                                                  \
  do {                                                                         \
    if (C == 64) {                                                             \
      DISPATCH_C64(T, LAUNCH_C64);                                             \
    } else if (C == 128) {                                                     \
      if (BLKK == 128) {                                                       \
        DISPATCH_C128(T, LAUNCH_C128_CTA128);                                  \
      } else {                                                                 \
        DISPATCH_C128(T, LAUNCH_C128_CTA64);                                   \
      }                                                                        \
    } else if (BLKK == 128) {                                                  \
      DISPATCH_C256(T, LAUNCH_C256_CTA128);                                    \
    } else {                                                                   \
      DISPATCH_C256(T, LAUNCH_C256_CTA64);                                     \
    }                                                                          \
  } while (0)

  DISPATCH_FP_DTYPE(input_dtype_code, T, [&] { DO(T); });

#undef LAUNCH_SPLIT
#undef LAUNCH_FUSED
#undef LAUNCH_C64
#undef LAUNCH_C128_CTA64
#undef LAUNCH_C128_CTA128
#undef LAUNCH_C256_CTA64
#undef LAUNCH_C256_CTA128
#undef DISPATCH_C64
#undef DISPATCH_C128
#undef DISPATCH_C256
#undef DO
}

namespace {
// Fixed H128 rotations and no sequence-wide centering: a sealed page never changes.
__global__ void quant_k_decode_pages(
    const nv_bfloat16* k, int8_t* out, float* scales, const int64_t* position,
    int B, int H, int capacity, int pages, int page_size, bool initialize) {
  const int b = blockIdx.z / H, h = blockIdx.z % H;
  const int length = static_cast<int>(position[0]);
  const int page = initialize ? blockIdx.y : max(0, (length - 1) / page_size - 1) + blockIdx.y;
  if (page >= pages || page * page_size >= length) return;
  const int live = min(page_size, length - page * page_size);
  const int64_t dst = (static_cast<int64_t>(b) * pages + page) * H + h;
  const int source_row = initialize ? page * page_size : page * page_size % capacity;
  process_k<nv_bfloat16, 8, 64, 2, 129, true>(
      k + ((static_cast<int64_t>(b) * H + h) * capacity + source_row) * 256,
      out + dst * page_size * 256, scales + dst * (page_size / 64) * 4,
      blockIdx.x, live, 256, -1, 256);
}
}

extern "C" void launch_int8_decode_quant_q(
    const void* q, int8_t* out, float* scales, int B, int H, int rows, cudaStream_t stream) {
  quant_q_kernel<nv_bfloat16, 2, 128, 16, 2, 129, true><<<dim3(8, H, B), 128, 0, stream>>>(
      static_cast<const nv_bfloat16*>(q), out, scales, rows, 256, H, 64,
      static_cast<int64_t>(H) * rows * 256, static_cast<int64_t>(rows) * 256, 256);
}

extern "C" void launch_int8_decode_quant_k(
    const void* k, int8_t* out, float* scales, const int64_t* position,
    int B, int H, int capacity, int pages, int page_size, bool initialize, cudaStream_t stream) {
  quant_k_decode_pages<<<dim3(page_size / 64, initialize ? pages : 2, B * H), 128, 0, stream>>>(
      static_cast<const nv_bfloat16*>(k), out, scales, position, B, H, capacity, pages, page_size, initialize);
}
