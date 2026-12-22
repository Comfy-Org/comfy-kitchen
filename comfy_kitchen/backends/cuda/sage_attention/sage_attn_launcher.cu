// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. Derived from SageAttention
// (https://github.com/thu-ml/SageAttention) commit
// d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5. DLPack-compatible launcher for the
// Pure integer attention kernel: signed INT8 Q/K/V, unsigned INT8 softmax
// probabilities, INT32 tensor-core P*V accumulation, and FP32 online-softmax
// state. V scaling is fused. Unmasked launches can also return the base-2
// log-sum-exp of the kernel's effective (key-anchor-shifted) logits.

#include "qk_int_sv_i8_cuda.cuh"
#include <math_constants.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

extern "C" bool launch_turing_cross_int8(int8_t*, int8_t*, int8_t*, void*, float*, float*, const float*,
    int, int, int, int, int, int, float, const float*, const float*, int64_t, int64_t, cudaStream_t);

extern "C" bool launch_turing_dense_int8(const int8_t*,const int8_t*,const int8_t*,void*,
    const float*,const float*,const float*,int,int,int,int,int,int,int,int,float,const float*,int64_t,int64_t,cudaStream_t);

extern "C" bool launch_turing_short_int8(const int8_t*,const int8_t*,const int8_t*,void*,
    const float*,const float*,const float*,int,int,int,int,int,int,int,
    int64_t,int,int64_t,int64_t,int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t,
    float,int,cudaStream_t);

namespace {

template <int HEAD_DIM, int CTA_K, MaskMode mask_mode, typename DTypeOut,
          bool fuse_fp32_probabilities = true, int CTA_Q = 128,
          typename Offset = uint32_t, bool return_lse = false>
void launch_impl(float *lse, int8_t *q, int8_t *k, int8_t *v, DTypeOut *o, float *q_scale,
                 float *k_scale, float *v_scale, const void *mask,
                 int64_t mask_stride_b, int64_t mask_stride_h,
                 int64_t mask_stride_q, int64_t mask_stride_k,
                 int mask_dtype_code, int qo_len, int kv_len,
                 int num_qo_heads, int num_kv_groups, Offset stride_bz_q,
                 int stride_seq_q, Offset stride_h_q, Offset stride_bz_k,
                 int stride_seq_k, Offset stride_h_k, Offset stride_bz_v,
                 Offset stride_h_v, int stride_d_v, Offset stride_bz_o,
                 int stride_seq_o, Offset stride_h_o, float sm_scale,
                 int batch_size, cudaStream_t stream, const float *mask_tile_bias) {
  // Tiling constants — must match sage_attention.py and dlpack_bindings.cpp.
  // D>=128 otherwise needs too many live FP32 output accumulators per thread.
  // A 16-row warp tile halves that accumulator set.
  constexpr int WARP_Q = HEAD_DIM >= 128 ? 16 : 32;
  constexpr int WARP_K = CTA_K;

  size_t smem_max =
      std::max(static_cast<size_t>(CTA_Q * HEAD_DIM * sizeof(int8_t) +
                                   CTA_K * HEAD_DIM * sizeof(int8_t) +
                                   CTA_K * HEAD_DIM * sizeof(int8_t)),
               static_cast<size_t>(CTA_Q * HEAD_DIM * sizeof(half)));

  auto kernel = qk_int_sv_i8_attn_kernel<
      CTA_Q, CTA_K, WARP_Q, WARP_K, HEAD_DIM, DataType::kInt8,
      QuantGranularity::kPerThread, QuantGranularity::kPerThread, float, false,
      DTypeOut, ComputeUnit::kCudaCore, mask_mode, return_lse, true, false, false,
      fuse_fp32_probabilities, Offset>;

  cudaError_t error = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem_max));
  if (error != cudaSuccess) {
    throw std::runtime_error(
        "sage_attn failed to request " + std::to_string(smem_max) +
        " bytes of dynamic shared memory: " + cudaGetErrorString(error));
  }

  dim3 grid(div_ceil(qo_len, CTA_Q), num_qo_heads, batch_size);
  dim3 block(32, (CTA_Q / WARP_Q) * (CTA_K / WARP_K));

  kernel<<<grid, block, smem_max, stream>>>(
      q, k, v, o, lse, q_scale, k_scale, v_scale, nullptr, mask,
      mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k,
      mask_dtype_code, qo_len, kv_len, num_kv_groups, stride_bz_q,
      stride_seq_q, stride_h_q, stride_bz_k, stride_seq_k, stride_h_k,
      stride_bz_v, stride_h_v, stride_d_v, stride_bz_o, stride_seq_o,
      stride_h_o, sm_scale, mask_tile_bias);

  error = cudaGetLastError();
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string("sage_attn kernel launch failed: ") +
                             cudaGetErrorString(error));
  }
}

// Compute capability (major * 10 + minor), cached per device.
int current_device_sm() {
  static int cached[64] = {};
  int device = 0;
  cudaError_t error = cudaGetDevice(&device);
  const bool cacheable = error == cudaSuccess && device >= 0 && device < 64;
  if (cacheable && cached[device] != 0) return cached[device];
  int major = 0, minor = 0;
  if (error == cudaSuccess)
    error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  if (error == cudaSuccess)
    error = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("sage_attn device query failed: ") +
                             cudaGetErrorString(error));
  if (cacheable) cached[device] = major * 10 + minor;
  return major * 10 + minor;
}

// TU116/TU117 GeForce parts have no Tensor Cores. SM75 also covers the
// T4 and RTX cards, on which the fused MMA path has different tradeoffs.
bool is_gtx16() {
  int device;
  if (cudaGetDevice(&device) != cudaSuccess) return false;
  static thread_local int cached_device = -1;
  static thread_local bool cached_gtx16 = false;
  if (device != cached_device) {
    cudaDeviceProp properties;
    if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) return false;
    cached_gtx16 = properties.major == 7 && properties.minor == 5 &&
        std::string_view(properties.name).find("GTX 16") != std::string_view::npos;
    cached_device = device;
  }
  return cached_gtx16;
}

bool is_ampere(int sm) { return sm >= 80 && sm < 89; }

// Instantiate the LSE epilogue only for unmasked kernels, the only launches
// that accept an LSE buffer. Every other launch keeps its existing kernel.
template <int HEAD_DIM, int CTA_K, MaskMode mask_mode, typename DTypeOut,
          bool fuse_fp32_probabilities, int CTA_Q, typename Offset,
          typename... Args>
void launch_maybe_lse(float *lse, Args... args) {
  if constexpr (mask_mode == MaskMode::kNone) {
    if (lse != nullptr) {
      launch_impl<HEAD_DIM, CTA_K, mask_mode, DTypeOut, fuse_fp32_probabilities,
                  CTA_Q, Offset, true>(lse, args...);
      return;
    }
  }
  launch_impl<HEAD_DIM, CTA_K, mask_mode, DTypeOut, fuse_fp32_probabilities,
              CTA_Q, Offset, false>(nullptr, args...);
}

} // anonymous namespace

extern "C" bool launch_sage_attn_kernel(
    const void *q, const void *k, const void *v, void *o, const void *q_scale,
    const void *k_scale, const void *v_scale, const void *mask,
    int64_t mask_stride_b, int64_t mask_stride_h, int64_t mask_stride_q,
    int64_t mask_stride_k, int mask_dtype_code, int cta_k, int batch_size,
    int qo_len,
    int kv_len, int num_qo_heads, int num_kv_heads, int head_dim,
    int64_t stride_bz_q, int stride_seq_q, int64_t stride_h_q, int64_t stride_bz_k,
    int stride_seq_k, int64_t stride_h_k, int64_t stride_bz_v, int64_t stride_h_v,
    int stride_d_v, int64_t stride_bz_o, int stride_seq_o, int64_t stride_h_o,
    float sm_scale, int output_dtype_code, cudaStream_t stream,
    const float *mask_tile_bias, float *expanded_output, float *lse) {
  if (cta_k != 64 && cta_k != 128) {
    throw std::runtime_error("sage_attn: cta_k must be 64 or 128");
  }
  if (cta_k == 128 && (head_dim == 64 || (mask != nullptr && mask_tile_bias == nullptr))) {
    throw std::runtime_error(
        "sage_attn: cta_k 128 requires unmasked head_dim 128/256 or a prepared key mask");
  }
  // lse, when given, is a contiguous FP32 [batch, num_qo_heads, qo_len] buffer.
  if (lse != nullptr && (mask != nullptr || mask_tile_bias != nullptr)) {
    throw std::runtime_error("sage_attn: LSE output requires an unmasked launch");
  }
  // Only the per-head tile iterators require 32-bit offsets. Batch/head bases
  // can use 64-bit arithmetic, so the head count must not reduce this limit.
  if (static_cast<int64_t>(qo_len) * stride_seq_q > INT_MAX ||
      static_cast<int64_t>(kv_len) * stride_seq_k > INT_MAX ||
      static_cast<int64_t>(head_dim) * stride_d_v > INT_MAX ||
      static_cast<int64_t>(qo_len) * stride_seq_o > INT_MAX) {
    throw std::overflow_error(
        "sage_attn: within-head offsets exceed int32 range; reduce sequence length");
  }
  int num_kv_groups = num_qo_heads / num_kv_heads;
  // The existing kernel uses unsigned offsets. Keep it for the full uint32
  // range. Check the largest index products, not the total tensor size:
  // pointer additions are already 64-bit, but each index * stride can wrap.
  // A singleton dimension never uses its stride.
  const bool wide_offsets =
      static_cast<int64_t>(batch_size - 1) *
          std::max({stride_bz_q, stride_bz_k, stride_bz_v, stride_bz_o}) > UINT32_MAX ||
      static_cast<int64_t>(num_qo_heads - 1) * std::max(stride_h_q, stride_h_o) > UINT32_MAX ||
      static_cast<int64_t>(num_kv_heads - 1) * std::max(stride_h_k, stride_h_v) > UINT32_MAX;

  // Upstream kernel uses non-const pointers; cast away const from the
  // extern "C" boundary (kernel does not modify inputs).
  auto q_ = const_cast<int8_t *>(static_cast<const int8_t *>(q));
  auto k_ = const_cast<int8_t *>(static_cast<const int8_t *>(k));
  auto v_ = const_cast<int8_t *>(static_cast<const int8_t *>(v));
  auto qs_ = const_cast<float *>(static_cast<const float *>(q_scale));
  auto ks_ = const_cast<float *>(static_cast<const float *>(k_scale));
  auto vs_ = const_cast<float *>(static_cast<const float *>(v_scale));

#define LAUNCH_IMPL_Q(HD, CK, MM, DT, FUSE_FP32, CQ, OFFSET)                                     \
  launch_maybe_lse<HD, CK, MM, DT, FUSE_FP32, CQ, OFFSET>(                               \
                          lse, q_, k_, v_, static_cast<DT *>(o), qs_, ks_, vs_, \
                          mask, mask_stride_b, mask_stride_h, mask_stride_q,   \
                          mask_stride_k, mask_dtype_code, qo_len, kv_len,      \
                          num_qo_heads, num_kv_groups,                         \
                          stride_bz_q, stride_seq_q, stride_h_q, stride_bz_k,  \
                          stride_seq_k, stride_h_k, stride_bz_v, stride_h_v,   \
                          stride_d_v, stride_bz_o, stride_seq_o, stride_h_o,   \
                          sm_scale, batch_size, stream, mask_tile_bias)

// Keep the ordinary launch's argument packing and call path unchanged.
#define LAUNCH_Q(HD, CK, MM, DT, FUSE_FP32, CQ)                         \
  do {                                                               \
    if (wide_offsets) {                                              \
      LAUNCH_IMPL_Q(HD, CK, MM, DT, FUSE_FP32, CQ, uint64_t);           \
    } else {                                                         \
      LAUNCH_IMPL_Q(HD, CK, MM, DT, FUSE_FP32, CQ, uint32_t);           \
    }                                                                \
  } while (false)

#define LAUNCH(HD, CK, MM, DT, FUSE_FP32) \
  LAUNCH_Q(HD, CK, MM, DT, FUSE_FP32, 128)

#define LAUNCH_CTA(HD, MM, DT, FUSE_FP32)                                     \
  if constexpr (HD == 64) {                                                   \
    LAUNCH(HD, 64, MM, DT, FUSE_FP32);                                        \
  } else if (cta_k == 128) {                                                   \
    LAUNCH(HD, 128, MM, DT, FUSE_FP32);                                       \
  } else {                                                                     \
    LAUNCH(HD, 64, MM, DT, FUSE_FP32);                                        \
  }

#define DISPATCH_DTYPE(HD, MM)                                                 \
  if (output_dtype_code == 1) {                                                \
    if constexpr (MM == MaskMode::kNone) {                                    \
      if (kv_len <= 512 && cta_k == 64) {                                      \
        LAUNCH(HD, 64, MM, half, false);                                       \
      } else {                                                                 \
        LAUNCH_CTA(HD, MM, half, true);                                        \
      }                                                                        \
    } else {                                                                   \
      LAUNCH(HD, 64, MM, half, true);                                          \
    }                                                                          \
  } else {                                                                     \
    if constexpr (MM == MaskMode::kNone) {                                    \
      if (kv_len <= 512 && cta_k == 64) {                                      \
        LAUNCH(HD, 64, MM, nv_bfloat16, false);                                \
      } else {                                                                 \
        LAUNCH_CTA(HD, MM, nv_bfloat16, true);                                 \
      }                                                                        \
    } else {                                                                   \
      LAUNCH(HD, 64, MM, nv_bfloat16, true);                                   \
    }                                                                          \
  }

#define DISPATCH_MASK(HD)                                                      \
  if (mask != nullptr) {                                                       \
    if (mask_stride_q == 0) {                                                  \
      DISPATCH_DTYPE(HD, MaskMode::kCustomKey);                                \
    } else {                                                                   \
      DISPATCH_DTYPE(HD, MaskMode::kCustom);                                   \
    }                                                                          \
  } else {                                                                     \
    DISPATCH_DTYPE(HD, MaskMode::kNone);                                       \
  }

#define DISPATCH_PREPARED(HD, CK, CQ)                                          \
  if (output_dtype_code == 1) {                                                \
    LAUNCH_Q(HD, CK, MaskMode::kPreparedKey, half, true, CQ);                    \
  } else {                                                                     \
    LAUNCH_Q(HD, CK, MaskMode::kPreparedKey, nv_bfloat16, true, CQ);             \
  }

  // Bound temporary score storage to one head. The full-sequence small-head
  // route uses the contiguous layouts issued by both DLPack entry points.
  const bool dense_prefill = !mask && head_dim <= 128 && qo_len >= 256 && qo_len <= 4096 &&
      qo_len % 32 == 0 && (kv_len == 512 || kv_len == 1024 || kv_len == 2048 || kv_len == 4096);
  const bool long_cross = head_dim == 256 && qo_len >= 64 && qo_len <= 256 &&
      kv_len >= 4096 && kv_len <= 32768 && (!mask || mask_tile_bias);
  // Split and dense specializations write only O. LSE needs the online softmax epilogue.
  const int cross_sm = !lse && (dense_prefill || long_cross) ? current_device_sm() : 0;
  const bool split_cross_sm80 = cross_sm == 80 && long_cross &&
      int64_t(batch_size) * num_qo_heads <= 16 && cta_k == 64;
  if ((cross_sm == 75 || split_cross_sm80) &&
      stride_seq_q == head_dim && stride_seq_k == head_dim && stride_seq_o == head_dim &&
      stride_d_v == int64_t(div_ceil(kv_len, cta_k)) * cta_k &&
      stride_h_q == int64_t(qo_len) * head_dim && stride_h_o == stride_h_q &&
      stride_h_k == int64_t(kv_len) * head_dim && stride_h_v == int64_t(stride_d_v) * head_dim &&
      stride_bz_q == num_qo_heads * stride_h_q && stride_bz_o == stride_bz_q &&
      stride_bz_k == num_kv_heads * stride_h_k && stride_bz_v == num_kv_heads * stride_h_v) {
    const bool gtx16 = cross_sm == 75 && is_gtx16();
    if (!gtx16 && long_cross && cta_k == 64 && launch_turing_cross_int8(
        q_, k_, v_, expanded_output ? static_cast<void*>(expanded_output) : o, qs_, ks_, vs_, batch_size,
        num_qo_heads, num_kv_heads, qo_len, kv_len, expanded_output ? 0 : output_dtype_code, sm_scale,
        static_cast<const float*>(mask), mask_tile_bias, mask_stride_b, mask_stride_h, stream))
      return expanded_output != nullptr;
    if (gtx16 && launch_turing_dense_int8(q_, k_, v_, expanded_output ? static_cast<void*>(expanded_output) : o, qs_, ks_, vs_, batch_size, num_qo_heads,
        num_kv_heads, qo_len, kv_len, head_dim, cta_k, expanded_output ? 0 : output_dtype_code, sm_scale,
        static_cast<const float*>(mask), mask_stride_b, mask_stride_h, stream)) return expanded_output != nullptr;
  }

  // A few query rows cannot populate a full set of MMA CTAs on T4. Split
  // the measured D128 cache lengths across CTAs and merge their softmaxes.
  const bool tensor_core_decode = head_dim == 128 && kv_len <= 8192 &&
      kv_len >= (output_dtype_code == 1 ? 1024 : 2048);
  const bool short_self = head_dim == 64 && kv_len == 128 && qo_len >= 8 && qo_len <= 128;
  const bool cache_decode = qo_len <= 4 && kv_len >= 128 && num_qo_heads <= 65535 / qo_len;
  const int short_sm = !lse && !mask && (short_self || cache_decode) ? current_device_sm() : 0;
  const bool turing_short = short_sm == 75 &&
      ((short_self && num_qo_heads <= 65535 && is_gtx16()) ||
       (cache_decode && (is_gtx16() || tensor_core_decode)));
  // Splitting a long D128 cache pays for its extra launch on SM80 when only
  // one or two query rows are available per head.
  const bool sm80_decode = short_sm == 80 && head_dim == 128 && qo_len <= 2 &&
      kv_len >= 6144 && kv_len <= 8192 && num_kv_heads >= 4 &&
      int64_t(batch_size) * num_qo_heads <= 32;
  if ((turing_short || sm80_decode) &&
      launch_turing_short_int8(q_, k_, v_, expanded_output ? static_cast<void*>(expanded_output) : o, qs_, ks_, vs_, batch_size, qo_len, kv_len,
        num_qo_heads, num_kv_heads, head_dim, cta_k, stride_bz_q, stride_seq_q, stride_h_q,
        stride_bz_k, stride_seq_k, stride_h_k, stride_bz_v, stride_h_v, stride_d_v,
        stride_bz_o, stride_seq_o, stride_h_o, sm_scale, expanded_output ? 0 : output_dtype_code, stream)) {
    return expanded_output != nullptr;
  }

  // A short query against a long cache leaves few CTAs at 128 rows each.
  // D256 on Turing uses 64-key tiles to fit its shared-memory ceiling.
  if (head_dim == 256 && cta_k == 64 && qo_len <= 256 && kv_len >= 4096 &&
      (!mask || mask_tile_bias) && current_device_sm() == 75) {
    if (mask_tile_bias) {
      DISPATCH_PREPARED(256, 64, 32);
    } else if (output_dtype_code == 1) {
      LAUNCH_Q(256, 64, MaskMode::kNone, half, true, 32);
    } else {
      LAUNCH_Q(256, 64, MaskMode::kNone, nv_bfloat16, true, 32);
    }
    return false;
  }

  // Ampere: 64-row tiles fit two CTAs per SM, 2-4% faster on a 3080 up to 38k keys. Longer
  // sequences lose: each CTA re-reads K/V, which costs power (6-22% slower on a 300 W A6000).
  if (mask == nullptr && head_dim == 128 && cta_k == 128 && kv_len <= 40960 &&
      is_ampere(current_device_sm())) {
    if (output_dtype_code == 1) {
      LAUNCH_Q(128, 128, MaskMode::kNone, half, true, 64);
    } else {
      LAUNCH_Q(128, 128, MaskMode::kNone, nv_bfloat16, true, 64);
    }
    return false;
  }

  // Keep smaller unmasked query tiles limited to Blackwell image shapes.
  // Ada retains 128-query tiles: warmed ComfyUI workloads regress with the
  // smaller tiles under stock-clock thermal throttling.
  if (mask == nullptr && head_dim == 128 && cta_k == 128 &&
      qo_len >= 4096 && qo_len <= 4608 && kv_len >= 4096 && kv_len <= 4608 &&
      num_qo_heads <= 32) {
    int device = 0, major = 0, multiprocessors = 0;
    cudaError_t error = cudaGetDevice(&device);
    if (error == cudaSuccess)
      error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (error == cudaSuccess && major == 12 && num_qo_heads >= 30)
      error = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
    if (error != cudaSuccess)
      throw std::runtime_error(std::string("sage_attn device query failed: ") +
                               cudaGetErrorString(error));
    if (major == 12) {
      bool smaller_tile = true;
      if (num_qo_heads >= 30) {
        // At 30-32 heads, use smaller tiles only when they save an SM-sized
        // round of query work. Ming's 4422 queries otherwise lose to 128-row
        // tiles, while Qwen's 4096/4608-query shapes retain the smaller tile.
        // Keep the existing selection for smaller head counts.
        const int64_t batch_heads = static_cast<int64_t>(batch_size) * num_qo_heads;
        const int64_t blocks_64 = batch_heads * div_ceil(qo_len, 64);
        const int64_t blocks_128 = batch_heads * div_ceil(qo_len, 128);
        const int64_t rounds_64 = (blocks_64 + multiprocessors - 1) / multiprocessors;
        const int64_t rounds_128 = (blocks_128 + multiprocessors - 1) / multiprocessors;
        smaller_tile = rounds_64 < 2 * rounds_128;
      }
      if (smaller_tile) {
        if (output_dtype_code == 1) {
          LAUNCH_Q(128, 128, MaskMode::kNone, half, true, 64);
        } else {
          LAUNCH_Q(128, 128, MaskMode::kNone, nv_bfloat16, true, 64);
        }
        return false;
      }
    }
  }

  if (mask_tile_bias != nullptr) {
    if (head_dim != 256 && head_dim != cta_k) {
      throw std::runtime_error("sage_attn: incompatible head dimension or tile size for prepared mask");
    }
    if (head_dim == 64) {
      DISPATCH_PREPARED(64, 64, 128);
      return false;
    }
    if (head_dim == 256) {
      if (cta_k == 64) {
        DISPATCH_PREPARED(256, 64, 128);
      } else {
        DISPATCH_PREPARED(256, 128, 128);
      }
      return false;
    }
    // Q scales retain their original 128-row groups for either query tile.
    const int sm = current_device_sm();
    const bool smaller_ada_tile = sm == 89 &&
        qo_len >= 4096 && qo_len <= 16896 && kv_len >= 4096 && kv_len <= 16896;
    // Ampere: 7-9% faster with a key mask, at any length
    if (sm >= 100 || smaller_ada_tile || is_ampere(sm)) {
      DISPATCH_PREPARED(128, 128, 64);
    } else {
      DISPATCH_PREPARED(128, 128, 128);
    }
    return false;
  }

  if (head_dim == 64) {
    DISPATCH_MASK(64);
  } else if (head_dim == 128) {
    DISPATCH_MASK(128);
  } else if (head_dim == 256) {
    DISPATCH_MASK(256);
  } else {
    throw std::runtime_error("sage_attn: unsupported head_dim " +
                             std::to_string(head_dim));
  }

#undef LAUNCH
#undef LAUNCH_Q
#undef LAUNCH_IMPL_Q
#undef LAUNCH_CTA
#undef DISPATCH_DTYPE
#undef DISPATCH_MASK
#undef DISPATCH_PREPARED
  return false;
}

namespace {

// Normalize and classify each key-mask tile once, instead of repeating dtype
// conversion and validity checks for every query and query head. The packed
// row contains padded FP32 biases followed by one constant-bias value per tile;
// NaN marks a varying tile. All non-finite input values retain the existing
// masking semantics and become -inf.
template <typename T>
__global__ void prepare_key_mask_kernel(
    const T *mask, float *packed, int length, int tiles,
    int64_t stride_b, int64_t stride_h, int64_t stride_k, int heads) {
  constexpr int tile_size = 128;
  const int key = blockIdx.x * tile_size + threadIdx.x;
  const int width = ((tiles * (tile_size + 1) + 3) / 4) * 4;
  const int64_t output_row = (static_cast<int64_t>(blockIdx.z) * heads + blockIdx.y) * width;
  float bias = -CUDART_INF_F;
  if (key < length) {
    const int64_t offset = blockIdx.z * stride_b + blockIdx.y * stride_h + key * stride_k;
    if constexpr (std::is_same_v<T, uint8_t>) {
      bias = mask[offset] ? 0.0f : -CUDART_INF_F;
    } else {
      bias = static_cast<float>(mask[offset]);
      if (!isfinite(bias)) bias = -CUDART_INF_F;
    }
  }
  packed[output_row + key] = bias;
  float low = bias;
  float high = bias;
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    low = fminf(low, __shfl_down_sync(0xffffffff, low, delta));
    high = fmaxf(high, __shfl_down_sync(0xffffffff, high, delta));
  }
  __shared__ float lows[4], highs[4];
  if (threadIdx.x % 32 == 0) {
    lows[threadIdx.x / 32] = low;
    highs[threadIdx.x / 32] = high;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int warp = 1; warp < 4; ++warp) {
      low = fminf(low, lows[warp]);
      high = fmaxf(high, highs[warp]);
    }
    packed[output_row + tiles * tile_size + blockIdx.x] =
        low == high ? high : CUDART_NAN_F;
  }
}

} // namespace

extern "C" void launch_sage_prepare_key_mask(
    const void *mask, float *packed, int batch, int heads, int length,
    int64_t stride_b, int64_t stride_h, int64_t stride_k,
    int dtype_code, cudaStream_t stream) {
  const int tiles = div_ceil(length, 128);
  const dim3 grid(tiles, heads, batch);
#define PREPARE_MASK(T) \
  prepare_key_mask_kernel<T><<<grid, 128, 0, stream>>>( \
      static_cast<const T *>(mask), packed, length, tiles, \
      stride_b, stride_h, stride_k, heads)
  switch (dtype_code) {
  case 0: PREPARE_MASK(float); break;
  case 1: PREPARE_MASK(half); break;
  case 2: PREPARE_MASK(nv_bfloat16); break;
  case 3: PREPARE_MASK(uint8_t); break;
  default: throw std::runtime_error("sage_prepare_key_mask: unsupported dtype");
  }
#undef PREPARE_MASK
  const cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string("sage_prepare_key_mask launch failed: ") +
                             cudaGetErrorString(error));
  }
}
