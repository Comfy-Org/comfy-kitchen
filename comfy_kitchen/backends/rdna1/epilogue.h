// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GEMM epilogues. Each holds device pointers only and is passed to the tile
// kernel by value. init() runs once per thread before the writeback loop, so
// scalar scales are loaded once rather than per output element.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace comfy::hip_backend {

// dtype codes match comfy_kitchen.backends.eager.quantization.DTYPE_TO_CODE
constexpr int kF32 = 0;
constexpr int kF16 = 1;
constexpr int kBF16 = 2;

__forceinline__ __device__ float load_scalar(const void* p, int code, int64_t i) {
    if (code == kF32) return static_cast<const float*>(p)[i];
    if (code == kF16) return __half2float(static_cast<const __half*>(p)[i]);
    return static_cast<float>(static_cast<const __bf16*>(p)[i]);
}

__forceinline__ __device__ void store_scalar(void* p, int code, int64_t i, float v) {
    if (code == kF32) {
        static_cast<float*>(p)[i] = v;
    } else if (code == kF16) {
        static_cast<__half*>(p)[i] = __float2half(v);
    } else {
        static_cast<__bf16*>(p)[i] = static_cast<__bf16>(v);
    }
}

// out = acc * (scale_a * scale_b) + bias[col]
struct EpiTensorwise {
    const float* scale_a;
    const float* scale_b;
    const void* bias;
    int bias_code;
    float alpha;

    __forceinline__ __device__ void init() { alpha = scale_a[0] * scale_b[0]; }

    __forceinline__ __device__ float operator()(int, int col, float acc) const {
        float v = acc * alpha;
        if (bias) v += load_scalar(bias, bias_code, col);
        return v;
    }
};

// out = acc * scale_a[row] * scale_b[col * scale_b_stride] + bias[col]
// scale_b_stride is 1 for a per-output-channel weight scale, 0 for a scalar.
struct EpiRowwise {
    const float* scale_a;
    const float* scale_b;
    int scale_b_stride;
    const void* bias;
    int bias_code;

    __forceinline__ __device__ void init() {}

    __forceinline__ __device__ float operator()(int row, int col, float acc) const {
        float v = acc * scale_a[row] * scale_b[col * scale_b_stride];
        if (bias) v += load_scalar(bias, bias_code, col);
        return v;
    }
};

// out = acc * row_scale[row] + bias[col]
struct EpiRowScale {
    const float* row_scale;
    const void* bias;
    int bias_code;

    __forceinline__ __device__ void init() {}

    __forceinline__ __device__ float operator()(int row, int col, float acc) const {
        const float v = acc * row_scale[row];
        return bias ? v + load_scalar(bias, bias_code, col) : v;
    }
};

// out = acc * row_scale[row] + bias[col] for a GEMM whose B carries per-stage block scales
// (block_scale [K / 32, N], see BLOCK SCALES in gemm_simt.h): a GGUF Q8_0 weight.
struct EpiRowScaleBlocks {
    const float* row_scale;
    const void* bias;
    int bias_code;
    const __half* block_scale;

    __forceinline__ __device__ void init() {}

    __forceinline__ __device__ float operator()(int row, int col, float acc) const {
        const float v = acc * row_scale[row];
        return bias ? v + load_scalar(bias, bias_code, col) : v;
    }
};

// EpiRowScaleBlocks for B = block_scale * codes - block_offset (both [K / 32, N]), with
// row_sum [K / 32, M] the A rows' sums over each 32 K elements: a GGUF Q4_K weight.
struct EpiRowScaleBlocksOffset : EpiRowScaleBlocks {
    const __half* block_offset;
    const float* row_sum;
};

__forceinline__ __device__ float to_float(__half v) { return __half2float(v); }
__forceinline__ __device__ float to_float(__bf16 v) { return static_cast<float>(v); }

// Unscaled fp16 or bf16 operands: out = acc + bias[col], or with resid set
// out = resid[row * resid_stride + col] + rscale[col] * (acc + bias[col]).
// resid_stride 0 broadcasts a single [N] residual row. All operands are T.
template <typename T>
struct Epi16 {
    const T* bias;
    const T* rscale;
    const T* resid;
    int resid_stride;

    __forceinline__ __device__ void init() {}

    __forceinline__ __device__ float operator()(int row, int col, float acc) const {
        float v = acc;
        if (bias) v += to_float(bias[col]);
        if (resid) {
            v = to_float(resid[static_cast<int64_t>(row) * resid_stride + col]) +
                (rscale ? to_float(rscale[col]) * v : v);
        }
        return v;
    }
};

using EpiFp16 = Epi16<__half>;

}  // namespace comfy::hip_backend
