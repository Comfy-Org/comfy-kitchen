// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GEMM epilogues. Each holds device pointers only and is passed to the tile
// kernel by value. init() runs once per thread before the writeback loop, so
// scalar scales are loaded once rather than per output element.
//
// The row_scale / col_scale / col_bias accessors and the six-argument
// operator() let the small-iGPU int8 writeback hoist its loads: the stores go
// through OutT*, so the compiler must assume aliasing and re-issue every load
// in the loop. The three-argument form keeps the mainline spelling for every
// other kernel.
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

    __forceinline__ __device__ float row_scale(int) const { return alpha; }
    __forceinline__ __device__ float col_scale(int) const { return 1.0f; }
    __forceinline__ __device__ float col_bias(int col) const {
        return bias ? load_scalar(bias, bias_code, col) : 0.0f;
    }

    __forceinline__ __device__ float operator()(int, int col, float acc) const {
        float v = acc * alpha;
        if (bias) v += load_scalar(bias, bias_code, col);
        return v;
    }

    __forceinline__ __device__ float operator()(int, int, float acc, float rs, float cs,
                                                float cb) const {
        float v = acc * rs * cs;
        if (bias) v += cb;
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

    __forceinline__ __device__ float row_scale(int row) const { return scale_a[row]; }
    __forceinline__ __device__ float col_scale(int col) const {
        return scale_b[col * scale_b_stride];
    }
    __forceinline__ __device__ float col_bias(int col) const {
        return bias ? load_scalar(bias, bias_code, col) : 0.0f;
    }

    __forceinline__ __device__ float operator()(int row, int col, float acc) const {
        float v = acc * scale_a[row] * scale_b[col * scale_b_stride];
        if (bias) v += load_scalar(bias, bias_code, col);
        return v;
    }

    // Not bit-identical to the three-argument form under -ffast-math: hoisting
    // changes which multiply clang pairs first. Both are at the output dtype's
    // rounding floor, and this form is used only on the small-iGPU device pass.
    __forceinline__ __device__ float operator()(int, int, float acc, float rs, float cs,
                                                float cb) const {
        float v = acc * rs * cs;
        if (bias) v += cb;
        return v;
    }
};

// Bias-free specialization for INT8 GEMM. It uses the
// same left-to-right scale expression as EpiRowwise without the runtime bias
// pointer/dtype branches in every unrolled output element.
struct EpiRowwiseNoBias {
    const float* scale_a;
    const float* scale_b;

    __forceinline__ __device__ void init() {}

    __forceinline__ __device__ float row_scale(int row) const { return scale_a[row]; }
    __forceinline__ __device__ float col_scale(int col) const { return scale_b[col]; }
    __forceinline__ __device__ float col_bias(int) const { return 0.0f; }

    __forceinline__ __device__ float operator()(int row, int col, float acc) const {
        return acc * scale_a[row] * scale_b[col];
    }

    __forceinline__ __device__ float operator()(int, int, float acc, float rs, float cs,
                                                float) const {
        return acc * rs * cs;
    }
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

    __forceinline__ __device__ float row_scale(int) const { return 1.0f; }
    __forceinline__ __device__ float col_scale(int col) const {
        return rscale ? to_float(rscale[col]) : 1.0f;
    }
    __forceinline__ __device__ float col_bias(int col) const {
        return bias ? to_float(bias[col]) : 0.0f;
    }

    __forceinline__ __device__ float operator()(int row, int col, float acc) const {
        float v = acc;
        if (bias) v += to_float(bias[col]);
        if (resid) {
            v = to_float(resid[static_cast<int64_t>(row) * resid_stride + col]) +
                (rscale ? to_float(rscale[col]) * v : v);
        }
        return v;
    }

    __forceinline__ __device__ float operator()(int row, int col, float acc, float rs, float cs,
                                                float cb) const {
        float v = acc * rs;
        if (bias) v += cb;
        if (resid) {
            v = to_float(resid[static_cast<int64_t>(row) * resid_stride + col]) +
                (rscale ? cs * v : v);
        }
        return v;
    }
};

using EpiFp16 = Epi16<__half>;

}  // namespace comfy::hip_backend
