// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// MXFP8 block dequantization: e4m3 values, one E8M0 scale per 32 values in the cuBLAS swizzled
// layout.
//   out = float(e4m3) * e8m0_to_f32(block_scale)
// Same arithmetic as the eager backend (dequantize_mxfp8 and float_utils.e8m0_to_f32), so both
// round identically: a biased exponent of 0 decodes to 0 and every other byte to its fp32 bits.
#include <cstdint>
#include <stdexcept>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "../fp8_utils.h"

namespace comfy::hip_backend {

constexpr int kMxfp8Threads = 256;
constexpr int kMxfp8Vals = 8;  // per thread: 8 bytes in, one 16-byte bf16 store out

// cuBLAS swizzled scale layout (128 rows x 4 block-columns per base block).
__forceinline__ __device__ int64_t mxfp8_scale_offset(int64_t row, int64_t col,
                                                      int64_t col_length) {
    const int64_t cbg_cnt = (col_length + 3) / 4;
    return ((row / 128 * cbg_cnt + col / 4) * 32 + row % 32) * 16 + (row % 128) / 32 * 4 +
           col % 4;
}

__forceinline__ __device__ float e8m0_to_float(uint8_t e) {
    return __uint_as_float(e == 0 ? 0u : static_cast<uint32_t>(e) << 23);
}

template <typename T>
__forceinline__ __device__ T mxfp8_from_float(float v) {
    return static_cast<T>(v);
}

template <>
__forceinline__ __device__ __half mxfp8_from_float<__half>(float v) {
    // Materialize the fp32 product before narrowing. Otherwise clang can emit
    // v_fma_mix*_f16 with a +0 addend, which changes a -0 product to +0.
    asm("" : "+v"(v));
    return __float2half(v);
}

template <typename T>
struct alignas(sizeof(T) * kMxfp8Vals) Mxfp8Out {
    T v[kMxfp8Vals];
};

template <typename OutputType>
__global__ __launch_bounds__(kMxfp8Threads) void dequantize_mxfp8_kernel(
    const uint8_t* __restrict__ input,
    const uint8_t* __restrict__ block_scales,
    OutputType* __restrict__ output,
    int64_t num_cols,
    int64_t num_chunks) {

    const int64_t chunk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (chunk >= num_chunks) {
        return;
    }

    // 8 values never straddle a 32-value scale block.
    const int64_t first = chunk * kMxfp8Vals;
    const int64_t row = first / num_cols;
    const int64_t col = first % num_cols / 32;
    const float scale =
        e8m0_to_float(block_scales[mxfp8_scale_offset(row, col, num_cols / 32)]);

    const uint8_t* in = input + first;
    Mxfp8Out<OutputType> out;
#pragma unroll
    for (int i = 0; i < kMxfp8Vals; ++i) {
        // Byte loads: a contiguous view may start at any offset.
        out.v[i] = mxfp8_from_float<OutputType>(fp8_to_float(in[i]) * scale);
    }
    *reinterpret_cast<Mxfp8Out<OutputType>*>(output + first) = out;
}

}  // namespace comfy::hip_backend

extern "C" void launch_dequantize_mxfp8_kernel(
    const void* input,
    const void* block_scales,
    void* output,
    int64_t rows,
    int64_t columns,
    int dtype,
    hipStream_t stream) {

    using namespace comfy::hip_backend;

    if (rows == 0 || columns == 0) {
        return;  // a zero-block launch is hipErrorInvalidConfiguration
    }
    if (columns % 32 != 0) {
        throw std::runtime_error("num_cols must be divisible by 32 for MXFP8 block dequantization");
    }

    const int64_t chunks = rows * columns / kMxfp8Vals;
    const int blocks = static_cast<int>((chunks + kMxfp8Threads - 1) / kMxfp8Threads);

#define CK_MXFP8_LAUNCH(T)                                                          \
    dequantize_mxfp8_kernel<T><<<blocks, kMxfp8Threads, 0, stream>>>(               \
        static_cast<const uint8_t*>(input), static_cast<const uint8_t*>(block_scales), \
        static_cast<T*>(output), columns, chunks)

    if (dtype == 0) {
        CK_MXFP8_LAUNCH(float);
    } else if (dtype == 1) {
        CK_MXFP8_LAUNCH(__half);
    } else if (dtype == 2) {
        CK_MXFP8_LAUNCH(__bf16);
    } else {
        throw std::runtime_error("Unsupported output dtype for dequantize_mxfp8");
    }
#undef CK_MXFP8_LAUNCH
}
