// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// NVFP4 block dequantization: packed E2M1 (two values per byte), one e4m3 scale per 16 values in
// the cuBLAS swizzled layout, one fp32 global scale.
//   out = e2m1(nibble) * (float(block_scale) * global_scale)
// Same arithmetic and operand order as the CUDA backend (ops/quantize_nvfp4.cu), so both backends
// round identically. hi_first selects which nibble is the even-indexed element.
#include <cstdint>
#include <stdexcept>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "../fp8_utils.h"

namespace comfy::hip_backend {

constexpr int kNvfp4Threads = 256;
constexpr int kNvfp4Vals = 8;  // per thread: 4 packed bytes in, one 16-byte bf16 store out

// cuBLAS swizzled scale layout (128 rows x 4 block-columns per base block); the CUDA backend's
// scale_factor_swizzled_offset.
__forceinline__ __device__ int64_t nvfp4_scale_offset(int64_t row, int64_t col,
                                                      int64_t col_length) {
    const int64_t cbg_cnt = (col_length + 3) / 4;
    return ((row / 128 * cbg_cnt + col / 4) * 32 + row % 32) * 16 + (row % 128) / 32 * 4 +
           col % 4;
}

// E2M1 bit pattern -> fp32 bit pattern (exact): exponent 0 is the subnormal 0.5 * mantissa,
// otherwise 2^(exp-1) * (1 + mantissa / 2). RDNA2-4 have no FP4 convert instruction.
__forceinline__ __device__ float e2m1_to_float(uint32_t nibble) {
    const uint32_t exp = (nibble >> 1) & 3u;
    const uint32_t man = nibble & 1u;
    const uint32_t bits = (exp == 0u ? man * 0x3F000000u : ((exp + 126u) << 23) | (man << 22)) |
                          ((nibble & 8u) << 28);
    return __uint_as_float(bits);
}

template <typename T>
__forceinline__ __device__ T nvfp4_from_float(float v) {
    return static_cast<T>(v);
}

template <>
__forceinline__ __device__ __half nvfp4_from_float<__half>(float v) {
    // Materialize the fp32 product before narrowing. Otherwise clang can emit
    // v_fma_mix*_f16 with a +0 addend, which changes a -0 product to +0.
    asm("" : "+v"(v));
    return __float2half(v);
}

template <typename T>
struct alignas(sizeof(T) * kNvfp4Vals) Nvfp4Out {
    T v[kNvfp4Vals];
};

template <typename OutputType>
__global__ __launch_bounds__(kNvfp4Threads) void dequantize_nvfp4_kernel(
    const uint8_t* __restrict__ input,
    const float* __restrict__ global_scale,
    const uint8_t* __restrict__ block_scales,
    OutputType* __restrict__ output,
    int64_t num_cols,
    int64_t num_chunks,
    bool hi_first) {

    const int64_t chunk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (chunk >= num_chunks) {
        return;
    }

    // 8 values never straddle a 16-value scale block.
    const int64_t first = chunk * kNvfp4Vals;
    const int64_t blocks_per_row = num_cols / 16;
    const int64_t row = first / num_cols;
    const int64_t col = first % num_cols / 16;
    const float decode_scale =
        fp8_to_float(block_scales[nvfp4_scale_offset(row, col, blocks_per_row)]) * global_scale[0];

    const uint8_t* in = input + chunk * (kNvfp4Vals / 2);
    Nvfp4Out<OutputType> out;
#pragma unroll
    for (int b = 0; b < kNvfp4Vals / 2; ++b) {
        // Byte loads: a contiguous view may start at any offset.
        const uint32_t hi = in[b] >> 4;
        const uint32_t lo = in[b] & 0xFu;
        const float first_val = e2m1_to_float(hi_first ? hi : lo) * decode_scale;
        const float second_val = e2m1_to_float(hi_first ? lo : hi) * decode_scale;
        out.v[2 * b] = nvfp4_from_float<OutputType>(first_val);
        out.v[2 * b + 1] = nvfp4_from_float<OutputType>(second_val);
    }
    *reinterpret_cast<Nvfp4Out<OutputType>*>(output + first) = out;
}

}  // namespace comfy::hip_backend

extern "C" void launch_dequantize_nvfp4_kernel(
    const void* input,
    const void* global_scale,
    const void* block_scales,
    void* output,
    int64_t rows,
    int64_t columns,
    int dtype,
    bool hi_first,
    hipStream_t stream) {

    using namespace comfy::hip_backend;

    if (rows == 0 || columns == 0) {
        return;  // a zero-block launch is hipErrorInvalidConfiguration
    }
    if (rows % 16 != 0 || columns % 16 != 0) {
        throw std::runtime_error(
            "num_rows and num_cols must be divisible by 16 for FP4 block dequantization");
    }

    const int64_t chunks = rows * columns / kNvfp4Vals;
    const int blocks = static_cast<int>((chunks + kNvfp4Threads - 1) / kNvfp4Threads);

#define CK_NVFP4_LAUNCH(T)                                                                  \
    dequantize_nvfp4_kernel<T><<<blocks, kNvfp4Threads, 0, stream>>>(                       \
        static_cast<const uint8_t*>(input), static_cast<const float*>(global_scale),        \
        static_cast<const uint8_t*>(block_scales), static_cast<T*>(output), columns, chunks, \
        hi_first)

    if (dtype == 0) {
        CK_NVFP4_LAUNCH(float);
    } else if (dtype == 1) {
        CK_NVFP4_LAUNCH(__half);
    } else if (dtype == 2) {
        CK_NVFP4_LAUNCH(__bf16);
    } else {
        throw std::runtime_error("Unsupported output dtype for dequantize_nvfp4");
    }
#undef CK_NVFP4_LAUNCH
}
