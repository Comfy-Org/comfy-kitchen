// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

// Keep the vector grouping and reduction order of PyTorch's contiguous FP32
// RMSNorm. Read the FP16 rows directly and round only the final weighted value.
template <int Width>
__global__ void weighted_rms(const half* input, const float* weight, half* output,
                             int heads, int length, int head_stride, int row_stride, float eps) {
    constexpr int threads_per_row = Width == 128 ? 32 : 128;
    constexpr int vectors_per_thread = Width / (threads_per_row * 4);
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = Width == 128 ? blockIdx.x * 4 + warp : blockIdx.x;
    if (row >= heads * length)
        return;

    const int thread = Width == 128 ? lane : threadIdx.x;
    const int offset = (row / length) * head_stride + (row % length) * row_stride;
    const auto* src = reinterpret_cast<const uint2*>(input + offset);
    uint2 packed[vectors_per_thread];
    float sum = 0;
#pragma unroll
    for (int i = 0; i < vectors_per_thread; ++i) {
        packed[i] = src[thread + i * threads_per_row];
        const auto* values = reinterpret_cast<const half*>(&packed[i]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float value = __half2float(values[j]);
            sum = fmaf(value, value, sum);
        }
    }
    sum = warp_sum(sum);
    float inv_rms;
    if constexpr (Width == 128) {
        inv_rms = rsqrtf(__fadd_rn(__shfl_sync(0xffffffff, sum, 0) / 128.f, eps));
    } else {
        __shared__ float partial[4];
        if (lane == 0)
            partial[warp] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            const float total = (partial[0] + partial[2]) + (partial[1] + partial[3]);
            partial[0] = rsqrtf(__fadd_rn(__fdiv_rn(total, float(Width)), eps));
        }
        __syncthreads();
        inv_rms = partial[0];
    }

    auto* dest = reinterpret_cast<uint2*>(output + row * Width);
#pragma unroll
    for (int i = 0; i < vectors_per_thread; ++i) {
        const int vector = thread + i * threads_per_row;
        auto* values = reinterpret_cast<half*>(&packed[i]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float normalized = __fmul_rn(inv_rms, __half2float(values[j]));
            values[j] = __float2half_rn(__fmul_rn(weight[vector * 4 + j], normalized));
        }
        dest[vector] = packed[i];
    }
}
}  // namespace

extern "C" cudaError_t launch_fp32_rms_norm(const void* input, const float* weight, void* output,
                                            int heads, int length, int width, int head_stride,
                                            int row_stride, float eps, cudaStream_t stream) {
    const auto* x = static_cast<const half*>(input);
    auto* out = static_cast<half*>(output);
    if (width == 128)
        weighted_rms<128><<<(heads * length + 3) / 4, 128, 0, stream>>>(
            x, weight, out, heads, length, head_stride, row_stride, eps);
    else
        weighted_rms<6144><<<heads * length, 128, 0, stream>>>(
            x, weight, out, heads, length, head_stride, row_stride, eps);
    return cudaGetLastError();
}
