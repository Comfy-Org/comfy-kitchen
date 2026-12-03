// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// INT8 quantization kernels for the WMMA int8 GEMM.
#include <stdexcept>

#include "../hadamard.h"

namespace comfy::hip_backend {

constexpr float kInt8Max = 127.0f;

inline bool use_convrot_transposed_bf16(int in_code, int M, int K, int group_size) {
    if (in_code != 2 || group_size != 256 || M < 1024 || K < 2560 || K > 16384) {
        return false;
    }

    // ROCm 10.1 model-shape sweep favors transposed from 1024 rows, including
    // the 1088/1115-row image workloads. Keep one row cut, not a width table.
    return use_nonduplicated_wmma_schedule() && convrot_512x2_supported(K);
}

template <int ACT, bool TILED_QOUT>
static void launch_convrot_quant_int8(
    const void* x, int in_code, int8_t* q, float* scales,
    int M, int K, int group_size, hipStream_t stream,
    void* spill_rotated, void* spill_partials) {
    if (use_convrot_transposed_bf16(in_code, M, K, group_size)) {
        launch_convrot_quant_transposed_bf16<ACT, TILED_QOUT>(
            x, q, scales, M, K, stream);
    } else {
        launch_convrot_quant<false, ACT, TILED_QOUT>(
            x, in_code, q, scales, M, K, group_size, stream,
            spill_rotated, spill_partials);
    }
}

__forceinline__ __device__ int8_t quant_round(float v, float inv) {
    // rintf is round-half-to-even, matching torch.round.
    int q = static_cast<int>(rintf(v * inv));
    q = q < -128 ? -128 : (q > 127 ? 127 : q);
    return static_cast<int8_t>(q);
}

// Vectorized single-pass rowwise INT8 quantizer for bf16/fp16 when K % 8 == 0 and
// K <= 8 * THREADS * VPT. Reads x once into registers via 16-byte loads, reduces
// absmax with wave shuffles (identical to the scalar LDS tree since fmaxf is
// associative), and writes 8 int8 values per 64-bit store.
template <typename T>
__forceinline__ __device__ float quant_to_float(T v);
template <>
__forceinline__ __device__ float quant_to_float<__half>(__half v) {
    return __half2float(v);
}
template <>
__forceinline__ __device__ float quant_to_float<__bf16>(__bf16 v) {
    return static_cast<float>(v);
}

template <typename T, bool TILED_QOUT, int THREADS, int VPT>
__global__ __launch_bounds__(THREADS) void quantize_int8_rowwise_vec_kernel(
    const T* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ scales, int K) {

    constexpr int kWarps = THREADS / 32;
    __shared__ float warp_max[kWarps];

    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int nvec = K / 8;
    const int64_t xbase = static_cast<int64_t>(row) * K;

    float v[VPT][8];
    float lmax = 0.0f;
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
        const int c = t + j * THREADS;
        if (c < nvec) {
            // memcpy, not a uint4 lvalue, so the access keeps to strict aliasing; the
            // launcher's alignment check keeps it a single 16-byte load.
            T e[8];
            __builtin_memcpy(e, __builtin_assume_aligned(x + xbase + c * 8, 16), sizeof(e));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[j][i] = quant_to_float<T>(e[i]);
                lmax = fmaxf(lmax, fabsf(v[j][i]));
            }
        }
    }

#pragma unroll
    for (int off = warpSize / 2; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, off));
    }
    const int wave = t / warpSize;
    if (t % warpSize == 0) warp_max[wave] = lmax;
    __syncthreads();
    float rowmax = 0.0f;
#pragma unroll
    for (int w = 0; w < THREADS / warpSize; ++w) {
        rowmax = fmaxf(rowmax, warp_max[w]);
    }

    const float scale = fmaxf(rowmax / kInt8Max, 1e-30f);
    if (t == 0) scales[row] = scale;
    const float inv = 1.0f / scale;

#pragma unroll
    for (int j = 0; j < VPT; ++j) {
        const int c = t + j * THREADS;
        if (c >= nvec) continue;
        int8_t out8[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out8[i] = quant_round(v[j][i], inv);
        }
        __builtin_memcpy(__builtin_assume_aligned(q + int8_quant_index<TILED_QOUT>(row, c * 8, K), 8),
                         out8, sizeof(out8));
    }
}

// One block per row: block-reduce the row absmax, then quantize the row.
template <bool TILED_QOUT>
__global__ __launch_bounds__(256) void quantize_int8_rowwise_kernel(
    const void* __restrict__ x, int in_code, int8_t* __restrict__ q,
    float* __restrict__ scales, int M, int K) {

    __shared__ float red[256];
    const int row = blockIdx.x;
    const int t = threadIdx.x;

    float lmax = 0.0f;
    for (int j = t; j < K; j += 256)
        lmax = fmaxf(lmax, fabsf(load_in(x, static_cast<int64_t>(row) * K + j, in_code)));

    red[t] = lmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) red[t] = fmaxf(red[t], red[t + s]);
        __syncthreads();
    }

    const float scale = fmaxf(red[0] / kInt8Max, 1e-30f);
    if (t == 0) scales[row] = scale;
    const float inv = 1.0f / scale;

    for (int j = t; j < K; j += 256) {
        const float v = load_in(x, static_cast<int64_t>(row) * K + j, in_code);
        q[int8_quant_index<TILED_QOUT>(row, j, K)] = quant_round(v, inv);
    }
}

__global__ void absmax_kernel(const void* __restrict__ x, int in_code,
                              unsigned int* __restrict__ out, int64_t numel) {
    __shared__ float red[256];
    const int t = threadIdx.x;

    float lmax = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + t; i < numel;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        lmax = fmaxf(lmax, fabsf(load_in(x, i, in_code)));

    red[t] = lmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) red[t] = fmaxf(red[t], red[t + s]);
        __syncthreads();
    }
    // Non-negative floats compare identically to their bit patterns as unsigned.
    if (t == 0) atomicMax(out, __float_as_uint(red[0]));
}

__global__ void scale_from_absmax_kernel(const unsigned int* __restrict__ absmax,
                                         float* __restrict__ scale) {
    if (threadIdx.x == 0) *scale = fmaxf(__uint_as_float(*absmax) / kInt8Max, 1e-30f);
}

__global__ void quantize_int8_tensorwise_kernel(
    const void* __restrict__ x, int in_code, int8_t* __restrict__ q,
    const float* __restrict__ scale, int64_t numel) {

    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    q[i] = quant_round(load_in(x, i, in_code), 1.0f / scale[0]);
}

template <typename T>
__forceinline__ __device__ void store_dequant(T* output, int64_t i, float value) {
    output[i] = static_cast<T>(value);
}

template <>
__forceinline__ __device__ void store_dequant<__half>(
    __half* output, int64_t i, float value) {
    output[i] = __float2half(value);
}

template <typename OutputT>
__global__ void dequantize_int8_simple_kernel(
    const int8_t* __restrict__ q, const float* __restrict__ scales,
    OutputT* __restrict__ output, int64_t numel, int64_t inner_dim,
    int scale_mode) {

    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t scale_idx = 0;
        if (scale_mode == 1) {
            scale_idx = i;
        } else if (scale_mode == 2) {
            scale_idx = i / inner_dim;
        }
        store_dequant(output, i, static_cast<float>(q[i]) * scales[scale_idx]);
    }
}

// One block per row, rotating up to 256 values at a time. Unlike the fused
// quantizer, this does not stage the whole row, so K is not limited by the
// device's per-block LDS capacity.
template <typename OutputT>
__global__ __launch_bounds__(256) void dequantize_int8_convrot_weight_kernel(
    const int8_t* __restrict__ q, const float* __restrict__ scales,
    OutputT* __restrict__ output, int K, int scale_size, int G) {

    const float h4[4][4] = {
        {1, 1, 1, -1},
        {1, 1, -1, 1},
        {1, -1, 1, 1},
        {-1, 1, 1, 1},
    };
    __shared__ float values[256];

    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int groups_per_pass = 256 / G;
    const int local_group = t / G;
    const int element = t % G;
    const int local_base = local_group * G;
    const int group_count = K / G;
    const float scale = scales[scale_size == 1 ? 0 : row];
    const float norm = rsqrtf(static_cast<float>(G));

    int stage_count = 0;
    while ((1 << (2 * stage_count)) < G) {
        ++stage_count;
    }

    for (int group_base = 0; group_base < group_count;
         group_base += groups_per_pass) {
        const int group = group_base + local_group;
        const bool active = group < group_count;
        const int64_t col = static_cast<int64_t>(group) * G + element;
        values[t] = active
            ? static_cast<float>(q[static_cast<int64_t>(row) * K + col]) * scale
            : 0.0f;
        __syncthreads();

        for (int stage = 0; stage < stage_count; ++stage) {
            const int stride = 1 << (2 * stage);
            const int digit = (element / stride) & 3;
            const int base = local_base + element - digit * stride;
            const float v0 = values[base];
            const float v1 = values[base + stride];
            const float v2 = values[base + 2 * stride];
            const float v3 = values[base + 3 * stride];
            const float transformed =
                h4[digit][0] * v0 + h4[digit][1] * v1 +
                h4[digit][2] * v2 + h4[digit][3] * v3;
            __syncthreads();
            values[t] = transformed;
            __syncthreads();
        }

        if (active) {
            store_dequant(
                output, static_cast<int64_t>(row) * K + col, values[t] * norm);
        }
        __syncthreads();
    }
}

}  // namespace comfy::hip_backend

namespace comfy::hip_backend {

template <int ACT, bool TILED_QOUT>
struct LaunchConvrotQuantGlobalManaged {
    const void* x;
    int in_dtype;
    int8_t* qout;
    float* scaleout;
    int M;
    int K;
    hipStream_t stream;
    void* spill_rotated;
    void* spill_partials;

    template <typename RowT>
    void operator()() const {
        launch_convrot_quant_global<RowT, ACT, TILED_QOUT>(
            x, in_dtype, qout, scaleout, M, K,
            static_cast<RowT*>(spill_rotated),
            static_cast<float*>(spill_partials), stream);
    }
};

template <int ACT, bool TILED_QOUT>
void launch_convrot_quant_global_managed(
    const void* x, int in_dtype, int8_t* qout, float* scaleout, int M, int K, hipStream_t stream,
    void* spill_rotated, void* spill_partials) {
    if (spill_rotated == nullptr || spill_partials == nullptr) {
        throw std::runtime_error("convrot global spill requires caller-provided workspace buffers");
    }

    dispatch_convrot_row_type(
        in_dtype,
        LaunchConvrotQuantGlobalManaged<ACT, TILED_QOUT>{
            x,
            in_dtype,
            qout,
            scaleout,
            M,
            K,
            stream,
            spill_rotated,
            spill_partials});
}

template void launch_convrot_quant_global_managed<kActNone>(
    const void*, int, int8_t*, float*, int, int, hipStream_t, void*, void*);
template void launch_convrot_quant_global_managed<kActGeluTanh>(
    const void*, int, int8_t*, float*, int, int, hipStream_t, void*, void*);
template void launch_convrot_quant_global_managed<kActSwiGLU>(
    const void*, int, int8_t*, float*, int, int, hipStream_t, void*, void*);
template void launch_convrot_quant_global_managed<kActSiTU>(
    const void*, int, int8_t*, float*, int, int, hipStream_t, void*, void*);
template void launch_convrot_quant_global_managed<kActNone, true>(
    const void*, int, int8_t*, float*, int, int, hipStream_t, void*, void*);
template void launch_convrot_quant_global_managed<kActGeluTanh, true>(
    const void*, int, int8_t*, float*, int, int, hipStream_t, void*, void*);
template void launch_convrot_quant_global_managed<kActSwiGLU, true>(
    const void*, int, int8_t*, float*, int, int, hipStream_t, void*, void*);
template void launch_convrot_quant_global_managed<kActSiTU, true>(
    const void*, int, int8_t*, float*, int, int, hipStream_t, void*, void*);

}  // namespace comfy::hip_backend

extern "C" void launch_quantize_int8_rowwise_kernel(
    const void* x, int in_code, void* q, void* scales, int M, int K,
    bool tiled_output, hipStream_t stream) {

    using namespace comfy::hip_backend;
    if (tiled_output && K % 128 != 0) {
        throw std::runtime_error("quantize_int8: tiled output requires K divisible by 128");
    }
    if (M == 0) {
        return;  // a zero-block launch is hipErrorInvalidConfiguration
    }

    const auto aligned = [](const void* p, uintptr_t a) {
        return reinterpret_cast<uintptr_t>(p) % a == 0;
    };
    if ((in_code == 1 || in_code == 2) && K > 0 && K % 8 == 0 && K <= 8192 &&
        aligned(x, 16) && aligned(q, 8)) {
#define CK_Q8_VEC(T, TILED, THR, VPT)                                                       \
    quantize_int8_rowwise_vec_kernel<T, TILED, THR, VPT><<<M, THR, 0, stream>>>(            \
        static_cast<const T*>(x), static_cast<int8_t*>(q), static_cast<float*>(scales), K)
#define CK_Q8_VEC_VPT(T, TILED)                                            \
    if (K <= 4096) {                                                       \
        const int vpt = (K / 8 + 127) / 128;                               \
        switch (vpt) {                                                     \
            case 1: CK_Q8_VEC(T, TILED, 128, 1); break;                    \
            case 2: CK_Q8_VEC(T, TILED, 128, 2); break;                    \
            case 3: CK_Q8_VEC(T, TILED, 128, 3); break;                    \
            default: CK_Q8_VEC(T, TILED, 128, 4); break;                   \
        }                                                                  \
    } else {                                                               \
        const int vpt = (K / 8 + 255) / 256;                               \
        if (vpt <= 3) {                                                    \
            CK_Q8_VEC(T, TILED, 256, 3);                                   \
        } else {                                                           \
            CK_Q8_VEC(T, TILED, 256, 4);                                   \
        }                                                                  \
    }
#define CK_Q8_VEC_TILED(T)             \
    if (tiled_output) {                \
        CK_Q8_VEC_VPT(T, true);        \
    } else {                           \
        CK_Q8_VEC_VPT(T, false);       \
    }
        if (in_code == 1) {
            CK_Q8_VEC_TILED(__half);
        } else {
            CK_Q8_VEC_TILED(__bf16);
        }
#undef CK_Q8_VEC_TILED
#undef CK_Q8_VEC_VPT
#undef CK_Q8_VEC
        return;
    }

    if (tiled_output) {
        quantize_int8_rowwise_kernel<true><<<M, 256, 0, stream>>>(
            x, in_code, static_cast<int8_t*>(q), static_cast<float*>(scales), M, K);
    } else {
        quantize_int8_rowwise_kernel<false><<<M, 256, 0, stream>>>(
            x, in_code, static_cast<int8_t*>(q), static_cast<float*>(scales), M, K);
    }
}

// Fused ConvRot rotation + rowwise int8 quantize. act_code: 0 none, 1 gelu tanh,
// 2 swiglu, 3 rms_norm (G=256 only, weight in the input dtype), 4 situ. K is the
// activated (written) width; swiglu and situ read a row twice as wide.
template <bool TILED_QOUT>
static void launch_quantize_int8_convrot(
    const void* x, int in_code, void* q, void* scales, void* spill_rotated, void* spill_partials,
    int M, int K, int group_size, int act_code, const void* act_weight, float act_eps,
    hipStream_t stream) {

    using namespace comfy::hip_backend;
    check_convrot_group_size(group_size);
    check_convrot_k(K, group_size, in_code, /*int8_quant=*/true);
    check_convrot_act(act_code);
    if (act_code == kActRmsNorm && group_size != 256) {
        throw std::runtime_error("convrot: rms_norm activation requires group_size 256");
    }
    if (TILED_QOUT && K % 128 != 0) {
        throw std::runtime_error("convrot: tiled output requires K divisible by 128");
    }
    if (M == 0) return;
    if (act_code == kActRmsNorm) {
        launch_convrot_quant_rms_norm<TILED_QOUT>(
            x, in_code, static_cast<int8_t*>(q), static_cast<float*>(scales),
            M, K, act_weight, act_eps, stream);
    } else if (act_code == kActGeluTanh) {
        launch_convrot_quant_int8<kActGeluTanh, TILED_QOUT>(
            x, in_code, static_cast<int8_t*>(q), static_cast<float*>(scales),
            M, K, group_size, stream, spill_rotated, spill_partials);
    } else if (act_code == kActSwiGLU) {
        launch_convrot_quant_int8<kActSwiGLU, TILED_QOUT>(
            x, in_code, static_cast<int8_t*>(q), static_cast<float*>(scales),
            M, K, group_size, stream, spill_rotated, spill_partials);
    } else if (act_code == kActSiTU) {
        launch_convrot_quant<false, kActSiTU, TILED_QOUT>(
            x, in_code, static_cast<int8_t*>(q), static_cast<float*>(scales),
            M, K, group_size, stream, spill_rotated, spill_partials);
    } else {
        launch_convrot_quant_int8<kActNone, TILED_QOUT>(
            x, in_code, static_cast<int8_t*>(q), static_cast<float*>(scales),
            M, K, group_size, stream, spill_rotated, spill_partials);
    }
}

extern "C" void launch_quantize_int8_convrot_kernel(
    const void* x, int in_code, void* q, void* scales, void* spill_rotated, void* spill_partials,
    int M, int K, int group_size, int act_code, const void* act_weight, float act_eps,
    bool tiled_output, hipStream_t stream) {
    if (tiled_output) {
        launch_quantize_int8_convrot<true>(
            x, in_code, q, scales, spill_rotated, spill_partials, M, K,
            group_size, act_code, act_weight, act_eps, stream);
    } else {
        launch_quantize_int8_convrot<false>(
            x, in_code, q, scales, spill_rotated, spill_partials, M, K,
            group_size, act_code, act_weight, act_eps, stream);
    }
}

// Fold exact batch-one BF16 scale modulation into the ConvRot producer.
extern "C" void launch_quantize_int8_convrot_modulated_kernel(
    const void* x, const void* modulation_scale, void* q, void* scales,
    int M, int K, int group_size, bool tiled_output, hipStream_t stream) {

    using namespace comfy::hip_backend;
    if (K <= 0 || group_size != 256 || !convrot_512x2_supported(K)) {
        throw std::runtime_error(
            "convrot modulated: requires positive K, group_size=256, and "
            "sufficient wave32/LDS capacity");
    }
    check_convrot_k(K, group_size, 2);
    if (M == 0) return;
    if (tiled_output) {
        launch_convrot_quant_512x2_bf16_modulated<true>(
            x, modulation_scale, static_cast<int8_t*>(q),
            static_cast<float*>(scales), M, K, stream);
    } else {
        launch_convrot_quant_512x2_bf16_modulated<false>(
            x, modulation_scale, static_cast<int8_t*>(q),
            static_cast<float*>(scales), M, K, stream);
    }
}

// Returns 1 when no fused-LDS block size fits an INT8 G=256 row of (M, K) on
// this device, so the generic global-spill path runs and the caller must
// allocate its workspace.
extern "C" int convrot_int8_needs_spill_host(int M, int K, int in_code) {
    using namespace comfy::hip_backend;
    return convrot_int8_needs_spill_buffers(M, K, in_code) ? 1 : 0;
}

// scratch is a 4-byte device buffer, pre-zeroed by the caller.
extern "C" void launch_quantize_int8_tensorwise_kernel(
    const void* x, int in_code, void* q, void* scale, void* scratch,
    int64_t numel, hipStream_t stream) {

    using namespace comfy::hip_backend;
    const int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    const int rblocks = blocks < 1024 ? blocks : 1024;

    // An empty input has no absmax and nothing to quantize, but the scale is still
    // an output, so only the zero-block launches are skipped. scratch is zeroed,
    // which the scale kernel clamps.
    if (numel > 0) {
        absmax_kernel<<<rblocks, threads, 0, stream>>>(
            x, in_code, static_cast<unsigned int*>(scratch), numel);
    }
    scale_from_absmax_kernel<<<1, 1, 0, stream>>>(
        static_cast<const unsigned int*>(scratch), static_cast<float*>(scale));
    if (numel > 0) {
        quantize_int8_tensorwise_kernel<<<blocks, threads, 0, stream>>>(
            x, in_code, static_cast<int8_t*>(q), static_cast<const float*>(scale), numel);
    }
}

extern "C" void launch_dequantize_int8_simple_kernel(
    const void* q, const void* scales, void* output, int64_t numel,
    int64_t inner_dim, int scale_mode, int output_dtype_code, hipStream_t stream) {

    using namespace comfy::hip_backend;
    if (numel == 0) {
        return;
    }
    if (inner_dim <= 0) {
        throw std::runtime_error("dequantize_int8_simple: inner_dim must be positive");
    }
    if (scale_mode < 0 || scale_mode > 2) {
        throw std::runtime_error("dequantize_int8_simple: invalid scale mode");
    }

    constexpr int threads = 256;
    const int64_t required_blocks = (numel + threads - 1) / threads;
    const int blocks = static_cast<int>(required_blocks < 4096 ? required_blocks : 4096);

#define CK_LAUNCH_DEQUANT_SIMPLE(OutputT)                                                \
    dequantize_int8_simple_kernel<OutputT><<<blocks, threads, 0, stream>>>(              \
        static_cast<const int8_t*>(q), static_cast<const float*>(scales),                \
        static_cast<OutputT*>(output), numel, inner_dim, scale_mode)

    if (output_dtype_code == 0) {
        CK_LAUNCH_DEQUANT_SIMPLE(float);
    } else if (output_dtype_code == 1) {
        CK_LAUNCH_DEQUANT_SIMPLE(__half);
    } else if (output_dtype_code == 2) {
        CK_LAUNCH_DEQUANT_SIMPLE(__bf16);
    } else {
        throw std::runtime_error("dequantize_int8_simple: unsupported output dtype code");
    }
#undef CK_LAUNCH_DEQUANT_SIMPLE
}

extern "C" void launch_dequantize_int8_convrot_weight_kernel(
    const void* q, const void* scales, void* output, int M, int K,
    int scale_size, int group_size, int output_dtype_code, hipStream_t stream) {

    using namespace comfy::hip_backend;
    check_convrot_group_size(group_size);
    if (K % group_size != 0) {
        throw std::runtime_error(
            "dequantize_int8_convrot_weight: K=" + std::to_string(K) +
            " is not divisible by group_size=" + std::to_string(group_size));
    }
    if (scale_size != 1 && scale_size != M) {
        throw std::runtime_error(
            "dequantize_int8_convrot_weight: scale must be scalar or per-row");
    }
    if (M == 0 || K == 0) {
        return;
    }

#define CK_LAUNCH_DEQUANT_CONVROT(OutputT)                                               \
    dequantize_int8_convrot_weight_kernel<OutputT><<<M, 256, 0, stream>>>(               \
        static_cast<const int8_t*>(q), static_cast<const float*>(scales),                \
        static_cast<OutputT*>(output), K, scale_size, group_size)

    if (output_dtype_code == 0) {
        CK_LAUNCH_DEQUANT_CONVROT(float);
    } else if (output_dtype_code == 1) {
        CK_LAUNCH_DEQUANT_CONVROT(__half);
    } else if (output_dtype_code == 2) {
        CK_LAUNCH_DEQUANT_CONVROT(__bf16);
    } else {
        throw std::runtime_error(
            "dequantize_int8_convrot_weight: unsupported output dtype code");
    }
#undef CK_LAUNCH_DEQUANT_CONVROT
}
