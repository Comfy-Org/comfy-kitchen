// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// FP16/BF16 GEMM on WMMA (v_wmma_f32_16x16x16_f16 / _bf16), gfx11 and gfx12. See mma.h.
//   D[M, N] = A[M, K] @ B[N, K]^T + bias, or resid + rscale * (that) fused.
// The accumulators are fp32, so this is at least as accurate as the fp16-accumulate
// contract fp16_linear promises. Returns false for shapes the caller must serve.
#include "../epilogue.h"
#include "../gemm_wmma.h"
#include "../launchers.h"

namespace comfy::hip_backend {

template <typename T>
__forceinline__ __device__ float gemv_to_float(T v) {
    return static_cast<float>(v);
}
template <>
__forceinline__ __device__ float gemv_to_float<__half>(__half v) {
    return __half2float(v);
}

// Small-M path: one wave per output column, the K reduction inside the wave.
//
// The WMMA path stages a 128-row tile for a single row. The weight traffic is
// the same -- one pass over the weight either way -- but the stager's loop
// runs over 128 rows to drop 127 of them, and the tile's shape is a poor fit
// for one row. The GEMV reaches the int8 GEMV's rate at the small and middle
// sizes.
//
// Eight elements per lane is four 16-byte loads' worth of reduction; the
// conversions and the multiplies are 24 instructions per 16 bytes, so the kernel
// stays bandwidth-bound.
template <typename T, typename OutT>
__global__ __launch_bounds__(256) void gemv_fp16_kernel(
    const T* __restrict__ A, const T* __restrict__ B, OutT* __restrict__ C,
    int M, int N, int K, int ldc, EpiFp16 epi) {

    const int col = blockIdx.x * blockDim.y + threadIdx.y;
    const int row = blockIdx.y;
    if (col >= N || row >= M) return;

    const T* a = A + static_cast<int64_t>(row) * K;
    const T* b = B + static_cast<int64_t>(col) * K;

    float sum = 0.0f;
    for (int k = threadIdx.x * 8; k < K; k += kWave * 8) {
        const uint4 av = *reinterpret_cast<const uint4*>(a + k);
        const uint4 bv = *reinterpret_cast<const uint4*>(b + k);
        const T* ah = reinterpret_cast<const T*>(&av);
        const T* bh = reinterpret_cast<const T*>(&bv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum += gemv_to_float<T>(ah[i]) * gemv_to_float<T>(bh[i]);
        }
    }
    sum = wave_reduce_sum(sum);

    if (threadIdx.x == 0) {
        epi.init();
        C[static_cast<int64_t>(row) * ldc + col] = static_cast<OutT>(
            epi(row, col, sum, epi.row_scale(row), epi.col_scale(col), epi.col_bias(col)));
    }
}

// Both launchers share the shape envelope. Every device but the small iGPU
// keeps upstream's: the vendor GEMM is preferred for shallow K and M > 8192
// (CUDA's envelope; below the deep-K boundary where CUDA moves to stream-K, and
// past M=8192 the vendor GEMM wins). On the small iGPU the vendor fp16 GEMM is
// far slower than WMMA, so those shapes are served by WMMA instead.
inline bool fp16_shape_served(int M, int N, int K) {
    if (K % 8 != 0 || N % 8 != 0) return false;
    if (comfy_is_gfx10()) {
        // RDNA2 has no matrix cores and no bf16 dot, so torch serves every
        // fp16/bf16 GEMM here. _C.fp16_gemm declines rather than launch a WMMA
        // tile that would trap, and it is slower than torch even if it did run.
        return false;
    }
    if (comfy_small_igpu()) return true;
    if (K <= 4096 || M > 8192) return false;
    return true;
}

// Whether the one-row GEMV beats the WMMA path for an output of N columns.
//
// The GEMV reads the weight once, like the WMMA path, but it does the products
// in the vector unit rather than the matrix pipe, and it has no 128-row tile to
// stage. Which of those matters depends on how much weight there is to read:
// below the crossover the WMMA path's matrix pipe is worth more than the GEMV's
// simpler staging, above it the weight traffic is the whole cost and the GEMV
// reaches the roofline where the WMMA path does not.
//
// The lm_head of a ConvRot text encoder is the shape that wants this: a single
// row against a very wide weight. The projections below it are better on the
// WMMA path.
//
// Small iGPU only: the crossover is a property of that part's vector and matrix
// pipes.
inline bool fp16_gemv_preferred(int N) {
    return comfy_small_igpu() && N >= 24576;
}

}  // namespace comfy::hip_backend

extern "C" bool launch_fp16_gemm_kernel(
    const void* a, const void* b, void* d, const void* bias, const void* rscale, const void* resid,
    int M, int N, int K, hipStream_t stream) {

    using namespace comfy::hip_backend;

    if (M == 0 || N == 0) {
        return true;  // a zero-dimension grid is hipErrorInvalidConfiguration
    }
    if (!fp16_shape_served(M, N, K)) {
        return false;
    }

    EpiFp16 epi{static_cast<const __half*>(bias), static_cast<const __half*>(rscale),
                static_cast<const __half*>(resid), N};
    if (M <= 8 && fp16_gemv_preferred(N)) {
        // One wave per output column. The int8 launcher has taken this path
        // for M <= 8 since it was written; see gemv_fp16_kernel for what the
        // WMMA path costs at one row.
        dim3 block(kWave, 8);
        dim3 grid((N + 7) / 8, M);
        gemv_fp16_kernel<__half, __half><<<grid, block, 0, stream>>>(
            static_cast<const __half*>(a), static_cast<const __half*>(b),
            static_cast<__half*>(d), M, N, K, N, epi);
        return true;
    }
    launch_gemm_wmma<MmaF16, EpiFp16, __half>(
        static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), static_cast<__half*>(d),
        M, N, 2 * K, N, epi, stream, GemmPolicy{true, false});
    return true;
}

extern "C" bool launch_bf16_gemm_kernel(
    const void* a, const void* b, void* d, const void* bias, const void* rscale, const void* resid,
    int M, int N, int K, hipStream_t stream) {

    using namespace comfy::hip_backend;

    if (M == 0 || N == 0) {
        return true;  // a zero-dimension grid is hipErrorInvalidConfiguration
    }
    if (!fp16_shape_served(M, N, K)) {
        return false;
    }

    // RDNA2 has no bf16 dot instruction (v_dot2_f32_bf16 is gfx11+), so there is
    // no VALU path here. This arm used to instantiate the fp16 VALU kernel on
    // bf16 data -- "uses f16 dot product on bf16 data", as the comment said --
    // which feeds bf16 bit patterns to v_dot2_f32_f16 and returns silently wrong
    // numbers. Decline instead, so the caller serves the shape from torch.
    // Nothing reaches this through the public API today (hip/__init__.py only
    // asks for a bf16 GEMM on the small iGPU, which has MmaBf16G below), but
    // _C.bf16_gemm is a public binding.
    if (comfy_is_gfx10()) {
        return false;
    }

    EpiFp16 epi{static_cast<const __half*>(bias), static_cast<const __half*>(rscale),
                static_cast<const __half*>(resid), N};
    if (M <= 8 && fp16_gemv_preferred(N)) {
        // One wave per output column; see gemv_fp16_kernel.
        dim3 block(kWave, 8);
        dim3 grid((N + 7) / 8, M);
        gemv_fp16_kernel<__bf16, __bf16><<<grid, block, 0, stream>>>(
            static_cast<const __bf16*>(a), static_cast<const __bf16*>(b),
            static_cast<__bf16*>(d), M, N, K, N, epi);
        return true;
    }
    launch_gemm_wmma<MmaBf16G, EpiFp16, __bf16>(
        static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), static_cast<__bf16*>(d),
        M, N, 2 * K, N, epi, stream, GemmPolicy{true, false});
    return true;
}
