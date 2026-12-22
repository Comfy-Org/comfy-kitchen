// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// NDHWC -> NDCWH transpose: [B, T, P, C] (C innermost) into [B, C, T, P] (P
// innermost). Stages a tile in padded LDS so both sides coalesce.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace comfy::hip_backend {
namespace {

constexpr int kTilePix = 64;
constexpr int kTileChan = 32;
constexpr int kThreads = 256;
// Pad the 64-pixel channel row to 68 elements so the eight channels of a pixel
// land on eight different banks instead of colliding on one.
constexpr int kTileStride = 68;

template <typename T>
__global__ __launch_bounds__(kThreads) void ndhwc_to_nchw_kernel(
    const T* __restrict__ src, T* __restrict__ dst, int64_t pixels, int C, int64_t t_stride) {
    __shared__ T tile[kTileChan][kTileStride];

    const int64_t p0 = static_cast<int64_t>(blockIdx.x) * kTilePix;
    const int64_t c0 = static_cast<int64_t>(blockIdx.y) * kTileChan;
    // The source's frames are (batch, time) pairs; the destination puts the
    // channel outside the time axis, so its channel planes are T * P long and
    // the frames of a batch are P apart.
    const int64_t f = blockIdx.z;
    const int64_t b = f / t_stride;
    const int64_t t = f - b * t_stride;
    const T* s = src + f * pixels * C + c0;
    T* d = dst + (b * C * t_stride + t) * pixels + c0 * t_stride * pixels;

    // The tile's source values are one contiguous run: kTilePix consecutive
    // pixels, kTileChan channels each. Eight channels are one 16-byte read.
    constexpr int kVec = 8;
    constexpr int kGroups = kTileChan / kVec;
    for (int i = threadIdx.x; i < kTilePix * kGroups; i += kThreads) {
        const int p = i / kGroups;
        const int g = i % kGroups;
        const int64_t c = c0 + g * kVec;
        if (c >= C || p0 + p >= pixels) {
            continue;
        }
        const T* q = s + (p0 + p) * C + g * kVec;
        union {
            uint4 v;
            T e[kVec];
        } raw;
        raw.v = *reinterpret_cast<const uint4*>(q);
        for (int k = 0; k < kVec; ++k) {
            // A channel tail shorter than the vector is zeroed, and the write
            // phase drops it again.
            tile[g * kVec + k][p] = (c + k < C) ? raw.e[k] : static_cast<T>(0);
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < kTileChan * kTilePix; i += kThreads) {
        const int c = i / kTilePix;
        const int p = i % kTilePix;
        if (c0 + c >= C || p0 + p >= pixels) {
            continue;
        }
        d[c * t_stride * pixels + p0 + p] = tile[c][p];
    }
}

}  // namespace
}  // namespace comfy::hip_backend

// Transpose [B, T, P, C] with C innermost into [B, C, T, P] with P innermost.
// Both halves are 16-bit types.
extern "C" void launch_ndhwc_to_nchw_transpose(
    const void* src, void* dst, int64_t frames, int64_t pixels, int C, int64_t t_stride,
    int dtype_code, hipStream_t stream) {

    using namespace comfy::hip_backend;
    if (frames <= 0 || pixels <= 0 || C <= 0 || C % 8 != 0 || t_stride <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>((pixels + kTilePix - 1) / kTilePix),
                     static_cast<unsigned>((C + kTileChan - 1) / kTileChan),
                     static_cast<unsigned>(frames));
    if (dtype_code == 1) {
        ndhwc_to_nchw_kernel<__half><<<grid, kThreads, 0, stream>>>(
            static_cast<const __half*>(src), static_cast<__half*>(dst), pixels, C, t_stride);
    } else {
        ndhwc_to_nchw_kernel<__bf16><<<grid, kThreads, 0, stream>>>(
            static_cast<const __bf16*>(src), static_cast<__bf16*>(dst), pixels, C, t_stride);
    }
}
