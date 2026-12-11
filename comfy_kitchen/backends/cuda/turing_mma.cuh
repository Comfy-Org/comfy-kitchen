// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace comfy::turing {

// The two K halves of an SM80 m16n8k16 fragment have the register layout of
// two SM75 m16n8k8 instructions. Both accumulate into the same four floats.
__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, const uint32_t* b) {
#if __CUDA_ARCH__ == 750
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[k * 2]), "r"(a[k * 2 + 1]), "r"(b[k]));
    }
#endif
}

// Preserve the BF16 exponent range on SM75 when a packed operand uses BF16
// internally. The A fragment owns two rows, the B fragment one column per quad.
__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, const uint32_t* b) {
#if __CUDA_ARCH__ == 750
    unsigned lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int pair = (k % 8) / 2;
        const int shift = (k & 1) * 16;
        float av[2], bv[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t ar = __shfl_sync(0xffffffff, a[(k / 8) * 2 + i], (lane & ~3u) + pair);
            const uint32_t br = __shfl_sync(0xffffffff, b[k / 8], ((lane & 3) * 2 + i) * 4 + pair);
            av[i] = __uint_as_float((ar >> shift) << 16);
            bv[i] = __uint_as_float((br >> shift) << 16);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            d[i] = fmaf(av[i / 2], bv[i % 2], d[i]);
    }
#endif
}

}  // namespace comfy::turing
