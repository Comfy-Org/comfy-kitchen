// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// NVFP4 (E2M1) codec shared by the quantizer, the dequantizer and both scaled
// GEMM paths. RDNA has no fp4 matrix instruction, so every path decodes a
// nibble to a wider type and lets the caller scale it.
//
// Storage, matching comfy_kitchen.backends.eager.quantization:
//   data:  (rows, K/2) uint8, two nibbles per byte, HIGH nibble = EVEN column
//          (hi_first=True). K is a multiple of 32, so a row is a multiple of 16
//          bytes and a 16-byte load never straddles its end.
//   block scale: one e4m3 per 16 columns of a row, in the cuBLAS blocked layout
//          over (RoundUp(rows,128), RoundUp(K/16,4)); see nvfp4_scale_offset.
//
// Nibbles decode through LDS lookup tables rather than arithmetic unpacking.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace comfy::hip_backend {

// One scale per 16 elements (NVFP4 block size).
constexpr int kNvfp4Block = 16;

// e4m3 dtype code, matching eager's DTYPE_TO_CODE and fp8_utils.h.
constexpr int kFp8E4M3CodeLocal = 5;

// ---------------------------------------------------------------------------
// Nibble decode
// ---------------------------------------------------------------------------

// One E2M1 code -> its fp32 bit pattern. Matches E2M1_LUT, including -0.0 for
// code 8 (distinct bits from +0.0).
__forceinline__ __device__ uint32_t e2m1_code_to_f32_bits(uint32_t code) {
    const uint32_t sign = (code & 0x8u) << 28;  // bit 3 -> fp32 bit 31
    const uint32_t m = code & 1u;
    const uint32_t e = (code >> 1) & 3u;
    // e == 0 is subnormal: 0.0 or 0.5, whose fp32 exponent field is 126.
    // e >= 1: unbiased exponent e - 1, so the field is 126 + e.
    const uint32_t bits = (e == 0u) ? (m * 0x3F000000u) : (((126u + e) << 23) | (m << 22));
    return bits | sign;
}

__forceinline__ __device__ float e2m1_code_to_f32(uint32_t code) {
    return __uint_as_float(e2m1_code_to_f32_bits(code));
}

// ---------------------------------------------------------------------------
// Blocked scale layout
// ---------------------------------------------------------------------------

// Bytes one 128-row group's four-block column group occupies, i.e. the stride
// between adjacent such groups. A 128-row group's scales form one contiguous run
// of 512 bytes, which nvfp4_gfx10.h sizes its column block from.
constexpr int kScaleRowsPerGroup = 32;                      // d3, rows inside a group
constexpr int kScaleGroupStride = kScaleRowsPerGroup * 16;  // 512 bytes

// Flat offset of the e4m3 scale for logical (row, col) -- col counts 16-element
// blocks along K -- inside a buffer stored as (RoundUp(rows,128),
// RoundUp(K/16,4)) and viewed row-major. Mirrors cuBLAS's "D block scaling
// factors layout"; exact inverse of comfy_kitchen.float_utils.to_blocked.
__forceinline__ __device__ int nvfp4_scale_offset(int row, int col, int col_length) {
    const int rb = row >> 7;    // row / 128
    const int rem = row & 127; // row % 128
    const int d4 = rem >> 5;    // rem / 32
    const int d3 = rem & 31;    // rem % 32
    const int cbg = col >> 2;   // col / 4
    const int d5 = col & 3;     // col % 4
    const int cbg_cnt = (col_length + 3) >> 2;
    return ((rb * cbg_cnt + cbg) * kScaleRowsPerGroup + d3) * 16 + d4 * 4 + d5;
}

// ---------------------------------------------------------------------------
// Vector decode through the table
// ---------------------------------------------------------------------------

// 16 packed bytes -> 32 half values as 4 uint4 of 8 halves each; s0 scales the
// first block of 16 elements and s1 the second. Both scales are exact in fp16
// and the table entry layout is (half(high nibble) << 16) | half(low nibble),
// so one byte read and one v_mul_f16 decode and scale a pair.
constexpr int kE2m1ByteLutSize = 256;

// Fill the byte-indexed table. THREADS threads cooperate; the caller barriers.
__forceinline__ __device__ void e2m1_init_byte_lut(uint32_t* lut, int tid, int threads) {
    for (int i = tid; i < kE2m1ByteLutSize; i += threads) {
        // HI_FIRST: the byte's high nibble goes in the high half of the entry.
        const uint32_t hi = __half_as_ushort(__float2half(e2m1_code_to_f32(i >> 4)));
        const uint32_t lo = __half_as_ushort(__float2half(e2m1_code_to_f32(i & 0xFu)));
        lut[i] = (hi << 16) | lo;
    }
}

// Which nibble lands in which half of a staged dword is deliberately unspecified.
// Both GEMM operands are staged by this function, so any within-block permutation
// cancels in sum_k a[sigma(k)] * b[sigma(k)]. If either operand is ever staged by
// something else, the order must be pinned down on both sides.
__forceinline__ __device__ void e2m1x16_to_half_scaled(const uint4 packed,
                                                       const uint32_t* lut, __half s0,
                                                       __half s1, uint4* out) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    // Scale packed like a table entry, once per block: words 0-1 are elements
    // 0-15 (block 0), words 2-3 are elements 16-31 (block 1).
    const uint32_t h0 = __half_as_ushort(s0);
    const uint32_t h1 = __half_as_ushort(s1);
    const uint32_t spair[2] = {(h0 << 16) | h0, (h1 << 16) | h1};
    uint32_t d[4][4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const __half2 sp = *reinterpret_cast<const __half2*>(&spair[w >> 1]);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            // Shift and mask rather than v_bfe: inline-asm bit-field extract
            // does not pass its offset as an immediate, so LLVM materializes
            // the shift in scalar registers. Byte 0 folds to a single and.
            const uint32_t byte = (words[w] >> (8 * b)) & 0xFFu;
            const __half2 p = *reinterpret_cast<const __half2*>(lut + byte);
            const __half2 r = __hmul2(p, sp);
            d[w][b] = *reinterpret_cast<const uint32_t*>(&r);
        }
        out[w] = make_uint4(d[w][0], d[w][1], d[w][2], d[w][3]);
    }
}

// ---------------------------------------------------------------------------
// Integer decode: E2M1 -> doubled E2M1 in int8
// ---------------------------------------------------------------------------
// The form the gfx103x GEMM consumes: doubling yields {0, 1, 2, 3, 4, 6, 8, 12},
// all exact int8, accumulated by v_dot4_i32_i8. A 16-element block sums to at
// most 2304 and is scaled once into the float accumulator. Table entries pack
// (doubled high nibble) in the high byte and (doubled low nibble) in the low
// byte; nibble-to-byte order is unspecified as above.
constexpr int kE2m1I8ByteLutSize = 256;

// Fill the byte-indexed integer table. THREADS threads cooperate; caller barriers.
__forceinline__ __device__ void e2m1_init_i8_byte_lut(uint16_t* lut, int tid, int threads) {
    for (int i = tid; i < kE2m1I8ByteLutSize; i += threads) {
        // 2 * value, exact for every E2M1 code; via float because
        // e2m1_code_to_f32 is the definition and the multiply is by a power of 2.
        const int32_t hi = static_cast<int32_t>(2.0f * e2m1_code_to_f32(i >> 4));
        const int32_t lo = static_cast<int32_t>(2.0f * e2m1_code_to_f32(i & 0xFu));
        lut[i] = static_cast<uint16_t>(((hi & 0xFF) << 8) | (lo & 0xFF));
    }
}

// Two packed bytes -> the four doubled-E2M1 int8 of one v_dot4 group, as the dword
// that instruction consumes.
__forceinline__ __device__ uint32_t e2m1x2_to_i8x4(uint16_t packed, const uint16_t* lut) {
    const uint32_t b0 = packed & 0xFFu;
    const uint32_t b1 = packed >> 8;
    return static_cast<uint32_t>(lut[b0]) | (static_cast<uint32_t>(lut[b1]) << 16);
}

// 16 packed bytes -> 8 such dwords, 32 elements.
__forceinline__ __device__ void e2m1x16_to_i8x8(const uint4 packed, const uint16_t* lut,
                                                uint32_t* out) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        // Shift and mask rather than v_bfe, for the reason above.
        out[2 * w] = e2m1x2_to_i8x4(static_cast<uint16_t>(words[w] & 0xFFFFu), lut);
        out[2 * w + 1] = e2m1x2_to_i8x4(static_cast<uint16_t>(words[w] >> 16), lut);
    }
}

// Accumulate one 16-element block's integer dot sum, scaled by the two e4m3
// block scales. Both operands are doubled, so kNvfp4Double (0.25) undoes it and
// callers fold that into the A-side scale.
constexpr float kNvfp4Double = 0.25f;

__forceinline__ __device__ float nvfp4_block_acc(float acc, int dot4_sum, float sa, float sb) {
    return fmaf(static_cast<float>(dot4_sum) * sa, sb, acc);
}

}  // namespace comfy::hip_backend
