// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// NVFP4 (E2M1 + per-16 e4m3 block scales): quantize, dequantize and scaled GEMM.
//
//   C[M, N] = alpha * sum_kb (sa[m, kb] * sb[n, kb]
//                             * dot(a[m, kb*16 .. +16], b[n, kb*16 .. +16]))
//             + bias[n]
//
// a, b: packed nibbles (high nibble = even column); sa, sb: e4m3 scales in
// cuBLAS blocked layout; alpha = tensor_scale_a * tensor_scale_b.
//
// The WMMA path (gfx11/gfx12) decodes E2M1 to fp16 (exact) and folds each block
// scale into its operand, one K-step being one 16-element block. gfx103x uses
// the VALU GEMM in nvfp4_gfx10.h (behind comfy_is_gfx10(), advertised through
// _VALU_GEMM_OPS); other targets trap. Codec, quantizer, dequantizer and stager
// are arch-independent VALU/LDS work. See nvfp4_utils.h for the layout.
#include <stdexcept>
#include <string>

#include "../epilogue.h"
#include "../fp8_utils.h"   // fp8_to_float, for the e4m3 block scales
#include "../gemm_wmma.h"   // frag_row / acc_row come from mma.h via here
#include "../mma.h"
#include "../nvfp4_gfx10.h"  // the gfx103x VALU arm, behind comfy_is_gfx10()
#include "../nvfp4_utils.h"

namespace comfy::hip_backend {

// ---------------------------------------------------------------------------
// Quantize
// ---------------------------------------------------------------------------

// Quantizer/dequantizer block size: 4 lanes per 16-element block, 64 blocks
// per CTA.
constexpr int kThreadsQuant = 256;

// IEEE-correct division is required for the quantizer: -ffast-math rewrites
// `/` and the div intrinsics through one reciprocal (one ULP low), and a value
// mapping to an exact rounding midpoint would round the wrong way. This Newton
// step in fma reproduces torch's fp32 division bit for bit.
__forceinline__ __device__ float nvfp4_quant_div(float v, float total) {
    const float r = __frcp_rn(total);
    const float q0 = v * r;
    const float rem = __fmaf_rn(-q0, total, v);
    return __fmaf_rn(rem, r, q0);
}

// One E2M1 code from a scaled magnitude: round-to-nearest-even, saturating,
// matching float_utils._f32_to_floatx_unpacked. The sign comes from the input's
// bits because -ffinite-math-only folds `x < 0` away for a NaN.
__forceinline__ __device__ uint32_t e2m1_encode(float x, uint32_t x_bits) {
    const float a = fabsf(x);
    // One comparison per midpoint; the sum of the seven bools is the magnitude
    // code. The comparison direction is what puts each tie on the even code:
    // 0.25 -> 0, 0.75 -> 1.0, 1.25 -> 1.0, 1.75 -> 2.0, 3.5 -> 4.0. Above 5.0 the
    // code saturates to 7 (6.0), and exactly 5.0 falls to 6 (4.0).
    const uint32_t mag = static_cast<uint32_t>((a > 0.25f) + (a >= 0.75f) + (a > 1.25f) +
                                               (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) +
                                               (a > 5.0f));
    return mag | ((x_bits >> 28) & 0x8u);
}

// 16 values per block, 4 lanes per block, 4 values per lane: four lanes then
// cover one block exactly, so the block's absmax is a two-step shuffle reduction
// and no value crosses a lane to be reduced. A lane reads its 8 input bytes as
// one uint2 and writes its 8 output bytes as one uint16_t.
template <typename IType, bool HI_FIRST>
__global__ __launch_bounds__(kThreadsQuant) void quantize_nvfp4_kernel(
    const IType* __restrict__ x, const float* __restrict__ global_scale,
    uint8_t* __restrict__ out, uint8_t* __restrict__ block_scales, int rows, int cols,
    int orig_rows, int orig_cols) {

    // One group is 4 threads, so the block covers threads/4 groups and the group
    // index has to come from the flat thread id -- taking it from the lane (tid %
    // wavefront) alone would give the same 8 groups to all 8 waves of the block.
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWave - 1);
    const int in_block = tid & 3;       // lane % 4
    const int group = blockIdx.x * (kThreadsQuant / 4) + (tid >> 2);

    const int blocks_per_row = cols / kNvfp4Block;
    const int row = group / blocks_per_row;
    const int col_block = group - row * blocks_per_row;
    // Four lanes form a group and share `row`, so an unpadded tail drops whole
    // groups rather than single lanes. The ballot runs before any return, and
    // `active` is the only set of lanes the shuffles below may name.
    const bool live = row < rows;
    const uint64_t active = __ballot_sync(0xffffffffffffffffull, live);
    if (!live) return;

    const int col0 = col_block * kNvfp4Block + in_block * 4;

    // pad_16x pads the output to a 16x16 grid, so the input is read at its own
    // extents and out-of-range elements become zero. Vectorized reads need all
    // four lane elements in range and a 4-element-aligned row start; otherwise
    // read element by element and zero the tail.
    float v[4];
    const bool vectorizable = (col0 + 3 < orig_cols) && (row < orig_rows) &&
                              (orig_cols & 3) == 0;
    if (vectorizable) {
        const int64_t base = static_cast<int64_t>(row) * orig_cols + col0;
        if (sizeof(IType) == 2) {
            const uint2 raw = *reinterpret_cast<const uint2*>(x + base);
            const IType* p = reinterpret_cast<const IType*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = static_cast<float>(p[i]);
        } else if (sizeof(IType) == 4) {
            const uint4 raw = *reinterpret_cast<const uint4*>(x + base);
            const IType* p = reinterpret_cast<const IType*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = static_cast<float>(p[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = static_cast<float>(x[base + i]);
        }
    } else {
        const bool live_row = row < orig_rows;
        const int64_t base = static_cast<int64_t>(row) * orig_cols + col0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = (live_row && (col0 + i) < orig_cols)
                       ? static_cast<float>(x[base + i])
                       : 0.0f;
        }
    }

    float absmax = fabsf(v[0]);
    #pragma unroll
    for (int i = 1; i < 4; ++i) absmax = fmaxf(absmax, fabsf(v[i]));

    // 4 lanes -> 1 block, reduced inside the group: `active` names the groups
    // that have work, and width 4 keeps every exchange in its own group.
    #pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
        absmax = fmaxf(absmax, __shfl_down_sync(active, absmax, off, 4));
    }
    // Broadcast the group's scale from its first lane (lane & ~3; a group is 4
    // lanes inside a 32-lane shuffle segment).
    absmax = __shfl_sync(active, absmax, lane & ~3, kWave);

    // decode_scale = absmax / 6 / global_scale, clamped at 448 and rounded to
    // e4m3; data is encoded against the ROUNDED scale. Both divisions use
    // nvfp4_quant_div because a 1-ULP error can change the e4m3 rounding step.
    const float gscale = global_scale[0];
    const float decode_scale =
        fminf(nvfp4_quant_div(nvfp4_quant_div(absmax, 6.0f), gscale), 448.0f);
    const uint8_t scale_fp8 = pack_fp8(decode_scale, kFp8E4M3CodeLocal);
    const float decode_scale_fp8 = fp8_to_float(scale_fp8);

    if (in_block == 0) {
        block_scales[nvfp4_scale_offset(row, col_block, blocks_per_row)] = scale_fp8;
    }

    // total_scale is per_tensor * the ROUNDED block scale (matching eager and
    // triton); a scale this small zeroes the block rather than dividing by ~0.
    const float total_scale = gscale * decode_scale_fp8;
    const bool zero_scale = total_scale < 1e-10f;
    const float safe_scale = zero_scale ? 1.0f : total_scale;

    // Element 2i is the high nibble when hi_first; the lane's four elements pack
    // into one 16-bit store (little-endian: b0 at the lower address).
    const uint32_t c0 = e2m1_encode(zero_scale ? 0.0f : nvfp4_quant_div(v[0], safe_scale),
                                    __float_as_uint(v[0]));
    const uint32_t c1 = e2m1_encode(zero_scale ? 0.0f : nvfp4_quant_div(v[1], safe_scale),
                                    __float_as_uint(v[1]));
    const uint32_t c2 = e2m1_encode(zero_scale ? 0.0f : nvfp4_quant_div(v[2], safe_scale),
                                    __float_as_uint(v[2]));
    const uint32_t c3 = e2m1_encode(zero_scale ? 0.0f : nvfp4_quant_div(v[3], safe_scale),
                                    __float_as_uint(v[3]));
    const uint32_t b0 = HI_FIRST ? ((c0 << 4) | (c1 & 0xFu)) : ((c1 << 4) | (c0 & 0xFu));
    const uint32_t b1 = HI_FIRST ? ((c2 << 4) | (c3 & 0xFu)) : ((c3 << 4) | (c2 & 0xFu));

    *reinterpret_cast<uint16_t*>(out + static_cast<int64_t>(row) * (cols / 2) + col0 / 2) =
        static_cast<uint16_t>(b0 | (b1 << 8));
}

// ---------------------------------------------------------------------------
// Scaled GEMM: fp16 WMMA
// ---------------------------------------------------------------------------

// LDS row stride padding (halves): +8 keeps every row 16-byte aligned so a
// 32-byte K-step loads as two ds_read_b128.
constexpr int kNvfp4LdsPadHalves = 8;

// Stages one ROWS x BKB tile, BKB in elements. A 32-element chunk (16 packed
// bytes -> 4 uint4 of fp16) spans two NVFP4 blocks whose two e4m3 scales are
// adjacent in the blocked layout and read with one 16-bit load.
template <int ROWS, int BKB, int THREADS>
struct Nvfp4Stager {
    static constexpr int kChunksPerRow = BKB / 32;
    static constexpr int kChunks = ROWS * kChunksPerRow;
    // Ceiling so surplus threads stage nothing and a tile can be resized without
    // resizing its warp grid.
    static constexpr int kPerThread = (kChunks + THREADS - 1) / THREADS;
    static constexpr int kStrideHalves = BKB + kNvfp4LdsPadHalves;
    static_assert(BKB % 32 == 0, "BKB must be a whole number of 32-element chunks");

    // Staged widened: load() decodes, store() writes to LDS.
    uint4 regs[kPerThread][4];

    // Out-of-range rows and the K tail stage as zero and skip the scale read.
    __forceinline__ __device__ void load(const uint8_t* __restrict__ src,
                                         const uint8_t* __restrict__ scales, int row0,
                                         int rows_total, int kbyte0, int kbytes,
                                         int blocks_per_row, const uint32_t* lut) {
        const int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int c = tid + i * THREADS;
            if (c >= kChunks) break;
            const int grow = row0 + c / kChunksPerRow;
            const int gk = kbyte0 + (c % kChunksPerRow) * 16;
            const int kb = gk >> 3;  // 16 packed bytes = 2 blocks
            if (grow < rows_total && (gk + 16) <= kbytes) {
                const uint4 raw = *reinterpret_cast<const uint4*>(
                    src + static_cast<int64_t>(grow) * kbytes + gk);
                const uint16_t sp = *reinterpret_cast<const uint16_t*>(
                    scales + nvfp4_scale_offset(grow, kb, blocks_per_row));
                e2m1x16_to_half_scaled(
                    raw, lut, __float2half(fp8_to_float(sp & 0xFFu)),
                    __float2half(fp8_to_float(sp >> 8)), regs[i]);
            } else {
                #pragma unroll
                for (int w = 0; w < 4; ++w) regs[i][w] = make_uint4(0, 0, 0, 0);
            }
        }
    }

    __forceinline__ __device__ void store(__half* lds) const {
        const int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int c = tid + i * THREADS;
            if (c >= kChunks) break;
            __half* dst =
                lds + (c / kChunksPerRow) * kStrideHalves + (c % kChunksPerRow) * 32;
            // Every chunk base is 32-byte aligned; nibble order within a block is
            // unspecified and shared by both operands.
            *reinterpret_cast<uint4*>(dst) = regs[i][0];
            *reinterpret_cast<uint4*>(dst + 8) = regs[i][1];
            *reinterpret_cast<uint4*>(dst + 16) = regs[i][2];
            *reinterpret_cast<uint4*>(dst + 24) = regs[i][3];
        }
    }
};

// Block-rows grouped so that concurrently resident blocks share the same B
// columns, which is what keeps the streamed operand in L2. Shared by both tile
// kernels: the grouping is about the grid, not about the MMA.
constexpr int kNvfp4GroupM = 4;

// C[M, N] with A[M, K] and B[N, K] NVFP4, block scales folded into the staged fp16
// operands. Mirrors gemm_wmma_kernel's structure -- grouped block ordering for L2
// reuse, a register-level pipeline over K-steps inside each tile -- with the
// staging replaced by the decode.
template <typename OutT, int BM, int BN, int BKB, int WARPS_M, int WARPS_N, int TM, int TN,
          int PIPE = 2>
// PIPE is the K-step register pipeline depth (1 or 2): it trades LDS latency
// hiding against VGPR count, which decides how many waves fit per SIMD.
__global__ __launch_bounds__(WARPS_M* WARPS_N* kWave) void nvfp4_gemm_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, OutT* __restrict__ C,
    const uint8_t* __restrict__ sa, const uint8_t* __restrict__ sb, int M, int N, int K,
    int a_blocks, int b_blocks, int ldc, EpiTensorwise epi) {

    constexpr int kThreads = WARPS_M * WARPS_N * kWave;
    constexpr int kStride = (BKB + kNvfp4LdsPadHalves) * 2;  // MMA policies address in bytes
    // MmaF16::kStepBytes is bytes; a K-step is half that in elements (16 on gfx11,
    // exactly one NVFP4 block).
    constexpr int kStepElems = MmaF16::kStepBytes / 2;
    constexpr int kSteps = BKB / kStepElems;
    static_assert(BM == WARPS_M * TM * 16, "the M warp grid must tile BM exactly");
    static_assert(BN == WARPS_N * TN * 16, "the N warp grid must tile BN exactly");
    static_assert(BKB % kStepElems == 0, "BKB must hold whole MMA K-steps");

    __shared__ __align__(16) __half As[BM * (BKB + kNvfp4LdsPadHalves)];
    __shared__ __align__(16) __half Bs[BN * (BKB + kNvfp4LdsPadHalves)];
    // Byte-indexed decode table: 256 packed half-pairs, 1 KB. See
    // e2m1x16_to_half_scaled for why the byte is the index rather than the nibble.
    __shared__ __align__(16) uint32_t lut[kE2m1ByteLutSize];

    e2m1_init_byte_lut(lut, threadIdx.x, kThreads);
    __syncthreads();

    const int tid = threadIdx.x;
    const int lane = tid % kWave;
    const int warp = tid / kWave;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;

    // Grouped block ordering: consecutive blocks advance along M within a group of
    // kNvfp4GroupM block-rows, so concurrently resident blocks share the same B
    // columns and the streamed operand stays in L2. The constant is file-scope
    // because both tile kernels index their blocks the same way.
    const int blocks_n = gridDim.x;
    const int blocks_m = gridDim.y;
    const int bid = blockIdx.y * blocks_n + blockIdx.x;
    const int per_group = kNvfp4GroupM * blocks_n;
    const int group = bid / per_group;
    const int idx_in_group = bid - group * per_group;
    const int group_rows = min(kNvfp4GroupM, blocks_m - group * kNvfp4GroupM);
    const int bm = group * kNvfp4GroupM + idx_in_group % group_rows;
    const int bn = idx_in_group / group_rows;

    const int m0 = bm * BM;
    const int n0 = bn * BN;
    const int kbytes = K / 2;

    typename MmaF16::Acc acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = MmaF16::zero();

    const int row = frag_row(lane);

    Nvfp4Stager<BM, BKB, kThreads> stage_a;
    Nvfp4Stager<BN, BKB, kThreads> stage_b;

    stage_a.load(A, sa, m0, M, 0, kbytes, a_blocks, lut);
    stage_b.load(B, sb, n0, N, 0, kbytes, b_blocks, lut);
    stage_a.store(As);
    stage_b.store(Bs);
    __syncthreads();

    for (int kb0 = 0; kb0 < K; kb0 += BKB) {
        const int knext = kb0 + BKB;
        const bool has_next = knext < K;

        // Issue the next tile's global reads before the current tile's math.
        if (has_next) {
            stage_a.load(A, sa, m0, M, knext / 2, kbytes, a_blocks, lut);
            stage_b.load(B, sb, n0, N, knext / 2, kbytes, b_blocks, lut);
        }

        // Register-level pipeline over K-steps: step kk+1's LDS loads are issued
        // before step kk's MMAs. PIPE (1 or 2) trades LDS latency hiding against
        // fragment VGPRs.
        typename MmaF16::Frag af[PIPE][TM];
        typename MmaF16::Frag bf[PIPE][TN];

// Step 0's fragments, so the depth-2 loop has something to issue the step-1
        // loads against. Depth 1 loads step kk inside the loop and needs no
        // priming -- leaving this unconditional would be dead code the compiler
        // happens to remove, which is one more thing to have to check.
        if (PIPE == 2) {
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                af[0][i] = MmaF16::load(As, wm * (TM * 16) + i * 16 + row, 0, kStride, lane);
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                bf[0][j] = MmaF16::load(Bs, wn * (TN * 16) + j * 16 + row, 0, kStride, lane);
        }

        #pragma unroll
        for (int kk = 0; kk < kSteps; ++kk) {
        // af[cur] holds step kk's fragments; the other buffer prefetches kk+1.
        const int cur = kk & (PIPE - 1);
        if (PIPE == 2) {
            if (kk + 1 < kSteps) {
                const int kbyte = (kk + 1) * MmaF16::kStepBytes;
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    af[cur ^ 1][i] =
                        MmaF16::load(As, wm * (TM * 16) + i * 16 + row, kbyte, kStride, lane);
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    bf[cur ^ 1][j] =
                        MmaF16::load(Bs, wn * (TN * 16) + j * 16 + row, kbyte, kStride, lane);
            }
        } else {
            const int kbyte = kk * MmaF16::kStepBytes;
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                af[0][i] = MmaF16::load(As, wm * (TM * 16) + i * 16 + row, kbyte, kStride, lane);
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                bf[0][j] = MmaF16::load(Bs, wn * (TN * 16) + j * 16 + row, kbyte, kStride, lane);
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                acc[i][j] = MmaF16::mma(af[cur][i], bf[cur][j], acc[i][j]);
        }

        if (has_next) {
            __syncthreads();  // every warp has finished reading the current tile
            stage_a.store(As);
            stage_b.store(Bs);
            __syncthreads();
        }
    }

    // Identical to gemm_wmma_kernel's writeback, including the hand-hoisting: the
    // stores go through OutT*, which the compiler must assume may alias the scale
    // and bias pointers, so without this every load is re-issued per output.
    epi.init();

    const int col_lane = acc_col(lane);
    float col_bias_v[TN];
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
        col_bias_v[j] = (col < N) ? epi.col_bias(col) : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);
            if (r >= M) continue;
            const float rs = epi.row_scale(r);
            OutT* crow = C + static_cast<int64_t>(r) * ldc;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
                if (col >= N) continue;
                crow[col] = static_cast<OutT>(
                    epi(r, col, MmaF16::get(acc[i][j], e), rs, 1.0f, col_bias_v[j]));
            }
        }
    }
}

// No int8 WMMA path for NVFP4: e4m3 block scales have no integer form, and one
// WMMA accumulator lane spans 8 rows with different scales. Folding each block
// scale into an fp16 operand is what makes a 16x16 MMA compatible with them.

}  // namespace comfy::hip_backend

extern "C" void launch_quantize_nvfp4_kernel(
    const void* x, const void* global_scale, void* out, void* block_scales, int rows,
    int cols, int orig_rows, int orig_cols, int input_dtype_code, bool hi_first,
    hipStream_t stream) {

    using namespace comfy::hip_backend;

    if (rows == 0 || cols == 0) {
        return;  // a zero-dimension grid is hipErrorInvalidConfiguration
    }
    // One scale per 16 elements and one packed byte per 2, so the PADDED column
    // count must be a whole number of blocks or a block would straddle the row's
    // end. orig_rows/orig_cols are unconstrained -- a padded call is exactly the
    // case where they are not multiples of 16, which is why they are separate.
    if (cols % kNvfp4Block != 0) {
        throw std::runtime_error("quantize_nvfp4: the padded column count " +
                                 std::to_string(cols) + " must be a multiple of 16");
    }
    if (rows < orig_rows || cols < orig_cols) {
        throw std::runtime_error("quantize_nvfp4: the padded extents must not be smaller "
                                 "than the original ones");
    }

    dim3 block(kThreadsQuant);
    // One block covers kThreadsQuant/4 blocks; one wave covers kWave/4.
    dim3 grid((rows * (cols / kNvfp4Block) + kThreadsQuant / 4 - 1) / (kThreadsQuant / 4));

#define CK_NVFP4_QUANT_LAUNCH(T, HF)                                                          \
    quantize_nvfp4_kernel<T, HF><<<grid, block, 0, stream>>>(                                 \
        static_cast<const T*>(x), static_cast<const float*>(global_scale),                   \
        static_cast<uint8_t*>(out), static_cast<uint8_t*>(block_scales), rows, cols, orig_rows, \
        orig_cols)

    if (input_dtype_code == kF32) {
        if (hi_first) { CK_NVFP4_QUANT_LAUNCH(float, true); }
        else { CK_NVFP4_QUANT_LAUNCH(float, false); }
    } else if (input_dtype_code == kF16) {
        if (hi_first) { CK_NVFP4_QUANT_LAUNCH(__half, true); }
        else { CK_NVFP4_QUANT_LAUNCH(__half, false); }
    } else if (input_dtype_code == kBF16) {
        if (hi_first) { CK_NVFP4_QUANT_LAUNCH(__bf16, true); }
        else { CK_NVFP4_QUANT_LAUNCH(__bf16, false); }
    } else {
        throw std::runtime_error("quantize_nvfp4: unsupported input dtype");
    }
#undef CK_NVFP4_QUANT_LAUNCH
}

extern "C" void launch_scaled_mm_nvfp4_kernel(
    const void* a, const void* b, void* c, const void* sa, const void* sb,
    const void* tsa, const void* tsb, const void* bias, int bias_code, int M, int N, int K,
    int ldc, int out_code, hipStream_t stream) {

    using namespace comfy::hip_backend;

    if (M == 0 || N == 0) {
        return;
    }
    // Every path reads a packed row a 16-byte chunk at a time, and a block scale
    // covers 16 elements, so K must be a whole number of blocks and the packed row
    // a whole number of chunks.
    if (K % 32 != 0) {
        throw std::runtime_error("scaled_mm_nvfp4: K=" + std::to_string(K) +
                                 " must be a multiple of 32");
    }

    const int a_blocks = K / kNvfp4Block;
    const int b_blocks = a_blocks;
    const uint8_t* A = static_cast<const uint8_t*>(a);
    const uint8_t* B = static_cast<const uint8_t*>(b);
    const uint8_t* SA = static_cast<const uint8_t*>(sa);
    const uint8_t* SB = static_cast<const uint8_t*>(sb);
    const float* TSA = static_cast<const float*>(tsa);
    const float* TSB = static_cast<const float*>(tsb);

#define CK_NVFP4_GEMM_LAUNCH_P(T, BM, BN, BKB, WM, WN, TM, TN, PIPE)                         \
    do {                                                                                      \
        dim3 grid((N + (BN)-1) / (BN), (M + (BM)-1) / (BM));                                   \
        nvfp4_gemm_kernel<T, BM, BN, BKB, WM, WN, TM, TN, PIPE>                              \
            <<<grid, (WM) * (WN) * kWave, 0, stream>>>(                                       \
                A, B, static_cast<T*>(c), SA, SB, M, N, K, a_blocks, b_blocks, ldc, epi);    \
        return;                                                                               \
    } while (0)
// The K-step pipeline depth is a fixed two.
#define CK_NVFP4_GEMM_LAUNCH(T, BM, BN, BKB, WM, WN, TM, TN)                                  \
    do {                                                                                      \
        CK_NVFP4_GEMM_LAUNCH_P(T, BM, BN, BKB, WM, WN, TM, TN, 2);                            \
    } while (0)

    // WMMA tile choice: 64x64x64 once the grid reaches the WGP count, else
    // 128x128x64. Runtime query because COMFY_MMA_GFX11 is device-only.
#define CK_NVFP4_DISPATCH_GFX11(T)                                                             \
    if (((M + 63) / 64) * ((N + 63) / 64) >= device_wgp_count()) {                            \
        CK_NVFP4_GEMM_LAUNCH(T, 64, 64, 64, 2, 2, 2, 2);                                     \
    } else {                                                                                  \
        CK_NVFP4_GEMM_LAUNCH_P(T, 128, 128, 64, 4, 2, 2, 4, 2);                              \
    }

// gfx103x (behind comfy_is_gfx10()): GEMV for M <= 4, tiled GEMM above.
// 32 columns gives more blocks than 128, which wins on gfx10 at every N.
#define CK_NVFP4_GEMV_LAUNCH(T, MMAX)                                                          \
    do {                                                                                       \
        dim3 grid((N + kGemvCols - 1) / kGemvCols);                                            \
        nvfp4_gemv_valu_kernel<T, MMAX, kGemvCols, kGemvLaneBlocks>                            \
            <<<grid, kGemvThreads, 0, stream>>>(A, B, SA, SB, static_cast<T*>(c), M, N, K,     \
                                                a_blocks, b_blocks, ldc, epi);                 \
        return;                                                                                \
    } while (0)

// Tiled shapes: BM=128 for M > 64, BM=64 (128 threads) for smaller M.
#define CK_NVFP4_TILED_GFX10_LAUNCH(T)                                                         \
    do {                                                                                       \
        if (M <= 64) {                                                                         \
            dim3 grid((N + 127) / 128, (M + 63) / 64);                                         \
            nvfp4_gemm_valu_kernel<T, 64, 128, 64, 16, 4, 128>                                 \
                <<<grid, 128, 0, stream>>>(A, B, SA, SB, static_cast<T*>(c), M, N, K, a_blocks, \
                                           b_blocks, ldc, epi);                                 \
        } else {                                                                               \
            dim3 grid((N + 127) / 128, (M + 127) / 128);                                       \
            nvfp4_gemm_valu_kernel<T, 128, 128, 64, 16, 4, 256>                                \
                <<<grid, 256, 0, stream>>>(A, B, SA, SB, static_cast<T*>(c), M, N, K,          \
                                           a_blocks, b_blocks, ldc, epi);                       \
        }                                                                                      \
        return;                                                                                \
    } while (0)

// GEMV handles M <= 4 (MMAX ladder 1/2/4); the tiled GEMM handles larger M.
#define CK_NVFP4_DISPATCH_GFX10(T)                                                             \
    do {                                                                                       \
        if (M <= 4) {                                                                         \
            if (M <= 1) {                                                                      \
                CK_NVFP4_GEMV_LAUNCH(T, 1);                                                    \
            } else if (M <= 2) {                                                               \
                CK_NVFP4_GEMV_LAUNCH(T, 2);                                                    \
            } else {                                                                           \
                CK_NVFP4_GEMV_LAUNCH(T, 4);                                                    \
            }                                                                                  \
        }                                                                                      \
        CK_NVFP4_TILED_GFX10_LAUNCH(T);                                                        \
    } while (0);

// CK_NVFP4_GEMM_LAUNCH expands to a do/while(0) with no trailing semicolon; the
// nesting helper includes it so call sites keep the same convention.
#define CK_NVFP4_DISPATCH_DEFAULT(T)                                                          \
    CK_NVFP4_GEMM_LAUNCH(T, 64, 64, 64, 2, 2, 2, 2);

// gfx10 has its own kernels; every matrix-core part uses the WMMA tiles.
#define CK_NVFP4_DISPATCH_OUT(T)                                                              \
    do {                                                                                      \
        const EpiTensorwise epi{TSA, TSB, bias, bias_code, 0.0f};                              \
        if (comfy_is_gfx10()) {                                                                \
            CK_NVFP4_DISPATCH_GFX10(T)                                                         \
        } else if (comfy_gfx11()) {                                                            \
            CK_NVFP4_DISPATCH_GFX11(T)                                                         \
        } else {                                                                              \
            CK_NVFP4_DISPATCH_DEFAULT(T)                                                      \
        }                                                                                     \
    } while (0)

    if (out_code == kBF16) {
        CK_NVFP4_DISPATCH_OUT(__bf16);
    } else if (out_code == kF16) {
        CK_NVFP4_DISPATCH_OUT(__half);
    } else if (out_code == kF32) {
        CK_NVFP4_DISPATCH_OUT(float);
    } else {
        throw std::runtime_error("scaled_mm_nvfp4: unsupported output dtype");
    }
#undef CK_NVFP4_DISPATCH_OUT
#undef CK_NVFP4_DISPATCH_DEFAULT
#undef CK_NVFP4_DISPATCH_GFX10
#undef CK_NVFP4_TILED_GFX10_LAUNCH
#undef CK_NVFP4_DISPATCH_GFX11
#undef CK_NVFP4_GEMV_LAUNCH
#undef CK_NVFP4_GEMM_LAUNCH_P
#undef CK_NVFP4_GEMM_LAUNCH
}
