// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Native RDNA2 (gfx1030-gfx1036) NVFP4 W4A8 Linear:
//   - 3-instruction v_perm_b32 E2M1 nibble unpacker -> exact signed 2*E2M1 int8x4 (-12..+12)
//   - Dynamic block-16 even/odd Q8_0 activation quantizer (zero-LDS warp shuffle)
//   - Block-16 scaled sdot4 multi-row GEMV (M <= 8) and 64x64x64 double-buffered
//     XOR-swizzled sdot4 GEMM (M > 8, 20 KiB LDS, 0 bank conflicts, ScratchSize = 0)
//
// Computes out[M, N] = (x[M, K] @ dequant_nvfp4(qw[N, K/2], block_scales, global_scale)^T) + bias
// directly in INT8 sdot4 without materializing FP16/BF16 weights in VRAM.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "../epilogue.h"
#include "../fp8_utils.h"
#include "../launchers.h"
#include "../mma.h"

namespace comfy::hip_backend {

namespace {

__forceinline__ __device__ void nvfp4_lds_barrier() {
#if defined(__clang_major__) && __clang_major__ >= 18
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__forceinline__ __device__ void nvfp4_sched_barrier() {
#if defined(__clang_major__) && __clang_major__ >= 15
    __builtin_amdgcn_sched_barrier(0);
#endif
}

template <typename OutT>
__forceinline__ __device__ OutT nvfp4_cast_out(float v) {
    if constexpr (std::is_same_v<OutT, __half>) {
        return __float2half(v);
    } else {
        return static_cast<OutT>(v);
    }
}

template <typename OutT>
__forceinline__ __device__ void nvfp4_store4(OutT* dst, float v0, float v1, float v2, float v3) {
    if constexpr (std::is_same_v<OutT, __bf16>) {
        struct alignas(8) Bf16x4 { __bf16 v[4]; };
        Bf16x4 pack = {{static_cast<__bf16>(v0), static_cast<__bf16>(v1),
                        static_cast<__bf16>(v2), static_cast<__bf16>(v3)}};
        *reinterpret_cast<Bf16x4*>(dst) = pack;
    } else if constexpr (std::is_same_v<OutT, __half>) {
        struct alignas(8) F16x4 { __half v[4]; };
        F16x4 pack = {{__float2half(v0), __float2half(v1),
                       __float2half(v2), __float2half(v3)}};
        *reinterpret_cast<F16x4*>(dst) = pack;
    } else {
        *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
    }
}

}  // namespace

// cuBLAS swizzled scale layout (128 rows x 4 block-columns per base block),
// identical to ops/dequantize_nvfp4.hip.
__forceinline__ __device__ int64_t nvfp4_w4a8_scale_offset(int64_t row, int64_t blk16,
                                                           int64_t blocks_per_row) {
    const int64_t cbg_cnt = (blocks_per_row + 3) / 4;
    return ((row / 128 * cbg_cnt + blk16 / 4) * 32 + row % 32) * 16 +
           (row % 128) / 32 * 4 + blk16 % 4;
}

// 3-instruction RDNA2 v_perm_b32 unpack of 4 E2M1 nibbles -> signed 2*E2M1 int8x4 (-12..+12).
// IS_HI=true extracts high nibbles of the 4 bytes; IS_HI=false extracts low nibbles.
template <bool IS_HI>
__forceinline__ __device__ int32_t unpack_e2m1_2x_i8(uint32_t raw) {
    constexpr uint32_t kLutPosLo = 0x03020100u;  // 2 * {0.0, 0.5, 1.0, 1.5} = {0, 1, 2, 3}
    constexpr uint32_t kLutPosHi = 0x0C080604u;  // 2 * {2.0, 3.0, 4.0, 6.0} = {4, 6, 8, 12}
    constexpr uint32_t kLutNegLo = 0xFDFEFF00u;  // {0, -1, -2, -3}
    constexpr uint32_t kLutNegHi = 0xF4F8FAFCu;  // {-4, -6, -8, -12}
    const uint32_t nib = IS_HI ? (raw >> 4) : raw;
    const uint32_t mag = nib & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(kLutPosHi, kLutPosLo, mag);
    const uint32_t neg = __builtin_amdgcn_perm(kLutNegHi, kLutNegLo, mag);
    const uint32_t ssel = 0x03020100u | ((nib >> 1) & 0x04040404u);
    return static_cast<int32_t>(__builtin_amdgcn_perm(neg, pos, ssel));
}

// Zero-LDS block-16 even/odd Q8_0 activation quantizer.
// Each 16-element block produces 4 int32 words (16 bytes):
//   word 0 = (e0, e2, e4, e6),   word 1 = (e1, e3, e5, e7),
//   word 2 = (e8, e10, e12, e14), word 3 = (e9, e11, e13, e15)
// plus one FP32 block scale out_d[blk].
__global__ __launch_bounds__(256) void nvfp4_quant_act_q8_16_kernel(
    const void* __restrict__ x, int in_code, int32_t* __restrict__ out_q8_i32,
    float* __restrict__ out_d, int64_t total_blocks) {

    const int lane = threadIdx.x & 31;
    const int sub = lane & 15;
    const int base = lane & ~15;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
    if (blk >= total_blocks) return;

    const float v = load_scalar(x, in_code, blk * 16 + sub);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 16));
    }
    const float d = amax * (1.0f / 127.0f);
    // Divide by amax before multiplying by 127 so tiny positive blocks (amax < 3.7e-37)
    // do not overflow 127/amax to +inf and produce 0 * inf = NaN on zero entries.
    const float scaled = (amax > 0.0f) ? (__fdiv_rn(v, amax) * 127.0f) : 0.0f;
    int qi = static_cast<int>(rintf(scaled));
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    const int q_u8 = static_cast<int>(static_cast<uint8_t>(static_cast<int8_t>(qi)));

    // Only lanes 0..3 of each 16-lane group pack & write the 4 int32 words;
    // all 16 lanes participate in __shfl so source values are valid.
    const int s = sub & 3;
    const int idx0 = (s >> 1) * 8 + (s & 1);
    const uint32_t b0 = static_cast<uint32_t>(__shfl(q_u8, base + idx0 + 0, 32));
    const uint32_t b1 = static_cast<uint32_t>(__shfl(q_u8, base + idx0 + 2, 32));
    const uint32_t b2 = static_cast<uint32_t>(__shfl(q_u8, base + idx0 + 4, 32));
    const uint32_t b3 = static_cast<uint32_t>(__shfl(q_u8, base + idx0 + 6, 32));

    if (sub < 4) {
        out_q8_i32[blk * 4 + sub] =
            static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (sub == 0) {
        out_d[blk] = d;
    }
}

// =============================================================================
// Multi-row NVFP4 W4A8 GEMV (M <= 8)
// =============================================================================
constexpr int kNvfp4GemvMaxM = 8;
constexpr int kNvfp4GemvWaves = 8;

template <bool HI_FIRST, typename OutT>
__global__ __launch_bounds__(kWave * kNvfp4GemvWaves) void nvfp4_w4a8_gemv_kernel(
    const int4* __restrict__ act_q8, const float* __restrict__ act_d16,
    const uint8_t* __restrict__ qw, const float* __restrict__ w_global_scale,
    const uint8_t* __restrict__ w_block_scales, const void* __restrict__ bias,
    int bias_code, OutT* __restrict__ out, int M, int N, int K) {

    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * kNvfp4GemvWaves + (threadIdx.x >> 5);
    if (n >= N) return;

    const int nb16 = K >> 4;
    const uint2* __restrict__ wrow =
        reinterpret_cast<const uint2*>(qw + static_cast<int64_t>(n) * (K >> 1));

    float acc[kNvfp4GemvMaxM];
    #pragma unroll
    for (int m = 0; m < kNvfp4GemvMaxM; ++m) acc[m] = 0.0f;

    for (int b = lane; b < nb16; b += kWave) {
        const uint2 raw = wrow[b];
        const int32_t w0 = unpack_e2m1_2x_i8<HI_FIRST>(raw.x);
        const int32_t w1 = unpack_e2m1_2x_i8<!HI_FIRST>(raw.x);
        const int32_t w2 = unpack_e2m1_2x_i8<HI_FIRST>(raw.y);
        const int32_t w3 = unpack_e2m1_2x_i8<!HI_FIRST>(raw.y);
        const float ws = fp8_to_float(w_block_scales[nvfp4_w4a8_scale_offset(n, b, nb16)]);

        #pragma unroll
        for (int m = 0; m < kNvfp4GemvMaxM; ++m) {
            if (m < M) {
                const int4 xq = act_q8[static_cast<int64_t>(m) * nb16 + b];
                const float xd = act_d16[static_cast<int64_t>(m) * nb16 + b];
                int32_t isum = dot4_i8(w0, xq.x, 0);
                isum = dot4_i8(w1, xq.y, isum);
                isum = dot4_i8(w2, xq.z, isum);
                isum = dot4_i8(w3, xq.w, isum);
                acc[m] = fmaf(static_cast<float>(isum), ws * xd, acc[m]);
            }
        }
    }

    const float gscale = 0.5f * w_global_scale[0];
    const float bval = bias ? load_scalar(bias, bias_code, n) : 0.0f;
    #pragma unroll
    for (int m = 0; m < kNvfp4GemvMaxM; ++m) {
        if (m < M) {
            const float sum = wave_reduce_sum(acc[m]);
            if (lane == 0) {
                out[static_cast<int64_t>(m) * N + n] =
                    nvfp4_cast_out<OutT>(fmaf(sum, gscale, bval));
            }
        }
    }
}

// =============================================================================
// Compute-Bound RDNA2 NVFP4 W4A8 GEMM: BM=64, BN=64, BK=64 (4 blocks of 16)
// 256 threads (4x4 thread tile), 20 KiB double-buffered XOR-swizzled LDS,
// 0 bank conflicts, 0 VGPR spills (ScratchSize = 0).
// =============================================================================
template <bool HI_FIRST, typename OutT>
__global__ __launch_bounds__(256, 4) void nvfp4_w4a8_gemm_64x64_kernel(
    const int4* __restrict__ act_q8, const float* __restrict__ act_d16,
    const uint8_t* __restrict__ qw, const float* __restrict__ w_global_scale,
    const uint8_t* __restrict__ w_block_scales, const void* __restrict__ bias,
    int bias_code, OutT* __restrict__ out, int M, int N, int K) {

    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK16 = 4;   // 4 blocks of 16 = 64 elements per K-tile
    constexpr int BK4 = 16;   // 16 int32 words per K-tile

    __shared__ __align__(16) int32_t sA[2][BK4][BM];
    __shared__ __align__(16) int32_t sB[2][BK4][BN];
    __shared__ __align__(16) float sSA[2][BK16][BM];
    __shared__ __align__(16) float sSB[2][BK16][BN];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 1;  // 0..3 (16 rows/warp)
    const int wn = warp & 1;   // 0..1 (32 cols/warp)
    const int lm = lane & 3;   // 0..3 (4 rows/thread)
    const int ln = lane >> 2;  // 0..7 (4 cols/thread)

    constexpr int kGroupM = 4;
    const int blocks_n = gridDim.x;
    const int blocks_m = gridDim.y;
    const int bid = blockIdx.y * blocks_n + blockIdx.x;
    const int per_group = kGroupM * blocks_n;
    const int group = bid / per_group;
    const int idx_in_group = bid - group * per_group;
    const int group_rows = min(kGroupM, blocks_m - group * kGroupM);
    const int bm = group * kGroupM + idx_in_group % group_rows;
    const int bn = idx_in_group / group_rows;

    const int m0 = bm * BM;
    const int n0 = bn * BN;

    const int nb16 = K >> 4;
    const int blk_in_tile = tid & 3;   // 0..3 (which 16-elem block within BK=64)
    const int r_ld = tid >> 2;         // 0..63 (row within tile)
    const int swz_ld = blk_in_tile << 3;
    const int r_swz = r_ld ^ swz_ld;

    const int gm = m0 + r_ld;
    const int gn = n0 + r_ld;
    const bool m_ok = gm < M;
    const bool n_ok = gn < N;
    const int4* a_row = act_q8 + static_cast<int64_t>(min(gm, M - 1)) * nb16;
    const float* ad_row = act_d16 + static_cast<int64_t>(min(gm, M - 1)) * nb16;
    const uint2* b_row =
        reinterpret_cast<const uint2*>(qw + static_cast<int64_t>(min(gn, N - 1)) * (K >> 1));

    auto load_tile = [&](int b0, int4& ra, float& rda, uint2& rb_raw, uint8_t& rbs) {
        const int gb = b0 + blk_in_tile;
        const bool b_ok = gb < nb16;
        if (m_ok && b_ok) {
            ra = a_row[gb];
            rda = ad_row[gb];
        } else {
            ra = make_int4(0, 0, 0, 0);
            rda = 0.0f;
        }
        if (n_ok && b_ok) {
            rb_raw = b_row[gb];
            rbs = w_block_scales[nvfp4_w4a8_scale_offset(gn, gb, nb16)];
        } else {
            rb_raw = make_uint2(0u, 0u);
            rbs = 0u;
        }
    };

    auto store_tile = [&](int buf, const int4& ra, float rda, const uint2& rb_raw, uint8_t rbs) {
        const int k4_base = blk_in_tile << 2;
        sA[buf][k4_base + 0][r_swz] = ra.x;
        sA[buf][k4_base + 1][r_swz] = ra.y;
        sA[buf][k4_base + 2][r_swz] = ra.z;
        sA[buf][k4_base + 3][r_swz] = ra.w;
        sSA[buf][blk_in_tile][r_swz] = rda;

        sB[buf][k4_base + 0][r_swz] = unpack_e2m1_2x_i8<HI_FIRST>(rb_raw.x);
        sB[buf][k4_base + 1][r_swz] = unpack_e2m1_2x_i8<!HI_FIRST>(rb_raw.x);
        sB[buf][k4_base + 2][r_swz] = unpack_e2m1_2x_i8<HI_FIRST>(rb_raw.y);
        sB[buf][k4_base + 3][r_swz] = unpack_e2m1_2x_i8<!HI_FIRST>(rb_raw.y);
        sSB[buf][blk_in_tile][r_swz] = fp8_to_float(rbs);
    };

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int nt = (nb16 + BK16 - 1) / BK16;
    const int m_lo = wm * 16 + lm * 4;
    const int n_lo = wn * 32 + ln * 4;

    auto compute_tile = [&](int buf) {
        #pragma nounroll
        for (int b = 0; b < BK16; ++b) {
            const int swz = b << 3;
            const int ma = m_lo ^ swz;
            const int nb = n_lo ^ swz;
            const float4 sa4 = *reinterpret_cast<const float4*>(&sSA[buf][b][ma]);
            const float4 sb4 = *reinterpret_cast<const float4*>(&sSB[buf][b][nb]);
            const float sav[4] = {sa4.x, sa4.y, sa4.z, sa4.w};
            const float sbv[4] = {sb4.x, sb4.y, sb4.z, sb4.w};

            int32_t psum[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) psum[i][j] = 0;

            const int k4_0 = b << 2;
            const int4 a0 = *reinterpret_cast<const int4*>(&sA[buf][k4_0 + 0][ma]);
            const int4 b0 = *reinterpret_cast<const int4*>(&sB[buf][k4_0 + 0][nb]);
            const int4 a1 = *reinterpret_cast<const int4*>(&sA[buf][k4_0 + 1][ma]);
            const int4 b1 = *reinterpret_cast<const int4*>(&sB[buf][k4_0 + 1][nb]);
            const int4 a2 = *reinterpret_cast<const int4*>(&sA[buf][k4_0 + 2][ma]);
            const int4 b2 = *reinterpret_cast<const int4*>(&sB[buf][k4_0 + 2][nb]);
            const int4 a3 = *reinterpret_cast<const int4*>(&sA[buf][k4_0 + 3][ma]);
            const int4 b3 = *reinterpret_cast<const int4*>(&sB[buf][k4_0 + 3][nb]);

            nvfp4_sched_barrier();
            const int4 a_arr[4] = {a0, a1, a2, a3};
            const int4 b_arr[4] = {b0, b1, b2, b3};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int32_t av[4] = {a_arr[u].x, a_arr[u].y, a_arr[u].z, a_arr[u].w};
                const int32_t bv[4] = {b_arr[u].x, b_arr[u].y, b_arr[u].z, b_arr[u].w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        psum[i][j] = dot4_i8(av[i], bv[j], psum[i][j]);
                    }
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(static_cast<float>(psum[i][j]), sav[i] * sbv[j], acc[i][j]);
                }
            }
            nvfp4_sched_barrier();
        }
    };

    if (nt > 0) {
        int4 ra;
        float rda;
        uint2 rb_raw;
        uint8_t rbs;

        load_tile(0, ra, rda, rb_raw, rbs);
        store_tile(0, ra, rda, rb_raw, rbs);
        nvfp4_lds_barrier();

        for (int t = 0; t + 1 < nt; ++t) {
            const int buf = t & 1;
            const int nbuf = buf ^ 1;
            load_tile((t + 1) * BK16, ra, rda, rb_raw, rbs);
            compute_tile(buf);
            store_tile(nbuf, ra, rda, rb_raw, rbs);
            nvfp4_lds_barrier();
        }
        compute_tile((nt - 1) & 1);
    }

    const float gscale = 0.5f * w_global_scale[0];
    float col_bias[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = n0 + n_lo + j;
        col_bias[j] = (col < N && bias) ? load_scalar(bias, bias_code, col) : 0.0f;
    }

    const bool out_aligned = (reinterpret_cast<uintptr_t>(out) & (sizeof(OutT) * 4 - 1)) == 0;
    const bool full_n = out_aligned && (n0 + n_lo + 4 <= N) && ((N & 3) == 0);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m0 + m_lo + i;
        if (row >= M) continue;
        OutT* crow = out + static_cast<int64_t>(row) * N;
        float ov[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ov[j] = fmaf(acc[i][j], gscale, col_bias[j]);
        }
        if (full_n) {
            nvfp4_store4(crow + n0 + n_lo, ov[0], ov[1], ov[2], ov[3]);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + n_lo + j;
                if (col < N) crow[col] = nvfp4_cast_out<OutT>(ov[j]);
            }
        }
    }
}

template <bool HI_FIRST, typename OutT>
static void launch_nvfp4_w4a8_impl(
    const int4* act_q8, const float* act_d16, const uint8_t* qw,
    const float* w_global_scale, const uint8_t* w_block_scales,
    const void* bias, int bias_code, OutT* out, int M, int N, int K, hipStream_t stream) {
    if (M <= kNvfp4GemvMaxM) {
        dim3 grid((N + kNvfp4GemvWaves - 1) / kNvfp4GemvWaves);
        nvfp4_w4a8_gemv_kernel<HI_FIRST, OutT>
            <<<grid, kWave * kNvfp4GemvWaves, 0, stream>>>(
                act_q8, act_d16, qw, w_global_scale, w_block_scales, bias, bias_code, out, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        nvfp4_w4a8_gemm_64x64_kernel<HI_FIRST, OutT>
            <<<grid, 256, 0, stream>>>(
                act_q8, act_d16, qw, w_global_scale, w_block_scales, bias, bias_code, out, M, N, K);
    }
}

}  // namespace comfy::hip_backend

extern "C" void launch_nvfp4_w4a8_linear_kernel(
    const void* x, int in_code, const void* qw, const void* w_global_scale,
    const void* w_block_scales, const void* bias, int bias_code, void* act_q8,
    void* act_d16, void* out, int out_code, int M, int N, int K, bool hi_first,
    hipStream_t stream) {

    using namespace comfy::hip_backend;
    if (M == 0 || N == 0) return;
    if (K % 16 != 0) {
        throw std::runtime_error("nvfp4_w4a8_linear: K must be divisible by 16");
    }

    const int64_t total_blocks = static_cast<int64_t>(M) * (K / 16);
    if (total_blocks > 0) {
        const unsigned int q_blocks = static_cast<unsigned int>((total_blocks + 15) / 16);
        nvfp4_quant_act_q8_16_kernel<<<q_blocks, 256, 0, stream>>>(
            x, in_code, static_cast<int32_t*>(act_q8), static_cast<float*>(act_d16), total_blocks);
    }

    const int4* aq = static_cast<const int4*>(act_q8);
    const float* ad = static_cast<const float*>(act_d16);
    const uint8_t* qw_u8 = static_cast<const uint8_t*>(qw);
    const float* gsc = static_cast<const float*>(w_global_scale);
    const uint8_t* bsc = static_cast<const uint8_t*>(w_block_scales);

#define CK_NVFP4_W4A8_DISPATCH(OutT)                                                              \
    do {                                                                                          \
        if (hi_first) {                                                                           \
            launch_nvfp4_w4a8_impl<true, OutT>(aq, ad, qw_u8, gsc, bsc, bias, bias_code,          \
                                               static_cast<OutT*>(out), M, N, K, stream);         \
        } else {                                                                                  \
            launch_nvfp4_w4a8_impl<false, OutT>(aq, ad, qw_u8, gsc, bsc, bias, bias_code,         \
                                                static_cast<OutT*>(out), M, N, K, stream);        \
        }                                                                                         \
    } while (0)

    if (out_code == kBF16) {
        CK_NVFP4_W4A8_DISPATCH(__bf16);
    } else if (out_code == kF16) {
        CK_NVFP4_W4A8_DISPATCH(__half);
    } else if (out_code == kF32) {
        CK_NVFP4_W4A8_DISPATCH(float);
    } else {
        throw std::runtime_error("nvfp4_w4a8_linear: unsupported output dtype");
    }
#undef CK_NVFP4_W4A8_DISPATCH
}
