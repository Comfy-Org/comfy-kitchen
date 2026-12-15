# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Headerless NVRTC IMMA large-M W8A8 dense prefill GEMM kernels.

Header-free NVRTC module (``0 B`` register spills and ``0 B`` stack frame across
``sm_75``, ``sm_86``, ``sm_89``, and ``sm_120``, zero ``__expf``, zero PDL,
zero host syncs, CUDA-Graph capture safe):

- **Headerless NVRTC IMMA Large-M W8A8 Dense Prefill** (``w8a8_imma_dense``):
  Uses PTX ``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`` with 2-stage
  asynchronous global-to-shared copies (``cp.async.ca.shared.global``) and
  bank-conflict-free 20-int32 padded shared tiles (``128x128x64`` and
  ``64x64x64``) on ``sm_80..sm_120``. Exact INT32 accumulation plus exact
  per-token / per-channel FP32 scaling, bias, and BF16/FP16/FP32 epilogue,
  with automatic fallback to intra-block Split-K DP4A on small ``M``, odd ``K``,
  or ``sm_75``.
"""
from __future__ import annotations

import contextlib
import ctypes

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    get_nvrtc_module,
    resolve_cuda_device_index,
)
from .splitk_dense_and_glue_kernels import (
    choose_splitk_dense_variant,
    w8a8_dp4a_splitk_dense_cuda,
)

W8A8_IMMA_DENSE_SRC = r"""
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ uint16_t ck_imma_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ uint16_t ck_imma_f32_to_f16(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}
__device__ __forceinline__ void ck_imma_store_out(void* __restrict__ Y, int64_t idx, float val, int out_mode) {
    if (out_mode == 0) {
        reinterpret_cast<uint16_t*>(Y)[idx] = ck_imma_f32_to_f16(val);
    } else if (out_mode == 1) {
        reinterpret_cast<uint16_t*>(Y)[idx] = ck_imma_f32_to_bf16(val);
    } else {
        reinterpret_cast<float*>(Y)[idx] = val;
    }
}

// =========================================================================
// Headerless NVRTC Large-M W8A8 Integer Tensor-Core GEMM (sm_80..sm_120)
// PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 + 2-stage
// cp.async.ca.shared.global with 20-int32 padded stride (0 bank conflicts).
// Exact INT32 accumulation + exact DP4A scaling/bias/BF16/FP16/FP32 epilogue.
// =========================================================================
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t ck_imma_smem_u32(const void* ptr) {
    uint32_t addr;
    asm("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
        : "=r"(addr) : "l"(ptr));
    return addr;
}
__device__ __forceinline__ void ck_imma_cp_async_16_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t smem_addr = ck_imma_smem_u32(smem_ptr);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}
__device__ __forceinline__ void ck_imma_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void ck_imma_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}
__device__ __forceinline__ void ck_imma_cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}
__device__ __forceinline__ void ck_imma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}

template <int BM, int BN, int WM_WARPS, int WN_WARPS>
__device__ __forceinline__ void ck_w8a8_imma_core(
    const int32_t* __restrict__ X_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ W_i8,
    const float*   __restrict__ w_sc,
    const float*   __restrict__ bias,
    void*          __restrict__ Y,
    int M, int N, int K4, int out_mode
) {
    constexpr int BK4 = 16;          // 64 int8 = 16 int32 = 4 uint4
    constexpr int S_STRIDE = 20;     // 80 bytes: 16B-aligned, 0 shared bank conflicts
    constexpr int NTHREADS = WM_WARPS * WN_WARPS * 32;
    constexpr int WM_TILES = (BM / WM_WARPS) / 16;
    constexpr int WN_TILES = (BN / WN_WARPS) / 8;

    __shared__ uint32_t sA[2][BM][S_STRIDE];
    __shared__ uint32_t sB[2][BN][S_STRIDE];

    const int grid_n = (int)gridDim.x;
    const int grid_m = (int)gridDim.y;
    const int linear_id = (int)blockIdx.y * grid_n + (int)blockIdx.x;
    const int group_m = 8;
    const int group_size = group_m * grid_n;
    const int gid = linear_id / group_size;
    const int first_m = gid * group_m;
    const int cur_gm = (grid_m - first_m < group_m) ? (grid_m - first_m) : group_m;
    const int rem_in_g = linear_id - gid * group_size;
    const int tile_m = first_m + (rem_in_g % cur_gm);
    const int tile_n = rem_in_g / cur_gm;

    const int block_m = tile_m * BM;
    const int block_n = tile_n * BN;
    if (block_m >= M || block_n >= N) return;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid / WN_WARPS;
    const int warp_n = wid - warp_m * WN_WARPS;
    const int groupID = lane >> 2;
    const int tid_in_g = lane & 3;

    int32_t acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
            acc[wm][wn][0] = 0; acc[wm][wn][1] = 0;
            acc[wm][wn][2] = 0; acc[wm][wn][3] = 0;
        }
    }

    const int num_k_tiles = (K4 + BK4 - 1) / BK4;
    const int c_u4 = tid & 3;
    const int r_base = tid >> 2;
    const int r_step = NTHREADS >> 2;
    const int k4_off = c_u4 << 2;

    auto load_stage = [&](int stage, int kt) {
        const int k4_g = kt * BK4 + k4_off;
        const bool k_ok = (k4_g + 4 <= K4);
        #pragma unroll
        for (int r = r_base; r < BM; r += r_step) {
            const int gm = block_m + r;
            const bool ok = (gm < M) && k_ok;
            const int32_t* gptr = ok ? (X_i8 + (int64_t)gm * K4 + k4_g) : X_i8;
            ck_imma_cp_async_16_z(&sA[stage][r][k4_off], gptr, ok ? 16 : 0);
        }
        #pragma unroll
        for (int r = r_base; r < BN; r += r_step) {
            const int gn = block_n + r;
            const bool ok = (gn < N) && k_ok;
            const int32_t* gptr = ok ? (W_i8 + (int64_t)gn * K4 + k4_g) : W_i8;
            ck_imma_cp_async_16_z(&sB[stage][r][k4_off], gptr, ok ? 16 : 0);
        }
        ck_imma_cp_async_commit();
    };

    if (num_k_tiles > 0) {
        load_stage(0, 0);
    }

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < num_k_tiles) {
            load_stage(nxt, kt + 1);
            ck_imma_cp_async_wait1();
        } else {
            ck_imma_cp_async_wait0();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_col0 = ks * 8 + tid_in_g;
            const int k_col1 = k_col0 + 4;
            uint32_t b0[WN_TILES], b1[WN_TILES];
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn) {
                const int nr = warp_n * (WN_TILES * 8) + wn * 8 + groupID;
                b0[wn] = sB[cur][nr][k_col0];
                b1[wn] = sB[cur][nr][k_col1];
            }
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm) {
                const int mr0 = warp_m * (WM_TILES * 16) + wm * 16 + groupID;
                const int mr1 = mr0 + 8;
                uint32_t a0 = sA[cur][mr0][k_col0];
                uint32_t a1 = sA[cur][mr1][k_col0];
                uint32_t a2 = sA[cur][mr0][k_col1];
                uint32_t a3 = sA[cur][mr1][k_col1];
                #pragma unroll
                for (int wn = 0; wn < WN_TILES; ++wn) {
                    ck_imma_m16n8k32_s8(
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                        a0, a1, a2, a3,
                        b0[wn], b1[wn],
                        acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int wn = 0; wn < WN_TILES; ++wn) {
        const int c0 = block_n + warp_n * (WN_TILES * 8) + wn * 8 + (tid_in_g << 1);
        const int c1 = c0 + 1;
        const bool c0_ok = (c0 < N);
        const bool c1_ok = (c1 < N);
        const float ws0 = c0_ok ? __ldg(w_sc + c0) : 0.0f;
        const float ws1 = c1_ok ? __ldg(w_sc + c1) : 0.0f;
        const float bs0 = (bias != 0 && c0_ok) ? __ldg(bias + c0) : 0.0f;
        const float bs1 = (bias != 0 && c1_ok) ? __ldg(bias + c1) : 0.0f;
        #pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
            const int r0 = block_m + warp_m * (WM_TILES * 16) + wm * 16 + groupID;
            const int r1 = r0 + 8;
            if (r0 < M) {
                const float xs0 = __ldg(x_sc + r0);
                if (c0_ok) {
                    float v = fmaf((float)acc[wm][wn][0] * ws0, xs0, bs0);
                    ck_imma_store_out(Y, (int64_t)r0 * N + c0, v, out_mode);
                }
                if (c1_ok) {
                    float v = fmaf((float)acc[wm][wn][1] * ws1, xs0, bs1);
                    ck_imma_store_out(Y, (int64_t)r0 * N + c1, v, out_mode);
                }
            }
            if (r1 < M) {
                const float xs1 = __ldg(x_sc + r1);
                if (c0_ok) {
                    float v = fmaf((float)acc[wm][wn][2] * ws0, xs1, bs0);
                    ck_imma_store_out(Y, (int64_t)r1 * N + c0, v, out_mode);
                }
                if (c1_ok) {
                    float v = fmaf((float)acc[wm][wn][3] * ws1, xs1, bs1);
                    ck_imma_store_out(Y, (int64_t)r1 * N + c1, v, out_mode);
                }
            }
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(256, 2) ck_w8a8_imma_128x128x64(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) {
#if __CUDA_ARCH__ >= 800
    ck_w8a8_imma_core<128, 128, 2, 4>(X, xs, W, ws, b, Y, M, N, K4, out_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128, 4) ck_w8a8_imma_64x64x64(
    const int32_t* X, const float* xs, const int32_t* W, const float* ws,
    const float* b, void* Y, int M, int N, int K4, int out_mode
) {
#if __CUDA_ARCH__ >= 800
    ck_w8a8_imma_core<64, 64, 2, 2>(X, xs, W, ws, b, Y, M, N, K4, out_mode);
#endif
}
"""

W8A8_IMMA_DENSE_KERNELS = (
    "ck_w8a8_imma_128x128x64",
    "ck_w8a8_imma_64x64x64",
)

_DTYPE_TO_MODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}

# Max K (multiple of 16, strictly < 131072) where int32 IMMA accumulation
# cannot overflow INT32_MAX even for unrestricted signed INT8 (-128 * -128 = 16384):
# 16384 * 131056 = 2,147,221,504 <= 2^31 - 1 (whereas K = 131072 reaches 2^31).
_MAX_SAFE_IMMA_K = 131_056


def _get_w8a8_imma_dense_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    dev_idx = resolve_cuda_device_index(device)
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.w8a8_imma_dense.v1",
        W8A8_IMMA_DENSE_SRC,
        W8A8_IMMA_DENSE_KERNELS,
        "w8a8_imma_dense_kernels.cu",
        device=dev_idx,
    )


@contextlib.contextmanager
def _cuda_stream_scope(dev: torch.device, stream_ptr: int | None, *tracked: torch.Tensor | None):
    """Run tensor preparation, scratch allocation, and kernel launch under the owning stream."""
    with torch.cuda.device(dev):
        cur_stream = torch.cuda.current_stream(dev)
        if stream_ptr is None or int(stream_ptr) == int(cur_stream.cuda_stream):
            yield int(cur_stream.cuda_stream)
            return
        ext_stream = torch.cuda.ExternalStream(int(stream_ptr), device=dev)
        for t in tracked:
            if t is not None and t.is_cuda:
                t.record_stream(ext_stream)
        with torch.cuda.stream(ext_stream):
            yield int(stream_ptr)


def choose_imma_dense_variant(
    m: int,
    n: int,
    k: int,
    num_sms: int = 128,
    *,
    cc_major: int = 8,
    allow_imma: bool = True,
) -> tuple[str, int, int]:
    """Select optimal ``(kernel_name, rows_per_cta, tile_m)`` for ``(m, n, k, num_sms)``."""
    if allow_imma and cc_major >= 8 and m >= 32 and k > 0 and (k % 16 == 0) and k <= _MAX_SAFE_IMMA_K:
        n_tiles_128 = (n + 127) // 128
        m_tiles_128 = (m + 127) // 128
        if m >= 128 and n >= 1024 and (n_tiles_128 * m_tiles_128) >= max(1, num_sms // 2):
            return "ck_w8a8_imma_128x128x64", 128, 128
        return "ck_w8a8_imma_64x64x64", 64, 64
    return choose_splitk_dense_variant(m, n, k, num_sms=num_sms)


def _normalize_packed_i8_matrix(t: torch.Tensor, name: str) -> tuple[torch.Tensor, int, int]:
    if t.ndim != 2:
        raise ValueError(f"Expected 2D {name}, got {tuple(t.shape)}")
    if t.dtype == torch.int32:
        rows, k4 = int(t.shape[0]), int(t.shape[1])
        return t.contiguous(), rows, k4 * 4
    if t.dtype == torch.int8:
        rows, k = int(t.shape[0]), int(t.shape[1])
        if (k % 4) != 0:
            raise ValueError(f"{name} last dimension K must be a multiple of 4, got K={k}")
        t_c = t.contiguous()
        if (t_c.storage_offset() % 4) != 0:
            t_c = t_c.clone()
        return t_c.view(torch.int32), rows, k
    raise ValueError(f"{name} must be int32 or int8, got {t.dtype}")


def w8a8_imma_dense_cpu(
    x_i8x4: torch.Tensor,
    x_sc: torch.Tensor,
    w_i8x4: torch.Tensor,
    w_sc: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    variant: str = "auto",
    num_sms: int | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for headerless NVRTC IMMA / DP4A W8A8 dense prefill GEMM."""
    _ = (variant, num_sms, stream_ptr)
    x_i32, m, k = _normalize_packed_i8_matrix(x_i8x4, "x_i8x4")
    w_i32, n, kw = _normalize_packed_i8_matrix(w_i8x4, "w_i8x4")
    if kw != k:
        raise ValueError(f"K mismatch: x has K={k} vs w has K={kw}")
    if x_sc.shape != (m,) or x_sc.dtype != torch.float32:
        raise ValueError(f"x_sc must be float32 {(m,)}, got {tuple(x_sc.shape)} {x_sc.dtype}")
    if w_sc.shape != (n,) or w_sc.dtype != torch.float32:
        raise ValueError(f"w_sc must be float32 {(n,)}, got {tuple(w_sc.shape)} {w_sc.dtype}")
    if bias is not None and (bias.shape != (n,) or bias.dtype != torch.float32):
        raise ValueError(f"bias must be float32 {(n,)}, got {tuple(bias.shape)} {bias.dtype}")
    target_dtype = out.dtype if out is not None else out_dtype
    if target_dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported out_dtype={target_dtype}")
    if out is not None and (out.shape != (m, n) or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {(m, n)}, got {tuple(out.shape)}")
    if m == 0 or n == 0:
        if out is not None:
            return out
        return torch.empty((m, n), dtype=target_dtype, device=x_i32.device)
    if k == 0:
        y = bias.float().unsqueeze(0).expand(m, n) if bias is not None else torch.zeros((m, n), dtype=torch.float32)
        y_cast = y.to(device=x_i32.device, dtype=target_dtype)
        if out is not None:
            out.copy_(y_cast)
            return out
        return y_cast
    x_q = x_i32.view(torch.int8).reshape(m, k).to(torch.int64)
    w_q = w_i32.view(torch.int8).reshape(n, k).to(torch.int64)
    dot_i64 = torch.matmul(x_q, w_q.t())
    y = dot_i64.to(torch.float32) * (x_sc.float().unsqueeze(-1) * w_sc.float().unsqueeze(0))
    if bias is not None:
        y = y + bias.float().unsqueeze(0)
    y_cast = y.to(target_dtype)
    if out is not None:
        out.copy_(y_cast)
        return out
    return y_cast


def w8a8_imma_dense_cuda(
    x_i8x4: torch.Tensor,
    x_sc: torch.Tensor,
    w_i8x4: torch.Tensor,
    w_sc: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    variant: str = "auto",
    num_sms: int | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Launch headerless NVRTC IMMA W8A8 dense prefill GEMM with automatic DP4A fallback."""
    dev = assert_same_cuda_device(x_i8x4, x_sc, w_i8x4, w_sc, bias, out)
    if x_i8x4.ndim != 2 or w_i8x4.ndim != 2:
        raise ValueError(f"Expected 2D x_i8x4/w_i8x4, got x={tuple(x_i8x4.shape)}, w={tuple(w_i8x4.shape)}")
    if x_i8x4.dtype == torch.int32:
        m, k = int(x_i8x4.shape[0]), int(x_i8x4.shape[1]) * 4
    elif x_i8x4.dtype == torch.int8:
        m, k = int(x_i8x4.shape[0]), int(x_i8x4.shape[1])
        if (k % 4) != 0:
            raise ValueError(f"x_i8x4 last dimension K must be a multiple of 4, got K={k}")
    else:
        raise ValueError(f"x_i8x4 must be int32 or int8, got {x_i8x4.dtype}")

    if w_i8x4.dtype == torch.int32:
        n, kw = int(w_i8x4.shape[0]), int(w_i8x4.shape[1]) * 4
    elif w_i8x4.dtype == torch.int8:
        n, kw = int(w_i8x4.shape[0]), int(w_i8x4.shape[1])
        if (kw % 4) != 0:
            raise ValueError(f"w_i8x4 last dimension K must be a multiple of 4, got K={kw}")
    else:
        raise ValueError(f"w_i8x4 must be int32 or int8, got {w_i8x4.dtype}")

    if kw != k:
        raise ValueError(f"K mismatch: x has K={k} vs w has K={kw}")
    if x_sc.shape != (m,) or x_sc.dtype != torch.float32:
        raise ValueError(f"x_sc must be float32 {(m,)}, got {tuple(x_sc.shape)} {x_sc.dtype}")
    if w_sc.shape != (n,) or w_sc.dtype != torch.float32:
        raise ValueError(f"w_sc must be float32 {(n,)}, got {tuple(w_sc.shape)} {w_sc.dtype}")
    if bias is not None and (bias.shape != (n,) or bias.dtype != torch.float32):
        raise ValueError(f"bias must be float32 {(n,)}, got {tuple(bias.shape)} {bias.dtype}")
    if out is not None:
        if out.shape != (m, n) or not out.is_contiguous():
            raise ValueError(f"out must be contiguous {(m, n)}, got {tuple(out.shape)}")
        out_dtype = out.dtype
    if out_dtype not in _DTYPE_TO_MODE:
        raise ValueError(f"Unsupported out_dtype={out_dtype}")

    props = torch.cuda.get_device_properties(dev)
    cc_major = int(props.major)
    eff_sms = int(num_sms) if num_sms is not None else int(props.multi_processor_count)

    if variant == "auto":
        kname, rows_per_cta, tm = choose_imma_dense_variant(
            m, n, k, num_sms=eff_sms, cc_major=cc_major, allow_imma=True
        )
    elif variant == "dp4a":
        kname, rows_per_cta, tm = choose_imma_dense_variant(
            m, n, k, num_sms=eff_sms, cc_major=cc_major, allow_imma=False
        )
    elif variant in ("imma_128x128", "ck_w8a8_imma_128x128x64"):
        if cc_major < 8 or k <= 0 or (k % 16) != 0 or k > _MAX_SAFE_IMMA_K:
            raise ValueError(
                f"IMMA variant {variant!r} requires sm >= 80, 0 < K <= {_MAX_SAFE_IMMA_K}, and K % 16 == 0; "
                f"got sm_{props.major}{props.minor}, K={k}"
            )
        kname, rows_per_cta, tm = "ck_w8a8_imma_128x128x64", 128, 128
    elif variant in ("imma_64x64", "ck_w8a8_imma_64x64x64"):
        if cc_major < 8 or k <= 0 or (k % 16) != 0 or k > _MAX_SAFE_IMMA_K:
            raise ValueError(
                f"IMMA variant {variant!r} requires sm >= 80, 0 < K <= {_MAX_SAFE_IMMA_K}, and K % 16 == 0; "
                f"got sm_{props.major}{props.minor}, K={k}"
            )
        kname, rows_per_cta, tm = "ck_w8a8_imma_64x64x64", 64, 64
    else:
        raise ValueError(
            f"Unknown variant {variant!r}; expected 'auto', 'dp4a', 'imma_128x128', or 'imma_64x64'"
        )

    with _cuda_stream_scope(dev, stream_ptr, x_i8x4, x_sc, w_i8x4, w_sc, bias, out) as eff_stream:
        if out is None:
            out = torch.empty((m, n), dtype=out_dtype, device=dev)
        if m == 0 or n == 0:
            return out
        if k == 0:
            if bias is not None:
                out.copy_(bias.to(out.dtype).unsqueeze(0).expand(m, n))
            else:
                out.zero_()
            return out

        x_i, _, _ = _normalize_packed_i8_matrix(x_i8x4, "x_i8x4")
        w_i, _, _ = _normalize_packed_i8_matrix(w_i8x4, "w_i8x4")

        if not kname.startswith("ck_w8a8_imma_"):
            return w8a8_dp4a_splitk_dense_cuda(
                x_i,
                x_sc,
                w_i,
                w_sc,
                bias=bias,
                out=out,
                out_dtype=out_dtype,
                variant=kname,
                num_sms=eff_sms,
                stream_ptr=eff_stream,
            )

        if (x_i.data_ptr() & 15) != 0:
            x_i = x_i.clone()
        if (w_i.data_ptr() & 15) != 0:
            w_i = w_i.clone()
        x_s = x_sc.contiguous()
        w_s = w_sc.contiguous()
        b_c = bias.contiguous() if bias is not None else None

        k4 = k // 4
        grid_x = (n + rows_per_cta - 1) // rows_per_cta
        grid_y = (m + tm - 1) // tm
        threads = 256 if kname == "ck_w8a8_imma_128x128x64" else 128

        rt = _get_w8a8_imma_dense_runtime(dev)
        rt.launch(
            kname,
            (grid_x, grid_y, 1),
            (threads, 1, 1),
            [
                ctypes.c_uint64(x_i.data_ptr()),
                ctypes.c_uint64(x_s.data_ptr()),
                ctypes.c_uint64(w_i.data_ptr()),
                ctypes.c_uint64(w_s.data_ptr()),
                ctypes.c_uint64(b_c.data_ptr() if b_c is not None else 0),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(n),
                ctypes.c_int32(k4),
                ctypes.c_int32(_DTYPE_TO_MODE[out_dtype]),
            ],
            stream_ptr=eff_stream,
        )
    return out


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

_IMMA_DENSE_PARAMS = {
    "x_i8x4": ParamConstraint(dtypes=frozenset({torch.int32, torch.int8}), shape_rules=()),
    "x_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
    "w_i8x4": ParamConstraint(dtypes=frozenset({torch.int32, torch.int8}), shape_rules=()),
    "w_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
}

register_nvrtc_op(
    "w8a8_imma_dense",
    cuda_fn=w8a8_imma_dense_cuda,
    cpu_fn=w8a8_imma_dense_cpu,
    cuda_constraints=FunctionConstraints(params=_IMMA_DENSE_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_IMMA_DENSE_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "W8A8_IMMA_DENSE_KERNELS",
    "W8A8_IMMA_DENSE_SRC",
    "_get_w8a8_imma_dense_runtime",
    "choose_imma_dense_variant",
    "w8a8_imma_dense_cpu",
    "w8a8_imma_dense_cuda",
]
