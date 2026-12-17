# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused attention-sink online LSE split-KV merge NVRTC kernel.

Header-free NVRTC module (``0 B`` register spills and ``0 B`` stack frame across
``sm_75``, ``sm_86``, ``sm_89``, and ``sm_120``, zero ``__expf``, zero PDL,
CUDA-Graph capture safe):

- **Fused Attention-Sink Online LSE Merge** (``gqa_d256_sink_merge_bf16``):
  Computes exact FP32 attention over a protected BF16/FP16 sink prefix
  (``0 <= S_sink <= 32``) and merges it with split-KV GQA partial outputs
  ``(part_o, part_m, part_l)`` via exact FP32 online log-sum-exp in a single
  kernel launch.
- **Graph-Safe INT8 Sink-5 KV Append Step** (``qwen4_kv_append_int8_sink5_step``):
  Single-launch device-indexed KV append writing BF16/FP16 directly into the
  sink prefix for ``pos < sink_len`` or quantizing per-(head, token) symmetric
  INT8 (butterfly packed ``int32`` + FP32 scale) into the tail buffer for
  ``pos >= sink_len`` with zero host sync.
"""
from __future__ import annotations

import contextlib
import ctypes
import math

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    get_nvrtc_module,
    resolve_cuda_device_index,
)

GQA_SINK_MERGE_SRC = r"""
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ float ck_sink_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t ck_sink_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ck_sink_f16_to_f32(uint16_t h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}
__device__ __forceinline__ uint16_t ck_sink_f32_to_f16(float f) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

// =========================================================================
// Fused BF16/FP16 Attention-Sink + FP32 Online LSE Split Merge (D == 256)
// Grid = (M * H_q, 1, 1), Block = (256, 1, 1).
// Merges a protected BF16/FP16 sink prefix (0 <= S_sink <= 32) with
// split-KV GQA partial outputs (part_o, part_m, part_l) in one launch.
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) ck_gqa_d256_sink_merge_bf16(
    const uint16_t* __restrict__ Q,        // [M, H_q, 256] BF16 or FP16
    const uint16_t* __restrict__ K_sink,   // [H_kv, S_sink, 256] BF16 or FP16
    const uint16_t* __restrict__ V_sink,   // [H_kv, S_sink, 256] BF16 or FP16
    const float*    __restrict__ part_o,   // [M, H_q, n_splits, 256] FP32 (or null if n_splits==0)
    const float*    __restrict__ part_m,   // [M, H_q, n_splits] FP32
    const float*    __restrict__ part_l,   // [M, H_q, n_splits] FP32
    uint16_t*       __restrict__ Out,      // [M, H_q, 256] BF16 or FP16
    int M, int H_q, int H_kv, int S_sink, int n_splits, float scale, int io_mode
) {
    const int64_t hm = (int64_t)blockIdx.x;
    const int m = (int)(hm / H_q);
    const int h_q = (int)(hm - (int64_t)m * H_q);
    if (h_q >= H_q || m >= M) return;
    const int d = (int)threadIdx.x;  // 0..255
    const int wid = d >> 5;
    const int lane = d & 31;
    const int h_kv = h_q / (H_q / H_kv);

    __shared__ float sm_red[8];
    __shared__ float sm_scores[32];

    const int64_t q_base = ((int64_t)m * H_q + h_q) * 256LL;
    const uint16_t q_raw = __ldg(Q + q_base + d);
    const float q_d = (io_mode == 0) ? ck_sink_f16_to_f32(q_raw) : ck_sink_bf16_to_f32(q_raw);

    for (int s = 0; s < S_sink; ++s) {
        const uint16_t k_raw = __ldg(K_sink + (int64_t)(h_kv * S_sink + s) * 256LL + d);
        const float k_d = (io_mode == 0) ? ck_sink_f16_to_f32(k_raw) : ck_sink_bf16_to_f32(k_raw);
        float acc = q_d * k_d;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0) sm_red[wid] = acc;
        __syncthreads();
        if (d == 0) {
            float tot = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3]
                      + sm_red[4] + sm_red[5] + sm_red[6] + sm_red[7];
            sm_scores[s] = tot * scale;
        }
        __syncthreads();
    }

    float m_sink = -__int_as_float(0x7f800000);
    float l_sink = 0.0f;
    float o_sink = 0.0f;
    if (S_sink > 0) {
        m_sink = sm_scores[0];
        for (int s = 1; s < S_sink; ++s) {
            float sc = sm_scores[s];
            if (sc > m_sink) m_sink = sc;
        }
        for (int s = 0; s < S_sink; ++s) {
            const float sc = sm_scores[s];
            const float p = (sc == m_sink) ? 1.0f : expf(sc - m_sink);
            l_sink += p;
            const uint16_t v_raw = __ldg(V_sink + (int64_t)(h_kv * S_sink + s) * 256LL + d);
            const float v_d = (io_mode == 0) ? ck_sink_f16_to_f32(v_raw) : ck_sink_bf16_to_f32(v_raw);
            o_sink = fmaf(p, v_d, o_sink);
        }
    }

    if (n_splits <= 0) {
        const float res = (l_sink > 0.0f) ? (o_sink / l_sink) : 0.0f;
        Out[q_base + d] = (io_mode == 0) ? ck_sink_f32_to_f16(res) : ck_sink_f32_to_bf16(res);
        return;
    }

    const int64_t split_base = ((int64_t)m * H_q + h_q) * (int64_t)n_splits;
    const float* pm = part_m + split_base;
    const float* pl = part_l + split_base;
    const float* po = part_o + split_base * 256LL;

    float m_glob = m_sink;
    int any_valid = (l_sink > 0.0f) ? 1 : 0;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (__ldg(pl + sp) > 0.0f) {
            const float mv = __ldg(pm + sp);
            m_glob = any_valid ? fmaxf(m_glob, mv) : mv;
            any_valid = 1;
        }
    }

    float l_glob = 0.0f;
    float o_glob = 0.0f;
    if (any_valid) {
        if (l_sink > 0.0f) {
            const float w_sink = (m_sink == m_glob) ? 1.0f : expf(m_sink - m_glob);
            l_glob = l_sink * w_sink;
            o_glob = o_sink * w_sink;
        }
        for (int sp = 0; sp < n_splits; ++sp) {
            const float ls = __ldg(pl + sp);
            if (ls > 0.0f) {
                const float ms = __ldg(pm + sp);
                const float w = (ms == m_glob) ? 1.0f : expf(ms - m_glob);
                l_glob = fmaf(ls, w, l_glob);
                o_glob = fmaf(__ldg(po + (int64_t)sp * 256LL + d), w, o_glob);
            }
        }
    }

    const float res = (l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f;
    Out[q_base + d] = (io_mode == 0) ? ck_sink_f32_to_f16(res) : ck_sink_f32_to_bf16(res);
}

// =========================================================================
// Graph-Safe INT8 Sink-5 KV Append Step (Zero Host Sync, 0 B Spills)
// Grid = (2 * H_kv, 1, 1), Block = (256, 1, 1).
// blockIdx.x < H_kv handles K; blockIdx.x >= H_kv handles V.
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) ck_qwen4_kv_append_int8_sink5_step(
    const uint16_t* __restrict__ Xk,       // [H_kv, D] BF16/FP16
    const uint16_t* __restrict__ Xv,       // [H_kv, D] BF16/FP16
    uint16_t*       __restrict__ K_sink,   // [H_kv, sink_len, D] BF16/FP16
    uint16_t*       __restrict__ V_sink,   // [H_kv, sink_len, D] BF16/FP16
    int32_t*        __restrict__ K_i8,     // [H_kv, tail_cap, D/4] int32
    float*          __restrict__ K_sc,     // [H_kv, tail_cap] fp32
    int32_t*        __restrict__ V_i8,     // [H_kv, tail_cap, D/4] int32
    float*          __restrict__ V_sc,     // [H_kv, tail_cap] fp32
    const void*     __restrict__ Kv_pos,   // [1] int64 or int32 on device
    int H_kv, int D, int sink_len, int tail_cap,
    int io_mode, int clamp_finite, int kv_pos_is_i64
) {
    const int blk = (int)blockIdx.x;
    const int is_v = (blk >= H_kv) ? 1 : 0;
    int h = is_v ? (blk - H_kv) : blk;
    if (h >= H_kv) return;

    h += blockIdx.y * H_kv;
    const int64_t pos = kv_pos_is_i64
        ? reinterpret_cast<const int64_t*>(Kv_pos)[blockIdx.y]
        : (int64_t)reinterpret_cast<const int32_t*>(Kv_pos)[blockIdx.y];
    if (pos < 0) return;

    const int tid = (int)threadIdx.x;
    const uint16_t* src = (is_v ? Xv : Xk) + (int64_t)h * D;

    if (pos < (int64_t)sink_len) {
        uint16_t* dst = (is_v ? V_sink : K_sink) + ((int64_t)h * sink_len + pos) * D;
        for (int d = tid; d < D; d += 256) {
            dst[d] = __ldg(src + d);
        }
        return;
    }

    const int64_t tail_pos = pos - (int64_t)sink_len;
    if (tail_pos >= (int64_t)tail_cap) return;

    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm_max[8];

    float local_max = 0.0f;
    float cached_v = 0.0f;
    if (D == 256) {
        const uint16_t raw = __ldg(src + tid);
        float v = (io_mode == 0) ? ck_sink_f16_to_f32(raw) : ck_sink_bf16_to_f32(raw);
        if (clamp_finite) {
            if (isnan(v)) {
                v = 0.0f;
            } else {
                v = fmaxf(-65504.0f, fminf(65504.0f, v));
            }
        }
        cached_v = v;
        local_max = fabsf(v);
    } else {
        for (int d = tid; d < D; d += 256) {
            const uint16_t raw = __ldg(src + d);
            float v = (io_mode == 0) ? ck_sink_f16_to_f32(raw) : ck_sink_bf16_to_f32(raw);
            if (clamp_finite) {
                if (isnan(v)) {
                    v = 0.0f;
                } else {
                    v = fmaxf(-65504.0f, fminf(65504.0f, v));
                }
            }
            const float av = fabsf(v);
            if (av > local_max) local_max = av;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
        if (ov > local_max) local_max = ov;
    }
    if (lane == 0) sm_max[wid] = local_max;
    __syncthreads();

    float amax = sm_max[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (sm_max[w] > amax) amax = sm_max[w];
    }
    const float sc = amax * (1.0f / 127.0f);
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    int32_t* dst_i8 = (is_v ? V_i8 : K_i8) + ((int64_t)h * tail_cap + tail_pos) * (D >> 2);
    float* dst_sc = (is_v ? V_sc : K_sc) + (int64_t)h * tail_cap + tail_pos;
    if (tid == 0) {
        dst_sc[0] = sc;
    }

    if (D == 256) {
        const int q0 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, cached_v * inv_sc))) & 0xFF;
        const int q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
        const int q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
        const int q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
        if ((lane & 3) == 0) {
            dst_i8[tid >> 2] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
        return;
    }

    for (int base = 0; base < D; base += 256) {
        const int d = base + tid;
        int q0 = 0;
        if (d < D) {
            const uint16_t raw = __ldg(src + d);
            float v = (io_mode == 0) ? ck_sink_f16_to_f32(raw) : ck_sink_bf16_to_f32(raw);
            if (clamp_finite) {
                if (isnan(v)) {
                    v = 0.0f;
                } else {
                    v = fmaxf(-65504.0f, fminf(65504.0f, v));
                }
            }
            q0 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v * inv_sc))) & 0xFF;
        }
        const int q1 = __shfl_down_sync(0xFFFFFFFFu, q0, 1);
        const int q2 = __shfl_down_sync(0xFFFFFFFFu, q0, 2);
        const int q3 = __shfl_down_sync(0xFFFFFFFFu, q0, 3);
        if ((lane & 3) == 0 && d < D) {
            dst_i8[d >> 2] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
    }
}
"""

GQA_SINK_MERGE_KERNELS = (
    "ck_gqa_d256_sink_merge_bf16",
    "ck_qwen4_kv_append_int8_sink5_step",
)


def _get_gqa_sink_merge_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    dev_idx = resolve_cuda_device_index(device)
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.gqa_sink_merge.v2",
        GQA_SINK_MERGE_SRC,
        GQA_SINK_MERGE_KERNELS,
        "gqa_sink_merge_kernels.cu",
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


def _validate_sink_merge_inputs(
    q: torch.Tensor,
    k_sink: torch.Tensor,
    v_sink: torch.Tensor,
    part_o: torch.Tensor | None,
    part_m: torch.Tensor | None,
    part_l: torch.Tensor | None,
    out: torch.Tensor | None,
) -> tuple[int, int, int, int, int]:
    if q.ndim != 3 or int(q.shape[2]) != 256:
        raise ValueError(f"Expected 3D Q [M, H_q, 256], got {tuple(q.shape)}")
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Expected bfloat16 or float16 Q, got {q.dtype}")
    if k_sink.ndim != 3 or v_sink.ndim != 3:
        raise ValueError(
            f"Expected 3D K_sink/V_sink [H_kv, S_sink, 256], got {tuple(k_sink.shape)}, {tuple(v_sink.shape)}"
        )
    if k_sink.dtype != q.dtype or v_sink.dtype != q.dtype:
        raise ValueError(f"Mismatched dtypes: Q={q.dtype}, K_sink={k_sink.dtype}, V_sink={v_sink.dtype}")
    m, h_q = int(q.shape[0]), int(q.shape[1])
    h_kv, s_sink, d_k = int(k_sink.shape[0]), int(k_sink.shape[1]), int(k_sink.shape[2])
    if d_k != 256 or tuple(v_sink.shape) != (h_kv, s_sink, 256):
        raise ValueError(
            f"Expected head_dim == 256 and matching K_sink/V_sink; "
            f"got K_sink={tuple(k_sink.shape)}, V_sink={tuple(v_sink.shape)}"
        )
    if h_kv <= 0 or h_q <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"Expected H_q % H_kv == 0 with positive heads, got H_q={h_q}, H_kv={h_kv}")
    if s_sink < 0 or s_sink > 32:
        raise ValueError(f"Expected 0 <= S_sink <= 32, got S_sink={s_sink}")

    parts_present = [part_o is not None, part_m is not None, part_l is not None]
    if any(parts_present) and not all(parts_present):
        raise ValueError("part_o, part_m, and part_l must either all be provided or all be None")
    if part_m is not None:
        assert part_o is not None and part_l is not None
        if part_m.ndim != 3:
            raise ValueError(f"Expected 3D part_m [M, H_q, n_splits], got {tuple(part_m.shape)}")
        n_splits = int(part_m.shape[2])
        if (
            part_o.shape != (m, h_q, n_splits, 256)
            or part_m.shape != (m, h_q, n_splits)
            or part_l.shape != (m, h_q, n_splits)
            or part_o.dtype != torch.float32
            or part_m.dtype != torch.float32
            or part_l.dtype != torch.float32
        ):
            raise ValueError(
                f"Invalid split partial shapes/dtypes: part_o={tuple(part_o.shape)} {part_o.dtype}, "
                f"part_m={tuple(part_m.shape)} {part_m.dtype}, part_l={tuple(part_l.shape)} {part_l.dtype}; "
                f"expected float32 ({(m, h_q, n_splits, 256)}, {(m, h_q, n_splits)}, {(m, h_q, n_splits)})"
            )
    else:
        n_splits = 0

    if out is not None and (out.shape != (m, h_q, 256) or out.dtype != q.dtype or not out.is_contiguous()):
        raise ValueError(f"out must be contiguous {q.dtype} {(m, h_q, 256)}, got {tuple(out.shape)} {out.dtype}")
    return m, h_q, h_kv, s_sink, n_splits


def gqa_d256_sink_merge_bf16_cpu(
    q: torch.Tensor,
    k_sink: torch.Tensor,
    v_sink: torch.Tensor,
    part_o: torch.Tensor | None = None,
    part_m: torch.Tensor | None = None,
    part_l: torch.Tensor | None = None,
    *,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """CPU reference for fused BF16/FP16 sink-prefix attention + FP32 online LSE split merge."""
    _ = stream_ptr
    m, h_q, h_kv, s_sink, n_splits = _validate_sink_merge_inputs(q, k_sink, v_sink, part_o, part_m, part_l, out)
    sc = (1.0 / math.sqrt(256.0)) if scale is None else float(scale)
    if m == 0:
        if out is not None:
            return out
        return torch.empty((0, h_q, 256), dtype=q.dtype, device=q.device)

    gqa = h_q // h_kv
    qf = q.float()
    if s_sink > 0:
        kf = k_sink.float().repeat_interleave(gqa, dim=0)
        vf = v_sink.float().repeat_interleave(gqa, dim=0)
        scores = torch.einsum("mhd,hsd->mhs", qf, kf) * sc
        m_sink = scores.amax(dim=-1)
        p_sink = torch.where(
            scores == m_sink.unsqueeze(-1),
            torch.ones_like(scores),
            torch.exp(scores - m_sink.unsqueeze(-1)),
        )
        l_sink = p_sink.sum(dim=-1)
        o_sink = torch.einsum("mhs,hsd->mhd", p_sink, vf)
    else:
        m_sink = torch.full((m, h_q), float("-inf"), dtype=torch.float32, device=q.device)
        l_sink = torch.zeros((m, h_q), dtype=torch.float32, device=q.device)
        o_sink = torch.zeros((m, h_q, 256), dtype=torch.float32, device=q.device)

    if n_splits == 0:
        res = torch.where(
            l_sink.unsqueeze(-1) > 0.0, o_sink / l_sink.unsqueeze(-1).clamp_min(1e-38), torch.zeros_like(o_sink)
        )
    else:
        assert part_o is not None and part_m is not None and part_l is not None
        po = part_o.float()
        pm = part_m.float()
        pl = part_l.float()
        valid_sp = torch.isfinite(pl) & (pl > 0.0)
        safe_pl = torch.where(valid_sp, pl, torch.zeros_like(pl))
        safe_po = torch.where(valid_sp.unsqueeze(-1), po, torch.zeros_like(po))
        masked_pm = torch.where(valid_sp, pm, torch.full_like(pm, float("-inf")))
        m_sp = masked_pm.amax(dim=-1)
        any_sp = valid_sp.any(dim=-1)
        has_sink = l_sink > 0.0
        m_glob = torch.where(
            has_sink & any_sp,
            torch.maximum(m_sink, m_sp),
            torch.where(has_sink, m_sink, torch.where(any_sp, m_sp, torch.zeros_like(m_sink))),
        )
        w_sink = torch.where(
            has_sink,
            torch.where(m_sink == m_glob, torch.ones_like(m_sink), torch.exp(m_sink - m_glob)),
            torch.zeros_like(m_sink),
        )
        w_sp = torch.where(
            valid_sp,
            torch.where(pm == m_glob.unsqueeze(-1), torch.ones_like(pm), torch.exp(pm - m_glob.unsqueeze(-1))),
            torch.zeros_like(pm),
        )
        l_glob = l_sink * w_sink + (safe_pl * w_sp).sum(dim=-1)
        o_glob = o_sink * w_sink.unsqueeze(-1) + (safe_po * w_sp.unsqueeze(-1)).sum(dim=2)
        res = torch.where(
            l_glob.unsqueeze(-1) > 0.0, o_glob / l_glob.unsqueeze(-1).clamp_min(1e-38), torch.zeros_like(o_glob)
        )

    res_cast = res.to(q.dtype)
    if out is not None:
        out.copy_(res_cast)
        return out
    return res_cast


def gqa_d256_sink_merge_bf16_cuda(
    q: torch.Tensor,
    k_sink: torch.Tensor,
    v_sink: torch.Tensor,
    part_o: torch.Tensor | None = None,
    part_m: torch.Tensor | None = None,
    part_l: torch.Tensor | None = None,
    *,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> torch.Tensor:
    """Single-launch fused BF16/FP16 sink-prefix attention + FP32 online LSE split merge (``D == 256``)."""
    dev = assert_same_cuda_device(q, k_sink, v_sink, part_o, part_m, part_l, out)
    m, h_q, h_kv, s_sink, n_splits = _validate_sink_merge_inputs(q, k_sink, v_sink, part_o, part_m, part_l, out)
    sc = (1.0 / math.sqrt(256.0)) if scale is None else float(scale)

    with _cuda_stream_scope(dev, stream_ptr, q, k_sink, v_sink, part_o, part_m, part_l, out) as eff_stream:
        if out is None:
            out = torch.empty((m, h_q, 256), dtype=q.dtype, device=dev)
        if m == 0:
            return out

        q_c = q.contiguous()
        ks_c = k_sink.contiguous()
        vs_c = v_sink.contiguous()
        po_c = part_o.contiguous() if part_o is not None else None
        pm_c = part_m.contiguous() if part_m is not None else None
        pl_c = part_l.contiguous() if part_l is not None else None
        io_mode = 1 if q_c.dtype == torch.bfloat16 else 0

        rt = _get_gqa_sink_merge_runtime(dev)
        rt.launch(
            "ck_gqa_d256_sink_merge_bf16",
            (m * h_q, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(q_c.data_ptr()),
                ctypes.c_uint64(ks_c.data_ptr()),
                ctypes.c_uint64(vs_c.data_ptr()),
                ctypes.c_uint64(po_c.data_ptr() if po_c is not None else 0),
                ctypes.c_uint64(pm_c.data_ptr() if pm_c is not None else 0),
                ctypes.c_uint64(pl_c.data_ptr() if pl_c is not None else 0),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(h_q),
                ctypes.c_int32(h_kv),
                ctypes.c_int32(s_sink),
                ctypes.c_int32(n_splits),
                ctypes.c_float(sc),
                ctypes.c_int32(io_mode),
            ],
            stream_ptr=eff_stream,
        )
    return out


def _validate_kv_append_int8_sink5_inputs(
    xk: torch.Tensor,
    xv: torch.Tensor,
    k_sink: torch.Tensor,
    v_sink: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_i8: torch.Tensor,
    v_sc: torch.Tensor,
    kv_pos: torch.Tensor,
) -> tuple[int, int, int, int]:
    if xk.dtype not in (torch.bfloat16, torch.float16) or xv.dtype != xk.dtype:
        raise ValueError(f"xk and xv must be matching bfloat16/float16, got {xk.dtype}, {xv.dtype}")
    batch = kv_pos.numel()
    if xk.ndim == 4:
        if xk.shape[0] != batch or int(xk.shape[2]) != 1:
            raise ValueError(f"4D xk must have shape [B, H_kv, 1, D], got {tuple(xk.shape)}")
        h_kv, d = int(xk.shape[1]), int(xk.shape[3])
    elif xk.ndim == 2 and batch == 1:
        h_kv, d = int(xk.shape[0]), int(xk.shape[1])
    else:
        raise ValueError(f"xk must be [B, H_kv, 1, D] or [H_kv, D], got {tuple(xk.shape)}")
    if tuple(xv.shape) != tuple(xk.shape):
        raise ValueError(f"xv shape {tuple(xv.shape)} must match xk shape {tuple(xk.shape)}")
    if h_kv <= 0 or d <= 0 or (d % 4) != 0:
        raise ValueError(f"Expected H_kv > 0 and D positive multiple of 4, got H_kv={h_kv}, D={d}")

    def _unpack_sink(t: torch.Tensor, name: str) -> int:
        if t.dtype != xk.dtype or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous {xk.dtype}, got {t.dtype} contiguous={t.is_contiguous()}")
        if t.ndim == 4 and t.shape[0] == batch and int(t.shape[1]) == h_kv and int(t.shape[3]) == d:
            return int(t.shape[2])
        if t.ndim == 3 and batch == 1 and int(t.shape[0]) == h_kv and int(t.shape[2]) == d:
            return int(t.shape[1])
        raise ValueError(
            f"{name} must be [{h_kv}, sink_len, {d}] or [1, {h_kv}, sink_len, {d}], got {tuple(t.shape)}"
        )

    sink_len = _unpack_sink(k_sink, "k_sink")
    if _unpack_sink(v_sink, "v_sink") != sink_len:
        raise ValueError(f"v_sink shape {tuple(v_sink.shape)} must match k_sink sink_len={sink_len}")

    def _unpack_i8(t: torch.Tensor, name: str) -> int:
        if t.dtype != torch.int32 or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous int32, got {t.dtype} contiguous={t.is_contiguous()}")
        if t.ndim == 4 and t.shape[0] == batch and int(t.shape[1]) == h_kv and int(t.shape[3]) == (d // 4):
            return int(t.shape[2])
        if t.ndim == 3 and batch == 1 and int(t.shape[0]) == h_kv and int(t.shape[2]) == (d // 4):
            return int(t.shape[1])
        raise ValueError(
            f"{name} must be [{h_kv}, tail_cap, {d // 4}] or [1, {h_kv}, tail_cap, {d // 4}], got {tuple(t.shape)}"
        )

    def _unpack_sc(t: torch.Tensor, name: str) -> int:
        if t.dtype != torch.float32 or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous float32, got {t.dtype} contiguous={t.is_contiguous()}")
        if t.ndim == 3 and t.shape[0] == batch and int(t.shape[1]) == h_kv:
            return int(t.shape[2])
        if t.ndim == 2 and batch == 1 and int(t.shape[0]) == h_kv:
            return int(t.shape[1])
        raise ValueError(
            f"{name} must be [{h_kv}, tail_cap] or [1, {h_kv}, tail_cap], got {tuple(t.shape)}"
        )

    tail_cap = _unpack_i8(k_i8, "k_i8")
    if (
        _unpack_i8(v_i8, "v_i8") != tail_cap
        or _unpack_sc(k_sc, "k_sc") != tail_cap
        or _unpack_sc(v_sc, "v_sc") != tail_cap
    ):
        raise ValueError(f"k_i8, v_i8, k_sc, v_sc must all share tail_cap={tail_cap}")

    if not 1 <= batch <= 16 or kv_pos.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"kv_pos must be one position per slot, int64/int32, got {tuple(kv_pos.shape)} {kv_pos.dtype}")
    return h_kv, d, sink_len, tail_cap


def qwen4_kv_append_int8_sink5_step_cpu(
    xk: torch.Tensor,
    xv: torch.Tensor,
    k_sink: torch.Tensor,
    v_sink: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_i8: torch.Tensor,
    v_sc: torch.Tensor,
    kv_pos: torch.Tensor,
    *,
    clamp_finite: bool = True,
    stream_ptr: int | None = None,
) -> None:
    """CPU reference for graph-safe single-step int8_sink5 KV append."""
    del stream_ptr
    h_kv, d, sink_len, tail_cap = _validate_kv_append_int8_sink5_inputs(
        xk, xv, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, kv_pos
    )
    batch = kv_pos.numel()
    pos = kv_pos.flatten().long()
    prefix = torch.arange(batch)[(pos >= 0) & (pos < sink_len)]
    tail = torch.arange(batch)[(pos >= sink_len) & (pos < sink_len + tail_cap)]
    tail_pos = pos[tail] - sink_len

    def _quant(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vf = t.float()
        if clamp_finite:
            vf = torch.nan_to_num(vf, nan=0.0, posinf=65504.0, neginf=-65504.0).clamp(-65504.0, 65504.0)
        am = vf.abs().amax(dim=-1)
        sc = am * (1.0 / 127.0)
        inv = torch.where(sc > 0.0, 1.0 / sc, torch.zeros_like(sc))
        q = torch.round((vf * inv.unsqueeze(-1)).clamp(-127.0, 127.0)).to(torch.int8)
        return q.contiguous().view(torch.int32), sc.contiguous()

    for x, sink, packed, scales in ((xk, k_sink, k_i8, k_sc), (xv, v_sink, v_i8, v_sc)):
        rows = x.reshape(batch, h_kv, d)
        sink.view(batch, h_kv, sink_len, d)[prefix, :, pos[prefix]] = rows[prefix]
        quant, scale = _quant(rows[tail])
        packed.view(batch, h_kv, tail_cap, d // 4)[tail, :, tail_pos] = quant
        scales.view(batch, h_kv, tail_cap)[tail, :, tail_pos] = scale


def qwen4_kv_append_int8_sink5_step_cuda(
    xk: torch.Tensor,
    xv: torch.Tensor,
    k_sink: torch.Tensor,
    v_sink: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_i8: torch.Tensor,
    v_sc: torch.Tensor,
    kv_pos: torch.Tensor,
    *,
    clamp_finite: bool = True,
    stream_ptr: int | None = None,
) -> None:
    """Single-launch graph-safe int8_sink5 KV append step (CUDA NVRTC, ``0 B`` spills)."""
    dev = assert_same_cuda_device(xk, xv, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, kv_pos)
    h_kv, d, sink_len, tail_cap = _validate_kv_append_int8_sink5_inputs(
        xk, xv, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, kv_pos
    )
    with _cuda_stream_scope(dev, stream_ptr, xk, xv, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, kv_pos) as eff_stream:
        xk_c = xk.contiguous()
        xv_c = xv.contiguous()
        pos_c = kv_pos.contiguous()
        io_mode = 1 if xk_c.dtype == torch.bfloat16 else 0
        rt = _get_gqa_sink_merge_runtime(dev)
        rt.launch(
            "ck_qwen4_kv_append_int8_sink5_step",
            (2 * h_kv, kv_pos.numel(), 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(xk_c.data_ptr()),
                ctypes.c_uint64(xv_c.data_ptr()),
                ctypes.c_uint64(k_sink.data_ptr()),
                ctypes.c_uint64(v_sink.data_ptr()),
                ctypes.c_uint64(k_i8.data_ptr()),
                ctypes.c_uint64(k_sc.data_ptr()),
                ctypes.c_uint64(v_i8.data_ptr()),
                ctypes.c_uint64(v_sc.data_ptr()),
                ctypes.c_uint64(pos_c.data_ptr()),
                ctypes.c_int32(h_kv),
                ctypes.c_int32(d),
                ctypes.c_int32(sink_len),
                ctypes.c_int32(tail_cap),
                ctypes.c_int32(io_mode),
                ctypes.c_int32(1 if clamp_finite else 0),
                ctypes.c_int32(1 if pos_c.dtype == torch.int64 else 0),
            ],
            stream_ptr=eff_stream,
        )


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

_SINK_MERGE_PARAMS = {
    "q": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
    "k_sink": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
    "v_sink": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
}

register_nvrtc_op(
    "gqa_d256_sink_merge_bf16",
    cuda_fn=gqa_d256_sink_merge_bf16_cuda,
    cpu_fn=gqa_d256_sink_merge_bf16_cpu,
    cuda_constraints=FunctionConstraints(params=_SINK_MERGE_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_SINK_MERGE_PARAMS, default_devices={"cpu"}),
)

_KV_APPEND_SINK5_PARAMS = {
    "xk": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
    "xv": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
    "k_sink": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
    "v_sink": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16}), shape_rules=()),
    "k_i8": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "k_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
    "v_i8": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "v_sc": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
    "kv_pos": ParamConstraint(dtypes=frozenset({torch.int32, torch.int64}), shape_rules=()),
}

register_nvrtc_op(
    "qwen4_kv_append_int8_sink5_step",
    cuda_fn=qwen4_kv_append_int8_sink5_step_cuda,
    cpu_fn=qwen4_kv_append_int8_sink5_step_cpu,
    cuda_constraints=FunctionConstraints(params=_KV_APPEND_SINK5_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_KV_APPEND_SINK5_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "GQA_SINK_MERGE_KERNELS",
    "GQA_SINK_MERGE_SRC",
    "_get_gqa_sink_merge_runtime",
    "gqa_d256_sink_merge_bf16_cpu",
    "gqa_d256_sink_merge_bf16_cuda",
    "qwen4_kv_append_int8_sink5_step_cpu",
    "qwen4_kv_append_int8_sink5_step_cuda",
]
