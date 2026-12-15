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
"""

GQA_SINK_MERGE_KERNELS = ("ck_gqa_d256_sink_merge_bf16",)


def _get_gqa_sink_merge_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    dev_idx = resolve_cuda_device_index(device)
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.gqa_sink_merge.v1",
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

__all__ = [
    "GQA_SINK_MERGE_KERNELS",
    "GQA_SINK_MERGE_SRC",
    "_get_gqa_sink_merge_runtime",
    "gqa_d256_sink_merge_bf16_cpu",
    "gqa_d256_sink_merge_bf16_cuda",
]
