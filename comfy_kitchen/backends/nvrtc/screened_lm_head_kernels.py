# SPDX-License-Identifier: Apache-2.0
"""Greedy vocabulary screening. All temporary tensors are owned by the call or its graph.

For a proxy p and target activation a, the dot product is bounded by
    x.p + ||x|| ||w-p|| + ||a-x|| ||w||.
For G32, a = qx * x_scale * 127, w = qw * amax / 127, using the *actual*
quantizer outputs. The third term vanishes for BF16. Bias is included in
both scores. Round interval endpoints monotonically to the logit dtype.

For width k <= 65536, gamma(2k+16) with unit roundoff 2^-23 bounds even
truncating FP32 accumulations, including scale products and bias addition.
We allow twice that error for comparing two reductions, plus slack for
norm conversion and interval arithmetic. Tiny products get an absolute
floor (including underflow in the G32 scale before integer multiplication).
Nonfinite bounds and possible intermediate overflow force dense evaluation.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import torch

from comfy_kitchen.constraints import FunctionConstraints

from . import register_nvrtc_op
from .runtime import get_nvrtc_module
from .w8a8_g32_dense_kernels import (
    quant_act_g32_i8_cpu,
    quant_act_g32_i8_cuda,
    w8a8_g32_dp4a_dense_cpu,
)

SCREENED_LM_HEAD_SRC = r"""
typedef unsigned short u16;
typedef signed char i8;

__device__ float half_value(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ float warp_sum(float a) {
    for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(0xffffffff, a, d);
    return a;
}

// BF16 uses one byte per proxy element. G32 reuses the original amax
// and stores two signed 4-bit values per byte.
__device__ float proxy_dot(
    const float* x, const i8* proxy, const float* scale, const u16* amax,
    const float* bias, int row, int k
) {
    int lane = threadIdx.x % 32;
    float sum = 0;
    if (amax) {
        const i8* p = proxy + (long long)row * (k / 2);
        const u16* s = amax + (long long)row * (k / 32);
        for (int j = lane; j < k / 2; j += 32) {
            int v = p[j];
            float sc = half_value(s[j / 16]) * (1.f / 7.f);
            float2 a = make_float2(x[2*j], x[2*j+1]);
            float pair = a.x * float((v & 15) - 7) + a.y * float(((v >> 4) & 15) - 7);
            sum = fmaf(pair, sc, sum);
        }
    } else {
        const i8* p = proxy + (long long)row * k;
        for (int j = lane; j < k; j += 32) sum = fmaf(x[j], float(p[j]), sum);
    }
    sum = warp_sum(sum);
    return sum * (amax ? 1.f : scale[row]) + (bias ? bias[row] : 0.f);
}

extern "C" __global__ void screened_lm_head_pass1(
    const float* x, const i8* proxy, const float* scale, const u16* amax,
    const float* bias, float* scores, int n, int k
) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= n) return;
    float s = proxy_dot(x, proxy, scale, amax, bias, row, k);
    if (!(threadIdx.x % 32)) scores[row] = s;
}

// Each warp reduces a contiguous range so the final argmax preserves first ties.
extern "C" __global__ void draft_lm_head_argmax(
    const float* x, const i8* proxy, const float* scale, const u16* amax,
    const float* bias, float* scores, long long* ids, int n, int k
) {
    int i = blockIdx.x * 4 + threadIdx.x / 32;
    int start = 8 * i;
    if (start >= n) return;
    float best = -__int_as_float(0x7f800000);
    int id = start;
    #pragma unroll 1
    for (int r = start; r < n && r < start + 8; ++r) {
        float s = proxy_dot(x, proxy, scale, amax, bias, r, k);
        if (s > best) { best = s; id = r; }
    }
    if (!(threadIdx.x % 32)) { scores[i] = best; ids[i] = id; }
}

extern "C" __global__ void compact_rows(
    const float* upper, const float* lower, int* ids, int* count, int* overflow, int n, int cap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!isfinite(upper[i]) || !isfinite(*lower)) atomicExch(overflow, 1);
    if (!(upper[i] < *lower)) {
        int slot = atomicAdd(count, 1);
        if (slot < cap) ids[slot] = i;
        else atomicExch(overflow, 1);
    }
}

// One warp per exact row, including the single-row seed launch. G32
// preserves the lane pairing and reduction order of the full DP4A head.
extern "C" __global__ void screened_lm_head_refine(
    const float* x, const int* xq, const float* xs, const void* weight,
    const u16* amax, const float* bias, const int* ids, const int* count,
    const int* overflow, float* result, int n, int k
) {
    int lane = threadIdx.x % 32;
    bool dense = overflow && *overflow;
    int limit = dense ? (amax ? n : 0) : (count ? *count : 1);
    for (int t = blockIdx.x * 4 + threadIdx.x / 32; t < limit; t += gridDim.x * 4) {
        int row = dense ? t : ids[t];
        float sum = 0;
        if (amax) {
            const int* w = (const int*)weight + (long long)row * (k / 4);
            const u16* s = amax + (long long)row * (k / 32);
            for (int base = 0; base < k / 32; base += 16) {
                int g = base + lane / 2;
                int dot = 0;
                if (g < k / 32) {
                    int j = g * 8 + (lane % 2) * 4;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot)
                            : "r"(xq[j+i]), "r"(w[j+i]), "r"(dot));
                }
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                if (!(lane & 1) && g < k / 32)
                    sum = fmaf(float(dot), half_value(s[g]) * xs[g], sum);
            }
        } else {
            const u16* w = (const u16*)weight + (long long)row * k;
            for (int j = lane; j < k; j += 32)
                sum = fmaf(x[j], __uint_as_float(unsigned(w[j]) << 16), sum);
        }
        sum = warp_sum(sum);
        if (!lane) result[count ? row : 0] = sum + (bias ? bias[row] : 0.f);
    }
}
"""


def _runtime(device):
    return get_nvrtc_module(
        "screened_lm_head",
        SCREENED_LM_HEAD_SRC,
        (
            "screened_lm_head_pass1",
            "compact_rows",
            "screened_lm_head_refine",
            "draft_lm_head_argmax",
        ),
        "screened_lm_head.cu",
        device=device,
    )


def _launch(name, blocks, *args):
    rt = _runtime(args[0].device)
    rt.launch(
        name,
        (blocks, 1, 1),
        (128, 1, 1),
        [
            ctypes.c_int32(t)
            if isinstance(t, int)
            else ctypes.c_uint64(0 if t is None else t.data_ptr())
            for t in args
        ],
    )


@dataclass
class ScreenedLMHead:
    weight: torch.Tensor
    amax: torch.Tensor | None
    bias: torch.Tensor | None
    w_hat: torch.Tensor
    scale: torch.Tensor | None
    r_norm: torch.Tensor
    w_norm: torch.Tensor
    max_candidates: int


@dataclass
class ScreenResult:
    cand_ids: torch.Tensor
    cand_count: torch.Tensor
    overflow: torch.Tensor
    upper: torch.Tensor
    lb: torch.Tensor
    margin: torch.Tensor
    x: torch.Tensor
    xq: torch.Tensor | None
    xs: torch.Tensor | None
    dtype: torch.dtype


def _norm(x):
    # Accumulate in double, then round outwards even if the FP32 cast rounded down.
    norm = torch.linalg.vector_norm(x.double(), dim=-1)
    v = norm.float()
    return torch.where(norm == 0, v, torch.nextafter(v, torch.full_like(v, torch.inf)))


def prepare_screened_lm_head(
    weight, w_amax_f16=None, bias=None, *, chunk_rows=1024, max_candidates=4096
):
    """Prepare once for immutable resident weights. G32 accepts bytes or packed int32."""
    if weight.ndim != 2 or weight.device.type not in ("cpu", "cuda") or not weight.is_contiguous():
        raise ValueError("Expected contiguous [vocab, hidden] CPU or CUDA weights")
    if weight.dtype == torch.int32:
        weight = weight.view(torch.int8)
    n, k = weight.shape
    if not n or not 0 < k <= 65536 or chunk_rows < 1 or max_candidates < 1:
        raise ValueError("Invalid vocabulary, hidden size, chunk size or candidate capacity")
    dev = weight.device
    amax = w_amax_f16
    if amax is not None:
        if (
            weight.dtype != torch.int8
            or k % 32
            or weight.data_ptr() % 4
            or amax.shape != (n, k // 32)
            or amax.dtype != torch.float16
            or not amax.is_contiguous()
            or amax.device != dev
        ):
            raise ValueError("Expected aligned G32 weights and contiguous FP16 group maxima")
    elif weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 weights or G32 with group maxima")
    if bias is not None:
        if bias.shape != (n,) or bias.device != dev or not bias.is_floating_point():
            raise ValueError("Expected a floating point bias per row on the weight device")
        bias = bias.detach().float().contiguous()
    if weight.is_cuda:
        _runtime(dev)
    if amax is not None:
        amax = amax.detach()
    weight = weight.detach()
    proxy = torch.empty((n, k if amax is None else k // 2), dtype=torch.int8, device=dev)
    wn = torch.empty(n, device=dev, dtype=torch.float32)
    rn = torch.empty_like(wn)
    scale = torch.empty_like(wn) if amax is None else None
    for start in range(0, n, chunk_rows):
        sl = slice(start, start + chunk_rows)
        w = weight[sl].float()
        if amax is None:
            s = w.abs().amax(-1, keepdim=True) / 127
            scale[sl] = s.flatten()
            q = (w / torch.where(s > 0, s, 1)).round().clamp(-127, 127).to(torch.int8)
            proxy[sl] = q
            p = q.double() * s.double()
        else:
            q = (w * (7 / 127)).round().clamp(-7, 7).to(torch.int8)
            proxy[sl] = (q[:, ::2] + 7) | ((q[:, 1::2] + 7) << 4)
            a = amax[sl].double().unsqueeze(-1)
            w = (w.double().unflatten(-1, (-1, 32)) * a / 127).flatten(1)
            p = (q.double().unflatten(-1, (-1, 32)) * a / 7).flatten(1)
        wn[sl] = _norm(w)
        rn[sl] = _norm(w.double() - p)
    return ScreenedLMHead(weight, amax, bias, proxy, scale, rn, wn, min(n, max_candidates))


def _activation(x, head):
    if (
        x.numel() != head.weight.shape[1]
        or x.device != head.weight.device
        or x.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        raise ValueError("Expected one floating point activation on the weight device")
    return x.reshape(1, -1).float().contiguous()


def _scores(x, h):
    n, k = h.weight.shape
    if x.is_cuda:
        out = x.new_empty(n)
        _launch(
            "screened_lm_head_pass1", (n + 3) // 4, x, h.w_hat, h.scale, h.amax, h.bias, out, n, k
        )
        return out
    if h.amax is None:
        p = h.w_hat.float() * h.scale[:, None]
    else:
        q = torch.stack((h.w_hat & 15, (h.w_hat >> 4) & 15), dim=-1).float() - 7
        p = (q.reshape(n, -1, 32) * (h.amax.float() / 7).unsqueeze(-1)).reshape(n, k)
    return torch.nn.functional.linear(x, p, h.bias).flatten()


def draft_lm_head_argmax(x, head):
    """Approximate draft selection only. Return an int64 [1, 1] device tensor."""
    x = _activation(x, head)
    if not x.is_cuda:
        return _scores(x, head).argmax().view(1, 1)
    n, k = head.weight.shape
    scores = x.new_empty((n + 7) // 8)
    ids = torch.empty_like(scores, dtype=torch.long)
    _launch(
        "draft_lm_head_argmax",
        (n + 31) // 32,
        x,
        head.w_hat,
        head.scale,
        head.amax,
        head.bias,
        scores,
        ids,
        n,
        k,
    )
    return ids.gather(0, scores.argmax().view(1)).view(1, 1)


def _rows(h, x, xq, xs, ids, count=None, overflow=None):
    n, k = h.weight.shape
    if x.is_cuda:
        out = x.new_empty(1) if count is None else x.new_full((n,), -torch.inf)
        blocks = 1 if count is None else min((n + 3) // 4, 4096)
        _launch(
            "screened_lm_head_refine",
            blocks,
            x,
            xq,
            xs,
            h.weight,
            h.amax,
            h.bias,
            ids,
            count,
            overflow,
            out,
            n,
            k,
        )
        return out
    if overflow is not None and bool(overflow):
        return x.new_full((n,), -torch.inf)
    rows = ids if count is None else ids[:count]
    w = h.weight[rows]
    b = None if h.bias is None else h.bias[rows]
    if h.amax is None:
        values = torch.nn.functional.linear(x, w.float(), b).flatten()
    else:
        a = h.amax[rows]
        values = w8a8_g32_dp4a_dense_cpu(x, w, a, b, x_i8x4=xq, x_sc=xs).flatten()
    if count is None:
        return values
    return x.new_full((n,), -torch.inf).scatter_(0, rows.long(), values)


def _round(x, dtype):
    return x.to(dtype).float()


def screened_lm_head_pass1(x, head):
    """Seed with an exact row and retain equality so a lower row ID can win a tie."""
    h = head
    n, k = h.weight.shape
    dtype = x.dtype
    x = _activation(x, h)
    if h.amax is None and dtype == torch.float16:
        raise ValueError("BF16 target requires BF16 or FP32 activations")
    scores = _scores(x, h)
    seed = scores.argmax().int().view(1)
    xn = _norm(x)
    xq = xs = None
    dx = 0
    if h.amax is not None:
        quant = quant_act_g32_i8_cuda if x.is_cuda else quant_act_g32_i8_cpu
        xq, xs = quant(x)
        a = xq.view(torch.int8).reshape(1, -1, 32).double() * xs.double().unsqueeze(-1) * 127
        dx = _norm(x.double() - a.flatten(1))
    seed_score = _rows(h, x, xq, xs, seed)
    size = (xn + dx) * h.w_norm + xn * h.r_norm
    if h.bias is not None:
        size = size + h.bias.abs()
    u = (2 * k + 16) * 2**-23
    margin = size * (2 * u / (1 - u) + 2**-19) + k * 2**-104
    if h.amax is None and h.bias is not None:
        margin = margin + (h.bias - _round(h.bias, dtype)).abs()
    margin.masked_fill_(~(size < torch.finfo(torch.float32).max / 4), torch.inf)
    upper = scores + (xn * h.r_norm + dx * h.w_norm + margin)
    ub = torch.maximum(upper, _round(upper, dtype))
    if h.amax is None or not x.is_cuda:
        seed_score = seed_score - margin.gather(0, seed.long())
    lb = _round(seed_score, dtype)
    ids = x.new_empty(h.max_candidates, dtype=torch.int32)
    if x.is_cuda:
        count = ids.new_zeros(())
        overflow = ids.new_zeros(())
        _launch("compact_rows", (n + 127) // 128, ub, lb, ids, count, overflow, n, ids.numel())
    else:
        keep = (~(ub < lb)).nonzero().flatten()
        count = ids.new_tensor(keep.numel())
        overflow = ((count > ids.numel()) | ~ub.isfinite().all() | ~lb.isfinite().all()).int()
        ids[: keep.numel()] = keep[: ids.numel()]
    return ScreenResult(ids, count, overflow, ub, lb, margin, x, xq, xs, dtype)


def _refine(h, s):
    exact = _rows(h, s.x, s.xq, s.xs, s.cand_ids, s.cand_count, s.overflow)
    if h.amax is not None and s.x.is_cuda:
        value, idx = _round(exact, s.dtype).max(0)
        return idx, value, None
    # Changing GEMM shape can change the reduction tree. Certify both
    # the first maximizing index and its rounded value across all trees.
    lo, idx = _round(exact - s.margin, s.dtype).max(0)
    hi, other = _round(exact + s.margin, s.dtype).max(0)
    uncertain = (s.overflow != 0) | (lo != hi) | (idx != other) | ~lo.isfinite()
    return idx, lo, uncertain


def _dense(x, h):
    if h.amax is None:
        b = h.bias.to(x.dtype) if h.bias is not None else None
        logits = torch.nn.functional.linear(x, h.weight.to(x.dtype), b)
    else:
        logits = w8a8_g32_dp4a_dense_cpu(x, h.weight, h.amax, h.bias)
    value, idx = logits.float().max(-1, keepdim=True)
    return idx, value


def _conditional_capture(x):
    return (
        x.dtype == torch.bfloat16
        and hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node")
        and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and torch.cuda.is_current_stream_capturing()
    )


def _finish(x, h, results):
    ids, scores, flags = zip(*results, strict=True)
    idx = torch.stack(ids).view(-1, 1)
    value = torch.stack(scores).view(-1, 1)
    if flags[0] is not None:
        # Preserve the full verification GEMM shape in the fallback.
        uncertain = torch.stack(flags).any()
        if x.is_cuda and _conditional_capture(x):
            capture = torch.cuda.CUDAGraph.get_currently_capturing_graph()
            capture.begin_capture_to_if_node(uncertain)
            try:
                full_idx, full_value = _dense(x, h)
                idx.copy_(full_idx)
                value.copy_(full_value)
            finally:
                capture.end_capture_to_conditional_node()
        elif x.is_cuda or bool(uncertain):
            return _dense(x, h)
    return idx, value


def screened_lm_head_refine(head, state):
    """Return (int64 ID, FP32 logit), each [1, 1]. Never read a CUDA flag on the host."""
    return _finish(state.x.to(state.dtype), head, [_refine(head, state)])


def screened_lm_head_argmax(x, head):
    """Screen a decode or verification batch, retaining its original dense fallback shape."""
    if (
        x.ndim != 2
        or not x.shape[0]
        or x.shape[1] != head.weight.shape[1]
        or x.device != head.weight.device
    ):
        raise ValueError("Expected [tokens, hidden] on the weight device")
    if x.is_cuda and head.amax is None and not _conditional_capture(x):
        # A reduced-precision split-K GEMM need not satisfy the FP32 error
        # bound. Eager execution also lacks an asynchronous conditional.
        return _dense(x, head)
    return _finish(
        x, head, [_refine(head, screened_lm_head_pass1(row, head)) for row in x.unbind()]
    )


for _fn in (
    prepare_screened_lm_head,
    screened_lm_head_pass1,
    screened_lm_head_refine,
    screened_lm_head_argmax,
    draft_lm_head_argmax,
):
    register_nvrtc_op(
        _fn.__name__,
        cpu_fn=_fn,
        cuda_fn=_fn,
        cpu_constraints=FunctionConstraints(default_devices={"cpu"}),
        cuda_constraints=FunctionConstraints(default_devices={"cuda"}),
    )
