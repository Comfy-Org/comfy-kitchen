# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused 3D neighborhood attention (NATTEN ``na3d`` semantics) in Triton.

One program handles a run of ``BLOCK_Q`` queries along W at a fixed (t, h),
so the T/H windows are scalars for the whole block: the key loops iterate
only valid (tk, hk) planes, and per-element masking is needed on the W axis
alone. Online softmax (flash-style), fp32 accumulation, no materialized
scores or gathered key windows.
"""

import torch

import triton
import triton.language as tl

_NEG_INF = tl.constexpr(-3.0e38)


@triton.jit
def _na3d_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    t_size, h_size, w_size, num_heads,
    s_b, s_t, s_h, s_w, s_n,
    scale,
    kt: tl.constexpr, kh: tl.constexpr, kw: tl.constexpr,
    causal_t: tl.constexpr, causal_h: tl.constexpr, causal_w: tl.constexpr,
    hd: tl.constexpr, hd_pad: tl.constexpr,
    block_q: tl.constexpr, block_k: tl.constexpr,
    is_fp32: tl.constexpr,
    use_int64: tl.constexpr = False,
):
    pid_w = tl.program_id(0)
    pid_th = tl.program_id(1)
    pid_bn = tl.program_id(2)

    t_q = pid_th // h_size
    h_q = pid_th % h_size

    if use_int64:
        w_base = pid_w.to(tl.int64) * block_q
        w_off = w_base + tl.arange(0, block_q).to(tl.int64)
    else:
        w_base = pid_w * block_q
        w_off = w_base + tl.arange(0, block_q)
    w_valid = w_off < w_size
    d_off = tl.arange(0, hd_pad)
    d_mask = d_off < hd

    if use_int64:
        base = (pid_bn // num_heads).to(tl.int64) * s_b + (pid_bn % num_heads).to(tl.int64) * s_n
        q_row_base = base + t_q.to(tl.int64) * s_t + h_q.to(tl.int64) * s_h
    else:
        base = (pid_bn // num_heads) * s_b + (pid_bn % num_heads) * s_n
        q_row_base = base + t_q * s_t + h_q * s_h

    q_ptrs = q_ptr + q_row_base + w_off[:, None] * s_w + d_off[None, :]
    q_blk = tl.load(q_ptrs, mask=w_valid[:, None] & d_mask[None, :], other=0.0)

    # Scalar T/H windows for the whole block.
    if causal_t:
        t_lo = tl.maximum(t_q - kt + 1, 0)
        t_hi = t_q + 1
    else:
        t_lo = tl.minimum(tl.maximum(t_q - kt // 2, 0), t_size - kt)
        t_hi = t_lo + kt
    if causal_h:
        h_lo = tl.maximum(h_q - kh + 1, 0)
        h_hi = h_q + 1
    else:
        h_lo = tl.minimum(tl.maximum(h_q - kh // 2, 0), h_size - kh)
        h_hi = h_lo + kh

    # Per-query W windows (vector), and the block's key sweep range (scalar).
    w_q = tl.where(w_valid, w_off, w_size - 1)  # clamp invalid lanes to a real index
    if causal_w:
        w_start = tl.maximum(w_q - kw + 1, 0)
        w_end = w_q + 1
        blk_first = tl.minimum(w_base, w_size - 1)
        blk_last = tl.minimum(w_base + block_q - 1, w_size - 1)
        w_lo = tl.maximum(blk_first - kw + 1, 0)
        w_hi = blk_last + 1
    else:
        w_start = tl.minimum(tl.maximum(w_q - kw // 2, 0), w_size - kw)
        w_end = w_start + kw
        blk_first = tl.minimum(w_base, w_size - 1)
        blk_last = tl.minimum(w_base + block_q - 1, w_size - 1)
        w_lo = tl.minimum(tl.maximum(blk_first - kw // 2, 0), w_size - kw)
        w_hi = tl.minimum(tl.maximum(blk_last - kw // 2, 0), w_size - kw) + kw

    m_i = tl.full((block_q,), _NEG_INF, dtype=tl.float32)
    l_i = tl.zeros((block_q,), dtype=tl.float32)
    acc = tl.zeros((block_q, hd_pad), dtype=tl.float32)

    for tk in range(t_lo, t_hi):
        for hk in range(h_lo, h_hi):
            if use_int64:
                plane = (
                    base
                    + (tl.full((), 1, tl.int64) * tk) * s_t
                    + (tl.full((), 1, tl.int64) * hk) * s_h
                )
            else:
                plane = base + tk * s_t + hk * s_h
            for wk0 in range(w_lo, w_hi, block_k):
                wk = wk0 + tl.arange(0, block_k)
                kmask = wk < w_hi
                kv_ptrs = plane + wk[:, None] * s_w + d_off[None, :]
                kv_mask = kmask[:, None] & d_mask[None, :]
                k_blk = tl.load(k_ptr + kv_ptrs, mask=kv_mask, other=0.0)
                if is_fp32:
                    s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * scale
                else:
                    s = tl.dot(q_blk, tl.trans(k_blk)) * scale
                vis = (wk[None, :] >= w_start[:, None]) & (wk[None, :] < w_end[:, None]) & kmask[None, :]
                s = tl.where(vis, s, _NEG_INF)
                # No fully-masked-row guard: such a row would hold m_i at _NEG_INF
                # and give p = exp(0) = 1. Safe only because block_k >= block_q.
                m_new = tl.maximum(m_i, tl.max(s, 1))
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(s - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, 1)
                v_blk = tl.load(v_ptr + kv_ptrs, mask=kv_mask, other=0.0)
                if is_fp32:
                    acc = acc * alpha[:, None] + tl.dot(p, v_blk, input_precision="ieee")
                else:
                    acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk)
                m_i = m_new

    out = acc / tl.maximum(l_i, 1e-30)[:, None]
    out_ptrs = out_ptr + q_row_base + w_off[:, None] * s_w + d_off[None, :]
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=w_valid[:, None] & d_mask[None, :])


def _na3d_needs_int64(
    batch: int,
    t: int,
    h: int,
    w: int,
    nh: int,
    hd: int,
    s_b: int,
    s_t: int,
    s_h: int,
    s_w: int,
    s_n: int,
    block_q: int = 16,
    block_k: int = 32,
) -> bool:
    if batch <= 0 or t <= 0 or h <= 0 or w <= 0 or nh <= 0 or hd <= 0:
        return False
    int32_max = (1 << 31) - 1
    max_w = max(((w + block_q - 1) // block_q) * block_q - 1, w + block_k - 1)
    max_offset = (
        (batch - 1) * abs(s_b)
        + (t - 1) * abs(s_t)
        + (h - 1) * abs(s_h)
        + (w - 1) * abs(s_w)
        + (nh - 1) * abs(s_n)
        + (hd - 1)
    )
    return max_w > int32_max or max_offset > int32_max


def na3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: list[int],
    is_causal: list[bool] | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """3D neighborhood attention over ``(B, t_size, h_size, w_size, num_heads, HD)`` tensors."""
    batch, t, h, w, nh, hd = q.shape
    causal = [False, False, False] if is_causal is None else list(is_causal)
    kt, kh, kw = (k_ if c else min(k_, d) for k_, c, d in zip(kernel_size, causal, (t, h, w), strict=True))
    if scale is None:
        scale = hd ** -0.5

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = torch.empty_like(q)

    hd_p = max(16, triton.next_power_of_2(hd))
    # Each query sees only kw of the ~block_q + kw keys swept, so wide blocks
    # mostly compute masked scores. 16 (the tl.dot floor) measured fastest.
    block_q = 16
    block_k = max(16, min(32, triton.next_power_of_2(min(w, block_q + kw))))

    s_b, s_t, s_h, s_w, s_n = q.stride(0), q.stride(1), q.stride(2), q.stride(3), q.stride(4)
    use_int64 = _na3d_needs_int64(
        batch, t, h, w, nh, hd, s_b, s_t, s_h, s_w, s_n, block_q=block_q, block_k=block_k
    )

    grid = (triton.cdiv(w, block_q), t * h, batch * nh)
    _na3d_kernel[grid](
        q, k, v, out,
        t, h, w, nh,
        s_b, s_t, s_h, s_w, s_n,
        scale,
        kt=kt, kh=kh, kw=kw,
        causal_t=causal[0], causal_h=causal[1], causal_w=causal[2],
        hd=hd, hd_pad=hd_p,
        block_q=block_q, block_k=block_k,
        is_fp32=q.dtype == torch.float32,
        use_int64=use_int64,
        num_warps=4,
    )
    return out
