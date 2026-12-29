# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for 64-bit pointer offset gating in Triton adaln, rope, rms_rope, and na3d."""

import gc

import pytest
import torch
from torch.nn import functional

pytest.importorskip("triton")

import triton
import triton.language as tl

from comfy_kitchen.backends.eager import (
    adaln as eager_adaln,
    rms_adaln as eager_rms_adaln,
    rope as eager_rope,
)
from comfy_kitchen.backends.triton.adaln import (
    _adaln_fwd_kernel,
    _adaln_needs_int64,
    adaln,
    rms_adaln,
)
from comfy_kitchen.backends.triton.na import (
    _na3d_kernel,
    _na3d_needs_int64,
    na3d,
)
from comfy_kitchen.backends.triton.rms_rope import (
    _rms_rope_needs_int64,
    rms_rope1,
    rms_rope1_,
    rms_rope_kernel,
    rms_rope_split_half1,
)
from comfy_kitchen.backends.triton.rope import (
    _rope_needs_int64,
    apply_rope1,
    apply_rope1_,
    apply_rope_kernel,
    apply_rope_split_half1,
)

INT32_MAX = (1 << 31) - 1


def _require_vram(needed_bytes: int) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < needed_bytes:
        pytest.skip(f"need {needed_bytes / 1e9:.1f}GB free, have {free_bytes / 1e9:.1f}GB")


# =============================================================================
# Host-side unit tests for _needs_int64 helpers (no GPU required)
# =============================================================================


def test_adaln_needs_int64_boundaries():
    # Empty / normal shapes stay on the 32-bit fast path.
    assert not _adaln_needs_int64(0, 3072, 1, 1, 3072, 3072, 3072, 3072)
    assert not _adaln_needs_int64(4096, 0, 1, 1, 0, 0, 0, 0)
    assert not _adaln_needs_int64(4096, 3072, 4096, 4096, 3072, 3072, 3072, 3072)

    # SeedVR2 241-frame shape: 730048 * 3072 = 2,242,707,456 > INT32_MAX.
    assert _adaln_needs_int64(730048, 3072, 730048, 730048, 3072, 3072, 3072, 3072)

    # Exact INT32_MAX vs INT32_MAX + 1 boundaries.
    assert not _adaln_needs_int64(2, 1, 2, 2, INT32_MAX, 1, 1, 1)
    assert _adaln_needs_int64(2, 1, 2, 2, INT32_MAX + 1, 1, 1, 1)
    assert not _adaln_needs_int64(2, 2, 2, 2, INT32_MAX - 1, 2, 2, 2)
    assert _adaln_needs_int64(2, 2, 2, 2, INT32_MAX, 2, 2, 2)

    # Output stride alone exceeding INT32_MAX.
    assert _adaln_needs_int64(2, 1, 2, 2, 1, 1, 1, INT32_MAX + 1)

    # Broadcast scale/shift (group == n -> max row 0) ignores large stride,
    # while per-token (group == 1) enables int64.
    assert not _adaln_needs_int64(4, 1, 4, 4, 1, INT32_MAX + 1, INT32_MAX + 1, 1)
    assert _adaln_needs_int64(4, 1, 1, 4, 1, INT32_MAX + 1, 1, 1)
    assert _adaln_needs_int64(4, 1, 4, 1, 1, 1, INT32_MAX + 1, 1)

    # Negative / non-contiguous strides use magnitude.
    assert not _adaln_needs_int64(2, 1, 1, 1, -INT32_MAX, -INT32_MAX, -INT32_MAX, -INT32_MAX)
    assert _adaln_needs_int64(2, 1, 1, 1, -(INT32_MAX + 1), 1, 1, 1)
    assert _adaln_needs_int64(2, 1, 1, 1, 1, -(INT32_MAX + 1), 1, 1)
    assert _adaln_needs_int64(2, 1, 1, 1, 1, 1, -(INT32_MAX + 1), 1)
    assert _adaln_needs_int64(2, 1, 1, 1, 1, 1, 1, -(INT32_MAX + 1))


def test_rms_rope_needs_int64_boundaries():
    # Empty / normal shapes stay on 32-bit path.
    assert not _rms_rope_needs_int64(
        0, 24, 4352, 128, 1, 4352,
        24 * 4352 * 128, 4352 * 128, 128, 1,
        24 * 4352 * 128, 4352 * 128, 128, 1,
        4352 * 256, 256, 4, 2, 1,
    )
    assert not _rms_rope_needs_int64(
        1, 24, 4352, 128, 1, 4352,
        24 * 4352 * 128, 4352 * 128, 128, 1,
        24 * 4352 * 128, 4352 * 128, 128, 1,
        4352 * 256, 256, 4, 2, 1,
    )

    # Large BHND (16, 24, 48000, 128) -> numel = 2,359,296,000 > INT32_MAX.
    assert _rms_rope_needs_int64(
        16, 24, 48000, 128, 1, 48000,
        24 * 48000 * 128, 48000 * 128, 128, 1,
        24 * 48000 * 128, 48000 * 128, 128, 1,
        48000 * 256, 256, 4, 2, 1,
    )

    # Exact INT32_MAX vs INT32_MAX + 1 on x and out.
    assert not _rms_rope_needs_int64(
        2, 1, 1, 2, 1, 1,
        INT32_MAX - 1, 1, 1, 1,
        INT32_MAX - 1, 1, 1, 1,
        1, 1, 4, 2, 1,
    )
    assert _rms_rope_needs_int64(
        2, 1, 1, 2, 1, 1,
        INT32_MAX, 1, 1, 1,
        1, 1, 1, 1,
        1, 1, 4, 2, 1,
    )
    assert _rms_rope_needs_int64(
        2, 1, 1, 2, 1, 1,
        1, 1, 1, 1,
        INT32_MAX, 1, 1, 1,
        1, 1, 4, 2, 1,
    )

    # Broadcast freqs axes (freqs_batch == 1, freqs_seq == 1) ignore large strides.
    assert not _rms_rope_needs_int64(
        4, 2, 4, 4, 1, 1,
        32, 16, 4, 1,
        32, 16, 4, 1,
        INT32_MAX + 1, INT32_MAX + 1, 4, 2, 1,
    )
    # Non-broadcast freqs_batch / freqs_seq with large strides triggers int64.
    assert _rms_rope_needs_int64(
        2, 2, 4, 4, 2, 1,
        32, 16, 4, 1,
        32, 16, 4, 1,
        INT32_MAX, 1, 4, 2, 1,
    )
    assert _rms_rope_needs_int64(
        2, 2, 2, 4, 1, 2,
        16, 8, 4, 1,
        16, 8, 4, 1,
        1, INT32_MAX, 4, 2, 1,
    )

    # Negative / non-contiguous strides.
    assert not _rms_rope_needs_int64(
        2, 1, 1, 2, 1, 1,
        -(INT32_MAX - 1), 0, 0, -1,
        -(INT32_MAX - 1), 0, 0, -1,
        0, 0, 0, -2, -1,
    )
    assert _rms_rope_needs_int64(
        2, 1, 1, 2, 1, 1,
        -INT32_MAX, 0, 0, -1,
        1, 0, 0, 1,
        0, 0, 0, 2, 1,
    )


def test_rope_needs_int64_boundaries():
    # Empty / normal shapes stay on 32-bit path.
    assert not _rope_needs_int64(
        0, 24, 4352, 128, 1, 1, 4352,
        24 * 4352 * 128, 4352 * 128, 128, 1,
        24 * 4352 * 128, 4352 * 128, 128, 1,
        4352 * 256, 4352 * 256, 256, 4, 2, 1,
    )
    assert not _rope_needs_int64(
        1, 24, 4352, 128, 1, 1, 4352,
        24 * 4352 * 128, 4352 * 128, 128, 1,
        24 * 4352 * 128, 4352 * 128, 128, 1,
        4352 * 256, 4352 * 256, 256, 4, 2, 1,
    )

    # Large BHND (1, 24, 730048, 128): total_elements (pairs) <= INT32_MAX, max_x > INT32_MAX.
    assert _rope_needs_int64(
        1, 24, 730048, 128, 1, 1, 730048,
        24 * 730048 * 128, 730048 * 128, 128, 1,
        24 * 730048 * 128, 730048 * 128, 128, 1,
        730048 * 256, 730048 * 256, 256, 4, 2, 1,
    )

    # Linear index / total_elements overflow even when all strides are zero.
    # INT32_MAX = 2097152 * 1024 - 1, so total_elements == INT32_MAX fits with block_size=1024,
    # whereas total_elements == INT32_MAX + 1 overflows.
    assert not _rope_needs_int64(
        1, 1, INT32_MAX, 2, 1, 1, 1,
        0, 0, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0, 0, 0,
        block_size=1024,
    )
    assert _rope_needs_int64(
        1, 1, INT32_MAX + 1, 2, 1, 1, 1,
        0, 0, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0, 0, 0,
        block_size=1024,
    )

    # Exact INT32_MAX vs INT32_MAX + 1 on x, out, and broadcast vs non-broadcast freqs.
    assert not _rope_needs_int64(
        2, 1, 1, 2, 1, 1, 1,
        INT32_MAX - 1, 0, 0, 1,
        INT32_MAX - 1, 0, 0, 1,
        INT32_MAX + 1, INT32_MAX + 1, INT32_MAX + 1, 4, 2, 1,
    )
    assert _rope_needs_int64(
        2, 1, 1, 2, 1, 1, 1,
        INT32_MAX, 0, 0, 1,
        1, 0, 0, 1,
        0, 0, 0, 4, 2, 1,
    )
    assert _rope_needs_int64(
        2, 1, 1, 2, 1, 1, 1,
        1, 0, 0, 1,
        INT32_MAX, 0, 0, 1,
        0, 0, 0, 4, 2, 1,
    )
    assert _rope_needs_int64(
        2, 1, 1, 2, 2, 1, 1,
        1, 0, 0, 1,
        1, 0, 0, 1,
        INT32_MAX, 0, 0, 4, 2, 1,
    )

    # Negative strides.
    assert not _rope_needs_int64(
        2, 1, 1, 2, 1, 1, 1,
        -(INT32_MAX - 1), 0, 0, -1,
        -(INT32_MAX - 1), 0, 0, -1,
        0, 0, 0, 0, -2, -1,
    )
    assert _rope_needs_int64(
        2, 1, 1, 2, 1, 1, 1,
        -INT32_MAX, 0, 0, -1,
        1, 0, 0, 1,
        0, 0, 0, 0, 2, 1,
    )


def test_na3d_needs_int64_boundaries():
    # Empty / normal shapes stay on 32-bit path.
    assert not _na3d_needs_int64(0, 8, 24, 24, 4, 64, 0, 0, 0, 0, 0)
    assert not _na3d_needs_int64(
        1, 8, 24, 24, 4, 64,
        8 * 24 * 24 * 4 * 64, 24 * 24 * 4 * 64, 24 * 4 * 64, 4 * 64, 64,
    )

    # Exact contiguous boundary: 8 * 32 * 64 * 64 * 16 * 128 = 2^31 -> max_offset == INT32_MAX.
    s_n = 128
    s_w = 16 * s_n
    s_h = 64 * s_w
    s_t = 64 * s_h
    s_b = 32 * s_t
    assert not _na3d_needs_int64(8, 32, 64, 64, 16, 128, s_b, s_t, s_h, s_w, s_n)
    assert _na3d_needs_int64(9, 32, 64, 64, 16, 128, s_b, s_t, s_h, s_w, s_n)

    # Exact single-stride boundary and negative strides.
    assert not _na3d_needs_int64(2, 1, 1, 1, 1, 1, INT32_MAX, 1, 1, 1, 1)
    assert _na3d_needs_int64(2, 1, 1, 1, 1, 1, INT32_MAX + 1, 1, 1, 1, 1)
    assert not _na3d_needs_int64(2, 1, 1, 1, 1, 1, -INT32_MAX, 1, 1, 1, 1)
    assert _na3d_needs_int64(2, 1, 1, 1, 1, 1, -(INT32_MAX + 1), 1, 1, 1, 1)

    # Large W axis exceeding INT32_MAX (pid_w * block_q / window bounds need int64).
    w_large = (1 << 31) + 1
    assert _na3d_needs_int64(1, 1, 1, w_large, 1, 1, w_large, w_large, w_large, 1, 1)
    assert _na3d_needs_int64(1, 1, 1, INT32_MAX + 1, 1, 1, 0, 0, 0, 0, 0)
    assert not _na3d_needs_int64(1, 1, 1, INT32_MAX - 31, 1, 1, 0, 0, 0, 0, 0)
    assert _na3d_needs_int64(1, 1, 1, INT32_MAX - 30, 1, 1, 0, 0, 0, 0, 0)


# =============================================================================
# Direct int32 vs int64 bitwise parity tests (small tensors, any CUDA GPU)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("subtract_mean", [True, False], ids=["adaln", "rms_adaln"])
def test_adaln_int32_int64_parity(subtract_mean):
    torch.manual_seed(7)
    n, d = 193, 300
    x = torch.randn((n, d), device="cuda", dtype=torch.bfloat16)
    scale = torch.randn((1, d), device="cuda", dtype=torch.bfloat16) * 0.1
    shift = torch.randn((1, d), device="cuda", dtype=torch.bfloat16) * 0.1
    y_i32 = torch.empty_like(x)
    y_i64 = torch.empty_like(x)
    block_d = min(triton.next_power_of_2(d), 4096)

    for y_out, use_int64 in ((y_i32, False), (y_i64, True)):
        _adaln_fwd_kernel[(n,)](
            x, scale, shift, y_out,
            d, n, n,
            x.stride(0), scale.stride(0), shift.stride(0), y_out.stride(0),
            1e-6,
            block_d=block_d,
            dtype=tl.bfloat16,
            subtract_mean=subtract_mean,
            use_int64=use_int64,
        )
    torch.cuda.synchronize()
    torch.testing.assert_close(y_i32, y_i64, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("split_half", [False, True], ids=["interleaved", "split_half"])
def test_rms_rope_int32_int64_parity(split_half):
    torch.manual_seed(7)
    b, h, s, d = 2, 7, 19, 96
    x = torch.randn((b, h, s, d), device="cuda", dtype=torch.bfloat16)
    freqs = torch.randn((1, 1, s, d // 2, 2, 2), device="cuda", dtype=torch.float32)
    scale = torch.randn((d,), device="cuda", dtype=torch.float32)
    out_i32 = torch.empty_like(x)
    out_i64 = torch.empty_like(x)
    block_size = triton.next_power_of_2(d // 2)

    for out, use_int64 in ((out_i32, False), (out_i64, True)):
        rms_rope_kernel[(b, h, s)](
            x, freqs, scale, out,
            d, 1, s,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            freqs.stride(0), freqs.stride(2), freqs.stride(3), freqs.stride(4), freqs.stride(5),
            1e-6,
            compute_dtype=tl.float32,
            norm_dtype=tl.bfloat16,
            block_size=block_size,
            split_half=split_half,
            use_int64=use_int64,
        )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_i32, out_i64, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("split_half", [False, True], ids=["interleaved", "split_half"])
def test_rope_int32_int64_parity(split_half):
    torch.manual_seed(7)
    b, h, s, d = 2, 7, 19, 96
    xq = torch.randn((b, h, s, d), device="cuda", dtype=torch.bfloat16)
    xk = torch.randn((b, h, s, d), device="cuda", dtype=torch.bfloat16)
    freqs = torch.randn((1, 1, s, d // 2, 2, 2), device="cuda", dtype=torch.float32)
    xq_i32, xk_i32 = torch.empty_like(xq), torch.empty_like(xk)
    xq_i64, xk_i64 = torch.empty_like(xq), torch.empty_like(xk)
    block_size = 256
    grid = (triton.cdiv(b * h * s * (d // 2), block_size),)

    for xq_o, xk_o, use_int64 in ((xq_i32, xk_i32, False), (xq_i64, xk_i64, True)):
        apply_rope_kernel[grid](
            xq, xk, freqs, xq_o, xk_o,
            b, h, s, d, 1, 1, s,
            xq.stride(0), xq.stride(1), xq.stride(2), xq.stride(3),
            xq_o.stride(0), xq_o.stride(1), xq_o.stride(2), xq_o.stride(3),
            freqs.stride(0), freqs.stride(1), freqs.stride(2),
            freqs.stride(3), freqs.stride(4), freqs.stride(5),
            compute_dtype=tl.float32,
            block_size=block_size,
            split_half=split_half,
            use_int64=use_int64,
        )
    torch.cuda.synchronize()
    torch.testing.assert_close(xq_i32, xq_i64, atol=0.0, rtol=0.0)
    torch.testing.assert_close(xk_i32, xk_i64, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("causal_w", [False, True], ids=["non_causal_w", "causal_w"])
def test_na3d_int32_int64_parity(causal_w):
    torch.manual_seed(7)
    b, t, h, w, nh, hd = 2, 4, 7, 19, 3, 48
    q = torch.randn((b, t, h, w, nh, hd), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out_i32, out_i64 = torch.empty_like(q), torch.empty_like(q)
    hd_p = max(16, triton.next_power_of_2(hd))
    block_q = 16
    block_k = max(16, min(32, triton.next_power_of_2(min(w, block_q + 5))))
    grid = (triton.cdiv(w, block_q), t * h, b * nh)

    for out, use_int64 in ((out_i32, False), (out_i64, True)):
        _na3d_kernel[grid](
            q, k, v, out,
            t, h, w, nh,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3), q.stride(4),
            hd ** -0.5,
            kt=3, kh=3, kw=5,
            causal_t=False, causal_h=False, causal_w=causal_w,
            hd=hd, hd_pad=hd_p,
            block_q=block_q, block_k=block_k,
            is_fp32=False,
            use_int64=use_int64,
            num_warps=4,
        )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_i32, out_i64, atol=0.0, rtol=0.0)


# =============================================================================
# Live CUDA large-tensor (> 2^31 elements) parity tests vs eager backend
# =============================================================================


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("op_name", ["adaln", "rms_adaln"])
@pytest.mark.parametrize(
    "shape,mod_shape",
    [
        # Exact SeedVR2 241-frame shape: 730048 * 3072 = 2,242,707,456 > INT32_MAX.
        ((1, 730048, 3072), (1, 1, 3072)),
        # Batched CFG-like per-sample modulation crossing INT32_MAX across batches.
        ((2, 365024, 3072), (2, 1, 3072)),
    ],
    ids=["seedvr2_b1", "batched_b2"],
)
def test_triton_adaln_large_offset_accuracy(op_name, shape, mod_shape):
    b, n, d = shape
    needed_bytes = 2 * b * n * d * 2 + 1024 * 1024 * 1024
    _require_vram(needed_bytes)

    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    scale = torch.randn(mod_shape, device="cuda", dtype=torch.bfloat16) * 0.1
    shift = torch.randn(mod_shape, device="cuda", dtype=torch.bfloat16) * 0.1

    fn = adaln if op_name == "adaln" else rms_adaln
    eager_fn = eager_adaln if op_name == "adaln" else eager_rms_adaln
    out = fn(x, scale, shift, 1e-6)
    torch.cuda.synchronize()

    # Validate rows at start, exact INT32_MAX crossing, and tail.
    flat_x = x.reshape(-1, d)
    flat_out = out.reshape(-1, d)
    cross_row = (INT32_MAX // d) + 1  # 699051 * 3072 = 2,147,484,672 > INT32_MAX
    check_rows = [0, 1, cross_row - 1, cross_row, cross_row + 1, b * n - 2, b * n - 1]
    for r in check_rows:
        sample_idx = r // n
        ref_eager = eager_fn(
            flat_x[r : r + 1], scale[sample_idx], shift[sample_idx], 1e-6
        )
        # FP32 reference matches Triton's fp32 accumulation; eager runs in bf16.
        if op_name == "adaln":
            ref_fp32 = (
                functional.layer_norm(flat_x[r : r + 1].float(), (d,), eps=1e-6)
                * (1.0 + scale[sample_idx].float())
                + shift[sample_idx].float()
            ).to(torch.bfloat16)
        else:
            ref_fp32 = (
                functional.rms_norm(flat_x[r : r + 1].float(), (d,), eps=1e-6)
                * (1.0 + scale[sample_idx].float())
                + shift[sample_idx].float()
            ).to(torch.bfloat16)
        torch.testing.assert_close(
            flat_out[r : r + 1].float(), ref_fp32.float(), rtol=1e-2, atol=1e-2
        )
        torch.testing.assert_close(
            flat_out[r : r + 1].float(), ref_eager.float(), rtol=2e-2, atol=2e-2
        )

    del x, scale, shift, out
    torch.cuda.empty_cache()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "op_name,layout,inplace",
    [
        ("rms_rope1", "BHND", False),
        ("rms_rope1", "BHND", True),
        ("rms_rope_split_half1", "BNHD", False),
    ],
    ids=["bhnd_interleaved", "bhnd_inplace", "bnhd_split_half"],
)
def test_triton_rms_rope_large_offset_accuracy(op_name, layout, inplace):
    # 16 * 24 * 48000 * 128 = 2,359,296,000 > INT32_MAX while seq_len <= 65535.
    b, h, s, d = 16, 24, 48000, 128
    tensors_needed = 1 if inplace else 2
    needed_bytes = tensors_needed * b * h * s * d * 2 + s * (d // 2) * 4 * 4 + 1024 * 1024 * 1024
    _require_vram(needed_bytes)

    torch.manual_seed(42)
    if layout == "BHND":
        x = torch.randn((b, h, s, d), device="cuda", dtype=torch.bfloat16)
        freqs = torch.randn((1, 1, s, d // 2, 2, 2), device="cuda", dtype=torch.float32)
    else:
        x = torch.randn((b, s, h, d), device="cuda", dtype=torch.bfloat16)
        freqs = torch.randn((1, s, 1, d // 2, 2, 2), device="cuda", dtype=torch.float32)
    scale = torch.randn((d,), device="cuda", dtype=torch.float32)

    # Batch 14 starts at 14 * 147,456,000 = 2,064,384,000 and crosses INT32_MAX;
    # batch 15 lies strictly above INT32_MAX.
    check_batches = [0, 14, 15]
    saved_inputs = {bi: x[bi : bi + 1].clone() for bi in check_batches}

    if inplace:
        out = rms_rope1_(x, freqs, scale, 1e-6)
        assert out.data_ptr() == x.data_ptr()
    elif op_name == "rms_rope1":
        out = rms_rope1(x, freqs, scale, 1e-6)
    else:
        out = rms_rope_split_half1(x, freqs, scale, 1e-6)
    torch.cuda.synchronize()

    eager_fn = (
        eager_rope.rms_rope_split_half1
        if op_name == "rms_rope_split_half1"
        else eager_rope.rms_rope1
    )
    for bi in check_batches:
        if layout == "BHND":
            x_sl = saved_inputs[bi][:, :, -32:]
            f_sl = freqs[:, :, -32:]
            o_sl = out[bi : bi + 1, :, -32:]
        else:
            x_sl = saved_inputs[bi][:, -32:]
            f_sl = freqs[:, -32:]
            o_sl = out[bi : bi + 1, -32:]
        ref = eager_fn(x_sl, f_sl, scale, 1e-6)
        torch.testing.assert_close(o_sl.float(), ref.float(), rtol=2e-2, atol=2e-2)

    del x, freqs, scale, out, saved_inputs
    torch.cuda.empty_cache()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "shape,freqs_shape,op_name,inplace",
    [
        # numel = 2,242,707,456 > INT32_MAX (SeedVR2 241-frame 4D BHND).
        ((1, 24, 730048, 128), (1, 1, 730048, 64, 2, 2), "apply_rope1", False),
        # Inplace 4D BHND > INT32_MAX.
        ((1, 24, 730048, 128), (1, 1, 730048, 64, 2, 2), "apply_rope1", True),
        # Split-half 3D NHD layout (Trellis-style) > INT32_MAX.
        ((730048, 24, 128), (730048, 1, 64, 2, 2), "apply_rope_split_half1", False),
        # total_elements (pairs) = 2,242,707,456 > INT32_MAX (exercises 64-bit pid/linear index).
        ((1, 24, 1460096, 128), (1, 1, 1460096, 64, 2, 2), "apply_rope1", False),
    ],
    ids=["bhnd_2.24B", "bhnd_inplace_2.24B", "nhd_3d_split_half", "total_pairs_gt_int32"],
)
def test_triton_rope_large_offset_accuracy(shape, freqs_shape, op_name, inplace):
    numel = 1
    for dim in shape:
        numel *= dim
    freqs_numel = 1
    for dim in freqs_shape:
        freqs_numel *= dim
    tensors_needed = 1 if inplace else 2
    needed_bytes = tensors_needed * numel * 2 + freqs_numel * 4 + 1024 * 1024 * 1024
    _require_vram(needed_bytes)

    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    freqs = torch.randn(freqs_shape, device="cuda", dtype=torch.float32)

    if x.ndim == 4:
        seq_len = shape[2]
        # Head 22 starts near 2^31 for seq_len=730048, head 11 for seq_len=1460096.
        head_stride = seq_len * shape[3]
        cross_head = min(INT32_MAX // head_stride, shape[1] - 1)
        check_slices = [
            (0, slice(0, 16)),
            (cross_head, slice(seq_len - 16, seq_len)),
            (shape[1] - 1, slice(seq_len - 16, seq_len)),
        ]
        saved = {
            (hi, sl.start): x[:, hi : hi + 1, sl].clone() for hi, sl in check_slices
        }
    else:
        seq_len = shape[0]
        row_stride = shape[1] * shape[2]
        cross_row = (INT32_MAX // row_stride) + 1
        check_slices = [
            slice(0, 16),
            slice(cross_row - 4, cross_row + 12),
            slice(seq_len - 16, seq_len),
        ]
        saved = {sl.start: x[sl].clone() for sl in check_slices}

    if inplace:
        out = apply_rope1_(x, freqs)
        assert out.data_ptr() == x.data_ptr()
    elif op_name == "apply_rope1":
        out = apply_rope1(x, freqs)
    else:
        out = apply_rope_split_half1(x, freqs)
    torch.cuda.synchronize()

    eager_fn = (
        eager_rope.apply_rope_split_half1
        if op_name == "apply_rope_split_half1"
        else eager_rope.apply_rope1
    )
    if x.ndim == 4:
        for hi, sl in check_slices:
            ref = eager_fn(saved[(hi, sl.start)], freqs[:, :, sl])
            torch.testing.assert_close(
                out[:, hi : hi + 1, sl].float(), ref.float(), rtol=2e-2, atol=2e-2
            )
    else:
        for sl in check_slices:
            ref = eager_fn(saved[sl.start], freqs[sl])
            torch.testing.assert_close(out[sl].float(), ref.float(), rtol=2e-2, atol=2e-2)

    del x, freqs, out, saved
    torch.cuda.empty_cache()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_na3d_large_offset_accuracy():
    # 9 * 32 * 64 * 64 * 16 * 128 = 2,415,919,104 > INT32_MAX.
    b, t, h, w, nh, hd = 9, 32, 64, 64, 16, 128
    needed_bytes = 4 * b * t * h * w * nh * hd * 2 + 2 * 1024 * 1024 * 1024
    _require_vram(needed_bytes)

    torch.manual_seed(42)
    q = torch.randn((b, t, h, w, nh, hd), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out = na3d(q, k, v, [1, 3, 3])
    torch.cuda.synchronize()

    # Batch 0 (offset 0), batch 7 (just below 2^31), and batch 8 (offset starts at 2^31).
    scale = hd ** -0.5
    for bi in (0, 7, 8):
        for ti, hi, wi in ((0, 0, 0), (t - 1, h // 2, w // 2), (t - 1, h - 1, w - 1)):
            h0 = min(max(hi - 1, 0), h - 3)
            w0 = min(max(wi - 1, 0), w - 3)
            kk = k[bi, ti, h0 : h0 + 3, w0 : w0 + 3].reshape(-1, nh, hd).float()
            vv = v[bi, ti, h0 : h0 + 3, w0 : w0 + 3].reshape(-1, nh, hd).float()
            qq = q[bi, ti, hi, wi].float()
            scores = torch.einsum("nd,knd->nk", qq, kk) * scale
            probs = torch.softmax(scores, dim=-1)
            ref = torch.einsum("nk,knd->nd", probs, vv).to(torch.bfloat16)
            torch.testing.assert_close(
                out[bi, ti, hi, wi].float(), ref.float(), rtol=2e-2, atol=2e-2
            )

    del q, k, v, out
    torch.cuda.empty_cache()
