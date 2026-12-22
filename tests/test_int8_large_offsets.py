# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for 64-bit pointer offset gating in Triton INT8 GEMM kernels."""

import pytest
import torch

pytest.importorskip("triton")

from comfy_kitchen.backends.triton.quantization import (
    _int8_matmul_dequant_kernel,
    _int8_matmul_dequant_per_row_kernel,
    _int8_matmul_needs_int64,
)

INT32_MAX = (1 << 31) - 1


def test_int8_matmul_needs_int64_boundaries():
    # Exact fit inside int32
    assert not _int8_matmul_needs_int64(4096, 4096, 4096, 4096, 1, 1, 4096, 4096, 1)
    assert not _int8_matmul_needs_int64(0, 4096, 4096, 4096, 1, 1, 4096, 4096, 1)
    # m*k > INT32_MAX
    assert _int8_matmul_needs_int64(131073, 128, 16384, 16384, 1, 1, 16384, 128, 1)
    # k*n > INT32_MAX
    assert _int8_matmul_needs_int64(128, 131073, 16384, 16384, 1, 1, 16384, 131073, 1)
    # m*n > INT32_MAX
    assert _int8_matmul_needs_int64(140000, 16384, 256, 256, 1, 1, 256, 16384, 1)
    # stride_ak * max_block_k > INT32_MAX (e.g. non-contiguous large stride)
    assert _int8_matmul_needs_int64(64, 64, 64, 1, (INT32_MAX // 32) + 1, 1, 64, 64, 1)
    # stride_bk * max_block_k > INT32_MAX
    assert _int8_matmul_needs_int64(64, 64, 64, 64, 1, (INT32_MAX // 32) + 1, 1, 64, 1)
    # Exact boundary: max offset == INT32_MAX
    assert not _int8_matmul_needs_int64(2, 2, 1, INT32_MAX, 1, 1, 1, 1, 1)
    # Exact boundary + 1: max offset == INT32_MAX + 1
    assert _int8_matmul_needs_int64(2, 2, 1, INT32_MAX + 1, 1, 1, 1, 1, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("per_row", [False, True])
def test_triton_int8_matmul_int32_int64_parity(has_bias, per_row):
    """Non-multiple tail shape with varying scales and bias: use_int64=False and True match."""
    import triton

    device = "cuda"
    torch.manual_seed(7)
    m, n, k = 193, 257, 300
    a = torch.randint(-12, 13, (m, k), device=device, dtype=torch.int8)
    b = torch.randint(-12, 13, (n, k), device=device, dtype=torch.int8)
    sa = torch.rand((m, 1), device=device, dtype=torch.float32) * 0.1 + 0.01
    sb = (
        torch.rand((n, 1), device=device, dtype=torch.float32) * 0.1 + 0.01
        if per_row
        else torch.rand((1,), device=device, dtype=torch.float32) * 0.1 + 0.01
    )
    bias = torch.randn((n,), device=device, dtype=torch.float32) * 0.5 if has_bias else a
    c_i32 = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    c_i64 = torch.empty((m, n), device=device, dtype=torch.bfloat16)

    def grid(meta):
        return (triton.cdiv(m, meta["block_m"]) * triton.cdiv(n, meta["block_n"]),)

    kernel = _int8_matmul_dequant_per_row_kernel if per_row else _int8_matmul_dequant_kernel
    for c_out, use_int64 in ((c_i32, False), (c_i64, True)):
        kernel[grid](
            a_ptr=a,
            b_ptr=b,
            c_ptr=c_out,
            a_scale_ptr=sa,
            b_scale_ptr=sb,
            bias_ptr=bias,
            m=m,
            n=n,
            k=k,
            stride_am=a.stride(0),
            stride_ak=a.stride(1),
            stride_bk=b.stride(1),
            stride_bn=b.stride(0),
            stride_cm=c_out.stride(0),
            stride_cn=c_out.stride(1),
            has_bias=has_bias,
            use_int64=use_int64,
        )
    torch.cuda.synchronize()
    ref = (a.float() @ b.float().T) * (sa * (sb.T if per_row else sb)) + (
        bias[None, :] if has_bias else 0.0
    )
    torch.testing.assert_close(c_i32.float(), c_i64.float(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(c_i64.float(), ref.bfloat16().float(), atol=1e-4, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "m,n,k,has_bias",
    [
        (131073, 128, 16384, False),  # m*k > 2^31
        (128, 131073, 16384, False),  # k*n > 2^31
        (140000, 16384, 256, True),  # m*n > 2^31 with bias
    ],
)
@pytest.mark.parametrize("per_row", [False, True])
def test_triton_int8_matmul_large_offset_accuracy(m, n, k, has_bias, per_row):
    import triton

    device = "cuda"
    needed_bytes = m * k + n * k + m * n * 2 + 512 * 1024 * 1024
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < needed_bytes:
        pytest.skip(f"need {needed_bytes / 1e9:.1f}GB free, have {free_bytes / 1e9:.1f}GB")

    torch.manual_seed(42)
    a = torch.randint(-5, 6, (m, k), device=device, dtype=torch.int8)
    b = torch.randint(-5, 6, (n, k), device=device, dtype=torch.int8)
    c = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    # Varying row/col scales and bias catch misaligned/overflowed epilogue indexing.
    sa = ((torch.arange(m, device=device, dtype=torch.float32) % 17) + 1).view(m, 1) * 0.01
    sb = (
        (((torch.arange(n, device=device, dtype=torch.float32) % 13) + 1).view(n, 1) * 0.01)
        if per_row
        else torch.tensor([0.07], device=device, dtype=torch.float32)
    )
    bias = (
        (((torch.arange(n, device=device, dtype=torch.float32) % 19) - 9) * 0.1) if has_bias else a
    )

    stride_am, stride_ak = a.stride(0), a.stride(1)
    stride_bk, stride_bn = b.stride(1), b.stride(0)
    stride_cm, stride_cn = c.stride(0), c.stride(1)
    use_int64 = _int8_matmul_needs_int64(
        m, n, k, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn
    )
    assert use_int64 is True

    def grid(meta):
        return (triton.cdiv(m, meta["block_m"]) * triton.cdiv(n, meta["block_n"]),)

    kernel = _int8_matmul_dequant_per_row_kernel if per_row else _int8_matmul_dequant_kernel
    kernel[grid](
        a_ptr=a,
        b_ptr=b,
        c_ptr=c,
        a_scale_ptr=sa,
        b_scale_ptr=sb,
        bias_ptr=bias,
        m=m,
        n=n,
        k=k,
        stride_am=stride_am,
        stride_ak=stride_ak,
        stride_bk=stride_bk,
        stride_bn=stride_bn,
        stride_cm=stride_cm,
        stride_cn=stride_cn,
        has_bias=has_bias,
        use_int64=use_int64,
    )
    torch.cuda.synchronize()

    check_rows = sorted(set([0, m - 1] + ([131071, 131072] if m > 131072 else [])))
    col_slices = [slice(0, min(n, 64))]
    if n > 128:
        col_slices.append(slice(n - 64, n))
    if n > 131072:
        col_slices.append(slice(131071, 131073))
    for r in check_rows:
        for cs in col_slices:
            sb_s = sb[cs].T if per_row else sb
            ref = (a[r : r + 1].float() @ b[cs].float().T) * (sa[r : r + 1] * sb_s)
            if has_bias:
                ref = ref + bias[None, cs]
            torch.testing.assert_close(
                c[r : r + 1, cs].float(), ref.bfloat16().float(), atol=1e-4, rtol=1e-2
            )
