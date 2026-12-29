# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for non-transposed RHS fallback in quantized mm/addmm and F.linear backward.

Covers Comfy-Org/comfy-kitchen#341 across all layouts with deferred logical transpose:
- AsymW4A8Int8Layout
- TensorCoreConvRotW4A4Layout
- TensorCoreAWQW4A16Layout
- TensorCoreSVDQuantW4A4Layout
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as functional

import comfy_kitchen as ck
from comfy_kitchen.tensor import (
    QuantizedTensor,
    TensorCoreAWQW4A16Layout,
    TensorCoreSVDQuantW4A4Layout,
)

from .conftest import rel_err

LAYOUTS = [
    "AsymW4A8Int8Layout",
    "TensorCoreConvRotW4A4Layout",
    "TensorCoreAWQW4A16Layout",
    "TensorCoreSVDQuantW4A4Layout",
]


def _make_layout_weight(
    layout_name: str,
    *,
    device: str,
    dtype: torch.dtype = torch.bfloat16,
    n: int = 64,
    k: int = 256,
) -> QuantizedTensor:
    """Create a non-square (n, k) QuantizedTensor for the requested layout."""
    if layout_name in ("AsymW4A8Int8Layout", "TensorCoreConvRotW4A4Layout"):
        w = torch.randn(n, k, device=device, dtype=dtype) * 0.1
        return QuantizedTensor.from_float(w, layout_name)

    group_size = 64
    if layout_name == "TensorCoreAWQW4A16Layout":
        qdata = torch.randint(-128, 128, (n, k // 2), dtype=torch.int8, device=device)
        wscales = torch.rand(k // group_size, n, dtype=dtype, device=device) * 0.05 + 0.01
        wzeros = torch.randn(k // group_size, n, dtype=dtype, device=device) * 0.02
        params = TensorCoreAWQW4A16Layout.Params(
            scale=wscales,
            orig_dtype=dtype,
            orig_shape=(n, k),
            zeros=wzeros,
            group_size=group_size,
        )
        return QuantizedTensor(qdata, layout_name, params)

    if layout_name == "TensorCoreSVDQuantW4A4Layout":
        rank = 16
        qdata = torch.randint(-128, 128, (n, k // 2), dtype=torch.int8, device=device)
        wscales = torch.rand(k // group_size, n, dtype=dtype, device=device) * 0.05 + 0.01
        proj_down = torch.randn(k, rank, dtype=dtype, device=device) * 0.05
        proj_up = torch.randn(n, rank, dtype=dtype, device=device) * 0.05
        smooth = torch.ones(k, dtype=dtype, device=device)
        params = TensorCoreSVDQuantW4A4Layout.Params(
            scale=wscales,
            orig_dtype=dtype,
            orig_shape=(n, k),
            proj_down=proj_down,
            proj_up=proj_up,
            smooth_factor=smooth,
        )
        return QuantizedTensor(qdata, layout_name, params)

    raise ValueError(f"Unsupported layout: {layout_name}")


@pytest.mark.parametrize("layout_name", LAYOUTS)
@pytest.mark.parametrize("with_bias", [True, False])
def test_linear_backward_2d(seed, device, layout_name, with_bias):
    """functional.linear(x, qw, bias) backward executes aten.mm(grad_output, qw) cleanly."""
    n, k = 64, 256
    dtype = torch.bfloat16
    qw = _make_layout_weight(layout_name, device=device, dtype=dtype, n=n, k=k)
    w_ref = qw.dequantize()

    x = torch.randn(8, k, device=device, dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    bias = torch.randn(n, device=device, dtype=dtype, requires_grad=True) if with_bias else None
    bias_ref = bias.detach().clone().requires_grad_(True) if with_bias else None
    upstream = torch.randn(8, n, device=device, dtype=dtype)

    y = functional.linear(x, qw, bias)
    y_ref = functional.linear(x_ref, w_ref, bias_ref)

    (y * upstream).sum().backward()
    (y_ref * upstream).sum().backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert x.grad.dtype == x.dtype
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-3, atol=1e-3)
    if with_bias:
        assert bias.grad is not None
        torch.testing.assert_close(bias.grad, bias_ref.grad, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("layout_name", LAYOUTS)
@pytest.mark.parametrize("with_bias", [True, False])
def test_linear_backward_3d(seed, device, layout_name, with_bias):
    """3D functional.linear(x, qw, bias) backward succeeds and matches dequantized reference."""
    n, k = 64, 256
    dtype = torch.bfloat16
    qw = _make_layout_weight(layout_name, device=device, dtype=dtype, n=n, k=k)
    w_ref = qw.dequantize()

    x = torch.randn(2, 4, k, device=device, dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    bias = torch.randn(n, device=device, dtype=dtype) if with_bias else None
    upstream = torch.randn(2, 4, n, device=device, dtype=dtype)

    y = functional.linear(x, qw, bias)
    y_ref = functional.linear(x_ref, w_ref, bias)

    (y * upstream).sum().backward()
    (y_ref * upstream).sum().backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("layout_name", LAYOUTS)
def test_linear_backward_nonlinear_loss(seed, device, layout_name):
    """End-to-end nonlinear loss backward produces finite gradients close to reference."""
    n, k = 64, 256
    dtype = torch.bfloat16
    qw = _make_layout_weight(layout_name, device=device, dtype=dtype, n=n, k=k)
    w_ref = qw.dequantize()

    x = torch.randn(8, k, device=device, dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    bias = torch.randn(n, device=device, dtype=dtype)

    (functional.linear(x, qw, bias) ** 2).mean().backward()
    (functional.linear(x_ref, w_ref, bias) ** 2).mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert rel_err(x.grad, x_ref.grad) < 0.25


@pytest.mark.parametrize("layout_name", LAYOUTS)
def test_linear_backward_eager_backend(seed, device, layout_name):
    """Autograd backward also works cleanly under the eager backend."""
    n, k = 64, 256
    dtype = torch.bfloat16
    with ck.use_backend("eager"):
        qw = _make_layout_weight(layout_name, device=device, dtype=dtype, n=n, k=k)
        w_ref = qw.dequantize()
        x = torch.randn(4, k, device=device, dtype=dtype, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        bias = torch.randn(n, device=device, dtype=dtype)
        upstream = torch.randn(4, n, device=device, dtype=dtype)

        (functional.linear(x, qw, bias) * upstream).sum().backward()
        (functional.linear(x_ref, w_ref, bias) * upstream).sum().backward()

    assert x.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("layout_name", LAYOUTS)
def test_mm_fallback_non_transposed_rhs_and_lhs(seed, device, layout_name):
    """Direct torch.mm(a, qw) and torch.mm(qw, b) fall back cleanly to dequantized matmul."""
    n, k = 64, 256
    dtype = torch.bfloat16
    qw = _make_layout_weight(layout_name, device=device, dtype=dtype, n=n, k=k)
    w_ref = qw.dequantize()

    a = torch.randn(8, n, device=device, dtype=dtype)
    got_rhs = torch.mm(a, qw)
    ref_rhs = torch.mm(a, w_ref)
    torch.testing.assert_close(got_rhs, ref_rhs, rtol=1e-3, atol=1e-3)

    b = torch.randn(k, 8, device=device, dtype=dtype)
    got_lhs = torch.mm(qw, b)
    ref_lhs = torch.mm(w_ref, b)
    torch.testing.assert_close(got_lhs, ref_lhs, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("layout_name", LAYOUTS)
def test_addmm_fallback_edge_cases(seed, device, layout_name):
    """torch.addmm falls back cleanly for non-transposed RHS, beta/alpha != 1, and non-1D/broadcast bias."""
    n, k = 64, 256
    dtype = torch.bfloat16
    qw = _make_layout_weight(layout_name, device=device, dtype=dtype, n=n, k=k)
    w_ref = qw.dequantize()

    # Non-transposed RHS: (8, n) @ (n, k) + (k,)
    a = torch.randn(8, n, device=device, dtype=dtype)
    bias_k = torch.randn(k, device=device, dtype=dtype)
    got = torch.addmm(bias_k, a, qw)
    ref = torch.addmm(bias_k, a, w_ref)
    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)

    # Transposed RHS with non-unit beta / alpha
    x = torch.randn(8, k, device=device, dtype=dtype)
    bias_n = torch.randn(n, device=device, dtype=dtype)
    got_scaled = torch.addmm(bias_n, x, qw.t(), beta=2.0, alpha=0.5)
    ref_scaled = torch.addmm(bias_n, x, w_ref.t(), beta=2.0, alpha=0.5)
    torch.testing.assert_close(got_scaled, ref_scaled, rtol=1e-3, atol=1e-3)

    # Transposed RHS with 2D matrix addend
    mat_2d = torch.randn(8, n, device=device, dtype=dtype)
    got_2d = torch.addmm(mat_2d, x, qw.t())
    ref_2d = torch.addmm(mat_2d, x, w_ref.t())
    torch.testing.assert_close(got_2d, ref_2d, rtol=1e-3, atol=1e-3)

    # Transposed RHS with length-1 broadcast bias
    bias_1 = torch.randn(1, device=device, dtype=dtype)
    got_b1 = torch.addmm(bias_1, x, qw.t())
    ref_b1 = torch.addmm(bias_1, x, w_ref.t())
    torch.testing.assert_close(got_b1, ref_b1, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("layout_name", LAYOUTS)
def test_transposed_dequantize_non_square(seed, device, layout_name):
    """qw.t().dequantize() matches qw.dequantize().t() on non-square (N != K) weights."""
    n, k = 64, 256
    dtype = torch.bfloat16
    qw = _make_layout_weight(layout_name, device=device, dtype=dtype, n=n, k=k)
    torch.testing.assert_close(qw.t().dequantize(), qw.dequantize().t(), rtol=0, atol=0)


@pytest.mark.parametrize("layout_name", LAYOUTS)
def test_cross_layout_mm_fallback(seed, device, layout_name):
    """torch.mm with mixed quantized layouts falls back cleanly without layout confusion."""
    n, k = 64, 256
    dtype = torch.bfloat16
    qw_lhs = _make_layout_weight(layout_name, device=device, dtype=dtype, n=n, k=k)
    other = torch.randn(n, k, device=device, dtype=dtype) * 0.1
    qw_rhs = QuantizedTensor.from_float(other, "TensorCoreFP8Layout")

    got = torch.mm(qw_lhs, qw_rhs.t())
    ref = torch.mm(qw_lhs.dequantize(), qw_rhs.dequantize().t())
    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)
