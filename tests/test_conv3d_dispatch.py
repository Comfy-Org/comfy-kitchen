# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wrapper dispatch tests on CPU, plus public pointwise coverage on HIP."""

from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional

import comfy_kitchen as ck
from comfy_kitchen.backends import hip

CL3D = torch.channels_last_3d

@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("with_out", [False, True])
def test_hip_pointwise_uses_linear(with_bias, with_residual, window, with_out, monkeypatch, seed):
    native = Mock(side_effect=AssertionError("pointwise convolution must use linear"))
    monkeypatch.setattr(hip, "_wmma_fp16_conv3d", native)
    x = torch.randn(2, 8, 4, 5, 6, dtype=torch.float16).contiguous(memory_format=CL3D)
    x = x[:, :, 1:3, :3, :4]
    if not window:
        x = x.contiguous(memory_format=CL3D)
    weight = torch.randn(8, 8, 1, 1, 1, dtype=x.dtype) * 0.02
    bias = torch.randn(8, dtype=x.dtype) if with_bias else None
    residual = torch.randn_like(x) if with_residual else None
    before = x.clone()
    reference = functional.conv3d(x.float(), weight.float(), None if bias is None else bias.float())
    if residual is not None:
        reference += residual.float()
    if with_out:
        backing = torch.full((2, 8, 4, 5, 6), 7.0, dtype=x.dtype).contiguous(memory_format=CL3D)
        expected = backing.clone()
        got = backing[:, :, 1:3, :3, :4]
        hip.fp16_conv3d_out(x, weight, bias, residual, [1, 1, 1], got)
        expected[:, :, 1:3, :3, :4].copy_(got)
        assert torch.equal(backing, expected)
    else:
        got = hip.fp16_conv3d(x, weight, bias, residual, [1, 1, 1])
        assert got.is_contiguous(memory_format=CL3D)
    native.assert_not_called()
    assert torch.equal(x, before)
    torch.testing.assert_close(got.float(), reference, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("stride", [[2, 1, 1], [0, 1, 1]])
@pytest.mark.parametrize("with_out", [False, True])
def test_hip_strided_pointwise_keeps_convolution(stride, with_out, monkeypatch, seed):
    monkeypatch.setattr(hip, "_wmma_fp16_conv3d", Mock(return_value=None))
    monkeypatch.setattr(functional, "linear", Mock(side_effect=AssertionError("not unit stride")))
    x = torch.randn(1, 8, 3, 2, 2, dtype=torch.float16).contiguous(memory_format=CL3D)
    weight = torch.randn(8, 8, 1, 1, 1, dtype=x.dtype)
    if stride[0] == 0:
        with pytest.raises(RuntimeError):
            if with_out:
                hip.fp16_conv3d_out(x, weight, None, None, stride, torch.empty_like(x))
            else:
                hip.fp16_conv3d(x, weight, None, None, stride)
    else:
        reference = functional.conv3d(x, weight, stride=stride)
        if with_out:
            got = torch.empty_like(reference)
            hip.fp16_conv3d_out(x, weight, None, None, stride, got)
        else:
            got = hip.fp16_conv3d(x, weight, None, None, stride)
        assert torch.equal(got, reference)


@pytest.mark.skipif(
    ck.registry.get_constraints("hip", "fp16_conv3d") is None,
    reason="HIP fp16_conv3d required",
)
@pytest.mark.parametrize("with_bias,with_residual", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("with_out", [False, True])
def test_hip_pointwise_public_op(with_bias, with_residual, with_out, seed):
    x = torch.randn(2, 8, 4, 5, 6, dtype=torch.float16, device="cuda").contiguous(memory_format=CL3D)
    x = x[:, :, 1:3, :3, :4]
    weight = torch.randn(16, 8, 1, 1, 1, dtype=x.dtype, device=x.device) * 0.02
    bias = torch.randn(16, dtype=x.dtype, device=x.device) if with_bias else None
    residual = torch.randn(2, 16, 2, 3, 4, dtype=x.dtype, device=x.device) if with_residual else None
    reference = functional.conv3d(x.float(), weight.float(), None if bias is None else bias.float())
    if residual is not None:
        reference += residual.float()
    out = None
    if with_out:
        out = torch.empty(2, 16, 2, 4, 5, dtype=x.dtype, device=x.device)[:, :, :, :3, :4]
    with ck.use_backend("hip"):
        got = ck.fp16_conv3d(x, weight, bias, residual, out=out)
    if out is not None:
        assert got.data_ptr() == out.data_ptr()
    else:
        assert got.is_contiguous(memory_format=CL3D)
    torch.testing.assert_close(got.float(), reference, atol=2e-3, rtol=2e-3)
