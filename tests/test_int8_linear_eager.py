# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The eager int8_linear CPU path swaps the matmul operands to avoid copying
the weight on every call; these tests pin its numerics against the float
reference across the swapped and fallback shapes."""

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends.eager.quantization import (
    _build_hadamard,
    _rotate_activation,
    int8_linear,
)


def _reference(x, weight, weight_scale, convrot, groupsize):
    if convrot:
        h = _build_hadamard(groupsize, device=x.device, dtype=x.dtype)
        x = _rotate_activation(x, h, groupsize)
    scaled = weight.to(torch.float32) * weight_scale.reshape(-1, 1)
    return x.to(torch.float32) @ scaled.T


def _run(shape, n, k, convrot, kwargs=None):
    torch.manual_seed(0)
    x = torch.randn(*shape, k, dtype=torch.float32)
    weight = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    weight_scale = torch.rand(n, dtype=torch.float32) * 0.02 + 0.005
    groupsize = None
    if convrot:
        groupsize = next(g for g in (256, 64, 16, 4) if k % g == 0)
    kwargs = dict(kwargs or {})
    if convrot:
        kwargs["convrot"] = True
        kwargs["convrot_groupsize"] = groupsize
    with ck.registry.use_backend("eager"):
        out = int8_linear(x, weight, weight_scale, out_dtype=torch.float32, **kwargs)
    ref = _reference(x, weight, weight_scale, convrot, groupsize)
    rel = (out - ref).abs().max().item() / (ref.abs().max().item() + 1e-9)
    assert out.shape == (*shape, n)
    assert rel < 0.03, f"rel={rel:.4f}"


@pytest.mark.parametrize("shape,n,k,convrot", [
    ((1,), 128, 64, False),       # M == 1: the swapped path
    ((1,), 128, 256, True),       # swapped path with ConvRot
    ((17,), 96, 64, False),       # M > 1
    ((2, 5,), 64, 128, False),    # 3D input
    ((1,), 32, 65, False),        # K not a multiple of 8: the fallback path
    ((1,), 48, 68, True),         # fallback-shaped K with ConvRot (groupsize 4)
])
def test_eager_int8_linear_matches_float_reference(shape, n, k, convrot):
    _run(shape, n, k, convrot)


def test_eager_int8_linear_output_dtype():
    torch.manual_seed(0)
    x = torch.randn(1, 64)
    weight = torch.randint(-127, 128, (16, 64), dtype=torch.int8)
    weight_scale = torch.full((16,), 0.01)
    with ck.registry.use_backend("eager"):
        out = int8_linear(x, weight, weight_scale, out_dtype=torch.float32)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
