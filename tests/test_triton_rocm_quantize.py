# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton INT8 quantization on ROCm/HIP.

The Triton INT8 kernels round with `libdevice.nearbyint` because the HIP
libdevice mapping does not expose `rint` (issue #343). These tests compile
the quantization kernels on the active GPU backend and pin the numerical
contract against the eager quantizer, including exact round-half-to-even
ties.
"""

import pytest
import torch

pytest.importorskip("triton")

import comfy_kitchen as ck
from comfy_kitchen.backends.eager import quantization as eager_quantization
from comfy_kitchen.backends.eager import w4a8_int8 as eager_w4a8
from comfy_kitchen.backends.triton import quantization as triton_quantization
from comfy_kitchen.backends.triton import w4a8_int8 as triton_w4a8

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP GPU required"),
    pytest.mark.skipif(not getattr(torch.version, "hip", None), reason="ROCm/HIP required"),
]


def test_hip_libdevice_exposes_nearbyint():
    """The generic and HIP libdevice shims must expose nearbyint, and the
    Triton quantization modules must not call CUDA-only libdevice.rint."""
    import inspect

    from triton.language.extra import hip as hip_extra
    from triton.language.extra import libdevice

    assert hasattr(libdevice, "nearbyint")
    assert hasattr(hip_extra.libdevice, "nearbyint")
    # The kernels must not call libdevice.rint: HIP kernels resolve libdevice
    # attributes through the backend mapping, and rint is the intrinsic the
    # HIP path is missing.
    for module in (triton_quantization, triton_w4a8):
        source = inspect.getsource(module)
        assert "libdevice.rint(" not in source


def test_triton_quantize_rowwise_compiles_and_matches_eager(device):
    """triton_quantize_rowwise compiles without AttributeError and matches
    the eager rowwise quantizer, including exact half-to-even ties."""
    rows, cols = 8, 64
    x = torch.randn(rows, cols, device=device, dtype=torch.float32) * 0.1
    # Each row contains 127.0, so the row absmax is exactly 127.0 and the
    # scale is exactly 1.0 (fp32 division is exact). The pinned entries then
    # reach the rounder unmodified and exercise exact round-half-to-even
    # ties: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -1.5 -> -2, -2.5 -> -2.
    x[:, 0] = 127.0
    x[:, 1] = 0.5
    x[:, 2] = 1.5
    x[:, 3] = 2.5
    x[:, 4] = -0.5
    x[:, 5] = -1.5
    x[:, 6] = -2.5
    x[:, 7] = -127.0

    q_triton, s_triton = triton_quantization.triton_quantize_rowwise(x)
    q_eager, s_eager = eager_quantization.quantize_int8_rowwise(x.clone())

    assert q_triton.shape == x.shape
    assert q_triton.dtype == torch.int8
    torch.testing.assert_close(s_triton.squeeze(-1), s_eager.squeeze(-1), rtol=0, atol=0)
    torch.testing.assert_close(q_triton, q_eager, rtol=0, atol=0)

    # Exact tie values land on the half-to-even integers (round-half-away
    # from zero would give 1, 3, -1, -3 instead).
    expected_ties = [0, 2, 2, 0, -2, -2]
    actual_ties = [q_triton[r, i].item() for r in range(rows) for i in range(1, 7)]
    assert actual_ties == expected_ties * rows


def test_triton_int8_linear_matches_eager(device):
    """int8_linear runs the quantize + INT8 GEMM path end to end and lands
    on the eager result within bf16 accumulation tolerance."""
    m, k, n = 16, 256, 64
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    x[:, 0] = 63.5
    weight = torch.randint(-127, 128, (n, k), device=device, dtype=torch.int8)
    weight_scale = torch.tensor([0.01], device=device, dtype=torch.float32)

    out_triton = triton_quantization.int8_linear(x, weight, weight_scale, out_dtype=torch.bfloat16)
    out_eager = eager_quantization.int8_linear(
        x.clone(), weight, weight_scale, out_dtype=torch.bfloat16
    )

    torch.testing.assert_close(out_triton, out_eager, rtol=2e-2, atol=2e-2)


def test_triton_w4a8_requant_matches_eager_grid(device):
    """The fused Triton grouped-dequant requant (libdevice.nearbyint) matches
    the eager round().clamp() grid bit-exactly, on the codebook and the
    uniform (no-codebook) storage paths alike."""
    n, k, group_size = 128, 512, 16
    weight = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.02

    # Codebook storage (default) path.
    q, s_rel, _s_channel, _correction, codebook = eager_w4a8.quantize_w4a8_int8_weight(
        weight, group_size=group_size
    )
    grid_triton = triton_w4a8._dequant_int4_grouped_to_int8(q, s_rel, codebook, group_size)
    grid_eager = eager_w4a8._dequant_int4_grouped_to_int8(q, s_rel, codebook, group_size)
    torch.testing.assert_close(grid_triton, grid_eager, rtol=0, atol=0)

    # Uniform 4-bit storage without a codebook exercises the rounding of
    # level * s_rel directly; the int8 grids must still match bit-exactly.
    q_uniform, s_uniform, _s_channel_u, _, _ = eager_w4a8.quantize_w4a8_int8_weight(
        weight, group_size=group_size, codebook=False
    )
    grid_triton_u = triton_w4a8._dequant_int4_grouped_to_int8(
        q_uniform, s_uniform, None, group_size
    )
    grid_eager_u = eager_w4a8._dequant_int4_grouped_to_int8(q_uniform, s_uniform, None, group_size)
    torch.testing.assert_close(grid_triton_u, grid_eager_u, rtol=0, atol=0)


def test_triton_w4a8_int8_linear_matches_eager(device):
    """w4a8_int8_linear compiles and runs the full dequant + INT8 GEMM path
    and lands on the eager result within bf16 accumulation tolerance."""
    m, k, n = 16, 256, 64
    weight = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.02
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    q, s_rel, s_channel, _correction, codebook = eager_w4a8.quantize_w4a8_int8_weight(
        weight, group_size=16
    )

    out_triton = triton_w4a8.w4a8_int8_linear(
        x, q, s_rel, s_channel, codebook=codebook, group_size=16, out_dtype=torch.bfloat16
    )
    out_eager = ck.backends.eager.w4a8_int8.w4a8_int8_linear(
        x.clone(), q, s_rel, s_channel, codebook=codebook, group_size=16, out_dtype=torch.bfloat16
    )

    torch.testing.assert_close(out_triton, out_eager, rtol=2e-2, atol=2e-2)
