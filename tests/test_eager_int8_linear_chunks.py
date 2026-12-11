# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact scaling and temporary lifetimes in eager INT8 output assembly."""

import weakref

import pytest
import torch

from comfy_kitchen.backends.eager import quantization


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale_shape", [(), (64,), (64, 1)])
@pytest.mark.parametrize("with_epilogue", [False, True])
@pytest.mark.parametrize("chunk_rows", [3, 64])
def test_eager_int8_chunk_scaling_is_exact(
    dtype, scale_shape, with_epilogue, chunk_rows, monkeypatch, device, seed
):
    # Lower only the allocation budget so CI exercises a ragged final chunk
    # without allocating hundreds of MiB. The per-element operations are unchanged.
    monkeypatch.setattr(quantization, "_INT8_LINEAR_SCALE_CHUNK_BYTES", chunk_rows * 64 * 4)
    x = torch.randn(1, 7, 128, device=device, dtype=dtype)
    weight = torch.randint(-127, 128, (64, 128), device=device, dtype=torch.int8)
    scale = torch.rand(scale_shape, device=device) * 0.02 + 0.001
    bias = torch.randn(64, device=device) if with_epilogue else None
    residual = torch.randn(1, 7, 64, device=device) if with_epilogue else None
    residual_scale = torch.randn(64, device=device) if with_epilogue else None

    with torch.inference_mode():
        x_int8, x_scale = quantization.quantize_int8_rowwise(x.reshape(-1, 128))
        accumulator = quantization._int8_matmul_accumulate(x_int8, weight.T.contiguous())
        expected = (accumulator.float() * (x_scale * scale.reshape(1, -1))).to(dtype)
        if bias is not None:
            expected = expected + bias.to(dtype).reshape(1, -1)
        expected = expected.reshape(1, 7, 64)
        if residual is not None:
            expected = torch.addcmul(residual.to(dtype), expected, residual_scale.to(dtype))

        actual = quantization.int8_linear(
            x,
            weight,
            scale,
            bias=bias,
            out_dtype=dtype,
            residual=residual,
            residual_scale=residual_scale,
        )

    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    assert actual.is_contiguous()
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_eager_int8_chunks_are_copied_and_released(monkeypatch, device, seed):
    monkeypatch.setattr(quantization, "_INT8_LINEAR_SCALE_CHUNK_BYTES", 3 * 64 * 4)
    x = torch.randn(7, 128, device=device)
    weight = torch.randint(-127, 128, (64, 128), device=device, dtype=torch.int8)
    scale = torch.tensor(0.01, device=device)
    real_cat = torch.cat
    real_copy = torch.Tensor.copy_
    chunk_refs = []
    copied_rows = []
    destinations = []

    def reject_output_cat(tensors, dim=0, **kwargs):
        assert all(tensor.dtype == torch.int8 for tensor in tensors), "retained output chunks"
        return real_cat(tensors, dim=dim, **kwargs)

    def track_copy(destination, source, *args, **kwargs):
        assert all(reference() is None for reference in chunk_refs), "previous chunk still alive"
        chunk_refs.append(weakref.ref(source))
        copied_rows.append(source.shape[0])
        destinations.append(destination.untyped_storage().data_ptr())
        return real_copy(destination, source, *args, **kwargs)

    monkeypatch.setattr(torch, "cat", reject_output_cat)
    monkeypatch.setattr(torch.Tensor, "copy_", track_copy)
    with torch.inference_mode():
        result = quantization.int8_linear(x, weight, scale, out_dtype=torch.float32)

    assert copied_rows == [3, 3, 1]
    assert len(set(destinations)) == 1
    assert destinations[0] == result.untyped_storage().data_ptr()
    assert all(reference() is None for reference in chunk_refs)
