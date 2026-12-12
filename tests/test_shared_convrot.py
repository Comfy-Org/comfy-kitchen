# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from comfy_kitchen.backends import cuda
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

from .conftest import requires_cuda_backend


def test_private_group_lifetime(monkeypatch):
    x = torch.zeros(3, 5, 256)
    prepared = []
    calls = []

    def prepare(rows, group_size):
        assert group_size == 256 and rows.shape == (15, 256)
        prepared.append((rows.clone(), object()))
        return prepared[-1]

    def project(src, weight, scale, *, convrot, prepared):
        assert x is src and convrot
        calls.append(prepared)
        if weight is None:
            raise RuntimeError("projection failed")
        return prepared[0] + weight

    monkeypatch.setattr(cuda, "quantize_int8_rowwise_convrot64", prepare)
    monkeypatch.setattr(cuda, "_int8_linear", project)
    operands = [(i, None) for i in range(4)]
    for invalid in (x[:1, :2], x[..., :128], torch.zeros(3, 16640)):
        assert cuda._shared_convrot_linears(invalid, operands) is NotImplemented
    assert not calls and not prepared
    with pytest.raises(RuntimeError, match="projection failed"):
        cuda._shared_convrot_linears(x, [*operands, (None, None)])
    x.add_(2)
    result = cuda._shared_convrot_linears(x, operands)
    assert len(prepared) == 2 and len(calls) == 9
    assert all(v is prepared[i >= 5] for i, v in enumerate(calls))
    assert all((out == 2 + i).all() for i, out in enumerate(result))


@requires_cuda_backend
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_shared_cuda_dispatch(dtype, monkeypatch):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80 or later")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), registry.use_backend("cuda"):
        x = torch.randn(1, 257, 6144, dtype=dtype, device="cuda")
        weights = tuple(QuantizedTensor.from_float(
            torch.randn(n, 6144, device=x.device, dtype=dtype),
            "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256,
        ) for n in (256, 512, 512, 256))
        group = TensorWiseINT8Layout.linear_shared_input
        calls = []
        quantize = cuda.quantize_int8_rowwise_convrot64

        def count(*args):
            calls.append(torch.cuda.current_stream())
            return quantize(*args)

        monkeypatch.setattr(cuda, "quantize_int8_rowwise_convrot64", count)
        assert group(x, (*weights, weights[0].t())) is NotImplemented
        assert group(x[:, ::2], weights) is NotImplemented
        assert group(x[:, :2], weights) is NotImplemented
        with registry.use_backend("eager"):
            assert group(x, weights) is NotImplemented
        assert not calls
        for size in (2, 4):
            x.neg_()
            expected = tuple(torch.nn.functional.linear(x, w) for w in weights[:size])
            actual = group(x, weights[:size])
            assert actual is not NotImplemented and len(actual) == size
            assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
        assert calls == [stream, stream]
