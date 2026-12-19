"""Numerical and stream-order qualification for separate-input ConvRot."""

import pytest
import torch
import torch.nn.functional as F

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

from .conftest import requires_cuda_backend


def test_gated_linear_declines_cpu():
    x = torch.empty(9, 6144, dtype=torch.float16)
    assert TensorWiseINT8Layout.prepare_gated_linear(x, x, None, "swiglu") is NotImplemented


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("k", [6144, 12288, 16384])
@pytest.mark.parametrize("transform", ["swiglu", "sigmoid_gate"])
@requires_cuda_backend
@torch.inference_mode()
def test_gated_convrot_exact(dtype, k, transform):
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires TMA")
    if not hasattr(cuda._C, "quantize_int8_gated_convrot"):
        pytest.fail("the installed CUDA binding predates separate-input ConvRot")
    device = torch.device("cuda", torch.cuda.current_device())
    first, second = torch.cuda.Stream(device), torch.cuda.Stream(device)
    with torch.cuda.stream(first), ck.use_backend("cuda"):
        torch.manual_seed(47)
        a = torch.randn(3, 11, k, device=device, dtype=dtype)
        b = torch.randn_like(a)
        # Exercise every input bit pattern and keep ordinary random rows last.
        # The zero, subnormal and nonfinite cases use the unfused CUDA route
        # as the contract for downstream rotation and quantization.
        patterns = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16).view(dtype)
        gated = a if transform == "swiglu" else b
        gated.flatten()[:patterns.numel()].copy_(patterns)
        a[-1, -2].zero_()
        b[-1, -1].fill_(torch.finfo(dtype).tiny / 8)
        eager = F.silu(a) * b if transform == "swiglu" else a * b.sigmoid()
        expected = cuda.quantize_int8_rowwise_convrot64(eager.view(-1, k), 256)
        actual = cuda._quantize_int8_gated_convrot(a.view(-1, k), b.view(-1, k), transform)
        if actual is NotImplemented:
            pytest.skip("CUDA wheel has no eligible TMA image for this device")
        # Use finite rows for downstream GEMM comparisons.
        a = a[1:].contiguous()
        b = b[1:].contiguous()
        eager = eager[1:].contiguous()
        q = torch.randint(-127, 128, (128, k), device=device, dtype=torch.int8)
        scale = torch.full((128,), 0.003, device=device, dtype=torch.float32)
        params = TensorWiseINT8Layout.Params(
            scale=scale, orig_dtype=dtype, orig_shape=tuple(q.shape),
            is_weight=True, convrot=True, convrot_groupsize=256,
        )
        weight = QuantizedTensor(q, "TensorWiseINT8Layout", params)
        expected_output = F.linear(eager, weight)

    # The table is first used on a different stream with independent inputs.
    with torch.cuda.stream(second), ck.use_backend("cuda"):
        a2 = torch.randn(19, k, dtype=dtype, device=device)
        b2 = torch.randn_like(a2)
        eager2 = F.silu(a2) * b2 if transform == "swiglu" else a2 * b2.sigmoid()
        expected2 = cuda.quantize_int8_rowwise_convrot64(eager2, 256)
        actual2 = cuda._quantize_int8_gated_convrot(a2, b2, transform)
        assert actual2 is not NotImplemented
        assert torch.equal(actual2[0], expected2[0])
        assert torch.equal(actual2[1].view(torch.int32), expected2[1].view(torch.int32))

    with torch.cuda.stream(first), ck.use_backend("cuda"):
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1].view(torch.int32), expected[1].view(torch.int32))
        assert not torch.equal(actual[0][-5:], actual[0][-6:-1])
        project = TensorWiseINT8Layout.prepare_gated_linear(a, b, weight, transform)
        assert project is not NotImplemented
        actual_output = project()
        assert torch.equal(actual_output.view(torch.int16), expected_output.view(torch.int16))
        assert actual_output.data_ptr() != project().data_ptr()
        assert TensorWiseINT8Layout.prepare_gated_linear(a[..., ::2], b[..., ::2], weight, transform) is NotImplemented
        unaligned = torch.empty(a.numel() + 1, device=device, dtype=dtype)[1:].view(a.shape)
        assert TensorWiseINT8Layout.prepare_gated_linear(unaligned, b, weight, transform) is NotImplemented
