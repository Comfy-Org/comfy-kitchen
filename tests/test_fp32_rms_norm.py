import pytest
import torch
from torch.nn import functional

import comfy_kitchen as ck


def reference(x, weight, eps):
    return functional.rms_norm(x.float(), (x.shape[-1],), weight, eps).to(x.dtype)


def test_fp32_rms_norm_eager_gradient():
    x = torch.randn(2, 5, 17, requires_grad=True)
    weight = torch.randn(17, requires_grad=True)
    actual = ck.fp32_rms_norm(x, weight, 1e-5)
    expected = reference(x, weight, 1e-5)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for a, b in zip(torch.autograd.grad(actual.sum(), (x, weight)),
                    torch.autograd.grad(expected.sum(), (x, weight)), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [128, 6144])
@pytest.mark.parametrize("rows", [1, 3, 4, 65, 478])
@pytest.mark.parametrize("strided", [False, True])
def test_fp32_rms_norm_cuda(width, rows, strided):
    if torch.cuda.get_device_capability() != (12, 0) or not ck.list_backends()["cuda"]["available"]:
        pytest.skip("requires CUDA backend on SM120")
    x = torch.randn((1, rows, 2, width), dtype=torch.float16, device="cuda")
    if strided:
        x = x.transpose(1, 2)
    weight = torch.randn(width, device=x.device)
    kwargs = {"x": x, "weight": weight, "eps": 1e-5}
    with ck.use_backend("cuda"):
        assert ck.registry.get_capable_backend("fp32_rms_norm", kwargs) == "cuda"
        actual = ck.fp32_rms_norm(**kwargs)
    torch.testing.assert_close(actual, reference(x, weight, 1e-5), atol=0, rtol=0)


@pytest.mark.parametrize("shape", [(0, 128), (3, 17), (2, 5, 128)])
def test_fp32_rms_norm_fallback(shape):
    x = torch.randn(shape, dtype=torch.bfloat16)
    weight = torch.randn(shape[-1])
    actual = ck.fp32_rms_norm(x, weight, 1e-3)
    torch.testing.assert_close(actual, reference(x, weight, 1e-3), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fp32_rms_norm_falls_back_for_unaligned_rows():
    data = torch.arange(3 * 129, device="cuda", dtype=torch.float16).reshape(3, 129)
    x = data[:, 1:]
    weight = torch.linspace(-0.7, 1.4, 128, device=x.device)
    torch.testing.assert_close(ck.fp32_rms_norm(x, weight, 1e-5), reference(x, weight, 1e-5),
                               atol=0, rtol=0)


@pytest.mark.parametrize("transpose", [False, True])
def test_fp32_rms_norm_fake_tensor(transpose):
    x = torch.randn(2, 3, 128, dtype=torch.bfloat16)
    if transpose:
        x = x.transpose(0, 1)
    weight = torch.randn(128)
    result = ck.fp32_rms_norm(x, weight, 1e-5)
    assert result.stride() == torch.empty(result.shape).stride()
    torch.testing.assert_close(result, reference(x, weight, 1e-5), atol=0, rtol=0)
    torch.library.opcheck(torch.ops.comfy_kitchen.fp32_rms_norm.default, (x, weight, 1e-5),
                          test_utils=("test_schema", "test_faketensor"))
