"""Correctness and parity tests for native RDNA2 (gfx1030-gfx1036) NVFP4 W4A8 linear."""
import pytest
import torch

from comfy_kitchen.registry import registry
from comfy_kitchen.tensor import QuantizedTensor

DEV = "cuda"


def _rdna2_available() -> bool:
    if not registry.is_available("hip"):
        return False
    from comfy_kitchen.backends import hip as hip_backend

    return hip_backend._is_rdna2_dot()


pytestmark = pytest.mark.skipif(not _rdna2_available(), reason="requires RDNA2 HIP backend")


@pytest.mark.parametrize(("m", "n", "k"), [(1, 256, 256), (5, 137, 512), (65, 256, 512), (256, 300, 1024)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_rdna2_nvfp4_w4a8_linear_matches_dequant_ref(m, n, k, with_bias):
    torch.manual_seed(m * 19 + n + k)
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16) if with_bias else None

    w_qt = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")
    out = torch.nn.functional.linear(x, w_qt, bias)

    w_dq = w_qt.dequantize().float()
    ref = x.float() @ w_dq.t()
    if bias is not None:
        ref = ref + bias.float()
    ref = ref.to(torch.bfloat16)

    scale = ref.float().abs().max().item()
    assert out.shape == (m, n)
    # Dynamic block-16 Q8_0 activation quantization introduces ~0.5-1.5% relative error.
    assert (out.float() - ref.float()).abs().max().item() < 0.03 * max(scale, 1e-3)


def test_rdna2_nvfp4_w4a8_env_opt_out(monkeypatch):
    torch.manual_seed(42)
    x = torch.randn(32, 256, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(128, 256, device=DEV, dtype=torch.bfloat16)
    w_qt = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")
    expected = torch.nn.functional.linear(x, w_qt.dequantize())

    monkeypatch.setenv("COMFY_KITCHEN_HIP_NVFP4_W4A8", "0")
    out = torch.nn.functional.linear(x, w_qt)
    assert torch.equal(out, expected)
