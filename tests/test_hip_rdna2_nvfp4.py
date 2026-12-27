"""Correctness and parity tests for native RDNA2 (gfx1030-gfx1036) NVFP4 W4A8 linear."""
import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends.eager.quantization import DTYPE_TO_CODE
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


def test_rdna2_nvfp4_w4a8_edge_cases(monkeypatch):
    """Verify logical K mismatch, 1-element bias broadcast, eager override, and contiguity guard."""
    from comfy_kitchen.backends import hip as hip_backend

    torch.manual_seed(7)
    w = torch.randn(16, 16, device=DEV, dtype=torch.bfloat16)
    w_qt = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")

    # 1) Logical K mismatch must raise instead of zero-padding x.
    bad_x = torch.randn(2, 8, device=DEV, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        torch.mm(bad_x, w_qt.t())
    with pytest.raises(RuntimeError):
        torch.nn.functional.linear(bad_x, w_qt)

    # 2) One-element bias in addmm must broadcast across all output columns.
    zeros_x = torch.zeros(2, 16, device=DEV, dtype=torch.bfloat16)
    scalar_bias = torch.tensor([2.0], device=DEV, dtype=torch.bfloat16)
    out_bias = torch.addmm(scalar_bias, zeros_x, w_qt.t())
    assert torch.equal(out_bias, torch.full((2, 16), 2.0, device=DEV, dtype=torch.bfloat16))

    # 3) Explicit eager backend override bypasses HIP W4A8 and stays bit-exact.
    x = torch.randn(4, 16, device=DEV, dtype=torch.bfloat16)
    orig_w4a8 = hip_backend.nvfp4_w4a8_linear
    monkeypatch.setattr(
        hip_backend,
        "nvfp4_w4a8_linear",
        lambda *a, **kw: pytest.fail("eager override must not call HIP nvfp4_w4a8_linear"),
    )
    with ck.use_backend("eager"):
        out_eager = torch.nn.functional.linear(x, w_qt)
        expected = torch.nn.functional.linear(x, w_qt.dequantize())
    monkeypatch.setattr(hip_backend, "nvfp4_w4a8_linear", orig_w4a8)
    assert torch.equal(out_eager, expected)

    # 4) Direct _C.nvfp4_w4a8_linear binding rejects non-contiguous and misaligned views,
    #    and accepts empty (M >= 2, N == 0) and K == 0 tensors cleanly.
    w_qdata, w_scale, w_bscale = w_qt._qdata, w_qt._params.scale, w_qt._params.block_scale.view(torch.uint8)
    act_q8 = torch.empty((4, 16), device=DEV, dtype=torch.int8)
    act_d16 = torch.empty((4, 1), device=DEV, dtype=torch.float32)
    out_noncontig = torch.empty((4, 32), device=DEV, dtype=torch.bfloat16)[:, ::2]
    with pytest.raises(RuntimeError, match="contiguous"):
        hip_backend._C.nvfp4_w4a8_linear(
            hip_backend._dl(x), hip_backend._dl(w_qdata), hip_backend._dl(w_scale),
            hip_backend._dl(w_bscale), None, hip_backend._dl(act_q8), hip_backend._dl(act_d16),
            hip_backend._dl(out_noncontig), 4, 16, 16, DTYPE_TO_CODE[torch.bfloat16],
            True, hip_backend._stream(x),
        )

    act_q8_misaligned = torch.empty((4 * 16 + 1,), device=DEV, dtype=torch.int8)[1:].view(4, 16)
    out_ok = torch.empty((4, 16), device=DEV, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="aligned"):
        hip_backend._C.nvfp4_w4a8_linear(
            hip_backend._dl(x), hip_backend._dl(w_qdata), hip_backend._dl(w_scale),
            hip_backend._dl(w_bscale), None, hip_backend._dl(act_q8_misaligned), hip_backend._dl(act_d16),
            hip_backend._dl(out_ok), 4, 16, 16, DTYPE_TO_CODE[torch.bfloat16],
            True, hip_backend._stream(x),
        )

    # Empty (M=2, N=0) must pass require_packed_contiguous and return shape (2, 0).
    empty_qw = torch.empty((0, 8), device=DEV, dtype=torch.uint8)
    empty_bs = torch.empty((0, 4), device=DEV, dtype=torch.uint8)
    out_empty_n = hip_backend.nvfp4_w4a8_linear(x[:2].contiguous(), empty_qw, w_scale, empty_bs)
    assert out_empty_n.shape == (2, 0)

    # Empty K=0 contraction must return bias without launching a 0-block quant kernel.
    bias_k0 = torch.full((16,), 3.0, device=DEV, dtype=torch.bfloat16)
    out_k0 = hip_backend.nvfp4_w4a8_linear(
        torch.empty((12, 0), device=DEV, dtype=torch.bfloat16),
        torch.empty((16, 0), device=DEV, dtype=torch.uint8),
        w_scale,
        torch.empty((128, 0), device=DEV, dtype=torch.uint8),
        bias=bias_k0,
    )
    assert torch.equal(out_k0, bias_k0.unsqueeze(0).expand(12, 16))

    # 5) torch.mm and torch.addmm must preserve PyTorch's 2D matrix rank requirement.
    x_3d = torch.randn(2, 4, 16, device=DEV, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        torch.mm(x_3d, w_qt.t())
    with pytest.raises(RuntimeError):
        torch.addmm(scalar_bias, x_3d, w_qt.t())
    # While F.linear continues to support 3D batched activations.
    out_3d = torch.nn.functional.linear(x_3d, w_qt)
    assert out_3d.shape == (2, 4, 16)

    # 6) Cross-device and mixed-dtype operands must fall through to PyTorch errors, not silently convert.
    with pytest.raises(RuntimeError):
        torch.mm(x.float(), w_qt.t())
    with pytest.raises(RuntimeError):
        torch.nn.functional.linear(x, w_qt, bias=torch.zeros(16, device="cpu", dtype=torch.bfloat16))
    with pytest.raises(RuntimeError):
        torch.nn.functional.linear(x, w_qt, bias=torch.zeros(16, device=DEV, dtype=torch.float32))

    # 7) Tiny positive activation block (amax < 3.7e-37) with zeros must not produce NaN.
    x_tiny = torch.zeros((4, 16), device=DEV, dtype=torch.float32)
    x_tiny[:, 0] = 2.0e-38
    out_tiny = hip_backend.nvfp4_w4a8_linear(x_tiny, w_qdata, w_scale, w_bscale, out_dtype=torch.float32)
    assert torch.isfinite(out_tiny).all()

    # 8) Large FP32 activation (~1e32) with tiny global weight scale (~1e-30) must stay finite.
    for rows in (4, 16):  # covers both GEMV (M <= 8) and GEMM (M > 8)
        x_huge = torch.full((rows, 1024), 1.0e32, device=DEV, dtype=torch.float32)
        w_small = torch.full((16, 1024), 1.0e-30, device=DEV, dtype=torch.float32)
        w_small_qt = QuantizedTensor.from_float(w_small, "TensorCoreNVFP4Layout")
        out_huge = torch.nn.functional.linear(x_huge, w_small_qt)
        assert torch.isfinite(out_huge).all()
        ref_huge = torch.nn.functional.linear(x_huge, w_small_qt.dequantize())
        torch.testing.assert_close(out_huge, ref_huge, rtol=3e-2, atol=1e-1)

    # 9) Triton ROCm PTX rejection reports 'qx' for dequantize_nvfp4 and 'x' for quantize_nvfp4.
    if registry.is_available("triton"):
        r_q = registry.validate_backend_for_call(
            "triton", "quantize_nvfp4",
            {"x": x, "per_tensor_scale": w_scale},
        )
        r_dq = registry.validate_backend_for_call(
            "triton", "dequantize_nvfp4",
            {"qx": w_qdata, "per_tensor_scale": w_scale, "block_scales": w_qt._params.block_scale, "output_type": torch.bfloat16},
        )
        assert not r_q.success and r_q.failed_param == "x"
        assert not r_dq.success and r_dq.failed_param == "qx"
