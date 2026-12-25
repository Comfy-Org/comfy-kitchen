# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for INT8 block-wise quantization."""

import dataclasses
import types

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

from .conftest import (
    assert_values_close,
    cuda_backend_available,
    get_capable_backends,
    rel_err,
    requires_cuda_backend,
)

COMFYUI_NVIDIA_16_SERIES = (
    "1660",
    "1650",
    "1630",
    "T500",
    "T550",
    "T600",
    "MX550",
    "MX450",
    "CMP 30HX",
    "T2000",
    "T1000",
    "T1200",
)


@pytest.fixture
def resident_int8_group(device):
    rows, k = (16, 48, 32), 256
    sizes = [n * k + 4 * n + 64 for n in rows]
    buf = torch.full((128 + sum(sizes),), 73, dtype=torch.uint8, device=device)
    span = buf[64:-64]
    weights, offset = [], 0
    for i, (n, size) in enumerate(zip(rows, sizes, strict=True)):
        q = span[offset:offset + n * k].view(torch.int8).view(n, k)
        q.copy_(torch.randint(-128, 128, q.shape, device=device, dtype=torch.int8))
        scale = span[offset + n * k:offset + n * k + 4 * n].view(torch.float32)
        scale.copy_(torch.linspace(0.01 * (i + 1), 0.03 * (i + 1), n, device=device))
        params = TensorWiseINT8Layout.Params(
            scale=scale.view(n, 1), orig_shape=(n, k), orig_dtype=torch.float32,
        )
        weights.append(QuantizedTensor(q, "TensorWiseINT8Layout", params))
        offset += size
    return buf, span, weights


@pytest.mark.parametrize("convrot", [False, True])
def test_resident_int8_relayout_preserves_weights_and_linear(resident_int8_group, convrot):
    buf, span, weights = resident_int8_group
    for i, w in enumerate(weights):
        # Two different scalar scales plus row scales must not become one scalar.
        scale = w.params.scale[:1].reshape(()) if not convrot and i < 2 else w.params.scale
        weights[i] = QuantizedTensor(w._qdata, "TensorWiseINT8Layout", dataclasses.replace(
            w.params, scale=scale, convrot=convrot,
        ))
    codes = torch.cat([w._qdata for w in weights])
    scales = torch.cat([w.params.scale.reshape(-1).expand(w.shape[0]) for w in weights])
    dense = torch.cat([w.dequantize() for w in weights])
    x = torch.randn(3, 256, device=span.device)
    expected = torch.cat([torch.nn.functional.linear(x, w) for w in weights], dim=-1)
    combined, views = ck.try_relayout_weights(weights, span)
    assert torch.equal(combined._qdata, codes)
    assert torch.equal(combined.params.scale.flatten(), scales)
    assert torch.equal(combined.dequantize(), dense)
    assert combined.params.convrot == convrot
    assert combined.data_ptr() == span.data_ptr()
    assert torch.all(buf[:64] == 73) and torch.all(buf[-64:] == 73)
    row = 0
    for view, original in zip(views, weights, strict=True):
        n = original.shape[0]
        assert view.data_ptr() == combined.data_ptr() + row * 256
        assert torch.equal(view.dequantize(), dense[row:row + n])
        assert span.data_ptr() <= view.params.scale.data_ptr()
        assert view.params.scale.data_ptr() + view.params.scale.nbytes <= span.data_ptr() + span.nbytes
        torch.testing.assert_close(torch.nn.functional.linear(x, view), expected[:, row:row + n])
        row += n
    torch.testing.assert_close(torch.nn.functional.linear(x, combined), expected)


def test_resident_int8_relayout_declines_without_writes(resident_int8_group):
    buf, span, weights = resident_int8_group
    a, b, _ = weights
    before = buf.clone()
    for change in ({"convrot": True}, {"orig_dtype": torch.float16}, {"is_weight": False},
                   {"transposed": True}, {"tiled": True}, {"orig_shape": (48, 128)}, {"scale": b.params.scale[:2]}):
        incompatible = QuantizedTensor(b._qdata, "TensorWiseINT8Layout", dataclasses.replace(b.params, **change))
        assert ck.try_relayout_weights((a, incompatible), span) is NotImplemented
    tiled_first = QuantizedTensor(a._qdata, "TensorWiseINT8Layout", dataclasses.replace(a.params, tiled=True))
    assert ck.try_relayout_weights((tiled_first, b), span) is NotImplemented
    rotated = [QuantizedTensor(w._qdata, "TensorWiseINT8Layout", dataclasses.replace(
        w.params, convrot=True, convrot_groupsize=group,
    )) for w, group in zip((a, b), (128, 256), strict=True)]
    assert ck.try_relayout_weights(rotated, span) is NotImplemented
    # Codes fit, but no room remains for the output row scales.
    assert ck.try_relayout_weights((a,), span[:a._qdata.nbytes]) is NotImplemented
    with pytest.raises(ValueError):
        ck.try_relayout_weights((b, a), span)
    assert torch.equal(buf, before)


def test_cuda_int8_cublas_turing_n_alignment(monkeypatch):
    """CUDA cuBLAS fallback pads Turing skinny N to 32."""
    from comfy_kitchen.backends import cuda

    calls = []

    def fake_get_device_capability(device_index):
        calls.append(device_index)
        return (7, 5)

    cuda._turing_device_cache.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", fake_get_device_capability)

    class FakeCudaTensor:
        is_cuda = True

        def get_device(self):
            return 0

    tensor = FakeCudaTensor()
    assert cuda._cublas_int8_n_alignment(tensor) == 32
    assert cuda._round_up(17, cuda._cublas_int8_n_alignment(tensor)) == 32
    assert calls == [0]


@requires_cuda_backend
@pytest.mark.parametrize("rows", [16, 17, 32, 33, 591])
def test_turing_int8_cublas_ragged_prefill(rows, device):
    if torch.cuda.get_device_capability(device) != (7, 5):
        pytest.skip("Turing cuBLASLt alignment")

    # Odd K and N also exercise trimming an accumulator padded on both axes.
    x = torch.randint(-7, 8, (rows, 257), device=device, dtype=torch.int8)
    weight = torch.randint(-7, 8, (65, 257), device=device, dtype=torch.int8)
    result = cuda._cublas_int8_mm(x, weight, torch.cuda.current_stream(device).cuda_stream)
    expected = x.cpu().int() @ weight.cpu().int().T
    assert result.is_contiguous()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_nvidia_16_series_list_matches_comfyui():
    assert cuda._NVIDIA_16_SERIES == COMFYUI_NVIDIA_16_SERIES


@pytest.mark.parametrize("device_name", COMFYUI_NVIDIA_16_SERIES)
def test_turing_devices_without_tensor_cores_keep_fallback(device_name, monkeypatch):
    cuda._turing_device_cache.clear()
    cuda._nvidia_16_series_device_cache.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device_index: (7, 5))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device_index: f"NVIDIA {device_name}")

    assert cuda._cuda_device_is_turing(0)
    assert cuda._cuda_device_is_nvidia_16_series(0)
    assert not cuda._cuda_device_should_use_turing_kernels(0)


@pytest.mark.parametrize(
    "device_name",
    [
        "NVIDIA GeForce RTX 2060",
        "NVIDIA GeForce RTX 2080 Ti",
        "NVIDIA Quadro RTX 5000",
        "NVIDIA TITAN RTX",
        "Tesla T4",
    ],
)
def test_turing_tensor_core_devices_use_native_kernels(device_name, monkeypatch):
    cuda._turing_device_cache.clear()
    cuda._nvidia_16_series_device_cache.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device_index: (7, 5))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device_index: device_name)

    assert not cuda._cuda_device_is_nvidia_16_series(0)
    assert cuda._cuda_device_should_use_turing_kernels(0)


@pytest.mark.parametrize(
    "capability",
    [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)],
)
def test_non_turing_devices_never_use_turing_kernels(capability, monkeypatch):
    cuda._turing_device_cache.clear()
    cuda._nvidia_16_series_device_cache.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device_index: capability)

    assert not cuda._cuda_device_is_turing(0)
    assert not cuda._cuda_device_should_use_turing_kernels(0)


def test_eager_int8_matmul_turing_n_alignment(monkeypatch):
    """Eager torch INT8 matmul pads Turing skinny N to 32."""
    from comfy_kitchen.backends.eager import quantization

    calls = []

    def fake_get_device_capability(device_index):
        calls.append(device_index)
        return (7, 5)

    quantization._turing_device_cache.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", fake_get_device_capability)

    class FakeCudaTensor:
        is_cuda = True

        def get_device(self):
            return 0

    tensor = FakeCudaTensor()
    assert quantization._int8_mm_n_alignment(tensor) == 32
    assert quantization._round_up(17, quantization._int8_mm_n_alignment(tensor)) == 32
    assert calls == [0]


def test_cuda_int8_linear_does_not_retain_scratch_tensors():
    """CUDA INT8 linear uses per-call temporaries instead of retained scratch caches."""
    if not cuda_backend_available():
        pytest.skip("compiled CUDA backend required")

    x = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randint(-128, 127, (64, 128), device="cuda", dtype=torch.int8)
    weight_scale = torch.ones((64, 1), device="cuda", dtype=torch.float32)

    out = cuda.int8_linear(x, weight, weight_scale, out_dtype=torch.bfloat16)

    assert out.shape == (16, 64)
    assert not hasattr(cuda, "_int8_quant_scratch")
    assert not hasattr(cuda, "_int8_gemm_int32_scratch")
    assert not hasattr(cuda, "_int8_quant_scratch_tensors")
    assert not hasattr(cuda, "_int8_gemm_int32_scratch_tensor")


def test_turing_fused_int8_shape_selection():
    assert cuda._prefer_turing_fused_int8(128, 4096, 4096)
    assert cuda._prefer_turing_fused_int8(512, 2048, 1024)
    assert cuda._prefer_turing_fused_int8(1024, 4096, 2048)
    assert not cuda._prefer_turing_fused_int8(512, 4096, 4096)
    assert not cuda._prefer_turing_fused_int8(1024, 2048, 4096)


@pytest.mark.parametrize("m", [64, 128, 512, 1024])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("scalar_weight_scale", [False, True])
def test_turing_int8_fused_gemm_matches_reference(
    seed,
    m,
    dtype,
    with_bias,
    scalar_weight_scale,
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not hasattr(cuda._C, "cutlass_turing_int8_dequant"):
        pytest.skip("CUDA extension was built without the Turing INT8 kernel")

    n, k = 128, 256
    activation = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    activation_scale = torch.rand(m, device="cuda", dtype=torch.float32)
    weight_scale_shape = () if scalar_weight_scale else (n,)
    weight_scale = torch.rand(weight_scale_shape, device="cuda", dtype=torch.float32)
    bias = torch.randn(n, device="cuda", dtype=dtype) if with_bias else None

    actual = cuda._int8_linear_turing_quantized(
        activation,
        weight,
        activation_scale,
        weight_scale,
        bias,
        dtype,
    )
    accumulator = activation.cpu().to(torch.int32) @ weight.cpu().to(torch.int32).T
    expected = accumulator.to(device="cuda", dtype=torch.float32)
    expected *= activation_scale.reshape(-1, 1)
    expected *= weight_scale.reshape(1, -1)
    if bias is not None:
        expected += bias.float()
    expected = expected.to(dtype)

    assert actual is not None
    tolerance = 2 * torch.finfo(dtype).eps
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def test_int8_linear_routes_turing_to_fused_kernel(seed, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not hasattr(cuda._C, "quantize_turing_int8_linear"):
        pytest.skip("CUDA extension was built without the Turing INT8 kernel")

    x = torch.randn(128, 256, device="cuda", dtype=torch.float16)
    weight = torch.randint(-127, 128, (128, 256), device="cuda", dtype=torch.int8)
    weight_scale = torch.rand(128, device="cuda", dtype=torch.float32)
    original = cuda._C.quantize_turing_int8_linear
    calls = []

    def record_call(*args, **kwargs):
        accepted = original(*args, **kwargs)
        calls.append(accepted)
        return accepted

    monkeypatch.setattr(cuda, "_cuda_device_is_turing", lambda _device_index: True)
    monkeypatch.setattr(cuda._C, "quantize_turing_int8_linear", record_call)
    output = cuda.int8_linear(x, weight, weight_scale, out_dtype=torch.float16)

    xq, xs = cuda.quantize_int8_rowwise(x)
    expected = (xq.float() @ weight.float().T) * xs.reshape(-1, 1) * weight_scale
    torch.testing.assert_close(output, expected.half(), rtol=0.002, atol=0.002)
    assert calls == [True]


# =============================================================================
# INT8 Quantization Tests
# =============================================================================


def test_eager_int8_stochastic_rounding_tensorwise(seed):
    """Eager INT8 stochastic rounding is seeded and unbiased for half values."""
    weight = torch.full((4096,), 0.5, dtype=torch.float32)
    scale = torch.tensor(1.0, dtype=torch.float32)

    with ck.registry.use_backend("eager"):
        q1, params = TensorWiseINT8Layout.quantize(weight, scale=scale, stochastic_rounding=123)
        q2, _ = TensorWiseINT8Layout.quantize(weight, scale=scale, stochastic_rounding=123)
        q3, _ = TensorWiseINT8Layout.quantize(weight, scale=scale, stochastic_rounding=124)

    assert q1.dtype == torch.int8
    assert params.scale.item() == 1.0
    assert torch.equal(q1, q2)
    assert not torch.equal(q1, q3)
    assert 0.45 < q1.float().mean().item() < 0.55


def test_cuda_int8_stochastic_rounding_seeded(seed):
    """CUDA stochastic INT8 rounding is seeded and unbiased."""
    if not cuda_backend_available():
        pytest.skip("compiled CUDA backend required")

    x = torch.full((4096,), 0.5, device="cuda", dtype=torch.float16)
    x[0] = 127.0

    with ck.registry.use_backend("cuda"):
        q1, scale1 = ck.quantize_int8_rowwise(x, stochastic_rounding=123)
        q2, scale2 = ck.quantize_int8_rowwise(x, stochastic_rounding=123)
        q3, scale3 = ck.quantize_int8_rowwise(x, stochastic_rounding=124)

    assert torch.equal(q1, q2)
    assert not torch.equal(q1, q3)
    assert torch.equal(scale1, scale2)
    assert torch.equal(scale1, scale3)
    assert scale1.item() == 1.0
    assert 0.45 < q1[1:].float().mean().item() < 0.55


def test_eager_int8_stochastic_rounding_convrot(seed):
    """ConvRot INT8 quantization supports seeded stochastic rounding."""
    torch.manual_seed(1234)
    weight = torch.randn(4, 256, dtype=torch.float32)

    with ck.registry.use_backend("eager"):
        q1, params = TensorWiseINT8Layout.quantize(
            weight,
            per_channel=True,
            convrot=True,
            convrot_groupsize=256,
            stochastic_rounding=123,
        )
        q2, _ = TensorWiseINT8Layout.quantize(
            weight,
            per_channel=True,
            convrot=True,
            convrot_groupsize=256,
            stochastic_rounding=123,
        )
        q3, _ = TensorWiseINT8Layout.quantize(
            weight,
            per_channel=True,
            convrot=True,
            convrot_groupsize=256,
            stochastic_rounding=124,
        )

    assert q1.dtype == torch.int8
    assert params.convrot
    assert params.scale.shape == (4, 1)
    assert torch.equal(q1, q2)
    assert not torch.equal(q1, q3)


class TestTensorWiseINT8Layout:
    """Tests for TensorWiseINT8Layout quantized tensor format."""

    @pytest.fixture(autouse=True)
    def cuda_only(self):
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for TensorWiseINT8Layout tests")

    def test_weight_quantize_shape_dtype(self, seed):
        """Weight path: output INT8, scalar scale, shape preserved."""
        from comfy_kitchen.tensor import QuantizedTensor

        w = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")

        assert qt._qdata.dtype == torch.int8
        assert qt._qdata.shape == w.shape
        assert qt._params.scale.numel() == 1
        assert qt._params.scale.dtype == torch.float32

    def test_activation_quantize_shape_dtype(self, seed):
        """Activation path (is_weight=False): per-row scales [..., 1]."""
        from comfy_kitchen.tensor import TensorWiseINT8Layout

        x = torch.randn(32, 128, device="cuda", dtype=torch.float16)
        qdata, params = TensorWiseINT8Layout.quantize(x, is_weight=False)

        assert qdata.dtype == torch.int8
        assert qdata.shape == x.shape
        assert params.scale.shape == (32, 1)

    def test_weight_dequantize_dtype(self, seed):
        """Dequantize restores original dtype."""
        from comfy_kitchen.tensor import QuantizedTensor

        for dtype in (torch.float16, torch.bfloat16):
            w = torch.randn(64, 128, device="cuda", dtype=dtype)
            qt = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")
            dq = qt.dequantize()
            assert dq.dtype == dtype
            assert dq.shape == w.shape

    @pytest.mark.parametrize("group_size", [64, 256])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_convrot_dequant_kernel_matches_float32_reference(self, seed, group_size, dtype):
        """The fused ConvRot dequant rotates in float32 and rounds to the output dtype once, like the
        float32 rotate-then-cast reference, including rows whose scale is near zero."""
        if not cuda_backend_available():
            pytest.skip("compiled CUDA backend required")
        from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight

        rows, k = 257, 3 * group_size
        q = torch.randint(-127, 128, (rows, k), device="cuda", dtype=torch.int8)
        scale = torch.rand(rows, 1, device="cuda") * 1e-2
        scale[0] = 1e-9
        assert cuda._should_use_convrot_dequant_kernel(q, k, group_size)
        out = cuda.dequantize_int8_convrot_weight_dtype(q, scale, group_size, cuda.DTYPE_TO_CODE[dtype])
        h = _build_hadamard(group_size, device="cuda", dtype=torch.float32)
        ref = _rotate_weight(q.float() * scale, h, group_size)
        assert out.dtype == dtype
        # a single rounding of a value within float32 summation-order tolerance of the reference
        tol = 8 * torch.finfo(torch.float32).eps * ref.abs().amax(dim=1, keepdim=True)
        lo, hi = (ref - tol).to(dtype).float(), (ref + tol).to(dtype).float()
        assert ((out.float() >= lo) & (out.float() <= hi)).all()

    def test_weight_roundtrip_error(self, seed):
        """Roundtrip error stays within INT8 quantization tolerance."""
        from comfy_kitchen.tensor import QuantizedTensor

        w = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")
        dq = qt.dequantize()

        rel_err = (w.float() - dq.float()).abs() / (w.float().abs().max() + 1e-8)
        assert rel_err.mean().item() < 0.02, f"Mean relative error too high: {rel_err.mean():.4f}"

    def test_state_dict_tensors_keys(self, seed):
        """state_dict_tensors returns '' and '_scale' keys."""
        from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

        w = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")
        sd = TensorWiseINT8Layout.state_dict_tensors(qt._qdata, qt._params)

        assert set(sd.keys()) == {"", "_scale"}
        assert sd[""].dtype == torch.int8
        assert sd["_scale"].numel() == 1

    @pytest.mark.parametrize(("n", "k"), [(128, 1024), (512, 1024), (11520, 3840)])
    def test_linear_never_relayouts_weight_storage(self, seed, n, k):
        """Dynamic VRAM owns the weight buffer: linear must read it in place."""
        import comfy_kitchen as ck
        from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

        x = torch.randn(512, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(
            w, "TensorWiseINT8Layout", per_channel=True
        )
        row_major, scale = TensorWiseINT8Layout.get_plain_tensors(qt)
        ptr = qt._qdata.data_ptr()
        snapshot = qt._qdata.clone()

        with torch.inference_mode():
            reference = ck.int8_linear(
                x, row_major.clone(), scale, out_dtype=x.dtype
            )
            candidate = torch.nn.functional.linear(x, qt)

        assert torch.equal(candidate, reference)
        assert qt._qdata.data_ptr() == ptr
        assert torch.equal(qt._qdata, snapshot)

    def test_supports_fast_matmul(self):
        """supports_fast_matmul returns True on CUDA SM >= 7.5."""
        from comfy_kitchen.tensor import TensorWiseINT8Layout

        result = TensorWiseINT8Layout.supports_fast_matmul()
        assert isinstance(result, bool)
        sm = torch.cuda.get_device_capability()
        if sm >= (7, 5):
            assert result is True

    def test_linear_dispatch(self, seed):
        """aten.linear dispatch fires and produces correct shape/dtype."""
        from comfy_kitchen.tensor import QuantizedTensor

        x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
        qt_w = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")

        out = torch.nn.functional.linear(x, qt_w)

        assert out.shape == (4, 64)
        assert out.dtype == torch.bfloat16

    def test_linear_dispatch_uses_activation_dtype(self, seed):
        """aten.linear defaults output dtype to runtime activation dtype."""
        from comfy_kitchen.tensor import QuantizedTensor

        x = torch.randn(4, 128, device="cuda", dtype=torch.float16)
        w = torch.randn(64, 128, device="cuda", dtype=torch.float32)
        bias = torch.randn(64, device="cuda", dtype=torch.float32)
        qt_w = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")

        out = torch.nn.functional.linear(x, qt_w, bias)

        assert out.shape == (4, 64)
        assert out.dtype == torch.float16

    def test_mm_dispatch(self, seed):
        """aten.mm dispatch fires and produces correct shape."""
        from comfy_kitchen.tensor import QuantizedTensor

        # mm: A [M,K] @ B [K,N] — store B as [K,N] so quantize/dequantize preserves shape
        a = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        qt_b = QuantizedTensor.from_float(b, "TensorWiseINT8Layout")

        out = torch.mm(a, qt_b)
        assert out.shape == (8, 64)

    def test_mm_dispatch_uses_activation_dtype(self, seed):
        """aten.mm defaults output dtype to runtime activation dtype."""
        from comfy_kitchen.tensor import QuantizedTensor

        a = torch.randn(8, 128, device="cuda", dtype=torch.float16)
        b = torch.randn(128, 64, device="cuda", dtype=torch.float32)
        qt_b = QuantizedTensor.from_float(b, "TensorWiseINT8Layout")

        out = torch.mm(a, qt_b)

        assert out.shape == (8, 64)
        assert out.dtype == torch.float16

    def test_addmm_dispatch(self, seed):
        """aten.addmm dispatch fires and produces correct shape/dtype."""
        from comfy_kitchen.tensor import QuantizedTensor

        x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(64, device="cuda", dtype=torch.bfloat16)
        qt_w = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")

        out = torch.nn.functional.linear(x, qt_w, bias)

        assert out.shape == (4, 64)
        assert out.dtype == torch.bfloat16

    def test_addmm_dispatch_uses_activation_dtype(self, seed):
        """aten.addmm defaults output dtype to runtime activation dtype."""
        from comfy_kitchen.tensor import QuantizedTensor

        bias = torch.randn(64, device="cuda", dtype=torch.float32)
        x = torch.randn(4, 128, device="cuda", dtype=torch.float16)
        w = torch.randn(128, 64, device="cuda", dtype=torch.float32)
        qt_w = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")

        out = torch.addmm(bias, x, qt_w)

        assert out.shape == (4, 64)
        assert out.dtype == torch.float16

    @pytest.mark.parametrize("backend", get_capable_backends("int8_linear", "cuda"))
    def test_int8_linear_correctness(self, seed, backend):
        """Check int8_linear parity across all capable backends."""
        import comfy_kitchen as ck
        from comfy_kitchen.backends.eager.quantization import quantize_int8_tensorwise

        x = torch.randn(128, 256, device="cuda", dtype=torch.float16)
        w = torch.randn(64, 256, device="cuda", dtype=torch.float16)
        bias = torch.randn(64, device="cuda", dtype=torch.float16)

        w_int8, w_scale = quantize_int8_tensorwise(w)

        with ck.registry.use_backend("eager"):
            ref_out = ck.int8_linear(x, w_int8, w_scale, bias=bias, out_dtype=torch.float16)

        with ck.registry.use_backend(backend):
            out = ck.int8_linear(x, w_int8, w_scale, bias=bias, out_dtype=torch.float16)

        # cuBLAS INT8 GEMM output compared to eager may have slight differences due to rounding
        # However, eager vs triton vs cuda should be very close.
        assert_values_close(out, ref_out, rtol=1e-2, atol=1e-2, name=f"int8_linear_{backend}", max_mismatch_ratio=0.01)

    def test_int8_linear_cuda_single_row_gemv(self, seed):
        """CUDA int8_linear uses the single-row GEMV path correctly."""
        if not cuda_backend_available():
            pytest.skip("compiled CUDA backend required")
        import comfy_kitchen as ck
        from comfy_kitchen.backends.eager.quantization import quantize_int8_tensorwise

        x = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(384, 512, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(384, device="cuda", dtype=torch.bfloat16)
        w_int8, w_scale = quantize_int8_tensorwise(w)

        with ck.registry.use_backend("eager"):
            ref_out = ck.int8_linear(x, w_int8, w_scale, bias=bias, out_dtype=torch.bfloat16)

        with ck.registry.use_backend("cuda"):
            out = ck.int8_linear(x, w_int8, w_scale, bias=bias, out_dtype=torch.bfloat16)

        assert out.shape == (1, 384)
        assert out.dtype == torch.bfloat16
        assert_values_close(out, ref_out, rtol=1e-2, atol=1e-2, name="int8_linear_cuda_single_row_gemv", max_mismatch_ratio=0.01)

    def test_public_api_quantize_tensorwise(self, seed):
        """comfy_kitchen.quantize_int8_tensorwise op is reachable."""
        import comfy_kitchen as ck

        x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
        q, scale = ck.quantize_int8_tensorwise(x)

        assert q.dtype == torch.int8
        assert q.shape == x.shape
        assert scale.numel() == 1

    def test_public_api_quantize_rowwise(self, seed):
        """comfy_kitchen.quantize_int8_rowwise op is reachable."""
        import comfy_kitchen as ck

        x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
        q, scale = ck.quantize_int8_rowwise(x)

        assert q.dtype == torch.int8
        assert q.shape == x.shape
        assert scale.shape == (32, 1)

    def test_public_api_dequantize_simple(self, seed):
        """comfy_kitchen.dequantize_int8_simple op is reachable."""
        import comfy_kitchen as ck

        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        q, scale = ck.quantize_int8_tensorwise(x)
        dq = ck.dequantize_int8_simple(q, scale)

        assert dq.dtype == torch.float32
        assert dq.shape == x.shape

    @pytest.mark.parametrize("backend", get_capable_backends("dequantize_int8_simple", "cuda"))
    def test_dequantize_simple_backend_correctness(self, seed, backend):
        """CUDA INT8 dequantize matches eager for scalar and rowwise scales."""
        import comfy_kitchen as ck

        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        q_scalar, scale_scalar = ck.quantize_int8_tensorwise(x)
        q_row, scale_row = ck.quantize_int8_rowwise(x)

        with ck.registry.use_backend("eager"):
            ref_scalar = ck.dequantize_int8_simple(q_scalar, scale_scalar)
            ref_row = ck.dequantize_int8_simple(q_row, scale_row)

        with ck.registry.use_backend(backend):
            out_scalar = ck.dequantize_int8_simple(q_scalar, scale_scalar)
            out_row = ck.dequantize_int8_simple(q_row, scale_row)

        assert_values_close(out_scalar, ref_scalar, rtol=0, atol=0, name=f"dequant_scalar_{backend}")
        assert_values_close(out_row, ref_row, rtol=0, atol=0, name=f"dequant_rowwise_{backend}")

    def test_dequantize_direct_output_dtype_matches_final_cast(self, seed):
        """Direct fp16/bf16 dequant output matches the prior float32-then-cast behavior."""
        if not cuda_backend_available():
            pytest.skip("compiled CUDA backend required")
        import comfy_kitchen as ck

        x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)

        with ck.registry.use_backend("cuda"):
            q_row, scale_row = ck.quantize_int8_rowwise(x)
            ref_row = torch.ops.comfy_kitchen.dequantize_int8_simple(q_row, scale_row)
            q_conv, scale_conv = torch.ops.comfy_kitchen.quantize_int8_convrot_weight(x, 256)
            ref_conv = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight(q_conv, scale_conv, 256)

            for dtype, code in ((torch.float16, 1), (torch.bfloat16, 2)):
                out_row = torch.ops.comfy_kitchen.dequantize_int8_simple_dtype(q_row, scale_row, code)
                out_conv = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(q_conv, scale_conv, 256, code)

                assert out_row.dtype == dtype
                assert out_conv.dtype == dtype
                assert torch.equal(out_row, ref_row.to(dtype))
                assert torch.equal(out_conv, ref_conv.to(dtype))

    def test_public_api_int8_linear(self, seed):
        """comfy_kitchen.int8_linear op is reachable."""
        import comfy_kitchen as ck
        from comfy_kitchen.backends.eager.quantization import quantize_int8_tensorwise

        x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
        w_int8, w_scale = quantize_int8_tensorwise(w)

        out = ck.int8_linear(x, w_int8, w_scale)

        assert out.shape == (4, 64)
        assert out.dtype == torch.bfloat16

    def test_convrot_hadamard_properties(self):
        """Verify _build_hadamard constructs correct orthogonal, symmetric matrix."""
        from comfy_kitchen.tensor.int8_utils import _build_hadamard

        # Test valid sizes
        for size in [4, 16, 64, 256]:
            h = _build_hadamard(size, device="cuda", dtype=torch.float32)
            assert h.shape == (size, size)
            # Check symmetry: H^T = H
            assert torch.allclose(h, h.T, atol=1e-5)
            # Check orthogonality: H^T @ H = I
            identity = torch.eye(size, device="cuda", dtype=torch.float32)
            assert torch.allclose(torch.matmul(h.T, h), identity, atol=1e-4)

        # Test invalid sizes
        for size in [2, 8, 32, 128, 500]:
            with pytest.raises(ValueError, match="Regular Hadamard size must be a power of 4"):
                _build_hadamard(size, device="cuda")

    def test_convrot_param_validation(self):
        """Verify parameter combinations for convrot raise expected ValueErrors."""
        from comfy_kitchen.tensor import TensorWiseINT8Layout

        w = torch.randn(64, 256, device="cuda", dtype=torch.float16)

        # 1. convrot with is_weight=False -> ValueError
        with pytest.raises(ValueError, match="convrot is only supported when is_weight is True"):
            TensorWiseINT8Layout.quantize(w, is_weight=False, convrot=True)

        # 2. convrot with per_channel=False -> ValueError
        with pytest.raises(ValueError, match="convrot is only supported when per_channel is True"):
            TensorWiseINT8Layout.quantize(w, is_weight=True, per_channel=False, convrot=True)

    def test_convrot_weight_roundtrip(self, seed):
        """Verify weight roundtrip (quantize -> dequantize) with convrot=True preserves values."""
        from comfy_kitchen.tensor import QuantizedTensor

        w = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        # Using default convrot_groupsize=256
        qt = QuantizedTensor.from_float(
            w, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256
        )

        assert qt._params.convrot is True
        assert qt._params.convrot_groupsize == 256

        dq = qt.dequantize()
        assert dq.dtype == torch.bfloat16
        assert dq.shape == w.shape

        # Roundtrip error should stay within expected INT8 quantization limits
        rel_err = (w.float() - dq.float()).abs() / (w.float().abs().max() + 1e-8)
        assert rel_err.mean().item() < 0.02

    def test_convrot_weight_quantize_cuda_roundtrip(self, seed):
        """CUDA ConvRot weight quantization preserves the weight after inverse rotation."""
        if not cuda_backend_available():
            pytest.skip("compiled CUDA backend required")
        from comfy_kitchen.backends import cuda as cuda_backend
        from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight

        w = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        h = _build_hadamard(256, device=w.device, dtype=w.dtype)

        with torch.cuda.device(w.device):
            q_cuda, scale_cuda = cuda_backend.quantize_int8_convrot_weight(w, 256)

        dq_rotated = q_cuda.float() * scale_cuda
        dq = _rotate_weight(dq_rotated, h.to(dtype=torch.float32), 256).to(w.dtype)

        rel_err = (w.float() - dq.float()).abs() / (w.float().abs().max() + 1e-8)
        assert rel_err.mean().item() < 0.02

    def test_convrot_weight_dequantize_torch_op_roundtrip(self, seed):
        """The ConvRot dequant torch op preserves weights within INT8 tolerance."""
        from comfy_kitchen.tensor import QuantizedTensor

        w = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(
            w, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256
        )

        dq = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight(
            qt._qdata, qt._params.scale, qt._params.convrot_groupsize
        ).to(w.dtype)

        rel_err = (w.float() - dq.float()).abs() / (w.float().abs().max() + 1e-8)
        assert rel_err.mean().item() < 0.02

    def test_convrot_int8_supports_65536_rows(self):
        """INT8 and INT4 kernels put large row counts in CUDA's grid.x dimension."""
        if not cuda_backend_available():
            pytest.skip("compiled CUDA backend required")
        rows, cols = 1 << 16, 256
        row = torch.linspace(-1.0, 1.0, cols, device="cuda", dtype=torch.bfloat16)
        weight = row.expand(rows, cols).contiguous()

        q_rowwise, scale_rowwise = cuda.quantize_int8_rowwise(weight)
        dequantized_rowwise = cuda.dequantize_int8_simple_dtype(
            q_rowwise, scale_rowwise, 2
        )
        assert torch.equal(dequantized_rowwise[0], dequantized_rowwise[-1])

        rotated = cuda.rotate_int8_convrot_weight(weight, 256)
        assert torch.equal(rotated[0], rotated[-1])

        q, scale = cuda.quantize_int8_convrot_staged(weight, 256)
        assert torch.equal(q[0], q[-1])
        assert torch.equal(scale[0], scale[-1])

        dequantized = cuda.dequantize_int8_convrot_weight_dtype(q, scale, 256, 2)
        assert torch.equal(dequantized[0], dequantized[-1])

        q_int4, scale_int4 = cuda.quantize_int4_rowwise_convrot64(weight, 256)
        dequantized_int4 = cuda.dequantize_convrot_w4a4_weight(
            q_int4,
            scale_int4.reshape(-1),
            output_dtype=torch.bfloat16,
        )
        assert torch.equal(dequantized_int4[0], dequantized_int4[-1])

    def test_convrot_divisibility(self, seed):
        """Verify error when channels are not divisible by convrot_groupsize."""
        from comfy_kitchen.tensor import QuantizedTensor

        # in_features (250) not divisible by 256
        w = torch.randn(64, 250, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="not divisible by group_size"):
            QuantizedTensor.from_float(
                w, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256
            )

    def test_convrot_linear_mm_addmm_dispatch(self, seed):
        """Verify linear, mm, and addmm dispatch with convrot=True works and is highly accurate."""
        from comfy_kitchen.tensor import QuantizedTensor

        # Shapes must be compatible with group_size 64 (which is a valid power of 4)
        group_size = 64
        x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(64, device="cuda", dtype=torch.bfloat16)

        # Baseline: normal INT8 Quantization (no rotation)
        qt_w_normal = QuantizedTensor.from_float(
            w, "TensorWiseINT8Layout", per_channel=True, convrot=False
        )
        out_linear_normal = torch.nn.functional.linear(x, qt_w_normal, bias)

        # Active rotation version
        qt_w_rot = QuantizedTensor.from_float(
            w, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=group_size
        )
        out_linear_rot = torch.nn.functional.linear(x, qt_w_rot, bias)

        # Output shapes & dtypes should match perfectly
        assert out_linear_rot.shape == out_linear_normal.shape
        assert out_linear_rot.dtype == out_linear_normal.dtype

        # Result with and without ConvRot should be extremely close (it is mathematically equivalent under exact math)
        # allowing for expected tiny differences in quantization noise.
        rel_err_linear = (out_linear_rot.float() - out_linear_normal.float()).abs() / (out_linear_normal.float().abs().max() + 1e-8)
        assert rel_err_linear.mean().item() < 0.02

        # Test mm dispatch through the common linear decomposition shape:
        # a [M, K] @ weight.t() [K, N].
        x_mm = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
        w_mm = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
        qt_w_mm_rot = QuantizedTensor.from_float(
            w_mm, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=group_size
        )
        out_mm_rot = torch.mm(x_mm, qt_w_mm_rot.t())
        assert out_mm_rot.shape == (4, 64)
        assert out_mm_rot.dtype == torch.bfloat16

        # Test addmm dispatch
        # addmm: bias + a [M, K] @ weight.t() [K, N]
        bias_mm = torch.randn(64, device="cuda", dtype=torch.bfloat16)
        out_addmm_rot = torch.addmm(bias_mm, x_mm, qt_w_mm_rot.t())
        assert out_addmm_rot.shape == (4, 64)
        assert out_addmm_rot.dtype == torch.bfloat16

    def test_convrot_triton_fused_correctness(self, seed):
        """Verify that fused Triton ConvRot+Quantization matches the eager baseline."""
        import comfy_kitchen as ck
        from comfy_kitchen.tensor import QuantizedTensor

        group_size = 64
        x = torch.randn(32, 128, device="cuda", dtype=torch.float16)
        w = torch.randn(64, 128, device="cuda", dtype=torch.float16)
        bias = torch.randn(64, device="cuda", dtype=torch.float16)

        # Quantize weight with convrot
        qt_w = QuantizedTensor.from_float(
            w, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=group_size
        )
        weight_qdata, weight_scale = qt_w._qdata, qt_w._params.scale

        # Run with Eager backend
        with ck.registry.use_backend("eager"):
            out_eager = ck.int8_linear(
                x, weight_qdata, weight_scale, bias=bias, out_dtype=torch.float16,
                convrot=True, convrot_groupsize=group_size
            )

        # Run with Triton backend
        with ck.registry.use_backend("triton"):
            out_triton = ck.int8_linear(
                x, weight_qdata, weight_scale, bias=bias, out_dtype=torch.float16,
                convrot=True, convrot_groupsize=group_size
            )

        # Triton and Eager outputs must be extremely close
        assert_values_close(out_triton, out_eager, rtol=1.0e-1, atol=1.0e-1, name="convrot_triton_vs_eager", max_mismatch_ratio=0.02)





class TestTensorWisePublicAPI:
    @pytest.fixture
    def seed(self):
        torch.manual_seed(42)

    def test_public_api_quantize_tensorwise(self, seed, device):
        """comfy_kitchen.quantize_int8_tensorwise op is reachable."""
        import torch

        import comfy_kitchen as ck

        x = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        q, scale = ck.quantize_int8_tensorwise(x)

        assert q.dtype == torch.int8
        assert q.shape == x.shape
        assert scale.numel() == 1

    def test_public_api_quantize_rowwise(self, seed, device):
        """comfy_kitchen.quantize_int8_rowwise op is reachable."""
        import torch

        import comfy_kitchen as ck

        x = torch.randn(32, 128, device=device, dtype=torch.bfloat16)
        q, scale = ck.quantize_int8_rowwise(x)

        assert q.dtype == torch.int8
        assert q.shape == x.shape
        assert scale.shape == (32, 1)

    def test_public_api_dequantize_simple(self, seed, device):
        """comfy_kitchen.dequantize_int8_simple op is reachable."""
        import torch

        import comfy_kitchen as ck

        x = torch.randn(32, 64, device=device, dtype=torch.bfloat16)
        q, scale = ck.quantize_int8_tensorwise(x)
        dq = ck.dequantize_int8_simple(q, scale)

        assert dq.dtype == torch.float32
        assert dq.shape == x.shape

    def test_public_api_int8_linear(self, seed, device):
        """comfy_kitchen.int8_linear op is reachable."""
        import torch

        import comfy_kitchen as ck
        from comfy_kitchen.backends.eager.quantization import quantize_int8_tensorwise

        x = torch.randn(4, 128, device=device, dtype=torch.bfloat16)
        w = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        w_int8, w_scale = quantize_int8_tensorwise(w)

        out = ck.int8_linear(x, w_int8, w_scale)

        assert out.shape == (4, 64)
        assert out.dtype == torch.bfloat16

    def test_eager_int8_linear_single_row(self, seed, device):
        """Eager int8_linear supports single-row batches."""
        import torch

        import comfy_kitchen as ck
        from comfy_kitchen.backends.eager.quantization import quantize_int8_tensorwise

        x = torch.randn(1, 128, device=device, dtype=torch.bfloat16)
        w = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        w_int8, w_scale = quantize_int8_tensorwise(w)

        with ck.registry.use_backend("eager"):
            out = ck.int8_linear(x, w_int8, w_scale)

        assert out.shape == (1, 64)
        assert out.dtype == torch.bfloat16

    def test_eager_int8_linear_pads_k_to_int8_mm_tile(self, seed, device):
        """Eager int8_linear pads K to int8 matmul's tile size."""
        import torch

        import comfy_kitchen as ck
        from comfy_kitchen.backends.eager.quantization import quantize_int8_tensorwise

        x = torch.randn(17, 12, device=device, dtype=torch.bfloat16)
        w = torch.randn(64, 12, device=device, dtype=torch.bfloat16)
        w_int8, w_scale = quantize_int8_tensorwise(w)

        with ck.registry.use_backend("eager"):
            out = ck.int8_linear(x, w_int8, w_scale)

        assert out.shape == (17, 64)
        assert out.dtype == torch.bfloat16

    def test_eager_int8_linear_pads_n_to_int8_mm_tile(self, seed, device):
        """Eager int8_linear pads N to int8 matmul's tile size."""
        import torch

        import comfy_kitchen as ck
        from comfy_kitchen.backends.eager.quantization import quantize_int8_tensorwise

        x = torch.randn(17, 16, device=device, dtype=torch.bfloat16)
        w = torch.randn(1, 16, device=device, dtype=torch.bfloat16)
        w_int8, w_scale = quantize_int8_tensorwise(w)

        with ck.registry.use_backend("eager"):
            out = ck.int8_linear(x, w_int8, w_scale)

        assert out.shape == (17, 1)
        assert out.dtype == torch.bfloat16


def test_fused_rms_modulated_declines_batched_modulation():
    """A per-sample (B > 1) modulation falls back to the unfused composition."""
    width = 256
    x = torch.randn(2, 4, width, dtype=torch.bfloat16)
    norm_weight = torch.ones(width, dtype=torch.bfloat16)
    modulation_scale = torch.zeros(2, width, dtype=torch.bfloat16)

    # The shape checks run before any weight is inspected.
    assert (
        TensorWiseINT8Layout.fused_rms_modulated(
            x, None, None, norm_weight, 1.0e-6, modulation_scale
        )
        is NotImplemented
    )


def test_fused_rms_modulated_declines_without_native_backend():
    """Without a native kernel the fused method leaves the unfused path to the caller."""
    from comfy_kitchen.tensor import QuantizedTensor

    torch.manual_seed(0)
    width = 256
    x = torch.randn(1, 4, width, dtype=torch.bfloat16)
    norm_weight = torch.rand(width, dtype=torch.bfloat16) + 0.5
    modulation_scale = torch.randn(1, width, dtype=torch.bfloat16) * 0.25

    def weight(n, k):
        return QuantizedTensor.from_float(
            torch.randn(n, k, dtype=torch.bfloat16), "TensorWiseINT8Layout",
            per_channel=True, convrot=True, convrot_groupsize=256,
        )

    qkv = weight(3 * width, width)

    # CPU tensors only match the eager backend.
    assert TensorWiseINT8Layout.fused_rms_modulated(
        x, qkv, None, norm_weight, 1.0e-6, modulation_scale
    ) is NotImplemented

    # An explicit eager override still runs the reference composition.
    with ck.use_backend("eager"):
        out = TensorWiseINT8Layout.fused_rms_modulated(
            x, qkv, None, norm_weight, 1.0e-6, modulation_scale
        )
    assert out is not NotImplemented
    assert out.shape == (1, 4, 3 * width)
class TestBandedStreamK:
    """The banded stream-K tile order must give bit-identical output to the identity order."""

    @requires_cuda_backend
    def test_captured_workspace_survives_larger_gemms(self, seed):
        """Later GEMMs and captures must not replace a live graph's scratch storage."""
        if torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("CUTLASS stream-K requires SM80 or newer")

        from comfy_kitchen.backends import cuda as cuda_backend

        wrap = cuda_backend._wrap_for_dlpack
        stream = torch.cuda.Stream()
        cases = []
        for k, config in [(128, 12), (1024, 12), (4096, 13), (8192, 13)]:
            a = torch.randint(-8, 8, (128, k), dtype=torch.int8, device="cuda")
            b = torch.randint(-8, 8, (256, k), dtype=torch.int8, device="cuda")
            xs = torch.full((128, 1), 0.125, device="cuda")
            ws = torch.full((256,), 0.0625, device="cuda")
            out = torch.empty((128, 256), dtype=torch.bfloat16, device="cuda")
            expected = ((a.float() @ b.float().t()) * xs * ws).bfloat16()
            cases.append((a, b, xs, ws, out, expected, config))
        stream.wait_stream(torch.cuda.current_stream())

        def run(case):
            a, b, xs, ws, out, _, config = case
            assert cuda_backend._C.cutlass_int8_dequant_config(
                wrap(a), wrap(b), wrap(xs), wrap(ws), wrap(out), 2, config, stream.cuda_stream
            )

        first, second = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            # No workspace warmup: capture must handle the first allocation and growth.
            with torch.cuda.graph(first, stream=stream):
                run(cases[0])
                run(cases[1])
            with torch.cuda.graph(second, stream=stream):
                run(cases[2])
            run(cases[3])
            for _ in range(5):
                for case in cases[:3]:
                    case[4].fill_(float("nan"))
                second.replay()
                first.replay()
                stream.synchronize()
                for case in cases:
                    torch.testing.assert_close(case[4], case[5], rtol=0, atol=0)
            second.reset()
            run(cases[3])
            first.replay()
            stream.synchronize()
            for case in cases[:2]:
                torch.testing.assert_close(case[4], case[5], rtol=0, atol=0)

    @staticmethod
    def _run(m, n, k, config):
        from comfy_kitchen.backends import cuda as cuda_backend
        c, wrap = cuda_backend._C, cuda_backend._wrap_for_dlpack
        stream = torch.cuda.current_stream().cuda_stream
        a = torch.randint(-127, 128, (m, k), dtype=torch.int8, device="cuda")
        b = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda")
        xs = torch.rand(m, 1, device="cuda") * 0.01
        ws = torch.rand(n, device="cuda") * 0.01
        outs = {}
        for cfg in config:
            out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
            if cfg == "auto":
                empty = cuda_backend._empty_cuda_tensor(a.device, torch.bfloat16)
                assert c.cutlass_int8_dequant(wrap(a), wrap(b), wrap(xs), wrap(ws), wrap(empty), wrap(out), 2, stream)
            else:
                assert c.cutlass_int8_dequant_config(wrap(a), wrap(b), wrap(xs), wrap(ws), wrap(out), 2, cfg, stream)
            outs[cfg] = out
        ref = (a.float() @ b.float().t()) * xs * ws
        return outs, ref

    # 37 / 74 N tiles: a short last band; M has enough tiles that both configs band
    @requires_cuda_backend
    @pytest.mark.parametrize("m,n,k", [(9600, 9408, 128), (19100, 9408, 128)])
    def test_bands_match_identity_order(self, m, n, k, seed):
        outs, ref = self._run(m, n, k, config=[0, 12, 13])
        assert torch.equal(outs[12], outs[0]) and torch.equal(outs[13], outs[0])
        assert rel_err(outs[0].float(), ref) < 1e-2

    @requires_cuda_backend
    def test_large_activation_reroutes_to_banded_stream_k(self):
        """Config 0 shapes move to banded stream-K past the L2-derived activation size."""
        from comfy_kitchen.backends import cuda as cuda_backend
        pick = cuda_backend._C.cutlass_int8_selected_config
        l2 = torch.cuda.get_device_properties(0).L2_cache_size
        threshold = max(l2 * 3 // 4, 48 << 20)
        n, k = 16384, 8192
        assert pick(2048, n, k) in (0, 1)                 # 16.8 MB: below any threshold
        m = 9216                                          # 75.5 MB
        assert pick(m, n, k) == (13 if m * k > threshold else 0)
        selected = pick(4096, 24576, 32768)
        expected = {13} if l2 >= 16 << 20 else {0, 1}
        assert selected in expected

    @requires_cuda_backend
    def test_scalar_scale_graph_reads_updated_value(self, seed):
        if torch.cuda.get_device_capability() not in ((9, 0), (10, 0)):
            pytest.skip("Native scalar INT8 GEMM targets SM90/SM100")
        a = torch.randint(-8, 8, (1024, 256), dtype=torch.int8, device="cuda")
        b = torch.randint(-8, 8, (128, 256), dtype=torch.int8, device="cuda")
        xs = torch.full((1024,), 0.125, device="cuda")
        ws = torch.full((), 0.0625, device="cuda")
        bias = cuda._empty_cuda_tensor(a.device, torch.bfloat16)
        out = torch.empty(1024, 128, dtype=torch.bfloat16, device="cuda")
        args = (a, b, xs, ws, bias, out)
        stream = torch.cuda.current_stream().cuda_stream
        expected = ((a.float() @ b.float().t()) / 128).bfloat16()

        assert cuda._C.cutlass_int8_dequant_scalar(*(cuda._wrap_for_dlpack(t) for t in args), stream)
        assert torch.equal(out, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            stream = torch.cuda.current_stream().cuda_stream
            assert cuda._C.cutlass_int8_dequant_scalar(*(cuda._wrap_for_dlpack(t) for t in args), stream)
        ws.fill_(0.125)
        graph.replay()
        assert torch.equal(out, expected * 2)


@requires_cuda_backend
@pytest.mark.parametrize("rows", [8, 9, 4352])
@pytest.mark.parametrize("offset", [0, 1])
def test_convrot_bf16_fast_path_matches_existing_kernel(rows, offset):
    # Force the reference through the original 64-lane recipe using unaligned
    # storage. Offset exercises the fallback; rows 8/9 cross fast dispatch.
    torch.manual_seed(8713)
    storage = torch.randn(rows * 4096 + offset, device="cuda", dtype=torch.bfloat16)
    x = storage[offset:].view(rows, 4096)
    q, scale = cuda.quantize_int8_rowwise_convrot(x, 256)
    reference = torch.empty(x.numel() + 1, device=x.device, dtype=x.dtype)[1:].view_as(x)
    reference.copy_(x)
    expected_q, expected_scale = cuda.quantize_int8_rowwise_convrot64(reference, 256)
    assert torch.equal(q, expected_q)
    assert torch.equal(scale.view(torch.int32), expected_scale.view(torch.int32))


_SM89_MAX_DYNAMIC_SMEM = 101_376


def _setup_sm89_cpu_dispatch_mocks(monkeypatch, *, chunked_enabled=True):
    """Mock CUDA backend hooks on CPU with Ada sm_89's 101,376 B dynamic SMEM limit."""
    staged_calls = []
    gemm_calls = []

    def fail_fused(name):
        def _fail(*args, **kwargs):
            pytest.fail(f"{name} must not be invoked when wide-K exceeds sm_89 101,376 B SMEM")

        return _fail

    def fake_staged(x_2d, group_size, stochastic_rounding=0):
        staged_calls.append((tuple(x_2d.shape), group_size, stochastic_rounding))
        return (
            torch.zeros(x_2d.shape, dtype=torch.int8, device=x_2d.device),
            torch.ones((x_2d.shape[0], 1), dtype=torch.float32, device=x_2d.device),
        )

    fake_c = types.SimpleNamespace(
        quantize_int8_rowwise_convrot=fail_fused("_C.quantize_int8_rowwise_convrot"),
        quantize_int8_rowwise_convrot64=fail_fused("_C.quantize_int8_rowwise_convrot64"),
        w4a8_codebook_gemv=fail_fused("_C.w4a8_codebook_gemv"),
        w4a8_codebook_linear_chunked=fail_fused("_C.w4a8_codebook_linear_chunked"),
        w4a8_codebook_gemm_chunked=lambda *args, **kwargs: gemm_calls.append("chunked") or True,
        cutlass_int8_dequant=lambda *args, **kwargs: gemm_calls.append("cutlass") or True,
    )

    monkeypatch.setattr(cuda, "_C", fake_c)
    monkeypatch.setattr(cuda, "_W4A8_CHUNKED", chunked_enabled)
    monkeypatch.setattr(cuda, "_max_dynamic_shared_memory_per_block", lambda x: _SM89_MAX_DYNAMIC_SMEM)
    monkeypatch.setattr(cuda, "_cuda_device_is_turing", lambda dev: False)
    monkeypatch.setattr(cuda, "_w4a8_weight_chunk_cols", lambda m, n, dev: n)
    monkeypatch.setattr(cuda, "_wrap_for_dlpack", lambda t: t)
    monkeypatch.setattr(cuda, "_empty_cuda_tensor", lambda dev, dtype: torch.empty(0, dtype=dtype, device=dev))
    monkeypatch.setattr(cuda, "quantize_int8_convrot_staged", fake_staged)
    monkeypatch.setattr(
        cuda,
        "_dequant_int4_grouped_to_int8",
        lambda qdata, s_rel, codebook, group_size: torch.empty(
            (qdata.shape[0], s_rel.shape[1] * group_size), dtype=torch.int8, device=qdata.device
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device=None: types.SimpleNamespace(cuda_stream=0),
    )
    return staged_calls, gemm_calls


def test_w4a8_fused_quant_fits_sm89_wide_k_matrix(monkeypatch):
    """Verify _w4a8_fused_quant_fits matches int8_linear.cu's exact SMEM formula on sm_89."""
    monkeypatch.setattr(cuda, "_max_dynamic_shared_memory_per_block", lambda x: _SM89_MAX_DYNAMIC_SMEM)

    # K=25600 -> (25600 + 2048) * 4 = 110,592 B > 101,376 B
    # K=33280 -> (33280 + 2048) * 4 = 141,312 B > 101,376 B
    for k in (25600, 33280):
        for m in (1, 4, 8, 16, 256, 1024):
            x = torch.empty((m, k), dtype=torch.bfloat16)
            for convrot_gs in (256, 64):
                for stochastic in (False, True):
                    assert not cuda._w4a8_fused_quant_fits(x, k, convrot_gs, stochastic=stochastic), (
                        f"expected False on sm_89 for m={m}, k={k}, gs={convrot_gs}, stoch={stochastic}"
                    )

    # Warp-shuffle fast path (0 SMEM) only applies to group_size=256, !stochastic, m<=8, k<=24576.
    x_m8_24k = torch.empty((8, 24576), dtype=torch.bfloat16)
    assert cuda._w4a8_fused_quant_fits(x_m8_24k, 24576, 256, stochastic=False)
    assert not cuda._w4a8_fused_quant_fits(x_m8_24k, 24576, 256, stochastic=True)
    assert not cuda._w4a8_fused_quant_fits(x_m8_24k, 24576, 64, stochastic=False)
    assert not cuda._w4a8_fused_quant_fits(torch.empty((16, 24576), dtype=torch.bfloat16), 24576, 256)

    # Strict '<' reserves headroom for static SMEM (warp_smem[32] + block_smem = 132 B).
    # (23296 + 2048) * 4 == 101,376 == limit -> must reject; (23040 + 2048) * 4 == 100,352 -> fits.
    assert not cuda._w4a8_fused_quant_fits(torch.empty((16, 23296), dtype=torch.bfloat16), 23296, 256)
    assert cuda._w4a8_fused_quant_fits(torch.empty((16, 23040), dtype=torch.bfloat16), 23040, 256)


@pytest.mark.parametrize("k", [25600, 33280])
@pytest.mark.parametrize("m", [1, 4, 8, 16, 256, 1024])
@pytest.mark.parametrize("convrot_groupsize", [256, 64])
@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("group_size", [16, 256])
@pytest.mark.parametrize("mode", ["chunked", "non_chunked_fp16_scale", "non_chunked_disabled", "non_chunked_asymmetric"])
def test_wide_k_sm89_w4a8_int8_linear_dispatches_staged(
    monkeypatch, k, m, convrot_groupsize, bits, group_size, mode
):
    """On sm_89 (101,376 B SMEM), wide-K w4a8_int8_linear must route to staged ConvRot on every path."""
    if mode == "non_chunked_asymmetric" and bits == 3:
        pytest.skip("3-bit W4A8 storage is symmetric codebook-only")

    staged_calls, gemm_calls = _setup_sm89_cpu_dispatch_mocks(
        monkeypatch, chunked_enabled=(mode != "non_chunked_disabled")
    )
    n = 16
    groups = k // group_size
    x = torch.empty((m, k), dtype=torch.bfloat16)
    qdata = torch.empty((n, k * bits // 8), dtype=torch.int8)
    s_rel_dtype = torch.float16 if mode == "non_chunked_fp16_scale" else torch.float8_e4m3fn
    s_rel = torch.empty((n, groups), dtype=s_rel_dtype)
    s_channel = torch.ones((n,), dtype=torch.float32)
    codebook = (
        None
        if mode == "non_chunked_asymmetric"
        else torch.linspace(-1.0, 1.0, 1 << bits, dtype=torch.float32)
    )
    correction = torch.zeros((groups, n), dtype=torch.float32) if mode == "non_chunked_asymmetric" else None

    out = cuda.w4a8_int8_linear(
        x,
        qdata,
        s_rel,
        s_channel,
        codebook=codebook,
        correction=correction,
        group_size=group_size,
        convrot_groupsize=convrot_groupsize,
        out_dtype=torch.bfloat16,
    )
    assert out.shape == (m, n)
    assert staged_calls == [((m, k), convrot_groupsize, 0)]
    expected_gemm = ["chunked"] if mode == "chunked" else ["cutlass"]
    assert gemm_calls == expected_gemm


@pytest.mark.parametrize("k", [25600, 33280])
@pytest.mark.parametrize("m", [1, 8, 16, 256])
@pytest.mark.parametrize("group_size", [256, 64])
@pytest.mark.parametrize("stochastic_rounding", [0, 7])
def test_wide_k_sm89_quantize_int8_rowwise_convrot_dispatches_staged(
    monkeypatch, k, m, group_size, stochastic_rounding
):
    """Direct quantize_int8_rowwise_convrot calls must fall back to staged when SMEM exceeds sm_89 cap."""
    staged_calls, _ = _setup_sm89_cpu_dispatch_mocks(monkeypatch)
    x = torch.empty((m, k), dtype=torch.bfloat16)
    q, s = cuda.quantize_int8_rowwise_convrot(x, group_size, stochastic_rounding=stochastic_rounding)
    assert q.shape == (m, k)
    assert s.shape == (m, 1)
    assert staged_calls == [((m, k), group_size, stochastic_rounding)]


def test_sm89_quantize_int8_rowwise_convrot_stochastic_24576_dispatches_staged(monkeypatch):
    """Stochastic rounding disables the 0-SMEM warp-shuffle path at K=24576, M<=8."""
    staged_calls, _ = _setup_sm89_cpu_dispatch_mocks(monkeypatch)
    x = torch.empty((8, 24576), dtype=torch.bfloat16)
    q, s = cuda.quantize_int8_rowwise_convrot(x, 256, stochastic_rounding=13)
    assert q.shape == (8, 24576)
    assert s.shape == (8, 1)
    assert staged_calls == [((8, 24576), 256, 13)]


@pytest.mark.parametrize("k", [25600, 33280])
@pytest.mark.parametrize("m", [1, 16, 1024])
@pytest.mark.parametrize("input_act", [None, "swiglu"])
def test_wide_k_sm89_quantize_int8_rowwise_convrot64_dispatches_staged(monkeypatch, k, m, input_act):
    """Direct quantize_int8_rowwise_convrot64 calls must fall back to staged on sm_89 for wide K."""
    staged_calls, _ = _setup_sm89_cpu_dispatch_mocks(monkeypatch)
    in_width = 2 if input_act == "swiglu" else 1
    x = torch.zeros((m, k * in_width), dtype=torch.bfloat16)
    q, s = cuda.quantize_int8_rowwise_convrot64(x, 256, input_act=input_act)
    assert q.shape == (m, k)
    assert s.shape == (m, 1)
    assert staged_calls == [((m, k), 256, 0)]


def test_wide_k_sm89_quantize_int8_rowwise_convrot64_normalizes_rms_norm_weight(monkeypatch):
    """Wide-K rms_norm fallback must normalize input_act_weight via _act_weight_arg like fused path."""
    staged_calls, _ = _setup_sm89_cpu_dispatch_mocks(monkeypatch)
    norm_calls = []
    act_calls = []
    orig_act_weight_arg = cuda._act_weight_arg
    orig_apply_input_act = cuda._apply_input_act

    def spy_act_weight_arg(input_act, input_act_weight, device, dtype):
        out = orig_act_weight_arg(input_act, input_act_weight, device, dtype)
        norm_calls.append((input_act, input_act_weight, device, dtype, out.dtype, out.device, out.is_contiguous()))
        return out

    def spy_apply_input_act(x, input_act, act_weight, act_eps):
        if act_weight is not None:
            act_calls.append((input_act, act_weight.dtype, act_weight.device, act_weight.is_contiguous(), act_eps))
        return orig_apply_input_act(x, input_act, act_weight, act_eps)

    monkeypatch.setattr(cuda, "_act_weight_arg", spy_act_weight_arg)
    monkeypatch.setattr(cuda, "_apply_input_act", spy_apply_input_act)

    m, k = 2, 25600
    x = torch.randn((m, k), dtype=torch.bfloat16)
    # Non-contiguous float32 weight exercises dtype casting and contiguity normalization.
    raw_w = torch.randn((k, 2), dtype=torch.float32)[:, 0]
    assert not raw_w.is_contiguous()
    assert raw_w.dtype != x.dtype

    q, s = cuda.quantize_int8_rowwise_convrot64(
        x, 256, input_act="rms_norm", input_act_weight=raw_w, input_act_eps=1e-5
    )
    assert q.shape == (m, k)
    assert s.shape == (m, 1)
    assert staged_calls == [((m, k), 256, 0)]
    assert len(norm_calls) == 1
    assert norm_calls[0][0] == "rms_norm"
    assert norm_calls[0][1] is raw_w
    assert norm_calls[0][2:] == (x.device, x.dtype, x.dtype, x.device, True)
    assert act_calls == [("rms_norm", x.dtype, x.device, True, 1e-5)]

    with pytest.raises(ValueError, match="requires act_weight"):
        cuda.quantize_int8_rowwise_convrot64(
            x, 256, input_act="rms_norm", input_act_weight=None, input_act_eps=1e-5
        )


@requires_cuda_backend
@pytest.mark.parametrize("group_size", [64, 256])
def test_wide_k_quantize_int8_rowwise_convrot_stochastic_cuda_parity(group_size):
    """Live CUDA parity for wide-K stochastic quantize_int8_rowwise_convrot vs staged reference."""
    m, k = 4, 25600
    torch.manual_seed(0)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)

    q, s = cuda.quantize_int8_rowwise_convrot(x, group_size, stochastic_rounding=7)
    q_repeat, s_repeat = cuda.quantize_int8_rowwise_convrot(x, group_size, stochastic_rounding=7)
    q_ref, s_ref = cuda.quantize_int8_convrot_staged(x, group_size, stochastic_rounding=0)

    assert q.shape == (m, k)
    assert q.dtype == torch.int8
    assert s.shape == (m, 1)
    assert s.dtype == torch.float32
    assert torch.isfinite(s).all()
    assert (s > 0).all()
    assert torch.equal(q, q_repeat)
    assert torch.equal(s, s_repeat)
    assert not torch.equal(q, q_ref)
    if not cuda._w4a8_fused_quant_fits(x, k, group_size, stochastic=True):
        assert torch.equal(s, s_ref)
    else:
        torch.testing.assert_close(s, s_ref, rtol=1e-5, atol=1e-7)
    assert (q.int() - q_ref.int()).abs().max().item() <= 2
    assert ((q.float() * s - q_ref.float() * s_ref).abs() <= 2.01 * s_ref + 1e-6).all()


@requires_cuda_backend
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_wide_k_quantize_int8_rowwise_convrot64_act_cuda_parity(dtype):
    """Live CUDA parity for wide-K convrot64 with swiglu and CPU-resident rms_norm weight."""
    m, k = 4, 25600
    group_size = 256
    eps = 1e-5
    uses_staged = (
        cuda._convrot_int8_fused_shared_memory_bytes(m, k)
        >= cuda._max_dynamic_shared_memory_per_block(torch.empty((1,), device="cuda", dtype=dtype))
    )
    # Fused path evaluates input_act in fp32 before FHT, while staged rounds
    # the eager activation output to bf16/fp16 first.
    s_rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    dq_rel_tol = 0.05 if dtype == torch.bfloat16 else 0.02

    torch.manual_seed(0)
    x_swiglu = torch.randn((m, 2 * k), device="cuda", dtype=dtype)
    q_sw, s_sw = cuda.quantize_int8_rowwise_convrot64(x_swiglu, group_size, input_act="swiglu")
    ref_sw_act = cuda._apply_input_act(x_swiglu, "swiglu", None, 0.0)
    q_sw_ref, s_sw_ref = cuda.quantize_int8_convrot_staged(ref_sw_act, group_size, stochastic_rounding=0)

    assert q_sw.shape == (m, k)
    assert q_sw.dtype == torch.int8
    assert s_sw.shape == (m, 1)
    assert s_sw.dtype == torch.float32
    assert torch.isfinite(s_sw).all()
    assert (s_sw > 0).all()
    if uses_staged:
        assert torch.equal(q_sw, q_sw_ref)
        assert torch.equal(s_sw, s_sw_ref)
    else:
        torch.testing.assert_close(s_sw, s_sw_ref, rtol=s_rtol, atol=1e-6)
        assert rel_err(q_sw.float() * s_sw, q_sw_ref.float() * s_sw_ref) < dq_rel_tol

    x_rms = torch.randn((m, k), device="cuda", dtype=dtype)
    # Non-contiguous float32 CPU weight exercises device transfer, cast, and contiguity.
    raw_w_cpu = torch.randn((k, 2), dtype=torch.float32)[:, 0]
    w_cuda = raw_w_cpu.to(device="cuda", dtype=dtype).contiguous()
    q_rms_cpu_w, s_rms_cpu_w = cuda.quantize_int8_rowwise_convrot64(
        x_rms, group_size, input_act="rms_norm", input_act_weight=raw_w_cpu, input_act_eps=eps
    )
    q_rms_cuda_w, s_rms_cuda_w = cuda.quantize_int8_rowwise_convrot64(
        x_rms, group_size, input_act="rms_norm", input_act_weight=w_cuda, input_act_eps=eps
    )
    ref_rms_act = cuda._apply_input_act(x_rms, "rms_norm", w_cuda, eps)
    q_rms_ref, s_rms_ref = cuda.quantize_int8_convrot_staged(ref_rms_act, group_size, stochastic_rounding=0)

    assert q_rms_cpu_w.shape == (m, k)
    assert q_rms_cpu_w.dtype == torch.int8
    assert s_rms_cpu_w.shape == (m, 1)
    assert s_rms_cpu_w.dtype == torch.float32
    assert torch.isfinite(s_rms_cpu_w).all()
    assert (s_rms_cpu_w > 0).all()
    assert torch.equal(q_rms_cpu_w, q_rms_cuda_w)
    assert torch.equal(s_rms_cpu_w, s_rms_cuda_w)
    if uses_staged:
        assert torch.equal(q_rms_cpu_w, q_rms_ref)
        assert torch.equal(s_rms_cpu_w, s_rms_ref)
    else:
        torch.testing.assert_close(s_rms_cpu_w, s_rms_ref, rtol=s_rtol, atol=1e-6)
        assert rel_err(q_rms_cpu_w.float() * s_rms_cpu_w, q_rms_ref.float() * s_rms_ref) < dq_rel_tol


@pytest.mark.parametrize("s_rel_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float8_e4m3fn])
def test_dequant_int4_grouped_to_int8_casts_non_e4m3_s_rel_to_float32(monkeypatch, s_rel_dtype):
    """_C.dequant_int4_grouped_to_int8 requires float32 s_rel; fp16/bf16 scales must be cast."""
    calls = []
    fake_c = types.SimpleNamespace(
        dequant_int4_grouped_to_int8=lambda qw, s_rel, cb, out, gs, stream: calls.append(("f32", s_rel.dtype, s_rel.is_contiguous())),
        dequant_int4_grouped_to_int8_e4m3=lambda qw, s_rel, cb, out, gs, stream: calls.append(("e4m3", s_rel.dtype, s_rel.is_contiguous())),
    )
    monkeypatch.setattr(cuda, "_C", fake_c)
    monkeypatch.setattr(cuda, "_wrap_for_dlpack", lambda t: t)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: types.SimpleNamespace(cuda_stream=0))

    n, k, group_size = 16, 256, 16
    qdata = torch.zeros((n, k // 2), dtype=torch.int8)
    s_rel = torch.ones((n, k // group_size), dtype=s_rel_dtype)
    codebook = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)

    out = cuda._dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size)
    assert out.shape == (n, k)
    assert out.dtype == torch.int8
    if s_rel_dtype == torch.float8_e4m3fn:
        assert calls == [("e4m3", torch.uint8, True)]
    else:
        assert calls == [("f32", torch.float32, True)]
