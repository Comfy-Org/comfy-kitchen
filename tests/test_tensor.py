"""Unit tests for comfy_kitchen.tensor module."""
import pytest
import torch

import comfy_kitchen
from comfy_kitchen.tensor import (
    AsymW4A8Int8Layout,
    BaseLayoutParams,
    QuantizedTensor,
    TensorCoreFP8Layout,
    TensorCoreMXFP8Layout,
    TensorCoreNVFP4Layout,
    TensorWiseINT8Layout,
    get_cuda_capability,
)
from comfy_kitchen.tensor.base import nvfp4_mm_has_fast_path, quantized_mm_has_fast_path


def _nvfp4_fused_gemm_available() -> bool:
    """Whether this box can run the fused NVFP4 GEMM, for tests that call it.

    Two predicates, because they answer two different questions and neither
    answers the other's.

    ``nvfp4_mm_has_fast_path`` is the gate the dispatch handlers themselves ask
    (:func:`nvfp4_mm_has_fast_path` in tensor/nvfp4.py), so "no" there means
    there is no fused path to assert on and the caller has already fallen back.
    It is also the only one that can see the AMD cases: on ROCm
    ``get_cuda_capability`` reports a gfx-shaped number, so
    ``supports_fast_matmul`` compares a gfx11xx capability against NVFP4's
    (10, 0) and answers True on an arch outside the HIP manifest
    (gfx1010), and on a gfx11 box whose HIP extension is not built. Neither has
    a fused NVFP4 GEMM, so a test gated on the capability alone runs and fails.

    ``supports_fast_matmul`` is what excludes NVIDIA below SM 10.0. There
    ``nvfp4_mm_has_fast_path`` defers to ``quantized_mm_has_fast_path``, which
    on a CUDA build is the FP8 ``torch._scaled_mm`` probe -- True on any SM89+
    card, Ada included, where FP8 exists and FP4 does not, so
    ``ck.scaled_mm_nvfp4`` raises. On AMD the capability half is vacuous rather
    than wrong (every gfx1x part passes it), so it costs nothing there.
    """
    return (
        nvfp4_mm_has_fast_path(torch.device("cuda"))
        and TensorCoreNVFP4Layout.supports_fast_matmul()
    )


def test_w4a8_positional_transpose_flag():
    params = AsymW4A8Int8Layout.Params(
        torch.ones(32, 16), torch.float32, (256, 32), torch.ones(32), None, None, 16, 256, False, True,
    )
    assert params.transposed and params.decode_lut is None


@pytest.mark.parametrize(("bits", "levels"), [(3, 16), (4, 8)])
def test_w4a8_quantize_rejects_mismatched_codebook(bits, levels, device):
    weight = torch.ones(16, 256, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="codebook must have shape"):
        QuantizedTensor.from_float(weight, "AsymW4A8Int8Layout", bits=bits,
                                   codebook_tensor=torch.linspace(-1, 1, levels, device=device))


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("activation", ["rms_norm", "swiglu"])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_linear_input_act(bits, activation, input_dtype):
    torch.manual_seed(7)
    w = torch.randn(32, 256, dtype=torch.bfloat16)
    weight = (QuantizedTensor.from_float(w, "TensorWiseINT8Layout", convrot=True, per_channel=True)
              if bits == 8 else QuantizedTensor.from_float(w, "AsymW4A8Int8Layout", bits=bits))
    x = torch.randn(3, 512 if activation == "swiglu" else 256, dtype=input_dtype)
    norm = torch.randn(256, dtype=input_dtype)
    bias = torch.randn(32, dtype=input_dtype)
    out_dtype = input_dtype if bits == 8 else w.dtype
    residual = torch.randn(3, 32, dtype=out_dtype)
    scale = torch.linspace(-1, 2, 32, dtype=out_dtype)
    activated = (torch.nn.functional.rms_norm(x, (256,), norm, 1e-6) if activation == "rms_norm"
                 else torch.nn.functional.silu(x[:, :256]) * x[:, 256:])
    expected = torch.addcmul(residual, torch.nn.functional.linear(activated, weight, bias), scale)
    got = weight.linear_input_act(x, bias, activation, norm, 1e-6, residual, scale)
    assert got.dtype == out_dtype
    assert torch.equal(got, expected)


@pytest.mark.parametrize("layout", ["TensorCoreFP8Layout", "TensorWiseINT8Layout", "AsymW4A8Int8Layout"])
def test_linear_input_act_not_implemented(layout):
    weight = QuantizedTensor.from_float(torch.randn(32, 256, dtype=torch.bfloat16), layout)
    if layout != "TensorCoreFP8Layout":
        weight = weight.t()
    x = torch.randn(3, weight.shape[1] * 2, dtype=torch.bfloat16)
    original = x.clone()
    assert weight.linear_input_act(x, input_act="swiglu") is NotImplemented
    assert torch.equal(x, original)


@pytest.mark.parametrize("layout", ["TensorCoreFP8Layout", "TensorWiseINT8Layout", "AsymW4A8Int8Layout"])
def test_gemv_optimization_unsupported(layout):
    weight = QuantizedTensor.from_float(torch.randn(32, 256, dtype=torch.bfloat16), layout)
    storage = torch.full((64,), 73, dtype=torch.uint8)
    assert weight.optimize_for_gemv(storage) is weight
    assert weight.optimize_for_gemm(storage) is weight
    assert torch.all(storage == 73)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestTensorCoreFP8Layout:
    """Tests for FP8 quantization layout."""

    def test_quantize_basic(self):
        x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        qdata, params = TensorCoreFP8Layout.quantize(x)

        assert qdata.dtype == torch.float8_e4m3fn
        assert qdata.shape == x.shape
        assert params.orig_dtype == torch.bfloat16
        assert params.orig_shape == (128, 256)
        assert params.scale.dtype == torch.float32

    def test_quantize_with_scale(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
        scale = torch.tensor(0.5, device="cuda")
        _qdata, params = TensorCoreFP8Layout.quantize(x, scale=scale)

        assert torch.allclose(params.scale, scale)

    def test_dequantize_roundtrip(self):
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 10
        qdata, params = TensorCoreFP8Layout.quantize(x)
        dq = TensorCoreFP8Layout.dequantize(qdata, params)

        assert dq.dtype == torch.bfloat16
        assert dq.shape == x.shape
        # FP8 has limited precision, so use loose tolerance
        assert torch.allclose(dq, x, rtol=0.1, atol=0.1)

    def test_params_to_device(self):
        x = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16)
        _, params = TensorCoreFP8Layout.quantize(x)

        params_cpu = params.to_device(torch.device("cpu"))
        assert params_cpu.scale.device.type == "cpu"
        assert params_cpu.orig_dtype == params.orig_dtype
        assert params_cpu.orig_shape == params.orig_shape

    def test_params_clone(self):
        x = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16)
        _, params = TensorCoreFP8Layout.quantize(x)

        params_clone = params.clone()
        assert params_clone.scale is not params.scale
        assert torch.equal(params_clone.scale, params.scale)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestTensorCoreNVFP4Layout:
    """Tests for NVFP4 quantization layout."""

    def test_quantize_aligned(self):
        x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        qdata, params = TensorCoreNVFP4Layout.quantize(x)

        assert qdata.dtype == torch.uint8
        assert qdata.shape == (128, 128)  # cols / 2 due to packing
        assert params.orig_shape == (128, 256)
        assert params.block_scale.dtype == torch.float8_e4m3fn

    def test_quantize_unaligned_pads(self):
        x = torch.randn(129, 130, device="cuda", dtype=torch.bfloat16)
        qdata, params = TensorCoreNVFP4Layout.quantize(x)

        # Should be padded to 144x144, then packed to 144x72
        assert qdata.shape == (144, 72)
        assert params.orig_shape == (129, 130)

    def test_dequantize_roundtrip(self):
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 4
        qdata, params = TensorCoreNVFP4Layout.quantize(x)
        dq = TensorCoreNVFP4Layout.dequantize(qdata, params)

        assert dq.dtype == torch.bfloat16
        # Dequantize returns padded shape, caller handles slicing
        assert dq.shape == (128, 128)

    def test_get_padded_shape(self):
        assert TensorCoreNVFP4Layout.get_padded_shape((128, 256)) == (128, 256)
        assert TensorCoreNVFP4Layout.get_padded_shape((129, 128)) == (144, 128)
        assert TensorCoreNVFP4Layout.get_padded_shape((100, 100)) == (112, 112)

    def test_get_storage_shape(self):
        assert TensorCoreNVFP4Layout.get_storage_shape((128, 256)) == (128, 128)
        assert TensorCoreNVFP4Layout.get_storage_shape((129, 128)) == (144, 64)

    def test_requires_2d(self):
        x = torch.randn(10, 10, 10, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="2D tensor"):
            TensorCoreNVFP4Layout.quantize(x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestQuantizedTensor:
    """Tests for QuantizedTensor class."""

    def test_from_float_fp8(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        assert isinstance(qt, QuantizedTensor)
        assert qt.shape == (64, 64)
        assert qt.storage_shape == (64, 64)  # FP8 is not packed
        assert qt.padded_shape == (64, 64)   # no packing to reverse
        assert not qt.is_padded  # FP8 doesn't require padding
        assert qt.layout_cls is TensorCoreFP8Layout

    def test_from_float_nvfp4(self):
        x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        assert isinstance(qt, QuantizedTensor)
        assert qt.shape == (128, 256)
        assert qt.layout_cls is TensorCoreNVFP4Layout

    def test_shape_vs_storage_shape_aligned(self):
        x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        assert qt.shape == (128, 256)
        assert qt.storage_shape == (128, 128)  # packed (cols / 2)
        assert qt.padded_shape == (128, 256)   # logical shape (unpacked)
        assert not qt.is_padded  # no padding needed for 16-aligned dims

    def test_shape_vs_storage_shape_unaligned(self):
        x = torch.randn(129, 130, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        assert qt.shape == (129, 130)
        assert qt.storage_shape == (144, 72)   # padded to 144x144, then packed
        assert qt.padded_shape == (144, 144)   # logical shape after padding
        assert qt.is_padded  # padding was applied

    def test_dequantize_fp8(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16) * 5
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        dq = qt.dequantize()

        assert dq.dtype == torch.bfloat16
        assert dq.shape == x.shape
        assert torch.allclose(dq, x, rtol=0.1, atol=0.1)

    def test_dequantize_nvfp4_unpadded(self):
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 4
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        dq = qt.dequantize()

        assert dq.shape == (128, 128)
        # NVFP4 has limited precision
        assert torch.allclose(dq, x, rtol=0.5, atol=0.5)

    def test_dequantize_nvfp4_with_padding(self):
        x = torch.randn(129, 130, device="cuda", dtype=torch.bfloat16) * 4
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        dq = qt.dequantize()

        # Should return original shape, not padded
        assert dq.shape == (129, 130)

    def test_detach(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        qt_detached = qt.detach()

        assert isinstance(qt_detached, QuantizedTensor)
        assert qt_detached._qdata is not qt._qdata

    def test_clone(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        qt_cloned = qt.clone()

        assert isinstance(qt_cloned, QuantizedTensor)
        assert qt_cloned._qdata is not qt._qdata
        assert torch.equal(qt_cloned._qdata, qt._qdata)

    def test_to_device_roundtrip(self):
        """Test device transfer: cuda -> cpu -> cuda preserves data."""
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16) * 5
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        # Move to CPU
        qt_cpu = qt.to("cpu")
        assert isinstance(qt_cpu, QuantizedTensor)
        assert qt_cpu._qdata.device.type == "cpu"
        assert qt_cpu._params.scale.device.type == "cpu"

        # Move back to CUDA
        qt_cuda = qt_cpu.to("cuda")
        assert qt_cuda._qdata.device.type == "cuda"
        assert qt_cuda._params.scale.device.type == "cuda"

        # Verify data integrity
        dq_original = qt.dequantize()
        dq_roundtrip = qt_cuda.dequantize()
        assert torch.allclose(dq_original, dq_roundtrip)

    def test_to_dtype_changes_orig_dtype(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        assert qt._params.orig_dtype == torch.bfloat16

        # .float() should change orig_dtype without dequantizing
        qt_float = qt.float()
        assert isinstance(qt_float, QuantizedTensor)
        assert qt_float._params.orig_dtype == torch.float32
        assert torch.equal(qt_float._qdata, qt._qdata)  # qdata unchanged

        # .half() should change orig_dtype
        qt_half = qt.half()
        assert isinstance(qt_half, QuantizedTensor)
        assert qt_half._params.orig_dtype == torch.float16

    def test_to_dtype_dequantize_uses_new_dtype(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_float = qt.float()
        dq = qt_float.dequantize()

        assert dq.dtype == torch.float32

    def test_to_device_and_dtype(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        # Move to CPU and change dtype
        qt_cpu_float = qt.to("cpu", dtype=torch.float32)

        assert isinstance(qt_cpu_float, QuantizedTensor)
        assert qt_cpu_float._qdata.device.type == "cpu"
        assert qt_cpu_float._params.orig_dtype == torch.float32

    def test_to_dtype_positional_arg(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_copy = qt.to(torch.float32, copy=True)

        assert isinstance(qt_copy, QuantizedTensor)
        assert qt_copy._qdata.dtype == torch.float8_e4m3fn
        assert qt_copy._params.orig_dtype == torch.float32
        assert qt_copy._qdata.data_ptr() != qt._qdata.data_ptr()
        assert torch.equal(qt_copy._qdata, qt._qdata)

    def test_to_copy_without_dtype_change(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_copy = qt.to(copy=True)

        assert isinstance(qt_copy, QuantizedTensor)
        assert qt_copy._qdata.data_ptr() != qt._qdata.data_ptr()
        assert torch.equal(qt_copy._qdata, qt._qdata)
        assert qt_copy._params.orig_dtype == qt._params.orig_dtype

    def test_empty_like_with_dtype_preserves_qdata_format(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_empty = torch.empty_like(qt, dtype=torch.float32)

        assert isinstance(qt_empty, QuantizedTensor)
        assert qt_empty._qdata.dtype == torch.float8_e4m3fn
        assert qt_empty._params.orig_dtype == torch.float32

    def test_empty_like_copy_pattern_preserves_dtype(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        r = torch.empty_like(qt, dtype=torch.float16, device="cuda")
        r.copy_(qt)

        assert isinstance(r, QuantizedTensor)
        assert r._qdata.dtype == torch.float8_e4m3fn
        assert r._params.orig_dtype == torch.float16
        assert r.dequantize().dtype == torch.float16

    def test_repr(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        r = repr(qt)

        assert "QuantizedTensor" in r
        assert "TensorCoreFP8Layout" in r
        assert "(64, 64)" in r

    def test_params_property(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        assert qt.params is qt._params
        assert hasattr(qt.params, "scale")
        assert hasattr(qt.params, "orig_dtype")
        assert hasattr(qt.params, "orig_shape")

    def test_contiguous(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        # Already contiguous - should return self
        qt_contig = qt.contiguous()
        assert isinstance(qt_contig, QuantizedTensor)
        assert qt_contig._qdata.is_contiguous()

    def test_is_contiguous(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        assert qt.is_contiguous()

    def test_copy_(self):
        x1 = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        x2 = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16) * 2

        qt1 = QuantizedTensor.from_float(x1, "TensorCoreFP8Layout")
        qt2 = QuantizedTensor.from_float(x2, "TensorCoreFP8Layout")

        # Copy qt2 into qt1
        qt1.copy_(qt2)

        assert torch.equal(qt1._qdata, qt2._qdata)
        assert torch.equal(qt1._params.scale, qt2._params.scale)

    def test_empty_like(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_empty = torch.empty_like(qt)

        assert isinstance(qt_empty, QuantizedTensor)
        assert qt_empty._qdata.shape == qt._qdata.shape
        assert qt_empty._params.orig_dtype == qt._params.orig_dtype

    def test_empty_like_different_device(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_empty_cpu = torch.empty_like(qt, device="cpu")

        assert isinstance(qt_empty_cpu, QuantizedTensor)
        assert qt_empty_cpu._qdata.device.type == "cpu"
        assert qt_empty_cpu._params.scale.device.type == "cpu"

    def test_fallback_to_dequantize(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        # Operations not explicitly handled should dequantize and proceed
        result = qt + 1.0
        assert isinstance(result, torch.Tensor)
        assert not isinstance(result, QuantizedTensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestQuantizedTensorFlatten:
    """Tests for tensor flattening protocol (device movement)."""

    def test_tensor_flatten_unflatten_fp8(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        inner_tensors, ctx = qt.__tensor_flatten__()

        assert "_qdata" in inner_tensors
        assert "layout_cls" in ctx
        assert "params_class" in ctx

    def test_tensor_flatten_unflatten_nvfp4(self):
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        inner_tensors, _ctx = qt.__tensor_flatten__()

        assert "_qdata" in inner_tensors
        assert "_param_scale" in inner_tensors
        assert "_param_block_scale" in inner_tensors

    def test_tensor_flatten_unflatten_mxfp8(self):
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")

        inner_tensors, ctx = qt.__tensor_flatten__()

        assert "_qdata" in inner_tensors
        assert "_param_scale" in inner_tensors
        assert "layout_cls" in ctx

    def test_tensor_flatten_unflatten_int8(self):
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorWiseINT8Layout")

        inner_tensors, ctx = qt.__tensor_flatten__()

        assert "_qdata" in inner_tensors
        assert "_param_scale" in inner_tensors
        assert "layout_cls" in ctx



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestCapabilityChecking:
    """Tests for hardware capability checking."""

    def test_get_cuda_capability(self):
        cap = get_cuda_capability()
        assert cap is not None
        assert isinstance(cap, tuple)
        assert len(cap) == 2
        assert cap[0] >= 1  # Major version

    def test_fp8_min_sm_version(self):
        assert TensorCoreFP8Layout.MIN_SM_VERSION == (8, 9)

    def test_nvfp4_min_sm_version(self):
        assert TensorCoreNVFP4Layout.MIN_SM_VERSION == (10, 0)

    def test_mxfp8_min_sm_version(self):
        assert TensorCoreMXFP8Layout.MIN_SM_VERSION == (10, 0)

    def test_supports_fast_matmul_returns_bool(self):
        result = TensorCoreFP8Layout.supports_fast_matmul()
        assert isinstance(result, bool)

    def test_get_requirements_fp8(self):
        reqs = TensorCoreFP8Layout.get_requirements()

        assert reqs["layout"] == "TensorCoreFP8Layout"
        assert reqs["min_sm_version"] == (8, 9)
        assert reqs["current_sm_version"] is not None
        assert isinstance(reqs["fast_matmul_supported"], bool)

    def test_get_requirements_nvfp4(self):
        reqs = TensorCoreNVFP4Layout.get_requirements()

        assert reqs["layout"] == "TensorCoreNVFP4Layout"
        assert reqs["min_sm_version"] == (10, 0)
        assert reqs["current_sm_version"] is not None
        assert isinstance(reqs["fast_matmul_supported"], bool)

    def test_supports_fast_matmul_consistent_with_requirements(self):
        for layout_cls in [TensorCoreFP8Layout, TensorCoreNVFP4Layout, TensorCoreMXFP8Layout]:
            reqs = layout_cls.get_requirements()
            assert reqs["fast_matmul_supported"] == layout_cls.supports_fast_matmul()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestCopyValidation:
    """Tests for copy operation validation."""

    def test_copy_non_quantized_tensor_raises(self):
        """Test that copying a regular tensor to QuantizedTensor raises TypeError."""
        x1 = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        x2 = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)

        qt1 = QuantizedTensor.from_float(x1, "TensorCoreFP8Layout")

        with pytest.raises(TypeError, match=r"Cannot copy.*to QuantizedTensor"):
            qt1.copy_(x2)

    def test_copy_mismatched_layouts_raises(self):
        """Test that copying between different layouts raises TypeError."""
        x1 = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        x2 = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)

        qt1 = QuantizedTensor.from_float(x1, "TensorCoreFP8Layout")
        qt2 = QuantizedTensor.from_float(x2, "TensorCoreNVFP4Layout")

        with pytest.raises(TypeError, match="Layout mismatch"):
            qt1.copy_(qt2)



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestBaseLayoutParams:
    """Tests for BaseLayoutParams functionality."""

    def test_nvfp4_params_tensor_fields(self):
        """Test that NVFP4 Params correctly lists tensor fields."""
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        _, params = TensorCoreNVFP4Layout.quantize(x)

        tensor_fields = params._tensor_fields()

        assert "scale" in tensor_fields
        assert "block_scale" in tensor_fields
        assert len(tensor_fields) == 2

    def test_nvfp4_params_to_device_moves_all_tensors(self):
        """Test that NVFP4 Params.to_device moves all tensor fields."""
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        _, params = TensorCoreNVFP4Layout.quantize(x)

        params_cpu = params.to_device(torch.device("cpu"))

        assert params_cpu.scale.device.type == "cpu"
        assert params_cpu.block_scale.device.type == "cpu"
        # Original unchanged
        assert params.scale.device.type == "cuda"
        assert params.block_scale.device.type == "cuda"

    def test_nvfp4_params_clone_copies_all_tensors(self):
        """Test that NVFP4 Params.clone creates independent copies of all tensors."""
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        _, params = TensorCoreNVFP4Layout.quantize(x)

        params_clone = params.clone()

        # All tensors should be different objects
        assert params_clone.scale is not params.scale
        assert params_clone.block_scale is not params.block_scale
        # But equal values
        assert torch.equal(params_clone.scale, params.scale)
        assert torch.equal(params_clone.block_scale, params.block_scale)

    @pytest.mark.parametrize("layout_cls", [TensorCoreFP8Layout, TensorCoreNVFP4Layout, TensorCoreMXFP8Layout])
    def test_params_inherits_from_base(self, layout_cls):
        assert issubclass(layout_cls.Params, BaseLayoutParams)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestParamsDtypeValidation:
    """Tests for automatic dtype validation and conversion in Params."""

    def test_fp8_params_scale_dtype_auto_conversion(self):
        """Test that FP8 Params automatically converts scale to float32."""
        # Create scale with wrong dtype (float16)
        scale_f16 = torch.tensor([1.0], device="cuda", dtype=torch.float16)

        # Creating Params should auto-convert to float32
        params = TensorCoreFP8Layout.Params(
            scale=scale_f16,
            orig_dtype=torch.bfloat16,
            orig_shape=(128, 128),
        )

        # Verify scale was converted to float32
        assert params.scale.dtype == torch.float32
        assert params.scale.device.type == "cuda"
        assert params.scale.item() == 1.0

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestFP8LinearOperations:
    """Tests for FP8 linear, mm, addmm operations."""

    def test_fp8_linear_both_quantized(self):
        """Test FP8 linear with both input and weight quantized."""
        if not TensorCoreFP8Layout.supports_fast_matmul():
            pytest.skip("FP8 matmul not supported on this hardware")

        batch, in_features, out_features = 32, 64, 128
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")

        result = torch.nn.functional.linear(qt_x, qt_w)
        expected = torch.nn.functional.linear(qt_x.dequantize(), qt_w.dequantize())

        assert result.shape == expected.shape
        assert torch.allclose(result, expected, rtol=0.15, atol=0.15)

    def test_fp8_linear_with_bias(self):
        """Test FP8 linear with bias."""
        if not TensorCoreFP8Layout.supports_fast_matmul():
            pytest.skip("FP8 matmul not supported on this hardware")

        batch, in_features, out_features = 16, 32, 64
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(out_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")

        result = torch.nn.functional.linear(qt_x, qt_w, b)
        expected = torch.nn.functional.linear(qt_x.dequantize(), qt_w.dequantize(), b)

        assert result.shape == (batch, out_features)
        assert torch.allclose(result, expected, rtol=0.15, atol=0.15)

    def test_fp8_linear_3d_input(self):
        """Test FP8 linear with 3D input (batch, seq, features)."""
        if not TensorCoreFP8Layout.supports_fast_matmul():
            pytest.skip("FP8 matmul not supported on this hardware")

        batch, seq_len, in_features, out_features = 4, 16, 64, 128
        x = torch.randn(batch, seq_len, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")

        result = torch.nn.functional.linear(qt_x, qt_w)
        expected = torch.nn.functional.linear(qt_x.dequantize(), qt_w.dequantize())

        assert result.shape == (batch, seq_len, out_features)
        assert torch.allclose(result, expected, rtol=0.15, atol=0.15)

    def test_fp8_linear_single_quantized_fallback(self):
        """Test FP8 linear with only one operand quantized (fallback path)."""
        batch, in_features, out_features = 16, 32, 64
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")

        result_w = torch.nn.functional.linear(x, qt_w)
        expected_w = torch.nn.functional.linear(x, qt_w.dequantize())
        assert result_w.shape == (batch, out_features)
        assert torch.equal(result_w, expected_w)

        result_x = torch.nn.functional.linear(qt_x, w)
        expected_x = torch.nn.functional.linear(qt_x.dequantize(), w)
        assert result_x.shape == (batch, out_features)
        assert torch.equal(result_x, expected_x)

    def test_fp8_mm(self):
        """Test FP8 matrix multiplication."""
        if not TensorCoreFP8Layout.supports_fast_matmul():
            pytest.skip("FP8 matmul not supported on this hardware")

        m, k, n = 64, 128, 256
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreFP8Layout")
        qt_b = QuantizedTensor.from_float(b, "TensorCoreFP8Layout")

        result = torch.mm(qt_a, qt_b)
        expected = torch.mm(qt_a.dequantize(), qt_b.dequantize())

        assert result.shape == expected.shape
        assert torch.allclose(result, expected, rtol=0.15, atol=0.15)

    def test_fp8_mm_single_quantized_fallback(self):
        """Test FP8 mm with only one operand quantized (fallback path)."""
        m, k, n = 32, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreFP8Layout")

        result = torch.mm(qt_a, b)
        expected = torch.mm(qt_a.dequantize(), b)

        assert result.shape == expected.shape
        assert torch.equal(result, expected)

    def test_fp8_addmm(self):
        """Test FP8 addmm: bias + input @ weight."""
        if not TensorCoreFP8Layout.supports_fast_matmul():
            pytest.skip("FP8 matmul not supported on this hardware")

        m, k, n = 32, 64, 128
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreFP8Layout")
        qt_b = QuantizedTensor.from_float(b, "TensorCoreFP8Layout")

        result = torch.addmm(bias, qt_a, qt_b)
        expected = torch.addmm(bias, qt_a.dequantize(), qt_b.dequantize())

        assert result.shape == expected.shape
        assert torch.allclose(result, expected, rtol=0.15, atol=0.15)

    def test_fp8_addmm_fallback(self):
        """Test FP8 addmm with single quantized operand (fallback path)."""
        m, k, n = 32, 64, 128
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreFP8Layout")

        # Both paths dequantize qt_a, so results should match exactly
        result = torch.addmm(bias, qt_a, b)
        expected = torch.addmm(bias, qt_a.dequantize(), b)

        assert result.shape == expected.shape
        assert torch.equal(result, expected)

    def test_fp8_linear_output_dtype(self):
        """Test that FP8 linear output has correct dtype."""
        if not TensorCoreFP8Layout.supports_fast_matmul():
            pytest.skip("FP8 matmul not supported on this hardware")

        batch, in_features, out_features = 16, 32, 64
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")

        result = torch.nn.functional.linear(qt_x, qt_w)

        # Output should be in orig_dtype (bfloat16), not FP8
        assert result.dtype == torch.bfloat16

    def test_fp8_linear_different_scales(self):
        """Test FP8 linear with different input/weight scales."""
        if not TensorCoreFP8Layout.supports_fast_matmul():
            pytest.skip("FP8 matmul not supported on this hardware")

        batch, in_features, out_features = 16, 32, 64
        # Use different value ranges to get different scales
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16) * 10
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16) * 0.1

        qt_x = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")

        # Scales should be different
        assert not torch.allclose(qt_x._params.scale, qt_w._params.scale)

        result = torch.nn.functional.linear(qt_x, qt_w)
        expected = torch.nn.functional.linear(qt_x.dequantize(), qt_w.dequantize())

        assert torch.allclose(result, expected, rtol=0.2, atol=0.2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestFP8ViewOperations:
    """Tests for FP8 view, transpose, reshape operations."""

    def test_fp8_view(self):
        """Test FP8 view preserves quantization."""
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_viewed = qt.view(16, 256)

        assert isinstance(qt_viewed, QuantizedTensor)
        assert qt_viewed.shape == (16, 256)
        assert qt_viewed._layout_cls == "TensorCoreFP8Layout"
        # Scale should be shared (same tensor, not cloned)
        assert qt_viewed._params.scale is qt._params.scale

    def test_fp8_view_multiple_shapes(self):
        """Test FP8 view with various shape transformations."""
        x = torch.randn(2, 3, 4, 5, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        # Flatten
        qt_flat = qt.view(-1)
        assert qt_flat.shape == (120,)
        assert isinstance(qt_flat, QuantizedTensor)

        # Reshape to 2D
        qt_2d = qt.view(6, 20)
        assert qt_2d.shape == (6, 20)
        assert isinstance(qt_2d, QuantizedTensor)

        # Keep some dims, merge others
        qt_merged = qt.view(2, 12, 5)
        assert qt_merged.shape == (2, 12, 5)
        assert isinstance(qt_merged, QuantizedTensor)

    def test_fp8_transpose(self):
        """Test FP8 transpose preserves quantization."""
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_t = qt.t()

        assert isinstance(qt_t, QuantizedTensor)
        assert qt_t.shape == (64, 32)
        assert qt_t._layout_cls == "TensorCoreFP8Layout"
        # Scale should be shared
        assert qt_t._params.scale is qt._params.scale

    def test_fp8_reshape(self):
        """Test FP8 reshape preserves quantization."""
        x = torch.randn(4, 8, 16, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_reshaped = qt.reshape(32, 16)

        assert isinstance(qt_reshaped, QuantizedTensor)
        assert qt_reshaped.shape == (32, 16)
        assert qt_reshaped._layout_cls == "TensorCoreFP8Layout"

    def test_fp8_reshape_with_minus_one(self):
        """Test FP8 reshape with inferred dimension."""
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_reshaped = qt.reshape(-1, 128)

        assert qt_reshaped.shape == (32, 128)
        assert isinstance(qt_reshaped, QuantizedTensor)

    @pytest.mark.parametrize("op_name,input_shape,op_args", [
        ("view", (64, 64), ((16, 256),)),
        ("t", (32, 64), ()),
        ("reshape", (4, 8, 16), ((32, 16),)),
    ])
    def test_fp8_shape_op_dequantize_consistency(self, op_name, input_shape, op_args):
        """Test that shape op then dequantize matches dequantize then shape op."""
        x = torch.randn(*input_shape, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        qt_op = getattr(qt, op_name)
        dq_op = getattr(qt.dequantize(), op_name)

        result1 = qt_op(*op_args).dequantize()
        result2 = dq_op(*op_args)

        assert torch.allclose(result1, result2)

    def test_fp8_chained_shape_ops(self):
        """Test chaining multiple shape operations."""
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        # Chain: view -> reshape -> view
        qt_chain = qt.view(16, 256).reshape(32, 128).view(4096)

        assert isinstance(qt_chain, QuantizedTensor)
        assert qt_chain.shape == (4096,)
        # Scale should still be shared through all ops
        assert qt_chain._params.scale is qt._params.scale

    def test_fp8_shape_op_then_linear(self):
        """Test shape op followed by linear operation."""
        if not TensorCoreFP8Layout.supports_fast_matmul():
            pytest.skip("FP8 matmul not supported on this hardware")

        batch, seq, features = 4, 8, 64
        out_features = 128
        x = torch.randn(batch, seq, features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")

        # Reshape to 2D, do linear, reshape back
        qt_flat = qt_x.reshape(-1, features)
        result_flat = torch.nn.functional.linear(qt_flat, qt_w)
        result = result_flat.reshape(batch, seq, out_features)

        expected = torch.nn.functional.linear(qt_x.dequantize(), qt_w.dequantize())

        assert result.shape == expected.shape
        assert torch.allclose(result, expected, rtol=0.15, atol=0.15)

    def test_fp8_orig_shape_updated(self):
        """Test that orig_shape is updated after shape operations."""
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")

        assert qt._params.orig_shape == (64, 64)

        qt_viewed = qt.view(16, 256)
        assert qt_viewed._params.orig_shape == (16, 256)

        qt_t = qt.t()
        assert qt_t._params.orig_shape == (64, 64)

        qt_reshaped = qt.reshape(8, 8, 64)
        assert qt_reshaped._params.orig_shape == (8, 8, 64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestNVFP4LinearOperations:
    """Tests for NVFP4 linear and matmul operations."""

    @pytest.mark.skipif(
        torch.version.hip is None or nvfp4_mm_has_fast_path(torch.device("cuda")),
        reason="ROCm fallback only on parts without a fused NVFP4 GEMM",
    )
    def test_rocm_uses_dequantized_matmul(self, monkeypatch):
        assert not nvfp4_mm_has_fast_path(torch.device("cuda"))
        x = torch.randn(19, 64, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(32, device="cuda", dtype=x.dtype)
        with comfy_kitchen.use_backend("eager"):
            xq = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
            wq = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")
        xd, wd = xq.dequantize(), wq.dequantize()

        def unexpected_scaled_mm(*args, **kwargs):
            pytest.fail("ROCm attempted an NVIDIA block-scaled matmul")

        monkeypatch.setattr(comfy_kitchen, "scaled_mm_nvfp4", unexpected_scaled_mm)
        assert torch.equal(torch.mm(xq, wq.t()), torch.mm(xd, wd.t()))
        assert torch.equal(torch.addmm(bias, xq, wq.t()), torch.addmm(bias, xd, wd.t()))
        expected = torch.nn.functional.linear(xd, wd, bias)
        assert torch.equal(torch.nn.functional.linear(xq, wq, bias), expected)
        compiled = torch.compile(torch.nn.functional.linear, fullgraph=True)
        torch.testing.assert_close(compiled(xq, wq, bias), expected)

    def test_nvfp4_linear_both_quantized(self):
        """Test NVFP4 linear with both input and weight quantized."""
        if not TensorCoreNVFP4Layout.supports_fast_matmul():
            pytest.skip("NVFP4 matmul not supported on this hardware (requires SM >= 10.0)")

        batch, in_features, out_features = 32, 64, 128
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")
        with comfy_kitchen.use_backend("eager"):
            result = torch.nn.functional.linear(qt_x, qt_w)
        expected = torch.nn.functional.linear(qt_x.dequantize(), qt_w.dequantize())

        # Verify output shape matches original (non-padded)
        assert result.shape == (batch, out_features)
        # NVFP4 has limited precision
        assert torch.allclose(result, expected, rtol=0.3, atol=0.3)

    def test_nvfp4_linear_with_bias(self):
        """Test NVFP4 linear with bias."""
        if not TensorCoreNVFP4Layout.supports_fast_matmul():
            pytest.skip("NVFP4 matmul not supported on this hardware")

        batch, in_features, out_features = 16, 32, 64
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(out_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")

        result = torch.nn.functional.linear(qt_x, qt_w, b)
        expected = torch.nn.functional.linear(qt_x.dequantize(), qt_w.dequantize(), b)

        assert result.shape == (batch, out_features)
        assert torch.allclose(result, expected, rtol=0.3, atol=0.3)

    def test_nvfp4_linear_padded_input(self):
        """Test NVFP4 linear with non-16-aligned shapes (requires padding)."""
        if not TensorCoreNVFP4Layout.supports_fast_matmul():
            pytest.skip("NVFP4 matmul not supported on this hardware")

        # Use shapes that require padding (not divisible by 16)
        batch, in_features, out_features = 49, 81, 113
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")

        # Verify tensors were padded
        assert qt_x.is_padded
        assert qt_w.is_padded

        result = torch.nn.functional.linear(qt_x, qt_w)

        # Output should be sliced back to original shape
        assert result.shape == (batch, out_features)

    def test_nvfp4_linear_weight_only_quantized(self):
        """Test NVFP4 linear with only weight quantized (fallback path)."""
        batch, in_features, out_features = 16, 32, 64
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_w = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")

        # Should work via dequantize fallback
        result = torch.nn.functional.linear(x, qt_w)
        expected = torch.nn.functional.linear(x, qt_w.dequantize())

        assert result.shape == (batch, out_features)
        assert torch.equal(result, expected)

    def test_nvfp4_linear_input_only_quantized(self):
        """Test NVFP4 linear with only input quantized (fallback path)."""
        batch, in_features, out_features = 16, 32, 64
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        # Should work via dequantize fallback
        result = torch.nn.functional.linear(qt_x, w)
        expected = torch.nn.functional.linear(qt_x.dequantize(), w)

        assert result.shape == (batch, out_features)
        assert torch.equal(result, expected)

    def test_nvfp4_mm_fallback(self):
        """Test NVFP4 mm falls back to dequantization when b is not transposed."""
        m, k, n = 32, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreNVFP4Layout")
        qt_b = QuantizedTensor.from_float(b, "TensorCoreNVFP4Layout")

        # mm with non-transposed b should fall back to dequantization
        # (scaled_mm_nvfp4 expects b.T semantics)
        result = torch.mm(qt_a, qt_b)
        expected = torch.mm(qt_a.dequantize(), qt_b.dequantize())

        assert result.shape == expected.shape
        assert torch.equal(result, expected)

    def test_nvfp4_mm_with_transposed_b(self):
        """Test NVFP4 mm with transposed b (the torch.compile linear decomposition case)."""
        if not TensorCoreNVFP4Layout.supports_fast_matmul():
            pytest.skip("NVFP4 matmul not supported on this hardware (requires SM >= 10.0)")

        m, k, n = 32, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        # b has shape (n, k) - like a linear weight
        b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreNVFP4Layout")
        qt_b = QuantizedTensor.from_float(b, "TensorCoreNVFP4Layout")

        # mm(a, b.t()) is the common torch.compile decomposition of linear
        # This should use the quantized mm path since b.t() has transposed=True
        result = torch.mm(qt_a, qt_b.t())
        expected = torch.mm(qt_a.dequantize(), qt_b.dequantize().t())

        assert result.shape == expected.shape
        # NVFP4 has limited precision
        assert torch.allclose(result, expected, rtol=0.3, atol=0.3)

    def test_nvfp4_addmm_fallback(self):
        """Test NVFP4 addmm falls back to dequantization."""
        m, k, n = 32, 64, 128
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreNVFP4Layout")
        qt_b = QuantizedTensor.from_float(b, "TensorCoreNVFP4Layout")

        # addmm should fall back to dequantization
        result = torch.addmm(bias, qt_a, qt_b)
        expected = torch.addmm(bias, qt_a.dequantize(), qt_b.dequantize())

        assert result.shape == expected.shape
        assert torch.equal(result, expected)

    def test_nvfp4_addmm_with_transposed_b(self):
        """Test NVFP4 addmm with transposed b, the shape a linear weight arrives in."""
        if not nvfp4_mm_has_fast_path(torch.device("cuda")):
            pytest.skip("no fused NVFP4 GEMM on this hardware")

        m, k, n = 32, 64, 128
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        # b has shape (n, k) - like a linear weight
        b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreNVFP4Layout")
        qt_b = QuantizedTensor.from_float(b, "TensorCoreNVFP4Layout")

        result = torch.addmm(bias, qt_a, qt_b.t())
        expected = torch.addmm(bias, qt_a.dequantize(), qt_b.dequantize().t())

        assert result.shape == expected.shape
        assert result.dtype == expected.dtype
        # NVFP4 has limited precision
        assert torch.allclose(result, expected, rtol=0.3, atol=0.3)

    def test_nvfp4_linear_with_bias_reaches_the_fused_gemm(self):
        """F.linear with a bias must land on the fused GEMM, not dequantize.

        ATen folds a 2D linear with a bias into addmm, so this is the shape every
        biased nn.Linear in the model takes. Reaching the fallback here would leave
        the fast path reachable only from a call nothing makes.
        """
        if not nvfp4_mm_has_fast_path(torch.device("cuda")):
            pytest.skip("no fused NVFP4 GEMM on this hardware")

        m, k, n = 1, 64, 128
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")

        calls = []
        real = comfy_kitchen.scaled_mm_nvfp4
        real_dq = comfy_kitchen.dequantize_nvfp4

        def counting_mm(*args, **kwargs):
            calls.append("mm")
            return real(*args, **kwargs)

        def counting_dq(*args, **kwargs):
            calls.append("dequantize")
            return real_dq(*args, **kwargs)

        comfy_kitchen.scaled_mm_nvfp4 = counting_mm
        comfy_kitchen.dequantize_nvfp4 = counting_dq
        try:
            result = torch.nn.functional.linear(qt_x, qt_w, bias)
        finally:
            comfy_kitchen.scaled_mm_nvfp4 = real
            comfy_kitchen.dequantize_nvfp4 = real_dq

        assert calls == ["mm"], f"expected one fused GEMM, got {calls}"
        # Against the dequantized reference, not the float one: this is the same
        # comparison the quantized NVFP4 semantics are defined by, and a K=64 dot
        # product of quantized operands moves by more than rtol=0.3 of the output.
        expected = torch.nn.functional.linear(
            qt_x.dequantize(), qt_w.dequantize(), bias
        )
        assert result.shape == expected.shape
        assert torch.allclose(result, expected, rtol=0.3, atol=0.3)

    def test_nvfp4_linear_with_unpadded_out_features_does_not_raise(self):
        """An out_features that is not a multiple of 16 must not raise.

        The weight is stored padded, so the kernel's N is the padded row count while
        nn.Linear's bias has the unpadded length. A handler must either zero-extend
        the bias for the fused kernel or fall back before the kernel indexes it.
        The handler used to validate the bias against the unpadded N -- which is the
        right check -- and then hand the short tensor to a kernel that indexes the
        padded N. _bias_operand raises ValueError on that, and ValueError was not in
        the handler's except clause, so the exception escaped instead of falling
        back. Popping the handler out of the dispatch table made the same call return
        the dequantized answer, which is what made it a regression rather than a gap.

        Also covers the sibling gap the same review found: neither the mm nor the
        linear handler checked the SECOND operand's rank, so a 1-D one reached a
        shape index and raised IndexError where eager raises a RuntimeError.
        """
        if not TensorCoreNVFP4Layout.supports_fast_matmul():
            pytest.skip("NVFP4 matmul not supported on this hardware")

        in_f, out_f = 64, 20  # 20 pads to 32
        x = torch.randn(4, in_f, device="cuda", dtype=torch.bfloat16) * 0.5
        w = torch.randn(out_f, in_f, device="cuda", dtype=torch.bfloat16) * 0.5
        bias = torch.randn(out_f, device="cuda", dtype=torch.bfloat16) * 0.5
        qt_x = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")
        assert qt_w._qdata.shape[0] == 32, "the weight is expected to pad to 32 rows"

        # Against the dequantized reference: that is the comparison the quantized
        # NVFP4 semantics are defined by.
        expected = torch.nn.functional.linear(
            qt_x.dequantize(), qt_w.dequantize(), bias
        )
        result = torch.nn.functional.linear(qt_x, qt_w, bias)  # must not raise
        assert result.shape == expected.shape == (4, out_f)
        assert torch.allclose(result.float(), expected.float(), rtol=0.3, atol=0.3)

    def test_nvfp4_handlers_do_not_index_a_non_2d_second_operand(self):
        """A 1-D second operand must not be indexed by the handler's own shape access.

        Both handlers read mat2's shape -- one for the bias length, one for the output
        slice -- after checking only the FIRST operand's rank. A 1-D second operand
        therefore reached a tuple index and raised IndexError, where eager raises a
        RuntimeError about the rank, so the caller saw the wrong exception type from
        the wrong library.

        This cannot be built through the public API: TensorCoreNVFP4Layout.quantize
        rejects a non-2D tensor, so no 1-D NVFP4 QuantizedTensor exists to hand a
        handler. What is testable is the guard itself, so the tensor is constructed
        directly and the assertion is on the failure MODE: whatever comes out must
        come from the fallback path that owns the complaint, not from an index
        expression in the dispatch handler.
        """
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")

        params = TensorCoreNVFP4Layout.Params(
            scale=torch.tensor(1.0, device="cuda"),
            orig_dtype=torch.bfloat16,
            orig_shape=(64,),
            block_scale=torch.zeros(4, 8, dtype=torch.float8_e4m3fn, device="cuda"),
        )
        mat2_1d = QuantizedTensor(
            torch.zeros(64, dtype=torch.uint8, device="cuda"),
            "TensorCoreNVFP4Layout",
            params,
        )
        assert mat2_1d._qdata.dim() == 1

        from comfy_kitchen.tensor.base import _LAYOUT_DISPATCH_TABLE

        x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16) * 0.5
        qt_x = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        bias = torch.zeros(64, device="cuda", dtype=torch.bfloat16)
        handler = _LAYOUT_DISPATCH_TABLE[torch.ops.aten.addmm.default][
            TensorCoreNVFP4Layout
        ]

        try:
            handler(qt_x, (bias, qt_x, mat2_1d), {})
        except IndexError as e:
            pytest.fail(f"handler indexed a 1-D mat2 itself: {e}")
        except Exception:
            # Anything else is the fallback path's own complaint, which is the point:
            # the rank is not representable in this layout and dequantize says so.
            pass

    def test_nvfp4_compiled_linear_with_bias_avoids_dequantization(self, monkeypatch):
        if not TensorCoreNVFP4Layout.supports_fast_matmul():
            pytest.skip("NVFP4 matmul requires Blackwell")
        x = QuantizedTensor.from_float(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16),
                                       "TensorCoreNVFP4Layout")
        w = QuantizedTensor.from_float(torch.randn(128, 64, device="cuda", dtype=torch.bfloat16),
                                       "TensorCoreNVFP4Layout")
        bias = torch.randn(128, device="cuda", dtype=torch.bfloat16)
        expected = comfy_kitchen.scaled_mm_nvfp4(
            x._qdata, w._qdata, x._params.scale, w._params.scale,
            x._params.block_scale, w._params.block_scale, bias=bias,
        )

        def fail_dequantize(self):
            pytest.fail("Compiled NVFP4 linear fell back to dequantization")

        monkeypatch.setattr(QuantizedTensor, "dequantize", fail_dequantize)
        compiled = torch.compile(torch.nn.functional.linear, fullgraph=True)
        torch.testing.assert_close(compiled(x, w, bias), expected, rtol=0, atol=0)

    def test_nvfp4_compiled_linear_with_unpadded_out_features_stays_fused(self, monkeypatch):
        from comfy_kitchen.backends import hip as hip_backend

        if not getattr(torch.version, "hip", None) or not hip_backend._is_small_igpu():
            pytest.skip("HIP iGPU NVFP4 fused path required")

        in_features, out_features = 128, 20
        x = torch.randn(4, in_features, device="cuda", dtype=torch.bfloat16) * 0.5
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16) * 0.5
        bias = torch.randn(out_features, device="cuda", dtype=torch.bfloat16)
        qt_x = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")
        padded_bias = torch.nn.functional.pad(bias, (0, qt_w._qdata.shape[0] - out_features))
        expected = comfy_kitchen.scaled_mm_nvfp4(
            qt_x._qdata, qt_w._qdata, qt_x._params.scale, qt_w._params.scale,
            qt_x._params.block_scale, qt_w._params.block_scale, bias=padded_bias,
            out_dtype=torch.bfloat16,
        )[:4, :out_features]

        def fail_dequantize(self):
            pytest.fail("Compiled NVFP4 linear fell back to dequantization")

        monkeypatch.setattr(QuantizedTensor, "dequantize", fail_dequantize)
        compiled = torch.compile(torch.nn.functional.linear, fullgraph=True)
        result = compiled(qt_x, qt_w, bias)
        assert result.shape == expected.shape
        torch.testing.assert_close(result, expected, rtol=0.3, atol=0.3)

    def test_nvfp4_linear_output_dtype(self):
        """Test that NVFP4 linear output has correct dtype."""
        if not TensorCoreNVFP4Layout.supports_fast_matmul():
            pytest.skip("NVFP4 matmul not supported on this hardware")

        batch, in_features, out_features = 16, 32, 64
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")

        result = torch.nn.functional.linear(qt_x, qt_w)

        # Output should be in orig_dtype (bfloat16)
        assert result.dtype == torch.bfloat16

    def test_nvfp4_bias_free_linear_still_takes_the_fused_gemm(self):
        """No bias must not read as an unusable bias.

        `_bias_for_kernel` returns None for two different things: "there is no bias"
        and "this bias is not usable". The handlers used to assign its result back
        over `bias`, so `if bias is None` fired for BOTH.

        How much that was worth took measuring rather than reading, and the answer
        is: less than it looks. A bias-free NVFP4 call does NOT reach the linear
        handler at all -- TensorCoreNVFP4Layout.quantize rejects a non-2D tensor, and
        a 2-D F.linear is decomposed by ATen into mm(x, w.t()), so it lands in
        _handle_nvfp4_mm, which has no bias logic. The addmm handler's fallback
        closes over `args` and so already kept the caller's bias, and it already
        checked bias.dim(). So the original code was not reachable-wrong; the
        separation below is defence, not a repair.

        What is worth pinning is the reachable half, and the fact that the conflating
        shape stays out: an unpadded N with a bias, which is what the padding exists
        for, has to keep the fused path.
        """
        if not _nvfp4_fused_gemm_available():
            pytest.skip("no fused NVFP4 GEMM on this hardware")

        import comfy_kitchen as ck
        from comfy_kitchen.backends import hip as hip_backend

        # A logical-width bias reaches the fused kernel everywhere except HIP
        # outside the small iGPU: that kernel indexes the physical padded width and
        # the handler falls back to dequantization for any other bias length.
        fused_takes_logical_bias = not (
            getattr(torch.version, "hip", None) is not None
            and not hip_backend._is_small_igpu()
        )

        torch.manual_seed(0)
        x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        calls = []
        real_mm = ck.scaled_mm_nvfp4

        def spy(*a, **k):
            calls.append(1)
            return real_mm(*a, **k)

        # 1. the reachable unpadded-N case: a bias of out_features, a weight padded
        #    to 32. The bias has to be zero-extended for the kernel and the answer
        #    still has to match the dequantized reference.
        qx = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        if fused_takes_logical_bias:
            w20 = torch.randn(20, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            b20 = torch.randn(20, device="cuda", dtype=torch.bfloat16)
            qw20 = QuantizedTensor.from_float(w20, "TensorCoreNVFP4Layout")
            ck.scaled_mm_nvfp4 = spy
            try:
                out = torch.nn.functional.linear(qx, qw20, b20)
            finally:
                ck.scaled_mm_nvfp4 = real_mm
            assert calls, "an out_features=20 linear lost the fused path"
            expected = torch.nn.functional.linear(qx.dequantize(), qw20.dequantize(), b20)
            assert torch.allclose(out.float(), expected.float(), rtol=0.3, atol=0.3)

        # 2. the linear handler directly, because F.linear cannot reach it. Called
        #    through the dispatch table the same way ATen would, so this covers the
        #    bias-free case that the public path decomposes away.
        from comfy_kitchen.tensor.base import _LAYOUT_DISPATCH_TABLE

        handler = _LAYOUT_DISPATCH_TABLE[torch.ops.aten.linear.default][
            TensorCoreNVFP4Layout
        ]
        w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        qw = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")
        calls.clear()
        ck.scaled_mm_nvfp4 = spy
        try:
            out = handler(qx, (qx, qw, None), {})
        finally:
            ck.scaled_mm_nvfp4 = real_mm
        assert len(calls) == 1, "the bias-free linear handler fell back"
        expected = torch.nn.functional.linear(qx.dequantize(), qw.dequantize())
        assert torch.allclose(out.float(), expected.float(), rtol=0.3, atol=0.3)

        # 3. a non-1-D bias, which only the linear handler can receive: the addmm
        #    handler checks bias.dim() itself, this one has no such check, and
        #    _bias_operand rejects anything but 1-D with ValueError -- which is not
        #    in the except clause, so it would escape instead of falling back.
        #    F.linear accepts a (1, N) bias, so the input is legitimate.
        b2d = torch.randn(1, 64, device="cuda", dtype=torch.bfloat16)
        expected = torch.nn.functional.linear(qx.dequantize(), qw.dequantize(), b2d)
        try:
            out = handler(qx, (qx, qw, b2d), {})
        except ValueError as e:
            pytest.fail(f"a (1, N) bias escaped as {e} instead of falling back")
        assert torch.allclose(out.float(), expected.float(), rtol=0.3, atol=0.3)

    def test_nvfp4_mm_fast_path_is_off_on_cpu(self):
        """The fused NVFP4 GEMM needs CUDA: eager reaches for a CUDA-only dtype.

        quantized_mm_has_fast_path answers True for any device that is not CUDA,
        which is right for FP8 (its fallback is torch._scaled_mm) but wrong here.

        The CUDA half used to assert plain equality with the generic predicate, and
        that was the wrong invariant rather than merely a stale one: the two are now
        allowed to disagree, and only on the architectures where NVFP4 has a kernel
        the generic predicate cannot see.

        ``quantized_mm_has_fast_path`` answers "is there a fast path", and it reaches
        its answer by asking has_wmma() and, failing that, probing
        ``torch._scaled_mm``. On gfx103x both miss: there are no matrix cores, and
        ``torch._scaled_mm`` refuses on ROCm below MI300. But gfx103x DOES have an
        NVFP4 kernel -- a v_dot4_i32_i8 GEMV and tile behind comfy_is_gfx10()
        (nvfp4_gfx10.h) -- so the generic predicate says False there while the NVFP4
        one says True, and deferring would send every NVFP4 matmul to
        dequantize-and-matmul on a part that can run it fused. That is the whole
        reason nvfp4_mm_has_fast_path consults has_valu_gemm() itself.

        So the invariant is the weaker and more useful one: wherever NVFP4 has no
        kernel of its own the two must still agree exactly, and a disagreement is
        only legitimate where has_valu_gemm() is what explains it.
        """
        from comfy_kitchen.backends import hip as hip_backend

        assert nvfp4_mm_has_fast_path(torch.device("cpu")) is False
        assert isinstance(nvfp4_mm_has_fast_path(torch.device("cuda")), bool)

        if not hip_backend.has_valu_gemm():
            assert nvfp4_mm_has_fast_path(torch.device("cuda")) == quantized_mm_has_fast_path(torch.device("cuda"))
        else:
            # gfx103x: a fused NVFP4 kernel exists and torch._scaled_mm does not, so
            # True against False is the intended answer rather than a leak.
            assert nvfp4_mm_has_fast_path(torch.device("cuda")) is True
            assert quantized_mm_has_fast_path(torch.device("cuda")) is False

    def test_nvfp4_addmm_and_linear_respect_the_fast_path_gate(self, monkeypatch):
        """F.linear with a bias decomposes to addmm, so addmm needs the gate too.

        The linear handler checks nvfp4_mm_has_fast_path, but ATen lowers the
        biased 2-D call to addmm before the layout sees it. Without the same gate
        there, a part with no fused GEMM would still attempt the kernel and rely
        on catching its failure -- which torch.compile cannot do.
        """
        from comfy_kitchen.tensor import nvfp4 as nvfp4_module

        monkeypatch.setattr(nvfp4_module, "nvfp4_mm_has_fast_path", lambda device: False)

        x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        w = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        bias = torch.randn(32, device="cuda", dtype=torch.bfloat16)
        qx = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")
        qw = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")

        def unexpected(*args, **kwargs):
            pytest.fail("the fused GEMM ran although the gate said it is unavailable")

        monkeypatch.setattr(comfy_kitchen, "scaled_mm_nvfp4", unexpected)
        expected = torch.nn.functional.linear(qx.dequantize(), qw.dequantize(), bias)
        torch.testing.assert_close(torch.addmm(bias, qx, qw.t()), expected)
        torch.testing.assert_close(torch.nn.functional.linear(qx, qw, bias), expected)

    def test_scaled_mm_pipeline_depth_is_correct(self):
        """The NVFP4 GEMM's fixed two-step K pipeline must compute the matmul.

        At depth one the K-step loop reused a single fragment, so every MMA in the
        tile ran the same 16-element dot product (relative error 2.28 at
        M=8/N=32/K=128). The depth is now fixed at two; this keeps the shape that
        exposes a reuse bug under test.
        """
        if not _nvfp4_fused_gemm_available():
            pytest.skip("no fused NVFP4 GEMM on this hardware")

        import comfy_kitchen as ck

        one = torch.tensor(1.0, device="cuda")
        # K=128 is four K-steps of 16, so a depth that reuses one fragment shows up
        # as that fragment counted four times.
        a = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        w = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        qa, bsa = ck.quantize_nvfp4(a, one)
        qw, bsw = ck.quantize_nvfp4(w, one)
        got = ck.scaled_mm_nvfp4(qa, qw, one, one, bsa, bsw, out_dtype=torch.float32)
        ref = (ck.dequantize_nvfp4(qa, one, bsa, torch.float32)
               @ ck.dequantize_nvfp4(qw, one, bsw, torch.float32).T)
        rel = (got - ref).abs().max().item() / ref.abs().max().item()
        assert rel < 0.01, f"relative error {rel:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestNVFP4ShapeOperationsFallback:
    """Tests verifying NVFP4 shape operations fall back to dequantization."""

    def test_nvfp4_view_falls_back(self):
        """Test that view on NVFP4 tensor dequantizes (no native support)."""
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        # view should trigger dequantize fallback
        result = qt.view(16, 256)

        # Result should be a regular tensor, not QuantizedTensor
        assert not isinstance(result, QuantizedTensor)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (16, 256)

    def test_nvfp4_transpose_is_noop(self):
        """Test that transpose on NVFP4 tensor is a no-op that tracks transposition."""
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        # t() should return a QuantizedTensor with transposed flag
        result = qt.t()

        # Result should still be a QuantizedTensor
        assert isinstance(result, QuantizedTensor)
        assert result.shape == (64, 32)
        assert result._params.transposed is True
        # qdata should be the same (no physical transpose)
        assert result._qdata.data_ptr() == qt._qdata.data_ptr()

    def test_nvfp4_double_transpose_restores_state(self):
        """Test that double transpose restores original state."""
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        result = qt.t().t()

        assert isinstance(result, QuantizedTensor)
        assert result.shape == (32, 64)
        assert result._params.transposed is False

    def test_nvfp4_reshape_falls_back(self):
        """Test that reshape on NVFP4 tensor dequantizes (no native support)."""
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        # reshape should trigger dequantize fallback
        result = qt.reshape(32, 128)

        # Result should be a regular tensor, not QuantizedTensor
        assert not isinstance(result, QuantizedTensor)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (32, 128)

    def test_nvfp4_view_values_correct(self):
        """Test that NVFP4 view fallback produces correct values."""
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        result = qt.view(-1)
        expected = qt.dequantize().view(-1)

        assert torch.equal(result, expected)

    def test_nvfp4_transpose_dequantize_values_correct(self):
        """Test that dequantizing a transposed NVFP4 tensor produces correct values."""
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreNVFP4Layout")

        result = qt.t().dequantize()
        expected = qt.dequantize().t()

        assert torch.equal(result, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestTensorCoreMXFP8Layout:

    def test_quantize_aligned(self):
        x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        qdata, params = TensorCoreMXFP8Layout.quantize(x)

        assert qdata.dtype == torch.float8_e4m3fn
        assert qdata.shape == (128, 256)
        assert params.orig_shape == (128, 256)
        assert params.scale.dtype == torch.float8_e8m0fnu

    def test_quantize_unaligned_pads(self):
        x = torch.randn(129, 130, device="cuda", dtype=torch.bfloat16)
        qdata, params = TensorCoreMXFP8Layout.quantize(x)

        assert qdata.shape == (160, 160)
        assert params.orig_shape == (129, 130)

    def test_dequantize_roundtrip(self):
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 4
        qdata, params = TensorCoreMXFP8Layout.quantize(x)
        dq = TensorCoreMXFP8Layout.dequantize(qdata, params)

        assert dq.dtype == torch.bfloat16
        assert dq.shape == (128, 128)

    def test_get_padded_shape(self):
        assert TensorCoreMXFP8Layout.get_padded_shape((128, 256)) == (128, 256)
        assert TensorCoreMXFP8Layout.get_padded_shape((129, 128)) == (160, 128)
        assert TensorCoreMXFP8Layout.get_padded_shape((100, 100)) == (128, 128)

    def test_get_storage_shape(self):
        assert TensorCoreMXFP8Layout.get_storage_shape((128, 256)) == (128, 256)
        assert TensorCoreMXFP8Layout.get_storage_shape((129, 128)) == (160, 128)

    def test_requires_2d(self):
        x = torch.randn(10, 10, 10, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="2D tensor"):
            TensorCoreMXFP8Layout.quantize(x)

    def test_mxfp8_min_sm_version(self):
        assert TensorCoreMXFP8Layout.MIN_SM_VERSION == (10, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestMXFP8LinearOperations:

    @pytest.mark.skipif(torch.version.hip is None, reason="ROCm MXFP8 fallback")
    def test_rocm_uses_dequantized_matmul(self, monkeypatch):
        assert not TensorCoreMXFP8Layout.supports_fast_matmul()
        x = torch.randn(19, 64, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(32, device="cuda", dtype=x.dtype)
        with comfy_kitchen.use_backend("eager"):
            xq = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")
            wq = QuantizedTensor.from_float(w, "TensorCoreMXFP8Layout")
        xd, wd = xq.dequantize(), wq.dequantize()

        def unexpected_scaled_mm(*args, **kwargs):
            pytest.fail("ROCm attempted a cuBLAS-swizzled MXFP8 matmul")

        monkeypatch.setattr(comfy_kitchen, "scaled_mm_mxfp8", unexpected_scaled_mm)
        assert torch.equal(torch.mm(xq, wq.t()), torch.mm(xd, wd.t()))
        assert torch.equal(torch.addmm(bias, xq, wq.t()), torch.addmm(bias, xd, wd.t()))
        expected = torch.nn.functional.linear(xd, wd, bias)
        assert torch.equal(torch.nn.functional.linear(xq, wq, bias), expected)
        compiled = torch.compile(torch.nn.functional.linear, fullgraph=True)
        torch.testing.assert_close(compiled(xq, wq, bias), expected)

    def test_mxfp8_linear_both_quantized(self):
        if not TensorCoreMXFP8Layout.supports_fast_matmul():
            pytest.skip("MXFP8 matmul not supported on this hardware (requires SM >= 10.0)")

        batch, in_features, out_features = 32, 64, 128
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreMXFP8Layout")

        result = torch.nn.functional.linear(qt_x, qt_w)
        expected = torch.nn.functional.linear(qt_x.dequantize(), qt_w.dequantize())

        assert result.shape == (batch, out_features)
        assert torch.allclose(result, expected, rtol=0.2, atol=0.2)

    def test_mxfp8_linear_with_bias(self):
        if not TensorCoreMXFP8Layout.supports_fast_matmul():
            pytest.skip("MXFP8 matmul not supported on this hardware")

        batch, in_features, out_features = 16, 32, 64
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(out_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreMXFP8Layout")

        result = torch.nn.functional.linear(qt_x, qt_w, b)
        expected = torch.nn.functional.linear(qt_x.dequantize(), qt_w.dequantize(), b)

        assert result.shape == (batch, out_features)
        assert torch.allclose(result, expected, rtol=0.2, atol=0.2)

    def test_mxfp8_linear_padded_input(self):
        if not TensorCoreMXFP8Layout.supports_fast_matmul():
            pytest.skip("MXFP8 matmul not supported on this hardware")

        batch, in_features, out_features = 49, 65, 97
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreMXFP8Layout")

        assert qt_x.is_padded
        assert qt_w.is_padded

        result = torch.nn.functional.linear(qt_x, qt_w)

        assert result.shape == (batch, out_features)

    def test_mxfp8_linear_weight_only_quantized(self):
        batch, in_features, out_features = 16, 32, 64
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_w = QuantizedTensor.from_float(w, "TensorCoreMXFP8Layout")

        result = torch.nn.functional.linear(x, qt_w)
        expected = torch.nn.functional.linear(x, qt_w.dequantize())

        assert result.shape == (batch, out_features)
        assert torch.equal(result, expected)

    def test_mxfp8_mm_fallback(self):
        m, k, n = 32, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreMXFP8Layout")
        qt_b = QuantizedTensor.from_float(b, "TensorCoreMXFP8Layout")

        result = torch.mm(qt_a, qt_b)
        expected = torch.mm(qt_a.dequantize(), qt_b.dequantize())

        assert result.shape == expected.shape
        assert torch.equal(result, expected)

    def test_mxfp8_mm_with_transposed_b(self):
        if not TensorCoreMXFP8Layout.supports_fast_matmul():
            pytest.skip("MXFP8 matmul not supported on this hardware (requires SM >= 10.0)")

        m, k, n = 32, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreMXFP8Layout")
        qt_b = QuantizedTensor.from_float(b, "TensorCoreMXFP8Layout")

        result = torch.mm(qt_a, qt_b.t())
        expected = torch.mm(qt_a.dequantize(), qt_b.dequantize().t())

        assert result.shape == expected.shape
        assert torch.allclose(result, expected, rtol=0.2, atol=0.2)

    def test_mxfp8_linear_output_dtype(self):
        if not TensorCoreMXFP8Layout.supports_fast_matmul():
            pytest.skip("MXFP8 matmul not supported on this hardware")

        batch, in_features, out_features = 16, 32, 64
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreMXFP8Layout")

        result = torch.nn.functional.linear(qt_x, qt_w)

        assert result.dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestMXFP8ShapeOperationsFallback:

    def test_mxfp8_view_falls_back(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")

        result = qt.view(16, 256)

        assert not isinstance(result, QuantizedTensor)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (16, 256)

    def test_mxfp8_transpose_is_noop(self):
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")

        result = qt.t()

        assert isinstance(result, QuantizedTensor)
        assert result.shape == (64, 32)
        assert result._params.transposed is True
        assert result._qdata.data_ptr() == qt._qdata.data_ptr()

    def test_mxfp8_double_transpose_restores_state(self):
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")

        result = qt.t().t()

        assert isinstance(result, QuantizedTensor)
        assert result.shape == (32, 64)
        assert result._params.transposed is False

    def test_mxfp8_reshape_falls_back(self):
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")

        result = qt.reshape(32, 128)

        assert not isinstance(result, QuantizedTensor)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (32, 128)

    def test_mxfp8_transpose_dequantize_values_correct(self):
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")

        result = qt.t().dequantize()
        expected = qt.dequantize().t()

        assert torch.equal(result, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestTensorWiseINT8Layout:
    """Tests for TensorWiseINT8Layout."""

    def test_quantize_weight(self):
        x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        qdata, params = TensorWiseINT8Layout.quantize(x, is_weight=True)

        assert qdata.dtype == torch.int8
        assert qdata.shape == x.shape
        assert params.scale.dim() == 0 or params.scale.numel() == 1
        assert params.is_weight is True

    def test_quantize_activation(self):
        x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        qdata, params = TensorWiseINT8Layout.quantize(x, is_weight=False)

        assert qdata.dtype == torch.int8
        assert qdata.shape == x.shape
        assert params.scale.shape == (128, 1)
        assert params.is_weight is False

    def test_dequantize_roundtrip(self):
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 10
        qdata, params = TensorWiseINT8Layout.quantize(x)
        dq = TensorWiseINT8Layout.dequantize(qdata, params)

        assert dq.dtype == torch.bfloat16
        assert dq.shape == x.shape
        # INT8 has limited precision, so use loose tolerance
        assert torch.allclose(dq, x, rtol=0.2, atol=0.2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestINT8LinearOperations:
    """Tests for INT8 linear operations using QuantizedTensor."""

    def test_int8_linear_weight_quantized(self):
        import comfy_kitchen as ck

        batch, in_features, out_features = 32, 64, 128
        x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(out_features, in_features, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(out_features, device="cuda", dtype=torch.bfloat16)

        qt_w = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")

        result = torch.nn.functional.linear(x, qt_w, bias)

        # Reference: the same quantized weight through the eager backend.
        with ck.registry.use_backend("eager"):
            expected = torch.nn.functional.linear(x, qt_w, bias)

        assert result.shape == expected.shape
        # Not the same arithmetic: eager dequantizes and multiplies in floating
        # point, a fused backend accumulates INT32 exactly and scales once. On an
        # element where the sum nearly cancels they differ by far more than a
        # relative tolerance allows, so both are checked against the exact product
        # of the dequantized operands, which is what each one approximates.
        truth = x.float() @ qt_w.dequantize().float().t() + bias.float()
        limit = 0.05 * truth.abs().max()
        for name, got in (("fused", result), ("eager", expected)):
            assert (got.float() - truth).abs().max() < limit, name

    def test_int8_mm(self):
        import comfy_kitchen as ck

        m, k, n = 64, 128, 256
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) # (out, in)

        qt_b = QuantizedTensor.from_float(b, "TensorWiseINT8Layout")

        # mm(a, b.t())
        result = torch.mm(a, qt_b.t())
        with ck.registry.use_backend("eager"):
            expected = torch.mm(a, qt_b.t())

        assert result.shape == expected.shape
        # See test_int8_linear_weight_quantized on why this is not an allclose.
        truth = a.float() @ qt_b.dequantize().float().t()
        limit = 0.05 * truth.abs().max()
        for name, got in (("fused", result), ("eager", expected)):
            assert (got.float() - truth).abs().max() < limit, name
