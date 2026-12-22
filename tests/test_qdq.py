import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.float_utils import (
    F4_E2M1_MAX,
    F8_E4M3_MAX,
    fp4_x2_to_f32,
    from_blocked,
    swap_nibbles,
    to_blocked,
)

from .conftest import (
    ConstraintAwareTestInputs,
    assert_values_close,
    get_capable_backends,
    get_supported_devices,
    requires_hip_backend,
)

# =============================================================================
# FP8 Quantization Tests
# =============================================================================


class TestQuantizePerTensorFP8:
    """FP8 quantization tests parametrized by constraints."""

    @pytest.fixture
    def capable_backends(self, device):
        """Get backends capable of running on current device."""
        backends = get_capable_backends("quantize_per_tensor_fp8", device)
        if not backends:
            pytest.skip(f"No backend supports quantize_per_tensor_fp8 on {device}")
        return backends

    @pytest.mark.parametrize("m,k", [
        (1000, 1000),
        (1024, 2048),
        (2048, 4096),
    ])
    def test_quantize_fp8_all_backends(self, capable_backends, device, seed, m, k):
        """Test FP8 quantization across all capable backends."""
        for backend_name in capable_backends:
            inputs = ConstraintAwareTestInputs("quantize_per_tensor_fp8", backend_name, device)
            x = inputs.tensor("x", shape=(m, k))
            scale = inputs.scalar("scale", 1.0)

            with ck.use_backend(backend_name):
                result = ck.quantize_per_tensor_fp8(x, scale)

            assert result.shape == x.shape
            assert result.dtype == torch.float8_e4m3fn
            assert result.device == x.device

    @pytest.mark.parametrize("m,k", [(512, 512)])
    def test_quantize_fp8_cross_backend_consistency(self, capable_backends, device, seed, m, k):
        """Test that all backends produce consistent results."""
        if len(capable_backends) < 2:
            pytest.skip("Need at least 2 backends for cross-validation")

        inputs = ConstraintAwareTestInputs("quantize_per_tensor_fp8", capable_backends[0], device)
        x = inputs.tensor("x", shape=(m, k))
        scale = inputs.scalar("scale", 1.0)

        results = {}
        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                results[backend_name] = ck.quantize_per_tensor_fp8(x, scale)

        # Compare all results against first
        ref_backend = capable_backends[0]
        ref_result = results[ref_backend]

        for backend_name, result in results.items():
            if backend_name != ref_backend:
                assert torch.allclose(
                    ref_result.to(torch.float32),
                    result.to(torch.float32),
                    rtol=1e-4, atol=1e-4
                ), f"{backend_name} differs from {ref_backend}"

    def test_quantize_fp8_cpu_fallback(self, seed):
        """Test that eager backend handles CPU tensors."""
        if "cpu" not in get_supported_devices("quantize_per_tensor_fp8"):
            pytest.skip("No backend supports CPU for quantize_per_tensor_fp8")

        cpu_backends = get_capable_backends("quantize_per_tensor_fp8", "cpu")
        assert "eager" in cpu_backends, "Eager should support CPU"

        x = torch.randn(100, 100, dtype=torch.float32, device="cpu")
        scale = torch.tensor([1.0], dtype=torch.float32, device="cpu")

        with ck.use_backend("eager"):
            result = ck.quantize_per_tensor_fp8(x, scale)

        assert result.device.type == "cpu"
        assert result.dtype == torch.float8_e4m3fn


def _with_hip(backends: list[str], func_name: str) -> list[str]:
    """get_capable_backends does not enumerate hip; these tests exist for its
    vectorized/scalar split, so add it explicitly when it is present."""
    hip_info = ck.list_backends().get("hip", {})
    if hip_info.get("available") and func_name in hip_info.get("capabilities", []):
        backends = [*backends, "hip"]
    return backends


class TestQuantizeFP8MisalignedView:
    """A vectorized fast path gates on base-pointer alignment, so a storage-offset
    view exercises the scalar fallback and the gate itself."""

    @pytest.fixture
    def capable_backends(self, device):
        backends = _with_hip(get_capable_backends("quantize_per_tensor_fp8", device),
                             "quantize_per_tensor_fp8")
        if not backends:
            pytest.skip(f"No backend supports quantize_per_tensor_fp8 on {device}")
        return backends

    @pytest.mark.parametrize("out_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    def test_quantize_fp8_misaligned_view(self, capable_backends, device, seed, out_dtype):
        base = torch.randn(1 << 20, device=device, dtype=torch.float16)
        scale = torch.tensor([1.0], device=device)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                out_view = ck.quantize_per_tensor_fp8(base[1:], scale, out_dtype)
                out_contig = ck.quantize_per_tensor_fp8(base[1:].clone(), scale, out_dtype)

            assert torch.equal(out_view.view(torch.uint8), out_contig.view(torch.uint8))


class TestDequantizePerTensorFP8:
    """FP8 dequantization tests."""

    @pytest.fixture
    def capable_backends(self, device):
        backends = _with_hip(
            get_capable_backends("dequantize_per_tensor_fp8", device),
            "dequantize_per_tensor_fp8",
        )
        if not backends:
            pytest.skip(f"No backend supports dequantize_per_tensor_fp8 on {device}")
        return backends

    @pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
    def test_dequantize_fp8_misaligned_view(self, capable_backends, device, seed, fp8_dtype):
        """Counterpart of TestQuantizeFP8MisalignedView for the dequant kernel."""
        x = torch.randn(1 << 20, device=device, dtype=torch.float16)
        scale = torch.tensor([1.0], device=device)
        with ck.use_backend("eager"):
            x_fp8 = ck.quantize_per_tensor_fp8(x, scale, fp8_dtype)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                dq_view = ck.dequantize_per_tensor_fp8(x_fp8[1:], scale, output_type=torch.float16)
                dq_contig = ck.dequantize_per_tensor_fp8(
                    x_fp8[1:].clone(), scale, output_type=torch.float16
                )

            assert torch.equal(dq_view.view(torch.uint16), dq_contig.view(torch.uint16))

    @pytest.mark.parametrize("m,k", [(1024, 2048)])
    @pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16])
    def test_dequantize_fp8_all_backends(
        self, capable_backends, device, seed, m, k, output_dtype
    ):
        """Test FP8 dequantization across all capable backends."""
        # First quantize using eager
        x_fp16 = torch.randn(m, k, device=device, dtype=torch.float16)
        scale = torch.tensor([1.0], device=device)

        with ck.use_backend("eager"):
            x_fp8 = ck.quantize_per_tensor_fp8(x_fp16, scale)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                result = ck.dequantize_per_tensor_fp8(x_fp8, scale, output_type=output_dtype)

            assert result.shape == x_fp8.shape
            assert result.dtype == output_dtype
            assert result.device == x_fp8.device


# =============================================================================
# NVFP4 Quantization Tests
# =============================================================================


class TestQuantizeNVFP4:
    """NVFP4 quantization tests."""

    @pytest.fixture
    def capable_backends(self, device):
        backends = get_capable_backends("quantize_nvfp4", device)
        if not backends:
            pytest.skip(f"No backend supports quantize_nvfp4 on {device}")
        return backends

    @pytest.mark.parametrize("m,k", [
        (1024, 2048),
        (512, 1024),
        (129, 128),   # Edge case: odd rows requiring padding
        (33, 65),     # Edge case: both dimensions odd
    ])
    def test_quantize_nvfp4_all_backends(self, capable_backends, device, seed, m, k):
        """Test NVFP4 quantization across all capable backends with accuracy testing."""
        if "eager" not in capable_backends:
            pytest.skip("Need eager backend as reference")

        # Create test input
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 4
        scale = torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)
        scale = scale.to(torch.float32)
        needs_padding = (m % 16 != 0) or (k % 16 != 0)

        with ck.use_backend("eager"):
            ref_qx, ref_sx = ck.quantize_nvfp4(x, scale, pad_16x=needs_padding)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                qx, sx = ck.quantize_nvfp4(x, scale, pad_16x=needs_padding)

                # Check basic properties
                assert qx.dtype == torch.uint8
                assert sx.dtype == torch.float8_e4m3fn

                assert_values_close(
                    sx.to(torch.float32),
                    ref_sx.to(torch.float32),
                    rtol=1e-5,
                    atol=1e-3,
                    name=f"scales ({backend_name} vs eager)"
                )

                qx_f32 = fp4_x2_to_f32(qx)
                ref_qx_f32 = fp4_x2_to_f32(ref_qx)
                assert_values_close(
                    qx_f32,
                    ref_qx_f32,
                    rtol=1e-2,
                    atol=2.0,
                    name=f"quantized data ({backend_name} vs eager)"
                )

    def test_quantize_nvfp4_cpu_fallback(self, seed):
        """Test that eager backend handles CPU tensors for NVFP4."""
        if "cpu" not in get_supported_devices("quantize_nvfp4"):
            pytest.skip("No backend supports CPU for quantize_nvfp4")

        x = torch.randn(64, 128, dtype=torch.bfloat16, device="cpu") * 4
        scale = torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)
        scale = scale.to(torch.float32)

        with ck.use_backend("eager"):
            qx, sx = ck.quantize_nvfp4(x, scale)

        assert qx.device.type == "cpu"
        assert sx.device.type == "cpu"


def _reference_dequantize_nvfp4(
    qx, scale, sx, output_dtype, hi_first=True, *, compute_dtype=torch.float32
):
    rows, packed_cols = qx.shape
    blocks_per_row = packed_cols // 8
    block_scales = from_blocked(sx, rows, blocks_per_row).to(compute_dtype)
    decode_scales = block_scales * scale.to(compute_dtype)
    values = fp4_x2_to_f32(qx, hi_first=hi_first).to(compute_dtype)
    scaled = values.reshape(rows, blocks_per_row, 16) * decode_scales.unsqueeze(-1)
    return scaled.reshape(rows, packed_cols * 2).to(output_dtype)


class TestDequantizeNVFP4:
    """NVFP4 dequantization tests."""

    @pytest.fixture
    def capable_backends(self, device):
        backends = get_capable_backends("dequantize_nvfp4", device)
        if not backends:
            pytest.skip(f"No backend supports dequantize_nvfp4 on {device}")
        return backends

    @pytest.mark.parametrize("m,k", [
        (1024, 2048),
        (512, 4096),
        (129, 128),  # Edge case with padding
    ])
    @pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16])
    def test_dequantize_nvfp4_all_backends(
        self, capable_backends, device, seed, m, k, output_dtype
    ):
        """Test NVFP4 dequantization across all capable backends with accuracy testing."""
        if "eager" not in capable_backends:
            pytest.skip("Need eager backend to quantize the test input")

        x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 4
        scale = torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)
        scale = scale.to(torch.float32)
        needs_padding = (m % 16 != 0) or (k % 16 != 0)

        # Quantize with eager
        with ck.use_backend("eager"):
            qx, sx = ck.quantize_nvfp4(x, scale, pad_16x=needs_padding)

        for backend_name in capable_backends:
            # Eager multiplies in the output dtype. The kernels scale in FP32 before narrowing.
            compute_dtype = output_dtype if backend_name == "eager" else torch.float32
            ref_result = _reference_dequantize_nvfp4(
                qx, scale, sx, output_dtype, compute_dtype=compute_dtype
            )[:m, :k]
            with ck.use_backend(backend_name):
                result = ck.dequantize_nvfp4(qx, scale, sx, output_type=output_dtype)
                result = result[:m, :k]  # Unpad if needed

            assert result.shape == (m, k)
            assert result.dtype == output_dtype
            assert result.device == x.device

            assert_values_close(
                result,
                ref_result,
                rtol=1e-3,
                atol=1e-2,
                max_mismatch_ratio=0.05,
                name=f"dequantized output ({backend_name} vs reference)"
            )


# =============================================================================
# NVFP4 Nibble Packing Order Tests
# =============================================================================


class TestNVFP4HiFirst:
    """Tests for the hi_first nibble packing order switch."""

    @pytest.fixture
    def capable_backends(self, device):
        backends = get_capable_backends("quantize_nvfp4", device)
        if not backends:
            pytest.skip(f"No backend supports quantize_nvfp4 on {device}")
        return backends

    def test_hi_first_default_matches_legacy(self, capable_backends, device, seed):
        """Verify hi_first=True (default) produces the same output as the original code."""
        x = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 4
        scale = (torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)).to(torch.float32)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                qx_default, sx_default = ck.quantize_nvfp4(x, scale)
                qx_explicit, sx_explicit = ck.quantize_nvfp4(x, scale, hi_first=True)

            assert torch.equal(qx_default, qx_explicit), f"{backend_name}: default != hi_first=True"
            assert torch.equal(
                sx_default.view(torch.uint8), sx_explicit.view(torch.uint8)
            ), f"{backend_name}: scales differ"

    def test_hi_first_false_swaps_nibbles(self, capable_backends, device, seed):
        """hi_first=False should produce nibble-swapped packed bytes vs hi_first=True."""
        x = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 4
        scale = (torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)).to(torch.float32)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                qx_hi, sx_hi = ck.quantize_nvfp4(x, scale, hi_first=True)
                qx_lo, sx_lo = ck.quantize_nvfp4(x, scale, hi_first=False)

            # Scales are independent of packing order
            assert torch.equal(
                sx_hi.view(torch.uint8), sx_lo.view(torch.uint8)
            ), f"{backend_name}: scales should be identical"

            # Packed bytes should be nibble-swapped versions of each other
            assert torch.equal(
                swap_nibbles(qx_hi), qx_lo
            ), f"{backend_name}: hi_first=False should be nibble-swapped hi_first=True"

    def test_roundtrip_hi_first_true(self, capable_backends, device, seed):
        """Quantize then dequantize with hi_first=True recovers original values."""
        x = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 4
        scale = (torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)).to(torch.float32)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                qx, sx = ck.quantize_nvfp4(x, scale, hi_first=True)
                out = ck.dequantize_nvfp4(qx, scale, sx, output_type=torch.bfloat16, hi_first=True)

            assert_values_close(
                out.float(), x.float(), rtol=0.5, atol=2.0,
                name=f"roundtrip hi_first=True ({backend_name})"
            )

    def test_roundtrip_hi_first_false(self, capable_backends, device, seed):
        """Quantize then dequantize with hi_first=False recovers original values."""
        x = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 4
        scale = (torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)).to(torch.float32)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                qx, sx = ck.quantize_nvfp4(x, scale, hi_first=False)
                out = ck.dequantize_nvfp4(qx, scale, sx, output_type=torch.bfloat16, hi_first=False)

            assert_values_close(
                out.float(), x.float(), rtol=0.5, atol=2.0,
                name=f"roundtrip hi_first=False ({backend_name})"
            )

    def test_mismatched_hi_first_produces_wrong_result(self, capable_backends, device, seed):
        """Using different hi_first for quant vs dequant should produce incorrect output."""
        x = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 4
        scale = (torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)).to(torch.float32)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                qx, sx = ck.quantize_nvfp4(x, scale, hi_first=True)
                out_correct = ck.dequantize_nvfp4(qx, scale, sx, output_type=torch.bfloat16, hi_first=True)
                out_wrong = ck.dequantize_nvfp4(qx, scale, sx, output_type=torch.bfloat16, hi_first=False)

            # The wrong packing order should give a meaningfully different result
            assert not torch.allclose(
                out_correct.float(), out_wrong.float(), rtol=1e-2, atol=1e-2
            ), f"{backend_name}: mismatched hi_first should produce different output"

    def test_cross_backend_consistency_hi_first_false(self, capable_backends, device, seed):
        """All backends should agree when hi_first=False.

        We test dequant-only (same packed input, different dequant backends)
        to isolate the hi_first logic from pre-existing block-scale
        quantization differences between eager and GPU backends.
        """
        if len(capable_backends) < 2:
            pytest.skip("Need at least 2 backends for cross-validation")

        x = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 4
        scale = (torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)).to(torch.float32)

        with ck.use_backend(capable_backends[0]):
            qx, sx = ck.quantize_nvfp4(x, scale, hi_first=False)

        results = {}
        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                out = ck.dequantize_nvfp4(qx, scale, sx, output_type=torch.bfloat16, hi_first=False)
                results[backend_name] = out

        ref_name = capable_backends[0]
        ref = results[ref_name]
        for name, result in results.items():
            if name != ref_name:
                assert_values_close(
                    result.float(), ref.float(), rtol=1e-3, atol=1e-2,
                    name=f"hi_first=False cross-backend ({name} vs {ref_name})"
                )


# =============================================================================
# MXFP8 Quantization Tests
# =============================================================================


class TestQuantizeMXFP8:
    """MXFP8 quantization tests."""

    @pytest.fixture
    def capable_backends(self, device):
        backends = get_capable_backends("quantize_mxfp8", device)
        if not backends:
            pytest.skip(f"No backend supports quantize_mxfp8 on {device}")
        return backends

    @pytest.mark.parametrize("m,k", [
        (1024, 2048),
        (512, 1024),
        (128, 256),
        (65, 96),  # Edge case: odd rows requiring padding
    ])
    def test_quantize_mxfp8_all_backends(self, capable_backends, device, seed, m, k):
        """Test MXFP8 quantization across all capable backends."""
        if "eager" not in capable_backends:
            pytest.skip("Need eager backend as reference")

        # Create test input
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 10
        needs_padding = (m % 32 != 0) or (k % 32 != 0)

        with ck.use_backend("eager"):
            ref_qx, ref_sx = ck.quantize_mxfp8(x, pad_32x=needs_padding)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                qx, sx = ck.quantize_mxfp8(x, pad_32x=needs_padding)

                # Check basic properties
                assert qx.dtype == torch.float8_e4m3fn, f"{backend_name}: expected float8_e4m3fn, got {qx.dtype}"
                assert sx.dtype == torch.float8_e8m0fnu, f"{backend_name}: expected float8_e8m0fnu, got {sx.dtype}"
                assert qx.shape == ref_qx.shape, f"{backend_name}: qx shape mismatch"
                assert sx.shape == ref_sx.shape, f"{backend_name}: sx shape mismatch"

                # Compare scales (E8M0 should match exactly or be very close)
                assert_values_close(
                    sx.view(torch.uint8).to(torch.float32),
                    ref_sx.view(torch.uint8).to(torch.float32),
                    rtol=0.0,
                    atol=1.0,  # Allow 1 ULP difference in exponent
                    name=f"scales ({backend_name} vs eager)"
                )

                # Compare quantized data
                assert_values_close(
                    qx.to(torch.float32),
                    ref_qx.to(torch.float32),
                    rtol=1e-3,
                    atol=1e-3,
                    name=f"quantized data ({backend_name} vs eager)"
                )


class TestDequantizeMXFP8:
    """CUDA MXFP8 dequantization tests."""

    @pytest.mark.cuda
    @pytest.mark.parametrize("output_type", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("m,k", [(128, 64), (129, 128)])
    def test_dequantize_mxfp8_cuda_matches_eager(self, device, seed, m, k, output_type):
        from comfy_kitchen.backends import cuda as cuda_backend

        if not cuda_backend._EXT_AVAILABLE:
            pytest.skip("CUDA extension is not built")

        x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        needs_padding = (m % 32 != 0) or (k % 32 != 0)
        with ck.use_backend("eager"):
            qx, scales = ck.quantize_mxfp8(x, pad_32x=needs_padding)
            expected = ck.dequantize_mxfp8(qx, scales, output_type=output_type)

        with ck.use_backend("cuda"):
            actual = ck.dequantize_mxfp8(qx, scales, output_type=output_type)

        assert_values_close(
            actual.float(),
            expected.float(),
            rtol=0.0,
            atol=0.0,
            name="CUDA MXFP8 dequantization",
        )


class TestScaledMMNVFP4:
    """NVFP4 matrix multiplication tests."""

    @pytest.fixture
    def capable_backends(self, device):
        # Exclude eager from scaled_mm tests - it uses torch._scaled_mm which
        # has different matrix semantics than the cuBLAS-based implementations
        backends = get_capable_backends("scaled_mm_nvfp4", device)
        backends = [b for b in backends if b != "eager"]
        if not backends:
            pytest.skip(f"No optimized backend supports scaled_mm_nvfp4 on {device}")
        return backends

    @torch.no_grad()
    @pytest.mark.parametrize("m,k,n", [
        (1024, 2048, 4096),
        (512, 1024, 2048),
    ])
    def test_scaled_mm_nvfp4_all_backends(
        self, capable_backends, device, seed, m, k, n
    ):
        """Test NVFP4 matmul across all capable backends."""
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16).contiguous()
        w = torch.randn(n, k, device=device, dtype=torch.bfloat16).contiguous()
        bias = torch.randn(n, device=device, dtype=torch.bfloat16).contiguous()

        x_absmax = torch.max(torch.abs(x)).float()
        w_absmax = torch.max(torch.abs(w)).float()

        lp_max = 448.0 * 6.0
        tensor_scale_x = x_absmax / lp_max
        tensor_scale_w = w_absmax / lp_max

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                qx, sx = ck.quantize_nvfp4(x, tensor_scale_x)
                qw, sw = ck.quantize_nvfp4(w, tensor_scale_w)

            with ck.use_backend("eager"):
                _x, _s = ck.quantize_nvfp4(x, tensor_scale_x)
                x_fake = ck.dequantize_nvfp4(_x, tensor_scale_x, _s, output_type=x.dtype)
                _w, _s = ck.quantize_nvfp4(w, tensor_scale_w)
                w_fake = ck.dequantize_nvfp4(_w, tensor_scale_w, _s, output_type=w.dtype)
            out_hp = torch.nn.functional.linear(x, w, bias=bias)
            out_fake = torch.nn.functional.linear(x_fake, w_fake, bias=bias)

            with ck.use_backend(backend_name):
                out = ck.scaled_mm_nvfp4(
                    qx, qw,
                    tensor_scale_x, tensor_scale_w,
                    sx, sw,
                    bias,
                    out_dtype=x.dtype,
                )

            delta_hp = torch.abs(out - out_hp).mean()
            delta_hp_fake = torch.abs(out_fake - out_hp).mean()
            assert delta_hp < delta_hp_fake + 1e-1, f"Backend {backend_name} failed"


# =============================================================================
# INT8 Quantization Tests
# =============================================================================


class TestQuantizeINT8:
    """INT8 quantization tests."""

    @pytest.fixture
    def capable_backends_tensorwise(self, device):
        backends = get_capable_backends("quantize_int8_tensorwise", device)
        if not backends:
            pytest.skip(f"No backend supports quantize_int8_tensorwise on {device}")
        return backends

    @pytest.fixture
    def capable_backends_rowwise(self, device):
        backends = get_capable_backends("quantize_int8_rowwise", device)
        if not backends:
            pytest.skip(f"No backend supports quantize_int8_rowwise on {device}")
        return backends

    @pytest.mark.parametrize("m,k", [
        (1024, 2048),
        (512, 1024),
    ])
    def test_quantize_int8_tensorwise_all_backends(self, capable_backends_tensorwise, device, seed, m, k):
        """Test INT8 tensorwise quantization across all capable backends."""
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 10

        if "eager" not in capable_backends_tensorwise:
            pytest.skip("Need eager backend as reference")

        with ck.use_backend("eager"):
            ref_qx, ref_sx = ck.quantize_int8_tensorwise(x)

        for backend_name in capable_backends_tensorwise:
            with ck.use_backend(backend_name):
                qx, sx = ck.quantize_int8_tensorwise(x)

                assert qx.dtype == torch.int8
                assert sx.dtype == torch.float32
                assert qx.shape == ref_qx.shape
                assert sx.shape == ref_sx.shape

                # Allow small differences in quantization
                assert_values_close(
                    qx.to(torch.float32),
                    ref_qx.to(torch.float32),
                    rtol=0.0,
                    atol=1.0,
                    max_mismatch_ratio=0.01,
                    name=f"quantized data ({backend_name} vs eager)"
                )

                assert_values_close(
                    sx,
                    ref_sx,
                    rtol=1e-5,
                    atol=1e-5,
                    name=f"scales ({backend_name} vs eager)"
                )

    @pytest.mark.parametrize("m,k", [
        (1024, 2048),
        (512, 1024),
    ])
    def test_quantize_int8_rowwise_all_backends(self, capable_backends_rowwise, device, seed, m, k):
        """Test INT8 rowwise quantization across all capable backends."""
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 10

        if "eager" not in capable_backends_rowwise:
            pytest.skip("Need eager backend as reference")

        with ck.use_backend("eager"):
            ref_qx, ref_sx = ck.quantize_int8_rowwise(x)

        for backend_name in capable_backends_rowwise:
            with ck.use_backend(backend_name):
                qx, sx = ck.quantize_int8_rowwise(x)

                assert qx.dtype == torch.int8
                assert sx.dtype == torch.float32
                assert qx.shape == ref_qx.shape
                assert sx.shape == ref_sx.shape

                assert_values_close(
                    qx.to(torch.float32),
                    ref_qx.to(torch.float32),
                    rtol=0.0,
                    atol=1.0,
                    max_mismatch_ratio=0.01,
                    name=f"quantized data ({backend_name} vs eager)"
                )

                assert_values_close(
                    sx,
                    ref_sx,
                    rtol=1e-5,
                    atol=1e-5,
                    name=f"scales ({backend_name} vs eager)"
                )


class TestDequantizeINT8:
    """INT8 dequantization tests."""

    @pytest.fixture
    def capable_backends(self, device):
        backends = get_capable_backends("dequantize_int8_simple", device)
        if not backends:
            pytest.skip(f"No backend supports dequantize_int8_simple on {device}")
        return backends

    @pytest.mark.parametrize("m,k", [
        (1024, 2048),
    ])
    def test_dequantize_int8_all_backends(self, capable_backends, device, seed, m, k):
        """Test INT8 dequantization across all capable backends."""
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 10

        # We need a reference implementation to get qx and sx
        with ck.use_backend("eager"):
            qx, sx = ck.quantize_int8_tensorwise(x)
            ref_out = ck.dequantize_int8_simple(qx, sx)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                out = ck.dequantize_int8_simple(qx, sx)

                assert out.dtype == ref_out.dtype
                assert out.shape == ref_out.shape

                assert_values_close(
                    out,
                    ref_out,
                    rtol=1e-5,
                    atol=1e-5,
                    name=f"dequantized data ({backend_name} vs eager)"
                )

class TestINT8Linear:
    """INT8 linear matmul tests."""

    @pytest.fixture
    def capable_backends(self, device):
        backends = get_capable_backends("int8_linear", device)
        if not backends:
            pytest.skip(f"No backend supports int8_linear on {device}")
        return backends

    @torch.no_grad()
    @pytest.mark.parametrize("m,k,n", [
        (1024, 2048, 4096),
        (512, 1024, 2048),
    ])
    def test_int8_linear_all_backends(self, capable_backends, device, seed, m, k, n):
        """Test INT8 matmul across all capable backends."""
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16).contiguous()
        w = torch.randn(n, k, device=device, dtype=torch.bfloat16).contiguous()
        bias = torch.randn(n, device=device, dtype=torch.bfloat16).contiguous()

        with ck.use_backend("eager"):
            x_int8, x_scale = ck.quantize_int8_rowwise(x)
            w_int8, w_scale = ck.quantize_int8_tensorwise(w)

            x_fake = ck.dequantize_int8_simple(x_int8, x_scale)
            w_fake = ck.dequantize_int8_simple(w_int8, w_scale)
            out_hp = torch.nn.functional.linear(x, w, bias=bias)
            out_fake = torch.nn.functional.linear(x_fake.to(x.dtype), w_fake.to(w.dtype), bias=bias)

        for backend_name in capable_backends:
            with ck.use_backend(backend_name):
                out = ck.int8_linear(
                    x, w_int8,
                    w_scale,
                    bias,
                    out_dtype=x.dtype,
                )

            delta_hp = torch.abs(out - out_hp).mean()
            delta_hp_fake = torch.abs(out_fake - out_hp).mean()
            assert delta_hp < delta_hp_fake + 1e-1, f"Backend {backend_name} failed"


@requires_hip_backend
class TestDequantizeNVFP4HIP:
    """HIP decodes NVFP4 with the CUDA backend's arithmetic: e2m1 * (fp32(block_scale) * global_scale)."""

    @pytest.mark.parametrize("m,k", [(512, 4096), (3840, 15360), (129, 128)])
    @pytest.mark.parametrize("output_dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("hi_first", [True, False])
    def test_matches_reference_bitwise(self, seed, m, k, output_dtype, hi_first):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 4
        scale = (torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)).to(torch.float32)
        needs_padding = (m % 16 != 0) or (k % 16 != 0)
        with ck.use_backend("eager"):
            qx, sx = ck.quantize_nvfp4(x, scale, pad_16x=needs_padding, hi_first=hi_first)
        with ck.use_backend("hip"):
            result = ck.dequantize_nvfp4(qx, scale, sx, output_type=output_dtype, hi_first=hi_first)
        expected = _reference_dequantize_nvfp4(qx, scale, sx, output_dtype, hi_first)
        assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))

    @pytest.mark.parametrize("output_dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_preserves_signed_zero(self, output_dtype):
        qx = torch.full((16, 8), 0x28, device="cuda", dtype=torch.uint8)  # +1 and -0
        scale = torch.tensor(1.0, device="cuda")
        for block_scale in (0.0, -0.0, 1.0):
            sx = torch.full((128, 4), block_scale, device="cuda").to(torch.float8_e4m3fn)
            with ck.use_backend("hip"):
                result = ck.dequantize_nvfp4(qx, scale, sx, output_type=output_dtype)
            expected = _reference_dequantize_nvfp4(qx, scale, sx, output_dtype)
            assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))

    @pytest.mark.parametrize("global_scale,block_scale", [(2.0**-127, 4.0), (2.0**-125, 0.25)])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_flushes_subnormal_scales_with_sign(self, global_scale, block_scale, dtype):
        # A subnormal input or intermediate scale must stay zero even when the
        # next multiplication by 4 or 6 would otherwise produce a normal fp32.
        qx = torch.full((16, 8), 0x7f, device="cuda", dtype=torch.uint8)  # +6, -6
        scale = torch.tensor(global_scale, device="cuda", dtype=torch.float32)
        sx = torch.full((128, 4), block_scale, device="cuda").to(torch.float8_e4m3fn)
        with ck.use_backend("hip"):
            out = ck.dequantize_nvfp4(qx, scale, sx, output_type=dtype, hi_first=True)
        assert torch.all(out == 0)
        assert not torch.any(out[:, ::2].signbit())
        assert torch.all(out[:, 1::2].signbit())

    def test_every_byte_value_unaligned_view(self):
        # All 256 packed bytes, starting at an odd byte offset of the allocation.
        qx = torch.arange(257, device="cuda", dtype=torch.uint8)[1:].reshape(16, 16)
        scale = torch.tensor(0.5, device="cuda")
        with ck.use_backend("eager"):
            _, sx = ck.quantize_nvfp4(torch.ones(16, 32, device="cuda", dtype=torch.bfloat16), scale)
        with ck.use_backend("hip"):
            result = ck.dequantize_nvfp4(qx, scale, sx, output_type=torch.float32)
        expected = _reference_dequantize_nvfp4(qx, scale, sx, torch.float32)
        assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))

    def test_strided_inputs_match_contiguous(self):
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16) * 4
        scale = (torch.max(torch.abs(x)) / (F8_E4M3_MAX * F4_E2M1_MAX)).to(torch.float32)
        with ck.use_backend("eager"):
            qx, sx = ck.quantize_nvfp4(x, scale)
        with ck.use_backend("hip"):
            expected = ck.dequantize_nvfp4(qx, scale, sx, output_type=torch.float32)
            # Same values as qx and sx, stored with a stride of 2.
            qx_strided = torch.zeros(32, 64, device="cuda", dtype=torch.uint8)
            qx_strided[:, ::2] = qx
            sx_strided = torch.zeros(sx.numel() * 2, device="cuda", dtype=torch.uint8)
            sx_strided[::2] = sx.view(torch.uint8).reshape(-1)
            sx_strided = sx_strided[::2].view(torch.float8_e4m3fn).reshape(sx.shape)
            assert not qx_strided[:, ::2].is_contiguous() and not sx_strided.is_contiguous()
            result = ck.dequantize_nvfp4(
                qx_strided[:, ::2], scale, sx_strided, output_type=torch.float32
            )
        assert torch.equal(result, expected)

    def test_rejects_block_scales_too_short_for_the_swizzled_layout(self):
        # 256 rows need two 128-row tiles of block scales; one tile would be read past its end.
        qx = torch.zeros(256, 64, device="cuda", dtype=torch.uint8)
        scale = torch.tensor(1.0, device="cuda")
        block_scales = torch.zeros(128 * 8, device="cuda", dtype=torch.float8_e4m3fn)
        with ck.use_backend("hip"), pytest.raises(RuntimeError, match="block_scales"):
            ck.dequantize_nvfp4(qx, scale, block_scales)


def _eager_dequantize_mxfp8(qx, sx, output_dtype):
    with ck.use_backend("eager"):
        return ck.dequantize_mxfp8(qx, sx, output_type=output_dtype)


def _assert_same_bits_or_nan(result, expected):
    nan = expected.isnan()
    assert torch.equal(result.isnan(), nan)
    assert torch.equal(result[~nan].view(torch.uint8), expected[~nan].view(torch.uint8))


@requires_hip_backend
class TestDequantizeMXFP8HIP:
    """HIP decodes MXFP8 with the eager backend's arithmetic: fp32(e4m3) * e8m0_to_f32(block_scale)."""

    @pytest.mark.parametrize("m,k", [(512, 4096), (3840, 15360), (129, 96), (1, 32)])
    @pytest.mark.parametrize("output_dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_matches_eager_bitwise(self, seed, m, k, output_dtype):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 4
        with ck.use_backend("eager"):
            qx, sx = ck.quantize_mxfp8(x)
        with ck.use_backend("hip"):
            result = ck.dequantize_mxfp8(qx, sx, output_type=output_dtype)
        expected = _eager_dequantize_mxfp8(qx, sx, output_dtype)
        assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))

    @pytest.mark.parametrize("output_dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_every_byte_and_scale_unaligned_view(self, output_dtype):
        # Every e4m3 byte under every e8m0 exponent, starting at an odd byte offset.
        rows, cols = 256, 256
        qx = torch.arange(rows * cols + 1, device="cuda", dtype=torch.int64) % 256
        qx = qx.to(torch.uint8)[1:].reshape(rows, cols).view(torch.float8_e4m3fn)
        # Each row holds all 256 bytes; give each row its own exponent.
        exps = torch.arange(rows, device="cuda", dtype=torch.uint8)[:, None].expand(rows, cols // 32)
        sx = to_blocked(exps.contiguous(), flatten=False)
        sx = sx.view(torch.float8_e8m0fnu)
        with ck.use_backend("hip"):
            result = ck.dequantize_mxfp8(qx, sx, output_type=output_dtype)
        _assert_same_bits_or_nan(result, _eager_dequantize_mxfp8(qx, sx, output_dtype))

    def test_strided_inputs_match_contiguous(self):
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16) * 4
        with ck.use_backend("eager"):
            qx, sx = ck.quantize_mxfp8(x)
        with ck.use_backend("hip"):
            expected = ck.dequantize_mxfp8(qx, sx, output_type=torch.float32)
            qx_strided = torch.zeros(32, 128, device="cuda", dtype=torch.uint8)
            qx_strided[:, ::2] = qx.view(torch.uint8)
            qx_strided = qx_strided.view(torch.float8_e4m3fn)[:, ::2]
            sx_strided = torch.zeros(sx.numel() * 2, device="cuda", dtype=torch.uint8)
            sx_strided[::2] = sx.view(torch.uint8).reshape(-1)
            sx_strided = sx_strided[::2].view(torch.float8_e8m0fnu).reshape(sx.shape)
            assert not qx_strided.is_contiguous() and not sx_strided.is_contiguous()
            result = ck.dequantize_mxfp8(qx_strided, sx_strided, output_type=torch.float32)
        assert torch.equal(result, expected)

    def test_rejects_block_scales_too_short_for_the_swizzled_layout(self):
        # 256 rows need two 128-row tiles of block scales; one tile would be read past its end.
        qx = torch.zeros(256, 128, device="cuda", dtype=torch.float8_e4m3fn)
        block_scales = torch.zeros(128 * 4, device="cuda", dtype=torch.float8_e8m0fnu)
        with ck.use_backend("hip"), pytest.raises(RuntimeError, match="block_scales"):
            ck.dequantize_mxfp8(qx, block_scales)
