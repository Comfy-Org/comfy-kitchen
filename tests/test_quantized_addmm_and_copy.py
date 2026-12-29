# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for QuantizedTensor addmm, MXFP8 padded-N bias, and copy_."""
from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

import comfy_kitchen.tensor.mxfp8 as mxfp8_mod
from comfy_kitchen.tensor import (
    QuantizedTensor,
    TensorCoreFP8Layout,
    TensorCoreMXFP8Layout,
    TensorCoreNVFP4Layout,
    TensorWiseINT8Layout,
)


class TestQuantizedCopyNonBlocking:
    """_handle_copy_ must honor positional non_blocking=False instead of len(args) >= 3."""

    @pytest.mark.parametrize(
        ("call_args", "call_kwargs", "expected_non_blocking"),
        [
            ((), {}, False),
            ((False,), {}, False),
            ((True,), {}, True),
            ((), {"non_blocking": False}, False),
            ((), {"non_blocking": True}, True),
        ],
    )
    def test_copy_forwards_non_blocking(
        self,
        monkeypatch,
        call_args,
        call_kwargs,
        expected_non_blocking,
    ):
        x1 = torch.randn(32, 64, dtype=torch.bfloat16)
        x2 = torch.randn(32, 64, dtype=torch.bfloat16)
        dst = QuantizedTensor.from_float(x1, "TensorCoreFP8Layout")
        src = QuantizedTensor.from_float(x2, "TensorCoreFP8Layout")

        recorded: list[tuple[str, bool]] = []
        params_cls = type(dst._params)
        orig_copy_from = params_cls.copy_from

        def spy_copy_from(self_params, src_params, non_blocking=False):
            if self_params is dst._params:
                recorded.append(("params", non_blocking))
            return orig_copy_from(self_params, src_params, non_blocking=non_blocking)

        orig_qdata_copy = torch.Tensor.copy_

        def spy_qdata_copy(self, other, non_blocking=False):
            if self is dst._qdata:
                recorded.append(("qdata", non_blocking))
            return orig_qdata_copy(self, other, non_blocking=non_blocking)

        monkeypatch.setattr(params_cls, "copy_from", spy_copy_from)
        monkeypatch.setattr(torch.Tensor, "copy_", spy_qdata_copy)

        out = dst.copy_(src, *call_args, **call_kwargs)
        assert out is dst
        assert recorded == [
            ("qdata", expected_non_blocking),
            ("params", expected_non_blocking),
        ]
        assert torch.equal(dst._qdata, src._qdata)
        assert torch.equal(dst._params.scale, src._params.scale)

    @pytest.mark.parametrize("non_blocking_arg", [False, True])
    def test_aten_copy_positional_non_blocking(self, monkeypatch, non_blocking_arg):
        """Direct aten.copy_.default(dst, src, False) passes 3 positional args."""
        x1 = torch.randn(32, 64, dtype=torch.bfloat16)
        x2 = torch.randn(32, 64, dtype=torch.bfloat16)
        dst = QuantizedTensor.from_float(x1, "TensorCoreFP8Layout")
        src = QuantizedTensor.from_float(x2, "TensorCoreFP8Layout")

        recorded: list[tuple[str, bool]] = []
        params_cls = type(dst._params)
        orig_copy_from = params_cls.copy_from

        def spy_copy_from(self_params, src_params, non_blocking=False):
            if self_params is dst._params:
                recorded.append(("params", non_blocking))
            return orig_copy_from(self_params, src_params, non_blocking=non_blocking)

        orig_qdata_copy = torch.Tensor.copy_

        def spy_qdata_copy(self, other, non_blocking=False):
            if self is dst._qdata:
                recorded.append(("qdata", non_blocking))
            return orig_qdata_copy(self, other, non_blocking=non_blocking)

        monkeypatch.setattr(params_cls, "copy_from", spy_copy_from)
        monkeypatch.setattr(torch.Tensor, "copy_", spy_qdata_copy)

        out = QuantizedTensor.__torch_dispatch__(
            torch.ops.aten.copy_.default,
            (QuantizedTensor,),
            (dst, src, non_blocking_arg),
            {},
        )
        assert out is dst
        assert recorded == [
            ("qdata", non_blocking_arg),
            ("params", non_blocking_arg),
        ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestQuantizedAddmmSemantics:
    """torch.addmm on QuantizedTensor must honor beta, alpha, and non-1D/broadcast addends."""

    @pytest.mark.parametrize(
        ("beta", "alpha"),
        [
            (0.5, 1.0),
            (1.0, 2.0),
            (0.0, 0.5),
            (2.0, -1.5),
        ],
    )
    def test_fp8_addmm_beta_alpha(self, beta, alpha):
        torch.manual_seed(0)
        m, k, n = 32, 64, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreFP8Layout")
        qt_b = QuantizedTensor.from_float(b, "TensorCoreFP8Layout")

        # Both quantized
        result = torch.addmm(bias, qt_a, qt_b, beta=beta, alpha=alpha)
        expected = torch.addmm(bias, qt_a.dequantize(), qt_b.dequantize(), beta=beta, alpha=alpha)
        assert torch.equal(result, expected)

        # Single quantized fallback path must also preserve kwargs
        result_single = torch.addmm(bias, qt_a, b, beta=beta, alpha=alpha)
        expected_single = torch.addmm(bias, qt_a.dequantize(), b, beta=beta, alpha=alpha)
        assert torch.equal(result_single, expected_single)

    @pytest.mark.parametrize("bias_shape", [(32, 64), (1,), ()])
    def test_fp8_addmm_non_vector_bias(self, bias_shape):
        torch.manual_seed(1)
        m, k, n = 32, 64, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(bias_shape, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreFP8Layout")
        qt_b = QuantizedTensor.from_float(b, "TensorCoreFP8Layout")

        result = torch.addmm(bias, qt_a, qt_b)
        expected = torch.addmm(bias, qt_a.dequantize(), qt_b.dequantize())
        assert torch.equal(result, expected)

    @pytest.mark.parametrize(
        ("beta", "alpha"),
        [
            (0.5, 1.0),
            (1.0, 2.0),
            (0.0, 0.5),
            (2.0, -1.5),
        ],
    )
    def test_int8_addmm_beta_alpha(self, beta, alpha):
        torch.manual_seed(2)
        m, k, n = 32, 64, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

        qt_w = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")

        result = torch.addmm(bias, a, qt_w.t(), beta=beta, alpha=alpha)
        expected = torch.addmm(bias, a, qt_w.t().dequantize(), beta=beta, alpha=alpha)
        assert torch.equal(result, expected)

    @pytest.mark.parametrize("bias_shape", [(32, 64), (1,), ()])
    def test_int8_addmm_non_vector_bias(self, bias_shape):
        torch.manual_seed(3)
        m, k, n = 32, 64, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(bias_shape, device="cuda", dtype=torch.bfloat16)

        qt_w = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")

        result = torch.addmm(bias, a, qt_w.t())
        expected = torch.addmm(bias, a, qt_w.t().dequantize())
        assert torch.equal(result, expected)

    @pytest.mark.parametrize(
        ("beta", "alpha"),
        [
            (0.5, 1.0),
            (1.0, 2.0),
            (0.0, 0.5),
            (2.0, -1.5),
        ],
    )
    def test_mxfp8_addmm_beta_alpha(self, beta, alpha):
        torch.manual_seed(4)
        m, k, n = 32, 64, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreMXFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreMXFP8Layout")

        # Both quantized (fast-path guarded -> fallback preserves beta/alpha)
        result = torch.addmm(bias, qt_a, qt_w.t(), beta=beta, alpha=alpha)
        expected = torch.addmm(bias, qt_a.dequantize(), qt_w.t().dequantize(), beta=beta, alpha=alpha)
        assert torch.equal(result, expected)

        # Single quantized fallback also preserves beta/alpha
        result_single = torch.addmm(bias, a, qt_w.t(), beta=beta, alpha=alpha)
        expected_single = torch.addmm(bias, a, qt_w.t().dequantize(), beta=beta, alpha=alpha)
        assert torch.equal(result_single, expected_single)

        # Non-transposed RHS fallback also preserves beta/alpha
        qt_b = QuantizedTensor.from_float(w.t().contiguous(), "TensorCoreMXFP8Layout")
        result_nt = torch.addmm(bias, qt_a, qt_b, beta=beta, alpha=alpha)
        expected_nt = torch.addmm(bias, qt_a.dequantize(), qt_b.dequantize(), beta=beta, alpha=alpha)
        assert torch.equal(result_nt, expected_nt)

    @pytest.mark.parametrize("bias_shape", [(32, 64), (1,), ()])
    def test_mxfp8_addmm_non_vector_bias(self, bias_shape):
        torch.manual_seed(5)
        m, k, n = 32, 64, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(bias_shape, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreMXFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreMXFP8Layout")

        result = torch.addmm(bias, qt_a, qt_w.t())
        expected = torch.addmm(bias, qt_a.dequantize(), qt_w.t().dequantize())
        assert torch.equal(result, expected)

    def test_nvfp4_addmm_beta_alpha_and_2d_bias(self):
        torch.manual_seed(6)
        m, k, n = 32, 64, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        bias_1d = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        bias_2d = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)

        qt_a = QuantizedTensor.from_float(a, "TensorCoreNVFP4Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout")

        res_scaled = torch.addmm(bias_1d, qt_a, qt_w.t(), beta=0.5, alpha=2.0)
        exp_scaled = torch.addmm(bias_1d, qt_a.dequantize(), qt_w.t().dequantize(), beta=0.5, alpha=2.0)
        assert torch.equal(res_scaled, exp_scaled)

        res_2d = torch.addmm(bias_2d, qt_a, qt_w.t())
        exp_2d = torch.addmm(bias_2d, qt_a.dequantize(), qt_w.t().dequantize())
        assert torch.equal(res_2d, exp_2d)

        # Ensure imports remain exercised even when fast matmul isn't supported
        assert TensorCoreFP8Layout.MIN_SM_VERSION == (8, 9)
        assert TensorWiseINT8Layout.MIN_SM_VERSION == (7, 5)
        assert TensorCoreNVFP4Layout.MIN_SM_VERSION == (10, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestMXFP8PaddedNWithBias:
    """MXFP8 linear and addmm must not crash when N % 32 != 0 and bias is provided."""

    @pytest.mark.parametrize(("m", "k", "n"), [(32, 64, 48), (37, 50, 48), (16, 32, 17)])
    def test_mxfp8_linear_and_addmm_padded_n_with_bias(self, m, k, n):
        if not TensorCoreMXFP8Layout.supports_fast_matmul():
            pytest.skip("MXFP8 matmul not supported on this hardware (requires SM >= 10.0)")

        torch.manual_seed(7)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

        qt_x = QuantizedTensor.from_float(x, "TensorCoreMXFP8Layout")
        qt_w = QuantizedTensor.from_float(w, "TensorCoreMXFP8Layout")
        assert qt_w.is_padded
        assert qt_w._qdata.shape[0] > n

        expected = torch.nn.functional.linear(qt_x.dequantize(), qt_w.dequantize(), bias)

        with (
            patch.object(
                mxfp8_mod,
                "_mxfp8_scaled_mm",
                wraps=mxfp8_mod._mxfp8_scaled_mm,
            ) as spy,
            patch.object(
                mxfp8_mod,
                "dequantize_args",
                side_effect=AssertionError("unexpected dequantize fallback"),
            ),
        ):
            res_linear = torch.nn.functional.linear(qt_x, qt_w, bias)
            assert spy.call_count == 1
            assert res_linear.shape == (m, n)
            assert res_linear.dtype == torch.bfloat16
            assert torch.allclose(res_linear, expected, rtol=0.2, atol=0.2)

            res_addmm = torch.addmm(bias, qt_x, qt_w.t())
            assert spy.call_count == 2
            assert res_addmm.shape == (m, n)
            assert res_addmm.dtype == torch.bfloat16
            assert torch.allclose(res_addmm, expected, rtol=0.2, atol=0.2)
