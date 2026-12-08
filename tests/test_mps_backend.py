# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Apple Silicon MPS backend."""

import pytest
import torch
from torch.nn import functional

import comfy_kitchen as ck
from comfy_kitchen.backends import mps as mps_backend

CL3D = torch.channels_last_3d

HAS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
requires_mps = pytest.mark.skipif(not HAS_MPS, reason="Apple Silicon MPS required")


def test_mps_backend_registered():
    backends = ck.list_backends()
    assert "mps" in backends
    assert backends["mps"]["available"] is HAS_MPS
    if HAS_MPS:
        caps = set(backends["mps"]["capabilities"])
        assert {"fp16_conv3d", "fp16_conv3d_out", "int8_linear"}.issubset(caps)
    else:
        assert backends["mps"]["unavailable_reason"]


@requires_mps
class TestMpsFp16Conv3d:
    def test_auto_dispatches_to_mps(self):
        x = torch.randn(1, 8, 4, 6, 6, device="mps", dtype=torch.float16)
        w = torch.randn(8, 8, 3, 3, 3, device="mps", dtype=torch.float16) * 0.05
        kwargs = {"x": x, "weight": w, "bias": None, "residual": None, "stride": [1, 1, 1]}
        impl = ck.registry.get_implementation("fp16_conv3d", kwargs=kwargs)
        assert impl is mps_backend.fp16_conv3d

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("with_bias", [False, True])
    @pytest.mark.parametrize("with_residual", [False, True])
    @pytest.mark.parametrize("with_out", [False, True])
    def test_conv3d_3x3x3_matches_eager(self, dtype, with_bias, with_residual, with_out):
        torch.manual_seed(42)
        x = torch.randn(1, 16, 5, 10, 12, device="mps", dtype=dtype).contiguous(memory_format=CL3D)
        w = torch.randn(24, 16, 3, 3, 3, device="mps", dtype=dtype) * 0.05
        b = torch.randn(24, device="mps", dtype=dtype) * 0.1 if with_bias else None
        r = torch.randn(1, 24, 3, 8, 10, device="mps", dtype=dtype) if with_residual else None

        with ck.use_backend("eager"):
            ref = ck.fp16_conv3d(x, w, b, r)

        if with_out:
            backing = torch.full((1, 24, 5, 10, 12), 7.0, device="mps", dtype=dtype).contiguous(
                memory_format=CL3D
            )
            expected_backing = backing.clone()
            out_view = backing[:, :, 1:4, :8, :10]
            got = ck.fp16_conv3d(x, w, b, r, out=out_view)
            assert got.data_ptr() == out_view.data_ptr()
            expected_backing[:, :, 1:4, :8, :10].copy_(got)
            assert torch.equal(backing, expected_backing)
        else:
            got = ck.fp16_conv3d(x, w, b, r)
            assert got.is_contiguous(memory_format=CL3D)

        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(got.float(), ref.float(), atol=tol, rtol=tol)

    @pytest.mark.parametrize("with_bias", [False, True])
    @pytest.mark.parametrize("with_residual", [False, True])
    @pytest.mark.parametrize("window", [False, True])
    def test_pointwise_1x1x1(self, with_bias, with_residual, window):
        torch.manual_seed(7)
        x = torch.randn(2, 8, 4, 5, 6, device="mps", dtype=torch.float16).contiguous(
            memory_format=CL3D
        )
        if window:
            x = x[:, :, 1:3, :3, :4]
        w = torch.randn(16, 8, 1, 1, 1, device="mps", dtype=torch.float16) * 0.05
        b = torch.randn(16, device="mps", dtype=torch.float16) if with_bias else None
        r = (
            torch.randn(2, 16, x.shape[2], x.shape[3], x.shape[4], device="mps", dtype=torch.float16)
            if with_residual
            else None
        )

        ref = functional.conv3d(x.float(), w.float(), None if b is None else b.float())
        if r is not None:
            ref = ref + r.float()

        got = ck.fp16_conv3d(x, w, b, r)
        assert got.is_contiguous(memory_format=CL3D)
        torch.testing.assert_close(got.float(), ref, atol=5e-3, rtol=5e-3)

    @pytest.mark.parametrize("stride", [(2, 2, 2), (1, 2, 2)])
    def test_strided_conv3d(self, stride):
        torch.manual_seed(11)
        x = torch.randn(1, 8, 6, 10, 10, device="mps", dtype=torch.float16).contiguous(
            memory_format=CL3D
        )
        w = torch.randn(12, 8, 3, 3, 3, device="mps", dtype=torch.float16) * 0.05
        b = torch.randn(12, device="mps", dtype=torch.float16) * 0.1

        with ck.use_backend("eager"):
            ref = ck.fp16_conv3d(x, w, b, stride=stride)

        got = ck.fp16_conv3d(x, w, b, stride=stride)
        assert got.is_contiguous(memory_format=CL3D)
        torch.testing.assert_close(got.float(), ref.float(), atol=5e-3, rtol=5e-3)

    def test_torch_folded_fallback_without_mlx(self, monkeypatch):
        monkeypatch.setattr(mps_backend, "_MLX_AVAILABLE", False)
        torch.manual_seed(13)
        x = torch.randn(1, 16, 5, 8, 8, device="mps", dtype=torch.float16).contiguous(
            memory_format=CL3D
        )
        w = torch.randn(16, 16, 3, 3, 3, device="mps", dtype=torch.float16) * 0.05
        b = torch.randn(16, device="mps", dtype=torch.float16) * 0.1
        r = torch.randn(1, 16, 3, 6, 6, device="mps", dtype=torch.float16)

        with ck.use_backend("eager"):
            ref = ck.fp16_conv3d(x, w, b, r)

        got = ck.fp16_conv3d(x, w, b, r)
        assert got.is_contiguous(memory_format=CL3D)
        torch.testing.assert_close(got.float(), ref.float(), atol=5e-3, rtol=5e-3)

    def test_invalid_stride_raises(self):
        x = torch.randn(1, 8, 3, 4, 4, device="mps", dtype=torch.float16)
        w = torch.randn(8, 8, 1, 1, 1, device="mps", dtype=torch.float16)
        with pytest.raises(RuntimeError):
            ck.fp16_conv3d(x, w, stride=(0, 1, 1))

    @pytest.mark.parametrize("residual_shape", [(), (10,), (1, 24, 1, 1, 1)])
    def test_conv3d_broadcast_residual(self, residual_shape):
        torch.manual_seed(17)
        x = torch.randn(1, 16, 5, 10, 12, device="mps", dtype=torch.float16).contiguous(
            memory_format=CL3D
        )
        w = torch.randn(24, 16, 3, 3, 3, device="mps", dtype=torch.float16) * 0.05
        r = torch.randn(residual_shape, device="mps", dtype=torch.float16) * 0.2

        with ck.use_backend("eager"):
            ref = ck.fp16_conv3d(x, w, None, r)

        got = ck.fp16_conv3d(x, w, None, r)
        assert got.is_contiguous(memory_format=CL3D)
        torch.testing.assert_close(got.float(), ref.float(), atol=5e-3, rtol=5e-3)


@requires_mps
class TestMpsInt8Linear:
    def test_auto_dispatches_to_mps(self):
        x = torch.randn(4, 64, device="mps", dtype=torch.float16)
        w = torch.randint(-127, 127, (32, 64), device="mps", dtype=torch.int8)
        scale = torch.tensor(0.01, device="mps", dtype=torch.float32)
        kwargs = {
            "x": x,
            "weight": w,
            "weight_scale": scale,
            "bias": None,
            "out_dtype": torch.float16,
            "convrot": False,
            "convrot_groupsize": 256,
            "input_act": None,
            "input_act_weight": None,
            "input_act_eps": 0.0,
            "residual": None,
            "residual_scale": None,
        }
        impl = ck.registry.get_implementation("int8_linear", kwargs=kwargs)
        assert impl is mps_backend.int8_linear

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("per_channel", [False, True])
    @pytest.mark.parametrize("shape", [(2, 7, 64, 96), (3, 5, 33, 16)])
    def test_int8_linear_matches_reference(self, dtype, per_channel, shape):
        b, seq, k, n = shape
        torch.manual_seed(21)
        x = torch.randn(b, seq, k, device="mps", dtype=dtype) * 0.5
        w = torch.randint(-127, 128, (n, k), device="mps", dtype=torch.int8)
        scale = (
            torch.rand(n, device="mps", dtype=torch.float32) * 0.02 + 0.005
            if per_channel
            else torch.tensor(0.01, device="mps", dtype=torch.float32)
        )
        bias = torch.randn(n, device="mps", dtype=dtype) * 0.1

        got = ck.int8_linear(x, w, scale, bias=bias, out_dtype=dtype)
        w_ref = w.float() * scale.reshape(-1, 1)
        ref = functional.linear(x.float(), w_ref, bias.float()).to(dtype)

        tol = 3e-2 if dtype == torch.bfloat16 else 5e-3
        torch.testing.assert_close(got.float(), ref.float(), atol=tol, rtol=tol)

    @pytest.mark.parametrize("input_act", ["rms_norm", "swiglu", "gelu_tanh"])
    def test_int8_linear_activations_and_residual(self, input_act):
        torch.manual_seed(31)
        k = 64
        n = 64
        x_in_dim = 2 * k if input_act == "swiglu" else k
        x = torch.randn(2, 5, x_in_dim, device="mps", dtype=torch.float16) * 0.5
        w = torch.randint(-127, 128, (n, k), device="mps", dtype=torch.int8)
        scale = torch.tensor(0.01, device="mps", dtype=torch.float32)
        act_w = (
            torch.randn(k, device="mps", dtype=torch.float16) if input_act == "rms_norm" else None
        )
        residual = torch.randn(2, 5, n, device="mps", dtype=torch.float16)
        residual_scale = torch.randn(n, device="mps", dtype=torch.float16) * 0.25

        got = ck.int8_linear(
            x,
            w,
            scale,
            out_dtype=torch.float16,
            input_act=input_act,
            input_act_weight=act_w,
            input_act_eps=1e-6,
            residual=residual,
            residual_scale=residual_scale,
        )

        # Compare against exact float32 W8A16 reference (MPS keeps FP16 activations
        # via _weight_int8pack_mm rather than adding dynamic INT8 activation noise).
        x_act = mps_backend._apply_input_act(x.float(), input_act, None if act_w is None else act_w.float(), 1e-6)
        w_ref = w.float() * scale.reshape(-1, 1)
        ref = functional.linear(x_act, w_ref).to(torch.float16)
        ref = mps_backend._apply_residual(ref, residual, residual_scale)
        torch.testing.assert_close(got.float(), ref.float(), atol=5e-3, rtol=5e-3)

    def test_int8_linear_convrot(self):
        torch.manual_seed(37)
        k = 128
        n = 64
        x = torch.randn(4, k, device="mps", dtype=torch.float16) * 0.5
        w_fp = torch.randn(n, k, device="cpu", dtype=torch.float32) * 0.2
        with ck.use_backend("eager"):
            q_w, w_scale = ck.backends.eager.quantize_int8_convrot_weight(w_fp, group_size=64)
            w_deq = ck.backends.eager.dequantize_int8_convrot_weight(q_w, w_scale, group_size=64)
        ref = functional.linear(x.cpu().float(), w_deq).to(torch.float16)

        got = ck.int8_linear(
            x,
            q_w.to("mps"),
            w_scale.to("mps"),
            out_dtype=torch.float16,
            convrot=True,
            convrot_groupsize=64,
        )
        torch.testing.assert_close(got.cpu().float(), ref.float(), atol=5e-3, rtol=5e-3)

    @pytest.mark.parametrize("shape", [(32, 32), (1, 1)])
    def test_int8_linear_preserves_tiny_fp32_scale_for_fp16(self, shape):
        n, k = shape
        x = torch.full((1, k), 1024.0, device="mps", dtype=torch.float16)
        w = torch.zeros((n, k), device="mps", dtype=torch.int8)
        w[:, 0] = 127
        # 7.874e-9 underflows to 0.0 if cast to float16 before multiplication.
        scale = torch.tensor(1e-6 / 127.0, device="mps", dtype=torch.float32)

        got = ck.int8_linear(x, w, scale, out_dtype=torch.float16)
        ref = torch.full((1, n), 1024.0 * 1e-6, device="mps", dtype=torch.float16)
        torch.testing.assert_close(got.float(), ref.float(), atol=1e-4, rtol=1e-2)
