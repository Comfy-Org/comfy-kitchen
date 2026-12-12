# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public W3-W6A8 dispatch on SM75, including both Turing INT8 GEMM implementations."""

import pytest
import torch

from comfy_kitchen.backends import cuda
from comfy_kitchen.backends.eager import w4a8_int8 as eager
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor import QuantizedTensor
from comfy_kitchen.tensor import w4a8_int8 as ops
from comfy_kitchen.tensor.w4a8_packed import default_w4a8_codebook
from tests.conftest import requires_cuda_backend

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"), requires_cuda_backend]


@pytest.fixture(params=["gtx16", "rtx20"])
def turing(request, monkeypatch):
    device = torch.cuda.current_device()
    gtx = request.param == "gtx16"
    if torch.cuda.get_device_capability(device) == (7, 5):
        if cuda._cuda_device_is_nvidia_16_series(device) != gtx:
            pytest.skip("requires the other Turing GPU family")
    else:
        monkeypatch.setattr(registry, "_compute_capability", (7, 5))
        monkeypatch.setattr(cuda, "_max_shared_memory_cache", {})
        monkeypatch.setitem(cuda._turing_device_cache, device, True)
        monkeypatch.setitem(cuda._nvidia_16_series_device_cache, device, gtx)
        monkeypatch.setitem(cuda._cutlass_int8_device_cache, device, False)
    return request.param


@pytest.mark.parametrize("bits", [3, 4, 5, 6])
def test_linear_routes(turing, bits, seed, monkeypatch):
    if not cuda._CUBLASLT_AVAILABLE:
        pytest.skip("SM75 CUDA linear requires cuBLASLt")
    w = torch.randn(128, 512, device="cuda", dtype=torch.float16)
    q, s, c, _, cb = ops.quantize_w4a8_int8_weight(w, bits=bits)
    # Slice channels to exercise strided storage and the short-M GEMV.
    q, s, c = q[::2], s[::2], c[::2]
    bias = torch.randn(64, device="cuda")
    kw = {"codebook": cb, "bias": bias, "out_dtype": w.dtype}
    calls = []
    gemv = cuda._C.w4a8_codebook_gemv
    gemm = cuda._C.w4a8_codebook_linear_chunked

    def record_gemv(*args):
        accepted = gemv(*args)
        assert accepted
        calls.append("gemv")
        return accepted

    def record_gemm(*args):
        accepted = gemm(*args)
        assert accepted
        calls.append("chunked")
        return accepted

    monkeypatch.setattr(cuda._C, "w4a8_codebook_gemv", record_gemv)
    monkeypatch.setattr(cuda._C, gemm.__name__, record_gemm)
    for rows, route in [(1, "gemv"), (8, "gemv"), (9, "chunked")]:
        x = torch.randn(1, rows, 512, device="cuda", dtype=w.dtype)
        got = ops.w4a8_int8_linear(x, q, s, c, **kw)
        ref = eager.w4a8_int8_linear(x, q, s, c, **kw)
        assert calls.pop() == route
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert (got.float() - ref.float()).norm() < 0.02 * ref.float().norm()
    assert not calls


@pytest.mark.parametrize("m,width,use_cutlass", [(128, 4096, False), (1024, 2048, True)])
def test_prefill_dispatch(turing, m, width, use_cutlass, seed, monkeypatch):
    if not cuda._CUBLASLT_AVAILABLE:
        pytest.skip("SM75 CUDA linear requires cuBLASLt")
    w = torch.randn(width, width, device="cuda", dtype=torch.float16) * 0.02
    x = torch.randn(m, width, device=w.device, dtype=w.dtype)
    q, s, c, _, _ = ops.quantize_w4a8_int8_weight(w, bits=5, scale_search=False)
    expect_cutlass = turing == "rtx20" and use_cutlass
    unused = "cublas_gemm_int8" if expect_cutlass else "cutlass_turing_int8_dequant"
    monkeypatch.setattr(cuda._C, unused, lambda *args: pytest.fail(f"unexpected {unused} for {turing}, M={m}"))
    monkeypatch.setattr(cuda._C, "w4a8_codebook_linear_chunked",
                        lambda *args: pytest.fail(f"unexpected short-prefill route for M={m}, width={width}"))
    got = ops.w4a8_int8_linear(x, q, s, c, out_dtype=x.dtype)
    ref = eager.w4a8_int8_linear(x[:8], q[:64], s[:64], c[:64], out_dtype=x.dtype)
    assert (got[:8, :64].float() - ref.float()).norm() < 0.02 * ref.float().norm()


@pytest.mark.parametrize("convrot_group,group_size,x_value", [(64, 16, 1), (256, 16, 5000), (256, 1024, 1)])
def test_asymmetric_and_nondefault_rotation(turing, convrot_group, group_size, x_value, seed):
    w = (0.0003 + 0.0001 * torch.rand(64, 1024, device="cuda")).half()
    kw = {"group_size": group_size, "convrot_groupsize": convrot_group}
    q, s, c, corr, _ = ops.quantize_w4a8_int8_weight(w, symmetric=False, codebook=False, **kw)
    restored = ops.dequantize_w4a8_int8_weight(q, s, c, correction=corr, output_dtype=w.dtype, **kw)
    x = torch.full((32, 1024), x_value, device="cuda", dtype=w.dtype)
    got = ops.w4a8_int8_linear(x, q, s, c, correction=corr, out_dtype=w.dtype, **kw)
    torch.testing.assert_close(got, torch.nn.functional.linear(x, restored), rtol=0.005, atol=0.0001)
    bias = torch.full((64,), 80000.0, device=w.device)
    got = ops.w4a8_int8_linear(x, q, s, c, correction=corr, bias=bias, out_dtype=bias.dtype, **kw)
    torch.testing.assert_close(got, torch.nn.functional.linear(x.float(), restored.float(), bias))


def test_wide_prefill_with_residual(turing, seed, monkeypatch):
    if not cuda._CUBLASLT_AVAILABLE:
        pytest.skip("SM75 CUDA linear requires cuBLASLt")
    n, k = 65, 32768
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    q, s, c, _, _ = ops.quantize_w4a8_int8_weight(w, bits=5, scale_search=False)
    x = torch.randn(1, 9, k * 2, device=w.device, dtype=w.dtype)
    residual = torch.randn(1, 9, n, device=w.device, dtype=w.dtype)
    kw = {"input_act": "swiglu", "out_dtype": w.dtype, "residual": residual, "residual_scale": torch.ones_like(c)}
    monkeypatch.setattr(cuda, "_max_dynamic_shared_memory_per_block", lambda x: 64 * 1024)
    monkeypatch.setattr(cuda, "quantize_int8_rowwise_convrot", lambda *args: pytest.fail("wide row needs staged ConvRot"))
    got = ops.w4a8_int8_linear(x, q, s, c, **kw)
    ref = eager.w4a8_int8_linear(x, q, s, c, **kw)
    assert (got.float() - ref.float()).norm() < 0.02 * ref.float().norm()


@pytest.mark.parametrize("rotation", [64, 256])
def test_requantize_from_float(turing, rotation, seed):
    w = torch.randn(64, 512, device="cuda", dtype=torch.float16) * 0.02
    weight = QuantizedTensor.from_float(w, "AsymW4A8Int8Layout", bits=5, convrot_groupsize=rotation)
    merged = weight.dequantize().float() + 0.001
    updated = weight.requantize_from_float(merged, stochastic_rounding=7)
    state = updated.state_dict()
    assert state[""].shape == (64, 512 * 5 // 8) and state[""].dtype == torch.int8
    x = torch.randn(9, 512, device=w.device)
    got = torch.nn.functional.linear(x, updated)
    ref = torch.nn.functional.linear(x, updated.dequantize())
    assert (got - ref).norm() < 0.02 * ref.norm()


@pytest.mark.parametrize("bits,group_size", [(3, 16), (5, 32), (6, 64)])
def test_fp32_requant_graph_replay(turing, bits, group_size, seed, monkeypatch):
    w = torch.randn(32, 1024, device="cuda", dtype=torch.float32) * 0.02
    cb = default_w4a8_codebook(8, device=w.device) if bits == 3 else None
    kw = {"bits": bits, "group_size": group_size, "codebook_tensor": cb, "scale_search": False, "stochastic_rounding": 7}
    monkeypatch.setattr(cuda, "_quantize_w4a8_chunked", lambda *a, **kw: pytest.fail("eligible FP32 row missed fusion"))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ops.quantize_w4a8_int8_weight(w, **kw)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        q, s, c, _, _ = ops.quantize_w4a8_int8_weight(w, **kw)
    # Replay with values on both sides of the fp16 range in the same weight.
    w[0].fill_(2e-8)
    w[1].fill_(80000)
    graph.replay()
    expected = ops.quantize_w4a8_int8_weight(w, **kw)
    for actual, reference in zip((q, s, c), expected[:3], strict=True):
        assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
    restored = ops.dequantize_w4a8_int8_weight(q, s, c, codebook=cb, group_size=group_size, output_dtype=w.dtype)
    # Seeded rounding can select the adjacent quantized level.
    torch.testing.assert_close(restored[:2], w[:2], rtol=1 / 15 if bits == 5 else 0.04, atol=1e-12)
    ref = eager.quantize_w4a8_int8_weight(w[2:], **kw)
    eager_w = eager.dequantize_w4a8_int8_weight(*ref[:3], codebook=cb, group_size=group_size, output_dtype=w.dtype)
    assert (restored[2:] - w[2:]).norm() < 1.1 * (eager_w - w[2:]).norm()


def test_fp32_row_too_wide_for_fusion(turing, seed, monkeypatch):
    # The FP32 row alone exceeds the SM75 shared-memory limit.
    w = torch.randn(8, 65536, device="cuda") * 0.02
    w[0].fill_(2e-8)
    monkeypatch.setattr(cuda, "_quantize_w4a8_chunked", lambda *a, **kw: pytest.fail("wide row missed staged CUDA"))
    q, s, c, _, _ = ops.quantize_w4a8_int8_weight(w, bits=5, scale_search=False)
    restored = ops.dequantize_w4a8_int8_weight(q, s, c, output_dtype=w.dtype)
    torch.testing.assert_close(restored[0], w[0], rtol=0.02, atol=1e-12)
    assert (restored[1:] - w[1:]).norm() < 0.06 * w[1:].norm()


@pytest.mark.parametrize("bits,group_size", [(3, 16), (5, 32), (6, 64)])
def test_staged_fp32_matches_fused_across_chunks(turing, bits, group_size, seed, monkeypatch):
    w = torch.randn(7, 2048, device="cuda")
    cb = default_w4a8_codebook(8, device=w.device) if bits == 3 else None
    kw = {"bits": bits, "group_size": group_size, "codebook_tensor": cb, "stochastic_rounding": 31, "scale_search": False}
    expected = ops.quantize_w4a8_int8_weight(w, **kw)
    monkeypatch.setattr(cuda._C, "quantize_wxa8_convrot_fused", lambda *a: False)
    monkeypatch.setattr(cuda, "_QUANT_ROW_ELEM_BUDGET", 2 * w.shape[1])
    actual = ops.quantize_w4a8_int8_weight(w, **kw)
    for left, right in zip(actual[:3], expected[:3], strict=True):
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))


def test_packed_and_optional_cublas_gates(monkeypatch):
    for available in (True, False):
        monkeypatch.setattr(cuda, "_CUBLASLT_AVAILABLE", available)
        constraints = cuda._build_constraints()
        assert constraints["w4a8_packed_linear"].min_compute_capability == ((7, 5) if available else (8, 0))
        assert constraints["w4a8_int8_linear"].min_compute_capability == ((7, 5) if available else (8, 0))
        for name in ("quantize_w4a8_int8_weight", "dequantize_w4a8_int8_weight"):
            assert constraints[name].min_compute_capability == (7, 5)
