# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn.functional as functional

from comfy_kitchen.backends.nvrtc import mxfp6_dense_kernels as dense
from comfy_kitchen.backends.nvrtc import runtime


def _cos(x, y):
    return functional.cosine_similarity(x.flatten().double(), y.flatten().double(), dim=0).item()


def test_pack_order_and_roundtrip():
    shifts = torch.arange(4) * 6
    for start in range(0, 1 << 24, 1 << 18):
        words = torch.arange(start, start + (1 << 18), dtype=torch.int32)
        codes = ((words[:, None] >> shifts) & 63).byte()
        packed = dense.pack_fp6(codes)
        assert torch.equal(packed, words.view(torch.uint8).reshape(-1, 4)[:, :3])
        assert torch.equal(dense.unpack_fp6(packed), codes)


@pytest.mark.parametrize("mode,maximum,smallest", [("e2m3", 7.5, 0.125), ("e3m2", 28, 0.0625)])
def test_fp6_extremes_and_round_to_even(mode, maximum, smallest):
    x = torch.zeros(2, 32)
    x[0, :6] = torch.tensor([maximum, -maximum, smallest, -smallest, smallest / 2, 1.5 * smallest])
    packed, scales = dense.quantize_mxfp6(x, mode)
    assert scales.tolist() == [[127], [127]]
    assert dense.unpack_fp6(packed)[0, :6].tolist() == [31, 63, 1, 33, 0, 2]
    x[0, 4:6] = torch.tensor([0, 2 * smallest])
    assert torch.equal(x, dense.dequantize_mxfp6(packed, scales, mode))


@pytest.mark.parametrize("m", [1, 4, 8, 16])
@pytest.mark.parametrize("mode", ["e2m3", "e3m2"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_small_m(m, mode, dtype):
    gen = torch.Generator().manual_seed(341)
    w = torch.randn(513, 512, generator=gen)
    x = torch.randn(m, 512, generator=gen)
    q, s = dense.quantize_mxfp6(w, mode, scale_dtype=dtype)
    assert q.shape == (513, 384) and s.shape == (513, 16)
    assert q.nbytes + s.nbytes == w.numel() // 32 * (24 + dtype.itemsize)
    result = dense.mxfp6_dense_cpu(x, q, s, mode)
    restored = dense.dequantize_mxfp6(q, s, mode)
    assert torch.equal(result, functional.linear(x, restored))
    assert _cos(result, functional.linear(x, w)) > (0.999 if mode == "e2m3" else 0.998)


def test_projection_bytes():
    # Count the actual storage for one group, then apply the trunk matrix dimensions.
    q, s = dense.quantize_mxfp6(torch.zeros(1, 32))
    count = 30 * 2048 * (12288 + 4096) + 10 * 2048 * (9216 + 4096)
    packed = count // 32 * (q.nbytes + s.nbytes)
    baseline = count // 32 * (32 + torch.float16.itemsize)
    assert packed == 999_424_000
    assert baseline - packed == 359_792_640


@pytest.mark.parametrize("row", [False, True])
@pytest.mark.parametrize("n,k", [(128, 1024), (1024, 128)])
def test_hc_down_up(n, k, row):
    gen = torch.Generator().manual_seed(77)
    x = torch.randn(8, k, generator=gen)
    w = torch.randn(n, k, generator=gen)
    w[0].zero_()
    q, s = dense.quantize_fp8_hc(w, group_size=k if row else 32)
    assert q.dtype == torch.float8_e4m3fn
    assert s.shape == (n, 1 if row else k // 32)
    result = dense.fp8_hc_dense_cpu(x, q, s)
    expected = functional.linear(x, q.float() * s.repeat_interleave(k if row else 32, dim=1))
    assert torch.equal(result, expected)
    assert _cos(result, functional.linear(x, w)) > 0.999


def _inputs(m):
    gen = torch.Generator().manual_seed(51)
    return [
        torch.randn(*shape, generator=gen)
        for shape in [(1, m, 4, 128), (4, 1, m, 128), (1, m, 4), (4, 128)]
    ]


@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_epilogue(m):
    x, parts, inject, norm = _inputs(m)
    out, y, q, s = dense.hc_epilogue_cpu(x, parts, inject, norm)
    combined = x + parts.sum(0).unsqueeze(-2) * (2 * inject.sigmoid()).unsqueeze(-1)
    expected = functional.rms_norm(combined, (128,), eps=1e-6) * (1 + norm)
    groups = expected.reshape(-1, 32)
    multiplier = groups.abs().amax(-1, keepdim=True) / 448
    codes = (groups / multiplier).to(torch.float8_e4m3fn)
    for a, b in [(combined, out), (expected, y), (multiplier, s), (codes, q)]:
        assert (a.float().flatten() - b.float().flatten()).abs().max() < 1e-4
    w, scale = dense.quantize_fp8_hc(torch.randn(64, 512))
    _, _, down = dense.hc_down_cpu(x, parts, inject, norm, w, scale)
    assert torch.equal(
        down,
        functional.linear(
            (codes.float() * multiplier).reshape(1, m, 512), dense.dequantize_fp8_hc(w, scale)
        ),
    )


@pytest.mark.parametrize("pdl", [False, True])
def test_header_free_ptx(pdl):
    try:
        lib = runtime._load_nvrtc_lib()
    except RuntimeError:
        pytest.skip("Host NVRTC unavailable")
    for mode in ("e2m3", "e3m2", "e4m3"):
        allow = mode == "e4m3" and pdl
        src = dense._source(mode, mode != "e4m3", allow)
        assert runtime.static_audit_nvrtc_source(src, allow_pdl=allow)["clean"]
        ptx, _ = runtime.nvrtc_compile_to_ptx(
            src, "packed.cu", "compute_90" if pdl else "compute_89", lib
        )
        assert not any(runtime.audit_ptx_text(ptx, allow_pdl=allow).values())
        assert ptx.count("griddepcontrol.") == 2 * int(allow)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_cuda_dense_and_graph(m):
    x, parts, inject, norm = _inputs(m)
    for mode in ("e2m3", "e3m2"):
        for dtype in (torch.uint8, torch.float32):
            w, scale = dense.quantize_mxfp6(torch.randn(129, 512), mode, scale_dtype=dtype)
            actual = dense.mxfp6_dense_cuda(x.flatten(-2).cuda(), w.cuda(), scale.cuda(), mode)
            torch.testing.assert_close(
                actual.cpu(),
                dense.mxfp6_dense_cpu(x.flatten(-2), w, scale, mode),
                atol=1e-4,
                rtol=1e-5,
            )
    w, scale = dense.quantize_fp8_hc(torch.randn(128, 512))
    args = (x, parts, inject, norm, w, scale)
    inputs = tuple(t.cuda() for t in args)
    expected = dense.hc_down_cpu(*args)
    for pdl in (False, True):
        actual = dense.hc_down_cuda(*inputs, allow_pdl=pdl)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a.cpu(), b, atol=1e-4, rtol=1e-5)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = dense.hc_down_cuda(*inputs, allow_pdl=pdl)
        graph.replay()
        for a, b in zip(actual, outputs, strict=True):
            assert torch.equal(a, b)


def test_bfloat16_injection_rounding():
    x, parts, inject, norm = _inputs(4)
    x = x.bfloat16()
    h = parts[0].bfloat16()
    out, y, _, _ = dense.hc_epilogue_cpu(x, h.unsqueeze(0), inject, norm)
    gain = (2 * inject.sigmoid()).bfloat16()
    expected = (x.float() + h.float().unsqueeze(-2) * gain.float().unsqueeze(-1)).bfloat16()
    assert torch.equal(out, expected)
    assert torch.equal(y, (functional.rms_norm(out.float(), (128,), eps=1e-6) * (1 + norm)).bfloat16())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["e2m3", "e3m2", "e4m3"])
@pytest.mark.parametrize("n,k", [(4, 8192), (129, 544), (2049, 128)])
def test_bf16_packed_graph(mode, n, k):
    gen = torch.Generator().manual_seed(99)
    x = torch.randn(6, k, generator=gen).bfloat16()
    w = torch.randn(n, k, generator=gen)
    if mode == "e4m3":
        args = (x, *dense.quantize_fp8_hc(w))
        expected = dense.fp8_hc_dense_cpu(*args)
        project = dense.fp8_hc_dense_cuda
    else:
        args = (x, *dense.quantize_mxfp6(w, mode), mode)
        expected = dense.mxfp6_dense_cpu(*args)
        project = dense.mxfp6_dense_cuda
    inputs = tuple(t.cuda() if isinstance(t, torch.Tensor) else t for t in args)
    actual = project(*inputs)
    assert actual.dtype == torch.bfloat16
    assert (actual.cpu().float() - expected.float()).norm() < 1e-3 * expected.float().norm()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = project(*inputs)
    graph.replay()
    assert torch.equal(actual, captured)
