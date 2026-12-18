# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reference enumerates individual CPU query windows independently of the NPU tiler."""

import itertools

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import ascend
from tests.test_na import _ref_na3d

torch_npu = pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(
    not ascend._ASCEND_NA3D_AVAILABLE
    or not torch.npu.get_device_name(0).startswith(("Ascend910B", "Ascend910_93")),
    reason="Atlas A2/A3 with FlashAttention required",
)


def _inputs(shape, dtype):
    gen = torch.Generator().manual_seed(1729)
    return [torch.randn(shape, generator=gen).to(dtype) for _ in range(3)]


def _selected(q, k, v, kernel, causal=None, scale=None):
    return ck.registry.get_capable_backend(
        "na3d", {"q": q, "k": k, "v": v, "kernel_size": kernel, "is_causal": causal, "scale": scale}
    )


def _check(cpu, kernel, causal, scale):
    q, k, v = (x.to("npu:0") for x in cpu)
    assert _selected(q, k, v, kernel, causal, scale) == "ascend"
    actual = ck.na3d(q, k, v, kernel, causal, scale)
    ref = _ref_na3d(*cpu, kernel, causal, scale)
    assert actual.device == q.device and actual.dtype == q.dtype
    rtol, atol = {
        torch.bfloat16: (0.02, 0.02),
        torch.float16: (0.004, 0.004),
        torch.float32: (2e-4, 2e-5),
    }[q.dtype]
    torch.testing.assert_close(actual.cpu(), ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("flags", itertools.product((False, True), repeat=3))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_ascend_dense_all_axis_conventions(flags, dtype):
    scale = None if flags[0] else (-0.3 if flags[1] else 1.0)
    _check(_inputs((2, 3, 4, 5, 2, 64), dtype), [4, 2, 7], list(flags), scale)


@pytest.mark.parametrize(
    "dtype,dim", [(torch.float16, 128), (torch.bfloat16, 64), (torch.float32, 64)]
)
def test_ascend_tiled_mixed_causal_ragged_and_multibatch(dtype, dim, monkeypatch):
    from comfy_kitchen.backends.ascend import na

    # Force multiple launch batches as well as tails in all three tile axes.
    monkeypatch.setattr(na, "_PACK_BUDGET", 4 << 20)
    _check(_inputs((2, 5, 11, 49, 2, dim), dtype), [4, 3, 6], [True, False, True], None)


def test_ascend_11_cubed_boundaries_and_large_logits():
    cpu = _inputs((1, 12, 13, 15, 1, 64), torch.float16)
    cpu[0].mul_(5)
    cpu[1].mul_(5)
    _check(cpu, [11] * 3, [False] * 3, 1.0)


def test_ascend_na2d_zero_scale_and_even_window():
    cpu = _inputs((1, 1, 4, 7, 1, 32), torch.float16)
    q, k, v = (x.squeeze(1).to("npu:0") for x in cpu)
    assert (
        _selected(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), [1, 2, 6], scale=0.0) == "eager"
    )
    formats = [torch_npu.get_npu_format(x) for x in (q, k, v)]
    actual = ck.na2d(q, k, v, [2, 6], [False, True], 0.0)
    assert [torch_npu.get_npu_format(x) for x in (q, k, v)] == formats
    expected = _ref_na3d(*cpu, [1, 2, 6], [False, False, True], 0.0).squeeze(1)
    torch.testing.assert_close(actual.cpu(), expected, atol=0.003, rtol=0.003)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_ascend_na2d_tiled_dispatch_and_values(monkeypatch, dtype):
    from comfy_kitchen.backends.ascend import na

    cpu = _inputs((2, 1, 17, 35, 2, 64), dtype)
    q, k, v = (x.squeeze(1).to("npu:0") for x in cpu)
    monkeypatch.setattr(na, "_PACK_BUDGET", 512 << 10)
    attention = torch_npu.npu_fusion_attention
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return attention(*args, **kwargs)

    monkeypatch.setattr(torch_npu, "npu_fusion_attention", counted)
    formats = [torch_npu.get_npu_format(x) for x in (q, k, v)]
    actual = ck.na2d(q, k, v, [4, 5], [True, False])
    assert [torch_npu.get_npu_format(x) for x in (q, k, v)] == formats
    assert calls > 1
    expected = _ref_na3d(*cpu, [1, 4, 5], [False, True, False], None).squeeze(1)
    rtol, atol = (2e-4, 2e-5) if dtype == torch.float32 else (0.02, 0.02)
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)


def test_ascend_na2d_dense_split_preserves_input_storage(monkeypatch):
    from comfy_kitchen.backends.ascend import na

    cpu = _inputs((3, 1, 4, 9, 2, 64), torch.bfloat16)
    xs = [x.squeeze(1).npu() for x in cpu]
    formats = [torch_npu.get_npu_format(x) for x in xs]
    monkeypatch.setattr(na, "_PACK_BUDGET", na._box_bytes(36, 36, 2, 64, 2))
    assert _selected(*(x.unsqueeze(1) for x in xs), [1, 3, 3]) == "ascend"
    actual = ck.na2d(*xs, 3)
    assert [torch_npu.get_npu_format(x) for x in xs] == formats
    for x, original in zip(xs, cpu, strict=True):
        assert torch.equal(x.cpu(), original.squeeze(1))
    expected = _ref_na3d(*cpu, [1, 3, 3], [False] * 3, None).squeeze(1)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.02, atol=0.02)


def test_ascend_declines_unbounded_and_unsupported_inputs():
    q = torch.zeros(1, 3, 4, 5, 2, 64, dtype=torch.float16, device="npu:0")
    for x in (q.transpose(1, 2), q[..., :0, :], q[..., :17].contiguous()):
        assert _selected(x, x, x, [3] * 3) == "eager"
    strided = q.transpose(1, 2)
    out = ck.na3d(strided, strided, strided, 3)
    assert out.shape == strided.shape
    assert torch.count_nonzero(out).item() == 0
    large = torch.empty(1, 1, 128, 128, 1, 16, dtype=q.dtype, device=q.device)
    assert _selected(large, large, large, [1, 128, 128]) == "eager"


def test_ascend_dense_limits_fa_batch(monkeypatch):
    from comfy_kitchen.backends.ascend import na

    cpu = _inputs((3, 2, 3, 7, 1, 32), torch.float16)
    monkeypatch.setattr(na, "_PACK_BUDGET", na._box_bytes(42, 42, 1, 32, 2))
    _check(cpu, [2, 2, 3], [False, True, False], 0.75)


@pytest.mark.parametrize("query_value,key_value,scale", [(0.0, 0.0, 3e38), (1e19, -2.5e19, 1.0)])
def test_ascend_extreme_finite_equal_logits(query_value, key_value, scale):
    q, k, v = _inputs((1, 2, 5, 8, 1, 64), torch.bfloat16)
    q.zero_()
    k.zero_()
    window, flags = [3, 4, 6], [True, False, False]
    expected = _ref_na3d(q, k, v, window, flags, 1.0)
    q[..., 0] = query_value
    k[..., 0] = key_value
    out = ck.na3d(q.npu(), k.npu(), v.npu(), window, flags, scale)
    torch.testing.assert_close(out.cpu(), expected, atol=0.002, rtol=0.005)


def test_ascend_declines_unsupported_scale_or_capture(monkeypatch):
    q = torch.zeros((1, 2, 3, 4, 1, 64), device="npu:0", dtype=torch.float16)
    for scale in (0.0, 1e-38, 1e38, float("nan"), float("inf"), 1e300):
        assert _selected(q, q, q, [3, 3, 3], scale=scale) == "eager"
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True, raising=False)
    assert _selected(q, q, q, [3, 3, 3]) == "eager"


@pytest.mark.parametrize("dim", [16, 32, 48, 80, 96, 112, 128])
def test_ascend_aligned_head_widths(dim):
    cpu = _inputs((1, 1, 3, 7, 3, dim), torch.float16)
    _check(cpu, [5, 2, 4], [True, False, True], 0.5)


def test_ascend_strided_k_uses_eager_values():
    q, k, v = _inputs((1, 3, 4, 5, 2, 64), torch.bfloat16)
    kn = k.npu().transpose(1, 2).contiguous().transpose(1, 2)
    qn, vn = q.npu(), v.npu()
    assert not kn.is_contiguous()
    assert _selected(qn, kn, vn, [3, 3, 3]) == "eager"
    actual = ck.na3d(qn, kn, vn, 3)
    expected = _ref_na3d(q, k, v, [3, 3, 3], [False] * 3, None)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.02, atol=0.02)


def test_ascend_declines_internal_format(monkeypatch):
    q = torch.zeros((1, 2, 3, 4, 1, 64), device="npu:0", dtype=torch.float16)
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda tensor: torch_npu.Format.FRACTAL_NZ)
    assert _selected(q, q, q, [3, 3, 3]) == "eager"


def test_ascend_contiguous_offset_on_nondefault_stream(monkeypatch):
    from comfy_kitchen.backends.ascend import na

    monkeypatch.setattr(na, "_PACK_BUDGET", 4 << 20)
    cpu = _inputs((2, 5, 11, 49, 2, 64), torch.float16)
    stream = torch.npu.Stream(device=0)
    with torch.npu.stream(stream):
        q, k, v = (x.npu()[1:] for x in cpu)
        assert all(x.storage_offset() and x.is_contiguous() for x in (q, k, v))
        assert _selected(q, k, v, [2, 3, 5]) == "ascend"
        out = ck.na3d(q, k, v, [2, 3, 5])
    stream.synchronize()
    expected = _ref_na3d(*(x[1:] for x in cpu), [2, 3, 5], [False] * 3, None)
    torch.testing.assert_close(out.cpu(), expected, rtol=0.004, atol=0.004)


@pytest.mark.parametrize("scale", [None, 1.0, 0.3, -0.5])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_ascend_na3d_scale_reaches_flash(monkeypatch, scale, dtype):
    cpu = _inputs((1, 2, 3, 7, 2, 64), dtype)
    attention = torch_npu.npu_fusion_attention
    calls = []

    def record(q, k, v, *args, **kwargs):
        calls.append((q.dtype, k.dtype, v.dtype, kwargs["scale"]))
        return attention(q, k, v, *args, **kwargs)

    monkeypatch.setattr(torch_npu, "npu_fusion_attention", record)
    _check(cpu, [2, 3, 4], [False, True, False], scale)
    assert calls == [(dtype, dtype, dtype, 0.125 if scale is None else scale)]


@pytest.mark.parametrize("causal", [True, False])
def test_ascend_na3d_temporal_tail(monkeypatch, causal):
    from comfy_kitchen.backends.ascend import na

    # Force two unequal time tiles. Their halos must cover shifted borders
    # and, for causal queries, the full left context of the second tile.
    monkeypatch.setattr(na, "_PACK_BUDGET", 8 << 20)
    _check(_inputs((1, 23, 9, 13, 1, 64), torch.bfloat16), [9, 4, 3], [causal, False, False], 1.0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_ascend_na3d_default_scale_before_overflow(dtype):
    # The unscaled dot is 2**129, but the scaled score is only 2**126.
    q = torch.full((1, 1, 1, 2, 1, 64), 2.0**62, device="npu", dtype=dtype)
    k, v = torch.zeros_like(q), torch.ones_like(q)
    k[..., 0, :, :] = 2.0**61
    v[..., 1, :, :] = -1
    out = ck.na3d(q, k, v, 2)
    torch.testing.assert_close(out, torch.ones_like(v), atol=0, rtol=0)


def test_ascend_na3d_dangerous_ranges_use_eager(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unsafe inputs reached FlashAttention")

    monkeypatch.setattr(torch_npu, "npu_fusion_attention", unexpected)
    q, k, v = [torch.zeros(1, 1, 1, 4, 1, 16, device="npu") for _ in range(3)]
    q[..., 0] = 1
    k[..., 0] = torch.finfo(torch.float32).min
    v[..., 1, :, :] = 2
    with ck.use_backend("eager"):
        expected = ck.na3d(q, k, v, 2, scale=1.0)
    torch.testing.assert_close(ck.na3d(q, k, v, 2, scale=1.0), expected, atol=0, rtol=0)
    q.zero_()
    k.zero_()
    v.fill_(1e38)
    torch.testing.assert_close(ck.na3d(q, k, v, 4, scale=1.0), v, atol=0, rtol=0)
    q[..., 0] = float("nan")
    with ck.use_backend("eager"):
        expected = ck.na3d(q, k, v, 1, scale=1.0)
    torch.testing.assert_close(ck.na3d(q, k, v, 1, scale=1.0), expected, equal_nan=True)


def test_ascend_na3d_single_key_has_independent_storage():
    q, k, v = (x.npu() for x in _inputs((1, 2, 3, 4, 1, 16), torch.bfloat16))
    out = ck.na3d(q, k, v, 1)
    assert torch.equal(out, v)
    assert out.data_ptr() != v.data_ptr()


def test_ascend_na3d_head_limit():
    for heads, expected in [(256, "ascend"), (257, "eager")]:
        q = torch.zeros(1, 1, 1, 2, heads, 16, device="npu")
        assert _selected(q, q, q, [1, 1, 2]) == expected
