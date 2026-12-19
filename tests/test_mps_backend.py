# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import mps as mps_backend
from tests.conftest import assert_values_close
from tests.test_window_attention import CASES, _inputs, _ref_window_attention

pytestmark = pytest.mark.skipif(
    not ck.list_backends()["mps"]["available"],
    reason=f"mps backend: {ck.list_backends()['mps']['unavailable_reason']}",
)

EXTRA_CASES = [
    ((2, 2, 5, 60, 12, 64), 4, 4, [(5, 9)], 2, True),          # batch 2, three query heads per key head
    ((1, 1, 6, 61, 8, 64), 2, 2, [(3, 48), (5, 7)], None, False),  # width not a multiple of 8
    ((1, 1, 4, 150, 2, 128), 1, 1, [(3, 100)], None, True),    # window wider than one chunk
    ((1, 1, 4, 151, 4, 64), 2, 1, [(3, 151), (1, 1)], None, False),  # whole rows, and a single key
    ((1, 1, 3, 8, 4, 16), 1, 4, [(3, 3)], None, False),         # smallest frame width and head_dim
]


def _check(shape, tk, kv_heads, windows, temporal_window, clamp, dtype, scale=None, gain=1.0):
    q, k, v = (x * gain for x in _inputs(shape, tk, kv_heads, dtype, "cpu"))
    ref = _ref_window_attention(q, k, v, windows, temporal_window, clamp, scale)
    with ck.use_backend("mps"):
        out = ck.window_attention(
            q.to("mps"), k.to("mps"), v.to("mps"), windows, temporal_window, clamp, scale
        )
    assert out.dtype == dtype and out.shape == q.shape
    assert_values_close(out.cpu().float(), ref.float(), 2e-2, 2e-2, name="window_attention[mps]")


@pytest.mark.parametrize("shape,tk,kv_heads,windows,temporal_window,clamp", CASES + EXTRA_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_window_attention(shape, tk, kv_heads, windows, temporal_window, clamp, dtype):
    _check(shape, tk, kv_heads, windows, temporal_window, clamp, dtype)


@pytest.mark.parametrize("scale", [0.5, 0.05])
def test_window_attention_scale(scale):
    _check((1, 2, 6, 10, 4, 64), 3, 2, [(5, 5)], 2, True, torch.float16, scale)


def test_window_attention_peaked_scores():
    # Scores in the hundreds: the running maximum keeps moving between chunks.
    _check((1, 1, 9, 40, 4, 64), 3, 2, [(7, 21)], None, False, torch.float16, gain=6.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("query,key,scale", [
    (1000.0, -1000.0, None),  # every score is far below zero
    (40000.0, 0.0, 2.0),      # query * scale does not fit in fp16
])
@pytest.mark.parametrize("width", [8, 100])
def test_window_attention_extreme_scores(query, key, scale, dtype, width):
    shape = (1, 1, 1, width, 1, 16)
    q = torch.full(shape, query, dtype=dtype, device="mps")
    k = torch.full(shape, key, dtype=dtype, device="mps")
    v = torch.arange(width, dtype=dtype, device="mps").view(1, 1, 1, width, 1, 1).expand(shape)
    with ck.use_backend("mps"):
        out = ck.window_attention(q, k, v, (1, 1), None, False, scale)
    # A window of one key returns that key's value.
    assert_values_close(out.cpu().float(), v.cpu().float(), 2e-2, 2e-2, name="window_attention[mps]")


def test_unavailable_without_get_name(monkeypatch):
    # PyTorch 2.7 and 2.8 have compile_shader but not get_name.
    monkeypatch.delattr(torch.backends.mps, "get_name")
    assert "PyTorch 2.9" in mps_backend._unavailable_reason()


def test_window_attention_non_contiguous_inputs():
    q, k, v = _inputs((1, 1, 6, 16, 4, 64), 3, 2, torch.float16, "mps")
    ref = ck.window_attention(q, k, v, (5, 5))
    q2, k2, v2 = (x.transpose(2, 3).contiguous().transpose(2, 3) for x in (q, k, v))
    assert torch.equal(ck.window_attention(q2, k2, v2, (5, 5)), ref)
    padded = torch.cat((k[:, :1], k), dim=1)  # a view with a storage offset
    assert torch.equal(ck.window_attention(q, padded[:, 1:], v, (5, 5)), ref)


@pytest.mark.parametrize("shape,dtype", [
    ((1, 1, 4, 7, 2, 64), torch.float16),   # narrower than 8
    ((1, 1, 4, 16, 2, 24), torch.float16),  # head_dim not a multiple of 16
    ((1, 1, 4, 16, 2, 64), torch.float32),
])
def test_window_attention_unsupported_uses_eager(shape, dtype, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("the mps kernel does not support this call")

    monkeypatch.setattr("comfy_kitchen.backends.mps.window_attention", unexpected)
    q, k, v = _inputs(shape, 1, 2, dtype, "mps")
    ref = _ref_window_attention(q.cpu(), k.cpu(), v.cpu(), [(3, 3)], None, True, None)
    out = ck.window_attention(q, k, v, (3, 3)).cpu()
    assert_values_close(out.float(), ref.float(), 2e-2, 2e-2, name="window_attention[fallback]")
