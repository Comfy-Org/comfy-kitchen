"""VSA2 sparse attention: the fused backend, CUDA or HIP (fine branch on Sol-Attn's INT8 exact stage), against the
full-precision eager definition by cosine similarity, and the definition against plain attention."""

import math

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda as cuda_backend
from comfy_kitchen.backends import hip as hip_backend
from comfy_kitchen.backends import rdna1 as rdna1_backend
from comfy_kitchen.backends.eager.vsa2_attn import (
    Layout,
    router_scores,
    to_layout,
    top_pairs,
)
from comfy_kitchen.backends.eager.vsa2_attn import vsa2_attn as vsa2_eager
from comfy_kitchen.exceptions import NoCapableBackendError


def _fused_backend():
    """The compiled backend that owns vsa2_attn here."""
    if ck.list_backends().get("cuda", {}).get("available", False):
        return cuda_backend
    if rdna1_backend.is_available() and rdna1_backend.serves():
        return rdna1_backend
    if hip_backend.is_available() and hip_backend.has_wmma():
        return hip_backend
    return None


backend = _fused_backend()

pytestmark = pytest.mark.skipif(backend is None,
                                reason="a compiled CUDA, HIP, or RDNA1 backend with vsa2_attn is required")
_router_scores = backend._vsa2_router_scores if backend is not None else None

HD = 128


def _case(b, thw, text, h, seed=0):
    """The layout and random bf16 q, k, v and gate over its tokens, text first, then the video in raster order."""
    lay = Layout(thw, text, torch.device("cuda"))
    g = torch.Generator(device="cuda").manual_seed(seed)

    def mk(s):
        return (torch.randn(b, text + math.prod(thw), h, HD, device="cuda", generator=g) * s).to(torch.bfloat16)

    return lay, mk(0.5), mk(0.5), mk(1.0), mk(0.5)


def _rows(lay):
    """The input row at each layout row for inputs in token order, -1 for padding."""
    rows = torch.full((lay.seq,), -1, dtype=torch.int32, device="cuda")
    rows[lay.token_pos] = torch.arange(lay.token_pos.numel(), dtype=torch.int32, device="cuda")
    return rows


def _cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return (torch.dot(a, b) / (a.norm() * b.norm())).item()


def _dense(q, k, v):
    """Plain attention over the tokens, ``(B, T, H, D)`` fp32."""
    qq, kk, vv = (x.permute(0, 2, 1, 3).float() for x in (q, k, v))
    return torch.nn.functional.scaled_dot_product_attention(qq, kk, vv, scale=HD ** -0.5).permute(0, 2, 1, 3)


# a short tile on every axis, a partial text block, no text, one tile, topk 0 (diagonal only)
CASES = [((9, 10, 21), 0, 3), ((13, 22, 39), 200, 5), ((5, 8, 16), 130, 0), ((4, 4, 8), 1, 1), ((21, 22, 39), 512, 8)]


@pytest.mark.parametrize("thw,text,topk", CASES)
def test_matches_eager_reference(thw, text, topk):
    _, q, k, v, gate = _case(1, thw, text, 4)
    got = ck.vsa2_attn(q, k, v, gate, list(thw), text, topk)
    ref = vsa2_eager(q, k, v, gate, list(thw), text, topk)
    assert torch.isfinite(got.float()).all()
    assert _cos(got, ref) > 0.998


@pytest.mark.parametrize("backend", ["fused", "eager"])
def test_keeping_every_pair_without_gate_is_attention(backend):
    thw, text = (9, 10, 21), 200
    lay, q, k, v, _ = _case(1, thw, text, 2, seed=1)
    fn = ck.vsa2_attn if backend == "fused" else vsa2_eager
    got = fn(q, k, v, None, list(thw), text, lay.video_tiles)
    assert _cos(got, _dense(q, k, v)) > (0.999 if backend == "fused" else 0.99999)


def test_text_rows_attend_everything():
    thw, text = (13, 22, 39), 300
    _, q, k, v, gate = _case(1, thw, text, 2, seed=2)
    got = ck.vsa2_attn(q, k, v, gate, list(thw), text, 1)
    assert _cos(got[:, :text], _dense(q, k, v)[:, :text]) > 0.999


@pytest.mark.parametrize("thw,text,topk,dtype,s", [
    ((13, 22, 39), 200, 5, torch.bfloat16, 1.0),
    ((5, 8, 16), 130, 2, torch.float16, 1.0),
    ((13, 22, 39), 64, 5, torch.bfloat16, 16.0),   # peaked window softmax
])
def test_router_kernel_matches_eager(thw, text, topk, dtype, s):
    """The kernel's means are fp16, so pairs within 1 % of a head's threshold may fall either way."""
    lay, q, k, _, _ = _case(2, thw, text, 3, seed=6)
    q, k = (x.to(dtype) * s for x in (q, k))
    ref = router_scores(to_layout(q, lay.token_pos, lay), to_layout(k, lay.token_pos, lay), lay, HD ** -0.5)
    got = _router_scores(q, k, _rows(lay), lay, HD ** -0.5)
    n = lay.video_tiles
    flat = ref.flatten(2)
    thr = flat.topk(topk * n, dim=-1).values[..., -1:]
    clear = (flat - thr).abs() > 0.01 * thr
    assert torch.isfinite(got).all()
    assert not ((top_pairs(got, topk) != top_pairs(ref, topk)).flatten(2) & clear).any()


def test_router_keeps_the_budget_and_the_diagonal():
    thw, text, topk = (13, 22, 39), 64, 3
    lay, q, k, _, _ = _case(2, thw, text, 3, seed=3)
    q, k = (to_layout(x, lay.token_pos, lay) for x in (q, k))
    select = top_pairs(router_scores(q, k, lay, HD ** -0.5), topk)
    n = lay.video_tiles
    assert select.diagonal(dim1=-2, dim2=-1).all()
    counts = select.sum((-1, -2))
    assert (counts >= n * topk).all() and (counts <= n * topk + n).all()


def test_gate_covers_the_leading_rows():
    thw, text = (9, 10, 21), 100
    _, q, k, v, gate = _case(1, thw, text, 2, seed=7)
    m = gate.shape[1] // 3
    short = ck.vsa2_attn(q, k, v, gate[:, :m], list(thw), text, 2)
    padded = ck.vsa2_attn(q, k, v, torch.cat([gate[:, :m], torch.zeros_like(gate[:, m:])], 1), list(thw), text, 2)
    assert torch.equal(short, padded)


@pytest.mark.parametrize("backend", ["fused", "eager"])
def test_token_order_permutes_the_rows(backend):
    thw, text = (9, 10, 21), 100
    _, q, k, v, gate = _case(1, thw, text, 2, seed=8)
    perm = torch.randperm(q.shape[1], device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    fn = ck.vsa2_attn if backend == "fused" else vsa2_eager
    got = fn(*(x[:, perm] for x in (q, k, v, gate)), list(thw), text, 2, token_order=perm.int())
    assert torch.equal(got, fn(q, k, v, gate, list(thw), text, 2)[:, perm])


def test_batch():
    thw, text = (9, 10, 21), 100
    _, q, k, v, gate = _case(2, thw, text, 2, seed=5)
    got = ck.vsa2_attn(q, k, v, gate, list(thw), text, 2)
    for i in range(2):
        alone = ck.vsa2_attn(*(x[i:i + 1].contiguous() for x in (q, k, v, gate)), list(thw), text, 2)
        assert _cos(got[i], alone[0]) > 0.9999


def test_wrong_layout_is_rejected():
    thw, text = (9, 10, 21), 100
    _, q, k, v, gate = _case(1, thw, text, 2)
    with pytest.raises(NoCapableBackendError, match="tokens"):
        ck.vsa2_attn(q, k, v, gate, list(thw), text + 128, 2)
