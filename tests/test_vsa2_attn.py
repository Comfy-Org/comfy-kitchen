"""VSA2 sparse attention.

The CUDA backend runs the fine branch on Sol-Attn's INT8 exact stage over the router's lists, so it is compared to
the full-precision eager definition by cosine similarity on the live rows. The eager definition reduces to plain
attention over the live tokens when every tile pair is kept and there is no gate, and its text rows always do.
"""

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends.cuda import _vsa2_router_scores
from comfy_kitchen.backends.eager.vsa2_attn import Layout, router_scores, router_select, top_pairs, vsa2_topk
from comfy_kitchen.backends.eager.vsa2_attn import vsa2_attn as vsa2_eager
from comfy_kitchen.exceptions import NoCapableBackendError

from .conftest import cuda_backend_available

pytestmark = pytest.mark.skipif(not cuda_backend_available(), reason="the compiled CUDA backend is required")

HD = 128


def _case(b, thw, text, h, seed=0):
    """Random bf16 q, k, v and gate in VSA2's layout, zero on the padding rows, and the layout's live rows."""
    lay = Layout(thw, text, torch.device("cuda"))
    live = (torch.arange(128, device="cuda") < lay.counts[:, None]).reshape(-1)
    g = torch.Generator(device="cuda").manual_seed(seed)

    def mk(s):
        x = torch.randn(b, lay.seq, h, HD, device="cuda", generator=g) * s
        return (x * live.view(1, -1, 1, 1)).to(torch.bfloat16)

    return lay, live, mk(0.5), mk(0.5), mk(1.0), mk(0.5)


def _cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return (torch.dot(a, b) / (a.norm() * b.norm())).item()


def _dense(q, k, v, live):
    """Plain attention over the live tokens, ``(B, S, H, D)`` fp32."""
    qq, kk, vv = (x[:, live].permute(0, 2, 1, 3).float() for x in (q, k, v))
    out = torch.nn.functional.scaled_dot_product_attention(qq, kk, vv, scale=HD ** -0.5).permute(0, 2, 1, 3)
    full = torch.zeros(q.shape, device=q.device)
    full[:, live] = out
    return full


# a short tile on every axis, a partial text block, no text, one tile, topk 0 (diagonal only)
CASES = [((9, 10, 21), 0, 3), ((13, 22, 39), 200, 5), ((5, 8, 16), 130, 0), ((4, 4, 8), 1, 1), ((21, 22, 39), 512, 8)]


@pytest.mark.parametrize("thw,text,topk", CASES)
def test_matches_eager_reference(thw, text, topk):
    lay, live, q, k, v, gate = _case(1, thw, text, 4)
    got = ck.vsa2_attn(q, k, v, gate, list(thw), text, topk)
    ref = vsa2_eager(q, k, v, gate, list(thw), text, topk)
    assert torch.isfinite(got[:, live].float()).all()
    assert _cos(got[:, live], ref[:, live]) > 0.998


@pytest.mark.parametrize("backend", ["cuda", "eager"])
def test_keeping_every_pair_without_gate_is_attention(backend):
    thw, text = (9, 10, 21), 200
    lay, live, q, k, v, _ = _case(1, thw, text, 2, seed=1)
    fn = ck.vsa2_attn if backend == "cuda" else vsa2_eager
    got = fn(q, k, v, None, list(thw), text, lay.video_tiles)
    assert _cos(got[:, live], _dense(q, k, v, live)[:, live]) > (0.999 if backend == "cuda" else 0.99999)


def test_text_rows_attend_everything():
    thw, text = (13, 22, 39), 300
    lay, live, q, k, v, gate = _case(1, thw, text, 2, seed=2)
    got = ck.vsa2_attn(q, k, v, gate, list(thw), text, 1)
    rows = torch.zeros_like(live)
    rows[:text] = True
    assert _cos(got[:, rows], _dense(q, k, v, live)[:, rows]) > 0.999


@pytest.mark.parametrize("thw,text,topk,dtype,s", [
    ((13, 22, 39), 200, 5, torch.bfloat16, 1.0),
    ((5, 8, 16), 130, 0, torch.float16, 1.0),
    ((21, 22, 39), 512, 8, torch.bfloat16, 1.0),
    ((13, 22, 39), 64, 5, torch.bfloat16, 16.0),   # peaked window softmax
])
def test_router_kernel_matches_eager(thw, text, topk, dtype, s):
    """The kernel's means are fp16, so pairs within 1 % of a head's threshold may fall either way (FastVideo's own
    criterion for its VSA2 kernel); every other pair must be selected alike."""
    lay, _, q, k, _, _ = _case(2, thw, text, 3, seed=6)
    q, k = (x.to(dtype) * s for x in (q, k))
    ref = router_scores(q, k, lay, HD ** -0.5)
    got = _vsa2_router_scores(q, k, lay, HD ** -0.5)
    n = lay.video_tiles
    flat = ref.flatten(2)
    thr = flat.topk(max(topk, 1) * n, dim=-1).values[..., -1:]
    clear = (flat - thr).abs() > 0.01 * thr
    assert torch.isfinite(got).all()
    assert not ((top_pairs(got, topk) != top_pairs(ref, topk)).flatten(2) & clear).any()


def test_router_keeps_the_budget_and_the_diagonal():
    thw, text, topk = (13, 22, 39), 64, 3
    lay, _, q, k, _, _ = _case(2, thw, text, 3, seed=3)
    select = router_select(q, k, lay, topk, HD ** -0.5)
    n = lay.video_tiles
    assert select.diagonal(dim1=-2, dim2=-1).all()
    counts = select.sum((-1, -2))
    assert (counts >= n * topk).all() and (counts <= n * topk + n).all()


def test_gate_none_drops_the_coarse_branch():
    thw, text = (9, 10, 21), 100
    _, live, q, k, v, gate = _case(1, thw, text, 2, seed=4)
    none = ck.vsa2_attn(q, k, v, None, list(thw), text, 2)
    zero = ck.vsa2_attn(q, k, v, torch.zeros_like(gate), list(thw), text, 2)
    assert torch.equal(none[:, live], zero[:, live])


@pytest.mark.parametrize("b", [2, 3])
def test_batch(b):
    thw, text = (9, 10, 21), 100
    _, live, q, k, v, gate = _case(b, thw, text, 2, seed=5)
    got = ck.vsa2_attn(q, k, v, gate, list(thw), text, 2)
    for i in range(b):
        alone = ck.vsa2_attn(*(x[i:i + 1].contiguous() for x in (q, k, v, gate)), list(thw), text, 2)
        assert _cos(got[i, live], alone[0, live]) > 0.9999


def test_wrong_layout_is_rejected():
    thw, text = (9, 10, 21), 100
    _, _, q, k, v, gate = _case(1, thw, text, 2)
    with pytest.raises(NoCapableBackendError, match="blocks"):
        ck.vsa2_attn(q, k, v, gate, list(thw), text + 128, 2)


def test_topk_from_sparsity():
    # FastVideo's compute_topk: ceil((1 - sparsity) * N_v), clamped to [1, N_v]
    assert vsa2_topk(0.9, 480) == 48
    assert vsa2_topk(0.9, 5) == 1
    assert vsa2_topk(0.0, 480) == 480
