"""Independent Q/K orders and optional diagonal peak routing in Spark-Attn."""

import math

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda
from tests.conftest import requires_cuda_backend
from tests.test_sol_attn import _clustered_keys, _cos, _dense, _qkv


@pytest.mark.parametrize("layout", ["independent", "independent-max"])
def test_independent_dispatch(layout):
    """No silent fallback to an unordered eager call. The fake op preserves layout metadata."""
    kw = {"key_order_from": 64, "topk_ratio": 0.25, "spark_layout": layout}
    x = torch.zeros(1, 2, 256, 128, dtype=torch.bfloat16).transpose(1, 2)
    with pytest.raises(ck.NoCapableBackendError):
        ck.sol_attn(x, x, x, **kw)
    meta = x.to("meta")
    out = ck.sol_attn(meta, meta, meta, **kw)
    assert out.shape == x.shape and out.dtype == x.dtype and out.is_contiguous()


@pytest.mark.parametrize("bad", [
    {"spark_layout": "unknown"}, {"key_order_from": None}, {"key_order_from": 1},
    {"topk_ratio": 0}, {"topk_ratio": 1.1}, {"tail": False}, {"token_aug": 64},
    {"block_len": torch.ones(4, dtype=torch.int32)}, {"coarse_gate": torch.ones(1, 256, 1, 128)},
])
def test_bad_layout_before_reading_chunks(bad):
    def chunks():
        pytest.fail("invalid layout consumed the producer")

    kw = {"key_order_from": 64, "topk_ratio": 0.25, "spark_layout": "independent-max"} | bad
    x = torch.zeros(1, 256, 1, 128, dtype=torch.float16)
    with pytest.raises(ValueError):
        ck.sol_attn(x, x, x, **kw)
    with pytest.raises(ValueError):
        cuda.sol_attn_chunked(chunks, 256, 1, torch.empty(256, 32, 2, 2), (torch.ones(128),) * 2, **kw)


def test_independent_budget():
    p = {"NTB": 5}
    assert cuda._topk_budget(p, (0, 5), 0.1, independent=True) == 0
    assert cuda._topk_budget(p, (0, 4), 0.1, independent=True) == 1
    assert cuda._topk_budget(p, (1, 2), 1.0, independent=True) == 4


def _routing_case(dtype):
    """RMS of every input is 1, so the same fixture works through the fused producer."""
    t, h = 33 * 64 + 2, 2
    q = torch.ones(1, t, h, 128, dtype=dtype)
    q[:, 1::2, :, 1::2] = -1
    k = torch.ones_like(q)
    k[..., 0] = -1
    k[:, 3 * 64:5 * 64, :, 0] = 1  # K3 and K4 tie. Prefer K3.
    k[..., 1::2] = -q[..., 1::2]
    k[:, :, 1, 2] = -1              # opposite offsets test both directions of centering
    v = torch.randn(q.shape, generator=torch.Generator().manual_seed(23)).to(dtype)
    qw = torch.zeros(128, dtype=dtype)
    kw = torch.zeros_like(qw)
    qw[:4], kw[:4] = 1, torch.tensor([3, 18, 64, 1])

    # Q1 contains the original block 30. Send four of those tokens to K32/K31;
    # the last two beat K3 by 18 + 1 - 6 = 13 in log2 units before the -12
    # penalty. Q2's peak only wins by 18 - 1 - 6 = 11, so it must stay out.
    qo = torch.arange(t, dtype=torch.int32).expand(1, h, t).contiguous()
    ko = qo.clone()
    src = 30 * 64
    qo[..., 64:128], qo[..., src:src + 64] = qo[..., src:src + 64].clone(), qo[..., 64:128].clone()
    k[:, src + 2:src + 4, :, 1::2] *= -1
    k[:, 128:130, :, 1] *= -1
    for head, b in enumerate((32, 31)):
        order = ko[0, head]
        dst = b * 64
        order[src:src + 4], order[dst:dst + 4] = order[dst:dst + 4].clone(), order[src:src + 4].clone()
    return (q, k, v), (qw, kw), qo, ko


def _check_routes(ws, p, use_max):
    """One prefix sink plus exactly one winner, and the complementary summary mask."""
    n = p["NTB"]
    ws = ws.cpu()
    counts = ws[p["cnt"]:][:2 * n * 4].view(torch.int32).view(2, n)
    keys = ws[p["idx"]:][:2 * n * n * 2].view(torch.int16).view(2, n, n)
    bits = ws[p["tokBits"]:][:2 * n * 2 * 4].view(torch.int32).view(2, n, 2)
    assert (counts[:, 0] == n).all() and (counts[:, 1:] == 2).all()
    assert (keys[:, 0] == torch.arange(n)).all() and (keys[:, 1:, 0] == 0).all()
    winners = torch.full((2, n - 1), 3)
    if use_max:
        winners[:, 0] = torch.tensor([32, 31])
    assert (keys[:, 1:, 1] == winners).all()
    mask = (bits[..., 0].long() & 0xFFFFFFFF) | (bits[..., 1].long() << 32)
    assert (mask[:, 0] == 0).all()
    assert (mask[:, 1:] == (((1 << n) - 2) ^ (1 << winners))).all()


@requires_cuda_backend
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale_sign", [1, -1])
def test_cross_block_max_and_ties(monkeypatch, chunked, dtype, scale_sign):
    """Fix both permutations to isolate selection from the grouping algorithm."""
    inputs, weights, qo, ko = _routing_case(dtype)
    q, k, v = (x.cuda() for x in inputs)
    qw, kw = (x.cuda() for x in weights)
    # Negate K and scale together to preserve the expected routes. With a
    # negative scale the winning token has the smallest raw dot product.
    if scale_sign < 0:
        kw = -kw
    qo, ko = qo.cuda(), ko.cuda()
    _, t, h, _ = q.shape
    p = cuda._C.sol_attn_plan(1, t, h)
    wrap = cuda._wrap_for_dlpack
    workspace = None

    def capture(x):
        nonlocal workspace
        if x.dtype == torch.uint8 and x.numel() == p["total"]:
            workspace = x
        return wrap(x)

    monkeypatch.setattr(cuda, "_wrap_for_dlpack", capture)
    opts = {"key_order_from": 64, "sink_blocks": [0, 1], "sink_q": [0, 1],
            "topk_ratio": 1 / 33, "scale": scale_sign * math.log(2)}
    if chunked:
        monkeypatch.setattr(cuda, "_key_order_from_carriers",
                            lambda *args, queries=False: qo if queries else ko)
        packed = torch.cat([x.reshape(t, -1) for x in (q, k, v)], 1)
        freqs = torch.eye(2, device="cuda").expand(t, 32, 2, 2).contiguous()

        def run(layout):
            return ck.sol_attn_chunked(iter(packed.split(256)), t, h, freqs, (qw, kw),
                                        spark_layout=layout, **opts)[0]
    else:
        # Noncontiguous views exercise the original-row dot product's strides.
        q, k = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q * qw, k * kw))
        monkeypatch.setattr(cuda, "sol_key_order",
                            lambda a, b, start: qo if b.data_ptr() == q.data_ptr() else ko)

        def run(layout):
            return ck.sol_attn(q, k, v, spark_layout=layout, **opts)

    mean = run("independent")
    _check_routes(workspace, p, False)
    hybrid = run("independent-max")
    _check_routes(workspace, p, True)
    assert torch.isfinite(mean).all() and torch.isfinite(hybrid).all()
    # Check the scattered positions per head without depending on the last bit.
    changed = (hybrid.float() - mean.float()).norm(dim=-1) > 0.1 * mean.float().norm(dim=-1)
    expected = torch.zeros_like(changed)
    expected[:, 30 * 64:31 * 64] = True
    assert torch.equal(changed, expected)


@requires_cuda_backend
def test_staged_query_features():
    """Q carriers use [T,H,D] with no in-block row permutation or centering."""
    t, h, d = 201, 3, 128
    p = cuda._C.sol_attn_plan(1, t, h)
    ws = torch.empty(p["total"], dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(27)
    q8 = ws[p["qiP"]:][:t * h * d].view(torch.int8).view(t, h, d)
    q8.random_(-127, 128, generator=g)
    dirs = torch.randint(-127, 128, (h, 16, d), dtype=torch.int8, device="cuda", generator=g)
    scale = torch.rand(h, 16, device="cuda", generator=g)
    offset = torch.zeros_like(scale)
    feat = torch.empty(h, 129, 16, dtype=torch.int8, device="cuda")
    w = cuda._wrap_for_dlpack
    cuda._C.sol_group_features(w(ws), w(dirs), w(scale), w(offset), w(feat), 1, t, h, 1, 2,
                               torch.cuda.current_stream().cuda_stream, queries=True)
    projected = q8[64:192].transpose(0, 1).float() @ dirs.transpose(1, 2).float()
    ref = torch.nn.functional.normalize(projected * scale[:, None], dim=-1) * 127
    torch.testing.assert_close(feat[:, :128].float(), ref.round(), rtol=0, atol=1)


@requires_cuda_backend
def test_batched_all_sinks_and_single_candidate():
    q, k, v = _qkv(2, 4 * 64 + 9, 2)
    dense = _dense(q, k, v)
    for end in (4, 5):
        out = ck.sol_attn(q, k, v, key_order_from=0, sink_blocks=[0, end],
                          topk_ratio=0.1, spark_layout="independent-max")
        assert _cos(out, dense) > 0.995


@requires_cuda_backend
@pytest.mark.parametrize("chunked", [False, True])
def test_spark_planners(monkeypatch, chunked):
    """Shuffle Q independently of K. Each planner must cluster its own side."""
    t, h, shift = 64 * 32 + 9, 2, 137
    (q, k, v), labels = _clustered_keys(t, h, 12, 0.22, torch.Generator().manual_seed(53))
    q = q.roll(shift, 1)
    packed = torch.cat([x.reshape(t, -1) for x in (q, k, v)], 1)
    freqs = torch.eye(2, device="cuda").expand(1, t, 1, 32, 2, 2).contiguous()
    norm = (torch.full((128,), 0.5, dtype=q.dtype, device="cuda"),) * 2
    ck.rms_rope_split_half_(q, k, freqs, *norm, epsilon=1e-6, rot_dim=64)
    dense = _dense(q, k, v)

    def run(ratio, **kw):
        kw.update(sink_blocks=[0, 1], sink_q=[0, 1], key_order_from=64, topk_ratio=ratio)
        if chunked:
            return ck.sol_attn_chunked(iter(packed.split(256)), t, h, freqs, norm, **kw)
        return (ck.sol_attn(q, k, v, **kw),)

    for implicit, explicit in zip(run(0.25), run(0.25, spark_layout="q_reuse_k"), strict=True):
        assert torch.equal(implicit, explicit)

    orders = []
    group = cuda._group_rows

    def capture(feat, order, start, stored=False):
        group(feat, order, start, stored=stored)
        orders.append(order)

    monkeypatch.setattr(cuda, "_group_rows", capture)
    for layout in ("independent", "independent-max"):
        orders.clear()
        out, *stats = run(0.25, spark_layout=layout)
        assert torch.isfinite(out).all() and _cos(out[:, :64], dense[:, :64]) > 0.995
        raster = torch.arange(t, dtype=torch.int32, device="cuda").expand(h, t)
        for order, side in zip(orders, (labels, labels.roll(shift, 1)), strict=True):
            assert torch.equal(order[:, :64], raster[:, :64])
            assert torch.equal(order.sort(-1).values, raster)
            lab = side.gather(1, order[:, 64:-9].long()).view(h, -1, 64)
            purity = (lab == lab.mode(-1, keepdim=True).values).float().mean()
            assert purity > 0.5

        reuse = {}
        if chunked:
            km, vs = stats
            assert km.shape == vs.shape == (h, 128)
            assert torch.isfinite(km).all() and torch.isfinite(vs).all() and (vs > 0).all()
            reuse = {"kmean": km, "vscale": vs}
            # Warm statistics skip the bootstrap stage. A sparse budget
            # exercises peak correction, which is elided at 100%.
            warm = run(0.25, spark_layout=layout, **reuse)[0]
            assert torch.isfinite(warm).all() and _cos(warm[:, :64], dense[:, :64]) > 0.995
        full = run(1.0, spark_layout=layout, **reuse)[0]
        assert _cos(full, dense) > 0.995
