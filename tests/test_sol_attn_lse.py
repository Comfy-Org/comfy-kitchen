"""The Sol-Attn normalizer is in natural log units and original query order."""

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda, hip


requires_fused = pytest.mark.skipif(not ck.sol_attn_is_available(), reason="requires CUDA or HIP Sol-Attn")
devices = ["cpu", pytest.param("cuda", marks=requires_fused)]


def _check_lse(fn, q, k, v, expected, **kwargs):
    out, lse = fn(q, k, v, return_lse=True, **kwargs)
    assert torch.equal(out, fn(q, k, v, **kwargs))
    assert lse.is_contiguous() and lse.dtype == torch.float32
    # The fused kernels quantize both QK and the softmax weights.
    torch.testing.assert_close(lse, expected, atol=0.02 if q.is_cuda else 2e-5, rtol=0)


@pytest.mark.parametrize("device", devices)
def test_lse_uncentred_logits(device):
    """A key prefix, non-default scale and per-key bias all enter the normalizer."""
    g = torch.Generator(device=device).manual_seed(12)
    q, k, v = (torch.randn(2, 3, 139, 128, generator=g, device=device, dtype=torch.bfloat16)
               .mul_(0.5).transpose(1, 2) for _ in range(3))
    q = q[:, 9:]
    k[..., 0] += 16
    bias = torch.zeros(2, 139, device=device)
    bias[0, :16], bias[1, -5:] = 2, -torch.inf
    scores = q.float().transpose(1, 2) @ k.float().permute(0, 2, 3, 1)
    ref = (scores * 0.125 + bias[:, None, None]).logsumexp(-1)
    _check_lse(ck.sol_attn, q, k, v, ref, scale=0.125, key_bias=bias, q_offset=9, sink_blocks=[0, 3])


@pytest.mark.parametrize("device", devices)
def test_lse_fully_masked(device):
    q = torch.zeros(1, 64, 1, 128, device=device, dtype=torch.bfloat16)
    mask = torch.zeros(64, device=device, dtype=torch.bool)
    _, lse = ck.sol_attn(q, q, q, key_bias=mask, sink_blocks=[0, 1], return_lse=True)
    assert torch.isneginf(lse).all()


@pytest.mark.skipif(
    not ck.sol_attn_is_available(head_dim=256) or torch.version.hip is not None
    or torch.cuda.get_device_capability() not in ((7, 5), (8, 0)),
    reason="native FP32 Sol attention requires SM75 or SM80 with HD256",
)
def test_lse_fp32_hd256():
    # Constant keys isolate the centering shift. The FP32 queries lose low bits in BF16 staging.
    q = torch.zeros(2, 2, 128, 256, device="cuda", dtype=torch.float32).transpose(1, 2)
    q[..., 0] = 1 + torch.arange(512, device="cuda").view(2, 128, 2) / 512
    k = torch.zeros_like(q)
    k[..., 0] = 1024
    ref = q[..., 0].transpose(1, 2) * (1024 / 16) + torch.tensor(128, device="cuda").log()
    _check_lse(cuda.sol_attn, q, k, q, ref)
    order = torch.arange(127, -1, -1, device="cuda", dtype=torch.int32).expand_as(ref)
    _check_lse(cuda.sol_attn, q, k, q, ref, order=order)


def _constant_keys(device):
    # All keys of a head agree, so a block summary has exactly its live rows' mass.
    t = 8 * 64 + 13
    q = torch.zeros(2, t, 3, 128, device=device, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    q[..., 0] = (torch.arange(t, device=device)[:, None] % 17 - 8) / 4
    k[..., 0] = torch.tensor([[16, -24, 32], [-16, 8, 24]], device=device)[:, None, :]
    g = torch.Generator(device=device).manual_seed(7)
    v = torch.randn(q.shape, generator=g, device=device, dtype=q.dtype)
    score = (q[..., 0].float() * k[..., 0].float()).transpose(1, 2) * 128 ** -0.5
    return q, k, v, score


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("tail", [True, False])
def test_lse_counts_live_keys(device, tail):
    """At high tau the routed region is just the diagonal block and its two neighbours."""
    q, k, v, score = _constant_keys(device)
    t = q.size(1)
    start = torch.arange(t, device=device) // 64 * 64
    count = (start + 128).clamp(max=t) - (start - 64).clamp(min=0)
    if tail:
        count.fill_(t)
    _check_lse(ck.sol_attn, q, k, v, score + count.log(), tau=10.0, tail=tail)


@requires_fused
def test_lse_in_original_query_order():
    backend = hip if torch.version.hip else cuda
    q, k, v, score = _constant_keys("cuda")
    t = q.size(1)
    ref = score + torch.tensor(t, device="cuda").log()
    _check_lse(ck.sol_attn, q, k, v, ref, tau=10.0, key_order_from=64)

    # Vary the centred logits too. Keys are constant within each *reordered* block,
    # so the omitted blocks' summaries still reproduce the dense denominator.
    g = torch.Generator(device="cuda").manual_seed(17)
    order = torch.rand(score.shape, device="cuda", generator=g).argsort(-1)
    levels = (torch.arange(t, device="cuda") // 64 - 4).to(k.dtype)
    k[..., 1].transpose(1, 2).scatter_(2, order, levels.expand_as(order))
    q[..., 1] = q[..., 0]
    scores = q.float().transpose(1, 2) @ k.float().permute(0, 2, 3, 1)
    ref = (scores * 128 ** -0.5).logsumexp(-1)
    _check_lse(backend.sol_attn, q, k, v, ref, topk_ratio=0.2, order=order.int())


@requires_fused
def test_lse_with_spark_order():
    backend = hip if torch.version.hip else cuda
    g = torch.Generator(device="cuda").manual_seed(23)
    q = torch.randn(2, 525, 8, 128, device="cuda", generator=g, dtype=torch.float16)
    k, v = (torch.randn(2, 525, 1, 128, device="cuda", generator=g, dtype=q.dtype)
            .expand_as(q) for _ in range(2))
    order = backend.sol_key_order(q, k, 64)
    opts = {"topk_ratio": 0.2, "sink_blocks": [0, 1], "sink_q": [0, 1]}
    ref, ref_lse = backend.sol_attn(q, k.contiguous(), v.contiguous(), order=order, return_lse=True, **opts)
    out, lse = ck.sol_attn(q, k, v, key_order_from=64, return_lse=True, **opts)
    assert torch.equal(out, ref) and torch.equal(lse, ref_lse)


def test_lse_fake():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q = torch.empty(2, 3, 73, 128, dtype=torch.bfloat16).transpose(1, 2)
        out, lse = ck.sol_attn(q, q, q, return_lse=True, key_order_from=0)
        assert out.shape == q.shape and out.dtype == q.dtype and out.is_contiguous()
        assert lse.shape == (2, 3, 73) and lse.dtype == torch.float32 and lse.is_contiguous()
