"""CUDA tests for the partition normalizer emitted by grouped Spark."""

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda


def _device(width):
    device = torch.device("cuda")
    if not ck.spark_attention_lse_is_available(device, width):
        pytest.skip(f"Spark with LSE is unavailable for head width {width}")
    return device


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [64, 96, 128, 256])
def test_grouped_spark_normalizer_restores_centering_and_query_order(dtype, width):
    device = _device(width)
    if dtype == torch.float32 and torch.cuda.get_device_capability(device) not in ((7, 5), (8, 0)):
        pytest.skip("FP32 Sol inputs require SM75 or SM80")
    # Constant, nonzero keys give the same logit for every key of each query.
    # Per-query logits still vary. This catches missing centering, a wrong log
    # base, wrong softmax scale, and LSE written in reordered query order.
    batch, rows, heads = 2, 257, 3
    scale = 0.125
    gen = torch.Generator(device=device).manual_seed(7)
    signs = torch.randint(0, 2, (batch, rows, heads, width), device=device, generator=gen)
    q = (2 * signs - 1).to(dtype)
    k = torch.full((batch, 1, heads, width), 0.25, dtype=dtype, device=device).expand_as(q)
    v = torch.full_like(q, -0.5)
    out, lse = ck.spark_attention_with_lse(q, k, v, topk_ratio=0.25, scale=scale)
    dense_lse = (q.double() * k.double()).sum(dim=-1).transpose(1, 2) * scale
    dense_lse += torch.tensor(rows, device=device, dtype=torch.float64).log()
    assert lse.dtype == torch.float32 and lse.shape == (batch, heads, rows)
    # The exact and summarized probabilities are quantized per tile.
    torch.testing.assert_close(lse.double(), dense_lse, rtol=0, atol=0.025)
    torch.testing.assert_close(out, v, rtol=0, atol=0.005)


@pytest.mark.parametrize("all_blocks", [False, True])
def test_same_operator_with_or_without_lse_and_composes_with_exact_text(all_blocks):
    width, length = 128, 259
    device = _device(width)
    gen = torch.Generator(device=device).manual_seed(11)
    q = torch.randint(-1, 2, (1, length, 2, width), device=device, generator=gen).half()
    # With one constant key/value per ordered block, every virtual key is an
    # exact representation of that block before kernel quantization.
    k = torch.randint(-1, 2, (1, 5, 2, width), device=device, generator=gen).half()
    v = torch.randint(-1, 2, k.shape, device=device, generator=gen).half()
    k, v = (t.repeat_interleave(64, dim=1)[:, :length] for t in (k, v))
    order = torch.arange(length, device=device, dtype=torch.int32).expand(1, 2, length).contiguous()
    lse = torch.empty((1, 2, length), dtype=torch.float32, device=device)
    routing = {"sink_blocks": [0, (length + 63) // 64]} if all_blocks else {"topk_ratio": 0.2}
    image = cuda.sol_attn(q, k, v, order=order, _lse=lse, **routing)
    plain = cuda.sol_attn(q, k, v, order=order, **routing)
    torch.testing.assert_close(image, plain, rtol=0, atol=0)
    torch.testing.assert_close(lse.double(), _scores(q, k).logsumexp(-1), rtol=0, atol=0.05)

    text_k = q[:, :9].contiguous()
    text_v = -text_k
    text_scores = _scores(q, text_k)
    text_lse = text_scores.logsumexp(-1)
    text = text_scores.softmax(-1) @ text_v.transpose(1, 2).double()
    image_weight = torch.sigmoid(lse.double() - text_lse).unsqueeze(-1)
    combined = image_weight * image.transpose(1, 2) + (1 - image_weight) * text
    dense = _scores(q, torch.cat((k, text_k), dim=1)).softmax(-1)
    dense = dense @ torch.cat((v, text_v), dim=1).transpose(1, 2).double()
    relative_rms = (combined - dense).square().mean().sqrt() / dense.square().mean().sqrt()
    assert relative_rms < 0.04


def _scores(q, k):
    return q.transpose(1, 2).double() @ k.transpose(1, 2).double().transpose(-1, -2) * q.shape[-1] ** -0.5



def test_spark_lse_rejects_all_blocks_as_a_topk_ratio():
    q = torch.empty(1, 64, 1, 128)
    with pytest.raises(ValueError, match="topk_ratio"):
        ck.spark_attention_with_lse(q, q, q, topk_ratio=1.0)


@pytest.mark.parametrize("width", [64, 96, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_lse_permutation_and_center_translation(width, dtype):
    """Translation is a metamorphic check of the actual quantized reduction.

    With binary-exact keys, a common key offset leaves centered carriers,
    routing, summary statistics and output unchanged. Only the absolute log
    mass moves. Use an explicit per-head nonidentity order to isolate the
    epilogue from the grouping planner.
    """
    device = _device(width)
    gen = torch.Generator(device=device).manual_seed(938)
    b, t, h = 2, 197, 2
    # Mixed magnitudes, exactly representable and with a ragged final block.
    q = torch.randint(-4, 5, (b, t, h, width), device=device, generator=gen).to(dtype)
    q[:, ::3] *= 2
    k = torch.randint(-4, 5, q.shape, device=device, generator=gen).to(dtype) * 0.125
    v = torch.randn(q.shape, device=device, generator=gen, dtype=dtype)
    order = torch.rand((b, h, t), device=device, generator=gen).argsort(-1).int().contiguous()
    # Grouped key centers are arithmetic means of block means. Choose a
    # binary-exact offset; rounding in centered carriers is allowed a small
    # tolerance here, independently of the dense approximation error.
    delta = torch.full((1, 1, h, width), 0.25, device=device, dtype=dtype)
    scale = width ** -0.5
    def run(keys):
        lse = torch.empty((b, h, t), device=device, dtype=torch.float32)
        out = cuda.sol_attn(q, keys, v, order=order, topk_ratio=0.25, scale=scale, _lse=lse)
        return out, lse
    out, lse = run(k)
    shifted, shifted_lse = run(k + delta)
    assert torch.isfinite(lse).all() and torch.isfinite(shifted_lse).all()
    # Reconstruct the query carrier's per-row scale, not the original query.
    qs = q.float().abs().amax(-1, keepdim=True).div(127).clamp_min(1e-8)
    qhat = (q.float() / qs).round().clamp(-127, 127) * qs
    expected = (qhat * delta.float()).sum(-1).transpose(1, 2) * scale
    torch.testing.assert_close(shifted_lse - lse, expected, rtol=0, atol=0.05)
    torch.testing.assert_close(shifted, out, rtol=0, atol=0.025)


def test_spark_nvtx_opt_in_and_balanced_ranges(monkeypatch):
    from contextlib import contextmanager

    events = []

    @contextmanager
    def fake_range(label):
        events.append(("enter", label))
        try:
            yield
        finally:
            events.append(("exit", label))

    monkeypatch.setattr(torch.cuda.nvtx, "range", fake_range)
    monkeypatch.setattr(cuda, "_SPARK_NVTX", False)
    with cuda._spark_profile_range("disabled"):
        pass
    assert events == []
    monkeypatch.setattr(cuda, "_SPARK_NVTX", True)
    with (
        pytest.raises(RuntimeError, match="intentional"),
        cuda._spark_profile_range("key_order"),
        cuda._spark_profile_range("feature_basis"),
    ):
        raise RuntimeError("intentional")
    assert events == [
        ("enter", "CK/Sol/key_order"), ("enter", "CK/Sol/feature_basis"),
        ("exit", "CK/Sol/feature_basis"), ("exit", "CK/Sol/key_order"),
    ]
