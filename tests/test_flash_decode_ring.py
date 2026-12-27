import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen import flash_attention as attention


def reference(q, k, v, ends, window, causal):
    batch, heads, rows, dim = q.shape
    groups = heads // k.shape[1]
    out = torch.zeros(batch, rows, heads * dim, device=q.device, dtype=q.dtype)
    lse = torch.full((batch, heads, rows), float("-inf"), device=q.device)
    for b, end in enumerate(ends):
        for r in range(rows):
            limit = end - rows + r + 1 if causal else end
            positions = list(range(max(0, limit - window), max(0, limit)))
            if not positions:
                continue
            slots = torch.tensor([p % k.shape[2] for p in positions], device=q.device)
            keys = k[b, :, slots].repeat_interleave(groups, 0).float()
            values = v[b, :, slots].repeat_interleave(groups, 0).float()
            scores = (q[b, :, r, None].float() * keys).sum(-1) * dim ** -0.5
            out[b, r] = (scores.softmax(-1)[..., None] * values).sum(1).flatten()
            lse[b, :, r] = scores.logsumexp(-1)
    return out, lse


@pytest.mark.skipif(not ck.flash_attention_decode_gqa_is_available(), reason="requires native BF16 decode")
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("rows", [1, 3, 8, 16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("splits", [1, 5, 32])
@pytest.mark.parametrize("batch,heads,kv_heads", [(1, 32, 2), (2, 8, 2)])
def test_ring_decode(monkeypatch, head_dim, rows, causal, splits, batch, heads, kv_heads):
    torch.manual_seed(42)
    window, capacity = 241, 257
    q = torch.randn(batch, rows, heads, head_dim, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(batch, kv_heads, capacity, head_dim + 8, device="cuda", dtype=q.dtype)[..., :head_dim]
    v = torch.randn(batch, kv_heads, capacity, head_dim + 8, device="cuda", dtype=q.dtype)[..., :head_dim]
    monkeypatch.setattr(attention, "_num_splits", lambda *args: splits)
    monkeypatch.setattr(attention, "_decode_gqa_torch", lambda *args: pytest.fail("native ring decode fell back to torch"))
    for end in (rows, 127, window - 1, window, window + 1, capacity - 1, capacity, capacity + 1,
                2 * capacity + 15, 4 * capacity + 3, capacity - 13, rows):
        ends = [end + b for b in range(batch)]
        lengths = torch.tensor(ends, dtype=torch.int32, device="cuda")
        out, lse = ck.flash_attention_decode_gqa(q, k, v, lengths, True, causal, window)
        expected, expected_lse = reference(q, k, v, ends, window, causal)
        torch.testing.assert_close(out, expected, atol=3e-3, rtol=1e-2)
        torch.testing.assert_close(lse, expected_lse, atol=1e-3, rtol=1e-4)


@pytest.mark.skipif(not ck.flash_attention_decode_gqa_is_available(), reason="requires native BF16 decode")
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("rows", [1, 8, 16])
def test_ring_graph_fill_wrap_rollback(monkeypatch, head_dim, rows):
    torch.manual_seed(42)
    window, capacity = 2048, 2064
    q = torch.randn(1, 32, rows, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2, capacity, head_dim, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = torch.full((1,), rows, dtype=torch.int32, device="cuda")
    monkeypatch.setattr(attention, "_decode_gqa_torch", lambda *args: pytest.fail("native ring decode fell back to torch"))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ck.flash_attention_decode_gqa(q, k, v, lengths, window=window)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = ck.flash_attention_decode_gqa(q, k, v, lengths, return_lse=True, window=window)
    for end in (rows, 256, 2047, 2048, 2049, 2063, 2064, 2065, 8257, 2057, 32):
        lengths.fill_(end)
        graph.replay()
        expected, expected_lse = reference(q, k, v, [end], window, True)
        torch.testing.assert_close(out, expected, atol=3e-3, rtol=1e-2)
        torch.testing.assert_close(lse, expected_lse, atol=1e-3, rtol=1e-4)


def test_ring_torch_reference():
    torch.manual_seed(42)
    q = torch.randn(2, 8, 8, 32)
    k = torch.randn(2, 2, 40, 32)
    v = torch.randn_like(k)
    lengths = torch.tensor([23, 91], dtype=torch.int32)
    out, lse = ck.flash_attention_decode_gqa(q, k, v, lengths, True, True, 32)
    expected, expected_lse = reference(q, k, v, [23, 91], 32, True)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(lse, expected_lse)
