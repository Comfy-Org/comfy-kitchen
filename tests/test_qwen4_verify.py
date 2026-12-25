# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Causal verification against repeated single-token decode."""

import pytest
import torch

from comfy_kitchen.registry import registry

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not registry.is_available("nvrtc_cuda"), reason="CUDA and NVRTC required"
        ),
    ),
]


def _op(name, device):
    return registry.get_implementation(name, backend=f"nvrtc_{device}")


def _check(actual, expected):
    assert actual.shape == expected.shape
    assert (actual.float() - expected.float()).abs().max().item() < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("m", [2, 4, 5, 8])
def test_gdn_all_prefixes(device, m):
    gen = torch.Generator().manual_seed(73)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16

    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    hk, hv, d = 2, 4, 128
    c = (2 * hk + hv) * d
    x = rand(1, m, c + 32)[..., :c]
    a, b = rand(1, m, 2 * hv).chunk(2, dim=-1)
    a_log, bias = rand(hv).float(), rand(hv).float()
    w, history = rand(c, 1, 4), rand(1, c, 3)
    state = rand(1, hv, d, d).float()
    conv = _op("qwen4_gdn_conv1d_step_bf16", device)
    step = _op("qwen4_gdn_decode_f32", device)
    verify = _op("qwen4_gdn_verify_causal_m", device)
    commit = _op("qwen4_gdn_commit_prefix", device)

    ref_history, ref_state = history.clone(), state.clone()
    y, inputs = verify(x, a, b, a_log, bias, w, history, state)
    assert torch.equal(history, ref_history)
    assert torch.equal(state, ref_state)
    assert sum(t.numel() for t in inputs) == m * (c + hk * d + hv * d + hv)
    for t in range(m):
        mixed = conv(x[:, t], ref_history, w)
        q, k, v = mixed.view(1, -1, d).split((hk, hk, hv), dim=1)
        expected = step(q, k, v, a[:, t], b[:, t], a_log, bias, ref_state)
        _check(y[:, t], expected)
        committed_history, committed_state = history.clone(), state.clone()
        commit(committed_history, committed_state, inputs, t + 1)
        _check(committed_history, ref_history)
        _check(committed_state, ref_state)
    for invalid in (0, m + 1):
        with pytest.raises(ValueError):
            commit(history, state, inputs, invalid)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("m", [2, 4, 5, 8])
@pytest.mark.parametrize("prefix", [0, 37])
def test_gqa_causal_window(device, m, prefix):
    gen = torch.Generator().manual_seed(24)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    q = torch.randn(8, m, 256, generator=gen).to(device=device, dtype=dtype).transpose(0, 1)
    k, v = torch.randn(2, 2, prefix + m + 9, 256, generator=gen).to(device=device, dtype=dtype)
    k[:, prefix + m :] = float("nan")
    v[:, prefix + m :] = float("nan")
    verify = _op("mt8_butterfly_gqa_verify_m", device)
    y = verify(q, k, v, torch.tensor([prefix], device=device, dtype=torch.int32))
    for t in range(m):
        length = prefix + t + 1
        if device == "cpu":
            keys = k[:, :length].repeat_interleave(4, dim=0)
            values = v[:, :length].repeat_interleave(4, dim=0)
            scores = (q[t, :, None] * keys).sum(-1) / 16
            expected = (scores.softmax(-1).unsqueeze(-1) * values).sum(1)
        else:
            expected = verify(q[t : t + 1], k, v, length - 1)[0]
            reference = _op("mt8_butterfly_gqa_verify_m", "cpu")(
                q[t : t + 1].float().cpu(), k.float().cpu(), v.float().cpu(), length - 1
            )
            torch.testing.assert_close(expected.float().cpu(), reference[0], atol=2e-4, rtol=0.005)
        _check(y[t], expected)


@pytest.mark.parametrize("device", DEVICES)
def test_batched_qsa_cache_updates(device):
    gen = torch.Generator().manual_seed(15)

    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=torch.bfloat16)

    norm = _op("qwen4_qsa_qknorm_rope_kv_bf16", device)
    index = _op("qwen4_qsa_indexer_update_step_bf16", device)
    q, k, v = rand(1, 8, 4 * 512), rand(1, 8, 512), rand(1, 8, 512)
    qw, kw = rand(256), rand(256)
    raw, weight = rand(1, 8, 64), rand(64)
    inv = rand(32).float()
    pos = torch.arange(3, 11, device=device, dtype=torch.int32)
    rope = (pos + 12)[:, None].expand(-1, 3)
    cs = rand(8, 2, 32).float()
    cache = [
        rand(1, 2, 12, 256),
        rand(1, 2, 12, 256),
        rand(1, 12, 64),
        torch.zeros(3, 12, device=device, dtype=torch.long),
        rand(1, 3, 64),
    ]
    ref = [t.clone() for t in cache]

    def run(buffers, rows):
        index(raw[:, rows], *buffers[2:], weight, inv, pos[rows], rope[rows])
        return norm(
            q[:, rows],
            k[:, rows],
            v[:, rows],
            qw,
            kw,
            cs[rows],
            *buffers[:2],
            pos[rows],
            num_heads=4,
            num_kv_heads=2,
            head_dim=256,
            rotary_dim=64,
            q_gate_split=True,
        )

    actual = run(cache, slice(None))
    steps = [run(ref, slice(t, t + 1)) for t in range(8)]
    for y, parts in zip(actual, zip(*steps, strict=True), strict=True):
        assert torch.equal(y, torch.cat(parts, dim=-2))
    for y, expected in zip(cache, ref, strict=True):
        assert torch.equal(y, expected)


@pytest.mark.skipif(not registry.is_available("nvrtc_cuda"), reason="CUDA and NVRTC required")
def test_verify_graph_replay_with_changing_inputs():
    verify = _op("qwen4_gdn_verify_causal_m", "cuda")
    commit = _op("qwen4_gdn_commit_prefix", "cuda")
    attention = _op("mt8_butterfly_gqa_verify_m", "cuda")

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    x, w = rand(1, 8, 1024), rand(1024, 1, 4)
    a, b, alog, bias = rand(1, 8, 4), rand(1, 8, 4), rand(4), rand(4)
    history, state = rand(1, 1024, 3), rand(1, 4, 128, 128).float()
    q, k, v = rand(8, 8, 256), rand(2, 64, 256), rand(2, 64, 256)
    prefix = torch.zeros(1, device="cuda", dtype=torch.int32)
    verify(x, a, b, alog, bias, w, history, state)
    attention(q, k, v, prefix)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y, inputs = verify(x, a, b, alog, bias, w, history, state)
        out = attention(q, k, v, prefix)
    commits = []
    for n in (1, 4, 8):
        update = torch.cuda.CUDAGraph()
        with torch.cuda.graph(update):
            commit(history, state, inputs, n)
        commits.append(update)

    for n, update in zip((1, 4, 8), commits, strict=True):
        prefix.fill_(n * 5)
        x.normal_()
        ref_hist, ref_state = history.clone(), state.clone()
        expected, ref_inputs = verify(x, a, b, alog, bias, w, ref_hist, ref_state)
        graph.replay()
        assert torch.equal(history, ref_hist) and torch.equal(state, ref_state)
        assert torch.equal(out, attention(q, k, v, n * 5))
        assert torch.equal(y, expected)
        commit(ref_hist, ref_state, ref_inputs, n)
        update.replay()
        assert torch.equal(history, ref_hist) and torch.equal(state, ref_state)
