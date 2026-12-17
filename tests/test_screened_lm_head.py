# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from comfy_kitchen.backends.nvrtc import (
    draft_lm_head_argmax,
    prepare_screened_lm_head,
    screened_lm_head_argmax,
    screened_lm_head_pass1,
    screened_lm_head_refine,
    static_audit_nvrtc_source,
)
from comfy_kitchen.backends.nvrtc.screened_lm_head_kernels import SCREENED_LM_HEAD_SRC
from comfy_kitchen.backends.nvrtc.w8a8_g32_dense_kernels import (
    quantize_weights_g32_i8,
    w8a8_g32_dp4a_dense_cpu,
    w8a8_g32_dp4a_dense_cuda,
)


def _prepare(w, bias, g32, **kwargs):
    if g32:
        q, amax, _ = quantize_weights_g32_i8(w)
        return prepare_screened_lm_head(q.view(torch.int32), amax, bias, **kwargs)
    return prepare_screened_lm_head(w, bias=bias, **kwargs)


def _full(x, h):
    if h.amax is None:
        return torch.nn.functional.linear(
            x, h.weight.to(x.dtype), h.bias.to(x.dtype) if h.bias is not None else None
        )
    dense = w8a8_g32_dp4a_dense_cuda if x.is_cuda else w8a8_g32_dp4a_dense_cpu
    return dense(x, h.weight, h.amax, h.bias)


def _check(x, h):
    scores = _full(x, h).float().flatten()
    s = screened_lm_head_pass1(x, h)
    assert (scores <= s.upper).all()
    assert s.lb <= scores.max()
    if not s.overflow:
        assert scores.argmax() in s.cand_ids[: s.cand_count]
    idx, value = screened_lm_head_refine(h, s)
    assert idx.shape == value.shape == (1, 1)
    assert idx.dtype == torch.int64 and value.dtype == torch.float32
    assert idx == scores.argmax()
    assert value == scores.max()
    return s


@pytest.mark.parametrize("g32", [False, True])
@pytest.mark.parametrize("k", [32, 96, 512, 2048])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_random_bounds_and_winners(g32, k, dtype):
    torch.manual_seed(214 + k)
    for i in range(12):
        w = torch.randn(73, k).bfloat16()
        w[0].zero_()
        bias = torch.randn(len(w)) if i % 2 else None
        h = _prepare(w, bias, g32, chunk_rows=11, max_candidates=9 if i % 3 else len(w))
        x = torch.randn(1, k).to(dtype)
        _check(x, h)


@pytest.mark.parametrize("g32", [False, True])
def test_proxy_residual_and_draft(g32):
    torch.manual_seed(511)
    w = torch.randn(127, 96).bfloat16()
    w[0].zero_()
    h = _prepare(w, torch.randn(len(w)), g32, chunk_rows=3)
    if g32:
        q = torch.stack([h.w_hat & 15, (h.w_hat >> 4) & 15], -1).double() - 7
        scale = h.amax.double().repeat_interleave(32, 1)
        p = q.reshape(w.shape) * scale / 7
        target = h.weight.double() * scale / 127
    else:
        p = h.w_hat.double() * h.scale[:, None]
        target = w.double()
    r = torch.linalg.vector_norm(target - p, dim=-1)
    assert h.w_hat.nbytes * 2 == h.weight.nbytes
    assert h.r_norm.dtype == torch.float32
    assert (h.r_norm.double() >= r).all()
    torch.testing.assert_close(h.r_norm.double(), r, atol=0, rtol=2e-7)
    x = torch.randn(1, 96).bfloat16()
    draft = draft_lm_head_argmax(x, h)
    assert draft.shape == (1, 1) and draft.dtype == torch.long
    assert draft == (x.double() @ p.T + h.bias).argmax()
    # The draft never touches the original weight rows.
    h.weight.zero_()
    assert draft_lm_head_argmax(x, h) == draft


@pytest.mark.parametrize("g32", [False, True])
@pytest.mark.parametrize("cap", [1, 4, 65])
def test_ties_overflow_and_reset(g32, cap):
    w = torch.zeros(65, 64, dtype=torch.bfloat16)
    w[61:, 1] = 1
    h = _prepare(w, None, g32, max_candidates=cap)
    x = torch.zeros_like(w[:1])
    for v, count in [(0, 65), (1, 4), (0, 65)]:
        x[0, 1] = v
        s = _check(x, h)
        assert s.cand_count == count
        assert bool(s.overflow) == (count > cap)
        assert draft_lm_head_argmax(x, h) == (61 if v else 0)


@pytest.mark.parametrize("g32", [False, True])
def test_adversarial_cancellation_outliers_and_rounded_bias(g32):
    torch.manual_seed(930)
    w = torch.randn(47, 128).bfloat16()
    w[:, :2] = 32000
    w[1] = w[0]
    w[1, -1] += 0.00390625
    bias = torch.zeros(len(w))
    bias[:2] = torch.tensor([200.0, 200.001])
    h = _prepare(w, bias, g32)
    for scale in (1e-30, 1e-4, 1, 1e25):
        x = torch.randn(1, 128).bfloat16()
        x[0, :2] = torch.tensor([1, -1]).bfloat16()
        _check(x * scale, h)


def test_draft_can_disagree_but_target_recovers():
    w = torch.zeros(11, 64, dtype=torch.bfloat16)
    w[:, 2] = 1000
    w[3, 0] = 1
    x = torch.zeros_like(w[:1])
    x[0, 0] = 1
    for cap in (1, 11):
        h = prepare_screened_lm_head(w, max_candidates=cap)
        assert draft_lm_head_argmax(x, h) == 0
        assert _check(x, h).overflow == (cap == 1)
        assert screened_lm_head_argmax(x, h)[0] == 3


@pytest.mark.parametrize("g32", [False, True])
def test_batch_and_single_survivor(g32):
    w = torch.eye(96, dtype=torch.bfloat16)
    h = _prepare(w, None, g32, max_candidates=1)
    x = w[67:73]
    assert _check(x[:1], h).cand_count == 1
    idx, value = screened_lm_head_argmax(x, h)
    expected = _full(x, h).float()
    assert torch.equal(idx, expected.argmax(-1, keepdim=True))
    assert torch.equal(value, expected.amax(-1, keepdim=True))


def test_invalid_packing_and_header_free_source():
    assert static_audit_nvrtc_source(SCREENED_LM_HEAD_SRC)["clean"]
    with pytest.raises(ValueError):
        prepare_screened_lm_head(torch.empty(1, 32, dtype=torch.int8))
    with pytest.raises(ValueError):
        prepare_screened_lm_head(torch.empty(1, 32, dtype=torch.int8), torch.ones(1, 2).half())
    with pytest.raises(ValueError):
        prepare_screened_lm_head(torch.empty(1, 32).bfloat16(), chunk_rows=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
@pytest.mark.parametrize("g32", [False, True])
def test_graph_replay_changes_winner_and_overflow(g32):
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        w = torch.eye(512, dtype=torch.bfloat16, device="cuda")
        h = _prepare(w, None, g32, max_candidates=2)
        x = w[:1].clone()

        def run():
            state = screened_lm_head_pass1(x, h)
            return (*screened_lm_head_refine(h, state), draft_lm_head_argmax(x, h), state.overflow)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            idx, value, draft, overflow = run()
        for row in [373, None, 13]:
            if row is None:
                x.zero_()
            else:
                x.copy_(w[row : row + 1])
            graph.replay()
            full = _full(x, h)
            assert idx == draft and idx == full.argmax() and value == full.max()
            assert bool(overflow) == (row is None)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


@pytest.mark.parametrize("g32", [False, True])
def test_extreme_input_forces_dense_evaluation(g32):
    w = torch.eye(64, dtype=torch.bfloat16)
    h = _prepare(w, None, g32)
    x = torch.zeros_like(w[:1])
    x[0, 37] = torch.finfo(torch.bfloat16).max
    state = screened_lm_head_pass1(x, h)
    assert state.overflow
    idx, score = screened_lm_head_refine(h, state)
    expected = _full(x, h).float()
    assert idx == expected.argmax() and score == expected.max()


@pytest.mark.parametrize("g32", [False, True])
def test_exhaustive_small_integer_inputs(g32):
    inputs = torch.cartesian_prod(*[torch.arange(-1, 2)] * 4)
    x = torch.nn.functional.pad(inputs, (0, 28)).bfloat16()
    w = x.flip(0)
    h = _prepare(w, None, g32, max_candidates=27)
    idx, value = screened_lm_head_argmax(x, h)
    full = _full(x, h).float()
    assert torch.equal(idx, full.argmax(-1, keepdim=True))
    assert torch.equal(value, full.amax(-1, keepdim=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA verification")
@pytest.mark.parametrize("g32", [False, True])
def test_graph_verify_full_precision_parity(g32):
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        torch.manual_seed(523)
        w = torch.randn(501, 2048, dtype=torch.bfloat16, device="cuda")
        w[0] = w[1]
        h = _prepare(w, None, g32, max_candidates=256)
        x = torch.randn_like(w[:6])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _full(x, h)
            screened_lm_head_argmax(x, h)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            idx, value = screened_lm_head_argmax(x, h)
        for rows in (w[:6], torch.randn_like(x), torch.zeros_like(x)):
            x.copy_(rows)
            graph.replay()
            full = _full(x, h).float()
            assert torch.equal(idx, full.argmax(-1, keepdim=True))
            assert torch.equal(value, full.amax(-1, keepdim=True))
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
