# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused GatedDeltaNet decode kernels (snapshot and deferred-commit) against the eager stepwise chain."""

import pytest
import torch
from torch.nn import functional

import comfy_kitchen as ck
import comfy_kitchen.gated_delta as gated_delta_module
from tests.conftest import rel_err

B, HV, HK, DK, DV, HD, KS = 2, 4, 2, 128, 128, 256, 4
KEY_DIM = HK * DK
C = 2 * KEY_DIM + HV * DV
SCALE = DK ** -0.5
EPS = 1e-6


def _forbid_fallback(*args, **kwargs):
    raise AssertionError("gated_delta_rule unexpectedly fell back to torch")


def _conv_ref(proj, conv_state, w, b, seq):
    combined = torch.cat([conv_state, proj.transpose(1, 2)], dim=-1)
    # fp32 taps rounded once to the activation dtype before silu, the kernels' contract
    # (cuDNN rounds a bf16 conv the same way, MIOpen does not)
    y = functional.conv1d(combined.float(), w.float().reshape(C, 1, KS), b.float(), groups=C).to(proj.dtype)
    out = functional.silu(y)
    snaps = torch.stack([combined[:, :, 1 + s:1 + s + KS - 1] for s in range(seq - 1)]) if seq > 1 else None
    return out, combined[:, :, seq:].contiguous(), snaps


def _decode_ref(conv_out, x, w_a, w_b, dt_bias, g_decay, state, z, norm_w, seq):
    a = functional.linear(x, w_a)
    b = functional.linear(x, w_b)
    beta = b.sigmoid().reshape(B, seq, HV)
    g = (g_decay * functional.softplus(a.float() + dt_bias)).reshape(B, seq, HV).exp()
    query, key, value = conv_out.transpose(1, 2).split([KEY_DIM, KEY_DIM, HV * DV], dim=-1)
    rep = HV // HK
    q = functional.normalize(query.reshape(B, seq, HK, DK).float(), dim=-1).repeat_interleave(rep, dim=2) * SCALE
    k = functional.normalize(key.reshape(B, seq, HK, DK).float(), dim=-1).repeat_interleave(rep, dim=2)
    v = value.reshape(B, seq, HV, DV).float()
    outs, snaps = [], []
    for s in range(seq):
        state.mul_(g[:, s, :, None, None])
        kv_mem = torch.einsum("bhk,bhkv->bhv", k[:, s], state)
        delta = (v[:, s] - kv_mem) * beta[:, s, :, None]
        state.add_(torch.einsum("bhk,bhv->bhkv", k[:, s], delta))
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, s], state))
        if s < seq - 1:
            snaps.append(state.clone())
    out = torch.stack(outs, dim=1).to(x.dtype)
    out = functional.rms_norm(out.reshape(-1, DV), (DV,), norm_w, EPS) * functional.silu(z.reshape(-1, DV))
    return out.reshape(B, seq, HV, DV), (torch.stack(snaps) if snaps else None)


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((7, 5), True),
        ((7, 0), False),
        ((8, 0), True),
        ((8, 7), True),
        ((11, 0), True),
    ],
)
def test_gated_delta_capability_dispatch(monkeypatch, capability, expected):
    if getattr(torch.version, "hip", None):
        pytest.skip("compute capability does not gate the HIP path")
    ext = type("C", (), {"gated_delta_decode_fused": object(), "deltanet_conv_step": object()})()
    props = type("P", (), {"major": capability[0], "shared_memory_per_block_optin": 96 * 1024})()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: capability)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _index: props)
    monkeypatch.setattr(gated_delta_module._cuda_backend, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(gated_delta_module._cuda_backend, "_C", ext)
    gated_delta_module._device_optin.clear()
    assert gated_delta_module.is_available() is expected


@pytest.mark.parametrize("batch,seq", [(1, 0), (0, 3)])
def test_gated_delta_rule_empty_inputs(batch, seq, monkeypatch):
    monkeypatch.setattr(gated_delta_module, "rule_is_available", lambda *_args: True)
    query = torch.empty(batch, seq, 2, 4)
    key = torch.empty_like(query)
    value = torch.empty(batch, seq, 4, 3)
    g = torch.empty(batch, seq, 4)
    beta = torch.empty_like(g)
    initial_state = torch.randn(batch, 4, 4, 3)

    out, final_state = gated_delta_module.gated_delta_rule(
        query, key, value, g, beta, initial_state, output_final_state=True
    )
    assert out.shape == value.shape
    assert torch.equal(final_state, initial_state)
    if batch:
        assert final_state.data_ptr() != initial_state.data_ptr()

    out, final_state = gated_delta_module.gated_delta_rule(
        query, key, value, g, beta, output_final_state=True
    )
    assert out.shape == value.shape
    assert final_state.shape == initial_state.shape
    assert torch.count_nonzero(final_state) == 0


def test_gated_delta_rule_rejects_incompatible_heads():
    query = torch.empty(1, 1, 3, 4)
    key = torch.empty_like(query)
    value = torch.empty(1, 1, 4, 3)
    gates = torch.empty(1, 1, 4)

    with pytest.raises(ValueError, match="must be a multiple"):
        gated_delta_module.gated_delta_rule(query, key, value, gates, gates)


def test_gated_delta_rule_rejects_mismatched_shapes():
    query = torch.empty(1, 2, 2, 4)
    key = torch.empty(1, 1, 4, 4)
    value = torch.empty(1, 2, 4, 3)
    gates = torch.empty(1, 2, 4)

    with pytest.raises(ValueError, match="key shape"):
        gated_delta_module.gated_delta_rule(query, key, value, gates, gates)

    key = query
    wrong_g = torch.empty(1, 1, 8)
    with pytest.raises(ValueError, match="g shape"):
        gated_delta_module.gated_delta_rule(query, key, value, wrong_g, gates)

    wrong_beta = torch.empty(1, 1, 8)
    with pytest.raises(ValueError, match="beta shape"):
        gated_delta_module.gated_delta_rule(query, key, value, gates, wrong_beta)

    wrong_value = torch.empty(1, 1, 8, 3)
    with pytest.raises(ValueError, match="value batch and sequence"):
        gated_delta_module.gated_delta_rule(query, key, wrong_value, gates, gates)

    wrong_state = torch.empty(1, 4, 2, 6)
    with pytest.raises(ValueError, match="initial_state shape"):
        gated_delta_module.gated_delta_rule(query, key, value, gates, gates, wrong_state)


def test_gated_delta_rule_falls_back_for_gradients(monkeypatch):
    class NativeBackend:
        def gated_delta_rule(self, *args, **kwargs):
            raise AssertionError("gated_delta_rule should use the eager path when gradients are enabled")

    monkeypatch.setattr(gated_delta_module, "rule_is_available", lambda *_args: True)
    monkeypatch.setattr(gated_delta_module, "_hip_backend", NativeBackend())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    query = torch.randn(1, 4, 2, 8, device=device, requires_grad=True)
    key = torch.randn_like(query)
    value = torch.randn(1, 4, 4, 8, device=device)
    gates = torch.rand(1, 4, 4, device="cpu", requires_grad=True)

    out, _ = gated_delta_module.gated_delta_rule(query, key, value, gates, gates)
    assert out.requires_grad
    out.sum().backward()
    assert query.grad is not None
    assert gates.grad is not None


@pytest.mark.skipif(not ck.gated_delta_decode_is_available(), reason="fused DeltaNet decode kernels unavailable")
class TestDeltanetConvStep:
    @pytest.mark.parametrize("seq", [1, 4, 8])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_matches_conv1d(self, seq, dtype, seed):
        proj = torch.randn(B, seq, C, device="cuda", dtype=dtype)
        state = torch.randn(B, C, KS - 1, device="cuda", dtype=dtype)
        w = torch.randn(C, 1, KS, device="cuda", dtype=dtype) * 0.5
        b = torch.randn(C, device="cuda", dtype=dtype) * 0.1
        ref_out, ref_state, ref_snaps = _conv_ref(proj, state, w, b, seq)

        got_state = state.clone()
        snaps = torch.empty((seq - 1, B, C, KS - 1), device="cuda", dtype=dtype) if seq > 1 else None
        got = ck.deltanet_conv_step(proj, got_state, w, b, snaps)
        torch.cuda.synchronize()

        tol = 1e-5 if dtype == torch.float32 else 1e-2
        assert rel_err(got, ref_out) < tol
        assert torch.equal(got_state, ref_state)
        if seq > 1:
            assert torch.equal(snaps, ref_snaps)


@pytest.mark.skipif(not ck.gated_delta_decode_is_available(), reason="fused DeltaNet decode kernels unavailable")
class TestGatedDeltaDecodeFused:
    @pytest.mark.parametrize("seq", [1, 4, 8])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_matches_stepwise(self, seq, dtype, seed):
        conv_out = torch.randn(B, C, seq, device="cuda", dtype=dtype)
        x = torch.randn(B, seq, HD, device="cuda", dtype=dtype)
        w_a = torch.randn(HV, HD, device="cuda", dtype=dtype) * 0.05
        w_b = torch.randn(HV, HD, device="cuda", dtype=dtype) * 0.05
        dt_bias = torch.randn(HV, device="cuda")
        g_decay = -torch.rand(HV, device="cuda") - 0.5
        state = torch.randn(B, HV, DK, DV, device="cuda") * 0.1
        z = torch.randn(B, seq, HV * DV, device="cuda", dtype=dtype)
        norm_w = torch.rand(DV, device="cuda", dtype=dtype) + 0.5

        ref_state = state.clone()
        ref_out, ref_snaps = _decode_ref(conv_out, x, w_a, w_b, dt_bias, g_decay, ref_state, z, norm_w, seq)

        got_state = state.clone()
        snaps = torch.empty((seq - 1, B, HV, DK, DV), device="cuda") if seq > 1 else None
        got = ck.gated_delta_decode_fused(conv_out, x, w_a, w_b, dt_bias, g_decay, got_state, KEY_DIM, HK, SCALE,
                                          z, norm_w, EPS, snaps)
        torch.cuda.synchronize()

        # bf16: the gate projections are rounded to bf16 in both paths, but the dot order differs
        tol = 1e-5 if dtype == torch.float32 else 5e-3
        assert got.shape == (B, seq, HV, DV)
        assert rel_err(got.float(), ref_out.float()) < tol
        assert rel_err(got_state, ref_state) < tol
        if seq > 1:
            assert rel_err(snaps, ref_snaps) < tol

    def test_rejects_long_sequence(self):
        seq = 9
        conv_out = torch.randn(B, C, seq, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(B, seq, HD, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(HV, HD, device="cuda", dtype=torch.bfloat16)
        state = torch.zeros(B, HV, DK, DV, device="cuda")
        z = torch.zeros(B, seq, HV * DV, device="cuda", dtype=torch.bfloat16)
        norm_w = torch.ones(DV, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError):
            ck.gated_delta_decode_fused(conv_out, x, w, w, torch.zeros(HV, device="cuda"), -torch.ones(HV, device="cuda"),
                                        state, KEY_DIM, HK, SCALE, z, norm_w, EPS)


def _eager_step(proj, conv_state, w, b, x, w_a, w_b, dt_bias, g_decay, state, z, norm_w, seq):
    """One eager decode over seq tokens; conv_state and state are updated in place."""
    conv_out, new_conv_state, _ = _conv_ref(proj, conv_state, w, b, seq)
    conv_state.copy_(new_conv_state)
    out, _ = _decode_ref(conv_out, x, w_a, w_b, dt_bias, g_decay, state, z, norm_w, seq)
    return out


def _ctl(pending, parity, slots=None, parent=None, prog=None, device="cuda"):
    """Defaults describe a straight chain."""
    n = ck.gated_delta_slot_max
    t = torch.zeros(ck.gated_delta_ctl_ints, dtype=torch.int32)
    t[0], t[1] = pending, parity
    t[2:2 + n] = torch.tensor(list(slots) + list(range(len(slots), n)) if slots else list(range(n)), dtype=torch.int32)
    t[2 + n:2 + 2 * n] = torch.tensor(list(parent) + [-1] * (n - len(parent)) if parent else [r - 1 for r in range(n)],
                            dtype=torch.int32)
    t[2 + 2 * n:] = torch.tensor([r | 32 for r in range(n)], dtype=torch.int32)
    if prog:
        t[2 + 2 * n:2 + 2 * n + len(prog)] = torch.tensor(prog, dtype=torch.int32)
    return t.to(device)


def _deferred_devices():
    # the torch path on cpu always; the native kernels when a cuda device runs them
    return ["cpu"] + (["cuda"] if ck.gated_delta_deferred_is_available() else [])


@pytest.mark.parametrize("dev", _deferred_devices())
class TestGatedDeltaDeferred:
    # (tokens in the verify step, tokens the verifier accepted) per step; the
    # committed tokens of a step are the accepted drafts plus the correction
    STEPS = ((4, 0), (4, 3), (4, 1), (8, 5), (8, 2), (1, 0), (8, 7), (4, 0), (1, 0))

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_matches_eager_with_rollback(self, dev, dtype, seed):
        w = torch.randn(C, 1, KS, device=dev, dtype=dtype) * 0.5
        b = torch.randn(C, device=dev, dtype=dtype) * 0.1
        w_a = torch.randn(HV, HD, device=dev, dtype=dtype) * 0.05
        w_b = torch.randn(HV, HD, device=dev, dtype=dtype) * 0.05
        dt_bias = torch.randn(HV, device=dev)
        g_decay = -torch.rand(HV, device=dev) - 0.5
        norm_w = torch.rand(DV, device=dev, dtype=dtype) + 0.5
        conv_state = torch.randn(B, C, KS - 1, device=dev, dtype=dtype)
        state = torch.randn(B, HV, DK, DV, device=dev) * 0.1
        ref_conv_state, ref_state = conv_state.clone(), state.clone()

        qkv_buf, proj_buf, gates_buf, sumsq_buf = ck.gated_delta_deferred_buffers(B, C, HV, HK, dtype, torch.device(dev))
        ctl = torch.zeros((ck.gated_delta_ctl_ints,), dtype=torch.int32, device=dev)
        tol = 1e-5 if dtype == torch.float32 else 5e-3
        pending, parity = 0, 0
        for i, (seq, accepts) in enumerate(self.STEPS):
            proj = torch.randn(B, seq, C, device=dev, dtype=dtype)
            x = torch.randn(B, seq, HD, device=dev, dtype=dtype)
            z = torch.randn(B, seq, HV * DV, device=dev, dtype=dtype)

            ctl.copy_(_ctl(pending, parity, device=dev))
            ck.deltanet_conv_step_deferred(proj, conv_state, w, b, proj_buf, qkv_buf, ctl)
            got = ck.gated_delta_decode_deferred(x, w_a, w_b, dt_bias, g_decay, state, KEY_DIM, HK, SCALE,
                                                 z, norm_w, EPS, qkv_buf, gates_buf, sumsq_buf, ctl)
            # the kernel committed the previous step's accepted tokens: state must match the eager commit
            assert torch.equal(conv_state, ref_conv_state), f"step {i}: conv state"
            assert rel_err(state, ref_state) < tol, f"step {i}: recurrent state"

            # outputs of all seq tokens from the committed state, computed eagerly on a scratch copy
            ref_out = _eager_step(proj, ref_conv_state.clone(), w, b, x, w_a, w_b, dt_bias, g_decay,
                                  ref_state.clone(), z, norm_w, seq)
            # A fp32 reduction can straddle a BF16 rounding midpoint before normalization.
            assert rel_err(got.float(), ref_out.float()) < max(tol, torch.finfo(dtype).eps), f"step {i}: out"

            # eager commit of the accepted drafts + correction token
            pending = accepts + 1
            _eager_step(proj[:, :pending], ref_conv_state, w, b, x[:, :pending], w_a, w_b, dt_bias, g_decay,
                        ref_state, z[:, :pending], norm_w, pending)
            parity ^= 1

    # M = 8 "tree2s2": rows c(0), d1(1), d2(2) chain; a1(5), a2(6) runner-up siblings of d1;
    # b1(3), b2(4) runner-up siblings of d2 (rows numbered depth-first). Program: a chain row
    # commits, then the leaves hanging off it run against that state without committing.
    # Row 7 is padding: a disconnected root, evaluated before the committing rows.
    TREE_PARENT = (-1, 0, 1, 1, 1, 0, 0, -1)
    TREE_ACCEPTED = (0, 1, 4)
    TREE_PROG = (
        7,             # disconnected padding, never committed
        0 | 32,        # c: commit
        5,             # a1: leaf off c
        6,             # a2: leaf off c
        1 | 32,        # d1: commit
        3,             # b1: leaf off d1
        4,             # b2: leaf off d1
        2,             # d2: last chain row, nothing hangs off it
    )

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_tree_rows_and_path_commit(self, dev, dtype, seed):
        # Every row of a verify tree must equal the eager run of its own root-to-row token
        # sequence, and committing an accepted path (ctl slots) must equal running that
        # sequence alone.
        parent, prog = self.TREE_PARENT, self.TREE_PROG
        rows_n = len(parent)
        w = torch.randn(C, 1, KS, device=dev, dtype=dtype) * 0.5
        b = torch.randn(C, device=dev, dtype=dtype) * 0.1
        w_a = torch.randn(HV, HD, device=dev, dtype=dtype) * 0.05
        w_b = torch.randn(HV, HD, device=dev, dtype=dtype) * 0.05
        dt_bias = torch.randn(HV, device=dev)
        g_decay = -torch.rand(HV, device=dev) - 0.5
        norm_w = torch.rand(DV, device=dev, dtype=dtype) + 0.5
        conv_state = torch.randn(B, C, KS - 1, device=dev, dtype=dtype)
        state = torch.randn(B, HV, DK, DV, device=dev) * 0.1
        ref_conv_state, ref_state = conv_state.clone(), state.clone()
        qkv_buf, proj_buf, gates_buf, sumsq_buf = ck.gated_delta_deferred_buffers(B, C, HV, HK, dtype, torch.device(dev))
        ctl = torch.zeros((ck.gated_delta_ctl_ints,), dtype=torch.int32, device=dev)
        tol = 1e-5 if dtype == torch.float32 else 5e-3

        def run(proj, x, z, ctl_host):
            ctl.copy_(ctl_host)
            ck.deltanet_conv_step_deferred(proj, conv_state, w, b, proj_buf, qkv_buf, ctl)
            got = ck.gated_delta_decode_deferred(x, w_a, w_b, dt_bias, g_decay, state, KEY_DIM, HK, SCALE,
                                                 z, norm_w, EPS, qkv_buf, gates_buf, sumsq_buf, ctl)
            return got

        def path(r):
            rows = []
            while r >= 0:
                rows.append(r)
                r = parent[r]
            return rows[::-1]

        # step 0: plain verify of 4 tokens, accept 1 (commit 2) so the replay path is exercised too
        seq = 4
        proj = torch.randn(B, seq, C, device=dev, dtype=dtype)
        x = torch.randn(B, seq, HD, device=dev, dtype=dtype)
        z = torch.randn(B, seq, HV * DV, device=dev, dtype=dtype)
        run(proj, x, z, _ctl(0, 0, device=dev))
        _eager_step(proj[:, :2], ref_conv_state, w, b, x[:, :2], w_a, w_b, dt_bias, g_decay, ref_state, z[:, :2], norm_w, 2)

        # step 1: the tree
        proj = torch.randn(B, rows_n, C, device=dev, dtype=dtype)
        x = torch.randn(B, rows_n, HD, device=dev, dtype=dtype)
        z = torch.randn(B, rows_n, HV * DV, device=dev, dtype=dtype)
        got = run(proj, x, z, _ctl(2, 1, parent=parent, prog=prog, device=dev))
        assert torch.equal(conv_state, ref_conv_state), "tree step: conv state"
        assert rel_err(state, ref_state) < tol, "tree step: recurrent state"
        for r in range(rows_n):
            rows = path(r)
            ref = _eager_step(proj[:, rows], ref_conv_state.clone(), w, b, x[:, rows], w_a, w_b, dt_bias,
                              g_decay, ref_state.clone(), z[:, rows], norm_w, len(rows))
            assert rel_err(got[:, r].float(), ref[:, -1].float()) < tol, f"tree step: row {r}"

        # step 2: commit the accepted path c -> d1 -> b2 (rows 0, 1, 4), then verify 4 plain tokens
        accepted = list(self.TREE_ACCEPTED)
        _eager_step(proj[:, accepted], ref_conv_state, w, b, x[:, accepted], w_a, w_b, dt_bias, g_decay,
                    ref_state, z[:, accepted], norm_w, len(accepted))
        seq = 4
        proj = torch.randn(B, seq, C, device=dev, dtype=dtype)
        x = torch.randn(B, seq, HD, device=dev, dtype=dtype)
        z = torch.randn(B, seq, HV * DV, device=dev, dtype=dtype)
        got = run(proj, x, z, _ctl(len(accepted), 0, slots=accepted, device=dev))
        assert torch.equal(conv_state, ref_conv_state), "path commit: conv state"
        assert rel_err(state, ref_state) < tol, "path commit: recurrent state"
        ref_out = _eager_step(proj, ref_conv_state.clone(), w, b, x, w_a, w_b, dt_bias, g_decay,
                              ref_state.clone(), z, norm_w, seq)
        assert rel_err(got.float(), ref_out.float()) < tol, "path commit: out"


@pytest.mark.skipif(ck.gated_delta_slot_max < 16, reason="backend has eight deferred slots")
class TestGatedDeltaDeferred16(TestGatedDeltaDeferred):
    STEPS = ((16, 15), (16, 0), (8, 7), (16, 8), (4, 1), (16, 14), (1, 0))
    TREE_PARENT = (-1, 0, 1) + (1,) * 6 + (0,) * 7
    TREE_PROG = (0 | 32, 9, 10, 11, 12, 13, 14, 15, 1 | 32, 3, 4, 5, 6, 7, 8, 2)
    TREE_ACCEPTED = (0, 1, 8)


@pytest.mark.skipif(not ck.gated_delta_decode_is_available(), reason="fused DeltaNet decode kernels unavailable")
class TestGatedDeltaFusedLimits:
    def test_rejects_long_sequence(self):
        seq = 9
        conv_out = torch.randn(B, C, seq, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(B, seq, HD, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(HV, HD, device="cuda", dtype=torch.bfloat16)
        state = torch.zeros(B, HV, DK, DV, device="cuda")
        z = torch.zeros(B, seq, HV * DV, device="cuda", dtype=torch.bfloat16)
        norm_w = torch.ones(DV, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError):
            ck.gated_delta_decode_fused(conv_out, x, w, w, torch.zeros(HV, device="cuda"), -torch.ones(HV, device="cuda"),
                                        state, KEY_DIM, HK, SCALE, z, norm_w, EPS)


@pytest.mark.skipif(not ck.gated_delta_rule_is_available(), reason="gated_delta_rule kernel unavailable")
class TestGatedDeltaRule:
    @pytest.mark.parametrize("seq", [1, 10, 28, 64, 130])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("gqa", [False, True])
    @pytest.mark.parametrize("with_init", [False, True])
    def test_matches_reference(self, seq, dtype, gqa, with_init, seed, monkeypatch):
        hk = HK if gqa else HV
        q = torch.randn(B, seq, hk, DK, device="cuda", dtype=dtype)
        k = torch.randn(B, seq, hk, DK, device="cuda", dtype=dtype)
        v = torch.randn(B, seq, HV, DV, device="cuda", dtype=dtype)
        g = -torch.rand(B, seq, HV, device="cuda", dtype=torch.float32) * 0.5
        beta = torch.rand(B, seq, HV, device="cuda", dtype=dtype)
        init = torch.randn(B, HV, DK, DV, device="cuda", dtype=torch.float32) * 0.1 if with_init else None

        ref_out, ref_state = gated_delta_module._gated_delta_rule_torch(
            q, k, v, g, beta, initial_state=init, output_final_state=True
        )

        monkeypatch.setattr(gated_delta_module, "_gated_delta_rule_torch", _forbid_fallback)
        got_out, got_state = ck.gated_delta_rule(
            q, k, v, g, beta, initial_state=init, output_final_state=True
        )
        torch.cuda.synchronize()

        tol = 1e-4 if dtype == torch.float32 else 1.5e-2
        assert got_out.dtype == dtype
        assert got_state is not None and got_state.dtype == torch.float32
        assert rel_err(got_out.float(), ref_out.float()) < tol
        assert rel_err(got_state, ref_state) < tol

    def test_matches_qwen35_qkv_layout(self, seed, monkeypatch):
        batch, seq, hk, hv, dk, dv = 1, 130, 16, 32, 128, 128
        dtype = torch.bfloat16
        channels = 2 * hk * dk + hv * dv
        mixed = functional.silu(torch.randn(batch, channels, seq, device="cuda", dtype=dtype)).transpose(1, 2)
        query, key, value = mixed.split((hk * dk, hk * dk, hv * dv), dim=-1)
        query = query.reshape(batch, seq, hk, dk)
        key = key.reshape(batch, seq, hk, dk)
        value = value.reshape(batch, seq, hv, dv)
        g = -torch.rand(batch, seq, hv, device="cuda", dtype=torch.float32) * 0.5
        beta = torch.rand(batch, seq, hv, device="cuda", dtype=dtype)

        assert not query.is_contiguous() and not key.is_contiguous() and not value.is_contiguous()
        ref_out, ref_state = gated_delta_module._gated_delta_rule_torch(
            query, key, value, g, beta, output_final_state=True
        )

        monkeypatch.setattr(gated_delta_module, "_gated_delta_rule_torch", _forbid_fallback)
        got_out, got_state = ck.gated_delta_rule(query, key, value, g, beta, output_final_state=True)
        torch.cuda.synchronize()

        assert rel_err(got_out.float(), ref_out.float()) < 1.5e-2
        assert rel_err(got_state, ref_state) < 1.5e-2

    def test_no_final_state_returns_none(self, seed, monkeypatch):
        q = torch.randn(1, 28, HK, DK, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 28, HK, DK, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 28, HV, DV, device="cuda", dtype=torch.bfloat16)
        g = -torch.rand(1, 28, HV, device="cuda", dtype=torch.float32) * 0.5
        beta = torch.rand(1, 28, HV, device="cuda", dtype=torch.bfloat16)

        monkeypatch.setattr(gated_delta_module, "_gated_delta_rule_torch", _forbid_fallback)
        out, st = ck.gated_delta_rule(q, k, v, g, beta, output_final_state=False)
        assert out.shape == (1, 28, HV, DV)
        assert st is None

    def test_mixed_device_rejected_without_launch(self, seed):
        q = torch.randn(1, 8, HK, DK, device="cuda", dtype=torch.bfloat16)
        k_cpu = torch.randn(1, 8, HK, DK, device="cpu", dtype=torch.bfloat16)
        v = torch.randn(1, 8, HV, DV, device="cuda", dtype=torch.bfloat16)
        g = -torch.rand(1, 8, HV, device="cuda", dtype=torch.float32) * 0.5
        beta = torch.rand(1, 8, HV, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(1, 8, HV, DV, device="cuda", dtype=torch.bfloat16)
        assert gated_delta_module._hip_backend.gated_delta_rule(
            q, k_cpu, v, g, beta.float(), None, out, None, DK ** -0.5
        ) is False
        with pytest.raises(RuntimeError):
            ck.gated_delta_rule(q, k_cpu, v, g, beta)
