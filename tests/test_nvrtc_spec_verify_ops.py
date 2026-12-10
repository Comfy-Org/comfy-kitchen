# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side compute_120 PTX compile, CPU parity, and sm_120 gating tests for speculative verification."""

from __future__ import annotations

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends.nvrtc.runtime import (
    audit_ptx_text,
    nvrtc_compile_to_ptx,
    probe_nvrtc_available,
    static_audit_nvrtc_source,
)
from comfy_kitchen.backends.nvrtc.spec_verify_kernels import (
    SPEC_VERIFY_KERNEL_NAMES,
    SPEC_VERIFY_NVRTC_KERNELS_SRC,
    _ensure_aligned_contiguous,
    _philox4x32_10_u0_py,
)
from comfy_kitchen.exceptions import NoCapableBackendError


def test_spec_verify_source_static_audit_clean() -> None:
    stats = static_audit_nvrtc_source(SPEC_VERIFY_NVRTC_KERNELS_SRC)
    assert stats["header_free"] is True
    assert stats["clean"] is True
    assert stats["threadfence_count"] == 0
    assert stats["pdl_count"] == 0


def test_spec_verify_host_side_compute_120_ptx_compile_and_audit() -> None:
    import ctypes
    from comfy_kitchen.backends.nvrtc.runtime import _load_nvrtc_lib

    ok, reason = probe_nvrtc_available()
    if not ok:
        pytest.skip(f"NVRTC unavailable on host: {reason}")
    maj, minor = ctypes.c_int(0), ctypes.c_int(0)
    lib = _load_nvrtc_lib()
    if lib.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minor)) == 0 and (maj.value, minor.value) < (12, 8):
        pytest.skip(f"Host libnvrtc {maj.value}.{minor.value} < 12.8 does not support compute_120")
    ptx, _ = nvrtc_compile_to_ptx(SPEC_VERIFY_NVRTC_KERNELS_SRC, "spec_verify_sm120_ops.cu", "compute_120")
    for kname in SPEC_VERIFY_KERNEL_NAMES:
        assert f".entry {kname}" in ptx, f"Missing kernel entry {kname} in compute_120 PTX"
    ptx_audit = audit_ptx_text(ptx)
    assert ptx_audit["ptx_pdl_count"] == 0
    assert ptx_audit["f2i_f16_count"] == 0
    assert ptx_audit["ptx_f2i_u8_count"] == 0
    assert ptx_audit["ptx_rsqrt_approx_count"] == 0
    assert ptx_audit["ptx_tanh_approx_count"] == 0


def test_zero_mat_spec_verify_cpu_parity_and_sparse_miss() -> None:
    torch.manual_seed(104)
    c, k, v = 2, 4, 32
    tl = torch.randn(c, k, v, dtype=torch.bfloat16)
    dl = tl.clone()
    draft_toks = tl.argmax(dim=-1).to(torch.int32)

    # Identical target and draft logits -> accept_prob == 1.0, all K accepted, resampled_tok == -1
    res = ck.zero_mat_spec_verify(tl, dl, draft_toks, temperature=1.0, top_p=0.95, seed=12345)
    assert torch.equal(res["accept_flags"], torch.ones((c, k), dtype=torch.uint8))
    assert torch.equal(res["acc_count"], torch.full((c,), k, dtype=torch.int32))
    assert torch.equal(res["resampled_tok"], torch.full((c,), -1, dtype=torch.int32))

    # Default seed=None draws a non-constant seed and succeeds
    res_auto = ck.zero_mat_spec_verify(tl, dl, draft_toks, temperature=1.0, top_p=0.95)
    assert torch.equal(res_auto["acc_count"], torch.full((c,), k, dtype=torch.int32))

    # Sparse miss at pos=1 forces rejection at pos=1 and resamples a valid token in [0, V)
    miss = torch.zeros((c, k), dtype=torch.uint8)
    miss[0, 1] = 1
    res_miss = ck.zero_mat_spec_verify(tl, dl, draft_toks, q_is_sparse_miss=miss, temperature=1.0, top_p=1.0, seed=7)
    assert res_miss["accept_flags"][0, 1].item() == 0
    assert res_miss["acc_count"][0].item() == 1
    assert 0 <= int(res_miss["resampled_tok"][0].item()) < v
    assert int(res_miss["resampled_tok"][1].item()) == -1

    # Invalid q_is_sparse_miss shape must be rejected
    with pytest.raises(NoCapableBackendError):
        ck.zero_mat_spec_verify(tl, dl, draft_toks, q_is_sparse_miss=torch.zeros((c,), dtype=torch.uint8), seed=7)

    # Philox uniform helper strictly in (0, 1)
    for idx in range(64):
        u = _philox4x32_10_u0_py(idx, 0, 0, 0, 123, 456)
        assert 0.0 < u < 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zero_mat_spec_verify_gated_on_pre_sm120_cuda() -> None:
    cc = torch.cuda.get_device_capability(0)
    if cc >= (12, 0):
        pytest.skip("Host GPU is sm_120+; pre-Blackwell gating test applies to < sm_120")

    # zero_mat_spec_verify MUST be gated by min_compute_capability=(12, 0) on pre-sm_120
    # and MUST NOT silently fall back to nvrtc_cpu.
    tl = torch.randn(1, 4, 32, device="cuda", dtype=torch.bfloat16)
    dl = torch.randn(1, 4, 32, device="cuda", dtype=torch.bfloat16)
    dt = torch.zeros(1, 4, device="cuda", dtype=torch.int32)
    with pytest.raises(NoCapableBackendError):
        ck.zero_mat_spec_verify(tl, dl, dt)


def test_zero_mat_spec_verify_alignment_and_numerical_regressions() -> None:
    # 1. _ensure_aligned_contiguous fixes 2-byte misaligned contiguous BF16 view
    buf = torch.randn(65, dtype=torch.bfloat16)
    misaligned = buf[1:].view(1, 1, 64)
    assert misaligned.is_contiguous()
    assert misaligned.data_ptr() % 16 != 0
    aligned = _ensure_aligned_contiguous(misaligned, 16)
    assert aligned.is_contiguous()
    assert aligned.data_ptr() % 16 == 0
    assert torch.equal(aligned, misaligned)

    # 2. Spec verify top-p tie-break (8 equal logits, top_p=0.5 keeps exactly tokens 0..3)
    tl_tie = torch.zeros((1, 8, 8), dtype=torch.bfloat16)
    dl_tie = torch.zeros((1, 8, 8), dtype=torch.bfloat16)
    dt_tie = torch.arange(8, dtype=torch.int32).view(1, 8)
    res_tie = ck.zero_mat_spec_verify(tl_tie, dl_tie, dt_tie, temperature=1.0, top_p=0.5, seed=42)
    assert torch.allclose(res_tie["accept_prob"][0, :4], torch.ones(4))
    assert torch.allclose(res_tie["accept_prob"][0, 4:], torch.zeros(4))

    # 3. Spec verify shift invariance (target=0, draft=2**26, top_p=1.0 -> accept_prob=1.0)
    tl_sh = torch.zeros((1, 1, 8), dtype=torch.bfloat16)
    dl_sh = torch.full((1, 1, 8), float(2**26), dtype=torch.bfloat16)
    dt_sh = torch.zeros((1, 1), dtype=torch.int32)
    res_sh = ck.zero_mat_spec_verify(tl_sh, dl_sh, dt_sh, temperature=1.0, top_p=1.0, seed=42)
    assert res_sh["accept_prob"][0, 0].item() == pytest.approx(1.0, abs=1e-5)

    # 4. Out-of-range int64 draft_tok_id (2**32) is rejected (not wrapped to 0)
    dt_oob = torch.tensor([[1 << 32]], dtype=torch.int64)
    res_oob = ck.zero_mat_spec_verify(tl_sh, tl_sh, dt_oob, temperature=1.0, top_p=1.0, seed=42)
    assert res_oob["accept_flags"][0, 0].item() == 0
    assert res_oob["accept_prob"][0, 0].item() == 0.0

    # 5. Live sm_120 CUDA parity for all regressions when running on Blackwell
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (12, 0):
        res_tie_g = ck.zero_mat_spec_verify(
            tl_tie.cuda(), dl_tie.cuda(), dt_tie.cuda(), temperature=1.0, top_p=0.5, seed=42
        )
        assert torch.allclose(res_tie_g["accept_prob"].cpu(), res_tie["accept_prob"], atol=1e-4)

        res_sh_g = ck.zero_mat_spec_verify(
            tl_sh.cuda(), dl_sh.cuda(), dt_sh.cuda(), temperature=1.0, top_p=1.0, seed=42
        )
        assert res_sh_g["accept_prob"][0, 0].item() == pytest.approx(1.0, abs=1e-5)

        res_oob_g = ck.zero_mat_spec_verify(
            tl_sh.cuda(), tl_sh.cuda(), dt_oob.cuda(), temperature=1.0, top_p=1.0, seed=42
        )
        assert res_oob_g["accept_flags"][0, 0].item() == 0

        # Spec verify grid.x flattening for C=65536, K=1, V=8
        tl_big = torch.zeros((65536, 1, 8), device="cuda", dtype=torch.bfloat16)
        dl_big = torch.zeros((65536, 1, 8), device="cuda", dtype=torch.bfloat16)
        dt_big = torch.zeros((65536, 1), device="cuda", dtype=torch.int32)
        res_big = ck.zero_mat_spec_verify(tl_big, dl_big, dt_big, temperature=1.0, top_p=1.0, seed=7)
        assert res_big["accept_flags"].shape == (65536, 1)
        assert int(res_big["accept_flags"][-1, 0].item()) == 1


def test_spec_verify_exact_cutoff_tail_and_sparse_miss_regressions() -> None:
    # 1. Exact BF16 cutoff logit: [0, 2**-13, -10...] with top_p=0.4 keeps ONLY token 1 (not token 0)
    tl_close = torch.tensor(
        [[[0.0, float(2**-13), -10.0, -10.0, -10.0, -10.0, -10.0, -10.0]]],
        dtype=torch.bfloat16,
    )
    dl_close = torch.zeros_like(tl_close)
    dt_tok0 = torch.tensor([[0]], dtype=torch.int32)
    dt_tok1 = torch.tensor([[1]], dtype=torch.int32)
    cpu_0 = ck.zero_mat_spec_verify(tl_close, dl_close, dt_tok0, temperature=1.0, top_p=0.4, seed=11)
    cpu_1 = ck.zero_mat_spec_verify(tl_close, dl_close, dt_tok1, temperature=1.0, top_p=0.4, seed=11)
    assert int(cpu_0["accept_flags"][0, 0].item()) == 0
    assert int(cpu_0["resampled_tok"][0].item()) == 1
    assert int(cpu_1["accept_flags"][0, 0].item()) == 1

    # 2. Tail mass > 20 below max: V=131072, one logit at 0 and rest at -21, top_p=0.99995
    # Draft ID 1 is inside the nucleus; draft ID 131071 (last tail ID) MUST be rejected.
    tl_tail = torch.full((1, 1, 131072), -21.0, dtype=torch.bfloat16)
    tl_tail[0, 0, 0] = 0.0
    dl_tail = torch.full((1, 1, 131072), -21.0, dtype=torch.bfloat16)
    dl_tail[0, 0, 0] = 0.0
    dt_tail = torch.tensor([[1]], dtype=torch.int32)
    dt_tail_last = torch.tensor([[131071]], dtype=torch.int32)
    cpu_tail = ck.zero_mat_spec_verify(tl_tail, dl_tail, dt_tail, temperature=1.0, top_p=0.99995, seed=13)
    assert cpu_tail["accept_prob"][0, 0].item() > 0.99
    cpu_tail_last = ck.zero_mat_spec_verify(tl_tail, dl_tail, dt_tail_last, temperature=1.0, top_p=0.99995, seed=13)
    assert int(cpu_tail_last["accept_flags"][0, 0].item()) == 0
    assert float(cpu_tail_last["accept_prob"][0, 0].item()) == 0.0

    # 3. Valid top_p near 1.0 (0.999995) MUST still filter: [0, -15, ...] draft=7 -> accept_prob == 0.0
    tl_near1 = torch.tensor(
        [[[0.0, -15.0, -15.0, -15.0, -15.0, -15.0, -15.0, -15.0]] * 8],
        dtype=torch.bfloat16,
    )
    dl_near1 = tl_near1.clone()
    dt_near1 = torch.full((1, 8), 7, dtype=torch.int32)
    cpu_near1 = ck.zero_mat_spec_verify(tl_near1, dl_near1, dt_near1, temperature=1.0, top_p=0.999995, seed=19)
    assert torch.equal(cpu_near1["accept_prob"], torch.zeros((1, 8), dtype=torch.float32))
    assert torch.equal(cpu_near1["accept_flags"], torch.zeros((1, 8), dtype=torch.uint8))

    # 4. Nonzero int64 sparse-miss mask (256) forces rejection instead of truncating to uint8(0)
    tl_uni = torch.zeros((1, 1, 8), dtype=torch.bfloat16)
    dl_uni = torch.zeros((1, 1, 8), dtype=torch.bfloat16)
    dt_uni = torch.tensor([[0]], dtype=torch.int32)
    miss_256 = torch.tensor([[256]], dtype=torch.int64)
    cpu_miss = ck.zero_mat_spec_verify(
        tl_uni, dl_uni, dt_uni, q_is_sparse_miss=miss_256, temperature=1.0, top_p=1.0, seed=17
    )
    assert int(cpu_miss["accept_flags"][0, 0].item()) == 0
    assert float(cpu_miss["accept_prob"][0, 0].item()) == 0.0

    if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (12, 0):
        gpu_0 = ck.zero_mat_spec_verify(
            tl_close.cuda(), dl_close.cuda(), dt_tok0.cuda(), temperature=1.0, top_p=0.4, seed=11
        )
        gpu_1 = ck.zero_mat_spec_verify(
            tl_close.cuda(), dl_close.cuda(), dt_tok1.cuda(), temperature=1.0, top_p=0.4, seed=11
        )
        assert torch.equal(gpu_0["accept_flags"].cpu(), cpu_0["accept_flags"])
        assert torch.equal(gpu_0["resampled_tok"].cpu(), cpu_0["resampled_tok"])
        assert torch.equal(gpu_1["accept_flags"].cpu(), cpu_1["accept_flags"])

        gpu_tail = ck.zero_mat_spec_verify(
            tl_tail.cuda(), dl_tail.cuda(), dt_tail.cuda(), temperature=1.0, top_p=0.99995, seed=13
        )
        assert torch.equal(gpu_tail["accept_flags"].cpu(), cpu_tail["accept_flags"])
        assert torch.allclose(gpu_tail["accept_prob"].cpu(), cpu_tail["accept_prob"], atol=1e-4)
        assert torch.equal(gpu_tail["resampled_tok"].cpu(), cpu_tail["resampled_tok"])

        gpu_tail_last = ck.zero_mat_spec_verify(
            tl_tail.cuda(), dl_tail.cuda(), dt_tail_last.cuda(), temperature=1.0, top_p=0.99995, seed=13
        )
        assert int(gpu_tail_last["accept_flags"][0, 0].item()) == 0
        assert float(gpu_tail_last["accept_prob"][0, 0].item()) == 0.0

        gpu_near1 = ck.zero_mat_spec_verify(
            tl_near1.cuda(), dl_near1.cuda(), dt_near1.cuda(), temperature=1.0, top_p=0.999995, seed=19
        )
        assert torch.equal(gpu_near1["accept_prob"].cpu(), torch.zeros((1, 8), dtype=torch.float32))
        assert torch.equal(gpu_near1["accept_flags"].cpu(), torch.zeros((1, 8), dtype=torch.uint8))

        gpu_miss = ck.zero_mat_spec_verify(
            tl_uni.cuda(),
            dl_uni.cuda(),
            dt_uni.cuda(),
            q_is_sparse_miss=miss_256.cuda(),
            temperature=1.0,
            top_p=1.0,
            seed=17,
        )
        assert torch.equal(gpu_miss["accept_flags"].cpu(), cpu_miss["accept_flags"])
        assert torch.equal(gpu_miss["accept_prob"].cpu(), cpu_miss["accept_prob"])

