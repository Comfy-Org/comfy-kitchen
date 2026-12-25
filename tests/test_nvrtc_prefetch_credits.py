# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU and live CUDA tests for NVRTC L2 prefetch-ring consumer credits."""

from __future__ import annotations

import pathlib
import re
from types import SimpleNamespace

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen import prefetch_ring
from comfy_kitchen.backends import cuda as cuda_backend
from comfy_kitchen.backends.nvrtc import (
    nvfp4_moe_kernels,
    qwen4_decode_glue_kernels as glue,
    qwen4_gdn_kernels as gdn,
    w8a8_g32_dense_kernels as dense,
)
from comfy_kitchen.backends.nvrtc.runtime import (
    audit_ptx_text,
    nvrtc_compile_to_ptx,
    parse_max_spill_bytes,
    probe_nvrtc_available,
    resolve_prefetch_ring_ptr,
    static_audit_nvrtc_source,
    verify_spill_log,
)

LOOKAHEAD = 1 << 22
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def require_ring():
    if not ck.prefetch_ring_is_available():
        pytest.skip("prefetch ring requires SM90+ (or COMFY_KITCHEN_PREFETCH_RING_SM89=1 on sm_89)")


requires_ring = pytest.mark.usefixtures("require_ring")


# ---------------------------------------------------------------------------
# 1. C++ consumer_state_ptr binding & struct-offset consistency
# ---------------------------------------------------------------------------


def test_consumer_state_ptr_cpu_safe_when_cuda_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert prefetch_ring.consumer_state_ptr() == 0
    assert prefetch_ring.consumer_state_ptr(0) == 0
    assert prefetch_ring.consumer_state_ptr(torch.device("cpu")) == 0
    assert cuda_backend.consumer_state_ptr() == 0
    assert cuda_backend.consumer_state_ptr(0) == 0
    assert cuda_backend.consumer_state_ptr(torch.device("cpu")) == 0
    assert resolve_prefetch_ring_ptr(0) == 0
    assert resolve_prefetch_ring_ptr(0, ring_ptr=0) == 0
    assert resolve_prefetch_ring_ptr(0, ring_ptr=0x1234) == 0x1234


def test_consumer_state_ptr_device_forwarding(monkeypatch) -> None:
    calls: list[int] = []

    class FakeC:
        def prefetch_ring_consumer_state_ptr(self, device: int) -> int:
            calls.append(device)
            return 0xDEAD0000 + device

    fake_cuda_backend = SimpleNamespace(_EXT_AVAILABLE=True, _C=FakeC())
    monkeypatch.setattr(prefetch_ring, "_cuda", lambda: fake_cuda_backend)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    assert prefetch_ring.consumer_state_ptr() == 0xDEAD0001
    assert prefetch_ring.consumer_state_ptr(2) == 0xDEAD0002
    assert prefetch_ring.consumer_state_ptr(torch.device("cuda", 3)) == 0xDEAD0003
    assert prefetch_ring.consumer_state_ptr(torch.device("cpu")) == 0
    assert calls == [1, 2, 3]


def test_struct_offset_consistency_with_inline_ptx() -> None:
    header_text = (_REPO_ROOT / "comfy_kitchen/backends/cuda/prefetch_ring.h").read_text(encoding="utf-8")
    bindings_text = (_REPO_ROOT / "comfy_kitchen/backends/cuda/dlpack_bindings.cpp").read_text(encoding="utf-8")

    for src_text in (header_text, bindings_text):
        assert re.search(r"static_assert\s*\(\s*offsetof\s*\(\s*PrefetchRingState\s*,\s*enabled\s*\)\s*==\s*12\b", src_text)
        assert re.search(r"static_assert\s*\(\s*offsetof\s*\(\s*PrefetchRingState\s*,\s*credits\s*\)\s*==\s*44\b", src_text)
        assert re.search(r"static_assert\s*\(\s*offsetof\s*\(\s*PrefetchRingState\s*,\s*consumed\s*\)\s*==\s*56\b", src_text)

    for src in (dense.W8A8_G32_DENSE_SRC, glue.QWEN4_DECODE_GLUE_SRC, glue._W8A8_MIX_SRC):
        assert "ld.volatile.global.s32 %%en, [%0+12];" in src
        assert "@%%p red.global.add.u64 [%0+56], %1;" in src

    assert "ld.volatile.global.s32 %%en, [%0+12];" in gdn.QWEN4_GDN_NVRTC_SRC
    assert "ld.volatile.global.u32 %%cr, [%0+44];" in gdn.QWEN4_GDN_NVRTC_SRC
    assert "@%%p2 red.global.add.u64 [%0+56], %2;" in gdn.QWEN4_GDN_NVRTC_SRC

    # Routed MoE kernels must never emit prefetch ring credits.
    assert "ck_prefetch_ring_consume" not in nvfp4_moe_kernels.NVFP4_MOE_NVRTC_SRC


# ---------------------------------------------------------------------------
# 2. NVRTC static / PTX / strict zero-spill audits (host-side + live CUDA)
# ---------------------------------------------------------------------------


def _all_modified_nvrtc_modules() -> list[tuple[str, str, tuple[str, ...]]]:
    modules: list[tuple[str, str, tuple[str, ...]]] = [
        ("w8a8_g32_dense_kernels.cu", dense.W8A8_G32_DENSE_SRC, dense.W8A8_G32_DENSE_KERNELS),
        ("qwen4_decode_glue_kernels.cu", glue.QWEN4_DECODE_GLUE_SRC, glue.QWEN4_DECODE_GLUE_KERNELS),
        ("qwen4_gdn_kernels.cu", gdn.QWEN4_GDN_NVRTC_SRC, gdn.QWEN4_GDN_KERNELS),
    ]
    for rows in (1, 2, 4, 8, 16):
        modules.append((f"hc_pre_mix_w8a8_g32_r{rows}.cu", glue._w8a8_mix_source(rows), glue._W8A8_MIX_KERNELS))
    return modules


@pytest.mark.parametrize("prog_name,src,kernel_names", _all_modified_nvrtc_modules())
def test_static_audit_all_modified_nvrtc_sources(
    prog_name: str, src: str, kernel_names: tuple[str, ...]
) -> None:
    _ = (prog_name, kernel_names)
    stats = static_audit_nvrtc_source(src)
    assert stats["header_free"] is True
    assert stats["clean"] is True, f"Static audit failed for {prog_name}: {stats}"


@pytest.mark.parametrize("prog_name,src,kernel_names", _all_modified_nvrtc_modules())
def test_nvrtc_ptx_and_zero_spill_audit(
    prog_name: str, src: str, kernel_names: tuple[str, ...]
) -> None:
    ok, reason = probe_nvrtc_available()
    if not ok:
        pytest.skip(f"NVRTC unavailable: {reason}")

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        virtual_arch = f"compute_{major}{minor}"
        real_arch = f"sm_{major}{minor}"
    else:
        virtual_arch = "compute_89"
        real_arch = "sm_89"

    ptx_text, _ = nvrtc_compile_to_ptx(src, prog_name, virtual_arch)
    ptx_audit = audit_ptx_text(ptx_text)
    assert all(v == 0 for v in ptx_audit.values()), f"PTX audit failed for {prog_name}: {ptx_audit}"

    _, ptxas_log = nvrtc_compile_to_ptx(src, prog_name, real_arch, verbose_ptxas=True)
    assert parse_max_spill_bytes(ptxas_log) == 0, f"Spill detected for {prog_name}:\n{ptxas_log}"
    assert verify_spill_log(ptxas_log, kernel_names, strict_zero_spill=True) is True


# ---------------------------------------------------------------------------
# 3. Live CUDA consumer_state_ptr, credit accounting & graph-capture tests
# ---------------------------------------------------------------------------


def _run_credit_check(
    regions: list[tuple[int, int] | tuple[int, int, int]],
    run_fn,
    *,
    credits: int = 0,
    expected_consumed: int | None = None,
) -> tuple[int, int, int]:
    """Warm up `run_fn`, configure ring, start step, execute `run_fn`, and return (total, consumed, stalled)."""
    run_fn()
    torch.cuda.synchronize()

    full_regions = [r if len(r) == 3 else (*r, 0) for r in regions]
    desc = torch.tensor(full_regions, dtype=torch.uint64, device="cuda")
    prefetch_ring.configure(desc, len(full_regions), LOOKAHEAD, credits=credits)
    prefetch_ring.start(desc.device)
    run_fn()
    torch.cuda.synchronize()
    total, consumed, stalled = prefetch_ring.counters(desc.device)
    prefetch_ring.retire(desc.device)

    expected_total = sum(b for _, b, _ in full_regions)
    assert total == expected_total
    if expected_consumed is not None:
        assert consumed == expected_consumed
        assert (stalled == 0) == (expected_consumed == expected_total)
    return total, consumed, stalled


def _assert_disabled_and_zero_ptr_no_credit(
    regions: list[tuple[int, int]],
    run_with_ptr,
    *,
    credits: int = 0,
) -> None:
    """Verify zero credit when ring is disabled (enabled == 0) or ring_ptr == 0."""
    full_regions = [(*r, 0) for r in regions]
    desc = torch.tensor(full_regions, dtype=torch.uint64, device="cuda")

    # Case A: enabled == 0 (configured, never started / disabled)
    prefetch_ring.configure(desc, len(full_regions), LOOKAHEAD, credits=credits)
    prefetch_ring.disable(desc.device, sync=True)
    before = prefetch_ring.stats(desc.device)
    assert before["enabled"] == 0
    run_with_ptr(None)
    torch.cuda.synchronize()
    after = prefetch_ring.stats(desc.device)
    assert after["consumed"] == before["consumed"]

    # Case B: enabled == 1, explicit ring_ptr == 0
    prefetch_ring.configure(desc, len(full_regions), LOOKAHEAD, credits=credits)
    prefetch_ring.start(desc.device)
    run_with_ptr(0)
    torch.cuda.synchronize()
    _, consumed_zero_ptr, _ = prefetch_ring.counters(desc.device)
    prefetch_ring.retire(desc.device)
    assert consumed_zero_ptr == 0


@requires_ring
def test_live_consumer_state_ptr_and_capture_safety() -> None:
    dev = torch.cuda.current_device()
    ptr = prefetch_ring.consumer_state_ptr(dev)
    assert isinstance(ptr, int) and ptr > 0
    assert cuda_backend.consumer_state_ptr(dev) == ptr
    assert cuda_backend.consumer_state_ptr(torch.device("cuda", dev)) == ptr
    assert cuda_backend._C.prefetch_ring_consumer_state_ptr(dev) == ptr
    assert resolve_prefetch_ring_ptr(dev) == ptr
    assert resolve_prefetch_ring_ptr(dev, ring_ptr=0) == 0

    # Must be lock-free and legal under CUDA graph stream capture.
    capture_stream = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    captured_ptr = 0
    with torch.cuda.graph(g, stream=capture_stream):
        captured_ptr = prefetch_ring.consumer_state_ptr(dev)
    torch.cuda.synchronize()
    assert captured_ptr == ptr


@requires_ring
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 512, 512),     # m1 fast path n_groups == 16
        (1, 1538, 2048),   # m1 general loop + non-multiple-of-4 N tail
        (3, 1024, 512),    # smallm single y-tile
        (8, 2048, 1024),   # smallm gridDim.y == 2 (must not double-credit!)
        (20, 512, 512),    # dense general kernel with gridDim.y > 1
    ],
)
def test_p1_w8a8_g32_dense_credits(m: int, n: int, k: int) -> None:
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w_f = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    w_i8, w_amax, _ = dense.quantize_weights_g32_i8(w_f)
    expected = w_i8.numel() * w_i8.element_size()

    def _run(ptr: int | None = None) -> None:
        dense.w8a8_g32_dp4a_dense_cuda(x, w_i8, w_amax, ring_ptr=ptr)

    _run_credit_check([(w_i8.data_ptr(), expected)], lambda: _run(None), expected_consumed=expected)
    _assert_disabled_and_zero_ptr_no_credit([(w_i8.data_ptr(), expected)], _run)

    rt = dense._get_w8a8_g32_dense_runtime(x.device)
    st = rt.audit_stats()
    assert st["max_spill_bytes"] == 0 and st["spill_audit_verified"] is True


@requires_ring
@pytest.mark.parametrize("m,ns", [(1, (256, 384)), (1, (513, 257, 129)), (4, (256, 512, 256)), (8, (300, 200))])
def test_p1_w8a8_g32_dense_multi3_credits(m: int, ns: tuple[int, ...]) -> None:
    k = 1024
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    x_i8, x_sc = dense.quant_act_g32_i8_cuda(x)
    weights = []
    amaxes = []
    regions = []
    for n in ns:
        w_i8, w_amax, _ = dense.quantize_weights_g32_i8(torch.randn((n, k), device="cuda", dtype=torch.bfloat16))
        weights.append(w_i8)
        amaxes.append(w_amax)
        regions.append((w_i8.data_ptr(), w_i8.numel() * w_i8.element_size()))
    expected = sum(b for _, b in regions)

    def _run(ptr: int | None = None) -> None:
        dense.w8a8_g32_dp4a_dense_prequant_multi_cuda(x_i8, x_sc, tuple(weights), tuple(amaxes), ring_ptr=ptr)

    _run_credit_check(regions, lambda: _run(None), expected_consumed=expected)
    _assert_disabled_and_zero_ptr_no_credit(regions, _run)


@requires_ring
@pytest.mark.parametrize("m,with_inject", [(1, True), (1, False), (4, True)])
def test_p2_hc_pre_mix_w8a8_g32_credits(m: int, with_inject: bool) -> None:
    c, d, r = 4, 256, 64
    k = c * d
    x = torch.randn((m, c, d), device="cuda", dtype=torch.bfloat16)
    norm_w = torch.randn((d,), device="cuda", dtype=torch.bfloat16)
    dq, ds, _ = dense.quantize_weights_g32_i8(torch.randn((r, k), device="cuda", dtype=torch.bfloat16))
    uq, us, _ = dense.quantize_weights_g32_i8(torch.randn((k, r), device="cuda", dtype=torch.bfloat16))
    iq, ins = (
        dense.quantize_weights_g32_i8(torch.randn((4, k), device="cuda", dtype=torch.bfloat16))[:2]
        if with_inject
        else (None, None)
    )
    regions = [(dq.data_ptr(), dq.nbytes), (uq.data_ptr(), uq.nbytes)]
    if iq is not None:
        regions.append((iq.data_ptr(), iq.nbytes))
    expected = sum(b for _, b in regions)

    def _run(ptr: int | None = None) -> None:
        glue.qwen4_hc_pre_mix_w8a8_g32(x, norm_w, dq, ds, uq, us, iq, ins, ring_ptr=ptr)

    _run_credit_check(regions, lambda: _run(None), expected_consumed=expected)
    _assert_disabled_and_zero_ptr_no_credit(regions, _run)


@requires_ring
@pytest.mark.parametrize(
    "m,c,h,r,with_inject",
    [
        (1, 4, 2048, 256, True),   # splitc_2r_m1 + up_gate_mix_splitc_m1
        (4, 4, 2048, 256, False),  # splitc_2r_smallm + up_gate_mix_splitc_smallm
        (2, 4, 512, 64, True),     # 3-launch down_inject_1row_bf16 + up_gate_mix_v4
        (2, 4, 256, 64, True),     # 2-launch norm_down_inject_smem + up_gate_mix
        (2, 2, 68, 16, True),      # general fallback down_inject_gen + up_gate_mix (H % 8 != 0)
    ],
)
def test_p2_hc_pre_mix_bf16_credits(m: int, c: int, h: int, r: int, with_inject: bool) -> None:
    ch = c * h
    x = torch.randn((m, c, h), device="cuda", dtype=torch.bfloat16)
    norm_w = torch.randn((h,), device="cuda", dtype=torch.bfloat16)
    w_down = torch.randn((r, ch), device="cuda", dtype=torch.bfloat16)
    w_up = torch.randn((ch, r), device="cuda", dtype=torch.bfloat16)
    w_inj = torch.randn((c, ch), device="cuda", dtype=torch.bfloat16) if with_inject else None

    regions = [(w_down.data_ptr(), w_down.nbytes), (w_up.data_ptr(), w_up.nbytes)]
    if w_inj is not None:
        regions.append((w_inj.data_ptr(), w_inj.nbytes))
    expected = sum(b for _, b in regions)

    def _run(ptr: int | None = None) -> None:
        glue.qwen4_hc_pre_mix_bf16_cuda(x, norm_w, w_down, w_up, w_inj, ring_ptr=ptr)

    _run_credit_check(regions, lambda: _run(None), expected_consumed=expected)
    _assert_disabled_and_zero_ptr_no_credit(regions, _run)


@requires_ring
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 256, 2048),   # 1row kernel (router gate)
        (8, 256, 2048),   # 1row kernel with gridDim.y == 2
        (1, 2048, 512),   # warp-per-row smallm kernel
        (8, 1537, 512),   # warp-per-row smallm kernel with gridDim.y == 2 and tail rows
    ],
)
def test_p2_bf16_linear_smallm_credits(m: int, n: int, k: int) -> None:
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    expected = w.nbytes

    def _run(ptr: int | None = None) -> None:
        glue.qwen4_bf16_linear_smallm_cuda(x, w, ring_ptr=ptr)

    _run_credit_check([(w.data_ptr(), expected)], lambda: _run(None), expected_consumed=expected)
    _assert_disabled_and_zero_ptr_no_credit([(w.data_ptr(), expected)], _run)

    rt = glue._get_qwen4_decode_glue_runtime(x.device)
    st = rt.audit_stats()
    assert st["max_spill_bytes"] == 0 and st["spill_audit_verified"] is True


@requires_ring
@pytest.mark.parametrize(
    "d_k,d_v",
    [
        (128, 128),  # ck_qwen4_gdn_decode_f32_k128 fast path
        (64, 50),    # ck_qwen4_gdn_decode_f32 general path with non-multiple-of-32 tail tile
    ],
)
def test_p3_qwen4_gdn_decode_credit_delta_masking(d_k: int, d_v: int) -> None:
    b, h_k, h_v = 1, 2, 4
    q = torch.randn((b, h_k, d_k), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((b, h_k, d_k), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((b, h_v, d_v), device="cuda", dtype=torch.bfloat16)
    a = torch.randn((b, h_v), device="cuda", dtype=torch.bfloat16)
    b_in = torch.randn((b, h_v), device="cuda", dtype=torch.bfloat16)
    a_log = torch.randn((h_v,), device="cuda", dtype=torch.float32)
    dt_bias = torch.randn((h_v,), device="cuda", dtype=torch.float32)
    state = torch.randn((b, h_v, d_k, d_v), device="cuda", dtype=torch.float32)
    expected = state.nbytes

    def _run(ptr: int | None = None) -> None:
        gdn.qwen4_gdn_decode_f32_cuda(q, k, v, a, b_in, a_log, dt_bias, state, ring_ptr=ptr)

    # CREDIT_DELTA set -> exact state.nbytes credited, stalled == 0.
    _run_credit_check(
        [(state.data_ptr(), expected)],
        lambda: _run(None),
        credits=prefetch_ring.CREDIT_DELTA,
        expected_consumed=expected,
    )

    # CREDIT_DELTA cleared (credits == 0 or credits == CREDIT_KV) -> strictly 0 credited!
    for masked_credits in (0, prefetch_ring.CREDIT_KV):
        _run_credit_check(
            [(state.data_ptr(), expected)],
            lambda: _run(None),
            credits=masked_credits,
            expected_consumed=0,
        )

    # enabled == 0 and ring_ptr == 0 -> zero change.
    _assert_disabled_and_zero_ptr_no_credit(
        [(state.data_ptr(), expected)], _run, credits=prefetch_ring.CREDIT_DELTA
    )

    rt = gdn._get_qwen4_gdn_runtime(q.device)
    st = rt.audit_stats()
    assert st["max_spill_bytes"] == 0 and st["spill_audit_verified"] is True


@requires_ring
def test_cuda_graph_capture_bakes_ring_ptr_for_nvrtc_consumers() -> None:
    """Capture NVRTC dense + GDN kernels BEFORE ring.configure(), then replay with ring on/off."""
    # Ensure ring state pointer exists before capture (already guaranteed by require_ring).
    assert prefetch_ring.consumer_state_ptr() > 0

    m, n, k = 1, 512, 1024
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w_i8, w_amax, _ = dense.quantize_weights_g32_i8(torch.randn((n, k), device="cuda", dtype=torch.bfloat16))
    y_out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    q = torch.randn((1, 2, 128), device="cuda", dtype=torch.bfloat16)
    gk = torch.randn((1, 2, 128), device="cuda", dtype=torch.bfloat16)
    gv = torch.randn((1, 4, 128), device="cuda", dtype=torch.bfloat16)
    ga = torch.randn((1, 4), device="cuda", dtype=torch.bfloat16)
    gb = torch.randn((1, 4), device="cuda", dtype=torch.bfloat16)
    a_log = torch.randn((4,), device="cuda", dtype=torch.float32)
    dt_bias = torch.randn((4,), device="cuda", dtype=torch.float32)
    state = torch.randn((1, 4, 128, 128), device="cuda", dtype=torch.float32)
    gdn_out = torch.empty((1, 4, 128), device="cuda", dtype=torch.bfloat16)

    # Warm up NVRTC module compilation before capture.
    dense.w8a8_g32_dp4a_dense_cuda(x, w_i8, w_amax, out=y_out)
    gdn.qwen4_gdn_decode_f32_cuda(q, gk, gv, ga, gb, a_log, dt_bias, state, out=gdn_out)
    torch.cuda.synchronize()

    # Capture with ring disabled.
    prefetch_ring.disable(x.device, sync=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dense.w8a8_g32_dp4a_dense_cuda(x, w_i8, w_amax, out=y_out)
        gdn.qwen4_gdn_decode_f32_cuda(q, gk, gv, ga, gb, a_log, dt_bias, state, out=gdn_out)
    torch.cuda.synchronize()

    regions = [(w_i8.data_ptr(), w_i8.nbytes, 0), (state.data_ptr(), state.nbytes, 0)]
    expected_total = w_i8.nbytes + state.nbytes
    desc = torch.tensor(regions, dtype=torch.uint64, device="cuda")

    # Configure + replay 3 steps with CREDIT_DELTA enabled.
    prefetch_ring.configure(desc, len(regions), LOOKAHEAD, credits=prefetch_ring.CREDIT_DELTA)
    for _ in range(3):
        prefetch_ring.start(desc.device)
        graph.replay()
        torch.cuda.synchronize()
        total, consumed, stalled = prefetch_ring.counters(desc.device)
        assert total == expected_total
        assert consumed == expected_total
        assert stalled == 0

    # Disable ring -> replay must not advance consumed.
    prefetch_ring.disable(desc.device, sync=True)
    before = prefetch_ring.stats(desc.device)["consumed"]
    graph.replay()
    torch.cuda.synchronize()
    assert prefetch_ring.stats(desc.device)["consumed"] == before
    prefetch_ring.retire(desc.device)
