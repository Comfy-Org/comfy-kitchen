# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side compute_120 PTX compile, CPU parity, and sm_120 gating tests."""

from __future__ import annotations

import math

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends.nvrtc.blackwell_kernels import (
    BLACKWELL_KERNEL_NAMES,
    BLACKWELL_NVRTC_KERNELS_SRC,
    PREFILL_MOE_16KB_SMEM_BYTES,
    _ensure_aligned_contiguous,
    build_prefill_moe_16kb_worklist,
)
from comfy_kitchen.backends.nvrtc.blackwell_kernels import _decode_st16x256_dense_cpu
from comfy_kitchen.backends.nvrtc.runtime import (
    audit_ptx_text,
    nvrtc_compile_to_ptx,
    probe_nvrtc_available,
    static_audit_nvrtc_source,
)
from comfy_kitchen.exceptions import NoCapableBackendError


def st16x256_pack_tiles(w_t25: torch.Tensor, s_g256: torch.Tensor) -> torch.Tensor:
    n, n_blk128, _ = w_t25.shape
    n_rt = n // 16
    n_k256 = (n_blk128 * 128) // 256
    wc = w_t25.to(torch.int32).contiguous()
    sc_u16 = s_g256.to(torch.bfloat16).contiguous().view(torch.uint16).to(torch.int32)
    tiles = torch.zeros((n_rt, n_k256, 328), dtype=torch.int32)
    for rt_i in range(n_rt):
        for kb in range(n_k256):
            for lane in range(32):
                r_in_tile = lane >> 1
                half = lane & 1
                wp = wc[rt_i * 16 + r_in_tile, kb * 2 + half]
                tiles[rt_i, kb, lane * 4 : lane * 4 + 4] = wp[0:4]
                tiles[rt_i, kb, 128 + lane * 4 : 128 + lane * 4 + 4] = wp[4:8]
                tiles[rt_i, kb, 256 + lane * 2 : 256 + lane * 2 + 2] = wp[8:10]
            for p_idx in range(8):
                lo = int(sc_u16[rt_i * 16 + 2 * p_idx, kb].item()) & 0xFFFF
                hi = int(sc_u16[rt_i * 16 + 2 * p_idx + 1, kb].item()) & 0xFFFF
                packed = (hi << 16) | lo
                if packed >= 0x80000000:
                    packed -= 0x100000000
                tiles[rt_i, kb, 320 + p_idx] = packed
    return tiles


def test_blackwell_source_static_audit_and_smem_budget() -> None:
    stats = static_audit_nvrtc_source(BLACKWELL_NVRTC_KERNELS_SRC)
    assert stats["header_free"] is True
    assert stats["clean"] is True
    assert stats["threadfence_count"] == 0
    assert stats["pdl_count"] == 0
    assert PREFILL_MOE_16KB_SMEM_BYTES <= 16384


def test_blackwell_host_side_compute_120_ptx_compile_and_audit() -> None:
    import ctypes
    from comfy_kitchen.backends.nvrtc.runtime import _load_nvrtc_lib

    ok, reason = probe_nvrtc_available()
    if not ok:
        pytest.skip(f"NVRTC unavailable on host: {reason}")
    maj, minor = ctypes.c_int(0), ctypes.c_int(0)
    lib = _load_nvrtc_lib()
    if lib.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minor)) == 0 and (maj.value, minor.value) < (12, 8):
        pytest.skip(f"Host libnvrtc {maj.value}.{minor.value} < 12.8 does not support compute_120")
    ptx, _ = nvrtc_compile_to_ptx(BLACKWELL_NVRTC_KERNELS_SRC, "blackwell_sm120_ops.cu", "compute_120")
    for kname in BLACKWELL_KERNEL_NAMES:
        assert f".entry {kname}" in ptx, f"Missing kernel entry {kname} in compute_120 PTX"
    ptx_audit = audit_ptx_text(ptx)
    assert ptx_audit["ptx_pdl_count"] == 0
    assert ptx_audit["f2i_f16_count"] == 0
    assert ptx_audit["ptx_f2i_u8_count"] == 0
    assert ptx_audit["ptx_rsqrt_approx_count"] == 0
    assert ptx_audit["ptx_tanh_approx_count"] == 0


def test_bf16_hc_zerofence_proj_cpu_parity() -> None:
    torch.manual_seed(101)
    m, k, r_dn, r_inj = 3, 64, 16, 4
    xn = torch.randn(m, k, dtype=torch.bfloat16)
    w_dn = torch.randn(r_dn, k, dtype=torch.bfloat16)
    w_inj = torch.randn(r_inj, k, dtype=torch.bfloat16)

    dn_out, inj_out = ck.bf16_hc_zerofence_proj(xn, w_dn, w_inj, scale=0.25, splits=8)
    assert dn_out.shape == (m, r_dn)
    assert dn_out.dtype == torch.bfloat16
    assert inj_out.shape == (m, r_inj)
    assert inj_out.dtype == torch.float32

    ref_dn = torch.nn.functional.silu((xn.float() @ w_dn.float().t()) * 0.25).to(torch.bfloat16)
    ref_inj = (xn.float() @ w_inj.float().t()) * 0.25
    assert torch.allclose(dn_out.float(), ref_dn.float(), atol=2e-2)
    assert torch.allclose(inj_out, ref_inj, atol=1e-4)


def test_prefill_moe_16kb_gemm_cpu_parity() -> None:
    torch.manual_seed(102)
    counts = [18, 0, 5, 16]
    we, wr, wm = build_prefill_moe_16kb_worklist(counts, tile_m=16)
    assert we == [0, 0, 2, 3]
    assert wr == [0, 16, 18, 23]
    assert wm == [16, 2, 5, 16]

    total = sum(counts)
    k, n = 64, 32
    x_sorted = torch.randn(total, k, dtype=torch.bfloat16)
    weights = torch.randn(len(counts), n, k, dtype=torch.bfloat16)
    y = ck.prefill_moe_16kb_gemm(x_sorted, weights, counts, tile_m=16)
    assert y.shape == (total, n)
    assert y.dtype == torch.bfloat16

    cur = 0
    for eid, cnt in enumerate(counts):
        if cnt > 0:
            ref = (x_sorted[cur : cur + cnt].float() @ weights[eid].float().t()).to(torch.bfloat16)
            assert torch.allclose(y[cur : cur + cnt].float(), ref.float(), atol=2e-2)
        cur += cnt

    # Device-independent contract: CPU also decodes packed 4-D st16x256 tiles [E, N/16, K/256, 328]
    e_cnt, n_p, k_p = 2, 64, 256
    p_counts = [5, 7]
    x_p = torch.randn(sum(p_counts), k_p, dtype=torch.bfloat16)
    tiles_list = []
    for _ in range(e_cnt):
        w_t25 = torch.randint(-2**31, 2**31 - 1, (n_p, k_p // 128, 10), dtype=torch.int32)
        s_g256 = (torch.rand(n_p, k_p // 256, dtype=torch.float32) * 0.05 + 0.01).to(torch.bfloat16)
        tiles_list.append(st16x256_pack_tiles(w_t25, s_g256))
    tiles_4d = torch.stack(tiles_list, dim=0)
    y_packed = ck.prefill_moe_16kb_gemm(x_p, tiles_4d, p_counts, tile_m=16)
    assert y_packed.shape == (sum(p_counts), n_p)
    assert y_packed.dtype == torch.bfloat16
    cur = 0
    for eid, cnt in enumerate(p_counts):
        w_dec = _decode_st16x256_dense_cpu(tiles_4d[eid]).to(torch.bfloat16).float()
        ref = (x_p[cur : cur + cnt].float() @ w_dec.t()).to(torch.bfloat16)
        assert torch.allclose(y_packed[cur : cur + cnt].float(), ref.float(), atol=2e-2)
        cur += cnt

    # Reject mismatched expert count
    with pytest.raises(NoCapableBackendError):
        ck.prefill_moe_16kb_gemm(x_p, tiles_4d[:1], p_counts, tile_m=16)


def test_sliding_window_splitkv_attn_cpu_parity() -> None:
    torch.manual_seed(103)
    l_len, hq, hkv, d, ring_cap = 3, 8, 2, 32, 24
    q = torch.randn(l_len, hq, d, dtype=torch.bfloat16)
    k_cache = torch.randn(hkv, ring_cap, d, dtype=torch.bfloat16)
    v_cache = torch.randn(hkv, ring_cap, d, dtype=torch.bfloat16)

    out_lin = ck.sliding_window_splitkv_attn(q, k_cache, v_cache, base_pos=10, sw_window=8, use_ring=False)
    assert out_lin.shape == (l_len, hq, d)
    assert out_lin.dtype == torch.bfloat16

    # Direct reference for tq=0, h=0 (kh=0), window [3..10]
    scores = (q[0, 0].float() @ k_cache[0, 3:11].float().t()) / math.sqrt(d)
    ref0 = (torch.softmax(scores, dim=-1) @ v_cache[0, 3:11].float()).to(torch.bfloat16)
    assert torch.allclose(out_lin[0, 0].float(), ref0.float(), atol=2e-2)

    # Circular ring-buffer addressing when base_pos > ring_cap
    out_ring = ck.sliding_window_splitkv_attn(q, k_cache, v_cache, base_pos=30, sw_window=6, use_ring=True)
    assert out_ring.shape == (l_len, hq, d)
    assert torch.isfinite(out_ring.float()).all()

    # Ring aliasing and invalid window/ring_cap guards
    with pytest.raises(NoCapableBackendError):
        ck.sliding_window_splitkv_attn(q, k_cache, v_cache, base_pos=30, sw_window=ring_cap, use_ring=True)
    with pytest.raises(NoCapableBackendError):
        ck.sliding_window_splitkv_attn(q, k_cache, v_cache, base_pos=10, sw_window=0, use_ring=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_blackwell_ops_gated_on_pre_sm120_cuda() -> None:
    cc = torch.cuda.get_device_capability(0)
    if cc >= (12, 0):
        pytest.skip("Host GPU is sm_120+; pre-Blackwell gating test applies to < sm_120")

    # All 3 Blackwell ops MUST be gated by min_compute_capability=(12, 0) on sm_89
    # and MUST NOT silently fall back to nvrtc_cpu.
    xn = torch.randn(2, 8192, device="cuda", dtype=torch.bfloat16)
    w_dn = torch.randn(256, 8192, device="cuda", dtype=torch.bfloat16)
    w_inj = torch.randn(4, 8192, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(NoCapableBackendError):
        ck.bf16_hc_zerofence_proj(xn, w_dn, w_inj)

    x_sorted = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
    tiles = torch.zeros(1, 4, 1, 328, device="cuda", dtype=torch.int32)
    with pytest.raises(NoCapableBackendError):
        ck.prefill_moe_16kb_gemm(x_sorted, tiles, [16])

    q = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
    k_c = torch.randn(2, 32, 128, device="cuda", dtype=torch.bfloat16)
    v_c = torch.randn(2, 32, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(NoCapableBackendError):
        ck.sliding_window_splitkv_attn(q, k_c, v_c, base_pos=16, sw_window=16)


def test_blackwell_alignment_and_numerical_regressions() -> None:
    # 1. _ensure_aligned_contiguous fixes 2-byte misaligned contiguous BF16 view
    buf = torch.randn(8193, dtype=torch.bfloat16)
    misaligned = buf[1:].view(1, 8192)
    assert misaligned.is_contiguous()
    assert misaligned.data_ptr() % 16 != 0
    aligned = _ensure_aligned_contiguous(misaligned, 16)
    assert aligned.is_contiguous()
    assert aligned.data_ptr() % 16 == 0
    assert torch.equal(aligned, misaligned)

    # 2. Live sm_120 CUDA parity for SWA single-key finite score < -1e30 when running on Blackwell
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (12, 0):
        q_swa = torch.full((1, 16, 128), float(2**60), device="cuda", dtype=torch.bfloat16)
        k_swa = torch.full((2, 16, 128), float(-(2**60)), device="cuda", dtype=torch.bfloat16)
        v_swa = torch.ones((2, 16, 128), device="cuda", dtype=torch.bfloat16)
        out_swa = ck.sliding_window_splitkv_attn(q_swa, k_swa, v_swa, base_pos=0, sw_window=16)
        assert torch.allclose(out_swa.float(), torch.ones_like(out_swa.float()), atol=1e-2)

    # 3. SWA running normalization avoids FP32 overflow when averaging multiple v = 2**127 values
    v_huge = float(2**127)
    q_zero = torch.zeros((1, 16, 128), dtype=torch.bfloat16)
    k_zero = torch.zeros((2, 64, 128), dtype=torch.bfloat16)
    v_max = torch.full((2, 64, 128), v_huge, dtype=torch.bfloat16)
    out_cpu_2 = ck.sliding_window_splitkv_attn(q_zero, k_zero, v_max, base_pos=1, sw_window=16)
    assert torch.isfinite(out_cpu_2).all()
    assert torch.equal(out_cpu_2, torch.full_like(out_cpu_2, v_huge))
    out_cpu_64 = ck.sliding_window_splitkv_attn(q_zero, k_zero, v_max, base_pos=63, sw_window=64)
    assert torch.isfinite(out_cpu_64).all()
    assert torch.equal(out_cpu_64, torch.full_like(out_cpu_64, v_huge))
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (12, 0):
        out_gpu_2 = ck.sliding_window_splitkv_attn(
            q_zero.cuda(), k_zero.cuda(), v_max.cuda(), base_pos=1, sw_window=16
        )
        assert torch.isfinite(out_gpu_2).all()
        assert torch.equal(out_gpu_2.cpu(), out_cpu_2)
        out_gpu_64 = ck.sliding_window_splitkv_attn(
            q_zero.cuda(), k_zero.cuda(), v_max.cuda(), base_pos=63, sw_window=64
        )
        assert torch.isfinite(out_gpu_64).all()
        assert torch.equal(out_gpu_64.cpu(), out_cpu_64)

    # 4. SWA 416-key max finite BF16 (13 keys/split): BF16 weight rounding must not overflow to inf
    v_bf16_max = torch.finfo(torch.bfloat16).max
    q_416 = torch.zeros((1, 16, 128), dtype=torch.bfloat16)
    k_416 = torch.zeros((2, 416, 128), dtype=torch.bfloat16)
    v_416 = torch.full((2, 416, 128), v_bf16_max, dtype=torch.bfloat16)
    out_cpu_416 = ck.sliding_window_splitkv_attn(q_416, k_416, v_416, base_pos=415, sw_window=416)
    assert torch.isfinite(out_cpu_416).all()
    assert torch.equal(out_cpu_416, torch.full_like(out_cpu_416, v_bf16_max))
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (12, 0):
        out_gpu_416 = ck.sliding_window_splitkv_attn(
            q_416.cuda(), k_416.cuda(), v_416.cuda(), base_pos=415, sw_window=416
        )
        assert torch.isfinite(out_gpu_416).all()
        assert torch.equal(out_gpu_416.cpu(), out_cpu_416)


