# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU and live CUDA tests for sub-4-bit and DCC codec NVRTC ops."""

from __future__ import annotations

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends.nvrtc.runtime import static_audit_nvrtc_source
from comfy_kitchen.backends.nvrtc.sub4_dcc_kernels import (
    SUB4_DCC_NVRTC_KERNELS_SRC,
    _get_sub4_runtime,
    e5m2_merge_planes,
    e5m2_split_planes,
    st16x256_pack_tiles,
    zplane_merge_bf16,
    zplane_split_bf16,
)
from comfy_kitchen.exceptions import NoCapableBackendError


def test_sub4_dcc_source_static_audit_clean() -> None:
    stats = static_audit_nvrtc_source(SUB4_DCC_NVRTC_KERNELS_SRC)
    assert stats["header_free"] is True
    assert stats["clean"] is True


def test_zplane_bf16_and_e5m2_plane_roundtrip_and_gemv_cpu() -> None:
    torch.manual_seed(201)
    m, n, k = 3, 24, 64
    x = torch.randn(m, k, dtype=torch.float32)

    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16)
    hi12, lo4 = zplane_split_bf16(w_bf16)
    w_rt = zplane_merge_bf16(hi12, lo4)
    assert torch.equal(w_bf16.view(torch.uint16), w_rt.view(torch.uint16))
    y_zp = ck.zplane_bf16_gemv(x, hi12, lo4)
    assert torch.allclose(y_zp, x @ w_bf16.float().t(), atol=1e-4)

    # E5M2 valid finite byte patterns (ex in 0..30)
    raw_e5m2 = torch.randint(0, 120, (n, k), dtype=torch.uint8)
    hi6, lo2 = e5m2_split_planes(raw_e5m2)
    assert torch.equal(e5m2_merge_planes(hi6, lo2), raw_e5m2)
    row_scales = torch.rand(n, dtype=torch.float32) + 0.5
    y_e5 = ck.e5m2_dcc_gemv(x, hi6, lo2, row_scales=row_scales)
    assert y_e5.shape == (m, n)
    assert torch.isfinite(y_e5).all()


def test_e2m1_llvq_and_st16x256_cpu() -> None:
    torch.manual_seed(202)
    m, n, k = 2, 16, 256
    x = torch.randn(m, k, dtype=torch.float32)

    # E2M1 shift-unpack & GEMV
    w_packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scales = torch.rand(n, k // 16, dtype=torch.float32) + 0.25
    w_dense = ck.e2m1_shift_unpack(w_packed, scales, group_size=16)
    y_e2 = ck.e2m1_gemv(x, w_packed, scales, group_size=16)
    assert torch.allclose(y_e2, x @ w_dense.t(), atol=1e-4)

    # LLVQ-Tetra48 GEMV
    g, d_lat = 64, 4
    codes = torch.randint(0, 48, (n, g), dtype=torch.int32)
    l_scales = torch.rand(n, g, dtype=torch.float32) + 0.2
    codebook = torch.randn(48, d_lat, dtype=torch.float32)
    y_llvq = ck.llvq_tetra48_gemv(x, codes, l_scales, codebook)
    assert y_llvq.shape == (m, n)
    assert torch.isfinite(y_llvq).all()

    # st16x256 trellis super-tile pack + GEMV
    w_t25 = torch.randint(-2**31, 2**31 - 1, (n, k // 128, 10), dtype=torch.int32)
    s_g256 = (torch.rand(n, k // 256, dtype=torch.float32) * 0.05 + 0.01).to(torch.bfloat16)
    tiles = st16x256_pack_tiles(w_t25, s_g256)
    assert tiles.shape == (n // 16, k // 256, 328)
    y_st = ck.st16x256_trellis_gemv(x, tiles)
    assert y_st.shape == (m, n)
    assert torch.isfinite(y_st).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sub4_dcc_live_cuda_parity_and_zero_spills() -> None:
    torch.manual_seed(203)
    m, n, k = 4, 32, 256
    x_cpu = torch.randn(m, k, dtype=torch.float32)

    # 1. ZPlane 12+4 BF16 DCC GEMV
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16)
    hi12, lo4 = zplane_split_bf16(w_bf16)
    assert torch.allclose(
        ck.zplane_bf16_gemv(x_cpu, hi12, lo4),
        ck.zplane_bf16_gemv(x_cpu.cuda(), hi12.cuda(), lo4.cuda()).cpu(),
        atol=1e-4,
    )

    # 2. E5M2 6+2 DCC GEMV (signed finite weights in realistic dynamic range)
    raw_e5m2 = torch.randint(40, 80, (n, k), dtype=torch.uint8) | (
        torch.randint(0, 2, (n, k), dtype=torch.uint8) << 7
    )
    hi6, lo2 = e5m2_split_planes(raw_e5m2)
    r_sc = torch.rand(n, dtype=torch.float32) + 0.2
    assert torch.allclose(
        ck.e5m2_dcc_gemv(x_cpu, hi6, lo2, row_scales=r_sc),
        ck.e5m2_dcc_gemv(x_cpu.cuda(), hi6.cuda(), lo2.cuda(), row_scales=r_sc.cuda()).cpu(),
        rtol=1e-4,
        atol=1e-3,
    )

    # 3. E2M1 shift-unpack & GEMV
    w_packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    e2_sc = torch.rand(n, k // 16, dtype=torch.float32) + 0.1
    assert torch.allclose(
        ck.e2m1_shift_unpack(w_packed, e2_sc, group_size=16),
        ck.e2m1_shift_unpack(w_packed.cuda(), e2_sc.cuda(), group_size=16).cpu(),
        atol=1e-6,
    )
    assert torch.allclose(
        ck.e2m1_gemv(x_cpu, w_packed, e2_sc, group_size=16),
        ck.e2m1_gemv(x_cpu.cuda(), w_packed.cuda(), e2_sc.cuda(), group_size=16).cpu(),
        atol=1e-4,
    )

    # 4. LLVQ-Tetra48 GEMV
    g, d_lat = 64, 4
    codes = torch.randint(0, 48, (n, g), dtype=torch.int32)
    l_sc = torch.rand(n, g, dtype=torch.float32) + 0.1
    cb = torch.randn(48, d_lat, dtype=torch.float32)
    assert torch.allclose(
        ck.llvq_tetra48_gemv(x_cpu, codes, l_sc, cb),
        ck.llvq_tetra48_gemv(x_cpu.cuda(), codes.cuda(), l_sc.cuda(), cb.cuda()).cpu(),
        atol=1e-4,
    )

    # 5. st16x256 trellis super-tile pack + GEMV (CPU vs GPU bit-exact pack & parity GEMV)
    w_t25 = torch.randint(-2**31, 2**31 - 1, (n, k // 128, 10), dtype=torch.int32)
    s_g256 = (torch.rand(n, k // 256, dtype=torch.float32) * 0.05 + 0.01).to(torch.bfloat16)
    tiles_cpu = st16x256_pack_tiles(w_t25, s_g256)
    tiles_gpu = st16x256_pack_tiles(w_t25.cuda(), s_g256.cuda())
    assert torch.equal(tiles_cpu, tiles_gpu.cpu())
    assert torch.allclose(
        ck.st16x256_trellis_gemv(x_cpu, tiles_cpu),
        ck.st16x256_trellis_gemv(x_cpu.cuda(), tiles_gpu).cpu(),
        atol=1e-3,
    )

    # 6. Verify 0 spills, 0 stack frame, 0 F2I.*F16, 0 rsqrt.approx, 0 PDL
    stats = _get_sub4_runtime(0).audit_stats()
    assert stats["header_free"] is True
    assert stats["max_spill_bytes"] == 0
    assert stats["f2i_f16_count"] == 0
    assert stats["ptx_rsqrt_approx_count"] == 0
    assert stats["ptx_pdl_count"] == 0
    assert stats["ptx_tanh_approx_count"] == 0


def test_e2m1_odd_group_size_parity_and_validation() -> None:
    torch.manual_seed(204)
    m, n, k, gs = 2, 8, 6, 3
    x = torch.randn(m, k, dtype=torch.float32)
    w_packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scales = torch.tensor(
        [[1.0 + 0.5 * i, 10.0 + 0.5 * i] for i in range(n)],
        dtype=torch.float32,
    )
    w_cpu = ck.e2m1_shift_unpack(w_packed, scales, group_size=gs)
    y_cpu = ck.e2m1_gemv(x, w_packed, scales, group_size=gs)
    assert torch.allclose(y_cpu, x @ w_cpu.t(), atol=1e-5)

    # Validation must reject group_size=0 on e2m1_gemv via res.success check
    with pytest.raises(NoCapableBackendError):
        ck.e2m1_gemv(x, w_packed, scales, group_size=0)

    if torch.cuda.is_available():
        w_gpu = ck.e2m1_shift_unpack(w_packed.cuda(), scales.cuda(), group_size=gs)
        y_gpu = ck.e2m1_gemv(x.cuda(), w_packed.cuda(), scales.cuda(), group_size=gs)
        assert torch.equal(w_cpu, w_gpu.cpu())
        assert torch.allclose(y_cpu, y_gpu.cpu(), atol=1e-5)


def test_sub4_dcc_numerical_and_grid_regressions() -> None:
    # 1. CPU E5M2 under float64 default dtype preserves FP32 weights
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        x = torch.ones((1, 4), dtype=torch.float32)
        raw = torch.full((2, 4), 0x3C, dtype=torch.uint8)  # 1.0 in E5M2
        hi6, lo2 = e5m2_split_planes(raw)
        y_e5 = ck.e5m2_dcc_gemv(x, hi6, lo2)
        assert y_e5.dtype == torch.float32
        assert torch.allclose(y_e5, torch.full((1, 2), 4.0, dtype=torch.float32))
    finally:
        torch.set_default_dtype(prev_dtype)

    # 2. LLVQ scale order prevents overflow when cb * x overflows FP32 but (cb * sc) * x is finite
    x_ovf = torch.tensor([[float(2**100)]], dtype=torch.float32)
    codes_0 = torch.tensor([[0]], dtype=torch.int32)
    sc_ovf = torch.tensor([[float(2**-40)]], dtype=torch.float32)
    cb_ovf = torch.tensor([[float(2**40)]], dtype=torch.float32)
    y_llvq_cpu = ck.llvq_tetra48_gemv(x_ovf, codes_0, sc_ovf, cb_ovf)
    assert torch.isfinite(y_llvq_cpu).all()
    assert y_llvq_cpu.item() == pytest.approx(float(2**100), rel=1e-6)

    # 3. LLVQ 64-bit code 2**32 clamps to cb_size - 1 instead of wrapping to 0
    codes_64 = torch.tensor([[1 << 32]], dtype=torch.int64)
    cb_two = torch.tensor([[1.0], [7.0]], dtype=torch.float32)
    x_one = torch.tensor([[1.0]], dtype=torch.float32)
    sc_one = torch.tensor([[1.0]], dtype=torch.float32)
    y_clamp_cpu = ck.llvq_tetra48_gemv(x_one, codes_64, sc_one, cb_two)
    assert y_clamp_cpu.item() == pytest.approx(7.0, abs=0.0)

    if torch.cuda.is_available():
        y_llvq_gpu = ck.llvq_tetra48_gemv(x_ovf.cuda(), codes_0.cuda(), sc_ovf.cuda(), cb_ovf.cuda())
        assert torch.isfinite(y_llvq_gpu).all()
        assert y_llvq_gpu.item() == pytest.approx(float(2**100), rel=1e-6)

        y_clamp_gpu = ck.llvq_tetra48_gemv(x_one.cuda(), codes_64.cuda(), sc_one.cuda(), cb_two.cuda())
        assert y_clamp_gpu.item() == pytest.approx(7.0, abs=0.0)

        # 4. Flattened grid.x handles N=524281 (> 65535 * 8) cleanly on e2m1_gemv and llvq_tetra48_gemv
        n_big = 524281
        x_2 = torch.ones((1, 2), device="cuda", dtype=torch.float32)
        w_e2 = torch.full((n_big, 1), 0x22, device="cuda", dtype=torch.uint8)  # 1.0, 1.0 in E2M1
        sc_e2 = torch.ones((n_big, 1), device="cuda", dtype=torch.float32)
        y_e2_big = ck.e2m1_gemv(x_2, w_e2, sc_e2, group_size=2)
        assert y_e2_big.shape == (1, n_big)
        assert y_e2_big[0, -1].item() == pytest.approx(2.0, abs=1e-5)

        x_1 = torch.ones((1, 1), device="cuda", dtype=torch.float32)
        c_big = torch.zeros((n_big, 1), device="cuda", dtype=torch.int32)
        s_big = torch.ones((n_big, 1), device="cuda", dtype=torch.float32)
        cb_1 = torch.tensor([[3.0]], device="cuda", dtype=torch.float32)
        y_llvq_big = ck.llvq_tetra48_gemv(x_1, c_big, s_big, cb_1)
        assert y_llvq_big.shape == (1, n_big)
        assert y_llvq_big[0, -1].item() == pytest.approx(3.0, abs=1e-5)

    # 5. Trellis GEMV applies BF16 tile scale to each decoded weight before multiplying by x
    #    Zero trellis words decode to -30; with sc=1/32 and x[0]=2**125, (-30 * 2**125) overflows
    #    FP32, whereas ((-30 * (1/32)) * 2**125) is finite and exact.
    w_t25_zero = torch.zeros((16, 2, 10), dtype=torch.int32)
    s_g256_small = torch.full((16, 1), 1.0 / 32.0, dtype=torch.bfloat16)
    tiles_ovf = st16x256_pack_tiles(w_t25_zero, s_g256_small)
    x_trellis = torch.zeros((1, 256), dtype=torch.float32)
    x_trellis[0, 0] = float(2**125)
    y_tr_cpu = ck.st16x256_trellis_gemv(x_trellis, tiles_ovf)
    expected_val = (-30.0 * (1.0 / 32.0)) * float(2**125)
    assert torch.isfinite(y_tr_cpu).all()
    assert torch.allclose(y_tr_cpu, torch.full_like(y_tr_cpu, expected_val), rtol=1e-6, atol=0.0)
    if torch.cuda.is_available():
        y_tr_gpu = ck.st16x256_trellis_gemv(x_trellis.cuda(), tiles_ovf.cuda())
        assert torch.isfinite(y_tr_gpu).all()
        assert torch.allclose(y_tr_gpu.cpu(), y_tr_cpu, rtol=1e-6, atol=0.0)



