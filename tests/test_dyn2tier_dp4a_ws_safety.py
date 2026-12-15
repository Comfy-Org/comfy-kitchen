# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive safety, NVFP4-DP4A parity, FWHT-128 outlier, determinism, and JIT-spill audit."""
from __future__ import annotations

import math

import pytest
import torch

from comfy_kitchen.backends.nvrtc.dyn2tier_moe_kernels import (
    _dequant_nvfp4_ref,
    _dequant_st16_tiles_ref,
    _get_dyn2tier_runtime,
    dyn2tier_moe_a16_m1_cpu,
    dyn2tier_moe_a16_m1_cuda,
    dyn2tier_moe_dp4a_ws_cpu,
    dyn2tier_moe_dp4a_ws_cuda,
    dyn2tier_moe_hybrid_m1_cpu,
    dyn2tier_moe_hybrid_m1_cuda,
    quant_act_k128_dual_i8_cpu,
    quant_act_k128_dual_i8_cuda,
)


def _make_valid_st16_tiles(e_st: int, n: int, k: int, device: torch.device, seed: int = 123) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    tiles = torch.randint(0, 2**30, (e_st, n // 16, k // 256, 328), dtype=torch.int32, generator=g)
    sc_bf16 = (torch.rand((e_st, n // 16, k // 256, 16), generator=g) * 0.012 + 0.002).to(torch.bfloat16)
    tiles[..., 320:] = sc_bf16.view(torch.int32)
    return tiles.to(device)


def _make_valid_nvfp4(k_w4: int, n: int, k: int, device: torch.device, seed: int = 456):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w4_q = torch.randint(0, 256, (k_w4, n, k // 2), dtype=torch.uint8, generator=g).to(device)
    w4_bs = (torch.rand((k_w4, n, k // 16), generator=g) * 1.5 + 0.05).to(torch.float8_e4m3fn).to(device)
    w4_gs = (torch.rand((k_w4,), generator=g) * 0.03 + 0.005).to(torch.float32).to(device)
    return w4_q, w4_bs, w4_gs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_jit_zero_spills_and_safety_audit():
    rt = _get_dyn2tier_runtime(torch.device("cuda:0"))
    assert rt.max_spill_bytes == 0, f"Register spill detected: {rt.max_spill_bytes} bytes"
    assert getattr(rt, "static_audit", {}).get("include_count", 0) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quant_act_k128_dual_exact_cpu_cuda_parity_and_edges():
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    x = torch.randn(4, 9, 512, device=dev, dtype=torch.float32)
    x[0, 0, :] = 0.0
    x[2, 0, :] = 0.0  # zero row in FWHT-128 st16 partition too
    x[1, 3, :128] = 0.0
    x[2, 5, 17] = 250.0
    x[2, 5, 300] = -250.0
    x[3, 8, :] = 1e-6

    q_gpu, s_gpu = quant_act_k128_dual_i8_cuda(x, k_w4=2)
    q_cpu, s_cpu = quant_act_k128_dual_i8_cpu(x.cpu(), k_w4=2)

    assert torch.isfinite(s_gpu).all()
    assert (s_gpu[0, 0] == 0.0).all() and (q_gpu[0, 0] == 0).all()
    assert (s_gpu[2, 0] == 0.0).all() and (q_gpu[2, 0] == 0).all()
    assert torch.allclose(s_gpu.cpu(), s_cpu, rtol=1e-4, atol=1e-6)
    b_gpu = q_gpu.cpu().view(torch.int8).to(torch.int32)
    b_cpu = q_cpu.view(torch.int8).to(torch.int32)
    assert int((b_gpu - b_cpu).abs().max().item()) <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 7, 8, 9, 13, 16])
@pytest.mark.parametrize("k_w4", [0, 1, 4, 7, 8])
def test_dyn2tier_arbitrary_m_and_splits_exact_parity(m: int, k_w4: int):
    dev = torch.device("cuda:0")
    e_act, n, k = 8, 64, 512
    k_st = e_act - k_w4
    torch.manual_seed(1000 + m * 17 + k_w4)
    x = torch.randn(e_act, m, k, device=dev, dtype=torch.float32)
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(k_w4, n, k, dev, seed=200 + k_w4)
    st_tiles = _make_valid_st16_tiles(k_st, n, k, dev, seed=300 + k_st)

    x_i8x4, x_sc = quant_act_k128_dual_i8_cuda(x, k_w4=k_w4)
    y_gpu = dyn2tier_moe_dp4a_ws_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4, x_i8x4=x_i8x4, x_sc=x_sc)
    y_ref = dyn2tier_moe_dp4a_ws_cpu(
        x.cpu(), w4_q.cpu(), w4_bs.cpu(), w4_gs.cpu(), st_tiles.cpu(), k_w4,
        x_i8x4=x_i8x4.cpu(), x_sc=x_sc.cpu(),
    )

    assert y_gpu.shape == (e_act, m, n)
    assert torch.isfinite(y_gpu).all()
    max_abs = float((y_gpu.cpu() - y_ref).abs().max().item())
    rel_l2 = float((y_gpu.cpu() - y_ref).norm().item() / max(y_ref.norm().item(), 1e-8))
    assert max_abs < 5e-4, f"M={m} k_w4={k_w4} max_abs={max_abs}"
    assert rel_l2 < 1e-5, f"M={m} k_w4={k_w4} rel_l2={rel_l2}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_adversarial_inputs_and_50x_bitwise_determinism():
    dev = torch.device("cuda:0")
    e_act, m, n, k, k_w4 = 8, 13, 128, 512, 4
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(k_w4, n, k, dev, seed=71)
    st_tiles = _make_valid_st16_tiles(e_act - k_w4, n, k, dev, seed=72)

    y_zero = dyn2tier_moe_dp4a_ws_cuda(torch.zeros(e_act, m, k, device=dev), w4_q, w4_bs, w4_gs, st_tiles, k_w4)
    assert (y_zero == 0.0).all()

    torch.manual_seed(99)
    x = torch.randn(e_act, m, k, device=dev)
    x[:, 0, 17] = 100.0
    x[:, 1, 255] = -100.0
    x[:, 2, :] = -torch.abs(x[:, 2, :])
    x[:, 3, :] *= 1e-6

    y0 = dyn2tier_moe_dp4a_ws_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4)
    assert torch.isfinite(y0).all()
    for _ in range(50):
        yi = dyn2tier_moe_dp4a_ws_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4)
        assert torch.equal(y0, yi), "Non-deterministic bitwise drift detected!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a8_k128_fwht128_outlier_quality_safety_vs_fp32_activations():
    """Prove NVFP4 + FWHT-128 st16x256 A8-k128 keeps >= 32 dB (and ~40+ dB on FWHT st16!) even at 100x outlier."""
    dev = torch.device("cuda:0")
    e_act, m, n, k, k_w4 = 8, 8, 256, 2048, 4
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(k_w4, n, k, dev, seed=801)
    st_tiles = _make_valid_st16_tiles(e_act - k_w4, n, k, dev, seed=802)

    # Exact dequantized FP32 weights in ORIGINAL (unrotated) weight space!
    w_all = torch.cat([
        _dequant_nvfp4_ref(w4_q.cpu(), w4_bs.cpu(), w4_gs.cpu()),
        _dequant_st16_tiles_ref(st_tiles.cpu(), inverse_fwht=True),
    ], dim=0).to(dev)

    torch.manual_seed(2026)
    dists = {
        "gaussian": (torch.randn(e_act, m, k, device=dev), 40.0, 0.9999),
        "student_t_df3": (torch.distributions.StudentT(3.0).sample((e_act, m, k)).to(dev), 34.0, 0.9997),
        "llm_outlier_20x": (torch.randn(e_act, m, k, device=dev), 36.0, 0.9998),
        "extreme_outlier_100x": (torch.randn(e_act, m, k, device=dev), 32.0, 0.9995),
        "silu_gate_post_act": (
            torch.nn.functional.silu(torch.randn(e_act, m, k, device=dev) * 2.0) * torch.randn(e_act, m, k, device=dev),
            36.0,
            0.9998,
        ),
    }
    dists["llm_outlier_20x"][0][:, :, [17, 513]] *= 20.0
    dists["extreme_outlier_100x"][0][:, :, [17]] *= 100.0

    for name, (x, min_sqnr_db, min_cos) in dists.items():
        y_fp32_act = torch.bmm(x, w_all.transpose(1, 2))
        y_a8_gpu = dyn2tier_moe_dp4a_ws_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4)
        sig = float(y_fp32_act.pow(2).sum().item())
        err = float((y_fp32_act - y_a8_gpu).pow(2).sum().item())
        sqnr = 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))
        cos = float(torch.nn.functional.cosine_similarity(y_fp32_act.flatten(), y_a8_gpu.flatten(), dim=0).item())
        assert sqnr >= min_sqnr_db, f"{name}: A8-k128 SQNR {sqnr:.2f} dB < {min_sqnr_db} dB"
        assert cos >= min_cos, f"{name}: A8-k128 cos {cos:.6f} < {min_cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k", [512, 2048, 4096])
@pytest.mark.parametrize("k_w4", [0, 1, 4, 7, 8])
def test_dyn2tier_a16_m1_exact_parity_and_smart_dispatch(k: int, k_w4: int):
    """Verify M==1 A16 kernel (including K>2048 multi-tile smem FWHT-128) & default smart dispatch."""
    dev = torch.device("cuda:0")
    e_act, n = 8, 64
    k_st = e_act - k_w4
    torch.manual_seed(7000 + k + k_w4)
    x = torch.randn(e_act, 1, k, device=dev, dtype=torch.float32)
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(k_w4, n, k, dev, seed=900 + k_w4)
    st_tiles = _make_valid_st16_tiles(k_st, n, k, dev, seed=950 + k_st)

    y_a16 = dyn2tier_moe_a16_m1_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4)
    y_a16_ref = dyn2tier_moe_a16_m1_cpu(x.cpu(), w4_q.cpu(), w4_bs.cpu(), w4_gs.cpu(), st_tiles.cpu(), k_w4)
    assert torch.isfinite(y_a16).all()
    max_abs = float((y_a16.cpu() - y_a16_ref).abs().max().item())
    rel_l2 = float((y_a16.cpu() - y_a16_ref).norm().item() / max(y_a16_ref.norm().item(), 1e-8))
    assert max_abs < 5e-4, f"A16 M=1 K={k} k_w4={k_w4} max_abs={max_abs}"
    assert rel_l2 < 1e-5, f"A16 M=1 K={k} k_w4={k_w4} rel_l2={rel_l2}"

    y_hyb = dyn2tier_moe_hybrid_m1_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4)
    y_smart = dyn2tier_moe_dp4a_ws_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4)
    y_hyb_ref = dyn2tier_moe_hybrid_m1_cpu(x.cpu(), w4_q.cpu(), w4_bs.cpu(), w4_gs.cpu(), st_tiles.cpu(), k_w4)
    assert torch.equal(y_hyb, y_smart), "Default M==1 dispatch must match hybrid M==1 bitwise"
    assert torch.isfinite(y_hyb).all()
    if k_w4 > 0:
        # NVFP4 slice in hybrid mode must match pure A16 exact FP32 reference!
        assert torch.allclose(y_hyb[:k_w4].cpu(), y_a16_ref[:k_w4], rtol=1e-5, atol=5e-4)
    h_rel = float((y_hyb.cpu() - y_hyb_ref).norm().item() / max(y_hyb_ref.norm().item(), 1e-8))
    assert h_rel < 5e-4, f"Hybrid M=1 K={k} k_w4={k_w4} h_rel={h_rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_e4m3fn_exhaustive_256_byte_decode_and_nan_handling():
    """Exhaustively test all 256 FP8 E4M3FN scale bytes (including 0x7f/0xff NaNs) on GPU vs PyTorch."""
    dev = torch.device("cuda:0")
    e_act, n, k = 1, 256, 256
    # Encode E2M1 weight = +1.0 (nibble 0x2) in every position: 0x22 per packed byte.
    w4_q = torch.full((e_act, n, k // 2), 0x22, dtype=torch.uint8, device=dev)
    # Row r uses byte r in block 0, and 0.0 in blocks 1..15 so output[0, 0, r] == 16 * decode_e4m3(r).
    raw_bs = torch.zeros((e_act, n, k // 16), dtype=torch.uint8, device=dev)
    raw_bs[0, :, 0] = torch.arange(256, dtype=torch.uint8, device=dev)
    w4_bs = raw_bs.view(torch.float8_e4m3fn)
    w4_gs = torch.ones((e_act,), dtype=torch.float32, device=dev)
    st_empty = torch.empty((0, n // 16, k // 256, 328), dtype=torch.int32, device=dev)
    x = torch.ones((e_act, 1, k), dtype=torch.float32, device=dev)

    expected = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float() * 16.0
    for mode in ("hybrid", "a16", "a8"):
        y = dyn2tier_moe_dp4a_ws_cuda(x, w4_q, w4_bs, w4_gs, st_empty, k_w4=1, m1_mode=mode)[0, 0].cpu()
        assert torch.isnan(y[0x7F]) and torch.isnan(y[0xFF]), f"mode={mode}: 0x7f/0xff must decode as NaN"
        finite_mask = torch.ones(256, dtype=torch.bool)
        finite_mask[0x7F] = False
        finite_mask[0xFF] = False
        assert torch.allclose(y[finite_mask], expected[finite_mask], rtol=1e-5, atol=1e-6), (
            f"mode={mode}: E4M3FN byte decode mismatch"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_comfy_nvfp4_layout_adapter_roundtrip_and_gemv_parity():
    """Verify ComfyUI standard NVFP4 (hi_first + blocked scales) <-> Dyn2Tier adapter (<1% GEMV error)."""
    import comfy_kitchen as ck
    from comfy_kitchen.backends.nvrtc.dyn2tier_moe_kernels import (
        NVFP4_COMFY_LAYOUT,
        NVFP4_DYN2TIER_LAYOUT,
        convert_comfy_nvfp4_to_dyn2tier,
        convert_dyn2tier_to_comfy_nvfp4,
    )

    assert NVFP4_COMFY_LAYOUT != NVFP4_DYN2TIER_LAYOUT
    dev = torch.device("cuda:0")
    torch.manual_seed(2026)
    e_num, n, k = 2, 144, 512  # non-128-multiple N exercises blocked-scale padding/unpadding
    w_ref = torch.randn(e_num, n, k, device=dev, dtype=torch.float32) * 0.5

    q_list, bs_list, gs_list = [], [], []
    with ck.use_backend("eager"):
        for e in range(e_num):
            amax = w_ref[e].abs().amax().clamp_min(1e-6)
            gscale = (amax / (6.0 * 448.0)).to(torch.float32)
            q_e, bs_e = ck.quantize_nvfp4(w_ref[e], gscale, hi_first=True)
            q_list.append(q_e)
            bs_list.append(bs_e)
            gs_list.append(gscale)

    w4_q, w4_bs, w4_gs = convert_comfy_nvfp4_to_dyn2tier(q_list, bs_list, gs_list)
    assert w4_q.shape == (e_num, n, k // 2) and w4_q.dtype == torch.uint8
    assert w4_bs.shape == (e_num, n, k // 16) and w4_bs.dtype == torch.float8_e4m3fn
    assert w4_gs.shape == (e_num,) and w4_gs.dtype == torch.float32

    # Reconstructed weight matches comfy_kitchen.dequantize_nvfp4 to FP32 precision.
    w_deq_d2 = _dequant_nvfp4_ref(w4_q, w4_bs, w4_gs)
    with ck.use_backend("eager"):
        for e in range(e_num):
            w_deq_ck = ck.dequantize_nvfp4(q_list[e], gs_list[e], bs_list[e], output_type=torch.float32, hi_first=True)
            assert float((w_deq_d2[e] - w_deq_ck).abs().max().item()) < 1e-6

        # Round-trip back to ComfyUI standard layout is exact.
        rt_q, rt_bs, rt_gs = convert_dyn2tier_to_comfy_nvfp4(w4_q, w4_bs, w4_gs)
        for e in range(e_num):
            assert torch.equal(rt_q[e], q_list[e])
            w_rt = ck.dequantize_nvfp4(rt_q[e], rt_gs[e], rt_bs[e], output_type=torch.float32, hi_first=True)
            assert torch.allclose(w_rt, w_deq_d2[e], rtol=0.0, atol=1e-6)

    # GEMV on converted layout achieves <1% relative error against FP32 dequantized reference.
    x = torch.randn(e_num, 4, k, device=dev, dtype=torch.float32)
    st_empty = torch.empty((0, n // 16, k // 256, 328), dtype=torch.int32, device=dev)
    y_gpu = dyn2tier_moe_dp4a_ws_cuda(x, w4_q, w4_bs, w4_gs, st_empty, k_w4=e_num)
    y_fp32_ref = torch.bmm(x, w_deq_d2.transpose(1, 2))
    rel_err = float((y_gpu - y_fp32_ref).norm().item() / y_fp32_ref.norm().clamp_min(1e-8).item())
    assert rel_err < 0.01, f"Converted NVFP4 GEMV relative error {rel_err:.6f} >= 1%"
