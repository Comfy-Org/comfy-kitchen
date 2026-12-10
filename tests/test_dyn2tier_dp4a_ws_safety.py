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


def _make_valid_st16_tiles(E_st: int, N: int, K: int, device: torch.device, seed: int = 123) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    tiles = torch.randint(0, 2**30, (E_st, N // 16, K // 256, 328), dtype=torch.int32, generator=g)
    sc_bf16 = (torch.rand((E_st, N // 16, K // 256, 16), generator=g) * 0.012 + 0.002).to(torch.bfloat16)
    tiles[..., 320:] = sc_bf16.view(torch.int32)
    return tiles.to(device)


def _make_valid_nvfp4(k_w4: int, N: int, K: int, device: torch.device, seed: int = 456):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w4_q = torch.randint(0, 256, (k_w4, N, K // 2), dtype=torch.uint8, generator=g).to(device)
    w4_bs = (torch.rand((k_w4, N, K // 16), generator=g) * 1.5 + 0.05).to(torch.float8_e4m3fn).to(device)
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
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 7, 8, 9, 13, 16])
@pytest.mark.parametrize("k_w4", [0, 1, 4, 7, 8])
def test_dyn2tier_arbitrary_m_and_splits_exact_parity(M: int, k_w4: int):
    dev = torch.device("cuda:0")
    E_act, N, K = 8, 64, 512
    k_st = E_act - k_w4
    torch.manual_seed(1000 + M * 17 + k_w4)
    x = torch.randn(E_act, M, K, device=dev, dtype=torch.float32)
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(k_w4, N, K, dev, seed=200 + k_w4)
    st_tiles = _make_valid_st16_tiles(k_st, N, K, dev, seed=300 + k_st)

    x_i8x4, x_sc = quant_act_k128_dual_i8_cuda(x, k_w4=k_w4)
    y_gpu = dyn2tier_moe_dp4a_ws_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4, x_i8x4=x_i8x4, x_sc=x_sc)
    y_ref = dyn2tier_moe_dp4a_ws_cpu(
        x.cpu(), w4_q.cpu(), w4_bs.cpu(), w4_gs.cpu(), st_tiles.cpu(), k_w4,
        x_i8x4=x_i8x4.cpu(), x_sc=x_sc.cpu(),
    )

    assert y_gpu.shape == (E_act, M, N)
    assert torch.isfinite(y_gpu).all()
    max_abs = float((y_gpu.cpu() - y_ref).abs().max().item())
    rel_l2 = float((y_gpu.cpu() - y_ref).norm().item() / max(y_ref.norm().item(), 1e-8))
    assert max_abs < 5e-4, f"M={M} k_w4={k_w4} max_abs={max_abs}"
    assert rel_l2 < 1e-5, f"M={M} k_w4={k_w4} rel_l2={rel_l2}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_adversarial_inputs_and_50x_bitwise_determinism():
    dev = torch.device("cuda:0")
    E_act, M, N, K, k_w4 = 8, 13, 128, 512, 4
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(k_w4, N, K, dev, seed=71)
    st_tiles = _make_valid_st16_tiles(E_act - k_w4, N, K, dev, seed=72)

    y_zero = dyn2tier_moe_dp4a_ws_cuda(torch.zeros(E_act, M, K, device=dev), w4_q, w4_bs, w4_gs, st_tiles, k_w4)
    assert (y_zero == 0.0).all()

    torch.manual_seed(99)
    x = torch.randn(E_act, M, K, device=dev)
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
    E_act, M, N, K, k_w4 = 8, 8, 256, 2048, 4
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(k_w4, N, K, dev, seed=801)
    st_tiles = _make_valid_st16_tiles(E_act - k_w4, N, K, dev, seed=802)

    # Exact dequantized FP32 weights in ORIGINAL (unrotated) weight space!
    w_all = torch.cat([
        _dequant_nvfp4_ref(w4_q.cpu(), w4_bs.cpu(), w4_gs.cpu()),
        _dequant_st16_tiles_ref(st_tiles.cpu(), inverse_fwht=True),
    ], dim=0).to(dev)

    torch.manual_seed(2026)
    dists = {
        "gaussian": (torch.randn(E_act, M, K, device=dev), 40.0, 0.9999),
        "student_t_df3": (torch.distributions.StudentT(3.0).sample((E_act, M, K)).to(dev), 34.0, 0.9997),
        "llm_outlier_20x": (torch.randn(E_act, M, K, device=dev), 36.0, 0.9998),
        "extreme_outlier_100x": (torch.randn(E_act, M, K, device=dev), 32.0, 0.9995),
        "silu_gate_post_act": (
            torch.nn.functional.silu(torch.randn(E_act, M, K, device=dev) * 2.0) * torch.randn(E_act, M, K, device=dev),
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
@pytest.mark.parametrize("K", [512, 2048, 4096])
@pytest.mark.parametrize("k_w4", [0, 1, 4, 7, 8])
def test_dyn2tier_a16_m1_exact_parity_and_smart_dispatch(K: int, k_w4: int):
    """Verify M==1 A16 kernel (including K>2048 multi-tile smem FWHT-128) & default smart dispatch."""
    dev = torch.device("cuda:0")
    E_act, N = 8, 64
    k_st = E_act - k_w4
    torch.manual_seed(7000 + K + k_w4)
    x = torch.randn(E_act, 1, K, device=dev, dtype=torch.float32)
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(k_w4, N, K, dev, seed=900 + k_w4)
    st_tiles = _make_valid_st16_tiles(k_st, N, K, dev, seed=950 + k_st)

    y_a16 = dyn2tier_moe_a16_m1_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4)
    y_a16_ref = dyn2tier_moe_a16_m1_cpu(x.cpu(), w4_q.cpu(), w4_bs.cpu(), w4_gs.cpu(), st_tiles.cpu(), k_w4)
    assert torch.isfinite(y_a16).all()
    max_abs = float((y_a16.cpu() - y_a16_ref).abs().max().item())
    rel_l2 = float((y_a16.cpu() - y_a16_ref).norm().item() / max(y_a16_ref.norm().item(), 1e-8))
    assert max_abs < 5e-4, f"A16 M=1 K={K} k_w4={k_w4} max_abs={max_abs}"
    assert rel_l2 < 1e-5, f"A16 M=1 K={K} k_w4={k_w4} rel_l2={rel_l2}"

    y_hyb = dyn2tier_moe_hybrid_m1_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4)
    y_smart = dyn2tier_moe_dp4a_ws_cuda(x, w4_q, w4_bs, w4_gs, st_tiles, k_w4)
    y_hyb_ref = dyn2tier_moe_hybrid_m1_cpu(x.cpu(), w4_q.cpu(), w4_bs.cpu(), w4_gs.cpu(), st_tiles.cpu(), k_w4)
    assert torch.equal(y_hyb, y_smart), "Default M==1 dispatch must match hybrid M==1 bitwise"
    assert torch.isfinite(y_hyb).all()
    if k_w4 > 0:
        # NVFP4 slice in hybrid mode must match pure A16 exact FP32 reference!
        assert torch.allclose(y_hyb[:k_w4].cpu(), y_a16_ref[:k_w4], rtol=1e-5, atol=5e-4)
    h_rel = float((y_hyb.cpu() - y_hyb_ref).norm().item() / max(y_hyb_ref.norm().item(), 1e-8))
    assert h_rel < 5e-4, f"Hybrid M=1 K={K} k_w4={k_w4} h_rel={h_rel}"
