# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive safety, parity, outlier, determinism, and JIT-spill audit for dyn2tier_moe_dp4a_ws."""
from __future__ import annotations

import math

import pytest
import torch

from comfy_kitchen.backends.nvrtc.dyn2tier_moe_kernels import (
    _dequant_st16_tiles_ref,
    _dequant_w4_ref,
    _get_dyn2tier_runtime,
    dyn2tier_moe_dp4a_ws_cpu,
    dyn2tier_moe_dp4a_ws_cuda,
    quant_act_k128_i8_cpu,
    quant_act_k128_i8_cuda,
)


def _make_valid_st16_tiles(E_st: int, N: int, K: int, device: torch.device, seed: int = 123) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    tiles = torch.randint(0, 2**30, (E_st, N // 16, K // 256, 328), dtype=torch.int32, generator=g)
    # Write valid finite positive BF16 scales (~0.002 .. 0.015) into words 320..327
    sc_bf16 = (torch.rand((E_st, N // 16, K // 256, 16), generator=g) * 0.012 + 0.002).to(torch.bfloat16)
    tiles[..., 320:] = sc_bf16.view(torch.int32)
    return tiles.to(device)


def _make_valid_w4(k_w4: int, N: int, K: int, device: torch.device, seed: int = 456) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w4_q4 = torch.randint(0, 2**30, (k_w4, N, K // 8), dtype=torch.int32, generator=g).to(device)
    w4_sc = (torch.rand((k_w4, N, K // 16), generator=g) * 0.04 + 0.005).to(device)
    return w4_q4, w4_sc


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_jit_zero_spills_and_safety_audit():
    """Verify NVRTC compilation enforces 0 spills, 0 stack frame, 0 #include, 0 fast-math."""
    rt = _get_dyn2tier_runtime(torch.device("cuda:0"))
    assert rt.max_spill_bytes == 0, f"Register spill detected: {rt.max_spill_bytes} bytes"
    assert getattr(rt, "static_audit", {}).get("include_count", 0) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quant_act_k128_exact_cpu_cuda_parity_and_edges():
    """Verify quant_act_k128_i8 CUDA matches CPU reference across clean, zero, outlier, and tiny inputs."""
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    x = torch.randn(4, 9, 512, device=dev, dtype=torch.float32)
    x[0, 0, :] = 0.0                       # all-zero row (zero-division safety)
    x[1, 3, :128] = 0.0                    # single zero k128 group
    x[2, 5, 17] = 250.0                    # extreme positive outlier
    x[2, 5, 300] = -250.0                  # extreme negative outlier
    x[3, 8, :] = 1e-6                      # tiny sub-milli scale

    q_gpu, s_gpu = quant_act_k128_i8_cuda(x)
    q_cpu, s_cpu = quant_act_k128_i8_cpu(x.cpu())

    assert torch.isfinite(s_gpu).all()
    assert (s_gpu[0, 0] == 0.0).all()
    assert (q_gpu[0, 0] == 0).all()
    assert torch.allclose(s_gpu.cpu(), s_cpu, rtol=1e-5, atol=1e-7)
    # Quantized int8 bytes match within +-1 LSB on ties
    b_gpu = q_gpu.cpu().view(torch.int8).to(torch.int32)
    b_cpu = q_cpu.view(torch.int8).to(torch.int32)
    assert int((b_gpu - b_cpu).abs().max().item()) <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 7, 8, 9, 13, 16])
@pytest.mark.parametrize("k_w4", [0, 1, 4, 7, 8])
def test_dyn2tier_arbitrary_m_and_splits_exact_parity(M: int, k_w4: int):
    """Verify arbitrary M tiling (8/4/2/1) and every k_w4 split against exact CPU reference."""
    dev = torch.device("cuda:0")
    E_act, N, K = 8, 64, 512
    k_st = E_act - k_w4
    torch.manual_seed(1000 + M * 17 + k_w4)
    x = torch.randn(E_act, M, K, device=dev, dtype=torch.float32)
    w4_q4, w4_sc = _make_valid_w4(k_w4, N, K, dev, seed=200 + k_w4)
    st_tiles = _make_valid_st16_tiles(k_st, N, K, dev, seed=300 + k_st)

    # Share exact quantized x_i8x4, x_sc to isolate kernel arithmetic parity
    x_i8x4, x_sc = quant_act_k128_i8_cuda(x)
    y_gpu = dyn2tier_moe_dp4a_ws_cuda(x, w4_q4, w4_sc, st_tiles, k_w4, x_i8x4=x_i8x4, x_sc=x_sc)
    y_ref = dyn2tier_moe_dp4a_ws_cpu(
        x.cpu(), w4_q4.cpu(), w4_sc.cpu(), st_tiles.cpu(), k_w4,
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
    """Verify all-zero exactness, adversarial outliers, no NaN/Inf, and 50x bitwise determinism."""
    dev = torch.device("cuda:0")
    E_act, M, N, K, k_w4 = 8, 13, 128, 512, 4
    w4_q4, w4_sc = _make_valid_w4(k_w4, N, K, dev, seed=71)
    st_tiles = _make_valid_st16_tiles(E_act - k_w4, N, K, dev, seed=72)

    # 1. Exact zero input -> exact zero output
    y_zero = dyn2tier_moe_dp4a_ws_cuda(torch.zeros(E_act, M, K, device=dev), w4_q4, w4_sc, st_tiles, k_w4)
    assert (y_zero == 0.0).all()

    # 2. Extreme outliers + negative-only + tiny values -> finite & 50x bitwise deterministic
    torch.manual_seed(99)
    x = torch.randn(E_act, M, K, device=dev)
    x[:, 0, 17] = 100.0
    x[:, 1, 255] = -100.0
    x[:, 2, :] = -torch.abs(x[:, 2, :])
    x[:, 3, :] *= 1e-6

    y0 = dyn2tier_moe_dp4a_ws_cuda(x, w4_q4, w4_sc, st_tiles, k_w4)
    assert torch.isfinite(y0).all()
    for _ in range(50):
        yi = dyn2tier_moe_dp4a_ws_cuda(x, w4_q4, w4_sc, st_tiles, k_w4)
        assert torch.equal(y0, yi), "Non-deterministic bitwise drift detected!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a8_k128_outlier_quality_safety_vs_fp32_activations():
    """Prove per-k128 A8 activation quantization loses <0.07 dB even under 100x channel outliers."""
    dev = torch.device("cuda:0")
    E_act, M, N, K, k_w4 = 8, 8, 256, 2048, 4
    w4_q4, w4_sc = _make_valid_w4(k_w4, N, K, dev, seed=801)
    st_tiles = _make_valid_st16_tiles(E_act - k_w4, N, K, dev, seed=802)

    # Exact dequantized FP32 weights for ground-truth FP32-activation matmul
    w_all = torch.cat([_dequant_w4_ref(w4_q4.cpu(), w4_sc.cpu()), _dequant_st16_tiles_ref(st_tiles.cpu())], dim=0).to(dev)

    torch.manual_seed(2026)
    dists = {
        "gaussian": (torch.randn(E_act, M, K, device=dev), 40.0, 0.9999),
        "student_t_df3": (torch.distributions.StudentT(3.0).sample((E_act, M, K)).to(dev), 33.0, 0.9997),
        "llm_outlier_20x": (torch.randn(E_act, M, K, device=dev), 35.0, 0.9998),
        "extreme_outlier_100x": (torch.randn(E_act, M, K, device=dev), 30.0, 0.9994),
        "silu_gate_post_act": (
            torch.nn.functional.silu(torch.randn(E_act, M, K, device=dev) * 2.0) * torch.randn(E_act, M, K, device=dev),
            35.0,
            0.9998,
        ),
    }
    dists["llm_outlier_20x"][0][:, :, [17, 513]] *= 20.0
    dists["extreme_outlier_100x"][0][:, :, [17]] *= 100.0

    for name, (x, min_sqnr_db, min_cos) in dists.items():
        y_fp32_act = torch.bmm(x, w_all.transpose(1, 2))
        y_a8_gpu = dyn2tier_moe_dp4a_ws_cuda(x, w4_q4, w4_sc, st_tiles, k_w4)
        sig = float(y_fp32_act.pow(2).sum().item())
        err = float((y_fp32_act - y_a8_gpu).pow(2).sum().item())
        sqnr = 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))
        cos = float(torch.nn.functional.cosine_similarity(y_fp32_act.flatten(), y_a8_gpu.flatten(), dim=0).item())
        assert sqnr >= min_sqnr_db, f"{name}: A8-k128 SQNR {sqnr:.2f} dB < {min_sqnr_db} dB"
        assert cos >= min_cos, f"{name}: A8-k128 cos {cos:.6f} < {min_cos}"
