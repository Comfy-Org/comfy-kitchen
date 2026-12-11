# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive audit for Single-Launch Variable-m_e Grouped dyn2tier MoE NVRTC kernels.

Covers:
  - 0 register spills & 0 stack frame bytes, static & PTX audit clean (header-free)
  - Grouped activation quantizer (FP32 & BF16 inputs, FWHT-128 cutoff via expert_offsets[k_w4])
  - 100+ randomized variable-m_e parity cases (m_e=0 empty guard, 1, 2, 3, 4, 7, 16; k_w4=0; k_st=0;
    K=512 even/odd n_rt16; K=2048; indirect expert_ids; FP32 & BF16 output)
  - Exact parity against v6 uniform kernel
  - 50/50 bitwise determinism & CUDA Graph capture safety (zero D2H sync)
  - Registry registration on nvrtc_cuda and nvrtc_cpu
"""
from __future__ import annotations

import random

import pytest
import torch

from comfy_kitchen.backends.nvrtc.dyn2tier_moe_kernels import (
    _get_dyn2tier_grouped_runtime,
    dyn2tier_moe_dp4a_ws_cuda,
    dyn2tier_moe_grouped_dp4a_ws_cpu,
    dyn2tier_moe_grouped_dp4a_ws_cuda,
    quant_act_k128_grouped_i8_cpu,
    quant_act_k128_grouped_i8_cuda,
    swiglu_quant_k128_grouped_i8_cpu,
    swiglu_quant_k128_grouped_i8_cuda,
)
from comfy_kitchen.registry import registry


def _make_valid_st16_tiles(E_st: int, N: int, K: int, device: torch.device, seed: int = 123) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    tiles = torch.randint(0, 2**30, (E_st, N // 16, K // 256, 328), dtype=torch.int32, generator=g)
    sc_bf16 = (torch.rand((E_st, N // 16, K // 256, 16), generator=g) * 0.012 + 0.002).to(torch.bfloat16)
    tiles[..., 320:] = sc_bf16.view(torch.int32)
    return tiles.to(device)


def _make_valid_nvfp4(E_w4: int, N: int, K: int, device: torch.device, seed: int = 456):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w4_q = torch.randint(0, 256, (E_w4, N, K // 2), dtype=torch.uint8, generator=g).to(device)
    w4_bs = (torch.rand((E_w4, N, K // 16), generator=g) * 1.5 + 0.05).to(torch.float8_e4m3fn).to(device)
    w4_gs = (torch.rand((E_w4,), generator=g) * 0.03 + 0.005).to(torch.float32).to(device)
    return w4_q, w4_bs, w4_gs


def _build_offsets(ms: list[int], device: torch.device) -> torch.Tensor:
    offs = [0]
    for m in ms:
        offs.append(offs[-1] + int(m))
    return torch.tensor(offs, dtype=torch.int32, device=device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_grouped_jit_zero_spills_and_static_ptx_audit():
    rt = _get_dyn2tier_grouped_runtime(torch.device("cuda:0"))
    assert rt.max_spill_bytes == 0, f"Register spill detected: {rt.max_spill_bytes} bytes"
    assert rt.static_audit.get("header_free", False) is True
    assert rt.static_audit.get("clean", False) is True
    for k, v in rt.ptx_audit.items():
        assert v == 0, f"PTX audit violation {k}={v}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k_w4", [0, 2, 5])
def test_grouped_quant_act_k128_parity_and_edges(in_dtype: torch.dtype, k_w4: int):
    dev = torch.device("cuda:0")
    eoff = _build_offsets([0, 3, 1, 5, 2], dev)
    T = int(eoff[-1].item())
    torch.manual_seed(17 + k_w4)
    x = torch.randn(T, 512, device=dev, dtype=torch.float32)
    x[0, :] = 0.0
    x[-1, :] = 0.0
    x[2, 19] = 250.0
    x[4, 300] = -250.0
    x[5, :] = 1e-6
    x_in = x.to(in_dtype)

    q_gpu, s_gpu = quant_act_k128_grouped_i8_cuda(x_in, eoff, k_w4=k_w4)
    q_cpu, s_cpu = quant_act_k128_grouped_i8_cpu(x_in.cpu(), eoff.cpu(), k_w4=k_w4)

    assert torch.isfinite(s_gpu).all()
    assert (s_gpu[0] == 0.0).all() and (q_gpu[0] == 0).all()
    assert (s_gpu[-1] == 0.0).all() and (q_gpu[-1] == 0).all()
    assert torch.allclose(s_gpu.cpu(), s_cpu, rtol=1e-4, atol=1e-6)
    b_gpu = q_gpu.cpu().view(torch.int8).to(torch.int32)
    b_cpu = q_cpu.view(torch.int8).to(torch.int32)
    assert int((b_gpu - b_cpu).abs().max().item()) <= 1

    # Empty T == 0 guard
    empty_x = torch.empty((0, 512), device=dev, dtype=in_dtype)
    empty_off = torch.zeros((4,), dtype=torch.int32, device=dev)
    qe, se = quant_act_k128_grouped_i8_cuda(empty_x, empty_off, k_w4=2)
    assert qe.shape == (0, 128) and se.shape == (0, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "K,N,ms,k_w4,use_ids",
    [
        (256, 64, [0, 1, 2, 3, 5, 9], 3, True),  # K=256 half-warp uint4 partial-lane guard
        (512, 64, [0, 1, 2, 3, 4, 5, 7, 16], 4, False),
        (2048, 64, [0, 1, 2, 3, 4, 7, 16, 0], 4, True),
        (512, 64, [1, 2, 3, 16], 0, False),  # k_w4 == 0
        (512, 64, [1, 2, 3, 16], 4, False),  # k_st == 0
        (2048, 64, [0, 0, 0, 0], 2, False),  # all empty m_e == 0
        (2048, 128, [16, 15, 9, 8, 5, 4, 3, 2, 1, 0], 5, True),
        (512, 48, [1, 3, 5, 9], 2, True),  # odd n_rt16 (non-two-tile K=512)
    ],
)
def test_grouped_explicit_edge_cases_exact_parity(K: int, N: int, ms: list[int], k_w4: int, use_ids: bool):
    dev = torch.device("cuda:0")
    E_uniq = len(ms)
    k_st = E_uniq - k_w4
    eoff = _build_offsets(ms, dev)
    T = int(eoff[-1].item())
    w4_slab = max(k_w4 + (3 if use_ids else 0), 1)
    st_slab = max(k_st + (3 if use_ids else 0), 1)
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(w4_slab, N, K, dev, seed=101 + K + k_w4)
    st_t = _make_valid_st16_tiles(st_slab, N, K, dev, seed=202 + K + k_st)

    eids = None
    if use_ids:
        rng = random.Random(555 + K + k_w4)
        eids = torch.tensor(
            [rng.randrange(w4_slab) for _ in range(k_w4)] + [rng.randrange(st_slab) for _ in range(k_st)],
            dtype=torch.int32,
            device=dev,
        )

    torch.manual_seed(303 + K + T)
    x = torch.randn(T, K, device=dev, dtype=torch.float32)
    xi, xs = quant_act_k128_grouped_i8_cuda(x, eoff, k_w4=k_w4)

    y_f32 = dyn2tier_moe_grouped_dp4a_ws_cuda(
        x, eoff, w4_q, w4_bs, w4_gs, st_t, k_w4, expert_ids=eids, x_i8x4=xi, x_sc=xs, out_dtype=torch.float32
    )
    y_ref = dyn2tier_moe_grouped_dp4a_ws_cpu(
        x.cpu(),
        eoff.cpu(),
        w4_q.cpu(),
        w4_bs.cpu(),
        w4_gs.cpu(),
        st_t.cpu(),
        k_w4,
        expert_ids=eids.cpu() if eids is not None else None,
        x_i8x4=xi.cpu(),
        x_sc=xs.cpu(),
        out_dtype=torch.float32,
    )
    assert y_f32.shape == (T, N)
    assert torch.isfinite(y_f32).all()
    if T > 0:
        rel_l2 = float((y_f32.cpu() - y_ref).norm().item() / max(y_ref.norm().item(), 1e-8))
        assert rel_l2 <= 1.5e-5, f"rel_l2={rel_l2}"

    # Verify BF16 output path matches rounded FP32 output
    y_bf16 = dyn2tier_moe_grouped_dp4a_ws_cuda(
        x, eoff, w4_q, w4_bs, w4_gs, st_t, k_w4, expert_ids=eids, x_i8x4=xi, x_sc=xs, out_dtype=torch.bfloat16
    )
    assert y_bf16.dtype == torch.bfloat16 and y_bf16.shape == (T, N)
    if T > 0:
        bf_rel = float((y_bf16.float().cpu() - y_ref.to(torch.bfloat16).float()).norm().item() / max(y_ref.norm().item(), 1e-8))
        assert bf_rel <= 1e-3, f"bf16 rel_l2={bf_rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_grouped_100_randomized_variable_me_cases_parity():
    dev = torch.device("cuda:0")
    rng = random.Random(20261211)
    max_rel = 0.0
    for idx in range(100):
        K = rng.choice([256, 512, 1024, 2048])
        N = rng.choice([32, 48, 64, 128])
        E_uniq = rng.randint(1, 12)
        k_w4 = rng.randint(0, E_uniq)
        k_st = E_uniq - k_w4
        ms = [rng.choice([0, 1, 1, 1, 2, 2, 3, 4, 5, 7, 8, 9, 13, 16]) for _ in range(E_uniq)]
        eoff = _build_offsets(ms, dev)
        T = int(eoff[-1].item())
        use_ids = (idx % 2 == 0)
        w4_slab = max(k_w4 + (3 if use_ids else 0), 1)
        st_slab = max(k_st + (3 if use_ids else 0), 1)
        w4_q, w4_bs, w4_gs = _make_valid_nvfp4(w4_slab, N, K, dev, seed=1000 + idx)
        st_t = _make_valid_st16_tiles(st_slab, N, K, dev, seed=2000 + idx)
        eids = None
        if use_ids:
            eids = torch.tensor(
                [rng.randrange(w4_slab) for _ in range(k_w4)] + [rng.randrange(st_slab) for _ in range(k_st)],
                dtype=torch.int32,
                device=dev,
            )
        torch.manual_seed(3000 + idx)
        x = torch.randn(T, K, device=dev, dtype=torch.float32)
        xi, xs = quant_act_k128_grouped_i8_cuda(x, eoff, k_w4=k_w4)
        y_gpu = dyn2tier_moe_grouped_dp4a_ws_cuda(
            x, eoff, w4_q, w4_bs, w4_gs, st_t, k_w4, expert_ids=eids, x_i8x4=xi, x_sc=xs
        )
        y_ref = dyn2tier_moe_grouped_dp4a_ws_cpu(
            x.cpu(),
            eoff.cpu(),
            w4_q.cpu(),
            w4_bs.cpu(),
            w4_gs.cpu(),
            st_t.cpu(),
            k_w4,
            expert_ids=eids.cpu() if eids is not None else None,
            x_i8x4=xi.cpu(),
            x_sc=xs.cpu(),
        )
        if T > 0:
            rel = float((y_gpu.cpu() - y_ref).norm().item() / max(y_ref.norm().item(), 1e-8))
            max_rel = max(max_rel, rel)
            assert rel <= 1.5e-5, f"Case {idx} failed: rel={rel}"
    assert max_rel <= 1.5e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 2, 3, 4, 7, 8, 13, 16])
def test_grouped_exact_parity_vs_v6_uniform(M: int):
    dev = torch.device("cuda:0")
    E_act, k_w4, N, K = 8, 4, 128, 512
    torch.manual_seed(400 + M)
    x = torch.randn(E_act, M, K, device=dev, dtype=torch.float32)
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(k_w4, N, K, dev, seed=410 + M)
    st_t = _make_valid_st16_tiles(E_act - k_w4, N, K, dev, seed=420 + M)

    y_v6 = dyn2tier_moe_dp4a_ws_cuda(x, w4_q, w4_bs, w4_gs, st_t, k_w4, m1_mode="a8")
    eoff = torch.arange(0, E_act * M + 1, M, dtype=torch.int32, device=dev)
    y_grp = dyn2tier_moe_grouped_dp4a_ws_cuda(
        x.reshape(E_act * M, K), eoff, w4_q, w4_bs, w4_gs, st_t, k_w4
    ).reshape(E_act, M, N)

    rel = float((y_grp - y_v6).norm().item() / max(y_v6.norm().item(), 1e-8))
    assert rel <= 1e-6, f"M={M} vs v6 rel={rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_grouped_50x_bitwise_determinism_and_cuda_graph_safety():
    dev = torch.device("cuda:0")
    ms = [16, 7, 4, 2, 1, 0, 1, 3, 9]
    k_w4, N, K = 5, 128, 2048
    eoff = _build_offsets(ms, dev)
    T = int(eoff[-1].item())
    w4_q, w4_bs, w4_gs = _make_valid_nvfp4(8, N, K, dev, seed=71)
    st_t = _make_valid_st16_tiles(8, N, K, dev, seed=72)
    eids = torch.tensor([0, 2, 4, 6, 7, 1, 3, 5, 7], dtype=torch.int32, device=dev)

    # Zero input -> exact zero output
    y_zero = dyn2tier_moe_grouped_dp4a_ws_cuda(
        torch.zeros(T, K, device=dev), eoff, w4_q, w4_bs, w4_gs, st_t, k_w4, expert_ids=eids
    )
    assert (y_zero == 0.0).all()

    torch.manual_seed(99)
    x = torch.randn(T, K, device=dev)
    x[0, 17] = 100.0
    x[1, 255] = -100.0
    x[2, :] = -torch.abs(x[2, :])
    x[3, :] *= 1e-6

    y0 = dyn2tier_moe_grouped_dp4a_ws_cuda(x, eoff, w4_q, w4_bs, w4_gs, st_t, k_w4, expert_ids=eids)
    assert torch.isfinite(y0).all()
    for _ in range(50):
        yi = dyn2tier_moe_grouped_dp4a_ws_cuda(x, eoff, w4_q, w4_bs, w4_gs, st_t, k_w4, expert_ids=eids)
        assert torch.equal(y0, yi), "Non-deterministic bitwise drift detected!"

    # Verify zero D2H sync inside CUDA Graph capture & bitwise match with eager
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_graph = dyn2tier_moe_grouped_dp4a_ws_cuda(x, eoff, w4_q, w4_bs, w4_gs, st_t, k_w4, expert_ids=eids)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y0, y_graph), "CUDA Graph output diverged from eager!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("K_down", [128, 512, 1024])
@pytest.mark.parametrize("k_w4", [0, 2, 5])
def test_swiglu_quant_k128_grouped_parity_and_edges(in_dtype: torch.dtype, K_down: int, k_w4: int):
    dev = torch.device("cuda:0")
    eoff = _build_offsets([0, 3, 1, 5, 2], dev)
    T = int(eoff[-1].item())
    torch.manual_seed(77 + K_down + k_w4)
    gu = torch.randn(T, 2 * K_down, device=dev, dtype=torch.float32)
    gu[0, :] = 0.0
    gu[-1, :] = 0.0
    gu[1, 5] = -100.0  # large negative gate -> silu == 0, finite (no NaN)
    gu[1, K_down + 5] = 1e4
    gu[2, 19] = 100.0  # large positive gate -> silu == gate
    gu[2, K_down + 19] = -2.5
    gu[4, :] *= 1e-6
    gu_in = gu.to(in_dtype)

    q_fused, s_fused = swiglu_quant_k128_grouped_i8_cuda(gu_in, eoff, k_w4=k_w4)
    q_cpu, s_cpu = swiglu_quant_k128_grouped_i8_cpu(gu_in.cpu(), eoff.cpu(), k_w4=k_w4)

    # Separate FP32 SwiGLU + quant_act_k128_grouped_i8 GPU reference
    g_sep, u_sep = gu_in.float().chunk(2, dim=-1)
    mid_sep = torch.nn.functional.silu(g_sep) * u_sep
    q_sep, s_sep = quant_act_k128_grouped_i8_cuda(mid_sep, eoff, k_w4=k_w4)

    assert q_fused.shape == (T, K_down // 4) and s_fused.shape == (T, K_down // 128)
    assert torch.isfinite(s_fused).all()
    assert (s_fused[0] == 0.0).all() and (q_fused[0] == 0).all()
    assert (s_fused[-1] == 0.0).all() and (q_fused[-1] == 0).all()

    # Exact parity vs separate GPU SwiGLU + quant_act_k128_grouped_i8 (max_rel <= 1e-5)
    sc_rel_sep = float((s_fused - s_sep).norm().item() / max(s_sep.norm().item(), 1e-8))
    assert sc_rel_sep <= 1e-5, f"scale rel vs separate={sc_rel_sep}"
    deq_fused = q_fused.view(torch.int8).reshape(T, K_down // 128, 128).float() * s_fused.unsqueeze(-1)
    deq_sep = q_sep.view(torch.int8).reshape(T, K_down // 128, 128).float() * s_sep.unsqueeze(-1)
    deq_rel = float((deq_fused - deq_sep).norm().item() / max(deq_sep.norm().item(), 1e-8))
    assert deq_rel <= 1e-5, f"deq rel vs separate={deq_rel}"
    assert int((q_fused.view(torch.int8).to(torch.int32) - q_sep.view(torch.int8).to(torch.int32)).abs().max().item()) <= 1

    # Exact parity vs CPU reference
    assert torch.allclose(s_fused.cpu(), s_cpu, rtol=1e-4, atol=1e-6)
    assert int((q_fused.cpu().view(torch.int8).to(torch.int32) - q_cpu.view(torch.int8).to(torch.int32)).abs().max().item()) <= 1

    # Empty T == 0 guard
    empty_gu = torch.empty((0, 2 * K_down), device=dev, dtype=in_dtype)
    empty_off = torch.zeros((4,), dtype=torch.int32, device=dev)
    qe, se = swiglu_quant_k128_grouped_i8_cuda(empty_gu, empty_off, k_w4=2)
    assert qe.shape == (0, K_down // 4) and se.shape == (0, K_down // 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("io_dtype", [torch.float32, torch.bfloat16])
def test_swiglu_quant_bridge_end_to_end_parity_50x_det_and_cuda_graph(io_dtype: torch.dtype):
    dev = torch.device("cuda:0")
    ms = [15, 7, 4, 2, 1, 0, 1, 2, 5]
    k_w4, D_model, K_down = 5, 512, 512
    eoff = _build_offsets(ms, dev)
    T = int(eoff[-1].item())
    eids = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3], dtype=torch.int32, device=dev)

    w4_gu = _make_valid_nvfp4(6, 2 * K_down, D_model, dev, seed=801)
    st_gu = _make_valid_st16_tiles(5, 2 * K_down, D_model, dev, seed=802)
    w4_dn = _make_valid_nvfp4(6, D_model, K_down, dev, seed=803)
    st_dn = _make_valid_st16_tiles(5, D_model, K_down, dev, seed=804)

    torch.manual_seed(805)
    x = (torch.randn(T, D_model, device=dev) * 0.25).to(io_dtype)

    def run_fused():
        gu = dyn2tier_moe_grouped_dp4a_ws_cuda(
            x, eoff, *w4_gu, st_gu, k_w4, expert_ids=eids, out_dtype=io_dtype
        )
        xi, xs = swiglu_quant_k128_grouped_i8_cuda(gu, eoff, k_w4=k_w4)
        return dyn2tier_moe_grouped_dp4a_ws_cuda(
            gu, eoff, *w4_dn, st_dn, k_w4, expert_ids=eids, x_i8x4=xi, x_sc=xs, out_dtype=torch.float32
        )

    def run_separate():
        gu = dyn2tier_moe_grouped_dp4a_ws_cuda(
            x, eoff, *w4_gu, st_gu, k_w4, expert_ids=eids, out_dtype=io_dtype
        )
        gm, um = gu.float().chunk(2, dim=-1)
        mid = torch.nn.functional.silu(gm) * um
        xi, xs = quant_act_k128_grouped_i8_cuda(mid, eoff, k_w4=k_w4)
        return dyn2tier_moe_grouped_dp4a_ws_cuda(
            mid, eoff, *w4_dn, st_dn, k_w4, expert_ids=eids, x_i8x4=xi, x_sc=xs, out_dtype=torch.float32
        )

    y_fused = run_fused()
    y_sep = run_separate()
    assert torch.isfinite(y_fused).all()
    rel = float((y_fused - y_sep).norm().item() / max(y_sep.norm().item(), 1e-8))
    assert rel <= 1e-5, f"Bridge parity failed ({io_dtype}): rel={rel}"

    # 50/50 bitwise determinism
    for _ in range(50):
        assert torch.equal(y_fused, run_fused()), "Non-deterministic bitwise drift in SwiGLU-quant bridge!"

    # CUDA Graph capture safety & bitwise match with eager
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_graph = run_fused()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_fused, y_graph), "CUDA Graph bridge output diverged from eager!"


def test_grouped_ops_registered_in_comfy_kitchen():
    assert registry.get_constraints("nvrtc_cpu", "quant_act_k128_grouped_i8") is not None
    assert registry.get_constraints("nvrtc_cpu", "swiglu_quant_k128_grouped_i8") is not None
    assert registry.get_constraints("nvrtc_cpu", "dyn2tier_moe_grouped_dp4a_ws") is not None
    if torch.cuda.is_available():
        assert registry.get_constraints("nvrtc_cuda", "quant_act_k128_grouped_i8") is not None
        assert registry.get_constraints("nvrtc_cuda", "swiglu_quant_k128_grouped_i8") is not None
        assert registry.get_constraints("nvrtc_cuda", "dyn2tier_moe_grouped_dp4a_ws") is not None
