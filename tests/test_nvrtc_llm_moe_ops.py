# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU and live CUDA tests for LLM, MoE, and KV-cache NVRTC ops."""

from __future__ import annotations

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends.nvrtc.llm_moe_kernels import (
    LLM_MOE_NVRTC_KERNELS_SRC,
    _get_llm_moe_runtime,
    resolve_router_n_pad,
)
from comfy_kitchen.backends.nvrtc.runtime import static_audit_nvrtc_source
from comfy_kitchen.exceptions import NoCapableBackendError


def test_llm_moe_source_static_audit_clean() -> None:
    stats = static_audit_nvrtc_source(LLM_MOE_NVRTC_KERNELS_SRC)
    assert stats["header_free"] is True
    assert stats["clean"] is True


@pytest.mark.parametrize("quant_format", ["W4A16", "W4A8", "W6A8"])
def test_moe_pipeline_cpu_decode_formats(quant_format: str) -> None:
    torch.manual_seed(7)
    m, d, e, k, d_exp = 4, 64, 16, 4, 32
    x = torch.randn(m, d, dtype=torch.bfloat16)
    rms_w = torch.ones(d, dtype=torch.bfloat16)
    router_logits = torch.randn(m, e, dtype=torch.float32)

    pro = ck.moe_prologue_fused(x, rms_w, router_logits, top_k=k, quant_format=quant_format)
    assert pro["topk_ids"].shape == (m, k)
    assert pro["topk_w"].shape == (m, k)
    assert torch.allclose(pro["topk_w"].sum(dim=-1), torch.ones(m), atol=1e-4)
    if quant_format == "W4A16":
        assert pro["act_bf16"].shape == (m * k, d)
        assert pro["act_bf16"].dtype == torch.bfloat16
    else:
        assert pro["q_act"].shape == (m * k, d)
        assert pro["q_act"].dtype == torch.int8

    gate_up = torch.randn(m * k, 2 * d_exp, dtype=torch.bfloat16)
    mid = ck.moe_swiglu_quant_fused(gate_up, quant_format=quant_format)
    if quant_format == "W4A16":
        assert mid["act_bf16"].shape == (m * k, d_exp)
    else:
        assert mid["q_act"].shape == (m * k, d_exp)

    down_out = torch.randn(m * k, d, dtype=torch.bfloat16)
    down_scale = torch.ones(m * k, dtype=torch.float32)
    shared = torch.randn(m, d, dtype=torch.bfloat16)
    y = ck.moe_epilogue_scatter_fused(
        down_out, down_scale, pro["topk_w"], shared_out=shared, quant_format=quant_format
    )
    assert y.shape == (m, d)
    assert y.dtype == torch.bfloat16


def test_moe_nvfp4_prefill_guard_and_witness_cpu() -> None:
    torch.manual_seed(11)
    # Decode M < 64 MUST be rejected for NVFP4 across prologue, SwiGLU, and epilogue
    x_small = torch.randn(8, 64, dtype=torch.bfloat16)
    rms_w = torch.ones(64, dtype=torch.bfloat16)
    rl_small = torch.randn(8, 16, dtype=torch.float32)
    with pytest.raises(NoCapableBackendError):
        ck.moe_prologue_fused(x_small, rms_w, rl_small, top_k=4, quant_format="NVFP4")

    # SwiGLU NVFP4 without witness tensor MUST be rejected
    gu_prefill = torch.randn(64 * 4, 64, dtype=torch.bfloat16)
    with pytest.raises(NoCapableBackendError):
        ck.moe_swiglu_quant_fused(gu_prefill, quant_format="NVFP4", top_k=4)

    # Prefill M == 64 with topk_ids witness succeeds
    x_pf = torch.randn(64, 64, dtype=torch.bfloat16)
    rl_pf = torch.randn(64, 16, dtype=torch.float32)
    pro = ck.moe_prologue_fused(x_pf, rms_w, rl_pf, top_k=4, quant_format="NVFP4")
    assert pro["q_fp4"].shape == (64 * 4, 32)
    assert pro["sf_fp8"].shape == (64 * 4, 4)

    mid = ck.moe_swiglu_quant_fused(gu_prefill, quant_format="NVFP4", top_k=4, topk_ids=pro["topk_ids"])
    assert mid["q_fp4"].shape == (64 * 4, 16)
    assert mid["sf_fp8"].shape == (64 * 4, 2)


def test_kv_int8_finite_fp16_clamp_cpu() -> None:
    # Include NaN, +inf, -inf, and >65504 values
    kv = torch.randn(2, 4, 128, dtype=torch.float32)
    kv[0, 0, 0] = float("nan")
    kv[0, 0, 1] = float("inf")
    kv[0, 0, 2] = -1e10
    q, sc = ck.kv_int8_quantize(kv)
    assert q.dtype == torch.int8
    assert sc.dtype == torch.float16
    assert torch.isfinite(sc).all()
    dq = ck.kv_int8_dequantize(q, sc, out_dtype=torch.float32)
    assert torch.isfinite(dq).all()

    with pytest.raises(NoCapableBackendError):
        ck.kv_int8_quantize(kv, finite_fp16_clamp=False)


def test_router_gdn_lm_head_rmsnorm_swiglu_cpu() -> None:
    torch.manual_seed(13)
    assert resolve_router_n_pad("prefill") == 264
    assert resolve_router_n_pad("decode") == 272

    h = torch.randn(3, 64, dtype=torch.float32)
    w = torch.randn(257, 64, dtype=torch.float32)
    out_pf = ck.router_padded_f32(h, w, phase="prefill")
    out_dec = ck.router_padded_f32(h, w, phase="decode")
    assert out_pf.shape == (3, 257)
    assert torch.allclose(out_pf, out_dec, atol=1e-5)

    x = torch.randn(4, 128, dtype=torch.float32)
    gate = torch.randn(4, 128, dtype=torch.float32)
    nw = torch.ones(128, dtype=torch.float32)
    gdn = ck.gdn_norm_gated(x, gate, nw)
    ref_gdn = (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nw) * torch.sigmoid(gate)
    assert torch.allclose(gdn, ref_gdn, atol=1e-5)

    # Exact-INT8 lm_head with shortlist rescore
    v, k = 128, 64
    w_f32 = torch.randn(v, k, dtype=torch.float32)
    w_sc = torch.clamp(w_f32.abs().amax(dim=-1) / 127.0, min=1e-8)
    w_i8 = torch.round((w_f32 / w_sc.unsqueeze(-1)).clamp(-127.0, 127.0)).to(torch.int8)
    err_l2 = torch.linalg.norm(w_f32 - w_i8.float() * w_sc.unsqueeze(-1), dim=-1)
    logits = ck.exact_int8_lm_head(h, w_i8, w_sc, rescore_weights=w_f32, row_err_l2=err_l2)
    exact_ref = h @ w_f32.t()
    assert logits.argmax(dim=-1).equal(exact_ref.argmax(dim=-1))

    rn = ck.rmsnorm_f32(x, nw)
    assert torch.allclose(rn, x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6), atol=1e-5)

    sw = ck.swiglu_residual_f32(gate, x, x, residual_scale=0.05)
    assert torch.allclose(sw, x + 0.05 * (torch.nn.functional.silu(gate) * x), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_llm_moe_kv_live_cuda_parity_and_zero_spills() -> None:
    torch.manual_seed(42)

    # 1. MoE prologue + SwiGLU + epilogue across W4A16, W4A8, W6A8, and NVFP4 prefill (M=64)
    for fmt, m in [("W4A16", 4), ("W4A8", 4), ("W6A8", 4), ("NVFP4", 64)]:
        d, e, k, d_exp = 64, 257, 4, 32
        x_cpu = torch.randn(m, d, dtype=torch.bfloat16)
        w_cpu = torch.randn(d, dtype=torch.bfloat16)
        rl_cpu = torch.randn(m, e, dtype=torch.float32)
        if fmt == "W4A8":
            rl_cpu[0, 3] = float("nan")  # NaN router logit mask check

        pro_cpu = ck.moe_prologue_fused(x_cpu, w_cpu, rl_cpu, top_k=k, quant_format=fmt)
        pro_gpu = ck.moe_prologue_fused(
            x_cpu.cuda(), w_cpu.cuda(), rl_cpu.cuda(), top_k=k, quant_format=fmt
        )
        assert torch.equal(pro_cpu["topk_ids"], pro_gpu["topk_ids"].cpu())
        assert torch.allclose(pro_cpu["topk_w"], pro_gpu["topk_w"].cpu(), atol=1e-5)
        if fmt == "NVFP4":
            assert torch.equal(pro_cpu["sf_fp8"], pro_gpu["sf_fp8"].cpu())
            assert torch.equal(pro_cpu["q_fp4"], pro_gpu["q_fp4"].cpu())
        elif fmt == "W4A16":
            assert torch.allclose(pro_cpu["act_bf16"].float(), pro_gpu["act_bf16"].cpu().float(), atol=1e-2)
        else:
            assert (pro_cpu["q_act"].int() - pro_gpu["q_act"].cpu().int()).abs().max().item() <= 1

        gu_cpu = torch.randn(m * k, 2 * d_exp, dtype=torch.bfloat16)
        kw = {"quant_format": fmt, "top_k": k}
        if fmt == "NVFP4":
            mid_cpu = ck.moe_swiglu_quant_fused(gu_cpu, topk_ids=pro_cpu["topk_ids"], **kw)
            mid_gpu = ck.moe_swiglu_quant_fused(gu_cpu.cuda(), topk_ids=pro_gpu["topk_ids"], **kw)
            assert torch.equal(mid_cpu["sf_fp8"], mid_gpu["sf_fp8"].cpu())
            assert torch.equal(mid_cpu["q_fp4"], mid_gpu["q_fp4"].cpu())
        else:
            mid_cpu = ck.moe_swiglu_quant_fused(gu_cpu, **kw)
            mid_gpu = ck.moe_swiglu_quant_fused(gu_cpu.cuda(), **kw)
            if fmt == "W4A16":
                assert torch.allclose(mid_cpu["act_bf16"].float(), mid_gpu["act_bf16"].cpu().float(), atol=1e-2)
            else:
                assert (mid_cpu["q_act"].int() - mid_gpu["q_act"].cpu().int()).abs().max().item() <= 1

        down_cpu = torch.randn(m * k, d, dtype=torch.bfloat16)
        ds_cpu = torch.rand(m * k, dtype=torch.float32) + 0.1
        sh_cpu = torch.randn(m, d, dtype=torch.bfloat16)
        y_cpu = ck.moe_epilogue_scatter_fused(
            down_cpu, ds_cpu, pro_cpu["topk_w"], shared_out=sh_cpu, quant_format=fmt
        )
        # Verify aliasing out=shared_out is safe on CUDA
        sh_gpu = sh_cpu.cuda()
        y_gpu = ck.moe_epilogue_scatter_fused(
            down_cpu.cuda(), ds_cpu.cuda(), pro_gpu["topk_w"], shared_out=sh_gpu, quant_format=fmt, out=sh_gpu
        )
        assert y_gpu.data_ptr() == sh_gpu.data_ptr()
        assert torch.allclose(y_cpu.float(), y_gpu.cpu().float(), atol=2e-2)

    # 2. KV INT8 clamped quantize/dequantize parity (FP32, FP16, BF16 with NaN/Inf)
    kv_cpu = torch.randn(2, 4, 128, dtype=torch.float32)
    kv_cpu[0, 0, 0] = float("nan")
    kv_cpu[0, 0, 1] = float("inf")
    kv_cpu[0, 0, 2] = -1e9
    q_c, sc_c = ck.kv_int8_quantize(kv_cpu)
    q_g, sc_g = ck.kv_int8_quantize(kv_cpu.cuda())
    assert torch.equal(q_c, q_g.cpu())
    assert torch.equal(sc_c, sc_g.cpu())
    dq_c = ck.kv_int8_dequantize(q_c, sc_c)
    dq_g = ck.kv_int8_dequantize(q_g, sc_g)
    assert torch.allclose(dq_c, dq_g.cpu(), atol=1e-5)

    # Max finite FP16 (65504.0): fp16 scale must stay <= 515.5 so 127 * scale never overflows fp16 to inf.
    kv_f16_max = torch.full((2, 128), 65504.0, dtype=torch.float16)
    kv_f16_max[0, 0] = -65504.0
    q_m_c, sc_m_c = ck.kv_int8_quantize(kv_f16_max)
    q_m_g, sc_m_g = ck.kv_int8_quantize(kv_f16_max.cuda())
    assert torch.equal(q_m_c, q_m_g.cpu())
    assert torch.equal(sc_m_c, sc_m_g.cpu())
    assert float(sc_m_c.max().item()) <= 515.5
    dq_m_c = ck.kv_int8_dequantize(q_m_c, sc_m_c, out_dtype=torch.float16)
    dq_m_g = ck.kv_int8_dequantize(q_m_g, sc_m_g, out_dtype=torch.float16)
    assert torch.isfinite(dq_m_c).all() and torch.isfinite(dq_m_g).all()
    assert torch.equal(dq_m_c, dq_m_g.cpu())

    # 3. Router padded, GDN norm gated, Exact-INT8 lm_head, RMSNorm, SwiGLU residual
    h_cpu = torch.randn(2, 64, dtype=torch.float32)
    rw_cpu = torch.randn(257, 64, dtype=torch.float32)
    assert torch.allclose(
        ck.router_padded_f32(h_cpu, rw_cpu, phase="prefill"),
        ck.router_padded_f32(h_cpu.cuda(), rw_cpu.cuda(), phase="prefill").cpu(),
        atol=1e-4,
    )

    x_cpu = torch.randn(4, 128, dtype=torch.float32)
    g_cpu = torch.randn(4, 128, dtype=torch.float32)
    nw_cpu = torch.randn(128, dtype=torch.float32)
    assert torch.allclose(
        ck.gdn_norm_gated(x_cpu, g_cpu, nw_cpu),
        ck.gdn_norm_gated(x_cpu.cuda(), g_cpu.cuda(), nw_cpu.cuda()).cpu(),
        atol=1e-5,
    )
    assert torch.allclose(
        ck.rmsnorm_f32(x_cpu, nw_cpu),
        ck.rmsnorm_f32(x_cpu.cuda(), nw_cpu.cuda()).cpu(),
        atol=1e-5,
    )
    assert torch.allclose(
        ck.swiglu_residual_f32(g_cpu, x_cpu, x_cpu),
        ck.swiglu_residual_f32(g_cpu.cuda(), x_cpu.cuda(), x_cpu.cuda()).cpu(),
        atol=1e-5,
    )

    v, k = 128, 64
    wf = torch.randn(v, k, dtype=torch.float32)
    ws = torch.clamp(wf.abs().amax(dim=-1) / 127.0, min=1e-8)
    wi8 = torch.round((wf / ws.unsqueeze(-1)).clamp(-127.0, 127.0)).to(torch.int8)
    err_l2 = torch.linalg.norm(wf - wi8.float() * ws.unsqueeze(-1), dim=-1)
    lg_c = ck.exact_int8_lm_head(h_cpu, wi8, ws, rescore_weights=wf, row_err_l2=err_l2)
    lg_g = ck.exact_int8_lm_head(
        h_cpu.cuda(), wi8.cuda(), ws.cuda(), rescore_weights=wf.cuda(), row_err_l2=err_l2.cuda()
    )
    assert lg_c.argmax(dim=-1).equal(lg_g.cpu().argmax(dim=-1))

    # 4. Verify 0 spills, 0 stack frame, 0 F2I.*F16, 0 rsqrt.approx, 0 PDL
    stats = _get_llm_moe_runtime(0).audit_stats()
    assert stats["header_free"] is True
    assert stats["max_spill_bytes"] == 0
    assert stats["f2i_f16_count"] == 0
    assert stats["ptx_rsqrt_approx_count"] == 0
    assert stats["ptx_pdl_count"] == 0
    assert stats["ptx_tanh_approx_count"] == 0


def test_exact_int8_lm_head_cauchy_counterexample_and_uncapped_survivors() -> None:
    # Exact counterexample:
    #   a: lq=10.00, eps=0.05, true=9.96
    #   b: lq=9.97,  eps=0.02, true=9.98  (true argmax!)
    #   c: lq=9.975, eps=0.02, true=9.96
    # With h = [1.0, 0.0], h_i8 = [127, 0], h_scale = 1/127 -> h_hat == h (zero activation quant error).
    # Construct w_i8 and w_scales so lq = [10.00, 9.97, 9.975] and true rescore_weights give [9.96, 9.98, 9.96].
    h = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    w_i8 = torch.tensor([[100, 0], [100, 0], [100, 0]], dtype=torch.int8)
    w_scales = torch.tensor([0.10, 0.0997, 0.09975], dtype=torch.float32)
    rescore_w = torch.tensor([[9.96, 0.0], [9.98, 0.0], [9.96, 0.0]], dtype=torch.float32)
    row_err_l2 = torch.tensor([0.05, 0.02, 0.02], dtype=torch.float32)

    lg_cpu = ck.exact_int8_lm_head(h, w_i8, w_scales, rescore_weights=rescore_w, row_err_l2=row_err_l2)
    assert int(lg_cpu.argmax(dim=-1).item()) == 1
    assert torch.allclose(lg_cpu[0, 1], torch.tensor(9.98), atol=1e-5)

    # >64 survivors with shortlist_k=16: all 128 rows survive and row 127 is the true argmax.
    v_big = 128
    w_i8_big = torch.full((v_big, 2), 100, dtype=torch.int8)
    w_i8_big[:, 1] = 0
    w_sc_big = torch.full((v_big,), 0.10, dtype=torch.float32)  # all lq == 10.0
    rw_big = torch.zeros((v_big, 2), dtype=torch.float32)
    rw_big[:, 0] = 9.95
    rw_big[v_big - 1, 0] = 10.04  # true argmax is last row (index 127)
    err_big = torch.full((v_big,), 0.05, dtype=torch.float32)

    lg_big_cpu = ck.exact_int8_lm_head(
        h, w_i8_big, w_sc_big, rescore_weights=rw_big, row_err_l2=err_big, shortlist_k=16
    )
    assert int(lg_big_cpu.argmax(dim=-1).item()) == v_big - 1

    if torch.cuda.is_available():
        lg_gpu = ck.exact_int8_lm_head(
            h.cuda(), w_i8.cuda(), w_scales.cuda(), rescore_weights=rescore_w.cuda(), row_err_l2=row_err_l2.cuda()
        )
        assert int(lg_gpu.cpu().argmax(dim=-1).item()) == 1
        assert torch.allclose(lg_cpu, lg_gpu.cpu(), atol=1e-5)

        lg_big_gpu = ck.exact_int8_lm_head(
            h.cuda(),
            w_i8_big.cuda(),
            w_sc_big.cuda(),
            rescore_weights=rw_big.cuda(),
            row_err_l2=err_big.cuda(),
            shortlist_k=16,
        )
        assert int(lg_big_gpu.cpu().argmax(dim=-1).item()) == v_big - 1
        assert torch.allclose(lg_big_cpu, lg_big_gpu.cpu(), atol=1e-5)

        # Empty tensor handling for rmsnorm_f32 and gdn_norm_gated
        x_empty = torch.empty((0, 64), device="cuda", dtype=torch.float32)
        g_empty = torch.empty((0, 64), device="cuda", dtype=torch.float32)
        w_empty = torch.ones((64,), device="cuda", dtype=torch.float32)
        assert ck.rmsnorm_f32(x_empty, w_empty).shape == (0, 64)
        assert ck.gdn_norm_gated(x_empty, g_empty, w_empty).shape == (0, 64)


def test_llm_moe_kv_numerical_and_autocast_regressions() -> None:
    # 1. CPU BF16 autocast must not downcast router_padded_f32 or exact_int8_lm_head
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        h = torch.tensor([[127.0]], dtype=torch.float32)
        w_r = torch.tensor([[127.0]], dtype=torch.float32)
        r_out = ck.router_padded_f32(h, w_r, phase="decode")
        assert r_out.dtype == torch.float32
        assert r_out.item() == pytest.approx(16129.0, abs=0.0)

        w_i8 = torch.tensor([[127]], dtype=torch.int8)
        w_sc = torch.tensor([1.0], dtype=torch.float32)
        lg = ck.exact_int8_lm_head(h, w_i8, w_sc)
        assert lg.dtype == torch.float32
        assert lg.item() == pytest.approx(16129.0, abs=0.0)

    # 2. MoE prologue RMSNorm large-magnitude BF16 row (2**59, D=2048) must not overflow sum-of-squares
    x_big = torch.full((1, 2048), float(2**59), dtype=torch.bfloat16)
    rms_w = torch.ones((2048,), dtype=torch.bfloat16)
    r_logits = torch.zeros((1, 4), dtype=torch.float32)
    out_cpu = ck.moe_prologue_fused(x_big, rms_w, r_logits, top_k=2, quant_format="W4A16")
    assert torch.allclose(out_cpu["act_bf16"].float(), torch.ones_like(out_cpu["act_bf16"].float()), atol=1e-2)

    # 3. KV INT8 dequantize with FP32 scale > FP16 max (70000.0)
    q = torch.ones((1, 64), dtype=torch.int8)
    sc_f32 = torch.tensor([[70000.0]], dtype=torch.float32)
    deq_cpu = ck.kv_int8_dequantize(q, sc_f32)
    assert torch.allclose(deq_cpu, torch.full((1, 64), 70000.0, dtype=torch.float32), atol=0.0)

    if torch.cuda.is_available():
        out_gpu = ck.moe_prologue_fused(x_big.cuda(), rms_w.cuda(), r_logits.cuda(), top_k=2, quant_format="W4A16")
        assert torch.allclose(out_gpu["act_bf16"].cpu().float(), torch.ones((2, 2048)), atol=1e-2)

        deq_gpu = ck.kv_int8_dequantize(q.cuda(), sc_f32.cuda())
        assert torch.allclose(deq_gpu.cpu(), deq_cpu, atol=0.0)

        # 4. exact_int8_lm_head int64 accumulator prevents INT32 overflow at K=140000
        k_big = 140000
        h_ovf = torch.full((1, k_big), 127.0, device="cuda", dtype=torch.float32)
        w_ovf = torch.full((1, k_big), 127, device="cuda", dtype=torch.int8)
        ws_ovf = torch.ones((1,), device="cuda", dtype=torch.float32)
        lg_ovf = ck.exact_int8_lm_head(h_ovf, w_ovf, ws_ovf)
        expected = float(127 * 127 * k_big)
        assert lg_ovf.item() > 0.0
        assert abs(lg_ovf.item() - expected) / expected < 1e-6

        # 5. moe_epilogue_scatter_fused shifted overlapping shared_out / out view
        m, k, d = 4, 2, 128
        down = torch.zeros((m * k, d), device="cuda", dtype=torch.bfloat16)
        ds = torch.ones((m * k,), device="cuda", dtype=torch.float32)
        tw = torch.full((m, k), 0.5, device="cuda", dtype=torch.float32)
        buf = torch.arange(m * d + 1, device="cuda", dtype=torch.float32).to(torch.bfloat16)
        shared_v = buf[:-1].view(m, d)
        out_v = buf[1:].view(m, d)
        expected_v = shared_v.clone()
        res_v = ck.moe_epilogue_scatter_fused(down, ds, tw, shared_out=shared_v, out=out_v)
        assert res_v.data_ptr() == out_v.data_ptr()
        assert torch.equal(out_v, expected_v)

        # 6. Flattened grid.x handles V > 65535 * 256 without exceeding grid.y limit
        v_large = 16_777_217
        h_1 = torch.ones((1, 1), device="cuda", dtype=torch.float32)
        w_large = torch.ones((v_large, 1), device="cuda", dtype=torch.int8)
        ws_large = torch.ones((v_large,), device="cuda", dtype=torch.float32)
        lg_large = ck.exact_int8_lm_head(h_1, w_large, ws_large)
        assert lg_large.shape == (1, v_large)
        assert lg_large[0, -1].item() == pytest.approx(1.0, abs=1e-5)


def test_flattened_grid_and_int32_dimension_bounds_rejected() -> None:
    from types import SimpleNamespace
    from comfy_kitchen.backends.nvrtc.llm_moe_kernels import (
        _exact_int8_lm_head_call_rule,
        _moe_epilogue_scatter_call_rule,
    )

    def _fake(*shape: int) -> SimpleNamespace:
        return SimpleNamespace(shape=shape)

    # MoE epilogue: D = 2**31 must be rejected; M=1, D=2**31-1 passes; grid.x overflow rejected.
    res_d_ovf = _moe_epilogue_scatter_call_rule({
        "down_out": _fake(1, 1 << 31),
        "down_scale": _fake(1),
        "topk_w": _fake(1, 1),
        "quant_format": "W4A16",
    })
    assert not res_d_ovf.success

    res_d_max = _moe_epilogue_scatter_call_rule({
        "down_out": _fake(1, 0x7FFFFFFF),
        "down_scale": _fake(1),
        "topk_w": _fake(1, 1),
        "quant_format": "W4A16",
    })
    assert res_d_max.success

    res_grid_ovf = _moe_epilogue_scatter_call_rule({
        "down_out": _fake(256, 0x7FFFFFFF),
        "down_scale": _fake(256),
        "topk_w": _fake(256, 1),
        "quant_format": "W4A16",
    })
    assert not res_grid_ovf.success

    # LM head: V = 2**31, K = 2**31, and flattened grid.x overflow on base/cauchy/shortlist rejected.
    assert not _exact_int8_lm_head_call_rule({
        "hidden": _fake(1, 1),
        "weight_i8": _fake(1 << 31, 1),
        "weight_scales": _fake(1 << 31),
    }).success

    assert not _exact_int8_lm_head_call_rule({
        "hidden": _fake(1, 1 << 31),
        "weight_i8": _fake(1, 1 << 31),
        "weight_scales": _fake(1),
    }).success

    assert not _exact_int8_lm_head_call_rule({
        "hidden": _fake(256, 1),
        "weight_i8": _fake(0x7FFFFFFF, 1),
        "weight_scales": _fake(0x7FFFFFFF),
    }).success

    # Fits 256-wide base grid (128 * 8_388_608 = 2**30 <= INT32_MAX) but overflows 128-wide Cauchy rescore (128 * 16_777_216 = 2**31).
    assert not _exact_int8_lm_head_call_rule({
        "hidden": _fake(128, 1),
        "weight_i8": _fake(0x7FFFFFFF, 1),
        "weight_scales": _fake(0x7FFFFFFF),
        "rescore_weights": _fake(0x7FFFFFFF, 1),
        "row_err_l2": _fake(0x7FFFFFFF),
    }).success

    assert not _exact_int8_lm_head_call_rule({
        "hidden": _fake(128, 1),
        "weight_i8": _fake(0x7FFFFFFF, 1),
        "weight_scales": _fake(0x7FFFFFFF),
        "rescore_weights": _fake(0x7FFFFFFF, 1),
        "shortlist_k": 0x7FFFFFFF,
    }).success


