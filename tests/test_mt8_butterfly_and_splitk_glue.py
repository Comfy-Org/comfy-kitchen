# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for intra-block Split-K W8A8-DP4A dense, fused glue, and MT=8 Butterfly GQA NVRTC kernels."""
from __future__ import annotations

import ctypes

import pytest
import torch

from comfy_kitchen.backends.nvrtc.mt8_butterfly_gqa_kernels import (
    MT8_BUTTERFLY_GQA_SRC,
    _get_mt8_gqa_runtime,
    choose_mt8_gqa_splits,
    mt8_butterfly_gqa_d256_cpu,
    mt8_butterfly_gqa_d256_cuda,
    mt8_butterfly_gqa_d256_int8_cpu,
    mt8_butterfly_gqa_d256_int8_cuda,
    quantize_kv_per_token_i8,
)
from comfy_kitchen.backends.nvrtc.runtime import (
    _load_nvrtc_lib,
    audit_ptx_text,
    nvrtc_compile_to_ptx,
    parse_max_spill_bytes,
    probe_nvrtc_available,
    static_audit_nvrtc_source,
)
from comfy_kitchen.backends.nvrtc.splitk_dense_and_glue_kernels import (
    FUSED_GLUE_SRC,
    SPLITK_DENSE_SRC,
    _get_fused_glue_runtime,
    _get_splitk_dense_runtime,
    choose_splitk_dense_variant,
    gdn_state_ab_bf16_cpu,
    gdn_state_ab_bf16_cuda,
    hc_res_rmsnorm_triple_quant_cpu,
    hc_res_rmsnorm_triple_quant_cuda,
    moe_epilogue_rmsnorm_quant_cpu,
    moe_epilogue_rmsnorm_quant_cuda,
    quant_tok_to_i8_cpu,
    quant_tok_to_i8_cuda,
    router_topk8_bf16_cpu,
    router_topk8_bf16_cuda,
    swiglu_quant_moe_and_shared_cpu,
    swiglu_quant_moe_and_shared_cuda,
    swiglu_quant_tok_bf16_i8_cpu,
    swiglu_quant_tok_bf16_i8_cuda,
    w8a8_dp4a_splitk_dense_cpu,
    w8a8_dp4a_splitk_dense_cuda,
)
from comfy_kitchen.registry import registry


def _poison_nan_(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32:
        t.view(torch.int32).fill_(0x7FC00000)
    elif t.dtype == torch.bfloat16:
        t.view(torch.uint16).fill_(0x7FC0)
    elif t.dtype == torch.float16:
        t.view(torch.uint16).fill_(0x7E00)
    else:
        t.fill_(0x5A)
    return t


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(torch.linalg.norm(af - bf) / torch.linalg.norm(bf).clamp_min(1e-12))


def _check_det_5of5(fn, out_tensor: torch.Tensor, label: str) -> None:
    ref = None
    for step in range(5):
        _poison_nan_(out_tensor)
        fn()
        torch.cuda.synchronize()
        assert torch.isfinite(out_tensor).all(), f"{label} produced NaN/Inf on det iter {step}"
        cur = out_tensor.detach().clone().view(torch.uint8)
        if ref is None:
            ref = cur
        else:
            assert torch.equal(ref, cur), f"{label} failed 5/5 bitwise determinism on iter {step}"


# ---------------------------------------------------------------------------
# CPU-Safe Static Audit, Dispatch, Registry & Reference Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "src"),
    [
        ("splitk_dense", SPLITK_DENSE_SRC),
        ("fused_glue", FUSED_GLUE_SRC),
        ("mt8_butterfly_gqa", MT8_BUTTERFLY_GQA_SRC),
    ],
)
def test_static_source_audit_clean(name: str, src: str):
    sa = static_audit_nvrtc_source(src)
    assert sa["header_free"], f"{name}: found #include directive: {sa}"
    assert sa["fast_expf_count"] == 0, f"{name}: forbidden __expf found: {sa}"
    assert sa["pdl_count"] == 0, f"{name}: forbidden PDL found: {sa}"
    assert sa["threadfence_count"] == 0, f"{name}: forbidden __threadfence found: {sa}"
    assert sa["clean"], f"{name}: static audit failed: {sa}"


def test_dispatch_heuristics_and_registry_cpu():
    assert choose_splitk_dense_variant(1, 256, 2048) == ("ck_w8a8_dp4a_r1_sk4_tm1", 1, 1)
    assert choose_splitk_dense_variant(4, 1024, 2048) == ("ck_w8a8_dp4a_r1_sk4_tm4", 1, 4)
    assert choose_splitk_dense_variant(8, 6144, 2048) == ("ck_w8a8_dp4a_r1_sk2_tm8", 2, 8)
    assert choose_splitk_dense_variant(1, 248320, 2048) == ("ck_w8a8_dp4a_r4_sk1_tm1", 4, 1)
    assert choose_splitk_dense_variant(16, 2048, 2048) == ("ck_w8a8_dp4a_r4_sk1_tm16", 4, 16)

    assert choose_mt8_gqa_splits(1024, 128, 2) == 16
    assert 32 <= choose_mt8_gqa_splits(65536, 128, 2, high_occ=True) <= 192
    assert 32 <= choose_mt8_gqa_splits(65536, 128, 2, high_occ=False) <= 192

    for op_name in (
        "w8a8_dp4a_splitk_dense",
        "gdn_state_ab_bf16",
        "router_topk8_bf16",
        "swiglu_quant_tok_bf16_i8",
        "mt8_butterfly_gqa_d256",
        "mt8_butterfly_gqa_d256_int8",
    ):
        assert registry.get_constraints("nvrtc_cpu", op_name) is not None


def test_cpu_references_smoke():
    torch.manual_seed(7)
    x = torch.randn(3, 524, dtype=torch.bfloat16)
    xi, xsc = quant_tok_to_i8_cpu(x)
    w = torch.randint(-127, 127, (17, 524), dtype=torch.int8).view(torch.int32)
    wsc = torch.rand(17, dtype=torch.float32) * 0.02
    bias = torch.randn(17, dtype=torch.float32)
    y = w8a8_dp4a_splitk_dense_cpu(xi, xsc, w, wsc, bias=bias, out_dtype=torch.float32)
    assert y.shape == (3, 17) and torch.isfinite(y).all()

    q = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    k = torch.randn(2, 33, 256, dtype=torch.bfloat16)
    v = torch.randn(2, 33, 256, dtype=torch.bfloat16)
    out_fp = mt8_butterfly_gqa_d256_cpu(q, k, v, causal=True)
    assert out_fp.shape == (2, 8, 256) and torch.isfinite(out_fp).all()
    ki, ks, vi, vs = quantize_kv_per_token_i8(k, v)
    out_i8 = mt8_butterfly_gqa_d256_int8_cpu(q, ki, ks, vi, vs, causal=True)
    assert out_i8.shape == (2, 8, 256) and torch.isfinite(out_i8).all()


# ---------------------------------------------------------------------------
# Cross-Arch Zero-Spill CUBIN Audit (sm_75 / sm_86 / sm_89 / sm_120)
# ---------------------------------------------------------------------------


def test_cross_arch_zero_spills_sm75_to_sm120():
    ok, _ = probe_nvrtc_available()
    if not ok:
        pytest.skip("NVRTC not available for cross-arch CUBIN spill audit")
    lib = _load_nvrtc_lib()
    modules = [
        ("splitk_dense.cu", SPLITK_DENSE_SRC),
        ("fused_glue.cu", FUSED_GLUE_SRC),
        ("mt8_butterfly_gqa.cu", MT8_BUTTERFLY_GQA_SRC),
    ]
    tested_arches: list[str] = []
    for arch_num in (75, 86, 89, 120):
        sm = f"sm_{arch_num}"
        compute = f"compute_{arch_num}"
        skip_arch = False
        for prog_name, src in modules:
            try:
                ptx_text, _ = nvrtc_compile_to_ptx(src, prog_name, compute, nvrtc=lib)
            except Exception as exc:
                if arch_num == 120 and "invalid value for --gpu-architecture" in str(exc):
                    skip_arch = True
                    break
                raise
            ptx_audit = audit_ptx_text(ptx_text)
            assert all(v == 0 for v in ptx_audit.values()), f"PTX audit failed for {prog_name} ({compute}): {ptx_audit}"

            prog = ctypes.c_void_p()
            rc = lib.nvrtcCreateProgram(
                ctypes.byref(prog), src.encode("utf-8"), prog_name.encode("utf-8"), 0, None, None
            )
            assert rc == 0, f"nvrtcCreateProgram failed rc={rc}"
            opts = (ctypes.c_char_p * 2)(f"--gpu-architecture={sm}".encode(), b"-Xptxas=-v")
            rc = lib.nvrtcCompileProgram(prog, 2, opts)
            log_sz = ctypes.c_size_t(0)
            lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            lib.nvrtcGetProgramLog(prog, log_buf)
            lib.nvrtcDestroyProgram(ctypes.byref(prog))
            log = log_buf.value.decode("utf-8", errors="replace")
            if rc != 0 and arch_num == 120 and "invalid value for --gpu-architecture" in log:
                skip_arch = True
                break
            assert rc == 0, f"NVRTC CUBIN compile failed for {prog_name} on {sm}:\n{log}"
            spill = parse_max_spill_bytes(log)
            assert spill == 0, f"Register spill/stack frame ({spill} B) in {prog_name} on {sm}:\n{log}"
        if not skip_arch:
            tested_arches.append(sm)
    assert {"sm_75", "sm_86", "sm_89"}.issubset(set(tested_arches)), f"Unexpected tested arches: {tested_arches}"


# ---------------------------------------------------------------------------
# Live GPU Verification (RTX 4090 / Turing / Ampere / Ada / Blackwell)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_live_jit_zero_spills_and_ptx_audit():
    dev = torch.device("cuda:0")
    for rt in (
        _get_splitk_dense_runtime(dev),
        _get_fused_glue_runtime(dev),
        _get_mt8_gqa_runtime(dev),
    ):
        st = rt.audit_stats()
        assert st["header_free"]
        assert st["fast_expf_count"] == 0
        assert st["max_spill_bytes"] == 0, f"Live JIT spill detected: {st}"
        assert st["f2i_f16_count"] == 0
        assert st["ptx_f2i_u8_count"] == 0
        assert st["ptx_pdl_count"] == 0
        assert st["ptx_rsqrt_approx_count"] == 0
        assert st["ptx_tanh_approx_count"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("m", "n", "k", "variant", "out_dtype", "has_bias"),
    [
        (1, 2048, 4096, "ck_w8a8_dp4a_r1_sk4_tm1", torch.bfloat16, True),
        (3, 257, 524, "ck_w8a8_dp4a_r1_sk4_tm4", torch.float32, True),
        (5, 1029, 2060, "ck_w8a8_dp4a_r1_sk2_tm8", torch.float16, False),
        (1, 6144, 2048, "ck_w8a8_dp4a_r1_sk2_tm1", torch.bfloat16, False),
        (4, 5120, 2048, "ck_w8a8_dp4a_r1_sk2_tm4", torch.bfloat16, True),
        (8, 2048, 4096, "ck_w8a8_dp4a_r1_sk4_tm8", torch.bfloat16, False),
        (1, 2048, 512, "ck_w8a8_dp4a_r4_sk1_tm1", torch.bfloat16, True),
        (13, 1025, 2048, "ck_w8a8_dp4a_r4_sk1_tm16", torch.float32, False),
        (16, 2048, 2048, "auto", torch.bfloat16, True),
    ],
)
def test_splitk_dense_nan_poison_parity(
    m: int, n: int, k: int, variant: str, out_dtype: torch.dtype, has_bias: bool
):
    dev = torch.device("cuda:0")
    torch.manual_seed(101 + m + n + k)
    x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
    w_i8 = torch.randint(-127, 127, (n, k), device=dev, dtype=torch.int8)
    w_sc = torch.rand(n, device=dev, dtype=torch.float32) * 0.02 + 0.002
    bias = torch.randn(n, device=dev, dtype=torch.float32) * 0.1 if has_bias else None

    xi = _poison_nan_(torch.empty((m, k // 4), device=dev, dtype=torch.int32))
    xsc = _poison_nan_(torch.empty((m,), device=dev, dtype=torch.float32))
    quant_tok_to_i8_cuda(x, out_i8x4=xi, out_sc=xsc)
    y = _poison_nan_(torch.empty((m, n), device=dev, dtype=out_dtype))
    w8a8_dp4a_splitk_dense_cuda(xi, xsc, w_i8.view(torch.int32), w_sc, bias=bias, out=y, variant=variant)
    torch.cuda.synchronize()
    assert torch.isfinite(y).all()

    ref = w8a8_dp4a_splitk_dense_cpu(
        xi.cpu(),
        xsc.cpu(),
        w_i8.view(torch.int32).cpu(),
        w_sc.cpu(),
        bias=bias.cpu() if bias is not None else None,
        out_dtype=out_dtype,
    ).to(dev)
    tol = 1e-5 if out_dtype == torch.float32 else 2e-3
    assert _rel_l2(y, ref) < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_glue_all_kernels_nan_poison_parity():
    dev = torch.device("cuda:0")
    torch.manual_seed(202)
    m, d = 8, 2048

    # 1. Fused 4-stream HC + Residual + RMSNorm + Triple-INT8 Quant
    h_in = torch.randn(4, m, d, device=dev, dtype=torch.bfloat16) * 0.2
    y_att = torch.randn(m, d, device=dev, dtype=torch.bfloat16) * 0.2
    hc_mix = (torch.eye(4, device=dev) * 0.8 + 0.05).to(torch.bfloat16)
    rms_w = (torch.rand(d, device=dev) * 0.5 + 0.75).to(torch.bfloat16)

    h_gpu = h_in.clone()
    xt_i = _poison_nan_(torch.empty((m, 512), device=dev, dtype=torch.int32))
    xt_s = _poison_nan_(torch.empty((m,), device=dev, dtype=torch.float32))
    xw_i = _poison_nan_(torch.empty((m, 512), device=dev, dtype=torch.int32))
    xw_s = _poison_nan_(torch.empty((m, 16), device=dev, dtype=torch.float32))
    xs_i = _poison_nan_(torch.empty((m, 512), device=dev, dtype=torch.int32))
    xs_s = _poison_nan_(torch.empty((m, 16), device=dev, dtype=torch.float32))
    hc_res_rmsnorm_triple_quant_cuda(h_gpu, y_att, hc_mix, rms_w, xt_i, xt_s, xw_i, xw_s, xs_i, xs_s)
    torch.cuda.synchronize()

    h_cpu = h_in.cpu().clone()
    ct_i = torch.empty((m, 512), dtype=torch.int32)
    ct_s = torch.empty((m,), dtype=torch.float32)
    cw_i = torch.empty((m, 512), dtype=torch.int32)
    cw_s = torch.empty((m, 16), dtype=torch.float32)
    cs_i = torch.empty((m, 512), dtype=torch.int32)
    cs_s = torch.empty((m, 16), dtype=torch.float32)
    hc_res_rmsnorm_triple_quant_cpu(
        h_cpu, y_att.cpu(), hc_mix.cpu(), rms_w.cpu(), ct_i, ct_s, cw_i, cw_s, cs_i, cs_s
    )
    assert _rel_l2(h_gpu.cpu(), h_cpu) < 2e-3
    assert _rel_l2(
        xt_i.cpu().view(torch.int8).reshape(m, d).float() * xt_s.cpu()[:, None],
        ct_i.view(torch.int8).reshape(m, d).float() * ct_s[:, None],
    ) < 2e-3
    assert _rel_l2(
        (xw_i.cpu().view(torch.int8).reshape(m, 16, 128).float() * xw_s.cpu()[:, :, None]).reshape(m, d),
        (cw_i.view(torch.int8).reshape(m, 16, 128).float() * cw_s[:, :, None]).reshape(m, d),
    ) < 2e-3
    assert _rel_l2(
        (xs_i.cpu().view(torch.int8).reshape(m, 16, 128).float() * xs_s.cpu()[:, :, None]).reshape(m, d),
        (cs_i.view(torch.int8).reshape(m, 16, 128).float() * cs_s[:, :, None]).reshape(m, d),
    ) < 2e-3

    # 2. Fused MoE Epilogue + Shared + Residual + RMSNorm + INT8 Quant
    t_rows = m * 8
    dn = torch.randn(t_rows, d, device=dev, dtype=torch.bfloat16) * 0.2
    tok_row_idx = torch.arange(t_rows, device=dev, dtype=torch.int32).reshape(m, 8)
    y_sh = torch.randn(m, d, device=dev, dtype=torch.bfloat16) * 0.2
    h_ep = h_in.clone()
    xn_i = _poison_nan_(torch.empty((m, 512), device=dev, dtype=torch.int32))
    xn_s = _poison_nan_(torch.empty((m,), device=dev, dtype=torch.float32))
    moe_epilogue_rmsnorm_quant_cuda(dn, tok_row_idx, y_sh, rms_w, h_ep, xn_i, xn_s)
    torch.cuda.synchronize()
    h_ep_cpu = h_in.cpu().clone()
    cn_i = torch.empty((m, 512), dtype=torch.int32)
    cn_s = torch.empty((m,), dtype=torch.float32)
    moe_epilogue_rmsnorm_quant_cpu(dn.cpu(), tok_row_idx.cpu(), y_sh.cpu(), rms_w.cpu(), h_ep_cpu, cn_i, cn_s)
    assert _rel_l2(h_ep.cpu(), h_ep_cpu) < 2e-3
    assert _rel_l2(
        xn_i.cpu().view(torch.int8).reshape(m, d).float() * xn_s.cpu()[:, None],
        cn_i.view(torch.int8).reshape(m, d).float() * cn_s[:, None],
    ) < 2e-3

    # 3. Fused GDN State + in_proj_ab (both 32-CTA and 64-CTA split)
    qkvz = torch.randn(m, 6144, device=dev, dtype=torch.bfloat16) * 0.2
    state = torch.randn(32, 128, 128, device=dev, dtype=torch.bfloat16) * 0.1
    y_gdn = _poison_nan_(torch.empty((m, 4096), device=dev, dtype=torch.bfloat16))
    gdn_state_ab_bf16_cuda(qkvz, state, y_gdn, split64=False)
    y_gdn_s64 = _poison_nan_(torch.empty((4, 4096), device=dev, dtype=torch.bfloat16))
    gdn_state_ab_bf16_cuda(qkvz[:4], state, y_gdn_s64, split64=True)
    torch.cuda.synchronize()
    gdn_ref = gdn_state_ab_bf16_cpu(qkvz.cpu(), state.cpu())
    assert _rel_l2(y_gdn.cpu(), gdn_ref) < 5e-3
    assert _rel_l2(y_gdn_s64.cpu(), gdn_ref[:4]) < 5e-3

    # 4. Router TopK-8
    r_log = torch.randn(m, 256, device=dev, dtype=torch.bfloat16)
    tv = _poison_nan_(torch.empty((m, 8), device=dev, dtype=torch.float32))
    ti = torch.full((m, 8), -1, device=dev, dtype=torch.int32)
    router_topk8_bf16_cuda(r_log, tv, ti)
    torch.cuda.synchronize()
    rv, _ = router_topk8_bf16_cpu(r_log.cpu())
    assert float((tv.cpu() - rv).abs().max()) < 1e-6

    # 5. SwiGLU + Quant (Shared H=512 & general H=6144)
    for h_dim in (512, 6144):
        gu = torch.randn(m, 2 * h_dim, device=dev, dtype=torch.bfloat16) * 0.5
        qi = _poison_nan_(torch.empty((m, h_dim // 4), device=dev, dtype=torch.int32))
        qs = _poison_nan_(torch.empty((m,), device=dev, dtype=torch.float32))
        swiglu_quant_tok_bf16_i8_cuda(gu, qi, qs)
        torch.cuda.synchronize()
        ci, cs = swiglu_quant_tok_bf16_i8_cpu(gu.cpu())
        assert _rel_l2(
            qi.cpu().view(torch.int8).reshape(m, h_dim).float() * qs.cpu()[:, None],
            ci.view(torch.int8).reshape(m, h_dim).float() * cs[:, None],
        ) < 2e-3

    # 6. Fused MoE SwiGLU-k128 + Shared Expert SwiGLU-Tok
    k_moe = 512
    t_moe = 12
    k_w4 = 2
    exp_off = torch.tensor([0, 3, 7, 10, 12], device=dev, dtype=torch.int32)
    moe_gu = torch.randn(t_moe, 2 * k_moe, device=dev, dtype=torch.bfloat16) * 0.5
    sh_gu = torch.randn(m, 1024, device=dev, dtype=torch.bfloat16) * 0.5
    moe_i = _poison_nan_(torch.empty((t_moe, k_moe // 4), device=dev, dtype=torch.int32))
    moe_s = _poison_nan_(torch.empty((t_moe, k_moe // 128), device=dev, dtype=torch.float32))
    sh_i = _poison_nan_(torch.empty((m, 128), device=dev, dtype=torch.int32))
    sh_s = _poison_nan_(torch.empty((m,), device=dev, dtype=torch.float32))
    swiglu_quant_moe_and_shared_cuda(moe_gu, exp_off, moe_i, moe_s, sh_gu, sh_i, sh_s, k_w4)
    torch.cuda.synchronize()

    c_moe_i = torch.empty((t_moe, k_moe // 4), dtype=torch.int32)
    c_moe_s = torch.empty((t_moe, k_moe // 128), dtype=torch.float32)
    c_sh_i = torch.empty((m, 128), dtype=torch.int32)
    c_sh_s = torch.empty((m,), dtype=torch.float32)
    swiglu_quant_moe_and_shared_cpu(
        moe_gu.cpu(), exp_off.cpu(), c_moe_i, c_moe_s, sh_gu.cpu(), c_sh_i, c_sh_s, k_w4
    )
    assert _rel_l2(
        (moe_i.cpu().view(torch.int8).reshape(t_moe, k_moe // 128, 128).float() * moe_s.cpu()[:, :, None]).reshape(
            t_moe, k_moe
        ),
        (c_moe_i.view(torch.int8).reshape(t_moe, k_moe // 128, 128).float() * c_moe_s[:, :, None]).reshape(
            t_moe, k_moe
        ),
    ) < 2e-3
    assert _rel_l2(
        sh_i.cpu().view(torch.int8).reshape(m, 512).float() * sh_s.cpu()[:, None],
        c_sh_i.view(torch.int8).reshape(m, 512).float() * c_sh_s[:, None],
    ) < 2e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("m", "h_q", "h_kv", "seq_len", "n_splits", "causal", "dtype", "amp"),
    [
        (1, 16, 2, 137, 4, True, torch.bfloat16, 1.0),
        (4, 16, 2, 137, 4, True, torch.float16, 1.0),
        (8, 16, 2, 2049, 16, True, torch.bfloat16, 1.0),
        (8, 16, 2, 2049, 16, False, torch.float16, 1.0),
        (5, 16, 2, 7, 16, True, torch.bfloat16, 1.0),
        (8, 16, 2, 256, 8, True, torch.bfloat16, 12.0),
        (16, 16, 2, 513, 8, True, torch.bfloat16, 1.0),
        (8, 8, 2, 257, 8, True, torch.float16, 1.0),
    ],
)
def test_mt8_butterfly_gqa_fp16_and_int8_parity(
    m: int,
    h_q: int,
    h_kv: int,
    seq_len: int,
    n_splits: int,
    causal: bool,
    dtype: torch.dtype,
    amp: float,
):
    dev = torch.device("cuda:0")
    torch.manual_seed(404 + m + seq_len + h_q)
    q = (torch.randn(m, h_q, 256, device=dev) * amp).to(dtype)
    k = (torch.randn(h_kv, seq_len, 256, device=dev) * amp).to(dtype)
    v = torch.randn(h_kv, seq_len, 256, device=dev).to(dtype)

    if amp > 5.0:
        gqa = h_q // h_kv
        raw_s = torch.einsum("mhd,hsd->mhs", q.float(), k.float().repeat_interleave(gqa, dim=0)) / 16.0
        assert float(raw_s.abs().max()) > 120.0

    # FP16/BF16 KV path
    ref = mt8_butterfly_gqa_d256_cpu(q.cpu(), k.cpu(), v.cpu(), causal=causal).to(dev)
    out = _poison_nan_(torch.empty((m, h_q, 256), device=dev, dtype=dtype))
    mt8_butterfly_gqa_d256_cuda(q, k, v, causal=causal, n_splits=n_splits, out=out)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    tol = 5e-3 if dtype == torch.bfloat16 else 2e-3
    assert _rel_l2(out, ref) < tol

    # INT8-DP4A KV path
    ki, ks, vi, vs = quantize_kv_per_token_i8(k, v)
    out_i8 = _poison_nan_(torch.empty((m, h_q, 256), device=dev, dtype=dtype))
    mt8_butterfly_gqa_d256_int8_cuda(q, ki, ks, vi, vs, causal=causal, n_splits=n_splits, out=out_i8)
    torch.cuda.synchronize()
    assert torch.isfinite(out_i8).all()
    ref_i8 = mt8_butterfly_gqa_d256_int8_cpu(
        q.cpu(), ki.cpu(), ks.cpu(), vi.cpu(), vs.cpu(), causal=causal
    ).to(dev)
    assert _rel_l2(out_i8, ref_i8) < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_5of5_bitwise_determinism_and_cuda_graph_capture():
    dev = torch.device("cuda:0")
    torch.manual_seed(505)

    # 1. Split-K dense 5/5 determinism
    x = torch.randn(8, 4096, device=dev, dtype=torch.bfloat16)
    xi, xsc = quant_tok_to_i8_cuda(x)
    w = torch.randint(-127, 127, (2048, 4096), device=dev, dtype=torch.int8).view(torch.int32)
    wsc = torch.rand(2048, device=dev, dtype=torch.float32) * 0.01
    y_dense = torch.empty((8, 2048), device=dev, dtype=torch.bfloat16)
    _check_det_5of5(
        lambda: w8a8_dp4a_splitk_dense_cuda(xi, xsc, w, wsc, out=y_dense, variant="ck_w8a8_dp4a_r1_sk4_tm8"),
        y_dense,
        "splitk_dense_r1_sk4_tm8",
    )

    # 2. GDN glue 5/5 determinism
    qkvz = torch.randn(8, 6144, device=dev, dtype=torch.bfloat16) * 0.2
    state = torch.randn(32, 128, 128, device=dev, dtype=torch.bfloat16) * 0.1
    y_gdn = torch.empty((8, 4096), device=dev, dtype=torch.bfloat16)
    _check_det_5of5(lambda: gdn_state_ab_bf16_cuda(qkvz, state, y_gdn, split64=False), y_gdn, "gdn_state_ab")

    # 3. MT=8 Butterfly GQA FP16 & INT8 5/5 determinism
    q8 = torch.randn(8, 16, 256, device=dev, dtype=torch.bfloat16)
    k8 = torch.randn(2, 2049, 256, device=dev, dtype=torch.bfloat16)
    v8 = torch.randn(2, 2049, 256, device=dev, dtype=torch.bfloat16)
    out_fp = torch.empty_like(q8)
    _check_det_5of5(
        lambda: mt8_butterfly_gqa_d256_cuda(q8, k8, v8, causal=True, n_splits=16, out=out_fp),
        out_fp,
        "mt8_gqa_fp16",
    )
    ki8, ks8, vi8, vs8 = quantize_kv_per_token_i8(k8, v8)
    out_i8 = torch.empty_like(q8)
    _check_det_5of5(
        lambda: mt8_butterfly_gqa_d256_int8_cuda(q8, ki8, ks8, vi8, vs8, causal=True, n_splits=16, out=out_i8),
        out_i8,
        "mt8_gqa_int8",
    )

    # 4. Single CUDA Graph capture & replay parity across dense + glue + FP16/INT8 GQA
    ws = (
        torch.empty((8, 16, 16, 256), dtype=torch.float32, device=dev),
        torch.empty((8, 16, 16), dtype=torch.float32, device=dev),
        torch.empty((8, 16, 16), dtype=torch.float32, device=dev),
    )
    ref_dense = y_dense.clone()
    ref_gdn = y_gdn.clone()
    ref_fp = out_fp.clone()
    ref_i8 = out_i8.clone()

    # Warm up modules before graph capture
    w8a8_dp4a_splitk_dense_cuda(xi, xsc, w, wsc, out=y_dense, variant="ck_w8a8_dp4a_r1_sk4_tm8")
    gdn_state_ab_bf16_cuda(qkvz, state, y_gdn, split64=False)
    mt8_butterfly_gqa_d256_cuda(q8, k8, v8, causal=True, n_splits=16, out=out_fp, workspace=ws)
    mt8_butterfly_gqa_d256_int8_cuda(q8, ki8, ks8, vi8, vs8, causal=True, n_splits=16, out=out_i8, workspace=ws)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w8a8_dp4a_splitk_dense_cuda(xi, xsc, w, wsc, out=y_dense, variant="ck_w8a8_dp4a_r1_sk4_tm8")
        gdn_state_ab_bf16_cuda(qkvz, state, y_gdn, split64=False)
        mt8_butterfly_gqa_d256_cuda(q8, k8, v8, causal=True, n_splits=16, out=out_fp, workspace=ws)
        mt8_butterfly_gqa_d256_int8_cuda(q8, ki8, ks8, vi8, vs8, causal=True, n_splits=16, out=out_i8, workspace=ws)

    for _ in range(3):
        _poison_nan_(y_dense)
        _poison_nan_(y_gdn)
        _poison_nan_(out_fp)
        _poison_nan_(out_i8)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_dense.view(torch.uint8), ref_dense.view(torch.uint8))
        assert torch.equal(y_gdn.view(torch.uint8), ref_gdn.view(torch.uint8))
        assert torch.equal(out_fp.view(torch.uint8), ref_fp.view(torch.uint8))
        assert torch.equal(out_i8.view(torch.uint8), ref_i8.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mt8_gqa_validation_and_extreme_negative_scores():
    """Regression tests: buffer/workspace validation and -inf partition initialization."""
    dev = torch.device("cuda:0")
    q_f16 = torch.ones((1, 8, 256), device=dev, dtype=torch.float16)
    k_f16 = torch.ones((2, 1, 256), device=dev, dtype=torch.float16)
    v_bf16 = torch.ones((2, 1, 256), device=dev, dtype=torch.bfloat16)
    # Mixed FP16 Q/K + BF16 V must be rejected.
    with pytest.raises(ValueError):
        mt8_butterfly_gqa_d256_cuda(q_f16, k_f16, v_bf16)

    # Supplied FP32 output with FP16 inputs must be rejected.
    v_f16 = torch.ones((2, 1, 256), device=dev, dtype=torch.float16)
    out_f32 = torch.empty((1, 8, 256), device=dev, dtype=torch.float32)
    with pytest.raises(ValueError):
        mt8_butterfly_gqa_d256_cuda(q_f16, k_f16, v_f16, out=out_f32)

    # Undersized M=1 workspace reused for M=8 must be rejected.
    q_m8 = torch.ones((8, 8, 256), device=dev, dtype=torch.bfloat16)
    k_m8 = torch.ones((2, 16, 256), device=dev, dtype=torch.bfloat16)
    v_m8 = torch.ones((2, 16, 256), device=dev, dtype=torch.bfloat16)
    ws_m1 = (
        torch.empty((1, 8, 4, 256), device=dev, dtype=torch.float32),
        torch.empty((1, 8, 4), device=dev, dtype=torch.float32),
        torch.empty((1, 8, 4), device=dev, dtype=torch.float32),
    )
    with pytest.raises(ValueError):
        mt8_butterfly_gqa_d256_cuda(q_m8, k_m8, v_m8, n_splits=4, workspace=ws_m1)

    # INT8 KV validation rejects wrong packed word width or scale dtype.
    ki, ks, vi, vs = quantize_kv_per_token_i8(k_m8, v_m8)
    with pytest.raises(ValueError):
        mt8_butterfly_gqa_d256_int8_cuda(q_m8, ki[:, :, :32].contiguous(), ks, vi, vs)
    with pytest.raises(ValueError):
        mt8_butterfly_gqa_d256_int8_cuda(q_m8, ki, ks.to(torch.float16), vi, vs)
    with pytest.raises(ValueError):
        mt8_butterfly_gqa_d256_int8_cuda(q_m8, ki, ks, vi, vs, n_splits=4, workspace=ws_m1)

    # Extreme negative scores: Q=1e16, K=-1e16, V=1 (causal BF16 M=S=3) must return exact 1.0, not 0.0.
    q_ext = torch.full((3, 8, 256), 1e16, device=dev, dtype=torch.bfloat16)
    k_ext = torch.full((2, 3, 256), -1e16, device=dev, dtype=torch.bfloat16)
    v_ext = torch.ones((2, 3, 256), device=dev, dtype=torch.bfloat16)
    for n_sp in (1, 2, 4):
        y_ext = mt8_butterfly_gqa_d256_cuda(q_ext, k_ext, v_ext, causal=True, n_splits=n_sp)
        assert torch.allclose(y_ext.float(), torch.ones_like(y_ext.float()), atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mt8_gqa_explicit_stream_ptr_with_noncontiguous_inputs():
    """Regression test: explicit stream_ptr runs preparation and launch on the same stream."""
    dev = torch.device("cuda:0")
    torch.manual_seed(41407)
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        q_nc = torch.randn(8, 4, 256, device=dev, dtype=torch.bfloat16).transpose(0, 1)  # [4, 8, 256] non-contiguous
        assert not q_nc.is_contiguous()
        k = torch.randn(2, 64, 256, device=dev, dtype=torch.bfloat16)
        v = torch.randn(2, 64, 256, device=dev, dtype=torch.bfloat16)
    y_gpu = mt8_butterfly_gqa_d256_cuda(q_nc, k, v, causal=True, n_splits=4, stream_ptr=int(s.cuda_stream))
    s.synchronize()
    y_ref = mt8_butterfly_gqa_d256_cpu(q_nc.cpu(), k.cpu(), v.cpu(), causal=True)
    assert torch.allclose(y_gpu.cpu().float(), y_ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "variant",
    ["auto", "ck_w8a8_dp4a_r4_sk1_tm1", "ck_w8a8_dp4a_r1_sk2_tm1", "ck_w8a8_dp4a_r1_sk4_tm1"],
)
def test_splitk_dense_unaligned_k20_and_offset_quantizer(variant: str):
    """Regression test: M=1, N=3, K=20 (weight row 1 at 4 mod 16) + offset-contiguous quantizer."""
    dev = torch.device("cuda:0")
    torch.manual_seed(41403)
    m, n, k = 1, 3, 20
    # Offset-contiguous BF16 input (2-byte offset!) to test quantizer alignment guard.
    x_buf = torch.randn((m * k + 4,), device=dev, dtype=torch.bfloat16)
    x_off = x_buf[1 : 1 + m * k].view(m, k)
    assert x_off.is_contiguous() and x_off.storage_offset() == 1
    xi, xsc = quant_tok_to_i8_cuda(x_off)
    xi_cpu, xsc_cpu = quant_tok_to_i8_cpu(x_off.cpu())
    assert torch.equal(xi.cpu(), xi_cpu)
    assert torch.allclose(xsc.cpu(), xsc_cpu, rtol=1e-5, atol=1e-6)

    w = torch.randint(-127, 128, (n, k), device=dev, dtype=torch.int8).contiguous().view(torch.int32)
    wsc = torch.rand((n,), device=dev, dtype=torch.float32) * 0.1 + 0.01
    y_gpu = w8a8_dp4a_splitk_dense_cuda(xi, xsc, w, wsc, out_dtype=torch.float32, variant=variant)
    y_cpu = w8a8_dp4a_splitk_dense_cpu(xi.cpu(), xsc.cpu(), w.cpu(), wsc.cpu(), out_dtype=torch.float32)
    assert torch.allclose(y_gpu.cpu(), y_cpu, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "variant",
    ["auto", "ck_w8a8_dp4a_r1_sk4_tm1", "ck_w8a8_dp4a_r1_sk2_tm1", "ck_w8a8_dp4a_r4_sk1_tm1"],
)
def test_splitk_wide_dot_k140000_and_tiny_nonfinite_quant(variant: str):
    """Regression tests: K=140000 int32 overflow protection and tiny/zero/NaN/Inf quantization."""
    dev = torch.device("cuda:0")
    k = 140_000
    x_i8 = torch.full((1, k), 127, dtype=torch.int8, device=dev).view(torch.int32)
    x_sc = torch.ones((1,), dtype=torch.float32, device=dev)
    w_i8 = torch.full((1, k), 127, dtype=torch.int8, device=dev).view(torch.int32)
    w_sc = torch.ones((1,), dtype=torch.float32, device=dev)
    y_gpu = w8a8_dp4a_splitk_dense_cuda(x_i8, x_sc, w_i8, w_sc, out_dtype=torch.float32, variant=variant)
    expected = float(127 * 127 * k)
    assert float(y_gpu.item()) > 0.0
    assert abs(float(y_gpu.item()) - expected) / expected < 1e-6

    x_edge = torch.zeros((4, 16), dtype=torch.float32)
    x_edge[0, 1] = 0.5e-39
    x_edge[0, 3] = 1.0e-39
    x_edge[2, :] = 1.0
    x_edge[2, 0] = float("nan")
    x_edge[3, 0] = float("inf")
    x_edge[3, 1] = float("-inf")
    q_gpu, s_gpu = quant_tok_to_i8_cuda(x_edge.to(dev))
    q_cpu, s_cpu = quant_tok_to_i8_cpu(x_edge)
    b_gpu = q_gpu.cpu().view(torch.int8)
    b_cpu = q_cpu.view(torch.int8)
    assert b_gpu[0, 0].item() == 0 and b_gpu[0, 2].item() == 0 and b_gpu[0, 3].item() == 127
    assert torch.equal(b_gpu[0], b_cpu[0])
    assert (b_gpu[1] == 0).all() and s_gpu[1].item() == 0.0
    assert torch.isnan(s_gpu[2].cpu()) and torch.isnan(s_cpu[2]) and (b_gpu[2] == 0).all()
    assert torch.isinf(s_gpu[3].cpu()) and torch.equal(b_gpu[3], b_cpu[3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_router_topk8_unique_ids_on_neg_inf_and_strict_width_256():
    """Regression test: -Inf rows emit 8 unique expert IDs; width != 256 raises ValueError."""
    dev = torch.device("cuda:0")
    logits = torch.full((1, 256), float("-inf"), device=dev, dtype=torch.bfloat16)
    logits[0, 0] = 5.0
    vals, idx = router_topk8_bf16_cuda(logits)
    idx_list = idx[0].cpu().tolist()
    assert idx_list == [0, 1, 2, 3, 4, 5, 6, 7], f"Expected 8 unique IDs, got {idx_list}"
    assert len(set(idx_list)) == 8
    assert float(vals[0, 0].item()) == 5.0

    # Width 257 must raise ValueError instead of silently ignoring index 256.
    wide_logits = torch.zeros((1, 257), device=dev, dtype=torch.bfloat16)
    wide_logits[0, 256] = 32.0
    with pytest.raises(ValueError):
        router_topk8_bf16_cuda(wide_logits)
    with pytest.raises(ValueError):
        router_topk8_bf16_cpu(wide_logits.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_epilogue_weighted_routing_and_gated_shared_expert():
    """Verify explicit normalized topk_weights + sigmoid-gated shared_gate in fused MoE epilogue."""
    dev = torch.device("cuda:0")
    torch.manual_seed(41499)
    m, d = 4, 2048
    dn_flat = (torch.randn(m * 8, d, device=dev) * 0.25).to(torch.bfloat16)
    tok_row_idx = torch.arange(m * 8, device=dev, dtype=torch.int32).reshape(m, 8)
    y_sh = (torch.randn(m, d, device=dev) * 0.25).to(torch.bfloat16)
    rms_w = (torch.rand(d, device=dev) * 0.5 + 0.75).to(torch.bfloat16)
    h_st_gpu = (torch.randn(4, m, d, device=dev) * 0.2).to(torch.bfloat16)
    h_st_cpu = h_st_gpu.cpu().clone()

    # Non-uniform normalized routing weights and distinct shared-expert gate logits.
    topk_w = torch.softmax(torch.randn(m, 8, device=dev) * 2.0, dim=-1)
    shared_gate = torch.tensor([-2.0, 0.0, 1.5, 3.0], device=dev, dtype=torch.float32)

    xn_gpu = torch.empty((m, d // 4), device=dev, dtype=torch.int32)
    xsc_gpu = torch.empty((m,), device=dev, dtype=torch.float32)
    xn_cpu = torch.empty((m, d // 4), dtype=torch.int32)
    xsc_cpu = torch.empty((m,), dtype=torch.float32)

    moe_epilogue_rmsnorm_quant_cuda(
        dn_flat, tok_row_idx, y_sh, rms_w, h_st_gpu, xn_gpu, xsc_gpu,
        topk_weights=topk_w, shared_gate=shared_gate,
    )
    moe_epilogue_rmsnorm_quant_cpu(
        dn_flat.cpu(), tok_row_idx.cpu(), y_sh.cpu(), rms_w.cpu(), h_st_cpu, xn_cpu, xsc_cpu,
        topk_weights=topk_w.cpu(), shared_gate=shared_gate.cpu(),
    )
    assert torch.allclose(h_st_gpu.cpu().float(), h_st_cpu.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(xsc_gpu.cpu(), xsc_cpu, rtol=2e-3, atol=1e-4)

    # Confirm weighted + gated result differs materially from unweighted 0.125 mean.
    h_st_unw = (torch.randn(4, m, d, device=dev) * 0.0).to(torch.bfloat16)
    h_st_w = h_st_unw.clone()
    moe_epilogue_rmsnorm_quant_cuda(dn_flat, tok_row_idx, y_sh, rms_w, h_st_unw, xn_gpu, xsc_gpu)
    moe_epilogue_rmsnorm_quant_cuda(
        dn_flat, tok_row_idx, y_sh, rms_w, h_st_w, xn_gpu, xsc_gpu,
        topk_weights=topk_w, shared_gate=shared_gate,
    )
    assert float((h_st_w.float() - h_st_unw.float()).abs().max().item()) > 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_epilogue_bounds_checks_negative_and_oob_row_indices():
    """Signed negative (-1) and out-of-range tok_row_idx entries must safely mask to zero."""
    dev = torch.device("cuda:0")
    torch.manual_seed(41401)
    m, d = 2, 2048
    dn_flat = (torch.randn(3, d, device=dev) * 0.5).to(torch.bfloat16)
    tok_row_idx = torch.tensor(
        [[-1, 0, -1, 1, 3, 99, 2, -5], [0, -1, -1, -1, -1, -1, -1, 4]],
        device=dev,
        dtype=torch.int32,
    )
    y_sh = (torch.randn(m, d, device=dev) * 0.25).to(torch.bfloat16)
    rms_w = torch.ones(d, device=dev, dtype=torch.bfloat16)
    h_st_gpu = (torch.randn(4, m, d, device=dev) * 0.2).to(torch.bfloat16)
    h_st_cpu = h_st_gpu.cpu().clone()
    xn_gpu = torch.empty((m, d // 4), device=dev, dtype=torch.int32)
    xsc_gpu = torch.empty((m,), device=dev, dtype=torch.float32)
    xn_cpu = torch.empty((m, d // 4), dtype=torch.int32)
    xsc_cpu = torch.empty((m,), dtype=torch.float32)

    moe_epilogue_rmsnorm_quant_cuda(dn_flat, tok_row_idx, y_sh, rms_w, h_st_gpu, xn_gpu, xsc_gpu)
    moe_epilogue_rmsnorm_quant_cpu(dn_flat.cpu(), tok_row_idx.cpu(), y_sh.cpu(), rms_w.cpu(), h_st_cpu, xn_cpu, xsc_cpu)
    torch.cuda.synchronize()
    assert torch.allclose(h_st_gpu.cpu().float(), h_st_cpu.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(xsc_gpu.cpu(), xsc_cpu, rtol=2e-3, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_glue_strict_shape_dtype_and_output_storage_validation():
    """All glue entry points must reject mismatched shapes, dtypes, and undersized outputs before launch."""
    dev = torch.device("cuda:0")
    state = torch.zeros((32, 128, 128), device=dev, dtype=torch.bfloat16)

    # gdn_state_ab_bf16 requires exact width 6144 (reject [2, 4160]!).
    with pytest.raises(ValueError, match="6144"):
        gdn_state_ab_bf16_cuda(torch.zeros((2, 4160), device=dev, dtype=torch.bfloat16), state)
    with pytest.raises(ValueError, match="6144"):
        gdn_state_ab_bf16_cpu(torch.zeros((2, 4160), dtype=torch.bfloat16), state.cpu())
    # Undersized y_out rejected
    with pytest.raises(ValueError):
        gdn_state_ab_bf16_cuda(
            torch.zeros((2, 6144), device=dev, dtype=torch.bfloat16),
            state,
            y_out=torch.empty((2, 16), device=dev, dtype=torch.bfloat16),
        )
    # Semantics documented as read-only linear state projection (not full recurrence)
    assert "read-only" in (gdn_state_ab_bf16_cuda.__doc__ or "").lower()
    assert "read-only" in (gdn_state_ab_bf16_cpu.__doc__ or "").lower()

    # swiglu_quant_tok_bf16_i8 rejects undersized 1-element x_i8x4 and odd width.
    gu = torch.zeros((1, 1024), device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        swiglu_quant_tok_bf16_i8_cuda(gu, x_i8x4=torch.empty((1, 1), device=dev, dtype=torch.int32))
    with pytest.raises(ValueError):
        swiglu_quant_tok_bf16_i8_cuda(torch.zeros((1, 1025), device=dev, dtype=torch.bfloat16))

    # swiglu_quant_moe_and_shared rejects wrong sh_gu width (must be 1024) and undersized outputs.
    moe_gu = torch.zeros((1, 256), device=dev, dtype=torch.bfloat16)
    eoff = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    with pytest.raises(ValueError):
        swiglu_quant_moe_and_shared_cuda(
            moe_gu,
            eoff,
            torch.empty((1, 32), device=dev, dtype=torch.int32),
            torch.empty((1, 1), device=dev, dtype=torch.float32),
            torch.zeros((1, 512), device=dev, dtype=torch.bfloat16),
            torch.empty((1, 128), device=dev, dtype=torch.int32),
            torch.empty((1,), device=dev, dtype=torch.float32),
            k_w4=1,
        )

    # Split-K safe DP4A K cap prevents worst-case per-lane int32 overflow.
    from comfy_kitchen.backends.nvrtc.splitk_dense_and_glue_kernels import _MAX_SAFE_DP4A_K

    assert _MAX_SAFE_DP4A_K == 4_193_792
    assert ((_MAX_SAFE_DP4A_K + 511) // 512) * 16 * 128 * 128 <= (1 << 31) - 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mt_override", [1, 4, 8])
def test_mt8_gqa_int8_single_nan_query_matches_cpu_reference(mt_override: int):
    """A query row containing even one NaN with zero packed K and unit V must match CPU (exact 0.0)."""
    dev = torch.device("cuda:0")
    m = 1 if mt_override == 1 else mt_override
    q = torch.zeros((m, 1, 256), device=dev, dtype=torch.bfloat16)
    q[0, 0, 7] = float("nan")
    if m > 1:
        q[1:, :, :] = 1.0
    k_i8 = torch.zeros((1, 1, 64), device=dev, dtype=torch.int32)
    k_sc = torch.ones((1, 1), device=dev, dtype=torch.float32)
    v_i8 = torch.full((1, 1, 256), 127, device=dev, dtype=torch.int8).view(torch.int32)
    v_sc = torch.full((1, 1), 1.0 / 127.0, device=dev, dtype=torch.float32)

    y_gpu = mt8_butterfly_gqa_d256_int8_cuda(
        q, k_i8, k_sc, v_i8, v_sc, causal=False, n_splits=1, mt_override=mt_override
    )
    y_cpu = mt8_butterfly_gqa_d256_int8_cpu(
        q.cpu(), k_i8.cpu(), k_sc.cpu(), v_i8.cpu(), v_sc.cpu(), causal=False, mt_override=mt_override
    )
    torch.cuda.synchronize()
    assert torch.equal(y_gpu[0].cpu(), torch.zeros_like(y_gpu[0].cpu()))
    assert torch.equal(y_cpu[0], torch.zeros_like(y_cpu[0]))
    if m > 1:
        assert torch.allclose(y_gpu[1:].cpu().float(), y_cpu[1:].float(), atol=1e-2)
