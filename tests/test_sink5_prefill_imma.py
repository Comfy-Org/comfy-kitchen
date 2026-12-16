# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for attention-sink LSE merge, parallel INT8 GQA prefill, strided INT8 KV, and IMMA dense."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys

import pytest
import torch

from comfy_kitchen.backends.nvrtc.device_routing_kernels import _get_device_routing_runtime
from comfy_kitchen.backends.nvrtc.dyn2tier_moe_kernels import (
    _get_dyn2tier_grouped_runtime,
    _get_dyn2tier_runtime,
)
from comfy_kitchen.backends.nvrtc.gqa_sink_merge_kernels import (
    GQA_SINK_MERGE_SRC,
    _get_gqa_sink_merge_runtime,
    gqa_d256_sink_merge_bf16_cpu,
    gqa_d256_sink_merge_bf16_cuda,
    qwen4_kv_append_int8_sink5_step_cpu,
    qwen4_kv_append_int8_sink5_step_cuda,
)
from comfy_kitchen.backends.nvrtc.mt8_butterfly_gqa_kernels import (
    MT8_BUTTERFLY_GQA_SRC,
    _get_mt8_gqa_runtime,
    choose_graph_safe_gqa_splits,
    mt8_butterfly_gqa_d256_cpu,
    mt8_butterfly_gqa_d256_cuda,
    mt8_butterfly_gqa_d256_int8_cpu,
    mt8_butterfly_gqa_d256_int8_cuda,
    mt8_butterfly_gqa_d256_int8_stage1_cuda,
    mt8_butterfly_gqa_d256_stage1_cuda,
    qsa_gqa_d256_i8_prefill_cpu,
    qsa_gqa_d256_i8_prefill_cuda,
    qsa_gqa_d256_i8_prefill_stage1_cuda,
    quantize_kv_per_token_i8,
)
from comfy_kitchen.backends.nvrtc.nvfp4_moe_kernels import _get_nvfp4_moe_runtime
from comfy_kitchen.backends.nvrtc.qwen4_decode_glue_kernels import _get_qwen4_decode_glue_runtime
from comfy_kitchen.backends.nvrtc.qwen4_gdn_kernels import _get_qwen4_gdn_runtime
from comfy_kitchen.backends.nvrtc.runtime import (
    nvrtc_compile_to_ptx,
    parse_max_spill_bytes,
    probe_nvrtc_available,
    static_audit_nvrtc_source,
)
from comfy_kitchen.backends.nvrtc.splitk_dense_and_glue_kernels import (
    _get_fused_glue_runtime,
    _get_splitk_dense_runtime,
    quant_tok_to_i8_cuda,
)
from comfy_kitchen.backends.nvrtc.w8a8_g32_dense_kernels import _get_w8a8_g32_dense_runtime
from comfy_kitchen.backends.nvrtc.w8a8_imma_dense_kernels import (
    W8A8_IMMA_DENSE_SRC,
    _get_w8a8_imma_dense_runtime,
    choose_imma_dense_variant,
    w8a8_imma_dense_cpu,
    w8a8_imma_dense_cuda,
)
from comfy_kitchen.registry import registry

_NVRTC_OK, _NVRTC_REASON = probe_nvrtc_available()
_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 2


def _poison_nan_(t: torch.Tensor) -> torch.Tensor:
    if t.is_floating_point():
        t.fill_(float("nan"))
    else:
        t.fill_(-1234567)
    return t


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-12))


# ---------------------------------------------------------------------------
# 1. Static Source Audit, Registry, Dispatch Heuristics, & CPU Smoke
# ---------------------------------------------------------------------------


def test_static_source_audit_clean():
    for name, src in (
        ("gqa_sink_merge", GQA_SINK_MERGE_SRC),
        ("w8a8_imma_dense", W8A8_IMMA_DENSE_SRC),
        ("mt8_butterfly_gqa", MT8_BUTTERFLY_GQA_SRC),
    ):
        st = static_audit_nvrtc_source(src)
        assert st["header_free"], f"{name} not header-free: {st}"
        assert st["clean"], f"{name} failed static audit: {st}"


def test_dispatch_heuristics_and_registry_cpu():
    for op in (
        "gqa_d256_sink_merge_bf16",
        "qwen4_kv_append_int8_sink5_step",
        "qsa_gqa_d256_i8_prefill",
        "w8a8_imma_dense",
    ):
        assert registry.get_constraints("nvrtc_cpu", op) is not None, f"Missing nvrtc_cpu op {op}"
        if torch.cuda.is_available() and _NVRTC_OK:
            assert registry.get_constraints("nvrtc_cuda", op) is not None, f"Missing nvrtc_cuda op {op}"

    # IMMA safe K cap strictly < 131072
    k1, _, _ = choose_imma_dense_variant(512, 4096, 2048, num_sms=128, cc_major=8)
    assert k1 == "ck_w8a8_imma_128x128x64"
    k2, _, _ = choose_imma_dense_variant(64, 512, 512, num_sms=128, cc_major=8)
    assert k2 == "ck_w8a8_imma_64x64x64"
    k_small, _, _ = choose_imma_dense_variant(16, 2048, 2048, num_sms=128, cc_major=8)
    assert not k_small.startswith("ck_w8a8_imma_")
    k_turing, _, _ = choose_imma_dense_variant(256, 2048, 2048, num_sms=128, cc_major=7)
    assert not k_turing.startswith("ck_w8a8_imma_")
    k_ok, _, _ = choose_imma_dense_variant(128, 2048, 131_056, num_sms=128, cc_major=8)
    assert k_ok.startswith("ck_w8a8_imma_")
    k_over, _, _ = choose_imma_dense_variant(128, 2048, 131_072, num_sms=128, cc_major=8)
    assert not k_over.startswith("ck_w8a8_imma_")


def test_cpu_references_smoke():
    torch.manual_seed(101)
    q = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    ks = torch.randn(2, 5, 256, dtype=torch.bfloat16)
    vs = torch.randn(2, 5, 256, dtype=torch.bfloat16)
    out = gqa_d256_sink_merge_bf16_cpu(q, ks, vs)
    assert out.shape == (2, 8, 256) and torch.isfinite(out).all()

    k = torch.randn(2, 16, 256, dtype=torch.bfloat16)
    v = torch.randn(2, 16, 256, dtype=torch.bfloat16)
    ki, ksc, vi, vsc = quantize_kv_per_token_i8(k, v)
    out_pre = qsa_gqa_d256_i8_prefill_cpu(q, ki, ksc, vi, vsc, causal=True)
    assert out_pre.shape == (2, 8, 256) and torch.isfinite(out_pre).all()

    xi = torch.randint(-127, 127, (4, 64), dtype=torch.int8).view(torch.int32)
    wi = torch.randint(-127, 127, (16, 64), dtype=torch.int8).view(torch.int32)
    y_imma = w8a8_imma_dense_cpu(xi, torch.ones(4), wi, torch.ones(16), out_dtype=torch.float32)
    assert y_imma.shape == (4, 16) and torch.isfinite(y_imma).all()


def test_cpu_hidden_import_safety():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "from comfy_kitchen.registry import registry; "
        "from comfy_kitchen.backends.nvrtc import gqa_sink_merge_kernels, w8a8_imma_dense_kernels; "
        "assert registry.get_constraints('nvrtc_cpu', 'gqa_d256_sink_merge_bf16') is not None; "
        "assert registry.get_constraints('nvrtc_cpu', 'w8a8_imma_dense') is not None; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CPU-hidden import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Cross-Arch 0-Spill PTX Audit & Live CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _NVRTC_OK, reason=_NVRTC_REASON or "libnvrtc unavailable")
def test_cross_arch_zero_spills_sm75_to_sm120():
    modules = [
        ("gqa_sink_merge_kernels.cu", GQA_SINK_MERGE_SRC),
        ("w8a8_imma_dense_kernels.cu", W8A8_IMMA_DENSE_SRC),
        ("mt8_butterfly_gqa_kernels.cu", MT8_BUTTERFLY_GQA_SRC),
    ]
    for arch in ("sm_75", "sm_86", "sm_89", "sm_120"):
        for prog_name, src in modules:
            try:
                ptx, _ = nvrtc_compile_to_ptx(src, prog_name, arch=arch)
            except RuntimeError as exc:
                if arch == "sm_120" and ("invalid value" in str(exc).lower() or "arch" in str(exc).lower()):
                    continue
                raise
            spills = parse_max_spill_bytes(ptx)
            assert spills == 0, f"{prog_name} spilled {spills} B on {arch}"


@pytest.mark.skipif(not (torch.cuda.is_available() and _NVRTC_OK), reason="CUDA + NVRTC required")
def test_live_local_size_bytes_zero_across_branch_nvrtc_modules():
    dev = torch.device("cuda:0")
    runtimes = [
        ("nvfp4_moe", _get_nvfp4_moe_runtime(dev)),
        ("w8a8_g32_dense", _get_w8a8_g32_dense_runtime(dev)),
        ("qwen4_gdn", _get_qwen4_gdn_runtime(dev)),
        ("qwen4_decode_glue", _get_qwen4_decode_glue_runtime(dev)),
        ("device_routing", _get_device_routing_runtime(dev)),
        ("dyn2tier_moe", _get_dyn2tier_runtime(dev)),
        ("dyn2tier_grouped", _get_dyn2tier_grouped_runtime(dev)),
        ("mt8_butterfly_gqa", _get_mt8_gqa_runtime(dev)),
        ("splitk_dense", _get_splitk_dense_runtime(dev)),
        ("fused_glue", _get_fused_glue_runtime(dev)),
        ("gqa_sink_merge", _get_gqa_sink_merge_runtime(dev)),
        ("w8a8_imma_dense", _get_w8a8_imma_dense_runtime(dev)),
    ]
    total_funcs = 0
    for mod_name, rt in runtimes:
        st = rt.audit_stats()
        assert st["header_free"], f"{mod_name}: not header-free"
        assert st["max_spill_bytes"] == 0, f"{mod_name}: JIT spill detected: {st}"
        assert st["f2i_f16_count"] == 0, f"{mod_name}: F2I.*F16 detected: {st}"
        assert st["ptx_pdl_count"] == 0, f"{mod_name}: PDL detected: {st}"

        fn_get = rt.cu.cuFuncGetAttribute
        fn_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
        fn_get.restype = ctypes.c_int
        with torch.cuda.device(dev):
            for kname, hfunc in rt.funcs.items():
                local_bytes = ctypes.c_int(-1)
                rc = fn_get(ctypes.byref(local_bytes), _CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, hfunc)
                assert rc == 0, f"cuFuncGetAttribute failed for {mod_name}.{kname} rc={rc}"
                assert local_bytes.value == 0, (
                    f"Spill violation: {mod_name}.{kname} has LOCAL_SIZE_BYTES={local_bytes.value}"
                )
                total_funcs += 1
    assert total_funcs >= 40, f"Expected >= 40 audited NVRTC functions, got {total_funcs}"


# ---------------------------------------------------------------------------
# 3. Fused Attention-Sink Online LSE Split Merge Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("m", "h_q", "h_kv", "s_sink", "tail_ctx", "n_splits", "dtype"),
    [
        (1, 16, 2, 5, 513, 8, torch.bfloat16),
        (1, 16, 2, 5, 513, 8, torch.float16),
        (4, 16, 2, 5, 257, 4, torch.bfloat16),
        (1, 8, 2, 16, 0, 0, torch.bfloat16),
        (2, 16, 2, 0, 129, 4, torch.bfloat16),
        (1, 16, 2, 32, 65, 16, torch.bfloat16),
    ],
)
def test_gqa_sink_merge_parity_and_end_to_end_int8_kv(
    m: int, h_q: int, h_kv: int, s_sink: int, tail_ctx: int, n_splits: int, dtype: torch.dtype
):
    dev = torch.device("cuda:0")
    torch.manual_seed(3000 + m + s_sink + tail_ctx)
    q = torch.randn(m, h_q, 256, device=dev, dtype=dtype) * 0.5
    k_sink = torch.randn(h_kv, s_sink, 256, device=dev, dtype=dtype) * 0.5
    v_sink = torch.randn(h_kv, s_sink, 256, device=dev, dtype=dtype) * 0.5

    if tail_ctx > 0:
        k_tail = torch.randn(h_kv, tail_ctx, 256, device=dev, dtype=dtype) * 0.5
        v_tail = torch.randn(h_kv, tail_ctx, 256, device=dev, dtype=dtype) * 0.5
        ki, ksc, vi, vsc = quantize_kv_per_token_i8(k_tail, v_tail)
        part_o, part_m, part_l = mt8_butterfly_gqa_d256_int8_stage1_cuda(
            q, ki, ksc, vi, vsc, causal=False, n_splits=n_splits
        )
    else:
        part_o = part_m = part_l = None

    out = _poison_nan_(torch.empty((m, h_q, 256), device=dev, dtype=dtype))
    gqa_d256_sink_merge_bf16_cuda(q, k_sink, v_sink, part_o, part_m, part_l, out=out)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()

    ref = gqa_d256_sink_merge_bf16_cpu(
        q.cpu(),
        k_sink.cpu(),
        v_sink.cpu(),
        part_o.cpu() if part_o is not None else None,
        part_m.cpu() if part_m is not None else None,
        part_l.cpu() if part_l is not None else None,
    ).to(dev)
    tol = 3e-3 if dtype == torch.bfloat16 else 1.5e-3
    assert _rel_l2(out, ref) < tol

    if tail_ctx > 0 and s_sink > 0:
        k_full = torch.cat([k_sink, k_tail], dim=1)
        v_full = torch.cat([v_sink, v_tail], dim=1)
        full_ref = mt8_butterfly_gqa_d256_cpu(q.cpu(), k_full.cpu(), v_full.cpu(), causal=False).to(dev)
        assert _rel_l2(out, full_ref) < 2.5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gqa_sink_merge_empty_splits_poisoned_nan_and_validation():
    dev = torch.device("cuda:0")
    q = torch.full((1, 8, 256), 1e16, device=dev, dtype=torch.bfloat16)
    ks = torch.full((2, 5, 256), -1e16, device=dev, dtype=torch.bfloat16)
    vs = torch.ones((2, 5, 256), device=dev, dtype=torch.bfloat16)
    part_o = torch.full((1, 8, 4, 256), float("nan"), device=dev, dtype=torch.float32)
    part_m = torch.full((1, 8, 4), float("nan"), device=dev, dtype=torch.float32)
    part_l = torch.zeros((1, 8, 4), device=dev, dtype=torch.float32)
    out = gqa_d256_sink_merge_bf16_cuda(q, ks, vs, part_o, part_m, part_l)
    out_cpu = gqa_d256_sink_merge_bf16_cpu(q.cpu(), ks.cpu(), vs.cpu(), part_o.cpu(), part_m.cpu(), part_l.cpu())
    torch.cuda.synchronize()
    assert torch.isfinite(out).all() and torch.isfinite(out_cpu).all()
    assert torch.allclose(out.float(), torch.ones_like(out.float()), atol=1e-3)
    assert torch.allclose(out.cpu().float(), out_cpu.float(), atol=1e-3)

    with pytest.raises(ValueError):
        gqa_d256_sink_merge_bf16_cuda(q, ks.to(torch.float16), vs)
    with pytest.raises(ValueError):
        gqa_d256_sink_merge_bf16_cuda(
            q,
            torch.ones((2, 33, 256), device=dev, dtype=torch.bfloat16),
            torch.ones((2, 33, 256), device=dev, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError):
        gqa_d256_sink_merge_bf16_cuda(q, ks, vs, part_o, None, part_l)


# ---------------------------------------------------------------------------
# 4. Parallel Query-Grid INT8 & FP16 GQA Prefill + Zero-Copy Strided INT8 KV
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("m", "h_q", "h_kv", "ctx", "n_splits", "causal", "dtype"),
    [
        (32, 16, 2, 32, 4, True, torch.bfloat16),
        (64, 16, 2, 128, 8, True, torch.bfloat16),
        (137, 16, 2, 257, 8, True, torch.bfloat16),
        (128, 16, 2, 128, 4, False, torch.float16),
        (17, 8, 2, 13, 16, True, torch.bfloat16),
        (64, 16, 2, 513, None, True, torch.bfloat16),
    ],
)
def test_parallel_query_grid_gqa_prefill_parity(
    m: int, h_q: int, h_kv: int, ctx: int, n_splits: int | None, causal: bool, dtype: torch.dtype
):
    dev = torch.device("cuda:0")
    torch.manual_seed(4000 + m + ctx + h_q)
    q = torch.randn(m, h_q, 256, device=dev, dtype=dtype) * 0.5
    k = torch.randn(h_kv, ctx, 256, device=dev, dtype=dtype) * 0.5
    v = torch.randn(h_kv, ctx, 256, device=dev, dtype=dtype) * 0.5
    ki, ksc, vi, vsc = quantize_kv_per_token_i8(k, v)

    out_prefill = _poison_nan_(torch.empty((m, h_q, 256), device=dev, dtype=dtype))
    qsa_gqa_d256_i8_prefill_cuda(q, ki, ksc, vi, vsc, causal=causal, n_splits=n_splits, out=out_prefill)
    torch.cuda.synchronize()
    assert torch.isfinite(out_prefill).all()
    ref_i8 = qsa_gqa_d256_i8_prefill_cpu(q.cpu(), ki.cpu(), ksc.cpu(), vi.cpu(), vsc.cpu(), causal=causal).to(dev)
    tol = 5e-3 if dtype == torch.bfloat16 else 2e-3
    assert _rel_l2(out_prefill, ref_i8) < tol

    sp = n_splits if n_splits is not None else 4
    out_qg = mt8_butterfly_gqa_d256_int8_cuda(q, ki, ksc, vi, vsc, causal=causal, n_splits=sp, q_grid=True)
    out_no_qg = mt8_butterfly_gqa_d256_int8_cuda(q, ki, ksc, vi, vsc, causal=causal, n_splits=sp, q_grid=False)
    torch.cuda.synchronize()
    assert torch.equal(out_qg.view(torch.uint8), out_no_qg.view(torch.uint8))

    out_fp_qg = mt8_butterfly_gqa_d256_cuda(q, k, v, causal=causal, n_splits=sp, q_grid=True)
    out_fp_no = mt8_butterfly_gqa_d256_cuda(q, k, v, causal=causal, n_splits=sp, q_grid=False)
    torch.cuda.synchronize()
    assert torch.equal(out_fp_qg.view(torch.uint8), out_fp_no.view(torch.uint8))
    ref_fp = mt8_butterfly_gqa_d256_cpu(q.cpu(), k.cpu(), v.cpu(), causal=causal).to(dev)
    assert _rel_l2(out_fp_qg, ref_fp) < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m,s_cap,kv_len,start_off", [(1, 256, 73, 0), (1, 256, 73, 5), (16, 256, 128, 5)])
def test_strided_int8_kv_slabs_and_prefill_stage1_zero_copy_parity(
    m: int, s_cap: int, kv_len: int, start_off: int
):
    dev = torch.device("cuda:0")
    torch.manual_seed(8700 + m + start_off)
    h_q, h_kv = 16, 2
    q = (torch.randn((m, h_q, 256), device=dev) * 0.4).to(torch.bfloat16)
    k_full = (torch.randn((h_kv, s_cap, 256), device=dev) * 0.4).to(torch.bfloat16)
    v_full = (torch.randn((h_kv, s_cap, 256), device=dev) * 0.4).to(torch.bfloat16)
    ki_slab, ks_slab, vi_slab, vs_slab = quantize_kv_per_token_i8(k_full, v_full)

    if start_off > 0:
        ks_slab[:, :start_off] = float("nan")
        vs_slab[:, :start_off] = float("nan")
    ks_slab[:, start_off + kv_len :] = float("nan")
    vs_slab[:, start_off + kv_len :] = float("nan")
    ki_slab[:, start_off + kv_len :, :] = 0x7F7F7F7F
    vi_slab[:, start_off + kv_len :, :] = 0x7F7F7F7F

    ki_view = ki_slab[:, start_off : start_off + kv_len, :]
    ks_view = ks_slab[:, start_off : start_off + kv_len]
    vi_view = vi_slab[:, start_off : start_off + kv_len, :]
    vs_view = vs_slab[:, start_off : start_off + kv_len]
    assert not ki_view.is_contiguous() and not ks_view.is_contiguous()

    ki_c, ks_c, vi_c, vs_c = ki_view.contiguous(), ks_view.contiguous(), vi_view.contiguous(), vs_view.contiguous()
    y_ref = mt8_butterfly_gqa_d256_int8_cuda(q, ki_c, ks_c, vi_c, vs_c, causal=True, n_splits=4)
    y_view = mt8_butterfly_gqa_d256_int8_cuda(q, ki_view, ks_view, vi_view, vs_view, causal=True, n_splits=4)
    torch.cuda.synchronize()
    assert torch.isfinite(y_view).all() and torch.equal(y_view, y_ref)

    if start_off == 0:
        y_kvlen = mt8_butterfly_gqa_d256_int8_cuda(
            q, ki_slab, ks_slab, vi_slab, vs_slab, causal=True, n_splits=4, kv_len=kv_len
        )
        y_cpu_kvlen = mt8_butterfly_gqa_d256_int8_cpu(
            q.cpu(), ki_slab.cpu(), ks_slab.cpu(), vi_slab.cpu(), vs_slab.cpu(), causal=True, kv_len=kv_len
        )
        torch.cuda.synchronize()
        assert torch.equal(y_kvlen, y_ref)
        assert torch.allclose(y_kvlen.cpu().float(), y_cpu_kvlen.float(), rtol=2e-2, atol=2e-2)

    k_sink = (torch.randn((h_kv, 5, 256), device=dev) * 0.4).to(torch.bfloat16)
    v_sink = (torch.randn((h_kv, 5, 256), device=dev) * 0.4).to(torch.bfloat16)
    po_ref, pm_ref, pl_ref = mt8_butterfly_gqa_d256_int8_stage1_cuda(
        q, ki_c, ks_c, vi_c, vs_c, causal=True, n_splits=4
    )
    po_p, pm_p, pl_p = qsa_gqa_d256_i8_prefill_stage1_cuda(
        q, ki_view, ks_view, vi_view, vs_view, causal=True, n_splits=4
    )
    y_sink_p = gqa_d256_sink_merge_bf16_cuda(q, k_sink, v_sink, po_p, pm_p, pl_p)
    y_sink_ref = gqa_d256_sink_merge_bf16_cuda(q, k_sink, v_sink, po_ref, pm_ref, pl_ref)
    torch.cuda.synchronize()
    assert torch.equal(y_sink_p, y_sink_ref)


# ---------------------------------------------------------------------------
# 5. Headerless NVRTC IMMA Large-M W8A8 Dense Prefill & DP4A Fallback
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("m", "n", "k", "variant", "out_dtype", "has_bias"),
    [
        (128, 2048, 2048, "imma_128x128", torch.bfloat16, True),
        (512, 4096, 2048, "auto", torch.bfloat16, False),
        (137, 257, 144, "imma_128x128", torch.float32, True),
        (65, 193, 80, "imma_64x64", torch.float16, True),
        (32, 1024, 512, "auto", torch.bfloat16, True),
        (17, 1024, 2048, "auto", torch.bfloat16, False),
        (64, 512, 524, "auto", torch.float32, True),
        (64, 512, 512, "dp4a", torch.float32, False),
    ],
)
def test_w8a8_imma_dense_parity_and_fallback(
    m: int, n: int, k: int, variant: str, out_dtype: torch.dtype, has_bias: bool
):
    dev = torch.device("cuda:0")
    major, _ = torch.cuda.get_device_capability(dev)
    if variant.startswith("imma_") and major < 8:
        pytest.skip("IMMA requires sm >= 80")

    torch.manual_seed(5000 + m + n + k)
    x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * 0.5
    xi, xsc = quant_tok_to_i8_cuda(x)
    w_i8 = torch.randint(-127, 127, (n, k), device=dev, dtype=torch.int8).view(torch.int32)
    wsc = torch.rand(n, device=dev, dtype=torch.float32) * 0.02 + 0.002
    bias = torch.randn(n, device=dev, dtype=torch.float32) * 0.1 if has_bias else None

    y = _poison_nan_(torch.empty((m, n), device=dev, dtype=out_dtype))
    w8a8_imma_dense_cuda(xi, xsc, w_i8, wsc, bias=bias, out=y, variant=variant)
    torch.cuda.synchronize()
    assert torch.isfinite(y).all()

    ref = w8a8_imma_dense_cpu(
        xi.cpu(), xsc.cpu(), w_i8.cpu(), wsc.cpu(), bias=bias.cpu() if bias is not None else None, out_dtype=out_dtype
    ).to(dev)
    tol = 1e-5 if out_dtype == torch.float32 else 2e-3
    assert _rel_l2(y, ref) < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w8a8_imma_alignment_stream_and_validation():
    dev = torch.device("cuda:0")
    major, _ = torch.cuda.get_device_capability(dev)
    m, n, k = 64, 128, 128
    k4 = k // 4
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        x_buf = torch.randint(-127, 127, (m * k + 4,), device=dev, dtype=torch.int8).view(torch.int32)
        x_off = x_buf[1 : 1 + m * k4].view(m, k4)
        w_buf = torch.randint(-127, 127, (n * k + 4,), device=dev, dtype=torch.int8).view(torch.int32)
        w_off = w_buf[1 : 1 + n * k4].view(n, k4)
        xsc = torch.rand(m, device=dev, dtype=torch.float32) * 0.05
        wsc = torch.rand(n, device=dev, dtype=torch.float32) * 0.05
    y = w8a8_imma_dense_cuda(x_off, xsc, w_off, wsc, out_dtype=torch.float32, stream_ptr=int(s.cuda_stream))
    s.synchronize()
    ref = w8a8_imma_dense_cpu(x_off.cpu(), xsc.cpu(), w_off.cpu(), wsc.cpu(), out_dtype=torch.float32)
    assert torch.allclose(y.cpu(), ref, rtol=1e-5, atol=1e-5)

    if major >= 8:
        with pytest.raises(ValueError):
            w8a8_imma_dense_cuda(
                torch.zeros((32, 5), device=dev, dtype=torch.int32),
                torch.ones(32, device=dev),
                torch.zeros((64, 5), device=dev, dtype=torch.int32),
                torch.ones(64, device=dev),
                variant="imma_64x64",
            )


# ---------------------------------------------------------------------------
# 6. CUDA Graph Capture & Replay
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sink5_strided_kv_and_imma_cuda_graph_capture_and_replay():
    dev = torch.device("cuda:0")
    torch.manual_seed(8901)
    q_att = (torch.randn((1, 16, 256), device=dev) * 0.3).to(torch.bfloat16)
    ki_slab, ks_slab, vi_slab, vs_slab = quantize_kv_per_token_i8(
        (torch.randn((2, 128, 256), device=dev) * 0.3).to(torch.bfloat16),
        (torch.randn((2, 128, 256), device=dev) * 0.3).to(torch.bfloat16),
    )
    k_sink = (torch.randn((2, 5, 256), device=dev) * 0.3).to(torch.bfloat16)
    v_sink = (torch.randn((2, 5, 256), device=dev) * 0.3).to(torch.bfloat16)
    ws = (
        torch.empty((1, 16, 4, 256), device=dev, dtype=torch.float32),
        torch.empty((1, 16, 4), device=dev, dtype=torch.float32),
        torch.empty((1, 16, 4), device=dev, dtype=torch.float32),
    )
    att_out = torch.empty((1, 16, 256), device=dev, dtype=torch.bfloat16)

    xi = torch.randint(-127, 127, (64, 128), device=dev, dtype=torch.int8).view(torch.int32)
    xsc = torch.rand(64, device=dev, dtype=torch.float32) * 0.05
    wi = torch.randint(-127, 127, (128, 128), device=dev, dtype=torch.int8).view(torch.int32)
    wsc = torch.rand(128, device=dev, dtype=torch.float32) * 0.05
    imma_out = torch.empty((64, 128), device=dev, dtype=torch.bfloat16)

    def _run():
        po, pm, pl = mt8_butterfly_gqa_d256_int8_stage1_cuda(
            q_att, ki_slab, ks_slab, vi_slab, vs_slab, causal=True, n_splits=4, workspace=ws, kv_len=64
        )
        gqa_d256_sink_merge_bf16_cuda(q_att, k_sink, v_sink, po, pm, pl, out=att_out)
        w8a8_imma_dense_cuda(xi, xsc, wi, wsc, out=imma_out, out_dtype=torch.bfloat16)

    _run()
    torch.cuda.synchronize()
    ref_att, ref_imma = att_out.clone(), imma_out.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()

    att_out.fill_(float("nan"))
    imma_out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(att_out, ref_att)
    assert torch.equal(imma_out, ref_imma)


# ---------------------------------------------------------------------------
# 7. Graph-Safe int8_sink5 KV Append + Device kv_len_tensor GQA Stage1
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pos_dtype", (torch.int64, torch.int32))
@pytest.mark.parametrize("kv_dtype", (torch.bfloat16, torch.float16))
def test_qwen4_kv_append_int8_sink5_step_parity(pos_dtype: torch.dtype, kv_dtype: torch.dtype):
    dev = torch.device("cuda:0")
    torch.manual_seed(9101)
    h_kv, d, sink_len, tail_cap = 2, 256, 5, 32

    ks_cpu = torch.zeros((1, h_kv, sink_len, d), dtype=kv_dtype)
    vs_cpu = torch.zeros((1, h_kv, sink_len, d), dtype=kv_dtype)
    ki_cpu = torch.zeros((1, h_kv, tail_cap, d // 4), dtype=torch.int32)
    ksc_cpu = torch.zeros((1, h_kv, tail_cap), dtype=torch.float32)
    vi_cpu = torch.zeros((1, h_kv, tail_cap, d // 4), dtype=torch.int32)
    vsc_cpu = torch.zeros((1, h_kv, tail_cap), dtype=torch.float32)

    ks_gpu = ks_cpu.to(dev)
    vs_gpu = vs_cpu.to(dev)
    ki_gpu = ki_cpu.to(dev)
    ksc_gpu = ksc_cpu.to(dev)
    vi_gpu = vi_cpu.to(dev)
    vsc_gpu = vsc_cpu.to(dev)

    for step in range(16):
        xk = (torch.randn((1, h_kv, 1, d)) * 1.5).to(kv_dtype)
        xv = (torch.randn((1, h_kv, 1, d)) * 1.5).to(kv_dtype)
        if step == 8:
            # Verify NaN/Inf finite clamping on tail step
            xk[0, 0, 0, 3] = float("nan")
            xv[0, 1, 0, 7] = float("inf")
        pos_t = torch.tensor([step], dtype=pos_dtype)

        qwen4_kv_append_int8_sink5_step_cpu(xk, xv, ks_cpu, vs_cpu, ki_cpu, ksc_cpu, vi_cpu, vsc_cpu, pos_t)
        qwen4_kv_append_int8_sink5_step_cuda(
            xk.to(dev), xv.to(dev), ks_gpu, vs_gpu, ki_gpu, ksc_gpu, vi_gpu, vsc_gpu, pos_t.to(dev)
        )

    assert torch.equal(ks_gpu.cpu(), ks_cpu)
    assert torch.equal(vs_gpu.cpu(), vs_cpu)
    assert torch.allclose(ksc_gpu.cpu(), ksc_cpu, atol=1e-6, rtol=1e-6)
    assert torch.allclose(vsc_gpu.cpu(), vsc_cpu, atol=1e-6, rtol=1e-6)
    k_diff = (ki_gpu.cpu().view(torch.int8).int() - ki_cpu.view(torch.int8).int()).abs().max().item()
    v_diff = (vi_gpu.cpu().view(torch.int8).int() - vi_cpu.view(torch.int8).int()).abs().max().item()
    assert k_diff <= 1 and v_diff <= 1, f"k_diff={k_diff}, v_diff={v_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_len_val", (0, 1, 5, 17, 64, 512, 2048))
@pytest.mark.parametrize("len_dtype", (torch.int32, torch.int64))
def test_mt8_gqa_i8_stage1_device_kv_len_tensor_parity(kv_len_val: int, len_dtype: torch.dtype):
    dev = torch.device("cuda:0")
    torch.manual_seed(9200 + kv_len_val)
    h_q, h_kv, s_cap, n_splits = 16, 2, 2048, 8

    q = (torch.randn((1, h_q, 256), device=dev) * 0.3).to(torch.bfloat16)
    k_sink = (torch.randn((h_kv, 5, 256), device=dev) * 0.3).to(torch.bfloat16)
    v_sink = (torch.randn((h_kv, 5, 256), device=dev) * 0.3).to(torch.bfloat16)
    ki, ksc, vi, vsc = quantize_kv_per_token_i8(
        (torch.randn((h_kv, s_cap, 256), device=dev) * 0.3).to(torch.bfloat16),
        (torch.randn((h_kv, s_cap, 256), device=dev) * 0.3).to(torch.bfloat16),
    )

    po_s, pm_s, pl_s = mt8_butterfly_gqa_d256_int8_stage1_cuda(
        q, ki, ksc, vi, vsc, causal=True, n_splits=n_splits, kv_len=kv_len_val
    )
    out_scalar = gqa_d256_sink_merge_bf16_cuda(q, k_sink, v_sink, po_s, pm_s, pl_s)

    kv_len_t = torch.tensor([kv_len_val], dtype=len_dtype, device=dev)
    po_d, pm_d, pl_d = mt8_butterfly_gqa_d256_int8_stage1_cuda(
        q, ki, ksc, vi, vsc, causal=True, n_splits=n_splits, kv_len_tensor=kv_len_t
    )
    out_dev = gqa_d256_sink_merge_bf16_cuda(q, k_sink, v_sink, po_d, pm_d, pl_d)

    assert torch.equal(out_dev, out_scalar), (
        f"Mismatch at kv_len={kv_len_val}: max_diff={(out_dev.float() - out_scalar.float()).abs().max().item()}"
    )
    # Also verify direct full Stage1+Stage2 mt8_butterfly_gqa_d256_int8_cuda with kv_len_tensor
    full_scalar = mt8_butterfly_gqa_d256_int8_cuda(
        q, ki, ksc, vi, vsc, causal=True, n_splits=n_splits, kv_len=kv_len_val
    )
    full_dev = mt8_butterfly_gqa_d256_int8_cuda(
        q, ki, ksc, vi, vsc, causal=True, n_splits=n_splits, kv_len_tensor=kv_len_t
    )
    assert torch.equal(full_dev, full_scalar)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_int8_sink5_full_decode_step_cuda_graph_capture_and_replay():
    dev = torch.device("cuda:0")
    torch.manual_seed(9303)
    h_q, h_kv, sink_len, tail_cap, n_splits = 16, 2, 5, 64, 8

    k_sink = torch.zeros((h_kv, sink_len, 256), dtype=torch.bfloat16, device=dev)
    v_sink = torch.zeros((h_kv, sink_len, 256), dtype=torch.bfloat16, device=dev)
    k_i8 = torch.zeros((h_kv, tail_cap, 64), dtype=torch.int32, device=dev)
    k_sc = torch.zeros((h_kv, tail_cap), dtype=torch.float32, device=dev)
    v_i8 = torch.zeros((h_kv, tail_cap, 64), dtype=torch.int32, device=dev)
    v_sc = torch.zeros((h_kv, tail_cap), dtype=torch.float32, device=dev)

    # Pre-populate the 5 BF16 sink positions (prefill)
    for p in range(sink_len):
        xk_p = (torch.randn((1, h_kv, 1, 256), device=dev) * 0.3).to(torch.bfloat16)
        xv_p = (torch.randn((1, h_kv, 1, 256), device=dev) * 0.3).to(torch.bfloat16)
        qwen4_kv_append_int8_sink5_step_cuda(
            xk_p, xv_p, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, torch.tensor([p], dtype=torch.int64, device=dev)
        )

    q_buf = (torch.randn((1, h_q, 256), device=dev) * 0.3).to(torch.bfloat16)
    xk_buf = (torch.randn((1, h_kv, 1, 256), device=dev) * 0.3).to(torch.bfloat16)
    xv_buf = (torch.randn((1, h_kv, 1, 256), device=dev) * 0.3).to(torch.bfloat16)
    kv_pos = torch.tensor([sink_len], dtype=torch.int64, device=dev)
    tail_len = torch.tensor([1], dtype=torch.int32, device=dev)
    ws = (
        torch.empty((1, h_q, n_splits, 256), dtype=torch.float32, device=dev),
        torch.empty((1, h_q, n_splits), dtype=torch.float32, device=dev),
        torch.empty((1, h_q, n_splits), dtype=torch.float32, device=dev),
    )
    out_buf = torch.empty((1, h_q, 256), dtype=torch.bfloat16, device=dev)

    def _graph_step():
        qwen4_kv_append_int8_sink5_step_cuda(xk_buf, xv_buf, k_sink, v_sink, k_i8, k_sc, v_i8, v_sc, kv_pos)
        po, pm, pl = mt8_butterfly_gqa_d256_int8_stage1_cuda(
            q_buf, k_i8, k_sc, v_i8, v_sc,
            causal=True, n_splits=n_splits, workspace=ws, kv_len_tensor=tail_len,
        )
        gqa_d256_sink_merge_bf16_cuda(q_buf, k_sink, v_sink, po, pm, pl, out=out_buf)

    # Warmup & capture
    _graph_step()
    torch.cuda.synchronize()
    k_i8.zero_()
    k_sc.zero_()
    v_i8.zero_()
    v_sc.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _graph_step()
    torch.cuda.synchronize()

    # Replay across 12 decode steps (positions 5..16, tail_len 1..12) and verify exact parity vs eager scalar!
    k_i8.zero_()
    k_sc.zero_()
    v_i8.zero_()
    v_sc.zero_()
    for t in range(12):
        pos = sink_len + t
        cur_tail = t + 1
        kv_pos.fill_(pos)
        tail_len.fill_(cur_tail)
        q_buf.copy_((torch.randn((1, h_q, 256), device=dev) * 0.3).to(torch.bfloat16))
        xk_buf.copy_((torch.randn((1, h_kv, 1, 256), device=dev) * 0.3).to(torch.bfloat16))
        xv_buf.copy_((torch.randn((1, h_kv, 1, 256), device=dev) * 0.3).to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()

        po_e, pm_e, pl_e = mt8_butterfly_gqa_d256_int8_stage1_cuda(
            q_buf, k_i8, k_sc, v_i8, v_sc, causal=True, n_splits=n_splits, kv_len=cur_tail
        )
        out_eager = gqa_d256_sink_merge_bf16_cuda(q_buf, k_sink, v_sink, po_e, pm_e, pl_e)
        assert torch.equal(out_buf, out_eager), f"Graph replay mismatch at decode step t={t}"


def test_choose_graph_safe_gqa_splits_scaling():
    assert choose_graph_safe_gqa_splits(28, h_kv=2, s_cap=4096) == 28
    assert choose_graph_safe_gqa_splits(188, h_kv=2, s_cap=4096) == 64
    assert choose_graph_safe_gqa_splits(8, h_kv=2, s_cap=4096) == 8
    assert choose_graph_safe_gqa_splits(28, h_kv=2, s_cap=16) == 16
    assert choose_graph_safe_gqa_splits(28, h_kv=4, s_cap=4096) == 14


def test_mt8_gqa_bf16_cpu_kv_len_and_tensor():
    torch.manual_seed(9401)
    q = (torch.randn((1, 16, 256)) * 0.3).to(torch.bfloat16)
    k = (torch.randn((2, 64, 256)) * 0.3).to(torch.bfloat16)
    v = (torch.randn((2, 64, 256)) * 0.3).to(torch.bfloat16)

    out_slice = mt8_butterfly_gqa_d256_cpu(q, k[:, :19, :], v[:, :19, :], causal=True)
    out_scalar = mt8_butterfly_gqa_d256_cpu(q, k, v, causal=True, kv_len=19)
    out_tensor = mt8_butterfly_gqa_d256_cpu(q, k, v, causal=True, kv_len_tensor=torch.tensor([19], dtype=torch.int32))
    assert torch.equal(out_scalar, out_slice)
    assert torch.equal(out_tensor, out_slice)

    out_zero = mt8_butterfly_gqa_d256_cpu(q, k, v, causal=True, kv_len_tensor=torch.tensor([0], dtype=torch.int64))
    assert torch.equal(out_zero, torch.zeros_like(q))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_len_val", (0, 1, 5, 17, 64, 512, 2048))
@pytest.mark.parametrize("len_dtype", (torch.int32, torch.int64))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_mt8_gqa_f16_device_kv_len_tensor_parity(kv_len_val: int, len_dtype: torch.dtype, dtype: torch.dtype):
    dev = torch.device("cuda:0")
    torch.manual_seed(9500 + kv_len_val)
    h_q, h_kv, s_cap = 16, 2, 2048

    q = (torch.randn((1, h_q, 256), device=dev) * 0.3).to(dtype)
    k = (torch.randn((h_kv, s_cap, 256), device=dev) * 0.3).to(dtype)
    v = (torch.randn((h_kv, s_cap, 256), device=dev) * 0.3).to(dtype)

    props = torch.cuda.get_device_properties(dev)
    exp_splits = choose_graph_safe_gqa_splits(props.multi_processor_count, h_kv, s_cap)

    kv_len_t = torch.tensor([kv_len_val], dtype=len_dtype, device=dev)
    _, pm, _ = mt8_butterfly_gqa_d256_stage1_cuda(q, k, v, causal=True, kv_len_tensor=kv_len_t)
    assert int(pm.shape[2]) == exp_splits

    out_dev = mt8_butterfly_gqa_d256_cuda(q, k, v, causal=True, kv_len_tensor=kv_len_t)
    out_scalar = mt8_butterfly_gqa_d256_cuda(q, k, v, causal=True, n_splits=exp_splits, kv_len=kv_len_val)
    assert torch.equal(out_dev, out_scalar), (
        f"Mismatch at kv_len={kv_len_val} dtype={dtype}: "
        f"max_diff={(out_dev.float() - out_scalar.float()).abs().max().item()}"
    )

    ref_cpu = mt8_butterfly_gqa_d256_cpu(q.cpu(), k.cpu(), v.cpu(), causal=True, kv_len=kv_len_val).to(dev)
    diff = (out_dev.float() - ref_cpu.float()).abs().max().item()
    assert diff < (2e-2 if dtype == torch.bfloat16 else 5e-3), f"diff={diff} at kv_len={kv_len_val}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mt8_gqa_bf16_device_kv_len_cuda_graph_capture_and_replay():
    dev = torch.device("cuda:0")
    torch.manual_seed(9601)
    h_q, h_kv, s_cap = 16, 2, 128

    k_buf = torch.zeros((h_kv, s_cap, 256), dtype=torch.bfloat16, device=dev)
    v_buf = torch.zeros((h_kv, s_cap, 256), dtype=torch.bfloat16, device=dev)
    q_buf = (torch.randn((1, h_q, 256), device=dev) * 0.3).to(torch.bfloat16)
    kv_len_t = torch.tensor([1], dtype=torch.int32, device=dev)
    out_buf = torch.empty((1, h_q, 256), dtype=torch.bfloat16, device=dev)

    # Warmup and capture with auto SM-scaled n_splits
    mt8_butterfly_gqa_d256_cuda(q_buf, k_buf, v_buf, causal=True, kv_len_tensor=kv_len_t, out=out_buf)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mt8_butterfly_gqa_d256_cuda(q_buf, k_buf, v_buf, causal=True, kv_len_tensor=kv_len_t, out=out_buf)
    torch.cuda.synchronize()

    props = torch.cuda.get_device_properties(dev)
    exp_splits = choose_graph_safe_gqa_splits(props.multi_processor_count, h_kv, s_cap)

    for step in range(1, 13):
        k_buf[:, step - 1, :].copy_((torch.randn((h_kv, 256), device=dev) * 0.3).to(torch.bfloat16))
        v_buf[:, step - 1, :].copy_((torch.randn((h_kv, 256), device=dev) * 0.3).to(torch.bfloat16))
        q_buf.copy_((torch.randn((1, h_q, 256), device=dev) * 0.3).to(torch.bfloat16))
        kv_len_t.fill_(step)
        graph.replay()
        torch.cuda.synchronize()

        out_eager = mt8_butterfly_gqa_d256_cuda(
            q_buf, k_buf, v_buf, causal=True, n_splits=exp_splits, kv_len=step
        )
        assert torch.equal(out_buf, out_eager), f"Graph replay mismatch at step={step}"
