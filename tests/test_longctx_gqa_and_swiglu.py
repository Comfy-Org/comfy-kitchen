# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for 64K Split-KV GQA (d=256, no-OOM) and fused SwiGLU+amax BF16 NVRTC kernels."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile

import pytest
import torch

from comfy_kitchen.backends.nvrtc.longctx_gqa_and_swiglu_kernels import (
    LONGCTX_GQA_AND_SWIGLU_SRC,
    _get_longctx_runtime,
    choose_qsa_gqa_splits,
    fused_swiglu_amax_bf16_cpu,
    fused_swiglu_amax_bf16_cuda,
    qsa_gqa_d256_split_cpu,
    qsa_gqa_d256_split_cuda,
)
from comfy_kitchen.backends.nvrtc.runtime import (
    nvrtc_compile_to_ptx,
    parse_max_spill_bytes,
    probe_nvrtc_available,
    static_audit_nvrtc_source,
)


def _find_ptxas() -> str | None:
    try:
        import triton

        cand = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    except Exception:
        pass
    for cand in ("/usr/local/cuda/bin/ptxas", "/usr/bin/ptxas"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zero_spills_zero_expf_and_static_ptx_audit():
    sa = static_audit_nvrtc_source(LONGCTX_GQA_AND_SWIGLU_SRC)
    assert sa["header_free"], f"Header found: {sa}"
    assert sa["fast_expf_count"] == 0, f"Forbidden __expf found: {sa}"
    assert sa["clean"], f"Static audit failed: {sa}"

    rt = _get_longctx_runtime(torch.device("cuda:0"))
    st = rt.audit_stats()
    assert st["header_free"]
    assert st["fast_expf_count"] == 0
    assert st["max_spill_bytes"] == 0, f"Register spill detected: {st['max_spill_bytes']} B"
    assert st["f2i_f16_count"] == 0
    assert st["ptx_f2i_u8_count"] == 0
    assert st["ptx_pdl_count"] == 0
    assert st["ptx_rsqrt_approx_count"] == 0
    assert st["ptx_tanh_approx_count"] == 0


def test_cross_arch_ptxas_zero_spills_sm75_to_sm120():
    ok, _ = probe_nvrtc_available()
    ptxas = _find_ptxas()
    if not ok or ptxas is None:
        pytest.skip("NVRTC or ptxas not available for offline cross-arch spill audit")
    tested_arches: list[int] = []
    for arch_num in (75, 80, 86, 89, 120):
        try:
            ptx_text, _ = nvrtc_compile_to_ptx(LONGCTX_GQA_AND_SWIGLU_SRC, "longctx_gqa_swiglu.cu", f"compute_{arch_num}")
        except Exception as exc:
            if arch_num == 120 and "invalid value for --gpu-architecture" in str(exc):
                continue  # Older CUDA toolkit (<12.8) lacks compute_120
            raise
        with tempfile.TemporaryDirectory() as td:
            ptx_p = os.path.join(td, f"longctx_{arch_num}.ptx")
            cubin_p = os.path.join(td, f"longctx_{arch_num}.cubin")
            with open(ptx_p, "w", encoding="utf-8") as f:
                f.write(ptx_text)
            cp = subprocess.run(
                [ptxas, "-v", f"--gpu-name=sm_{arch_num}", ptx_p, "-o", cubin_p],
                capture_output=True,
                text=True,
            )
            if cp.returncode != 0:
                m_ver = re.search(r"current version is '(\d+\.\d+)'", (cp.stderr or "") + (cp.stdout or ""))
                if m_ver:
                    patched = re.sub(r"^\.version\s+\d+\.\d+", f".version {m_ver.group(1)}", ptx_text, count=1, flags=re.M)
                    with open(ptx_p, "w", encoding="utf-8") as f:
                        f.write(patched)
                    cp = subprocess.run(
                        [ptxas, "-v", f"--gpu-name=sm_{arch_num}", ptx_p, "-o", cubin_p],
                        capture_output=True,
                        text=True,
                    )
            assert cp.returncode == 0, f"ptxas failed for longctx sm_{arch_num}:\n{cp.stderr}\n{cp.stdout}"
            log = (cp.stdout or "") + "\n" + (cp.stderr or "")
            spills = parse_max_spill_bytes(log)
            assert spills == 0, f"longctx sm_{arch_num} spilled {spills} B:\n{log}"
            assert re.search(r"0 bytes stack frame", log), f"Unexpected ptxas log:\n{log}"
            tested_arches.append(arch_num)
    assert {75, 80, 86, 89}.issubset(set(tested_arches))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m,ctx,n_splits,causal", [
    (1, 1, 8, False),       # empty splits edge case (ctx < n_splits)
    (1, 17, 4, False),
    (4, 257, None, False),
    (8, 1024, 16, False),
    (16, 513, 8, True),     # causal speculative decode verify
])
def test_qsa_gqa_d256_split_exact_fp32_parity(dtype: torch.dtype, m: int, ctx: int, n_splits: int | None, causal: bool):
    dev = torch.device("cuda:0")
    h_q, h_kv = 16, 2
    torch.manual_seed(2000 + m * 31 + ctx + (1 if causal else 0))
    q = (torch.randn(m, h_q, 256, device=dev, dtype=torch.float32) * 0.5).to(dtype)
    k = (torch.randn(h_kv, ctx, 256, device=dev, dtype=torch.float32) * 0.5).to(dtype)
    v = (torch.randn(h_kv, ctx, 256, device=dev, dtype=torch.float32) * 0.5).to(dtype)

    y_gpu = qsa_gqa_d256_split_cuda(q, k, v, n_splits=n_splits, causal=causal)
    y_ref = qsa_gqa_d256_split_cpu(q.cpu(), k.cpu(), v.cpu(), causal=causal)

    assert y_gpu.shape == (m, h_q, 256)
    assert y_gpu.dtype == dtype
    assert torch.isfinite(y_gpu).all()
    err = (y_gpu.cpu().to(torch.float32) - y_ref.to(torch.float32)).abs()
    rel_l2 = float(err.norm().item() / max(y_ref.to(torch.float32).norm().item(), 1e-8))
    max_abs = float(err.max().item())
    if dtype == torch.float16:
        assert rel_l2 < 1e-3, f"FP16 rel_l2={rel_l2}, max_abs={max_abs}"
        assert max_abs < 3e-3
    else:
        assert rel_l2 < 5e-3, f"BF16 rel_l2={rel_l2}, max_abs={max_abs}"
        assert max_abs < 1.5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qsa_gqa_d256_64k_no_oom_determinism_and_cuda_graph():
    """Verify 64K (ctx=65536) decode works with tiny scratch (<1 MB) even on 6 GB GTX 1660 SUPER, 5/5 bitwise deterministic."""
    dev = torch.device("cuda:0")
    m, h_q, h_kv, ctx = 1, 16, 2, 65536
    # Use float16 on sm_75 or bfloat16 on all arches (both work in software/hardware NVRTC)
    dtype = torch.bfloat16
    torch.manual_seed(64000)
    q = (torch.randn(m, h_q, 256, device=dev, dtype=torch.float32) * 0.25).to(dtype)
    k = (torch.randn(h_kv, ctx, 256, device=dev, dtype=torch.float32) * 0.25).to(dtype)
    v = (torch.randn(h_kv, ctx, 256, device=dev, dtype=torch.float32) * 0.25).to(dtype)

    n_sp = choose_qsa_gqa_splits(m, h_q, ctx, num_sms=torch.cuda.get_device_properties(dev).multi_processor_count)
    ws = (
        torch.empty((m, h_q, n_sp, 256), device=dev, dtype=torch.float32),
        torch.empty((m, h_q, n_sp), device=dev, dtype=torch.float32),
        torch.empty((m, h_q, n_sp), device=dev, dtype=torch.float32),
    )
    out = torch.empty((m, h_q, 256), device=dev, dtype=dtype)

    y0 = qsa_gqa_d256_split_cuda(q, k, v, n_splits=n_sp, out=out, workspace=ws).clone()
    assert torch.isfinite(y0).all()

    # 5/5 bitwise determinism
    for _ in range(5):
        yi = qsa_gqa_d256_split_cuda(q, k, v, n_splits=n_sp, out=out, workspace=ws)
        assert torch.equal(y0, yi), "Non-deterministic 64K QSA GQA output!"

    # CUDA-Graph capture & replay parity
    out.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        qsa_gqa_d256_split_cuda(q, k, v, n_splits=n_sp, out=out, workspace=ws)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, y0), "CUDA Graph 64K QSA GQA output diverged from eager!"

    # Verify exact parity against FP32 GPU reference on a single head (no 64K*16 huge alloc)
    q0 = q[0, 0].to(torch.float32) * (1.0 / 16.0)
    k0 = k[0].to(torch.float32)
    v0 = v[0].to(torch.float32)
    scores = torch.matmul(k0, q0)
    probs = torch.softmax(scores, dim=0)
    ref0 = torch.matmul(probs, v0).to(dtype)
    rel = float((y0[0, 0].to(torch.float32) - ref0.to(torch.float32)).norm().item() / max(ref0.to(torch.float32).norm().item(), 1e-8))
    assert rel < 5e-3, f"64K head-0 parity rel_l2={rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m,ctx,n_splits,causal", [
    (1, 1, 8, False),
    (1, 17, 64, False),      # many empty splits (t0 >= t1)
    (2, 63, 4, False),       # odd S < 64
    (3, 65, 2, True),        # odd S = 65 > 64, causal
    (7, 1023, 16, False),    # odd M=7, odd S=1023
    (13, 1023, 16, True),    # odd M=13, odd S=1023, causal
    (17, 257, 8, False),     # M=17 (> 4*4), odd S
    (17, 257, 8, True),      # M=17, odd S, causal
])
def test_coop_gqa_odd_shapes_nan_poison_and_tk32_tk64_parity(m: int, ctx: int, n_splits: int, causal: bool):
    """Adversarial test: odd S/M, empty splits, NaN-poisoned out & workspace, tk32 vs tk64."""
    dev = torch.device("cuda:0")
    major, minor = torch.cuda.get_device_capability(dev)
    h_q, h_kv = 16, 2
    torch.manual_seed(7000 + m * 41 + ctx + (1 if causal else 0))
    q = (torch.randn(m, h_q, 256, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    k = (torch.randn(h_kv, ctx, 256, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    v = (torch.randn(h_kv, ctx, 256, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    y_ref = qsa_gqa_d256_split_cpu(q.cpu(), k.cpu(), v.cpu(), causal=causal)

    impls = ["auto", "coop_tk32"]
    if (major, minor) >= (8, 0):
        impls.append("coop_tk64")

    for impl in impls:
        out = torch.full((m, h_q, 256), float("nan"), device=dev, dtype=torch.bfloat16)
        ws = (
            torch.full((m, h_q, n_splits, 256), float("nan"), device=dev, dtype=torch.float32),
            torch.full((m, h_q, n_splits), float("nan"), device=dev, dtype=torch.float32),
            torch.full((m, h_q, n_splits), -1.0, device=dev, dtype=torch.float32),
        )
        y = qsa_gqa_d256_split_cuda(q, k, v, n_splits=n_splits, causal=causal, out=out, workspace=ws, impl=impl)
        assert torch.isfinite(y).all(), f"Non-finite output for impl={impl}, M={m}, ctx={ctx}, causal={causal}"
        assert torch.isfinite(ws[0]).all() and torch.isfinite(ws[2]).all()
        assert not torch.isnan(ws[1]).any()
        assert torch.isfinite(ws[1][ws[2] > 0.0]).all()
        assert (ws[1][ws[2] == 0.0] == float("-inf")).all()
        assert (ws[2] >= 0.0).all()
        err = (y.cpu().to(torch.float32) - y_ref.to(torch.float32)).abs()
        rel_l2 = float(err.norm().item() / max(y_ref.to(torch.float32).norm().item(), 1e-8))
        assert rel_l2 < 5e-3, f"impl={impl} M={m} ctx={ctx} causal={causal}: rel_l2={rel_l2}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("h_q,h_kv", [(8, 2), (16, 1), (4, 2)])
def test_coop_gqa_general_group_sizes(h_q: int, h_kv: int):
    """Verify cooperative GQA valid_q & q_groups work for group_size != 8 (e.g., 2, 4, 16)."""
    dev = torch.device("cuda:0")
    m, ctx = 5, 131
    torch.manual_seed(8100 + h_q * 13 + h_kv)
    q = (torch.randn(m, h_q, 256, device=dev, dtype=torch.float32) * 0.4).to(torch.bfloat16)
    k = (torch.randn(h_kv, ctx, 256, device=dev, dtype=torch.float32) * 0.4).to(torch.bfloat16)
    v = (torch.randn(h_kv, ctx, 256, device=dev, dtype=torch.float32) * 0.4).to(torch.bfloat16)
    y_gpu = qsa_gqa_d256_split_cuda(q, k, v, n_splits=4, causal=True)
    y_ref = qsa_gqa_d256_split_cpu(q.cpu(), k.cpu(), v.cpu(), causal=True)
    assert torch.isfinite(y_gpu).all()
    err = (y_gpu.cpu().to(torch.float32) - y_ref.to(torch.float32)).abs()
    rel_l2 = float(err.norm().item() / max(y_ref.to(torch.float32).norm().item(), 1e-8))
    assert rel_l2 < 5e-3, f"H_q={h_q}, H_kv={h_kv}: rel_l2={rel_l2}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ctx", [1024, 65536])
def test_coop_gqa_extreme_pm80_logits_zero_rows_and_outliers(ctx: int):
    """Adversarial +-80 attention logits, 100x outlier channels, and all-zero rows at S=1024 & 64K."""
    dev = torch.device("cuda:0")
    m, h_q, h_kv = (4 if ctx == 1024 else 1), 16, 2
    torch.manual_seed(9100 + ctx)
    q = (torch.randn(m, h_q, 256, device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    k = (torch.randn(h_kv, ctx, 256, device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    v = (torch.randn(h_kv, ctx, 256, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)

    # Inject extreme +80 and -80 logits via dot = (q*k)/16 -> q=80, k=16 on channel 0 gives +80 logit!
    q[:, :, 0] = 80.0
    k[:, :, 0] = -16.0          # all tokens start at ~ -80 logit!
    k[:, 7, 0] = 16.0           # token 7 spikes to ~ +80 logit!
    k[:, ctx - 1, 0] = 16.0     # last token also spikes to ~ +80 logit!
    # Inject 100x outlier channel on V
    v[:, 7, 13] = 100.0
    v[:, ctx - 1, 13] = -100.0
    # All-zero query head row (qh=15)
    q[:, 15, :] = 0.0

    out = torch.full((m, h_q, 256), float("nan"), device=dev, dtype=torch.bfloat16)
    y = qsa_gqa_d256_split_cuda(q, k, v, out=out)
    assert torch.isfinite(y).all(), f"NaN/Inf detected under +-80 logits at ctx={ctx}!"

    # Check exact FP32 GPU reference on head 0 and zero-query head 15
    for qh in (0, 15):
        kh = qh // (h_q // h_kv)
        q0 = q[0, qh].to(torch.float32) * (1.0 / 16.0)
        k0 = k[kh].to(torch.float32)
        v0 = v[kh].to(torch.float32)
        scores = torch.matmul(k0, q0)
        probs = torch.softmax(scores, dim=0)
        ref0 = torch.matmul(probs, v0).to(torch.bfloat16)
        err = (y[0, qh].to(torch.float32) - ref0.to(torch.float32)).abs()
        rel = float(err.norm().item() / max(ref0.to(torch.float32).norm().item(), 1e-6))
        assert rel < 1e-2, f"ctx={ctx} qh={qh} +-80 logit parity rel={rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_coop_gqa_50x_bitwise_determinism():
    """50/50 bitwise determinism for cooperative Split-KV GQA at M=8 S=1024 and M=1 S=65536."""
    dev = torch.device("cuda:0")
    for m, ctx in ((8, 1024), (1, 65536)):
        torch.manual_seed(9500 + m + ctx)
        q = (torch.randn(m, 16, 256, device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        k = (torch.randn(2, ctx, 256, device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        v = (torch.randn(2, ctx, 256, device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        y0 = qsa_gqa_d256_split_cuda(q, k, v).clone()
        assert torch.isfinite(y0).all()
        for _ in range(50):
            yi = qsa_gqa_d256_split_cuda(q, k, v)
            assert torch.equal(y0, yi), f"Non-deterministic cooperative GQA output at M={m}, ctx={ctx}!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("h", [2, 6, 10, 130, 512, 514, 1024, 2048, 3072, 4096, 6144])
def test_fused_swiglu_amax_bf16_exact_parity_all_paths(h: int):
    """Covers H==512 fast path, H%8==0 2x-unrolled uint4 path (n4<=256 & n4>256), and H%2==0 fallback."""
    dev = torch.device("cuda:0")
    rows = 17
    torch.manual_seed(3000 + h)
    gu = (torch.randn(rows, 2 * h, device=dev, dtype=torch.float32) * 1.5).to(torch.bfloat16)
    gu[0, :] = 0.0  # zero row edge case

    out_gpu, amax_gpu = fused_swiglu_amax_bf16_cuda(gu)
    out_ref, amax_ref = fused_swiglu_amax_bf16_cpu(gu.cpu())

    assert out_gpu.shape == (rows, h) and out_gpu.dtype == torch.bfloat16
    assert amax_gpu.shape == (rows,) and amax_gpu.dtype == torch.float32
    assert torch.isfinite(out_gpu).all() and torch.isfinite(amax_gpu).all()
    assert (out_gpu[0] == 0).all() and float(amax_gpu[0].item()) == 0.0

    # Strict IEEE expf -> rel_err == 0.0 (exact BF16 parity; allow at most 1 ULP on rare ties)
    rel_err = float((out_gpu.cpu().to(torch.float32) - out_ref.to(torch.float32)).norm().item() / max(out_ref.to(torch.float32).norm().item(), 1e-8))
    assert rel_err == 0.0 or rel_err < 1e-4, f"H={h}: rel_err={rel_err}"
    assert torch.allclose(amax_gpu.cpu(), amax_ref, rtol=1e-5, atol=1e-6), f"H={h}: amax mismatch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_swiglu_amax_bf16_5x_determinism_3d_and_cuda_graph():
    dev = torch.device("cuda:0")
    torch.manual_seed(5900)
    # 3D MoE tensor [E=8, M=16, 2*H=1024] + large H=4096 [8, 8192]
    for shape in ((8, 16, 1024), (16, 8192)):
        gu = torch.randn(shape, device=dev, dtype=torch.float32).to(torch.bfloat16)
        h = shape[-1] // 2
        lead = shape[:-1]
        out = torch.empty((*lead, h), device=dev, dtype=torch.bfloat16)
        amax = torch.empty(lead, device=dev, dtype=torch.float32)

        y0, a0 = fused_swiglu_amax_bf16_cuda(gu, out=out, row_amax=amax)
        y0, a0 = y0.clone(), a0.clone()
        for _ in range(5):
            yi, ai = fused_swiglu_amax_bf16_cuda(gu, out=out, row_amax=amax)
            assert torch.equal(y0, yi)
            assert torch.equal(a0, ai)

        # CUDA-Graph capture & replay
        out.zero_()
        amax.zero_()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fused_swiglu_amax_bf16_cuda(gu, out=out, row_amax=amax)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, y0)
        assert torch.equal(amax, a0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("h", [512, 520, 514])
def test_swiglu_preserves_nan_and_neg_inf_in_bf16_and_row_amax(h: int):
    """Regression test for A1-12: NaN and -Inf gates must propagate NaN into both BF16 output and row_amax."""
    dev = torch.device("cuda:0")
    gu = torch.ones((2, 2 * h), device=dev, dtype=torch.bfloat16)
    gu[0, 3] = float("nan")
    gu[1, 7] = float("-inf")

    out_gpu, amax_gpu = fused_swiglu_amax_bf16_cuda(gu)
    out_cpu, amax_cpu = fused_swiglu_amax_bf16_cpu(gu.cpu())

    assert torch.isnan(out_gpu[0, 3]) and torch.isnan(out_cpu[0, 3])
    assert torch.isnan(out_gpu[1, 7]) and torch.isnan(out_cpu[1, 7])
    assert torch.isnan(amax_gpu[0]) and torch.isnan(amax_cpu[0])
    assert torch.isnan(amax_gpu[1]) and torch.isnan(amax_cpu[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("h", [512, 520, 14])
def test_swiglu_two_byte_offset_bf16_views_alignment_safe(h: int):
    """Regression test for A1-14: 2-byte offset BF16 views must execute safely via scalar fallback."""
    dev = torch.device("cuda:0")
    torch.manual_seed(41314 + h)
    gu_buf = torch.randn((2 * (2 * h) + 2,), device=dev, dtype=torch.bfloat16)
    gu_off = gu_buf[1 : 1 + 2 * (2 * h)].view(2, 2 * h)
    assert gu_off.is_contiguous() and gu_off.storage_offset() == 1

    out_buf = torch.empty((2 * h + 2,), device=dev, dtype=torch.bfloat16)
    out_off = out_buf[1 : 1 + 2 * h].view(2, h)
    assert out_off.is_contiguous() and out_off.storage_offset() == 1

    out_gpu, amax_gpu = fused_swiglu_amax_bf16_cuda(gu_off, out=out_off)
    out_cpu, amax_cpu = fused_swiglu_amax_bf16_cpu(gu_off.cpu())
    assert out_gpu is out_off
    assert torch.allclose(out_gpu.cpu().float(), out_cpu.float(), rtol=1e-3, atol=1e-3)
    assert torch.allclose(amax_gpu.cpu(), amax_cpu, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("impl", ["warp_split", "coop_tk64", "coop_tk32", "auto"])
@pytest.mark.parametrize("n_splits", [1, 2, 4])
def test_gqa_extreme_negative_finite_scores_return_ones(impl: str, n_splits: int):
    """Regression test for A1-13: Q=1e16, K=-1e16, V=1 (BF16) must return 1.0, not 0.0."""
    dev = torch.device("cuda:0")
    m, s, h_q, h_kv, d = 3, 3, 8, 2, 256
    q = torch.full((m, h_q, d), 1e16, device=dev, dtype=torch.bfloat16)
    k = torch.full((h_kv, s, d), -1e16, device=dev, dtype=torch.bfloat16)
    v = torch.ones((h_kv, s, d), device=dev, dtype=torch.bfloat16)

    out_gpu = qsa_gqa_d256_split_cuda(q, k, v, n_splits=n_splits, causal=True, impl=impl)
    out_cpu = qsa_gqa_d256_split_cpu(q.cpu(), k.cpu(), v.cpu(), n_splits=n_splits, causal=True, impl=impl)
    assert torch.allclose(out_gpu.cpu().float(), torch.ones_like(out_gpu.cpu().float()), atol=1e-3)
    assert torch.allclose(out_cpu.float(), torch.ones_like(out_cpu.float()), atol=1e-3)


def test_longctx_cpu_fallback_signature_and_buffer_parity():
    """Regression test for A1-17: CPU fallback accepts impl/n_splits/out/row_amax via registry."""
    from comfy_kitchen.registry import registry

    torch.manual_seed(41317)
    q = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    k = torch.randn(2, 16, 256, dtype=torch.bfloat16)
    v = torch.randn(2, 16, 256, dtype=torch.bfloat16)
    out_gqa = torch.full((2, 8, 256), float("nan"), dtype=torch.bfloat16)

    gqa_impl = registry.get_implementation("qsa_gqa_d256_split", kwargs={"q": q, "k_cache": k, "v_cache": v})
    y_ref = gqa_impl(q, k, v, impl="warp_split", n_splits=2, causal=True)
    y_out = gqa_impl(q, k, v, impl="coop_tk64", out=out_gqa, causal=True)
    assert y_out is out_gqa
    assert torch.equal(out_gqa, y_ref)

    gu = torch.randn(3, 64, dtype=torch.bfloat16)
    out_sw = torch.empty((3, 32), dtype=torch.bfloat16)
    amax_sw = torch.empty((3,), dtype=torch.float32)
    sw_impl = registry.get_implementation("fused_swiglu_amax_bf16", kwargs={"gu": gu})
    o_res, a_res = sw_impl(gu, out=out_sw, row_amax=amax_sw)
    assert o_res is out_sw and a_res is amax_sw
