# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for universal sm_75..sm_120 W8A8-DP4A Dense/lm_head kernels & 1-ms HMMA-vs-HFMA2 sub-SKU probe."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time

import pytest
import torch

from comfy_kitchen.backends.nvrtc.dp4a_dense_kernels import (
    DP4A_DENSE_SRC,
    SM75_PROBE_SRC,
    _get_dp4a_dense_runtime,
    _get_probe_runtime,
    detect_sm75_subarch,
    probe_hmma_vs_hfma2,
    quant_act_per_token_i8_cpu,
    quant_act_per_token_i8_cuda,
    quantize_weights_per_channel_i8,
    w8a8_dp4a_dense_cpu,
    w8a8_dp4a_dense_cuda,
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
def test_zero_spills_and_static_ptx_audit():
    for src in (DP4A_DENSE_SRC, SM75_PROBE_SRC):
        sa = static_audit_nvrtc_source(src)
        assert sa["header_free"], f"Header found in source: {sa}"
        assert sa["clean"], f"Static audit failed: {sa}"

    dev = torch.device("cuda:0")
    rt_dense = _get_dp4a_dense_runtime(dev)
    rt_probe = _get_probe_runtime(dev)
    for name, rt in (("dp4a_dense", rt_dense), ("sm75_probe", rt_probe)):
        st = rt.audit_stats()
        assert st["header_free"], f"{name}: not header-free"
        assert st["max_spill_bytes"] == 0, f"{name}: spills={st['max_spill_bytes']}"
        assert st["f2i_f16_count"] == 0, f"{name}: f2i_f16={st['f2i_f16_count']}"
        assert st["ptx_f2i_u8_count"] == 0, f"{name}: f2i_u8={st['ptx_f2i_u8_count']}"
        assert st["ptx_pdl_count"] == 0, f"{name}: pdl={st['ptx_pdl_count']}"
        assert st["ptx_rsqrt_approx_count"] == 0, f"{name}: rsqrt={st['ptx_rsqrt_approx_count']}"
        assert st["ptx_tanh_approx_count"] == 0, f"{name}: tanh={st['ptx_tanh_approx_count']}"


def test_cross_arch_ptxas_zero_spills_sm75_to_sm120():
    ok, _ = probe_nvrtc_available()
    ptxas = _find_ptxas()
    if not ok or ptxas is None:
        pytest.skip("NVRTC or ptxas not available for offline cross-arch spill audit")
    tested_arches: list[int] = []
    for arch_num in (75, 80, 86, 89, 120):
        for tag, src in (("dp4a_dense", DP4A_DENSE_SRC), ("sm75_probe", SM75_PROBE_SRC)):
            try:
                ptx_text, _ = nvrtc_compile_to_ptx(src, f"{tag}.cu", f"compute_{arch_num}")
            except Exception as exc:
                if arch_num == 120 and "invalid value for --gpu-architecture" in str(exc):
                    break  # Older CUDA toolkit (<12.8) lacks compute_120
                raise
            with tempfile.TemporaryDirectory() as td:
                ptx_p = os.path.join(td, f"{tag}_{arch_num}.ptx")
                cubin_p = os.path.join(td, f"{tag}_{arch_num}.cubin")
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
                assert cp.returncode == 0, f"ptxas failed for {tag} sm_{arch_num}:\n{cp.stderr}\n{cp.stdout}"
                log = (cp.stdout or "") + "\n" + (cp.stderr or "")
                spills = parse_max_spill_bytes(log)
                assert spills == 0, f"{tag} sm_{arch_num} spilled {spills} B:\n{log}"
                assert re.search(r"0 bytes stack frame", log), f"Unexpected ptxas log:\n{log}"
        else:
            tested_arches.append(arch_num)
    assert {75, 80, 86, 89}.issubset(set(tested_arches))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_detect_sm75_subarch_and_probe_cached():
    dev = torch.device("cuda:0")
    major, minor = torch.cuda.get_device_capability(dev)
    props = torch.cuda.get_device_properties(dev)

    sub1 = detect_sm75_subarch(dev)
    t0 = time.perf_counter()
    sub2 = detect_sm75_subarch(dev)
    cached_ms = (time.perf_counter() - t0) * 1000.0
    assert sub1 == sub2
    assert cached_ms < 1.0, f"Cached detect_sm75_subarch took {cached_ms:.3f} ms"

    info = probe_hmma_vs_hfma2(dev)
    assert info["probe_max_spill_bytes"] == 0
    assert info["hmma_tflops"] > 0.0
    assert info["hfma2_tflops"] > 0.0
    assert info["probe_ms"] < 25.0, f"Microprobe took too long: {info['probe_ms']} ms"

    if (major, minor) == (7, 5):
        assert sub1 in ("sm_75_tc", "sm_75_notc")
        if "1660" in props.name or "1650" in props.name or "1630" in props.name:
            assert sub1 == "sm_75_notc", f"Expected TU116/117 sm_75_notc on {props.name}, got {info}"
            assert info["ratio_hmma_over_hfma2"] < 0.5
    else:
        assert sub1 == f"sm_{major}{minor}"
        if major >= 8:
            assert info["has_tensor_cores"] is True
            assert info["ratio_hmma_over_hfma2"] > 0.4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_quant_act_per_token_i8_exact_parity_and_edges(dtype: torch.dtype):
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    x = torch.randn(10, 512, device=dev, dtype=torch.float32)
    x[0, :] = 0.0
    x[1, 17] = 180.0
    x[2, 33] = -180.0
    x[3, :] = 1e-4
    x_in = x.to(dtype)

    q_gpu, s_gpu = quant_act_per_token_i8_cuda(x_in)
    q_cpu, s_cpu = quant_act_per_token_i8_cpu(x_in.cpu())

    assert torch.isfinite(s_gpu).all()
    assert float(s_gpu[0].item()) == 0.0 and (q_gpu[0] == 0).all()
    assert torch.allclose(s_gpu.cpu(), s_cpu, rtol=1e-4, atol=1e-6)
    diff = (q_gpu.cpu().view(torch.int8).to(torch.int32) - q_cpu.view(torch.int8).to(torch.int32)).abs().max().item()
    assert int(diff) <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 2, 4, 7, 8, 9, 13, 16, 24])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_bias", [False, True])
def test_dp4a_dense_tm8_and_tm16_exact_parity(m: int, dtype: torch.dtype, use_bias: bool):
    dev = torch.device("cuda:0")
    n, k = 131, 512  # non-multiple-of-4 N to exercise boundary guard
    torch.manual_seed(500 + m * 19 + (1 if use_bias else 0))
    x = torch.randn(m, k, device=dev, dtype=torch.float32).to(dtype)
    w_f32 = torch.randn(n, k, device=dev, dtype=torch.float32) * 0.1
    w_i8, w_sc = quantize_weights_per_channel_i8(w_f32)
    bias = torch.randn(n, device=dev, dtype=torch.float32) * 0.05 if use_bias else None

    x_i8, x_sc = quant_act_per_token_i8_cuda(x)
    y_tm8 = w8a8_dp4a_dense_cuda(x, w_i8, w_sc, bias, x_i8x4=x_i8, x_sc=x_sc, out_dtype=dtype, tile_m=8)
    y_tm16 = w8a8_dp4a_dense_cuda(x, w_i8, w_sc, bias, x_i8x4=x_i8, x_sc=x_sc, out_dtype=dtype, tile_m=16)
    y_auto = w8a8_dp4a_dense_cuda(x, w_i8, w_sc, bias, x_i8x4=x_i8, x_sc=x_sc, out_dtype=dtype, tile_m="auto")
    y_ref = w8a8_dp4a_dense_cpu(x.cpu(), w_i8.cpu(), w_sc.cpu(), bias.cpu() if bias is not None else None,
                                x_i8x4=x_i8.cpu(), x_sc=x_sc.cpu(), out_dtype=torch.float32)

    # tm8 and tm16 accumulate identical integer dot products -> bitwise identical!
    assert torch.equal(y_tm8, y_tm16), f"tm8 vs tm16 bitwise mismatch at M={m}, dtype={dtype}"
    assert torch.equal(y_auto, y_tm8)
    assert torch.isfinite(y_tm8).all()

    err = (y_tm8.cpu().to(torch.float32) - y_ref).abs()
    rel_l2 = float(err.norm().item() / max(y_ref.norm().item(), 1e-8))
    if dtype == torch.float32:
        assert float(err.max().item()) < 1e-5
        assert rel_l2 < 1e-6
    elif dtype == torch.float16:
        assert rel_l2 < 1e-3
    else:
        assert rel_l2 < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dp4a_dense_50x_bitwise_determinism_and_adversarial():
    dev = torch.device("cuda:0")
    m, n, k = 16, 1024, 2048
    torch.manual_seed(777)
    x = torch.randn(m, k, device=dev, dtype=torch.float16)
    x[0, :] = 0.0
    x[1, 17] = 250.0
    x[2, 513] = -250.0
    w_i8, w_sc = quantize_weights_per_channel_i8(torch.randn(n, k, device=dev, dtype=torch.float32) * 0.05)

    y0 = w8a8_dp4a_dense_cuda(x, w_i8, w_sc, tile_m=16)
    assert torch.isfinite(y0).all()
    assert (y0[0] == 0.0).all()
    for _ in range(50):
        yi = w8a8_dp4a_dense_cuda(x, w_i8, w_sc, tile_m=16)
        assert torch.equal(y0, yi), "Bitwise non-determinism detected in ck_w8a8_dp4a_dense_tm16!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m,tile_m", [(8, 8), (16, 16)])
def test_dp4a_dense_cuda_graph_capture_safe(m: int, tile_m: int):
    dev = torch.device("cuda:0")
    n, k = 2048, 2048
    torch.manual_seed(900 + m)
    x = torch.randn(m, k, device=dev, dtype=torch.float16)
    w_i8, w_sc = quantize_weights_per_channel_i8(torch.randn(n, k, device=dev, dtype=torch.float32) * 0.05)

    x_i8 = torch.empty((m, k // 4), device=dev, dtype=torch.int32)
    x_sc = torch.empty((m,), device=dev, dtype=torch.float32)
    out = torch.empty((m, n), device=dev, dtype=torch.float16)

    # Eager reference (also warms NVRTC compile before capture)
    quant_act_per_token_i8_cuda(x, out_i8x4=x_i8, out_sc=x_sc)
    y_eager = w8a8_dp4a_dense_cuda(x, w_i8, w_sc, x_i8x4=x_i8, x_sc=x_sc, out=out, tile_m=tile_m).clone()
    torch.cuda.synchronize()

    out.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        quant_act_per_token_i8_cuda(x, out_i8x4=x_i8, out_sc=x_sc)
        w8a8_dp4a_dense_cuda(x, w_i8, w_sc, x_i8x4=x_i8, x_sc=x_sc, out=out, tile_m=tile_m)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, y_eager), "CUDA Graph replay diverged from eager output!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dp4a_lmhead_shape_smoke():
    dev = torch.device("cuda:0")
    m, n, k = 8, 65536, 2048  # 134 MB INT8 weights: fits comfortably on 6 GB GTX 1660 SUPER
    torch.manual_seed(1234)
    x = torch.randn(m, k, device=dev, dtype=torch.float16)
    w_i8 = torch.randint(-127, 127, (n, k), device=dev, dtype=torch.int8)
    w_sc = (torch.rand(n, device=dev, dtype=torch.float32) * 0.01 + 0.001).contiguous()
    y = w8a8_dp4a_dense_cuda(x, w_i8, w_sc, out_dtype=torch.float16)
    assert y.shape == (m, n)
    assert torch.isfinite(y).all()
    # Spot-check first 64 rows against exact CPU ref
    x_i8, x_sc = quant_act_per_token_i8_cuda(x)
    y_ref_64 = w8a8_dp4a_dense_cpu(x.cpu(), w_i8[:64].cpu(), w_sc[:64].cpu(),
                                   x_i8x4=x_i8.cpu(), x_sc=x_sc.cpu(), out_dtype=torch.float32)
    rel = float((y[:, :64].cpu().to(torch.float32) - y_ref_64).norm().item() / max(y_ref_64.norm().item(), 1e-8))
    assert rel < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 3, 7, 8, 13, 16, 17])
@pytest.mark.parametrize("n,k", [(2050, 2064), (131, 16), (513, 512), (257, 768)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_unified_dp4a_odd_shapes_tail_guard_and_nan_poison(m: int, n: int, k: int, dtype: torch.dtype):
    """Adversarial test: odd M/N/K (n_u4 % 64 != 0 K-tail guard), 100x outliers, zero rows, NaN-poisoned out."""
    dev = torch.device("cuda:0")
    torch.manual_seed(4200 + m * 37 + n + k)
    x = torch.randn(m, k, device=dev, dtype=torch.float32)
    x[0, :] = 0.0                         # all-zero token row
    x[-1, k - 1] = 100.0                  # 100x outlier in the final K tail column!
    x_in = x.to(dtype)

    w_f32 = torch.randn(n, k, device=dev, dtype=torch.float32) * 0.05
    w_f32[0, :] = 0.0                     # all-zero weight row
    w_f32[n - 1, k - 1] = 5.0             # 100x outlier in final (N-1, K-1) corner!
    w_i8, w_sc = quantize_weights_per_channel_i8(w_f32)
    bias = torch.randn(n, device=dev, dtype=torch.float32) * 0.02

    x_i8, x_sc = quant_act_per_token_i8_cuda(x_in)
    out_poison = torch.full((m, n), float("nan"), device=dev, dtype=dtype)
    y_uni = w8a8_dp4a_dense_cuda(
        x_in, w_i8, w_sc, bias, x_i8x4=x_i8, x_sc=x_sc, out=out_poison, out_dtype=dtype, tile_m="unified"
    )
    y_auto = w8a8_dp4a_dense_cuda(
        x_in, w_i8, w_sc, bias, x_i8x4=x_i8, x_sc=x_sc, out_dtype=dtype, tile_m="auto"
    )
    y_tm8 = w8a8_dp4a_dense_cuda(
        x_in, w_i8, w_sc, bias, x_i8x4=x_i8, x_sc=x_sc, out_dtype=dtype, tile_m=8
    )
    assert torch.isfinite(y_uni).all(), f"NaN/Inf in unified DP4A for M={m}, N={n}, K={k}"
    assert torch.equal(y_uni, y_tm8), f"unified DP4A vs tm8 bitwise mismatch at M={m}, N={n}, K={k}!"
    assert torch.equal(y_auto, y_tm8), f"auto DP4A vs tm8 bitwise mismatch at M={m}, N={n}, K={k}!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [1, 8, 16, 17])
def test_unified_dp4a_50x_bitwise_determinism_and_cuda_graph(m: int):
    """50/50 bitwise determinism + CUDA Graph capture/replay for unified W8A8-DP4A kernel."""
    dev = torch.device("cuda:0")
    n, k = 2050, 2064
    torch.manual_seed(6600 + m)
    x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
    x[0, :] = 0.0
    x[-1, -1] = 100.0
    w_i8, w_sc = quantize_weights_per_channel_i8(torch.randn(n, k, device=dev, dtype=torch.float32) * 0.05)

    x_i8 = torch.empty((m, k // 4), device=dev, dtype=torch.int32)
    x_sc = torch.empty((m,), device=dev, dtype=torch.float32)
    out = torch.full((m, n), float("nan"), device=dev, dtype=torch.bfloat16)

    quant_act_per_token_i8_cuda(x, out_i8x4=x_i8, out_sc=x_sc)
    y0 = w8a8_dp4a_dense_cuda(x, w_i8, w_sc, x_i8x4=x_i8, x_sc=x_sc, out=out, tile_m="auto").clone()
    assert torch.isfinite(y0).all()
    for _ in range(50):
        yi = w8a8_dp4a_dense_cuda(x, w_i8, w_sc, x_i8x4=x_i8, x_sc=x_sc, out=out, tile_m="auto")
        assert torch.equal(y0, yi), f"Non-deterministic unified DP4A output at M={m}!"

    out.fill_(float("nan"))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        quant_act_per_token_i8_cuda(x, out_i8x4=x_i8, out_sc=x_sc)
        w8a8_dp4a_dense_cuda(x, w_i8, w_sc, x_i8x4=x_i8, x_sc=x_sc, out=out, tile_m="auto")
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, y0), f"CUDA Graph unified DP4A replay diverged at M={m}!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dp4a_byte_offset_int8_weight_view():
    """Regression test: contiguous INT8 view at byte offset 1 must realign before int32 view."""
    dev = torch.device("cuda:0")
    buf = torch.arange(32, dtype=torch.int8, device=dev)
    w_offset = buf[1:17].view(1, 16)
    assert w_offset.is_contiguous() and w_offset.storage_offset() == 1
    w_sc = torch.ones((1,), dtype=torch.float32, device=dev)
    x = torch.linspace(-1.0, 1.0, 16, device=dev, dtype=torch.float32).unsqueeze(0)

    y_gpu = w8a8_dp4a_dense_cuda(x, w_offset, w_sc)
    y_cpu = w8a8_dp4a_dense_cpu(x.cpu(), w_offset.cpu(), w_sc.cpu())
    assert torch.allclose(y_gpu.cpu(), y_cpu, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tile_m", ["unified", 8, 16, "auto"])
def test_dp4a_wide_dot_k140000_no_int32_overflow(tile_m):
    """Regression test: K=140000 with 127*127*K=2,258,060,000 must not overflow int32."""
    dev = torch.device("cuda:0")
    k = 140_000
    x_i8 = torch.full((1, k), 127, dtype=torch.int8, device=dev).view(torch.int32)
    x_sc = torch.ones((1,), dtype=torch.float32, device=dev)
    w_i8 = torch.full((1, k), 127, dtype=torch.int8, device=dev)
    w_sc = torch.ones((1,), dtype=torch.float32, device=dev)
    x_dummy = torch.empty((1, k), dtype=torch.float32, device=dev)

    y_gpu = w8a8_dp4a_dense_cuda(
        x_dummy, w_i8, w_sc, x_i8x4=x_i8, x_sc=x_sc, out_dtype=torch.float32, tile_m=tile_m
    )
    y_cpu = w8a8_dp4a_dense_cpu(
        x_dummy.cpu(), w_i8.cpu(), w_sc.cpu(), x_i8x4=x_i8.cpu(), x_sc=x_sc.cpu(), out_dtype=torch.float32, tile_m=tile_m
    )
    expected = float(127 * 127 * k)
    assert float(y_gpu.item()) > 0.0
    assert torch.allclose(y_gpu.cpu(), y_cpu, rtol=1e-6, atol=0.0)
    assert abs(float(y_gpu.item()) - expected) / expected < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dp4a_tiny_zero_and_nonfinite_quantization_cpu_gpu_parity():
    """Regression test: tiny rows must not turn zeros into +127; NaN/Inf policy must match CPU/GPU."""
    dev = torch.device("cuda:0")
    x = torch.zeros((4, 16), dtype=torch.float32)
    # Row 0: tiny row with amax = 1e-39 (127 / amax overflows FP32!)
    x[0, 0] = 0.0
    x[0, 1] = 0.5e-39
    x[0, 2] = 0.0
    x[0, 3] = 1.0e-39
    # Row 1: exact zero row
    # Row 2: one NaN + fifteen ones
    x[2, :] = 1.0
    x[2, 0] = float("nan")
    # Row 3: +/-Inf + finite values
    x[3, 0] = float("inf")
    x[3, 1] = float("-inf")
    x[3, 2] = 1.0

    q_gpu, s_gpu = quant_act_per_token_i8_cuda(x.to(dev))
    q_cpu, s_cpu = quant_act_per_token_i8_cpu(x)
    b_gpu = q_gpu.cpu().view(torch.int8)
    b_cpu = q_cpu.view(torch.int8)

    # Row 0: zeros stay 0, 1e-39 -> 127, 0.5e-39 -> 64
    assert b_gpu[0, 0].item() == 0 and b_gpu[0, 2].item() == 0
    assert b_gpu[0, 3].item() == 127 and b_gpu[0, 1].item() == 64
    assert torch.equal(b_gpu[0], b_cpu[0])
    assert torch.allclose(s_gpu[0].cpu(), s_cpu[0], rtol=1e-5, atol=0.0)

    # Row 1: exact zero
    assert (b_gpu[1] == 0).all() and (b_cpu[1] == 0).all()
    assert s_gpu[1].item() == 0.0 and s_cpu[1].item() == 0.0

    # Row 2: NaN scale consistently on both CPU and GPU, codes zeroed
    assert torch.isnan(s_gpu[2].cpu()) and torch.isnan(s_cpu[2])
    assert torch.equal(b_gpu[2], b_cpu[2]) and (b_gpu[2] == 0).all()

    # Row 3: +Inf scale consistently on both CPU and GPU, codes [+127, -127, 0, ...]
    assert torch.isinf(s_gpu[3].cpu()) and s_gpu[3].item() > 0
    assert torch.isinf(s_cpu[3]) and s_cpu[3].item() > 0
    assert torch.equal(b_gpu[3], b_cpu[3])
    assert b_gpu[3, 0].item() == 127 and b_gpu[3, 1].item() == -127 and b_gpu[3, 2].item() == 0


def test_dp4a_cpu_fallback_signature_and_out_buffer_parity():
    """Regression test: CPU fallback accepts tile_m and honors out buffer via registry."""
    from comfy_kitchen.registry import registry

    torch.manual_seed(41217)
    x = torch.randn(3, 32, dtype=torch.float32)
    w_i8, w_sc = quantize_weights_per_channel_i8(torch.randn(5, 32, dtype=torch.float32))
    out_buf = torch.full((3, 5), float("nan"), dtype=torch.float32)

    impl = registry.get_implementation(
        "w8a8_dp4a_dense",
        kwargs={"x": x, "w_i8": w_i8, "w_sc": w_sc},
    )
    y_ref = impl(x, w_i8, w_sc, tile_m="unified")
    y_out = impl(x, w_i8, w_sc, out=out_buf, tile_m=16)
    assert y_out is out_buf
    assert torch.equal(out_buf, y_ref)


def test_dp4a_safe_k_cap_prevents_worst_case_per_lane_overflow():
    """Safe DP4A K cap must keep ceil(K / 512) * 16 * 128^2 strictly below INT32_MAX."""
    from comfy_kitchen.backends.nvrtc.dp4a_dense_kernels import _MAX_SAFE_DP4A_K

    assert _MAX_SAFE_DP4A_K == 4_193_792
    max_per_lane_groups = (_MAX_SAFE_DP4A_K + 511) // 512
    assert max_per_lane_groups * 16 * 128 * 128 <= (1 << 31) - 1
    # K = 4,194,240 would give lanes 0..27 8192 groups -> 2^31 overflow; must be rejected.
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        w_view = torch.zeros((1, 1), dtype=torch.int8, device=dev).expand(1, 4_194_240)
        x_view = torch.zeros((1, 1), dtype=torch.float32, device=dev).expand(1, 4_194_240)
        w_sc = torch.ones((1,), dtype=torch.float32, device=dev)
        with pytest.raises(ValueError, match="exceeds safe int32"):
            w8a8_dp4a_dense_cuda(x_view, w_view, w_sc)
