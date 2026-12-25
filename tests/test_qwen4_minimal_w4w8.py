# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the minimal W4/W8 Qwen4 NVRTC core ops.

Covers:
  - Single-tier grouped NVFP4-E2M1 MoE (``nvfp4_moe_grouped_dp4a_ws``,
    ``quant_act_k128_i8``, ``swiglu_quant_k128_grouped_i8``,
    ``allocate_nvfp4_moe_workspace``, ComfyUI NVFP4 layout round-trip)
  - Group-32 W8A8-DP4A dense & lm_head (``quant_act_g32_i8``,
    ``w8a8_g32_dp4a_dense``, ``w8a8_g32_dp4a_dense_prequant``)
  - Exact FP32 Qwen4 GDN decode & conv1d step (``qwen4_gdn_decode_f32``,
    ``qwen4_gdn_conv1d_step_bf16``)
  - Device-resident 256-expert top-8 routing (``device_route_compact_256``)
  - Static NVRTC source audit, cross-arch 0-spill PTX audit, live
    ``CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`` check, and CUDA Graph safety.
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as fn

from comfy_kitchen.backends.nvrtc.device_routing_kernels import (
    DEVICE_ROUTING_KERNELS,
    DEVICE_ROUTING_SRC,
    _get_device_routing_runtime,
    device_route_compact_256_cpu,
    device_route_compact_256_cuda,
)
from comfy_kitchen.backends.nvrtc.nvfp4_moe_kernels import (
    NVFP4_MOE_KERNEL_NAMES,
    NVFP4_MOE_NVRTC_SRC,
    _get_nvfp4_moe_runtime,
    allocate_nvfp4_moe_workspace,
    convert_comfy_nvfp4_to_linear,
    convert_linear_to_comfy_nvfp4,
    nvfp4_moe_grouped_dp4a_ws_cpu,
    nvfp4_moe_grouped_dp4a_ws_cuda,
    quant_act_k128_i8_cpu,
    quant_act_k128_i8_cuda,
    swiglu_quant_k128_grouped_i8_cpu,
    swiglu_quant_k128_grouped_i8_cuda,
)
from comfy_kitchen.backends.nvrtc.qwen4_gdn_kernels import (
    QWEN4_GDN_KERNELS,
    QWEN4_GDN_NVRTC_SRC,
    _get_qwen4_gdn_runtime,
    qwen4_gdn_conv1d_step_bf16_cpu,
    qwen4_gdn_conv1d_step_bf16_cuda,
    qwen4_gdn_decode_f32_cpu,
    qwen4_gdn_decode_f32_cuda,
)
from comfy_kitchen.backends.nvrtc.runtime import (
    nvrtc_compile_to_ptx,
    parse_max_spill_bytes,
    probe_nvrtc_available,
    static_audit_nvrtc_source,
)
from comfy_kitchen.backends.nvrtc.w8a8_g32_dense_kernels import (
    W8A8_G32_DENSE_KERNELS,
    W8A8_G32_DENSE_SRC,
    _get_w8a8_g32_dense_runtime,
    quant_act_g32_i8_cpu,
    quant_act_g32_i8_cuda,
    quantize_weights_g32_i8,
    w8a8_g32_dp4a_dense_cpu,
    w8a8_g32_dp4a_dense_cuda,
    w8a8_g32_dp4a_dense_prequant_cpu,
    w8a8_g32_dp4a_dense_prequant_cuda,
)
from comfy_kitchen.registry import registry

_HAS_CUDA_NVRTC = torch.cuda.is_available() and probe_nvrtc_available()[0]
_SKIP_NO_CUDA = pytest.mark.skipif(not _HAS_CUDA_NVRTC, reason="CUDA + NVRTC required")


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-12))


def _make_nvfp4_weights(
    num_experts: int,
    n: int,
    k: int,
    *,
    seed: int = 123,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w4_q = torch.randint(0, 256, (num_experts, n, k // 2), generator=g, dtype=torch.uint8)
    # Finite positive FP8 E4M3FN block scales
    raw_bs = torch.rand((num_experts, n, k // 16), generator=g, dtype=torch.float32) * 1.5 + 0.25
    w4_bs = raw_bs.to(torch.float8_e4m3fn)
    w4_gs = (torch.rand((num_experts,), generator=g, dtype=torch.float32) * 0.4 + 0.1).to(torch.float32)
    return w4_q.to(device), w4_bs.to(device), w4_gs.to(device)


# =============================================================================
# 1. Static Source Audit, Registry, and CPU-Only Import Safety
# =============================================================================


def test_static_source_audit_clean_minimal():
    for src in (NVFP4_MOE_NVRTC_SRC, W8A8_G32_DENSE_SRC, QWEN4_GDN_NVRTC_SRC, DEVICE_ROUTING_SRC):
        st = static_audit_nvrtc_source(src)
        assert st["header_free"], f"Not header-free: {st}"
        assert st["clean"], f"Static audit violations: {st}"


def test_minimal_ops_registered():
    expected = (
        "quant_act_k128_i8",
        "swiglu_quant_k128_grouped_i8",
        "nvfp4_moe_grouped_dp4a_ws",
        "quant_act_g32_i8",
        "w8a8_g32_dp4a_dense",
        "w8a8_g32_dp4a_dense_prequant",
        "qwen4_gdn_decode_f32",
        "qwen4_gdn_conv1d_step_bf16",
        "device_route_compact_256",
    )
    for op in expected:
        assert registry.get_constraints("nvrtc_cpu", op) is not None, f"Missing nvrtc_cpu op {op}"
        if _HAS_CUDA_NVRTC:
            assert registry.get_constraints("nvrtc_cuda", op) is not None, f"Missing nvrtc_cuda op {op}"


def test_cpu_hidden_import_safety_minimal():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "from comfy_kitchen.registry import registry; "
        "from comfy_kitchen.backends.nvrtc import nvfp4_moe_kernels, w8a8_g32_dense_kernels, "
        "qwen4_gdn_kernels, device_routing_kernels; "
        "assert registry.get_constraints('nvrtc_cpu', 'nvfp4_moe_grouped_dp4a_ws') is not None; "
        "assert registry.get_constraints('nvrtc_cpu', 'w8a8_g32_dp4a_dense_prequant') is not None; "
        "assert registry.get_constraints('nvrtc_cpu', 'qwen4_gdn_decode_f32') is not None; "
        "assert registry.get_constraints('nvrtc_cpu', 'device_route_compact_256') is not None; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CPU-hidden import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "OK" in proc.stdout


def test_cpu_references_smoke_minimal():
    g = torch.Generator().manual_seed(7)
    # NVFP4 MoE CPU smoke
    x = torch.randn(4, 256, generator=g, dtype=torch.bfloat16)
    xi, xs = quant_act_k128_i8_cpu(x)
    wq, wbs, wgs = _make_nvfp4_weights(8, 32, 256, seed=8)
    eids = torch.tensor([2, 5, 1, 7], dtype=torch.int32)
    y = nvfp4_moe_grouped_dp4a_ws_cpu(xi, xs, wq, wbs, wgs, eids)
    assert y.shape == (4, 32) and torch.isfinite(y).all()

    gu = torch.randn(4, 512, generator=g, dtype=torch.bfloat16)
    sq_i, sq_s = swiglu_quant_k128_grouped_i8_cpu(gu)
    assert sq_i.shape == (4, 64) and sq_s.shape == (4, 2)

    # G32 dense + prequant CPU smoke
    w = torch.randn(32, 128, generator=g) * 0.05
    w_i8, w_amax, sqnr = quantize_weights_g32_i8(w)
    assert sqnr > 30.0
    x_d = torch.randn(3, 128, generator=g, dtype=torch.bfloat16)
    y_d = w8a8_g32_dp4a_dense_cpu(x_d, w_i8, w_amax)
    xi_d, xs_d = quant_act_g32_i8_cpu(x_d)
    y_dp = w8a8_g32_dp4a_dense_prequant_cpu(xi_d, xs_d, w_i8, w_amax, out_dtype=torch.bfloat16)
    assert y_d.shape == (3, 32) and y_d.dtype == torch.bfloat16
    assert torch.equal(y_d, y_dp)

    # GDN + conv1d step CPU smoke
    bsz, h_k, h_v, d_k, d_v = 1, 2, 4, 16, 16
    conv_dim = h_k * d_k * 2 + h_v * d_v
    proj = torch.randn(bsz, 1, conv_dim, generator=g, dtype=torch.bfloat16) * 0.1
    cs = torch.zeros(bsz, conv_dim, 3, dtype=torch.bfloat16)
    cw = torch.randn(conv_dim, 1, 4, generator=g, dtype=torch.bfloat16) * 0.1
    mixed = qwen4_gdn_conv1d_step_bf16_cpu(proj, cs, cw)
    assert mixed.shape == (bsz, 1, conv_dim)
    q_t, k_t, v_t = mixed.split([h_k * d_k, h_k * d_k, h_v * d_v], dim=-1)
    st = torch.zeros(bsz, h_v, d_k, d_v, dtype=torch.float32)
    out_gdn = qwen4_gdn_decode_f32_cpu(
        q_t.reshape(bsz, 1, h_k, d_k),
        k_t.reshape(bsz, 1, h_k, d_k),
        v_t.reshape(bsz, 1, h_v, d_v),
        torch.full((bsz, 1, h_v), 0.1, dtype=torch.bfloat16),
        torch.full((bsz, 1, h_v), 0.1, dtype=torch.bfloat16),
        torch.full((h_v,), -0.5, dtype=torch.bfloat16),
        torch.full((h_v,), 0.1, dtype=torch.bfloat16),
        st,
    )
    assert out_gdn.shape == (bsz, 1, h_v, d_v) and torch.isfinite(out_gdn).all()

    # Routing CPU smoke (single-tier n_w4=256)
    tv = torch.randn(4, 8, generator=g)
    ti = torch.arange(32, dtype=torch.int32).reshape(4, 8) % 256
    ts = torch.arange(256, dtype=torch.int32)
    tw, eo, eid, gti, tri = device_route_compact_256_cpu(tv, ti, ts, n_w4=256)
    assert tw.shape == (4, 8) and int(eo[-1].item()) == 32
    assert eid.ndim == 1 and gti.shape == (32,) and tri.shape == (4, 8)


def test_nvfp4_comfy_layout_roundtrip():
    wq, wbs, wgs = _make_nvfp4_weights(4, 128, 256, seed=42)
    cq, cbs, cgs = convert_linear_to_comfy_nvfp4(wq, wbs, wgs, hi_first=True, blocked_scales=True)
    rq, rbs, rgs = convert_comfy_nvfp4_to_linear(cq, cbs, cgs, hi_first=True, blocked_scales=True)
    assert torch.equal(rq, wq)
    assert torch.equal(rbs.view(torch.uint8), wbs.view(torch.uint8))
    assert torch.equal(rgs, wgs)


# =============================================================================
# 2. Cross-Arch 0-Spill PTX Audit + Live Local Size Bytes == 0
# =============================================================================


@_SKIP_NO_CUDA
def test_cross_arch_zero_spills_minimal():
    modules = [
        ("nvfp4_moe_grouped_dp4a_ws.cu", NVFP4_MOE_NVRTC_SRC),
        ("w8a8_g32_dense_kernels.cu", W8A8_G32_DENSE_SRC),
        ("qwen4_gdn_kernels.cu", QWEN4_GDN_NVRTC_SRC),
        ("device_routing_kernels.cu", DEVICE_ROUTING_SRC),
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


@_SKIP_NO_CUDA
def test_live_local_size_bytes_zero_minimal():
    dev = torch.device("cuda:0")
    cu_func_attribute_local_size_bytes = 2
    runtimes = [
        ("nvfp4_moe", _get_nvfp4_moe_runtime(dev), NVFP4_MOE_KERNEL_NAMES),
        ("w8a8_g32_dense", _get_w8a8_g32_dense_runtime(dev), W8A8_G32_DENSE_KERNELS),
        ("qwen4_gdn", _get_qwen4_gdn_runtime(dev), QWEN4_GDN_KERNELS),
        ("device_routing", _get_device_routing_runtime(dev), DEVICE_ROUTING_KERNELS),
    ]
    total_funcs = 0
    for mod_name, rt, k_names in runtimes:
        st = rt.audit_stats()
        assert st["header_free"], f"{mod_name}: not header-free"
        assert st["max_spill_bytes"] == 0, f"{mod_name}: JIT spill detected: {st}"
        assert st["f2i_f16_count"] == 0, f"{mod_name}: F2I.*F16 detected: {st}"
        assert st["ptx_pdl_count"] == 0, f"{mod_name}: PDL detected: {st}"
        assert set(rt.kernel_names) == set(k_names)

        fn_get = rt.cu.cuFuncGetAttribute
        fn_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
        fn_get.restype = ctypes.c_int
        with torch.cuda.device(dev):
            for kname, hfunc in rt.funcs.items():
                local_bytes = ctypes.c_int(-1)
                rc = fn_get(ctypes.byref(local_bytes), cu_func_attribute_local_size_bytes, hfunc)
                assert rc == 0, f"cuFuncGetAttribute failed for {mod_name}.{kname}: rc={rc}"
                assert local_bytes.value == 0, f"{mod_name}.{kname} reported LOCAL_SIZE_BYTES={local_bytes.value}"
                total_funcs += 1
    assert total_funcs == sum(len(k_names) for _, _, k_names in runtimes)


# =============================================================================
# 3. Single-Tier Grouped NVFP4-E2M1 MoE Tests (M=1 Decode & M>1 Prefill)
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize("k_dim,n_dim", [(512, 256), (2048, 128), (128, 64)])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_nvfp4_moe_m1_broadcast_and_perslot_parity(k_dim: int, n_dim: int, out_dtype: torch.dtype):
    g = torch.Generator().manual_seed(100 + k_dim + n_dim)
    num_experts = 16
    e_active = 8
    wq, wbs, wgs = _make_nvfp4_weights(num_experts, n_dim, k_dim, seed=200 + k_dim, device="cuda")
    eids = torch.tensor([14, 3, 0, 11, 7, 2, 15, 5], dtype=torch.int32, device="cuda")

    # Mode A: single-token M=1 broadcast (x_i8x4 [1, K//4], out [E_active, N])
    x1 = torch.randn(1, k_dim, generator=g, dtype=torch.bfloat16).cuda()
    xi1, xs1 = quant_act_k128_i8_cuda(x1)
    xi1_cpu, xs1_cpu = quant_act_k128_i8_cpu(x1.cpu())
    assert torch.equal(xi1.cpu(), xi1_cpu)
    assert torch.allclose(xs1.cpu(), xs1_cpu, atol=1e-6, rtol=1e-5)

    out_pre = torch.full((e_active, n_dim), float("nan"), dtype=out_dtype, device="cuda")
    y_cuda = nvfp4_moe_grouped_dp4a_ws_cuda(xi1, xs1, wq, wbs, wgs, eids, out_pre)
    assert y_cuda is out_pre
    y_cpu = nvfp4_moe_grouped_dp4a_ws_cpu(
        xi1.cpu(), xs1.cpu(), wq.cpu(), wbs.cpu(), wgs.cpu(), eids.cpu(), out_dtype=out_dtype
    )
    tol = 2e-2 if out_dtype == torch.bfloat16 else 1e-4
    assert _rel_l2(y_cuda.cpu(), y_cpu) < tol

    # Mode B: 1-to-1 per-slot (x_i8x4 [E_active, K//4], out [E_active, N])
    x8 = torch.randn(e_active, k_dim, generator=g, dtype=torch.bfloat16).cuda()
    xi8, xs8 = quant_act_k128_i8_cuda(x8)
    y8_cuda = nvfp4_moe_grouped_dp4a_ws_cuda(xi8, xs8, wq, wbs, wgs, eids, out_dtype=out_dtype)
    y8_cpu = nvfp4_moe_grouped_dp4a_ws_cpu(
        xi8.cpu(), xs8.cpu(), wq.cpu(), wbs.cpu(), wgs.cpu(), eids.cpu(), out_dtype=out_dtype
    )
    assert _rel_l2(y8_cuda.cpu(), y8_cpu) < tol


@_SKIP_NO_CUDA
@pytest.mark.parametrize("k_dim,n_dim", [(512, 128), (1024, 128)])
@pytest.mark.parametrize("counts", [[0, 1, 2, 3, 5, 7], [1, 0, 4, 2, 0, 9]])
def test_nvfp4_moe_grouped_csr_prefill_parity(k_dim: int, n_dim: int, counts: list[int]):
    g = torch.Generator().manual_seed(300 + k_dim + sum(counts))
    total_rows = sum(counts)
    offs = [0]
    for c in counts:
        offs.append(offs[-1] + c)
    eoff = torch.tensor(offs, dtype=torch.int32, device="cuda")
    eids = torch.tensor([11, 0, 7, 3, 9, 4], dtype=torch.int32, device="cuda")
    wq, wbs, wgs = _make_nvfp4_weights(16, n_dim, k_dim, seed=400 + k_dim, device="cuda")

    x = torch.randn(total_rows, k_dim, generator=g, dtype=torch.bfloat16).cuda()
    xi, xs = quant_act_k128_i8_cuda(x)
    y_cuda = nvfp4_moe_grouped_dp4a_ws_cuda(
        xi, xs, wq, wbs, wgs, eids, expert_offsets=eoff, out_dtype=torch.float32
    )
    y_cpu = nvfp4_moe_grouped_dp4a_ws_cpu(
        xi.cpu(), xs.cpu(), wq.cpu(), wbs.cpu(), wgs.cpu(), eids.cpu(), expert_offsets=eoff.cpu(), out_dtype=torch.float32
    )
    assert _rel_l2(y_cuda.cpu(), y_cpu) < 1e-4


@_SKIP_NO_CUDA
@pytest.mark.parametrize("in_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_nvfp4_swiglu_and_workspace_pipeline(in_dtype: torch.dtype):
    g = torch.Generator().manual_seed(555)
    hidden, inter, num_experts, top_k = 512, 256, 12, 8
    ws = allocate_nvfp4_moe_workspace(16, hidden, inter, device="cuda", out_dtype=torch.bfloat16)
    views = ws.slice_rows(1, top_k)

    x = torch.randn(1, hidden, generator=g, dtype=in_dtype).cuda()
    quant_act_k128_i8_cuda(x, out_i8x4=views["x_i8x4"], out_scale=views["x_scale"])

    gu_q, gu_bs, gu_gs = _make_nvfp4_weights(num_experts, 2 * inter, hidden, seed=601, device="cuda")
    dn_q, dn_bs, dn_gs = _make_nvfp4_weights(num_experts, hidden, inter, seed=602, device="cuda")
    eids = torch.tensor([0, 2, 5, 7, 8, 9, 10, 11], dtype=torch.int32, device="cuda")

    nvfp4_moe_grouped_dp4a_ws_cuda(
        views["x_i8x4"], views["x_scale"], gu_q, gu_bs, gu_gs, eids, views["gate_up_out"]
    )
    swiglu_quant_k128_grouped_i8_cuda(
        views["gate_up_out"], out_i8x4=views["act_i8x4"], out_scale=views["act_scale"]
    )
    out = nvfp4_moe_grouped_dp4a_ws_cuda(
        views["act_i8x4"], views["act_scale"], dn_q, dn_bs, dn_gs, eids, views["down_out"]
    )
    assert out is views["down_out"]

    # Compare full pipeline against CPU reference
    xi_c, xs_c = quant_act_k128_i8_cpu(x.cpu())
    gu_c = nvfp4_moe_grouped_dp4a_ws_cpu(
        xi_c, xs_c, gu_q.cpu(), gu_bs.cpu(), gu_gs.cpu(), eids.cpu(), out_dtype=torch.bfloat16
    )
    ai_c, as_c = swiglu_quant_k128_grouped_i8_cpu(gu_c)
    dn_c = nvfp4_moe_grouped_dp4a_ws_cpu(
        ai_c, as_c, dn_q.cpu(), dn_bs.cpu(), dn_gs.cpu(), eids.cpu(), out_dtype=torch.bfloat16
    )
    assert _rel_l2(out.cpu(), dn_c) < 2e-2


# =============================================================================
# 4. Group-32 W8A8-DP4A Dense & Prequant Tests
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize("m,n,k", [(1, 256, 256), (7, 512, 512), (17, 130, 288)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_w8a8_g32_dp4a_parity_and_prequant(m: int, n: int, k: int, dtype: torch.dtype):
    g = torch.Generator().manual_seed(700 + m * 17 + n + k)
    x = torch.randn(m, k, generator=g, dtype=dtype).cuda()
    w = torch.randn(n, k, generator=g, dtype=torch.float32) * 0.04
    bias = torch.randn(n, generator=g, dtype=torch.float32).cuda() * 0.1
    w_i8, w_amax, _ = quantize_weights_g32_i8(w)
    w_i8_c, w_amax_c = w_i8.cuda(), w_amax.cuda()

    y_cuda = w8a8_g32_dp4a_dense_cuda(x, w_i8_c, w_amax_c, bias=bias, out_dtype=dtype)
    y_cpu = w8a8_g32_dp4a_dense_cpu(x.cpu(), w_i8, w_amax, bias=bias.cpu(), out_dtype=dtype)
    tol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    assert _rel_l2(y_cuda.cpu(), y_cpu) < tol

    # Shared prequant projection must be bitwise identical to w8a8_g32_dp4a_dense_cuda
    xi, xsc = quant_act_g32_i8_cuda(x)
    y_pre = w8a8_g32_dp4a_dense_prequant_cuda(xi, xsc, w_i8_c, w_amax_c, bias=bias, out_dtype=dtype)
    assert torch.equal(y_pre, y_cuda)


@_SKIP_NO_CUDA
@pytest.mark.parametrize("k_dim", [512, 2048, 4096])
def test_w8a8_g32_m1_equals_mb_bitwise_invariance(k_dim: int):
    from comfy_kitchen.backends.nvrtc.w8a8_g32_dense_kernels import (
        w8a8_g32_dp4a_dense_prequant_multi_cuda,
    )

    g = torch.Generator().manual_seed(777 + k_dim)
    x = torch.randn(11, k_dim, generator=g, dtype=torch.bfloat16).cuda()
    w_i8, w_amax, _ = quantize_weights_g32_i8(torch.randn(256, k_dim, generator=g) * 0.05)
    w2_i8, w2_amax, _ = quantize_weights_g32_i8(torch.randn(128, k_dim, generator=g) * 0.05)
    w_i8_c, w_amax_c = w_i8.cuda(), w_amax.cuda()
    w2_i8_c, w2_amax_c = w2_i8.cuda(), w2_amax.cuda()

    y_batch = w8a8_g32_dp4a_dense_cuda(x, w_i8_c, w_amax_c, out_dtype=torch.bfloat16)
    for m_sub in (2, 3, 4, 5):
        y_small = w8a8_g32_dp4a_dense_cuda(x[:m_sub], w_i8_c, w_amax_c, out_dtype=torch.bfloat16)
        assert torch.equal(y_batch[:m_sub], y_small)
        xi_s, xsc_s = quant_act_g32_i8_cuda(x[:m_sub])
        ym0, ym1 = w8a8_g32_dp4a_dense_prequant_multi_cuda(
            xi_s, xsc_s, (w_i8_c, w2_i8_c), (w_amax_c, w2_amax_c), out_dtype=torch.bfloat16
        )
        assert torch.equal(ym0, y_small)
        y2_ref = w8a8_g32_dp4a_dense_cuda(x[:m_sub], w2_i8_c, w2_amax_c, out_dtype=torch.bfloat16)
        assert torch.equal(ym1, y2_ref)
    for row in (0, 5, 10):
        y_single = w8a8_g32_dp4a_dense_cuda(x[row : row + 1], w_i8_c, w_amax_c, out_dtype=torch.bfloat16)
        assert torch.equal(y_batch[row : row + 1], y_single)


@_SKIP_NO_CUDA
def test_w8a8_g32_nan_inf_aliasing_and_rounding():
    x = torch.zeros((3, 64), dtype=torch.float32, device="cuda")
    x[0, 0] = 1.0
    x[0, 1] = 0.5 / 127.0  # exact half -> rounds to even 0
    x[0, 2] = 1.5 / 127.0  # exact 1.5 -> rounds to even 2
    x[1, 5] = float("nan")
    x[2, 7] = float("inf")
    x[2, 8] = float("-inf")
    xi_c, xs_c = quant_act_g32_i8_cuda(x)
    xi_r, xs_r = quant_act_g32_i8_cpu(x.cpu())
    assert torch.equal(xi_c.cpu(), xi_r)
    assert torch.isnan(xs_c[1, 0]) and torch.isnan(xs_r[1, 0])
    assert torch.isinf(xs_c[2, 0]) and torch.isinf(xs_r[2, 0])
    assert torch.allclose(xs_c[0].cpu(), xs_r[0], atol=1e-7)

    # Aliasing guard (contiguous overlapping slice)
    raw_bytes = torch.empty((2 * 64 * 4,), dtype=torch.uint8, device="cuda")
    x_view = raw_bytes.view(torch.float32).reshape(2, 64)
    out_alias = raw_bytes[: 2 * 16 * 4].view(torch.int32).reshape(2, 16)
    with pytest.raises(ValueError, match="alias"):
        quant_act_g32_i8_cuda(x_view, out_i8x4=out_alias)


# =============================================================================
# 5. Qwen4 GDN Decode + Conv1d Step Tests
# =============================================================================


def _eager_qwen4_gdn_step(
    proj: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    *,
    num_key_heads: int,
    num_value_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    eps: float = 1e-6,
    is_first_step: bool = False,
) -> torch.Tensor:
    batch_size = int(proj.shape[0])
    key_dim = num_key_heads * key_head_dim
    value_dim = num_value_heads * value_head_dim
    conv_dim = key_dim * 2 + value_dim
    hist_len = int(conv_w.shape[-1]) - 1

    mixed_qkv = proj.transpose(1, 2)
    if hist_len > 0:
        if not is_first_step:
            conv_in = torch.cat([conv_state.to(mixed_qkv.dtype), mixed_qkv], dim=-1)
        else:
            conv_in = fn.pad(mixed_qkv, (hist_len, 0))
        conv_state.copy_(conv_in[:, :, -hist_len:].to(conv_state.dtype))
    else:
        conv_in = mixed_qkv
    mixed_qkv = fn.silu(
        fn.conv1d(
            conv_in.float(),
            conv_w.float(),
            conv_b.float() if conv_b is not None else None,
            stride=1,
            padding=0,
            groups=conv_dim,
        )
    ).to(proj.dtype)
    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = mixed_qkv.split([key_dim, key_dim, value_dim], dim=-1)

    g_decay = -a_log.float().exp()
    beta = b.float().sigmoid()
    g = g_decay * fn.softplus(a.float() + dt_bias.float())

    query = query.reshape(batch_size, 1, num_key_heads, key_head_dim)
    key = key.reshape(batch_size, 1, num_key_heads, key_head_dim)
    value = value.reshape(batch_size, 1, num_value_heads, value_head_dim)
    if num_value_heads != num_key_heads:
        rep = num_value_heads // num_key_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q_f = query[:, 0].float()
    k_f = key[:, 0].float()
    q_t = q_f * torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + eps) * (1.0 / math.sqrt(float(key_head_dim)))
    k_t = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + eps)
    v_t = value[:, 0].float()
    g_t = g[:, 0].exp()
    beta_t = beta[:, 0]

    st = torch.zeros_like(recurrent_state, dtype=torch.float32) if is_first_step else recurrent_state.float()
    st = st * g_t[..., None, None]
    kv_mem = (st * k_t[..., :, None]).sum(dim=-2)
    delta = (v_t - kv_mem) * beta_t[..., None]
    st = st + k_t[..., :, None] * delta[..., None, :]
    out_t = (st * q_t[..., :, None]).sum(dim=-2)
    recurrent_state.copy_(st.to(recurrent_state.dtype))
    return out_t.unsqueeze(1).to(proj.dtype)


@_SKIP_NO_CUDA
def test_qwen4_gdn_decode_and_conv1d_multistep_parity():
    dev = torch.device("cuda:0")
    torch.manual_seed(8501)
    bsz, h_k, h_v, d_k, d_v, k_sz = 1, 16, 32, 128, 128, 4
    key_dim = h_k * d_k
    val_dim = h_v * d_v
    conv_dim = key_dim * 2 + val_dim

    conv_w = (torch.randn((conv_dim, 1, k_sz), device=dev) * 0.25).to(torch.bfloat16)
    a_log = torch.randn((h_v,), device=dev, dtype=torch.bfloat16) * 0.5 - 1.0
    dt_bias = torch.randn((h_v,), device=dev, dtype=torch.bfloat16) * 0.5

    conv_st_ref = torch.zeros((bsz, conv_dim, k_sz - 1), device=dev, dtype=torch.bfloat16)
    rec_st_ref = torch.zeros((bsz, h_v, d_k, d_v), device=dev, dtype=torch.float32)
    conv_st_gpu = conv_st_ref.clone()
    rec_st_gpu = rec_st_ref.clone()

    checkpoints = {1, 2, 32, 256}
    for step in range(1, 257):
        proj = (torch.randn((bsz, 1, conv_dim), device=dev) * 0.4).to(torch.bfloat16)
        a = (torch.randn((bsz, 1, h_v), device=dev) * 0.5).to(torch.bfloat16)
        b = (torch.randn((bsz, 1, h_v), device=dev) * 0.5).to(torch.bfloat16)

        y_ref = _eager_qwen4_gdn_step(
            proj,
            a,
            b,
            a_log,
            dt_bias,
            conv_w,
            None,
            conv_st_ref,
            rec_st_ref,
            num_key_heads=h_k,
            num_value_heads=h_v,
            key_head_dim=d_k,
            value_head_dim=d_v,
            is_first_step=(step == 1),
        )
        mixed_gpu = qwen4_gdn_conv1d_step_bf16_cuda(proj, conv_st_gpu, conv_w)
        q_g, k_g, v_g = mixed_gpu.split([key_dim, key_dim, val_dim], dim=-1)
        y_gpu = qwen4_gdn_decode_f32_cuda(
            q_g.reshape(bsz, 1, h_k, d_k),
            k_g.reshape(bsz, 1, h_k, d_k),
            v_g.reshape(bsz, 1, h_v, d_v),
            a,
            b,
            a_log,
            dt_bias,
            rec_st_gpu,
            reset_state=(step == 1),
        )
        if step in checkpoints:
            torch.cuda.synchronize()
            assert torch.equal(conv_st_gpu, conv_st_ref), f"Step {step}: conv_state diverged"
            assert float((rec_st_gpu - rec_st_ref).abs().max().item()) < 1e-3
            assert float((y_gpu.float() - y_ref.float()).abs().max().item()) <= 2e-2


# =============================================================================
# 6. Device-Resident 256-Expert Top-8 Routing Tests
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize("m,n_w4", [(1, 256), (16, 256), (64, 256), (128, 256), (96, 160)])
def test_device_route_compact_256_parity(m: int, n_w4: int):
    g = torch.Generator().manual_seed(1100 + m + n_w4)
    tv = torch.randn(m, 8, generator=g, dtype=torch.float32)
    ti = torch.stack([torch.randperm(256, generator=g)[:8] for _ in range(m)], dim=0).to(torch.int32)
    ts = torch.randperm(256, generator=g).to(torch.int32)

    cu = device_route_compact_256_cuda(tv.cuda(), ti.cuda(), ts.cuda(), n_w4=n_w4)
    ref = device_route_compact_256_cpu(tv, ti, ts, n_w4=n_w4)
    assert torch.allclose(cu[0].cpu(), ref[0], atol=1e-6, rtol=1e-5)
    for idx in range(1, 5):
        assert torch.equal(cu[idx].cpu(), ref[idx]), f"Mismatch on output {idx} for M={m}, n_w4={n_w4}"


@_SKIP_NO_CUDA
def test_device_route_compact_256_nan_inf_and_capacity():
    tv = torch.tensor(
        [
            [1.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [float("inf"), 1.0, float("inf"), -2.0, 0.0, 0.0, 0.0, 0.0],
            [float("-inf")] * 8,
        ],
        dtype=torch.float32,
        device="cuda",
    )
    ti = torch.arange(24, dtype=torch.int32, device="cuda").reshape(3, 8)
    ts = torch.arange(256, dtype=torch.int32, device="cuda")
    w_cu, *_ = device_route_compact_256_cuda(tv, ti, ts, n_w4=256)
    assert torch.isnan(w_cu[0]).all()
    assert torch.allclose(w_cu[1].cpu(), torch.tensor([0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert torch.allclose(w_cu[2].cpu(), torch.full((8,), 0.125))

    with pytest.raises(ValueError, match="Insufficient cap_w4"):
        device_route_compact_256_cuda(tv, ti, ts, n_w4=256, cap_w4=4, cap_st=0)


# =============================================================================
# 7. End-to-End CUDA Graph Capture & Changed-Input Replay (All Minimal Ops)
# =============================================================================


@_SKIP_NO_CUDA
def test_minimal_ops_cuda_graph_capture_and_replay():
    g = torch.Generator().manual_seed(2026)
    # 1. NVFP4 MoE workspace + routing + G32 dense + GDN decode + conv1d
    x_moe = torch.randn(1, 512, generator=g, dtype=torch.bfloat16).cuda()
    ws = allocate_nvfp4_moe_workspace(8, 512, 256, device="cuda", out_dtype=torch.bfloat16)
    v = ws.slice_rows(1, 8)
    gu_q, gu_bs, gu_gs = _make_nvfp4_weights(16, 512, 512, seed=21, device="cuda")
    dn_q, dn_bs, dn_gs = _make_nvfp4_weights(16, 512, 256, seed=22, device="cuda")
    eids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32, device="cuda")

    w_i8, w_amax, _ = quantize_weights_g32_i8(torch.randn(128, 512, generator=g) * 0.05)
    w_i8_c, w_amax_c = w_i8.cuda(), w_amax.cuda()
    g32_xi = torch.empty((1, 128), dtype=torch.int32, device="cuda")
    g32_xs = torch.empty((1, 16), dtype=torch.float32, device="cuda")
    g32_out = torch.empty((1, 128), dtype=torch.bfloat16, device="cuda")

    tv = torch.randn(1, 8, generator=g, dtype=torch.float32).cuda()
    ti = torch.tensor([[1, 5, 9, 13, 20, 40, 80, 120]], dtype=torch.int32, device="cuda")
    ts = torch.arange(256, dtype=torch.int32, device="cuda")
    tw = torch.empty((1, 8), dtype=torch.float32, device="cuda")
    eo = torch.empty((9,), dtype=torch.int32, device="cuda")
    eid_r = torch.empty((8,), dtype=torch.int32, device="cuda")
    gti = torch.empty((8,), dtype=torch.int32, device="cuda")
    tri = torch.empty((1, 8), dtype=torch.int32, device="cuda")

    q_g = torch.randn(1, 1, 2, 64, generator=g, dtype=torch.bfloat16).cuda() * 0.2
    k_g = torch.randn(1, 1, 2, 64, generator=g, dtype=torch.bfloat16).cuda() * 0.2
    v_g = torch.randn(1, 1, 4, 64, generator=g, dtype=torch.bfloat16).cuda() * 0.2
    a_g = torch.randn(1, 1, 4, generator=g, dtype=torch.bfloat16).cuda() * 0.3
    b_g = torch.randn(1, 1, 4, generator=g, dtype=torch.bfloat16).cuda() * 0.3
    alog_g = torch.full((4,), -0.5, dtype=torch.bfloat16, device="cuda")
    dt_g = torch.full((4,), 0.1, dtype=torch.bfloat16, device="cuda")
    st_g = torch.zeros((1, 4, 64, 64), dtype=torch.float32, device="cuda")
    gdn_out = torch.empty((1, 1, 4, 64), dtype=torch.bfloat16, device="cuda")

    def _run_all() -> None:
        quant_act_k128_i8_cuda(x_moe, out_i8x4=v["x_i8x4"], out_scale=v["x_scale"])
        nvfp4_moe_grouped_dp4a_ws_cuda(v["x_i8x4"], v["x_scale"], gu_q, gu_bs, gu_gs, eids, v["gate_up_out"])
        swiglu_quant_k128_grouped_i8_cuda(v["gate_up_out"], out_i8x4=v["act_i8x4"], out_scale=v["act_scale"])
        nvfp4_moe_grouped_dp4a_ws_cuda(v["act_i8x4"], v["act_scale"], dn_q, dn_bs, dn_gs, eids, v["down_out"])
        quant_act_g32_i8_cuda(x_moe, out_i8x4=g32_xi, out_sc=g32_xs)
        w8a8_g32_dp4a_dense_prequant_cuda(g32_xi, g32_xs, w_i8_c, w_amax_c, out=g32_out, out_dtype=torch.bfloat16)
        device_route_compact_256_cuda(
            tv, ti, ts, n_w4=256, cap_w4=8, cap_st=0,
            topk_weights=tw, expert_offsets=eo, expert_ids=eid_r, gather_tok_idx=gti, tok_row_idx=tri,
        )
        qwen4_gdn_decode_f32_cuda(q_g, k_g, v_g, a_g, b_g, alog_g, dt_g, st_g, out=gdn_out)

    # Warmup & compile before capture
    _run_all()
    torch.cuda.synchronize()
    st_g.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_all()
    torch.cuda.synchronize()

    # Replay with changed inputs and verify exact match vs eager
    x_new = torch.randn(1, 512, generator=g, dtype=torch.bfloat16).cuda()
    x_moe.copy_(x_new)
    tv.copy_(torch.randn(1, 8, generator=g, dtype=torch.float32).cuda())
    st_g.zero_()
    graph.replay()
    torch.cuda.synchronize()

    moe_replay = v["down_out"].clone()
    g32_replay = g32_out.clone()
    gdn_replay = gdn_out.clone()
    tw_replay = tw.clone()

    st_g.zero_()
    _run_all()
    torch.cuda.synchronize()

    assert torch.equal(moe_replay, v["down_out"])
    assert torch.equal(g32_replay, g32_out)
    assert torch.equal(gdn_replay, gdn_out)
    assert torch.equal(tw_replay, tw)
    assert math.isclose(float(tw.sum().item()), 1.0, abs_tol=1e-5)


@_SKIP_NO_CUDA
@pytest.mark.parametrize("m,n_w4", [(1, 256), (1, 160), (4, 256), (17, 160)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_device_route_topk8_compact_256_parity(m: int, n_w4: int, dtype: torch.dtype):
    from comfy_kitchen.backends.nvrtc.device_routing_kernels import (
        device_route_topk8_compact_256_cpu,
        device_route_topk8_compact_256_cuda,
    )

    g = torch.Generator().manual_seed(900 + m * 13 + n_w4)
    logits = torch.randn(m, 256, generator=g, dtype=dtype)
    if m == 1:
        # Inject an explicit tie to verify deterministic lowest-index tie-breaking
        logits[0, 17] = logits[0, 5]
    perm = torch.randperm(256, generator=g, dtype=torch.int32)
    cap_w4 = min(n_w4, m * 8)
    cap_st = min(256 - n_w4, m * 8)
    w_r, off_r, eid_r, g_r, tr_r = device_route_topk8_compact_256_cpu(logits, perm, n_w4, cap_w4, cap_st)
    w_c, off_c, eid_c, g_c, tr_c = device_route_topk8_compact_256_cuda(
        logits.cuda(), perm.cuda(), n_w4, cap_w4, cap_st
    )
    torch.testing.assert_close(w_c.cpu(), w_r, atol=1e-5, rtol=1e-5)
    assert torch.equal(off_c.cpu(), off_r)
    assert torch.equal(eid_c.cpu(), eid_r)
    assert torch.equal(g_c.cpu(), g_r)
    assert torch.equal(tr_c.cpu(), tr_r)


@_SKIP_NO_CUDA
def test_qwen4_gdn_decode_k128_fast_parity():
    g = torch.Generator().manual_seed(1234)
    q = torch.randn(1, 1, 16, 128, generator=g, dtype=torch.bfloat16) * 0.2
    k = torch.randn(1, 1, 16, 128, generator=g, dtype=torch.bfloat16) * 0.2
    v = torch.randn(1, 1, 32, 128, generator=g, dtype=torch.bfloat16) * 0.2
    a = torch.randn(1, 1, 32, generator=g, dtype=torch.bfloat16) * 0.3
    b = torch.randn(1, 1, 32, generator=g, dtype=torch.bfloat16) * 0.3
    a_log = torch.randn(32, generator=g, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(32, generator=g, dtype=torch.float32) * 0.2
    st_cpu = torch.randn(1, 32, 128, 128, generator=g, dtype=torch.float32) * 0.1
    st_gpu = st_cpu.cuda()

    out_cpu = qwen4_gdn_decode_f32_cpu(q, k, v, a, b, a_log, dt_bias, st_cpu)
    out_gpu = qwen4_gdn_decode_f32_cuda(
        q.cuda(), k.cuda(), v.cuda(), a.cuda(), b.cuda(), a_log.cuda(), dt_bias.cuda(), st_gpu
    )
    torch.testing.assert_close(out_gpu.cpu().float(), out_cpu.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(st_gpu.cpu(), st_cpu, atol=1e-4, rtol=1e-4)
