# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for whole-model CUDA-Graph Qwen4 decode glue NVRTC ops."""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as fn

from comfy_kitchen.backends.nvrtc.mxfp6_dense_kernels import dequantize_fp8_hc, quantize_fp8_hc
from comfy_kitchen.backends.nvrtc.qwen4_decode_glue_kernels import (
    QWEN4_DECODE_GLUE_KERNELS,
    QWEN4_DECODE_GLUE_SRC,
    _W8A8_MIX_KERNELS,
    _fp8_mix_source,
    _get_qwen4_decode_glue_runtime,
    _w8a8_mix_source,
    qwen4_gdn_norm_gate_quant_g32_i8_cpu,
    qwen4_gdn_norm_gate_quant_g32_i8_cuda,
    qwen4_hc_post_combine_bf16_cpu,
    qwen4_hc_post_combine_bf16_cuda,
    qwen4_hc_pre_mix_bf16_cpu,
    qwen4_hc_pre_mix_bf16_cuda,
    qwen4_hc_pre_mix_fp8,
    qwen4_hc_pre_mix_fp8_cpu,
    qwen4_hc_pre_mix_w8a8_g32,
    qwen4_hc_pre_mix_w8a8_g32_cpu,
    qwen4_moe_weighted_scatter_bf16_cpu,
    qwen4_moe_weighted_scatter_bf16_cuda,
    qwen4_qsa_indexer_update_step_bf16_cpu,
    qwen4_qsa_indexer_update_step_bf16_cuda,
    qwen4_qsa_qknorm_rope_kv_bf16_cpu,
    qwen4_qsa_qknorm_rope_kv_bf16_cuda,
    qwen4_swiglu_quant_g32_i8_cpu,
    qwen4_swiglu_quant_g32_i8_cuda,
)
from comfy_kitchen.backends.nvrtc.runtime import (
    _load_nvrtc_lib,
    audit_ptx_text,
    nvrtc_compile_to_ptx,
    probe_nvrtc_available,
    static_audit_nvrtc_source,
    verify_spill_log,
)
from comfy_kitchen.backends.nvrtc.w8a8_g32_dense_kernels import (
    quantize_weights_g32_i8,
    w8a8_g32_dp4a_dense_prequant_cuda,
)
from comfy_kitchen.registry import registry

_HAS_CUDA_NVRTC = torch.cuda.is_available() and probe_nvrtc_available()[0]
_SKIP_NO_CUDA = pytest.mark.skipif(not _HAS_CUDA_NVRTC, reason="CUDA + NVRTC required")

_ALL_OPS = (
    "qwen4_qsa_indexer_update_step_bf16",
    "qwen4_hc_pre_mix_bf16",
    "qwen4_hc_pre_mix_fp8",
    "qwen4_hc_pre_mix_w8a8_g32",
    "qwen4_hc_post_combine_bf16",
    "qwen4_moe_weighted_scatter_bf16",
    "qwen4_swiglu_quant_g32_i8",
    "qwen4_gdn_norm_gate_quant_g32_i8",
    "qwen4_qsa_qknorm_rope_kv_bf16",
)


# =============================================================================
# 1. Static Source Audit, Registry, and CPU-Only Import Safety
# =============================================================================


def test_static_source_audit_clean_decode_glue():
    st = static_audit_nvrtc_source(QWEN4_DECODE_GLUE_SRC)
    assert st["header_free"], f"Not header-free: {st}"
    assert st["clean"], f"Static audit violations: {st}"


def test_decode_glue_ops_registered():
    for op in _ALL_OPS:
        assert registry.get_constraints("nvrtc_cpu", op) is not None, f"Missing nvrtc_cpu op {op}"
        if _HAS_CUDA_NVRTC:
            assert registry.get_constraints("nvrtc_cuda", op) is not None, f"Missing nvrtc_cuda op {op}"


def test_cpu_hidden_import_safety_decode_glue():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "from comfy_kitchen.registry import registry; "
        "from comfy_kitchen.backends.nvrtc import qwen4_decode_glue_kernels; "
        "ops = ('qwen4_qsa_indexer_update_step_bf16', 'qwen4_hc_pre_mix_bf16', "
        "'qwen4_hc_post_combine_bf16', 'qwen4_moe_weighted_scatter_bf16', "
        "'qwen4_swiglu_quant_g32_i8', 'qwen4_gdn_norm_gate_quant_g32_i8', "
        "'qwen4_qsa_qknorm_rope_kv_bf16'); "
        "assert all(registry.get_constraints('nvrtc_cpu', o) is not None for o in ops); "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


# =============================================================================
# 2. Cross-Arch 0 B Spill PTX Audit + Live CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize("arch", ("sm_75", "sm_86", "sm_89", "sm_120"))
def test_ptx_cross_arch_audit_decode_glue(arch: str):
    ptx, _ = nvrtc_compile_to_ptx(QWEN4_DECODE_GLUE_SRC, "qwen4_decode_glue_kernels.cu", arch=arch)
    aud = audit_ptx_text(ptx)
    assert all(v == 0 for v in aud.values()), f"PTX audit failed on {arch}: {aud}"
    assert ".local" not in ptx, f"Unexpected .local memory declaration in {arch} PTX"


@_SKIP_NO_CUDA
def test_live_zero_local_size_bytes_decode_glue():
    dev = torch.device("cuda", 0)
    rt = _get_qwen4_decode_glue_runtime(dev)
    st = rt.audit_stats()
    assert st["header_free"]
    assert st["max_spill_bytes"] == 0, f"JIT spill detected: {st}"
    assert st["f2i_f16_count"] == 0
    assert st["ptx_pdl_count"] == 0
    assert st["ptx_rsqrt_approx_count"] == 0
    assert set(rt.kernel_names) == set(QWEN4_DECODE_GLUE_KERNELS)

    fn_get = rt.cu.cuFuncGetAttribute
    fn_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    fn_get.restype = ctypes.c_int
    with torch.cuda.device(dev):
        for kname, hfunc in rt.funcs.items():
            local_bytes = ctypes.c_int(-1)
            rc = fn_get(ctypes.byref(local_bytes), 2, hfunc)
            assert rc == 0, f"cuFuncGetAttribute failed for {kname}: rc={rc}"
            assert local_bytes.value == 0, f"{kname} reported LOCAL_SIZE_BYTES={local_bytes.value}"


# =============================================================================
# 3. Op 1: qwen4_qsa_indexer_update_step_bf16
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize("interleaved", (True, False))
@pytest.mark.parametrize("pos_dtype", (torch.int64, torch.int32))
@pytest.mark.parametrize("w_dtype", (torch.bfloat16, torch.float32))
def test_qsa_indexer_update_step_parity(interleaved: bool, pos_dtype: torch.dtype, w_dtype: torch.dtype):
    torch.manual_seed(42)
    dev = torch.device("cuda")
    d_idx, cap, r = 64, 32, 4
    pool_cap = cap // r
    rotary_dim = 64

    k_ln_w = (torch.randn(d_idx) * 0.2).to(w_dtype)
    inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))

    k_raw_cpu = torch.zeros(1, cap, d_idx, dtype=torch.bfloat16)
    pos_raw_cpu = torch.zeros(3, cap, dtype=torch.int64)
    k_pool_cpu = torch.zeros(1, pool_cap, d_idx, dtype=torch.bfloat16)

    k_raw_gpu = k_raw_cpu.to(dev)
    pos_raw_gpu = pos_raw_cpu.to(dev)
    k_pool_gpu = k_pool_cpu.to(dev)
    k_ln_w_gpu = k_ln_w.to(dev)
    inv_freq_gpu = inv_freq.to(dev)

    for step in range(16):
        k_new = torch.randn(1, 1, d_idx, dtype=torch.bfloat16)
        kv_pos = torch.tensor([step], dtype=pos_dtype)
        # Non-uniform 3D M-RoPE positions (testing all 3 axes + large position offset)
        rope_pos = torch.tensor([step + 1000, step * 2 + 17, step * 3 + 5], dtype=pos_dtype)

        qwen4_qsa_indexer_update_step_bf16_cpu(
            k_new, k_raw_cpu, pos_raw_cpu, k_pool_cpu, k_ln_w, inv_freq, kv_pos, rope_pos,
            compress_ratio=r, mrope_section=(11, 11, 10), mrope_interleaved=interleaved,
        )
        qwen4_qsa_indexer_update_step_bf16_cuda(
            k_new.to(dev), k_raw_gpu, pos_raw_gpu, k_pool_gpu, k_ln_w_gpu, inv_freq_gpu,
            kv_pos.to(dev), rope_pos.to(dev),
            compress_ratio=r, mrope_section=(11, 11, 10), mrope_interleaved=interleaved,
        )

    assert torch.equal(k_raw_gpu.cpu(), k_raw_cpu)
    assert torch.equal(pos_raw_gpu.cpu(), pos_raw_cpu)
    max_diff = float((k_pool_gpu.cpu().float() - k_pool_cpu.float()).abs().max())
    assert max_diff <= 1e-2, f"k_pool max_diff={max_diff}"
    # Verify non-zero pools were populated at steps 3, 7, 11, 15
    for p in range(4):
        assert float(k_pool_gpu[0, p].float().abs().max()) > 0.1
    assert float(k_pool_gpu[0, 4:].float().abs().max()) == 0.0


# =============================================================================
# 4. Op 2: qwen4_hc_pre_mix_bf16
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize(
    ("shape", "r", "has_inject", "separate_inject", "norm_per_stream", "norm_add_one"),
    [
        ((1, 1, 4, 2048), 256, True, False, True, True),
        ((1, 1, 4, 2048), 128, True, True, True, True),
        ((1, 1, 4, 2048), 256, False, False, True, True),
        ((2, 3, 4, 256), 64, True, False, False, False),
        # General fallback path (H not divisible by 8, R > 256)
        ((1, 2, 4, 30), 260, True, True, True, True),
    ],
)
def test_hc_pre_mix_parity(
    shape: tuple[int, ...],
    r: int,
    has_inject: bool,
    separate_inject: bool,
    norm_per_stream: bool,
    norm_add_one: bool,
):
    torch.manual_seed(101)
    dev = torch.device("cuda")
    c, h = shape[-2], shape[-1]
    ch = c * h

    x = torch.randn(shape, dtype=torch.bfloat16)
    nw = (torch.randn(c, h) * 0.2 if norm_per_stream else torch.randn(h) * 0.2).to(torch.bfloat16)
    w_down = (torch.randn(r, ch) * (1.0 / math.sqrt(ch))).to(torch.bfloat16)
    w_up = (torch.randn(ch, r) * (1.0 / math.sqrt(r))).to(torch.bfloat16)
    w_inj = (torch.randn(c, ch) * (1.0 / math.sqrt(ch))).to(torch.bfloat16) if has_inject else None

    if has_inject and not separate_inject:
        assert w_inj is not None
        w_arg = torch.cat([w_down, w_inj], dim=0).contiguous()
        w_inj_arg = None
    else:
        w_arg = w_down
        w_inj_arg = w_inj

    mix_ref, inj_ref = qwen4_hc_pre_mix_bf16_cpu(
        x, nw, w_arg, w_up, w_inj_arg, norm_add_one=norm_add_one,
    )
    mix_gpu, inj_gpu = qwen4_hc_pre_mix_bf16_cuda(
        x.to(dev), nw.to(dev), w_arg.to(dev), w_up.to(dev),
        w_inj_arg.to(dev) if w_inj_arg is not None else None,
        norm_add_one=norm_add_one,
    )

    assert mix_gpu.shape == mix_ref.shape and mix_gpu.dtype == torch.bfloat16
    mix_diff = float((mix_gpu.cpu().float() - mix_ref.float()).abs().max())
    assert mix_diff <= 1e-2, f"mixed max_diff={mix_diff}"
    if has_inject:
        assert inj_gpu is not None and inj_ref is not None
        assert inj_gpu.shape == inj_ref.shape and inj_gpu.dtype == torch.float32
        inj_diff = float((inj_gpu.cpu() - inj_ref).abs().max())
        assert inj_diff <= 1e-3, f"inject max_diff={inj_diff}"
    else:
        assert inj_gpu is None and inj_ref is None


@_SKIP_NO_CUDA
@pytest.mark.parametrize("nw_dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("separate_inject", (False, True))
def test_hc_pre_mix_splitc_m1_equals_smallm_bitwise(nw_dtype: torch.dtype, separate_inject: bool):
    torch.manual_seed(109)
    dev = torch.device("cuda")
    c, h, r = 4, 2048, 256
    ch = c * h
    x4 = torch.randn(1, 4, c, h, dtype=torch.bfloat16, device=dev)
    nw = (torch.randn(c, h, device=dev) * 0.2).to(nw_dtype)
    w_down = (torch.randn(r, ch, device=dev) * (1.0 / math.sqrt(ch))).to(torch.bfloat16)
    w_up = (torch.randn(ch, r, device=dev) * (1.0 / math.sqrt(r))).to(torch.bfloat16)
    w_inj = (torch.randn(c, ch, device=dev) * (1.0 / math.sqrt(ch))).to(torch.bfloat16)
    if separate_inject:
        w_arg, w_inj_arg = w_down, w_inj
    else:
        w_arg, w_inj_arg = torch.cat([w_down, w_inj], dim=0).contiguous(), None

    mix4, inj4 = qwen4_hc_pre_mix_bf16_cuda(x4, nw, w_arg, w_up, w_inj_arg)
    assert inj4 is not None
    for idx in (0, 2, 3):
        mix1, inj1 = qwen4_hc_pre_mix_bf16_cuda(x4[:, idx : idx + 1].contiguous(), nw, w_arg, w_up, w_inj_arg)
        assert inj1 is not None
        assert torch.equal(mix4[:, idx : idx + 1], mix1)
        assert torch.equal(inj4[:, idx : idx + 1], inj1)


# =============================================================================
# 5. Op 3: qwen4_hc_post_combine_bf16
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize("inplace", (False, True))
@pytest.mark.parametrize("inj_dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("h", (2048, 37))
def test_hc_post_combine_parity(inplace: bool, inj_dtype: torch.dtype, h: int):
    torch.manual_seed(202)
    dev = torch.device("cuda")
    x = torch.randn(2, 1, 4, h, dtype=torch.bfloat16)
    blk = torch.randn(2, 1, h, dtype=torch.bfloat16)
    inj = torch.randn(2, 1, 4).to(inj_dtype)

    ref = qwen4_hc_post_combine_bf16_cpu(x.clone(), blk, inj)
    x_gpu = x.to(dev)
    out = qwen4_hc_post_combine_bf16_cuda(x_gpu, blk.to(dev), inj.to(dev), out=(x_gpu if inplace else None))
    if inplace:
        assert out.data_ptr() == x_gpu.data_ptr()
    max_diff = float((out.cpu().float() - ref.float()).abs().max())
    assert max_diff <= 1e-2, f"hc_post_combine max_diff={max_diff}"


# =============================================================================
# 6. Op 4: qwen4_moe_weighted_scatter_bf16
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize("with_shared", (False, True))
@pytest.mark.parametrize("h", (2048, 37))
def test_moe_weighted_scatter_parity(with_shared: bool, h: int):
    torch.manual_seed(303)
    dev = torch.device("cuda")
    m, m_active, topk = 3, 20, 8
    dn = torch.randn(m_active, h, dtype=torch.bfloat16)
    slot_map = torch.randint(0, m_active, (m, topk), dtype=torch.int32)
    slot_map[1, 3] = -1  # verify skipped negative slot
    slot_map[2, 7] = -1
    tw = torch.softmax(torch.randn(m, topk), dim=-1)
    sh_out = torch.randn(m, h, dtype=torch.bfloat16) if with_shared else None
    sh_gate = torch.randn(m, 1, dtype=torch.bfloat16) if with_shared else None

    ref = qwen4_moe_weighted_scatter_bf16_cpu(dn, slot_map, tw, shared_out=sh_out, shared_gate=sh_gate)
    gpu = qwen4_moe_weighted_scatter_bf16_cuda(
        dn.to(dev), slot_map.to(dev), tw.to(dev),
        shared_out=(sh_out.to(dev) if sh_out is not None else None),
        shared_gate=(sh_gate.to(dev) if sh_gate is not None else None),
    )
    max_diff = float((gpu.cpu().float() - ref.float()).abs().max())
    assert max_diff <= 1e-2, f"moe_scatter max_diff={max_diff}"


# =============================================================================
# 7. Op 5: qwen4_swiglu_quant_g32_i8
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize("fused_gu", (False, True))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_swiglu_quant_g32_i8_parity_and_dp4a_chain(fused_gu: bool, dtype: torch.dtype):
    torch.manual_seed(404)
    dev = torch.device("cuda")
    m, i_dim, n_out = 2, 512, 256

    gate = torch.randn(m, i_dim, dtype=dtype)
    up = torch.randn(m, i_dim, dtype=dtype)
    if fused_gu:
        gu = torch.cat([gate, up], dim=-1).contiguous()
        q_ref, sc_ref = qwen4_swiglu_quant_g32_i8_cpu(gu)
        q_gpu, sc_gpu = qwen4_swiglu_quant_g32_i8_cuda(gu.to(dev))
    else:
        q_ref, sc_ref = qwen4_swiglu_quant_g32_i8_cpu(gate, up)
        q_gpu, sc_gpu = qwen4_swiglu_quant_g32_i8_cuda(gate.to(dev), up.to(dev))

    assert torch.allclose(sc_gpu.cpu(), sc_ref, atol=1e-6, rtol=1e-5)
    diff_i8 = (q_gpu.cpu().view(torch.int8).int() - q_ref.view(torch.int8).int()).abs().max().item()
    assert diff_i8 <= 1, f"INT8 quant diff > 1 LSB: {diff_i8}"

    # Verify direct feed into w8a8_g32_dp4a_dense_prequant_cuda
    w = (torch.randn(n_out, i_dim) * 0.05).to(torch.float32)
    w_i8, w_amax, _sqnr = quantize_weights_g32_i8(w.to(dev))
    y_dp4a = w8a8_g32_dp4a_dense_prequant_cuda(q_gpu, sc_gpu, w_i8, w_amax, out_dtype=torch.bfloat16)
    y_ref = (fn.silu(gate.float()) * up.float()) @ w.t()
    rel_err = float((y_dp4a.cpu().float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6))
    assert rel_err < 0.02, f"SwiGLU->G32 DP4A rel_err={rel_err}"


# =============================================================================
# 8. Op 6: qwen4_gdn_norm_gate_quant_g32_i8
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize("d_v", (128, 64))
@pytest.mark.parametrize("out_bf16", (False, True))
def test_gdn_norm_gate_quant_g32_i8_parity(d_v: int, out_bf16: bool):
    torch.manual_seed(505)
    dev = torch.device("cuda")
    m, h_v = 2, 32

    core_out = torch.randn(m, h_v, d_v, dtype=torch.bfloat16)
    z = torch.randn(m, h_v * d_v, dtype=torch.bfloat16)
    # Plain weight w (NO +1): deliberately use weights centered near 0.3 to catch accidental +1!
    weight = (torch.randn(d_v) * 0.2 + 0.3).to(torch.bfloat16)

    ref = qwen4_gdn_norm_gate_quant_g32_i8_cpu(core_out, z, weight, out_bf16=out_bf16)
    gpu = qwen4_gdn_norm_gate_quant_g32_i8_cuda(core_out.to(dev), z.to(dev), weight.to(dev), out_bf16=out_bf16)

    q_ref, sc_ref = ref[0], ref[1]
    q_gpu, sc_gpu = gpu[0], gpu[1]
    assert torch.allclose(sc_gpu.cpu(), sc_ref, atol=1e-6, rtol=1e-5)
    diff_i8 = (q_gpu.cpu().view(torch.int8).int() - q_ref.view(torch.int8).int()).abs().max().item()
    assert diff_i8 <= 1, f"GDN quant diff > 1 LSB: {diff_i8}"
    if out_bf16:
        bf_diff = float((gpu[2].cpu().float() - ref[2].float()).abs().max())
        assert bf_diff <= 1e-2, f"GDN out_bf16 diff={bf_diff}"

    # Verify direct feed into w8a8_g32_dp4a_dense_prequant_cuda
    w_out = (torch.randn(128, h_v * d_v) * 0.05).to(torch.float32)
    w_i8, w_amax, _sqnr = quantize_weights_g32_i8(w_out.to(dev))
    y_dp4a = w8a8_g32_dp4a_dense_prequant_cuda(q_gpu, sc_gpu, w_i8, w_amax, out_dtype=torch.bfloat16)
    xf = core_out.float()
    y_act = ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * weight.float()) * torch.sigmoid(z.view(m, h_v, d_v).float())).reshape(m, h_v * d_v)
    y_ref = y_act @ w_out.t()
    rel_err = float((y_dp4a.cpu().float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6))
    assert rel_err < 0.02, f"GDN->G32 DP4A rel_err={rel_err}"


# =============================================================================
# 9. Op 7: qwen4_qsa_qknorm_rope_kv_bf16
# =============================================================================


@_SKIP_NO_CUDA
@pytest.mark.parametrize("q_gate_split", (True, False))
@pytest.mark.parametrize("rope_is_table", (True, False))
@pytest.mark.parametrize("return_kv", (False, True))
def test_qsa_qknorm_rope_kv_parity(q_gate_split: bool, rope_is_table: bool, return_kv: bool):
    torch.manual_seed(606)
    dev = torch.device("cuda")
    h_q, h_kv, d, rot_dim, cap = 16, 2, 256, 64, 32
    half_rot = rot_dim // 2

    q = torch.randn(1, 1, h_q * (2 * d if q_gate_split else d), dtype=torch.bfloat16)
    k = torch.randn(1, 1, h_kv * d, dtype=torch.bfloat16)
    v = torch.randn(1, 1, h_kv * d, dtype=torch.bfloat16)
    qw = (torch.randn(d) * 0.2).to(torch.bfloat16)
    kw = (torch.randn(d) * 0.2).to(torch.bfloat16)

    angles = torch.randn(cap, half_rot) if rope_is_table else torch.randn(half_rot)
    if rope_is_table:
        rope_cs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1).contiguous()
    else:
        rope_cs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=0).contiguous()

    k_cache_cpu = torch.zeros(1, h_kv, cap, d, dtype=torch.bfloat16)
    v_cache_cpu = torch.zeros(1, h_kv, cap, d, dtype=torch.bfloat16)
    k_cache_gpu = k_cache_cpu.to(dev)
    v_cache_gpu = v_cache_cpu.to(dev)
    kv_pos = torch.tensor([7], dtype=torch.int64)

    ref = qwen4_qsa_qknorm_rope_kv_bf16_cpu(
        q, k, v, qw, kw, rope_cs, k_cache_cpu, v_cache_cpu, kv_pos,
        rotary_dim=rot_dim, q_gate_split=q_gate_split, return_kv=return_kv,
    )
    gpu = qwen4_qsa_qknorm_rope_kv_bf16_cuda(
        q.to(dev), k.to(dev), v.to(dev), qw.to(dev), kw.to(dev), rope_cs.to(dev),
        k_cache_gpu, v_cache_gpu, kv_pos.to(dev),
        rotary_dim=rot_dim, q_gate_split=q_gate_split, return_kv=return_kv,
    )

    ref_t = ref if isinstance(ref, tuple) else (ref,)
    gpu_t = gpu if isinstance(gpu, tuple) else (gpu,)
    assert len(ref_t) == len(gpu_t)
    for rt_i, gt_i in zip(ref_t, gpu_t, strict=True):
        assert gt_i.shape == rt_i.shape and gt_i.dtype == torch.bfloat16
        assert float((gt_i.cpu().float() - rt_i.float()).abs().max()) <= 1e-2

    assert float((k_cache_gpu.cpu().float() - k_cache_cpu.float()).abs().max()) <= 1e-2
    assert torch.equal(v_cache_gpu.cpu(), v_cache_cpu)


# =============================================================================
# 10. Whole-Pipeline CUDA Graph Capture & Multi-Step Replay
# =============================================================================


@_SKIP_NO_CUDA
def test_all_7_ops_cuda_graph_capture_and_replay():
    torch.manual_seed(707)
    dev = torch.device("cuda")

    # Static buffers for graph capture
    kv_pos = torch.tensor([0], dtype=torch.int64, device=dev)
    rope_pos = torch.tensor([0, 0, 0], dtype=torch.int64, device=dev)
    k_raw_new = torch.randn(1, 1, 64, dtype=torch.bfloat16, device=dev)
    k_raw_cache = torch.zeros(1, 16, 64, dtype=torch.bfloat16, device=dev)
    pos_raw_cache = torch.zeros(3, 16, dtype=torch.int64, device=dev)
    k_pool_cache = torch.zeros(1, 4, 64, dtype=torch.bfloat16, device=dev)
    k_ln_w = torch.randn(64, dtype=torch.bfloat16, device=dev) * 0.2
    inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, device=dev, dtype=torch.float32) / 64.0))

    x_hc = torch.randn(1, 1, 4, 2048, dtype=torch.bfloat16, device=dev)
    hc_nw = torch.randn(4, 2048, dtype=torch.bfloat16, device=dev) * 0.2
    hc_wcat = torch.randn(132, 8192, dtype=torch.bfloat16, device=dev) * 0.02
    hc_wup = torch.randn(8192, 128, dtype=torch.bfloat16, device=dev) * 0.02
    hc_out_buf = torch.empty_like(x_hc)

    dn_out = torch.randn(8, 2048, dtype=torch.bfloat16, device=dev)
    slot_map = torch.arange(8, dtype=torch.int32, device=dev).view(1, 8)
    tw = torch.softmax(torch.randn(1, 8, device=dev), dim=-1)
    sh_out = torch.randn(1, 2048, dtype=torch.bfloat16, device=dev)
    sh_gate = torch.randn(1, 1, dtype=torch.bfloat16, device=dev)
    moe_out = torch.empty(1, 2048, dtype=torch.bfloat16, device=dev)

    sw_g = torch.randn(1, 512, dtype=torch.bfloat16, device=dev)
    sw_u = torch.randn(1, 512, dtype=torch.bfloat16, device=dev)
    sw_i8 = torch.empty(1, 128, dtype=torch.int32, device=dev)
    sw_sc = torch.empty(1, 16, dtype=torch.float32, device=dev)

    gdn_co = torch.randn(1, 32, 128, dtype=torch.bfloat16, device=dev)
    gdn_z = torch.randn(1, 4096, dtype=torch.bfloat16, device=dev)
    gdn_w = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.2
    gdn_i8 = torch.empty(1, 1024, dtype=torch.int32, device=dev)
    gdn_sc = torch.empty(1, 128, dtype=torch.float32, device=dev)

    q_in = torch.randn(1, 1, 16 * 512, dtype=torch.bfloat16, device=dev)
    k_in = torch.randn(1, 1, 2 * 256, dtype=torch.bfloat16, device=dev)
    v_in = torch.randn(1, 1, 2 * 256, dtype=torch.bfloat16, device=dev)
    qw = torch.randn(256, dtype=torch.bfloat16, device=dev) * 0.2
    kw = torch.randn(256, dtype=torch.bfloat16, device=dev) * 0.2
    angles = torch.randn(16, 32, device=dev)
    rope_tbl = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1).contiguous()
    k_cache = torch.zeros(1, 2, 16, 256, dtype=torch.bfloat16, device=dev)
    v_cache = torch.zeros(1, 2, 16, 256, dtype=torch.bfloat16, device=dev)

    def step_body():
        qwen4_qsa_indexer_update_step_bf16_cuda(
            k_raw_new, k_raw_cache, pos_raw_cache, k_pool_cache, k_ln_w, inv_freq, kv_pos, rope_pos
        )
        mixed, inj = qwen4_hc_pre_mix_bf16_cuda(x_hc, hc_nw, hc_wcat, hc_wup)
        assert inj is not None
        qwen4_hc_post_combine_bf16_cuda(x_hc, mixed, inj, out=hc_out_buf)
        qwen4_moe_weighted_scatter_bf16_cuda(dn_out, slot_map, tw, shared_out=sh_out, shared_gate=sh_gate, out=moe_out)
        qwen4_swiglu_quant_g32_i8_cuda(sw_g, sw_u, out_i8x4=sw_i8, out_sc=sw_sc)
        qwen4_gdn_norm_gate_quant_g32_i8_cuda(gdn_co, gdn_z, gdn_w, out_i8x4=gdn_i8, out_sc=gdn_sc)
        qwen4_qsa_qknorm_rope_kv_bf16_cuda(
            q_in, k_in, v_in, qw, kw, rope_tbl, k_cache, v_cache, kv_pos, q_gate_split=True
        )

    # Warmup & capture
    step_body()
    torch.cuda.synchronize()
    k_raw_cache.zero_()
    pos_raw_cache.zero_()
    k_pool_cache.zero_()
    k_cache.zero_()
    v_cache.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step_body()
    torch.cuda.synchronize()

    # Replay across 8 positions (triggering pool updates at pos=3 and pos=7)
    k_raw_cache.zero_()
    pos_raw_cache.zero_()
    k_pool_cache.zero_()
    k_cache.zero_()
    v_cache.zero_()
    k_raw_cpu = torch.zeros(1, 16, 64, dtype=torch.bfloat16)
    pos_raw_cpu = torch.zeros(3, 16, dtype=torch.int64)
    k_pool_cpu = torch.zeros(1, 4, 64, dtype=torch.bfloat16)

    for step in range(8):
        kv_pos.fill_(step)
        rope_pos.copy_(torch.tensor([step, step, step], dtype=torch.int64, device=dev))
        k_new_step = torch.randn(1, 1, 64, dtype=torch.bfloat16)
        k_raw_new.copy_(k_new_step.to(dev))
        graph.replay()
        qwen4_qsa_indexer_update_step_bf16_cpu(
            k_new_step, k_raw_cpu, pos_raw_cpu, k_pool_cpu,
            k_ln_w.cpu(), inv_freq.cpu(),
            torch.tensor([step], dtype=torch.int64),
            torch.tensor([step, step, step], dtype=torch.int64),
        )
    torch.cuda.synchronize()

    assert torch.equal(k_raw_cache.cpu(), k_raw_cpu)
    assert torch.equal(pos_raw_cache.cpu(), pos_raw_cpu)
    assert float((k_pool_cache.cpu().float() - k_pool_cpu.float()).abs().max()) <= 1e-2
    assert torch.isfinite(hc_out_buf).all()
    assert torch.isfinite(moe_out).all()
    assert torch.isfinite(sw_sc).all()
    assert torch.isfinite(gdn_sc).all()
    assert float(k_cache[0, :, 7].float().abs().max()) > 0.1
    assert float(k_cache[0, :, 8:].float().abs().max()) == 0.0


@_SKIP_NO_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sigmoid_mul_quant_g32_i8_parity(dtype: torch.dtype):
    from comfy_kitchen.backends.nvrtc.qwen4_decode_glue_kernels import (
        qwen4_sigmoid_mul_quant_g32_i8_cpu,
        qwen4_sigmoid_mul_quant_g32_i8_cuda,
    )

    g = torch.Generator().manual_seed(4242)
    x = torch.randn(2, 4096, generator=g, dtype=dtype)
    gate = torch.randn(2, 4096, generator=g, dtype=dtype)
    q_r, sc_r = qwen4_sigmoid_mul_quant_g32_i8_cpu(x, gate)
    q_c, sc_c = qwen4_sigmoid_mul_quant_g32_i8_cuda(x.cuda(), gate.cuda())
    torch.testing.assert_close(sc_c.cpu(), sc_r, atol=1e-5, rtol=1e-5)
    diff = (q_c.cpu().view(torch.int8).int() - q_r.view(torch.int8).int()).abs().max().item()
    assert diff <= 1, f"max int8 quant diff {diff} > 1"


def _fp8_mix_case(m, inject):
    gen = torch.Generator().manual_seed(812)
    d, r = 256, 128
    x = torch.randn(m, 4, d, generator=gen).bfloat16()
    norm = torch.randn(d, generator=gen) * 0.1
    if inject:
        x = x.view(1, m, 4, d)
        norm = norm.bfloat16()

    def matrix(n, k, dtype):
        q, s = quantize_fp8_hc(torch.randn(n, k, generator=gen) / math.sqrt(k))
        return q.view(torch.uint8), s.to(dtype)

    down = matrix(r, 4 * d, torch.float16)
    up = matrix(4 * d, r, torch.bfloat16)
    inj = matrix(4, 4 * d, torch.float32) if inject else (None, None)

    def linear(a, pair):
        q, s = pair
        return fn.linear(a, dequantize_fp8_hc(q.view(torch.float8_e4m3fn), s.float()))

    v = x.reshape(m, 4, d).float()
    xn = (v / (v.square().mean(-1, keepdim=True) + 1e-6).sqrt() * (1 + norm.float())).bfloat16().float()
    flat = xn.flatten(1)
    lo = fn.silu(linear(flat, down) * 0.25).bfloat16().float()
    gates = linear(lo, up).view_as(xn).bfloat16().float().sigmoid()
    expected = (xn * gates).mean(1).bfloat16(), linear(flat, inj) * 0.25 if inject else None
    return (x, norm, *down, *up, *inj), expected


def _check_fp8_mix(result, expected):
    for actual, ref in zip(result, expected, strict=True):
        if ref is None:
            assert actual is None
            continue
        assert actual.shape == ref.shape and actual.dtype == ref.dtype
        assert (actual.cpu().float() - ref.float()).norm() < 1e-3 * ref.float().norm()


@pytest.mark.parametrize("m", [1, 2, 4, 6, 8, 16])
@pytest.mark.parametrize("inject", [False, True])
def test_fp8_mix_cpu(m, inject):
    args, expected = _fp8_mix_case(m, inject)
    _check_fp8_mix(qwen4_hc_pre_mix_fp8_cpu(*args), expected)
    _check_fp8_mix(qwen4_hc_pre_mix_fp8(*args), expected)


def test_fp8_mix_validation():
    args, _ = _fp8_mix_case(1, True)
    with pytest.raises(ValueError, match="both injection"):
        qwen4_hc_pre_mix_fp8_cpu(*args[:-1])
    with pytest.raises(ValueError, match="scales"):
        qwen4_hc_pre_mix_fp8_cpu(*args[:3], args[3][:, :1], *args[4:])


@_SKIP_NO_CUDA
@pytest.mark.parametrize("m", [1, 2, 4, 6, 8, 16])
@pytest.mark.parametrize("inject", [False, True])
def test_fp8_mix_graph(m, inject):
    args, expected = _fp8_mix_case(m, inject)
    inputs = tuple(t.cuda() if t is not None else None for t in args)
    _check_fp8_mix(qwen4_hc_pre_mix_fp8(*inputs), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = qwen4_hc_pre_mix_fp8(*inputs)
    graph.replay()
    _check_fp8_mix(result, expected)


def test_fp8_mix_source():
    for rows in (1, 2, 4, 8, 16):
        assert static_audit_nvrtc_source(_fp8_mix_source(rows))["clean"]


def _w8a8_mix_case(m, per_stream, inject, d=256, r=128):
    gen = torch.Generator().manual_seed(1337)
    x = torch.randn(m, 4, d, generator=gen).bfloat16()
    norm = torch.randn((4, d) if per_stream else (d,), generator=gen) * 0.1
    if inject:
        x = x.view(1, m, 4, d)
        norm = norm.bfloat16()

    def matrix(n, k, dtype):
        q, amax, _ = quantize_weights_g32_i8(torch.randn(n, k, generator=gen) / math.sqrt(k))
        return q, amax.to(dtype)

    down = matrix(r, 4 * d, torch.float16)
    up = matrix(4 * d, r, torch.bfloat16)
    inj = matrix(4, 4 * d, torch.float32) if inject else (None, None)
    return x, norm, *down, *up, *inj


def _w8a8_mix_reference(args, quantized):
    x, norm, dq, ds, uq, us, iq, ins = args
    v = x.reshape(-1, 4, x.shape[-1]).float()
    xn = v * (1 / (v.square().mean(-1, keepdim=True) + 1e-6).sqrt()) * (1 + norm.float())
    if quantized:
        xn = xn.bfloat16().float()

    def linear(a, q, amax):
        if not quantized:
            w = q.float() * (amax.float() / 127).repeat_interleave(32, dim=1)
            return fn.linear(a, w)
        groups = a.unflatten(1, (-1, 32))
        peak = groups.abs().amax(-1, keepdim=True)
        codes = (groups / peak.clamp_min(1e-30) * 127).round().int()
        weights = q.int().unflatten(1, (-1, 32))
        dots = (codes[:, None] * weights).sum(-1, dtype=torch.int32)
        scales = (peak.squeeze(-1)[:, None] * (1 / 16129)) * amax.float()
        return (dots * scales).sum(-1)

    flat = xn.flatten(1)
    lo = fn.silu(linear(flat, dq, ds) / 4)
    gates = linear(lo, uq, us).sigmoid().reshape_as(xn)
    mixed = (xn * gates).mean(1)
    inject = None if iq is None else linear(flat, iq, ins) / 4
    return mixed.bfloat16() if quantized else mixed, inject


def _check_w8a8_mix(result, expected):
    for actual, ref in zip(result, expected, strict=True):
        if ref is None:
            assert actual is None
        else:
            assert actual.shape == ref.shape
            error = (actual.cpu().float() - ref.float()).norm() / ref.float().norm()
            assert error < 1e-2, error


@pytest.mark.parametrize("m", [1, 2, 4, 6, 8, 16])
@pytest.mark.parametrize("per_stream", [False, True])
@pytest.mark.parametrize("inject", [False, True])
def test_w8a8_mix_cpu(m, per_stream, inject):
    args = _w8a8_mix_case(m, per_stream, inject)
    expected = _w8a8_mix_reference(args, quantized=True)
    actual = qwen4_hc_pre_mix_w8a8_g32_cpu(*args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(qwen4_hc_pre_mix_w8a8_g32(*args), expected, rtol=0, atol=0)
    _check_w8a8_mix(actual, _w8a8_mix_reference(args, quantized=False))


@pytest.mark.parametrize("per_stream", [False, True])
def test_w8a8_mix_production_width(per_stream):
    logits, references = [], []
    for m in (1, 2, 4, 6, 8, 16):
        args = _w8a8_mix_case(m, per_stream, True, d=2048)
        actual = qwen4_hc_pre_mix_w8a8_g32_cpu(*args)
        torch.testing.assert_close(actual, _w8a8_mix_reference(args, quantized=True), rtol=0, atol=0)
        mixed, inject = _w8a8_mix_reference(args, quantized=False)
        _check_w8a8_mix((actual[0],), (mixed,))
        # Measure injection over the batch suite since a single token has only four logits.
        logits.append(actual[1])
        references.append(inject)
    _check_w8a8_mix((torch.cat(logits),), (torch.cat(references),))


def test_w8a8_mix_validation():
    args = _w8a8_mix_case(1, True, True)
    x, norm, dq, ds, uq, us, iq, ins = args
    for i, bad in enumerate((x.float(), norm[:2], dq.byte(), ds[:, :-1], uq.t(), us.int(), iq[:3], ins[:, :1])):
        with pytest.raises(ValueError):
            qwen4_hc_pre_mix_w8a8_g32(*args[:i], bad, *args[i + 1:])
    for i in (6, 7):
        with pytest.raises(ValueError, match="both injection"):
            qwen4_hc_pre_mix_w8a8_g32(*args[:i], None, *args[i + 1:])
    for m in (0, 17):
        with pytest.raises(ValueError, match=r"1\.\.16"):
            qwen4_hc_pre_mix_w8a8_g32(x.expand(1, m, -1, -1), *args[1:])
    with pytest.raises(ValueError, match="rank"):
        qwen4_hc_pre_mix_w8a8_g32(x, norm, dq[:-1], *args[3:])
    with pytest.raises(ValueError, match="BF16"):
        qwen4_hc_pre_mix_w8a8_g32(*args, hc_count=2)


@_SKIP_NO_CUDA
@pytest.mark.parametrize("m", [1, 2, 4, 6, 8, 16])
@pytest.mark.parametrize("per_stream", [False, True])
@pytest.mark.parametrize("inject", [False, True])
def test_w8a8_mix_graph(m, per_stream, inject):
    args = _w8a8_mix_case(m, per_stream, inject, d=2048)
    expected = qwen4_hc_pre_mix_w8a8_g32_cpu(*args)
    inputs = tuple(t.cuda() if t is not None else None for t in args)
    _check_w8a8_mix(qwen4_hc_pre_mix_w8a8_g32(*inputs), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = qwen4_hc_pre_mix_w8a8_g32(*inputs)
    assert result[0].dtype == torch.bfloat16
    if inject:
        assert result[1].dtype == torch.float32
    graph.replay()
    _check_w8a8_mix(result, expected)
    inputs[0].zero_()
    graph.replay()
    for t in result:
        if t is not None:
            assert torch.count_nonzero(t).item() == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_SKIP_NO_CUDA)])
@pytest.mark.parametrize("per_stream", [False, True])
def test_w8a8_mix_partial_warps(device, per_stream):
    args = _w8a8_mix_case(3, per_stream, True, d=136, r=160)
    args[0][:, :, 0].zero_()
    expected = _w8a8_mix_reference(args, quantized=True)
    result = qwen4_hc_pre_mix_w8a8_g32(*(t.to(device) for t in args))
    _check_w8a8_mix(result, expected)


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("arch", ["sm_75", "sm_86", "sm_89", "sm_120", "sm_120a"])
def test_w8a8_mix_offline(rows, arch):
    src = _w8a8_mix_source(rows)
    audit = static_audit_nvrtc_source(src)
    assert audit["clean"] and audit["header_free"]
    try:
        lib = _load_nvrtc_lib()
    except (RuntimeError, OSError):
        pytest.skip("Offline NVRTC library unavailable")
    ptx, log = nvrtc_compile_to_ptx(src, "hc_pre_mix_w8a8_g32.cu", arch, nvrtc=lib, verbose_ptxas=True)
    assert verify_spill_log(log, _W8A8_MIX_KERNELS, strict_zero_spill=True)
    assert not any(audit_ptx_text(ptx).values()) and ".local" not in ptx
    for name in ("hc_w8a8_down_dp4a", "hc_w8a8_up_dp4a_mix"):
        body = ptx.split(".entry " + name, 1)[1].split(".entry", 1)[0]
        assert "dp4a.s32.s32" in body and "ld.global.v4" in body
