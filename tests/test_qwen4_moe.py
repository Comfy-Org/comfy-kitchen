# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 expert activation, projection and residual fusion."""

import pytest
import torch
import torch.nn.functional as fn

from comfy_kitchen.backends.nvrtc import nvfp4_moe_kernels as moe
from comfy_kitchen.backends.nvrtc import qwen4_decode_glue_kernels as glue
from comfy_kitchen.backends.nvrtc import runtime
from comfy_kitchen.registry import registry

_ROWS = (1, 4, 8, 16)
_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not runtime.probe_nvrtc_available()[0], reason="CUDA and NVRTC required"
)


@pytest.mark.parametrize("arch", ("sm_75", "sm_86", "sm_89", "sm_120"))
@pytest.mark.parametrize("module", ("glue", "moe"))
def test_offline_nvrtc(arch, module):
    try:
        lib = runtime._load_nvrtc_lib()
    except (RuntimeError, OSError):
        pytest.skip("Offline NVRTC library unavailable")
    if module == "glue":
        src, names = glue.QWEN4_DECODE_GLUE_SRC, glue.QWEN4_DECODE_GLUE_KERNELS
    else:
        src, names = moe.NVFP4_MOE_NVRTC_SRC, moe.NVFP4_MOE_KERNEL_NAMES
    assert runtime.static_audit_nvrtc_source(src)["clean"]
    ptx, log = runtime.nvrtc_compile_to_ptx(src, module + ".cu", arch, nvrtc=lib, verbose_ptxas=True)
    assert not any(runtime.audit_ptx_text(ptx).values()) and ".local" not in ptx
    assert all(f"Function properties for {name}" in log for name in names), log
    for field in ("stack frame", "spill stores", "spill loads"):
        assert log.count(f"bytes {field}") >= len(names), log
    assert runtime.parse_max_spill_bytes(log) == 0, log


@pytest.mark.parametrize("m", _ROWS)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
@pytest.mark.parametrize("shared", (False, True))
def test_moe_swiglu_quant_g32(m, dtype, shared):
    rows = m if shared else m * 8
    gu = torch.randn(rows, 192, dtype=dtype)
    gu[0, :32] = 0
    gate, up = gu.chunk(2, dim=-1)
    y = (fn.silu(gate.float()) * up.float()).reshape(rows, 3, 32)
    amax = y.abs().amax(-1)
    expected = (y / amax.clamp_min(1e-30).unsqueeze(-1) * 127).round().to(torch.int8)
    quant = registry.get_implementation("qwen4_moe_swiglu_quant_g32", backend="nvrtc_cpu")
    q, scales = quant(gu, int8_weights=shared)
    assert q.dtype == torch.int8 and scales.dtype == torch.float32
    assert torch.equal(q, expected.flatten(1))
    assert (scales - amax / (127**2 if shared else 127)).abs().max() < 1e-4
    if shared:
        split_q, split_sc = quant(gate, up, int8_weights=True)
        assert torch.equal(split_q, q) and torch.equal(split_sc, scales)


def _postmix_inputs(m, dtype):
    h = 97
    slots = torch.randperm(m * 8, dtype=torch.int32).view(m, 8)
    slots[0, :2] = torch.tensor([-1, m * 8])
    return (
        torch.randn(m * 8, h, dtype=torch.bfloat16),
        slots,
        torch.randn(m, 8).softmax(-1).to(dtype),
        torch.randn(m, h, dtype=torch.bfloat16),
        torch.randn(m, dtype=dtype),
        torch.randn(1, m, 4, h, dtype=torch.bfloat16),
        torch.randn(1, m, 4, dtype=dtype),
    )


@pytest.mark.parametrize("m", _ROWS)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_moe_shared_hc_postmix(m, dtype):
    args = _postmix_inputs(m, dtype)
    down, slots, weights, shared, gate, residual, inject = args
    valid = (slots >= 0) & (slots < len(down))
    routed = torch.zeros_like(shared, dtype=torch.float32)
    routed.index_add_(0, torch.where(valid)[0], down[slots[valid]].float() * weights[valid].float()[:, None])
    mixed = routed.bfloat16() + shared * gate.float().sigmoid().bfloat16()[:, None]
    scale = (2 * inject.float().sigmoid()).bfloat16()
    expected = (residual.float() + mixed.float()[None, :, None] * scale.float().unsqueeze(-1)).bfloat16()
    postmix = registry.get_implementation("qwen4_moe_shared_hc_postmix", backend="nvrtc_cpu")
    result = postmix(*args, out=residual)
    assert result is residual
    assert (result.float() - expected.float()).abs().max() < 1e-4


def test_postmix_skips_invalid_rows():
    down, slots, weights, shared, gate, x, inject = _postmix_inputs(1, torch.float32)
    down.fill_(float("nan"))
    slots.fill_(-1)
    shared.zero_()
    out = glue.qwen4_moe_shared_hc_postmix_cpu(down, slots, weights, shared, gate, x, inject)
    assert torch.equal(out, x)


def test_invalid_shapes():
    with pytest.raises(ValueError, match="multiple of 32"):
        glue.qwen4_moe_swiglu_quant_g32_cpu(torch.empty(1, 66))
    with pytest.raises(ValueError, match="tokens"):
        glue.qwen4_moe_shared_hc_postmix_cpu(*_postmix_inputs(17, torch.float32))


@pytest.mark.parametrize("m", _ROWS)
@pytest.mark.parametrize("k", (512, 1152))
@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda", marks=_cuda)))
def test_quantized_down_projection(m, k, device):
    gu = torch.randn(m, 2 * k, dtype=torch.bfloat16)
    q, scales = glue.qwen4_moe_swiglu_quant_g32_cpu(gu)
    qdata = torch.randint(256, (2, 8, k // 2), dtype=torch.uint8)
    blocks = torch.ones(2, 8, k // 16, dtype=torch.float8_e4m3fn)
    glob = torch.tensor([0.03125, 0.0625])
    ids = torch.tensor([1] if m == 1 else [1, 0], dtype=torch.int32)
    offsets = None if m == 1 else torch.tensor([0, 1, m], dtype=torch.int32, device=device)
    weights = moe._dequant_nvfp4_ref(qdata, blocks, glob)
    activations = (q.view(m, -1, 32).float() * scales.unsqueeze(-1)).view(m, k)
    expected = torch.stack([weights[int(i == 0)] @ activations[i] for i in range(m)])
    project = registry.get_implementation("nvfp4_moe_grouped_dp4a_ws", backend=f"nvrtc_{device}")
    args = (q.view(torch.int32), scales, qdata, blocks, glob, ids)
    result = project(*(t.to(device) for t in args), expert_offsets=offsets)
    assert (result.cpu() - expected).abs().max() < 1e-4


@_cuda
@pytest.mark.parametrize("m", _ROWS)
def test_fused_cuda_matches_separate_ops(m):
    args = tuple(t.cuda() for t in _postmix_inputs(m, torch.float32))
    down, slots, weights, shared, gate, x, inject = args
    block = glue.qwen4_moe_weighted_scatter_bf16_cuda(down, slots, weights, shared_out=shared, shared_gate=gate)
    expected = glue.qwen4_hc_post_combine_bf16_cuda(x, block.unsqueeze(0), inject)
    result = glue.qwen4_moe_shared_hc_postmix_cuda(*args, out=x)
    assert torch.equal(result, expected)
    gu = torch.randn(m * 8, 1024, dtype=torch.bfloat16)
    q, scales = glue.qwen4_moe_swiglu_quant_g32_cuda(gu.cuda())
    ref_q, ref_scales = glue.qwen4_moe_swiglu_quant_g32_cpu(gu)
    assert torch.equal(q.cpu(), ref_q)
    assert (scales.cpu() - ref_scales).abs().max() < 1e-4
