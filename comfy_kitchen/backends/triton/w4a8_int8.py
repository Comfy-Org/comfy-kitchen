# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton AsymW4A8Int8 linear (AMD/CUDA) -- the accelerated path where the compiled
CUDA backend is unavailable. A fused kernel dequantizes int4->grouped int8 in one launch
(matching CUDA), feeding the Triton INT8 GEMM.
"""
from __future__ import annotations

import torch

import triton
import triton.language as tl
from comfy_kitchen.backends.eager.w4a8_int8 import (
    _w4a8_geometry,
    validate_w4a8_operands,
)
from comfy_kitchen.backends.eager.w4a8_int8 import (
    w4a8_int8_linear as eager_w4a8_int8_linear,
)
from comfy_kitchen.backends._activations import apply_input_act, apply_residual
from triton.language.extra import libdevice

from .quantization import int8_linear


@triton.jit
def _dequant_int4_grouped_to_int8_kernel(
    qdata_ptr,   # [n, k*bits/8] int8 storage of bit planes: 4/5/6 bits a nibble plane (even col=low
                 # nibble, odd=high); 6 bits then a k/4-byte 2-bit plane of the top 2 bits (col c:
                 # byte c//4, bit 2*(c%4)); 5 bits a k/8-byte 1-bit plane of the top bit (byte c//8,
                 # bit c%8); 3 bits a k/4-byte 2-bit plane of the low 2 bits then the 1-bit plane
    srel_ptr,    # [n, groups] fp32 per-group scale (fp8 decoded to fp32 by the wrapper)
    cb_ptr,      # [16] (4-bit) or [8] (3-bit) fp32 codebook (unused when has_cb is False)
    out_ptr,     # [n, k] int8 output
    n, k, group_size,
    stride_qn, stride_qk,
    stride_sn, stride_sg,
    stride_on, stride_ok,
    has_cb: tl.constexpr,
    bits: tl.constexpr,
    block_n: tl.constexpr,
    block_kh: tl.constexpr,  # packed byte-columns per tile (each -> 2 output columns)
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_half = k // 2

    rows = pid_n * block_n + tl.arange(0, block_n)          # [block_n]
    bcols = pid_k * block_kh + tl.arange(0, block_kh)       # [block_kh] output column PAIRS (2b, 2b+1)
    m = (rows[:, None] < n) & (bcols[None, :] < k_half)     # [block_n, block_kh]

    if bits == 3:
        # pair b -> 2-bit-plane byte b//2 at bits 4*(b%2) (+2); 1-bit-plane byte k//4 + b//4 at bits 2*(b%4) (+1)
        lob = tl.load(qdata_ptr + rows[:, None] * stride_qn + (bcols >> 1)[None, :] * stride_qk,
                      mask=m, other=0).to(tl.int32) & 0xFF
        sh2 = (4 * (bcols & 1))[None, :]
        low = (lob >> sh2) & 0x3
        high = (lob >> (sh2 + 2)) & 0x3
        hib = tl.load(qdata_ptr + rows[:, None] * stride_qn + (k // 4 + (bcols >> 2))[None, :] * stride_qk,
                      mask=m, other=0).to(tl.int32) & 0xFF
        sh1 = (2 * (bcols & 3))[None, :]
        low = low | (((hib >> sh1) & 0x1) << 2)
        high = high | (((hib >> (sh1 + 1)) & 0x1) << 2)
    else:
        byte = tl.load(qdata_ptr + rows[:, None] * stride_qn + bcols[None, :] * stride_qk,
                       mask=m, other=0).to(tl.int32) & 0xFF
        low = byte & 0xF
        high = (byte >> 4) & 0xF
        if bits == 6:
            # byte col b -> output cols 2b, 2b+1 -> high-plane byte b//2, bits 4*(b%2) (+2)
            hib = tl.load(qdata_ptr + rows[:, None] * stride_qn + (k_half + (bcols >> 1))[None, :] * stride_qk,
                          mask=m, other=0).to(tl.int32) & 0xFF
            sh = (4 * (bcols & 1))[None, :]
            low = low | (((hib >> sh) & 0x3) << 4)
            high = high | (((hib >> (sh + 2)) & 0x3) << 4)
        if bits == 5:
            # byte col b -> output cols 2b, 2b+1 -> 1-bit-plane byte b//4, bits 2*(b%4) (+1)
            hib = tl.load(qdata_ptr + rows[:, None] * stride_qn + (k_half + (bcols >> 2))[None, :] * stride_qk,
                          mask=m, other=0).to(tl.int32) & 0xFF
            sh = (2 * (bcols & 3))[None, :]
            low = low | (((hib >> sh) & 0x1) << 4)
            high = high | (((hib >> (sh + 1)) & 0x1) << 4)

    # even group_size => a byte's two nibbles share a group -> one scale load per byte
    grp = (2 * bcols) // group_size                         # [block_kh]
    s = tl.load(srel_ptr + rows[:, None] * stride_sn + grp[None, :] * stride_sg,
                mask=m, other=0.0)                          # [block_n, block_kh] fp32

    if has_cb:
        v_low = tl.load(cb_ptr + low)                       # gather (indices 0..15, or 0..7 at 3 bits)
        v_high = tl.load(cb_ptr + high)
    else:
        v_low = (low - (1 << (bits - 1))).to(tl.float32)    # uniform, zero point mid-range
        v_high = (high - (1 << (bits - 1))).to(tl.float32)

    # nearbyint (round-half-to-even) replaces rint for ROCm compatibility: the
    # HIP libdevice mapping covers nearbyint but not rint. Both share the
    # default FP rounding mode, so results are identical.
    q_low = tl.clamp(libdevice.nearbyint(v_low * s), -127.0, 127.0).to(tl.int8)
    q_high = tl.clamp(libdevice.nearbyint(v_high * s), -127.0, 127.0).to(tl.int8)

    tl.store(out_ptr + rows[:, None] * stride_on + (2 * bcols)[None, :] * stride_ok, q_low, mask=m)
    tl.store(out_ptr + rows[:, None] * stride_on + (2 * bcols + 1)[None, :] * stride_ok, q_high, mask=m)


def _dequant_int4_grouped_to_int8(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    codebook: torch.Tensor | None,
    group_size: int,
) -> torch.Tensor:
    """Fused Triton int3/int4/int5/int6 -> grouped int8: round(clamp(level(q) * s_rel, -127, 127))."""
    n, k, bits = _w4a8_geometry(qdata, s_rel, group_size)
    k_half = k // 2
    qi = qdata.contiguous()
    srel_f = s_rel.float().contiguous()  # decode fp8 scale to fp32 (small tensor)
    has_cb = codebook is not None
    cb = (codebook.float().contiguous() if has_cb
          else torch.empty(16, device=qdata.device, dtype=torch.float32))
    out = torch.empty(n, k, dtype=torch.int8, device=qdata.device)

    block_n, block_kh = 32, 128
    grid = (triton.cdiv(n, block_n), triton.cdiv(k_half, block_kh))
    _dequant_int4_grouped_to_int8_kernel[grid](
        qi, srel_f, cb, out,
        n, k, group_size,
        qi.stride(0), qi.stride(1),
        srel_f.stride(0), srel_f.stride(1),
        out.stride(0), out.stride(1),
        has_cb=has_cb, bits=bits, block_n=block_n, block_kh=block_kh,
    )
    return out


def w4a8_int8_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor | None = None,
    correction: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    out_dtype: torch.dtype = torch.bfloat16,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x @ W.T + bias`` for AsymW4A8Int8 via the fused Triton dequant + INT8 GEMM."""
    if residual is not None:
        return apply_residual(
            w4a8_int8_linear(
                x, qdata, s_rel, s_channel, codebook, correction, bias, group_size,
                convrot_groupsize, out_dtype, input_act, input_act_weight,
                input_act_eps,
            ),
            residual,
            residual_scale,
        )
    x = apply_input_act(x, input_act, input_act_weight, input_act_eps)
    _n, k, _bits = validate_w4a8_operands(
        qdata,
        s_rel,
        s_channel,
        codebook,
        correction,
        group_size,
        convrot_groupsize,
    )
    if x.shape[-1] != k:
        raise ValueError(f"Input K={x.shape[-1]} does not match qdata K={k}")
    if correction is not None:
        return eager_w4a8_int8_linear(
            x,
            qdata,
            s_rel,
            s_channel,
            codebook=codebook,
            correction=correction,
            bias=bias,
            group_size=group_size,
            convrot_groupsize=convrot_groupsize,
            out_dtype=out_dtype,
        )

    int8_w = _dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size)
    return int8_linear(
        x, int8_w, s_channel, bias=bias, out_dtype=out_dtype,
        convrot=True, convrot_groupsize=convrot_groupsize,
    )
