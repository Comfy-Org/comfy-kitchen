# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

import triton
import triton.language as tl
from comfy_kitchen.backends._modulation import adaln_prep_modulation


@triton.jit
def _adaln_fwd_kernel(
    x_ptr, scale_ptr, shift_ptr, y_ptr,
    d,
    scale_group, shift_group,
    stride_xr, stride_sr, stride_shr, stride_yr,
    eps,
    block_d: tl.constexpr,
    dtype: tl.constexpr,
    subtract_mean: tl.constexpr,
    use_int64: tl.constexpr = False,
):
    row = tl.program_id(0)
    if use_int64:
        row = row.to(tl.int64)
    x_base  = row * stride_xr
    # scale/shift are passed in distinct-row form and broadcast over contiguous
    # blocks of `*_group` output rows, mirroring the CUDA kernel (row / group).
    s_base  = (row // scale_group) * stride_sr
    sh_base = (row // shift_group) * stride_shr
    y_base  = row * stride_yr

    # Pass 1: mean + variance in one pass (accumulate sum and sum-of-squares),
    # so a single reduction yields both — matching the fused CUDA kernel.
    # RMSNorm (subtract_mean=False) pins the mean to 0, so the normalize pass
    # below is shared: it is LayerNorm with mean == 0.
    sum_acc   = tl.zeros([block_d], dtype=tl.float32)
    sumsq_acc = tl.zeros([block_d], dtype=tl.float32)
    for off in range(0, d, block_d):
        cols = off + tl.arange(0, block_d)
        mask = cols < d
        x = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0).to(tl.float32)
        if subtract_mean:
            sum_acc += x
        sumsq_acc += x * x
    if subtract_mean:
        mean = tl.sum(sum_acc) / d
        # var = E[x^2] - mean^2, clamped against tiny negative rounding for
        # (near-)constant rows before the rsqrt.
        var  = tl.sum(sumsq_acc) / d - mean * mean
        rstd = tl.rsqrt(tl.maximum(var, 0.0) + eps)
    else:
        mean = 0.0
        rstd = tl.rsqrt(tl.sum(sumsq_acc) / d + eps)

    # Pass 2: normalize + modulate.
    for off in range(0, d, block_d):
        cols = off + tl.arange(0, block_d)
        mask = cols < d
        x  = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(scale_ptr + s_base + cols, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + sh_base + cols, mask=mask, other=0.0).to(tl.float32)
        out = (x - mean) * rstd * (1.0 + sc) + sh
        tl.store(y_ptr + y_base + cols, out.to(dtype), mask=mask)


def _adaln_needs_int64(
    n: int,
    d: int,
    scale_group: int,
    shift_group: int,
    stride_xr: int,
    stride_sr: int,
    stride_shr: int,
    stride_yr: int,
) -> bool:
    if n <= 0 or d <= 0:
        return False
    int32_max = (1 << 31) - 1
    max_row = n - 1
    max_s_row = max_row // max(scale_group, 1)
    max_sh_row = max_row // max(shift_group, 1)
    max_col = d - 1
    return (
        max_row * abs(stride_xr) + max_col > int32_max
        or max_s_row * abs(stride_sr) + max_col > int32_max
        or max_sh_row * abs(stride_shr) + max_col > int32_max
        or max_row * abs(stride_yr) + max_col > int32_max
    )


def _adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float,
           subtract_mean: bool) -> torch.Tensor:
    orig_shape = x.shape
    d = x.shape[-1]
    n = x.numel() // d

    x_flat = x.reshape(n, d)
    if not x_flat.is_contiguous():
        x_flat = x_flat.contiguous()

    # Broadcast scale/shift to distinct rows + a per-row group, avoiding the
    # expand+copy materialization (matches the CUDA backend).
    scale_flat, scale_group = adaln_prep_modulation(scale, x, n, d)
    shift_flat, shift_group = adaln_prep_modulation(shift, x, n, d)

    out = torch.empty_like(x_flat)
    block_d = min(triton.next_power_of_2(d), 4096)

    dtype_map = {
        torch.float32: tl.float32,
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
    }
    dtype = dtype_map.get(x.dtype, tl.bfloat16)

    stride_xr = x_flat.stride(0)
    stride_sr = scale_flat.stride(0)
    stride_shr = shift_flat.stride(0)
    stride_yr = out.stride(0)
    use_int64 = _adaln_needs_int64(
        n,
        d,
        scale_group,
        shift_group,
        stride_xr,
        stride_sr,
        stride_shr,
        stride_yr,
    )

    _adaln_fwd_kernel[(n,)](
        x_flat, scale_flat, shift_flat, out,
        d,
        scale_group, shift_group,
        stride_xr, stride_sr, stride_shr, stride_yr,
        eps,
        block_d=block_d,
        dtype=dtype,
        subtract_mean=subtract_mean,
        use_int64=use_int64,
    )
    return out.reshape(orig_shape)


def adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """layernorm(x) * (1 + scale) + shift"""
    return _adaln(x, scale, shift, eps, subtract_mean=True)


def rms_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """rmsnorm(x) * (1 + scale) + shift"""
    return _adaln(x, scale, shift, eps, subtract_mean=False)
