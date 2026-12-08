# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apple Silicon MPS backend.

This backend is intentionally optional and introduces zero hard dependencies on
non-Apple platforms. On macOS with Apple Silicon MPS:

- ``fp16_conv3d`` / ``fp16_conv3d_out`` bridge ``channels_last_3d`` (NDHWC)
  tensors zero-copy via DLPack into MLX Metal Winograd convolutions when
  ``mlx`` is installed, and fall back to temporal-folded/sliced ``F.conv2d``
  otherwise.
- ``int8_linear`` routes eligible shapes (``N % 32 == 0`` and ``K % 32 == 0``)
  to PyTorch's native MPS ``torch._weight_int8pack_mm`` kernel and falls back
  to dequantized ``F.linear`` for other shapes, avoiding ``aten::_int_mm``
  ``NotImplementedError`` crashes on MPS.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional

from comfy_kitchen.backends._activations import (
    apply_input_act as _apply_input_act,
)
from comfy_kitchen.backends._activations import (
    apply_residual as _apply_residual,
)
from comfy_kitchen.constraints import (
    ExactDims,
    FunctionConstraints,
    ParamConstraint,
)
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation

__all__ = [
    "fp16_conv3d",
    "fp16_conv3d_out",
    "int8_linear",
]

_CL3D = torch.channels_last_3d
_MPS_AVAILABLE = False
_MLX_AVAILABLE = False
_MPS_ERROR: str | None = None
_mx = None

try:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        _MPS_AVAILABLE = True
        try:
            import mlx.core as _mx_mod

            # Verify zero-copy MPS <-> MLX DLPack works on this PyTorch + MLX pair.
            _probe = torch.zeros((1, 4), device="mps", dtype=torch.float16)
            torch.mps.synchronize()
            _m = _mx_mod.from_dlpack(_probe)
            _mx_mod.eval(_m)
            _back = torch.from_dlpack(_m)
            if _back.device.type == "mps":
                _mx = _mx_mod
                _MLX_AVAILABLE = True
            del _probe, _m, _back
        except Exception:
            _mx = None
            _MLX_AVAILABLE = False
    else:
        _MPS_ERROR = "Apple Silicon MPS device is not available"
except Exception as exc:
    _MPS_ERROR = f"MPS initialization check failed: {exc}"


def _pointwise_conv3d_ndhwc(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    residual: Tensor | None,
) -> Tensor:
    # (N, C_in, D, H, W) -> (N, D, H, W, C_in) zero-copy when already channels_last_3d
    x_ndhwc = x.contiguous(memory_format=_CL3D).permute(0, 2, 3, 4, 1)
    w_2d = weight.reshape(weight.shape[0], weight.shape[1])
    y_ndhwc = functional.linear(x_ndhwc, w_2d, bias)
    out = y_ndhwc.permute(0, 4, 1, 2, 3)
    if residual is not None:
        out = out + residual
    return out.contiguous(memory_format=_CL3D)


def _mlx_fp16_conv3d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    residual: Tensor | None,
    stride: list[int],
) -> Tensor:
    mx = _mx
    n, c_in, d, h, w = x.shape
    c_out, _, kt, kh, kw = weight.shape
    sd, sh, sw = stride

    # channels_last_3d has NDHWC storage order, so permute(0, 2, 3, 4, 1) is contiguous zero-copy.
    x_ndhwc = x.contiguous(memory_format=_CL3D).permute(0, 2, 3, 4, 1)
    w_ndhwc = weight.contiguous(memory_format=_CL3D).permute(0, 2, 3, 4, 1)
    b_c = bias.contiguous() if bias is not None else None
    d_out = (d - kt) // sd + 1
    h_out = (h - kh) // sh + 1
    w_out = (w - kw) // sw + 1
    fuse_residual = residual is not None and residual.shape == (n, c_out, d_out, h_out, w_out)
    r_ndhwc = (
        residual.contiguous(memory_format=_CL3D).permute(0, 2, 3, 4, 1)
        if fuse_residual
        else None
    )

    # Synchronize PyTorch's MPS command queue before MLX reads the shared Metal buffers.
    torch.mps.synchronize()
    x_mx = mx.from_dlpack(x_ndhwc)
    w_mx = mx.from_dlpack(w_ndhwc)

    # For 3x3x3 unit-stride convolutions with moderate spatial/channel sizes, folding
    # the temporal kernel into channels hits MLX's fast 2D Winograd Metal kernel.
    if (
        kt == 3
        and kh == 3
        and kw == 3
        and sd == 1
        and sh == 1
        and sw == 1
        and d >= 3
        and c_in <= 512
        and h * w <= 240 * 432
    ):
        d_out = d - 2
        x_cat = mx.concatenate([x_mx[:, :-2], x_mx[:, 1:-1], x_mx[:, 2:]], axis=-1)
        x_2d = x_cat.reshape(n * d_out, h, w, 3 * c_in)
        w_2d = mx.transpose(w_mx, (0, 2, 3, 1, 4)).reshape(c_out, 3, 3, 3 * c_in)
        y = mx.conv2d(x_2d, w_2d, stride=(1, 1), padding=(0, 0))
        y = y.reshape(n, d_out, y.shape[1], y.shape[2], c_out)
    else:
        y = mx.conv3d(x_mx, w_mx, stride=(sd, sh, sw), padding=(0, 0, 0))

    if b_c is not None:
        y = y + mx.from_dlpack(b_c)
    if r_ndhwc is not None:
        y = y + mx.from_dlpack(r_ndhwc)

    mx.eval(y)
    # Zero-copy return as a channels_last_3d MPS tensor.
    out = torch.from_dlpack(y).permute(0, 4, 1, 2, 3)
    if residual is not None and not fuse_residual:
        out = (out + residual).contiguous(memory_format=_CL3D)
    return out


def _torch_folded_conv3d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    residual: Tensor | None,
    stride: list[int],
) -> Tensor:
    sd, sh, sw = stride
    n, c_in, d, h, w = x.shape
    c_out, _, kt, kh, kw = weight.shape

    if sd == 1 and kt > 1 and d >= kt:
        d_out = d - kt + 1
        if x.numel() * kt > 48_000_000:
            # 1x-memory temporal-sliced Conv2d for large feature maps.
            out_2d: Tensor | None = None
            for t in range(kt):
                xt = x[:, :, t : t + d_out, :, :].permute(0, 2, 1, 3, 4).reshape(n * d_out, c_in, h, w)
                wt = weight[:, :, t, :, :]
                bt = bias if t == 0 else None
                yt = functional.conv2d(xt, wt, bt, stride=(sh, sw))
                out_2d = yt if out_2d is None else out_2d.add_(yt)
            assert out_2d is not None
            out = out_2d.reshape(n, d_out, c_out, out_2d.shape[-2], out_2d.shape[-1]).permute(0, 2, 1, 3, 4)
        else:
            x_u = x.unfold(2, kt, 1)  # (N, C_in, D_out, H, W, kt)
            x_2d = x_u.permute(0, 2, 1, 5, 3, 4).reshape(n * d_out, c_in * kt, h, w)
            w_2d = weight.reshape(c_out, c_in * kt, kh, kw)
            y_2d = functional.conv2d(x_2d, w_2d, bias, stride=(sh, sw))
            out = y_2d.reshape(n, d_out, c_out, y_2d.shape[-2], y_2d.shape[-1]).permute(0, 2, 1, 3, 4)
    else:
        out = functional.conv3d(x, weight, bias, stride=stride)

    if residual is not None:
        out = out + residual
    return out.contiguous(memory_format=_CL3D)


def fp16_conv3d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    residual: Tensor | None,
    stride: list[int],
) -> Tensor:
    """Zero-padded 3D convolution with optional residual add on Apple Silicon MPS."""
    if min(stride) < 1:
        raise RuntimeError(f"fp16_conv3d: stride must be >= 1, got {stride}")

    _n, c_in, d, h, w = x.shape
    _c_out, w_c_in, kt, kh, kw = weight.shape
    if kt == 1 and kh == 1 and kw == 1 and stride == [1, 1, 1]:
        return _pointwise_conv3d_ndhwc(x, weight, bias, residual)

    if (
        _MLX_AVAILABLE
        and _mx is not None
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
        and (bias is None or bias.dtype == x.dtype)
        and (residual is None or residual.dtype == x.dtype)
        and c_in == w_c_in
        and d >= kt
        and h >= kh
        and w >= kw
    ):
        return _mlx_fp16_conv3d(x, weight, bias, residual, stride)

    return _torch_folded_conv3d(x, weight, bias, residual, stride)


def fp16_conv3d_out(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    residual: Tensor | None,
    stride: list[int],
    out: Tensor,
) -> None:
    """``fp16_conv3d`` written into ``out`` (an NDHWC-ordered tensor or view)."""
    out.copy_(fp16_conv3d(x, weight, bias, residual, stride))


def int8_linear(
    x: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    bias: Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = False,
    convrot_groupsize: int = 256,
    input_act: str | None = None,
    input_act_weight: Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: Tensor | None = None,
    residual_scale: Tensor | None = None,
) -> Tensor:
    """INT8 weight linear layer on Apple Silicon MPS.

    Uses PyTorch's native MPS ``torch._weight_int8pack_mm`` when input is FP16/BF16
    and ``(N, K)`` are multiples of 32, and falls back to dequantized ``F.linear``
    otherwise so MPS never fails with ``NotImplementedError: aten::_int_mm``.
    """
    x = _apply_input_act(x, input_act, input_act_weight, input_act_eps)
    if x.shape[-1] != weight.shape[-1]:
        raise ValueError(
            f"Input and weight inner dimensions must match, got {x.shape[-1]} and {weight.shape[-1]}"
        )

    weight = weight.to(device=x.device).contiguous()
    weight_scale = weight_scale.to(device=x.device, dtype=torch.float32).reshape(-1)
    n, k = weight.shape
    if weight_scale.numel() not in (1, n):
        raise ValueError(
            f"INT8 weight scale must be scalar or per-output-channel, got {tuple(weight_scale.shape)} "
            f"for weight shape {tuple(weight.shape)}"
        )

    if convrot:
        if k % convrot_groupsize != 0:
            raise ValueError(
                f"ConvRot group size {convrot_groupsize} does not divide input features {k}"
            )
        h = _build_hadamard(convrot_groupsize, device=x.device, dtype=x.dtype)
        x = _rotate_activation(x, h, convrot_groupsize)

    orig_shape = x.shape
    x_2d = x.reshape(-1, k).contiguous()

    scales_safe_for_packed = x_2d.dtype != torch.float16 or not bool(
        ((weight_scale.abs() > 0) & (weight_scale.abs() < torch.finfo(torch.float16).tiny))
        .any()
        .item()
    )
    if (
        x_2d.dtype in (torch.float16, torch.bfloat16)
        and n % 32 == 0
        and k % 32 == 0
        and scales_safe_for_packed
        and hasattr(torch, "_weight_int8pack_mm")
    ):
        scales_n = (
            weight_scale.expand(n).to(dtype=x_2d.dtype).contiguous()
            if weight_scale.numel() == 1
            else weight_scale.to(dtype=x_2d.dtype).contiguous()
        )
        result = torch._weight_int8pack_mm(x_2d, weight, scales_n)
        if result.dtype != out_dtype:
            result = result.to(out_dtype)
    else:
        w_deq = weight.float() * weight_scale.reshape(-1, 1)
        result = functional.linear(x_2d.float(), w_deq).to(out_dtype)

    if bias is not None:
        result = result + bias.to(device=result.device, dtype=result.dtype).reshape(1, -1)

    result = result.reshape(*orig_shape[:-1], n)
    return _apply_residual(result, residual, residual_scale)


def _build_constraints() -> dict[str, FunctionConstraints]:
    mps_devices = frozenset({"mps"})
    half_floats = frozenset({torch.float16, torch.bfloat16})
    standard_floats = frozenset({torch.float32, torch.float16, torch.bfloat16})

    conv3d_params = {
        "x": ParamConstraint(dtypes=half_floats, shape_rules=(ExactDims(5),)),
        "weight": ParamConstraint(dtypes=half_floats, shape_rules=(ExactDims(5),)),
        "bias": ParamConstraint(dtypes=half_floats | {type(None)}),
        "residual": ParamConstraint(dtypes=half_floats | {type(None)}),
    }
    return {
        "fp16_conv3d": FunctionConstraints(
            params=conv3d_params,
            default_devices=mps_devices,
        ),
        "fp16_conv3d_out": FunctionConstraints(
            params={
                **conv3d_params,
                "out": ParamConstraint(dtypes=half_floats, shape_rules=(ExactDims(5),)),
            },
            default_devices=mps_devices,
        ),
        "int8_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=standard_floats),
                "weight": ParamConstraint(dtypes=frozenset({torch.int8})),
                "weight_scale": ParamConstraint(dtypes=standard_floats),
                "bias": ParamConstraint(dtypes=standard_floats | {type(None)}),
                "residual": ParamConstraint(dtypes=standard_floats | {type(None)}),
                "residual_scale": ParamConstraint(dtypes=standard_floats | {type(None)}),
            },
            default_devices=mps_devices,
        ),
    }


def _register():
    import sys

    if _MPS_AVAILABLE:
        registry.register(
            name="mps",
            module=sys.modules[__name__],
            capabilities=_build_constraints(),
        )
    else:
        registry.mark_unavailable("mps", _MPS_ERROR or "MPS backend unavailable")


_register()
