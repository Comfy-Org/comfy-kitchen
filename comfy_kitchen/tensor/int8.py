# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tensor-wise INT8 quantization layout.

This provides a QuantizedTensor layout for tensor-wise INT8 quantization.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass

import torch

import comfy_kitchen as ck
from comfy_kitchen.exceptions import NoCapableBackendError
from comfy_kitchen.registry import registry

from .base import (
    BaseLayoutParams,
    QuantizedLayout,
    QuantizedTensor,
    dequantize_args,
    get_cuda_capability,
    register_layout_op,
)

logger = logging.getLogger(__name__)

_INT8_DEQUANT_DTYPE_TO_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}


def _dtype_code(dtype: torch.dtype) -> int:
    try:
        return _INT8_DEQUANT_DTYPE_TO_CODE[dtype]
    except KeyError:
        raise ValueError(f"Unsupported INT8 output dtype: {dtype}") from None


def _row_major(qdata: torch.Tensor, params) -> torch.Tensor:
    """Row-major (N, K) codes; a copy when the resident weight is in the tiled B order."""
    if not params.tiled:
        return qdata
    n, k = qdata.shape
    return qdata.view(n // 256, k // 64, 256, 64).transpose(1, 2).reshape(n, k)


def _has_native_fusion(func_name: str, kwargs: dict) -> bool:
    """Whether ``func_name`` would dispatch to a native kernel for ``kwargs``.

    The eager fused ops only re-compose the unfused ops, so without a native
    kernel the caller's unfused path is at least as fast. An explicit backend
    override (e.g. ``use_backend("eager")`` in tests) is honored.
    """
    if getattr(registry._thread_local, "backend_override", None) is not None:
        return True
    try:
        return registry.get_capable_backend(func_name, kwargs) != "eager"
    except NoCapableBackendError:
        return False


class TensorWiseINT8Layout(QuantizedLayout):
    """Tensor-wise INT8 quantization (from dxqb/OneTrainer).

    Simpler approach than block-wise:
    - Weights: Single scale per tensor
    - Activations: Per-row scales (dynamic quantization)

    Uses torch._int_mm/cuBLASLt IMMA for fast matmul.

    Example:
        >>> w = torch.randn(512, 4096, device="cuda", dtype=torch.bfloat16)
        >>> qt = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")
        >>> qt.shape
        torch.Size([512, 4096])

    Note:
        Requires SM >= 7.5 (Turing) for INT8 tensor core support.
    """

    MIN_SM_VERSION = (7, 5)

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        """Tensor-wise INT8 layout parameters.

        Inherits scale, orig_dtype, orig_shape from BaseLayoutParams.
        """

        is_weight: bool = True
        convrot: bool = False
        convrot_groupsize: int = 256
        transposed: bool = False
        # qdata bytes are in the HIP big-tile GEMM's B order ([N/256][K/64][256][64])
        # instead of row-major; the tensor keeps its logical (N, K) shape.
        tiled: bool = False

        def _tensor_fields(self) -> list[str]:
            return ["scale"]

    @classmethod
    def quantize(
        cls,
        tensor: torch.Tensor,
        scale: torch.Tensor | float | str | None = None,
        stochastic_rounding: int | None = 0,
        inplace_ops: bool = False,
        is_weight: bool = True,
        per_channel: bool = False,
        convrot: bool = False,
        convrot_groupsize: int = 256,
        **kwargs,
    ) -> tuple[torch.Tensor, Params]:
        """Quantize a tensor to INT8 with tensorwise or rowwise scaling.

        Args:
            tensor: Input tensor to quantize.
            scale: Optional tensorwise scale. "recalculate" recomputes from tensor absmax.
            stochastic_rounding: Seed for stochastic rounding. Disabled when <= 0.
            inplace_ops: Kept for ComfyUI compatibility. INT8 quantization does not mutate input.
            is_weight: If True, use tensorwise or per-channel scale. If False, use per-row.
            per_channel: If True and is_weight, use per-channel (row-wise) scaling.
            convrot: If True, apply orthogonal group-wise Hadamard rotation to weight.
            convrot_groupsize: Group size for Hadamard rotation.
            **kwargs: Additional arguments (ignored).

        Returns:
            Tuple of (quantized_data, params).
        """
        orig_dtype = tensor.dtype
        orig_shape = tuple(tensor.shape)

        if convrot:
            if not is_weight:
                raise ValueError("convrot is only supported when is_weight is True")
            if not per_channel:
                raise ValueError("convrot is only supported when per_channel is True")

        if convrot:
            impl = registry.get_implementation(
                "quantize_int8_convrot_weight",
                kwargs={"weight": tensor, "group_size": convrot_groupsize, "stochastic_rounding": stochastic_rounding},
            )
            qdata, qscale = impl(tensor, convrot_groupsize, stochastic_rounding=stochastic_rounding)
        elif is_weight:
            if per_channel:
                impl = registry.get_implementation(
                    "quantize_int8_rowwise",
                    kwargs={"x": tensor, "stochastic_rounding": stochastic_rounding},
                )
                qdata, qscale = impl(tensor, stochastic_rounding=stochastic_rounding)
            else:
                impl = registry.get_implementation(
                    "quantize_int8_tensorwise",
                    kwargs={"x": tensor, "scale": scale, "stochastic_rounding": stochastic_rounding},
                )
                qdata, qscale = impl(tensor, scale=scale, stochastic_rounding=stochastic_rounding)
        else:
            impl = registry.get_implementation(
                "quantize_int8_rowwise",
                kwargs={"x": tensor, "stochastic_rounding": stochastic_rounding},
            )
            qdata, qscale = impl(tensor, stochastic_rounding=stochastic_rounding)

        params = cls.Params(
            scale=qscale,
            orig_dtype=orig_dtype,
            orig_shape=orig_shape,
            is_weight=is_weight,
            convrot=convrot,
            convrot_groupsize=convrot_groupsize,
        )
        return qdata, params

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        """Dequantize INT8 data back to original dtype.

        Args:
            qdata: Quantized INT8 data.
            params: Layout parameters including scale.

        Returns:
            Dequantized tensor.
        """
        output_dtype_code = _INT8_DEQUANT_DTYPE_TO_CODE.get(params.orig_dtype, 0)
        qdata = _row_major(qdata, params)
        if getattr(params, "convrot", False):
            result = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
                qdata, params.scale, params.convrot_groupsize, output_dtype_code
            )
        else:
            result = torch.ops.comfy_kitchen.dequantize_int8_simple_dtype(qdata, params.scale, output_dtype_code)
        return result.to(params.orig_dtype)

    @classmethod
    def dequantize_embedding(cls, qdata: torch.Tensor, params: Params, indices: torch.Tensor) -> torch.Tensor:
        """Gather rows from an INT8 embedding table and dequantize only those rows.

        Embedding counterpart of ``dequantize``, which would materialize the whole ``[vocab, dim]``
        table to read a few rows. Un-rotates if ``params.convrot``. Returns ``[*indices.shape, dim]``.
        """
        output_dtype_code = _INT8_DEQUANT_DTYPE_TO_CODE.get(params.orig_dtype, 0)
        group_size = params.convrot_groupsize if getattr(params, "convrot", False) else 0
        result = torch.ops.comfy_kitchen.dequantize_int8_embedding(
            qdata, params.scale, indices, group_size, output_dtype_code, params.tiled
        )
        return result.to(params.orig_dtype)

    @classmethod
    def get_plain_tensors(cls, qtensor: QuantizedTensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract raw tensors for computation.

        Args:
            qtensor: Quantized tensor.

        Returns:
            Tuple of (row-major quantized_data, scale).
        """
        return _row_major(qtensor._qdata, qtensor._params), qtensor._params.scale

    @classmethod
    def optimize_for_gemm(cls, weight: QuantizedTensor, storage: torch.Tensor) -> QuantizedTensor:
        """Reorder a resident per-channel weight into the HIP big-tile GEMM's B layout.

        The relayout is in place: every 256-row group occupies the same bytes before
        and after, so the caller's buffer and neighbours are untouched. The tiled
        weight uses small-M or large-M kernels at execution time; other callers
        can obtain a row-major copy from get_plain_tensors."""
        qdata, params = weight._qdata, weight._params
        if (
            params.tiled
            or params.transposed
            or not params.is_weight
            or params.orig_dtype != torch.bfloat16
            or qdata.ndim != 2
            or qdata.numel() == 0
            or not qdata.is_cuda
            or torch.version.hip is None
            or not registry.is_available("hip")
        ):
            return weight
        n, k = qdata.shape
        if (
            n % 256 != 0 or k % 128 != 0
            or (params.convrot and params.convrot_groupsize != 256)
            or not qdata.is_contiguous()
        ):
            return weight
        from comfy_kitchen.backends.hip import _has_nonduplicated_wmma

        if not _has_nonduplicated_wmma(qdata.device):
            return weight
        if storage.dtype != torch.uint8 or storage.ndim != 1 or not storage.is_contiguous() or storage.device != qdata.device:
            raise ValueError("resident storage must be a contiguous byte buffer on the weight's device")
        start = qdata.data_ptr() - storage.data_ptr()
        if start < 0 or start + qdata.nbytes > storage.nbytes:
            return weight
        rows = qdata.view(n // 256, 256, k // 64, 64)
        groups = max(1, (16 << 20) // (256 * k))
        for g in range(0, n // 256, groups):
            src = rows[g:g + groups].clone()
            rows[g:g + groups].view(-1, k // 64, 256, 64).copy_(src.transpose(1, 2))
        return QuantizedTensor(qdata, weight._layout_cls, dataclasses.replace(params, tiled=True))

    @classmethod
    def _fusion_operand(cls, weight: QuantizedTensor):
        """Resolve row-major storage needed by compound INT8 operations."""
        if not isinstance(weight, QuantizedTensor) or weight._layout_cls != cls.__name__:
            return None
        params = weight._params
        if params.transposed or params.tiled:
            return None
        return (
            cls.get_plain_tensors(weight)[0].contiguous(),
            params.scale,
            bool(getattr(params, "convrot", False)),
            int(getattr(params, "convrot_groupsize", 256)),
        )

    @classmethod
    def fused_rms_modulated(
        cls,
        x: torch.Tensor,
        weight: QuantizedTensor,
        bias: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        modulation_scale: torch.Tensor,
    ):
        # The fused kernels apply one modulation row to every token; a batched
        # (e.g. CFG, B > 1) modulation falls back to the unfused composition.
        width = x.shape[-1]
        if modulation_scale.numel() != width or norm_weight.numel() != width:
            return NotImplemented
        operand = cls._fusion_operand(weight)
        if operand is None:
            return NotImplemented
        qdata, scale, convrot, group_size = operand
        if not _has_native_fusion("int8_linear_rms_modulated", {
            "x": x, "norm_weight": norm_weight,
            "modulation_scale": modulation_scale, "weight": qdata,
            "out_dtype": x.dtype,
        }):
            return NotImplemented
        from comfy_kitchen import int8_linear_rms_modulated

        return int8_linear_rms_modulated(
            x, norm_weight, norm_eps, modulation_scale, qdata, scale,
            bias, x.dtype, convrot=convrot,
            convrot_groupsize=group_size,
        )

    @classmethod
    def linear_input_act(cls, weight: QuantizedTensor, x: torch.Tensor, bias=None,
                         input_act=None, input_act_weight=None, input_act_eps=0.0,
                         residual=None, residual_scale=None):
        params = weight._params
        if params.transposed:
            return NotImplemented
        return ck.int8_linear(
            x, weight._qdata, params.scale, bias, x.dtype,
            convrot=params.convrot, convrot_groupsize=params.convrot_groupsize,
            input_act=input_act, input_act_weight=input_act_weight, input_act_eps=input_act_eps,
            residual=residual, residual_scale=residual_scale, weight_tiled=params.tiled,
        )

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        """Return key suffix → tensor mapping for serialization.

        Args:
            qdata: Quantized data.
            params: Layout parameters.

        Returns:
            Dictionary mapping suffix to tensor.
        """
        if params.tiled:
            raise ValueError("GEMM-optimized weights are resident-only; save the canonical layout")
        return {
            "": qdata,
            "_scale": params.scale,
        }

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict[str, object]:
        """Return INT8 quantization options needed to preserve this layout."""
        params = qtensor._params
        is_weight = getattr(params, "is_weight", True)
        convrot = getattr(params, "convrot", False)
        return {
            "is_weight": is_weight,
            "per_channel": bool(is_weight and (convrot or params.scale.dim() > 0)),
            "convrot": convrot,
            "convrot_groupsize": getattr(params, "convrot_groupsize", 256),
        }

    @classmethod
    def supports_fast_matmul(cls) -> bool:
        """Check if fast INT8 matmul is available."""
        capability = get_cuda_capability()
        if capability is None:
            return False
        return capability >= cls.MIN_SM_VERSION


# =============================================================================
# Several INT8 weights over one activation
# =============================================================================

_DTYPE_FROM_CODE = {code: dtype for dtype, code in _INT8_DEQUANT_DTYPE_TO_CODE.items()}


def _hip_runs_int8_linear() -> bool:
    """Whether the registry hands a plain ``int8_linear`` to the HIP backend.

    The multi-weight path is that backend's, so it follows the same choice: not under
    ``registry.use_backend`` of another backend, not with HIP disabled, and not where HIP
    does not offer the GEMM at all (RDNA2, which has no matrix cores).
    """
    try:
        return registry.get_capable_backend("int8_linear") == "hip"
    except NoCapableBackendError:
        return False


# The query is traced by callers' compiled graphs, which cannot step into the registry
# (it logs); the answer is fixed while a graph is traced. A graph that outlives a later
# override only keeps its choice of path: the op asks the registry again when it runs.
_hip_runs_int8_linear_traced = torch.compiler.assume_constant_result(_hip_runs_int8_linear)


def _int8_linear_multi_composite(x, weights, weight_scales, output_dtype_code, convrot,
                                 convrot_groupsize, swiglu):
    outs = [
        torch.ops.comfy_kitchen.int8_linear(
            x, w, s, None, output_dtype_code, convrot, convrot_groupsize)
        for w, s in zip(weights, weight_scales, strict=True)
    ]
    if swiglu:
        gate, up = outs
        # FP32 activation, one rounding: what the fused epilogue (and inductor's
        # fused silu-mul over the two stored products) computes.
        return (torch.nn.functional.silu(gate.float()) * up.float()).to(gate.dtype)
    return torch.cat(outs, dim=-1)


@torch.library.custom_op("comfy_kitchen::int8_linear_multi", mutates_args=())
def _op_int8_linear_multi(
    x: torch.Tensor,
    weights: list[torch.Tensor],
    weight_scales: list[torch.Tensor],
    output_dtype_code: int,
    convrot: bool,
    convrot_groupsize: int,
    swiglu: bool,
) -> torch.Tensor:
    if x.is_cuda and torch.version.hip is not None and _hip_runs_int8_linear():
        from comfy_kitchen.backends.hip import int8_linear_multi as _hip_multi

        out = _hip_multi(x, list(weights), list(weight_scales), _DTYPE_FROM_CODE[output_dtype_code],
                         convrot, convrot_groupsize, swiglu)
        if out is not None:
            return out
    return _int8_linear_multi_composite(x, weights, weight_scales, output_dtype_code, convrot,
                                        convrot_groupsize, swiglu)


@_op_int8_linear_multi.register_fake
def _op_int8_linear_multi_fake(x, weights, weight_scales, output_dtype_code, convrot,
                               convrot_groupsize, swiglu):
    n = weights[0].shape[0] if swiglu else sum(w.shape[0] for w in weights)
    return x.new_empty(*x.shape[:-1], n, dtype=_DTYPE_FROM_CODE[output_dtype_code])


def int8_linear_multi_operands(weights) -> tuple[list, list, bool, int] | None:
    """Storage, scales and ConvRot settings for :func:`int8_linear_multi`, or None.

    None unless every weight is a row-major ``TensorWiseINT8Layout`` tensor (not
    transposed, not in the tiled GEMM order) of one width with the same ConvRot
    settings, i.e. unless one quantized activation serves them all.
    """
    if not weights:
        return None
    qdata, scales, settings = [], [], set()
    for w in weights:
        if not isinstance(w, QuantizedTensor) or w._layout_cls != "TensorWiseINT8Layout":
            return None
        params = w._params
        if params.transposed or params.tiled or w._qdata.dim() != 2:
            return None
        qdata.append(w._qdata)
        scales.append(params.scale)
        settings.add((bool(params.convrot), int(params.convrot_groupsize), w._qdata.shape[1]))
    if len(settings) != 1:
        return None
    convrot, group_size, _ = settings.pop()
    return qdata, scales, convrot, group_size


def int8_linear_multi_fuses(x: torch.Tensor, weights, *, swiglu: bool = False,
                            out_dtype: torch.dtype | None = None) -> bool:
    """Whether :func:`int8_linear_multi` would run ``x`` through ``weights`` as one GEMM.

    True only where the multi-weight kernel serves (gfx1151 today; see the HIP
    backend's ``int8_linear_multi_fuses``). Elsewhere :func:`int8_linear_multi` is
    still exact but composes per-weight GEMMs and, for SwiGLU, an eager epilogue
    inside its opaque op; a caller under ``torch.compile`` running the weights itself
    keeps that epilogue fused into its graph, so it asks this first. Safe to call
    while tracing: it reads shapes, dtypes and the device, never data.
    """
    operands = int8_linear_multi_operands(list(weights))
    if (operands is None or not x.is_cuda or torch.version.hip is None
            or not _hip_runs_int8_linear_traced()):
        return False
    qdata, _, convrot, group_size = operands
    k = x.shape[-1]
    if k != qdata[0].shape[1]:
        return False
    widths = [w.shape[0] for w in qdata]
    if swiglu and len(widths) == 1:
        if widths[0] % 2:
            return False
        widths = [widths[0] // 2] * 2
    dtype = x.dtype
    if torch.is_autocast_enabled(x.device.type) and dtype in (
            torch.float32, torch.float16, torch.bfloat16):
        dtype = torch.get_autocast_dtype(x.device.type)       # what int8_linear_multi casts to
    from comfy_kitchen.backends.hip import int8_linear_multi_fuses as _hip_fuses

    rows = x.numel() // k if k else 0
    return _hip_fuses(rows, widths, k, x.device, dtype,
                      dtype if out_dtype is None else out_dtype, convrot, group_size, swiglu)


def int8_linear_multi(
    x: torch.Tensor,
    weights,
    *,
    swiglu: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``x`` through up to three bias-free INT8 weights that all read it.

    ``weights`` are ``TensorWiseINT8Layout`` QuantizedTensors over the same input
    width and ConvRot settings (see :func:`int8_linear_multi_operands`). Returns the
    outputs side by side, ``[..., sum(N_i)]``, or with ``swiglu=True`` and weights
    ``(gate, up)`` of equal width, ``silu(x @ gate.T) * (x @ up.T)``: both products
    rounded to ``out_dtype`` as separate linears would store them, then the
    activation in FP32 with one rounding. A single SwiGLU weight holds ``[gate; up]``
    as its two row halves, the ``input_act="swiglu"`` convention.

    Each output column is bitwise what ``F.linear(x, weight)`` gives, by one of three
    routes:

    * one quantization of ``x`` and one GEMM launch, the SwiGLU product formed in the
      GEMM epilogue: where the multi-weight kernel serves the shape (gfx1151, from 1024
      rows; :func:`int8_linear_multi_fuses` answers exactly when);
    * one quantization of ``x`` shared by per-weight GEMMs, SwiGLU applied after them:
      on other HIP matrix-core devices, and on gfx1151 for shapes the kernel declines
      (a 300-row activation, say);
    * the registered single-weight INT8 linear per weight, each quantizing ``x``
      itself: on other backends, under ``registry.use_backend`` of another one, and on
      HIP devices without matrix cores.

    Only the first saves work over separate layers. A caller that can run the weights
    itself, and fuse a SwiGLU into its own graph, asks :func:`int8_linear_multi_fuses`
    first.
    """
    operands = int8_linear_multi_operands(list(weights))
    if operands is None:
        raise ValueError("int8_linear_multi needs row-major TensorWiseINT8Layout weights "
                         "sharing their input width and ConvRot settings")
    qdata, scales, convrot, group_size = operands
    if swiglu and len(qdata) == 1:
        rows = qdata[0].shape[0]
        if rows % 2 != 0:
            raise ValueError(f"int8_linear_multi: a fused [gate; up] weight needs an even row count, got {rows}")
        half = rows // 2
        scale = scales[0].reshape(-1)
        qdata = [qdata[0][:half], qdata[0][half:]]
        scales = [scale[:half], scale[half:]] if scale.numel() == rows else [scale, scale]
    if swiglu and (len(qdata) != 2 or qdata[0].shape != qdata[1].shape):
        raise ValueError("int8_linear_multi: swiglu takes (gate, up) weights of equal shape")
    if len(qdata) > 3:
        raise ValueError("int8_linear_multi takes at most three weights")
    if x.shape[-1] != qdata[0].shape[1]:
        raise ValueError(f"int8_linear_multi: input width {x.shape[-1]} does not match the "
                         f"weights' {qdata[0].shape[1]}")
    if isinstance(x, QuantizedTensor):
        x = x.dequantize()
    if torch.is_autocast_enabled(x.device.type):
        # Under autocast F.linear sees its input cast to the autocast dtype (a norm in
        # front of it typically answers FP32); match it, or the activation would be
        # quantized from different numbers and the outputs come back FP32. The op itself
        # is not registered for autocast: that would also cast the FP32 weight scales.
        dtype = torch.get_autocast_dtype(x.device.type)
        if x.dtype in (torch.float32, torch.float16, torch.bfloat16) and x.dtype != dtype:
            x = x.to(dtype)
    out_dtype = x.dtype if out_dtype is None else out_dtype
    return torch.ops.comfy_kitchen.int8_linear_multi(
        x.contiguous(), qdata, scales, _dtype_code(out_dtype), convrot, group_size, swiglu)


# =============================================================================
# INT8 Tensor-wise Operations
# =============================================================================


@register_layout_op(torch.ops.aten.t.default, TensorWiseINT8Layout)
def _handle_int8_transpose(qt, args, kwargs):
    """Handle transpose as a logical flag flip for INT8 tensors."""
    input_tensor = args[0]
    if not isinstance(input_tensor, QuantizedTensor):
        return torch.ops.aten.t.default(*args, **kwargs)

    old = input_tensor._params
    new_params = dataclasses.replace(
        old,
        orig_shape=(old.orig_shape[1], old.orig_shape[0]),
        transposed=not old.transposed,
    )
    return QuantizedTensor(input_tensor._qdata, "TensorWiseINT8Layout", new_params)


@register_layout_op(torch.ops.aten.linear.default, TensorWiseINT8Layout)
def _handle_int8_linear_tensorwise(qt, args, kwargs):
    """INT8 linear for tensor-wise layout: output = input @ weight.T + bias."""
    input_tensor = args[0]
    weight = args[1]
    bias = args[2] if len(args) > 2 else None

    # Fast path: weight is a TensorWiseINT8Layout QuantizedTensor
    if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout":
        return torch.nn.functional.linear(*dequantize_args(args), **dequantize_args(kwargs))
    if getattr(weight._params, "transposed", False):
        return torch.nn.functional.linear(*dequantize_args(args), **dequantize_args(kwargs))

    # If input is already quantized, dequantize it (TensorWise needs dynamic row-wise quant)
    if isinstance(input_tensor, QuantizedTensor):
        input_tensor = input_tensor.dequantize()

    params = weight._params
    out_dtype = kwargs.get("out_dtype", input_tensor.dtype)

    return torch.ops.comfy_kitchen.int8_linear(
        input_tensor.contiguous(),
        weight._qdata.contiguous(),
        params.scale,
        bias,
        _dtype_code(out_dtype),
        params.convrot,
        params.convrot_groupsize,
        weight_tiled=params.tiled,
    )


@register_layout_op(torch.ops.aten.mm.default, TensorWiseINT8Layout)
def _handle_int8_mm_tensorwise(qt, args, kwargs):
    """INT8 matrix multiplication for tensor-wise layout: output = a @ b."""
    input_tensor = args[0]
    weight = args[1]

    # Usually mm is called with weight as the second argument
    if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout":
        return torch.mm(*dequantize_args(args), **dequantize_args(kwargs))

    if isinstance(input_tensor, QuantizedTensor):
        input_tensor = input_tensor.dequantize()

    params = weight._params
    weight_scale = params.scale
    out_dtype = kwargs.get("out_dtype", input_tensor.dtype)

    convrot = getattr(weight._params, "convrot", False)
    convrot_groupsize = getattr(weight._params, "convrot_groupsize", 256)

    if params.transposed:
        # Common decomposition: linear(x, W) -> mm(x, W.t()). Storage is still
        # W [N, K], and logical RHS is W.T [K, N].
        int8_weight = weight._qdata.contiguous()
    elif weight_scale.numel() == 1 and not convrot:
        # A directly quantized RHS [K, N] with a scalar scale can be represented
        # as the [N, K] weight expected by int8_linear.
        int8_weight = TensorWiseINT8Layout.get_plain_tensors(weight)[0].t().contiguous()
    else:
        # Per-row scales belong to the rows of the logical RHS, not output
        # columns, so transposing qdata alone would apply the wrong scales.
        return torch.mm(*dequantize_args(args), **dequantize_args(kwargs))

    return torch.ops.comfy_kitchen.int8_linear(
        input_tensor.contiguous(),
        int8_weight,
        weight_scale,
        None,
        _dtype_code(out_dtype),
        convrot,
        convrot_groupsize,
        weight_tiled=params.tiled and params.transposed,
    )


@register_layout_op(torch.ops.aten.addmm.default, TensorWiseINT8Layout)
def _handle_int8_addmm_tensorwise(qt, args, kwargs):
    """INT8 addmm for tensor-wise layout: output = bias + input @ weight."""
    bias = args[0]
    input_tensor = args[1]
    weight = args[2]

    if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout":
        return torch.addmm(*dequantize_args(args), **dequantize_args(kwargs))

    if isinstance(input_tensor, QuantizedTensor):
        input_tensor = input_tensor.dequantize()

    params = weight._params
    weight_scale = params.scale
    out_dtype = kwargs.get("out_dtype", input_tensor.dtype)

    convrot = getattr(weight._params, "convrot", False)
    convrot_groupsize = getattr(weight._params, "convrot_groupsize", 256)

    if params.transposed:
        int8_weight = weight._qdata.contiguous()
    elif weight_scale.numel() == 1 and not convrot:
        int8_weight = TensorWiseINT8Layout.get_plain_tensors(weight)[0].t().contiguous()
    else:
        return torch.addmm(*dequantize_args(args), **dequantize_args(kwargs))

    return torch.ops.comfy_kitchen.int8_linear(
        input_tensor.contiguous(),
        int8_weight,
        weight_scale,
        bias,
        _dtype_code(out_dtype),
        convrot,
        convrot_groupsize,
        weight_tiled=params.tiled and params.transposed,
    )
