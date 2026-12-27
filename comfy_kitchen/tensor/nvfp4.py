"""NVFP4 (E2M1) block quantization layout for tensor cores."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import torch

import comfy_kitchen as ck
from comfy_kitchen.float_utils import F4_E2M1_MAX, F8_E4M3_MAX, roundup

from .base import (
    BaseLayoutParams,
    QuantizedLayout,
    QuantizedTensor,
    dequantize_args,
    register_layout_op,
)

logger = logging.getLogger(__name__)


class TensorCoreNVFP4Layout(QuantizedLayout):
    """NVFP4 E2M1 block quantization with per-tensor and block scaling.
    Auto-pads to 16x16 alignment

    Note:
        Requires SM >= 10.0 (Blackwell) for hardware-accelerated matmul.
        Shape operations (view, reshape, transpose) are not supported due to
        packed format and block scales - they fall back to dequantization.
    """

    MIN_SM_VERSION = (10, 0)

    @classmethod
    def supports_fast_matmul(cls) -> bool:
        # ROCm also exposes its architecture through torch.cuda.get_device_capability().
        return torch.version.hip is None and super().supports_fast_matmul()

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        """NVFP4 layout parameters.

        Inherits scale, orig_dtype, orig_shape from BaseLayoutParams.
        Adds block_scale for per-block scaling factors.
        """
        block_scale: torch.Tensor
        transposed: bool = False

        def _tensor_fields(self) -> list[str]:
            """Override to include block_scale in tensor operations."""
            return ["scale", "block_scale"]

        def _validate_tensor_fields(self):
            if isinstance(self.scale, torch.Tensor):
                object.__setattr__(self, "scale", self.scale.to(dtype=torch.float32, non_blocking=True))

    @classmethod
    def quantize(
        cls,
        tensor: torch.Tensor,
        scale: torch.Tensor | float | str | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Params]:
        if tensor.dim() != 2:
            raise ValueError(f"NVFP4 requires 2D tensor, got {tensor.dim()}D")

        orig_dtype = tensor.dtype
        orig_shape = tuple(tensor.shape)

        if scale is None or scale == "recalculate":
            scale = torch.amax(tensor.abs()) / (F8_E4M3_MAX * F4_E2M1_MAX)

        if not isinstance(scale, torch.Tensor):
            scale = torch.tensor(scale)
        scale = scale.to(device=tensor.device, dtype=torch.float32)

        padded_shape = cls.get_padded_shape(orig_shape)
        needs_padding = padded_shape != orig_shape

        qdata, block_scale = ck.quantize_nvfp4(tensor, scale, pad_16x=needs_padding)

        params = cls.Params(
            scale=scale,
            orig_dtype=orig_dtype,
            orig_shape=orig_shape,
            block_scale=block_scale,
        )
        return qdata, params

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        return ck.dequantize_nvfp4(qdata, params.scale, params.block_scale, params.orig_dtype)

    @classmethod
    def get_plain_tensors(
        cls, qtensor: QuantizedTensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return qtensor._qdata, qtensor._params.scale, qtensor._params.block_scale

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        """Return key suffix → tensor mapping for serialization."""
        return {
            "": qdata,
            "_scale": params.block_scale,
            "_scale_2": params.scale,
        }

    @classmethod
    def get_padded_shape(cls, orig_shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(orig_shape) != 2:
            raise ValueError(f"NVFP4 requires 2D shape, got {len(orig_shape)}D")
        rows, cols = orig_shape
        return (roundup(rows, 16), roundup(cols, 16))

    @classmethod
    def get_storage_shape(cls, orig_shape: tuple[int, ...]) -> tuple[int, ...]:
        padded = cls.get_padded_shape(orig_shape)
        return (padded[0], padded[1] // 2)

    @classmethod
    def get_logical_shape_from_storage(cls, storage_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Compute logical (padded) shape from storage shape by reversing packing."""
        return (storage_shape[0], storage_shape[1] * 2)


# ==================== NVFP4 Transpose Operation ====================
# Transpose is a no-op that tracks logical transposition via a flag.

@register_layout_op(torch.ops.aten.t.default, TensorCoreNVFP4Layout)
def _handle_nvfp4_transpose(qt, args, kwargs):
    """Handle transpose as a logical no-op for NVFP4.
    """
    input_tensor = args[0]
    if not isinstance(input_tensor, QuantizedTensor):
        return torch.ops.aten.t.default(*args, **kwargs)

    old_shape = input_tensor._params.orig_shape
    new_shape = (old_shape[1], old_shape[0])

    new_params = TensorCoreNVFP4Layout.Params(
        scale=input_tensor._params.scale,
        orig_dtype=input_tensor._params.orig_dtype,
        orig_shape=new_shape,
        block_scale=input_tensor._params.block_scale,
        transposed=not input_tensor._params.transposed,
    )
    return QuantizedTensor(input_tensor._qdata, "TensorCoreNVFP4Layout", new_params)


# ==================== NVFP4 Matmul Operations ====================

def _slice_to_original_shape(
    result: torch.Tensor,
    orig_m: int,
    orig_n: int,
) -> torch.Tensor:
    """Slice padded matmul output back to original dimensions."""
    if result.shape[0] != orig_m or result.shape[1] != orig_n:
        return result[:orig_m, :orig_n]
    return result


def _can_use_hip_nvfp4_w4a8(
    input_tensor: torch.Tensor,
    weight: QuantizedTensor,
    bias: torch.Tensor | None = None,
) -> bool:
    """Fast eligibility check before dequantizing any quantized activation."""
    if os.environ.get("COMFY_KITCHEN_HIP_NVFP4_W4A8") == "0":
        return False
    if torch.version.hip is None or not input_tensor.is_cuda:
        return False
    override = ck.registry.selection_state()[3]
    if override is not None and override != "hip":
        return False
    if not ck.registry.is_available("hip"):
        return False
    from comfy_kitchen.backends import hip as hip_backend

    if not hip_backend._is_rdna2_dot(input_tensor.device):
        return False
    in_dtype = input_tensor._params.orig_dtype if isinstance(input_tensor, QuantizedTensor) else input_tensor.dtype
    if in_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if in_dtype != weight._params.orig_dtype:
        return False
    w_qdata = weight._qdata
    if (
        w_qdata.device != input_tensor.device
        or weight._params.scale.device != input_tensor.device
        or weight._params.block_scale.device != input_tensor.device
    ):
        return False
    if bias is not None and (bias.device != input_tensor.device or bias.dtype != in_dtype):
        return False
    if w_qdata.dim() != 2 or (w_qdata.shape[1] * 2) % 16 != 0:
        return False
    orig_k = weight._params.orig_shape[0] if weight._params.transposed else weight._params.orig_shape[1]
    return input_tensor.ndim >= 1 and input_tensor.shape[-1] == orig_k


def _hip_nvfp4_w4a8_linear(
    input_tensor: torch.Tensor,
    weight: QuantizedTensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Run NVFP4 weight linear via native HIP RDNA2 v_perm_b32 + sdot4 W4A8.

    Enabled automatically on RDNA2 (gfx1030-gfx1036); set
    ``COMFY_KITCHEN_HIP_NVFP4_W4A8=0`` to force exact dequantize + matmul.
    """
    if not _can_use_hip_nvfp4_w4a8(input_tensor, weight, bias):
        return None
    w_qdata, w_scale, w_block_scale = TensorCoreNVFP4Layout.get_plain_tensors(weight)
    orig_n = weight._params.orig_shape[1] if weight._params.transposed else weight._params.orig_shape[0]
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] not in (1, orig_n):
            return None
        if bias.shape[0] == 1 and orig_n != 1:
            bias = bias.expand(orig_n).contiguous()
        if bias.shape[0] < w_qdata.shape[0]:
            bias = torch.nn.functional.pad(bias, (0, w_qdata.shape[0] - bias.shape[0]))
    x_float = input_tensor.dequantize() if isinstance(input_tensor, QuantizedTensor) else input_tensor
    from comfy_kitchen.backends import hip as hip_backend

    res = hip_backend.nvfp4_w4a8_linear(
        x_float, w_qdata, w_scale, w_block_scale, bias=bias, out_dtype=out_dtype,
    )
    if res.shape[-1] != orig_n:
        res = res[..., :orig_n]
    return res


@register_layout_op(torch.ops.aten.mm.default, TensorCoreNVFP4Layout)
def _handle_nvfp4_mm(qt, args, kwargs):
    """NVFP4 matrix multiplication: output = a @ b

    When b is logically transposed (from a prior .t() call), this works directly
    with scaled_mm_nvfp4 since that kernel computes a @ b_phys.T, which equals
    a @ b_logical when b_logical = b_phys.T.

    This handles the common torch.compile decomposition: linear(x, w) → mm(x, w.t())
    """
    a, b = args[0], args[1]

    # Native RDNA2 W4A8 path: float activation x @ NVFP4 weight.T
    if (
        torch.version.hip is not None
        and a.ndim == 2
        and isinstance(b, QuantizedTensor)
        and b._layout_cls == "TensorCoreNVFP4Layout"
        and getattr(b._params, "transposed", False)
    ):
        out_dtype = kwargs.get("out_dtype", b._params.orig_dtype)
        res = _hip_nvfp4_w4a8_linear(a, b, None, out_dtype)
        if res is not None:
            return res

    # Fast path: both operands are NVFP4 QuantizedTensors
    if not (isinstance(a, QuantizedTensor) and isinstance(b, QuantizedTensor)):
        return torch.mm(*dequantize_args(args))

    # The scaled kernel takes 2D operands and requires NVIDIA block scaling.
    if torch.version.hip is not None or a._qdata.dim() != 2:
        return torch.mm(*dequantize_args(args))

    a_transposed = getattr(a._params, "transposed", False)
    b_transposed = getattr(b._params, "transposed", False)

    if a_transposed or not b_transposed:
        # Can't handle these cases with current kernel, fallback
        logger.debug("NVFP4 mm: unsupported transpose configuration, falling back to dequantize")
        return torch.mm(*dequantize_args(args))

    a_qdata, scale_a, block_scale_a = TensorCoreNVFP4Layout.get_plain_tensors(a)
    b_qdata, scale_b, block_scale_b = TensorCoreNVFP4Layout.get_plain_tensors(b)
    out_dtype = kwargs.get("out_dtype", a._params.orig_dtype)

    try:
        result = ck.scaled_mm_nvfp4(
            a_qdata,
            b_qdata,
            tensor_scale_a=scale_a,
            tensor_scale_b=scale_b,
            block_scale_a=block_scale_a,
            block_scale_b=block_scale_b,
            out_dtype=out_dtype,
        )

        orig_m = a._params.orig_shape[0]
        orig_n = b._params.orig_shape[1]
        return _slice_to_original_shape(result, orig_m, orig_n)

    except (RuntimeError, TypeError) as e:
        logger.warning(f"NVFP4 mm failed: {e}, falling back to dequantization")
        return torch.mm(*dequantize_args(args))


@register_layout_op(torch.ops.aten.addmm.default, TensorCoreNVFP4Layout)
def _handle_nvfp4_addmm(qt, args, kwargs):
    """Fuse the default addmm form of linear when the native bias is safe."""
    bias, a, b = args
    if (
        torch.version.hip is not None
        and not kwargs
        and a.ndim == 2
        and isinstance(b, QuantizedTensor)
        and b._layout_cls == "TensorCoreNVFP4Layout"
        and getattr(b._params, "transposed", False)
        and not isinstance(bias, QuantizedTensor)
        and bias.ndim == 1
    ):
        out_dtype = a._params.orig_dtype if isinstance(a, QuantizedTensor) else a.dtype
        res = _hip_nvfp4_w4a8_linear(a, b, bias, out_dtype)
        if res is not None:
            return res
    if (
        torch.version.hip is None
        and not kwargs
        and all(isinstance(t, QuantizedTensor) and t._layout_cls == "TensorCoreNVFP4Layout" for t in (a, b))
        and not isinstance(bias, QuantizedTensor)
        and a.ndim == b.ndim == 2
        and not a._params.transposed and b._params.transposed
        and a.shape[1] == b.shape[0]
        and bias.ndim == 1 and bias.is_contiguous()
        and bias.device == a.device == b.device
        and bias.dtype == a.dtype == b.dtype
        and bias.dtype in (torch.float16, torch.bfloat16)
        # cuBLAS consumes the physical output width, including padding.
        and bias.shape[0] == b.shape[1] == b._qdata.shape[0]
    ):
        try:
            result = ck.scaled_mm_nvfp4(
                a._qdata, b._qdata,
                tensor_scale_a=a._params.scale,
                tensor_scale_b=b._params.scale,
                block_scale_a=a._params.block_scale,
                block_scale_b=b._params.block_scale,
                bias=bias, out_dtype=a.dtype,
            )
            return _slice_to_original_shape(result, a.shape[0], b.shape[1])
        except (RuntimeError, TypeError):
            pass
    return torch.addmm(*dequantize_args(args), **dequantize_args(kwargs))


@register_layout_op(torch.ops.aten.linear.default, TensorCoreNVFP4Layout)
def _handle_nvfp4_linear(qt, args, kwargs):
    """NVFP4 linear: output = input @ weight.T + bias

    Uses ck.scaled_mm_nvfp4 for hardware-accelerated NVFP4 matmul.
    Output is sliced to original (non-padded) shape.
    """
    input_tensor, weight = args[0], args[1]
    bias = args[2] if len(args) > 2 else None

    # Native RDNA2 W4A8 path: float activation @ NVFP4 weight.T + bias
    if (
        torch.version.hip is not None
        and isinstance(weight, QuantizedTensor)
        and weight._layout_cls == "TensorCoreNVFP4Layout"
        and not getattr(weight._params, "transposed", False)
    ):
        in_dtype = (
            input_tensor._params.orig_dtype
            if isinstance(input_tensor, QuantizedTensor)
            else input_tensor.dtype
        )
        out_dtype = kwargs.get("out_dtype", in_dtype)
        res = _hip_nvfp4_w4a8_linear(input_tensor, weight, bias, out_dtype)
        if res is not None:
            return res

    # Fast path: both operands are NVFP4 QuantizedTensors
    if not (isinstance(input_tensor, QuantizedTensor) and isinstance(weight, QuantizedTensor)):
        return torch.nn.functional.linear(*dequantize_args((input_tensor, weight, bias)))

    # The scaled kernel takes 2D operands and requires NVIDIA block scaling.
    if torch.version.hip is not None or input_tensor._qdata.dim() != 2:
        return torch.nn.functional.linear(*dequantize_args((input_tensor, weight, bias)))

    input_transposed = getattr(input_tensor._params, "transposed", False)
    weight_transposed = getattr(weight._params, "transposed", False)
    if input_transposed or weight_transposed:
        logger.debug("NVFP4 linear: unsupported transpose configuration, falling back to dequantize")
        return torch.nn.functional.linear(*dequantize_args((input_tensor, weight, bias)))

    input_qdata, scale_a, block_scale_a = TensorCoreNVFP4Layout.get_plain_tensors(input_tensor)
    weight_qdata, scale_b, block_scale_b = TensorCoreNVFP4Layout.get_plain_tensors(weight)
    out_dtype = kwargs.get("out_dtype", input_tensor._params.orig_dtype)

    try:
        # scaled_mm_nvfp4 computes (a @ b.T) * scale, which is linear semantics
        result = ck.scaled_mm_nvfp4(
            input_qdata,
            weight_qdata,
            tensor_scale_a=scale_a,
            tensor_scale_b=scale_b,
            block_scale_a=block_scale_a,
            block_scale_b=block_scale_b,
            bias=bias,
            out_dtype=out_dtype,
        )

        # Slice output to original (non-padded) shape
        orig_m = input_tensor._params.orig_shape[0]
        orig_n = weight._params.orig_shape[0]  # weight is (out_features, in_features)
        return _slice_to_original_shape(result, orig_m, orig_n)

    except (RuntimeError, TypeError) as e:
        logger.warning(f"NVFP4 scaled_mm failed: {e}, falling back to dequantization")
        return torch.nn.functional.linear(*dequantize_args((input_tensor, weight, bias)))
