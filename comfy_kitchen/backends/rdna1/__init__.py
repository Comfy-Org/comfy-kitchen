# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RDNA1 (gfx1010) and Vega (gfx90c) backend.

Neither has matrix cores or dot instructions (gfx1010 is wave32, gfx90c wave64). The quantized and fp16
GEMMs run a thread-level GEMM (gemm_simt.h) that keeps every product in vector
arithmetic, and NA3D, Sage INT8 and Sol attention run a software 16x16 tile policy
(mma.h). Only the fp16 linear and conv3d fall back to torch (rocBLAS/MIOpen), for
shapes their kernels decline, chunked to _FALLBACK_SCRATCH_BYTES. Every quantized
matmul is a kernel compiled from the sources in this directory and never reaches
hipBLAS/hipBLASLt.

The backend registers when a gfx1010 or gfx90c is visible and declines tensors on
any other device, so it can sit beside the hip backend in one process. The one
gfx10-only piece, MIOpen's assembled Winograd kernels, keeps its own gfx1010
check in fp32_winograd_conv2d and falls back to eager on gfx90c.
"""
import dataclasses
import functools
import importlib.util
import logging
import os
import sys
import threading
import weakref
from collections.abc import Sequence

import torch

from comfy_kitchen._rope_utils import _tensors_overlap, check_rope_inplace, trim_rope_freqs
from comfy_kitchen.allocation import allocation_context
from comfy_kitchen.backends import eager as _eager
from comfy_kitchen.backends._activations import apply_input_act as _apply_input_act
from comfy_kitchen.backends._activations import apply_residual as _apply_residual
from comfy_kitchen.backends._activations import input_act_code as _input_act_code
from comfy_kitchen.backends._activations import input_act_width as _input_act_width
from comfy_kitchen.backends.eager import rope as _eager_rope
from comfy_kitchen.backends.eager.quantization import DTYPE_CODE_TO_DTYPE, DTYPE_TO_CODE
from comfy_kitchen.backends.eager.sol_attn import (
    _LOG2E,
    _block_lengths,
    _normalize_key_bias,
    _sink_count,
    _topk_count,
    add_coarse_,
    coarse_output,
)
from comfy_kitchen.backends.eager.vsa2_attn import ROWS as VSA2_ROWS
from comfy_kitchen.backends.eager.vsa2_attn import block_keep as vsa2_block_keep
from comfy_kitchen.backends.eager.vsa2_attn import layout as vsa2_layout
from comfy_kitchen.backends.eager.vsa2_attn import top_pairs as vsa2_top_pairs
from comfy_kitchen.backends.eager.w4a8_int8 import (
    _QUANT_ROW_ELEM_BUDGET,
    _decide_codebook,
    _dequantize_w4a8_int8_weight_from_int8,
    _quantize_w4a8_chunked,
    _w4a8_geometry,
    validate_w4a8_operands,
    validate_w4a8_weight_shape,
)
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation

logger = logging.getLogger("comfy_kitchen.rdna1")

__all__ = [
    "adaln",
    "na3d",
    "rms_adaln",
    "fp16_conv3d",
    "fp16_conv3d_out",
    "fp16_linear",
    "fp16_packed_conv3d",
    "fp16_packed_conv_transpose3d",
    "fp16_packed_linear",
    "q8_0_linear",
    "q4_k_linear",
    "depthwise_conv3d",
    "depthwise_conv_transpose3d",
    "direct_conv3d",
    "fp32_winograd_conv2d",
    "fp32_winograd_conv_transpose2d",
    "gemv_awq_w4a16",
    "group_norm_silu_pad3d",
    "group_norm_silu_pad3d_out",
    "quantize_svdquant_w4a4",
    "scaled_mm_svdquant_w4a4",
    "apply_rope",
    "apply_rope_",
    "apply_rope1",
    "apply_rope1_",
    "apply_rope_split_half",
    "apply_rope_split_half_",
    "apply_rope_split_half1",
    "apply_rope_split_half1_",
    "convrot_w4a4_linear",
    "dequantize_convrot_w4a4_weight",
    "dequantize_int8_convrot_weight_dtype",
    "dequantize_int8_simple_dtype",
    "dequantize_mxfp8",
    "dequantize_nvfp4",
    "dequantize_per_tensor_fp8",
    "dequantize_w4a8_int8_weight",
    "has_wmma",
    "offload_weight",
    "int8_linear",
    "int8_attention_is_available",
    "is_available",
    "serves",
    "sage_int8_attend",
    "sage_int8_quantize",
    "sage_int8_sdpa",
    "quantize_and_rotate_rowwise",
    "quantize_convrot_w4a4_weight",
    "quantize_int8_convrot_weight",
    "quantize_int8_rowwise",
    "quantize_int8_tensorwise",
    "quantize_per_tensor_fp8",
    "quantize_w4a8_int8_weight",
    "rms_rope",
    "rms_rope_",
    "rms_rope1",
    "rms_rope1_",
    "rms_rope_split_half",
    "rms_rope_split_half_",
    "rms_rope_split_half1",
    "rms_rope_split_half1_",
    "scaled_mm_fp8",
    "sol_attn",
    "sol_attn_chunked",
    "sol_key_order",
    "stochastic_rounding_fp8",
    "vsa2_attn",
    "w4a8_int8_linear",
]

_ARCHES = frozenset({"gfx1010", "gfx90c"})

_C = None
_EXT_AVAILABLE = False
_EXT_ERROR = None

try:
    _dir = os.path.dirname(__file__)
    _module_path = None
    for _fn in os.listdir(_dir):
        if _fn.startswith("_C.") and _fn.endswith((".so", ".pyd")):
            _module_path = os.path.join(_dir, _fn)
            break

    if _module_path is None:
        _EXT_ERROR = "RDNA1 extension not built (no _C module in backends/rdna1)"
    else:
        _spec = importlib.util.spec_from_file_location("comfy_kitchen.backends.rdna1._C", _module_path)
        _C = importlib.util.module_from_spec(_spec)
        sys.modules["comfy_kitchen.backends.rdna1._C"] = _C
        _spec.loader.exec_module(_C)
        _EXT_AVAILABLE = True
except Exception as e:  # a broken extension must not break import
    # exec_module can fail after the module was cached above, leaving a
    # half-initialized _C importable from sys.modules. Drop it so a later import
    # does not pick up the broken object.
    if _C is not None and sys.modules.get("comfy_kitchen.backends.rdna1._C") is _C:
        del sys.modules["comfy_kitchen.backends.rdna1._C"]
    _EXT_ERROR = f"Failed to load RDNA1 extension: {e}"
    _C = None


def _gfx_arch(device: torch.device | int | None = None) -> str | None:
    """gfx architecture of ``device``, e.g. "gfx1010". Defaults to the current device."""
    if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
        return None
    try:
        return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _visible_gfx_arches() -> tuple[str | None, ...]:
    """One entry per visible device; None where the architecture could not be read.

    Cached: the visible device set is fixed for the life of the process.
    """
    if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
        return ()

    # ROCm lazy initialization: device_count() may return 0 until HIP is initialized.
    torch.cuda.current_device()

    return tuple(_gfx_arch(i) for i in range(torch.cuda.device_count()))


@functools.cache
def _device_is_target(index: int) -> bool:
    return _gfx_arch(index) in _ARCHES


def serves(device: torch.device | None = None) -> bool:
    """Whether this backend runs on ``device`` (the current device when None)."""
    if not _EXT_AVAILABLE or (device is not None and device.type != "cuda"):
        return False
    index = torch.cuda.current_device() if device is None or device.index is None else device.index
    return _device_is_target(index)


def is_available() -> bool:
    return _EXT_AVAILABLE and any(arch in _ARCHES for arch in _visible_gfx_arches())


def has_wmma() -> bool:
    """Whether the tiled GEMM kernels can run, which they do on the software tile
    policy wherever this backend is available. scaled_mm_v2 asks every AMD backend."""
    return is_available()


# Scratch the torch fallbacks for the fp16 kernels may take per launch. MIOpen lowers
# conv3d to an im2col workspace some 30x its output, and a pinned host weight would
# be copied to the device whole. Chunking the torch calls to this budget keeps the
# memory profile of the kernels they replace: 16 MiB runs within 8% of 64 MiB chunks;
# 8 MiB costs up to 25%.
_FALLBACK_SCRATCH_BYTES = 16 << 20


def _stream(t: torch.Tensor) -> int:
    return torch.cuda.current_stream(t.device).cuda_stream


_pending_host_operands_lock = threading.Lock()
_pending_host_operands: list[tuple[torch.cuda.Event, torch.Tensor]] = []


def _retain_host_operands_until_stream_complete(
    operands: list[torch.Tensor], device: torch.device
) -> None:
    """Keep temporary mapped host operands alive until their launch finishes."""
    with _pending_host_operands_lock:
        _pending_host_operands[:] = [
            (event, operand) for event, operand in _pending_host_operands if not event.query()
        ]
        if operands:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            _pending_host_operands.extend((event, operand) for operand in operands)


# The epilogues read a scalar per element with one dtype code.
_EPILOGUE_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t`` on a 16-byte boundary, which the GEMMs' uint4 row loads require.

    contiguous() keeps a slice whose storage offset is not aligned, so a fresh
    allocation is the only way to move the base.
    """
    return t.clone() if t.data_ptr() % 16 else t


def offload_weight(weight: torch.Tensor) -> torch.Tensor:
    """Copy a weight to mapped pinned host memory for direct HIP kernel reads.

    The ROCm driver decides whether those pages reside in ordinary host RAM or
    an APU's GTT aperture. Pageable CPU tensors are intentionally not accepted by
    GEMM entry points because a device cannot safely dereference them.
    """
    source = weight.detach().contiguous().cpu()
    result = torch.empty_like(source, device="cpu", pin_memory=True)
    result.copy_(source)
    return result


def _weight_operand(
    weight: torch.Tensor,
    device: torch.device,
    name: str,
    shape=None,
    temporary_host_operands: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    if shape is not None and tuple(weight.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(weight.shape)}")
    if weight.device.type != "cpu":
        return _operand(weight, device, name, shape)
    if not weight.is_pinned():
        raise ValueError(f"{name} on CPU must be mapped pinned memory; use offload_weight()")
    weight = weight.contiguous()
    if weight.data_ptr() % 16:
        aligned = torch.empty_like(weight, pin_memory=True)
        aligned.copy_(weight)
        weight = aligned
    if temporary_host_operands is not None:
        temporary_host_operands.append(weight)
    return weight


def _operand(t: torch.Tensor, device: torch.device, name: str, shape=None) -> torch.Tensor:
    """A contiguous view of ``t`` on ``device``, since the kernels take raw pointers.

    Every launch uses one stream and one set of extents, so an operand left on
    another device would be dereferenced there, and a mis-shaped one read past its
    end.
    """
    if shape is not None and tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(t.shape)}")
    return _aligned(t.to(device=device).contiguous())


def _scale_operand(scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    """The fp8 kernels read one float scale off a raw pointer on the launch stream."""
    scale = scale.reshape(-1)
    if scale.numel() != 1:
        raise ValueError(f"expected a single per-tensor scale, got {scale.numel()} elements")
    return scale.to(device=device, dtype=torch.float32).contiguous()


def _bias_operand(bias: torch.Tensor, n: int, device: torch.device) -> torch.Tensor:
    """The epilogue indexes bias[col], so it must be 1D of length N and decodable."""
    if bias.dim() != 1 or bias.numel() != n:
        raise ValueError(f"bias must be 1D of length {n}, got {tuple(bias.shape)}")
    if bias.dtype not in _EPILOGUE_DTYPES:
        raise ValueError(f"bias dtype {bias.dtype} is not supported, expected one of "
                         f"{[str(d) for d in _EPILOGUE_DTYPES]}")
    return bias.to(device=device).contiguous()


def _dl(t: torch.Tensor):
    # __dlpack__ refuses a tensor that requires grad, and weights arrive as
    # nn.Parameters. Neither no_grad nor inference_mode clears the flag. Detaching
    # shares storage, so it costs nothing.
    if t.requires_grad:
        t = t.detach()
    # stream=-1 tells PyTorch to skip synchronization (DLPack spec)
    return t.__dlpack__(stream=-1)


# ---------------------------------------------------------------------------
# FP8 elementwise
# ---------------------------------------------------------------------------

def quantize_per_tensor_fp8(
    x: torch.Tensor,
    scale: torch.Tensor,
    output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    x = x.contiguous()
    scale = _scale_operand(scale, x.device)

    out = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    _C.quantize_per_tensor_fp8(
        _dl(x), _dl(scale), _dl(out),
        DTYPE_TO_CODE[x.dtype], DTYPE_TO_CODE[output_type], x.numel(), _stream(x),
    )
    return out.view(output_type)


def dequantize_per_tensor_fp8(
    x: torch.Tensor,
    scale: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    x = x.contiguous()
    scale = _scale_operand(scale, x.device)

    out = torch.empty(x.shape, dtype=output_type, device=x.device)
    _C.dequantize_per_tensor_fp8(
        _dl(x.view(torch.uint8)), _dl(scale), _dl(out),
        DTYPE_TO_CODE[x.dtype], DTYPE_TO_CODE[output_type], x.numel(), _stream(x),
    )
    return out


def dequantize_nvfp4(
    qx: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    block_scales: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
    hi_first: bool = True,
) -> torch.Tensor:
    qx = qx.contiguous()

    rows, cols_packed = qx.shape
    out = torch.empty((rows, cols_packed * 2), dtype=output_type, device=qx.device)
    with torch.cuda.device(qx.device):
        _C.dequantize_nvfp4(
            _dl(qx), _dl(_scale_operand(per_tensor_scale, qx.device)),
            _dl(block_scales.contiguous().view(torch.uint8)), _dl(out), DTYPE_TO_CODE[output_type],
            hi_first, _stream(qx),
        )
    return out


def dequantize_mxfp8(
    qx: torch.Tensor,
    block_scales: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    qx = qx.contiguous()

    out = torch.empty(qx.shape, dtype=output_type, device=qx.device)
    with torch.cuda.device(qx.device):
        _C.dequantize_mxfp8(
            _dl(qx.view(torch.uint8)), _dl(block_scales.contiguous().view(torch.uint8)), _dl(out),
            DTYPE_TO_CODE[output_type], _stream(qx),
        )
    return out


def stochastic_rounding_fp8(
    x: torch.Tensor,
    rng: torch.Tensor,
    output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    """Quantize x to fp8 with stochastic rounding, consuming rng as the random source.

    The kernel writes the fp8 result into rng's storage, so the caller's rng
    tensor is overwritten and the returned tensor is a view of it.
    """
    if rng.device != x.device:
        raise ValueError("rng must be on the same device as x")
    if rng.shape != x.shape:
        raise ValueError("rng must have the same shape as x")
    # .contiguous() would hand the kernel a copy, leaving the caller's rng
    # untouched and the returned view backed by the wrong storage.
    if not rng.is_contiguous():
        raise ValueError("rng must be contiguous: the kernel writes the result into it")

    x = x.contiguous()
    _C.stochastic_round_fp8(
        _dl(rng), _dl(x), DTYPE_TO_CODE[output_type], x.numel(), _stream(x),
    )
    return rng.view(output_type)


# ---------------------------------------------------------------------------
# FP8 GEMM
# ---------------------------------------------------------------------------

def _weight_as_nk(b: torch.Tensor) -> torch.Tensor:
    """Return the weight as a contiguous (N, K) tensor.

    The B operand of ``a @ b`` arrives with shape (K, N). When it is a transposed
    view of a contiguous (N, K) weight, as it is for linear, the transpose is
    free; otherwise it costs a copy.
    """
    if b.dim() != 2:
        raise ValueError(f"expected a 2D weight, got {tuple(b.shape)}")
    bt = b.t()
    return bt if bt.is_contiguous() else bt.contiguous()


def scaled_mm_fp8(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """out = (a @ b) * scale_a * scale_b + bias, with a (M, K) and b (K, N) fp8."""
    # The kernel reads both operands as raw e4m3 bytes; anything else viewed as
    # uint8 would compute nonsense. _C is reachable directly, and this wrapper is a
    # public entry too, so gate here rather than trust the caller.
    if a.dtype is not torch.float8_e4m3fn or b.dtype is not torch.float8_e4m3fn:
        raise ValueError(
            f"scaled_mm_fp8 requires float8_e4m3fn operands, got a={a.dtype}, b={b.dtype}"
        )
    a = _aligned(a.contiguous())
    temporary_host_operands: list[torch.Tensor] = []
    b_nk = _weight_operand(
        _weight_as_nk(b), a.device, "b", temporary_host_operands=temporary_host_operands
    )

    m, k = a.shape
    n = b_nk.shape[0]
    if b_nk.shape[1] != k:
        raise ValueError(f"inner dimension mismatch: a K={k}, b K={b_nk.shape[1]}")

    # The GEMMs and the small-M GEMV read a row 16 bytes at a time.
    if k % 16 != 0:
        raise ValueError(f"scaled_mm_fp8 requires K divisible by 16, got {k}")
    # The kernel takes raw pointers on a's stream, so the scales and bias have to
    # live on a's device, and the epilogue indexes bias[col].
    scale_a = _scale_operand(scale_a, a.device)
    scale_b = _scale_operand(scale_b, a.device)
    if bias is not None:
        bias = _bias_operand(bias, n, a.device)

    out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    _C.scaled_mm_fp8(
        _dl(a.view(torch.uint8)), _dl(b_nk.view(torch.uint8)), _dl(out),
        _dl(scale_a), _dl(scale_b), None if bias is None else _dl(bias),
        m, n, k, DTYPE_TO_CODE[out_dtype], _stream(a),
    )
    _retain_host_operands_until_stream_complete(temporary_host_operands, a.device)
    return out


# scaled_mm_v2 reaches the fp8 kernel outside the registry's custom ops; this op
# keeps that call traceable under torch.compile instead of failing on fake tensors.
@torch.library.custom_op("comfy_kitchen::rdna1_scaled_mm_fp8", mutates_args=())
def _op_scaled_mm_fp8(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None,
    output_dtype_code: int,
) -> torch.Tensor:
    return scaled_mm_fp8(a, b, scale_a, scale_b, bias, DTYPE_CODE_TO_DTYPE[output_dtype_code])


@_op_scaled_mm_fp8.register_fake
def _op_scaled_mm_fp8_fake(a, b, scale_a, scale_b, bias, output_dtype_code):
    return torch.empty(
        (a.shape[0], b.shape[1]), dtype=DTYPE_CODE_TO_DTYPE[output_dtype_code], device=a.device)


# ---------------------------------------------------------------------------
# INT8 quantization + GEMM
# ---------------------------------------------------------------------------

def quantize_int8_rowwise(
    x: torch.Tensor,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if stochastic_rounding:
        return _eager.quantize_int8_rowwise(x, stochastic_rounding=stochastic_rounding)

    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    m, k = x2d.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    scales = torch.empty((m,), dtype=torch.float32, device=x.device)
    _C.quantize_int8_rowwise(_dl(x2d), _dl(q), _dl(scales), m, k, _stream(x))
    return q.reshape(x.shape), scales.reshape(*x.shape[:-1], 1)


def quantize_int8_tensorwise(
    x: torch.Tensor,
    scale: torch.Tensor | float | str | None = None,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    # A caller-supplied scale reduces to an elementwise quantize; only the
    # absmax-derived scale needs the fused reduction kernel.
    if stochastic_rounding or (scale is not None and not isinstance(scale, str)):
        return _eager.quantize_int8_tensorwise(x, scale=scale, stochastic_rounding=stochastic_rounding)

    xc = x.contiguous()
    q = torch.empty(xc.shape, dtype=torch.int8, device=x.device)
    out_scale = torch.empty((), dtype=torch.float32, device=x.device)
    scratch = torch.zeros((), dtype=torch.int32, device=x.device)
    _C.quantize_int8_tensorwise(
        _dl(xc), _dl(q), _dl(out_scale.reshape(1)), _dl(scratch.reshape(1)), xc.numel(), _stream(x)
    )
    return q, out_scale


def dequantize_int8_simple_dtype(
    q: torch.Tensor,
    scale: torch.Tensor,
    output_dtype_code: int,
) -> torch.Tensor:
    """Dequantize INT8 values into a requested floating dtype."""
    q = q.contiguous()
    output_dtype = DTYPE_CODE_TO_DTYPE[output_dtype_code]
    inner_dim = q.shape[-1] if q.dim() > 0 else 1

    if scale.numel() == 1:
        scale_mode = 0
    elif tuple(scale.shape) == tuple(q.shape):
        scale_mode = 1
    elif (
        q.dim() > 0
        and scale.dim() == q.dim()
        and tuple(scale.shape[:-1]) == tuple(q.shape[:-1])
        and scale.shape[-1] == 1
    ):
        scale_mode = 2
    else:
        return _eager.dequantize_int8_simple_dtype(q, scale, output_dtype_code)

    scale_arg = scale.to(device=q.device, dtype=torch.float32).contiguous()
    output = torch.empty(q.shape, dtype=output_dtype, device=q.device)
    _C.dequantize_int8_simple(
        _dl(q),
        _dl(scale_arg.reshape(-1)),
        _dl(output),
        inner_dim,
        scale_mode,
        _stream(q),
    )
    return output


def dequantize_int8_convrot_weight_dtype(
    q: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    output_dtype_code: int,
) -> torch.Tensor:
    """Dequantize ConvRot INT8 weights and rotate them back to the original basis."""
    if q.dim() != 2:
        raise ValueError("ConvRot INT8 weight dequantization expects a 2D q tensor")

    q_2d = q.contiguous()
    m, k = q_2d.shape
    output_dtype = DTYPE_CODE_TO_DTYPE[output_dtype_code]
    if group_size not in (16, 64, 256) or k % group_size != 0:
        return _eager.dequantize_int8_convrot_weight_dtype(
            q_2d, scale, group_size, output_dtype_code
        )

    scale_arg = scale.to(device=q.device, dtype=torch.float32).reshape(-1).contiguous()
    output = torch.empty(q_2d.shape, dtype=output_dtype, device=q.device)
    _C.dequantize_int8_convrot_weight(
        _dl(q_2d),
        _dl(scale_arg),
        _dl(output),
        m,
        k,
        group_size,
        _stream(q),
    )
    return output


# Keyed by device and dtype: convrot_max_k() reports the LDS budget of whichever
# device is current and FP32 rows consume twice the LDS of FP16/BF16 rows.
_convrot_max_k: dict[tuple[int, torch.dtype], int] = {}


def _convrot_supported(
    k: int, group_size: int, device: torch.device, dtype: torch.dtype,
    *, int8_global_spill: bool = False,
) -> bool:
    """Whether the HIP ConvRot quantizer can handle a row of this width on ``device``.

    INT8 G=256 with ``int8_global_spill`` uses fused LDS or global spill; K need only
    divide the group size. Other paths stage the whole row in LDS (K bounded per device).
    The kernel rotates K/G whole groups; a partial trailing group would quantize
    uninitialized LDS. The LDS budget is read for the operand's device, not the
    process-current one.
    """
    if group_size not in (16, 64, 256) or k % group_size != 0:
        return False
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    if group_size == 256 and int8_global_spill:
        return True

    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, dtype)
    max_k = _convrot_max_k.get(key)
    if max_k is None:
        with torch.cuda.device(index):
            max_k = _C.convrot_max_k(DTYPE_TO_CODE[dtype])
        _convrot_max_k[key] = max_k
    return max_k > 0 and k <= max_k


def _rotate_quant_int8(
    x2d: torch.Tensor, group_size: int, input_act: str | None = None,
    act_weight: torch.Tensor | None = None, act_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k_in = x2d.shape
    # swiglu halves the row: the [gate | up] input is twice the quantized width.
    k = k_in // _input_act_width(input_act)
    q = torch.empty((m, k), dtype=torch.int8, device=x2d.device)
    scales = torch.empty((m,), dtype=torch.float32, device=x2d.device)
    x_arg = _operand(x2d, x2d.device, "x2d")
    spill_rotated = None
    spill_partials = None
    # check_convrot_k queries the current device's LDS budget, so pin it to the
    # operand's device rather than trusting the caller thread's current device.
    with torch.cuda.device(x2d.device):
        if group_size == 256 and _C.convrot_int8_needs_spill(m, k, DTYPE_TO_CODE[x2d.dtype]):
            spill_rotated = torch.empty((m, k), dtype=x2d.dtype, device=x2d.device)
            spill_partials = torch.empty((m, k // 256), dtype=torch.float32, device=x2d.device)
        _C.quantize_int8_convrot(
            _dl(x_arg),
            _dl(q),
            _dl(scales),
            None if spill_rotated is None else _dl(spill_rotated),
            None if spill_partials is None else _dl(spill_partials),
            m,
            k,
            group_size,
            _input_act_code(input_act),
            _stream(x2d),
            None if act_weight is None else _dl(act_weight),
            float(act_eps),
        )
    return q, scales


def _fused_rms_norm_ok(x: torch.Tensor, convrot: bool, group_size: int) -> bool:
    """Whether int8_linear's quantizer will run the fused G=256 kernel, the only
    one that implements rms_norm; the global spill and G=16/64 paths do not."""
    k = x.shape[-1]
    m = x.numel() // k if k else 0
    if not (convrot and group_size == 256 and m > 0 and k % 256 == 0
            and _convrot_supported(k, group_size, x.device, x.dtype, int8_global_spill=True)):
        return False
    # the spill answer reads the current device's LDS budget, as in _rotate_quant_int8
    with torch.cuda.device(x.device):
        return not _C.convrot_int8_needs_spill(m, k, DTYPE_TO_CODE[x.dtype])


def quantize_and_rotate_rowwise(
    x: torch.Tensor,
    h: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ConvRot rotation + rowwise int8 quantize.

    ``h`` is the pre-built Hadamard matrix the eager path multiplies by. The
    fused kernel synthesizes the same transform from radix-4 butterflies, so the
    argument is accepted and unused.
    """
    if stochastic_rounding or not _convrot_supported(
        x.shape[-1], group_size, x.device, x.dtype, int8_global_spill=True
    ):
        return _eager.quantize_and_rotate_rowwise(
            x, h, group_size, stochastic_rounding=stochastic_rounding
        )

    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    q, scales = _rotate_quant_int8(x2d, group_size)
    return q.reshape(x.shape), scales.reshape(*x.shape[:-1], 1)


def quantize_int8_convrot_weight(
    weight: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline ConvRot weight rotation + rowwise int8 quantize.

    Uses the same fused kernel as the activation path.
    """
    if stochastic_rounding or not _convrot_supported(
        weight.shape[-1], group_size, weight.device, weight.dtype, int8_global_spill=True
    ):
        return _eager.quantize_int8_convrot_weight(
            weight, group_size, stochastic_rounding=stochastic_rounding
        )

    w2d = weight.reshape(-1, weight.shape[-1]).contiguous()
    q, scales = _rotate_quant_int8(w2d, group_size)
    return q.reshape(weight.shape), scales.reshape(*weight.shape[:-1], 1)


def _vector_operand(v: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """A per-channel epilogue vector on ``device`` in ``dtype``, contiguous."""
    return v.to(device=device, dtype=dtype).reshape(-1).contiguous()


def _blas_linear(x_2d, weight, bias, residual, residual_scale, out_shape):
    """``residual + residual_scale * (x_2d @ weight.T + bias)`` on rocBLAS, reshaped to
    ``out_shape``, with no temporary beyond one staged weight chunk.

    A weight on another device (an offloaded host weight) is copied over in row chunks
    of at most _FALLBACK_SCRATCH_BYTES, each GEMM writing its column slice of the output
    in place, so it costs one chunk of VRAM rather than the whole weight: the footprint
    the kernel has when it reads the weight where it lies. The epilogue runs in place.
    """
    device = x_2d.device
    m = x_2d.shape[0]
    n, k = weight.shape
    out = torch.empty((m, n), dtype=x_2d.dtype, device=device)
    bias = None if bias is None else bias.to(device=device)
    rows = n
    if weight.device != device:
        rows = max(1, _FALLBACK_SCRATCH_BYTES // max(1, k * weight.element_size()))
    for n0 in range(0, n, rows):
        n1 = min(n, n0 + rows)
        w = weight[n0:n1].to(device=device, non_blocking=True)
        if bias is None:
            torch.mm(x_2d, w.t(), out=out[:, n0:n1])
        else:
            torch.addmm(bias[n0:n1], x_2d, w.t(), out=out[:, n0:n1])
        # freed before the next chunk is staged, so the allocator hands its block back
        # (stream-ordered: the copy into it queues behind this GEMM)
        del w
    out = out.view(out_shape)
    if residual is not None:
        # addcmul into its own input is elementwise, so it rounds exactly as out of place
        torch.addcmul(residual.to(device=device, dtype=out.dtype), out,
                      residual_scale.to(device=device, dtype=out.dtype), out=out)
    return out


def fp16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP16 GEMM on the thread-level GEMM with bias and an optional
    ``residual + residual_scale * out`` fused into the epilogue. Shapes the kernel
    declines run rocBLAS through _blas_linear, which keeps the kernel's footprint."""
    if residual is not None and residual_scale is None:
        raise ValueError("fp16_linear: residual requires residual_scale")

    orig_shape = x.shape
    x_2d = x if x.dim() == 2 and x.is_contiguous() else x.reshape(-1, x.shape[-1]).contiguous()
    m = x_2d.shape[0]
    n, k = weight.shape
    out_shape = (*orig_shape[:-1], n)

    supported = (
        x.dtype == torch.float16
        and weight.dtype == torch.float16
        and (weight.device == x.device or (weight.device.type == "cpu" and weight.is_pinned()))
        and x_2d.shape[1] == k
        # the tile stager issues 16-byte row loads; a misaligned view falls back, as on CUDA
        and x_2d.data_ptr() % 16 == 0
        and (bias is None or bias.dtype == torch.float16)
        and (residual is None or (residual.dtype == torch.float16
                                  and residual_scale.dtype == torch.float16))
    )
    temporary_host_operands: list[torch.Tensor] = []
    if supported:
        weight = _weight_operand(
            weight, x.device, "weight", temporary_host_operands=temporary_host_operands
        )
        supported = weight.data_ptr() % 16 == 0
    if not supported:
        # the kernel path takes bias and residual from any device, so the fallback must too
        return _blas_linear(x_2d, weight, bias, residual, residual_scale, out_shape)

    out = torch.empty((m, n), dtype=torch.float16, device=x.device)
    bias_arg = None if bias is None else _vector_operand(bias, x.device, torch.float16)
    resid_arg = rscale_arg = None
    if residual is not None:
        resid_arg = residual.to(device=x.device).reshape(m, n).contiguous()
        rscale_arg = _vector_operand(residual_scale, x.device, torch.float16)
    served = _C.fp16_gemm(
        _dl(x_2d), _dl(weight), _dl(out),
        None if bias_arg is None else _dl(bias_arg),
        None if rscale_arg is None else _dl(rscale_arg),
        None if resid_arg is None else _dl(resid_arg),
        m, n, k, _stream(x),
    )
    if not served:
        out = _blas_linear(x_2d, weight, bias_arg, resid_arg, rscale_arg, (m, n))
    _retain_host_operands_until_stream_complete(temporary_host_operands, x.device)
    return out if len(orig_shape) == 2 else out.reshape(out_shape)


# Weight elements from which 9 to 16 rows run as two GEMVs (see fp16_packed_linear).
_GEMV_PAIR_WEIGHT = 2**24


def fp16_packed_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    weight_amax: torch.Tensor | None = None,
) -> torch.Tensor:
    """Linear on packed fp16 math, each fp16 partial sum folded into fp32 every 32
    products (_PACKED_STAGE_PRODUCTS), stored as ``out_dtype`` (x's dtype by default). x (any float dtype, any range) is scaled per
    row by a power of two against ``weight_amax`` (the largest |weight|, computed when
    not given) so no fp16 partial sum overflows. Up to 8 rows run a GEMV in fp32 math over
    the weight instead, which also takes a bf16 or fp32 weight in place (exact in fp32, so
    decode casts no weight), and 9 to 16 rows over a large weight run it twice: the short-M
    GEMM tiles fetch the weight at a fraction of the GEMV's rate (1.2-2.2x measured from
    2**24 weight elements). Shapes the kernel declines run torch."""
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    m = x_2d.shape[0]
    n, k = weight.shape
    out_shape = (*x.shape[:-1], n)
    if 8 < m <= 16 and n * k >= _GEMV_PAIR_WEIGHT:
        out = torch.cat([fp16_packed_linear(x_2d[:8], weight, bias, out_dtype),
                         fp16_packed_linear(x_2d[8:], weight, bias, out_dtype)])
        return out.reshape(out_shape)
    if bias is not None:
        bias = bias.to(device=x.device)
    if (
        (weight.dtype == torch.float16 or (m <= 8 and weight.dtype in (torch.bfloat16, torch.float32)))
        and weight.device == x.device
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and (bias is None or bias.is_contiguous())
    ):
        x16 = torch.empty((m, k), dtype=torch.float16, device=x.device)
        row_scale = torch.empty(m, dtype=torch.float32, device=x.device)
        if weight_amax is None:
            # the small-M GEMV (m <= 8) runs in fp32 and reads no amax
            weight_amax = row_scale[:1] if m <= 8 else torch.linalg.vector_norm(weight, float("inf"), dtype=torch.float32)
        out = torch.empty((m, n), dtype=out_dtype, device=x.device)
        # the GEMM's tiled layout of the scaled rows, in whole tiles of 128, where it takes
        # its square tile (never at 64 rows or fewer, nor under K = 640: ops/gemm_f16_packed.hip)
        x16t = (torch.empty((-(-m // 128) * 128, k), dtype=torch.float16, device=x.device)
                if m > 64 and k >= 640 else None)
        if _C.fp16_packed_linear(
            _dl(x_2d), _dl(weight), _dl(weight_amax.reshape(1)), _dl(x16),
            None if x16t is None else _dl(x16t), _dl(row_scale),
            None if bias is None else _dl(bias), _dl(out), m, n, k, DTYPE_TO_CODE[out_dtype],
            _stream(x),
        ):
            return out.reshape(out_shape)
    return _eager.fp16_packed_linear(x, weight.to(x.device), bias, out_dtype)


def q8_0_linear(
    x: torch.Tensor,
    raw: torch.Tensor,
    out_features: int,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Linear against a GGUF Q8_0 weight (raw bytes). Where the packed GEMM takes its square
    tile (ops/gemm_f16_packed.hip, launch_q8_0_packed_linear_kernel), the blocks are
    repacked into int8 codes and a [K / 32, N] scale table, which the tiled GEMM reads in
    place, applying each block's scale as it folds the stage the block covers: the int8
    ConvRot path's kernel at the weight's own precision, with no fp16 copy of the weight.
    Elsewhere the weight is dequantized to fp16 for fp16_packed_linear."""
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    m, k = x_2d.shape
    n = out_features
    out_shape = (*x.shape[:-1], n)
    if bias is not None:
        bias = bias.to(device=x.device).contiguous()
    if (m > 64 and k % 32 == 0 and n % 8 == 0 and raw.device == x.device and raw.is_contiguous()
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16)):
        dev = x.device
        x16 = torch.empty((m, k), dtype=torch.float16, device=dev)
        x16t = torch.empty((-(-m // 128) * 128, k), dtype=torch.float16, device=dev)
        row_scale = torch.empty(m, dtype=torch.float32, device=dev)
        codes = torch.empty((n, k), dtype=torch.int8, device=dev)
        scales = torch.empty((k // 32, n), dtype=torch.float16, device=dev)
        # the codes' bound, |q| <= 127, stands in for the weight's largest element
        w_amax = torch.full((1,), 127.0, dtype=torch.float32, device=dev)
        out = torch.empty((m, n), dtype=out_dtype, device=dev)
        if _C.q8_0_packed_linear(
            _dl(x_2d), _dl(raw.reshape(-1)), _dl(w_amax), _dl(x16), _dl(x16t), _dl(row_scale),
            _dl(codes), _dl(scales), None if bias is None else _dl(bias), _dl(out), m, n, k,
            DTYPE_TO_CODE[out_dtype], _stream(x),
        ):
            return out.reshape(out_shape)
    weight = _eager.quantization.dequantize_q8_0(raw, n, k)
    return fp16_packed_linear(x, weight, bias, out_dtype)


def q4_k_linear(
    x: torch.Tensor,
    raw: torch.Tensor,
    out_features: int,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Linear against a GGUF Q4_K weight (raw bytes), as q8_0_linear: the super-blocks are
    repacked into centred codes (q - 8) and per-32-element scale and offset tables, and the tiled GEMM
    applies each scale, and subtracts each offset times the row's sum over its 32 elements,
    as it folds the stage they cover. Elsewhere the weight is dequantized to fp16 for
    fp16_packed_linear."""
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    m, k = x_2d.shape
    n = out_features
    out_shape = (*x.shape[:-1], n)
    if bias is not None:
        bias = bias.to(device=x.device).contiguous()
    if (m > 64 and k % 256 == 0 and n % 8 == 0 and raw.device == x.device and raw.is_contiguous()
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16)):
        dev = x.device
        x16 = torch.empty((m, k), dtype=torch.float16, device=dev)
        x16t = torch.empty((-(-m // 128) * 128, k), dtype=torch.float16, device=dev)
        row_scale = torch.empty(m, dtype=torch.float32, device=dev)
        codes = torch.empty((n, k), dtype=torch.int8, device=dev)
        scales = torch.empty((k // 32, n), dtype=torch.float16, device=dev)
        offsets = torch.empty((k // 32, n), dtype=torch.float16, device=dev)
        row_sums = torch.empty((k // 32, m), dtype=torch.float32, device=dev)
        # the centred codes' bound, |q - 8| <= 8, stands in for the weight's largest element
        w_amax = torch.full((1,), 8.0, dtype=torch.float32, device=dev)
        out = torch.empty((m, n), dtype=out_dtype, device=dev)
        if _C.q4_k_packed_linear(
            _dl(x_2d), _dl(raw.reshape(-1)), _dl(w_amax), _dl(x16), _dl(x16t), _dl(row_scale),
            _dl(codes), _dl(scales), _dl(offsets), _dl(row_sums),
            None if bias is None else _dl(bias), _dl(out), m, n, k, DTYPE_TO_CODE[out_dtype], _stream(x),
        ):
            return out.reshape(out_shape)
    weight = _eager.quantization.dequantize_q4_k(raw, n, k)
    return fp16_packed_linear(x, weight, bias, out_dtype)


# Acts the HIP fused quantizer implements; anything else is applied eagerly so
# new act codes degrade gracefully instead of erroring in the kernel. rms_norm is
# folded as well, but only where _fused_rms_norm_ok holds.
_HIP_FUSED_ACTS = (None, "none", "gelu_tanh", "swiglu")


def _int8_convrot_packed_linear(
    x2d: torch.Tensor,
    input_act: str | None,
    act_weight: torch.Tensor | None,
    act_eps: float,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """ConvRot INT8 linear on the packed fp16 GEMM, or None where the fused rotation
    does not fit. With no int8 dot instructions, the INT8 weights (exact in fp16) run
    faster against fp16 rows than int8-rounded ones. The GEMM reads the INT8 weight where
    it lies; x16t is scratch for its tiled layout of the rotated rows, in whole tiles of 128.
    """
    m = x2d.shape[0]
    n, k = weight.shape
    x16 = torch.empty((m, k), dtype=torch.float16, device=x2d.device)
    x16t = torch.empty((-(-m // 128) * 128, k), dtype=torch.float16, device=x2d.device)
    row_scale = torch.empty((m,), dtype=torch.float32, device=x2d.device)
    out = torch.empty((m, n), dtype=out_dtype, device=x2d.device)
    with torch.cuda.device(x2d.device):
        served = _C.int8_convrot_packed_linear(
            _dl(x2d), _input_act_code(input_act), None if act_weight is None else _dl(act_weight),
            float(act_eps), _dl(weight), _dl(weight_scale),
            0 if weight_scale.numel() == 1 else 1,
            None if bias is None else _dl(_bias_operand(bias, n, x2d.device)),
            _dl(x16), _dl(x16t), _dl(row_scale), _dl(out), m, n, k, DTYPE_TO_CODE[out_dtype],
            _stream(x2d),
        )
    return out if served else None


def int8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = False,
    convrot_groupsize: int = 256,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """INT8 linear with dynamic row-wise activation quantization."""
    # Rejected here so every route fails the same way, not just the fused one.
    _input_act_code(input_act)
    act_weight = None
    if input_act == "rms_norm":
        if input_act_weight is None:
            raise ValueError("input_act 'rms_norm' requires act_weight")
        if (
            input_act_weight.numel() == x.shape[-1]
            and _fused_rms_norm_ok(x, convrot, convrot_groupsize)
        ):
            act_weight = _operand(
                input_act_weight.reshape(-1).to(dtype=x.dtype), x.device, "input_act_weight")
    if input_act not in _HIP_FUSED_ACTS and act_weight is None:
        x = _apply_input_act(x, input_act, input_act_weight, input_act_eps)
        input_act = None
    # k_act is the activated (quantized) row width: swiglu halves the raw row.
    k_act = x.shape[-1] // _input_act_width(input_act)
    if k_act != weight.shape[-1]:
        raise ValueError(
            f"Input and weight inner dimensions must match, got {k_act} and {weight.shape[-1]}"
        )

    temporary_host_operands: list[torch.Tensor] = []
    weight = _weight_operand(
        weight, x.device, "weight", temporary_host_operands=temporary_host_operands
    )
    weight_scale = weight_scale.to(device=x.device, dtype=torch.float32).reshape(-1)
    if weight_scale.numel() not in (1, weight.shape[0]):
        raise ValueError(
            f"INT8 weight scale must be scalar or per-output-channel, got {tuple(weight_scale.shape)}"
        )

    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    m = x2d.shape[0]
    k = k_act
    n = weight.shape[0]

    # The GEMMs and the small-M GEMV read a row 16 bytes at a time.
    if k % 16 != 0:
        raise ValueError(f"int8_linear requires K divisible by 16, got {k}")

    if convrot:
        if convrot_groupsize not in (16, 64, 256):
            raise ValueError(f"ConvRot group size must be 16, 64 or 256, got {convrot_groupsize}")
        if k % convrot_groupsize != 0:
            raise ValueError(
                f"ConvRot group size {convrot_groupsize} does not divide input features {k}"
            )
        if not _convrot_supported(
            k, convrot_groupsize, x.device, x.dtype, int8_global_spill=True
        ):
            # Past the fused quantizer's reach: rotate here and quantize the rotated row
            # like an unrotated one. Not eager's int8_linear, whose torch._int_mm has no
            # hipBLASLt kernel for this device.
            x2d = _apply_input_act(x2d, input_act)
            h = _build_hadamard(convrot_groupsize, device=x.device, dtype=x2d.dtype)
            x2d = _rotate_activation(x2d, h, convrot_groupsize).contiguous()
            input_act = None
            convrot = False
    if convrot:
        if convrot_groupsize == 256 and m > 8 and weight.device.type != "cpu":
            out = _int8_convrot_packed_linear(
                x2d, input_act, act_weight, input_act_eps, weight, weight_scale, bias, out_dtype)
            if out is not None:
                return _apply_residual(out.reshape(*orig_shape[:-1], n), residual, residual_scale)
        # The only route that absorbs the activation; the rest apply it eagerly.
        q, x_scale = _rotate_quant_int8(
            x2d, convrot_groupsize, input_act, act_weight, input_act_eps)
    else:
        x2d = _apply_input_act(x2d, input_act)
        q = torch.empty((m, k), dtype=torch.int8, device=x.device)
        x_scale = torch.empty((m,), dtype=torch.float32, device=x.device)
        _C.quantize_int8_rowwise(_dl(x2d), _dl(q), _dl(x_scale), m, k, _stream(x))

    x_scale = x_scale.reshape(-1).contiguous()
    if bias is not None:
        bias = _bias_operand(bias, n, x.device)

    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    _C.int8_gemm(
        _dl(q), _dl(weight), _dl(out),
        _dl(x_scale), _dl(weight_scale), 0 if weight_scale.numel() == 1 else 1,
        None if bias is None else _dl(bias),
        m, n, k, DTYPE_TO_CODE[out_dtype], _stream(x),
    )
    _retain_host_operands_until_stream_complete(temporary_host_operands, x.device)
    # Unlike CUDA, the residual is not folded into the epilogue: the per-element
    # residual reads there cost more than a separate addcmul at the output widths
    # pre-norm blocks apply it to.
    return _apply_residual(out.reshape(*orig_shape[:-1], n), residual, residual_scale)


# ---------------------------------------------------------------------------
# Grouped W4A8 over the INT8 GEMM
# ---------------------------------------------------------------------------

def _dequant_int4_grouped_to_int8(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    codebook: torch.Tensor | None,
    group_size: int,
) -> torch.Tensor:
    """Decode packed 3/4/5/6-bit weights to the grouped INT8 grid the GEMM consumes."""
    n, k, _bits = _w4a8_geometry(qdata, s_rel, group_size)
    device = qdata.device
    qdata_arg = _operand(qdata, device, "qdata")
    scale_code = DTYPE_TO_CODE[s_rel.dtype]
    # fp8 crosses the binding as raw bytes, as it does everywhere else here.
    s_rel_arg = _operand(s_rel, device, "s_rel")
    if s_rel.dtype == torch.float8_e4m3fn:
        s_rel_arg = s_rel_arg.view(torch.uint8)
    codebook_arg = (
        None
        if codebook is None
        else codebook.to(device=device, dtype=torch.float32).reshape(-1).contiguous()
    )

    out = torch.empty((n, k), dtype=torch.int8, device=device)
    _C.dequant_int4_grouped_to_int8(
        _dl(qdata_arg),
        _dl(s_rel_arg),
        scale_code,
        None if codebook_arg is None else _dl(codebook_arg),
        _dl(out),
        n,
        k,
        group_size,
        _stream(qdata),
    )
    return out


def _tuning_env_int(name: str, default: int) -> int:
    """A non-negative tuning knob from the environment, or ``default``.

    These are read at import, and the backend is imported unguarded, so letting a
    typo raise would take out ``import comfy_kitchen`` itself rather than just the
    knob. A tuning value is never worth that.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("ignoring non-integer %s=%r, using %d", name, raw, default)
        return default


# A chunk is worth decoding separately only while it is still cached when the GEMM
# reads it back, so the target is the device's own L2 rather than a tuned constant.
# The cap matches the CUDA backend's chunk width, keeping a shallow K from making a
# chunk pointlessly wide; the floor keeps a deep K from starving the GEMM's N grid,
# which costs far more than the decode saves.
_W4A8_MAX_CHUNK_COLS = _tuning_env_int("COMFY_KITCHEN_W4A8_CHUNK_COLS", 4096)
_W4A8_MIN_CHUNK_COLS = 1024
# Chunking pays while the decode, not the GEMM, sets the cost. Where that crossover
# sits depends on the part, so the limit is the conservative end of what measured as
# a win on every shape tried: above it the weight is decoded in one pass, which is
# what this path did before chunking, so a part that crosses over later loses only
# the extra win rather than regressing.
_W4A8_CHUNK_MAX_ROWS = _tuning_env_int("COMFY_KITCHEN_W4A8_CHUNK_MAX_ROWS", 64)
# Matches kW4a8GemvMaxM in ops/w4a8_gemv.hip: past it the weight pass is amortized
# over enough rows that the tiled GEMM wins, and the kernel holds one accumulator
# per row in registers.
_W4A8_GEMV_MAX_ROWS = 8
_W4A8_FALLBACK_L2_BYTES = 4 << 20
_w4a8_l2_bytes: dict[int, int] = {}


def _w4a8_chunk_cols(m: int, n: int, k: int, device: torch.device) -> int:
    """How many weight columns to decode before running the GEMM on them.

    ``n`` decodes the weight in one pass, which is what the chunked launcher does
    with a single chunk.
    """
    if m > _W4A8_CHUNK_MAX_ROWS or not _W4A8_MAX_CHUNK_COLS:
        return n

    index = device.index if device.index is not None else torch.cuda.current_device()
    budget = _w4a8_l2_bytes.get(index)
    if budget is None:
        props = torch.cuda.get_device_properties(index)
        budget = getattr(props, "L2_cache_size", 0) or _W4A8_FALLBACK_L2_BYTES
        _w4a8_l2_bytes[index] = budget

    # Rounded to the widest N tile, so a chunk boundary never splits one.
    cols = min(_W4A8_MAX_CHUNK_COLS, max(_W4A8_MIN_CHUNK_COLS, budget // max(k, 1) // 128 * 128))
    return min(n, cols)


def _w4a8_int8_linear_chunked(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor | None,
    bias: torch.Tensor | None,
    group_size: int,
    convrot_groupsize: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    n, k, _bits = _w4a8_geometry(qdata, s_rel, group_size)
    device = x.device
    orig_shape = x.shape
    x2d = x.reshape(-1, k).contiguous()
    m = x2d.shape[0]

    # Rotated and quantized once: the chunk loop only walks the weight.
    xq, xs = _rotate_quant_int8(x2d, convrot_groupsize)

    scale_code = DTYPE_TO_CODE[s_rel.dtype]
    s_rel_arg = _operand(s_rel, device, "s_rel")
    if s_rel.dtype == torch.float8_e4m3fn:
        s_rel_arg = s_rel_arg.view(torch.uint8)
    codebook_arg = (
        None
        if codebook is None
        else codebook.to(device=device, dtype=torch.float32).reshape(-1).contiguous()
    )
    s_channel_arg = s_channel.to(device=device, dtype=torch.float32).reshape(-1).contiguous()
    bias_arg = None if bias is None else _bias_operand(bias, n, device)

    qdata_arg = _operand(qdata, device, "qdata")
    xs_arg = xs.reshape(-1).contiguous()
    out = torch.empty((m, n), dtype=out_dtype, device=device)

    # Decode fast path: the GEMV dequantizes in registers, so the INT8 weight never
    # reaches memory. Bit-exact with the chunked path below, and it declines any
    # shape it cannot take rather than the caller having to predict the envelope.
    if m <= _W4A8_GEMV_MAX_ROWS and s_rel.dtype == torch.float8_e4m3fn:
        used = _C.w4a8_codebook_gemv(
            _dl(xq),
            _dl(qdata_arg),
            _dl(s_rel_arg),
            None if codebook_arg is None else _dl(codebook_arg),
            _dl(s_channel_arg),
            _dl(xs_arg),
            None if bias_arg is None else _dl(bias_arg),
            _dl(out),
            m,
            n,
            k,
            group_size,
            DTYPE_TO_CODE[out_dtype],
            _stream(x),
        )
        if used:
            return out.reshape(*orig_shape[:-1], n)

    # An empty weight has no chunk to size; the loop then has nothing to walk.
    chunk_cols = max(1, _w4a8_chunk_cols(m, n, k, device))
    workspace = torch.empty((chunk_cols, k), dtype=torch.int8, device=device)
    _C.w4a8_int8_gemm_chunked(
        _dl(xq),
        _dl(qdata_arg),
        _dl(s_rel_arg),
        scale_code,
        None if codebook_arg is None else _dl(codebook_arg),
        _dl(s_channel_arg),
        _dl(xs_arg),
        None if bias_arg is None else _dl(bias_arg),
        _dl(workspace),
        _dl(out),
        m,
        n,
        k,
        group_size,
        chunk_cols,
        DTYPE_TO_CODE[out_dtype],
        _stream(x),
    )
    return out.reshape(*orig_shape[:-1], n)


# Keyed by device and group size: the fused requantize holds the rotated row and one
# float per group in LDS, so the widest K it can take is a property of whichever card
# the weight lives on.
_wxa8_requant_max_k: dict[tuple[int, int], int] = {}


def _requant_supported(k: int, group_size: int, device: torch.device, dtype: torch.dtype) -> bool:
    """Whether the fused requantize can take a row of this width on ``device``.

    The budget is read for the weight's own device rather than the process-current
    one, so a multi-GPU process asks the card the kernel will actually launch on.
    fp32 weights take the staged path, as on CUDA.
    """
    if not _EXT_AVAILABLE or k % 256 != 0 or k % group_size != 0:
        return False
    if dtype not in (torch.float16, torch.bfloat16):
        return False

    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, group_size)
    max_k = _wxa8_requant_max_k.get(key)
    if max_k is None:
        with torch.cuda.device(index):
            max_k = _C.wxa8_requant_max_k(group_size)
        _wxa8_requant_max_k[key] = max_k
    return max_k > 0 and k <= max_k


def _fused_quantize_wxa8(
    weight: torch.Tensor,
    bits: int,
    group_size: int,
    codebook: torch.Tensor | None,
    stochastic_rounding: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, torch.Tensor | None]:
    """ConvRot and requantize the raw weight in one launch, with no rotated copy."""
    n, k = weight.shape
    dev = weight.device
    if bits in (3, 4):
        cb = codebook.to(device=dev, dtype=torch.float32).contiguous()
    else:
        cb = torch.empty(0, dtype=torch.float32, device=dev)
    packed = torch.empty(n, k * bits // 8, dtype=torch.int8, device=dev)
    s_rel = torch.empty(n, k // group_size, dtype=torch.float8_e4m3fn, device=dev)
    s_channel = torch.empty(n, dtype=torch.float32, device=dev)
    with torch.cuda.device(dev):
        _C.quantize_wxa8_convrot_fused(
            _dl(_aligned(weight.contiguous())),
            _dl(cb),
            _dl(packed),
            _dl(s_rel.view(torch.uint8)),
            _dl(s_channel),
            n,
            k,
            bits,
            group_size,
            stochastic_rounding > 0,
            int(stochastic_rounding) if stochastic_rounding > 0 else 0,
            _stream(weight),
        )
    return packed, s_rel, s_channel, None, (cb if bits in (3, 4) else None)


_W4A8_STAGED_QUANT = _EXT_AVAILABLE
# The staged kernel keeps only K/16 fp32 group scales in LDS. Same limit as CUDA's,
# which reserves room for its static arrays within the 48 KiB default block limit.
_W4A8_STAGED_MAX_K = 16 * (47 * 1024 // 4)


def _quantize_w4a8_staged(
    weight: torch.Tensor,
    codebook: torch.Tensor,
    convrot_groupsize: int,
    stochastic_rounding: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, torch.Tensor]:
    """Rotate, then requantize in a second launch, a row block at a time so no full
    rotated copy is held. Every output is per row, so each block writes straight into
    its slice."""
    n, k = weight.shape
    dev = weight.device
    cb = codebook.to(device=dev, dtype=torch.float32).contiguous()
    packed = torch.empty(n, k // 2, dtype=torch.int8, device=dev)
    s_rel = torch.empty(n, k // 16, dtype=torch.float8_e4m3fn, device=dev)
    s_channel = torch.empty(n, dtype=torch.float32, device=dev)
    block = max(1, _QUANT_ROW_ELEM_BUDGET // max(k, 1))
    with torch.cuda.device(dev):
        for r0 in range(0, n, block):
            r1 = min(r0 + block, n)
            rot = _eager.rotate_int8_convrot_weight(weight[r0:r1].contiguous(), convrot_groupsize)
            # Offset per block like the eager packer, so blocks decorrelate yet stay deterministic.
            seed = stochastic_rounding + r0 if stochastic_rounding > 0 else 0
            _C.quantize_w4a8_convrot(
                _dl(rot.contiguous()),
                _dl(cb),
                _dl(packed[r0:r1]),
                _dl(s_rel[r0:r1].view(torch.uint8)),
                _dl(s_channel[r0:r1]),
                r1 - r0,
                k,
                seed > 0,
                seed,
                _stream(weight),
            )
            del rot
    return packed, s_rel, s_channel, None, cb


def quantize_w4a8_int8_weight(
    weight: torch.Tensor,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    symmetric: bool = True,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
    codebook: bool = True,
    codebook_tensor: torch.Tensor | None = None,
    stochastic_rounding: int = 0,
    bits: int = 4,
    scale_search: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Prepare 3/4/5/6-bit weights: fused HIP ConvRot + requantize for the default
    configs (3/4-bit symmetric codebook g16, or 5/6-bit without the quantize-time scale
    search; fp8 scales). W4A8 the fused kernel declines takes the staged HIP requantize;
    everything else the chunked eager path."""
    validate_w4a8_weight_shape(weight, group_size, convrot_groupsize, bits,
                              codebook_tensor if symmetric and (bits == 3 or codebook) else None)
    layout_ok = (
        scale_dtype == torch.float8_e4m3fn
        and symmetric
        and (
            ((bits == 3 or (bits == 4 and codebook)) and group_size == 16)
            or (bits in (5, 6) and not scale_search and group_size in (16, 32, 64))
        )
    )
    fused_ok = (
        layout_ok
        and convrot_groupsize == 256
        and _requant_supported(weight.shape[1], group_size, weight.device, weight.dtype)
    )
    staged_ok = (
        layout_ok
        and not fused_ok
        and bits == 4
        and _W4A8_STAGED_QUANT
        and weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and weight.shape[1] <= _W4A8_STAGED_MAX_K
    )
    if fused_ok or staged_ok:
        cb = None
        if bits in (3, 4):
            cb = (
                codebook_tensor
                if codebook_tensor is not None
                else _decide_codebook(
                    weight, _eager.rotate_int8_convrot_weight, group_size, convrot_groupsize,
                    levels=16 if bits == 4 else 8,
                )
            )
        if staged_ok:
            return _quantize_w4a8_staged(weight, cb, convrot_groupsize, stochastic_rounding)
        return _fused_quantize_wxa8(weight, bits, group_size, cb, stochastic_rounding)
    return _quantize_w4a8_chunked(
        weight,
        _eager.rotate_int8_convrot_weight,
        group_size,
        convrot_groupsize,
        symmetric=symmetric,
        scale_dtype=scale_dtype,
        codebook=codebook,
        codebook_override=codebook_tensor,
        stochastic_rounding=stochastic_rounding,
        bits=bits,
        scale_search=scale_search,
    )


def dequantize_w4a8_int8_weight(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor | None = None,
    correction: torch.Tensor | None = None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode W4A8 storage into its physical [N, K] floating weight."""
    validate_w4a8_operands(
        qdata, s_rel, s_channel, codebook, correction, group_size, convrot_groupsize
    )
    int8_weight = _dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size)
    weight_rotated = _dequantize_w4a8_int8_weight_from_int8(
        int8_weight, s_channel, correction, group_size, output_dtype
    )
    # Rotating back has no HIP kernel. Eager applies the same orthonormal ConvRot
    # transform the fused activation path uses, and it is its own inverse.
    return _eager.rotate_int8_convrot_weight(weight_rotated, convrot_groupsize).to(output_dtype)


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
    """``x @ W.T + bias`` via the INT4/INT6 decode feeding the INT8 GEMM.

    The weight is decoded a column chunk at a time so a chunk is still cached when
    the GEMM reads it back, instead of the whole [N, K] INT8 weight round-tripping
    through global memory. At decode row counts even that is more traffic than the
    packed weight itself, so a few rows take a GEMV that dequantizes in registers
    and never writes the INT8 weight at all.
    """
    if residual is not None:
        return _apply_residual(
            w4a8_int8_linear(
                x, qdata, s_rel, s_channel, codebook, correction, bias, group_size,
                convrot_groupsize, out_dtype, input_act, input_act_weight,
                input_act_eps,
            ),
            residual,
            residual_scale,
        )
    x = _apply_input_act(x, input_act, input_act_weight, input_act_eps)
    _n, k, _bits = validate_w4a8_operands(
        qdata, s_rel, s_channel, codebook, correction, group_size, convrot_groupsize
    )
    if x.shape[-1] != k:
        raise ValueError(f"Input K={x.shape[-1]} does not match qdata K={k}")

    # The asymmetric zero-point correction is a rank-one term the INT8 epilogue
    # cannot express, so that layout runs off the dequantized weight instead.
    if correction is not None:
        weight = dequantize_w4a8_int8_weight(
            qdata,
            s_rel,
            s_channel,
            codebook=codebook,
            correction=correction,
            group_size=group_size,
            convrot_groupsize=convrot_groupsize,
            output_dtype=x.dtype,
        )
        return torch.nn.functional.linear(x, weight, bias).to(out_dtype)

    # The layout allows any ConvRot group that divides K; INT8 G=256 can spill to
    # global memory when K exceeds the fused LDS budget. int8_linear applies the
    # same test before its own fast path.
    if not _convrot_supported(
        x.shape[-1], convrot_groupsize, x.device, x.dtype, int8_global_spill=True
    ):
        int8_weight = _dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size)
        return int8_linear(x, int8_weight, s_channel, bias, out_dtype, True, convrot_groupsize)

    return _w4a8_int8_linear_chunked(
        x, qdata, s_rel, s_channel, codebook, bias, group_size, convrot_groupsize, out_dtype
    )


# ---------------------------------------------------------------------------
# ConvRot W4A4
# ---------------------------------------------------------------------------

_INT4_GROUP_SIZE = 64


def quantize_convrot_w4a4_weight(
    weight: torch.Tensor,
    convrot_groupsize: int = 256,
    quant_group_size: int = _INT4_GROUP_SIZE,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if quant_group_size != _INT4_GROUP_SIZE:
        raise ValueError(f"int4 MMA kernel requires quant_group_size {_INT4_GROUP_SIZE}")
    if stochastic_rounding or not _convrot_supported(
        weight.shape[-1], convrot_groupsize, weight.device, weight.dtype
    ):
        return _eager.quantize_convrot_w4a4_weight(
            weight, convrot_groupsize, quant_group_size, stochastic_rounding
        )

    w = weight.reshape(-1, weight.shape[-1]).contiguous()
    n, k = w.shape
    q = torch.empty((n, k // 2), dtype=torch.int8, device=w.device)
    scales = torch.empty((n,), dtype=torch.float32, device=w.device)
    # Pin the current device so check_convrot_k reads this operand's LDS budget.
    with torch.cuda.device(w.device):
        _C.convrot_quant_int4(_dl(w), _dl(q), _dl(scales), n, k, convrot_groupsize, _stream(w))
    return q, scales


def dequantize_convrot_w4a4_weight(
    qdata: torch.Tensor,
    scales: torch.Tensor,
    convrot_groupsize: int = 256,
    quant_group_size: int = _INT4_GROUP_SIZE,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    # Only the nibble unpack runs on device; the inverse rotation reuses the
    # eager Hadamard.
    from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard, _rotate_weight

    if quant_group_size != _INT4_GROUP_SIZE:
        raise ValueError(f"int4 MMA kernel requires quant_group_size {_INT4_GROUP_SIZE}")

    n, kp = qdata.shape
    unpacked = torch.empty((n, kp * 2), dtype=torch.int8, device=qdata.device)
    _C.unpack_int4(_dl(qdata.contiguous()), _dl(unpacked), n * kp, _stream(qdata))

    w_rot = unpacked.float() * scales.to(device=qdata.device, dtype=torch.float32).reshape(-1, 1)
    h = _build_hadamard(convrot_groupsize, device=qdata.device, dtype=torch.float32)
    return _rotate_weight(w_rot, h, convrot_groupsize).to(output_dtype)


def convrot_w4a4_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    wscales: torch.Tensor,
    bias: torch.Tensor | None = None,
    convrot_groupsize: int = 256,
    quant_group_size: int = _INT4_GROUP_SIZE,
    linear_dtype: str = "int4",
) -> torch.Tensor:
    if linear_dtype not in {"int4", "int8"}:
        raise ValueError(f"ConvRot W4A4 linear_dtype must be 'int4' or 'int8', got {linear_dtype!r}")
    if quant_group_size != _INT4_GROUP_SIZE:
        raise ValueError(f"int4 MMA kernel requires quant_group_size {_INT4_GROUP_SIZE}")
    if x.shape[-1] != qweight.shape[-1] * 2:
        raise ValueError(f"Input K={x.shape[-1]} does not match qweight K={qweight.shape[-1] * 2}")
    # An empty output (zero rows, or zero output features) does no packed reads; the
    # launcher accepts it, so return before the alignment checks below rather than
    # tripping over them. A zero-K input is not empty: its output is a pure bias
    # broadcast (an empty contraction sums to zero), so build it here rather than
    # launch, and never leak uninitialized values through torch.empty.
    if 0 in x.shape[:-1] or qweight.shape[0] == 0:
        return torch.empty((*x.shape[:-1], qweight.shape[0]), dtype=x.dtype, device=x.device)
    if x.shape[-1] == 0:
        out = torch.zeros((*x.shape[:-1], qweight.shape[0]), dtype=x.dtype, device=x.device)
        if bias is not None:
            out = out + _bias_operand(bias, qweight.shape[0], x.device)
        return out
    # The tile loader reads the packed row (K/2 bytes) in 16-byte chunks. A group
    # size of 16 alone would allow a K that packs to a partial chunk.
    if x.shape[-1] % 32 != 0:
        raise ValueError(f"convrot_w4a4_linear requires K divisible by 32, got {x.shape[-1]}")
    # A group size the kernel does not implement falls back to eager below rather
    # than raising here, so only the accepted sizes get the divisibility check.
    # Testing membership first also keeps a zero group size off the modulo.
    if convrot_groupsize in (16, 64, 256) and x.shape[-1] % convrot_groupsize != 0:
        raise ValueError(
            f"Input K={x.shape[-1]} not divisible by convrot_groupsize {convrot_groupsize}"
        )
    if not _convrot_supported(x.shape[-1], convrot_groupsize, x.device, x.dtype):
        return _eager.convrot_w4a4_linear(
            x,
            qweight.to(device=x.device),
            wscales,
            bias,
            convrot_groupsize,
            quant_group_size,
            linear_dtype,
        )

    if linear_dtype == "int8":
        # As on CUDA: the int4 weight is unpacked to int8 values and the whole
        # linear runs on the int8 GEMM with int8 activations.
        qw = _operand(qweight, x.device, "qweight")
        w_int8 = torch.empty((qw.shape[0], qw.shape[1] * 2), dtype=torch.int8, device=x.device)
        _C.unpack_int4(_dl(qw), _dl(w_int8), qw.numel(), _stream(x))
        return int8_linear(
            x, w_int8, wscales, bias, x.dtype,
            convrot=True, convrot_groupsize=convrot_groupsize,
        )

    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    m, k = x2d.shape
    n = qweight.shape[0]

    qact = torch.empty((m, k // 2), dtype=torch.int8, device=x.device)
    x_scale = torch.empty((m,), dtype=torch.float32, device=x.device)
    # Pin the current device so check_convrot_k reads this operand's LDS budget.
    with torch.cuda.device(x.device):
        _C.convrot_quant_int4(_dl(x2d), _dl(qact), _dl(x_scale), m, k, convrot_groupsize, _stream(x))

    wscales = wscales.to(device=x.device, dtype=torch.float32).reshape(-1)
    if wscales.numel() != n:
        raise ValueError(f"wscales must have {n} entries, got {wscales.numel()}")
    if bias is not None:
        bias = _bias_operand(bias, n, x.device)
    temporary_host_operands: list[torch.Tensor] = []
    qw = _weight_operand(
        qweight,
        x.device,
        "qweight",
        shape=(n, k // 2),
        temporary_host_operands=temporary_host_operands,
    )

    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _C.convrot_w4a4_gemm(
        _dl(qact), _dl(qw), _dl(out),
        _dl(x_scale), _dl(wscales), None if bias is None else _dl(bias),
        m, n, k, DTYPE_TO_CODE[x.dtype], _stream(x),
    )
    _retain_host_operands_until_stream_complete(temporary_host_operands, x.device)
    return out.reshape(*orig_shape[:-1], n)


# ---------------------------------------------------------------------------
# AWQ W4A16 and SVDQuant W4A4
# ---------------------------------------------------------------------------

def gemv_awq_w4a16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    wscales: torch.Tensor,
    wzeros: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_size: int = 64,
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    m, k = x2d.shape
    n = qweight.shape[0]

    # The inner loop decodes eight weights at a time and rescales the chunk once,
    # so a chunk must not straddle a group boundary.
    if group_size <= 0 or group_size % 8 != 0:
        raise ValueError(f"group_size must be a positive multiple of 8, got {group_size}")
    if k % group_size != 0:
        raise ValueError(f"K={k} not divisible by group_size={group_size}")
    if qweight.shape[1] * 2 != k:
        raise ValueError(f"qweight K//2={qweight.shape[1]} inconsistent with x K={k}")

    # The kernel decodes scales and zeros with a single dtype code, taken from
    # wscales; a wzeros of another dtype would be read as that one.
    wscales = _operand(wscales, x.device, "wscales", shape=(k // group_size, n))
    if wscales.dtype not in _EPILOGUE_DTYPES:
        raise ValueError(f"wscales dtype {wscales.dtype} is not supported")
    wzeros = _operand(wzeros, x.device, "wzeros", shape=(k // group_size, n)).to(wscales.dtype)
    qw = _operand(qweight, x.device, "qweight", shape=(n, k // 2))
    if bias is not None:
        bias = _bias_operand(bias, n, x.device)

    out_dtype = wscales.dtype
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    _C.gemv_awq_w4a16(
        _dl(x2d), _dl(qw), _dl(wscales), _dl(wzeros),
        None if bias is None else _dl(bias), _dl(out),
        m, n, k, group_size, _stream(x),
    )
    return out.reshape(*orig_shape[:-1], n)


_SVD_GROUP = 64


def quantize_svdquant_w4a4(
    x: torch.Tensor,
    smooth: torch.Tensor,
    lora_down: torch.Tensor,
    pad_size: int = 256,
    act_unsigned: bool = False,
    lora_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.dim() != 2:
        raise ValueError(f"expected 2D input, got shape {tuple(x.shape)}")
    m, k = x.shape
    if k % _SVD_GROUP != 0:
        raise ValueError(f"K={k} not divisible by group_size={_SVD_GROUP}")

    if pad_size <= 0:
        raise ValueError(f"pad_size must be positive, got {pad_size}")
    if lora_down.dim() != 2:
        raise ValueError(f"lora_down must be 2D, got {tuple(lora_down.shape)}")

    r = lora_down.shape[1]
    m_pad = -(-m // pad_size) * pad_size

    # The kernels take M, K and R with no bounds of their own, so every operand
    # has to match those extents and sit on x's device.
    xc = x.contiguous()
    # The kernel decodes smooth with the same dtype code it uses for ascales, which
    # is allocated from x.dtype, so a smooth of any other dtype would be read as
    # x.dtype and misdecoded.
    smooth = _operand(smooth.reshape(-1).to(x.dtype), x.device, "smooth", shape=(k,))
    lora_down = _operand(lora_down, x.device, "lora_down", shape=(k, r))
    # The LoRA branch is defined on the un-shifted, un-smoothed activation.
    lora_src = _operand(lora_x if lora_x is not None else x, x.device, "lora_x", shape=(m, k))

    # Padded rows stay zero: q = 0 and scale = 0 contribute nothing downstream.
    q = torch.zeros((m_pad, k // 2), dtype=torch.int8, device=x.device)
    ascales = torch.zeros((k // _SVD_GROUP, m_pad), dtype=x.dtype, device=x.device)
    lora_act = torch.zeros((m_pad, r), dtype=torch.float32, device=x.device)

    _C.svdquant_quantize(
        _dl(xc), _dl(smooth), _dl(q), _dl(ascales),
        m, m_pad, k, act_unsigned, _stream(x),
    )
    _C.svdquant_lora_down(
        _dl(lora_src), _dl(lora_down), _dl(lora_act[:m]), m, k, r, _stream(x)
    )
    return q, ascales, lora_act


def scaled_mm_svdquant_w4a4(
    act: torch.Tensor,
    wgt: torch.Tensor,
    ascales: torch.Tensor,
    wscales: torch.Tensor,
    lora_act_in: torch.Tensor,
    lora_up: torch.Tensor,
    bias: torch.Tensor | None = None,
    act_unsigned: bool = False,
) -> torch.Tensor:
    # act is the padded output of quantize_svdquant_w4a4, so M here is m_pad, which
    # is also the row stride of ascales. The kernel indexes ascales as g * M + row.
    if act.dim() != 2 or wgt.dim() != 2 or lora_up.dim() != 2:
        raise ValueError("act, wgt and lora_up must be 2D")

    m, k_half = act.shape
    n = wgt.shape[0]
    k = k_half * 2
    r = lora_up.shape[1]

    # One scale per 64-element group: a partial trailing group has no scale, and the
    # (K // 64, ...) scale shapes below would silently truncate it away.
    if k % _SVD_GROUP != 0:
        raise ValueError(f"K={k} not divisible by group_size={_SVD_GROUP}")

    # The kernel gets M, N, K and R but no tensor bounds, so each operand has to
    # match those extents and share act's device.
    dev = act.device
    act = _operand(act, dev, "act")
    wgt = _operand(wgt, dev, "wgt", shape=(n, k_half))
    ascales = _operand(ascales, dev, "ascales", shape=(k // _SVD_GROUP, m))
    wscales = _operand(wscales, dev, "wscales", shape=(k // _SVD_GROUP, n))
    if wscales.dtype not in _EPILOGUE_DTYPES:
        raise ValueError(f"wscales dtype {wscales.dtype} is not supported")
    lora_act_in = _operand(lora_act_in, dev, "lora_act_in", shape=(m, r))
    lora_up = _operand(lora_up, dev, "lora_up", shape=(n, r))
    if bias is not None:
        bias = _bias_operand(bias, n, dev)

    out = torch.empty((m, n), dtype=wscales.dtype, device=dev)
    _C.svdquant_gemm(
        _dl(act), _dl(wgt), _dl(out),
        _dl(ascales), _dl(wscales),
        _dl(lora_act_in), _dl(lora_up),
        None if bias is None else _dl(bias),
        m, n, k, r, act_unsigned, _stream(act),
    )
    return out


# ---------------------------------------------------------------------------
# Normalization and positional encoding
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Neighborhood attention
# ---------------------------------------------------------------------------


def na3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: Sequence[int],
    is_causal: Sequence[bool] | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Fused 3D neighborhood attention (NATTEN ``na3d`` semantics) over
    ``(B, T, H, W, NH, HD)`` tensors. See ops/na3d.hip."""
    causal = (False, False, False) if is_causal is None else tuple(is_causal)
    batch, t, h, w, num_heads, head_dim = q.shape
    if scale is None:
        scale = head_dim ** -0.5

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = torch.empty_like(q)
    _C.na3d(
        _dl(q),
        _dl(k),
        _dl(v),
        _dl(out),
        batch,
        t,
        h,
        w,
        num_heads,
        head_dim,
        int(kernel_size[0]),
        int(kernel_size[1]),
        int(kernel_size[2]),
        int(causal[0]),
        int(causal[1]),
        int(causal[2]),
        float(scale),
        DTYPE_TO_CODE[q.dtype],
        _stream(q),
    )
    return out


def _adaln_impl(kernel, x, scale, shift, eps) -> torch.Tensor:
    """``kernel`` is _C.adaln (LayerNorm) or _C.rms_adaln (RMSNorm)."""
    from comfy_kitchen.backends._modulation import adaln_prep_modulation

    orig_shape = x.shape
    d = x.shape[-1]
    n = x.numel() // d

    x_flat = x.reshape(n, d).contiguous()
    scale_flat, scale_group = adaln_prep_modulation(scale, x, n, d)
    shift_flat, shift_group = adaln_prep_modulation(shift, x, n, d)

    out = torch.empty_like(x_flat)
    kernel(
        _dl(x_flat), _dl(scale_flat), _dl(shift_flat), _dl(out),
        n, d, scale_group, shift_group, eps, _stream(x),
    )
    return out.reshape(orig_shape)


def adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _adaln_impl(_C.adaln, x, scale, shift, eps)


def rms_adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _adaln_impl(_C.rms_adaln, x, scale, shift, eps)


def _ndhwc_strides(t: torch.Tensor):
    """(w, h, d, n) element strides of an NDHWC-ordered view with a dense channel row, else None.
    Strides must keep the kernel's 16-byte vector loads aligned."""
    n, c = t.shape[0], t.shape[1]
    st = t.stride()
    # a zero H stride is the kernel's packed marker, so a broadcast view is copied instead
    if t.dim() != 5 or st[1] != 1 or st[4] != c or min(st[2], st[3]) <= 0:
        return None
    # the batch stride is never applied for a batch of one, and a frame window carries the
    # whole tensor's, which may not fit the kernel's 32-bit strides
    strides = (st[4], st[3], st[2], 0 if n == 1 else st[0])
    if any(s % 8 for s in strides) or any(s > 2**31 - 1 for s in strides):
        return None
    return strides


def _kernel_fp16_conv3d(x, weight, bias, residual, stride, acc_scale, out=None, padding=(0, 0, 0),
                        dilation=(1, 1, 1), out_dtype=torch.float16, ncdhw=False):
    """The packed fp16 GEMM's result, or None when it does not apply to this call. x and out
    may be NDHWC-ordered views of larger tensors, so a tiled convolution needs no per-tile
    copies. acc_scale is the power of two the epilogue multiplies back (see
    _simt_fp16_conv3d); bias and residual are in out_dtype, and with ncdhw the kernel writes
    a contiguous NCDHW out and reads residual in that layout.
    """
    n, c, d, h, w = x.shape
    k, _, t, r, s = weight.shape
    sd, sh, sw = stride
    pd, ph, pw = padding
    dd, dh, dw = dilation
    if min(sd, sh, sw) < 1 or min(dd, dh, dw) < 1:
        return None  # torch's conv reports the bad stride or dilation
    d, h, w = d + 2 * pd, h + 2 * ph, w + 2 * pw
    te, re, se = (t - 1) * dd + 1, (r - 1) * dh + 1, (s - 1) * dw + 1
    z, p, q = (d - te) // sd + 1, (h - re) // sh + 1, (w - se) // sw + 1
    supported = (
        x.dtype == torch.float16 and weight.dtype == torch.float16
        and weight.device == x.device and weight.shape[1] == c
        and (c % 8 == 0 or c < 8) and k % 8 == 0 and d >= te and h >= re and w >= se
        and (bias is None or (bias.dtype == out_dtype and bias.shape == (k,)))
        and (residual is None or (residual.dtype == out_dtype
                                  and residual.shape == (n, k, z, p, q)))
    )
    if not supported:
        return None
    if c < 8:
        # zero-pad pixel-sized channel counts (conv_in) to the 8-channel register width
        x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 0, 0, 8 - c))
        weight = torch.nn.functional.pad(weight, (0, 0, 0, 0, 0, 0, 0, 8 - c))
        c = 8
    cl = torch.channels_last_3d
    xs = _ndhwc_strides(x)
    if xs is None or x.is_contiguous(memory_format=cl):
        x = x.contiguous(memory_format=cl)
        xs = (0, 0, 0, 0)
    weight = weight.contiguous(memory_format=cl)
    out_format = torch.contiguous_format if ncdhw else cl
    # the epilogue reads both off raw pointers on x's stream
    bias = None if bias is None else bias.to(device=x.device).contiguous()
    residual = (None if residual is None
                else residual.to(device=x.device).contiguous(memory_format=out_format))
    if out is None:
        out = torch.empty((n, k, z, p, q), dtype=out_dtype, device=x.device,
                          memory_format=out_format)
    else:
        if out.shape != (n, k, z, p, q) or out.dtype != out_dtype or out.device != x.device:
            raise ValueError("fp16_conv3d: out must be an fp16 [N, K, Z, P, Q] tensor on x's device")
        if ncdhw:
            if not out.is_contiguous():
                return None
        # the epilogue writes a packed [N*Z*P*Q, K] matrix, so besides a packed tensor only a
        # frame window of a single batch fits
        elif not out.is_contiguous(memory_format=cl) and _ndhwc_strides(out) != (
                k, q * k, p * q * k, 0 if n == 1 else z * p * q * k):
            return None
        # blocks read operands other blocks may already have overwritten
        if any(t is not None and _tensors_overlap(out, t) for t in (x, weight, bias, residual)):
            return None
    # the tile stager issues 16-byte loads from x and the weight
    if x.data_ptr() % 16 or weight.data_ptr() % 16 or out.data_ptr() % 16:
        return None
    served = _C.fp16_conv3d(
        _dl(x), _dl(weight), None if bias is None else _dl(bias),
        None if residual is None else _dl(residual), _dl(out),
        n, d - 2 * pd, h - 2 * ph, w - 2 * pw, c, k, t, r, s, sd, sh, sw, _stream(x), *xs,
        pd=pd, ph=ph, pw=pw, acc_scale=_dl(acc_scale),
        dd=dd, dh=dh, dw=dw, out_ncdhw=ncdhw,
    )
    return out if served else None


# Products per fp16 half between the packed GEMM's folds into fp32, and the bound on
# their sum: kStageProducts and kStageSumLimit in ops/gemm_f16_packed.hip.
_PACKED_STAGE_PRODUCTS = 32
_PACKED_STAGE_SUM_LIMIT = 32768.0


def _simt_fp16_conv3d(x, weight, bias, residual, stride, padding, out=None, dilation=(1, 1, 1)):
    """fp16_conv3d on the packed fp16 GEMM, an implicit GEMM that
    measured 3-4.5x MIOpen's im2col + rocBLAS conv at Wan VAE decoder shapes (5.6-6.7 TFLOPS)
    and needs no im2col workspace. A packed fold's partial sums must stay in fp16's
    range, so the weight is divided by the power of two that bounds them, found on the
    device from both operands' largest elements, and the epilogue multiplies it back.
    """
    if x.shape[1] % 32 or x.dtype != torch.float16 or weight.dtype != torch.float16 \
            or weight.device != x.device:
        return None
    acc_scale = _packed_acc_scale(x, weight, scale_weight=True)
    return _kernel_fp16_conv3d(x, (weight / acc_scale).half(), bias, residual, stride, acc_scale,
                               out, padding, dilation)


def _transpose_cast(x, out, n, a, b, divisor, ap=0):
    """Packed [n, a, b] x into packed [n, b, ap] out in out's dtype (ap = a when 0, else each
    row's tail is zero-filled), divided by divisor (a one-element fp32 tensor); see
    ops/transpose_cast.hip."""
    _C.transpose_cast(_dl(x), _dl(out), n, a, b, _dl(divisor), _stream(x), ap)


def _dense(t):
    return t.is_contiguous() or t.is_contiguous(memory_format=torch.channels_last_3d)


def _packed_acc_scale(x, weight, scale_weight=False):
    """The power of two (a one-element fp32 tensor) to divide x by so that each packed
    partial sum against weight stays in fp16's range and x's largest element under 2**15;
    with scale_weight, the one to divide the weight by instead (at least 1). Dense tensors
    take ops/packed_scale.hip; a strided view of a larger tensor takes the same math in torch."""
    ratio = _PACKED_STAGE_PRODUCTS / _PACKED_STAGE_SUM_LIMIT
    if _dense(x) and _dense(weight):
        bits = torch.zeros(2, dtype=torch.int32, device=x.device)
        acc_scale = torch.empty(1, dtype=torch.float32, device=x.device)
        _C.packed_acc_scale(_dl(x), _dl(weight), _dl(bits), _dl(acc_scale), ratio, scale_weight,
                            _stream(x))
        return acc_scale
    inf = float("inf")
    x_amax = torch.linalg.vector_norm(x, inf, dtype=torch.float32)
    bound = x_amax * torch.linalg.vector_norm(weight, inf, dtype=torch.float32) * ratio
    if scale_weight:
        return torch.exp2(torch.log2(bound).ceil_().clamp_(min=0)).reshape(1)
    # the floor keeps an all-zero x's scale finite
    exponent = torch.maximum(torch.log2(bound), torch.log2(x_amax) - 15).ceil_().clamp_(min=-64)
    return torch.exp2(exponent).reshape(1)


def _scaled_ndhwc_copy(x, acc_scale):
    """Contiguous NCDHW x of any float dtype as the packed convs' operand: a channels_last_3d
    fp16 copy divided by acc_scale, its channels zero-padded to a multiple of 32 (the width
    of the gather's reads)."""
    n, c = x.shape[:2]
    cp = -(-c // 32) * 32
    x16 = torch.empty((n, cp, *x.shape[2:]), dtype=torch.float16, device=x.device,
                      memory_format=torch.channels_last_3d)
    _transpose_cast(x, x16, n, c, x[0, 0].numel(), acc_scale, cp)
    return x16


def _winograd_conv3d(x, weight, bias, stride, padding):
    """conv3d of a contiguous x with a [K, C, T, 3, 3] weight at stride (sd, 1, 1) on the
    Winograd kernel (ops/winograd_conv.hip), the result contiguous in x's dtype, or None for
    a shape it declines. x is taken to a scaled fp16 copy blocked by 16 channels,
    [N, C / 16, D, H, W, 16], one transpose_cast of x seen as [N * C / 16, 16, DHW]; the
    transforms add up to four inputs and scale the filter by up to 2.25, hence the wider
    accumulator scale."""
    n, c, d, h, w = x.shape
    k, _, t = weight.shape[:3]
    z = (d + 2 * padding[0] - t) // stride[0] + 1
    p, q = h + 2 * padding[1] - 2, w + 2 * padding[2] - 2
    # under 64 output tiles the blocks of 64 tiles run mostly empty (1.3-1.4x the implicit
    # GEMM's time at 1280 channels over 8x8; level at 64 tiles)
    if min(z, p, q) < 1 or min(padding) < 0 or c % 16 or n * z * ((p + 1) // 2) * ((q + 1) // 2) < 64:
        return None
    acc_scale = _packed_acc_scale(x, weight).mul_(16.0)
    x16 = torch.empty(x.numel(), dtype=torch.float16, device=x.device)
    _transpose_cast(x, x16, n * c // 16, 16, d * h * w, acc_scale)
    cp = c
    u = torch.empty(-(-k // 32) * (t * cp // 16) * 4096, dtype=torch.int32, device=x.device)
    out = torch.empty((n, k, z, p, q), dtype=x.dtype, device=x.device)
    served = _C.fp16_winograd_conv(
        _dl(x16), _dl(weight.contiguous()), None if bias is None else _dl(bias.contiguous()), _dl(out),
        _dl(u), n, d, h, w, cp, c, k, t, z, p, q, stride[0], *padding, _dl(acc_scale), _stream(x))
    return out if served else None


def fp16_packed_conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
    dilation: list[int],
) -> torch.Tensor:
    """conv3d with an fp16 weight on the packed fp16 implicit GEMM, x of any
    float dtype and range, the result in x's dtype and memory format (channels_last_3d or
    contiguous; contiguous when x's channels are not a multiple of 32, which the copy
    zero-pads up to one). A channels_last_3d fp16 x is read in place against a scaled weight
    (_simt_fp16_conv3d). Any other x is taken to an NDHWC fp16 copy, divided by the power
    of two that keeps each packed partial sum in fp16's range against the unscaled weight
    (and the copy's largest element under 2**15); the epilogue multiplies it back. A
    contiguous x is taken to that copy by _transpose_cast, as torch's strided copy between
    the layouts is 7-70x slower than a plain one here, and the epilogue writes its result
    NCDHW directly. No im2col workspace exists.
    Shapes the kernel declines run torch's conv in x's dtype."""
    cl = torch.channels_last_3d
    if weight.dtype == torch.float16 and weight.device == x.device:
        if bias is not None:
            bias = bias.to(device=x.device, dtype=x.dtype)
        c = x.shape[1]
        channels_last = c % 32 == 0 and x.is_contiguous(memory_format=cl)
        if channels_last and x.dtype == torch.float16:
            out = _simt_fp16_conv3d(x, weight, bias, None, stride, padding, dilation=dilation)
        else:
            if not channels_last:
                x = x.contiguous()
                if (weight.shape[3:] == (3, 3) and tuple(stride[1:]) == (1, 1)
                        and tuple(dilation) == (1, 1, 1) and weight.shape[1] == c and x.numel() > 0):
                    out = _winograd_conv3d(x, weight, bias, stride, padding)
                    if out is not None:
                        return out
            acc_scale = _packed_acc_scale(x, weight)
            if channels_last:
                x16 = torch.empty(x.shape, dtype=torch.float16, device=x.device, memory_format=cl)
                torch.div(x, acc_scale, out=x16)
            else:
                x16 = _scaled_ndhwc_copy(x, acc_scale)
                if x16.shape[1] != c:
                    weight = torch.nn.functional.pad(weight, (0, 0, 0, 0, 0, 0, 0, x16.shape[1] - c))
            out = _kernel_fp16_conv3d(x16, weight, bias, None, stride, acc_scale, padding=padding,
                                      dilation=dilation, out_dtype=x.dtype,
                                      ncdhw=not channels_last)
        if out is not None:
            return out
    return _eager.fp16_packed_conv3d(x, weight, bias, stride, padding, dilation)


def fp16_packed_conv_transpose3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
    output_padding: list[int],
) -> torch.Tensor:
    """conv_transpose3d (one group, no dilation) with an fp16 [C, K, T, R, S] weight on the
    packed fp16 implicit GEMM, x of any float dtype and range, the result contiguous in x's
    dtype. Output position o of an axis reads only the taps j with (o + padding - j) %
    stride == 0, so the transpose splits into one stride-1 conv per residue of o (a phase)
    over the taps of that residue: no zero-stuffed input and no wasted products. x is taken
    to the scaled NDHWC fp16 copy of fp16_packed_conv3d, the weight to [K, taps, C] once and
    from there to each phase's taps, and each phase's epilogue writes its positions of the
    output directly. Shapes the kernel declines run torch's conv_transpose3d in x's dtype."""
    n, c, *size = x.shape
    k, *taps = weight.shape[1:]
    full = [(i - 1) * s - 2 * p + t + op
            for i, s, p, t, op in zip(size, stride, padding, taps, output_padding, strict=True)]
    if (weight.dtype != torch.float16 or weight.device != x.device or weight.shape[0] != c
            or k % 8 or min(full) < 1 or min(stride) < 1 or min(padding) < 0 or n * c * k == 0):
        return _eager.fp16_packed_conv_transpose3d(x, weight, bias, stride, padding, output_padding)
    x = x.contiguous()
    acc_scale = _packed_acc_scale(x, weight)
    x16 = _scaled_ndhwc_copy(x, acc_scale)
    cp = x16.shape[1]
    ntaps = taps[0] * taps[1] * taps[2]
    wt = torch.empty((k, ntaps, cp), dtype=torch.float16, device=x.device)
    one = torch.ones(1, dtype=torch.float32, device=x.device)
    _transpose_cast(weight.contiguous(), wt, 1, c, k * ntaps, one, cp)
    if bias is not None:
        bias = bias.to(device=x.device, dtype=x.dtype).contiguous()
    out = torch.empty((n, k, *full), dtype=x.dtype, device=x.device)

    # per axis and residue r: (taps in correlation order, leading zero padding, positions)
    def phases(taps_a, s, p, o):
        for r in range(min(s, o)):
            js = list(range((r + p) % s, taps_a, s))[::-1]
            yield r, js, len(js) - 1 - (r + p) // s, len(range(r, o, s))

    plan = [(pz, pp, pq) for pz in phases(taps[0], stride[0], padding[0], full[0])
            for pp in phases(taps[1], stride[1], padding[1], full[1])
            for pq in phases(taps[2], stride[2], padding[2], full[2])]
    # every phase's taps as flat [T, R, S] indices, uploaded once
    order = torch.tensor([(t * taps[1] + r) * taps[2] + s for pz, pp, pq in plan
                          for t in pz[1] for r in pp[1] for s in pq[1]], device=x.device)
    start = 0
    for (rz, jt, pd, z), (rp, jr, ph, p), (rq, js, pw, q) in plan:
        count = len(jt) * len(jr) * len(js)
        if count == 0:  # stride past the filter: these positions see no tap
            view = out[:, :, rz::stride[0], rp::stride[1], rq::stride[2]]
            view.zero_() if bias is None else view.copy_(bias.reshape(1, k, 1, 1, 1))
            continue
        wp = wt.index_select(1, order[start:start + count])
        start += count
        if not _C.fp16_conv3d_phase(
            _dl(x16), _dl(wp), None if bias is None else _dl(bias), _dl(out), n, *size, cp, k,
            len(jt), len(jr), len(js), z, p, q, pd, ph, pw, *stride, rz, rp, rq, *full,
            _dl(acc_scale), _stream(x),
        ):
            return _eager.fp16_packed_conv_transpose3d(x, weight, bias, stride, padding,
                                                       output_padding)
    return out


def _depthwise(x, weight, bias, stride, padding, dilation, out_size, transpose):
    n, c, *size = x.shape
    x = x.contiguous()
    weight = weight.to(device=x.device).contiguous()
    if bias is not None:
        bias = bias.to(device=x.device).contiguous()
    out = torch.empty((n, c, *out_size), dtype=x.dtype, device=x.device)
    _C.depthwise_conv3d(_dl(x), _dl(weight), None if bias is None else _dl(bias), _dl(out), n, c,
                        *size, *out_size, *weight.shape[2:], *stride, *padding, *dilation,
                        transpose, _stream(x))
    return out


def depthwise_conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
    dilation: list[int],
) -> torch.Tensor:
    """conv3d with one [1, T, R, S] filter per channel (groups == channels), zero padding, any
    float dtypes, the result contiguous in x's dtype; see ops/depthwise_conv.hip."""
    out_size = [(i + 2 * p - (t - 1) * d - 1) // s + 1 if min(s, d) > 0 else 0
                for i, s, p, t, d in zip(x.shape[2:], stride, padding, weight.shape[2:], dilation, strict=True)]
    if weight.shape[:2] != (x.shape[1], 1) or min(out_size) < 1 or min(padding) < 0 or x.numel() == 0:
        return _eager.depthwise_conv3d(x, weight, bias, stride, padding, dilation)
    return _depthwise(x, weight, bias, stride, padding, dilation, out_size, False)


@functools.cache
def _winograd_groups(device: torch.device) -> int:
    """Workgroups for MIOpen's Winograd kernels on device, or 0 where they do not run: they
    are gfx10 code objects, built in CU mode with one workgroup per CU. torch reports the
    gfx10 WGPs, two CUs each (36 groups on the 18-WGP RX 5600M, MIOpen's count; 18 ran
    1.4x slower and 54 or 72 1.1-1.2x)."""
    props = torch.cuda.get_device_properties(device)
    return 2 * props.multi_processor_count if props.gcnArchName.startswith("gfx1010") else 0


def fp32_winograd_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
) -> torch.Tensor:
    """fp32 conv2d with zero padding at stride 1 or 2 on MIOpen's Winograd RxS kernels
    (miopen_winograd/), the fp32 kernels MIOpen itself runs on gfx1010, without its search
    on each new shape: f2x3 at stride 1 up to 5x5 filters, f3x2 at stride 2 and for larger
    filters, as MIOpen's own timings fall (f2x3 1.7-3.5x faster at stride-1 3x3 and 5x5,
    f3x2 1.5-1.8x faster at stride 2 and 7x7). Accumulation is fp32 (error ~1e-6). Shapes
    past the kernels' limits (IsShaderConstraintsMetV30 in MIOpen) run torch's conv2d."""
    n, c, h, w = x.shape
    k, _, r, s = weight.shape
    ph, pw = padding
    st = stride[0]
    oh, ow = (h + 2 * ph - r) // st + 1, (w + 2 * pw - s) // st + 1
    lim = 1 << 16
    groups = _winograd_groups(x.device) if x.is_cuda else 0
    if (groups == 0 or stride[0] != stride[1] or st not in (1, 2) or weight.shape[1] != c
            or weight.device != x.device or min(ph, pw) < 0 or min(oh, ow) < 1
            or max(n, c, h, w, k, r, s, oh, ow, ph, pw) >= lim or h * w >= 1 << 29
            or (c + 1) * h * w >= 1 << 30 or (c + 1) * r * s >= 1 << 22 or k * r * s >= 1 << 28
            or (k + 1) * oh * ow >= 1 << 30):
        return _eager.fp32_winograd_conv2d(x, weight, bias, stride, padding)
    x = x.contiguous()
    weight = weight.contiguous()
    if bias is not None:
        bias = bias.to(device=x.device, dtype=torch.float32).contiguous()
    out = torch.empty((n, k, oh, ow), dtype=torch.float32, device=x.device)
    variant = (2 if st == 2 or max(r, s) > 5 else 0) + st - 1
    with torch.cuda.device(x.device):
        _C.fp32_winograd_conv2d(_dl(x), _dl(weight), None if bias is None else _dl(bias), _dl(out),
                                n, c, h, w, k, r, s, ph, pw, oh, ow, variant, False, groups, _stream(x))
    return out


def fp32_winograd_conv_transpose2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
    output_padding: list[int],
) -> torch.Tensor:
    """fp32 conv_transpose2d (one group, no dilation) of x [N, C, H, W] with a [C, K, R, S]
    weight at stride 1 or 2 on MIOpen's Winograd kernels run as its backward-data solver runs
    them: the filter reversed, the backward padding R - 1 - padding, and at stride 2 the
    dilation2 kernels. f3x2 there and for filters past 5 wide, f2x3 otherwise, as for
    fp32_winograd_conv2d. Shapes past the kernels' limits run torch's conv_transpose2d."""
    n, c, h, w = x.shape
    k, r, s = weight.shape[1:]
    ph, pw = padding
    st = stride[0]
    oh = (h - 1) * st - 2 * ph + r + output_padding[0]
    ow = (w - 1) * st - 2 * pw + s + output_padding[1]
    lim = 1 << 16
    groups = _winograd_groups(x.device) if x.is_cuda else 0
    if (groups == 0 or stride[0] != stride[1] or st not in (1, 2) or weight.shape[0] != c
            or weight.device != x.device or min(ph, pw) < 0 or ph > r - 1 or pw > s - 1
            or max(output_padding) >= st or min(output_padding) < 0 or min(oh, ow) < 1
            or max(n, c, h, w, k, r, s, oh, ow) >= lim or oh * ow >= 1 << 29
            or (k + 1) * oh * ow >= 1 << 30 or (k + 1) * r * s >= 1 << 22 or c * r * s >= 1 << 28
            or (c + 1) * h * w >= 1 << 30):
        return _eager.fp32_winograd_conv_transpose2d(x, weight, bias, stride, padding, output_padding)
    x = x.contiguous()
    weight = weight.contiguous()
    if bias is not None:
        bias = bias.to(device=x.device, dtype=torch.float32).contiguous()
    out = torch.empty((n, k, oh, ow), dtype=torch.float32, device=x.device)
    f3x2 = st == 2 or max(r, s) > 5
    variant = (5 if f3x2 else 4) if st == 2 else (2 if f3x2 else 0)
    with torch.cuda.device(x.device):
        _C.fp32_winograd_conv2d(_dl(x), _dl(weight), None if bias is None else _dl(bias), _dl(out),
                                n, c, h, w, k, r, s, ph, pw, oh, ow, variant, True, groups, _stream(x))
    return out


def direct_conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
    dilation: list[int],
) -> torch.Tensor:
    """conv3d with zero padding on the direct kernel (ops/direct_conv.hip): x of any float
    dtype read in place, fp32 math against an fp32 copy of the weight, the result contiguous
    in x's dtype. It is the faster kernel for few input channels or at most 8 output
    channels; see the file for where MIOpen and the packed conv stay ahead."""
    out_size = [(i + 2 * p - (t - 1) * d - 1) // s + 1 if min(s, d) > 0 else 0
                for i, s, p, t, d in zip(x.shape[2:], stride, padding, weight.shape[2:], dilation, strict=True)]
    if weight.shape[1] != x.shape[1] or min(out_size) < 1 or min(padding) < 0 or x.numel() == 0:
        return _eager.direct_conv3d(x, weight, bias, stride, padding, dilation)
    n, c, *size = x.shape
    k = weight.shape[0]
    x = x.contiguous()
    weight = weight.to(device=x.device, dtype=torch.float32).contiguous()
    if bias is not None:
        bias = bias.to(device=x.device, dtype=torch.float32).contiguous()
    out = torch.empty((n, k, *out_size), dtype=x.dtype, device=x.device)
    with torch.cuda.device(x.device):
        served = _C.direct_conv3d(_dl(x), _dl(weight), None if bias is None else _dl(bias), _dl(out),
                                  n, c, k, *size, *out_size, *weight.shape[2:], *stride, *padding,
                                  *dilation, _stream(x))
    if not served:
        return _eager.direct_conv3d(x, weight, bias, stride, padding, dilation)
    return out


def depthwise_conv_transpose3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
    output_padding: list[int],
) -> torch.Tensor:
    """conv_transpose3d with one [1, T, R, S] filter per channel (groups == channels), no
    dilation, any float dtypes, the result contiguous in x's dtype."""
    out_size = [(i - 1) * s - 2 * p + t + op
                for i, s, p, t, op in zip(x.shape[2:], stride, padding, weight.shape[2:], output_padding, strict=True)]
    if (weight.shape[:2] != (x.shape[1], 1) or min(out_size) < 1 or min(stride) < 1
            or min(padding) < 0 or x.numel() == 0
            or any(op >= s for op, s in zip(output_padding, stride, strict=True))):
        return _eager.depthwise_conv_transpose3d(x, weight, bias, stride, padding, output_padding)
    return _depthwise(x, weight, bias, stride, padding, (1, 1, 1), out_size, True)


def _torch_conv3d(x, weight, bias, residual, stride, out=None):
    """torch's conv3d plus residual, channels_last_3d, computed in output windows sized
    so MIOpen's im2col workspace stays near _FALLBACK_SCRATCH_BYTES.

    Unchunked, that workspace is the C*T*R*S patch row of every output pixel, some 30x
    the output. Windows are whole output frames where one fits the budget and output
    rows of a single frame otherwise; each reads its input window with the kernel halo
    in place and is written straight into ``out``, which may be a caller's view.
    """
    # the kernel path takes bias and residual from any device, so the fallback must too
    bias = None if bias is None else bias.to(device=x.device)
    residual = None if residual is None else residual.to(device=x.device)
    cl = torch.channels_last_3d
    z = p = q = 0
    if x.dim() == 5 and weight.dim() == 5 and min(stride) >= 1:
        n, c, d, h, w = x.shape
        k, _, t, r, s = weight.shape
        sd, sh, sw = stride
        z, p, q = (d - t) // sd + 1, (h - r) // sh + 1, (w - s) // sw + 1
    if min(z, p, q) < 1:
        # torch reports the bad argument
        y = torch.nn.functional.conv3d(x, weight, bias, stride=stride).contiguous(memory_format=cl)
        y = y if residual is None else y + residual
        return y if out is None else out.copy_(y)
    if out is None:
        out = torch.empty((n, k, z, p, q), dtype=x.dtype, device=x.device, memory_format=cl)
    elif out.shape != (n, k, z, p, q):
        raise ValueError("fp16_conv3d: out must be an fp16 [N, K, Z, P, Q] tensor on x's device")
    # a broadcast residual cannot be windowed; it is added over the whole output after
    windowed = residual is not None and residual.shape == out.shape
    row_bytes = n * q * (c * t * r * s + k) * x.element_size()
    rows = max(1, _FALLBACK_SCRATCH_BYTES // row_bytes)
    frames, rows = (max(1, rows // p), p) if rows >= p else (1, rows)
    for z0 in range(0, z, frames):
        z1 = min(z, z0 + frames)
        for p0 in range(0, p, rows):
            p1 = min(p, p0 + rows)
            xw = x[:, :, z0 * sd:(z1 - 1) * sd + t, p0 * sh:(p1 - 1) * sh + r]
            y = torch.nn.functional.conv3d(xw, weight, bias, stride=stride)
            if windowed:
                y.add_(residual[:, :, z0:z1, p0:p1])
            out[:, :, z0:z1, p0:p1].copy_(y)
            del y  # before the next window's conv allocates its own
    if residual is not None and not windowed:
        out.add_(residual)
    return out


def fp16_conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    stride: list[int],
) -> torch.Tensor:
    """FP16 conv3d with fused bias/residual, channels_last_3d in and out, on the packed
    fp16 GEMM. Shapes it declines run torch's conv through _torch_conv3d, which bounds
    its workspace."""
    out = _simt_fp16_conv3d(x, weight, bias, residual, stride, (0, 0, 0))
    return out if out is not None else _torch_conv3d(x, weight, bias, residual, stride)


def fp16_conv3d_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    stride: list[int],
    out: torch.Tensor,
) -> None:
    """fp16_conv3d into ``out``; computed then copied when the kernel cannot write it
    in place."""
    if _simt_fp16_conv3d(x, weight, bias, residual, stride, (0, 0, 0), out=out) is not None:
        return
    # an out the kernel cannot index still gets the kernel's numerics
    res = _simt_fp16_conv3d(x, weight, bias, residual, stride, (0, 0, 0))
    if res is not None:
        out.copy_(res)
        return
    # windows written early must not be read by later ones
    if (out.dtype == x.dtype and out.device == x.device and out.dim() == 5
            and not any(t is not None and _tensors_overlap(out, t)
                        for t in (x, weight, bias, residual))):
        _torch_conv3d(x, weight, bias, residual, stride, out=out)
        return
    out.copy_(_torch_conv3d(x, weight, bias, residual, stride))


def group_norm_silu_pad3d(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    pad: list[int],
    silu: bool,
    zero_pad: bool = False,
    out: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-frame GroupNorm + SiLU + causal conv padding in one pass; the result is
    channels_last_3d, like the CUDA kernel. Shapes it declines, and given ``stats``, run the
    eager op. ``out`` is written in place where the kernel can index it, else copied into."""
    b, c, t, h, w = x.shape
    left, right, top, bottom, front = pad
    if min(pad) < 0:
        raise ValueError("group_norm_silu_pad3d: padding must be non-negative")
    oshape = (b, c, t + front, h + top + bottom, w + left + right)
    if out is not None and (out.shape != oshape or out.dtype != x.dtype or out.device != x.device):
        raise ValueError(f"group_norm_silu_pad3d: out must be {oshape} {x.dtype} on {x.device}")
    # the affine params may be fp32 (the registry admits it); every path wants x's dtype
    if weight is not None:
        weight = weight.to(device=x.device, dtype=x.dtype).contiguous()
        bias = (torch.zeros(c, dtype=x.dtype, device=x.device) if bias is None
                else bias.to(device=x.device, dtype=x.dtype).contiguous())
    else:
        bias = None  # pad-only ignores bias, as eager and CUDA do
    # an empty frame still has a zero border to write, which the launcher skips
    served = not (stats is not None or c % 8 or 256 % (c // 8) or h == 0 or w == 0
                  or (weight is not None and (c % num_groups or num_groups > 1024))
                  or (not zero_pad and (max(left, right) >= w or max(top, bottom) >= h))
                  or b * (t + front) > 65535)
    if served:
        x = x.contiguous(memory_format=torch.channels_last_3d)
        # the kernel loads whole 16-byte registers; a misaligned view takes eager, as on CUDA
        served = x.data_ptr() % 16 == 0
    if not served:
        res = _eager.group_norm_silu_pad3d(x, weight, bias, num_groups, eps, pad, silu, zero_pad, stats)
        if out is None:
            return res
        out.copy_(res)
        return out

    # frames are written in no particular order, so an out overlapping an operand goes via a copy
    dst = (out if out is not None and _writes_packed_ndhwc(out) and out.data_ptr() % 16 == 0
           and not any(t is not None and _tensors_overlap(out, t) for t in (x, weight, bias))
           else None)
    if dst is None:
        dst = torch.empty(oshape, dtype=x.dtype, device=x.device,
                          memory_format=torch.channels_last_3d)
    workspace = None
    if weight is not None:
        chunks = -(-(h * w) // 1024)
        workspace = torch.empty(2 * b * t * (chunks * c + num_groups), dtype=torch.float32,
                                device=x.device)
    _C.group_norm_silu_pad3d(
        _dl(x), None if weight is None else _dl(weight), None if bias is None else _dl(bias),
        _dl(dst), None if workspace is None else _dl(workspace),
        b, c, t, h, w, num_groups, eps, left, right, top, bottom, front, silu, zero_pad,
        _stream(x),
    )
    if out is None or dst is out:
        return dst
    out.copy_(dst)
    return out


def _writes_packed_ndhwc(out: torch.Tensor) -> bool:
    """Packed channels_last_3d, or for a batch of one a frame-offset view of a longer buffer."""
    if out.is_contiguous(memory_format=torch.channels_last_3d):
        return True
    b, c, _, h, w = out.shape
    st = out.stride()
    return b == 1 and st[1] == 1 and st[4] == c and st[3] == w * c and st[2] == h * w * c


def group_norm_silu_pad3d_out(x, weight, bias, num_groups, eps, pad, silu, zero_pad, out, stats=None) -> None:
    """group_norm_silu_pad3d into ``out``; a frame-offset view leaves room for a caller's halo."""
    group_norm_silu_pad3d(x, weight, bias, num_groups, eps, pad, silu, zero_pad, out=out, stats=stats)


def _effective_strides(t: torch.Tensor) -> tuple[int, ...]:
    """Strides of the axes the kernels walk: a length-1 axis is only indexed at 0."""
    return tuple(s for s, n in zip(t.stride(), t.shape, strict=True) if n != 1)


def _rope_rows(q: torch.Tensor, k: torch.Tensor | None):
    """``q`` and ``k`` in a layout the rope kernels can address with one stride set.

    Both walk the inputs through their strides, so a q/k pair permuted or sliced out
    of a packed qkv is read where it lies. head_dim is read one element at a time,
    so a row that is not dense would scatter every load and is copied instead.
    """
    dense = q.stride(-1) == 1 and (k is None or k.stride(-1) == 1)
    matched = k is None or _effective_strides(q) == _effective_strides(k)
    if dense and matched:
        return q, k
    return q.contiguous(), None if k is None else k.contiguous()


def _rope(xq, xk, freqs_cis, split_half, inplace=False):
    # One dtype code and one stream are passed for the whole launch, so every
    # buffer has to agree on device, and xq/xk on dtype.
    if freqs_cis.device != xq.device:
        raise ValueError("freqs_cis must be on the same device as the input")
    if xk is not None:
        if xk.device != xq.device:
            raise ValueError("xq and xk must be on the same device")
        if xk.dtype != xq.dtype:
            raise ValueError("xq and xk must have the same dtype")

    # The split-half kernel with half-precision frequencies fails eager parity here,
    # so that case takes eager's path.
    if split_half and freqs_cis.dtype != torch.float32:
        xq_result = _eager_rope.apply_rope_split_half1(xq, freqs_cis)
        xk_result = None if xk is None else _eager_rope.apply_rope_split_half1(xk, freqs_cis)
        if inplace:
            xq.copy_(xq_result)
            if xk is not None:
                xk.copy_(xk_result)
            return xq, xk
        return xq_result, xk_result

    if inplace:
        # Each thread owns one (a, b) pair and loads both before storing either,
        # so rotating a view where it lies is well defined. _rope_rows must not
        # run: its copy would move the result off the caller's storage.
        xq_out, xk_out = xq, xk
    else:
        # freqs_cis is indexed through its own strides, so a strided view is free.
        xq, xk = _rope_rows(xq, xk)
        xq_out = torch.empty(xq.shape, dtype=xq.dtype, device=xq.device)
        xk_out = None if xk is None else torch.empty(xk.shape, dtype=xk.dtype, device=xk.device)

    if not split_half:
        freqs_cis = trim_rope_freqs(xq, freqs_cis)

    _C.apply_rope(
        _dl(xq), None if xk is None else _dl(xk), _dl(freqs_cis),
        _dl(xq_out), None if xk_out is None else _dl(xk_out),
        split_half, _stream(xq),
    )
    return xq_out, xk_out


def _rope_pair(xq, xk, freqs_cis, split_half, inplace=False):
    # The kernel indexes one set of strides and reads both tensors with one dtype
    # code, so a difference in either is done one at a time. Out of place a stride
    # mismatch is resolved by densifying both instead.
    if (
        xq.shape != xk.shape
        or xq.dtype != xk.dtype
        or (inplace and _effective_strides(xq) != _effective_strides(xk))
    ):
        return (
            _rope(xq, None, freqs_cis, split_half, inplace)[0],
            _rope(xk, None, freqs_cis, split_half, inplace)[0],
        )
    return _rope(xq, xk, freqs_cis, split_half, inplace)


def apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _rope(x, None, freqs_cis, False)[0]


def apply_rope1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis,))
    return _rope(x, None, freqs_cis, False, inplace=True)[0]


def apply_rope(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _rope_pair(xq, xk, freqs_cis, False)


def apply_rope_(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    check_rope_inplace(xq, xk, readonly=(freqs_cis,))
    return _rope_pair(xq, xk, freqs_cis, False, inplace=True)


def flash_attention_decode_is_available() -> bool:
    return is_available()


_FLASH_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def flash_attention_supported(q: torch.Tensor, k: torch.Tensor) -> bool:
    """Whether flash_attention runs the kernel for these operands rather than torch."""
    return (q.dtype in _FLASH_DTYPES and k.dtype == q.dtype and q.shape[-1] in (64, 128, 256)
            and q.ndim == 4 and q.shape[1] % k.shape[1] == 0 and serves(q.device))


@functools.cache
def _compute_units(device: torch.device) -> int:
    props = torch.cuda.get_device_properties(device)
    n = props.multi_processor_count
    arch = props.gcnArchName.split(":")[0]
    if arch == "gfx90c":
        # Vega reports CUs (not WGPs) and shares them with the display compositor.
        return max(1, n - 1)
    # torch reports gfx10 WGPs, two CUs each
    return 2 * n


def _flash_rows_ready(t: torch.Tensor) -> torch.Tensor:
    # the kernel reads rows 8 elements at a time off 16-byte aligned bases
    if t.stride(-1) != 1 or any(s % 8 for s in t.stride()[:-1]) or t.data_ptr() % 16:
        return t.contiguous()
    return t


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    scale: float | None = None,
    kv_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """softmax(q k^T * scale + mask) v for q [B, Hq, Sq, D] over k, v [B, Hk, Sk, D], Hq a
    multiple of Hk (GQA), in q's dtype. See ops/flash_attn.hip: fp32 and bf16 run exact
    fp32 math, fp16 exact products with fp32 sums. attn_mask broadcasts to
    [B, Hq, Sq, Sk], additive or bool (True attends). kv_lengths (int32 [B], on the device)
    limits each batch to its first keys. A row that attends no key is 0. The result is
    laid out [B, Sq, Hq, D] in memory, so its transpose(1, 2) reshapes to [B, Sq, Hq * D]
    without a copy."""
    batch, heads_q, q_len, head_dim = q.shape
    heads_kv, kv_len = k.shape[1], k.shape[2]
    q, k, v = _flash_rows_ready(q), _flash_rows_ready(k), _flash_rows_ready(v)
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_mask = attn_mask.view(torch.uint8)
        while attn_mask.ndim < 4:
            attn_mask = attn_mask.unsqueeze(0)
        attn_mask = attn_mask.expand(batch, heads_q, q_len, kv_len)
    out = torch.empty((batch, q_len, heads_q, head_dim), dtype=q.dtype, device=q.device).transpose(1, 2)

    # mirrors ops/flash_attn.hip: a wave holds 16 rows at HD 64, 8 at 128 and 4 at 256. Rows that
    # fit one wave at HD 64 and 128 run the direct kernel, one wave per KV head and split, over 16-key
    # steps, which needs ~8 waves a CU to cover its global loads; otherwise blocks of four
    # waves stage 16 KiB tiles of K and V.
    rows = (heads_q // heads_kv) * q_len
    rows_per_wave = 32 // (head_dim // 16) * 2
    if rows <= rows_per_wave and head_dim <= 128:
        blocks, target, steps = batch * heads_kv, 8 * _compute_units(q.device), -(-kv_len // 16)
    else:
        blocks = -(-rows // (4 * rows_per_wave)) * batch * heads_kv
        tile = (64 if q.dtype == torch.float16 else 32) * 128 // max(head_dim, 128)
        target, steps = 2 * _compute_units(q.device), -(-kv_len // tile)
    num_splits = max(1, min(64, steps, -(-target // blocks))) if blocks < target else 1
    o_accum = lse_accum = None
    if num_splits > 1:
        o_accum = torch.empty((num_splits, batch, heads_q, q_len, head_dim), dtype=torch.float32, device=q.device)
        lse_accum = torch.empty((num_splits, batch, heads_q, q_len), dtype=torch.float32, device=q.device)
    _C.flash_attention(
        _dl(q), _dl(k), _dl(v), None if attn_mask is None else _dl(attn_mask),
        None if kv_lengths is None else _dl(kv_lengths), _dl(out),
        None if o_accum is None else _dl(o_accum), None if lse_accum is None else _dl(lse_accum),
        num_splits, head_dim ** -0.5 if scale is None else float(scale), _stream(q),
    )
    return out


def apply_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _rope(x, None, freqs_cis, True)[0]


def apply_rope_split_half1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis,))
    return _rope(x, None, freqs_cis, True, inplace=True)[0]


def apply_rope_split_half(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _rope_pair(xq, xk, freqs_cis, True)


def apply_rope_split_half_(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    check_rope_inplace(xq, xk, readonly=(freqs_cis,))
    return _rope_pair(xq, xk, freqs_cis, True, inplace=True)


def _rms_rope_weight(scale: torch.Tensor, head_dim: int) -> torch.Tensor | None:
    """The weight as a contiguous 1D tensor of length ``head_dim``, else None.

    Anything eager's rms_norm would broadcast instead has no kernel.
    """
    if scale.dim() != 1 or scale.numel() != head_dim:
        return None
    return scale.contiguous()


def _rms_rope(q, k, freqs_cis, q_scale, k_scale, epsilon, split_half, inplace=False, rot_dim=0):
    if k is not None and k_scale is None:
        k_scale = q_scale
    # One dtype code and one stream are passed for the whole launch, so every
    # buffer has to agree on device, and q/k on dtype.
    if freqs_cis.device != q.device or q_scale.device != q.device:
        raise ValueError("freqs_cis and the scales must be on the same device as the input")
    if k is not None:
        if k.device != q.device or k_scale.device != q.device:
            raise ValueError("q and k must be on the same device")
        if k.dtype != q.dtype:
            raise ValueError("q and k must have the same dtype")

    q_weight = _rms_rope_weight(q_scale, q.shape[-1])
    k_weight = None if k is None else _rms_rope_weight(k_scale, q.shape[-1])
    if q_weight is None or (k is not None and k_weight is None):
        # No fused path; eager returns fresh tensors, so in place they are
        # written back through the views.
        if k is None:
            if rot_dim:
                # Only the private eager helper takes rot_dim for a single tensor.
                out = _eager_rope._rms_rope1(
                    q, freqs_cis, q_scale, epsilon, split_half=split_half, rot_dim=rot_dim)
            else:
                impl = _eager.rms_rope_split_half1 if split_half else _eager.rms_rope1
                out = impl(q, freqs_cis, q_scale, epsilon)
            return (q.copy_(out) if inplace else out), None
        # Only the split-half pair takes rot_dim upstream; rot_dim never reaches
        # the interleaved path, which has no public rot_dim argument.
        impl = _eager.rms_rope_split_half if split_half else _eager.rms_rope
        kwargs = {"rot_dim": rot_dim} if rot_dim and split_half else {}
        q_out, k_out = impl(q, k, freqs_cis, q_scale, k_scale, epsilon, **kwargs)
        if inplace:
            return q.copy_(q_out), k.copy_(k_out)
        return q_out, k_out

    if inplace:
        # See _rope: the row is re-read only after the norm's __syncthreads, so
        # rotating it in place is well defined.
        q_out, k_out = q, k
    else:
        # freqs_cis is indexed through its own strides, so a strided view is free.
        q, k = _rope_rows(q, k)
        q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        k_out = None if k is None else torch.empty(k.shape, dtype=k.dtype, device=k.device)

    _C.rms_rope(
        _dl(q), None if k is None else _dl(k), _dl(freqs_cis),
        _dl(q_weight), None if k_weight is None else _dl(k_weight),
        _dl(q_out), None if k_out is None else _dl(k_out),
        epsilon, split_half, _stream(q), rot_dim,
    )
    return q_out, k_out


def _rms_rope_pair(q, k, freqs_cis, q_scale, k_scale, epsilon, split_half, inplace=False,
                   rot_dim=0):
    if k_scale is None:
        k_scale = q_scale
    # One dtype code covers both inputs and one more both weights, so a difference
    # in either is done one at a time.
    if (
        q.shape != k.shape
        or q.dtype != k.dtype
        or q_scale.dtype != k_scale.dtype
        or (inplace and _effective_strides(q) != _effective_strides(k))
    ):
        return (
            _rms_rope(q, None, freqs_cis, q_scale, None, epsilon, split_half, inplace,
                      rot_dim)[0],
            _rms_rope(k, None, freqs_cis, k_scale, None, epsilon, split_half, inplace,
                      rot_dim)[0],
        )
    return _rms_rope(q, k, freqs_cis, q_scale, k_scale, epsilon, split_half, inplace, rot_dim)


def rms_rope1(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    return _rms_rope(x, None, freqs_cis, scale, None, epsilon, False)[0]


def rms_rope1_(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis, scale))
    return _rms_rope(x, None, freqs_cis, scale, None, epsilon, False, inplace=True)[0]


def rms_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _rms_rope_pair(q, k, freqs_cis, q_scale, k_scale, epsilon, False)


def rms_rope_(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if k_scale is None:
        k_scale = q_scale
    check_rope_inplace(q, k, readonly=(freqs_cis, q_scale, k_scale))
    return _rms_rope_pair(q, k, freqs_cis, q_scale, k_scale, epsilon, False, inplace=True)


def rms_rope_split_half1(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    return _rms_rope(x, None, freqs_cis, scale, None, epsilon, True)[0]


def rms_rope_split_half1_(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis, scale))
    return _rms_rope(x, None, freqs_cis, scale, None, epsilon, True, inplace=True)[0]


def rms_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _rms_rope_pair(q, k, freqs_cis, q_scale, k_scale, epsilon, True, rot_dim=rot_dim)


def rms_rope_split_half_(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if k_scale is None:
        k_scale = q_scale
    check_rope_inplace(q, k, readonly=(freqs_cis, q_scale, k_scale))
    return _rms_rope_pair(q, k, freqs_cis, q_scale, k_scale, epsilon, True, inplace=True,
                          rot_dim=rot_dim)



# ---------------------------------------------------------------------------
# Sol-Attn sparse attention
#
# The kernels are in sage_attention/sol_attn*.hip. Everything below mirrors the
# CUDA backend's entry points, including the workspace plan, which both backends
# read from their own C++ Plan. The one place they diverge is what the carriers
# hold: the CUDA layout permutes the contraction and key axes for its m16n8k32
# fragments and this one does not, so the row-order planner reads the staged keys
# and query carriers as stored rather than un-permuting them.
# ---------------------------------------------------------------------------

# head widths the extension's Sol-Attn kernels are built for (the CMake list)
SOL_ATTN_HEAD_DIMS = tuple(sorted(getattr(_C, "sol_attn_head_dims", ())))
_SOL_VSCALE_MARGIN = 1.1   # clip headroom on last step's V absmax


def _check_block_len(block_len, t, device):
    n = (t + 63) // 64
    if block_len.dtype != torch.int32 or block_len.dim() != 1 or block_len.numel() != n:
        raise ValueError(
            f"sol_attn: block_len must be int32 of shape ({n},), got {block_len.dtype} "
            f"{tuple(block_len.shape)}")
    if block_len.device != device:
        raise ValueError(f"sol_attn: block_len must be on {device}, got {block_len.device}")
    return block_len.contiguous()


def _check_coarse_gate(coarse_gate, shape, device):
    if tuple(coarse_gate.shape) != tuple(shape) or coarse_gate.device != device:
        raise ValueError(
            f"sol_attn: coarse_gate must be {tuple(shape)} on {device}, got "
            f"{tuple(coarse_gate.shape)} on {coarse_gate.device}")
    return coarse_gate


_ROPE_FAB_CACHE = {}


def _packed_rope_fab(freqs, t, rot, split_half=True):
    """[..., T, 1, rot/2, 2, 2] -> [T, rot, 2] per-channel (self, partner)
    coefficients, pair i on channels (i, i + rot/2) or interleaved on
    (2i, 2i + 1). Cached per freqs tensor (one attention step reuses one across
    layers); the weak ref validates an id() hit without retaining freqs."""
    key = (id(freqs), t, rot, split_half)
    hit = _ROPE_FAB_CACHE.get(key)
    if hit is not None and hit[0]() is freqs:
        return hit[1]
    f = freqs.reshape(-1, rot // 2, 2, 2)
    if f.shape[0] != t:
        raise ValueError(f"sol_attn: rope_freqs covers {f.shape[0]} tokens, T={t}")
    with allocation_context():
        fab = torch.empty(t, rot, 2, device=freqs.device, dtype=torch.float32)
    first, second = ((slice(0, rot // 2), slice(rot // 2, rot)) if split_half
                     else (slice(0, rot, 2), slice(1, rot, 2)))
    fab[:, first, 0] = f[:, :, 0, 0]
    fab[:, first, 1] = f[:, :, 0, 1]
    fab[:, second, 0] = f[:, :, 1, 1]
    fab[:, second, 1] = f[:, :, 1, 0]
    _ROPE_FAB_CACHE.clear()   # one live entry
    _ROPE_FAB_CACHE[key] = (weakref.ref(freqs, lambda _: _ROPE_FAB_CACHE.pop(key, None)), fab)
    return fab


def _sink_pair(value):
    return [0, 0] if value is None else [int(value[0]), int(value[1])]


def _check_sol_args(sink_blocks, sink_q, topk_ratio, **tensors):
    """The registry rule, shared by both entries, since a caller may bypass the registry."""
    from comfy_kitchen.constraints import sol_attn_common_call_rule, sol_attn_head_dims_call_rule

    for rule in (sol_attn_common_call_rule, sol_attn_head_dims_call_rule(SOL_ATTN_HEAD_DIMS)):
        check = rule({"sink_blocks": sink_blocks, "sink_q": sink_q, "topk_ratio": topk_ratio, **tensors})
        if not check.success:
            raise ValueError(f"sol_attn: {check.failed_param}: {check.failure_reason}")


def _check_order(order, shape, device, name):
    """``order`` contiguous, after checking it is int32 ``shape`` ([B, H, T]) on ``device``
    and holds each row of [0, T) once per head: a row outside is an out-of-bounds read, a
    repeated one leaves output rows unwritten. One device sync, skipped while a graph is being
    captured (as in ``_check_indices``: the caller who captures owns the order)."""
    t = shape[-1]
    if order.dtype != torch.int32 or tuple(order.shape) != tuple(shape) or order.device != device:
        raise ValueError(f"{name}: order must be int32 {list(shape)} on {device}, "
                         f"got {order.dtype} {list(order.shape)} on {order.device}")
    order = order.contiguous()
    if torch.cuda.is_current_stream_capturing():
        return order
    lo, hi = order.aminmax()
    rows = order.view(-1, t)
    hit = torch.zeros(rows.shape, dtype=torch.bool, device=device).scatter_(1, rows.long().clamp_(0, t - 1), True)
    if not bool(((lo >= 0) & (hi < t) & hit.all()).item()):
        raise ValueError(f"{name}: order must hold each row of [0, {t}) once per head")
    return order


def _topk_budget(p, sinks, topk_ratio):
    """The kernels' topk_count: key blocks kept beyond the sinks, or -1 for tau routing."""
    return _topk_count(p["NTB"] - _sink_count(p["NTB"], *sinks), topk_ratio) if topk_ratio else -1


def sol_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tau: float = 1.0,
    scale: float | None = None,
    sink_blocks: list[int] | None = None,
    sink_q: list[int] | None = None,
    key_bias: torch.Tensor | None = None,
    topk_ratio: float = 0.0,
    tail: bool = True,
    block_len: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    token_aug: int = 0,
    q_offset: int = 0,
    order: torch.Tensor | None = None,
    key_order_from: int | None = None,
) -> torch.Tensor:
    """Sol-Attn sparse attention over ``(B, T, H, D)`` bf16 or fp16 tensors;
    k and v may be longer than q. See sage_attention/sol_attn.hip and the
    public docstring for ``tail``, ``block_len``, ``coarse_gate``, ``q_offset``
    and ``key_order_from`` (the latter is ``order=sol_key_order(q, k, key_order_from)``).

    ``order`` (int32 ``[B, H, T]``, each row a permutation of ``range(T)``):
    position ``t`` of head ``h`` holds row ``order[b, h, t]`` of q, k and v, so
    the 64-token blocks can group similar keys (``sol_key_order``); the output
    comes back in the callers' row order. ``sink_blocks`` / ``sink_q`` count
    blocks of the reordered sequence. Not with ``block_len``, ``key_bias``,
    ``coarse_gate``, ``q_offset``, ``token_aug`` or longer k.

    ``topk_ratio`` > 0 switches selection from the tau threshold to SLA-style
    per-query-block top-k: keep that fraction of key blocks per query block (sinks
    and the diagonal still ride on top). tau is ignored then.

    ``token_aug`` (0, or a multiple of 64 up to 256): on top of the routed blocks,
    every row attends up to that many unrouted tokens its query block's centroid
    scores highest, and the remaining tail is exact for the centroid instead of
    pooled per block.
    """
    batch, t, h, d = q.shape
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"sol_attn: q/k/v must be bfloat16 or float16, got {q.dtype}")
    _check_sol_args(sink_blocks, sink_q, topk_ratio, q=q, k=k, v=v,
                    block_len=block_len, coarse_gate=coarse_gate, q_offset=q_offset)
    tk = k.shape[1]
    if scale is None:
        scale = d ** -0.5
    if block_len is not None:
        block_len = block_len.contiguous()
    # Only the last dim must be contiguous (16-byte staging loads), so a BHND view
    # goes in as-is. A misaligned load faults asynchronously and poisons the
    # context, so base pointer and leading strides are checked here.
    for name, x in (("q", q), ("k", k), ("v", v)):
        if x.stride(-1) != 1:
            raise ValueError(f"sol_attn: {name} must have a contiguous last dim")
        if x.data_ptr() % 16:
            raise ValueError(
                f"sol_attn: {name} must be 16-byte aligned (storage_offset "
                f"{x.storage_offset()} leaves it at +{x.data_ptr() % 16}); "
                f"call .contiguous() on it")
        for dim in range(3):
            if x.shape[dim] > 1 and x.stride(dim) % 8:
                raise ValueError(
                    f"sol_attn: {name} stride({dim}) = {x.stride(dim)} elements "
                    f"is not a multiple of 8, so the 16-byte staging loads would "
                    f"be misaligned; call .contiguous() on it")
    sb, sq = _sink_pair(sink_blocks), _sink_pair(sink_q)
    if order is not None or key_order_from is not None:
        if (tk != t or q_offset or block_len is not None or key_bias is not None or coarse_gate is not None
                or token_aug):
            raise ValueError("sol_attn: a row order needs q and k of one length and no q_offset, block_len, "
                             "key_bias, coarse_gate or token_aug")
        if key_order_from is None:
            order = _check_order(order, (batch, h, t), q.device, "sol_attn")
        elif order is not None:
            raise ValueError("sol_attn: give order or key_order_from, not both")
        else:
            order = sol_key_order(q, k, key_order_from)
    kb = None
    if key_bias is not None:
        # exact branch only, in log2 units; biased blocks must be sink-covered
        kb = _normalize_key_bias(key_bias, batch, tk, q.device)
        kb = (kb * _LOG2E).expand(batch, tk).contiguous()
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    p = _C.sol_attn_plan(batch, t, h, token_aug=int(token_aug), key_len=tk, head_dim=d)
    workspace = torch.empty(p["total"], dtype=torch.uint8, device=q.device)
    # an order's blocks hold similar keys, not similar queries: the tail is taken per row (kernel tail 2)
    ktail = (2 if order is not None else 1) if tail else 0
    _C.sol_attn(
        _dl(q), _dl(k), _dl(v), _dl(out), _dl(workspace),
        batch, t, h, d,
        float(tau), float(scale),
        sb[0], sb[1], sq[0], sq[1],
        _stream(q),
        key_bias=None if kb is None else _dl(kb),
        block_len=None if block_len is None else _dl(block_len),
        tail=ktail, token_aug=int(token_aug), q_offset=int(q_offset),
        order=None if order is None else _dl(order),
        topk_count=_topk_budget(p, sb, topk_ratio),
    )
    if coarse_gate is not None:
        lengths = _block_lengths(t, (t + 63) // 64, q.device, block_len)
        add_coarse_(out, coarse_output(*_ws_block_means(workspace, p, batch * h, lengths), scale),
                    coarse_gate)
    return out


_SOL_GROUP_DIMS = 16           # feature width (principal subspace of the keys)
_SOL_GROUP_BASIS_ROWS = (4096, 1024)   # queries and keys it is estimated from (sol_key_order.hip kBasisQueries, kBasisKeys)


def sol_key_order(
    q: torch.Tensor,
    k: torch.Tensor,
    start: int = 0,
) -> torch.Tensor:
    """A row order for ``sol_attn(order=...)`` whose 64-token blocks hold similar
    keys: int32 ``[B, H, T]``, rows below ``start`` (a multiple of 64) in place,
    the rest grouped per head. q, k: ``(B, T, H, D)`` post-rope, as given to
    ``sol_attn``, D a multiple of 32 up to 256.

    Features are the unit keys under the queries' covariance, in their top
    principal subspace (covariance, not second moment: the mean query would
    dominate the metric in deep layers). Rows are halved recursively at exact
    block capacity along each node's principal directions.
    """
    if q.dim() != 4 or k.shape != q.shape:
        raise ValueError("sol_key_order: q and k must be (B, T, H, D) tensors of one shape")
    batch, t, h, d = q.shape
    if d % 32 or not 32 <= d <= 256:
        raise ValueError(f"sol_key_order: the head width must be a multiple of 32 up to 256, got {d}")
    if start < 0 or start % 64 or start >= t:
        raise ValueError(f"sol_key_order: start must be a multiple of 64 inside the sequence, got {start}")
    n, bh, dev = t - start, batch * h, q.device
    order = torch.arange(t, device=dev, dtype=torch.int32).expand(bh, t).contiguous()
    if n <= 64:
        return order.view(batch, h, t)
    r = _SOL_GROUP_DIMS
    # [H, rows, D] views of one batch item: no [BH, T, D] copy of the keys
    head_rows = lambda x, b, rows: x[b, rows].transpose(0, 1)   # noqa: E731

    def sample(x, want):
        step = max(1, n // want)   # sol_key_order.hip sample_row
        i = torch.arange(n // step, device=dev)
        rows = start + i * step + (((i * 2654435769) & 0xFFFFFFFF) * step >> 32)
        x = torch.cat([head_rows(x, b, rows) for b in range(batch)]).float()
        x *= 127.0 / x.abs().amax(-1, keepdim=True).clamp_(min=1e-20)
        return x.round_().to(torch.int8)

    dir8, dsc, _ = _key_basis(sample(q, _SOL_GROUP_BASIS_ROWS[0]), sample(k, _SOL_GROUP_BASIS_ROWS[1]),
                              torch.zeros(bh, d, dtype=torch.float32, device=dev))
    w = (dir8 * dsc.unsqueeze(-1)).transpose(1, 2).to(k.dtype)
    feat = torch.zeros(bh, n + 1, r, dtype=torch.int8, device=dev)   # row n: what padded node slots read
    for b in range(batch):
        f = torch.bmm(head_rows(k, b, slice(start, None)), w[b * h:(b + 1) * h])
        f *= 127.0 / torch.linalg.vector_norm(f, dim=-1, keepdim=True, dtype=torch.float32).clamp_(min=1e-12)
        feat[b * h:(b + 1) * h, :n] = f.round_()
    _group_rows(feat, order, start)
    return order.view(batch, h, t)


def _key_basis(q8: torch.Tensor, k8: torch.Tensor, kmean: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The 16 directions of the grouping features from int8 rows of queries and
    keys, ``[BH, rows, D]``, and the mean taken off the keys, in their units:
    int8 ``[BH, 16, D]``, their scales and the mean's features, fp32 ``[BH, 16]``."""
    bh, d, dev, r = q8.shape[0], q8.shape[2], q8.device, _SOL_GROUP_DIMS
    dir8 = torch.empty(bh, r, d, dtype=torch.int8, device=dev)
    dsc = torch.empty(bh, r, dtype=torch.float32, device=dev)
    doff = torch.empty(bh, r, dtype=torch.float32, device=dev)
    scratch = torch.empty(bh, 6, d + 1, d, dtype=torch.int32, device=dev)
    _C.sol_key_basis(_dl(q8), _dl(k8), _dl(kmean), _dl(scratch), _dl(dir8), _dl(dsc), _dl(doff), _stream(q8))
    return dir8, dsc, doff


def _group_rows(feat: torch.Tensor, order: torch.Tensor, start: int) -> None:
    """Fills ``order[:, start:start + n]`` (int32 ``[BH, T]``) with the rows of feat,
    int8 ``[BH, n + 1, 16]`` unit rows x127 (row n zero), so that every 64-run holds
    similar ones: recursive halving along each node's principal directions. Nodes are
    aligned windows of a padded position range (padding sorts last, so the rows
    stay a prefix); the last levels, nodes of at most 32 blocks, run in one kernel
    (group_leaves)."""
    bh, n, dev = feat.shape[0], feat.shape[1] - 1, feat.device
    stream = _stream(feat)
    nb = (n + 63) // 64
    levels = max(0, (nb - 1).bit_length() - 5)   # sol_key_order.hip kLeafRows: 32 blocks
    total = -(-nb // (1 << levels)) * 64 << levels
    perm, done = None, 0
    while done < levels:
        nd = (levels - done - 1) % 2 + 1   # one set of directions serves a pass: more than 2 levels group worse
        dst, scratch = torch.empty(2, bh, total, dtype=torch.int32, device=dev)
        _C.sol_group_top(_dl(feat), None if perm is None else _dl(perm), _dl(dst), _dl(scratch), total >> done, nd,
                         stream)
        perm, done = dst, done + nd
    _C.sol_group_leaves(_dl(feat), None if perm is None else _dl(perm), _dl(order), start, total >> levels, stream)


def _key_order_from_carriers(ws, staging, p, kmean, t, h, start):
    """``sol_key_order`` on the producer's staged raster carriers. The int8 keys
    are centred, so their mean is added back in feature space. Full blocks from
    ``start`` on are grouped; a ragged last block stays in place. The HIP carriers
    are in natural row and channel order, so the planned rows need no un-permuting."""
    d, dev, r = p["HD"], ws.device, _SOL_GROUP_DIMS   # group_features is built for 16 directions
    tfull = (t // 64) * 64
    n = tfull - start
    order = torch.arange(t, device=dev, dtype=torch.int32).expand(h, t).contiguous()
    if n <= 64:
        return order.view(1, h, t)
    tp = p["Tp"]
    k8 = staging[p["rkiP"]:p["rkiP"] + h * tp * d].view(torch.int8).view(h, tp, d)[:, start:tfull]
    q8 = ws[p["qiP"]:p["qiP"] + t * h * d].view(torch.int8).view(t, h, d)[start:tfull].transpose(0, 1)
    # the basis is that of the whole keys: centred ones group worse
    ks = staging[p["rksb"]:p["rksb"] + h * tp * 8].view(torch.float32).view(h, tp, 2)[:, start:tfull, :1].mean(1)
    dir8, dsc, doff = _key_basis(q8, k8, kmean / ks)
    doff *= ks
    # the feature table borrows the V^T slot, which nothing reads or writes before sol_attn_reorder
    feat = ws[p["vTi"]:p["vTi"] + h * (n + 1) * r].view(torch.int8).view(h, n + 1, r)
    _C.sol_group_features(_dl(staging), _dl(dir8), _dl(dsc), _dl(doff), _dl(feat), 1, t, h, start // 64, n // 64,
                          _stream(ws), head_dim=d)
    feat[:, n] = 0
    _group_rows(feat, order, start)
    return order.view(1, h, t)


def sol_attn_chunked(
    qkv_chunks,
    t: int,
    h: int,
    rope_freqs: torch.Tensor,
    qk_norm_weights: tuple[torch.Tensor, torch.Tensor],
    kmean: torch.Tensor | None = None,
    vscale: torch.Tensor | None = None,
    tau: float = 1.0,
    topk_ratio: float = 0.0,
    scale: float | None = None,
    sink_blocks: list[int] | None = None,
    sink_q: list[int] | None = None,
    rope_eps: float = 1e-6,
    tail: bool = True,
    block_len: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    token_aug: int = 0,
    rope_split_half: bool = True,
    order: torch.Tensor | None = None,
    key_order_from: int | None = None,
):
    """Chunked-producer Sol-Attn over fused qkv projection chunks ([M, 3*H*D]
    bf16 or fp16, 64-aligned starts, B=1); full Q/K/V are never materialised.
    ``tail`` / ``block_len`` / ``coarse_gate`` / ``token_aug`` as in ``sol_attn``.

    ``order`` as in ``sol_attn`` (int32 ``[1, H, T]``), or ``key_order_from`` (a
    multiple of 64) to group the rows from there on by key similarity on the
    producer's own carriers. The tail is then per row.
    Not with ``block_len``, ``coarse_gate`` or ``token_aug``.

    ``qkv_chunks``: an iterable of chunks or a zero-arg callable returning one.
    ``kmean``/``vscale`` are LAST step's statistics ([H,D] f32); when None the
    producer runs twice (measure, then quantize), so pass a callable to stream on
    the first call; under a row order it runs once, over chunks of one size (the
    last may be shorter). ``rope_split_half``: q and k rotate in the pairs
    (i, i + rot/2) of ``rms_rope_split_half``, or when False in the interleaved
    pairs (2i, 2i + 1) of ``rms_rope``; an odd multiple of 32 as head_dim takes split-half pairs only
    (ValueError otherwise, before any chunk is read). Returns ``(out[1,T,H,D] in the chunks'
    dtype, kmean_next, vscale_next)``."""
    d = qk_norm_weights[0].shape[-1]
    if d not in SOL_ATTN_HEAD_DIMS:
        raise ValueError(f"sol_attn_chunked: head_dim must be one of {list(SOL_ATTN_HEAD_DIMS)}, got {d}")
    if any(w.numel() != d for w in qk_norm_weights):
        raise ValueError(f"sol_attn_chunked: both norm weights must have {d} elements, got "
                         f"{[w.numel() for w in qk_norm_weights]}")
    rot = rope_freqs.shape[-3] * 2
    # the fused rope pairs channels across lanes of d / 32: rot/2 must be lane-aligned
    if rot % (d // 16) or not 0 < rot <= d:
        raise ValueError(f"sol_attn_chunked: rot_dim must be a multiple of {d // 16} in (0, {d}], got {rot}")
    if not rope_split_half and d // 32 % 2:   # an interleaved pair must sit in one lane
        raise ValueError(f"sol_attn_chunked: head_dim {d} takes split-half rope pairs only")
    fab = _packed_rope_fab(rope_freqs, t, rot, bool(rope_split_half))
    dev = fab.device
    _check_sol_args(sink_blocks, sink_q, topk_ratio)
    if scale is None:
        scale = d ** -0.5
    if block_len is not None:
        block_len = _check_block_len(block_len, t, dev)
    if coarse_gate is not None:
        coarse_gate = _check_coarse_gate(coarse_gate, (1, t, h, d), dev)
    lengths = _block_lengths(t, (t + 63) // 64, dev, block_len)
    reorder = order is not None or key_order_from is not None
    if reorder:
        if block_len is not None or coarse_gate is not None or token_aug:
            raise ValueError("sol_attn_chunked: a row order takes no block_len, coarse_gate or token_aug")
        if order is not None and key_order_from is not None:
            raise ValueError("sol_attn_chunked: give order or key_order_from, not both")
        if order is not None:
            order = _check_order(order, (1, h, t), dev, "sol_attn_chunked")
        elif key_order_from < 0 or key_order_from % 64 or key_order_from >= t:
            raise ValueError("sol_attn_chunked: key_order_from must be a multiple of 64 inside the sequence, "
                             f"got {key_order_from}")
    qw, kw = (w.to(device=dev, dtype=torch.bfloat16).contiguous() for w in qk_norm_weights)
    factory = qkv_chunks if callable(qkv_chunks) else None
    if factory is None and (kmean is None or vscale is None) and not reorder:
        qkv_chunks = list(qkv_chunks)          # need two passes over it
        factory = lambda: iter(qkv_chunks)     # noqa: E731
    p = _C.sol_attn_plan(1, t, h, token_aug=int(token_aug), head_dim=d)
    ws = torch.empty(p["total"], dtype=torch.uint8, device=dev)
    # a row order's raster k / V rows: their own buffer, released before the output is allocated
    staging = torch.empty(p["stage"], dtype=torch.uint8, device=dev) if reorder else None
    stream = torch.cuda.current_stream(dev).cuda_stream
    width = 3 * h * d
    dtype = None

    def stage(chunk, t0, km, vsc):
        """One chunk to the producer at row t0; ``vsc`` None: its values take their
        own range. Returns the V scale used."""
        nonlocal dtype
        if t0 % 64:
            raise ValueError("sol_attn_chunked: chunk starts must be 64-aligned")
        # bare pointers below: a wrong width reads OOB, a host tensor poisons the context
        if (chunk.shape[-1] != width or chunk.dtype not in (torch.bfloat16, torch.float16)
                or chunk.device != dev):
            raise ValueError(
                f"sol_attn_chunked: chunks must be [M, {width}] bfloat16 or float16 on {dev}, "
                f"got {tuple(chunk.shape)} {chunk.dtype} on {chunk.device}")
        if dtype is not None and chunk.dtype != dtype:
            raise ValueError("sol_attn_chunked: chunks must have the same dtype")
        dtype = chunk.dtype
        if vsc is None:
            vsc = (chunk[..., 2 * h * d:].abs().amax(-2).float().view(h, d) / 127.0).clamp_min(1e-8)
        _C.sol_producer_chunk(
            _dl(ws), _dl(chunk.to(torch.bfloat16).contiguous()), _dl(fab), _dl(qw), _dl(kw), _dl(km), _dl(vsc),
            float(rope_eps), rot, t0, chunk.shape[-2], 1, t, h, stream,
            block_len=None if block_len is None else _dl(block_len),
            token_aug=int(token_aug), split_half=bool(rope_split_half),
            staging=None if staging is None else _dl(staging), head_dim=d)
        return vsc

    def produce(km, vsc, chunks=None):
        """Stage every chunk; ``vsc`` as in stage. Returns the V scales used and
        the chunk length."""
        _C.sol_producer_begin(_dl(ws), 1, t, h, stream, token_aug=int(token_aug), head_dim=d)
        t0, scales, rows = 0, [], 0
        for chunk in (chunks if chunks is not None else factory() if factory is not None else qkv_chunks):
            m = chunk.shape[-2]
            if not m:
                continue
            # row r takes chunk r // rows's V scale: every chunk before this one was `rows` long
            if vsc is None and scales and (t0 != rows * len(scales) or m > rows):
                raise ValueError("sol_attn_chunked: a row order needs chunks of one size "
                                 "(the last may be shorter)")
            rows = rows or m
            scales.append(stage(chunk, t0, km, vsc))
            t0 += m
            del chunk   # gone before the next one is made
        if t0 != t:
            raise ValueError(f"sol_attn_chunked: chunks cover {t0} tokens, T={t}")
        return scales, rows

    def vscale_of(vamax):
        return (vamax / 127.0 * _SOL_VSCALE_MARGIN).clamp_min(1e-8)

    vfac, vfac_rows = None, 0
    if (kmean is None or vscale is None) and reorder:
        # one pass: with the per-row tail the key mean only centres the int8 keys, so the first
        # chunk's will do; each chunk's values take their own range, and sol_attn_reorder brings
        # them to the common scale as it regroups the rows
        it = iter(factory() if factory is not None else qkv_chunks)
        head = [next((c for c in it if c.shape[-2]), None)]
        if head[0] is None:
            raise ValueError(f"sol_attn_chunked: chunks cover 0 tokens, T={t}")
        m0 = head[0].shape[-2]
        _C.sol_producer_begin(_dl(ws), 1, t, h, stream, token_aug=int(token_aug), head_dim=d)
        stage(head[0], 0, torch.zeros(h, d, device=dev), torch.ones(h, d, device=dev))
        kmean = (_ws_ksums(ws, p, h)[:, :(m0 + 63) // 64].sum(1) / m0).contiguous()

        def again():   # the first chunk once more, then the rest; popped so nothing else holds it
            yield head.pop()
            yield from it

        scales, vfac_rows = produce(kmean, None, again())
        scales = torch.stack(scales)
        vscale = scales.amax(0).contiguous()
        vfac = (scales / vscale).contiguous()
    else:
        if kmean is None or vscale is None:
            # bootstrap: harvest the scale-independent statistics (post-rope K sums, V
            # absmax) with dummy scales, then produce for real
            produce(torch.zeros(h, d, device=dev), torch.ones(h, d, device=dev))
            kmean = _ws_ksums(ws, p, h).sum(1) / lengths.sum()   # live tokens, like prep_sums_to_means
            vscale = vscale_of(ws[p["statsV"]:p["statsV"] + h * d * 4].view(torch.float32))
        kmean = kmean.to(device=dev, dtype=torch.float32).contiguous()
        # a zero scale is 1/0 in the producer and 255/0 in route: clamp like vscale_of
        vscale = vscale.to(device=dev, dtype=torch.float32).clamp_min(1e-8).contiguous()
        produce(kmean, vscale)
    if reorder:
        if order is None:
            order = _key_order_from_carriers(ws, staging, p, kmean, t, h, int(key_order_from))
        _C.sol_attn_reorder(_dl(ws), _dl(staging), _dl(order), _dl(kmean), _dl(vscale), 1, t, h, stream,
                            vfac=None if vfac is None else _dl(vfac), vfac_rows=int(vfac_rows), head_dim=d)
        staging = None
    ktail = (2 if reorder else 1) if tail else 0
    sb, sq = _sink_pair(sink_blocks), _sink_pair(sink_q)
    out = torch.empty(1, t, h, d, dtype=torch.bfloat16, device=dev)
    kmean_next = torch.empty(h, d, device=dev, dtype=torch.float32)
    vamax = torch.empty(h, d, device=dev, dtype=torch.float32)
    _C.sol_attn_core(
        _dl(ws), _dl(out), _dl(vscale), _dl(kmean_next), _dl(vamax),
        1, t, h, float(tau), float(scale), sb[0], sb[1], sq[0], sq[1], stream,
        block_len=None if block_len is None else _dl(block_len), tail=ktail,
        token_aug=int(token_aug), order=_dl(order) if reorder else None,
        topk_count=_topk_budget(p, sb, topk_ratio), head_dim=d)
    if coarse_gate is not None:
        add_coarse_(out, coarse_output(*_ws_block_means(ws, p, h, lengths), scale), coarse_gate)
    ws = None   # released before a converted copy of out exists
    return out.to(dtype if dtype is not None else torch.bfloat16), kmean_next, vscale_of(vamax)


def _ws_ksums(ws, p, bh):
    """The producer's post-rope block K sums, [BH, NTB, D] f32 view into scratch
    (block MEANS on the direct path, and once sol_attn_core has run)."""
    d = p["HD"]
    return ws[p["scratch"]:p["scratch"] + bh * p["NPAD"] * d * 4] \
        .view(torch.float32).view(bh, p["NPAD"], d)[:, :p["NTB"]]


def _ws_block_means(ws, p, bh, lengths):
    """(qm, km, vm) ``[BH, NTB, D]`` fp32 block means over live rows, read from
    what the kernels already left in the workspace: the qmean slot, K means in
    scratch, V sums in vcT (bf16)."""
    ntb, npad, nq, d = p["NTB"], p["NPAD"], p["NQ"], p["HD"]
    qm = ws[p["qmean"]:p["qmean"] + bh * nq * d * 4].view(torch.float32).view(bh, nq, d)
    vm = ws[p["vcT"]:p["vcT"] + bh * d * npad * 2].view(torch.bfloat16).view(bh, d, npad)[:, :, :ntb]
    return qm, _ws_ksums(ws, p, bh), vm.transpose(1, 2).float() / lengths.view(1, -1, 1)


_SOL_NEG = -3.0e38   # sol_common.h kNeg: the empty online-softmax state
_VSA2_LIST_HEADS = 8   # (batch, head) rows per slice of the routed-list sort
_VSA2_ADD_ROWS = 8192   # input rows per slice of the gated coarse add


def _write_routed_lists(workspace, p, keep, half_counts):
    """Fill sol's routed lists from ``keep``, a ``[B, H, N, N]`` selection of 128-row blocks: per 64-row query block
    the live 64-row key blocks it keeps, ascending, each from an empty softmax state."""
    b, h, n, _ = keep.shape
    bh, nq = b * h, p["NQ"]
    if nq != 2 * n or p["NTB"] != nq or nq > 32767:
        raise ValueError(f"vsa2_attn: {n} blocks of 128 rows do not fit sol's {nq} query blocks")
    live = half_counts > 0
    idx = workspace[p["idx"]:p["idx"] + bh * nq * nq * 2].view(torch.int16).view(bh, nq, nq)
    cnt = workspace[p["cnt"]:p["cnt"] + bh * nq * 4].view(torch.int32).view(bh, nq)
    keep = keep.reshape(bh, n, n)
    for a in range(0, bh, _VSA2_LIST_HEADS):
        k64 = keep[a:a + _VSA2_LIST_HEADS].repeat_interleave(2, 1).repeat_interleave(2, 2) & live
        cnt[a:a + _VSA2_LIST_HEADS] = k64.sum(-1, dtype=torch.int32)
        idx[a:a + _VSA2_LIST_HEADS] = k64.to(torch.uint8).argsort(dim=-1, descending=True, stable=True)
    workspace[p["oPart"]:p["oPart"] + bh * nq * p["HD"] * 2].zero_()
    workspace[p["mPart"]:p["mPart"] + bh * nq * 4].view(torch.float32).fill_(_SOL_NEG)
    workspace[p["lPart"]:p["lPart"] + bh * nq * 4].zero_()


def _vsa2_router_scores(q, k, rows, lay, scale):
    """The eager ``router_scores`` from the router kernel. rows: int32 ``[S]``, the input row at each layout row
    (-1 for padding)."""
    batch, _, h, d = q.shape
    means = torch.empty(2, batch * h, lay.video_tiles * 16, d, dtype=torch.float16, device=q.device)
    scores = torch.empty(batch, h, lay.video_tiles, lay.video_tiles, dtype=torch.float32, device=q.device)
    _C.vsa2_router(
        _dl(q), _dl(k), _dl(rows), _dl(lay.window_order), _dl(lay.window_start), _dl(lay.window_mask),
        _dl(means), _dl(scores), lay.prefix_blocks * 128, float(scale), _stream(q),
    )
    return scores


def _vsa2_coarse(workspace, p, h, lay, scale):
    """The coarse branch, ``[H, N, D]`` fp32, from the 64-row block means sol's preprocess left in the workspace."""
    halves = lay.half_counts.view(1, -1, 2, 1)
    qm, km, vm = ((x.view(h, -1, 2, p["HD"]) * halves).sum(2) / lay.counts.view(1, -1, 1)
                  for x in _ws_block_means(workspace, p, h, lay.half_counts.clamp(min=1)))
    return coarse_output(qm, km, vm, scale)


def _vsa2_add_gated_coarse_(out, gate, coarse, block, prefix_blocks):
    """out[:T'] += gate * coarse[block of the row], in place: out ``(T, H, D)``, gate ``(T', H, D)``."""
    oc = coarse.transpose(0, 1).to(out.dtype)
    oc[:prefix_blocks] = 0   # the text rows take no coarse term
    n = gate.shape[0]
    for a in range(0, n, _VSA2_ADD_ROWS):
        z = slice(a, min(a + _VSA2_ADD_ROWS, n))
        out[z].addcmul_(gate[z], oc[block[z]])


def vsa2_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor | None,
    thw: list[int],
    text_len: int,
    topk: int,
    scale: float | None = None,
    token_order: torch.Tensor | None = None,
) -> torch.Tensor:
    """VSA2 (see backends/eager/vsa2_attn.py): the router kernel's scores, then the fine branch on sol's preprocess
    and exact stages over the router's lists, read and written through the layout's row order."""
    batch, t, h, d = q.shape
    lay = vsa2_layout(tuple(int(x) for x in thw), int(text_len), q.device)
    if scale is None:
        scale = d ** -0.5
    if token_order is not None:
        _check_order(token_order.view(1, 1, t), (1, 1, t), q.device, "vsa2_attn")
    pos = lay.token_pos if token_order is None else lay.token_pos[token_order.long()]
    rows = torch.full((lay.seq,), -1, dtype=torch.int32, device=q.device)
    rows[pos] = torch.arange(t, dtype=torch.int32, device=q.device)
    q, k, v = (x.contiguous() for x in (q, k, v))
    keep = vsa2_block_keep(vsa2_top_pairs(_vsa2_router_scores(q, k, rows, lay, scale), topk), lay)
    order = rows.expand(h, -1).contiguous()
    block = pos // VSA2_ROWS
    p = _C.sol_attn_plan(1, lay.seq, h)
    workspace = torch.empty(p["total"], dtype=torch.uint8, device=q.device)
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    # one batch item per call: the exact stage writes rows through the order at the layout's length
    for b in range(batch):
        _write_routed_lists(workspace, p, keep[b:b + 1], lay.half_counts)
        _C.vsa2_fine(
            _dl(q[b:b + 1]), _dl(k[b:b + 1]), _dl(v[b:b + 1]), _dl(out[b:b + 1]), _dl(workspace), _dl(order),
            _dl(lay.half_counts), float(scale), _stream(q),
        )
        if gate is not None:
            _vsa2_add_gated_coarse_(out[b], gate[b], _vsa2_coarse(workspace, p, h, lay, scale), block,
                                    lay.prefix_blocks)
    return out


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def _build_constraints() -> dict:
    from comfy_kitchen.constraints import (
        DivisibleBy,
        ExactDims,
        FunctionConstraints,
        MinDims,
        ParamConstraint,
        ValidationResult,
        na3d_common_call_rule,
        sol_attn_common_call_rule,
        sol_attn_head_dims_call_rule,
        vsa2_attn_common_call_rule,
        with_out_param,
    )

    # A process may also see GPUs of other architectures, which other backends serve.
    def _device_call_rule(kwargs):
        for name, value in kwargs.items():
            if isinstance(value, torch.Tensor) and value.is_cuda and not serves(value.device):
                return ValidationResult.fail(name, "device is not gfx1010 or gfx90c")
        return ValidationResult.ok()

    # PyTorch exposes ROCm tensors with device type "cuda".
    dev = frozenset({"cuda", "hip"})
    cpu_weight_devices = dev | frozenset({"cpu"})
    floats = frozenset({torch.float32, torch.float16, torch.bfloat16})
    half_floats = frozenset({torch.float16, torch.bfloat16})
    fp8s = frozenset({torch.float8_e4m3fn, torch.float8_e5m2})
    out_floats = frozenset({torch.float32, torch.float16, torch.bfloat16})

    def _pinned_cpu_weight_call_rule(kwargs):
        for name in ("weight", "qweight"):
            weight = kwargs.get(name)
            if (
                isinstance(weight, torch.Tensor)
                and weight.device.type == "cpu"
                and not weight.is_pinned()
            ):
                return ValidationResult.fail(name, "CPU weights must be mapped pinned memory")
        return ValidationResult.ok()

    def _na3d_call_rule(kwargs):
        common = na3d_common_call_rule(kwargs)
        if not common.success:
            return common
        q = kwargs.get("q")
        if q is not None:
            head_dim = q.shape[-1]
            # The tile K-step is 16 wide and the output accumulators are held in
            # registers, one 16-column tile each.
            if head_dim % 16 != 0 or head_dim > 64:
                return ValidationResult.fail("q", "head_dim must be a multiple of 16 and <= 64")
            if q.shape[1] * q.shape[2] > 65535 or q.shape[0] * q.shape[4] > 65535:
                return ValidationResult.fail("q", "grid dims exceed HIP limits")
        return ValidationResult.ok()

    constraints = {
        "sol_attn": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.bfloat16, torch.float16}),
                    shape_rules=(ExactDims(4),),
                ),
                "k": ParamConstraint(
                    dtypes=frozenset({torch.bfloat16, torch.float16}),
                    shape_rules=(ExactDims(4),),
                ),
                "v": ParamConstraint(
                    dtypes=frozenset({torch.bfloat16, torch.float16}),
                    shape_rules=(ExactDims(4),),
                ),
            },
            default_devices=dev,
            call_rules=(sol_attn_common_call_rule, sol_attn_head_dims_call_rule(SOL_ATTN_HEAD_DIMS)),
        ),
        "vsa2_attn": FunctionConstraints(
            params={
                name: ParamConstraint(
                    dtypes=frozenset({torch.bfloat16, torch.float16}),
                    shape_rules=(ExactDims(4),),
                )
                for name in ("q", "k", "v")
            },
            default_devices=dev,
            call_rules=(vsa2_attn_common_call_rule,),
        ),
        # fp32 has no 16-bit matrix path, so it goes to triton/eager.
        "na3d": FunctionConstraints(
            params={
                "q": ParamConstraint(dtypes=half_floats, shape_rules=(ExactDims(6),)),
                "k": ParamConstraint(dtypes=half_floats, shape_rules=(ExactDims(6),)),
                "v": ParamConstraint(dtypes=half_floats, shape_rules=(ExactDims(6),)),
            },
            default_devices=dev,
            call_rules=(_na3d_call_rule,),
        ),
        "quantize_per_tensor_fp8": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats),
                "scale": ParamConstraint(dtypes=frozenset({torch.float32})),
                "output_type": ParamConstraint(dtypes=fp8s),
            },
            default_devices=dev,
        ),
        "dequantize_per_tensor_fp8": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=fp8s),
                "scale": ParamConstraint(dtypes=frozenset({torch.float32})),
                "output_type": ParamConstraint(dtypes=out_floats),
            },
            default_devices=dev,
        ),
        "dequantize_mxfp8": FunctionConstraints(
            params={
                "qx": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn}),
                    shape_rules=(ExactDims(2), DivisibleBy(dim=1, factor=32)),
                ),
                "block_scales": ParamConstraint(dtypes=frozenset({torch.float8_e8m0fnu})),
                "output_type": ParamConstraint(dtypes=out_floats),
            },
            default_devices=dev,
        ),
        "dequantize_nvfp4": FunctionConstraints(
            params={
                "qx": ParamConstraint(
                    dtypes=frozenset({torch.uint8}),
                    shape_rules=(ExactDims(2), DivisibleBy(dim=0, factor=16)),
                ),
                "per_tensor_scale": ParamConstraint(dtypes=frozenset({torch.float32})),
                "block_scales": ParamConstraint(dtypes=frozenset({torch.float8_e4m3fn})),
                "output_type": ParamConstraint(dtypes=out_floats),
            },
            default_devices=dev,
        ),
        "stochastic_rounding_fp8": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats),
                "rng": ParamConstraint(dtypes=frozenset({torch.uint8})),
                "output_type": ParamConstraint(dtypes=fp8s),
            },
            default_devices=dev,
        ),
        "quantize_int8_rowwise": FunctionConstraints(
            params={"x": ParamConstraint(dtypes=floats)},
            default_devices=dev,
        ),
        "quantize_int8_tensorwise": FunctionConstraints(
            params={"x": ParamConstraint(dtypes=floats)},
            default_devices=dev,
        ),
        "quantize_and_rotate_rowwise": FunctionConstraints(
            params={"x": ParamConstraint(dtypes=floats)},
            default_devices=dev,
        ),
        "quantize_int8_convrot_weight": FunctionConstraints(
            params={"weight": ParamConstraint(dtypes=floats)},
            default_devices=dev,
        ),
        "dequantize_int8_simple_dtype": FunctionConstraints(
            params={
                "q": ParamConstraint(dtypes=frozenset({torch.int8})),
                "scale": ParamConstraint(dtypes=floats),
                "output_dtype_code": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=dev,
        ),
        "dequantize_int8_convrot_weight_dtype": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.int8}), shape_rules=(ExactDims(2),)
                ),
                "scale": ParamConstraint(dtypes=floats),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "output_dtype_code": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=dev,
        ),
        # K must be a multiple of 16 so a tile K-step never straddles a row end.
        "int8_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(DivisibleBy(-1, 16),)),
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.int8}), devices=cpu_weight_devices
                ),
                "out_dtype": ParamConstraint(dtypes=out_floats),
            },
            default_devices=dev,
            call_rules=(_pinned_cpu_weight_call_rule,),
        ),
        "quantize_w4a8_int8_weight": FunctionConstraints(
            params={
                "weight": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(2),)),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
                "scale_dtype": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float8_e4m3fn})
                ),
            },
            default_devices=dev,
        ),
        "dequantize_w4a8_int8_weight": FunctionConstraints(
            params={
                "qdata": ParamConstraint(
                    dtypes=frozenset({torch.int8}), shape_rules=(ExactDims(2),)
                ),
                "s_rel": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn, torch.float32}),
                    shape_rules=(ExactDims(2),),
                ),
                "s_channel": ParamConstraint(
                    dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(1),)
                ),
                "codebook": ParamConstraint(
                    dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(1),)
                ),
                "correction": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(2),)),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
                "output_dtype": ParamConstraint(dtypes=out_floats),
            },
            default_devices=dev,
        ),
        # K must be a multiple of 16 for the same reason as int8_linear, and so
        # that the INT4 decode's 16-column store stays inside its own row.
        "w4a8_int8_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(DivisibleBy(-1, 16),)),
                "qdata": ParamConstraint(
                    dtypes=frozenset({torch.int8}), shape_rules=(ExactDims(2),)
                ),
                "s_rel": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn, torch.float32}),
                    shape_rules=(ExactDims(2),),
                ),
                "s_channel": ParamConstraint(
                    dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(1),)
                ),
                "codebook": ParamConstraint(
                    dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(1),)
                ),
                "correction": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(2),)),
                "bias": ParamConstraint(dtypes=floats),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
                "out_dtype": ParamConstraint(dtypes=out_floats),
            },
            default_devices=dev,
        ),
        "quantize_convrot_w4a4_weight": FunctionConstraints(
            params={"weight": ParamConstraint(dtypes=floats, shape_rules=(DivisibleBy(-1, 32),))},
            default_devices=dev,
        ),
        "dequantize_convrot_w4a4_weight": FunctionConstraints(
            params={"qdata": ParamConstraint(dtypes=frozenset({torch.int8}))},
            default_devices=dev,
        ),
        "convrot_w4a4_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(DivisibleBy(-1, 32),)),
                "qweight": ParamConstraint(
                    dtypes=frozenset({torch.int8}), devices=cpu_weight_devices
                ),
            },
            default_devices=dev,
            call_rules=(_pinned_cpu_weight_call_rule,),
        ),
        # 2D only: the tile-packed weight/scale variants have no HIP kernel and
        # fall through to eager.
        "gemv_awq_w4a16": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats),
                "qweight": ParamConstraint(
                    dtypes=frozenset({torch.int8}), shape_rules=(ExactDims(2),)
                ),
            },
            default_devices=dev,
        ),
        "quantize_svdquant_w4a4": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=floats, shape_rules=(ExactDims(2), DivisibleBy(-1, 64))
                ),
                "smooth": ParamConstraint(dtypes=floats),
                "lora_down": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(2),)),
            },
            default_devices=dev,
        ),
        "scaled_mm_svdquant_w4a4": FunctionConstraints(
            params={
                "act": ParamConstraint(
                    dtypes=frozenset({torch.int8}), shape_rules=(ExactDims(2),)
                ),
                "wgt": ParamConstraint(
                    dtypes=frozenset({torch.int8}), shape_rules=(ExactDims(2),)
                ),
                "wscales": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(2),)),
                "lora_up": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(2),)),
            },
            default_devices=dev,
        ),
        "adaln": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats),
                "scale": ParamConstraint(dtypes=floats),
                "shift": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "rms_adaln": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats),
                "scale": ParamConstraint(dtypes=floats),
                "shift": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "fp16_packed_conv3d": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(5),)),
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.float16}), shape_rules=(ExactDims(5),)
                ),
                "bias": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "fp16_packed_conv_transpose3d": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(5),)),
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.float16}), shape_rules=(ExactDims(5),)
                ),
                "bias": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "depthwise_conv3d": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(5),)),
                "weight": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(5),)),
                "bias": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "depthwise_conv_transpose3d": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(5),)),
                "weight": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(5),)),
                "bias": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "direct_conv3d": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(5),)),
                "weight": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(5),)),
                "bias": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "fp32_winograd_conv_transpose2d": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(4),)),
                "weight": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(4),)),
                "bias": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "fp32_winograd_conv2d": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(4),)),
                "weight": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(4),)),
                "bias": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "fp16_packed_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(MinDims(2),)),
                # bf16 and fp32 weights reach the GEMV only (up to 8 rows); larger x runs eager
                "weight": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(2),)),
                "bias": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "q4_k_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(MinDims(2),)),
                "raw": ParamConstraint(dtypes=frozenset({torch.uint8})),
                "bias": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "q8_0_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(MinDims(2),)),
                "raw": ParamConstraint(dtypes=frozenset({torch.uint8})),
                "bias": ParamConstraint(dtypes=floats),
            },
            default_devices=dev,
        ),
        "fp16_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=frozenset({torch.float16}), shape_rules=(MinDims(2),)),
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.float16}),
                    devices=cpu_weight_devices,
                    shape_rules=(ExactDims(2),),
                ),
                "bias": ParamConstraint(dtypes=frozenset({torch.float16})),
                "residual": ParamConstraint(dtypes=frozenset({torch.float16})),
                "residual_scale": ParamConstraint(dtypes=frozenset({torch.float16})),
            },
            default_devices=dev,
            call_rules=(_pinned_cpu_weight_call_rule,),
        ),
        "fp16_conv3d": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=frozenset({torch.float16}), shape_rules=(ExactDims(5),)),
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.float16}), shape_rules=(ExactDims(5),)
                ),
                "bias": ParamConstraint(dtypes=frozenset({torch.float16, type(None)})),
                "residual": ParamConstraint(dtypes=frozenset({torch.float16, type(None)})),
            },
            default_devices=dev,
        ),
        "group_norm_silu_pad3d": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(5),),
                ),
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16, type(None)}),
                ),
                "bias": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16, type(None)}),
                ),
            },
            default_devices=dev,
        ),
        # The rope kernel indexes x as 4D and freqs_cis as 6D.
        "apply_rope": FunctionConstraints(
            params={
                "xq": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "xk": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "freqs_cis": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(6),)),
            },
            default_devices=dev,
        ),
        "apply_rope1": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "freqs_cis": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(6),)),
            },
            default_devices=dev,
        ),
        "apply_rope_split_half": FunctionConstraints(
            params={
                "xq": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "xk": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "freqs_cis": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(6),)),
            },
            default_devices=dev,
        ),
        "apply_rope_split_half1": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "freqs_cis": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(6),)),
            },
            default_devices=dev,
        ),
        # Normalized over the last axis, so BHND and BNHD both work. A weight that
        # is not one entry per head_dim falls through to eager.
        "rms_rope": FunctionConstraints(
            params={
                "q": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "k": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "freqs_cis": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(6),)),
                "q_scale": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(1),)),
                "k_scale": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(1),)),
            },
            default_devices=dev,
        ),
        "rms_rope1": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "freqs_cis": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(6),)),
                "scale": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(1),)),
            },
            default_devices=dev,
        ),
        "rms_rope_split_half": FunctionConstraints(
            params={
                "q": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "k": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "freqs_cis": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(6),)),
                "q_scale": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(1),)),
                "k_scale": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(1),)),
            },
            default_devices=dev,
        ),
        "rms_rope_split_half1": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(4),)),
                "freqs_cis": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(6),)),
                "scale": ParamConstraint(dtypes=floats, shape_rules=(ExactDims(1),)),
            },
            default_devices=dev,
        ),
    }

    # Same operands and the same kernel as the functional siblings.
    for inplace_name, functional_name in {
        "apply_rope_": "apply_rope",
        "apply_rope1_": "apply_rope1",
        "apply_rope_split_half_": "apply_rope_split_half",
        "apply_rope_split_half1_": "apply_rope_split_half1",
        "rms_rope_": "rms_rope",
        "rms_rope1_": "rms_rope1",
        "rms_rope_split_half_": "rms_rope_split_half",
        "rms_rope_split_half1_": "rms_rope_split_half1",
    }.items():
        constraints[inplace_name] = constraints[functional_name]

    for name in ("fp16_conv3d", "group_norm_silu_pad3d"):
        constraints[name + "_out"] = with_out_param(constraints[name])
    return {
        name: dataclasses.replace(c, call_rules=(_device_call_rule, *c.call_rules))
        for name, c in constraints.items()
    }


# ---------------------------------------------------------------------------
# INT8 attention
#
# The public entry points live in comfy_kitchen/sage_attention.py, which
# validates and pads the head dimension; everything below owns the packed
# layouts, which are not the same as the CUDA backend. See
# sage_attention/quant_qk_int8.hip for why the scale granularity differs.
# ---------------------------------------------------------------------------

# Must match kCtaQ and the key tiles in sage_attention/int8_attn.hip.
_SAGE_CTA_Q = 128
_SAGE_CTA_K = 64
_SAGE_KEY_GROUP = 16
_SAGE_HEAD_DIMS = (64, 128, 256)


def _sage_cta_k(head_dim: int, kv_length: int, has_mask: bool) -> int:
    """Keys per attention iteration.

    Always 64. The CUDA backend widens this to 128 for long unmasked keys; the
    wide tile is implemented here too and measures slower on RDNA, where V is
    staged transposed and the tile doubles both LDS allocations at once. Kept as
    a function because the choice belongs with the buffer padding it decides.
    """
    del head_dim, kv_length, has_mask
    return _SAGE_CTA_K


def int8_attention_is_available() -> bool:
    """Whether the INT8 attention kernels can run here."""
    return is_available()


def _sage_buffers(q: torch.Tensor, k: torch.Tensor, cta_k: int):
    batch, q_heads, q_length, head_dim = q.shape
    _, kv_heads, kv_length, _ = k.shape
    if head_dim not in _SAGE_HEAD_DIMS:
        raise ValueError(f"int8 attention head_dim must be one of {_SAGE_HEAD_DIMS}")

    padded_q = -(-q_length // _SAGE_CTA_Q) * _SAGE_CTA_Q
    padded_k = -(-kv_length // cta_k) * cta_k
    device = q.device

    buffers = {
        "q_int8": torch.empty(q.shape, dtype=torch.int8, device=device),
        "k_int8": torch.empty(k.shape, dtype=torch.int8, device=device),
        # One scale per query row and one per 16 adjacent keys; the padding exists
        # so the kernel can read a scale for every lane of its last tile.
        "q_scale": torch.empty(batch, q_heads, padded_q, dtype=torch.float32, device=device),
        "k_scale": torch.empty(
            batch, kv_heads, padded_k // _SAGE_KEY_GROUP, dtype=torch.float32, device=device
        ),
        # V is stored transposed, [B * H * D, padded_K], with the tail zero filled.
        "v_int8": torch.empty(
            batch * kv_heads * head_dim, padded_k, dtype=torch.int8, device=device
        ),
        "v_scale": torch.empty(batch * kv_heads * head_dim, dtype=torch.float32, device=device),
    }

    # One key index per batch and KV head, written by the stabilization detector
    # and read by the K quantizer. It is scratch, not part of the packed form, so
    # it stays out of the buffers the split API hands back.
    anchor_indices = torch.empty(batch, kv_heads, dtype=torch.int32, device=device)
    return buffers, anchor_indices


def _sage_can_fuse_dense_mask(attn_mask: torch.Tensor | None) -> bool:
    return (
        attn_mask is not None
        and attn_mask.ndim == 4
        and attn_mask.dtype in (torch.float16, torch.bfloat16)
        and 1 < attn_mask.shape[2] <= 256
        and 64 < attn_mask.shape[3] <= 2048
        and attn_mask.stride(2) != 0
    )


def _sage_dense_mask_buffer(attn_mask: torch.Tensor) -> torch.Tensor:
    return torch.empty(
        (
            1 if attn_mask.stride(0) == 0 else attn_mask.shape[0],
            1 if attn_mask.stride(1) == 0 else attn_mask.shape[1],
            (attn_mask.shape[2] + 15) // 16,
            (attn_mask.shape[3] + 63) // 64,
            32 if attn_mask.dtype == torch.bool else 1024,
        ),
        dtype=torch.int32 if attn_mask.dtype == torch.bool else attn_mask.dtype,
        device=attn_mask.device,
    )


def _sage_f16_wanted(q: torch.Tensor) -> bool:
    """Whether the int8 entry points run q, k and v unquantized on the fp16 FMA kernel.

    gfx1010 and gfx90c have no int8 dot or matrix instruction, so the int8 kernel converts the codes
    back to fp16 and multiplies on v_pk_fma_f16: quantizing buys it nothing but the
    error. On Flux2 Klein at 1 MP the per-channel V scale alone left 2-3% error in
    attention, against ~2e-4 for fp16 SDPA, and the fp16 kernel reads fp16 in place."""
    return q.dtype == torch.float16 and q.shape[-1] in (64, 128)


_SAGE_PACKED_KEYS = ("q_int8", "k_int8", "v_int8", "q_scale", "k_scale", "v_scale")


def _sage_f16_scale(t: torch.Tensor, bound: float) -> torch.Tensor:
    """Per (batch, head) power of two that brings max |t| to at most bound, capped where
    fp16 still holds it. |q|, |k| <= 32 and |v| <= 256 keep the fp16 kernel's packed
    chains below 65504 (sage_attention/int8_attn_fp16.hip)."""
    amax = torch.linalg.vector_norm(t, float("inf"), dim=(2, 3), dtype=torch.float32)
    return torch.exp2(torch.floor(torch.log2(bound / amax.clamp_min(2**-24)))).clamp_max(2**15)


def _sage_f16_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict:
    """q, k and v as the fp16 kernel reads them, in sage_int8_quantize's keys."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    return {
        "q_int8": q,
        "k_int8": k,
        "v_int8": v,
        "q_scale": _sage_f16_scale(q, 32.0),
        "k_scale": _sage_f16_scale(k, 32.0),
        "v_scale": _sage_f16_scale(v, 256.0),
    }


def _sage_f16_attend(q, k, v, q_scale, k_scale, v_scale, attention_scale: float) -> torch.Tensor:
    output = torch.empty_like(q)
    _C.sage_f16_sdpa(
        _dl(q), _dl(k), _dl(v), _dl(output), _dl(q_scale), _dl(k_scale), _dl(v_scale),
        float(attention_scale), _stream(q),
    )
    return output


def sage_int8_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attention_scale: float,
    attn_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Quantize and attend in one call. q, k and v are already padded to a
    supported head dimension; the output keeps that width. Unmasked fp16 runs
    unquantized (_sage_f16_wanted)."""
    if attn_mask is None and _sage_f16_wanted(q):
        inputs = _sage_f16_inputs(q, k, v)
        return _sage_f16_attend(*(inputs[n] for n in _SAGE_PACKED_KEYS), attention_scale)
    batch, q_heads, q_length, head_dim = q.shape
    output_dtype = torch.bfloat16 if q.dtype == torch.float32 else q.dtype
    output = torch.empty(
        batch, q_heads, q_length, head_dim, dtype=output_dtype, device=q.device
    )

    cta_k = _sage_cta_k(head_dim, k.shape[2], attn_mask is not None)
    buffers, anchor_indices = _sage_buffers(q, k, cta_k)
    raw_dense_mask = None
    if head_dim <= 128 and _sage_can_fuse_dense_mask(attn_mask):
        raw_dense_mask = attn_mask
        attn_mask = _sage_dense_mask_buffer(raw_dense_mask)
    _C.sage_sdpa(
        _dl(q),
        _dl(k),
        _dl(v),
        _dl(output),
        _dl(buffers["q_int8"]),
        _dl(buffers["q_scale"]),
        _dl(buffers["k_int8"]),
        _dl(buffers["k_scale"]),
        _dl(buffers["v_int8"]),
        _dl(buffers["v_scale"]),
        _dl(anchor_indices),
        float(attention_scale),
        cta_k,
        DTYPE_TO_CODE[q.dtype],
        DTYPE_TO_CODE[output_dtype],
        _stream(q),
        None if attn_mask is None else _dl(attn_mask),
        None if raw_dense_mask is None else _dl(raw_dense_mask),
    )
    return output


def sage_int8_quantize(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cta_k: int = _SAGE_CTA_K,
) -> dict:
    """Quantize q, k and v without allocating the attention output. fp16 inputs that
    _sage_f16_wanted takes are kept unquantized, with the fp16 kernel's scales; the
    attend functions quantize them only if a mask or block sparsity needs the int8
    kernels."""
    if _sage_f16_wanted(q):
        return _sage_f16_inputs(q, k, v)
    return _sage_int8_pack(q, k, v, cta_k)


def _sage_int8_pack(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cta_k: int) -> dict:
    buffers, anchor_indices = _sage_buffers(q, k, cta_k)
    _C.sage_sdpa_quantize(
        _dl(q),
        _dl(k),
        _dl(v),
        _dl(buffers["q_int8"]),
        _dl(buffers["q_scale"]),
        _dl(buffers["k_int8"]),
        _dl(buffers["k_scale"]),
        _dl(buffers["v_int8"]),
        _dl(buffers["v_scale"]),
        _dl(anchor_indices),
        cta_k,
        DTYPE_TO_CODE[q.dtype],
        _stream(q),
    )
    return buffers


def sage_int8_attend(
    q_int8: torch.Tensor,
    k_int8: torch.Tensor,
    v_int8: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    attention_scale: float,
    attn_mask: torch.Tensor | None,
    output_dtype: torch.dtype,
    cta_k: int = _SAGE_CTA_K,
) -> torch.Tensor:
    """Attend over the packed layouts sage_int8_quantize produced."""
    if q_int8.dtype == torch.float16:
        if attn_mask is None:
            return _sage_f16_attend(q_int8, k_int8, v_int8, q_scale, k_scale, v_scale, attention_scale)
        packed = _sage_int8_pack(q_int8, k_int8, v_int8, cta_k)
        q_int8, k_int8, v_int8, q_scale, k_scale, v_scale = (packed[n] for n in _SAGE_PACKED_KEYS)
    batch, q_heads, q_length, head_dim = q_int8.shape
    output = torch.empty(
        batch, q_heads, q_length, head_dim, dtype=output_dtype, device=q_int8.device
    )
    _C.sage_sdpa_prequantized(
        _dl(q_int8),
        _dl(k_int8),
        _dl(v_int8),
        _dl(output),
        _dl(q_scale),
        _dl(k_scale),
        _dl(v_scale),
        cta_k,
        float(attention_scale),
        DTYPE_TO_CODE[output_dtype],
        _stream(q_int8),
        None if attn_mask is None else _dl(attn_mask),
    )
    return output


def sage_int8_block_sparse_attend(
    q_int8: torch.Tensor,
    k_int8: torch.Tensor,
    v_int8: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    lut: torch.Tensor,
    *,
    block_q: int,
    attention_scale: float,
    output_dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend over sage_int8_quantize's packed layouts (cta_k 64), with query block b
    of each head reading only the 64-key tiles lut[..., b, :]. out, when
    given, is a [B, H, L, D] tensor of output_dtype, contiguous along D, written in place."""
    batch, q_heads, q_length, head_dim = q_int8.shape
    output = out if out is not None else torch.empty(
        batch, q_heads, q_length, head_dim, dtype=output_dtype, device=q_int8.device
    )
    _C.sage_block_sparse_prequantized(
        _dl(q_int8), _dl(k_int8), _dl(v_int8), _dl(output), _dl(q_scale), _dl(k_scale),
        _dl(v_scale), _dl(lut), block_q, float(attention_scale), DTYPE_TO_CODE[output_dtype],
        _stream(q_int8),
    )
    return output


def _register():
    from comfy_kitchen.registry import registry

    # COMFY_KITCHEN_DISABLE_RDNA1=1 removes the backend from dispatch, leaving
    # eager to handle every op on gfx1010 and gfx90c.
    if os.getenv("COMFY_KITCHEN_DISABLE_RDNA1") == "1":
        registry.mark_unavailable("rdna1", "disabled by COMFY_KITCHEN_DISABLE_RDNA1=1")
        return

    if not _EXT_AVAILABLE:
        registry.mark_unavailable("rdna1", _EXT_ERROR or "RDNA1 extension not built")
        return

    if not getattr(torch.version, "hip", None):
        registry.mark_unavailable("rdna1", "PyTorch ROCm/HIP runtime not available")
        return

    visible = [arch for arch in _visible_gfx_arches() if arch in _ARCHES]
    if not visible:
        registry.mark_unavailable("rdna1", "no gfx1010 or gfx90c device visible")
        return

    registry.register(
        name="rdna1",
        module=sys.modules[__name__],
        capabilities=_build_constraints(),
    )
    logger.debug("registered RDNA1 backend for %s", ", ".join(visible))


_register()
