"""Exact BF16 attention for 128- and 256-wide heads on AMD RDNA3/RDNA3.5 (gfx11 WMMA)."""

from __future__ import annotations

import math

import torch

if getattr(torch.version, "hip", None):
    from .backends import hip as _hip_backend
else:
    _hip_backend = None

#: The head widths :func:`bf16_attention` serves.
HEAD_DIMS = (128, 256)
#: The scales the kernel represents: it works in FP32 with ``scale * log2(e)``, which
#: has to stay a finite, normal number (a tiny scale would flush to zero there, a huge
#: one overflow), so the range is FP32's normal one with headroom for that factor.
SCALE_RANGE = (torch.finfo(torch.float32).tiny, torch.finfo(torch.float32).max / 2)


def is_available(device: torch.device | None = None) -> bool:
    """Whether :func:`bf16_attention` runs on ``device`` (default: the current one).

    It needs the HIP backend on a gfx11 device. Everything else answers False and
    should use scaled_dot_product_attention.
    """
    if device is not None and device.type != "cuda":
        return False
    if _hip_backend is None or not torch.cuda.is_available():
        return False
    return _hip_backend.bf16_attention_is_available(device)


def _attention_scale(q, k, v, scale):
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("bf16_attention: q, k and v must be [batch, heads, sequence, head_dim]")
    head_dim = q.shape[-1]
    if head_dim not in HEAD_DIMS or k.shape[-1] != head_dim or v.shape[-1] != head_dim:
        raise ValueError(f"bf16_attention: head_dim must be one of {HEAD_DIMS} for all of q, k "
                         f"and v, got {q.shape[-1]}/{k.shape[-1]}/{v.shape[-1]}")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("bf16_attention: q, k and v must all be bfloat16")
    if k.shape != v.shape or k.shape[0] != q.shape[0]:
        raise ValueError(f"bf16_attention: incompatible shapes q={tuple(q.shape)} "
                         f"k={tuple(k.shape)} v={tuple(v.shape)}")
    if k.shape[1] == 0 or q.shape[1] % k.shape[1] != 0:
        raise ValueError("bf16_attention: query heads must be a multiple of KV heads")
    if k.shape[2] == 0:
        raise ValueError("bf16_attention: k and v must hold at least one key")
    if not (q.device == k.device == v.device):
        raise ValueError("bf16_attention: q, k and v must share a device")
    if scale is None:
        # Matched against the constants rather than computed from the shape: traced with
        # dynamic shapes the width is symbolic, and the op takes a plain float.
        return next(width ** -0.5 for width in HEAD_DIMS if head_dim == width)
    value = float(scale)
    low, high = SCALE_RANGE
    if not (math.isfinite(value) and low <= value <= high):
        raise ValueError(f"bf16_attention: scale must be positive and within FP32's normal "
                         f"range [{low:.3g}, {high:.3g}], got {value}")
    return value


@torch.library.custom_op("comfy_kitchen::bf16_attention", mutates_args=())
def _op_bf16_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return _hip_backend.bf16_attention(q, k, v, scale)


@_op_bf16_attention.register_fake
def _op_bf16_attention_fake(q, k, v, scale):
    batch, heads, length, head_dim = q.shape
    return q.new_empty(batch, length, heads, head_dim).transpose(1, 2)


@torch.library.custom_op("comfy_kitchen::bf16_attention_out", mutates_args=("out",))
def _op_bf16_attention_out(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    out: torch.Tensor,
) -> None:
    _hip_backend.bf16_attention(q, k, v, scale, out=out)


@_op_bf16_attention_out.register_fake
def _op_bf16_attention_out_fake(q, k, v, scale, out):
    return None


def _check_out(q: torch.Tensor, out: torch.Tensor) -> None:
    batch, heads, length, head_dim = q.shape
    if tuple(out.shape) != (batch, length, heads, head_dim):
        raise ValueError(f"bf16_attention: out must be [batch, q_len, heads, head_dim] = "
                         f"{(batch, length, heads, head_dim)}, got {tuple(out.shape)}")
    if out.dtype != torch.bfloat16 or out.device != q.device:
        raise ValueError("bf16_attention: out must be bfloat16 on q's device")


def bf16_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact softmax attention over bfloat16 operands, without a mask.

    ``q`` is ``[batch, heads, q_len, D]``, ``k`` and ``v`` ``[batch, kv_heads, kv_len, D]``,
    all bfloat16, with ``D`` one of :data:`HEAD_DIMS`; ``heads`` must be a multiple of
    ``kv_heads`` (grouped-query attention maps query head ``h`` to KV head
    ``h // (heads // kv_heads)``, the ``repeat_interleave`` convention). Any batch, head
    and row strides are read in place as long as the channel stride is 1, the others are
    multiples of 8 elements and the data is 16-byte aligned; otherwise the operand is
    copied first. On gfx1151 long token-major K/V may also be packed to avoid
    cache conflicts across repeated reads.

    Scores and softmax are FP32 and the probabilities are rounded to bfloat16 for the
    value product, as in FlashAttention; nothing is quantized. ``scale`` defaults to
    ``D ** -0.5`` and must lie in :data:`SCALE_RANGE`. Sequences are limited to
    ``BF16_ATTENTION_MAX_LEN`` (2**30) rows each.

    Returns ``[batch, heads, q_len, D]`` as a view of a token-major
    ``[batch, q_len, heads, D]`` buffer: ``out.transpose(1, 2).reshape(batch, q_len, -1)``
    is free. Available on gfx11 HIP devices only (see :func:`is_available`).

    ``out`` names that buffer: a bfloat16 ``[batch, q_len, heads, D]`` tensor the result is
    written into (and returned as ``out.transpose(1, 2)``). A token slice of a longer
    sequence's output qualifies, so attention computed in segments needs no concatenation.
    It is written in place when its heads are packed (unit channel stride, ``D`` between
    heads) and its other strides are multiples of 8 elements, through a temporary otherwise
    (and whenever it shares memory with ``q``, ``k`` or ``v``). Its rows and batches must
    not overlap one another: a broadcast view cannot hold every result and is refused.
    """
    value = _attention_scale(q, k, v, scale)
    if out is None:
        return torch.ops.comfy_kitchen.bf16_attention(q, k, v, value)
    _check_out(q, out)
    torch.ops.comfy_kitchen.bf16_attention_out(q, k, v, value, out)
    return out.transpose(1, 2)
