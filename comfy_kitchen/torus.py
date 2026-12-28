# SPDX-License-Identifier: Apache-2.0
import torch

from .backends import cuda
from .registry import registry


def torus_attention_is_available(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "cuda":
        return False
    if not registry.is_available("cuda") or not hasattr(cuda._C, "torus_attention_is_available"):
        return False
    with torch.cuda.device(device):
        return cuda._C.torus_attention_is_available()


def _axis(rope, blocks, phase, dim):
    if rope.ndim != 4 or rope.shape[1:] != (dim // 2, 2, 2) or rope.dtype != torch.float32:
        raise ValueError("Expected FP32 RoPE tables of shape [2 * length + 1, D / 2, 2, 2]")
    length = rope.shape[0] // 2
    if not 1 <= length <= 512 or rope.shape[0] != 2 * length + 1:
        raise ValueError("Invalid Torus axis length or RoPE table size")
    if not 1 <= blocks <= min(64, length) or not 0 <= phase < length // blocks:
        raise ValueError("Invalid Torus block count or phase")
    if blocks == 1 and phase:
        raise ValueError("An unwrapped axis requires phase zero")
    return length


def _shape(q, k, v, rope_y, rope_x, blocks_y, blocks_x, phase_y, phase_x):
    if any(x.device != q.device for x in (k, v, rope_y, rope_x)):
        raise ValueError("Torus attention tensors must share a device")
    if any(x.ndim != 4 or x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise ValueError("Expected BF16 [batch, heads, tokens, D] inputs")
    batch, heads, image, dim = q.shape
    if dim not in (64, 96, 128, 256):
        raise ValueError("Torus attention requires head dimension 64, 96, 128 or 256")
    height = _axis(rope_y, blocks_y, phase_y, dim)
    width = _axis(rope_x, blocks_x, phase_x, dim)
    text = k.shape[2] - image
    if not 1 <= batch * heads <= 1024 or image != height * width:
        raise ValueError("Invalid Torus query dimensions")
    if (
        k.shape != v.shape
        or k.shape[:2] != q.shape[:2]
        or k.shape[3] != dim
        or not 0 <= text <= 4096
    ):
        raise ValueError("Invalid Torus key/value dimensions")
    # Keep fake tracing subject to the same padded K budget as the native path.
    rows = (height + blocks_y - 1) // blocks_y
    cols = (width + blocks_x - 1) // blocks_x
    rotations = min(blocks_y, 2) * min(blocks_x, 2)
    tiles = rotations * ((rows * cols + 63) // 64) + (text + 63) // 64
    if blocks_y * blocks_x * tiles * 64 > (1 << 20):
        raise ValueError("Torus attention exceeds the per-head packing limit")
    return batch, heads, height, width, text, blocks_y, blocks_x, phase_y, phase_x, dim


def torus_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rope_y: torch.Tensor,
    rope_x: torch.Tensor,
    *,
    blocks_y: int,
    blocks_x: int,
    phase_y: int = 0,
    phase_x: int = 0,
) -> torch.Tensor:
    """BF16 inference on image queries [B, H, height * width, D] over text-prefixed image K/V.

    For D in {64, 96, 128, 256}, each FP32 RoPE table has shape
    [2 * length + 1, D / 2, 2, 2]. Supply [[cos, -sin], [sin, cos]] rotations
    for shifts from -length through +length, with identity at zero.
    Use one block and phase zero to leave an axis unwrapped.
    Queries and image keys already have their original RoPE applied. Each
    axis is partitioned at floor(i * length / blocks) after shifting the
    origin by phase. A positive phase must be smaller than the shortest block.
    Returns [B, height * width, H * D]. Handle text queries separately.
    """
    return _op_torus_attention(
        q,
        k,
        v,
        rope_y,
        rope_x,
        blocks_y=blocks_y,
        blocks_x=blocks_x,
        phase_y=phase_y,
        phase_x=phase_x,
    )


@torch.library.custom_op("comfy_kitchen::torus_attention", mutates_args=())
def _op_torus_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rope_y: torch.Tensor,
    rope_x: torch.Tensor,
    *,
    blocks_y: int,
    blocks_x: int,
    phase_y: int = 0,
    phase_x: int = 0,
) -> torch.Tensor:
    shape = _shape(q, k, v, rope_y, rope_x, blocks_y, blocks_x, phase_y, phase_x)
    if not torus_attention_is_available(q.device):
        raise RuntimeError(
            "Torus attention requires an enabled CUDA backend built for SM80 or newer"
        )
    with torch.cuda.device(q.device):
        inputs = [cuda._contiguous_aligned16(x) for x in (q, k, v, rope_y, rope_x)]
        out = q.new_empty((q.shape[0], q.shape[2], q.shape[1] * q.shape[3]))
        nbytes = cuda._C.torus_attention_workspace_size(*shape)
        workspace = torch.empty(nbytes, device=q.device, dtype=torch.uint8)
        cuda._C.torus_attention(
            *map(cuda._wrap_for_dlpack, (*inputs, out, workspace)),
            *shape,
            torch.cuda.current_stream(q.device).cuda_stream,
        )
        return out


@_op_torus_attention.register_fake
def _fake(q, k, v, rope_y, rope_x, *, blocks_y, blocks_x, phase_y=0, phase_x=0):
    _shape(q, k, v, rope_y, rope_x, blocks_y, blocks_x, phase_y, phase_x)
    return q.new_empty((q.shape[0], q.shape[2], q.shape[1] * q.shape[3]))
