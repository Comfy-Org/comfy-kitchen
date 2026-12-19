# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pure INT8 scaled dot-product attention for NVIDIA tensor-core GPUs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn import functional

from .backends import cuda as _cuda_backend
from .backends.eager.quantization import DTYPE_TO_CODE

if getattr(torch.version, "hip", None):
    from .backends import hip as _hip_backend
else:
    _hip_backend = None

CTA_K = 64
LARGE_CTA_K = 128
_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_NATIVE_MINIMUM_CAPABILITY = (7, 5)
# FP32 elements per temporary chunk when restoring the key-anchor LSE offset.
_LSE_OFFSET_CHUNK = 1 << 24
# The unmasked tail masks raw scores with -1e30 before scaling. Each
# Q/K dequantization scale is >= 1e-7, so this lower bound keeps even the
# smallest scaled padding sentinel below -1e4 in the base-two domain.
# The upper bound leaves room for the FP32 conversion to base-two scale.
_LSE_MIN_SCALE = 1e-12
_LSE_MAX_SCALE = 1e38


def _validate_lse_scale(scale: float | None) -> None:
    if scale is not None and not (_LSE_MIN_SCALE <= scale <= _LSE_MAX_SCALE):
        raise ValueError(
            f"INT8 attention LSE requires a finite positive scale in "
            f"[{_LSE_MIN_SCALE:g}, {_LSE_MAX_SCALE:g}], got {scale}"
        )


@dataclass(frozen=True, slots=True)
class PrequantizedInt8Attention:
    """Packed Q/K/V and immutable launch metadata for split INT8 attention.

    Instances own only the quantized tensors, their scales, and an optional
    attention mask in its active layout: expanded 4D values or a prepared 3D
    buffer containing key values and tile metadata, or a HIP 5D dense tile
    buffer. Prepared masks replace the original mask. Instances never retain
    the floating-point Q, K, or V inputs.
    Create instances with :func:`prequantize_int8_attention` rather than
    constructing them directly.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q_scale: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    original_head_dim: int
    input_dtype: torch.dtype
    attention_scale: float
    cta_k: int
    attn_mask: torch.Tensor | None


def _pad_to_cta_k(length: int, cta_k: int = CTA_K) -> int:
    return ((length + cta_k - 1) // cta_k) * cta_k


def _select_cta_k(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    has_mask: bool,
) -> int:
    kv_length, kernel_head_dim = k.shape[-2:]
    if not has_mask and kernel_head_dim >= 128 and kv_length > 1024:
        if kernel_head_dim == 256 and 4096 <= kv_length <= 32768:
            # A short query with few heads leaves most SM80 multiprocessors idle.
            # Pack K in the 64-key scale groups consumed by the split kernel.
            batch_heads = q.shape[0] * q.shape[1]
            rows = q.shape[2]
            splits = (kv_length + 1023) // 1024
            if (64 <= rows <= 256 and batch_heads <= 16
                    and batch_heads * rows * splits * (256 * 2 + 4) <= 32 * 1024**2
                    and torch.cuda.get_device_capability(k.device) == (8, 0)):
                return CTA_K
        # A 128-key tile at D=256 needs 96 KiB for Q, K and V.
        if kernel_head_dim == 256 and _cuda_backend._max_dynamic_shared_memory_per_block(k) < 96 * 1024:
            return CTA_K
        return LARGE_CTA_K
    return CTA_K


def _prepare_attn_mask(
    attn_mask: torch.Tensor | None,
    attention_scale: float,
    *,
    fuse_short_key_mask: bool = False,
    fuse_short_dense_mask: bool = False,
) -> torch.Tensor | None:
    """Prepare masks for the native tile layout or let a short fused call do it."""
    if (
        fuse_short_dense_mask
        and _hip_backend is not None
        and _hip_backend._sage_can_fuse_dense_mask(attn_mask)
    ):
        return attn_mask
    if (
        fuse_short_key_mask
        and _hip_backend is not None
        and attn_mask is not None
        and attn_mask.shape[2] <= 256
        and 64 < attn_mask.shape[3] <= 2048
        and (attn_mask.stride(2) == 0 or attn_mask.shape[2] == 1)
    ):
        return attn_mask
    # HIP retains native 16-bit dense biases in their original domain; FP32
    # biases use the base-two softmax domain. Boolean masks pack one bit per pair.
    # Its floating-score path also supports nonpositive scales.
    # CUDA's prepared layout is limited to broadcast masks and positive scales.
    # Paired HIP measurements: benchmarks/hip_mask_overhead.py.
    if (
        attn_mask is None
        or attn_mask.shape[-1] <= (64 if _hip_backend is not None else 1024)
        or (_hip_backend is None and attn_mask.stride(2) != 0)
        or (_hip_backend is None and attention_scale <= 0)
    ):
        return attn_mask
    mask_batch = 1 if attn_mask.stride(0) == 0 else attn_mask.shape[0]
    mask_heads = 1 if attn_mask.stride(1) == 0 else attn_mask.shape[1]
    if _hip_backend is not None and attn_mask.stride(2) != 0 and attn_mask.shape[2] > 1:
        compact_mask = attn_mask[:mask_batch, :mask_heads]
        packed = _hip_backend._sage_dense_mask_buffer(attn_mask)
        _hip_backend._C.sage_prepare_dense_mask(
            _hip_backend._dl(compact_mask),
            _hip_backend._dl(packed),
            torch.cuda.current_stream(attn_mask.device).cuda_stream,
        )
        return packed
    compact_mask = attn_mask[:mask_batch, :mask_heads, :1, :]
    # HIP retains its 64-key schedule and has its own prepared-mask layout.
    tile_k = _hip_backend._SAGE_CTA_K if _hip_backend is not None else LARGE_CTA_K
    backend = _hip_backend if _hip_backend is not None else _cuda_backend
    wrap = backend._dl if _hip_backend is not None else backend._wrap_for_dlpack
    tiles = (attn_mask.shape[-1] + tile_k - 1) // tile_k
    # Align each packed row for vector loads in the attention kernel.
    packed_width = ((tiles * (tile_k + 1) + 3) // 4) * 4
    packed = torch.empty(
        (mask_batch, mask_heads, packed_width),
        dtype=torch.float32,
        device=attn_mask.device,
    )
    backend._C.sage_prepare_key_mask(
        wrap(compact_mask),
        wrap(packed),
        torch.cuda.current_stream(attn_mask.device).cuda_stream,
    )
    return packed


def is_available(device: torch.device | None = None) -> bool:
    """Return whether the compiled INT8 attention kernel supports this GPU."""
    if device is not None and device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    if _hip_backend is not None:
        # torch.cuda is the ROCm API here, and get_device_capability reports
        # something SM-shaped for a gfx part, so the compute capability test
        # below would wave AMD hardware through to a CUDA extension that never
        # loaded. Ask the HIP backend instead.
        return _hip_backend.int8_attention_is_available()
    capability = torch.cuda.get_device_capability(device)
    return capability >= _NATIVE_MINIMUM_CAPABILITY and _cuda_backend._EXT_AVAILABLE


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must have shape [batch, heads, sequence, head_dim]")
    if q.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"q, k, and v must be float32, float16, or bfloat16, got {q.dtype}")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise TypeError(
            f"q, k, and v must have the same dtype, got {q.dtype}, {k.dtype}, and {v.dtype}"
        )
    if not q.is_cuda or q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same CUDA device")
    if not is_available(q.device):
        raise RuntimeError(
            "INT8 attention requires the comfy-kitchen CUDA extension on SM75 or newer, "
            "or the HIP extension on an AMD device with matrix cores (RDNA3 or newer)"
        )

    batch, q_heads, q_length, head_dim = q.shape
    k_batch, kv_heads, kv_length, k_head_dim = k.shape
    if v.shape != (batch, kv_heads, kv_length, head_dim):
        raise ValueError(
            f"v must have shape [q.batch, k.heads, k.sequence, q.head_dim], got {tuple(v.shape)}"
        )
    if k_batch != batch or k_head_dim != head_dim:
        raise ValueError(
            f"q and k batch/head dimensions must match, got {tuple(q.shape)} and {tuple(k.shape)}"
        )
    if batch == 0 or q_heads == 0 or kv_heads == 0 or q_length == 0 or kv_length == 0:
        raise ValueError("batch, head counts, and sequence lengths must be positive")
    if q_heads % kv_heads != 0:
        raise ValueError(
            f"q head count ({q_heads}) must be divisible by k/v head count ({kv_heads})"
        )
    if head_dim <= 0 or head_dim > 256:
        raise ValueError(f"head_dim must be in [1, 256], got {head_dim}")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("the last dimension of q, k, and v must be contiguous")
    if attn_mask is None:
        return None
    if attn_mask.device != q.device:
        raise ValueError("attn_mask must be on the same CUDA device as q, k, and v")
    if attn_mask.dtype not in (torch.bool, torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("attn_mask must be bool, float16, bfloat16, or float32")
    try:
        return torch.broadcast_to(attn_mask, (batch, q_heads, q_length, kv_length))
    except RuntimeError as error:
        raise ValueError(
            "attn_mask must be broadcastable to "
            f"[{batch}, {q_heads}, {q_length}, {kv_length}], got {tuple(attn_mask.shape)}"
        ) from error


def _natural_lse(
    lse_base2: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    anchor_indices: torch.Tensor,
    attention_scale: float,
) -> torch.Tensor:
    """Convert the kernel's LSE to the natural-log LSE of ``scale * q @ k.T``.

    The kernel reports ``log2(sum(exp2(l')))`` for the logits ``l'`` it
    evaluated, which are the logits of the keys minus the per-(batch, KV-head)
    anchor key (``anchor_indices`` holds absolute key positions, or -1 when no
    key was subtracted). Subtracting a key shifts every logit of a query row by
    ``scale * <q, k_anchor>``; this adds that shift back in FP32 from the
    original inputs. The update is in place and needs no host synchronization.
    """
    batch, q_heads, q_length, head_dim = q.shape
    kv_heads = k.shape[1]
    index = anchor_indices.long()
    batch_index = torch.arange(batch, device=k.device).unsqueeze(1)
    head_index = torch.arange(kv_heads, device=k.device).unsqueeze(0)
    anchor = k[batch_index, head_index, index.clamp_min(0)].float()
    anchor.mul_((index >= 0).unsqueeze(-1) * attention_scale)
    anchor = anchor.repeat_interleave(q_heads // kv_heads, dim=1).unsqueeze(2)
    lse = lse_base2.mul_(math.log(2.0))
    # Multiply-and-sum keeps the shift in FP32 (a matmul could use TF32); the
    # FP32 anchor promotes each Q chunk without a separate FP32 copy.
    step = max(1, _LSE_OFFSET_CHUNK // max(1, batch * q_heads * head_dim))
    for start in range(0, q_length, step):
        stop = min(q_length, start + step)
        lse[:, :, start:stop] += (q[:, :, start:stop] * anchor).sum(-1)
    return lse


def _int8_attention_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if return_lse:
        if attn_mask is not None:
            raise NotImplementedError("INT8 attention returns LSE only without attn_mask")
        _validate_lse_scale(scale)
    attn_mask = _validate_inputs(q, k, v, attn_mask)
    if return_lse and _hip_backend is not None:
        raise NotImplementedError("INT8 attention LSE output is not implemented for HIP")

    original_head_dim = q.shape[-1]
    if original_head_dim <= 64:
        kernel_head_dim = 64
    elif original_head_dim <= 128:
        kernel_head_dim = 128
    else:
        kernel_head_dim = 256
    if kernel_head_dim != original_head_dim:
        padding = (0, kernel_head_dim - original_head_dim)
        q = functional.pad(q, padding)
        k = functional.pad(k, padding)
        v = functional.pad(v, padding)

    attention_scale = original_head_dim**-0.5 if scale is None else float(scale)
    if not math.isfinite(attention_scale):
        raise ValueError(f"scale must be finite, got {attention_scale}")
    if attention_scale < 0 and attn_mask is None and _hip_backend is None:
        # The unmasked CUDA softmax finds a maximum before scaling the logits.
        # Negate Q so the equivalent scale on the quantized scores is positive.
        q = -q
        attention_scale = -attention_scale

    attn_mask = _prepare_attn_mask(
        attn_mask,
        attention_scale,
        fuse_short_key_mask=kernel_head_dim <= 128,
        fuse_short_dense_mask=kernel_head_dim <= 128,
    )
    if _hip_backend is not None:
        output = _hip_backend.sage_int8_sdpa(
            q,
            k,
            v,
            attention_scale=attention_scale,
            attn_mask=attn_mask,
        )
        output = output[..., :original_head_dim]
        return output.float() if q.dtype == torch.float32 else output

    batch, q_heads, q_length, _ = q.shape
    _, kv_heads, kv_length, _ = k.shape
    cta_k = _select_cta_k(
        q, k,
        has_mask=attn_mask is not None and attn_mask.ndim == 4,
    )
    padded_k_length = _pad_to_cta_k(kv_length, cta_k)
    # GTX dense and decode epilogues can widen the rounded result on store.
    expanded = (q.dtype == torch.float32 and getattr(_cuda_backend._C, "sage_sdpa_fp32_output", False)
                and _cuda_backend._cuda_device_is_nvidia_16_series(q.get_device()))
    output_dtype = torch.bfloat16 if q.dtype == torch.float32 and not expanded else q.dtype
    output = torch.empty(
        batch, q_heads, q_length, kernel_head_dim, dtype=output_dtype, device=q.device
    )

    lse = None
    lse_arguments = ()
    if return_lse:
        lse = torch.empty(batch, q_heads, q_length, dtype=torch.float32, device=q.device)
        lse_arguments = (_cuda_backend._wrap_for_dlpack(lse),)

    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    if hasattr(_cuda_backend._C, "sage_sdpa_workspace"):
        # All three INT8 arrays end on head-width boundaries. The remaining
        # four arrays store 32-bit scales and anchor indices.
        key_tiles = padded_k_length // cta_k
        query_scales = batch * q_heads * ((q_length + 127) // 128) * (64 if kernel_head_dim == 256 else 32)
        key_scales = batch * kv_heads * key_tiles * 4
        channels = batch * kv_heads * kernel_head_dim
        nbytes = (q.numel() + k.numel() + channels * padded_k_length
                  + 4 * (query_scales + key_scales + channels + batch * kv_heads))
        if expanded:
            nbytes += 2 * q.numel()  # fallback staging for other masks, strides or memory pressure
        scratch = torch.empty(nbytes, device=q.device, dtype=torch.uint8)
        wrap = _cuda_backend._wrap_for_dlpack
        _cuda_backend._C.sage_sdpa_workspace(
            wrap(q), wrap(k), wrap(v), wrap(output), wrap(scratch), attention_scale,
            DTYPE_TO_CODE[q.dtype], DTYPE_TO_CODE[output_dtype], stream_ptr,
            wrap(attn_mask) if attn_mask is not None else None, cta_k, *lse_arguments,
        )
        output = output[..., :original_head_dim]
        output = output.float() if q.dtype == torch.float32 else output
        if lse is None:
            return output
        # sage_sdpa_workspace packs the anchor indices last, after any FP32 staging.
        anchors = scratch[-4 * batch * kv_heads:].view(torch.int32).view(batch, kv_heads)
        return output, _natural_lse(lse, q, k, anchors, attention_scale)

    q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
    k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)
    q_scales_per_block = 64 if kernel_head_dim == 256 else 32
    q_scale = torch.empty(
        batch,
        q_heads,
        ((q_length + 127) // 128) * q_scales_per_block,
        dtype=torch.float32,
        device=q.device,
    )
    k_scale = torch.empty(
        batch,
        kv_heads,
        ((kv_length + cta_k - 1) // cta_k) * 4,
        dtype=torch.float32,
        device=q.device,
    )
    v_int8 = torch.empty(
        batch * kv_heads * kernel_head_dim,
        padded_k_length,
        dtype=torch.int8,
        device=q.device,
    )
    v_scale = torch.empty(batch * kv_heads * kernel_head_dim, dtype=torch.float32, device=q.device)

    anchor_indices = torch.empty(
        batch, kv_heads, dtype=torch.int32, device=q.device
    )
    anchor_indices_ptr = anchor_indices.data_ptr()
    _cuda_backend._C.sage_sdpa(
        _cuda_backend._wrap_for_dlpack(q),
        _cuda_backend._wrap_for_dlpack(k),
        _cuda_backend._wrap_for_dlpack(v),
        _cuda_backend._wrap_for_dlpack(output),
        _cuda_backend._wrap_for_dlpack(q_int8),
        _cuda_backend._wrap_for_dlpack(q_scale),
        _cuda_backend._wrap_for_dlpack(k_int8),
        _cuda_backend._wrap_for_dlpack(k_scale),
        _cuda_backend._wrap_for_dlpack(v_int8),
        _cuda_backend._wrap_for_dlpack(v_scale),
        attention_scale,
        DTYPE_TO_CODE[q.dtype],
        DTYPE_TO_CODE[output_dtype],
        stream_ptr,
        anchor_indices_ptr,
        _cuda_backend._wrap_for_dlpack(attn_mask) if attn_mask is not None else None,
        cta_k,
        *lse_arguments,
    )

    output = output[..., :original_head_dim]
    output = output.float() if q.dtype == torch.float32 else output
    if lse is None:
        return output
    return output, _natural_lse(lse, q, k, anchor_indices, attention_scale)


def prequantize_int8_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
) -> PrequantizedInt8Attention:
    """Quantize Q, K, and V without allocating the attention output.

    The returned object does not retain the floating-point inputs, so model
    code can delete those tensors before calling
    :func:`int8_attention_from_prequantized`. Optimized key masks are prepared
    as part of this snapshot; recreate it after changing the mask.
    Quantization and consumption use
    the current CUDA stream and preserve normal PyTorch stream ordering; no
    host synchronization is introduced.

    This is an inference and peak-memory API. The regular :func:`int8_attention`
    remains the lower-overhead single-call path when early Q/K/V release is not
    needed.
    """
    attn_mask = _validate_inputs(q, k, v, attn_mask)

    original_head_dim = q.shape[-1]
    input_dtype = q.dtype
    if original_head_dim <= 64:
        kernel_head_dim = 64
    elif original_head_dim <= 128:
        kernel_head_dim = 128
    else:
        kernel_head_dim = 256
    if kernel_head_dim != original_head_dim:
        padding = (0, kernel_head_dim - original_head_dim)
        q = functional.pad(q, padding)
        k = functional.pad(k, padding)
        v = functional.pad(v, padding)

    attention_scale = original_head_dim**-0.5 if scale is None else float(scale)
    if not math.isfinite(attention_scale):
        raise ValueError(f"scale must be finite, got {attention_scale}")
    if attention_scale < 0 and attn_mask is None and _hip_backend is None:
        # The unmasked CUDA softmax finds a maximum before scaling the logits.
        # Negate Q so the equivalent scale on the quantized scores is positive.
        q = -q
        attention_scale = -attention_scale

    attn_mask = _prepare_attn_mask(attn_mask, attention_scale)
    if _hip_backend is not None:
        # The packed V row width follows this cta_k, so the value that packed the
        # buffers is the one that has to come back to attend over them. Taking the
        # CUDA-side constant here would only agree with the HIP choice by accident.
        hip_cta_k = _hip_backend._sage_cta_k(
            kernel_head_dim, k.shape[2], attn_mask is not None
        )
        packed = _hip_backend.sage_int8_quantize(q, k, v, cta_k=hip_cta_k)
        return PrequantizedInt8Attention(
            q=packed["q_int8"],
            k=packed["k_int8"],
            v=packed["v_int8"],
            q_scale=packed["q_scale"],
            k_scale=packed["k_scale"],
            v_scale=packed["v_scale"],
            original_head_dim=original_head_dim,
            input_dtype=input_dtype,
            attention_scale=attention_scale,
            cta_k=hip_cta_k,
            attn_mask=attn_mask,
        )

    batch, q_heads, q_length, _ = q.shape
    _, kv_heads, kv_length, _ = k.shape
    cta_k = _select_cta_k(
        q, k,
        has_mask=attn_mask is not None and attn_mask.ndim == 4,
    )
    padded_k_length = _pad_to_cta_k(kv_length, cta_k)
    q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
    k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)
    q_scales_per_block = 64 if kernel_head_dim == 256 else 32
    q_scale = torch.empty(
        batch,
        q_heads,
        ((q_length + 127) // 128) * q_scales_per_block,
        dtype=torch.float32,
        device=q.device,
    )
    k_scale = torch.empty(
        batch,
        kv_heads,
        ((kv_length + cta_k - 1) // cta_k) * 4,
        dtype=torch.float32,
        device=q.device,
    )
    v_int8 = torch.empty(
        batch * kv_heads * kernel_head_dim,
        padded_k_length,
        dtype=torch.int8,
        device=q.device,
    )
    v_scale = torch.empty(
        batch * kv_heads * kernel_head_dim,
        dtype=torch.float32,
        device=q.device,
    )

    anchor_indices = torch.empty(
        batch, kv_heads, dtype=torch.int32, device=q.device
    )
    anchor_indices_ptr = anchor_indices.data_ptr()

    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    _cuda_backend._C.sage_sdpa_quantize(
        _cuda_backend._wrap_for_dlpack(q),
        _cuda_backend._wrap_for_dlpack(k),
        _cuda_backend._wrap_for_dlpack(v),
        _cuda_backend._wrap_for_dlpack(q_int8),
        _cuda_backend._wrap_for_dlpack(q_scale),
        _cuda_backend._wrap_for_dlpack(k_int8),
        _cuda_backend._wrap_for_dlpack(k_scale),
        _cuda_backend._wrap_for_dlpack(v_int8),
        _cuda_backend._wrap_for_dlpack(v_scale),
        cta_k,
        DTYPE_TO_CODE[input_dtype],
        stream_ptr,
        anchor_indices_ptr,
    )

    return PrequantizedInt8Attention(
        q=q_int8,
        k=k_int8,
        v=v_int8,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        original_head_dim=original_head_dim,
        input_dtype=input_dtype,
        attention_scale=attention_scale,
        cta_k=cta_k,
        attn_mask=attn_mask,
    )


def int8_attention_from_prequantized(
    quantized: PrequantizedInt8Attention,
) -> torch.Tensor:
    """Run INT8 attention after the floating-point Q/K/V inputs are released."""
    if not isinstance(quantized, PrequantizedInt8Attention):
        raise TypeError(
            "quantized must be returned by prequantize_int8_attention, got "
            f"{type(quantized).__name__}"
        )

    packed_tensors = (
        quantized.q,
        quantized.k,
        quantized.v,
        quantized.q_scale,
        quantized.k_scale,
        quantized.v_scale,
    )
    if not quantized.q.is_cuda:
        raise ValueError("prequantized INT8 attention tensors must be on a CUDA device")
    if any(tensor.device != quantized.q.device for tensor in packed_tensors[1:]):
        raise ValueError("prequantized INT8 attention tensors must be on the same CUDA device")
    if quantized.attn_mask is not None and quantized.attn_mask.device != quantized.q.device:
        raise ValueError("attn_mask must be on the same CUDA device as the packed tensors")
    if not is_available(quantized.q.device):
        raise RuntimeError(
            "INT8 attention requires the comfy-kitchen CUDA extension on SM75 or newer, "
            "or the HIP extension on an AMD device with matrix cores (RDNA3 or newer)"
        )

    batch, q_heads, q_length, kernel_head_dim = quantized.q.shape
    output_dtype = (
        torch.bfloat16 if quantized.input_dtype == torch.float32 else quantized.input_dtype
    )

    if _hip_backend is not None:
        output = _hip_backend.sage_int8_attend(
            quantized.q,
            quantized.k,
            quantized.v,
            quantized.q_scale,
            quantized.k_scale,
            quantized.v_scale,
            attention_scale=quantized.attention_scale,
            attn_mask=quantized.attn_mask,
            output_dtype=output_dtype,
            cta_k=quantized.cta_k,
        )
        output = output[..., : quantized.original_head_dim]
        return output.float() if quantized.input_dtype == torch.float32 else output

    output = torch.empty(
        batch,
        q_heads,
        q_length,
        kernel_head_dim,
        dtype=output_dtype,
        device=quantized.q.device,
    )

    stream_ptr = torch.cuda.current_stream(quantized.q.device).cuda_stream
    _cuda_backend._C.sage_sdpa_prequantized(
        _cuda_backend._wrap_for_dlpack(quantized.q),
        _cuda_backend._wrap_for_dlpack(quantized.k),
        _cuda_backend._wrap_for_dlpack(quantized.v),
        _cuda_backend._wrap_for_dlpack(output),
        _cuda_backend._wrap_for_dlpack(quantized.q_scale),
        _cuda_backend._wrap_for_dlpack(quantized.k_scale),
        _cuda_backend._wrap_for_dlpack(quantized.v_scale),
        quantized.cta_k,
        quantized.attention_scale,
        DTYPE_TO_CODE[output_dtype],
        stream_ptr,
        (
            _cuda_backend._wrap_for_dlpack(quantized.attn_mask)
            if quantized.attn_mask is not None
            else None
        ),
    )

    output = output[..., : quantized.original_head_dim]
    return output.float() if quantized.input_dtype == torch.float32 else output


@torch.library.custom_op("comfy_kitchen::int8_attention", mutates_args=())
def _op_int8_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None,
) -> torch.Tensor:
    return _int8_attention_cuda(
        q,
        k,
        v,
        scale=scale,
        attn_mask=None,
    )


@_op_int8_attention.register_fake
def _op_int8_attention_fake(
    q,
    k,
    v,
    scale,
):
    return q.new_empty(q.shape)


@torch.library.custom_op("comfy_kitchen::int8_attention_lse", mutates_args=())
def _op_int8_attention_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _int8_attention_cuda(
        q,
        k,
        v,
        scale=scale,
        return_lse=True,
    )


@_op_int8_attention_lse.register_fake
def _op_int8_attention_lse_fake(
    q,
    k,
    v,
    scale,
):
    _validate_lse_scale(scale)
    return q.new_empty(q.shape), q.new_empty(q.shape[:-1], dtype=torch.float32)


@torch.library.custom_op("comfy_kitchen::int8_attention_masked", mutates_args=())
def _op_int8_attention_masked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
    scale: float | None,
) -> torch.Tensor:
    return _int8_attention_cuda(
        q,
        k,
        v,
        scale=scale,
        attn_mask=attn_mask,
    )


@_op_int8_attention_masked.register_fake
def _op_int8_attention_masked_fake(
    q,
    k,
    v,
    attn_mask,
    scale,
):
    return q.new_empty(q.shape)


def int8_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute inference SDPA with signed INT8 Q/K/V and unsigned INT8 P.

    Inputs use ``[batch, heads, sequence, head_dim]`` layout. Grouped-query
    attention and unequal non-causal Q/K sequence lengths are supported. Head
    dimensions are padded to the kernel's 64-, 128-, or 256-wide tile and
    sliced back on return; 64, 128, and 256 take the zero-copy dimension path.
    Q and K receive the same fused block-Hadamard rotation before INT8
    quantization, preserving their exact dot products while reducing
    quantization outliers. K lengths up to 256 use low-overhead H4 blocks and
    longer D64 attention uses H64. The common D128 path uses a fixed signed H128
    transform, while padded D256 uses plain H128. The kernel samples K on the
    GPU and subtracts a representative key only when doing so improves the
    quantization range. This model-independent shift is exactly
    softmax-invariant and uses one int32 of temporary storage per batch/KV-head.
    Softmax score, maximum, exponential, denominator, reciprocal, and V-scale
    arithmetic is FP32. This path does not allocate FP8 tensors or execute FP8
    MMA instructions.

    With ``return_lse=True`` (CUDA, no ``attn_mask``) the call returns
    ``(output, lse)``. ``lse`` is a contiguous FP32 ``[batch, q_heads,
    q_sequence]`` tensor holding the natural-log log-sum-exp over keys of
    ``scale * q @ k.T`` for the original inputs: the kernel's base-2 value is
    converted, and the key-anchor shift is added back in FP32. Up to the
    output's rounding, ``output * exp(lse)`` is the kernel's unnormalized
    ``P @ V`` in the kernel's effective score domain, so disjoint partitions
    can be merged using ``logsumexp`` weights. Independently quantized
    partitions and rounded probabilities need not reproduce a single joint
    INT8 call or full-precision attention. On SM75 and SM80, output-only
    specializations can use a different reduction order. LSE requests use
    the online softmax kernel for both results.

    ``return_lse`` supports scales in ``[1e-12, 1e38]`` (including the
    default ``head_dim ** -0.5``). The unmasked kernel masks raw padded
    scores before scaling; zero or sufficiently tiny positive scales can
    give padded keys nonzero mass, and negative scales select the wrong
    maximum. The upper bound avoids overflow when converting the scale to
    base two in FP32. These bounds do not guarantee finite logits for
    arbitrarily large input activations. Ordinary non-LSE calls are unchanged.
    """
    if return_lse:
        if attn_mask is not None:
            raise NotImplementedError("INT8 attention returns LSE only without attn_mask")
        _validate_lse_scale(scale)
        return torch.ops.comfy_kitchen.int8_attention_lse(
            q,
            k,
            v,
            scale,
        )
    if attn_mask is None:
        return torch.ops.comfy_kitchen.int8_attention(
            q,
            k,
            v,
            scale,
        )
    return torch.ops.comfy_kitchen.int8_attention_masked(
        q,
        k,
        v,
        attn_mask,
        scale,
    )
