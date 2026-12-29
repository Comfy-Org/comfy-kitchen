import torch

import triton
import triton.language as tl
from comfy_kitchen._rope_utils import check_rope_inplace, detect_rms_rope_bnhd
from comfy_kitchen.backends.eager import rope as _eager_rope


@triton.jit
def rms_rope_kernel(
    x_ptr,
    freqs_ptr,
    scale_ptr,
    out_ptr,
    head_dim,
    freqs_batch,
    freqs_seq,
    stride_x_batch,
    stride_x_head,
    stride_x_seq,
    stride_x_dim,
    stride_out_batch,
    stride_out_head,
    stride_out_seq,
    stride_out_dim,
    stride_freqs_batch,
    stride_freqs_seq,
    stride_freqs_dim,
    stride_freqs_rot,
    stride_freqs_pair,
    epsilon,
    compute_dtype: tl.constexpr,
    norm_dtype: tl.constexpr,
    block_size: tl.constexpr,
    split_half: tl.constexpr,
    use_int64: tl.constexpr = False,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    seq_idx = tl.program_id(2)

    n_pairs = head_dim // 2
    offsets = tl.arange(0, block_size)
    mask = offsets < n_pairs
    full_offsets = tl.arange(0, block_size * 2)
    full_mask = full_offsets < head_dim

    if split_half:
        dim_idx_0 = offsets
        dim_idx_1 = offsets + n_pairs
    else:
        dim_idx_0 = offsets * 2
        dim_idx_1 = offsets * 2 + 1

    if use_int64:
        batch_idx = batch_idx.to(tl.int64)
        head_idx = head_idx.to(tl.int64)
        seq_idx = seq_idx.to(tl.int64)
        offsets_ptr = offsets.to(tl.int64)
        full_offsets_ptr = full_offsets.to(tl.int64)
        dim_idx_0_ptr = dim_idx_0.to(tl.int64)
        dim_idx_1_ptr = dim_idx_1.to(tl.int64)
        zero = tl.full((), 0, tl.int64)
    else:
        offsets_ptr = offsets
        full_offsets_ptr = full_offsets
        dim_idx_0_ptr = dim_idx_0
        dim_idx_1_ptr = dim_idx_1
        zero = 0

    x_offset = batch_idx * stride_x_batch + head_idx * stride_x_head + seq_idx * stride_x_seq
    x_base = x_ptr + x_offset
    out_offset = (
        batch_idx * stride_out_batch
        + head_idx * stride_out_head
        + seq_idx * stride_out_seq
    )
    out_base = out_ptr + out_offset

    x_full = tl.load(
        x_base + full_offsets_ptr * stride_x_dim, mask=full_mask, other=0.0
    ).to(tl.float32)

    inv_rms = tl.math.rsqrt(tl.sum(x_full * x_full, axis=0) / head_dim + epsilon)

    x_0 = tl.load(x_base + dim_idx_0_ptr * stride_x_dim, mask=mask, other=0.0).to(tl.float32)
    x_1 = tl.load(x_base + dim_idx_1_ptr * stride_x_dim, mask=mask, other=0.0).to(tl.float32)

    scale_0 = tl.load(scale_ptr + dim_idx_0_ptr, mask=mask, other=0.0).to(tl.float32)
    scale_1 = tl.load(scale_ptr + dim_idx_1_ptr, mask=mask, other=0.0).to(tl.float32)

    # Match RMSNorm output materialization before RoPE.
    x_0 = (x_0 * inv_rms * scale_0).to(norm_dtype).to(compute_dtype)
    x_1 = (x_1 * inv_rms * scale_1).to(norm_dtype).to(compute_dtype)

    freqs_batch_idx = tl.where(freqs_batch == 1, zero, batch_idx)
    freqs_seq_idx = tl.where(freqs_seq == 1, zero, seq_idx)
    freqs_base = (
        freqs_ptr
        + freqs_batch_idx * stride_freqs_batch
        + freqs_seq_idx * stride_freqs_seq
        + offsets_ptr * stride_freqs_dim
    )

    freqs_00 = tl.load(freqs_base, mask=mask, other=0.0)
    freqs_01 = tl.load(freqs_base + stride_freqs_pair, mask=mask, other=0.0)
    freqs_10 = tl.load(freqs_base + stride_freqs_rot, mask=mask, other=0.0)
    freqs_11 = tl.load(freqs_base + stride_freqs_rot + stride_freqs_pair, mask=mask, other=0.0)

    out_0 = freqs_00 * x_0 + freqs_01 * x_1
    out_1 = freqs_10 * x_0 + freqs_11 * x_1

    tl.store(out_base + dim_idx_0_ptr * stride_out_dim, out_0, mask=mask)
    tl.store(out_base + dim_idx_1_ptr * stride_out_dim, out_1, mask=mask)


def _rms_rope_needs_int64(
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    freqs_batch: int,
    freqs_seq: int,
    stride_x_batch: int,
    stride_x_head: int,
    stride_x_seq: int,
    stride_x_dim: int,
    stride_out_batch: int,
    stride_out_head: int,
    stride_out_seq: int,
    stride_out_dim: int,
    stride_freqs_batch: int,
    stride_freqs_seq: int,
    stride_freqs_dim: int,
    stride_freqs_rot: int,
    stride_freqs_pair: int,
) -> bool:
    if batch <= 0 or num_heads <= 0 or seq_len <= 0 or head_dim <= 0:
        return False
    int32_max = (1 << 31) - 1
    n_pairs = head_dim // 2
    max_x = (
        (batch - 1) * abs(stride_x_batch)
        + (num_heads - 1) * abs(stride_x_head)
        + (seq_len - 1) * abs(stride_x_seq)
        + (head_dim - 1) * abs(stride_x_dim)
    )
    max_out = (
        (batch - 1) * abs(stride_out_batch)
        + (num_heads - 1) * abs(stride_out_head)
        + (seq_len - 1) * abs(stride_out_seq)
        + (head_dim - 1) * abs(stride_out_dim)
    )
    max_fb = 0 if freqs_batch == 1 else (batch - 1)
    max_fs = 0 if freqs_seq == 1 else (seq_len - 1)
    max_freqs = (
        max_fb * abs(stride_freqs_batch)
        + max_fs * abs(stride_freqs_seq)
        + max(n_pairs - 1, 0) * abs(stride_freqs_dim)
        + abs(stride_freqs_rot)
        + abs(stride_freqs_pair)
    )
    return max_x > int32_max or max_out > int32_max or max_freqs > int32_max


def _rms_rope(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    split_half: bool,
    inplace: bool = False,
) -> torch.Tensor:
    if not scale.is_contiguous():
        scale = scale.contiguous()

    batch, dim1, dim2, head_dim = x.shape
    freqs_batch = freqs_cis.shape[0]
    bnhd = detect_rms_rope_bnhd(x, freqs_cis)
    if bnhd is None:
        raise ValueError("RMS-RoPE frequencies are not broadcastable to input")
    if bnhd:
        num_heads = dim2
        seq_len = dim1
        stride_x_head = x.stride(2)
        stride_x_seq = x.stride(1)
        stride_freqs_seq = freqs_cis.stride(1)
    else:
        num_heads = dim1
        seq_len = dim2
        stride_x_head = x.stride(1)
        stride_x_seq = x.stride(2)
        stride_freqs_seq = freqs_cis.stride(2)

    dtype_map = {
        torch.float32: tl.float32,
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
    }
    out = x if inplace else torch.empty_like(x)
    block_size = triton.next_power_of_2(head_dim // 2)
    freqs_seq = freqs_cis.shape[1 if bnhd else 2]
    stride_x_batch = x.stride(0)
    stride_x_dim = x.stride(3)
    stride_out_batch = out.stride(0)
    stride_out_head = out.stride(2 if bnhd else 1)
    stride_out_seq = out.stride(1 if bnhd else 2)
    stride_out_dim = out.stride(3)
    stride_freqs_batch = freqs_cis.stride(0)
    stride_freqs_dim = freqs_cis.stride(3)
    stride_freqs_rot = freqs_cis.stride(4)
    stride_freqs_pair = freqs_cis.stride(5)
    use_int64 = _rms_rope_needs_int64(
        batch,
        num_heads,
        seq_len,
        head_dim,
        freqs_batch,
        freqs_seq,
        stride_x_batch,
        stride_x_head,
        stride_x_seq,
        stride_x_dim,
        stride_out_batch,
        stride_out_head,
        stride_out_seq,
        stride_out_dim,
        stride_freqs_batch,
        stride_freqs_seq,
        stride_freqs_dim,
        stride_freqs_rot,
        stride_freqs_pair,
    )
    grid = (batch, num_heads, seq_len)
    rms_rope_kernel[grid](
        x,
        freqs_cis,
        scale,
        out,
        head_dim,
        freqs_batch,
        freqs_seq,
        stride_x_batch,
        stride_x_head,
        stride_x_seq,
        stride_x_dim,
        stride_out_batch,
        stride_out_head,
        stride_out_seq,
        stride_out_dim,
        stride_freqs_batch,
        stride_freqs_seq,
        stride_freqs_dim,
        stride_freqs_rot,
        stride_freqs_pair,
        epsilon,
        compute_dtype=dtype_map.get(freqs_cis.dtype, tl.float32),
        norm_dtype=dtype_map.get(x.dtype, tl.float32),
        block_size=block_size,
        split_half=split_half,
        use_int64=use_int64,
    )
    return out


def rms_rope1(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    return _rms_rope(x, freqs_cis, scale, epsilon, split_half=False)


def rms_rope1_(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis, scale))
    return _rms_rope(x, freqs_cis, scale, epsilon, split_half=False, inplace=True)


def rms_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if k_scale is None:
        k_scale = q_scale
    return (
        _rms_rope(q, freqs_cis, q_scale, epsilon, split_half=False),
        _rms_rope(k, freqs_cis, k_scale, epsilon, split_half=False),
    )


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
    return (
        _rms_rope(q, freqs_cis, q_scale, epsilon, split_half=False, inplace=True),
        _rms_rope(k, freqs_cis, k_scale, epsilon, split_half=False, inplace=True),
    )


def rms_rope_split_half1(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    return _rms_rope(x, freqs_cis, scale, epsilon, split_half=True)


def rms_rope_split_half1_(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis, scale))
    return _rms_rope(x, freqs_cis, scale, epsilon, split_half=True, inplace=True)


def rms_rope_split_half(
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
    if rot_dim and rot_dim != q.shape[-1]:
        # partial rotary is not fused in the triton kernel
        return _eager_rope.rms_rope_split_half(
            q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim=rot_dim)
    return (
        _rms_rope(q, freqs_cis, q_scale, epsilon, split_half=True),
        _rms_rope(k, freqs_cis, k_scale, epsilon, split_half=True),
    )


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
    if rot_dim and rot_dim != q.shape[-1]:
        # partial rotary is not fused in the triton kernel
        return _eager_rope.rms_rope_split_half_(
            q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim=rot_dim)
    check_rope_inplace(q, k, readonly=(freqs_cis, q_scale, k_scale))
    return (
        _rms_rope(q, freqs_cis, q_scale, epsilon, split_half=True, inplace=True),
        _rms_rope(k, freqs_cis, k_scale, epsilon, split_half=True, inplace=True),
    )
