# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sliding-window neighborhood attention in bounded CANN FlashAttention batches."""

from itertools import product
from math import isfinite, prod

import torch
import torch_npu

from comfy_kitchen.backends.eager.na import na3d as eager_na3d
from comfy_kitchen.constraints import ValidationResult

# A whole-grid mask is useful for small grids. Larger grids only materialize
# a batch of query boxes, their K/V halos, and a boolean mask per box.
_DEFAULT_TILE = (4, 8, 16)
_PACK_BUDGET = 128 << 20
_MAX_KEY_TOKENS = 8192


def _box_bytes(nq, nk, heads, dim, itemsize):
    # Q and output, K and V, mask and temporaries, FA max/sum, row indices.
    # This budgets our batch, independently of CANN's internal workspace.
    return 2 * (nq + nk) * heads * dim * itemsize + 2 * nq * nk + (64 * heads + 16) * nq + 8 * nk


def _batch_limit(nq, nk, heads, dim, itemsize):
    limit = _PACK_BUDGET // _box_bytes(nq, nk, heads, dim, itemsize)
    return min(limit, 256)


def _tile_plan(grid, windows, causal, heads, dim, itemsize):
    # Short clips with overlapping temporal windows reuse K/V across frames.
    # Keep roughly 512 queries for narrow patches, up to 1024 for wider ones.
    t = grid[0]
    choices = []
    if 1 < t <= 3 * windows[0]:
        if t * 4 * 8 <= 512:
            choices.append((t, 4, 8))
        else:
            depth = t if t * 8 * 6 <= 1024 else (t + 1) // 2
            if depth * 8 * 6 <= 1024:
                choices.append((depth, 8, 6))
    for step in [*choices, _DEFAULT_TILE]:
        tile = tuple(min(n, s) for n, s in zip(grid, step, strict=True))
        # With at most two tiles, both touch an edge. The outward half of a
        # non-causal halo is redundant, except where the window shifts inward.
        pad = tuple(
            win // 2 if not c and n <= 2 * s else win - 1
            for n, s, win, c in zip(grid, tile, windows, causal, strict=True)
        )
        halo = _halo_shape(grid, tile, windows, pad)
        if prod(halo) <= _MAX_KEY_TOKENS and _batch_limit(
            prod(tile), prod(halo), heads, dim, itemsize
        ):
            return tile, pad
    return None


def _halo_shape(grid, box, windows, pad):
    # Even the last short tile needs space for the entire shifted window.
    return tuple(
        min(n, max(win, size + extra))
        for n, size, win, extra in zip(grid, box, windows, pad, strict=True)
    )


def validate_na3d(kwargs) -> ValidationResult:
    q = kwargs.get("q")
    if q is None:
        return ValidationResult.ok()
    formats = (torch_npu.Format.ND,)
    if q.shape[1] == 1 and hasattr(torch_npu.Format, "NCDHW"):
        # na2d inserts a unit time axis. The view retains the five-dimensional
        # tensor's plain NCDHW storage.
        formats += (torch_npu.Format.NCDHW,)
    for name in ("q", "k", "v"):
        tensor = kwargs.get(name)
        if tensor is not None and (
            not tensor.is_contiguous() or torch_npu.get_npu_format(tensor) not in formats
        ):
            # A logically contiguous FRACTAL_NZ input may need a full-volume TransData.
            return ValidationResult.fail(name, "Ascend NA3D requires contiguous plain storage")
    if not q.numel():
        return ValidationResult.fail("q", "Ascend NA3D requires nonempty axes")
    _, t, h, w, heads, dim = q.shape
    if heads > 256:
        return ValidationResult.fail("q", "Ascend FlashAttention supports up to 256 heads")
    if dim % 16 or dim > 128 or t * h * w > 2**31 - 1:
        return ValidationResult.fail(
            "q", "head_dim must be 16-aligned and <= 128; token indices must fit int32"
        )
    scale = kwargs.get("scale")
    # Avoid zero and extreme factors that can move a dot product across
    # the normal/subnormal boundary or overflow it before scaling.
    if scale is not None and (not isfinite(scale) or not 2**-14 <= abs(scale) <= 2**14):
        return ValidationResult.fail("scale", "zero or extreme scale uses eager attention")
    grid = (t, h, w)
    kernel = kwargs.get("kernel_size")
    if kernel is None:
        return ValidationResult.fail("kernel_size", "Ascend packing requires a window size")
    windows = tuple(min(n, k) for n, k in zip(grid, kernel, strict=True))
    causal = kwargs.get("is_causal") or (False,) * 3
    if _tile_plan(grid, windows, causal, heads, dim, q.element_size()) is None:
        return ValidationResult.fail(
            "kernel_size", "query tile and halo exceed the Ascend packing budget"
        )
    if not torch.npu.get_device_name(q.device).startswith(("Ascend910B", "Ascend910_93")):
        return ValidationResult.fail("q", "Ascend NA3D is enabled on Atlas A2/A3")
    capturing = getattr(torch.npu, "is_current_stream_capturing", None)
    if capturing is not None:
        with torch.npu.device(q.device):
            if capturing():
                return ValidationResult.fail(
                    "q", "Ascend NA3D tile descriptors require eager execution"
                )
    return ValidationResult.ok()


def _axis_mask(pos, keys, length, window, causal):
    if causal:
        end = pos + 1
        start = (end - window).clamp_min(0)
    else:
        start = (pos - window // 2).clamp(0, length - window)
        end = start + window
    # CANN bool mask: True excludes a key.
    return (keys[:, None, :] < start[:, :, None]) | (keys[:, None, :] >= end[:, :, None])


def _mask_3d(axes, nq, nk):
    t, h, w = axes
    return (
        t[:, :, None, None, :, None, None]
        | h[:, None, :, None, None, :, None]
        | w[:, None, None, :, None, None, :]
    ).reshape(-1, 1, nq, nk)


def _safe_range(q, k, v, windows, scale):
    # Reduce on device without materializing abs(Q/K/V). Copy just three
    # scalars once per public call. Python floats keep the bounds in FP64.
    peaks = torch.stack([torch.linalg.vector_norm(x, ord=float("inf")) for x in (q, k, v)])
    qmax, kmax, vmax = peaks.cpu().tolist()
    if not all(map(isfinite, (qmax, kmax, vmax))):
        return False

    # Leave headroom for FP32 accumulation, the finite mask sentinel, and
    # unnormalized P @ V. This bounds range, not cancellation error.
    limit = torch.finfo(torch.float32).max / 2
    if vmax * prod(windows) >= limit:
        return False
    # Cube may flush a subnormal dot to zero before FA applies the scale.
    product_bound = qmax * kmax
    if 0 < product_bound < torch.finfo(torch.float32).tiny:
        return False
    raw = product_bound * q.shape[-1]
    return raw < limit and raw * abs(scale) < limit


def _flash(q, k, v, heads, mask, scale):
    return torch_npu.npu_fusion_attention(
        q, k, v, heads, "BSH", atten_mask=mask, scale=scale, keep_prob=1.0
    )[0]


def _dense_flash(qkv, heads, mask, scale):
    # CANN may refresh the storage format of an aliased BSH view from NCDHW to
    # ND. Isolate only those inputs, within the current image batch's budget.
    inputs = [x if torch_npu.get_npu_format(x) == torch_npu.Format.ND else x.clone() for x in qkv]
    return _flash(*inputs, heads, mask, scale)


def _tile_ranges(n, step):
    # Tail boxes have their actual extents. All scatter indices are unique.
    stop = n // step * step
    groups = [(step, range(0, stop, step))] if stop else []
    if stop < n:
        groups.append((n - stop, range(stop, n, step)))
    return groups


def _offsets(box, h, w):
    t0, h0, w0 = (torch.arange(n, dtype=torch.int32, device="cpu") for n in box)
    return ((t0[:, None, None] * h + h0[None, :, None]) * w + w0).flatten()


def _tile_batch(
    ids, ranges, grid, windows, causal, query_box, key_box, query_offsets, key_offsets, device
):
    # Decode just this batch of tile IDs. No per-volume index or mask cache.
    ht, wt = len(ranges[1]), len(ranges[2])
    indices = (ids // (ht * wt), (ids // wt) % ht, ids % wt)
    query_starts = [r.start + i * r.step for r, i in zip(ranges, indices, strict=True)]
    key_starts = []
    axes = []
    for start, n, win, c, qs, ks in zip(
        query_starts, grid, windows, causal, query_box, key_box, strict=True
    ):
        radius = win - 1 if c else win // 2
        # Shift the entire halo inside the grid. The mask still uses each
        # query's global coordinates, including causal prefixes and even windows.
        first = (start - radius).clamp(0, n - ks)
        key_starts.append(first)
        pos = start[:, None] + torch.arange(qs, dtype=torch.int32, device="cpu")
        keys = first[:, None] + torch.arange(ks, dtype=torch.int32, device="cpu")
        axes.append(_axis_mask(pos, keys, n, win, c).to(device, non_blocking=True))
    _, h, w = grid
    query_base = (query_starts[0] * h + query_starts[1]) * w + query_starts[2]
    key_base = (key_starts[0] * h + key_starts[1]) * w + key_starts[2]
    query_indices = (query_base[:, None] + query_offsets).flatten().to(device, non_blocking=True)
    key_indices = (key_base[:, None] + key_offsets).flatten().to(device, non_blocking=True)
    return query_indices, key_indices, _mask_3d(axes, query_offsets.numel(), key_offsets.numel())


def na3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: list[int],
    is_causal: list[bool] | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    batch, t, h, w, heads, dim = q.shape
    grid = (t, h, w)
    tokens = t * h * w
    hidden = heads * dim
    windows = tuple(min(n, win) for n, win in zip(grid, kernel_size, strict=True))
    causal = is_causal if is_causal is not None else (False,) * 3
    scale = dim**-0.5 if scale is None else scale
    if not _safe_range(q, k, v, windows, scale):
        return eager_na3d(q, k, v, kernel_size, is_causal, scale)
    if prod(windows) == 1:
        return v.clone(memory_format=torch.contiguous_format)

    qkv = [x.view(batch, tokens, hidden) for x in (q, k, v)]
    images = _batch_limit(tokens, tokens, heads, dim, q.element_size())
    if images:
        axes = []
        for n, win, c in zip(grid, windows, causal, strict=True):
            pos = torch.arange(n, dtype=torch.int32, device=q.device)[None, :]
            axes.append(_axis_mask(pos, pos, n, win, c))
        mask = _mask_3d(axes, tokens, tokens)
        if batch <= images:
            return _dense_flash(qkv, heads, mask, scale).view_as(v)
        out = torch.empty_like(v).view(batch, tokens, hidden)
        for i in range(0, batch, images):
            chunk = slice(i, i + images)
            out[chunk] = _dense_flash((x[chunk] for x in qkv), heads, mask, scale)
        return out.view_as(v)

    out = torch.empty_like(v).view(batch, tokens, hidden)
    tile, pad = _tile_plan(grid, windows, causal, heads, dim, q.element_size())
    for group in product(*(_tile_ranges(n, s) for n, s in zip(grid, tile, strict=True))):
        query_box, ranges = zip(*group, strict=True)
        key_box = _halo_shape(grid, query_box, windows, pad)
        nq, nk = prod(query_box), prod(key_box)
        tiles = prod(map(len, ranges))
        limit = _batch_limit(nq, nk, heads, dim, q.element_size())
        query_offsets, key_offsets = _offsets(query_box, h, w), _offsets(key_box, h, w)
        for i in range(0, tiles, limit):
            ids = torch.arange(i, min(i + limit, tiles), dtype=torch.int32, device="cpu")
            query_indices, key_indices, mask = _tile_batch(
                ids,
                ranges,
                grid,
                windows,
                causal,
                query_box,
                key_box,
                query_offsets,
                key_offsets,
                q.device,
            )
            for b in range(batch):
                query_batch = qkv[0][b].index_select(0, query_indices).view(-1, nq, hidden)
                key_batch = qkv[1][b].index_select(0, key_indices).view(-1, nk, hidden)
                value_batch = qkv[2][b].index_select(0, key_indices).view(-1, nk, hidden)
                y = _flash(query_batch, key_batch, value_batch, heads, mask, scale)
                out[b].index_copy_(0, query_indices.long(), y.reshape(-1, hidden))
    return out.view_as(v)
