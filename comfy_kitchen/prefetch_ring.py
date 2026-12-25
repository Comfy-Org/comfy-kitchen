from __future__ import annotations

import torch


def _cuda():
    # imported lazily: the backend package imports this module
    from .backends import cuda as _cuda_backend

    return _cuda_backend


def _resolve_device_index(device: torch.device | int | None) -> int | None:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    return torch.cuda.current_device() if dev.index is None else dev.index


# `credits` bits: which non-weight consumers credit the ring for the bytes they read
CREDIT_KV = 1      # flash_attention_decode_gqa credits the K/V rows it attends
CREDIT_DELTA = 2   # gated_delta_decode_deferred credits its recurrent state

# region flag: nothing credits the region's bytes (read by a plain torch kernel, say); the issuer
# credits them itself as it passes the region
SELF_CREDIT = 1


def is_available(device: torch.device | int | None = None) -> bool:
    """Also allocates `device`'s ring state: call it before capturing CUDA graphs of
    the consumer kernels (int8 GEMVs take the ring pointer as a launch argument)."""
    cuda = _cuda()
    ext = cuda._C if cuda._EXT_AVAILABLE else None
    if ext is None or not hasattr(ext, "prefetch_ring_available"):
        return False
    device_index = _resolve_device_index(device)
    if device_index is None:
        return False
    return bool(ext.prefetch_ring_available(device_index))


def consumer_state_ptr(device: torch.device | int | None = None) -> int:
    """Return the raw device address of `device`'s PrefetchRingState (or 0 if
    unavailable or not yet initialized). Lock-free and CUDA-graph capture-safe;
    call `is_available(device)` before graph capture so the returned pointer is
    non-zero and baked into captured consumer kernels."""
    cuda = _cuda()
    ext = cuda._C if cuda._EXT_AVAILABLE else None
    if ext is None or not hasattr(ext, "prefetch_ring_consumer_state_ptr"):
        return 0
    device_index = _resolve_device_index(device)
    if device_index is None:
        return 0
    return int(ext.prefetch_ring_consumer_state_ptr(device_index))


def configure(
    regions: torch.Tensor,
    count: int,
    lookahead_bytes: int,
    min_lead_bytes: int = 0,
    chunk_bytes: int = 96 * 1024,
    credits: int = 0,
) -> None:
    """regions: [capacity, 3] uint64 (base, bytes, flags) in read order. Lifecycle calls
    (configure/start/disable/retire) are eager-only and reject CUDA graph capture. Callers
    must retire the ring (or swap immutable descriptor buffers via configure()) before
    mutating descriptor entries. Chunks within min_lead_bytes of the consumed position are
    left to demand instead of requested late. `count == 0` cleanly disables and empties the
    ring without reading descriptors."""
    if not regions.is_cuda:
        raise ValueError("prefetch ring regions must be a CUDA tensor")
    if count < 0:
        raise ValueError("prefetch ring count must be non-negative")
    if count > 0 and (chunk_bytes <= 0 or chunk_bytes % 16 != 0 or chunk_bytes > 96 * 1024):
        raise ValueError("prefetch ring chunk_bytes must be a positive multiple of 16 bytes up to 96 KiB")
    device_index = _resolve_device_index(regions.device)
    if device_index is None:
        raise RuntimeError("CUDA is unavailable for prefetch ring")
    cuda = _cuda()
    stream = torch.cuda.current_stream(device_index).cuda_stream
    cuda._C.prefetch_ring_configure(
        cuda._wrap_for_dlpack(regions),
        count,
        lookahead_bytes,
        min_lead_bytes,
        chunk_bytes,
        credits,
        device_index,
        stream,
    )


def disable(device: torch.device | int | None = None, sync: bool = False) -> None:
    """Disable the ring on `device`, advancing its monotonic generation and retiring any
    in-flight issuer on the consumer stream. Pass `sync=True` to also host-join the side
    stream before returning (required before CPU-side VBAR eviction or tensor free)."""
    cuda = _cuda()
    if not cuda._EXT_AVAILABLE or not hasattr(cuda._C, "prefetch_ring_disable"):
        return
    device_index = _resolve_device_index(device)
    if device_index is None:
        return
    stream = torch.cuda.current_stream(device_index).cuda_stream
    cuda._C.prefetch_ring_disable(device_index, stream, bool(sync))


def retire(device: torch.device | int | None = None, sync: bool = True) -> None:
    """Disable and drain any in-flight side-stream prefetch issuers on `device`.
    Defaults to `sync=True` (host-synchronous side-stream join) so VBAR eviction,
    descriptor reclamation, and destructive weight repacking cannot race in-flight reads."""
    cuda = _cuda()
    if not cuda._EXT_AVAILABLE or not hasattr(cuda._C, "prefetch_ring_retire"):
        return
    device_index = _resolve_device_index(device)
    if device_index is None:
        return
    stream = torch.cuda.current_stream(device_index).cuda_stream
    cuda._C.prefetch_ring_retire(device_index, stream, bool(sync))


def start(device: torch.device | int | None = None) -> None:
    """Launch the issuer for one decode step; it runs alongside the step's kernels on a side stream."""
    device_index = _resolve_device_index(device)
    if device_index is None:
        raise RuntimeError("CUDA is unavailable for prefetch ring")
    stream = torch.cuda.current_stream(device_index).cuda_stream
    _cuda()._C.prefetch_ring_start(device_index, stream)


def prefetch_once(
    regions: torch.Tensor,
    count: int,
    max_bytes: int = 0,
    chunk_bytes: int = 96 * 1024,
    device: torch.device | int | None = None,
) -> None:
    """Launch a finite, event-ordered side-stream L2 prefetch over `regions[:count]`.

    Prefetches `[0, min(total_bytes, max_bytes))` (or all `total_bytes` when `max_bytes == 0`)
    on the ring's side stream ordered after the caller's current CUDA stream, then exits
    cleanly without spinning on consumer credits. Eager-only (rejects CUDA graph capture);
    `retire(device, sync=True)` aborts and drains any in-flight `prefetch_once`.
    """
    if not regions.is_cuda:
        raise ValueError("prefetch_once regions must be a CUDA tensor")
    if count < 0:
        raise ValueError("prefetch_once count must be non-negative")
    if max_bytes < 0:
        raise ValueError("prefetch_once max_bytes must be non-negative")
    if count > 0 and (chunk_bytes <= 0 or chunk_bytes % 16 != 0 or chunk_bytes > 96 * 1024):
        raise ValueError("prefetch_once chunk_bytes must be a positive multiple of 16 bytes up to 96 KiB")
    regions_dev = _resolve_device_index(regions.device)
    if regions_dev is None:
        raise RuntimeError("CUDA is unavailable for prefetch_once")
    device_index = regions_dev if device is None else _resolve_device_index(device)
    if device_index is None:
        raise RuntimeError("CUDA is unavailable for prefetch_once")
    if device_index != regions_dev:
        raise ValueError(
            f"prefetch_once device ({device_index}) does not match regions device ({regions_dev})"
        )
    cuda = _cuda()
    stream = torch.cuda.current_stream(device_index).cuda_stream
    cuda._C.prefetch_ring_once(
        cuda._wrap_for_dlpack(regions),
        count,
        max_bytes,
        chunk_bytes,
        device_index,
        stream,
    )


def counters(device: torch.device | int | None = None, sync: bool = True) -> tuple[int, int, int]:
    """(total, consumed, stalled) of `device`'s ring: the last step's region bytes,
    the bytes credited so far, and the issuer CTAs that gave up waiting for credit since
    configure(). Synchronizes `device` when `sync=True`."""
    cuda = _cuda()
    if not cuda._EXT_AVAILABLE or not hasattr(cuda._C, "prefetch_ring_counters"):
        return (0, 0, 0)
    device_index = _resolve_device_index(device)
    if device_index is None:
        return (0, 0, 0)
    if sync:
        torch.cuda.synchronize(device_index)
    return cuda._C.prefetch_ring_counters(device_index)


def stats(device: torch.device | int | None = None, sync: bool = True) -> dict[str, int]:
    """Full ring state snapshot on `device` for observability and lifecycle verification."""
    empty = {
        "total": 0,
        "consumed": 0,
        "stalled": 0,
        "generation": 0,
        "launches": 0,
        "enabled": 0,
        "count": 0,
        "oneshot_launches": 0,
    }
    cuda = _cuda()
    if not cuda._EXT_AVAILABLE or not hasattr(cuda._C, "prefetch_ring_stats"):
        return dict(empty)
    device_index = _resolve_device_index(device)
    if device_index is None:
        return dict(empty)
    if sync:
        torch.cuda.synchronize(device_index)
    raw = cuda._C.prefetch_ring_stats(device_index)
    if len(raw) >= 8:
        total, consumed, stalled, generation, launches, enabled, count, oneshot_launches = raw[:8]
    else:
        total, consumed, stalled, generation, launches, enabled, count = raw
        oneshot_launches = 0
    return {
        "total": int(total),
        "consumed": int(consumed),
        "stalled": int(stalled),
        "generation": int(generation),
        "launches": int(launches),
        "enabled": int(enabled),
        "count": int(count),
        "oneshot_launches": int(oneshot_launches),
    }
