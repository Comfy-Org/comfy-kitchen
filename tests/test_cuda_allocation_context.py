import contextlib

import pytest
import torch

from comfy_kitchen.allocation import set_allocation_context
from comfy_kitchen.backends import cuda as cuda_backend


class _RecordingContext:
    def __init__(self):
        self.active = False
        self.entries = 0

    def __enter__(self):
        self.active = True
        self.entries += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self.active = False
        return False


def _clear_cuda_cache_entries(device: torch.device, dtype: torch.dtype, n: int) -> None:
    cuda_backend._empty_cuda_tensors.pop((device.type, device.index, dtype), None)
    cuda_backend._ZERO_VECTORS.pop((n, device.type, device.index, dtype), None)


def _devices_to_test() -> list[torch.device]:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda", torch.cuda.current_device()))
    return devices


@pytest.mark.parametrize("device", _devices_to_test())
def test_empty_cuda_tensor_allocates_under_allocation_context(monkeypatch, device):
    """Exercise `_empty_cuda_tensor` (including on CPU) to verify allocation_context wrapping."""
    dtype = torch.float16
    _clear_cuda_cache_entries(device, dtype, 8)
    ctx = _RecordingContext()
    allocated_in_context: list[bool] = []
    orig_empty = torch.empty

    def spied_empty(*args, **kwargs):
        if args and args[0] == 0 and kwargs.get("dtype") == dtype and kwargs.get("device") == device:
            allocated_in_context.append(ctx.active)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", spied_empty)
    set_allocation_context(ctx)
    try:
        first = cuda_backend._empty_cuda_tensor(device, dtype)
        second = cuda_backend._empty_cuda_tensor(device, dtype)
        assert first is second
        assert first.numel() == 0
        assert ctx.entries == 1
        assert allocated_in_context == [True]
    finally:
        set_allocation_context(contextlib.nullcontext())
        _clear_cuda_cache_entries(device, dtype, 8)


@pytest.mark.parametrize("device", _devices_to_test())
def test_zero_vector_allocates_under_allocation_context(monkeypatch, device):
    dtype = torch.float16
    n = 8
    _clear_cuda_cache_entries(device, dtype, n)
    ctx = _RecordingContext()
    allocated_in_context: list[bool] = []
    orig_zeros = torch.zeros

    def spied_zeros(*args, **kwargs):
        if args and args[0] == n and kwargs.get("dtype") == dtype and kwargs.get("device") == device:
            allocated_in_context.append(ctx.active)
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", spied_zeros)
    set_allocation_context(ctx)
    try:
        first = cuda_backend._zero_vector(n, device, dtype)
        second = cuda_backend._zero_vector(n, device, dtype)
        assert first is second
        assert first.shape == (n,)
        assert ctx.entries == 1
        assert allocated_in_context == [True]
    finally:
        set_allocation_context(contextlib.nullcontext())
        _clear_cuda_cache_entries(device, dtype, n)
