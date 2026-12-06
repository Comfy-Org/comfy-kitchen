# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared pieces of the adapter custom ops: dispatch, dtype rules, empty grads."""

import torch
from torch import Tensor

from comfy_kitchen.registry import registry

_CHOICES: dict[tuple, object] = {}


def _signature(kwargs) -> tuple:
    """Include LoHa factor shapes because their ranks can vary independently."""
    signature = []
    for name, value in kwargs.items():
        if isinstance(value, Tensor):
            shape = value.shape if name in {"w1_up", "w1_down", "w2_up", "w2_down"} else value.dim()
            signature.append((name, value.dtype, value.device, shape))
        else:
            signature.append((name, type(value)))
    return tuple(signature)


def dispatch(name: str, **kwargs):
    """Run the registry's backend for one adapter op, cached per argument signature and registry state."""
    key = (name, registry.selection_state(), _signature(kwargs))
    impl = _CHOICES.get(key)
    if impl is None:
        impl = registry.get_implementation(name, kwargs=kwargs)
        _CHOICES[key] = impl
    # Triton launches and tuning events use the current device. Every adapter
    # takes its primary tensor first, including the gradient in backward ops.
    device = next(iter(kwargs.values())).device
    if device.type in {"cuda", "xpu"}:
        api = getattr(torch, device.type)
        if api.current_device() != device.index:
            with api.device(device):
                return impl(**kwargs)
    return impl(**kwargs)


def factor_dtype(*factors: Tensor) -> torch.dtype:
    """The dtype a weight rebuild runs in: the widest of its factors."""
    dtype = factors[0].dtype
    for factor in factors[1:]:
        dtype = torch.promote_types(dtype, factor.dtype)
    return dtype


def bypass_dtype(x: Tensor, base: Tensor | None) -> torch.dtype:
    """A bypass computes in x's dtype and returns base's when one is fused in."""
    return x.dtype if base is None else base.dtype


def add_base(y: Tensor, base: Tensor | None) -> Tensor:
    """base + y in base's dtype, or y without a base."""
    if base is None:
        return y
    return (base + y).to(base.dtype)


def absent(like: Tensor) -> Tensor:
    """The stand-in for an optional gradient the call had no input for."""
    return like.new_empty(0)


def present(t: Tensor) -> Tensor | None:
    """t, or None for an absent() stand-in."""
    return None if t.numel() == 0 else t
