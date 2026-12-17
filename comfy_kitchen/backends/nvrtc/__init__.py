# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Header-free NVRTC backend registration for comfy-kitchen.

Registers two backends with strict device separation:
  - ``nvrtc_cuda``: CUDA-only NVRTC compiled kernels (available when CUDA and
    both ``libcuda``/``nvcuda.dll`` and ``libnvrtc``/``nvrtc64_*.dll`` load).
  - ``nvrtc_cpu``: CPU-only reference implementations (strictly ``{"cpu"}``
    device constraints; never claims CUDA tensors).
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from comfy_kitchen.constraints import FunctionConstraints
from comfy_kitchen.registry import registry

from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    audit_ptx_text,
    get_nvrtc_module,
    nvrtc_compile_to_ptx,
    parse_max_spill_bytes,
    probe_nvrtc_available,
    resolve_cuda_device_index,
    safe_int,
    static_audit_nvrtc_source,
)

_CUDA_MODULE = SimpleNamespace()
_CUDA_CAPABILITIES: dict[str, FunctionConstraints] = {}

_CPU_MODULE = SimpleNamespace()
_CPU_CAPABILITIES: dict[str, FunctionConstraints] = {}


def _check_cuda_available() -> tuple[bool, str | None]:
    if not torch.cuda.is_available():
        return False, "CUDA is not available"
    return probe_nvrtc_available()


_CUDA_AVAILABLE, _CUDA_UNAVAILABLE_REASON = _check_cuda_available()


def _sync_registry() -> None:
    if _CUDA_AVAILABLE:
        registry.register(
            name="nvrtc_cuda",
            module=_CUDA_MODULE,
            capabilities=dict(_CUDA_CAPABILITIES),
        )
    else:
        registry.mark_unavailable(
            "nvrtc_cuda",
            _CUDA_UNAVAILABLE_REASON or "CUDA/NVRTC unavailable",
        )

    registry.register(
        name="nvrtc_cpu",
        module=_CPU_MODULE,
        capabilities=dict(_CPU_CAPABILITIES),
    )


def register_nvrtc_op(
    name: str,
    *,
    cuda_fn: Callable[..., Any] | None = None,
    cpu_fn: Callable[..., Any] | None = None,
    cuda_constraints: FunctionConstraints | None = None,
    cpu_constraints: FunctionConstraints | None = None,
) -> None:
    """Register an op on ``nvrtc_cuda`` (strictly CUDA) and/or ``nvrtc_cpu`` (strictly CPU)."""
    if cpu_constraints is not None and cpu_constraints.default_devices != {"cpu"}:
        raise ValueError(
            f"nvrtc_cpu op {name!r} must restrict default_devices to {{'cpu'}}, "
            f"got {cpu_constraints.default_devices!r}"
        )
    if cuda_constraints is not None and cuda_constraints.default_devices != {"cuda"}:
        raise ValueError(
            f"nvrtc_cuda op {name!r} must restrict default_devices to {{'cuda'}}, "
            f"got {cuda_constraints.default_devices!r}"
        )
    if cuda_fn is not None:
        if cuda_constraints is None:
            raise ValueError(f"nvrtc_cuda op {name!r} requires explicit cuda_constraints")
        setattr(_CUDA_MODULE, name, cuda_fn)
        _CUDA_CAPABILITIES[name] = cuda_constraints
    if cpu_fn is not None:
        if cpu_constraints is None:
            raise ValueError(f"nvrtc_cpu op {name!r} requires explicit cpu_constraints")
        setattr(_CPU_MODULE, name, cpu_fn)
        _CPU_CAPABILITIES[name] = cpu_constraints
    _sync_registry()


_sync_registry()

__all__ = [
    "NvrtcModuleRuntime",
    "assert_same_cuda_device",
    "audit_ptx_text",
    "get_nvrtc_module",
    "nvrtc_compile_to_ptx",
    "parse_max_spill_bytes",
    "probe_nvrtc_available",
    "register_nvrtc_op",
    "resolve_cuda_device_index",
    "safe_int",
    "static_audit_nvrtc_source",
]

# Auto-register NVRTC kernel modules (dynamic discovery prevents cross-PR merge conflicts).
import importlib as _importlib  # noqa: E402
import pkgutil as _pkgutil  # noqa: E402

for _mod_info in sorted(_pkgutil.iter_modules(__path__), key=lambda m: m.name):
    if _mod_info.name.endswith("_kernels"):
        _importlib.import_module(f".{_mod_info.name}", __name__)

from .screened_lm_head_kernels import (  # noqa: E402
    ScreenedLMHead,
    draft_lm_head_argmax,
    prepare_screened_lm_head,
    screened_lm_head_argmax,
    screened_lm_head_pass1,
    screened_lm_head_refine,
)

__all__ += [
    "ScreenedLMHead",
    "draft_lm_head_argmax",
    "prepare_screened_lm_head",
    "screened_lm_head_argmax",
    "screened_lm_head_pass1",
    "screened_lm_head_refine",
]
