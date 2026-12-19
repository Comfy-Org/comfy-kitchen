# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apple GPU (MPS) backend.

Kernels are Metal sources compiled at first use with
``torch.mps.compile_shader``, so there is no build step and nothing is imported
or compiled on other platforms.

``window_attention`` needs the per-core neural accelerators of the M5
generation and is registered only there. Elsewhere on MPS the eager
implementation is used, as before.
"""

from __future__ import annotations

import platform
import re

import torch

from comfy_kitchen.constraints import (
    ExactDims,
    FunctionConstraints,
    ParamConstraint,
    ValidationResult,
    window_attention_common_call_rule,
)
from comfy_kitchen.registry import registry

from .na import window_attention

__all__ = ["window_attention"]


def _unavailable_reason() -> str | None:
    """Why the backend cannot register here, or None if it can."""
    if not torch.backends.mps.is_available():
        return "Apple MPS device is not available"
    if not hasattr(torch.mps, "compile_shader") or not hasattr(torch.backends.mps, "get_name"):
        return "PyTorch 2.9 or newer is required"
    macos = tuple(int(x) for x in platform.mac_ver()[0].split(".")[:2])
    if macos < (26, 2):
        return "macOS 26.2 or newer is required for the GPU neural accelerators"
    name = torch.backends.mps.get_name()
    match = re.match(r"Apple M(\d+)", name)
    if match is None or int(match[1]) < 5:
        return f"an M5 or newer GPU is required, found {name}"
    return None


def _window_attention_call_rule(kwargs):
    result = window_attention_common_call_rule(kwargs)
    if not result.success:
        return result
    q = kwargs.get("q")
    if q is not None:
        if q.shape[3] < 8:
            return ValidationResult.fail("q", f"frame width must be at least 8, got {q.shape[3]}")
        if q.shape[5] % 16 or not 16 <= q.shape[5] <= 128:
            return ValidationResult.fail(
                "q", f"head_dim must be a multiple of 16 up to 128, got {q.shape[5]}"
            )
    return result


def _build_constraints() -> dict[str, FunctionConstraints]:
    half_floats = frozenset({torch.float16, torch.bfloat16})
    return {
        "window_attention": FunctionConstraints(
            params={
                name: ParamConstraint(dtypes=half_floats, shape_rules=(ExactDims(6),))
                for name in ("q", "k", "v")
            },
            default_devices=frozenset({"mps"}),
            call_rules=(_window_attention_call_rule,),
        ),
    }


def _register():
    reason = _unavailable_reason()
    if reason is None:
        registry.register(
            name="mps", module=__import__(__name__, fromlist=__all__), capabilities=_build_constraints()
        )
    else:
        registry.mark_unavailable("mps", reason)


_register()
