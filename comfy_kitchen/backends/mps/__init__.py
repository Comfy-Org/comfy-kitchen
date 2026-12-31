# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apple GPU (MPS) backend.

Kernels are Metal sources compiled on first use with ``torch.mps.compile_shader``, so there is no
build step. ``int8_linear`` uses the matrix units of the M5 generation and registers only there;
every other Mac keeps the eager implementation.
"""

from __future__ import annotations

import platform
import re
import sys

import torch

from comfy_kitchen.constraints import (
    ExactDims,
    FunctionConstraints,
    MinDims,
    ParamConstraint,
    ValidationResult,
)
from comfy_kitchen.registry import registry

from .int8 import GROUP_SIZE, MAX_INPUT_WIDTH, int8_linear

__all__ = ["int8_linear"]


def _unavailable_reason() -> str | None:
    if not torch.backends.mps.is_available():
        return "Apple MPS device is not available"
    if tuple(int(n) for n in re.findall(r"\d+", torch.__version__)[:2]) < (2, 15):
        # calls the constraints reject go to eager, which needs aten::_int_mm on MPS
        return f"PyTorch 2.15 or newer is required, found {torch.__version__}"
    macos = platform.mac_ver()[0]
    if tuple(int(n) for n in macos.split(".")[:2]) < (26, 2):
        return f"macOS 26.2 or newer is required, found {macos}"
    gpu = torch.backends.mps.get_name()
    generation = re.match(r"Apple M(\d+)", gpu)
    if generation is None or int(generation[1]) < 5:
        return f"an M5 or newer GPU is required, found {gpu}"
    return None


def _int8_linear_call_rule(kwargs) -> ValidationResult:
    x, weight, scale = kwargs["x"], kwargs["weight"], kwargs["weight_scale"]
    if not kwargs.get("convrot") or kwargs.get("convrot_groupsize") != GROUP_SIZE:
        return ValidationResult.fail("convrot", f"only ConvRot weights with groups of {GROUP_SIZE}")
    if weight.shape[1] % GROUP_SIZE or weight.shape[1] > MAX_INPUT_WIDTH:
        return ValidationResult.fail("weight", f"input width must be a multiple of {GROUP_SIZE} up to {MAX_INPUT_WIDTH}")
    if scale.numel() not in (1, weight.shape[0]):
        return ValidationResult.fail("weight_scale", "must be scalar or per output channel")
    if kwargs.get("input_act") not in (None, "swiglu"):
        return ValidationResult.fail("input_act", "only swiglu is fused")
    if x.shape[-1] != weight.shape[1] * (2 if kwargs.get("input_act") == "swiglu" else 1):
        return ValidationResult.fail("x", "width does not match the weight")
    if x.numel() == 0:
        return ValidationResult.fail("x", "empty input")
    for name in ("bias", "residual"):
        if kwargs.get(name) is not None:
            return ValidationResult.fail(name, "not supported")
    return ValidationResult.ok()


def _register():
    reason = _unavailable_reason()
    if reason is not None:
        registry.mark_unavailable("mps", reason)
        return
    registry.register(
        name="mps",
        module=sys.modules[__name__],
        capabilities={
            "int8_linear": FunctionConstraints(
                params={
                    "x": ParamConstraint(dtypes=frozenset({torch.bfloat16}), shape_rules=(MinDims(2),)),
                    "weight": ParamConstraint(dtypes=frozenset({torch.int8}), shape_rules=(ExactDims(2),)),
                    "out_dtype": ParamConstraint(dtypes=frozenset({torch.bfloat16})),
                },
                default_devices=frozenset({"mps"}),
                call_rules=(_int8_linear_call_rule,),
            ),
        },
    )


_register()
