# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor
from torch.nn import functional

from comfy_kitchen.registry import registry


def adaln(x: Tensor, scale: Tensor, shift: Tensor, eps: float = 1e-6) -> Tensor:
    """Fused AdaLN: layernorm(x, elementwise_affine=False) * (1 + scale) + shift"""
    normalized = functional.layer_norm(x, x.shape[-1:], eps=eps)
    return normalized * (1 + scale) + shift


def gated_residual_adaln(
    x: Tensor, update: Tensor, gate: Tensor, scale: Tensor, shift: Tensor, eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    residual = torch.addcmul(x, gate, update)
    return residual, adaln(residual, scale, shift, eps)


def rms_adaln(x: Tensor, scale: Tensor, shift: Tensor, eps: float = 1e-6) -> Tensor:
    """Fused AdaLN with RMSNorm: rmsnorm(x, elementwise_affine=False) * (1 + scale) + shift"""
    normalized = functional.rms_norm(x, x.shape[-1:], eps=eps)
    return normalized * (1 + scale) + shift


# =============================================================================
# torch.library Custom Op Definitions
# =============================================================================


@torch.library.custom_op("comfy_kitchen::adaln", mutates_args=())
def _op_adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    kwargs = {"x": x, "scale": scale, "shift": shift, "eps": eps}
    impl = registry.get_implementation("adaln", kwargs=kwargs)
    return impl(**kwargs)


@_op_adaln.register_fake
def _op_adaln_fake(x, scale, shift, eps):
    return torch.empty_like(x)


@torch.library.custom_op("comfy_kitchen::rms_adaln", mutates_args=())
def _op_rms_adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    kwargs = {"x": x, "scale": scale, "shift": shift, "eps": eps}
    impl = registry.get_implementation("rms_adaln", kwargs=kwargs)
    return impl(**kwargs)


@_op_rms_adaln.register_fake
def _op_rms_adaln_fake(x, scale, shift, eps):
    return torch.empty_like(x)

