# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Header-free, zero-gcc HIPRTC backend package for AMD RDNA 3 / 3.5 / 4 GPUs.

Provides drop-in API parity with ``comfy_kitchen.backends.nvrtc`` using direct
``ctypes`` bindings to ``libhiprtc.so`` and ``libamdhip64.so``:

- :mod:`.hiprtc_runtime`: Auto-detecting ``gfx1100`` / ``gfx1151`` / ``gfx1201``
  compiler, HSACO cache, AMDHSA ``0 B`` spill verifier, and ``hipGraph`` helper.
- :mod:`.dp4a_dense_hiprtc`: W8A8 ``v_dot4_i32_i8`` dense / ``lm_head`` kernels
  with intra-WG Split-K4, Wave32 ``1r_2w`` DPP, and LDS-staged WMMA 16x16x16 INT8.
- :mod:`.dyn2tier_moe_hiprtc`: Dynamic 2-tier grouped MoE (NVFP4-E2M1 19-op
  ``v_perm_b32`` + L1D ``ih_lut16[8192]`` state-transition LUT) & fused SwiGLU-quant.
- :mod:`.longctx_gqa_hiprtc`: Long-context Split-KV GQA (``d=256``) with Wave32
  ``MT=4/8`` Q-reuse, Butterfly Reduce-Scatter, ``v_dot2_f32_f16`` FP32 P*V,
  FP16 & INT8 KV modes, and extreme-logit stability guards.

When ``torch`` and ``comfy_kitchen`` are installed, ops are also registered into
the ``comfy_kitchen`` registry under ``hiprtc_amd`` and ``hiprtc_cpu``; otherwise
the package runs standalone with NumPy and :class:`DeviceBuffer`.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from .hiprtc_runtime import (
    HIPRTC_PREAMBLE,
    DeviceBuffer,
    HipGraphExec,
    HipKernel,
    HipModule,
    HipRtcRuntime,
    KernelMeta,
    clear_hiprtc_cache,
    detect_amd_arch,
    find_rocm_root,
    get_default_runtime,
    get_hiprtc_module,
    inspect_hsaco_isa,
    parse_hsaco_metadata,
    probe_hiprtc_available,
    read_amd_telemetry,
    verify_zero_scratch,
)

_HIP_MODULE = SimpleNamespace()
_HIP_CAPABILITIES: dict[str, Any] = {}

_CPU_MODULE = SimpleNamespace()
_CPU_CAPABILITIES: dict[str, Any] = {}

try:
    import torch as _torch  # type: ignore[import-not-found]
    from comfy_kitchen.constraints import FunctionConstraints as _FunctionConstraints  # type: ignore[import-not-found]
    from comfy_kitchen.registry import registry as _ck_registry  # type: ignore[import-not-found]

    _HAS_COMFY_KITCHEN = True
except Exception:
    _torch = None
    _FunctionConstraints = None
    _ck_registry = None
    _HAS_COMFY_KITCHEN = False


def _check_hip_available() -> tuple[bool, str | None]:
    return probe_hiprtc_available()


_HIP_AVAILABLE, _HIP_UNAVAILABLE_REASON = _check_hip_available()


def _sync_registry() -> None:
    if not _HAS_COMFY_KITCHEN or _ck_registry is None:
        return
    if _HIP_AVAILABLE:
        _ck_registry.register(
            name="hiprtc_amd",
            module=_HIP_MODULE,
            capabilities=dict(_HIP_CAPABILITIES),
        )
    else:
        _ck_registry.mark_unavailable(
            "hiprtc_amd",
            _HIP_UNAVAILABLE_REASON or "HIP/HIPRTC unavailable",
        )
    _ck_registry.register(
        name="hiprtc_cpu",
        module=_CPU_MODULE,
        capabilities=dict(_CPU_CAPABILITIES),
    )


def register_hiprtc_op(
    name: str,
    *,
    hip_fn: Callable[..., Any] | None = None,
    cpu_fn: Callable[..., Any] | None = None,
    hip_constraints: Any | None = None,
    cpu_constraints: Any | None = None,
) -> None:
    """Register an op on ``hiprtc_amd`` and/or ``hiprtc_cpu`` (no-op if standalone)."""
    if hip_fn is not None:
        setattr(_HIP_MODULE, name, hip_fn)
        if hip_constraints is not None:
            _HIP_CAPABILITIES[name] = hip_constraints
    if cpu_fn is not None:
        setattr(_CPU_MODULE, name, cpu_fn)
        if cpu_constraints is not None:
            _CPU_CAPABILITIES[name] = cpu_constraints
    _sync_registry()


_sync_registry()

from .dp4a_dense_hiprtc import (  # noqa: E402
    quant_act_per_token_i8_cpu,
    quant_act_per_token_i8_hip,
    quantize_weights_per_channel_i8,
    select_dense_kernel,
    w8a8_dp4a_dense_cpu,
    w8a8_dp4a_dense_hip,
    w8a8_wmma_dense_hip,
)
from .dyn2tier_moe_hiprtc import (  # noqa: E402
    build_ih_lut16,
    dyn2tier_moe_grouped_dp4a_cpu,
    dyn2tier_moe_grouped_dp4a_hip,
    fwht128_cpu,
    quant_act_k128_grouped_i8_cpu,
    swiglu_quant_k128_grouped_i8_cpu,
    swiglu_quant_k128_grouped_i8_hip,
)
from .longctx_gqa_hiprtc import (  # noqa: E402
    choose_qsa_gqa_splits,
    qsa_gqa_d256_split_cpu,
    qsa_gqa_d256_split_hip,
)

__all__ = [
    "HIPRTC_PREAMBLE",
    "DeviceBuffer",
    "HipGraphExec",
    "HipKernel",
    "HipModule",
    "HipRtcRuntime",
    "KernelMeta",
    "build_ih_lut16",
    "choose_qsa_gqa_splits",
    "clear_hiprtc_cache",
    "detect_amd_arch",
    "dyn2tier_moe_grouped_dp4a_cpu",
    "dyn2tier_moe_grouped_dp4a_hip",
    "find_rocm_root",
    "fwht128_cpu",
    "get_default_runtime",
    "get_hiprtc_module",
    "inspect_hsaco_isa",
    "parse_hsaco_metadata",
    "probe_hiprtc_available",
    "qsa_gqa_d256_split_cpu",
    "qsa_gqa_d256_split_hip",
    "quant_act_k128_grouped_i8_cpu",
    "quant_act_per_token_i8_cpu",
    "quant_act_per_token_i8_hip",
    "quantize_weights_per_channel_i8",
    "read_amd_telemetry",
    "register_hiprtc_op",
    "select_dense_kernel",
    "swiglu_quant_k128_grouped_i8_cpu",
    "swiglu_quant_k128_grouped_i8_hip",
    "verify_zero_scratch",
    "w8a8_dp4a_dense_cpu",
    "w8a8_dp4a_dense_hip",
    "w8a8_wmma_dense_hip",
]
