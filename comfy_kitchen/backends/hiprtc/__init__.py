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
    get_arch_capabilities,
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
    from comfy_kitchen.constraints import (  # type: ignore[import-not-found]
        FunctionConstraints as _FunctionConstraints,
        ParamConstraint as _ParamConstraint,
    )
    from comfy_kitchen.registry import registry as _ck_registry  # type: ignore[import-not-found]

    _HAS_COMFY_KITCHEN = True
except Exception:
    _torch = None
    _FunctionConstraints = None
    _ParamConstraint = None
    _ck_registry = None
    _HAS_COMFY_KITCHEN = False


def _check_hip_available() -> tuple[bool, str | None]:
    if _HAS_COMFY_KITCHEN and _torch is not None:
        if not getattr(_torch.version, "hip", None):
            return False, "PyTorch is not built with ROCm/HIP"
        if not _torch.cuda.is_available():
            return False, "HIP device is not available"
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


from .dp4a_dense_hiprtc import (  # noqa: E402
    DP4A_WMMA_GFX11_SRC,
    get_dp4a_dense_module,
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


def _register_torch_ops() -> None:
    """Register tensor-facing PyTorch ops into comfy_kitchen's backend registry."""
    if not _HAS_COMFY_KITCHEN or _torch is None or _FunctionConstraints is None or _ParamConstraint is None:
        return

    torch = _torch
    fn_constraints = _FunctionConstraints
    param_constraint = _ParamConstraint

    def _quant_act_torch_cpu(
        x: Any,
        *,
        out_i8x4: Any = None,
        out_sc: Any = None,
    ) -> tuple[Any, Any]:
        if x.ndim != 2 or int(x.shape[1]) % 4 != 0:
            raise ValueError(f"Expected 2D x [M, K] with K % 4 == 0, got {tuple(x.shape)}")
        m, k = int(x.shape[0]), int(x.shape[1])
        xf = x.detach().to(device="cpu", dtype=torch.float32)
        amax = xf.abs().amax(dim=1)
        sc = torch.where(amax > 0.0, amax / 127.0, torch.zeros_like(amax))
        safe = torch.where(amax > 0.0, amax, torch.ones_like(amax))
        q = torch.round(torch.clamp((xf / safe.unsqueeze(1)) * 127.0, -127.0, 127.0))
        q = torch.where((amax > 0.0).unsqueeze(1), q, torch.zeros_like(q)).to(torch.int8).contiguous()
        q_i32 = q.view(torch.int32).reshape(m, k // 4)
        if out_i8x4 is not None:
            if tuple(out_i8x4.shape) != (m, k // 4) or out_i8x4.dtype != torch.int32:
                raise ValueError(
                    f"out_i8x4 must be int32 {(m, k // 4)}, got {tuple(out_i8x4.shape)} {out_i8x4.dtype}"
                )
            out_i8x4.copy_(q_i32)
            q_i32 = out_i8x4
        if out_sc is not None:
            if tuple(out_sc.shape) != (m,) or out_sc.dtype != torch.float32:
                raise ValueError(
                    f"out_sc must be float32 {(m,)}, got {tuple(out_sc.shape)} {out_sc.dtype}"
                )
            out_sc.copy_(sc)
            sc = out_sc
        return q_i32, sc.contiguous()

    def _quant_act_torch_hip(
        x: Any,
        *,
        out_i8x4: Any = None,
        out_sc: Any = None,
    ) -> tuple[Any, Any]:
        if not x.is_cuda:
            raise ValueError("quant_act_per_token_i8 (hiprtc_amd) requires a HIP GPU tensor")
        if x.ndim != 2 or int(x.shape[1]) % 4 != 0:
            raise ValueError(f"Expected 2D x [M, K] with K % 4 == 0, got {tuple(x.shape)}")
        if x.dtype not in (torch.float16, torch.float32):
            raise ValueError(f"Unsupported dtype {x.dtype}; expected float16 or float32")
        m, k = int(x.shape[0]), int(x.shape[1])
        if out_i8x4 is not None and (
            not out_i8x4.is_cuda
            or out_i8x4.device != x.device
            or tuple(out_i8x4.shape) != (m, k // 4)
            or out_i8x4.dtype != torch.int32
            or not out_i8x4.is_contiguous()
        ):
            raise ValueError(
                f"out_i8x4 must be contiguous int32 {(m, k // 4)} on {x.device}, "
                f"got {tuple(out_i8x4.shape)} {out_i8x4.dtype} on {out_i8x4.device}"
            )
        if out_sc is not None and (
            not out_sc.is_cuda
            or out_sc.device != x.device
            or tuple(out_sc.shape) != (m,)
            or out_sc.dtype != torch.float32
            or not out_sc.is_contiguous()
        ):
            raise ValueError(
                f"out_sc must be contiguous float32 {(m,)} on {x.device}, "
                f"got {tuple(out_sc.shape)} {out_sc.dtype} on {out_sc.device}"
            )
        x_c = x.contiguous()
        if out_i8x4 is None:
            out_i8x4 = torch.empty((m, k // 4), device=x_c.device, dtype=torch.int32)
        if out_sc is None:
            out_sc = torch.empty((m,), device=x_c.device, dtype=torch.float32)
        if m == 0 or k == 0:
            return out_i8x4, out_sc
        rt = get_default_runtime(x_c.device.index or 0)
        in_dt = "fp16" if x_c.dtype == torch.float16 else "fp32"
        quant_act_per_token_i8_hip(rt, x_c, out_i8x4, out_sc, m, k, input_dtype=in_dt)
        return out_i8x4, out_sc

    def _dense_torch_cpu(
        x: Any,
        w_i8: Any,
        w_sc: Any,
        bias: Any = None,
        *,
        x_i8x4: Any = None,
        x_sc: Any = None,
        out: Any = None,
        out_dtype: Any = None,
        mode: str = "auto",
        g32: bool = False,
        tile_m: Any = "auto",
    ) -> Any:
        del mode, tile_m
        if g32:
            raise ValueError("g32 mode requires pre-quantized group-32 scales")
        if x_i8x4 is None or x_sc is None:
            x_i8x4, x_sc = _quant_act_torch_cpu(x)
        x_q = x_i8x4.detach().to("cpu").contiguous().view(torch.int8).to(torch.int64)
        w_q = w_i8.detach().to("cpu").contiguous().view(torch.int8).to(torch.int64)
        y = (x_q @ w_q.t()).to(torch.float32) * (
            x_sc.detach().to("cpu", torch.float32).unsqueeze(1)
            * w_sc.detach().to("cpu", torch.float32).unsqueeze(0)
        )
        if bias is not None:
            y = y + bias.detach().to("cpu", torch.float32).unsqueeze(0)
        target_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else x.dtype)
        res = y.to(target_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _dense_torch_hip(
        x: Any,
        w_i8: Any,
        w_sc: Any,
        bias: Any = None,
        *,
        x_i8x4: Any = None,
        x_sc: Any = None,
        out: Any = None,
        out_dtype: Any = None,
        mode: str = "auto",
        g32: bool = False,
        tile_m: Any = "auto",
    ) -> Any:
        del tile_m
        if not x.is_cuda:
            raise ValueError("w8a8_dp4a_dense (hiprtc_amd) requires HIP GPU tensors")
        if w_i8.ndim != 2:
            raise ValueError(f"Expected 2D w_i8, got {tuple(w_i8.shape)}")
        w_c = w_i8.contiguous()
        if w_c.dtype == torch.int8:
            n, k = int(w_c.shape[0]), int(w_c.shape[1])
            if k % 4 != 0:
                raise ValueError(f"K must be a multiple of 4, got K={k}")
            if (w_c.data_ptr() & 15) != 0 or (w_c.storage_offset() & 3) != 0:
                w_c = w_c.clone()
            w_i32 = w_c.view(torch.int32)
        elif w_c.dtype == torch.int32:
            n, k = int(w_c.shape[0]), int(w_c.shape[1]) * 4
            w_i32 = w_c.clone() if (w_c.data_ptr() & 15) != 0 else w_c
        else:
            raise ValueError(f"Expected int8 or int32 w_i8, got {w_c.dtype}")

        if g32:
            if k % 32 != 0:
                raise ValueError(f"g32=True requires K % 32 == 0, got K={k}")
            if x_i8x4 is None or x_sc is None:
                raise ValueError(
                    "g32=True requires prequantized x_i8x4 [M, K//4] int32 and group-32 x_sc [M, K//32] float32; "
                    "unquantized FP16/FP32 activations are not supported in g32 mode"
                )
            if x_i8x4.ndim != 2 or x_i8x4.dtype != torch.int32 or int(x_i8x4.shape[1]) != k // 4:
                raise ValueError(
                    f"g32=True requires int32 x_i8x4 [M, {k // 4}], got {tuple(x_i8x4.shape)} {x_i8x4.dtype}"
                )
            m = int(x_i8x4.shape[0])
            if tuple(x_sc.shape) != (m, k // 32) or x_sc.dtype != torch.float32:
                raise ValueError(
                    f"g32=True requires float32 x_sc {(m, k // 32)}, got {tuple(x_sc.shape)} {x_sc.dtype}"
                )
            x_i8x4 = x_i8x4.contiguous()
            x_sc = x_sc.contiguous()
            if (x_i8x4.data_ptr() & 15) != 0:
                x_i8x4 = x_i8x4.clone()
        elif x_i8x4 is None and x_sc is None:
            if x.ndim != 2 or int(x.shape[1]) != k:
                raise ValueError(f"Expected 2D x [M, {k}], got {tuple(x.shape)}")
            x_i8x4, x_sc = _quant_act_torch_hip(x)
            m = int(x_i8x4.shape[0])
        elif x_i8x4 is not None and x_sc is not None:
            if x_i8x4.ndim != 2 or x_i8x4.dtype != torch.int32 or int(x_i8x4.shape[1]) != k // 4:
                raise ValueError(
                    f"Expected int32 x_i8x4 [M, {k // 4}], got {tuple(x_i8x4.shape)} {x_i8x4.dtype}"
                )
            m = int(x_i8x4.shape[0])
            if tuple(x_sc.shape) != (m,) or x_sc.dtype != torch.float32:
                raise ValueError(
                    f"Expected float32 x_sc {(m,)}, got {tuple(x_sc.shape)} {x_sc.dtype}"
                )
            x_i8x4 = x_i8x4.contiguous()
            x_sc = x_sc.contiguous()
            if (x_i8x4.data_ptr() & 15) != 0:
                x_i8x4 = x_i8x4.clone()
        else:
            raise ValueError("Provide both x_i8x4 and x_sc together, or neither")

        if tuple(w_sc.shape) != (n,):
            raise ValueError(f"Expected w_sc {(n,)}, got {tuple(w_sc.shape)}")
        w_sc_c = w_sc.to(torch.float32).contiguous()
        if bias is not None and tuple(bias.shape) != (n,):
            raise ValueError(f"Expected bias {(n,)}, got {tuple(bias.shape)}")
        bias_c = bias.to(torch.float16).contiguous() if bias is not None else None
        target_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else torch.float16)
        if target_dtype != torch.float16:
            raise ValueError(f"hiprtc_amd w8a8_dp4a_dense emits float16, got {target_dtype}")
        if out is not None:
            if (
                not out.is_cuda
                or out.device != x.device
                or tuple(out.shape) != (m, n)
                or out.dtype != torch.float16
                or not out.is_contiguous()
            ):
                raise ValueError(
                    f"out must be contiguous float16 {(m, n)} on {x.device}, "
                    f"got {tuple(out.shape)} {out.dtype} on {out.device}"
                )
        else:
            out = torch.empty((m, n), device=x.device, dtype=torch.float16)
        if m == 0 or n == 0:
            return out
        rt = get_default_runtime(x.device.index or 0)
        w8a8_dp4a_dense_hip(rt, x_i8x4, x_sc, w_i32, w_sc_c, out, m, n, k, bias=bias_c, mode=mode, g32=g32)
        return out

    def _gqa_torch_cpu(
        q: Any,
        k_cache: Any,
        v_cache: Any,
        *,
        n_splits: int | None = None,
        scale: float | None = None,
        causal: bool = False,
        out: Any = None,
        impl: str = "auto",
    ) -> Any:
        del n_splits, impl
        m, h_q, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        h_kv, ctx, dk = int(k_cache.shape[0]), int(k_cache.shape[1]), int(k_cache.shape[2])
        if d != 256 or dk != 256 or tuple(v_cache.shape) != (h_kv, ctx, 256):
            raise ValueError(f"Expected d=256 and matching K/V shapes; got q={tuple(q.shape)}, k={tuple(k_cache.shape)}")
        if h_kv <= 0 or h_q % h_kv != 0:
            raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
        if m == 0 or ctx == 0:
            if out is not None:
                out.zero_()
                return out
            return torch.zeros((m, h_q, 256), dtype=q.dtype, device=q.device)
        sc = (1.0 / 16.0) if scale is None else float(scale)
        qf = q.detach().to("cpu", torch.float32)
        g = h_q // h_kv
        kf = k_cache.detach().to("cpu", torch.float32).repeat_interleave(g, dim=0)
        vf = v_cache.detach().to("cpu", torch.float32).repeat_interleave(g, dim=0)
        scores = torch.einsum("mhd,hcd->mhc", qf * sc, kf)
        if causal:
            q_pos = torch.arange(m, dtype=torch.long).unsqueeze(1)
            k_pos = torch.arange(ctx, dtype=torch.long).unsqueeze(0)
            scores = scores.masked_fill((k_pos > (ctx - m + q_pos)).unsqueeze(1), float("-inf"))
        probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        res = torch.einsum("mhc,hcd->mhd", probs, vf).to(q.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _gqa_torch_hip(
        q: Any,
        k_cache: Any,
        v_cache: Any,
        *,
        n_splits: int | None = None,
        scale: float | None = None,
        causal: bool = False,
        out: Any = None,
        impl: str = "auto",
    ) -> Any:
        del impl
        if not q.is_cuda:
            raise ValueError("qsa_gqa_d256_split (hiprtc_amd) requires HIP GPU tensors")
        if q.dtype != torch.float16 or k_cache.dtype != torch.float16 or v_cache.dtype != torch.float16:
            raise ValueError("hiprtc_amd qsa_gqa_d256_split requires float16 Q/K/V")
        q_c, k_c, v_c = q.contiguous(), k_cache.contiguous(), v_cache.contiguous()
        m, h_q, d = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
        h_kv, ctx, dk = int(k_c.shape[0]), int(k_c.shape[1]), int(k_c.shape[2])
        if d != 256 or dk != 256 or tuple(v_c.shape) != (h_kv, ctx, 256):
            raise ValueError("Expected d=256 and matching K/V shapes")
        if out is not None:
            if (
                not out.is_cuda
                or out.device != q_c.device
                or tuple(out.shape) != (m, h_q, 256)
                or out.dtype != torch.float16
                or not out.is_contiguous()
            ):
                raise ValueError(
                    f"out must be contiguous float16 {(m, h_q, 256)} on {q_c.device}, "
                    f"got {tuple(out.shape)} {out.dtype} on {out.device}"
                )
        else:
            out = torch.empty((m, h_q, 256), device=q_c.device, dtype=torch.float16)
        if m == 0 or ctx == 0:
            out.zero_()
            return out
        rt = get_default_runtime(q_c.device.index or 0)
        sp = (
            choose_qsa_gqa_splits(m, h_q, ctx, num_wgps=rt.wgp_count, h_kv=h_kv)
            if n_splits is None
            else max(1, int(n_splits))
        )
        part_o = torch.empty((m, h_q, sp, 256), device=q_c.device, dtype=torch.float32)
        part_m = torch.empty((m, h_q, sp), device=q_c.device, dtype=torch.float32)
        part_l = torch.empty((m, h_q, sp), device=q_c.device, dtype=torch.float32)
        qsa_gqa_d256_split_hip(
            rt, q_c, k_c, v_c, out, part_o, part_m, part_l,
            m, h_q, h_kv, ctx, n_splits=sp, scale=scale, causal=causal,
        )
        return out

    def _swiglu_quant_torch_cpu(gate_up: Any, expert_offsets: Any, k_w4: int = 0) -> tuple[Any, Any]:
        if gate_up.ndim != 2 or int(gate_up.shape[1]) % 256 != 0:
            raise ValueError(f"Expected 2D [T, 2*K] with K % 128 == 0, got {tuple(gate_up.shape)}")
        t_rows, k2 = int(gate_up.shape[0]), int(gate_up.shape[1])
        k = k2 // 2
        if t_rows == 0 or k == 0:
            return (
                torch.empty((0, k // 4), dtype=torch.int32, device=gate_up.device),
                torch.empty((0, k // 128), dtype=torch.float32, device=gate_up.device),
            )
        gf, uf = gate_up.detach().to("cpu", torch.float32).chunk(2, dim=-1)
        act = torch.nn.functional.silu(gf) * uf
        w4_end = int(expert_offsets[k_w4].item()) if k_w4 > 0 else 0
        if w4_end < t_rows:
            v = act[w4_end:].reshape(-1, k // 128, 128)
            h = 1
            while h < 128:
                v = v.reshape(-1, 128 // (2 * h), 2, h)
                a, b = v[..., 0, :], v[..., 1, :]
                v = torch.stack([a + b, a - b], dim=-2).reshape(-1, 128)
                h *= 2
            act = act.clone()
            act[w4_end:] = (v * (1.0 / (128.0 ** 0.5))).reshape(t_rows - w4_end, k)
        xg = act.reshape(t_rows, k // 128, 128)
        am = xg.abs().amax(dim=-1)
        sc = torch.where(am > 0.0, am / 127.0, torch.zeros_like(am))
        safe = torch.where(am > 0.0, am, torch.ones_like(am))
        q = torch.round(torch.clamp((xg / safe.unsqueeze(-1)) * 127.0, -127.0, 127.0))
        q = torch.where((am > 0.0).unsqueeze(-1), q, torch.zeros_like(q)).to(torch.int8).contiguous()
        return q.view(torch.int32).reshape(t_rows, k // 4), sc.contiguous()

    def _swiglu_quant_torch_hip(gate_up: Any, expert_offsets: Any, k_w4: int = 0) -> tuple[Any, Any]:
        if not gate_up.is_cuda:
            raise ValueError("swiglu_quant_k128_grouped_i8 (hiprtc_amd) requires HIP GPU tensors")
        if gate_up.ndim != 2 or int(gate_up.shape[1]) % 256 != 0:
            raise ValueError(f"Expected 2D [T, 2*K] with K % 128 == 0, got {tuple(gate_up.shape)}")
        t_rows, k2 = int(gate_up.shape[0]), int(gate_up.shape[1])
        k = k2 // 2
        out_i8x4 = torch.empty((t_rows, k // 4), dtype=torch.int32, device=gate_up.device)
        out_sc = torch.empty((t_rows, k // 128), dtype=torch.float32, device=gate_up.device)
        if t_rows == 0 or k == 0:
            return out_i8x4, out_sc
        gu_c = gate_up.float().contiguous()
        eoff_c = expert_offsets.to(torch.int32).contiguous()
        rt = get_default_runtime(gu_c.device.index or 0)
        swiglu_quant_k128_grouped_i8_hip(rt, gu_c, eoff_c, out_i8x4, out_sc, t_rows, k, k_w4)
        return out_i8x4, out_sc

    register_hiprtc_op(
        "quant_act_per_token_i8",
        hip_fn=_quant_act_torch_hip,
        cpu_fn=_quant_act_torch_cpu,
        hip_constraints=fn_constraints(
            params={"x": param_constraint(dtypes=frozenset({torch.float16, torch.float32}))},
            default_devices={"cuda"},
        ),
        cpu_constraints=fn_constraints(
            params={"x": param_constraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32}))},
            default_devices={"cpu"},
        ),
    )

    register_hiprtc_op(
        "w8a8_dp4a_dense",
        hip_fn=_dense_torch_hip,
        cpu_fn=_dense_torch_cpu,
        hip_constraints=fn_constraints(
            params={
                "x": param_constraint(dtypes=frozenset({torch.float16, torch.float32})),
                "w_i8": param_constraint(dtypes=frozenset({torch.int8, torch.int32})),
                "w_sc": param_constraint(dtypes=frozenset({torch.float32})),
            },
            default_devices={"cuda"},
        ),
        cpu_constraints=fn_constraints(
            params={
                "x": param_constraint(dtypes=frozenset({torch.float16, torch.bfloat16, torch.float32})),
                "w_i8": param_constraint(dtypes=frozenset({torch.int8, torch.int32})),
                "w_sc": param_constraint(dtypes=frozenset({torch.float32})),
            },
            default_devices={"cpu"},
        ),
    )

    register_hiprtc_op(
        "qsa_gqa_d256_split",
        hip_fn=_gqa_torch_hip,
        cpu_fn=_gqa_torch_cpu,
        hip_constraints=fn_constraints(
            params={
                "q": param_constraint(dtypes=frozenset({torch.float16})),
                "k_cache": param_constraint(dtypes=frozenset({torch.float16})),
                "v_cache": param_constraint(dtypes=frozenset({torch.float16})),
            },
            default_devices={"cuda"},
        ),
        cpu_constraints=fn_constraints(
            params={
                "q": param_constraint(dtypes=frozenset({torch.float16, torch.bfloat16})),
                "k_cache": param_constraint(dtypes=frozenset({torch.float16, torch.bfloat16})),
                "v_cache": param_constraint(dtypes=frozenset({torch.float16, torch.bfloat16})),
            },
            default_devices={"cpu"},
        ),
    )

    register_hiprtc_op(
        "swiglu_quant_k128_grouped_i8",
        hip_fn=_swiglu_quant_torch_hip,
        cpu_fn=_swiglu_quant_torch_cpu,
        hip_constraints=fn_constraints(
            params={"gate_up": param_constraint(dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}))},
            default_devices={"cuda"},
        ),
        cpu_constraints=fn_constraints(
            params={"gate_up": param_constraint(dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}))},
            default_devices={"cpu"},
        ),
    )


_sync_registry()
_register_torch_ops()

__all__ = [
    "DP4A_WMMA_GFX11_SRC",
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
    "get_arch_capabilities",
    "get_default_runtime",
    "get_dp4a_dense_module",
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
