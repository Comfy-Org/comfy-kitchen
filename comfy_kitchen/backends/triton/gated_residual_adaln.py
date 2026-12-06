# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from comfy_kitchen.constraints import ValidationResult


def gated_residual_adaln_call_rule(kwargs):
    x, update, gate, scale, shift = (
        kwargs[key] for key in ("x", "update", "gate", "scale", "shift")
    )
    if torch.version.cuda is None or torch.cuda.get_device_capability(x.device) < (8, 0):
        return ValidationResult.fail("x", "requires an NVIDIA CUDA device with native BF16")
    if torch.is_autocast_enabled("cuda"):
        return ValidationResult.fail("x", "requires CUDA autocast to be disabled")
    if not torch.finfo(torch.float32).tiny <= kwargs["eps"] <= torch.finfo(torch.float32).max:
        return ValidationResult.fail("eps", "requires a positive normal FP32 epsilon")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, update, gate, scale, shift)):
        return ValidationResult.fail("x", "the Triton path is inference-only")
    if x.shape[1] != 1 or x.shape[-1] != 2048 or not x.numel() or not x.is_contiguous():
        return ValidationResult.fail("x", "requires nonempty contiguous [B, 1, H, W, 2048]")
    if update.device != x.device or update.shape != x.shape or not update.is_contiguous():
        return ValidationResult.fail("update", "requires the same device, shape and layout as x")
    for key, value in (("gate", gate), ("scale", scale), ("shift", shift)):
        if (
            value.device != x.device
            or value.shape[0] not in (1, x.shape[0])
            or value.shape[1:] != (1, 1, 1, 2048)
            or value.stride(-1) != 1
        ):
            return ValidationResult.fail(
                key, "requires same-device [B or 1, 1, 1, 1, 2048] with contiguous channels"
            )
    return ValidationResult.ok()


@triton.jit
def _reduce_pair(mean, m2, other_mean, other_m2, count: tl.constexpr):
    delta = other_mean - mean
    return tl.fma(other_mean, 0.5, mean * 0.5), tl.fma(delta * delta * count, 0.5, m2 + other_m2)


@triton.jit
def _gated_residual_adaln_kernel(
    x,
    update,
    gate,
    scale,
    shift,
    residual,
    output,
    spatial,
    gate_stride,
    scale_stride,
    shift_stride,
    eps,
):
    row = tl.program_id(0)
    batch = (row // spatial).to(tl.int64)
    row_offset = row.to(tl.int64) * 2048
    lane = tl.arange(0, 128)
    mean = tl.full((128,), 0.0, tl.float32)
    m2 = tl.full((128,), 0.0, tl.float32)
    # Match PyTorch's vectorized CUDA LayerNorm statistics at D=2048.
    # https://github.com/pytorch/pytorch/blob/v2.14.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu
    for vector in tl.static_range(4):
        for component in tl.static_range(4):
            col = vector * 512 + lane * 4 + component
            value = tl.load(x + row_offset + col).to(tl.float32)
            change = tl.load(update + row_offset + col).to(tl.float32)
            multiplier = tl.load(gate + batch * gate_stride + col).to(tl.float32)
            value = tl.fma(change, multiplier, value).to(tl.bfloat16).to(tl.float32)
            tl.store(residual + row_offset + col, value.to(tl.bfloat16))
            delta = value - mean
            mean = tl.fma(delta, 1.0 / (1 + vector * 4 + component), mean)
            m2 = tl.fma(delta, value - mean, m2)
    for offset in tl.static_range(4, -1, -1):
        other = lane ^ (1 << offset)
        mean, m2 = _reduce_pair(
            mean,
            m2,
            tl.gather(mean, other, axis=0),
            tl.gather(m2, other, axis=0),
            16 << (4 - offset),
        )
    mean, m2 = _reduce_pair(
        mean, m2, tl.gather(mean, lane ^ 64, axis=0), tl.gather(m2, lane ^ 64, axis=0), 512
    )
    mean, m2 = _reduce_pair(
        mean, m2, tl.gather(mean, lane ^ 32, axis=0), tl.gather(m2, lane ^ 32, axis=0), 1024
    )
    index = tl.full((1,), 0, tl.int32)
    row_mean = tl.sum(tl.gather(mean, index, axis=0), axis=0)
    rstd = tl.rsqrt(tl.sum(tl.gather(m2, index, axis=0), axis=0) * (1.0 / 2048.0) + eps)
    # The epilogue reads the residual with a different lane layout.
    tl.debug_barrier()
    col = tl.arange(0, 2048)
    value = tl.load(residual + row_offset + col).to(tl.float32)
    s = tl.load(scale + batch * scale_stride + col).to(tl.float32)
    b = tl.load(shift + batch * shift_stride + col).to(tl.float32)
    # Preserve the BF16 rounding of LayerNorm, scale addition, and multiplication.
    normalized = ((value - row_mean) * rstd).to(tl.bfloat16).to(tl.float32)
    factor = (1.0 + s).to(tl.bfloat16).to(tl.float32)
    scaled = (normalized * factor).to(tl.bfloat16).to(tl.float32)
    tl.store(output + row_offset + col, (scaled + b).to(tl.bfloat16))


def gated_residual_adaln(x, update, gate, scale, shift, eps):
    residual, output = torch.empty_like(x), torch.empty_like(x)
    gate_stride, scale_stride, shift_stride = (
        t.stride(0) if t.shape[0] > 1 else 0 for t in (gate, scale, shift)
    )
    with torch.cuda.device(x.device):
        _gated_residual_adaln_kernel[(x.numel() // 2048,)](
            x,
            update,
            gate,
            scale,
            shift,
            residual,
            output,
            x.shape[2] * x.shape[3],
            gate_stride,
            scale_stride,
            shift_stride,
            eps,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return residual, output
