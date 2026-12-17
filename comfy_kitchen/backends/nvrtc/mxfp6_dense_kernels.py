# SPDX-License-Identifier: Apache-2.0
"""Packed group-32 FP6 and row or group-scaled E4M3 projections."""

import ctypes
from functools import lru_cache

import torch
import torch.nn.functional as functional

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import assert_same_cuda_device, get_nvrtc_module

_FP8 = torch.float8_e4m3fn
_FLOAT = frozenset({torch.float32, torch.bfloat16, torch.float16})
# Mantissa bits, exponent bias, largest finite magnitude.
_FP6 = {"e2m3": (3, 1, 7.5), "e3m2": (2, 3, 28.0)}


def pack_fp6(codes):
    """Pack four unsigned six-bit codes into three bytes, least significant code first."""
    a, b, c, d = codes.unflatten(-1, (-1, 4)).unbind(-1)
    return torch.stack((a | b << 6, b >> 2 | c << 4, c >> 4 | d << 2), -1).flatten(-2)


def unpack_fp6(packed):
    a, b, c = packed.unflatten(-1, (-1, 3)).unbind(-1)
    return torch.stack((a & 63, a >> 6 | (b & 15) << 2, b >> 4 | (c & 3) << 4, c >> 2), -1).flatten(
        -2
    )


def _scale_float(scale):
    if scale.dtype == torch.uint8:
        return torch.exp2(scale.float() - 127)
    return scale


def quantize_mxfp6(weight, mode="e2m3", *, scale_dtype=torch.uint8):
    """Return [N,3K/4] bytes and [N,K/32] biased E8M0 bytes or FP32 multipliers."""
    if weight.ndim != 2 or weight.shape[1] % 32 or mode not in _FP6:
        raise ValueError("Expected a group-32 matrix and e2m3 or e3m2")
    mant, bias, limit = _FP6[mode]
    groups = weight.float().unflatten(-1, (-1, 32))
    scale = groups.abs().amax(-1) / limit
    scale = torch.where(scale == 0, 1.0, scale)
    if scale_dtype == torch.uint8:
        scale = (scale.log2().ceil() + 127).clamp(0, 254).byte()
    elif scale_dtype != torch.float32:
        raise ValueError("Expected E8M0 bytes or float32 scales")
    x = (groups.abs() / _scale_float(scale).unsqueeze(-1)).clamp_max(limit)
    # Subnormals and the smallest normal binade share a rounding step.
    exponent = (torch.frexp(x).exponent + bias - 1).clamp_min(1).masked_fill_(x == 0, 1)
    significand = torch.ldexp(x, mant + bias - exponent).round().int()
    codes = (significand + ((exponent - 1) << mant)).byte() | (groups.signbit().byte() << 5)
    return pack_fp6(codes.flatten(1)), scale


def dequantize_mxfp6(packed, scale, mode="e2m3"):
    mant, bias, _ = _FP6[mode]
    q = unpack_fp6(packed)
    exponent = (q & 31) >> mant
    frac = (q & ((1 << mant) - 1)).float() / (1 << mant)
    mag = torch.ldexp(frac + (exponent != 0), exponent.int().clamp_min(1) - bias)
    signed = torch.where(q >= 32, -mag, mag)
    return (signed.unflatten(-1, (-1, 32)) * _scale_float(scale).unsqueeze(-1)).flatten(-2)


def quantize_fp8_hc(weight, *, group_size=32):
    if group_size not in (32, weight.shape[-1]) or weight.shape[-1] % group_size:
        raise ValueError("Expected per-row or group-32 FP8 scaling")
    groups = weight.float().unflatten(-1, (-1, group_size))
    scale = groups.abs().amax(-1) / 448
    scale = torch.where(scale == 0, 1.0, scale)
    return (groups / scale.unsqueeze(-1)).clamp(-448, 448).to(_FP8).flatten(-2), scale


def dequantize_fp8_hc(weight, scale):
    return (weight.float().unflatten(-1, (scale.shape[-1], -1)) * scale.unsqueeze(-1)).flatten(-2)


def _check_dense(x, weight, scale, mode):
    n, k = weight.shape[0], x.shape[-1]
    if x.dtype not in _FLOAT or k == 0 or not n or k % 32:
        raise ValueError("Expected floating point input with positive group-32 width")
    if mode == "e4m3":
        valid = (
            weight.shape == (n, k)
            and weight.dtype == _FP8
            and scale.dtype == torch.float32
            and scale.shape in ((n, 1), (n, k // 32))
        )
    else:
        valid = (
            mode in _FP6
            and weight.shape == (n, k * 3 // 4)
            and weight.dtype == torch.uint8
            and scale.shape == (n, k // 32)
            and scale.dtype in (torch.uint8, torch.float32)
        )
    if not valid:
        raise ValueError(f"Invalid {mode} projection or scale layout")


def mxfp6_dense_cpu(x, weight, scale, mode="e2m3"):
    if mode not in _FP6:
        raise ValueError("Invalid MXFP6 mode")
    _check_dense(x, weight, scale, mode)
    return functional.linear(x.float(), dequantize_mxfp6(weight, scale, mode)).to(x.dtype)


def fp8_hc_dense_cpu(x, weight, scale):
    _check_dense(x, weight, scale, "e4m3")
    return functional.linear(x.float(), dequantize_fp8_hc(weight, scale)).to(x.dtype)


def _check_hc(x, parts, inject, norm):
    # x [..., C, D], attention partials [splits, ..., D], injection logits [..., C].
    if (
        x.ndim < 3
        or x.shape[-1] % 32
        or norm.shape != x.shape[-2:]
        or inject.shape != x.shape[:-1]
        or parts.shape[1:] != (*x.shape[:-2], x.shape[-1])
        or not parts.shape[0]
        or x.dtype not in (torch.float32, torch.bfloat16)
        or not x.numel()
    ):
        raise ValueError("Incompatible attention partials, HC residual, injection or RMSNorm")


def hc_epilogue_cpu(x, parts, inject, norm, eps=1e-6):
    """Reduce in split order, inject into each stream and quantize normalized activations."""
    _check_hc(x, parts, inject, norm)
    attn = parts[0].float()
    for part in parts[1:]:
        attn = attn + part.float()
    gain = (2 * inject.float().sigmoid()).to(x.dtype).float()
    out = (x.float() + gain.unsqueeze(-1) * attn.unsqueeze(-2)).to(x.dtype)
    y = out.float()
    y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * (1 + norm.float())).to(x.dtype)
    return out, y, *quantize_fp8_hc(y)


_DENSE_SRC = r"""
typedef unsigned char byte;

__device__ __forceinline__ float decode(int bits, int m, int bias, int sign) {
    int e = (bits & (sign-1)) >> m;
    int frac = bits & ((1 << m) - 1);
    float factor = __int_as_float(((max(e, 1) - bias - m + 127) << 23));
    float v = factor * (float)(frac + (e ? (1 << m) : 0));
    return (bits & sign) ? -v : v;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int i=16; i; i>>=1) v += __shfl_down_sync(0xffffffff, v, i);
    return v;
}

// A warp owns one output column and reuses each decoded quartet for up to four rows.
extern "C" __global__ void dense(
    const float *x, const byte *w, const void *sc, float *out,
    int M, int N, int K, int stride, const byte *qx, const float *xs) {
    int col = blockIdx.x * 4 + threadIdx.x / 32;
    int first = blockIdx.y * 4;
    int lane = threadIdx.x & 31;
    if (col >= N) return;
    float sum[4] = {};
    PDL_WAIT
    for (int k=lane*4; k<K; k+=128) {
        int group = col * stride + (stride == 1 ? 0 : k / 32);
        float scale;
        if (E8M0) {
            int e = ((const byte*)sc)[group];
            scale = __int_as_float(e == 0 ? (1 << 22) : (e << 23));
        } else scale = ((const float*)sc)[group];
        int idx = col * K + k;
        int word = 0;
        if (FP6) {
            int off = idx / 4 * 3;
            word = w[off] | (w[off+1] << 8) | (w[off+2] << 16);
        }
        #pragma unroll
        for (int j=0; j<4; ++j) {
            float val = FP6 ? decode((word >> (6*j)) & 63, MANT, BIAS, 32) : decode(w[idx+j], 3, 7, 128);
            val *= scale;
            #pragma unroll
            for (int i=0; i<4; ++i) {
                int pos = (first+i)*K+k+j;
                if (first+i < M) {
                    float a = qx ? decode(qx[pos], 3, 7, 128) * xs[pos/32] : x[pos];
                    sum[i] = fmaf(a, val, sum[i]);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0; i<4; ++i) {
        float dot = warp_sum(sum[i]);
        if (!lane && first+i < M) out[(first+i)*N + col] = dot;
    }
}
"""

_HC_SRC = r"""
__device__ __forceinline__ float rounded(float x, int bf16) {
    if (!bf16) return x;
    unsigned u = __float_as_uint(x);
    return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

__device__ __forceinline__ unsigned char e4m3(float x) {
    unsigned sign = __float_as_uint(x) >> 24 & 128;
    float a = fminf(fabsf(x), 448.0f);
    int e = max(1, (int)(__float_as_uint(a) >> 23) - 120);
    int sig = __float2int_rn(a * __int_as_float((137-e) << 23));
    return sign | ((e-1)*8 + sig);
}

extern "C" __global__ void hc_epilogue(
    const float *x, const float *parts, const float *inject, const float *norm,
    float *out, float *y, byte *q, float *sc,
    int splits, int M, int C, int D, float eps, int bf16) {
    int row = blockIdx.x, t = threadIdx.x, lane = t & 31;
    __shared__ float sums[8];
    __shared__ float gain;
    if (t == 0) gain = rounded(2.0f / (1.0f + expf(-inject[row])), bf16);
    __syncthreads();
    float ss = 0.0f;
    for (int j=t; j<D; j+=256) {
        float a = 0.0f;
        for (int s=0; s<splits; ++s) a += parts[(s*M + row/C)*D+j];
        float v = rounded(__fadd_rn(x[row*D+j], __fmul_rn(a, gain)), bf16);
        out[row*D+j] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if (!lane) sums[t/32] = ss;
    __syncthreads();
    if (t < 32) {
        float total = warp_sum(t < 8 ? sums[t] : 0.0f);
        if (!t) sums[0] = __fdiv_rn(1.0f, __fsqrt_rn(total / D + eps));
    }
    __syncthreads();
    PDL_SIGNAL
    for (int j=t; j<D; j+=256) {
        int pos = row*D+j;
        float v = rounded(out[pos] * sums[0] * (1.0f + norm[(row%C)*D+j]), bf16);
        y[pos] = v;
        float a = fabsf(v);
        for (int i=16; i; i>>=1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
        float scale = a == 0.0f ? 1.0f : a / 448.0f;
        if (!lane) sc[pos/32] = scale;
        q[pos] = e4m3(v / scale);
    }
}
"""


@lru_cache
def _source(mode, e8m0, allow_pdl):
    mant, bias, _ = _FP6.get(mode, (3, 7, 448))
    defines = f"#define FP6 {int(mode != 'e4m3')}\n#define MANT {mant}\n#define BIAS {bias}\n#define E8M0 {int(e8m0)}\n"
    wait = 'asm volatile("griddepcontrol.wait;" ::: "memory");' if allow_pdl else ""
    signal = 'asm volatile("griddepcontrol.launch_dependents;" ::: "memory");' if allow_pdl else ""
    src = _DENSE_SRC + (_HC_SRC if mode == "e4m3" else "")
    return defines + src.replace("PDL_WAIT", wait).replace("PDL_SIGNAL", signal)


def _runtime(device, mode, e8m0, allow_pdl=False):
    names = ("dense", "hc_epilogue") if mode == "e4m3" else ("dense",)
    return get_nvrtc_module(
        "packed_dense",
        _source(mode, e8m0, allow_pdl),
        names,
        "packed_dense.cu",
        device,
        allow_pdl=allow_pdl,
    )


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr() if t is not None else 0)


def _dense_cuda(x, weight, scale, mode, *, activations=None, runtime=None):
    _check_dense(x, weight, scale, mode)
    device = assert_same_cuda_device(x, weight, scale)
    k, n = x.shape[-1], weight.shape[0]
    m = x.numel() // k
    if not 1 <= m <= 16:
        raise ValueError("Packed CUDA projections require 1..16 rows")
    rt = runtime or _runtime(device, mode, scale.dtype == torch.uint8)
    w, sc = weight.contiguous(), scale.contiguous()
    a = x.float().contiguous() if activations is None else None
    qx, xs = activations if activations is not None else (None, None)
    out = torch.empty((*x.shape[:-1], n), device=device, dtype=torch.float32)
    rt.launch(
        "dense",
        ((n + 3) // 4, (m + 3) // 4, 1),
        (128, 1, 1),
        [
            _ptr(a),
            _ptr(w),
            _ptr(sc),
            _ptr(out),
            *map(ctypes.c_int, (m, n, k, sc.shape[1])),
            _ptr(qx),
            _ptr(xs),
        ],
        pdl_consumer=activations is not None,
    )
    return out.to(x.dtype)


def mxfp6_dense_cuda(x, weight, scale, mode="e2m3"):
    if mode not in _FP6:
        raise ValueError("Invalid MXFP6 mode")
    return _dense_cuda(x, weight, scale, mode)


def fp8_hc_dense_cuda(x, weight, scale):
    return _dense_cuda(x, weight, scale, "e4m3")


def _epilogue(rt, x, parts, inject, norm, eps):
    _check_hc(x, parts, inject, norm)
    device = assert_same_cuda_device(x, parts, inject, norm)
    c, d = x.shape[-2:]
    m = x.numel() // (c * d)
    inputs = [t.float().contiguous() for t in (x, parts, inject, norm)]
    out, y = torch.empty_like(inputs[0]), torch.empty_like(inputs[0])
    q = torch.empty_like(y, dtype=_FP8)
    sc = torch.empty((*x.shape[:-1], d // 32), device=device, dtype=torch.float32)
    rt.launch(
        "hc_epilogue",
        (m * c, 1, 1),
        (256, 1, 1),
        [
            *map(_ptr, (*inputs, out, y, q, sc)),
            *map(ctypes.c_int, (parts.shape[0], m, c, d)),
            ctypes.c_float(eps),
            ctypes.c_int(x.dtype == torch.bfloat16),
        ],
    )
    return out, y, q, sc


def hc_epilogue_cuda(x, parts, inject, norm, eps=1e-6):
    out, y, q, sc = _epilogue(_runtime(x.device, "e4m3", False), x, parts, inject, norm, eps)
    return out.to(x.dtype), y.to(x.dtype), q, sc


def hc_down_cpu(x, parts, inject, norm, weight, scale, eps=1e-6, *, allow_pdl=False):
    out, y, q, sc = hc_epilogue_cpu(x, parts, inject, norm, eps)
    down = fp8_hc_dense_cpu(dequantize_fp8_hc(q, sc).flatten(-2), weight, scale)
    return out, y, down.to(x.dtype)


def hc_down_cuda(x, parts, inject, norm, weight, scale, eps=1e-6, *, allow_pdl=False):
    """Keep the producer and waiting consumer adjacent on the current stream within one block."""
    device = assert_same_cuda_device(x, parts, inject, norm, weight, scale)
    with torch.cuda.device(device):
        # Warm the serialized variant before graph capture, which cannot compile a new module.
        rt = _runtime(device, "e4m3", False)
        if allow_pdl and not torch.cuda.is_current_stream_capturing():
            rt = _runtime(device, "e4m3", False, True)
        w, s = weight.contiguous(), scale.contiguous()
        out, y, q, sc = _epilogue(rt, x, parts, inject, norm, eps)
        down = _dense_cuda(y.flatten(-2), w, s, "e4m3", activations=(q, sc), runtime=rt)
        return out.to(x.dtype), y.to(x.dtype), down.to(x.dtype)


for _name, _cpu, _cuda, _args in (
    ("mxfp6_dense", mxfp6_dense_cpu, mxfp6_dense_cuda, ("weight", "scale")),
    ("fp8_hc_dense", fp8_hc_dense_cpu, fp8_hc_dense_cuda, ("weight", "scale")),
    ("hc_epilogue", hc_epilogue_cpu, hc_epilogue_cuda, ("parts", "inject", "norm")),
    ("fp8_hc_down", hc_down_cpu, hc_down_cuda, ("parts", "inject", "norm", "weight", "scale")),
):
    _params = {"x": ParamConstraint(dtypes=_FLOAT), **{key: ParamConstraint() for key in _args}}
    register_nvrtc_op(
        _name,
        cpu_fn=_cpu,
        cuda_fn=_cuda,
        cpu_constraints=FunctionConstraints(params=_params, default_devices={"cpu"}),
        cuda_constraints=FunctionConstraints(params=_params, default_devices={"cuda"}),
    )
