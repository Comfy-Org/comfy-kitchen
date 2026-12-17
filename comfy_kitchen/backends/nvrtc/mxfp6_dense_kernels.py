# SPDX-License-Identifier: Apache-2.0
"""Packed group-32 FP6 and row or group-scaled E4M3 projections."""

import ctypes
import math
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


_PACKED_COMMON = r"""
typedef unsigned char byte;
typedef unsigned short bf16;

__device__ __forceinline__ bf16 narrow(float x) {
    unsigned u = __float_as_uint(x);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float widen(bf16 x) {
    return __uint_as_float(unsigned(x) << 16);
}

__device__ __forceinline__ float load(const void *p, int i, int type) {
    if (type == 0) return ((const float*)p)[i];
    bf16 v = ((const bf16*)p)[i];
    if (type == 1) return widen(v);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
}

__device__ __forceinline__ void store(void *p, int i, float v, int type) {
    if (type == 0) ((float*)p)[i] = v;
    else ((bf16*)p)[i] = narrow(v);
}

// Construct a signed power of two and multiply by the integer significand.
// The smallest normal binade and subnormals share the same exponent.
template<int M, int Bias, unsigned Sign>
__device__ __forceinline__ float decode(unsigned bits) {
    unsigned mag = bits & (Sign-1);
    unsigned exp = mag >> M;
    unsigned sig = (mag & ((1u<<M)-1)) | (unsigned(exp != 0) << M);
    unsigned factor = ((max(exp, 1u) + 127 - Bias - M) << 23) | ((bits & Sign) * (0x80000000u/Sign));
    if (Sign == 128 && mag == 127) factor = 0x7fffffff;
    return __uint_as_float(factor) * float(sig);
}

__device__ __forceinline__ float warp_sum(float v, int width=32) {
    unsigned mask = blockDim.x == 8 ? 0xffu : 0xffffffffu;
    for (int i=width/2; i; i>>=1) v += __shfl_down_sync(mask, v, i, width);
    return v;
}

__device__ __forceinline__ float4 unpack_bf16(uint2 v) {
    return make_float4(widen(v.x), widen(v.x>>16), widen(v.y), widen(v.y>>16));
}

// Each lane owns one aligned 16-byte fragment. Reuse each quartet across the batch.
__device__ __forceinline__ void fp8_dot(
    float (&sum)[ROWS], const void *x, const byte *w, float scale,
    int m, int k, int K, int type, const byte *qx, const float *xs) {
    uint4 v = *(const uint4*)w;
    #pragma unroll 1
    for (int j=0; j<4; ++j) {
        unsigned bits = j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
        float a = decode<3,7,128>(bits) * scale;
        float b = decode<3,7,128>(bits>>8) * scale;
        float c = decode<3,7,128>(bits>>16) * scale;
        float d = decode<3,7,128>(bits>>24) * scale;
        #pragma unroll
        for (int i=0; i<ROWS; ++i) if (i<m) {
            int pos = i*K+k+4*j;
            float4 f;
            if (qx) {
                unsigned q = *(const unsigned*)(qx+pos);
                float s = xs[pos/32];
                f = make_float4(decode<3,7,128>(q)*s, decode<3,7,128>(q>>8)*s,
                                decode<3,7,128>(q>>16)*s, decode<3,7,128>(q>>24)*s);
            } else if (type) f = unpack_bf16(((const uint2*)x)[pos/4]);
            else f = ((const float4*)x)[pos/4];
            sum[i] = fmaf(f.w,d,fmaf(f.z,c,fmaf(f.y,b,fmaf(f.x,a,sum[i]))));
        }
    }
}
"""

_DENSE_SRC = r"""
extern "C" __global__ void dense(
    const void *x, const byte *w, const void *sc, void *out,
    int M, int N, int K, int stride, const byte *qx, const float *xs, int type, int width) {
    int shift = width == 8 ? 3 : 5;
    int col = (blockIdx.x * blockDim.x + threadIdx.x) >> shift;
    int lane = threadIdx.x & (width-1);
    int split = blockIdx.y;
    float sum[ROWS] = {};
    PDL_WAIT
#if FP6
    if (col >= N) return;
    // A warp reads up to 24 consecutive words. Each lane gathers its 24-bit
    // quartet from two neighboring words, including at a short final tile.
    for (int base=split*128; base<K; base+=gridDim.y*128) {
        int words = min(128, K-base)*3/16;
        int offset = (col*K+base)/16*3;
        unsigned word = lane < words ? ((const unsigned*)w)[offset+lane] : 0;
        int src = lane*3/4;
        unsigned lo = __shfl_sync(0xffffffff, word, src);
        unsigned hi = __shfl_sync(0xffffffff, word, src+1);
        unsigned bits = __funnelshift_r(lo, hi, lane*24);
        int k = base + lane*4;
        if (k<K) {
            int group = col*stride+k/32;
#if E8M0
            unsigned e = ((const byte*)sc)[group];
            float scale = __uint_as_float(e ? e<<23 : 1u<<22);
#else
            float scale = ((const float*)sc)[group];
#endif
            float a = decode<MANT,BIAS,32>(bits)*scale;
            float b = decode<MANT,BIAS,32>(bits>>6)*scale;
            float c = decode<MANT,BIAS,32>(bits>>12)*scale;
            float d = decode<MANT,BIAS,32>(bits>>18)*scale;
            #pragma unroll
            for (int i=0; i<ROWS; ++i) if (i<M) {
                int pos = (i*K+k)/4;
                float4 f = type ? unpack_bf16(((const uint2*)x)[pos]) : ((const float4*)x)[pos];
                sum[i] = fmaf(f.w,d,fmaf(f.z,c,fmaf(f.y,b,fmaf(f.x,a,sum[i]))));
            }
        }
    }
#else
    if (col<N) {
        for (int k=(split*width+lane)*16; k<K; k+=gridDim.y*width*16) {
            int group = col*stride + (stride == 1 ? 0 : k/32);
            fp8_dot(sum, x, w+col*K+k, ((const float*)sc)[group], M,k,K,type,qx,xs);
        }
    }
#endif
    #pragma unroll
    for (int i=0; i<ROWS; ++i) if (i<M) {
        float dot = warp_sum(sum[i], width);
        if (!lane && col<N) store(out, (split*M+i)*N+col, dot, gridDim.y==1 ? type : 0);
    }
}

extern "C" __global__ void reduce_dense(const float *parts, void *out, int size, int splits, int type) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=size) return;
    float sum = 0;
    for (int s=0; s<splits; ++s) sum += parts[s*size+i];
    store(out,i,sum,type);
}
"""

_HC_SRC = r"""
__device__ __forceinline__ float rounded(float x, int bf16) {
    return bf16 ? widen(narrow(x)) : x;
}

__device__ __forceinline__ unsigned char e4m3(float x) {
    unsigned sign = __float_as_uint(x) >> 24 & 128;
    float a = fminf(fabsf(x), 448.0f);
    int e = max(1, (int)(__float_as_uint(a) >> 23) - 120);
    int sig = __float2int_rn(a * __int_as_float((137-e) << 23));
    return sign | ((e-1)*8 + sig);
}

extern "C" __global__ void hc_epilogue(
    const void *x, const void *parts, const void *inject, const void *norm,
    void *out, void *y, byte *q, float *sc,
    int splits, int M, int C, int D, float eps, int type, int pt, int it, int nt) {
    int row = blockIdx.x, t = threadIdx.x, lane = t & 31;
    __shared__ float sums[8];
    __shared__ float gain;
    if (t == 0) gain = rounded(2.0f / (1.0f + expf(-load(inject,row,it))), type);
    __syncthreads();
    float ss = 0.0f;
    for (int j=t; j<D; j+=256) {
        float a = 0.0f;
        for (int s=0; s<splits; ++s) a += load(parts,(s*M + row/C)*D+j,pt);
        float v = rounded(__fadd_rn(load(x,row*D+j,type), __fmul_rn(a, gain)), type);
        store(out,row*D+j,v,type);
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
        float v = rounded(load(out,pos,type) * sums[0] * (1.0f + load(norm,(row%C)*D+j,nt)), type);
        store(y,pos,v,type);
        float a = fabsf(v);
        for (int i=16; i; i>>=1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, i));
        float scale = a == 0.0f ? 1.0f : a / 448.0f;
        if (!lane) sc[pos/32] = scale;
        q[pos] = e4m3(v / scale);
    }
}
"""


@lru_cache
def _source(mode, e8m0, allow_pdl, rows=1):
    mant, bias, _ = _FP6.get(mode, (3, 7, 448))
    defines = f"#define FP6 {int(mode != 'e4m3')}\n#define MANT {mant}\n#define BIAS {bias}\n#define E8M0 {int(e8m0)}\n"
    wait = 'asm volatile("griddepcontrol.wait;" ::: "memory");' if allow_pdl else ""
    signal = 'asm volatile("griddepcontrol.launch_dependents;" ::: "memory");' if allow_pdl else ""
    src = f"#define ROWS {rows}\n" + _PACKED_COMMON + _DENSE_SRC + (_HC_SRC if mode == "e4m3" else "")
    return defines + src.replace("PDL_WAIT", wait).replace("PDL_SIGNAL", signal)


def _runtime(device, mode, e8m0, allow_pdl=False, rows=1):
    names = ("dense", "reduce_dense") + (("hc_epilogue",) if mode == "e4m3" else ())
    return get_nvrtc_module(
        "packed_dense",
        _source(mode, e8m0, allow_pdl, rows),
        names,
        "packed_dense.cu",
        device,
        allow_pdl=allow_pdl,
    )


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr() if t is not None else 0)


def _aligned(t):
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


def _rows(m):
    if not 1 <= m <= 16:
        raise ValueError("Packed CUDA projections require 1..16 rows")
    return 1 << (m - 1).bit_length()


def _type(t):
    return {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}[t.dtype]


def _dense_cuda(x, weight, scale, mode, *, activations=None, runtime=None):
    _check_dense(x, weight, scale, mode)
    device = assert_same_cuda_device(x, weight, scale)
    k, n = x.shape[-1], weight.shape[0]
    m = x.numel() // k
    rows = _rows(m)
    rt = runtime or _runtime(device, mode, scale.dtype == torch.uint8, rows=rows)
    w, sc = _aligned(weight), scale.contiguous()
    a = _aligned(x.float() if x.dtype == torch.float16 else x) if activations is None else None
    qx, xs = activations if activations is not None else (None, None)
    # Narrow groups keep short projections busy. Split only when the column
    # grid alone cannot supply enough independent blocks.
    fp8 = mode == "e4m3"
    width = 8 if fp8 and (k <= 128 or n <= 8) else 32
    threads = width if n < 512 else 32 if n < 4096 else 128
    columns = threads // width
    blocks = (n + columns - 1) // columns
    tile = width * (16 if fp8 else 4)
    splits = min((k + tile - 1) // tile, (1024 + blocks - 1) // blocks)
    dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
    out = torch.empty((*x.shape[:-1], n), device=device, dtype=dtype)
    partial = torch.empty((splits, m, n), device=device, dtype=torch.float32) if splits > 1 else out
    rt.launch(
        "dense",
        (blocks, splits, 1),
        (threads, 1, 1),
        [
            *map(_ptr, (a, w, sc, partial)),
            *map(ctypes.c_int, (m, n, k, sc.shape[1])),
            _ptr(qx),
            _ptr(xs),
            ctypes.c_int(_type(out)),
            ctypes.c_int(width),
        ],
        pdl_consumer=activations is not None,
    )
    if splits > 1:
        rt.launch(
            "reduce_dense",
            ((m * n + 127) // 128, 1, 1),
            (128, 1, 1),
            [_ptr(partial), _ptr(out), *map(ctypes.c_int, (m * n, splits, _type(out)))],
        )
    return out.half() if x.dtype == torch.float16 else out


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
    inputs = [(t if t.dtype in _FLOAT else t.float()).contiguous() for t in (x, parts, inject, norm)]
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
            *(ctypes.c_int(_type(t)) for t in inputs),
        ],
    )
    return out, y, q, sc


def hc_epilogue_cuda(x, parts, inject, norm, eps=1e-6):
    out, y, q, sc = _epilogue(_runtime(x.device, "e4m3", False), x, parts, inject, norm, eps)
    return out, y, q, sc


def hc_down_cpu(x, parts, inject, norm, weight, scale, eps=1e-6, *, allow_pdl=False):
    out, y, q, sc = hc_epilogue_cpu(x, parts, inject, norm, eps)
    down = fp8_hc_dense_cpu(dequantize_fp8_hc(q, sc).flatten(-2), weight, scale)
    return out, y, down.to(x.dtype)


def hc_down_cuda(x, parts, inject, norm, weight, scale, eps=1e-6, *, allow_pdl=False):
    """Keep the producer and waiting consumer adjacent on the current stream within one block."""
    device = assert_same_cuda_device(x, parts, inject, norm, weight, scale)
    with torch.cuda.device(device):
        # Warm the serialized variant before graph capture, which cannot compile a new module.
        rows = _rows(math.prod(x.shape[:-2]))
        rt = _runtime(device, "e4m3", False, rows=rows)
        if allow_pdl and not torch.cuda.is_current_stream_capturing():
            rt = _runtime(device, "e4m3", False, True, rows)
        w, s = _aligned(weight), scale.contiguous()
        out, y, q, sc = _epilogue(rt, x, parts, inject, norm, eps)
        down = _dense_cuda(y.flatten(-2), w, s, "e4m3", activations=(q, sc), runtime=rt)
        return out, y, down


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
