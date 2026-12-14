# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-gcc, header-free Python ``ctypes`` -> ``libhiprtc.so`` + ``libamdhip64.so`` runtime.

Supports AMD RDNA 3 / 3.5 / 4 GPUs (auto-detecting ``gfx1100``, ``gfx1151``,
``gfx1201``, and other AMDGPU targets) without requiring system C/C++ headers
or a host ``gcc``/``hipcc`` toolchain:

- In-process HIP source compilation via ``libhiprtc.so`` (``--offload-arch=<arch> -O3``)
- Mixed Wave32 (``-mno-wavefrontsize64``) and Wave64 (``-mwavefrontsize64``)
  modules coexisting inside the same ``hipGraph``
- Content-addressed in-memory & optional disk HSACO caching
- AMDHSA metadata parser & ``0 B`` scratch/VGPR/SGPR spill verification via
  ``llvm-readobj --notes`` (plus optional ISA audit via ``llvm-objdump``)
- ``hipStreamBeginCapture`` -> ``hipGraphInstantiate`` -> ``hipGraphLaunch``
- Hardware ``hipEventElapsedTime`` benchmarking and Linux DRM sysfs telemetry
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Callable, Sequence

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]
import contextlib

# Supported RDNA architectures with known WGP / cache topologies.
KNOWN_RDNA_SPECS: dict[str, dict[str, Any]] = {
    "gfx1100": {"family": "RDNA3", "wave_default": 64, "wmma_w32": True},
    "gfx1101": {"family": "RDNA3", "wave_default": 64, "wmma_w32": True},
    "gfx1102": {"family": "RDNA3", "wave_default": 64, "wmma_w32": True},
    "gfx1150": {"family": "RDNA3.5", "wave_default": 64, "wmma_w32": True},
    "gfx1151": {"family": "RDNA3.5", "wave_default": 64, "wmma_w32": True},
    "gfx1200": {"family": "RDNA4", "wave_default": 32, "wmma_w32": True},
    "gfx1201": {"family": "RDNA4", "wave_default": 32, "wmma_w32": True},
}

# Self-contained header-free HIP preamble (ZERO system or glibc headers needed).
HIPRTC_PREAMBLE = r"""
typedef unsigned char       u8;
typedef signed char         i8;
typedef unsigned short      u16;
typedef short               i16;
typedef unsigned int        u32;
typedef int                 i32;
typedef unsigned long long  u64;
typedef long long           i64;
typedef _Float16            f16;

struct __attribute__((aligned(8)))  u32x2 { u32 x, y; };
struct __attribute__((aligned(16))) u32x4 { u32 x, y, z, w; };
struct __attribute__((aligned(8)))  f32x2 { float x, y; };
struct __attribute__((aligned(16))) f32x4 { float x, y, z, w; };

typedef i32 i32x4 __attribute__((ext_vector_type(4)));
typedef i32 i32x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x2 __attribute__((ext_vector_type(2)));
typedef f16 f16x4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ float bits_to_f32(u32 u) {
    union { u32 i; float f; } v; v.i = u; return v.f;
}
static __device__ __forceinline__ u32 f32_to_bits(float f) {
    union { u32 i; float f; } v; v.f = f; return v.i;
}
static __device__ __forceinline__ i32 f32_to_i32_bits(float f) {
    union { i32 i; float f; } v; v.f = f; return v.i;
}
static __device__ __forceinline__ float i32_bits_to_f32(i32 i) {
    union { i32 i; float f; } v; v.i = i; return v.f;
}
static __device__ __forceinline__ f16 u16_to_f16(u16 h) {
    union { u16 u; f16 f; } v; v.u = h; return v.f;
}
static __device__ __forceinline__ u16 f16_to_u16(f16 f) {
    union { u16 u; f16 f; } v; v.f = f; return v.u;
}
static __device__ __forceinline__ f16x2 u32_to_f16x2(u32 u) {
    union { u32 i; f16x2 h; } v; v.i = u; return v.h;
}
static __device__ __forceinline__ u32 f16x2_to_u32(f16x2 h) {
    union { u32 i; f16x2 h; } v; v.h = h; return v.i;
}
static __device__ __forceinline__ float f16_bits_to_f32(u16 h) {
    return (float)u16_to_f16(h);
}
static __device__ __forceinline__ u16 f32_to_f16_bits(float f) {
    return f16_to_u16((f16)f);
}
static __device__ __forceinline__ float bf16_to_f32(u32 h16) {
    return bits_to_f32(h16 << 16u);
}
static __device__ __forceinline__ f32x4 unpack_f16x4_u2(u32x2 u) {
    f16x2 a = u32_to_f16x2(u.x);
    f16x2 b = u32_to_f16x2(u.y);
    f32x4 r;
    r.x = (float)a[0]; r.y = (float)a[1];
    r.z = (float)b[0]; r.w = (float)b[1];
    return r;
}
static __device__ __forceinline__ u32x2 pack_f16x4_u2(f32x4 f) {
    f16x2 a = {(f16)f.x, (f16)f.y};
    f16x2 b = {(f16)f.z, (f16)f.w};
    u32x2 r;
    r.x = f16x2_to_u32(a);
    r.y = f16x2_to_u32(b);
    return r;
}
static __device__ __forceinline__ i32 dot4_i8(u32 a, u32 b, i32 acc) {
#if defined(CK_HAS_SUDOT4) && CK_HAS_SUDOT4
    return __builtin_amdgcn_sudot4(true, (i32)a, true, (i32)b, acc, false);
#elif defined(CK_HAS_SDOT4) && CK_HAS_SDOT4
    return __builtin_amdgcn_sdot4((i32)a, (i32)b, acc, false);
#else
    i32 a0 = ((i32)(a << 24u)) >> 24;
    i32 b0 = ((i32)(b << 24u)) >> 24;
    i32 a1 = ((i32)(a << 16u)) >> 24;
    i32 b1 = ((i32)(b << 16u)) >> 24;
    i32 a2 = ((i32)(a <<  8u)) >> 24;
    i32 b2 = ((i32)(b <<  8u)) >> 24;
    i32 a3 = ((i32)a) >> 24;
    i32 b3 = ((i32)b) >> 24;
    return acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}
static __device__ __forceinline__ float dot4_f16(u32x2 q, u32x2 k) {
    return __builtin_amdgcn_fdot2(
        u32_to_f16x2(q.y), u32_to_f16x2(k.y),
        __builtin_amdgcn_fdot2(u32_to_f16x2(q.x), u32_to_f16x2(k.x), 0.0f, false),
        false
    );
}
static __device__ __forceinline__ float dot8_f16(u32x4 q, u32x4 k) {
    float a = __builtin_amdgcn_fdot2(u32_to_f16x2(q.x), u32_to_f16x2(k.x), 0.0f, false);
    a = __builtin_amdgcn_fdot2(u32_to_f16x2(q.y), u32_to_f16x2(k.y), a, false);
    a = __builtin_amdgcn_fdot2(u32_to_f16x2(q.z), u32_to_f16x2(k.z), a, false);
    return __builtin_amdgcn_fdot2(u32_to_f16x2(q.w), u32_to_f16x2(k.w), a, false);
}
static __device__ __forceinline__ u32x2 unpack_i8x4_to_u2f16(u32 u) {
    u32 ux = u ^ 0x80808080u;
    u32 r01 = __builtin_amdgcn_perm(0x00006464u, ux, 0x04010400u);
    u32 r23 = __builtin_amdgcn_perm(0x00006464u, ux, 0x04030402u);
    const f16x2 bias = {(f16)1152.0f, (f16)1152.0f};
    f16x2 h01 = u32_to_f16x2(r01) - bias;
    f16x2 h23 = u32_to_f16x2(r23) - bias;
    u32x2 out;
    out.x = f16x2_to_u32(h01);
    out.y = f16x2_to_u32(h23);
    return out;
}
static __device__ __forceinline__ u32x4 unpack_i8x8_to_u4f16(u32x2 u) {
    u32x2 a = unpack_i8x4_to_u2f16(u.x);
    u32x2 b = unpack_i8x4_to_u2f16(u.y);
    u32x4 out;
    out.x = a.x; out.y = a.y; out.z = b.x; out.w = b.y;
    return out;
}
static __device__ __forceinline__ float dot4f(f32x4 a, f32x4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}
static __device__ __forceinline__ f32x4 fma4(float p, f32x4 v, f32x4 o) {
    f32x4 r;
    r.x = fmaf(p, v.x, o.x); r.y = fmaf(p, v.y, o.y);
    r.z = fmaf(p, v.z, o.z); r.w = fmaf(p, v.w, o.w);
    return r;
}
static __device__ __forceinline__ f32x4 mul4(float a, f32x4 o) {
    f32x4 r;
    r.x = a * o.x; r.y = a * o.y; r.z = a * o.z; r.w = a * o.w;
    return r;
}
static __device__ __forceinline__ f32x4 add4(f32x4 a, f32x4 b) {
    f32x4 r;
    r.x = a.x + b.x; r.y = a.y + b.y; r.z = a.z + b.z; r.w = a.w + b.w;
    return r;
}
static __device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}
static __device__ __forceinline__ i32 q_i8(float v) {
    float c = fminf(fmaxf(v, -127.0f), 127.0f);
    return ((i32)rintf(c)) & 0xFF;
}
static __device__ __forceinline__ u32 pack4_i8(f32x4 v, float inv) {
    return (u32)q_i8(v.x * inv)
         | ((u32)q_i8(v.y * inv) << 8u)
         | ((u32)q_i8(v.z * inv) << 16u)
         | ((u32)q_i8(v.w * inv) << 24u);
}
template <int DPP_CTRL>
static __device__ __forceinline__ float dpp_f32(float v) {
    return i32_bits_to_f32(__builtin_amdgcn_mov_dpp(f32_to_i32_bits(v), DPP_CTRL, 0xf, 0xf, true));
}
static __device__ __forceinline__ float readlane_f32(float v, int lane) {
    return i32_bits_to_f32(__builtin_amdgcn_readlane(f32_to_i32_bits(v), lane));
}
static __device__ __forceinline__ i32 w32_sum_dpp_i32(i32 v) {
    v += __builtin_amdgcn_mov_dpp(v, 0x0b1, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x04e, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x114, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x118, 0xf, 0xf, true);
    return __builtin_amdgcn_readlane(v, 15) + __builtin_amdgcn_readlane(v, 31);
}
static __device__ __forceinline__ float w32_sum_dpp_f32(float v) {
    v += dpp_f32<0x0b1>(v);
    v += dpp_f32<0x04e>(v);
    v += dpp_f32<0x114>(v);
    v += dpp_f32<0x118>(v);
    return readlane_f32(v, 15) + readlane_f32(v, 31);
}
static __device__ __forceinline__ float w32_max_dpp_f32(float v) {
    v = fmaxf(v, dpp_f32<0x0b1>(v));
    v = fmaxf(v, dpp_f32<0x04e>(v));
    v = fmaxf(v, dpp_f32<0x114>(v));
    v = fmaxf(v, dpp_f32<0x118>(v));
    return fmaxf(readlane_f32(v, 15), readlane_f32(v, 31));
}
static __device__ __forceinline__ i32 w64_sum_dpp_i32(i32 v) {
    v += __builtin_amdgcn_mov_dpp(v, 0x0b1, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x04e, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x114, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x118, 0xf, 0xf, true);
    return (__builtin_amdgcn_readlane(v, 15) + __builtin_amdgcn_readlane(v, 31))
         + (__builtin_amdgcn_readlane(v, 47) + __builtin_amdgcn_readlane(v, 63));
}
static __device__ __forceinline__ float w64_sum_dpp_f32(float v) {
    v += dpp_f32<0x0b1>(v);
    v += dpp_f32<0x04e>(v);
    v += dpp_f32<0x114>(v);
    v += dpp_f32<0x118>(v);
    return (readlane_f32(v, 15) + readlane_f32(v, 31))
         + (readlane_f32(v, 47) + readlane_f32(v, 63));
}
static __device__ __forceinline__ float sub16_sum_dpp_f32(float v) {
    v += dpp_f32<0x0b1>(v);
    v += dpp_f32<0x04e>(v);
    v += dpp_f32<0x114>(v);
    v += dpp_f32<0x118>(v);
    return v;
}
static __device__ __forceinline__ float w64_max_dpp_f32(float v) {
    v = fmaxf(v, dpp_f32<0x0b1>(v));
    v = fmaxf(v, dpp_f32<0x04e>(v));
    v = fmaxf(v, dpp_f32<0x114>(v));
    v = fmaxf(v, dpp_f32<0x118>(v));
    return fmaxf(fmaxf(readlane_f32(v, 15), readlane_f32(v, 31)),
                 fmaxf(readlane_f32(v, 47), readlane_f32(v, 63)));
}
"""


def find_rocm_root() -> Path:
    """Locate the ROCm installation root directory."""
    for env_key in ("ROCM_PATH", "ROCM_HOME", "HIP_PATH"):
        env = os.environ.get(env_key)
        if env and Path(env).exists():
            return Path(env)
    for cand in (
        Path("/opt/rocm"),
        Path("/usr"),
    ):
        if (cand / "lib" / "libhiprtc.so").exists() or list(cand.glob("lib*/libhiprtc.so*")):
            return cand
    if Path("/opt/rocm").exists():
        return Path("/opt/rocm")
    raise FileNotFoundError("Could not locate ROCm root directory (set ROCM_PATH)")


def find_lib(root: Path, name: str) -> str:
    """Find a shared library under ``root``."""
    for sub in ("lib", "lib64", "lib/rocm_sysdeps/lib"):
        p = root / sub / name
        if p.exists():
            return str(p)
        matches = sorted(glob.glob(str(root / sub / f"{name}.*")))
        if matches:
            return matches[0]
    if root != Path("/usr"):
        matches = sorted(root.rglob(f"{name}*"))
        for m in matches:
            if m.is_file() or m.is_symlink():
                return str(m)
    raise FileNotFoundError(f"Could not find {name} under {root}")


def find_llvm_tool(root: Path, tool: str) -> str | None:
    """Locate an LLVM binary tool (e.g. ``llvm-readobj`` or ``llvm-objdump``)."""
    for rel in (
        f"lib/llvm/bin/{tool}",
        f"llvm/bin/{tool}",
        f"bin/{tool}",
    ):
        p = root / rel
        if p.exists():
            return str(p)
    if root != Path("/usr"):
        for m in root.rglob(tool):
            if m.is_file():
                return str(m)
    return None


def get_arch_capabilities(arch: str) -> dict[str, Any]:
    """Return hardware wave-size and intrinsic capabilities for an AMDGPU target arch."""
    norm = _normalize_gcn_arch(arch).lower()
    is_rdna3 = norm.startswith("gfx11")
    is_rdna4 = norm.startswith("gfx12")
    is_rdna2 = norm.startswith("gfx10")
    is_cdna = norm.startswith("gfx9")
    supports_wave32 = is_rdna2 or is_rdna3 or is_rdna4
    supports_sudot4 = is_rdna3 or is_rdna4
    supports_sdot4 = (not supports_sudot4) and (
        norm.startswith(("gfx906", "gfx908", "gfx90a", "gfx94", "gfx95", "gfx103"))
    )
    supports_wmma_gfx11 = is_rdna3
    return {
        "arch": norm,
        "supports_wave32": supports_wave32,
        "native_wave": 32 if supports_wave32 else 64,
        "supports_sudot4": supports_sudot4,
        "supports_sdot4": supports_sdot4,
        "supports_wmma_gfx11": supports_wmma_gfx11,
        "is_cdna": is_cdna,
    }


def _resolve_torch_tensor_stream(args: Sequence[Any]) -> ctypes.c_void_p | None:
    """If ``args`` contains PyTorch GPU tensors, return the tensor device's current PyTorch stream."""
    dev = None
    for a in args:
        if hasattr(a, "is_cuda") and bool(a.is_cuda) and hasattr(a, "device"):
            if dev is None:
                dev = a.device
            elif a.device != dev:
                raise ValueError(f"All PyTorch GPU tensors in a HIP launch must share one device, got {dev} and {a.device}")
    if dev is None:
        return None
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    except Exception:
        return None
    return None


def _normalize_gcn_arch(raw: str) -> str:
    """Normalize AMDGPU target string (e.g. ``gfx1100:sramecc-:xnack-`` -> ``gfx1100``)."""
    s = raw.strip().split(":")[0].strip()
    m = re.search(r"(gfx[0-9a-fA-F]+)", s)
    return m.group(1).lower() if m else s.lower()


def detect_amd_arch(hip_lib: ctypes.CDLL | None = None, device_id: int = 0) -> str:
    """Auto-detect the active AMD GPU architecture (e.g. ``gfx1100``, ``gfx1151``, ``gfx1201``)."""
    env_arch = os.environ.get("HIPRTC_ARCH") or os.environ.get("PYTORCH_ROCM_ARCH")
    if env_arch:
        return _normalize_gcn_arch(env_arch.split(";")[0])

    # 1. Try hipDeviceGetAttribute / hipGetDeviceProperties raw struct scan for "gfx..."
    if hip_lib is not None:
        try:
            prop_buf = ctypes.create_string_buffer(4096)
            fn = getattr(hip_lib, "hipGetDevicePropertiesR0600", None) or getattr(
                hip_lib, "hipGetDeviceProperties", None
            )
            if fn is not None:
                fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
                fn.restype = ctypes.c_int
                if fn(prop_buf, device_id) == 0:
                    matches = re.findall(rb"gfx[0-9a-fA-F]{3,4}(?::[^\x00]*)?", prop_buf.raw)
                    if matches:
                        return _normalize_gcn_arch(matches[0].decode("ascii", errors="ignore"))
        except Exception:
            pass

    # 2. Fallback: scan /sys/class/kfd/kfd/topology/nodes/*/properties for gfx_target_version
    try:
        for prop_file in sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties")):
            txt = prop_file.read_text(errors="ignore")
            m = re.search(r"^\s*gfx_target_version\s+(\d+)\s*$", txt, re.MULTILINE)
            if m:
                ver = int(m.group(1))
                if ver > 0:
                    major = ver // 10000
                    minor = (ver // 100) % 100
                    stepping = ver % 100
                    return f"gfx{major}{minor:x}{stepping:x}"
    except Exception:
        pass

    return "gfx1100"


def detect_drm_card() -> str:
    """Find the first AMD DRM card exposing ``mem_info_vram_total``."""
    for p in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")):
        return p.parent.parent.name
    return "card0"


def read_amd_telemetry(card: str | None = None) -> dict[str, Any]:
    """Read live AMD GPU utilization, VRAM usage, power, and temperature from sysfs."""
    card_name = card or detect_drm_card()
    base = Path(f"/sys/class/drm/{card_name}/device")
    out: dict[str, Any] = {"card": card_name}

    def _rd(p: Path) -> str | None:
        try:
            return p.read_text().strip()
        except Exception:
            return None

    busy = _rd(base / "gpu_busy_percent")
    if busy is not None:
        out["gpu_busy_pct"] = float(busy)
    vram_used = _rd(base / "mem_info_vram_used")
    vram_tot = _rd(base / "mem_info_vram_total")
    if vram_used is not None:
        out["vram_used_bytes"] = int(vram_used)
        out["vram_used_gib"] = round(int(vram_used) / (1024 ** 3), 3)
    if vram_tot is not None:
        out["vram_total_gib"] = round(int(vram_tot) / (1024 ** 3), 3)
    hwmons = sorted(base.glob("hwmon/hwmon*"))
    if hwmons:
        hw = hwmons[0]
        p_avg = _rd(hw / "power1_average") or _rd(hw / "power1_input")
        if p_avg is not None:
            out["power_w"] = round(int(p_avg) / 1e6, 2)
        t_junc = _rd(hw / "temp2_input") or _rd(hw / "temp1_input")
        if t_junc is not None:
            out["temp_c"] = round(int(t_junc) / 1000.0, 1)
    return out


def probe_hiprtc_available() -> tuple[bool, str | None]:
    """Probe whether ROCm ``libamdhip64.so`` + ``libhiprtc.so`` and at least one GPU are usable."""
    if os.name == "posix" and not Path("/dev/kfd").exists():
        return False, "/dev/kfd not present"
    try:
        root = find_rocm_root()
        hip_path = find_lib(root, "libamdhip64.so")
        find_lib(root, "libhiprtc.so")
        hip = ctypes.CDLL(hip_path, mode=ctypes.RTLD_GLOBAL)
        hip.hipInit.argtypes = [ctypes.c_uint]
        hip.hipInit.restype = ctypes.c_int
        hip.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        hip.hipGetDeviceCount.restype = ctypes.c_int
        if hip.hipInit(0) != 0:
            return False, "hipInit failed"
        cnt = ctypes.c_int(0)
        if hip.hipGetDeviceCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0:
            return False, "No HIP devices detected"
        return True, None
    except Exception as exc:
        return False, str(exc)


@dataclass
class KernelMeta:
    name: str
    vgpr_count: int = -1
    sgpr_count: int = -1
    vgpr_spill_count: int = 0
    sgpr_spill_count: int = 0
    scratch_bytes: int = -1
    lds_bytes: int = -1
    wavefront_size: int = -1


def parse_hsaco_metadata(hsaco: bytes, llvm_readobj: str | None = None) -> dict[str, KernelMeta]:
    """Parse AMDHSA kernel resource metadata via ``llvm-readobj --notes``."""
    metas: dict[str, KernelMeta] = {}
    if not llvm_readobj:
        return metas
    with tempfile.NamedTemporaryFile(suffix=".hsaco", delete=False) as tf:
        tf.write(hsaco)
        path = tf.name
    try:
        proc = subprocess.run(
            [llvm_readobj, "--notes", path],
            capture_output=True,
            text=True,
            timeout=30,
        )
        txt = proc.stdout
        in_kernels = False
        cur: dict[str, str] = {}

        def flush() -> None:
            if ".name" in cur:
                nm = cur[".name"].strip().strip("'\"")
                metas[nm] = KernelMeta(
                    name=nm,
                    vgpr_count=int(cur.get(".vgpr_count", -1)),
                    sgpr_count=int(cur.get(".sgpr_count", -1)),
                    vgpr_spill_count=int(cur.get(".vgpr_spill_count", 0)),
                    sgpr_spill_count=int(cur.get(".sgpr_spill_count", 0)),
                    scratch_bytes=int(cur.get(".private_segment_fixed_size", -1)),
                    lds_bytes=int(cur.get(".group_segment_fixed_size", -1)),
                    wavefront_size=int(cur.get(".wavefront_size", -1)),
                )

        for line in txt.splitlines():
            if line.startswith("amdhsa.kernels:"):
                in_kernels = True
                continue
            if in_kernels and line.startswith("amdhsa."):
                flush()
                cur = {}
                in_kernels = False
                continue
            if not in_kernels:
                continue
            if line.startswith("  - "):
                flush()
                cur = {}
                m = re.match(r"^\s*-\s+(\.[a-zA-Z0-9_]+):\s*(.*)$", line)
                if m:
                    cur[m.group(1)] = m.group(2).strip()
            elif line.startswith("    .") and not line.startswith("      "):
                m = re.match(r"^\s{4}(\.[a-zA-Z0-9_]+):\s*(.*)$", line)
                if m:
                    cur[m.group(1)] = m.group(2).strip()
        flush()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)
    return metas


def verify_zero_scratch(
    hsaco: bytes,
    llvm_readobj: str | None = None,
    *,
    metas: dict[str, KernelMeta] | None = None,
) -> dict[str, dict[str, int]]:
    """Verify 0 B private scratch, 0 VGPR spills, and 0 SGPR spills for every kernel in ``hsaco``."""
    parsed = metas if metas is not None else parse_hsaco_metadata(hsaco, llvm_readobj)
    if not parsed:
        raise RuntimeError("AMDHSA metadata empty — could not verify 0 B scratch spills")
    report: dict[str, dict[str, int]] = {}
    for nm, m in parsed.items():
        report[nm] = {
            "vgpr": m.vgpr_count,
            "sgpr": m.sgpr_count,
            "vgpr_spill": m.vgpr_spill_count,
            "sgpr_spill": m.sgpr_spill_count,
            "scratch_bytes": m.scratch_bytes,
            "lds_bytes": m.lds_bytes,
            "wave": m.wavefront_size,
        }
        if m.scratch_bytes != 0 or m.vgpr_spill_count > 0 or m.sgpr_spill_count > 0:
            raise RuntimeError(
                f"Scratch/spill detected in kernel '{nm}': scratch={m.scratch_bytes} B, "
                f"vgpr_spill={m.vgpr_spill_count}, sgpr_spill={m.sgpr_spill_count}"
            )
    return report


def inspect_hsaco_isa(
    hsaco: bytes,
    llvm_objdump: str,
    patterns: Sequence[str],
    arch: str = "gfx1100",
) -> dict[str, int]:
    """Count matching ISA instructions in HSACO disassembly."""
    counts = dict.fromkeys(patterns, 0)
    with tempfile.NamedTemporaryFile(suffix=".hsaco", delete=False) as tf:
        tf.write(hsaco)
        path = tf.name
    try:
        proc = subprocess.run(
            [llvm_objdump, "-d", f"--mcpu={arch}", path],
            capture_output=True,
            text=True,
            timeout=30,
        )
        txt = proc.stdout
        for p in patterns:
            counts[p] = len(re.findall(p, txt))
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)
    return counts


class DeviceBuffer:
    """RAII wrapper around a HIP device memory allocation."""

    def __init__(self, rt: HipRtcRuntime, nbytes: int, ptr: int):
        self.rt = rt
        self.nbytes = int(nbytes)
        self.ptr = int(ptr)
        self._freed = False

    def data_ptr(self) -> int:
        return self.ptr

    def free(self) -> None:
        if not self._freed and self.ptr:
            self.rt._free_raw(self.ptr, self.nbytes)
            self._freed = True
            self.ptr = 0

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.free()

    def copy_from(self, arr: np.ndarray) -> None:
        arr_c = np.ascontiguousarray(arr)
        if arr_c.nbytes > self.nbytes:
            raise ValueError(f"H2D overflow: {arr_c.nbytes} > {self.nbytes}")
        self.rt.memcpy_htod(self.ptr, arr_c.ctypes.data, arr_c.nbytes)

    def copy_to(self, arr: np.ndarray) -> np.ndarray:
        if not arr.flags["C_CONTIGUOUS"]:
            raise ValueError("Destination numpy array must be C-contiguous")
        if arr.nbytes > self.nbytes:
            raise ValueError(f"D2H overflow: {arr.nbytes} > {self.nbytes}")
        self.rt.memcpy_dtoh(arr.ctypes.data, self.ptr, arr.nbytes)
        return arr

    def poison_nan(self, fp16: bool = False) -> None:
        pat = 0x7E007E00 if fp16 else 0x7FC00000
        self.rt.memset_u32(self.ptr, pat, self.nbytes)

    def zero(self) -> None:
        self.rt.memset_u32(self.ptr, 0, self.nbytes)


def as_device_ptr(obj: Any) -> ctypes.c_void_p:
    """Extract a raw device pointer from ``DeviceBuffer``, ``torch.Tensor``, ``c_void_p``, or ``None``."""
    if obj is None:
        return ctypes.c_void_p(0)
    if isinstance(obj, DeviceBuffer):
        return ctypes.c_void_p(obj.ptr)
    if isinstance(obj, ctypes.c_void_p):
        return obj
    if hasattr(obj, "data_ptr") and callable(obj.data_ptr):
        return ctypes.c_void_p(int(obj.data_ptr()))
    raise TypeError(f"Expected DeviceBuffer or tensor with data_ptr(), got {type(obj)}")


class HipKernel:
    """Handle to a compiled HIP kernel function inside a :class:`HipModule`."""

    def __init__(self, rt: HipRtcRuntime, func: ctypes.c_void_p, name: str, meta: KernelMeta | None):
        self.rt = rt
        self.func = func
        self.name = name
        self.meta = meta

    def launch(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: Sequence[Any],
        stream: ctypes.c_void_p | None = None,
        shared_mem: int = 0,
    ) -> None:
        self.rt.launch_kernel(self.func, grid, block, args, stream=stream, shared_mem=shared_mem)


class HipModule:
    """Loaded HSACO module with parsed AMDHSA resource metadata."""

    def __init__(self, rt: HipRtcRuntime, mod: ctypes.c_void_p, hsaco: bytes, metas: dict[str, KernelMeta]):
        self.rt = rt
        self.mod = mod
        self.hsaco = hsaco
        self.metas = metas
        self._funcs: dict[str, HipKernel] = {}

    def get_kernel(self, name: str) -> HipKernel:
        if name not in self._funcs:
            fn = ctypes.c_void_p()
            rc = self.rt.hip.hipModuleGetFunction(ctypes.byref(fn), self.mod, name.encode("utf-8"))
            self.rt._check_hip(rc, f"hipModuleGetFunction({name})")
            meta = self.metas.get(name)
            if meta is None:
                for k, v in self.metas.items():
                    if k == name or k.startswith(name + "("):
                        meta = v
                        break
            self._funcs[name] = HipKernel(self.rt, fn, name, meta)
        return self._funcs[name]

    def verify_zero_scratch(self) -> dict[str, dict[str, int]]:
        return verify_zero_scratch(self.hsaco, self.rt.llvm_readobj, metas=self.metas)

    def unload(self) -> None:
        if self.mod and self.mod.value:
            self.rt.hip.hipModuleUnload(self.mod)
            self.mod = ctypes.c_void_p(0)


class HipGraphExec:
    """Instantiated ``hipGraphExec_t`` handle for single-launch graph replay."""

    def __init__(self, rt: HipRtcRuntime, graph: ctypes.c_void_p, exec_h: ctypes.c_void_p):
        self.rt = rt
        self.graph = graph
        self.exec_h = exec_h

    def launch(self, stream: ctypes.c_void_p | None = None) -> None:
        st = self.rt.stream if stream is None else stream
        rc = self.rt.hip.hipGraphLaunch(self.exec_h, st)
        self.rt._check_hip(rc, "hipGraphLaunch")

    def destroy(self) -> None:
        if self.exec_h and self.exec_h.value:
            self.rt.hip.hipGraphExecDestroy(self.exec_h)
            self.exec_h = ctypes.c_void_p(0)
        if self.graph and self.graph.value:
            self.rt.hip.hipGraphDestroy(self.graph)
            self.graph = ctypes.c_void_p(0)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.destroy()


class HipRtcRuntime:
    """In-process HIPRTC compiler, HSACO cache, device allocator, and ``hipGraph`` runtime."""

    def __init__(
        self,
        arch: str | None = None,
        device_id: int = 0,
        max_alloc_gib: float = 11.5,
        cache_dir: str | None = None,
    ):
        self.device_id = int(device_id)
        self.max_alloc_bytes = int(max_alloc_gib * (1024 ** 3))
        self.alloc_bytes = 0
        self.peak_alloc_bytes = 0
        self.cache_dir = Path(cache_dir) if cache_dir else (
            Path(os.environ["HIPRTC_CACHE_DIR"]) if os.environ.get("HIPRTC_CACHE_DIR") else None
        )
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.rocm_root = find_rocm_root()
        self.llvm_objdump = find_llvm_tool(self.rocm_root, "llvm-objdump")
        self.llvm_readobj = find_llvm_tool(self.rocm_root, "llvm-readobj")

        self.hip_path = find_lib(self.rocm_root, "libamdhip64.so")
        self.hiprtc_path = find_lib(self.rocm_root, "libhiprtc.so")
        self.hip = ctypes.CDLL(self.hip_path, mode=ctypes.RTLD_GLOBAL)
        self.hiprtc = ctypes.CDLL(self.hiprtc_path, mode=ctypes.RTLD_GLOBAL)
        self._bind_signatures()

        self._check_hip(self.hip.hipInit(0), "hipInit")
        cnt = ctypes.c_int(0)
        self._check_hip(self.hip.hipGetDeviceCount(ctypes.byref(cnt)), "hipGetDeviceCount")
        if cnt.value <= self.device_id:
            raise RuntimeError(f"Requested device {self.device_id}, but hipGetDeviceCount={cnt.value}")

        with self._device_scope():
            name_buf = ctypes.create_string_buffer(256)
            self._check_hip(self.hip.hipDeviceGetName(name_buf, 256, self.device_id), "hipDeviceGetName")
            self.device_name = name_buf.value.decode("utf-8", errors="replace")
            self.arch = _normalize_gcn_arch(arch) if arch else detect_amd_arch(self.hip, self.device_id)
            mp_count = self._query_mp_count()
            if self.arch.startswith(("gfx10", "gfx11", "gfx12")):
                # On RDNA 2/3/3.5/4, hipDeviceAttributeMultiprocessorCount reports WGP count (1 WGP = 2 CUs).
                self.wgp_count = mp_count
                self.cu_count = mp_count * 2
            else:
                self.cu_count = mp_count
                self.wgp_count = mp_count

            self.stream = ctypes.c_void_p()
            self._check_hip(self.hip.hipStreamCreate(ctypes.byref(self.stream)), "hipStreamCreate")

            self.ev_start = ctypes.c_void_p()
            self.ev_end = ctypes.c_void_p()
            self._check_hip(self.hip.hipEventCreate(ctypes.byref(self.ev_start)), "hipEventCreate(start)")
            self._check_hip(self.hip.hipEventCreate(ctypes.byref(self.ev_end)), "hipEventCreate(end)")

        self._modules: list[HipModule] = []
        self._module_cache: dict[str, HipModule] = {}
        self._cache_lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._closed = False

    @contextlib.contextmanager
    def _device_scope(self):
        """Temporarily bind the thread's current HIP device to ``self.device_id`` and restore it."""
        hip = getattr(self, "hip", None)
        dev_id = getattr(self, "device_id", None)
        if hip is None or dev_id is None or not hasattr(hip, "hipSetDevice"):
            yield
            return
        prev = ctypes.c_int(-1)
        has_prev = hasattr(hip, "hipGetDevice") and (hip.hipGetDevice(ctypes.byref(prev)) == 0)
        switched = (not has_prev) or (prev.value != dev_id)
        if switched:
            self._check_hip(hip.hipSetDevice(dev_id), f"hipSetDevice({dev_id})")
        try:
            yield
        finally:
            if switched and has_prev and prev.value >= 0:
                hip.hipSetDevice(prev.value)

    def _get_key_lock(self, key: str) -> threading.Lock:
        with self._cache_lock:
            locks = getattr(self, "_key_locks", None)
            if locks is None:
                locks = {}
                self._key_locks = locks
            lk = locks.get(key)
            if lk is None:
                lk = threading.Lock()
                locks[key] = lk
            return lk

    def _query_mp_count(self) -> int:
        # hipDeviceAttributeMultiprocessorCount = 63
        val = ctypes.c_int(0)
        try:
            rc = self.hip.hipDeviceGetAttribute(ctypes.byref(val), 63, self.device_id)
            if rc == 0 and val.value > 0:
                return int(val.value)
        except Exception:
            pass
        return 20 if self.arch == "gfx1151" else 40

    def _bind_signatures(self) -> None:
        h = self.hip
        h.hipGetErrorString.argtypes = [ctypes.c_int]
        h.hipGetErrorString.restype = ctypes.c_char_p
        h.hipInit.argtypes = [ctypes.c_uint]
        h.hipInit.restype = ctypes.c_int
        h.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        h.hipGetDeviceCount.restype = ctypes.c_int
        h.hipGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        h.hipGetDevice.restype = ctypes.c_int
        h.hipSetDevice.argtypes = [ctypes.c_int]
        h.hipSetDevice.restype = ctypes.c_int
        h.hipDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        h.hipDeviceGetName.restype = ctypes.c_int
        h.hipDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        h.hipDeviceGetAttribute.restype = ctypes.c_int
        h.hipMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        h.hipMemGetInfo.restype = ctypes.c_int
        h.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        h.hipMalloc.restype = ctypes.c_int
        h.hipFree.argtypes = [ctypes.c_void_p]
        h.hipFree.restype = ctypes.c_int
        h.hipMemcpyHtoD.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        h.hipMemcpyHtoD.restype = ctypes.c_int
        h.hipMemcpyDtoH.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        h.hipMemcpyDtoH.restype = ctypes.c_int
        h.hipMemcpyDtoD.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        h.hipMemcpyDtoD.restype = ctypes.c_int
        h.hipMemsetD32.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t]
        h.hipMemsetD32.restype = ctypes.c_int
        h.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        h.hipMemset.restype = ctypes.c_int
        h.hipStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        h.hipStreamCreate.restype = ctypes.c_int
        h.hipStreamDestroy.argtypes = [ctypes.c_void_p]
        h.hipStreamDestroy.restype = ctypes.c_int
        h.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
        h.hipStreamSynchronize.restype = ctypes.c_int
        h.hipStreamWaitEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        h.hipStreamWaitEvent.restype = ctypes.c_int
        h.hipDeviceSynchronize.argtypes = []
        h.hipDeviceSynchronize.restype = ctypes.c_int
        h.hipEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        h.hipEventCreate.restype = ctypes.c_int
        h.hipEventDestroy.argtypes = [ctypes.c_void_p]
        h.hipEventDestroy.restype = ctypes.c_int
        h.hipEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        h.hipEventRecord.restype = ctypes.c_int
        h.hipEventSynchronize.argtypes = [ctypes.c_void_p]
        h.hipEventSynchronize.restype = ctypes.c_int
        h.hipEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
        h.hipEventElapsedTime.restype = ctypes.c_int
        h.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        h.hipModuleLoadData.restype = ctypes.c_int
        h.hipModuleUnload.argtypes = [ctypes.c_void_p]
        h.hipModuleUnload.restype = ctypes.c_int
        h.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        h.hipModuleGetFunction.restype = ctypes.c_int
        h.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ]
        h.hipModuleLaunchKernel.restype = ctypes.c_int
        h.hipStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
        h.hipStreamBeginCapture.restype = ctypes.c_int
        h.hipStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        h.hipStreamEndCapture.restype = ctypes.c_int
        h.hipGraphInstantiate.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
        ]
        h.hipGraphInstantiate.restype = ctypes.c_int
        h.hipGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        h.hipGraphLaunch.restype = ctypes.c_int
        h.hipGraphExecDestroy.argtypes = [ctypes.c_void_p]
        h.hipGraphExecDestroy.restype = ctypes.c_int
        h.hipGraphDestroy.argtypes = [ctypes.c_void_p]
        h.hipGraphDestroy.restype = ctypes.c_int

        r = self.hiprtc
        r.hiprtcGetErrorString.argtypes = [ctypes.c_int]
        r.hiprtcGetErrorString.restype = ctypes.c_char_p
        r.hiprtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ]
        r.hiprtcCreateProgram.restype = ctypes.c_int
        r.hiprtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        r.hiprtcCompileProgram.restype = ctypes.c_int
        r.hiprtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        r.hiprtcGetProgramLogSize.restype = ctypes.c_int
        r.hiprtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        r.hiprtcGetProgramLog.restype = ctypes.c_int
        r.hiprtcGetCodeSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        r.hiprtcGetCodeSize.restype = ctypes.c_int
        r.hiprtcGetCode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        r.hiprtcGetCode.restype = ctypes.c_int
        r.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        r.hiprtcDestroyProgram.restype = ctypes.c_int

    def _check_hip(self, rc: int, ctx: str) -> None:
        if rc != 0:
            msg = self.hip.hipGetErrorString(rc)
            raise RuntimeError(f"HIP error {rc} ({msg.decode() if msg else 'unknown'}) in {ctx}")

    def _check_rtc(self, rc: int, ctx: str, log: str = "") -> None:
        if rc != 0:
            msg = self.hiprtc.hiprtcGetErrorString(rc)
            raise RuntimeError(f"HIPRTC error {rc} ({msg.decode() if msg else 'unknown'}) in {ctx}\n{log}")

    def mem_info_gib(self) -> tuple[float, float]:
        free_b = ctypes.c_size_t(0)
        tot_b = ctypes.c_size_t(0)
        self._check_hip(self.hip.hipMemGetInfo(ctypes.byref(free_b), ctypes.byref(tot_b)), "hipMemGetInfo")
        return free_b.value / (1024 ** 3), tot_b.value / (1024 ** 3)

    def alloc(self, nbytes: int) -> DeviceBuffer:
        nbytes = max(16, (int(nbytes) + 15) & ~15)
        if self.alloc_bytes + nbytes > self.max_alloc_bytes:
            raise MemoryError(
                f"Allocation cap exceeded: {(self.alloc_bytes + nbytes)/(1024**3):.3f} GiB > "
                f"{self.max_alloc_bytes/(1024**3):.2f} GiB"
            )
        p = ctypes.c_void_p()
        self._check_hip(self.hip.hipMalloc(ctypes.byref(p), nbytes), f"hipMalloc({nbytes})")
        self.alloc_bytes += nbytes
        if self.alloc_bytes > self.peak_alloc_bytes:
            self.peak_alloc_bytes = self.alloc_bytes
        return DeviceBuffer(self, nbytes, int(p.value))

    def alloc_from(self, arr: np.ndarray) -> DeviceBuffer:
        arr_c = np.ascontiguousarray(arr)
        buf = self.alloc(arr_c.nbytes)
        buf.copy_from(arr_c)
        return buf

    def _free_raw(self, ptr: int, nbytes: int) -> None:
        if ptr:
            self.hip.hipFree(ctypes.c_void_p(ptr))
            self.alloc_bytes = max(0, self.alloc_bytes - nbytes)

    def memcpy_htod(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        self._check_hip(self.hip.hipMemcpyHtoD(ctypes.c_void_p(dst_ptr), ctypes.c_void_p(src_ptr), nbytes), "hipMemcpyHtoD")

    def memcpy_dtoh(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        self._check_hip(self.hip.hipMemcpyDtoH(ctypes.c_void_p(dst_ptr), ctypes.c_void_p(src_ptr), nbytes), "hipMemcpyDtoH")

    def memset_u32(self, dst_ptr: int, val: int, nbytes: int) -> None:
        n_u32 = nbytes // 4
        if n_u32 > 0:
            self._check_hip(self.hip.hipMemsetD32(ctypes.c_void_p(dst_ptr), val & 0xFFFFFFFF, n_u32), "hipMemsetD32")
        rem = nbytes & 3
        if rem > 0:
            self._check_hip(self.hip.hipMemset(ctypes.c_void_p(dst_ptr + n_u32 * 4), val & 0xFF, rem), "hipMemset")

    def sync(self, stream: ctypes.c_void_p | None = None) -> None:
        st = self.stream if stream is None else stream
        self._check_hip(self.hip.hipStreamSynchronize(st), "hipStreamSynchronize")

    def _cache_key(self, full_src: str, opts_list: Sequence[str], name: str) -> str:
        h = hashlib.sha256()
        h.update(self.arch.encode("utf-8"))
        h.update(b"\0")
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        for o in opts_list:
            h.update(o.encode("utf-8"))
            h.update(b"\0")
        h.update(full_src.encode("utf-8"))
        return h.hexdigest()

    def compile_module(
        self,
        source: str,
        wave: int = 64,
        extra_opts: Sequence[str] = (),
        include_preamble: bool = True,
        verify_zero_scratch_flag: bool = True,
        name: str = "kernel.hip",
        use_cache: bool = True,
    ) -> HipModule:
        """Compile HIP source to HSACO via ``libhiprtc.so``, with content-addressed HSACO caching."""
        caps = get_arch_capabilities(self.arch)
        if wave == 32 and not caps["supports_wave32"]:
            raise ValueError(
                f"Architecture {self.arch!r} is physical wave64 only and does not support wave=32"
            )
        if wave not in (32, 64):
            raise ValueError(f"Unsupported wave size {wave}; expected 32 or 64")

        full_src = (HIPRTC_PREAMBLE + "\n" + source) if include_preamble else source
        cap_defs = [
            f"-DCK_HAS_SUDOT4={1 if caps['supports_sudot4'] else 0}",
            f"-DCK_HAS_SDOT4={1 if caps['supports_sdot4'] else 0}",
            f"-DCK_HAS_WMMA_GFX11={1 if caps['supports_wmma_gfx11'] else 0}",
        ]
        opts_list = [
            f"--offload-arch={self.arch}",
            "-O3",
            "-mwavefrontsize64" if wave == 64 else "-mno-wavefrontsize64",
            "-ffast-math",
            *cap_defs,
            *list(extra_opts),
        ]
        key = self._cache_key(full_src, opts_list, name)

        def _maybe_verify(hm_obj: HipModule) -> None:
            if verify_zero_scratch_flag and self.llvm_readobj and not getattr(hm_obj, "_zero_scratch_verified", False):
                hm_obj.verify_zero_scratch()
                hm_obj._zero_scratch_verified = True

        if use_cache:
            with self._cache_lock:
                cached = self._module_cache.get(key)
            if cached is not None:
                _maybe_verify(cached)
                return cached

        key_lock = self._get_key_lock(key) if use_cache else contextlib.nullcontext()
        with key_lock:
            if use_cache:
                with self._cache_lock:
                    cached = self._module_cache.get(key)
                if cached is not None:
                    _maybe_verify(cached)
                    return cached

            hsaco: bytes | None = None
            disk_path = (self.cache_dir / f"{key}.hsaco") if (use_cache and self.cache_dir is not None) else None
            if disk_path is not None and disk_path.exists():
                hsaco = disk_path.read_bytes()

            if hsaco is None:
                prog = ctypes.c_void_p()
                rc = self.hiprtc.hiprtcCreateProgram(
                    ctypes.byref(prog),
                    full_src.encode("utf-8"),
                    name.encode("utf-8"),
                    0, None, None,
                )
                self._check_rtc(rc, "hiprtcCreateProgram")

                c_opts = (ctypes.c_char_p * len(opts_list))(*[o.encode("utf-8") for o in opts_list])
                rc_comp = self.hiprtc.hiprtcCompileProgram(prog, len(opts_list), c_opts)

                log_sz = ctypes.c_size_t(0)
                self.hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_str = ""
                if log_sz.value > 1:
                    log_buf = ctypes.create_string_buffer(log_sz.value)
                    self.hiprtc.hiprtcGetProgramLog(prog, log_buf)
                    log_str = log_buf.value.decode("utf-8", errors="replace")

                if rc_comp != 0:
                    self.hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
                    self._check_rtc(rc_comp, f"hiprtcCompileProgram({name}, wave={wave})", log_str)

                code_sz = ctypes.c_size_t(0)
                self._check_rtc(self.hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz)), "hiprtcGetCodeSize")
                code_buf = ctypes.create_string_buffer(code_sz.value)
                self._check_rtc(self.hiprtc.hiprtcGetCode(prog, code_buf), "hiprtcGetCode")
                hsaco = bytes(code_buf.raw)
                self.hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))

                if disk_path is not None:
                    tmp_name = f"{disk_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
                    tmp_path = disk_path.with_name(tmp_name)
                    try:
                        tmp_path.write_bytes(hsaco)
                        tmp_path.replace(disk_path)
                    except Exception:
                        with contextlib.suppress(OSError):
                            tmp_path.unlink()
                        raise

            metas = parse_hsaco_metadata(hsaco, self.llvm_readobj)
            mod = ctypes.c_void_p()
            with self._device_scope():
                self._check_hip(self.hip.hipModuleLoadData(ctypes.byref(mod), hsaco), f"hipModuleLoadData({name})")
            hm = HipModule(self, mod, hsaco, metas)
            hm._zero_scratch_verified = False
            try:
                _maybe_verify(hm)
            except Exception:
                with contextlib.suppress(Exception), self._device_scope():
                    self.hip.hipModuleUnload(mod)
                raise
            with self._cache_lock:
                self._modules.append(hm)
                if use_cache:
                    self._module_cache[key] = hm
            return hm

    def launch_kernel(
        self,
        func: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: Sequence[Any],
        stream: ctypes.c_void_p | int | None = None,
        shared_mem: int = 0,
    ) -> None:
        dev_id = getattr(self, "device_id", None)
        c_vals = []
        for a in args:
            if isinstance(a, DeviceBuffer):
                if dev_id is not None and getattr(a.rt, "device_id", dev_id) != dev_id:
                    raise ValueError(
                        f"DeviceBuffer on HIP device {a.rt.device_id} cannot launch on runtime device {dev_id}"
                    )
                c_vals.append(ctypes.c_void_p(a.ptr))
            elif a is None:
                c_vals.append(ctypes.c_void_p(0))
            elif isinstance(a, ctypes._SimpleCData):
                c_vals.append(a)
            elif hasattr(a, "data_ptr") and callable(a.data_ptr):
                if (
                    dev_id is not None
                    and getattr(a, "is_cuda", False)
                    and getattr(a, "device", None) is not None
                ):
                    t_idx = getattr(a.device, "index", None)
                    if t_idx is not None and int(t_idx) != dev_id:
                        raise ValueError(
                            f"Tensor on HIP device {t_idx} cannot launch on runtime device {dev_id}"
                        )
                c_vals.append(ctypes.c_void_p(int(a.data_ptr())))
            elif isinstance(a, bool):
                c_vals.append(ctypes.c_int(1 if a else 0))
            elif isinstance(a, int):
                c_vals.append(ctypes.c_int(a))
            elif isinstance(a, float):
                c_vals.append(ctypes.c_float(a))
            else:
                raise TypeError(f"Unsupported kernel arg type: {type(a)}")
        ptrs = (ctypes.c_void_p * len(c_vals))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in c_vals])
        if stream is not None:
            st = ctypes.c_void_p(stream) if isinstance(stream, int) else stream
        else:
            torch_st = _resolve_torch_tensor_stream(args)
            st = torch_st if torch_st is not None else self.stream
        with self._device_scope():
            rc = self.hip.hipModuleLaunchKernel(
                func,
                int(grid[0]), int(grid[1]), int(grid[2]),
                int(block[0]), int(block[1]), int(block[2]),
                int(shared_mem), st,
                ptrs, None,
            )
        self._check_hip(rc, "hipModuleLaunchKernel")

    def create_stream(self) -> ctypes.c_void_p:
        st = ctypes.c_void_p()
        self._check_hip(self.hip.hipStreamCreate(ctypes.byref(st)), "hipStreamCreate")
        return st

    def destroy_stream(self, st: ctypes.c_void_p) -> None:
        if st:
            self.hip.hipStreamDestroy(st)

    def create_event(self) -> ctypes.c_void_p:
        ev = ctypes.c_void_p()
        self._check_hip(self.hip.hipEventCreate(ctypes.byref(ev)), "hipEventCreate")
        return ev

    def destroy_event(self, ev: ctypes.c_void_p) -> None:
        if ev:
            self.hip.hipEventDestroy(ev)

    def record_event(self, ev: ctypes.c_void_p, stream: ctypes.c_void_p) -> None:
        self._check_hip(self.hip.hipEventRecord(ev, stream), "hipEventRecord")

    def wait_event(self, stream: ctypes.c_void_p, ev: ctypes.c_void_p) -> None:
        self._check_hip(self.hip.hipStreamWaitEvent(stream, ev, 0), "hipStreamWaitEvent")

    def capture_graph(self, fn: Callable[[ctypes.c_void_p], None]) -> HipGraphExec:
        """Capture all kernel launches inside ``fn(stream)`` into a single ``HipGraphExec``."""
        self._check_hip(self.hip.hipStreamBeginCapture(self.stream, 0), "hipStreamBeginCapture")
        try:
            fn(self.stream)
        except Exception:
            g_err = ctypes.c_void_p()
            self.hip.hipStreamEndCapture(self.stream, ctypes.byref(g_err))
            if g_err.value:
                self.hip.hipGraphDestroy(g_err)
            raise
        graph = ctypes.c_void_p()
        self._check_hip(self.hip.hipStreamEndCapture(self.stream, ctypes.byref(graph)), "hipStreamEndCapture")
        exec_h = ctypes.c_void_p()
        self._check_hip(
            self.hip.hipGraphInstantiate(ctypes.byref(exec_h), graph, None, None, 0),
            "hipGraphInstantiate",
        )
        return HipGraphExec(self, graph, exec_h)

    def time_callable(
        self,
        fn: Callable[[], None],
        warmup: int = 5,
        iters: int = 15,
        trials: int = 7,
    ) -> dict[str, float]:
        """Measure hardware GPU time via ``hipEventElapsedTime`` + wall time across trials."""
        for _ in range(warmup):
            fn()
        self.sync()

        gpu_ms_list: list[float] = []
        wall_ms_list: list[float] = []
        for _ in range(trials):
            t0 = time.perf_counter()
            self._check_hip(self.hip.hipEventRecord(self.ev_start, self.stream), "hipEventRecord(start)")
            for _ in range(iters):
                fn()
            self._check_hip(self.hip.hipEventRecord(self.ev_end, self.stream), "hipEventRecord(end)")
            self._check_hip(self.hip.hipEventSynchronize(self.ev_end), "hipEventSynchronize(end)")
            t1 = time.perf_counter()

            ms = ctypes.c_float(0.0)
            self._check_hip(
                self.hip.hipEventElapsedTime(ctypes.byref(ms), self.ev_start, self.ev_end),
                "hipEventElapsedTime",
            )
            gpu_ms_list.append(float(ms.value) / iters)
            wall_ms_list.append(((t1 - t0) * 1000.0) / iters)

        gpu_arr = np.array(gpu_ms_list, dtype=np.float64)
        wall_arr = np.array(wall_ms_list, dtype=np.float64)
        med_gpu = float(np.median(gpu_arr))
        med_wall = float(np.median(wall_arr))
        cv_pct = float(np.std(gpu_arr) / med_gpu * 100.0) if med_gpu > 0 else 0.0
        return {
            "gpu_ms": med_gpu,
            "gpu_min_ms": float(np.min(gpu_arr)),
            "gpu_cv_pct": cv_pct,
            "wall_ms": med_wall,
            "cpu_ovh_us": max(0.0, (med_wall - med_gpu) * 1000.0),
        }

    def all_kernel_metas(self) -> dict[str, dict[str, int]]:
        """Collect resource metadata for every loaded module."""
        out: dict[str, dict[str, int]] = {}
        for m in self._modules:
            for nm, km in m.metas.items():
                out[nm] = {
                    "vgpr": km.vgpr_count,
                    "sgpr": km.sgpr_count,
                    "vgpr_spill": km.vgpr_spill_count,
                    "sgpr_spill": km.sgpr_spill_count,
                    "scratch_bytes": km.scratch_bytes,
                    "lds_bytes": km.lds_bytes,
                    "wave": km.wavefront_size,
                }
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self.sync()
        for m in self._modules:
            with contextlib.suppress(Exception):
                m.unload()
        self._modules.clear()
        self._module_cache.clear()
        for ev in (self.ev_start, self.ev_end):
            if ev and ev.value:
                self.hip.hipEventDestroy(ev)
        if self.stream and self.stream.value:
            self.hip.hipStreamDestroy(self.stream)
        self.ev_start = ctypes.c_void_p(0)
        self.ev_end = ctypes.c_void_p(0)
        self.stream = ctypes.c_void_p(0)


_DEFAULT_RUNTIMES: dict[int, HipRtcRuntime] = {}
_DEFAULT_RT_LOCK = threading.Lock()


def get_default_runtime(device_id: int = 0, **kwargs: Any) -> HipRtcRuntime:
    """Return a cached process-wide :class:`HipRtcRuntime` for ``device_id``."""
    with _DEFAULT_RT_LOCK:
        rt = _DEFAULT_RUNTIMES.get(device_id)
        if rt is None or rt._closed:
            rt = HipRtcRuntime(device_id=device_id, **kwargs)
            _DEFAULT_RUNTIMES[device_id] = rt
        return rt


def get_hiprtc_module(
    rt: HipRtcRuntime,
    source: str,
    *,
    wave: int = 64,
    name: str = "kernel.hip",
    extra_opts: Sequence[str] = (),
    verify_zero_scratch_flag: bool = True,
) -> HipModule:
    """Compile or retrieve a cached :class:`HipModule` for ``source`` on ``rt``."""
    return rt.compile_module(
        source,
        wave=wave,
        extra_opts=extra_opts,
        verify_zero_scratch_flag=verify_zero_scratch_flag,
        name=name,
        use_cache=True,
    )


def clear_hiprtc_cache() -> None:
    """Close and evict all cached default runtimes."""
    with _DEFAULT_RT_LOCK:
        for rt in _DEFAULT_RUNTIMES.values():
            rt.close()
        _DEFAULT_RUNTIMES.clear()
