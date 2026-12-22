# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-platform header-free NVRTC compiler and CUDA driver runtime.

Compile-time and load-time invariants enforced for every kernel module:
  - 0 ``#include`` directives (header-free NVRTC)
  - 0 register spill bytes and 0 stack frame bytes (verified from
    ``cuModuleLoadDataEx`` verbose JIT info log)
  - 0 ``F2I.*F16`` / ``F2I.U8`` instructions
  - 0 ``rsqrt.approx`` / ``tanh.approx`` / ``--use_fast_math``
  - No thread fences. Programmatic dependent launch requires explicit opt-in.
  - Explicit ``with torch.cuda.device(...)`` scoping and ``cuModuleUnload``
    cleanup on any post-load validation failure.
"""

from __future__ import annotations

import contextlib
import ctypes
import glob
import importlib.util
import os
import re
import subprocess
import sys
import threading
import uuid
from functools import lru_cache
from typing import Any

import torch

from comfy_kitchen.allocation import allocation_context
from comfy_kitchen.constraints import ValidationResult

# Static (source-level) audit patterns enforced before compilation.
_STATIC_AUDIT_PATTERNS: dict[str, str] = {
    "include_count": r"#\s*include\b",
    "pdl_count": (
        r"griddepcontrol|cudaGridDependencySynchronize|cudaTriggerProgrammaticLaunchCompletion"
        r"|launch_dependents|programmaticStreamSerialization"
    ),
    "ulea_count": r"\bulea\b",
    "fast_math_count": r"use_fast_math|--ftz=true|--prec-div=false|--prec-sqrt=false",
    "fast_expf_count": r"\b__expf\b|\b__exp10f\b|\b__powf\b",
    "tanh_approx_count": r"tanh\.approx|\b__tanhf\b",
    "f2i_u8_count": r"F2I\.U8|\bcvt\.[a-z]+\.u8\.f(?:16|32)\b|__half2uchar_r|__float2uchar",
    "threadfence_count": r"__threadfence(?:_block|_system)?\s*\(",
}


_PDL_OP = re.compile(r"\bgriddepcontrol\.(?:wait|launch_dependents)\s*;")


def static_audit_nvrtc_source(src: str, *, allow_pdl: bool = False) -> dict[str, Any]:
    """Audit an NVRTC CUDA source string for forbidden constructs.

    Returns per-pattern counts plus ``header_free`` and ``clean`` flags.
    """
    stats: dict[str, Any] = {k: len(re.findall(p, src)) for k, p in _STATIC_AUDIT_PATTERNS.items()}
    if allow_pdl:
        stats["pdl_count"] = len(re.findall(_STATIC_AUDIT_PATTERNS["pdl_count"], _PDL_OP.sub("", src)))
    stats["header_free"] = stats["include_count"] == 0
    stats["clean"] = all(v == 0 for k, v in stats.items() if k.endswith("_count"))
    return stats


def audit_ptx_text(ptx_text: str, *, allow_pdl: bool = False) -> dict[str, int]:
    """Audit generated PTX text for disallowed approximate or conversion ops."""
    if allow_pdl:
        ptx_text = _PDL_OP.sub("", ptx_text)
    return {
        "ptx_pdl_count": len(re.findall(r"griddepcontrol", ptx_text)),
        "ptx_tanh_approx_count": len(re.findall(r"tanh\.approx", ptx_text)),
        "ptx_rsqrt_approx_count": len(re.findall(r"\brsqrt\.approx\b", ptx_text)),
        "ptx_f2i_u8_count": len(re.findall(r"\bcvt\.[^;\n]*\.u8\.f(?:16|32)\b", ptx_text)),
        "f2i_f16_count": len(re.findall(r"\bcvt\.[^;\n]*\.[su](?:8|16|32|64)\.f16\b|F2I[^\n]*F16", ptx_text)),
    }


_SPILL_STACK_RE = re.compile(r"(\d+)\s+bytes\s+(?:spill\s+(?:stores|loads)|stack\s+frame)")
_COMPLETE_ENTRY = re.compile(
    r"\d+\s+bytes stack frame,\s*\d+\s+bytes spill stores,\s*\d+\s+bytes spill loads\b"
)
_FUNCTION = re.compile(r"""Function properties for\s+['"]?([^\s'"]+)""")


class NvrtcDeterministicError(RuntimeError):
    """Deterministic source, NVRTC compile, PTX/spill audit, or missing-symbol error."""


def parse_max_spill_bytes(jit_log: str) -> int:
    """Return the maximum register spill or stack-frame byte count from a JIT log."""
    max_spill = 0
    for match in _SPILL_STACK_RE.finditer(jit_log):
        max_spill = max(max_spill, int(match.group(1)))
    return max_spill


def verify_spill_log(log: str, names: tuple[str, ...], *, strict_zero_spill: bool = True) -> bool:
    """Reject positive counts even if the rest of the report is missing."""
    size = parse_max_spill_bytes(log)
    if size:
        raise NvrtcDeterministicError(f"NVRTC spill/stack-frame audit failed: {size} bytes\n{log}")
    sections = _FUNCTION.split(log)
    count = len(_COMPLETE_ENTRY.findall(log))
    verified = count >= len(names) and len(_SPILL_STACK_RE.findall(log)) == 3 * count
    if len(sections) > 1:
        verified = verified and set(names).issubset(sections[1::2])
        verified = verified and all(_COMPLETE_ENTRY.search(body) for body in sections[2::2])
    if strict_zero_spill and not verified:
        raise NvrtcDeterministicError(f"NVRTC spill audit unverified for {names}: incomplete JIT log\n{log}")
    return verified


_CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6


class _LaunchAttribute(ctypes.Structure):
    # The first int of the 64-byte value union is programmaticStreamSerializationAllowed.
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_int), ("value", ctypes.c_int * 16)]


class _LaunchConfig(ctypes.Structure):
    _fields_ = [
        ("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3), ("shared", ctypes.c_uint),
        ("stream", ctypes.c_void_p), ("attrs", ctypes.POINTER(_LaunchAttribute)), ("num_attrs", ctypes.c_uint),
    ]


class _UnsupportedTargetError(RuntimeError):
    pass


_ADDED_DLL_DIRS: dict[str, Any] = {}
_LIB_LOCK = threading.Lock()
_CUDA_DRIVER_LIB: ctypes.CDLL | None = None
_NVRTC_LIB: ctypes.CDLL | None = None


def _register_dll_dir(path: str) -> None:
    if not hasattr(os, "add_dll_directory"):
        return
    norm = os.path.normcase(os.path.abspath(path))
    if norm in _ADDED_DLL_DIRS:
        return
    with contextlib.suppress(OSError):
        _ADDED_DLL_DIRS[norm] = os.add_dll_directory(norm)


def _nvrtc_version_sort_key(path: str) -> tuple[int, int, str]:
    base = os.path.basename(path)
    m = re.search(r"nvrtc64_(\d+)_(\d+)\.dll$", base, re.IGNORECASE)
    if m:
        return (int(m.group(1)), int(m.group(2)), base)
    m = re.search(r"libnvrtc\.so\.(\d+)(?:\.(\d+))?", base)
    if m:
        return (int(m.group(1)), int(m.group(2) or 0), base)
    return (0, 0, base)


def _pip_nvrtc_dirs() -> list[str]:
    dirs: list[str] = []
    sub = "bin" if sys.platform == "win32" else "lib"
    try:
        spec = importlib.util.find_spec("nvidia.cuda_nvrtc")
        if spec is not None and spec.submodule_search_locations:
            for root in spec.submodule_search_locations:
                cand = os.path.join(root, sub)
                if os.path.isdir(cand):
                    dirs.append(cand)
    except Exception:
        pass
    site_cand = os.path.join(os.path.dirname(torch.__file__), "..", "nvidia", "cuda_nvrtc", sub)
    if os.path.isdir(site_cand):
        norm = os.path.abspath(site_cand)
        if norm not in dirs:
            dirs.append(norm)
    return dirs


def _cuda_driver_candidates() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("nvcuda.dll",)
    return ("libcuda.so.1", "libcuda.so")


def _nvrtc_lib_candidates() -> tuple[str, ...]:
    if sys.platform == "win32":
        found: list[str] = []
        search_dirs: list[str] = []
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(torch_lib):
            search_dirs.append(torch_lib)
        search_dirs.extend(_pip_nvrtc_dirs())
        for d in search_dirs:
            _register_dll_dir(d)
            found.extend(glob.glob(os.path.join(d, "nvrtc64_*.dll")))
        candidates = sorted(set(found), key=_nvrtc_version_sort_key, reverse=True)
        candidates.extend(["nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll", "nvrtc.dll"])
        return tuple(candidates)
    found_so: list[str] = []
    for d in _pip_nvrtc_dirs():
        found_so.extend(glob.glob(os.path.join(d, "libnvrtc.so*")))
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(torch_lib):
        found_so.extend(glob.glob(os.path.join(torch_lib, "libnvrtc.so*")))
    candidates = sorted(set(found_so), key=_nvrtc_version_sort_key, reverse=True)
    candidates.extend(["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"])
    return tuple(candidates)


def _configure_cuda_driver_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cuCtxGetCurrent.restype = ctypes.c_int
    lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
    lib.cuCtxSetCurrent.restype = ctypes.c_int
    lib.cuModuleLoadDataEx.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.cuModuleLoadDataEx.restype = ctypes.c_int
    lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
    lib.cuModuleUnload.restype = ctypes.c_int
    lib.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    lib.cuModuleGetFunction.restype = ctypes.c_int
    lib.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    lib.cuLaunchKernel.restype = ctypes.c_int
    if hasattr(lib, "cuLaunchKernelEx"):
        lib.cuLaunchKernelEx.argtypes = [
            ctypes.POINTER(_LaunchConfig), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        lib.cuLaunchKernelEx.restype = ctypes.c_int
    return lib


def _configure_nvrtc_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nvrtcCreateProgram.restype = ctypes.c_int
    lib.nvrtcCompileProgram.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.nvrtcCompileProgram.restype = ctypes.c_int
    lib.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetProgramLogSize.restype = ctypes.c_int
    lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetProgramLog.restype = ctypes.c_int
    lib.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetPTXSize.restype = ctypes.c_int
    lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetPTX.restype = ctypes.c_int
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.nvrtcDestroyProgram.restype = ctypes.c_int
    return lib


def _load_shared_lib(names: tuple[str, ...]) -> ctypes.CDLL:
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError(f"Could not load any shared library from {names}")


def _load_cuda_driver_lib() -> ctypes.CDLL:
    global _CUDA_DRIVER_LIB
    if _CUDA_DRIVER_LIB is not None:
        return _CUDA_DRIVER_LIB
    with _LIB_LOCK:
        if _CUDA_DRIVER_LIB is None:
            _CUDA_DRIVER_LIB = _configure_cuda_driver_lib(_load_shared_lib(_cuda_driver_candidates()))
        return _CUDA_DRIVER_LIB


def _load_nvrtc_lib() -> ctypes.CDLL:
    global _NVRTC_LIB
    if _NVRTC_LIB is not None:
        return _NVRTC_LIB
    with _LIB_LOCK:
        if _NVRTC_LIB is None:
            _NVRTC_LIB = _configure_nvrtc_lib(_load_shared_lib(_nvrtc_lib_candidates()))
        return _NVRTC_LIB


def probe_nvrtc_available() -> tuple[bool, str | None]:
    """Probe whether both the CUDA driver library and NVRTC are loadable."""
    try:
        _load_cuda_driver_lib()
        _load_nvrtc_lib()
    except (RuntimeError, OSError, AttributeError) as exc:
        return False, str(exc)
    return True, None


def nvrtc_compile_to_ptx(
    src: str,
    prog_name: str,
    arch: str,
    nvrtc: ctypes.CDLL | None = None,
    *,
    verbose_ptxas: bool = False,
) -> tuple[str, str]:
    """Compile header-free CUDA source to PTX with NVRTC (pure host-side; no GPU needed).

    ``arch`` is e.g. ``"compute_89"`` or ``"compute_120"``.
    Use ``verbose_ptxas`` with a real target such as ``sm_89`` for offline spill reports.
    IEEE-exact: never passes ``--use_fast_math``.
    Returns ``(ptx_text, compile_log)``.
    """
    if re.search(_STATIC_AUDIT_PATTERNS["include_count"], src):
        raise NvrtcDeterministicError("Header-free NVRTC violation: #include directive present")
    lib = nvrtc if nvrtc is not None else _load_nvrtc_lib()
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), prog_name.encode("utf-8"), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed rc={rc}")
    options = [f"--gpu-architecture={arch}".encode()]
    if verbose_ptxas:
        options.append(b"--ptxas-options=-v")
    opts = (ctypes.c_char_p * len(options))(*options)
    rc = lib.nvrtcCompileProgram(prog, len(options), opts)
    log_sz = ctypes.c_size_t(0)
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
    lib.nvrtcGetProgramLog(prog, log_buf)
    log = log_buf.value.decode("utf-8", errors="replace")
    if rc != 0:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
        # NVRTC_ERROR_INVALID_OPTION=5, NVRTC_ERROR_COMPILATION=6,
        # NVRTC_ERROR_BUILTIN_OPERATION_FAILURE=7 are deterministic compile errors;
        # resource failures such as NVRTC_ERROR_OUT_OF_MEMORY (1) remain retryable.
        if rc in (5, 6, 7):
            raise NvrtcDeterministicError(f"nvrtcCompileProgram failed rc={rc}:\n{log}")
        raise RuntimeError(f"nvrtcCompileProgram failed rc={rc}:\n{log}")
    ptx_sz = ctypes.c_size_t(0)
    rc = lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    if rc != 0:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"nvrtcGetPTXSize failed rc={rc}")
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    rc = lib.nvrtcGetPTX(prog, ptx_buf)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    if rc != 0:
        raise RuntimeError(f"nvrtcGetPTX failed rc={rc}")
    ptx_text = ptx_buf.raw.decode("utf-8", errors="replace").rstrip("\x00")
    if verbose_ptxas and not log.strip() and os.environ.get("CUDA_CACHE_DISABLE") != "1":
        # CUDA 13 NVRTC caches real-arch cubins in ~/.nv/ComputeCache and omits ptxas -v output on hits.
        helper = (
            "import json, sys\n"
            "from comfy_kitchen.backends.nvrtc.runtime import nvrtc_compile_to_ptx\n"
            "src, prog, arch = json.loads(sys.stdin.read())\n"
            "ptx, log = nvrtc_compile_to_ptx(src, prog, arch, verbose_ptxas=True)\n"
            "sys.stdout.write(json.dumps([ptx, log]))\n"
        )
        import json as _json

        env = {**os.environ, "CUDA_CACHE_DISABLE": "1"}
        out = subprocess.check_output(
            [sys.executable, "-c", helper],
            input=_json.dumps([src, prog_name, arch]),
            env=env,
            text=True,
        )
        ptx_text, log = _json.loads(out)
    return ptx_text, log


class NvrtcModuleRuntime:
    """Lazy header-free NVRTC compiler and driver launcher cached per CUDA device."""

    def __init__(
        self,
        device_index: int,
        src: str,
        kernel_names: tuple[str, ...],
        prog_name: str = "comfy_kitchen_nvrtc.cu",
        *,
        strict_zero_spill: bool = True,
        allow_pdl: bool = False,
        arch_suffix: str = "",
    ) -> None:
        self.src = src
        self.kernel_names = tuple(kernel_names)
        self.prog_name = prog_name
        if not isinstance(allow_pdl, bool) or not isinstance(strict_zero_spill, bool):
            raise TypeError("allow_pdl and strict_zero_spill must be booleans")
        if arch_suffix not in ("", "a"):
            raise ValueError("arch_suffix must be empty or 'a'")
        self.static_audit = static_audit_nvrtc_source(src, allow_pdl=allow_pdl)
        if not self.static_audit["header_free"]:
            raise NvrtcDeterministicError("Header-free NVRTC violation: #include directive present")
        if not self.static_audit["clean"]:
            raise NvrtcDeterministicError(f"NVRTC static audit failed: {self.static_audit}")

        self.device_index = int(device_index)
        self.cu = _load_cuda_driver_lib()
        self.nvrtc = _load_nvrtc_lib()

        with torch.cuda.device(self.device_index):
            # Force primary CUDA context binding on the calling thread (mem_get_info
            # hits the CUDA runtime API even when the PyTorch caching allocator is warm).
            _ = torch.cuda.mem_get_info(self.device_index)
            ctx = ctypes.c_void_p()
            rc_ctx = self.cu.cuCtxGetCurrent(ctypes.byref(ctx))
            if rc_ctx != 0 or not ctx.value:
                raise RuntimeError(
                    f"CUDA primary context is not current on device {self.device_index} (rc={rc_ctx})"
                )
            self._ctx = ctx

            major, minor = torch.cuda.get_device_capability(self.device_index)
            self.allow_pdl = allow_pdl and major >= 9 and hasattr(self.cu, "cuLaunchKernelEx")
            if allow_pdl and not self.allow_pdl:
                src = _PDL_OP.sub("", src)
            target = f"{major}{minor}"
            targets = (target + "a", target) if arch_suffix and major >= 9 else (target,)
            with allocation_context():
                for candidate in targets:
                    try:
                        self._compile_target(src, candidate)
                        break
                    except _UnsupportedTargetError:
                        if candidate == target:
                            raise
                try:
                    self._bind_functions()
                    if strict_zero_spill and not self.jit_info_log.strip():
                        # Driver ComputeCache hits return an empty JIT log without running ptxas.
                        # Bypass the cache once with a PTX comment so the spill audit inspects real ptxas output.
                        self.cu.cuModuleUnload(self.module)
                        self.module = ctypes.c_void_p(0)
                        nonce_ptx = f"{self.ptx_text}\n// spill_audit={uuid.uuid4().hex}\n".encode() + b"\x00"
                        self.jit_info_log, self.module = self._load_ptx_with_jit_log(nonce_ptx)
                        self._bind_functions()
                    if strict_zero_spill and not self.jit_info_log.strip():
                        # Some Windows WDDM CUDA 13.4+ drivers leave CU_JIT_INFO_LOG_BUFFER empty even on
                        # cache misses; fall back to NVRTC real-arch ptxas -v output for the spill audit.
                        _, self.jit_info_log = nvrtc_compile_to_ptx(
                            src, self.prog_name, self.arch, nvrtc=self.nvrtc, verbose_ptxas=True
                        )
                    self.spill_audit_verified = verify_spill_log(
                        self.jit_info_log, self.kernel_names, strict_zero_spill=strict_zero_spill
                    )
                    self.max_spill_bytes = parse_max_spill_bytes(self.jit_info_log)
                except Exception:
                    if self.module.value:
                        self.cu.cuModuleUnload(self.module)
                        self.module = ctypes.c_void_p(0)
                    raise

    def _bind_functions(self) -> None:
        self.funcs: dict[str, ctypes.c_void_p] = {}
        for name in self.kernel_names:
            fn = ctypes.c_void_p()
            rc_fn = self.cu.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode("utf-8"))
            if rc_fn == 500:  # CUDA_ERROR_NOT_FOUND
                raise NvrtcDeterministicError(f"cuModuleGetFunction({name}) not found rc={rc_fn}")
            if rc_fn != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc_fn}")
            self.funcs[name] = fn

    def _compile_target(self, src: str, target: str) -> None:
        self.arch = f"sm_{target}"
        try:
            self.ptx_text, self.compile_log = nvrtc_compile_to_ptx(
                src, self.prog_name, f"compute_{target}", nvrtc=self.nvrtc
            )
        except NvrtcDeterministicError as exc:
            if target.endswith("a"):
                raise _UnsupportedTargetError(str(exc)) from exc
            raise
        self.ptx_bytes = self.ptx_text.encode("utf-8") + b"\x00"
        self.ptx_audit = audit_ptx_text(self.ptx_text, allow_pdl=self.allow_pdl)
        self.f2i_f16_count = self.ptx_audit["f2i_f16_count"]
        if any(self.ptx_audit.values()):
            raise NvrtcDeterministicError(f"NVRTC PTX audit failed: {self.ptx_audit}")
        self._pdl_consumers = set()
        if self.allow_pdl:
            for entry in re.split(r"\.entry\s+", self.ptx_text)[1:]:
                if "griddepcontrol.wait" in entry:
                    self._pdl_consumers.add(entry.split("(", 1)[0].strip())
        self.jit_info_log, self.module = self._load_ptx_with_jit_log(self.ptx_bytes)

    def _load_ptx_with_jit_log(self, ptx: bytes) -> tuple[str, ctypes.c_void_p]:
        # CU_JIT_INFO_LOG_BUFFER=3, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES=4,
        # CU_JIT_ERROR_LOG_BUFFER=5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES=6,
        # CU_JIT_LOG_VERBOSE=12
        info_sz = 262144
        err_sz = 65536
        info_buf = ctypes.create_string_buffer(info_sz)
        err_buf = ctypes.create_string_buffer(err_sz)
        opt_keys = (ctypes.c_int * 5)(3, 4, 5, 6, 12)
        opt_vals = (ctypes.c_void_p * 5)(
            ctypes.cast(info_buf, ctypes.c_void_p),
            ctypes.c_void_p(info_sz),
            ctypes.cast(err_buf, ctypes.c_void_p),
            ctypes.c_void_p(err_sz),
            ctypes.c_void_p(1),
        )
        mod = ctypes.c_void_p()
        rc = self.cu.cuModuleLoadDataEx(
            ctypes.byref(mod),
            ctypes.c_char_p(ptx),
            ctypes.c_uint(5),
            opt_keys,
            opt_vals,
        )
        if rc != 0:
            err_log = err_buf.value.decode("utf-8", errors="replace").strip()
            msg = f"cuModuleLoadDataEx failed rc={rc}"
            if err_log:
                msg = f"{msg}:\n{err_log}"
            if rc in (209, 218, 222):  # no binary, invalid PTX, unsupported PTX version
                raise _UnsupportedTargetError(msg)
            raise RuntimeError(msg)
        return info_buf.value.decode("utf-8", errors="replace"), mod

    def launch(
        self,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        stream_ptr: int | None = None,
        shared_mem_bytes: int = 0,
        *,
        pdl_consumer: bool = False,
    ) -> None:
        with torch.cuda.device(self.device_index):
            prev_ctx = ctypes.c_void_p()
            switched_ctx = False
            if getattr(self, "_ctx", None) is not None and self._ctx.value:
                rc_get = self.cu.cuCtxGetCurrent(ctypes.byref(prev_ctx))
                if rc_get != 0:
                    raise RuntimeError(f"cuCtxGetCurrent failed rc={rc_get}")
                if prev_ctx.value != self._ctx.value:
                    rc_set = self.cu.cuCtxSetCurrent(self._ctx)
                    if rc_set != 0:
                        raise RuntimeError(f"cuCtxSetCurrent failed rc={rc_set}")
                    switched_ctx = True
            primary_exc: BaseException | None = None
            try:
                use_pdl = pdl_consumer and self.allow_pdl
                if stream_ptr is None or use_pdl:
                    current = int(torch.cuda.current_stream(self.device_index).cuda_stream)
                    if stream_ptr is None:
                        stream_ptr = current
                    # Only the current stream has a known capture state and producer ordering.
                    use_pdl = use_pdl and stream_ptr == current and not torch.cuda.is_current_stream_capturing()
                arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
                if use_pdl:
                    if name not in self._pdl_consumers:
                        raise NvrtcDeterministicError(f"PDL consumer {name} lacks a dependency wait")
                    attr = _LaunchAttribute(_CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION)
                    attr.value[0] = 1
                    dims = ctypes.c_uint * 3
                    config = _LaunchConfig(dims(*grid), dims(*block), shared_mem_bytes, stream_ptr, ctypes.pointer(attr), 1)
                    rc = self.cu.cuLaunchKernelEx(ctypes.byref(config), self.funcs[name], arr, None)
                else:
                    rc = self.cu.cuLaunchKernel(
                        self.funcs[name], *grid, *block, shared_mem_bytes, ctypes.c_void_p(stream_ptr), arr, None
                    )
                if rc != 0:
                    raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")
            except BaseException as exc:
                primary_exc = exc
                raise
            finally:
                if switched_ctx:
                    rc_rest = self.cu.cuCtxSetCurrent(prev_ctx)
                    if rc_rest != 0 and primary_exc is None:
                        raise RuntimeError(f"cuCtxSetCurrent restore failed rc={rc_rest}")

    def audit_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "arch": self.arch,
            "allow_pdl": self.allow_pdl,
            "prog_name": self.prog_name,
            "header_free": "#include" not in self.src,
            "include_count": self.src.count("#include"),
            "max_spill_bytes": self.max_spill_bytes,
            "spill_audit_verified": self.spill_audit_verified,
            "f2i_f16_count": self.f2i_f16_count,
            "kernels": list(self.kernel_names),
        }
        stats.update({k: v for k, v in self.static_audit.items() if k.endswith("_count") and k not in stats})
        stats.update({k: v for k, v in self.ptx_audit.items() if k not in stats})
        return stats


@lru_cache
def _toolchain_versions(cu, nvrtc) -> tuple[int, int, int, bool]:
    driver, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    if cu.cuDriverGetVersion(ctypes.byref(driver)) or nvrtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)):
        raise RuntimeError("Could not determine CUDA driver and NVRTC versions")
    return driver.value, major.value, minor.value, hasattr(cu, "cuLaunchKernelEx")


_MODULE_CACHE: dict[tuple, NvrtcModuleRuntime] = {}
_MODULE_ERROR_CACHE: dict[tuple, str] = {}
_MODULE_LOCK = threading.Lock()


def resolve_cuda_device_index(device: torch.device | int | None = None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    return device.index if device.index is not None else torch.cuda.current_device()


def get_nvrtc_module(
    module_key: str,
    src: str,
    kernel_names: tuple[str, ...],
    prog_name: str,
    device: torch.device | int | None = None,
    *,
    strict_zero_spill: bool = True,
    allow_pdl: bool = False,
    arch_suffix: str = "",
) -> NvrtcModuleRuntime:
    """Cache successful target probes and deterministic failures by device, toolchain and policy."""
    dev_idx = resolve_cuda_device_index(device)
    kernel_names_key = tuple(kernel_names)
    versions = _toolchain_versions(_load_cuda_driver_lib(), _load_nvrtc_lib())
    capability = torch.cuda.get_device_capability(dev_idx)
    cache_key = (module_key, dev_idx, kernel_names_key, src, capability, versions, arch_suffix, allow_pdl, strict_zero_spill)
    rt = _MODULE_CACHE.get(cache_key)
    if rt is not None:
        return rt
    cached_err = _MODULE_ERROR_CACHE.get(cache_key)
    if cached_err is not None:
        raise NvrtcDeterministicError(cached_err)
    with _MODULE_LOCK:
        rt = _MODULE_CACHE.get(cache_key)
        if rt is not None:
            return rt
        cached_err = _MODULE_ERROR_CACHE.get(cache_key)
        if cached_err is not None:
            raise NvrtcDeterministicError(cached_err)
        try:
            rt = NvrtcModuleRuntime(
                dev_idx,
                src=src,
                kernel_names=kernel_names,
                prog_name=prog_name,
                allow_pdl=allow_pdl,
                arch_suffix=arch_suffix,
                strict_zero_spill=strict_zero_spill,
            )
        except NvrtcDeterministicError as exc:
            # Cache only deterministic source/compile/audit/missing-symbol errors;
            # transient driver errors (e.g. OOM rc=2) must remain retryable.
            _MODULE_ERROR_CACHE[cache_key] = str(exc)
            raise
        _MODULE_CACHE[cache_key] = rt
        return rt


def resolve_prefetch_ring_ptr(
    device: torch.device | int | None,
    ring_ptr: int | None = None,
) -> int:
    """Resolve the device PrefetchRingState pointer (0 if unavailable or explicitly 0)."""
    if ring_ptr is not None:
        return int(ring_ptr)
    from comfy_kitchen import prefetch_ring

    return prefetch_ring.consumer_state_ptr(device)


def assert_same_cuda_device(*tensors: torch.Tensor | None) -> torch.device:
    """Verify all non-None tensors reside on the same CUDA device and return it."""
    dev: torch.device | None = None
    for t in tensors:
        if t is None:
            continue
        if not t.is_cuda:
            raise ValueError(f"Expected CUDA tensor, got {t.device}")
        if dev is None:
            dev = t.device
        elif t.device != dev:
            raise ValueError(f"All CUDA tensors must be on the same device: got {dev} and {t.device}")
    if dev is None:
        raise ValueError("Expected at least one CUDA tensor")
    return dev


def safe_int(value: Any, param: str) -> tuple[int | None, ValidationResult | None]:
    """Safely coerce an integer kwarg inside a constraint ``call_rule``."""
    if value is None or isinstance(value, bool):
        return None, ValidationResult.fail(param, f"must be an integer, got {value!r}")
    try:
        return int(value), None
    except (TypeError, ValueError):
        return None, ValidationResult.fail(param, f"must be an integer, got {value!r}")


__all__ = [
    "NvrtcModuleRuntime",
    "assert_same_cuda_device",
    "audit_ptx_text",
    "get_nvrtc_module",
    "nvrtc_compile_to_ptx",
    "parse_max_spill_bytes",
    "probe_nvrtc_available",
    "resolve_cuda_device_index",
    "resolve_prefetch_ring_ptr",
    "safe_int",
    "static_audit_nvrtc_source",
    "verify_spill_log",
]
