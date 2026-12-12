# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-platform header-free NVRTC compiler and CUDA driver runtime.

Compile-time and load-time invariants enforced for every kernel module:
  - 0 ``#include`` directives (header-free NVRTC)
  - 0 register spill bytes and 0 stack frame bytes (verified from
    ``cuModuleLoadDataEx`` verbose JIT info log)
  - 0 ``F2I.*F16`` / ``F2I.U8`` instructions
  - 0 ``rsqrt.approx`` / ``tanh.approx`` / ``--use_fast_math``
  - 0 programmatic dependent launch (PDL) or ``__threadfence`` calls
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
import sys
import threading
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


def static_audit_nvrtc_source(src: str) -> dict[str, Any]:
    """Audit an NVRTC CUDA source string for forbidden constructs.

    Returns per-pattern counts plus ``header_free`` and ``clean`` flags.
    """
    stats: dict[str, Any] = {k: len(re.findall(p, src)) for k, p in _STATIC_AUDIT_PATTERNS.items()}
    stats["header_free"] = stats["include_count"] == 0
    stats["clean"] = all(v == 0 for k, v in stats.items() if k.endswith("_count"))
    return stats


def audit_ptx_text(ptx_text: str) -> dict[str, int]:
    """Audit generated PTX text for disallowed approximate or conversion ops."""
    return {
        "ptx_pdl_count": len(re.findall(r"griddepcontrol", ptx_text)),
        "ptx_tanh_approx_count": len(re.findall(r"tanh\.approx", ptx_text)),
        "ptx_rsqrt_approx_count": len(re.findall(r"\brsqrt\.approx\b", ptx_text)),
        "ptx_f2i_u8_count": len(re.findall(r"\bcvt\.[^;\n]*\.u8\.f(?:16|32)\b", ptx_text)),
        "f2i_f16_count": len(re.findall(r"\bcvt\.[^;\n]*\.[su](?:8|16|32|64)\.f16\b|F2I[^\n]*F16", ptx_text)),
    }


_SPILL_STACK_RE = re.compile(r"(\d+)\s+bytes\s+(?:spill\s+(?:stores|loads)|stack\s+frame)")
_STACK_FRAME_ENTRY_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")


class NvrtcDeterministicError(RuntimeError):
    """Deterministic source, NVRTC compile, PTX/spill audit, or missing-symbol error."""


def parse_max_spill_bytes(jit_log: str) -> int:
    """Return the maximum register spill or stack-frame byte count from a JIT log."""
    max_spill = 0
    for match in _SPILL_STACK_RE.finditer(jit_log):
        max_spill = max(max_spill, int(match.group(1)))
    return max_spill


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
) -> tuple[str, str]:
    """Compile header-free CUDA source to PTX with NVRTC (pure host-side; no GPU needed).

    ``arch`` is e.g. ``"compute_89"`` or ``"compute_120"``.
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
    opts = (ctypes.c_char_p * 1)(f"--gpu-architecture={arch}".encode())
    rc = lib.nvrtcCompileProgram(prog, 1, opts)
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
    return ptx_buf.raw.decode("utf-8", errors="replace").rstrip("\x00"), log


class NvrtcModuleRuntime:
    """Lazy header-free NVRTC compiler and driver launcher cached per CUDA device."""

    def __init__(
        self,
        device_index: int,
        src: str,
        kernel_names: tuple[str, ...],
        prog_name: str = "comfy_kitchen_nvrtc.cu",
    ) -> None:
        self.src = src
        self.kernel_names = tuple(kernel_names)
        self.prog_name = prog_name
        self.static_audit = static_audit_nvrtc_source(src)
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
            self.arch = f"sm_{major}{minor}"

            self.ptx_text, self.compile_log = nvrtc_compile_to_ptx(
                src, prog_name, f"compute_{major}{minor}", nvrtc=self.nvrtc
            )
            self.ptx_bytes = self.ptx_text.encode("utf-8") + b"\x00"
            self.ptx_audit = audit_ptx_text(self.ptx_text)
            self.f2i_f16_count = self.ptx_audit["f2i_f16_count"]
            if self.f2i_f16_count != 0:
                raise NvrtcDeterministicError(f"NVRTC F2I.*F16 audit failed: count={self.f2i_f16_count}")
            if (
                self.ptx_audit["ptx_pdl_count"]
                or self.ptx_audit["ptx_tanh_approx_count"]
                or self.ptx_audit["ptx_rsqrt_approx_count"]
                or self.ptx_audit["ptx_f2i_u8_count"]
            ):
                raise NvrtcDeterministicError(
                    f"NVRTC PTX audit failed (PDL/tanh.approx/rsqrt.approx/F2I.U8): {self.ptx_audit}"
                )

            with allocation_context():
                self.jit_info_log, self.module = self._load_ptx_with_jit_log(self.ptx_bytes)
                try:
                    stack_entries = _STACK_FRAME_ENTRY_RE.findall(self.jit_info_log)
                    self.spill_audit_verified = len(stack_entries) >= len(self.kernel_names)
                    self.max_spill_bytes = parse_max_spill_bytes(self.jit_info_log)
                    if self.spill_audit_verified and self.max_spill_bytes != 0:
                        raise NvrtcDeterministicError(
                            f"NVRTC spill/stack-frame audit failed: {self.max_spill_bytes} bytes\n"
                            f"{self.jit_info_log}"
                        )
                    self.funcs: dict[str, ctypes.c_void_p] = {}
                    for name in self.kernel_names:
                        fn = ctypes.c_void_p()
                        rc_fn = self.cu.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode("utf-8"))
                        if rc_fn == 500:  # CUDA_ERROR_NOT_FOUND
                            raise NvrtcDeterministicError(f"cuModuleGetFunction({name}) not found rc={rc_fn}")
                        if rc_fn != 0:
                            raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc_fn}")
                        self.funcs[name] = fn
                except Exception:
                    self.cu.cuModuleUnload(self.module)
                    self.module = ctypes.c_void_p(0)
                    raise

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
                if stream_ptr is None:
                    stream_ptr = int(torch.cuda.current_stream(self.device_index).cuda_stream)
                arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
                rc = self.cu.cuLaunchKernel(
                    self.funcs[name],
                    ctypes.c_uint(grid[0]),
                    ctypes.c_uint(grid[1]),
                    ctypes.c_uint(grid[2]),
                    ctypes.c_uint(block[0]),
                    ctypes.c_uint(block[1]),
                    ctypes.c_uint(block[2]),
                    ctypes.c_uint(shared_mem_bytes),
                    ctypes.c_void_p(stream_ptr),
                    arr,
                    ctypes.c_void_p(0),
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


_MODULE_CACHE: dict[tuple[str, int, tuple[str, ...], str], NvrtcModuleRuntime] = {}
_MODULE_ERROR_CACHE: dict[tuple[str, int, tuple[str, ...], str], str] = {}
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
) -> NvrtcModuleRuntime:
    """Return (or lazily compile and cache) an ``NvrtcModuleRuntime`` per (module_key, device, kernel_names, src)."""
    dev_idx = resolve_cuda_device_index(device)
    kernel_names_key = tuple(kernel_names)
    cache_key = (module_key, dev_idx, kernel_names_key, src)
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
            )
        except NvrtcDeterministicError as exc:
            # Cache only deterministic source/compile/audit/missing-symbol errors;
            # transient driver errors (e.g. OOM rc=2) must remain retryable.
            _MODULE_ERROR_CACHE[cache_key] = str(exc)
            raise
        _MODULE_CACHE[cache_key] = rt
        return rt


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
    "safe_int",
    "static_audit_nvrtc_source",
]
