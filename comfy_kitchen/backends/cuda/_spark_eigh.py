"""Opt-in FP32 grouped-key solver. Only bind the cuSOLVER already loaded by torch.

PyTorch 2.10's FP32 eigh dispatch uses one syevj per matrix for n=128.
XsyevBatched solves the entire packed batch, including all eigenvectors, in
one library call. The basis can change sign or rotate. Never infer routing
equivalence from a small residual.
"""
import ctypes as ct
import logging
import os
import sys
import threading
from collections import Counter
from functools import cache

import torch

API_VERSION = 1
_state = threading.local()
_log = logging.getLogger(__name__)


def counts():
    """Thread-local completed dispatches, for scoped benchmark deltas."""
    return dict(getattr(_state, "counts", {}))


class _UnavailableError(Exception):
    pass


def _check(status):
    if status:
        raise _UnavailableError(f"cuSOLVER status {status}")


def _linked_library(paths, torch_lib):
    """Match the loaded solver to the CUDA linalg dependency of this torch.

    dlsym on a library handle searches that object's dependency tree. Resolve
    common symbols through the torch handle, then compare their addresses with
    those from each loaded cuSOLVER. Never choose by filename/version or open
    a new CUDA library when the provider is ambiguous.
    """
    mode = os.RTLD_NOLOAD | os.RTLD_LOCAL

    def identity(lib):
        return tuple(ct.cast(getattr(lib, name), ct.c_void_p).value
                     for name in ("cusolverDnCreate", "cusolverDnSetStream"))

    # Official Linux wheels load linalg lazily; non-split builds link cuSOLVER
    # through libtorch_cuda. Prefer the actual loaded linalg library.
    for name in ("libtorch_cuda_linalg.so", "libtorch_cuda.so"):
        try:
            owner = ct.CDLL(os.path.join(torch_lib, name), mode=mode)
        except OSError:
            continue
        try:
            target = identity(owner)
        except AttributeError as exc:
            raise _UnavailableError(f"{name} has no dynamic cuSOLVER dependency") from exc
        break
    else:
        raise _UnavailableError("no loaded PyTorch CUDA linalg library")

    matches = {}
    for path in sorted(paths):
        try:
            lib = ct.CDLL(path, mode=mode)
            if identity(lib) == target:
                matches[lib._handle] = lib
        except (OSError, AttributeError):
            continue
    if len(matches) != 1 or None in target:
        raise _UnavailableError(
            f"{name}: expected one matching loaded cuSOLVER provider, found {len(matches)}")
    return next(iter(matches.values()))


@cache
def _library():
    if sys.platform != "linux" or not hasattr(os, "RTLD_NOLOAD"):
        return None
    try:
        paths = set()
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
            for line in maps:
                fields = line.split(None, 5)
                if len(fields) == 6:
                    path = fields[5].strip()
                    name = os.path.basename(path)
                    if path.startswith("/") and (name == "libcusolver.so" or name.startswith("libcusolver.so.")):
                        paths.add(path)
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        lib = _linked_library(paths, torch_lib)
        p, i, n, z = ct.c_void_p, ct.c_int, ct.c_int64, ct.c_size_t
        common = [p, p, i, i, n, i, p, n, i, p, i]
        for name, args in {
            "Create": [ct.POINTER(p)], "Destroy": [p], "SetStream": [p, p],
            "CreateParams": [ct.POINTER(p)], "DestroyParams": [p],
            "XsyevBatched_bufferSize": [*common, ct.POINTER(z), ct.POINTER(z), n],
            "XsyevBatched": [*common, p, z, p, z, p, n],
        }.items():
            fn = getattr(lib, "cusolverDn" + name)
            fn.argtypes, fn.restype = args, i
        _log.info("Spark basis resolved PyTorch cuSOLVER provider: %s", lib._name)
        return lib
    except (OSError, AttributeError, _UnavailableError) as exc:
        _log.warning("Spark basis cuSOLVER discovery failed: %s", exc)
        return None


class _Solver:
    """One handle per thread and device. Workspaces and inputs never escape a solve."""

    def __init__(self, lib):
        self.lib = lib
        self.handle, self.params = ct.c_void_p(), ct.c_void_p()
        _check(lib.cusolverDnCreate(ct.byref(self.handle)))
        _check(lib.cusolverDnCreateParams(ct.byref(self.params)))

    def __del__(self):
        if self.params:
            self.lib.cusolverDnDestroyParams(self.params)
        if self.handle:
            self.lib.cusolverDnDestroy(self.handle)

    def solve(self, gram, rank):
        batch, n, _ = gram.shape
        _check(self.lib.cusolverDnSetStream(self.handle, torch.cuda.current_stream().cuda_stream))
        # Column-major, lower triangle, compute vectors. Clone even for a
        # transposed input: cuSOLVER overwrites A and a retry needs the original.
        a = gram.mT.clone(memory_format=torch.contiguous_format)
        w = gram.new_empty((batch, n))
        info = gram.new_empty((batch,), dtype=torch.int32)
        # CUSOLVER_EIG_MODE_VECTOR=1, CUBLAS_FILL_MODE_LOWER=0, CUDA_R_32F=0.
        args = (self.handle, self.params, 1, 0, n, 0, a.data_ptr(), n, 0, w.data_ptr(), 0)
        gpu, cpu = ct.c_size_t(), ct.c_size_t()
        _check(self.lib.cusolverDnXsyevBatched_bufferSize(
            *args, ct.byref(gpu), ct.byref(cpu), batch))
        work = gram.new_empty(gpu.value, dtype=torch.uint8)
        host = torch.empty(cpu.value, dtype=torch.uint8, device="cpu")
        from . import _spark_profile_range

        with _spark_profile_range("batched_solve"):
            _check(self.lib.cusolverDnXsyevBatched(
                *args, work.data_ptr(), gpu.value, host.data_ptr(), cpu.value, info.data_ptr(), batch))
        with _spark_profile_range("basis_check"):
            # One host decision for all heads, after device checks. Keeps both
            # workspaces alive through completion. This path is not capture-safe.
            if not bool(_valid(gram, w, a.mT, info, rank)):
                raise _UnavailableError("convergence, order or eigenpair check failed")
        return a.mT


def _valid_heads(gram, w, vectors, info, rank):
    # Check the consumed eigenpairs independently of TF32 matmul settings.
    # Gram is symmetric by construction. A degenerate or unresolved rank cut
    # is accepted: grouping consumes only an orthonormal basis of a top-rank
    # invariant subspace, any such basis is as valid as the PyTorch result
    # (which chooses an equally arbitrary one), and a Gram matrix of rank
    # below the cut (few distinct key directions, zero or constant keys) has
    # no gap by construction.
    v = vectors[..., -rank:].double()
    residual = torch.bmm(gram.double(), v) - v * w[:, None, -rank:]
    orth = torch.bmm(v.mT, v) - torch.eye(rank, dtype=v.dtype, device=v.device)
    scale = w[:, -1]
    return ((info == 0) & torch.isfinite(w).all(dim=1) & (w[:, 1:] >= w[:, :-1]).all(dim=1)
            & (residual.norm(dim=(1, 2)) <= 2e-5 * scale)
            & (orth.norm(dim=(1, 2)) <= 2e-5))


def _valid(gram, w, vectors, info, rank):
    # A rejected head triggers the reference solver for the whole batch.
    return _valid_heads(gram, w, vectors, info, rank).all()


def candidate(gram, rank):
    if not hasattr(_state, "counts"):
        _state.counts = Counter()
    try:
        if (gram.device.type != "cuda" or gram.dtype != torch.float32 or gram.requires_grad
                or gram.ndim != 3 or gram.shape[1:] != (128, 128)
                or not 1 < len(gram) <= 65535 or rank != 16 or torch.version.hip
                or torch.are_deterministic_algorithms_enabled()):
            raise _UnavailableError("unsupported input or deterministic mode")
        with torch.cuda.device(gram.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("grouped Spark basis computation cannot be captured")
            lib = _library()
            if lib is None:
                raise _UnavailableError("no compatible PyTorch-linked cuSOLVER with XsyevBatched")
            if not hasattr(_state, "solvers"):
                _state.solvers = {}
            key = (os.getpid(), gram.device)
            if key not in _state.solvers:
                _state.solvers[key] = _Solver(lib)
            result = _state.solvers[key].solve(gram, rank)
    except _UnavailableError as exc:
        _state.counts["fallback"] += 1
        if _state.counts["fallback"] == 1:
            _log.warning("Spark basis falling back to torch.linalg.eigh: %s", exc)
        return None
    _state.counts["batched"] += 1
    if _state.counts["batched"] == 1:
        _log.info("Spark basis using cuSOLVER XsyevBatched v%d", API_VERSION)
    return result
