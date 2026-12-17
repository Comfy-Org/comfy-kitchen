# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and live CUDA tests for the cross-platform header-free NVRTC runtime."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from unittest import mock

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends.nvrtc import (
    NvrtcModuleRuntime,
    audit_ptx_text,
    get_nvrtc_module,
    nvrtc_compile_to_ptx,
    parse_max_spill_bytes,
    probe_nvrtc_available,
    register_nvrtc_op,
    runtime as nvrtc_rt,
    safe_int,
    static_audit_nvrtc_source,
)
from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint
from comfy_kitchen.registry import registry

_SIMPLE_VECTOR_ADD_SRC = r"""
typedef int int32_t;
extern "C" __global__ void __launch_bounds__(256, 2) ck_test_vec_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int32_t n
) {
    int32_t idx = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        out[idx] = __fadd_rn(a[idx], b[idx]);
    }
}
"""


def test_nvrtc_backends_registered_and_prioritized() -> None:
    backends = ck.list_backends()
    assert "nvrtc_cpu" in backends
    assert backends["nvrtc_cpu"]["available"] is True
    assert "nvrtc_cuda" in backends
    assert "nvrtc_cuda" in registry._priority
    assert "nvrtc_cpu" in registry._priority
    assert registry._priority.index("nvrtc_cuda") < registry._priority.index("nvrtc_cpu")


def test_register_nvrtc_op_enforces_strict_device_separation() -> None:
    with pytest.raises(ValueError, match="nvrtc_cpu"):
        register_nvrtc_op(
            "_invalid_cpu_op",
            cpu_fn=lambda x: x,
            cpu_constraints=FunctionConstraints(
                params={"x": ParamConstraint(dtypes=frozenset({torch.float32}))},
                default_devices={"cpu", "cuda"},
            ),
        )

    with pytest.raises(ValueError, match="nvrtc_cuda"):
        register_nvrtc_op(
            "_invalid_cuda_op",
            cuda_fn=lambda x: x,
            cuda_constraints=FunctionConstraints(
                params={"x": ParamConstraint(dtypes=frozenset({torch.float32}))},
                default_devices={"cpu"},
            ),
        )


def test_cross_platform_library_discovery_and_version_sort() -> None:
    assert nvrtc_rt._nvrtc_version_sort_key("nvrtc64_130_0.dll") > nvrtc_rt._nvrtc_version_sort_key(
        "nvrtc64_120_0.dll"
    )
    assert nvrtc_rt._nvrtc_version_sort_key("libnvrtc.so.13.1") > nvrtc_rt._nvrtc_version_sort_key(
        "libnvrtc.so.12.4"
    )
    assert nvrtc_rt._nvrtc_version_sort_key("libnvrtc.so.12.4") > nvrtc_rt._nvrtc_version_sort_key("libnvrtc.so")

    with mock.patch.object(sys, "platform", "win32"):
        assert nvrtc_rt._cuda_driver_candidates() == ("nvcuda.dll",)
        with mock.patch.object(os.path, "isdir", return_value=True), mock.patch.object(
            nvrtc_rt.glob,
            "glob",
            return_value=[r"C:\torch\lib\nvrtc64_120_0.dll", r"C:\torch\lib\nvrtc64_130_0.dll"],
        ), mock.patch.object(nvrtc_rt, "_register_dll_dir") as reg_mock:
            cands = nvrtc_rt._nvrtc_lib_candidates()
            assert cands[0].endswith("nvrtc64_130_0.dll")
            assert cands[1].endswith("nvrtc64_120_0.dll")
            assert "nvrtc64_130_0.dll" in cands
            assert reg_mock.called

    with mock.patch.object(sys, "platform", "linux"):
        assert nvrtc_rt._cuda_driver_candidates() == ("libcuda.so.1", "libcuda.so")


def test_register_dll_dir_deduplicates() -> None:
    saved = dict(nvrtc_rt._ADDED_DLL_DIRS)
    nvrtc_rt._ADDED_DLL_DIRS.clear()
    calls: list[str] = []

    def _fake_add_dll_dir(p: str) -> str:
        calls.append(p)
        return p

    try:
        with mock.patch.object(os, "add_dll_directory", side_effect=_fake_add_dll_dir, create=True):
            nvrtc_rt._register_dll_dir("/tmp/fake_nvrtc_dir")
            nvrtc_rt._register_dll_dir("/tmp/fake_nvrtc_dir")
            assert len(calls) == 1
    finally:
        nvrtc_rt._ADDED_DLL_DIRS.clear()
        nvrtc_rt._ADDED_DLL_DIRS.update(saved)


def test_probe_nvrtc_available_catches_loader_errors() -> None:
    for exc_cls in (RuntimeError, OSError, AttributeError):
        with mock.patch.object(nvrtc_rt, "_load_cuda_driver_lib", side_effect=exc_cls("missing")):
            ok, reason = probe_nvrtc_available()
            assert ok is False
            assert "missing" in (reason or "")


def test_static_and_ptx_audit_guards() -> None:
    clean = static_audit_nvrtc_source(_SIMPLE_VECTOR_ADD_SRC)
    assert clean["header_free"] is True
    assert clean["clean"] is True

    dirty_cases = [
        ("#include <cuda_fp16.h>\n", "include_count"),
        ("asm volatile(\"griddepcontrol.wait;\");", "pdl_count"),
        ("asm volatile(\"ulea r0, r1, r2;\");", "ulea_count"),
        ("// --use_fast_math", "fast_math_count"),
        ("float y = __expf(x);", "fast_expf_count"),
        ("float y = __tanhf(x);", "tanh_approx_count"),
        ("uint8_t b = __float2uchar(x);", "f2i_u8_count"),
        ("__threadfence();", "threadfence_count"),
    ]
    for snippet, key in dirty_cases:
        res = static_audit_nvrtc_source(snippet)
        assert res[key] >= 1, f"Expected {key} >= 1 for {snippet!r}"
        assert res["clean"] is False

    ptx_dirty = (
        "griddepcontrol.wait;\n"
        "tanh.approx.f32 %f1, %f2;\n"
        "rsqrt.approx.f32 %f3, %f4;\n"
        "cvt.rni.u8.f32 %r1, %f1;\n"
        "cvt.rni.s32.f16 %r2, %h1;\n"
    )
    ptx_stats = audit_ptx_text(ptx_dirty)
    assert ptx_stats["ptx_pdl_count"] == 1
    assert ptx_stats["ptx_tanh_approx_count"] == 1
    assert ptx_stats["ptx_rsqrt_approx_count"] == 1
    assert ptx_stats["ptx_f2i_u8_count"] == 1
    assert ptx_stats["f2i_f16_count"] == 1


def test_parse_max_spill_bytes_detects_spills_and_stack_frames() -> None:
    clean_log = "ptxas info : Used 24 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
    assert parse_max_spill_bytes(clean_log) == 0

    spill_log = "ptxas info : Used 64 registers, 0 bytes stack frame, 16 bytes spill stores, 32 bytes spill loads"
    assert parse_max_spill_bytes(spill_log) == 32

    frame_log = "ptxas info : Used 48 registers, 128 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
    assert parse_max_spill_bytes(frame_log) == 128


def test_safe_int_validation_result_arity() -> None:
    val, err = safe_int(7, "top_k")
    assert val == 7
    assert err is None

    for bad in (None, True, False, "abc", 1.5 if False else object()):
        val, err = safe_int(bad, "top_k")
        assert val is None
        assert err is not None
        assert err.success is False
        assert err.failed_param == "top_k"
        assert "must be an integer" in (err.failure_reason or "")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_live_cuda_compile_audit_launch_and_unload_on_failure() -> None:
    ok, reason = probe_nvrtc_available()
    assert ok, f"NVRTC probe failed on CUDA host: {reason}"

    # Host-side PTX compile check (including Blackwell target compute_120)
    ptx, _ = nvrtc_compile_to_ptx(_SIMPLE_VECTOR_ADD_SRC, "test_vec_add.cu", "compute_89")
    assert ".entry ck_test_vec_add_f32" in ptx
    ptx_audit = audit_ptx_text(ptx)
    assert all(v == 0 for v in ptx_audit.values())

    # Live runtime compile, audit, and execution on current CUDA device
    rt = get_nvrtc_module(
        "test_vec_add_module",
        src=_SIMPLE_VECTOR_ADD_SRC,
        kernel_names=("ck_test_vec_add_f32",),
        prog_name="test_vec_add.cu",
        device=0,
    )
    stats = rt.audit_stats()
    assert stats["header_free"] is True
    assert stats["include_count"] == 0
    assert stats["max_spill_bytes"] == 0
    assert stats["f2i_f16_count"] == 0
    assert stats["ptx_pdl_count"] == 0
    assert stats["ptx_rsqrt_approx_count"] == 0
    assert stats["ptx_tanh_approx_count"] == 0

    n = 1024
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty_like(a)
    rt.launch(
        "ck_test_vec_add_f32",
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(a.data_ptr()),
            ctypes.c_void_p(b.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int32(n),
        ],
    )
    torch.cuda.synchronize()
    assert torch.allclose(out, a + b, atol=0.0, rtol=0.0)

    # Verify cuModuleUnload is invoked if post-load validation fails (missing kernel name)
    cu_lib = nvrtc_rt._load_cuda_driver_lib()
    orig_unload = cu_lib.cuModuleUnload
    unload_calls: list[int] = []

    def _spy_unload(mod: ctypes.c_void_p) -> int:
        unload_calls.append(int(mod.value or 0))
        return orig_unload(mod)

    with (
        mock.patch.object(cu_lib, "cuModuleUnload", side_effect=_spy_unload),
        pytest.raises(RuntimeError, match="cuModuleGetFunction"),
    ):
        NvrtcModuleRuntime(
            0,
            src=_SIMPLE_VECTOR_ADD_SRC,
            kernel_names=("nonexistent_kernel_symbol",),
            prog_name="test_unload.cu",
        )
    assert len(unload_calls) == 1
    assert unload_calls[0] != 0
    assert isinstance(stats["spill_audit_verified"], bool)

    # Worker thread launch on pre-allocated tensors (CUDA context binding)
    a_t = torch.randn(n, device="cuda", dtype=torch.float32)
    b_t = torch.randn(n, device="cuda", dtype=torch.float32)
    out_t = torch.empty_like(a_t)
    torch.cuda.synchronize()
    thread_errors: list[BaseException] = []

    def _worker() -> None:
        try:
            rt.launch(
                "ck_test_vec_add_f32",
                grid=((n + 255) // 256, 1, 1),
                block=(256, 1, 1),
                args=[
                    ctypes.c_void_p(a_t.data_ptr()),
                    ctypes.c_void_p(b_t.data_ptr()),
                    ctypes.c_void_p(out_t.data_ptr()),
                    ctypes.c_int32(n),
                ],
            )
            torch.cuda.synchronize()
        except BaseException as exc:  # pragma: no cover - surfaced below
            thread_errors.append(exc)

    th = threading.Thread(target=_worker)
    th.start()
    th.join()
    assert not thread_errors, f"Worker thread launch failed: {thread_errors}"
    assert torch.allclose(out_t, a_t + b_t, atol=0.0, rtol=0.0)

    # Cache key includes source hash: same module_key with different src produces a distinct module
    alt_src = _SIMPLE_VECTOR_ADD_SRC.replace("__fadd_rn", "__fsub_rn")
    rt_alt = get_nvrtc_module(
        "test_vec_add_module",
        src=alt_src,
        kernel_names=("ck_test_vec_add_f32",),
        prog_name="test_vec_sub.cu",
        device=0,
    )
    assert rt_alt is not rt
    out_sub = torch.empty_like(a_t)
    rt_alt.launch(
        "ck_test_vec_add_f32",
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[
            ctypes.c_void_p(a_t.data_ptr()),
            ctypes.c_void_p(b_t.data_ptr()),
            ctypes.c_void_p(out_sub.data_ptr()),
            ctypes.c_int32(n),
        ],
    )
    torch.cuda.synchronize()
    assert torch.allclose(out_sub, a_t - b_t, atol=0.0, rtol=0.0)

    # First-ever get_nvrtc_module from a fresh worker thread binds CUDA context cleanly
    fresh_errors: list[BaseException] = []
    fresh_rt_box: list[NvrtcModuleRuntime] = []

    def _fresh_load_worker() -> None:
        try:
            fresh_rt = get_nvrtc_module(
                "test_fresh_thread_first_load",
                src=_SIMPLE_VECTOR_ADD_SRC,
                kernel_names=("ck_test_vec_add_f32",),
                prog_name="test_fresh_thread.cu",
                device=0,
            )
            fresh_rt_box.append(fresh_rt)
        except BaseException as exc:  # pragma: no cover
            fresh_errors.append(exc)

    th2 = threading.Thread(target=_fresh_load_worker)
    th2.start()
    th2.join()
    assert not fresh_errors, f"Fresh thread module load failed: {fresh_errors}"
    assert len(fresh_rt_box) == 1

    # Transient non-deterministic failure (e.g. simulated driver OOM rc=2) must NOT be cached
    orig_load = NvrtcModuleRuntime._load_ptx_with_jit_log
    attempts = [0]

    def _flaky_load(self_rt: NvrtcModuleRuntime, ptx_bytes: bytes):
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("cuModuleLoadDataEx failed rc=2 (simulated OOM)")
        return orig_load(self_rt, ptx_bytes)

    with mock.patch.object(NvrtcModuleRuntime, "_load_ptx_with_jit_log", _flaky_load):
        with pytest.raises(RuntimeError, match="simulated OOM"):
            get_nvrtc_module(
                "test_transient_retry_module",
                src=_SIMPLE_VECTOR_ADD_SRC,
                kernel_names=("ck_test_vec_add_f32",),
                prog_name="test_transient.cu",
                device=0,
            )
        rt_retry = get_nvrtc_module(
            "test_transient_retry_module",
            src=_SIMPLE_VECTOR_ADD_SRC,
            kernel_names=("ck_test_vec_add_f32",),
            prog_name="test_transient.cu",
            device=0,
        )
    assert attempts[0] in (2, 3)
    assert rt_retry is not None

    # Cache key includes kernel_names: requesting ("a",) then ("b",) and missing then valid both work
    dual_src = (
        _SIMPLE_VECTOR_ADD_SRC
        + "\n"
        + _SIMPLE_VECTOR_ADD_SRC.replace("typedef int int32_t;\n", "")
        .replace("ck_test_vec_add_f32", "ck_test_vec_sub_f32")
        .replace("__fadd_rn", "__fsub_rn")
    )
    with pytest.raises(nvrtc_rt.NvrtcDeterministicError, match="cuModuleGetFunction"):
        get_nvrtc_module(
            "test_dual_kernel_module",
            src=dual_src,
            kernel_names=("nonexistent_sym",),
            prog_name="test_dual.cu",
            device=0,
        )
    rt_a = get_nvrtc_module(
        "test_dual_kernel_module",
        src=dual_src,
        kernel_names=("ck_test_vec_add_f32",),
        prog_name="test_dual.cu",
        device=0,
    )
    rt_b = get_nvrtc_module(
        "test_dual_kernel_module",
        src=dual_src,
        kernel_names=("ck_test_vec_sub_f32",),
        prog_name="test_dual.cu",
        device=0,
    )
    assert rt_a is not rt_b
    assert "ck_test_vec_add_f32" in rt_a.funcs
    assert "ck_test_vec_sub_f32" in rt_b.funcs


def test_nvrtc_compile_error_classification_keeps_oom_retryable() -> None:
    class _FakeNvrtc:
        def __init__(self, compile_rc: int) -> None:
            self.compile_rc = compile_rc

        def nvrtcCreateProgram(self, prog_ptr, src, name, num_headers, headers, include_names) -> int:
            prog_ptr._obj.value = 0x1234
            return 0

        def nvrtcCompileProgram(self, prog, num_opts, opts) -> int:
            return self.compile_rc

        def nvrtcGetProgramLogSize(self, prog, sz_ptr) -> int:
            sz_ptr._obj.value = 5
            return 0

        def nvrtcGetProgramLog(self, prog, buf) -> int:
            buf.value = b"fail"
            return 0

        def nvrtcDestroyProgram(self, prog_ptr) -> int:
            return 0

    with pytest.raises(RuntimeError) as exc_oom:
        nvrtc_compile_to_ptx(_SIMPLE_VECTOR_ADD_SRC, "oom.cu", "compute_89", nvrtc=_FakeNvrtc(1))
    assert not isinstance(exc_oom.value, nvrtc_rt.NvrtcDeterministicError)

    for det_rc in (5, 6, 7):
        with pytest.raises(nvrtc_rt.NvrtcDeterministicError):
            nvrtc_compile_to_ptx(_SIMPLE_VECTOR_ADD_SRC, "det.cu", "compute_89", nvrtc=_FakeNvrtc(det_rc))


def test_launch_restores_previous_cuda_context() -> None:
    set_calls: list[int] = []
    prev_handle = 0xCAFEBABE
    mod_handle = 0xDEADBEEF

    class _FakeCu:
        def cuCtxGetCurrent(self, out_ptr) -> int:
            out_ptr._obj.value = prev_handle
            return 0

        def cuCtxSetCurrent(self, ctx) -> int:
            set_calls.append(int(ctx.value))
            return 0

        def cuLaunchKernel(self, *args) -> int:
            return 0

    rt = object.__new__(NvrtcModuleRuntime)
    rt.device_index = 0
    rt.cu = _FakeCu()
    rt._ctx = ctypes.c_void_p(mod_handle)
    rt.funcs = {"k": ctypes.c_void_p(0x1111)}

    with mock.patch.object(torch.cuda, "device", side_effect=lambda _: mock.MagicMock()):
        rt.launch("k", grid=(1, 1, 1), block=(1, 1, 1), args=[], stream_ptr=0)
    assert set_calls == [mod_handle, prev_handle]


def test_launch_context_query_and_null_restore_guards() -> None:
    mod_handle = 0xDEADBEEF

    # 1. cuCtxGetCurrent failure aborts before switching context.
    set_calls: list[int | None] = []

    class _FakeCuGetFail:
        def cuCtxGetCurrent(self, out_ptr) -> int:
            return 201

        def cuCtxSetCurrent(self, ctx) -> int:
            set_calls.append(ctx.value)
            return 0

        def cuLaunchKernel(self, *args) -> int:
            return 0

    rt = object.__new__(NvrtcModuleRuntime)
    rt.device_index = 0
    rt.cu = _FakeCuGetFail()
    rt._ctx = ctypes.c_void_p(mod_handle)
    rt.funcs = {"k": ctypes.c_void_p(0x1111)}
    with (
        mock.patch.object(torch.cuda, "device", side_effect=lambda _: mock.MagicMock()),
        pytest.raises(RuntimeError, match="cuCtxGetCurrent failed rc=201"),
    ):
        rt.launch("k", grid=(1, 1, 1), block=(1, 1, 1), args=[], stream_ptr=0)
    assert set_calls == []

    # 2. Null prev_ctx is restored after launch, and restore error raises on normal exit.
    class _FakeCuNullPrev:
        def __init__(self, restore_rc: int = 0, launch_rc: int = 0) -> None:
            self.calls: list[int | None] = []
            self.restore_rc = restore_rc
            self.launch_rc = launch_rc

        def cuCtxGetCurrent(self, out_ptr) -> int:
            out_ptr._obj.value = None
            return 0

        def cuCtxSetCurrent(self, ctx) -> int:
            self.calls.append(ctx.value)
            if len(self.calls) == 2:
                return self.restore_rc
            return 0

        def cuLaunchKernel(self, *args) -> int:
            return self.launch_rc

    cu_null = _FakeCuNullPrev(restore_rc=0, launch_rc=0)
    rt.cu = cu_null
    with mock.patch.object(torch.cuda, "device", side_effect=lambda _: mock.MagicMock()):
        rt.launch("k", grid=(1, 1, 1), block=(1, 1, 1), args=[], stream_ptr=0)
    assert cu_null.calls == [mod_handle, None]

    cu_rest_fail = _FakeCuNullPrev(restore_rc=700, launch_rc=0)
    rt.cu = cu_rest_fail
    with (
        mock.patch.object(torch.cuda, "device", side_effect=lambda _: mock.MagicMock()),
        pytest.raises(RuntimeError, match="cuCtxSetCurrent restore failed rc=700"),
    ):
        rt.launch("k", grid=(1, 1, 1), block=(1, 1, 1), args=[], stream_ptr=0)
    assert cu_rest_fail.calls == [mod_handle, None]

    # 3. Primary launch error is preserved even if restore fails.
    cu_both_fail = _FakeCuNullPrev(restore_rc=700, launch_rc=1)
    rt.cu = cu_both_fail
    with (
        mock.patch.object(torch.cuda, "device", side_effect=lambda _: mock.MagicMock()),
        pytest.raises(RuntimeError, match=r"cuLaunchKernel\(k\) failed rc=1"),
    ):
        rt.launch("k", grid=(1, 1, 1), block=(1, 1, 1), args=[], stream_ptr=0)
    assert cu_both_fail.calls == [mod_handle, None]


_CLEAN = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"


def test_strict_spill_evidence():
    verify = nvrtc_rt.verify_spill_log
    assert verify(_CLEAN, ("k",))
    assert verify(f"Function properties for k\n{_CLEAN}\nFunction properties for j\n{_CLEAN}", ("k", "j"))
    for log in ("", _CLEAN[:-2], "0 bytes stack frame", _CLEAN + "\n0 bytes spill stores"):
        with pytest.raises(nvrtc_rt.NvrtcDeterministicError, match="unverified"):
            verify(log, ("k",))
        assert not verify(log, ("k",), strict_zero_spill=False)
    for log in (_CLEAN, f"Function properties for k\n{_CLEAN}\nFunction properties for k\n{_CLEAN}"):
        with pytest.raises(nvrtc_rt.NvrtcDeterministicError, match="unverified"):
            verify(log, ("k", "j"))
    for log in (_CLEAN.replace("0 bytes spill loads", "16 bytes spill loads"), "16 bytes spill stores"):
        for strict in (False, True):
            with pytest.raises(nvrtc_rt.NvrtcDeterministicError, match="16 bytes"):
                verify(log, ("k",), strict_zero_spill=strict)


def test_pdl_whitelist():
    pdl = 'asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;");'
    with pytest.raises(nvrtc_rt.NvrtcDeterministicError, match="static audit"):
        NvrtcModuleRuntime(0, pdl, ("k",))
    assert static_audit_nvrtc_source(pdl, allow_pdl=True)["clean"]
    assert audit_ptx_text(pdl, allow_pdl=True)["ptx_pdl_count"] == 0
    for op in ("griddepcontrol.other;", "cudaGridDependencySynchronize()", "__threadfence()"):
        assert not static_audit_nvrtc_source(op, allow_pdl=True)["clean"]


@pytest.mark.parametrize("major,extended,capture", [(8, True, False), (9, True, False), (12, False, False),
                                                       (12, True, False), (12, True, True)])
def test_selective_launch(monkeypatch, major, extended, capture):
    cu = mock.Mock()
    if not extended:
        del cu.cuLaunchKernelEx
    cu.cuCtxGetCurrent.side_effect = lambda ctx: setattr(ctx._obj, "value", 42) or 0
    cu.cuModuleGetFunction.return_value = cu.cuLaunchKernel.return_value = 0
    monkeypatch.setattr(nvrtc_rt, "_load_cuda_driver_lib", lambda: cu)
    monkeypatch.setattr(nvrtc_rt, "_load_nvrtc_lib", object)
    monkeypatch.setattr(torch.cuda, "device", mock.MagicMock())
    monkeypatch.setattr(torch.cuda, "mem_get_info", mock.Mock())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (major, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: mock.Mock(cuda_stream=55))
    targets = []

    def compile_ptx(src, name, arch, nvrtc):
        targets.append(arch)
        if arch.endswith("a"):
            raise nvrtc_rt.NvrtcDeterministicError("unsupported option")
        return src, ""

    monkeypatch.setattr(nvrtc_rt, "nvrtc_compile_to_ptx", compile_ptx)
    monkeypatch.setattr(NvrtcModuleRuntime, "_load_ptx_with_jit_log", lambda *args: (_CLEAN, ctypes.c_void_p(1)))
    rt = NvrtcModuleRuntime(0, ".entry k() { griddepcontrol.wait; }", ("k",), allow_pdl=True, arch_suffix="a")
    assert rt.allow_pdl == (major >= 9 and extended)
    assert ("griddepcontrol" in rt.ptx_text) == rt.allow_pdl
    assert len(targets) == 1 + (major >= 9)
    assert rt.arch == f"sm_{major}0"
    if extended:
        cu.cuLaunchKernelEx.return_value = 0
    rt.launch("k", (3, 2, 1), (32, 4, 1), [], stream_ptr=55, shared_mem_bytes=256, pdl_consumer=True)
    if rt.allow_pdl and not capture:
        cu.cuLaunchKernel.assert_not_called()
        cfg = cu.cuLaunchKernelEx.call_args.args[0]._obj
        assert ctypes.sizeof(cfg.attrs[0]) == 72
        assert type(cfg.attrs[0]).value.offset == 8
        assert tuple(cfg.grid) == (3, 2, 1) and tuple(cfg.block) == (32, 4, 1)
        assert (cfg.shared, cfg.stream, cfg.num_attrs) == (256, 55, 1)
        assert (cfg.attrs[0].id, cfg.attrs[0].value[0]) == (6, 1)
        rt.launch("k", (1, 1, 1), (32, 1, 1), [], stream_ptr=56, pdl_consumer=True)
        cu.cuLaunchKernel.assert_called_once()
        rt._pdl_consumers.clear()
        with pytest.raises(nvrtc_rt.NvrtcDeterministicError, match="lacks a dependency wait"):
            rt.launch("k", (1, 1, 1), (32, 1, 1), [], pdl_consumer=True)
    else:
        cu.cuLaunchKernel.assert_called_once()


def test_empty_driver_jit_log_falls_back_to_verbose_ptxas(monkeypatch):
    cu = mock.Mock()
    cu.cuCtxGetCurrent.side_effect = lambda ctx: setattr(ctx._obj, "value", 42) or 0
    cu.cuModuleGetFunction.return_value = 0
    cu.cuModuleUnload.return_value = 0
    monkeypatch.setattr(nvrtc_rt, "_load_cuda_driver_lib", lambda: cu)
    monkeypatch.setattr(nvrtc_rt, "_load_nvrtc_lib", object)
    monkeypatch.setattr(torch.cuda, "device", mock.MagicMock())
    monkeypatch.setattr(torch.cuda, "mem_get_info", mock.Mock())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    compile_calls = []

    def compile_ptx(src, name, arch, nvrtc=None, verbose_ptxas=False):
        compile_calls.append((arch, verbose_ptxas))
        return src, (_CLEAN if verbose_ptxas else "")

    monkeypatch.setattr(nvrtc_rt, "nvrtc_compile_to_ptx", compile_ptx)
    monkeypatch.setattr(NvrtcModuleRuntime, "_load_ptx_with_jit_log", lambda *args: ("", ctypes.c_void_p(1)))
    rt = NvrtcModuleRuntime(0, ".entry k() { ret; }", ("k",), strict_zero_spill=True)
    assert rt.spill_audit_verified is True
    assert rt.max_spill_bytes == 0
    assert compile_calls == [("compute_120", False), ("sm_120", True)]


def test_module_cache_partitions_policy_and_toolchain(monkeypatch):
    monkeypatch.setattr(nvrtc_rt, "_MODULE_CACHE", {})
    monkeypatch.setattr(nvrtc_rt, "_MODULE_ERROR_CACHE", {})
    monkeypatch.setattr(nvrtc_rt, "_load_cuda_driver_lib", object)
    monkeypatch.setattr(nvrtc_rt, "_load_nvrtc_lib", object)
    versions = mock.Mock(return_value=(13000, 13, 0, True))
    monkeypatch.setattr(nvrtc_rt, "_toolchain_versions", versions)
    capability = mock.Mock(return_value=(12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(nvrtc_rt, "NvrtcModuleRuntime", lambda *args, **kwargs: object())

    def get(**options):
        return get_nvrtc_module("test", "src", ("k",), "test.cu", 0, **options)

    plain = get()
    assert plain is get()
    assert len({plain, get(allow_pdl=True), get(arch_suffix="a"), get(strict_zero_spill=False)}) == 4
    versions.return_value = (13010, 13, 0, True)
    newer = get()
    capability.return_value = (9, 0)
    assert newer is not plain and get() is not newer
