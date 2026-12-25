# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 expert occupancy, layout and offline machine-code checks."""

import ctypes
import os
import re
import subprocess
import sys

import pytest
import torch

from comfy_kitchen.backends.nvrtc import nvfp4_moe_kernels as moe
from comfy_kitchen.backends.nvrtc.runtime import _load_nvrtc_lib, static_audit_nvrtc_source
from comfy_kitchen.registry import registry


@pytest.mark.parametrize("arch", ["sm_75", "sm_86", "sm_89", "sm_120"])
def test_offline_cubin_resources(arch):
    """Use the assembler report for every entry point without loading the CUDA driver."""
    assert static_audit_nvrtc_source(moe.NVFP4_MOE_NVRTC_SRC)["clean"]
    try:
        lib = _load_nvrtc_lib()
    except (OSError, RuntimeError) as exc:
        pytest.skip(str(exc))
    program = ctypes.c_void_p()
    src = moe.NVFP4_MOE_NVRTC_SRC.encode()
    assert lib.nvrtcCreateProgram(ctypes.byref(program), src, b"moe.cu", 0, None, None) == 0
    try:
        options = (ctypes.c_char_p * 2)(f"--gpu-architecture={arch}".encode(), b"--ptxas-options=-v")
        rc = lib.nvrtcCompileProgram(program, len(options), options)
        size = ctypes.c_size_t()
        assert lib.nvrtcGetProgramLogSize(program, ctypes.byref(size)) == 0
        log = ctypes.create_string_buffer(size.value)
        assert lib.nvrtcGetProgramLog(program, log) == 0
        report = log.value.decode()
        if rc == 0 and not report.strip() and os.environ.get("CUDA_CACHE_DISABLE") != "1":
            # CUDA 13 NVRTC caches cubins in ~/.nv/ComputeCache and omits ptxas -v output on hits.
            helper = (
                "import ctypes\n"
                "from comfy_kitchen.backends.nvrtc import nvfp4_moe_kernels as moe\n"
                "from comfy_kitchen.backends.nvrtc.runtime import _load_nvrtc_lib\n"
                "lib = _load_nvrtc_lib()\n"
                "p = ctypes.c_void_p()\n"
                "assert lib.nvrtcCreateProgram(ctypes.byref(p), moe.NVFP4_MOE_NVRTC_SRC.encode(), b'moe.cu', 0, None, None) == 0\n"
                f"opts = (ctypes.c_char_p * 2)(b'--gpu-architecture={arch}', b'--ptxas-options=-v')\n"
                "assert lib.nvrtcCompileProgram(p, 2, opts) == 0\n"
                "sz = ctypes.c_size_t()\n"
                "assert lib.nvrtcGetProgramLogSize(p, ctypes.byref(sz)) == 0\n"
                "buf = ctypes.create_string_buffer(sz.value)\n"
                "assert lib.nvrtcGetProgramLog(p, buf) == 0\n"
                "print(buf.value.decode(), end='')\n"
                "lib.nvrtcDestroyProgram(ctypes.byref(p))\n"
            )
            env = {**os.environ, "CUDA_CACHE_DISABLE": "1"}
            report = subprocess.check_output([sys.executable, "-c", helper], env=env, text=True)
        print(report)
        assert rc == 0, report
        assert lib.nvrtcGetCUBINSize(program, ctypes.byref(size)) == 0 and size.value > 0
        stats = re.findall(
            r"Function properties for (\w+)\s+(?:ptxas\s+\.\s+)?(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
            report,
        )
        assert {name for name, *_ in stats} == set(moe.NVFP4_MOE_KERNEL_NAMES), report
        assert all(stack == stores == loads == "0" for _, stack, stores, loads in stats), report
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(program))


def _inputs(m, k):
    # Dyadic scales and small integers keep all FP32 partial sums exact.
    rng = torch.Generator().manual_seed(123 + m + k)
    x = torch.randint(-4, 5, (m, k), dtype=torch.int8, generator=rng)
    xs = torch.randint(1, 3, (m, k // 128), generator=rng).float() / 8
    q = torch.randint(256, (6, 24, k // 2), dtype=torch.uint8, generator=rng)
    bs = torch.randint(57, (6, 24, k // 16), dtype=torch.uint8, generator=rng)
    gs = torch.tensor([1., .25, .125, .5, 2., .0625])
    ids = torch.tensor([5, 3, 2, 4, 0], dtype=torch.int32)
    return x.view(torch.int32), xs, q, bs, gs, ids


def _offsets(counts):
    return torch.tensor([0, *counts], dtype=torch.int32).cumsum(0, dtype=torch.int32)


def _reference(args, counts):
    xi, xs, q, bs, gs, ids = args
    weights = moe._dequant_nvfp4_ref(q, bs, gs)
    x = xi.view(torch.int8).float() * xs.repeat_interleave(128, dim=1)
    return torch.cat([rows @ weights[idx].T for rows, idx in zip(x.split(counts), ids, strict=True)])


@pytest.mark.parametrize("counts", [
    [1, 0, 0, 0, 0], [1, 1, 1, 1, 0], [0, 4, 0, 0, 0],
    [1, 2, 0, 4, 1], [8, 0, 0, 0, 0], [0, 1, 15, 0, 0], [1, 3, 4, 8, 0],
])
@pytest.mark.parametrize("interleaved", [False, True])
def test_grouped_integer_paths_exact(counts, interleaved):
    args = _inputs(sum(counts), 256)
    expected = _reference(args, counts)
    offsets = _offsets(counts)
    if interleaved:
        moe.interleave_nvfp4_64b_(args[2])
    op = registry.get_implementation("nvfp4_moe_grouped_occupancy", backend="nvrtc_cpu")
    for threshold in (2, 4, 17):
        dp4a, mma = moe.plan_moe_expert_occupancy(offsets, threshold)
        assert dp4a.tolist() == [0 < c < threshold for c in counts]
        assert mma.tolist() == [c >= threshold for c in counts]
        out = torch.full_like(expected, float("nan"))
        assert op(*args, out=out, expert_offsets=offsets, mma_min_rows=threshold, interleaved=interleaved) is out
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_interleave_preserves_storage_and_lane_order():
    q = torch.arange(256, dtype=torch.uint8).view(1, 2, 128)
    original = q.clone()
    ptr, size = q.data_ptr(), q.untyped_storage().nbytes()
    assert moe.interleave_nvfp4_64b_(q) is q
    assert q.data_ptr() == ptr and q.untyped_storage().nbytes() == size
    assert torch.equal(q.view(-1, 4, 8, 2), original.view(-1, 8, 4, 2).transpose(1, 2))
    assert torch.equal(moe.interleave_nvfp4_64b_(q, inverse=True), original)
    with pytest.raises(ValueError):
        moe.interleave_nvfp4_64b_(q[..., :32])


@pytest.mark.parametrize("threshold", [0, 1, 2.5, 2**31])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="mma_min_rows"):
        moe.plan_moe_expert_occupancy(_offsets([1]), threshold)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("interleaved", [False, True])
def test_occupancy_graph_replay(k, dtype, interleaved):
    cpu = _inputs(16, k)
    args = [a.cuda() for a in cpu]
    q = args[2]
    if interleaved:
        ptr = q.data_ptr()
        moe.interleave_nvfp4_64b_(q)
        assert ptr == q.data_ptr()
    offsets = _offsets([1, 3, 4, 8, 0]).cuda()
    out = torch.empty((16, 24), device="cuda", dtype=dtype)
    op = registry.get_implementation("nvfp4_moe_grouped_occupancy", backend="nvrtc_cuda")

    def project():
        op(*args, out=out, expert_offsets=offsets, interleaved=interleaved)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        project()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        project()
    for counts in ([1, 3, 4, 8, 0], [0, 15, 0, 0, 1], [2, 2, 2, 2, 8], [16, 0, 0, 0, 0]):
        offsets.copy_(_offsets(counts))
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out.cpu(), _reference(cpu, counts).to(dtype), atol=0, rtol=0)
    if interleaved:
        assert torch.equal(moe.interleave_nvfp4_64b_(q, inverse=True).cpu(), cpu[2])


def test_full_range_scales():
    counts = [1, 3, 4, 8, 0]
    xi, xs, q, bs, gs, ids = _inputs(16, 512)
    rng = torch.Generator().manual_seed(42)
    xi.view(torch.int8).random_(-127, 128, generator=rng)
    bs.random_(0, 127, generator=rng)
    xs.uniform_(0, 0.03, generator=rng)
    gs.uniform_(0, 0.005, generator=rng)
    args = xi, xs, q, bs.view(torch.float8_e4m3fn), gs, ids
    offsets = _offsets(counts)
    dp4a = moe.nvfp4_moe_grouped_dp4a_ws_cpu(*args, expert_offsets=offsets, mma_min_rows=17)
    mixed = moe.nvfp4_moe_grouped_dp4a_ws_cpu(*args, expert_offsets=offsets, mma_min_rows=4)
    torch.testing.assert_close(mixed, dp4a, rtol=0, atol=0)
    torch.testing.assert_close(mixed, _reference(args, counts), rtol=1e-5, atol=2e-5)


@pytest.mark.parametrize("interleaved", [False, True])
def test_group32_scales_with_mixed_expert_occupancy(interleaved):
    counts = [1, 0, 4, 2, 1]
    xi, _, q, bs, gs, ids = _inputs(sum(counts), 256)
    scales = torch.arange(1, 9).expand(8, -1).float() / 16
    x = xi.view(torch.int8).float() * scales.repeat_interleave(32, dim=1)
    w = moe._dequant_nvfp4_ref(q, bs, gs)
    expected = torch.cat([rows @ w[idx].T for rows, idx in zip(x.split(counts), ids, strict=True)])
    if interleaved:
        moe.interleave_nvfp4_64b_(q)
    actual = moe.nvfp4_moe_grouped_dp4a_ws_cpu(
        xi, scales, q, bs, gs, ids, expert_offsets=_offsets(counts),
        mma_min_rows=4, interleaved=interleaved, out_dtype=torch.float32,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("routes, override, expected", [(64, None, 4), (128, None, 2), (128, 5, 5)])
def test_grouped_threshold_for_top8(routes, override, expected):
    def project(*args, mma_min_rows):
        return mma_min_rows

    x = torch.empty(routes, 32, dtype=torch.int32)
    weights = torch.empty(256, 8, 64, dtype=torch.uint8)
    assert moe._grouped_occupancy(project, x, None, weights, mma_min_rows=override) == expected
