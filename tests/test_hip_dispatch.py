"""HIP dispatch and gating logic. Needs no GPU and no compiled extension.

These cover which architectures the backend registers for and which ops it
advertises on each. They are deliberately not gated on registry.is_available("hip"):
on a CPU-only runner the kernel suite in test_hip_wmma.py skips in full, and these
routing rules would otherwise go untested behind a green tick.
"""
import ast
import json
import pathlib
import re
import subprocess
import sys

import pytest
import torch

import comfy_kitchen.scaled_mm_v2 as scaled_mm_module
from comfy_kitchen.backends import hip as hip_backend

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_HIP_DIR = _ROOT / "comfy_kitchen" / "backends" / "hip"
_HIP_CMAKE = _HIP_DIR / "CMakeLists.txt"
_HIP_ARCH_MANIFEST = _HIP_DIR / "architectures.json"
_HIP_ARCH_GROUP_NAMES = ("elementwise_only", "wmma_gfx11", "wmma_gfx12")


def _architecture_groups() -> dict[str, list[str]]:
    return json.loads(_HIP_ARCH_MANIFEST.read_text(encoding="utf-8"))


def _manifest_archs() -> list[str]:
    groups = _architecture_groups()
    return [arch for group_name in _HIP_ARCH_GROUP_NAMES for arch in groups[group_name]]


def test_non_rocm_runtime_does_not_import_hip_backend():
    """A combined wheel must not load the ROCm runtime in CUDA/CPU processes."""
    if getattr(torch.version, "hip", None):
        pytest.skip("requires a non-ROCm PyTorch runtime")

    code = """
import sys
import comfy_kitchen as ck

assert "comfy_kitchen.backends.hip" not in sys.modules
status = ck.list_backends()["hip"]
assert not status["available"]
assert status["unavailable_reason"] == "PyTorch ROCm/HIP runtime not available"
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_rocm_runtime_does_not_register_cuda_backend(monkeypatch):
    """ROCm reports its arch through the CUDA capability, so a registered CUDA backend passes SM gates."""
    from comfy_kitchen.backends import cuda as cuda_backend
    from comfy_kitchen.registry import BackendRegistry

    fresh = BackendRegistry()
    monkeypatch.setattr(cuda_backend, "registry", fresh)
    monkeypatch.setattr(cuda_backend, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    cuda_backend._register()

    assert "cuda" not in fresh._backends
    assert fresh._unavailable["cuda"] == "PyTorch ROCm/HIP build"


def test_scaled_mm_does_not_probe_hip_on_non_rocm_runtime(monkeypatch):
    """Keep the HIP routing check off NVIDIA's latency-sensitive FP8 path."""
    if getattr(torch.version, "hip", None):
        pytest.skip("requires a non-ROCm PyTorch runtime")

    sentinel = object()

    def unexpected_hip_probe(*args, **kwargs):
        raise AssertionError("HIP was probed without a ROCm PyTorch runtime")

    monkeypatch.setattr(scaled_mm_module, "_hip_fp8_gemm", unexpected_hip_probe)
    monkeypatch.setattr(scaled_mm_module, "has_scaled_mm_v2", lambda: True)
    monkeypatch.setattr(torch.nn.functional, "scaled_mm", lambda *args, **kwargs: sentinel)

    result = scaled_mm_module.scaled_mm_v2(
        object(),
        object(),
        object(),
        object(),
    )
    assert result is sentinel


@pytest.mark.parametrize(
    "arches",
    [
        [],
        ["gfx90a"],   # CDNA: MFMA, not WMMA
        ["gfx1010"],  # RDNA1: neither matrix cores nor the dot-product paths
        ["gfx1201", "gfx90a"],
    ],
)
def test_hip_declines_unsupported_arch(arches):
    """The backend registers for RDNA2/3/4 and nothing else."""
    assert hip_backend._unsupported_arch_reason(arches) is not None


@pytest.mark.parametrize("arch", _manifest_archs())
def test_hip_accepts_every_manifest_target(arch):
    assert hip_backend._unsupported_arch_reason([arch]) is None


@pytest.mark.parametrize(
    "arch",
    [
        "gfx1037",
        "gfx1104",
        "gfx1154",
        "gfx1170",
        "gfx1171",
        "gfx1172",
        "gfx1202",
        "gfx1250",
        "gfx1251",
        "gfx11-generic",
        "gfx12-generic",
        "gfx12-5-generic",
    ],
)
def test_hip_rejects_unreviewed_near_prefix_targets(arch):
    """A future target must not silently inherit a possibly incompatible WMMA policy."""
    assert hip_backend._unsupported_arch_reason([arch]) is not None
    assert not hip_backend._has_wmma([arch])


def test_hip_declines_when_an_arch_cannot_be_read():
    """A device whose architecture is unknown cannot be shown to be supported."""
    assert hip_backend._unsupported_arch_reason([None]) is not None
    assert hip_backend._unsupported_arch_reason(["gfx1200", None]) is not None


@pytest.mark.parametrize(
    ("arches", "expected"),
    [
        (["gfx1200"], True),
        (["gfx1201", "gfx1100"], True),
        (["gfx1151"], True),
        (["gfx1030"], False),             # RDNA2 has no matrix cores
        (["gfx1200", "gfx1030"], False),  # kernels launch on the tensor's own device
        ([None], False),
    ],
)
def test_hip_wmma_capability(arches, expected):
    """Only an all-matrix-core process may advertise the GEMMs."""
    assert hip_backend._has_wmma(arches) is expected


def _comfy_is_gfx10_archs():
    """The architectures C++'s comfy_is_gfx10() accepts, read out of launchers.h.

    Parsed rather than restated, because restating it here would be a third copy of
    the list -- and a test that compares a constant against a copy of itself passes
    forever while the real gate moves on without it. The gate is a std::strstr chain
    over gfx1030..gfx1036; anything that stops looking like that is a change worth
    failing on rather than silently skipping.
    """
    src = pathlib.Path(hip_backend.__file__).with_name("launchers.h").read_text(
        encoding="utf-8"
    )
    start = src.index("inline bool comfy_is_gfx10(int device)")
    body = src[start : src.index("inline bool comfy_is_gfx10()", start)]
    found = re.findall(r'strstr\(n, "(gfx\d+)"\)', body)
    assert found, "comfy_is_gfx10() no longer matches architectures by name"
    return frozenset(found)


def test_valu_gemm_gate_is_the_gfx103x_gate_and_not_a_parallel_one():
    """_ARCH_VALU_GEMM must be exactly what comfy_is_gfx10() accepts.

    The NVFP4 VALU GEMM is reached behind comfy_is_gfx10() in ops/nvfp4.hip's
    CK_NVFP4_DISPATCH_OUT. The Python half of that is _ARCH_VALU_GEMM, which decides
    whether scaled_mm_nvfp4 is advertised at all. Two gates that are meant to be one
    and are written twice drift, and the failure is the worst kind: on an
    architecture in one list and not the other the op is advertised and the launcher
    declines it (a slow dequantize with no error), or the reverse (a kernel reached
    on a part whose instruction set it was not compiled for).

    So this asserts the two agree, exactly, rather than asserting that the constant
    is a plausible-looking set of gfx103x parts.
    """
    assert _comfy_is_gfx10_archs() == hip_backend._ARCH_VALU_GEMM
    assert hip_backend._ARCH_VALU_GEMM == hip_backend._ARCH_ELEMENTWISE_ONLY


def test_valu_gemm_ops_are_readmitted_only_for_the_gfx103x_gate():
    """The op comes back exactly when the architecture says so, and not by default.

    _build_constraints drops scaled_mm_nvfp4 as a WMMA-only op, then puts it back for
    has_valu_gemm. The default argument has to stay False: it is what every caller
    that does not know the architecture gets, and a default of True would advertise a
    VALU kernel on a box that has no matrix cores and no RDNA2 either.
    """
    re_admitted = hip_backend._VALU_GEMM_OPS
    assert re_admitted <= hip_backend._WMMA_ONLY_OPS
    assert "scaled_mm_nvfp4" in re_admitted

    assert re_admitted <= set(hip_backend._build_constraints(has_wmma=False,
                                                             has_valu_gemm=True))
    # Closed on a part that is neither matrix-core nor RDNA2. has_wmma defaults to
    # True, so that part is the explicit (False, False) rather than the bare call --
    # and it is the pair _register computes on a box that is neither.
    assert not (re_admitted & set(hip_backend._build_constraints(has_wmma=False)))
    assert "scaled_mm_nvfp4" not in hip_backend._build_constraints(has_wmma=False)


def test_hip_drops_gemms_without_matrix_cores():
    """RDNA2 keeps the elementwise kernels and hands the GEMMs back to triton/eager."""
    with_wmma = hip_backend._build_constraints(has_wmma=True)
    without = hip_backend._build_constraints(has_wmma=False)

    # Every WMMA-only op must be advertised with matrix cores; an intersection
    # would pass while any single one was missing from the constraints.
    assert set(with_wmma) >= hip_backend._WMMA_ONLY_OPS
    assert not (hip_backend._WMMA_ONLY_OPS & set(without))
    # na3d is a matrix-core kernel: without one it traps rather than answers.
    assert "na3d" in hip_backend._WMMA_ONLY_OPS
    # The elementwise kernels need no matrix cores and must survive.
    for op in ("apply_rope", "apply_rope_", "rms_rope", "rms_rope_split_half1_", "adaln",
               "rms_adaln", "group_norm_silu_pad3d", "quantize_per_tensor_fp8", "gemv_awq_w4a16",
               "dequantize_int8_simple_dtype",
               "dequantize_int8_convrot_weight_dtype"):
        assert op in without
    # int8_linear and fp16_linear stay registered: int8_linear has a VALU
    # v_dot4_i32_i8 path behind __GFX10__, while fp16_linear declines every
    # shape on RDNA2 and torch serves it.
    for op in ("int8_linear", "fp16_linear"):
        assert op in without
    # w4a8_int8_linear's GEMM is launch_int8_gemm_kernel, not one of the WMMA
    # kernels: w4a8_dequant.hip's chunked launcher finishes every decoded column
    # chunk with it, and that already branches to the VALU tile on gfx10. The
    # grouped INT4/INT6 decode in front of it is architecture-independent and
    # templates on BITS, so both W4A8 and W6A8 work on RDNA2 as they stand. It
    # used to be listed here, which did not make it correct -- it made a whole
    # model family unreachable on this backend, and routed it to a triton path
    # that decodes the entire [N, K] weight before the GEMM reads it.
    assert "w4a8_int8_linear" in without
    # ...and convrot_w4a4_linear, for the same reason: its launcher branches on
    # the launching device the way launch_int8_gemm_kernel does, so RDNA2 reaches
    # the VALU v_dot8_i32_i4 tile and every other part still reaches MmaInt4.
    # The gate only stopped the whole op being withheld from RDNA2.
    assert "convrot_w4a4_linear" in without
    # int8_linear_tiled_weight is the exception: its tiled-B kernels are gfx12
    # only, so RDNA2 has nothing to reach.
    # ...and nothing may be added to the set without a GEMM that traps on RDNA2.
    # scaled_mm_nvfp4 is the one entry _VALU_GEMM_OPS re-admits on gfx103x; any
    # other remaining name that gains a gfx10 VALU path must move out of here.
    # Kept in the `literal == actual` order that ruff's SIM300 asks for. The
    # inline form reads worse and reports no better, and a per-line noqa for it
    # would be silenced by a future refactor anyway, so the suggestion is taken
    # once here instead of carrying a suppression.
    expected_wmma_only = frozenset({
        "fp16_conv3d", "fp16_conv3d_out", "int8_linear_tiled_weight", "na3d", "sol_attn",
        "vsa2_attn", "window_attention",
        "scaled_mm_svdquant_w4a4", "scaled_mm_nvfp4",
    })
    assert expected_wmma_only == hip_backend._WMMA_ONLY_OPS
    # The fused W4A8 requantize is elementwise too: it packs weights and never
    # reaches a matrix core, so RDNA2 must keep it.
    assert "quantize_w4a8_int8_weight" in without


def test_hip_nvfp4_gemm_is_withheld_without_a_gemm_path_but_the_codec_is_not():
    """The NVFP4 split: two codecs that work anywhere, one GEMM that needs a GEMM path.

    ops/nvfp4.hip compiles in every device pass -- the translation unit has to build
    wherever the backend is built, and gfx11 and gfx12 both supply an MmaF16 -- so
    nothing about the file itself stops an RDNA2 device from launching the tile. What
    stops it is this gate when has_valu_gemm is false, and the consequence of getting
    it wrong is a fault rather than a wrong number: mma.h's no-matrix-core MmaF16::mma
    is __builtin_trap(). The gfx103x VALU GEMM is readmitted separately through
    has_valu_gemm and _VALU_GEMM_OPS.

    So the gate has to draw the line exactly here. Withholding all three would make
    the packed representation unusable on RDNA2, which is the one part where having it
    helps most -- the eager path has to decode the whole [N, K] weight to a float
    tensor first. Advertising all three is the trap.
    """
    with_wmma = hip_backend._build_constraints(has_wmma=True)
    without = hip_backend._build_constraints(has_wmma=False)

    assert "scaled_mm_nvfp4" in with_wmma
    assert "scaled_mm_nvfp4" not in without
    for op in ("quantize_nvfp4", "dequantize_nvfp4"):
        assert op in with_wmma
        assert op in without


def test_hip_advertises_every_inplace_rope_entry():
    """A missing entry routes the in-place call to eager while the functional one
    stays on HIP: silently half the coverage rather than a failure."""
    constraints = hip_backend._build_constraints(has_wmma=True)
    for functional in ("apply_rope", "apply_rope1", "apply_rope_split_half",
                       "apply_rope_split_half1", "rms_rope", "rms_rope1",
                       "rms_rope_split_half", "rms_rope_split_half1"):
        assert constraints[f"{functional}_"] is constraints[functional]


@pytest.mark.parametrize(
    ("wmma", "probe_answers", "capturing", "expected"),
    [
        # A part with matrix cores has the fork's own GEMM, so the answer is known
        # and torch._scaled_mm is never called -- capture or not.
        (True, True, False, True),
        (True, False, False, True),
        (True, False, True, True),
        # RDNA2 has neither, so the probe is the only thing left to ask. It cannot
        # succeed there either, but that is PyTorch's call to make, not ours.
        (False, True, False, True),
        (False, False, False, False),
        # Inside a capture the probe cannot run at all (its allocations would be
        # recorded into the graph), and the only part that reaches this branch is
        # one with no matrix cores, so "no" is the answer capture must get.
        (False, True, True, False),
        (False, False, True, False),
    ],
)
def test_quantized_mm_gate_asks_the_wmma_gemms_first(
    monkeypatch, wmma, probe_answers, capturing, expected
):
    """The FP8/INT8 quantized-matmul gate must not reach torch._scaled_mm on a WMMA part.

    native_scaled_mm_usable decides the question by running a 1x1 torch._scaled_mm,
    which is the entry point that routes to hipBLASLt. On a matrix-core part the
    fork's kernel already answers the gate, so the probe is both redundant and a
    fall-through the kernel suite forbids: test_no_hipblaslt_on_the_quantized_paths
    failed while the 1x1 result it produced was discarded a line later.

    The capture rows cover the other half: the probe cannot allocate during a
    capture, so the gate has to answer from what it already knows. It answered
    "assume yes" there, which on the only part that reaches that branch -- one
    with no matrix cores -- is the answer most likely to be wrong.
    """
    from comfy_kitchen.tensor import base as tensor_base

    if not getattr(torch.version, "hip", None):
        pytest.skip("requires a ROCm PyTorch runtime")

    probed = []

    def probe(device):
        probed.append(device)
        return probe_answers

    monkeypatch.setattr(hip_backend, "has_wmma", lambda: wmma)
    monkeypatch.setattr(tensor_base, "native_scaled_mm_usable", probe)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing
    )

    assert tensor_base.quantized_mm_has_fast_path(torch.device("cuda")) is expected
    resolved = torch.device("cuda", torch.cuda.current_device())
    assert probed == ([] if wmma or capturing else [resolved])


def _setup_namespace() -> dict:
    """Load setup.py definitions without executing its final setuptools.setup()."""
    path = _ROOT / "setup.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "extensions"
            for target in node.targets
        ):
            break
        body.append(node)
    module = ast.Module(body=body, type_ignores=[])
    namespace = {"__file__": str(path), "__name__": "comfy_kitchen_setup_test"}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def test_setup_keeps_cuda_build_cuda_only_by_default():
    namespace = _setup_namespace()
    cuda_extension = object()

    namespace["get_torch_gpu_runtime"] = lambda: "cuda"
    namespace["setup_cuda_extension"] = lambda: cuda_extension
    namespace["setup_hip_extension"] = lambda: pytest.fail(
        "an incidental ROCm compiler must not add HIP to a CUDA source build"
    )

    assert namespace["get_extensions"]() == [cuda_extension]


def test_setup_builds_both_backends_only_when_hip_is_requested():
    namespace = _setup_namespace()
    cuda_extension = object()
    hip_extension = object()

    namespace["BUILD_HIP"] = True
    namespace["get_torch_gpu_runtime"] = lambda: "cuda"
    namespace["setup_cuda_extension"] = lambda: cuda_extension
    namespace["setup_hip_extension"] = lambda: hip_extension

    assert namespace["get_extensions"]() == [cuda_extension, hip_extension]


def test_setup_refuses_hip_only_fallback_under_cuda_pytorch():
    namespace = _setup_namespace()
    missing_cuda = namespace["CudaToolkitNotFoundError"]

    def raise_missing_cuda():
        raise missing_cuda("nvcc missing")

    namespace["setup_cuda_extension"] = raise_missing_cuda
    namespace["get_rocm_path"] = lambda: ("/opt/rocm", object())
    namespace["get_torch_gpu_runtime"] = lambda: "cuda"
    namespace["setup_hip_extension"] = lambda: pytest.fail(
        "CUDA PyTorch must not silently receive a HIP-only native build"
    )

    with pytest.raises(missing_cuda, match="refusing to replace"):
        namespace["get_extensions"]()


def test_no_cuda_means_python_only_unless_hip_is_explicit():
    namespace = _setup_namespace()
    namespace["BUILD_NO_CUDA"] = True
    namespace["setup_cuda_extension"] = lambda: pytest.fail("CUDA was not disabled")
    namespace["setup_hip_extension"] = lambda: pytest.fail("HIP was not requested")

    assert namespace["get_extensions"]() == []


def test_rocm_only_build_still_auto_selects_hip():
    namespace = _setup_namespace()
    missing_cuda = namespace["CudaToolkitNotFoundError"]
    hip_extension = object()

    def raise_missing_cuda():
        raise missing_cuda("nvcc missing")

    namespace["setup_cuda_extension"] = raise_missing_cuda
    namespace["get_rocm_path"] = lambda: ("/opt/rocm", object())
    namespace["get_torch_gpu_runtime"] = lambda: "hip"
    namespace["setup_hip_extension"] = lambda: hip_extension

    assert namespace["get_extensions"]() == [hip_extension]


def test_architecture_manifest_is_unique_and_shared_by_setup_and_runtime():
    groups = _architecture_groups()
    manifest_archs = _manifest_archs()
    namespace = _setup_namespace()

    assert tuple(groups) == _HIP_ARCH_GROUP_NAMES
    assert len(manifest_archs) == len(set(manifest_archs))
    assert tuple(manifest_archs) == namespace["SUPPORTED_HIP_ARCHS"]
    assert manifest_archs == namespace["DEFAULT_HIP_ARCHS"].split(";")
    assert set(groups["elementwise_only"]) == hip_backend._ARCH_ELEMENTWISE_ONLY
    assert set(groups["wmma_gfx11"]) == hip_backend._ARCH_WMMA_GFX11
    assert set(groups["wmma_gfx12"]) == hip_backend._ARCH_WMMA_GFX12
    assert "gfx1200" in groups["wmma_gfx12"]
    assert "gfx1201" in groups["wmma_gfx12"]
    assert set(manifest_archs) == hip_backend._ARCH_SUPPORTED


def test_setup_architecture_check_is_exact_and_fail_closed():
    namespace = _setup_namespace()
    supported = namespace["hip_arch_supported"]

    assert all(supported(arch) for arch in _manifest_archs())
    for arch in ("gfx1037", "gfx1104", "gfx1170", "gfx1202", "gfx1250"):
        assert not supported(arch)


def test_cmake_reads_and_validates_the_shared_architecture_manifest():
    text = _HIP_CMAKE.read_text(encoding="utf-8")

    assert 'file(READ "${_CK_HIP_ARCH_MANIFEST}"' in text
    assert "string(JSON" in text
    assert "IN_LIST COMFY_HIP_SUPPORTED_ARCHS" in text
    assert "configure_file(" in text
    assert not re.search(r'"gfx\d', text)

    read_groups = re.findall(r"_ck_read_arch_group\(\w+ (\w+)\)", text)
    assert tuple(read_groups) == _HIP_ARCH_GROUP_NAMES


def test_cmake_uses_only_gfx12_group_for_gfx12_wmma_policy():
    text = _HIP_CMAKE.read_text(encoding="utf-8")

    gfx12_condition = re.search(
        r"_ck_make_arch_condition\(COMFY_HIP_GFX12_CONDITION(.*?)\)", text, re.DOTALL
    )
    assert gfx12_condition is not None
    assert "COMFY_HIP_WMMA_GFX12_ARCHS" in gfx12_condition.group(1)


def test_mma_architecture_macros_are_generated_from_the_manifest():
    mma = (_HIP_DIR / "mma.h").read_text(encoding="utf-8")
    template = (_HIP_DIR / "architecture_config.h.in").read_text(encoding="utf-8")

    assert '#include "architecture_config.h"' in mma
    assert "defined(__gfx" not in mma
    assert "@COMFY_HIP_GFX11_CONDITION@" in template
    assert "@COMFY_HIP_GFX12_CONDITION@" in template


def test_sdist_rules_include_every_hip_build_input():
    manifest = (_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert "include comfy_kitchen/backends/hip/CMakeLists.txt" in manifest
    assert "recursive-include comfy_kitchen/backends/hip *.cpp *.h *.hip *.in *.json" in manifest
    assert "include-package-data = false" in pyproject
    assert '"comfy_kitchen.backends.hip" = ["architectures.json"]' in pyproject


def test_hip_kernels_are_independent_of_the_python_extension_target():
    """Keep expensive HIP objects reusable across the CPython wheel matrix."""
    text = _HIP_CMAKE.read_text(encoding="utf-8")

    assert "add_library(comfy_kitchen_hip_kernels OBJECT ${HIP_SOURCES})" in text
    assert "target_sources(_C PRIVATE $<TARGET_OBJECTS:comfy_kitchen_hip_kernels>)" in text

    module_calls = re.findall(r"nanobind_add_module\((.*?)\)", text, re.DOTALL)
    assert module_calls
    assert all("${HIP_SOURCES}" not in call for call in module_calls)


def test_combined_wheel_cache_keys_include_hip_sources():
    """HIP-only changes must produce a cache key that Actions can save."""
    workflow = (_ROOT / ".github" / "workflows" / "build-wheels.yml").read_text(
        encoding="utf-8"
    )
    combined_cache_keys = [
        line.strip()
        for line in workflow.splitlines()
        if line.strip().startswith("key: ccache-")
        and ("linux-x86_64" in line or "windows-x86_64" in line)
    ]

    assert len(combined_cache_keys) == 2
    assert all("'comfy_kitchen/backends/hip/**'" in key for key in combined_cache_keys)
    windows_key = next(key for key in combined_cache_keys if "windows-x86_64" in key)
    assert "py${{ matrix.python-version }}" in windows_key
    versioned_windows_prefix = (
        "ccache-windows-x86_64-cuda13-py${{ matrix.python-version }}-"
    )
    assert workflow.count(versioned_windows_prefix) == 2  # primary key + restore prefix
