# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the zero-gcc, header-free AMD HIPRTC backend (``comfy_kitchen.backends.hiprtc``).

CPU unit tests run on every platform (Linux, Windows, ARM, non-ROCm CI) and verify:
- Header-free HIP source audit (zero ``#include`` directives across all kernel modules)
- Architecture normalization, dense kernel dispatch, and Split-KV GQA split heuristics
- ``ih_lut16[8192]`` state-transition LUT determinism and FWHT-128 orthogonality
- CPU reference parity for W8A8-DP4A dense (per-token, bias, ``g32``), dynamic 2-tier
  grouped MoE (NVFP4-E2M1 + st16x256), fused SwiGLU-k128 quant, and Split-KV GQA
  (``d=256``, FP16 & INT8 KV, causal/non-causal, extreme ``±350`` logits)

Live AMD GPU tests execute automatically when ``libhiprtc.so`` / ``libamdhip64.so``
and an AMD ROCm GPU (``/dev/kfd``) are present, and skip gracefully otherwise.
"""

from __future__ import annotations

import re

import pytest

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from comfy_kitchen.backends.hiprtc import (
    HIPRTC_PREAMBLE,
    HipRtcRuntime,
    build_ih_lut16,
    choose_qsa_gqa_splits,
    dyn2tier_moe_grouped_dp4a_cpu,
    dyn2tier_moe_grouped_dp4a_hip,
    fwht128_cpu,
    probe_hiprtc_available,
    qsa_gqa_d256_split_cpu,
    qsa_gqa_d256_split_hip,
    quant_act_k128_grouped_i8_cpu,
    quant_act_per_token_i8_cpu,
    quant_act_per_token_i8_hip,
    quantize_weights_per_channel_i8,
    select_dense_kernel,
    swiglu_quant_k128_grouped_i8_cpu,
    swiglu_quant_k128_grouped_i8_hip,
    w8a8_dp4a_dense_cpu,
    w8a8_dp4a_dense_hip,
    w8a8_wmma_dense_hip,
)
from comfy_kitchen.backends.hiprtc.dp4a_dense_hiprtc import (
    DP4A_DENSE_W32_SRC,
    DP4A_DENSE_W64_SRC,
    DP4A_WMMA_GFX11_SRC,
)
from comfy_kitchen.backends.hiprtc.dyn2tier_moe_hiprtc import (
    MOE_ST16_W32_SRC,
    MOE_W64_SRC,
    _e4m3_to_f32_np,
)
from comfy_kitchen.backends.hiprtc.hiprtc_runtime import _normalize_gcn_arch, get_arch_capabilities
from comfy_kitchen.backends.hiprtc.longctx_gqa_hiprtc import GQA_W32_SRC, GQA_W64_SRC

_HIPRTC_OK, _HIPRTC_REASON = probe_hiprtc_available()
_SKIP_NO_NUMPY = pytest.mark.skipif(np is None, reason="numpy required")
_SKIP_NO_ROCM = pytest.mark.skipif(
    (not _HIPRTC_OK) or (np is None),
    reason=f"AMD ROCm/HIPRTC GPU and numpy required ({_HIPRTC_REASON or 'unavailable'})",
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    num = float(np.linalg.norm(af - bf))
    den = float(np.linalg.norm(bf))
    return num / max(den, 1e-12)


def _check_finite(arr: np.ndarray, label: str) -> None:
    if not np.all(np.isfinite(arr)):
        bad = int(np.sum(~np.isfinite(arr)))
        raise AssertionError(f"{label}: found {bad} NaN/Inf elements")


def _pack_e4m3_positive(vals: np.ndarray) -> np.ndarray:
    """Encode small positive float scales to valid non-NaN E4M3FN uint8 codes."""
    return np.clip(np.rint(vals * 16.0), 8, 96).astype(np.uint8)


# ---------------------------------------------------------------------------
# CPU-Only Unit Tests (Run on All Platforms / CI Runners)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "src"),
    [
        ("preamble", HIPRTC_PREAMBLE),
        ("dp4a_dense_w64", DP4A_DENSE_W64_SRC),
        ("dp4a_dense_w32", DP4A_DENSE_W32_SRC),
        ("dp4a_wmma_gfx11", DP4A_WMMA_GFX11_SRC),
        ("dyn2tier_moe_w64", MOE_W64_SRC),
        ("dyn2tier_moe_w32", MOE_ST16_W32_SRC),
        ("longctx_gqa_w64", GQA_W64_SRC),
        ("longctx_gqa_w32", GQA_W32_SRC),
    ],
)
def test_hiprtc_sources_are_header_free(name: str, src: str):
    includes = re.findall(r"#\s*include\b", src)
    assert len(includes) == 0, f"{name} must be header-free, found {includes}"


def test_arch_normalization_and_probe_contract():
    assert _normalize_gcn_arch("gfx1100:sramecc-:xnack-") == "gfx1100"
    assert _normalize_gcn_arch("GFX1151") == "gfx1151"
    assert _normalize_gcn_arch("gfx1201:xnack+") == "gfx1201"
    ok, reason = probe_hiprtc_available()
    assert isinstance(ok, bool)
    if not ok:
        assert reason is None or isinstance(reason, str)


def test_dense_and_gqa_dispatch_heuristics():
    wave, kname, grid, block = select_dense_kernel("gfx1100", 1, 2048, 4096)
    assert wave == 64 and kname == "k_dp4a_w64_r1_sk4_m1" and grid == (2048, 1, 1) and block == (256, 1, 1)

    wave, kname, _, _ = select_dense_kernel("gfx1151", 8, 2048, 4096, g32=True)
    assert wave == 32 and kname == "k_dp4a_w32_oproj_sk4_g32_m8"

    wave, kname, _, _ = select_dense_kernel("gfx1100", 3, 317, 516)
    assert wave == 64 and kname == "k_dp4a_w64_generic"

    wave, kname, _, _ = select_dense_kernel("gfx1100", 16, 1024, 2048, mode="wmma")
    assert wave == 32 and kname == "k_wmma16_lds_m16"

    wave, kname, _, _ = select_dense_kernel("gfx1100", 32, 1024, 2048, mode="wmma")
    assert wave == 32 and kname == "k_wmma16_lds_m32"

    assert choose_qsa_gqa_splits(1, 16, 65536, num_wgps=40, is_int8=False) == 120
    assert choose_qsa_gqa_splits(1, 16, 65536, num_wgps=20, is_int8=False) == 60
    assert choose_qsa_gqa_splits(1, 16, 65536, num_wgps=40, is_int8=True) == 80
    assert choose_qsa_gqa_splits(1, 16, 1024, num_wgps=40, h_kv=2) == 20


def test_arch_capability_gating_and_selective_compilation(monkeypatch: pytest.MonkeyPatch):
    """Regression tests for wave-size / WMMA gating and selective module compilation."""
    # RDNA3 gfx1100 supports wave32, sudot4, and gfx11 WMMA.
    caps_1100 = get_arch_capabilities("gfx1100:sramecc-:xnack-")
    assert caps_1100["supports_wave32"] is True
    assert caps_1100["supports_sudot4"] is True
    assert caps_1100["supports_wmma_gfx11"] is True

    # CDNA3 gfx942 is strictly physical Wave64 without gfx11 WMMA.
    caps_942 = get_arch_capabilities("gfx942:sramecc+:xnack-")
    assert caps_942["supports_wave32"] is False
    assert caps_942["supports_sdot4"] is True
    assert caps_942["supports_wmma_gfx11"] is False

    # RDNA4 gfx1201 supports wave32 + sudot4, NOT gfx11 WMMA intrinsics.
    caps_1201 = get_arch_capabilities("gfx1201")
    assert caps_1201["supports_wave32"] is True
    assert caps_1201["supports_wmma_gfx11"] is False

    # Generic Wave32 dense source must NOT embed gfx11 WMMA intrinsics.
    assert "wmma_i32_16x16x16_iu8_w32" not in DP4A_DENSE_W32_SRC
    assert "wmma_i32_16x16x16_iu8_w32" in DP4A_WMMA_GFX11_SRC

    # CDNA gfx942 must stay Wave64 for auto/generic shapes and fail closed on wave32/wmma.
    for m, n, k, g32 in ((1, 2048, 4096, False), (8, 2048, 4096, True), (12, 32, 512, False)):
        wave, kname, _, _ = select_dense_kernel("gfx942", m, n, k, g32=g32)
        assert wave == 64, f"gfx942 must select wave64, got {wave} ({kname})"

    with pytest.raises(ValueError, match="gfx11"):
        select_dense_kernel("gfx942", 16, 1024, 2048, mode="wmma")
    with pytest.raises(ValueError, match="gfx11"):
        select_dense_kernel("gfx1201", 16, 1024, 2048, mode="wmma")
    with pytest.raises(ValueError, match="Wave32"):
        select_dense_kernel("gfx942", 8, 1024, 2048, mode="w32_sk4")

    # Partial-tile M=12 must NOT pick unguarded m8; g32 M=3 must pick general g32 kernel (not m1).
    wave_12, kname_12, _, _ = select_dense_kernel("gfx1100", 12, 32, 512)
    assert kname_12 != "k_dp4a_w32_1r2w_m8"
    assert wave_12 == 32 and kname_12 == "k_dp4a_w32_1r2w_m4"

    wave_g32, kname_g32, _, _ = select_dense_kernel("gfx1100", 3, 32, 4096, g32=True)
    assert kname_g32.endswith("_g32_gen")
    assert not kname_g32.endswith("_m1")
    assert wave_g32 == 64

    # shgu_sk2 must predicate row < N instead of early-returning before __syncthreads().
    shgu_idx = DP4A_DENSE_W64_SRC.index("dp4a_w64_shgu_sk2_impl")
    shgu_body = DP4A_DENSE_W64_SRC[shgu_idx : shgu_idx + 1200]
    assert "if (row >= N) return;" not in shgu_body
    assert "const bool valid = (row < N);" in shgu_body

    # Verify w8a8_dp4a_dense_hip compiles ONLY the single selected module.
    compiled_calls: list[tuple[int, bool]] = []

    class _DummyKernel:
        def launch(self, grid, block, args, stream=None):
            self.last = (grid, block, args, stream)

    class _DummyMod:
        def get_kernel(self, name: str):
            return _DummyKernel()

    class _DummyRT:
        arch = "gfx942"

    def _fake_get_mod(rt, wave: int = 64, *, wmma: bool = False):
        compiled_calls.append((wave, wmma))
        return _DummyMod()

    import comfy_kitchen.backends.hiprtc.dp4a_dense_hiprtc as dense_mod

    monkeypatch.setattr(dense_mod, "get_dp4a_dense_module", _fake_get_mod)
    kname_cdna = w8a8_dp4a_dense_hip(_DummyRT(), 0, 0, 0, 0, 0, 8, 2048, 4096, g32=True)  # type: ignore[arg-type]
    assert kname_cdna == "k_dp4a_w64_oproj_sk4_g32_m8"
    assert compiled_calls == [(64, False)]


@_SKIP_NO_NUMPY
def test_hiprtc_e4m3fn_nan_exhaustive():
    """Exhaustive 256-byte FP8 E4M3FN decode: 0x7f and 0xff must decode to NaN."""
    all_u8 = np.arange(256, dtype=np.uint8)
    decoded = _e4m3_to_f32_np(all_u8)
    assert np.isnan(decoded[0x7F])
    assert np.isnan(decoded[0xFF])
    finite_mask = np.ones(256, dtype=bool)
    finite_mask[0x7F] = False
    finite_mask[0xFF] = False
    assert np.all(np.isfinite(decoded[finite_mask]))
    assert decoded[0x7E] == pytest.approx(448.0)
    assert decoded[0xFE] == pytest.approx(-448.0)
    assert decoded[0x00] == 0.0
    assert decoded[0x80] == 0.0

    # Cross-check against PyTorch float8_e4m3fn when torch is installed.
    torch = pytest.importorskip("torch")
    if hasattr(torch, "float8_e4m3fn"):
        ref = torch.tensor(all_u8, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
        assert np.array_equal(np.isnan(decoded), np.isnan(ref))
        assert np.allclose(decoded[finite_mask], ref[finite_mask], rtol=0.0, atol=0.0)


def test_hiprtc_registry_registration_and_cpu_hidden_import():
    """Verify comfy_kitchen registers tensor-facing HIPRTC ops and imports cleanly with GPUs hidden."""
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    from comfy_kitchen.registry import registry

    caps_cpu = registry.list_backends()["hiprtc_cpu"]["capabilities"]
    for op_name in (
        "quant_act_per_token_i8",
        "w8a8_dp4a_dense",
        "qsa_gqa_d256_split",
        "swiglu_quant_k128_grouped_i8",
    ):
        assert op_name in caps_cpu, f"Expected {op_name} registered on hiprtc_cpu"

    # Exercise CPU fallback end-to-end through the registry.
    fn_dense = registry.get_implementation("w8a8_dp4a_dense", backend="hiprtc_cpu")
    x = torch.randn((3, 64), dtype=torch.float32)
    w = torch.randint(-127, 127, (16, 64), dtype=torch.int8)
    w_sc = torch.full((16,), 0.01, dtype=torch.float32)
    out_buf = torch.empty((3, 16), dtype=torch.float32)
    res = fn_dense(x, w, w_sc, out=out_buf, tile_m="auto")
    assert res is out_buf
    assert torch.isfinite(res).all()

    # Subprocess import with CUDA/HIP hidden must succeed cleanly.
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import comfy_kitchen, comfy_kitchen.backends.hiprtc as h; "
            "from comfy_kitchen.registry import registry; "
            "assert 'w8a8_dp4a_dense' in registry.list_backends()['hiprtc_cpu']['capabilities']; "
            "print('OK')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout


def test_hiprtc_module_unload_on_verify_error_and_torch_stream_default(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """Verify hipModuleUnload runs on post-load failure and tensor launches use torch current stream."""
    import ctypes
    import threading
    from comfy_kitchen.backends.hiprtc.hiprtc_runtime import (
        HipRtcRuntime,
        KernelMeta,
        _resolve_torch_tensor_stream,
    )

    # 1. Unload newly loaded HIP module if verify_zero_scratch raises.
    unloaded: list[int] = []

    class _FakeHip:
        def hipModuleLoadData(self, mod_ptr, hsaco):
            mod_ptr._obj.value = 0x12345
            return 0

        def hipModuleUnload(self, mod):
            unloaded.append(int(mod.value))
            return 0

    rt = HipRtcRuntime.__new__(HipRtcRuntime)
    rt.arch = "gfx1100"
    rt.hip = _FakeHip()
    rt.llvm_readobj = "/bin/true"
    rt.cache_dir = tmp_path
    rt._modules = []
    rt._module_cache = {}
    rt._cache_lock = threading.Lock()

    src = 'extern "C" __global__ void k() {}'
    name = "bad.hip"
    full_src = HIPRTC_PREAMBLE + "\n" + src
    opts = [
        "--offload-arch=gfx1100",
        "-O3",
        "-mwavefrontsize64",
        "-ffast-math",
        "-DCK_HAS_SUDOT4=1",
        "-DCK_HAS_SDOT4=0",
        "-DCK_HAS_WMMA_GFX11=1",
    ]
    key = rt._cache_key(full_src, opts, name)
    (tmp_path / f"{key}.hsaco").write_bytes(b"\x7fELF_FAKE")

    import comfy_kitchen.backends.hiprtc.hiprtc_runtime as rt_mod

    orig_parse = rt_mod.parse_hsaco_metadata
    try:
        rt_mod.parse_hsaco_metadata = lambda _hsaco, _readobj=None: {  # type: ignore[assignment]
            "k": KernelMeta(
                name="k",
                scratch_bytes=64,
                vgpr_count=32,
                sgpr_count=16,
                vgpr_spill_count=2,
                sgpr_spill_count=0,
                lds_bytes=0,
                wavefront_size=64,
            )
        }
        with pytest.raises(RuntimeError, match="spill"):
            rt.compile_module(src, wave=64, name=name)
        assert unloaded == [0x12345]
        assert len(rt._modules) == 0
        assert len(rt._module_cache) == 0
    finally:
        rt_mod.parse_hsaco_metadata = orig_parse

    # 2. _resolve_torch_tensor_stream returns None for non-tensor args and stream ptr for GPU tensors.
    assert _resolve_torch_tensor_stream([1, 2, ctypes.c_void_p(0)]) is None

    class _FakeStream:
        cuda_stream = 0xCAFEBABE

    class _FakeDev:
        pass

    class _FakeTensor:
        is_cuda = True
        device = _FakeDev()

        def data_ptr(self) -> int:
            return 0x1000

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: _FakeStream())
    resolved = _resolve_torch_tensor_stream([_FakeTensor()])
    assert isinstance(resolved, ctypes.c_void_p) and resolved.value == 0xCAFEBABE


@_SKIP_NO_NUMPY
def test_cpu_dense_moe_fwht_and_gqa_references():
    rng = np.random.default_rng(42)

    # 1. ih_lut16 determinism & FWHT-128 self-inverse orthogonality
    lut_a = build_ih_lut16()
    lut_b = build_ih_lut16()
    assert lut_a.shape == (8192,) and lut_a.dtype == np.uint16
    assert np.array_equal(lut_a, lut_b)

    x_fwht = rng.normal(0.0, 1.0, size=(3, 512)).astype(np.float32)
    x_roundtrip = fwht128_cpu(fwht128_cpu(x_fwht))
    assert _rel_l2(x_roundtrip, x_fwht) < 1e-6

    # 2. Dense CPU reference (per-token + bias + g32)
    x_f = rng.normal(0.0, 1.0, size=(4, 256)).astype(np.float16)
    w_f = rng.normal(0.0, 0.5, size=(64, 256)).astype(np.float32)
    w_i8, w_sc = quantize_weights_per_channel_i8(w_f)
    bias = rng.normal(0.0, 0.2, size=(64,)).astype(np.float16)
    y_dense = w8a8_dp4a_dense_cpu(x_f, w_i8, w_sc, bias=bias)
    assert y_dense.shape == (4, 64) and y_dense.dtype == np.float16
    _check_finite(y_dense, "cpu_dense")

    xg = x_f.astype(np.float32).reshape(4, 8, 32)
    am = np.max(np.abs(xg), axis=2)
    x_sc_g32 = np.where(am > 0.0, am / 127.0, 0.0).astype(np.float32)
    inv = np.where(am > 0.0, 127.0 / am, 0.0).astype(np.float32)
    x_i8_g32 = np.clip(np.rint(xg * inv[:, :, None]), -127, 127).astype(np.int8).reshape(4, 256)
    y_g32 = w8a8_dp4a_dense_cpu(None, w_i8, w_sc, x_i8=x_i8_g32, x_sc_g32=x_sc_g32)
    assert y_g32.shape == (4, 64) and np.all(np.isfinite(y_g32))

    # 3. Dynamic 2-tier grouped MoE + SwiGLU-k128 CPU reference (incl. m_e == 0)
    gu = rng.normal(0.0, 1.0, size=(6, 1024)).astype(np.float32)
    exp_off_sw = np.array([0, 2, 4, 6], dtype=np.int32)
    sw_q, sw_sc = swiglu_quant_k128_grouped_i8_cpu(gu, exp_off_sw, k_w4=2)
    assert sw_q.shape == (6, 512) and sw_sc.shape == (6, 4)
    _check_finite(sw_sc, "cpu_swiglu_sc")

    m_e_list = [0, 2, 1, 3]
    exp_off = np.zeros(len(m_e_list) + 1, dtype=np.int32)
    exp_off[1:] = np.cumsum(m_e_list, dtype=np.int32)
    t_rows = int(exp_off[-1])
    exp_ids = np.arange(len(m_e_list), dtype=np.int32)
    tok_idx = rng.integers(0, 3, size=(t_rows,), dtype=np.int32)
    x_src = rng.normal(0.0, 1.0, size=(3, 512)).astype(np.float32)
    xr_i, xr_s = quant_act_k128_grouped_i8_cpu(x_src, apply_fwht=False)
    xf_i, xf_s = quant_act_k128_grouped_i8_cpu(x_src, apply_fwht=True)
    w4_p = rng.integers(0, 256, size=(4, 32, 256), dtype=np.uint8)
    w4_b = _pack_e4m3_positive(rng.uniform(0.5, 2.0, size=(4, 32, 32)).astype(np.float32))
    w4_g = rng.uniform(0.02, 0.06, size=(4,)).astype(np.float32)
    st_t = rng.integers(0, 0xFFFFFFFF, size=(4, 2, 2, 328), dtype=np.uint32)
    st_t[:, :, :, 320:328] = np.uint32(0x3C80 | (0x3C40 << 16))
    y_moe = dyn2tier_moe_grouped_dp4a_cpu(
        xr_i, xr_s, xf_i, xf_s, tok_idx, exp_off, exp_ids, w4_p, w4_b, w4_g, st_t, 2, 32, 512, ih_lut16=lut_a
    )
    assert y_moe.shape == (t_rows, 32)
    _check_finite(y_moe, "cpu_moe")

    # 4. Split-KV GQA d=256 CPU reference (FP16 + INT8 KV + extreme ±350 logits)
    q = rng.normal(0.0, 2.0, size=(4, 16, 256)).astype(np.float16)
    k = rng.normal(0.0, 2.0, size=(2, 137, 256)).astype(np.float16)
    v = rng.normal(0.0, 1.0, size=(2, 137, 256)).astype(np.float16)
    q[:, :, :64] = np.float16(5.0)
    k[:, 0, :64] = np.float16(18.0)
    k[:, 1, :64] = np.float16(-18.0)
    out_fp = qsa_gqa_d256_split_cpu(q, k, v, causal=True)
    assert out_fp.shape == (4, 16, 256) and out_fp.dtype == np.float16
    _check_finite(out_fp, "cpu_gqa_fp16_extreme")

    k_am = np.max(np.abs(k.astype(np.float32)), axis=2)
    v_am = np.max(np.abs(v.astype(np.float32)), axis=2)
    k_sc = np.where(k_am > 0.0, k_am / 127.0, 0.0).astype(np.float32)
    v_sc = np.where(v_am > 0.0, v_am / 127.0, 0.0).astype(np.float32)
    k_i8 = np.clip(np.rint(k.astype(np.float32) * (127.0 / np.maximum(k_am, 1e-38))[:, :, None]), -127, 127).astype(np.int8)
    v_i8 = np.clip(np.rint(v.astype(np.float32) * (127.0 / np.maximum(v_am, 1e-38))[:, :, None]), -127, 127).astype(np.int8)
    out_i8 = qsa_gqa_d256_split_cpu(q, k_i8, v_i8, causal=False, k_sc=k_sc, v_sc=v_sc)
    assert out_i8.shape == (4, 16, 256) and out_i8.dtype == np.float16
    _check_finite(out_i8, "cpu_gqa_int8_extreme")


# ---------------------------------------------------------------------------
# Live AMD ROCm GPU Verification Suite (Skipped on Non-ROCm CI)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def hip_runtime():
    if not _HIPRTC_OK:
        pytest.skip(f"AMD ROCm/HIPRTC GPU required ({_HIPRTC_REASON or 'unavailable'})")
    rt = HipRtcRuntime(max_alloc_gib=11.5)
    try:
        yield rt
    finally:
        rt.close()


@_SKIP_NO_ROCM
def test_hip_quant_and_dense_parity_and_determinism(hip_runtime: HipRtcRuntime):
    rng = np.random.default_rng(101)
    for dtype_str, np_dt in (("fp16", np.float16), ("fp32", np.float32)):
        for m, k in ((1, 528), (3, 2048), (7, 4096)):
            x = rng.normal(0.0, 1.5, size=(m, k)).astype(np_dt)
            ref_q, ref_sc = quant_act_per_token_i8_cpu(x)
            dx = hip_runtime.alloc_from(x)
            dq = hip_runtime.alloc(m * k)
            dsc = hip_runtime.alloc(m * 4)
            dq.poison_nan(fp16=False)
            dsc.poison_nan(fp16=False)
            quant_act_per_token_i8_hip(hip_runtime, dx, dq, dsc, m, k, input_dtype=dtype_str)
            hip_runtime.sync()
            got_q = dq.copy_to(np.empty((m, k), dtype=np.int8))
            got_sc = dsc.copy_to(np.empty(m, dtype=np.float32))
            _check_finite(got_sc, f"quant_{dtype_str}_{m}x{k}")
            assert float(np.max(np.abs(got_sc - ref_sc))) <= 1e-6
            assert int(np.max(np.abs(got_q.astype(np.int32) - ref_q.astype(np.int32)))) <= 1
            dx.free()
            dq.free()
            dsc.free()

    cases = [
        (1, 2048, 4096, "w64_sk4", False, False),
        (4, 2048, 4096, "w64_sk4", False, False),
        (8, 2048, 4096, "w64_sk4", True, False),
        (16, 2048, 4096, "w32_sk4", False, False),
        (1, 2048, 4096, "auto", False, True),
        (8, 2048, 4096, "w32_sk4", False, True),
        (3, 317, 528, "w32_1r2w", True, False),
        (12, 32, 512, "auto", False, False),
        (12, 32, 512, "w32_1r2w", False, False),
        (3, 32, 4096, "auto", False, True),
        (7, 317, 516, "auto", True, False),
        (1, 1024, 2048, "w64_shgu_sk2", False, False),
        (1, 3, 2048, "w64_shgu_sk2", False, False),
        (16, 1024, 2048, "wmma", False, False),
        (25, 317, 528, "wmma", True, False),
    ]
    for m, n, k, mode, use_bias, is_g32 in cases:
        w_f = rng.normal(0.0, 0.5, size=(n, k)).astype(np.float32)
        w_i8, w_sc = quantize_weights_per_channel_i8(w_f)
        x_f = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
        if is_g32:
            n_g32 = k // 32
            xg = x_f.astype(np.float32).reshape(m, n_g32, 32)
            am = np.max(np.abs(xg), axis=2)
            x_sc = np.where(am > 0, am / 127.0, 0.0).astype(np.float32)
            inv = np.where(am > 0, 127.0 / am, 0.0).astype(np.float32)
            x_i8 = np.clip(np.rint(xg * inv[:, :, None]), -127, 127).astype(np.int8).reshape(m, k)
            ref = w8a8_dp4a_dense_cpu(None, w_i8, w_sc, x_i8=x_i8, x_sc_g32=x_sc)
            bias_arr = None
        else:
            x_i8, x_sc = quant_act_per_token_i8_cpu(x_f)
            bias_arr = rng.normal(0.0, 0.3, size=(n,)).astype(np.float16) if use_bias else None
            ref = w8a8_dp4a_dense_cpu(None, w_i8, w_sc, bias=bias_arr, x_i8=x_i8, x_sc=x_sc)

        dx = hip_runtime.alloc_from(x_i8)
        dxs = hip_runtime.alloc_from(x_sc)
        dw = hip_runtime.alloc_from(w_i8)
        dws = hip_runtime.alloc_from(w_sc)
        db = hip_runtime.alloc_from(bias_arr) if bias_arr is not None else None
        dy = hip_runtime.alloc(m * n * 2)

        prev_bits = None
        for _ in range(5):
            dy.poison_nan(fp16=True)
            if mode == "wmma":
                w8a8_wmma_dense_hip(hip_runtime, dx, dxs, dw, dws, dy, m, n, k, bias=db)
            else:
                w8a8_dp4a_dense_hip(hip_runtime, dx, dxs, dw, dws, dy, m, n, k, bias=db, mode=mode, g32=is_g32)
            hip_runtime.sync()
            got = dy.copy_to(np.empty((m, n), dtype=np.float16))
            _check_finite(got, f"dense_{mode}_{m}x{n}x{k}")
            bits = got.view(np.uint16).copy()
            if prev_bits is not None:
                assert np.array_equal(bits, prev_bits)
            prev_bits = bits

        assert _rel_l2(got, ref) <= 5e-4
        for buf in (dx, dxs, dw, dws, dy):
            buf.free()
        if db is not None:
            db.free()


@_SKIP_NO_ROCM
def test_hip_dyn2tier_moe_and_swiglu_parity(hip_runtime: HipRtcRuntime):
    rng = np.random.default_rng(202)
    lut16 = build_ih_lut16()
    dlut = hip_runtime.alloc_from(lut16)
    try:
        for t_rows, k, k_w4 in ((8, 512, 3), (17, 512, 5), (12, 1024, 4)):
            gu = rng.normal(0.0, 1.0, size=(t_rows, 2 * k)).astype(np.float32)
            exp_off = np.linspace(0, t_rows, k_w4 + 2, dtype=np.int32)
            ref_q, ref_sc = swiglu_quant_k128_grouped_i8_cpu(gu, exp_off, k_w4)
            dgu = hip_runtime.alloc_from(gu)
            deo = hip_runtime.alloc_from(exp_off)
            dq = hip_runtime.alloc(t_rows * k)
            dsc = hip_runtime.alloc(t_rows * (k // 128) * 4)
            dq.poison_nan(fp16=False)
            dsc.poison_nan(fp16=False)
            swiglu_quant_k128_grouped_i8_hip(hip_runtime, dgu, deo, dq, dsc, t_rows, k, k_w4)
            hip_runtime.sync()
            got_q = dq.copy_to(np.empty((t_rows, k), dtype=np.int8))
            got_sc = dsc.copy_to(np.empty((t_rows, k // 128), dtype=np.float32))
            _check_finite(got_sc, f"swiglu_quant_{t_rows}x{k}")
            assert float(np.max(np.abs(got_sc - ref_sc))) <= 2e-5
            assert int(np.max(np.abs(got_q.astype(np.int32) - ref_q.astype(np.int32)))) <= 1
            for buf in (dgu, deo, dq, dsc):
                buf.free()

        moe_configs = [
            ("gu_m1_unified", 1024, 2048, [1, 1, 1, 1, 1, 1, 1, 1], 3, True, "unified_m1", True, False),
            ("gu_m1_splitk", 1024, 2048, [1, 1, 1, 1, 1, 1, 1, 1], 3, True, "unified_m1_sk", True, True),
            ("gu_var_me_unified", 1024, 2048, [0, 1, 3, 5, 2, 0, 6], 3, True, "unified_gen", False, False),
            ("dn_var_me_split", 2048, 512, [1, 0, 2, 4, 3, 5, 1], 4, False, "split_1stream", False, False),
        ]
        for cname, n, k, m_e_list, k_w4, indirect_x, mode, is_m1, sk_m1 in moe_configs:
            e_uniq = len(m_e_list)
            exp_off = np.zeros(e_uniq + 1, dtype=np.int32)
            exp_off[1:] = np.cumsum(m_e_list, dtype=np.int32)
            t_rows = int(exp_off[-1])
            m_tok = max(1, (t_rows + 1) // 2) if indirect_x else t_rows
            tok_idx = rng.integers(0, m_tok, size=(t_rows,), dtype=np.int32)
            exp_ids = np.arange(e_uniq, dtype=np.int32)
            x_src = rng.normal(0.0, 1.0, size=(m_tok, k)).astype(np.float32)
            x_raw_i8, x_raw_sc = quant_act_k128_grouped_i8_cpu(x_src, apply_fwht=False)
            x_fwh_i8, x_fwh_sc = quant_act_k128_grouped_i8_cpu(x_src, apply_fwht=True)
            w4_packed = rng.integers(0, 256, size=(e_uniq, n, k // 2), dtype=np.uint8)
            w4_bs = _pack_e4m3_positive(rng.uniform(0.5, 4.0, size=(e_uniq, n, k // 16)).astype(np.float32))
            w4_gs = rng.uniform(0.02, 0.08, size=(e_uniq,)).astype(np.float32)
            st_tiles = rng.integers(0, 0xFFFFFFFF, size=(e_uniq, n // 16, k // 256, 328), dtype=np.uint32)
            st_tiles[:, :, :, 320:328] = np.uint32(0x3C80 | (0x3C40 << 16))

            ref = dyn2tier_moe_grouped_dp4a_cpu(
                x_raw_i8, x_raw_sc, x_fwh_i8, x_fwh_sc, tok_idx, exp_off, exp_ids,
                w4_packed, w4_bs, w4_gs, st_tiles, k_w4, n, k, indirect_x=indirect_x, ih_lut16=lut16,
            )
            bufs = [
                hip_runtime.alloc_from(a)
                for a in (x_raw_i8, x_raw_sc, x_fwh_i8, x_fwh_sc, tok_idx, exp_off, exp_ids, w4_packed, w4_bs, w4_gs, st_tiles)
            ]
            dy = hip_runtime.alloc(t_rows * n * 4)
            prev_bits = None
            for _ in range(5):
                dy.poison_nan(fp16=False)
                dyn2tier_moe_grouped_dp4a_hip(
                    hip_runtime, *bufs, dlut, dy, e_uniq, k_w4, n, k,
                    indirect_x=indirect_x, is_m1=is_m1, split_k_m1=sk_m1, mode=mode,
                )
                hip_runtime.sync()
                got = dy.copy_to(np.empty((t_rows, n), dtype=np.float32))
                _check_finite(got, f"moe_{cname}")
                bits = got.view(np.uint32).copy()
                if prev_bits is not None:
                    assert np.array_equal(bits, prev_bits)
                prev_bits = bits
            assert _rel_l2(got, ref) <= 5e-4
            for b in (*bufs, dy):
                b.free()

        # Verify FP8 E4M3FN reserved NaN codes (0x7f, 0xff) propagate as NaN on GPU.
        n_nan, k_nan = 16, 256
        exp_off_n = np.array([0, 1], dtype=np.int32)
        exp_ids_n = np.array([0], dtype=np.int32)
        tok_idx_n = np.array([0], dtype=np.int32)
        x_src_n = np.ones((1, k_nan), dtype=np.float32)
        xr_i, xr_s = quant_act_k128_grouped_i8_cpu(x_src_n, apply_fwht=False)
        xf_i, xf_s = quant_act_k128_grouped_i8_cpu(x_src_n, apply_fwht=True)
        w4_p_n = np.full((1, n_nan, k_nan // 2), 0x11, dtype=np.uint8)
        w4_b_n = np.full((1, n_nan, k_nan // 16), 0x38, dtype=np.uint8)  # 1.0
        w4_b_n[0, 0, 0] = 0x7F  # +NaN
        w4_b_n[0, 1, 0] = 0xFF  # -NaN
        w4_g_n = np.array([1.0], dtype=np.float32)
        st_t_n = np.zeros((1, 1, 1, 328), dtype=np.uint32)
        bufs_n = [
            hip_runtime.alloc_from(a)
            for a in (xr_i, xr_s, xf_i, xf_s, tok_idx_n, exp_off_n, exp_ids_n, w4_p_n, w4_b_n, w4_g_n, st_t_n)
        ]
        dy_n = hip_runtime.alloc(n_nan * 4)
        dyn2tier_moe_grouped_dp4a_hip(
            hip_runtime, *bufs_n, dlut, dy_n, 1, 1, n_nan, k_nan,
            indirect_x=True, is_m1=True, mode="unified_m1",
        )
        hip_runtime.sync()
        got_n = dy_n.copy_to(np.empty((1, n_nan), dtype=np.float32))
        assert np.isnan(got_n[0, 0]) and np.isnan(got_n[0, 1])
        assert np.all(np.isfinite(got_n[0, 2:]))
        for b in (*bufs_n, dy_n):
            b.free()
    finally:
        dlut.free()


@_SKIP_NO_ROCM
def test_hip_longctx_gqa_and_hipgraph_and_zero_scratch(hip_runtime: HipRtcRuntime):
    rng = np.random.default_rng(303)
    cases = [
        ("fp16_m1_odd137_nc", 1, 16, 2, 137, 8, False, False, False, False),
        ("fp16_m1_empty_splits", 1, 16, 2, 17, 32, False, False, False, False),
        ("fp16_m4_odd2049_ca", 4, 16, 2, 2049, 20, True, False, False, False),
        ("fp16_m8_extreme_350", 8, 16, 2, 256, 8, False, False, True, False),
        ("int8_m8_odd2049_ca", 8, 16, 2, 2049, 20, True, True, False, False),
        ("fp16_m4_g32_fused_out", 4, 16, 2, 256, 8, True, False, False, True),
    ]
    for cname, m, h_q, h_kv, seq_len, nsp, causal, is_int8, extreme, g32_out in cases:
        if extreme:
            q_f = rng.normal(0.0, 2.0, size=(m, h_q, 256)).astype(np.float16)
            k_f = rng.normal(0.0, 2.0, size=(h_kv, seq_len, 256)).astype(np.float16)
            q_f[:, :, :64] = np.float16(5.0)
            k_f[:, 0, :64] = np.float16(18.0)
            k_f[:, 1, :64] = np.float16(-18.0)
            v_f = rng.normal(0.0, 1.0, size=(h_kv, seq_len, 256)).astype(np.float16)
        else:
            q_f = rng.normal(0.0, 0.7, size=(m, h_q, 256)).astype(np.float16)
            k_f = rng.normal(0.0, 0.7, size=(h_kv, seq_len, 256)).astype(np.float16)
            v_f = rng.normal(0.0, 0.7, size=(h_kv, seq_len, 256)).astype(np.float16)

        if is_int8:
            k_am = np.max(np.abs(k_f.astype(np.float32)), axis=2)
            v_am = np.max(np.abs(v_f.astype(np.float32)), axis=2)
            k_sc = np.where(k_am > 0, k_am / 127.0, 0.0).astype(np.float32)
            v_sc = np.where(v_am > 0, v_am / 127.0, 0.0).astype(np.float32)
            k_store = np.clip(np.rint(k_f.astype(np.float32) * (127.0 / np.maximum(k_am, 1e-38))[:, :, None]), -127, 127).astype(np.int8)
            v_store = np.clip(np.rint(v_f.astype(np.float32) * (127.0 / np.maximum(v_am, 1e-38))[:, :, None]), -127, 127).astype(np.int8)
            ref = qsa_gqa_d256_split_cpu(q_f, k_store, v_store, causal=causal, k_sc=k_sc, v_sc=v_sc)
            dk, dv = hip_runtime.alloc_from(k_store), hip_runtime.alloc_from(v_store)
            dks, dvs = hip_runtime.alloc_from(k_sc), hip_runtime.alloc_from(v_sc)
        else:
            ref = qsa_gqa_d256_split_cpu(q_f, k_f, v_f, causal=causal)
            dk, dv = hip_runtime.alloc_from(k_f), hip_runtime.alloc_from(v_f)
            dks, dvs = None, None

        dq = hip_runtime.alloc_from(q_f)
        dpo = hip_runtime.alloc(m * h_q * nsp * 256 * 4)
        dpm = hip_runtime.alloc(m * h_q * nsp * 4)
        dpl = hip_runtime.alloc(m * h_q * nsp * 4)
        dout = hip_runtime.alloc(m * h_q * 256 * (1 if g32_out else 2))
        dout_sc = hip_runtime.alloc(m * h_q * 8 * 4) if g32_out else None

        prev_bits = None
        for _ in range(5):
            dpo.poison_nan(fp16=False)
            dpm.poison_nan(fp16=False)
            dpl.poison_nan(fp16=False)
            dout.poison_nan(fp16=not g32_out)
            if dout_sc is not None:
                dout_sc.poison_nan(fp16=False)
            qsa_gqa_d256_split_hip(
                hip_runtime, dq, dk, dv, dpo, dpm, dpl, dout, m, h_q, h_kv, seq_len,
                n_splits=nsp, causal=causal, k_sc=dks, v_sc=dvs, out_sc_g32=dout_sc,
            )
            hip_runtime.sync()
            if g32_out:
                got_q = dout.copy_to(np.empty((m, h_q, 256), dtype=np.int8))
                got_sc = dout_sc.copy_to(np.empty((m, h_q, 8), dtype=np.float32))
                _check_finite(got_sc, f"gqa_{cname}_sc")
                got = (got_q.astype(np.float32).reshape(m, h_q, 8, 32) * got_sc[:, :, :, None]).reshape(m, h_q, 256)
                bits = got_q.copy()
            else:
                got = dout.copy_to(np.empty((m, h_q, 256), dtype=np.float16))
                _check_finite(got, f"gqa_{cname}")
                bits = got.view(np.uint16).copy()
            if prev_bits is not None:
                assert np.array_equal(bits, prev_bits)
            prev_bits = bits

        assert _rel_l2(got, ref) <= (1.5e-2 if g32_out else 1e-3)
        for b in (dq, dk, dv, dpo, dpm, dpl, dout):
            b.free()
        if dks is not None and dvs is not None:
            dks.free()
            dvs.free()
        if dout_sc is not None:
            dout_sc.free()

    # hipGraph capture + 5/5 bitwise replay
    m, n, k = 4, 512, 512
    x_f = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float16)
    w_i8, w_sc = quantize_weights_per_channel_i8(rng.normal(0.0, 0.5, size=(n, k)).astype(np.float32))
    ref_g = w8a8_dp4a_dense_cpu(x_f, w_i8, w_sc)
    dx, dxi, dxs = hip_runtime.alloc_from(x_f), hip_runtime.alloc(m * k), hip_runtime.alloc(m * 4)
    dw, dws, dy = hip_runtime.alloc_from(w_i8), hip_runtime.alloc_from(w_sc), hip_runtime.alloc(m * n * 2)

    def _body(st):
        quant_act_per_token_i8_hip(hip_runtime, dx, dxi, dxs, m, k, input_dtype="fp16", stream=st)
        w8a8_dp4a_dense_hip(hip_runtime, dxi, dxs, dw, dws, dy, m, n, k, mode="w32_1r2w", stream=st)

    graph = hip_runtime.capture_graph(_body)
    prev = None
    for _ in range(5):
        dy.poison_nan(fp16=True)
        graph.launch()
        hip_runtime.sync()
        got_g = dy.copy_to(np.empty((m, n), dtype=np.float16))
        _check_finite(got_g, "hipgraph_replay")
        bits = got_g.view(np.uint16).copy()
        if prev is not None:
            assert np.array_equal(bits, prev)
        prev = bits
    assert _rel_l2(got_g, ref_g) <= 5e-4
    graph.destroy()
    for b in (dx, dxi, dxs, dw, dws, dy):
        b.free()

    # Verify 0 B scratch & 0 VGPR/SGPR spills across all compiled kernels
    metas = hip_runtime.all_kernel_metas()
    assert len(metas) > 0
    for nm, meta in metas.items():
        assert meta["scratch_bytes"] == 0, f"Scratch spill in {nm}: {meta}"
        assert meta["vgpr_spill"] == 0, f"VGPR spill in {nm}: {meta}"
        assert meta["sgpr_spill"] == 0, f"SGPR spill in {nm}: {meta}"


def test_hiprtc_g32_validation_capacity_wmma_and_split_selector():
    """Verify g32 scale/capacity validation, WMMA compatibility checks, and GQA split keyword dispatch."""
    import ctypes
    from comfy_kitchen.backends.hiprtc.dp4a_dense_hiprtc import (
        quant_act_per_token_i8_hip,
        select_dense_kernel,
        w8a8_dp4a_dense_hip,
    )
    from comfy_kitchen.backends.hiprtc.hiprtc_runtime import HipRtcRuntime

    # 1. WMMA rejects non-multiple-of-16 K and g32=True before compilation.
    with pytest.raises(ValueError, match="K % 16"):
        select_dense_kernel("gfx1100", 16, 64, 20, mode="wmma")
    with pytest.raises(ValueError, match="incompatible with g32"):
        select_dense_kernel("gfx1100", 16, 64, 64, mode="wmma", g32=True)

    # 2. GQA split selector with keyword arguments gives 120 splits for 64K ctx on 40-WGP (80-CU).
    assert choose_qsa_gqa_splits(1, 16, 65536, num_wgps=40, h_kv=2) == 120

    # 3. Buffer capacity validation rejects undersized quantizer / dense / g32 buffers before launch.
    class _StubBuf:
        def __init__(self, nbytes: int, shape=None):
            self.nbytes = nbytes
            if shape is not None:
                self.shape = shape

    rt = HipRtcRuntime.__new__(HipRtcRuntime)
    rt.arch = "gfx1100"
    with pytest.raises(ValueError, match="out_i8x4 capacity"):
        quant_act_per_token_i8_hip(rt, _StubBuf(1 * 64 * 2), _StubBuf(4), _StubBuf(4), 1, 64)
    with pytest.raises(ValueError, match="out_sc capacity"):
        quant_act_per_token_i8_hip(rt, _StubBuf(1 * 64 * 2), _StubBuf(64), _StubBuf(1), 1, 64)
    with pytest.raises(ValueError, match="x_sc \\(g32\\) capacity"):
        w8a8_dp4a_dense_hip(
            rt, _StubBuf(4096), _StubBuf(4), _StubBuf(4096), _StubBuf(4), _StubBuf(2), 1, 1, 4096, g32=True
        )
    with pytest.raises(ValueError, match="y_out capacity"):
        w8a8_dp4a_dense_hip(
            rt, _StubBuf(64), _StubBuf(4), _StubBuf(64 * 4), _StubBuf(16), _StubBuf(2), 1, 4, 64, g32=False
        )

    # 4. Torch HIP wrapper rejects unquantized g32=True before launching kernel.
    torch = pytest.importorskip("torch")
    import comfy_kitchen.backends.hiprtc as hiprtc_pkg

    hip_fn = hiprtc_pkg._HIP_MODULE.w8a8_dp4a_dense
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        x_f16 = torch.zeros((1, 4096), dtype=torch.float16, device=dev)
        w_i8 = torch.zeros((1, 4096), dtype=torch.int8, device=dev)
        w_sc = torch.ones((1,), dtype=torch.float32, device=dev)
        with pytest.raises(ValueError, match="g32=True requires prequantized"):
            hip_fn(x_f16, w_i8, w_sc, g32=True)
        # Also reject undersized preallocated out on quantizer
        q_fn = hiprtc_pkg._HIP_MODULE.quant_act_per_token_i8
        with pytest.raises(ValueError, match="out_i8x4 must be contiguous"):
            q_fn(x_f16, out_i8x4=torch.empty((1, 1), dtype=torch.int32, device=dev))
    del ctypes


def test_hiprtc_cache_verification_and_device_scope_restore(tmp_path):
    """Verify strict scratch revalidation on cache hit and HIP device save/restore across load/launch."""
    import ctypes
    import threading
    import comfy_kitchen.backends.hiprtc.hiprtc_runtime as rt_mod
    from comfy_kitchen.backends.hiprtc.hiprtc_runtime import HipRtcRuntime, KernelMeta

    dev_state = {"cur": 0, "set_calls": [], "launch_dev": None, "load_dev": None}

    class _MockHip:
        def hipGetDevice(self, out_ptr):
            out_ptr._obj.value = dev_state["cur"]
            return 0

        def hipSetDevice(self, dev_id):
            dev_state["set_calls"].append(int(dev_id))
            dev_state["cur"] = int(dev_id)
            return 0

        def hipModuleLoadData(self, mod_ptr, _hsaco):
            dev_state["load_dev"] = dev_state["cur"]
            mod_ptr._obj.value = 0xABCDE
            return 0

        def hipModuleUnload(self, _mod):
            return 0

        def hipModuleLaunchKernel(self, *_args):
            dev_state["launch_dev"] = dev_state["cur"]
            return 0

    rt = HipRtcRuntime.__new__(HipRtcRuntime)
    rt.device_id = 1
    rt.arch = "gfx1100"
    rt.hip = _MockHip()
    rt.stream = ctypes.c_void_p(0x10)
    rt.llvm_readobj = "/bin/true"
    rt.cache_dir = tmp_path
    rt._modules = []
    rt._module_cache = {}
    rt._cache_lock = threading.Lock()
    rt._key_locks = {}

    src = 'extern "C" __global__ void k_spill() {}'
    name = "spill_cache.hip"
    full_src = HIPRTC_PREAMBLE + "\n" + src
    opts = [
        "--offload-arch=gfx1100",
        "-O3",
        "-mwavefrontsize64",
        "-ffast-math",
        "-DCK_HAS_SUDOT4=1",
        "-DCK_HAS_SDOT4=0",
        "-DCK_HAS_WMMA_GFX11=1",
    ]
    key = rt._cache_key(full_src, opts, name)
    (tmp_path / f"{key}.hsaco").write_bytes(b"\x7fELF_FAKE")

    orig_parse = rt_mod.parse_hsaco_metadata
    try:
        rt_mod.parse_hsaco_metadata = lambda _hsaco, _readobj=None: {  # type: ignore[assignment]
            "k_spill": KernelMeta(
                name="k_spill",
                scratch_bytes=32,
                vgpr_count=32,
                sgpr_count=16,
                vgpr_spill_count=1,
                sgpr_spill_count=0,
                lds_bytes=0,
                wavefront_size=64,
            )
        }
        # First call with verification disabled loads on device 1 and restores device 0.
        hm = rt.compile_module(src, wave=64, name=name, verify_zero_scratch_flag=False)
        assert hm is not None
        assert dev_state["load_dev"] == 1
        assert dev_state["cur"] == 0

        # Subsequent stricter call hits cache but MUST still enforce scratch verification!
        with pytest.raises(RuntimeError, match="spill"):
            rt.compile_module(src, wave=64, name=name, verify_zero_scratch_flag=True)

        # Launch switches to device 1 and restores device 0 afterward.
        rt.launch_kernel(ctypes.c_void_p(0x99), (1, 1, 1), (64, 1, 1), [1])
        assert dev_state["launch_dev"] == 1
        assert dev_state["cur"] == 0
    finally:
        rt_mod.parse_hsaco_metadata = orig_parse


def test_rocm_init_priority_retains_hiprtc_amd():
    """Verify comfy_kitchen/__init__.py preserves hiprtc_amd when configuring ROCm priority."""
    from pathlib import Path

    init_src = (Path(__file__).resolve().parents[1] / "comfy_kitchen" / "__init__.py").read_text(encoding="utf-8")
    assert '"hip", "hiprtc_amd"' in init_src
