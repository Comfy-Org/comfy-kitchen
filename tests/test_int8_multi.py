# SPDX-License-Identifier: Apache-2.0
"""int8_linear_multi: up to three INT8 weights over one activation, quantized once (one GEMM
launch with a concat or SwiGLU epilogue on gfx1151), against the single-weight INT8 linear
each output column must reproduce bit for bit."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

import comfy_kitchen as ck
from comfy_kitchen.tensor import (
    QuantizedTensor,
    int8_linear_multi,
    int8_linear_multi_fuses,
    int8_linear_multi_operands,
)

_HIP = (torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None
        and ck.list_backends().get("hip", {}).get("available", False))
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _gfx1151() -> bool:
    if not _HIP:
        return False
    from comfy_kitchen.backends import hip

    return hip._gfx_arch() == "gfx1151"


def _weight(n, k, seed, convrot=True, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    w = (torch.randn(n, k, generator=g, device=device) * 0.02).to(torch.bfloat16)
    kw = {"convrot": True, "convrot_groupsize": 256} if convrot else {}
    return QuantizedTensor.from_float(w, "TensorWiseINT8Layout", per_channel=True, **kw)


def _act(m, k, seed=0, device="cuda", dtype=torch.bfloat16):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(1, m, k, generator=g, device=device).to(dtype)


def _swiglu_ref(x, gate, up):
    g, u = F.linear(x, gate), F.linear(x, up)
    return (F.silu(g.float()) * u.float()).to(g.dtype)


class _CountGemm:
    """Proxy over the HIP extension: per-weight int8_gemm launches and served multi launches."""

    def __init__(self, real):
        self._real, self.single, self.multi_served = real, 0, 0

    def __getattr__(self, name):
        if name == "int8_gemm":
            def gemm(*args):
                self.single += 1
                return self._real.int8_gemm(*args)
            return gemm
        if name == "int8_gemm_multi":
            def multi(*args):
                served = self._real.int8_gemm_multi(*args)
                self.multi_served += int(bool(served))
                return served
            return multi
        return getattr(self._real, name)


@requires_gpu
@torch.inference_mode()
@pytest.mark.parametrize("convrot", [True, False])
@pytest.mark.parametrize(("m", "k", "ns"), [
    (4096, 1024, (1024, 1024, 1024)),   # QKV, one launch on gfx1151
    (1280, 3072, (1024, 512, 512)),     # full raw tiles vs multi-weight schedule
    (1281, 3072, (1024, 512, 512)),     # partial second tile in final pair
    (1037, 1024, (512, 256, 384)),      # odd M, unequal widths
    (300, 1024, (512, 512)),            # small M: per-weight GEMMs from one quantization
    (1500, 2048, (640,)),               # a single weight
])
def test_concat_is_bitwise_the_separate_linears(convrot, m, k, ns):
    x = _act(m, k)
    ws = [_weight(n, k, 10 + i, convrot) for i, n in enumerate(ns)]
    out = int8_linear_multi(x, ws)
    ref = torch.cat([F.linear(x, w) for w in ws], dim=-1)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert torch.equal(out, ref)


@requires_gpu
@torch.inference_mode()
@pytest.mark.parametrize(("m", "k", "n"), [(4096, 1024, 1536), (1500, 3072, 1024), (300, 1024, 512)])
def test_swiglu_is_bitwise_silu_of_the_stored_products(m, k, n):
    x = _act(m, k)
    gate, up = _weight(n, k, 1), _weight(n, k, 2)
    out = int8_linear_multi(x, (gate, up), swiglu=True)
    assert torch.equal(out, _swiglu_ref(x, gate, up))


@requires_gpu
@torch.inference_mode()
def test_swiglu_single_fused_weight_splits_its_row_halves():
    k, n = 1024, 768
    gate_up = _weight(2 * n, k, 3)
    x = _act(2048, k)
    out = int8_linear_multi(x, (gate_up,), swiglu=True)
    full = F.linear(x, gate_up)
    ref = (F.silu(full[..., :n].float()) * full[..., n:].float()).to(full.dtype)
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _gfx1151(), reason="the multi-weight kernel is gfx1151-only")
@torch.inference_mode()
@pytest.mark.parametrize("swiglu", [False, True])
def test_gfx1151_serves_large_m_in_one_launch(monkeypatch, swiglu):
    from comfy_kitchen.backends import hip

    proxy = _CountGemm(hip._C)
    monkeypatch.setattr(hip, "_C", proxy)
    x = _act(4096, 1024)
    ws = [_weight(1024, 1024, 20 + i) for i in range(2 if swiglu else 3)]
    out = int8_linear_multi(x, ws, swiglu=swiglu)
    assert proxy.multi_served == 1 and proxy.single == 0  # one launch, no per-weight GEMMs
    monkeypatch.undo()
    ref = _swiglu_ref(x, *ws) if swiglu else torch.cat([F.linear(x, w) for w in ws], dim=-1)
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _gfx1151(), reason="the multi-weight kernel is gfx1151-only")
@torch.inference_mode()
@pytest.mark.parametrize(("m", "k", "ns", "swiglu"), [
    (4096, 1024, (1024, 1024, 1024), False),
    (1037, 1024, (512, 256, 384), False),
    (1500, 2048, (640,), False),
    (300, 1024, (512, 512), False),      # below the kernel's 1024 rows
    (1000, 1024, (2048, 2048), False),   # the row floor alone: blocks enough, rows not
    (2048, 1024, (1000,), False),        # a width off the 128-column tile
    (1024, 1024, (128,), False),         # too few blocks to fill the WGPs
    (4096, 1024, (1536, 1536), True),
    (300, 1024, (512, 512), True),
])
def test_fuses_answers_what_the_launcher_does(monkeypatch, m, k, ns, swiglu):
    from comfy_kitchen.backends import hip

    x = _act(m, k)
    ws = [_weight(n, k, 70 + i) for i, n in enumerate(ns)]
    predicted = int8_linear_multi_fuses(x, ws, swiglu=swiglu)
    proxy = _CountGemm(hip._C)
    monkeypatch.setattr(hip, "_C", proxy)
    int8_linear_multi(x, ws, swiglu=swiglu)
    assert predicted == (proxy.multi_served == 1 and proxy.single == 0)


@pytest.mark.skipif(not _gfx1151(), reason="the multi-weight kernel is gfx1151-only")
@torch.inference_mode()
def test_fuses_follows_the_schedule_switch_and_the_fused_gate_up_halves(monkeypatch):
    x = _act(4096, 1024)
    gate_up = _weight(2048, 1024, 80)
    assert int8_linear_multi_fuses(x, (gate_up,), swiglu=True)
    assert not int8_linear_multi_fuses(x, (_weight(1920, 1024, 81),), swiglu=True)  # 960 halves
    monkeypatch.setenv("COMFY_HIP_GFX1151_VARIANT17_DISABLE", "1")
    assert not int8_linear_multi_fuses(x, (gate_up,), swiglu=True)


@pytest.mark.skipif(not _gfx1151(), reason="the multi-weight kernel is gfx1151-only")
@torch.inference_mode()
@pytest.mark.parametrize(("value", "fuses"), [("1", False), ("10", False), ("0", True)])
def test_fuses_reads_the_schedule_switch_as_the_launcher_does(monkeypatch, value, fuses):
    from comfy_kitchen.backends import hip

    x = _act(4096, 1024)
    ws = [_weight(1024, 1024, 85 + i) for i in range(2)]
    monkeypatch.setenv("COMFY_HIP_GFX1151_VARIANT17_DISABLE", value)
    assert int8_linear_multi_fuses(x, ws) is fuses
    proxy = _CountGemm(hip._C)
    monkeypatch.setattr(hip, "_C", proxy)
    int8_linear_multi(x, ws)
    assert proxy.multi_served == int(fuses)


class _NoLaunch:
    """Proxy over the HIP extension that fails any quantization or GEMM launch, and can
    hide symbols the way an extension built before them would."""

    def __init__(self, real, missing=()):
        self._real, self._missing = real, set(missing)

    def __getattr__(self, name):
        if name in self._missing:
            raise AttributeError(name)
        if name.startswith(("quantize", "int8_gemm")):
            def launched(*args):
                raise AssertionError(f"{name} launched")
            return launched
        return getattr(self._real, name)


@pytest.mark.skipif(not _HIP, reason="requires the HIP backend")
@torch.inference_mode()
@pytest.mark.parametrize("cause", ["an extension without the multi kernel", "no matrix cores"])
def test_hip_declines_before_quantizing(monkeypatch, cause):
    from comfy_kitchen.backends import hip

    x = _act(4096, 1024)
    qdata, scales, convrot, gs = int8_linear_multi_operands(
        [_weight(1024, 1024, 95 + i, convrot=False) for i in range(2)])
    if cause == "no matrix cores":
        monkeypatch.setattr(hip, "_gfx_arch", lambda device=None: "gfx1030")
        monkeypatch.setattr(hip, "_C", _NoLaunch(hip._C))
    else:
        monkeypatch.setattr(hip, "_C", _NoLaunch(hip._C, missing=("int8_gemm_multi",)))
    assert hip.int8_linear_multi(x, qdata, scales, torch.bfloat16, convrot, gs, False) is None


@pytest.mark.skipif(not _HIP, reason="requires the HIP backend")
@torch.inference_mode()
def test_follows_the_registry_backend_choice(monkeypatch):
    from comfy_kitchen.backends import hip
    from comfy_kitchen.registry import registry

    x = _act(1024, 1024)
    ws = [_weight(512, 1024, 97 + i, convrot=False) for i in range(2)]

    def entered(*args, **kwargs):
        raise AssertionError("the HIP multi-weight path ran under another backend")

    monkeypatch.setattr(hip, "int8_linear_multi", entered)
    with registry.use_backend("eager"):
        assert not int8_linear_multi_fuses(x, ws)
        out = int8_linear_multi(x, ws)
        ref = torch.cat([F.linear(x, w) for w in ws], dim=-1)
    assert torch.equal(out, ref)


@torch.inference_mode()
def test_fuses_is_false_off_the_hip_device():
    ws = [_weight(1024, 1024, 90 + i, device="cpu") for i in range(2)]
    assert not int8_linear_multi_fuses(_act(4096, 1024, device="cpu"), ws)
    assert not int8_linear_multi_fuses(_act(4096, 1024, device="cpu"), ws, swiglu=True)


@requires_gpu
@torch.inference_mode()
def test_autocast_quantizes_what_f_linear_would_see():
    k = 1024
    ws = [_weight(512, k, 30), _weight(512, k, 31)]
    x32 = _act(1024, k, dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = int8_linear_multi(x32, ws)
        ref = torch.cat([F.linear(x32, w) for w in ws], dim=-1)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, ref)


@requires_gpu
@torch.inference_mode()
def test_compiles_fullgraph_and_matches_eager():
    k = 1024
    ws = [_weight(1024, k, 40 + i) for i in range(3)]
    x = _act(2048, k)

    def f(t):
        return int8_linear_multi(t * 1.0, ws) + 0.0

    out = torch.compile(f, fullgraph=True)(x)
    assert torch.equal(out, f(x))


@requires_gpu
def test_operands_reject_mixed_settings():
    k = 1024
    a, b = _weight(256, k, 50, convrot=True), _weight(256, k, 51, convrot=False)
    assert int8_linear_multi_operands([a, b]) is None
    assert int8_linear_multi_operands([a, _weight(256, 2048, 52)]) is None
    assert int8_linear_multi_operands([a, torch.zeros(256, k, device="cuda")]) is None
    assert int8_linear_multi_operands([]) is None
    with pytest.raises(ValueError):
        int8_linear_multi(_act(64, k), [a, b])
    with pytest.raises(ValueError):
        int8_linear_multi(_act(64, k), [a, a, a, a])
    with pytest.raises(ValueError):
        int8_linear_multi(_act(64, k), [a, _weight(512, k, 53)], swiglu=True)
    with pytest.raises(ValueError):
        int8_linear_multi(_act(64, 2048), [a])


@torch.inference_mode()
def test_cpu_composes_the_single_weight_linear():
    k = 256
    ws = [_weight(128, k, 60 + i, device="cpu") for i in range(2)]
    x = _act(32, k, device="cpu")
    out = int8_linear_multi(x, ws)
    assert torch.equal(out, torch.cat([F.linear(x, w) for w in ws], dim=-1))
    sw = int8_linear_multi(x, ws, swiglu=True)
    assert torch.equal(sw, _swiglu_ref(x, *ws))
