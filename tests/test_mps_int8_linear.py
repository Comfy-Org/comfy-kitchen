import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import mps
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation

requires_mps_backend = pytest.mark.skipif(not registry.is_available("mps"), reason="needs an M5 or newer Mac")


def make_call(device="cpu", rows=(300,), k=512, n=384, input_act=None, **changes):
    generator = torch.Generator().manual_seed(0)
    width = k * 2 if input_act == "swiglu" else k
    call = {
        "x": torch.randn(*rows, width, generator=generator, dtype=torch.float32).to(device, torch.bfloat16),
        "weight": torch.randint(-127, 128, (n, k), generator=generator, dtype=torch.int8).to(device),
        "weight_scale": (torch.rand(n, 1, generator=generator) * 1e-3 + 1e-4).to(device),
        "out_dtype": torch.bfloat16,
        "convrot": True,
        "convrot_groupsize": 256,
        "input_act": input_act,
    }
    return call | changes


def exact(call):
    """Float32 result on the CPU, without quantizing the input."""
    x = call["x"].cpu().float()
    if call["input_act"] == "swiglu":
        gate, value = x.chunk(2, -1)
        x = torch.nn.functional.silu(gate) * value
    x = _rotate_activation(x, _build_hadamard(256), 256)
    return x @ (call["weight"].cpu().float() * call["weight_scale"].cpu()).T


def error(result, reference):
    return ((result.cpu().float() - reference).norm() / reference.norm()).item()


@requires_mps_backend
@pytest.mark.parametrize("input_act", [None, "swiglu"])
@pytest.mark.parametrize("rows,k,n", [
    ((1,), 256, 1), ((63,), 256, 127), ((64,), 512, 128), ((65,), 768, 129), ((2, 150), 5376, 7168),
    ((200,), 14336, 5376),
])
def test_as_accurate_as_eager(rows, k, n, input_act):
    call = make_call("mps", rows, k, n, input_act)
    assert registry.get_capable_backend("int8_linear", call) == "mps"
    result = ck.int8_linear(**call)
    with registry.use_backend("eager"):
        eager = ck.int8_linear(**call)
    assert result.shape == (*rows, n) and result.dtype == torch.bfloat16
    reference = exact(call)
    assert error(result, reference) <= error(eager, reference) * 1.05 + 1e-4


@requires_mps_backend
def test_scalar_scale_strided_input_and_zero_row():
    call = make_call("mps", weight_scale=torch.tensor(1e-3, device="mps"))
    call["x"][7] = 0
    expected = ck.int8_linear(**call)
    assert not expected[7].any()
    strided = torch.stack((call["x"], call["x"]), 1).reshape(-1, 512)[::2]
    assert torch.equal(ck.int8_linear(**call | {"x": strided}), expected)


@requires_mps_backend
@pytest.mark.parametrize("changes", [{"out_dtype": torch.float16}, {"input_act": "gelu_tanh"}, {"convrot": False}])
def test_other_calls_stay_on_eager(changes):
    assert registry.get_capable_backend("int8_linear", make_call("mps") | changes) == "eager"


def test_call_rule_accepts_what_the_kernels_compute():
    assert mps._int8_linear_call_rule(make_call()).success
    assert mps._int8_linear_call_rule(make_call(input_act="swiglu")).success
    assert mps._int8_linear_call_rule(make_call(weight_scale=torch.tensor(1e-3))).success


@pytest.mark.parametrize("changes,param", [
    ({"convrot": False}, "convrot"),
    ({"convrot_groupsize": 64}, "convrot"),
    ({"input_act": "rms_norm"}, "input_act"),
    ({"bias": torch.zeros(384)}, "bias"),
    ({"residual": torch.zeros(300, 384)}, "residual"),
    ({"weight_scale": torch.ones(3)}, "weight_scale"),
    ({"x": torch.zeros(0, 512, dtype=torch.bfloat16)}, "x"),
    ({"x": torch.zeros(4, 256, dtype=torch.bfloat16)}, "x"),
    ({"weight": torch.zeros(384, 300, dtype=torch.int8)}, "weight"),
    ({"weight": torch.zeros(2, 14592, dtype=torch.int8)}, "weight"),
])
def test_call_rule_rejects(changes, param):
    assert mps._int8_linear_call_rule(make_call() | changes).failed_param == param


@pytest.mark.parametrize("available,torch_version,macos,gpu,reason", [
    (False, "2.15.0", "27.3.1", "Apple M5 Pro", "not available"),
    (True, "2.14.1", "27.3.1", "Apple M5 Pro", "PyTorch 2.15"),
    (True, "2.15.0", "26.1", "Apple M5 Pro", "macOS 26.2"),
    (True, "2.15.0", "15.7.9", "Apple M1 Max", "macOS 26.2"),
    (True, "2.15.0", "27.3.1", "Apple M4 Pro", "M5 or newer"),
    (True, "2.15.0", "27.3.1", "Apple M5 Pro", None),
    (True, "2.16.0a0+git1", "26.2", "Apple M10", None),
])
def test_registers_only_where_the_matrix_units_are(monkeypatch, available, torch_version, macos, gpu, reason):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)
    monkeypatch.setattr(torch.backends.mps, "get_name", lambda: gpu, raising=False)
    monkeypatch.setattr(torch, "__version__", torch_version)
    monkeypatch.setattr(mps.platform, "mac_ver", lambda: (macos, ("", "", ""), "arm64"))
    found = mps._unavailable_reason()
    assert found is None if reason is None else reason in found
