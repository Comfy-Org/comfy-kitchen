"""Sol-Attn sparse attention.

The fused backends run INT8 internally, so tests assert cosine similarity (not
bitwise equality) against the full-precision eager reference, plus the
layout and validation invariants: batch > 1, sinks, ragged tails, strided
inputs, and the real model's constants (rot_dim, activation scales,
inference mode).

Every case runs against whichever fused backend is built here: CUDA on NVIDIA,
HIP on ROCm. The two carry different internal layouts and the same contract, so
the suite is the contract.
"""

import itertools
import math

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda as cuda_backend
from comfy_kitchen.backends import hip as hip_backend
from comfy_kitchen.backends.eager.sol_attn import sol_attn as sol_attn_eager
from comfy_kitchen.exceptions import NoCapableBackendError



def _fused_backend():
    """The compiled backend that owns sol_attn here. PyTorch reports ROCm devices
    as "cuda", so torch.cuda.is_available() does not distinguish them; ask which
    extension actually loaded."""
    if ck.list_backends().get("cuda", {}).get("available", False):
        return cuda_backend
    if hip_backend.is_available() and hip_backend.has_wmma():
        return hip_backend
    return None


backend = _fused_backend()

pytestmark = pytest.mark.skipif(
    backend is None, reason="a compiled CUDA or HIP backend with sol_attn is required"
)
_other_widths = pytest.mark.skipif(backend is None, reason="a compiled CUDA or HIP backend is required")


def _wrap(t):
    """DLPack capsule in whichever spelling this backend's _C takes."""
    fn = getattr(backend, "_wrap_for_dlpack", None) or backend._dl
    return fn(t)


HD = 128
WIDTHS = backend.SOL_ATTN_HEAD_DIMS if backend else ()   # what the extension is built for
OTHER_WIDTHS = [d for d in WIDTHS if d != HD]


def _qkv(b, t, h, seed=0, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)

    def mk(s):
        return torch.randn(b, t, h, HD, device=device, dtype=torch.bfloat16,
                           generator=g) * s

    return mk(0.5), mk(0.5), mk(1.0)


def _bhnd_views(b, t, h, seed=3):
    """Native BHND tensors viewed as BTHD: last dim contiguous, T stride != H*D."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    views = tuple(torch.randn(b, h, t, HD, device="cuda", dtype=torch.bfloat16,
                              generator=g).mul_(0.5).transpose(1, 2) for _ in range(3))
    assert not views[0].is_contiguous() and views[0].stride(-1) == 1
    return views


def _cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return (torch.dot(a, b) / (a.norm() * b.norm())).item()


def _dense(q, k, v):
    qq, kk, vv = (x.permute(0, 2, 1, 3).float() for x in (q, k, v))
    out = torch.nn.functional.scaled_dot_product_attention(qq, kk, vv, scale=q.shape[-1] ** -0.5)
    return out.permute(0, 2, 1, 3)


def _chunked_case(seed, rot, v_scale=1.0, split_half=True, d=HD):
    """A qkv-projection tensor plus everything both attention paths need from
    it: the separate-rope reference inputs and the producer's chunk list."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    t, h = 4096 + 100, 4                 # last chunk is 100 tokens: ragged at the chunk AND 64-block level
    qkv = torch.randn(t, 3 * h * d, device="cuda", dtype=torch.bfloat16,
                      generator=g) * 0.5
    qkv[:, 2 * h * d:] *= v_scale
    freqs = torch.randn(1, t, 1, rot // 2, 2, 2, device="cuda", generator=g)
    qw = torch.randn(d, device="cuda", dtype=torch.bfloat16, generator=g)
    kw = torch.randn(d, device="cuda", dtype=torch.bfloat16, generator=g)
    q = qkv[:, :h * d].view(1, t, h, d).clone()
    k = qkv[:, h * d:2 * h * d].view(1, t, h, d).clone()
    v = qkv[:, 2 * h * d:].view(1, t, h, d)
    if split_half:
        ck.rms_rope_split_half_(q, k, freqs, qw, kw, epsilon=1e-6, rot_dim=rot)
    else:
        ck.rms_rope_(q, k, freqs, qw, kw, epsilon=1e-6)
    return {"t": t, "h": h, "chunks": list(qkv.split(1024)), "freqs": freqs,
            "norm": (qw, kw), "q": q, "k": k, "v": v}


# 3137 leaves a 1-token tail; 1000 and 1088 are ragged too
@pytest.mark.parametrize("t", [256, 1024, 2048, 1000, 1088, 3137])
@pytest.mark.parametrize("tau", [0.5, 1.0, 2.0, 6.0])
def test_matches_eager_reference(t, tau):
    q, k, v = _qkv(1, t, 4)
    got = ck.sol_attn(q, k, v, tau=tau)
    assert torch.isfinite(got.float()).all()
    assert _cos(got, sol_attn_eager(q, k, v, tau=tau)) > 0.998


@pytest.mark.parametrize("t", [2048 + 1, 2048 + 4, 2048 + 32])
def test_ragged_tail_routes_like_the_reference(t):
    """The tail query block must route on the mean over its LIVE rows."""
    q, k, v = _qkv(1, t, 4, seed=7)
    tail = slice(t - (t % 64), t)
    got = ck.sol_attn(q, k, v, tau=1.4)
    ref = sol_attn_eager(q, k, v, tau=1.4)
    assert _cos(got[:, tail], ref[:, tail]) > 0.999


@pytest.mark.parametrize("b", [2, 3])
def test_batch(b):
    """Every batch must match the same input run alone."""
    q, k, v = _qkv(b, 1024, 4)
    got = ck.sol_attn(q, k, v, tau=1.4)
    for i in range(b):
        alone = ck.sol_attn(q[i:i + 1].contiguous(), k[i:i + 1].contiguous(),
                            v[i:i + 1].contiguous(), tau=1.4)
        assert _cos(got[i], alone[0]) > 0.9999


@pytest.mark.parametrize(
    "sink_blocks,sink_q",
    [([0, 2], [0, 0]), ([0, 0], [0, 2]), ([0, 2], [0, 2])],
)
def test_sinks(sink_blocks, sink_q):
    q, k, v = _qkv(1, 1024, 4)
    got = ck.sol_attn(q, k, v, tau=1.4, sink_blocks=sink_blocks, sink_q=sink_q)
    ref = sol_attn_eager(q, k, v, tau=1.4, sink_blocks=sink_blocks, sink_q=sink_q)
    assert _cos(got, ref) > 0.998


def test_sink_q_attends_everything():
    """A query block inside sink_q is exact over the whole sequence, so those
    rows must equal dense attention."""
    q, k, v = _qkv(1, 1024, 4)
    got = ck.sol_attn(q, k, v, tau=6.0, sink_q=[0, 1])
    ref = _dense(q, k, v)
    assert _cos(got[:, :64], ref[:, :64]) > 0.999


@pytest.mark.parametrize("b", [1, 2])
@pytest.mark.parametrize("select", [{"tau": 1.4}, {"topk_ratio": 0.2}])
def test_strided_inputs(b, select):
    """A BHND view (last dim contiguous) must match its contiguous copy exactly."""
    q, k, v = _bhnd_views(b, 1024, 4)
    got = ck.sol_attn(q, k, v, **select)
    ref = ck.sol_attn(q.contiguous(), k.contiguous(), v.contiguous(), **select)
    assert torch.equal(got, ref)


def test_rejects_noncontiguous_last_dim():
    """A strided last dim would read neighbouring channels rather than fail."""
    _q, k, v = _qkv(1, 256, 4)
    bad = torch.empty(1, 256, 4, HD * 2, device="cuda", dtype=torch.bfloat16)[..., ::2]
    assert bad.stride(-1) != 1
    with pytest.raises(ValueError, match="contiguous last dim"):
        backend.sol_attn(bad, k, v, tau=1.4)


def test_tau_direction():
    """Higher tau routes fewer blocks exactly, so the output moves away from
    dense attention; parity at each tau is test_matches_eager_reference."""
    q, k, v = _qkv(1, 2048, 8)
    ref = _dense(q, k, v)
    assert _cos(ck.sol_attn(q, k, v, tau=0.5), ref) > _cos(ck.sol_attn(q, k, v, tau=6.0), ref) + 5e-3


def test_output_strides_agree_across_backends():
    """register_fake, the fused backend and eager must return the same layout."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    qh = torch.randn(1, 4, 1024, HD, device="cuda", dtype=torch.bfloat16)
    v = qh.transpose(1, 2)
    assert not v.is_contiguous()

    fused_strides = ck.sol_attn(v, v, v, tau=1.4).stride()
    eager_strides = sol_attn_eager(v.float(), v.float(), v.float(), tau=1.4).stride()
    with FakeTensorMode():
        fv = torch.empty(v.shape, dtype=v.dtype, device=v.device)
        fake_strides = torch.ops.comfy_kitchen.sol_attn(
            fv, fv, fv, tau=1.4, scale=None, sink_blocks=[0, 0], sink_q=[0, 0],
            key_bias=None, topk_ratio=0.0, tail=True, block_len=None,
            coarse_gate=None).stride()
    assert fused_strides == eager_strides == fake_strides


def test_unaligned_input_is_rejected():
    """An odd storage_offset would fault the 16 B staging loads."""
    n = 1 * 256 * 4 * HD
    base = torch.randn(n + 8, device="cuda", dtype=torch.bfloat16)
    bad = base[1:1 + n].view(1, 256, 4, HD)
    assert bad.stride(-1) == 1 and bad.data_ptr() % 16
    with pytest.raises(ValueError, match="16-byte aligned"):
        backend.sol_attn(bad, bad, bad, tau=1.4)


def test_misaligned_stride_is_rejected():
    """A padded-row layout (132-wide sliced to 128) misaligns the 16 B loads."""
    base = torch.randn(1, 256, 4, HD + 4, device="cuda", dtype=torch.bfloat16)
    bad = base[..., :HD]
    assert bad.stride(-1) == 1 and bad.data_ptr() % 16 == 0 and bad.stride(2) % 8
    with pytest.raises(ValueError, match="multiple of 8"):
        backend.sol_attn(bad, bad, bad, tau=1.4)


def test_eager_refuses_video_length_rather_than_oom():
    """The O(T^2) reference must refuse video length, not die in the allocator."""
    q, k, v = (torch.empty(1, 37296, 56, HD, device="meta", dtype=torch.float16)
               for _ in range(3))
    with pytest.raises(RuntimeError, match="O\\(T\\^2\\)"):
        sol_attn_eager(q, k, v, tau=1.4)


@pytest.mark.parametrize("sink", [[3], [0, 1, 2], [2, 1], [-5, 2]])
def test_bad_sink_range_is_rejected(sink):
    """Sinks are [start, end) pairs; bad shapes must fail validation."""
    q, k, v = _qkv(1, 256, 4)
    with pytest.raises(NoCapableBackendError):
        ck.sol_attn(q, k, v, tau=1.4, sink_blocks=sink)


def test_mismatched_dtype_is_rejected():
    """The call rule cross-checks k/v against q."""
    q, k, v = _qkv(1, 256, 4)
    with pytest.raises(NoCapableBackendError, match="dtype"):
        ck.sol_attn(q, k.half(), v, tau=1.4)


def test_head_dim_constraint():
    """The kernels are built per head_dim, and a width has a backend only where they are: the eager
    reference stays at 128, so no other width falls through to its O(T^2) scores."""
    q, k, v = (torch.randn(1, 256, 4, 80, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    with pytest.raises(NoCapableBackendError, match="head_dim must be"):
        ck.sol_attn(q, k, v, tau=1.4)
    q, k, v = (torch.randn(1, 256, 4, 64) for _ in range(3))   # fp32 on the CPU: eager or nothing
    with pytest.raises(NoCapableBackendError, match="head_dim must be"):
        ck.sol_attn(q, k, v, tau=1.4)
    dev = torch.device("cuda")
    built = WIDTHS
    assert HD in built
    for d in (64, 80, 96, 128, 256):
        assert ck.sol_attn_is_available(dev, head_dim=d) == (d in built)


@_other_widths
@pytest.mark.parametrize("d, wide", list(itertools.pairwise(WIDTHS)))
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("select", [{"tau": 1.0}, {"topk_ratio": 0.2, "tail": False}, {"tau": 1.4, "token_aug": 128},
                                    {"topk_ratio": 0.1, "order": True}, {"tau": 1.0, "dtype": torch.float16}])
def test_head_dim_equals_zero_padded_wider(d, wide, upper, select):
    """Zero channels change no dot product, scale or statistic, so a build reproduces the next wider one
    on zero-padded inputs bit for bit, whichever end of the wider tensor holds the live channels. Each
    built width against the next: the equalities chain."""
    select = dict(select)
    dtype, g = select.pop("dtype", torch.bfloat16), torch.Generator(device="cuda").manual_seed(5)
    q, k, v = (torch.randn(1, 64 * 40 + 9, 4, d, device="cuda", dtype=dtype, generator=g) * s
               for s in (0.5, 0.5, 1.0))
    sol = ck.sol_attn   # through the registry: nothing but the fused kernels takes these widths
    if select.pop("order", False):   # one order for both builds; the public entry would plan its own
        select["order"], sol = backend.sol_key_order(q, k, 128), backend.sol_attn
    lo = wide - d if upper else 0
    padded = [torch.nn.functional.pad(x, (lo, wide - d - lo)) for x in (q, k, v)]
    got = sol(q, k, v, scale=0.125, **select)
    assert torch.equal(got, backend.sol_attn(*padded, scale=0.125, **select)[..., lo:lo + d])


@_other_widths
@pytest.mark.parametrize("d", OTHER_WIDTHS)
def test_head_dims_match_dense_when_all_routed(d):
    """Every channel live and every block routed, at logits peaked enough (std 2) that uniform
    attention scores 0.17 against dense: what is left is the int8 carriers' error."""
    g = torch.Generator(device="cuda").manual_seed(9)
    q, k, v = (torch.randn(1, 64 * 40 + 9, 4, d, device="cuda", dtype=torch.bfloat16, generator=g) * s
               for s in (0.5, 0.5, 1.0))
    scale = 2.0 / (0.25 * d ** 0.5)
    dense = torch.nn.functional.scaled_dot_product_attention(
        *(x.permute(0, 2, 1, 3).float() for x in (q, k, v)), scale=scale).permute(0, 2, 1, 3)
    assert _cos(backend.sol_attn(q, k, v, scale=scale, tau=-100.0), dense) > 0.999


@_other_widths
@pytest.mark.parametrize("d", OTHER_WIDTHS)
@pytest.mark.parametrize("split_half", [True, False])
def test_chunked_producer_head_dims(d, split_half):
    """The producer's fused norm + rope at the other widths, in both pair layouts, against separate
    rope + sol_attn; then the same carriers regrouped under a row order."""
    c = _chunked_case(seed=11, rot=d * 3 // 4 if split_half else d, v_scale=0.02, split_half=split_half, d=d)
    chunked = lambda **kw: backend.sol_attn_chunked(   # noqa: E731
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], rope_split_half=split_half, **kw)

    def unread():
        raise AssertionError("a chunk was read before the arguments were checked")
        yield

    with pytest.raises(ValueError, match="norm weights"):   # the width is the first weight's
        backend.sol_attn_chunked(unread(), c["t"], c["h"], c["freqs"], (c["norm"][0], c["norm"][1][:32]), tau=1.4)
    if d // 32 % 2 and not split_half:   # an odd count of channels per lane: no room for interleaved pairs
        with pytest.raises(ValueError, match="split-half"):
            backend.sol_attn_chunked(unread(), c["t"], c["h"], c["freqs"], c["norm"], rope_split_half=False, tau=1.4)
        return
    kw = {"tau": 1.4, "sink_blocks": [0, 2]}
    ref = backend.sol_attn(c["q"], c["k"], c["v"], **kw)
    out, km, vs = chunked(**kw)
    assert _cos(out, ref) > 0.995
    assert _cos(chunked(kmean=km, vscale=vs, **kw)[0], ref) > 0.995
    everything = {"tau": -100.0, "order": _row_order(c["t"], c["h"], 128, torch.Generator().manual_seed(7))}
    assert _cos(chunked(kmean=km, vscale=vs, **everything)[0],
                backend.sol_attn(c["q"], c["k"], c["v"], **everything)) > 0.9995


def test_key_bias_matches_eager():
    """Per-key logit bias, honoured by the exact branch; biased blocks are sink-covered."""
    q, k, v = _qkv(1, 2048, 4)
    bias = torch.zeros(1, 2048, device="cuda")
    bias[:, -128:-64] = math.log(0.3)
    bias[:, -64:] = math.log(2.0)
    sinks = [2048 // 64 - 2, 2048 // 64]
    got = ck.sol_attn(q, k, v, tau=1.4, key_bias=bias, sink_blocks=sinks)
    ref = sol_attn_eager(q, k, v, tau=1.4, key_bias=bias, sink_blocks=sinks)
    assert _cos(got, ref) > 0.998
    # and the bias must actually do something
    plain = ck.sol_attn(q, k, v, tau=1.4, sink_blocks=sinks)
    assert not torch.equal(got, plain)


def test_key_bias_inf_masks_out_keys():
    """-inf bias must remove keys without poisoning the output."""
    q, k, v = _qkv(1, 1024, 4)
    bias = torch.zeros(1, 1024, device="cuda")
    bias[:, -32:] = float("-inf")
    sinks = [1024 // 64 - 1, 1024 // 64]
    got = ck.sol_attn(q, k, v, tau=1.4, key_bias=bias, sink_blocks=sinks)
    assert torch.isfinite(got.float()).all()
    ref = sol_attn_eager(q, k, v, tau=1.4, key_bias=bias, sink_blocks=sinks)
    assert _cos(got, ref) > 0.998


def test_key_bias_bad_shape_rejected():
    q, k, v = _qkv(1, 256, 4)
    with pytest.raises(ValueError, match="key_bias"):
        backend.sol_attn(q, k, v, tau=1.4,
                              key_bias=torch.zeros(1, 128, device="cuda"))


def test_key_bias_wrong_device_rejected():
    """A host tensor must be rejected before launch (it would poison the context)."""
    q, k, v = _qkv(1, 256, 4)
    with pytest.raises((ValueError, RuntimeError), match="key_bias"):
        ck.sol_attn(q, k, v, tau=1.4, key_bias=torch.zeros(256))


def test_direct_backend_validates_like_the_public_path():
    """The backend-direct entry runs the same shared rule as the registry."""
    q, k, v = _qkv(1, 512, 4)
    if backend is cuda_backend and torch.cuda.get_device_capability(q.device) in ((7, 5), (8, 0)):
        assert backend.sol_attn(q.float(), k.float(), v.float(), tau=1.4).dtype == torch.float32
    else:
        with pytest.raises(ValueError, match="bfloat16"):
            backend.sol_attn(q.float(), k.float(), v.float(), tau=1.4)
    with pytest.raises(ValueError, match="shape"):
        backend.sol_attn(q, k[:, :256].contiguous(), v, tau=1.4)


def test_incapable_device_rejected_at_the_wrapper(monkeypatch):
    """A device below the kernels' floor returns uninitialised memory rather than
    failing, so the wrapper must check it itself: the registry gate caches one
    device's capability while the launch follows the tensor's."""
    q, k, v = _qkv(1, 256, 4)
    # The same call has to succeed first, or the raise below would prove nothing
    # about the gate.
    assert backend.sol_attn(q, k, v, tau=1.4).shape == q.shape
    if backend is hip_backend:
        # RDNA2 compiles the WMMA kernels to a trap and reports no matrix cores.
        # The gate lives in the shared _check_sol_args, which sol_attn runs before
        # it plans a workspace; patching the module attribute is what the call
        # inside it resolves.
        monkeypatch.setattr(backend, "has_wmma", lambda: False)
        match = "WMMA"
    else:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 0))
        match = "sm_75"
    with pytest.raises(RuntimeError, match=match):
        backend.sol_attn(q, k, v, tau=1.4)
    # The chunked entry runs the same check, ahead of planning a workspace or
    # taking a chunk: an ungated call would fail on the empty chunk list instead.
    with pytest.raises(RuntimeError, match=match):
        backend.sol_attn_chunked([], 256, 4, torch.randn(1, 256, 1, 32, 2, 2, device="cuda"),
                                 (torch.ones(HD, device="cuda"), torch.ones(HD, device="cuda")))


@pytest.mark.parametrize("t", [4096, 1000, 3137])
def test_topk_matches_eager(t):
    """Top-k parity; int8 rounding can flip boundary blocks, hence the looser bar."""
    q, k, v = _qkv(1, t, 4)
    got = ck.sol_attn(q, k, v, topk_ratio=0.2)
    ref = sol_attn_eager(q, k, v, topk_ratio=0.2)
    assert _cos(got, ref) > 0.995
    # selection changes with the budget
    assert not torch.equal(got, ck.sol_attn(q, k, v, topk_ratio=0.5))


def test_topk_budget_direction():
    """A bigger top-k budget moves the reference toward dense attention."""
    q, k, v = _qkv(1, 4096, 2)
    ref = _dense(q, k, v)
    assert (_cos(sol_attn_eager(q, k, v, topk_ratio=0.05), ref) + 5e-3
            < _cos(sol_attn_eager(q, k, v, topk_ratio=0.6), ref))


def test_topk_keeps_sinks_exact():
    """Sinks ride on top of the top-k budget, exactly as in tau mode."""
    q, k, v = _qkv(1, 2048, 2)
    sinks = [0, 4]
    got = ck.sol_attn(q, k, v, topk_ratio=0.1, sink_blocks=sinks)
    ref = sol_attn_eager(q, k, v, topk_ratio=0.1, sink_blocks=sinks)
    assert _cos(got, ref) > 0.995


@pytest.mark.parametrize("t", [64, 40])
def test_topk_single_key_block(t):
    """n == 1 must not crash the k-th-score threshold; the diagonal makes
    the result dense in both backends."""
    q, k, v = _qkv(1, t, 2)
    got = ck.sol_attn(q, k, v, topk_ratio=0.2)
    assert _cos(got, _dense(q, k, v)) > 0.999
    assert _cos(sol_attn_eager(q, k, v, topk_ratio=0.2), _dense(q, k, v)) > 0.9999


def test_topk_ratio_validation():
    """The range lives in the shared rule, so every entry rejects it."""
    q, k, v = _qkv(1, 1024, 1)
    with pytest.raises(ValueError, match="topk_ratio"):
        backend.sol_attn(q, k, v, topk_ratio=1.5)
    with pytest.raises(NoCapableBackendError, match="topk_ratio"):
        ck.sol_attn(q, k, v, topk_ratio=1.5)


@pytest.mark.parametrize("rot", [64, 96])
def test_chunked_producer_matches_separate_rope(rot):
    """Chunked producer vs rms_rope_split_half_ + sol_attn. rot=96 is H3's real
    rot_dim (non-power-of-two lane offset); V is scaled to realistic size."""
    c = _chunked_case(seed=11, rot=rot, v_scale=0.02)
    ref = backend.sol_attn(c["q"], c["k"], c["v"], tau=1.4, sink_blocks=[0, 2])
    out1, km, vs = backend.sol_attn_chunked(
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], tau=1.4, sink_blocks=[0, 2])
    out2, _, _ = backend.sol_attn_chunked(
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], kmean=km, vscale=vs,
        tau=1.4, sink_blocks=[0, 2])
    assert _cos(out1, ref) > 0.995       # bootstrap self-measures, no blind scales
    assert _cos(out2, ref) > 0.995
    # ComfyUI runs under inference_mode: no ._version access anywhere
    with torch.inference_mode():
        out3, _, _ = backend.sol_attn_chunked(
            c["chunks"], c["t"], c["h"], c["freqs"].clone(), c["norm"], kmean=km, vscale=vs,
            tau=1.4, sink_blocks=[0, 2])
    assert _cos(out3, ref) > 0.995


def test_chunked_producer_interleaved_rope():
    """rope_split_half=False rotates the pairs (2i, 2i + 1): checked against
    rms_rope_ + sol_attn, and against the split-half producer given the same q
    and k with each head's channels regrouped into halves."""
    c = _chunked_case(seed=11, rot=HD, v_scale=0.02, split_half=False)
    t, h, kw = c["t"], c["h"], {"tau": 1.4, "sink_blocks": [0, 2]}
    ref = backend.sol_attn(c["q"], c["k"], c["v"], **kw)
    out1, km, vs = backend.sol_attn_chunked(
        c["chunks"], t, h, c["freqs"], c["norm"], rope_split_half=False, **kw)
    out2, _, _ = backend.sol_attn_chunked(
        c["chunks"], t, h, c["freqs"], c["norm"], kmean=km, vscale=vs, rope_split_half=False, **kw)
    assert _cos(out1, ref) > 0.995
    assert _cos(out2, ref) > 0.995
    order = torch.cat((torch.arange(0, HD, 2), torch.arange(1, HD, 2))).cuda()
    qk = (order + HD * torch.arange(2 * h, device="cuda")[:, None]).flatten()
    columns = torch.cat((qk, torch.arange(2 * h * HD, 3 * h * HD, device="cuda")))
    halves, _, _ = backend.sol_attn_chunked(
        [chunk[:, columns] for chunk in c["chunks"]], t, h, c["freqs"],
        tuple(w[order] for w in c["norm"]), **kw)
    assert _rel(out1, halves) < 2e-3


def test_chunked_producer_fp16_chunks():
    """fp16 chunks go through the bf16 kernel and the output comes back fp16."""
    c = _chunked_case(seed=11, rot=64, v_scale=0.02)
    chunks = [chunk.half() for chunk in c["chunks"]]
    ref, _, _ = backend.sol_attn_chunked(
        [chunk.bfloat16() for chunk in chunks], c["t"], c["h"], c["freqs"], c["norm"], tau=1.4)
    got, _, _ = backend.sol_attn_chunked(chunks, c["t"], c["h"], c["freqs"], c["norm"], tau=1.4)
    assert got.dtype == torch.float16
    assert torch.equal(got, ref.half())


def test_exact_branch_quantization_error():
    """Full-range per-block P quantization: with every block routed the exact
    branch must sit well under the ~2%% relL2 of the running-max scheme."""
    q, k, v = _qkv(1, 4096, 8)
    out = ck.sol_attn(q, k, v, tau=-1e9)
    ref = _dense(q, k, v)
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 0.016, rel


@pytest.mark.parametrize("t", [1024, 3137])
def test_fp16_inputs_match_bf16(t):
    """fp16 and bf16 inputs run the same int8 pipeline; only the loads and stores differ."""
    q, k, v = _qkv(1, t, 4)
    q16, k16, v16 = (x.half() for x in (q, k, v))
    ref = ck.sol_attn(q, k, v, tau=1.0)
    got = ck.sol_attn(q16, k16, v16, tau=1.0)
    assert got.dtype == torch.float16
    rel = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 4e-3, rel
    assert _cos(got, sol_attn_eager(q16, k16, v16, tau=1.0)) > 0.998


def test_fp16_strided_inputs_and_mixed_dtype():
    """Strided fp16 views are accepted; mixed dtypes are rejected."""
    b, t, h = 2, 1000, 3
    q, k, v = _qkv(b, t, h, seed=5)
    q16, k16, v16 = (x.half().permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
                     for x in (q, k, v))
    got = ck.sol_attn(q16, k16, v16, tau=1.0)
    ref = ck.sol_attn(q, k, v, tau=1.0)
    rel = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 4e-3, rel

    ext, w = backend._C, _wrap
    ws = torch.empty(ext.sol_attn_plan(1, 256, 1)["total"], dtype=torch.uint8, device="cuda")
    q1, k1, v1 = _qkv(1, 256, 1)
    stream = torch.cuda.current_stream().cuda_stream
    args = (1, 256, 1, HD, 1.0, HD ** -0.5, 0, 0, 0, 0, stream)
    with pytest.raises(RuntimeError, match="out"):
        ext.sol_attn(w(q1), w(k1), w(v1), w(torch.empty_like(q1, dtype=torch.float16)), w(ws), *args)
    with pytest.raises(RuntimeError, match="k must be"):
        ext.sol_attn(w(q1.half()), w(k1), w(v1.half()), w(torch.empty_like(q1, dtype=torch.float16)),
                     w(ws), *args)


def test_is_available_tracks_the_device(monkeypatch):
    """True where a fused backend is built, false below the CUDA compute-capability floor."""
    assert ck.sol_attn_is_available()
    if backend is not cuda_backend:
        pytest.skip("the compute-capability floor belongs to the CUDA backend")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))
    assert ck.sol_attn_is_available()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 0))
    assert not ck.sol_attn_is_available()


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _token_routing_case(t=4096 + 5, h=8, seed=7, d=HD):
    """Queries share a direction per run of 4 blocks; a few keys aligned with it are
    scattered over every block. Block routing misses them, token routing finds them."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    nb = (t + 63) // 64
    bases = torch.randn(8, h, d, device="cuda", generator=g)
    bases = 4.0 * bases / bases.norm(dim=-1, keepdim=True)
    base_of_block = (torch.arange(nb, device="cuda") // 4) % 8
    q = bases[base_of_block].repeat_interleave(64, dim=0)[:t] + 0.5 * torch.randn(t, h, d, device="cuda", generator=g)
    k = 0.5 * torch.randn(t, h, d, device="cuda", generator=g)
    v = torch.randn(t, h, d, device="cuda", generator=g)
    per_base = t // 32
    idx = torch.randperm(t, generator=g, device="cuda")[:8 * per_base]
    gain = torch.empty(8 * per_base, device="cuda").uniform_(1.0, 3.0, generator=g)
    k[idx] = bases[torch.arange(8 * per_base, device="cuda") % 8] * gain[:, None, None] + 0.5 * k[idx]
    return tuple(x[None].to(torch.bfloat16) for x in (q, k, v))


@pytest.mark.parametrize("mode", [{"tau": 1.4}, {"topk_ratio": 0.1}])
def test_token_aug_improves_exactness(mode):
    """A larger token budget brings the output closer to dense and shrinks the DC bias."""
    q, k, v = _token_routing_case()
    ref = _dense(q, k, v)
    errs, bias = {}, {}
    for n in (0, 64, 256):
        out = ck.sol_attn(q, k, v, sink_blocks=[0, 2], token_aug=n, **mode)
        assert torch.isfinite(out.float()).all()
        errs[n] = _rel(out, ref)
        bias[n] = (out.float() - ref).mean(dim=1).norm().item()
    assert errs[256] < errs[64] < 0.5 * errs[0], errs
    assert bias[256] < bias[0], bias


def test_token_aug_is_deterministic():
    """Reruns and strided views are bit-identical."""
    q, k, v = _token_routing_case(seed=3)
    a = ck.sol_attn(q, k, v, topk_ratio=0.1, token_aug=256)
    for _ in range(3):
        assert torch.equal(a, ck.sol_attn(q, k, v, topk_ratio=0.1, token_aug=256))
    qb, kb, vb = (x.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3) for x in (q, k, v))
    assert torch.equal(a, ck.sol_attn(qb, kb, vb, topk_ratio=0.1, token_aug=256))


def test_token_aug_surplus_over_the_budget_stays_in_the_tail():
    """A token the budget cannot list must stay pooled, not fall out of both branches.

    Keys alternate +c*u / -c*u per block, so each block mean is zero and the pooled
    score routing sees is ~0, while every token scores +-c^2*scale*log2e. That puts
    half of every unrouted block into the clamped top histogram bin, whose count the
    threshold walk cannot bound, so the reservation runs past n_tok (measured: 1952
    reserved against 256). Dropping the surplus from the tail as well as the list
    loses its mass and costs an order of magnitude of accuracy.
    """
    t, h, c = 4096, 2, 30.0
    g = torch.Generator(device="cuda").manual_seed(0)
    u = torch.randn(h, HD, device="cuda", generator=g)
    u = u / u.norm(dim=-1, keepdim=True)
    sign = torch.where(torch.arange(t, device="cuda") % 2 == 0, 1.0, -1.0)
    q = (c * u)[None].expand(t, h, HD)
    k = (c * u)[None] * sign[:, None, None]
    v = torch.randn(t, h, HD, device="cuda", generator=g)
    q, k, v = (x[None].to(torch.bfloat16).contiguous() for x in (q, k, v))

    ref = _dense(q, k, v)
    aug = ck.sol_attn(q, k, v, tau=4.0, token_aug=256)
    assert torch.isfinite(aug.float()).all()
    # measured: 4.64 for the pooled tail alone, 2.20 when the surplus is dropped,
    # 0.13 when it is kept, so the cut sits an order of magnitude either side
    no_aug = _rel(ck.sol_attn(q, k, v, tau=4.0), ref)
    assert _rel(aug, ref) < 0.15 * no_aug, (_rel(aug, ref), no_aug)


@pytest.mark.skipif(backend is not cuda_backend, reason="CUDA-only token overflow retry")
@pytest.mark.parametrize("d", WIDTHS)
@pytest.mark.parametrize("prefix", [0, 128])
def test_cuda_token_aug_clamped_top_bin_is_deterministic_and_preserves_tail(prefix, d):
    """The open-ended high-score bin can reserve ~1952 tokens for a 256-slot list.

    All unretained tokens must still enter the approximate tail, and the
    selected exact subset must not change with cross-CTA scheduling, including
    when the key sequence has a conditioning prefix.
    """
    t, h = 4096, 2
    c = 30.0 * (d / HD) ** 0.25  # keep the score above the clamped bin at every width
    key_len = t + prefix
    g = torch.Generator(device="cuda").manual_seed(0)
    u = torch.randn(h, d, device="cuda", generator=g)
    u = u / u.norm(dim=-1, keepdim=True)
    sign = torch.where(torch.arange(key_len, device="cuda") % 2 == 0, 1.0, -1.0)
    q = (c * u)[None].expand(t, h, d)
    k = (c * u)[None] * sign[:, None, None]
    v = torch.randn(key_len, h, d, device="cuda", generator=g)
    q, k, v = (x[None].to(torch.bfloat16).contiguous() for x in (q, k, v))
    plan = cuda_backend._C.sol_attn_plan(1, t, h, token_aug=256, key_len=key_len, head_dim=d)
    assert plan["NQ"] == t // 64
    assert plan["NTB"] == key_len // 64
    assert plan["HD"] == d
    assert 0 <= plan["tokOverflow"] < plan["tokHist"] < plan["total"]
    assert plan["tokOverflow"] % 128 == 0
    assert plan["tokHist"] - plan["tokOverflow"] >= h * (t // 128) * 4
    # A fully dense query group shares the CTA with overflowing groups. Inspect
    # the actual native workspace so this test cannot silently miss the retry.
    ext, w = cuda_backend._C, _wrap
    ws = torch.empty(plan["total"], dtype=torch.uint8, device="cuda")
    ng = t // 128

    def run():
        out = torch.empty_like(q)
        ext.sol_attn(w(q), w(k), w(v), w(out), w(ws), 1, t, h, d, 4.0, d ** -0.5,
                     0, 0, 0, 2, torch.cuda.current_stream().cuda_stream,
                     token_aug=256, q_offset=prefix)
        flags = ws[plan["tokOverflow"]:plan["tokOverflow"] + h * ng * 4].view(torch.int32).reshape(h, ng)
        counts = ws[plan["tokCnt"]:plan["tokCnt"] + h * ng * 4].view(torch.int32).reshape(h, ng)
        ids = ws[plan["tokIdx"]:plan["tokIdx"] + h * ng * 256 * 4].view(torch.int32).reshape(h, ng, 256)
        assert (flags[:, 0] == 0).all()
        assert (flags[:, 1:] == 1).all()
        assert (counts[:, 1:] > 256).all()
        return out, ids[:, 1:].clone()

    out, ids = run()
    assert torch.isfinite(out).all()
    for _ in range(12):
        again, again_ids = run()
        assert torch.equal(out, again)
        assert torch.equal(ids, again_ids)
    assert torch.equal(out, ck.sol_attn(q, k, v, tau=4.0, token_aug=256,
                                       q_offset=prefix, sink_q=[0, 2]))
    ref = _dense(q, k, v)
    without_tokens = _rel(ck.sol_attn(q, k, v, tau=4.0, q_offset=prefix, sink_q=[0, 2]), ref)
    assert _rel(out, ref) < 0.15 * without_tokens


def test_token_aug_chunked_matches_direct():
    """The chunked path runs the same token stage."""
    c = _chunked_case(seed=13, rot=96, v_scale=0.02)
    ref = backend.sol_attn(c["q"], c["k"], c["v"], tau=1.4, sink_blocks=[0, 2], token_aug=256)
    out, km, vs = backend.sol_attn_chunked(
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], tau=1.4, sink_blocks=[0, 2], token_aug=256)
    # the two paths quantize K differently, so the token picks differ at the margin
    assert _cos(out, ref) > 0.95
    plain = backend.sol_attn_chunked(
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], kmean=km, vscale=vs, tau=1.4, sink_blocks=[0, 2])[0]
    assert _rel(out, _dense(c["q"], c["k"], c["v"])) < _rel(plain, _dense(c["q"], c["k"], c["v"]))


def test_token_aug_validation_and_no_tail():
    """Bad budgets are rejected; identical keys admit nothing (one score bin, over budget);
    dense rows are untouched; the stage works without the tail and with a budget that is
    not a power of two."""
    q, k, v = _qkv(1, 2048, 4)
    for bad in (100, 512, -64):
        with pytest.raises(NoCapableBackendError, match="token_aug"):
            ck.sol_attn(q, k, v, topk_ratio=0.2, token_aug=bad)
        with pytest.raises(RuntimeError, match="token_aug"):
            backend._C.sol_attn_plan(1, 2048, 4, token_aug=bad)
    kf = k[:, :1].expand_as(k).contiguous()
    flat = ck.sol_attn(q, kf, v, topk_ratio=0.2, tail=False, token_aug=256)
    assert torch.equal(flat, ck.sol_attn(q, kf, v, topk_ratio=0.2, tail=False))
    full = ck.sol_attn(q, k, v, tau=1.4, sink_q=[0, 32], token_aug=256)
    assert torch.equal(full, ck.sol_attn(q, k, v, tau=1.4, sink_q=[0, 32]))
    q, k, v = _token_routing_case(t=2048, h=4)
    no_tail = ck.sol_attn(q, k, v, topk_ratio=0.2, tail=False)
    aug = ck.sol_attn(q, k, v, topk_ratio=0.2, tail=False, token_aug=256)
    assert torch.isfinite(aug.float()).all()
    assert _rel(aug, _dense(q, k, v)) < _rel(no_tail, _dense(q, k, v))
    aug192 = ck.sol_attn(q, k, v, topk_ratio=0.2, tail=False, token_aug=192)
    assert torch.isfinite(aug192.float()).all()
    assert _rel(aug192, _dense(q, k, v)) < _rel(no_tail, _dense(q, k, v))
    assert torch.equal(aug192, ck.sol_attn(q, k, v, topk_ratio=0.2, tail=False, token_aug=192))


def test_chunked_producer_public_entry():
    """comfy_kitchen.sol_attn_chunked is the registered backend's function."""
    expected = hip_backend if ck.registry.is_available("hip") else cuda_backend
    assert "sol_attn_chunked" in ck.__all__
    assert ck.sol_attn_chunked is expected.sol_attn_chunked


def test_bindings_check_buffer_sizes():
    """The _C entries take bare pointers sized from integers; each must reject
    an undersized buffer itself, not rely on the Python wrappers."""
    ext, w = backend._C, _wrap
    t, h = 256, 2
    q, k, v = _qkv(1, t, h)
    ws = torch.empty(ext.sol_attn_plan(1, t, h)["total"], dtype=torch.uint8, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    args = (1, t, h, HD, 1.0, HD ** -0.5, 0, 0, 0, 0, stream)
    with pytest.raises(RuntimeError, match="out"):
        ext.sol_attn(w(q), w(k), w(v), w(q[:, :128].contiguous()), w(ws), *args)
    with pytest.raises(RuntimeError, match="workspace"):
        ext.sol_attn(w(q), w(k), w(v), w(torch.empty_like(q)), w(ws[:-1]), *args)
    with pytest.raises(RuntimeError, match="\\(B, T, H, D\\)"):
        ext.sol_attn(w(q.view(t, h, HD)), w(k), w(v), w(torch.empty_like(q)), w(ws), *args)
    # staging-load layout contract, checked at the binding too
    base = torch.randn(1, t, h, HD + 4, device="cuda", dtype=torch.bfloat16)   # row stride 132: not a multiple of 8
    off = torch.randn(t * h * HD + 8, device="cuda", dtype=torch.bfloat16)
    wide = torch.randn(1, t, h, 2 * HD, device="cuda", dtype=torch.bfloat16)
    bad_layouts = (wide[..., ::2], off[1:1 + t * h * HD].view(1, t, h, HD), base[..., :HD])
    for bad in bad_layouts:
        with pytest.raises(RuntimeError, match="16-byte aligned base"):
            ext.sol_attn(w(bad), w(k), w(v), w(torch.empty_like(q)), w(ws), *args)
    with pytest.raises(RuntimeError, match="out must be contiguous"):
        ext.sol_attn(w(q), w(k), w(v), w(torch.empty(1, h, t, HD, device="cuda", dtype=torch.bfloat16).transpose(1, 2)),
                    w(ws), *args)
    stats = torch.empty(h, HD, device="cuda")
    with pytest.raises(RuntimeError, match="out"):
        ext.sol_attn_core(w(ws), w(q[:, :128].contiguous()), w(stats), w(stats), w(stats),
                         1, t, h, 1.0, HD ** -0.5, 0, 0, 0, 0, stream)
    with pytest.raises(RuntimeError, match="qkv"):
        ext.sol_producer_chunk(w(ws), w(torch.empty(64, 3 * h * HD - 8, device="cuda", dtype=torch.bfloat16)),
                              w(torch.empty(t, 64, 2, device="cuda")), w(stats[0]), w(stats[0]),
                              w(stats), w(stats), 1e-6, 64, 0, 64, 1, t, h, stream)
    # producer metadata: rot_dim, batch, and the chunk range are checked before launch
    chunk, fab = torch.empty(64, 3 * h * HD, device="cuda", dtype=torch.bfloat16), torch.empty(t, 64, 2, device="cuda")

    def produce(rot=64, t0=0, m=64, batch=1):
        ext.sol_producer_chunk(w(ws), w(chunk), w(fab), w(stats[0]), w(stats[0]), w(stats), w(stats),
                              1e-6, rot, t0, m, batch, t, h, stream)
    with pytest.raises(RuntimeError, match="rot_dim"):
        produce(rot=12)
    with pytest.raises(RuntimeError, match="B=1"):
        produce(batch=2)
    for t0, m in ((-64, 64), (32, 64), (t, 64), (t - 32, 64)):
        with pytest.raises(RuntimeError, match="64-aligned"):
            produce(t0=t0, m=m)


def test_bindings_check_dtype_and_layout():
    """Element count alone does not bound a bare pointer: a narrower dtype is
    shorter in bytes than the kernel reads, and a strided view of the right count
    is read as though it were packed."""
    ext, w = backend._C, _wrap
    t, h = 256, 2
    q, k, v = _qkv(1, t, h)
    ws = torch.empty(ext.sol_attn_plan(1, t, h)["total"], dtype=torch.uint8, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    args = (1, t, h, HD, 1.0, HD ** -0.5, 0, 0, 0, 0, stream)
    out = torch.empty_like(q)

    # big enough in bytes, but the plan's offsets are byte offsets
    with pytest.raises(RuntimeError, match="workspace must be a uint8"):
        ext.sol_attn(w(q), w(k), w(v), w(out), w(torch.zeros(ws.numel(), device="cuda")), *args)
    with pytest.raises(RuntimeError, match="key_bias"):
        ext.sol_attn(w(q), w(k), w(v), w(out), w(ws), *args,
                     key_bias=w(torch.zeros(t, device="cuda", dtype=torch.float16)))
    stats = torch.empty(h, HD, device="cuda")
    with pytest.raises(RuntimeError, match="out"):         # int8 out: half the bytes written
        ext.sol_attn_core(w(ws), w(torch.zeros(1, t, h, HD, device="cuda", dtype=torch.int8)),
                          w(stats), w(stats), w(stats), 1, t, h, 1.0, HD ** -0.5, 0, 0, 0, 0,
                          stream)


@pytest.mark.parametrize("bad", [(-1, 2), (0, -2), (3, 1)])
@pytest.mark.parametrize("which", ["sink_blocks", "sink_q"])
def test_bindings_reject_a_bad_sink_range(bad, which):
    """A negative sink start would put that many extra entries in each routed
    list, as block ids wrapped through uint16_t, and overrun the row."""
    ext, w = backend._C, _wrap
    t, h = 256, 2
    q, k, v = _qkv(1, t, h)
    ws = torch.empty(ext.sol_attn_plan(1, t, h)["total"], dtype=torch.uint8, device="cuda")
    sinks = [*bad, 0, 0] if which == "sink_blocks" else [0, 0, *bad]
    with pytest.raises(RuntimeError, match=which):
        ext.sol_attn(w(q), w(k), w(v), w(torch.empty_like(q)), w(ws), 1, t, h, HD, 1.0,
                     HD ** -0.5, *sinks, torch.cuda.current_stream().cuda_stream)


@pytest.mark.parametrize("extents", [(0, 256, 2), (1, 0, 2), (1, 256, 0), (-1, 256, 2)])
def test_bindings_reject_non_positive_extents(extents):
    """Extents size every workspace slot and every grid; a non-positive one plans
    a workspace nothing checks again."""
    ext, w = backend._C, _wrap
    q, k, v = _qkv(1, 256, 2)
    ws = torch.empty(ext.sol_attn_plan(1, 256, 2)["total"], dtype=torch.uint8, device="cuda")
    b, t, h = extents
    with pytest.raises(RuntimeError, match="positive"):
        ext.sol_attn(w(q), w(k), w(v), w(torch.empty_like(q)), w(ws), b, t, h, HD, 1.0,
                     HD ** -0.5, 0, 0, 0, 0, torch.cuda.current_stream().cuda_stream)


def test_zero_block_len_is_clamped_to_one_row():
    """block_len is clamped to [1, rows in the block] by the kernels, matching the
    eager reference, so a zero or negative entry is one live row and never a
    zero divisor in the pooled means."""
    t, h = 64 * 8, 2
    q, k, v = _qkv(1, t, h, seed=31)
    n = (t + 63) // 64
    zeros = torch.zeros(n, dtype=torch.int32, device="cuda")
    ones = torch.ones(n, dtype=torch.int32, device="cuda")
    negative = torch.full((n,), -7, dtype=torch.int32, device="cuda")
    got = ck.sol_attn(q, k, v, tau=1.4, block_len=zeros)
    assert torch.isfinite(got.float()).all()
    assert torch.equal(got, ck.sol_attn(q, k, v, tau=1.4, block_len=ones))
    assert torch.equal(got, ck.sol_attn(q, k, v, tau=1.4, block_len=negative))
    assert _cos(got[:, ::64], sol_attn_eager(q, k, v, tau=1.4, block_len=ones)[:, ::64]) > 0.998

    # The producer skips a block whose length is not positive, which would leave
    # that block's carriers at whatever the fresh workspace held, so the chunked
    # path is pinned too.
    c = _chunked_case(seed=11, rot=64)
    n_c = (c["t"] + 63) // 64
    kw = {"tau": 1.4, "kmean": torch.zeros(c["h"], HD, device="cuda"),
          "vscale": torch.ones(c["h"], HD, device="cuda")}
    zero_c = torch.zeros(n_c, dtype=torch.int32, device="cuda")
    one_c = torch.ones(n_c, dtype=torch.int32, device="cuda")
    from_zero = backend.sol_attn_chunked(c["chunks"], c["t"], c["h"], c["freqs"], c["norm"],
                                         block_len=zero_c, **kw)[0]
    assert torch.isfinite(from_zero.float()).all()
    assert torch.equal(from_zero, backend.sol_attn_chunked(
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], block_len=one_c, **kw)[0])


def test_chunked_producer_validates():
    """Coverage, width and device are checked before any launch."""
    c = _chunked_case(seed=11, rot=64)
    with pytest.raises(ValueError, match="chunks cover"):
        backend.sol_attn_chunked(c["chunks"][:-1], c["t"], c["h"], c["freqs"], c["norm"])
    with pytest.raises(ValueError, match="chunks must be"):
        backend.sol_attn_chunked(
            [ch[:, :-8] for ch in c["chunks"]], c["t"], c["h"], c["freqs"], c["norm"])
    with pytest.raises(ValueError, match="topk_ratio"):
        backend.sol_attn_chunked(
            c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], topk_ratio=2.0)
    with pytest.raises(ValueError, match="sink_blocks"):
        backend.sol_attn_chunked(
            c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], sink_blocks=[3, 1])
    # rot 12: a lane's four channels would straddle rot/2 and need two partner lanes
    bad_freqs = torch.randn(1, c["t"], 1, 6, 2, 2, device="cuda")
    with pytest.raises(ValueError, match="rot_dim"):
        backend.sol_attn_chunked(c["chunks"], c["t"], c["h"], bad_freqs, c["norm"])


def test_chunked_zero_vscale_is_clamped():
    """A caller-supplied all-zero V scale must not poison the run (1/0 in the
    producer, 255/0 in route); it is clamped like the internal bootstrap."""
    c = _chunked_case(seed=11, rot=64)
    ref = backend.sol_attn(c["q"], c["k"], c["v"], tau=1.4)
    zeros = torch.zeros(c["h"], HD, device="cuda")
    out, km, vs = backend.sol_attn_chunked(
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], kmean=zeros, vscale=zeros, tau=1.4)
    assert torch.isfinite(out.float()).all()          # that step's V is sign-quantized: finite is the bar
    out, _, _ = backend.sol_attn_chunked(
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], kmean=km, vscale=vs, tau=1.4)
    assert _cos(out, ref) > 0.995                      # and its statistics recover the next step


def test_chunked_producer_topk():
    """Producer-path top-k (threshold from the workspace) vs the separate-rope path."""
    c = _chunked_case(seed=13, rot=64)
    ref = backend.sol_attn(c["q"], c["k"], c["v"], topk_ratio=0.2, sink_blocks=[0, 2])
    _, km, vs = backend.sol_attn_chunked(
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], topk_ratio=0.2, sink_blocks=[0, 2])
    out, _, _ = backend.sol_attn_chunked(
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], kmean=km, vscale=vs,
        topk_ratio=0.2, sink_blocks=[0, 2])
    assert _cos(out, ref) > 0.995


# ---- VSA-style pieces: padded tiles, no tail, gated coarse branch ----

def _padded_case(t=64 * 40, h=4, seed=21, b=1):
    """Random live-row counts per block (the last entry may exceed the ragged
    tail and gets clamped); dead rows hold garbage the kernel must ignore."""
    from comfy_kitchen.backends.eager.sol_attn import _block_lengths
    q, k, v = _qkv(b, t, h, seed=seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = (t + 63) // 64
    block_len = torch.randint(1, 65, (n,), device="cuda", generator=g).to(torch.int32)
    lengths = _block_lengths(t, n, "cuda", block_len)
    valid = (torch.arange(t, device="cuda") % 64) < lengths.repeat_interleave(64)[:t]
    return q, k, v, block_len, valid


def _cos_rows(a, b, valid):
    return _cos(a[:, valid], b[:, valid])


@pytest.mark.parametrize("t", [64 * 40, 1000])   # 1000: ragged tail, block_len[-1] clamped
@pytest.mark.parametrize("select", [{"tau": 1.4}, {"topk_ratio": 0.2}])
def test_block_len_matches_eager(t, select):
    """Zero-padded tiles: only the first block_len rows of each block are keys,
    and the pooled means use the live counts."""
    q, k, v, block_len, valid = _padded_case(t=t)
    got = ck.sol_attn(q, k, v, block_len=block_len, **select)
    ref = sol_attn_eager(q, k, v, block_len=block_len, **select)
    assert torch.isfinite(got[:, valid].float()).all()
    assert _cos_rows(got, ref, valid) > (0.995 if "topk_ratio" in select else 0.998)
    # dead rows really are excluded from keys, values and means: perturbing
    # them changes nothing on the live rows
    q2, k2, v2 = (x.clone() for x in (q, k, v))
    for x in (q2, k2, v2):
        x[:, ~valid] = torch.randn_like(x[:, ~valid]) * 3
    assert torch.equal(ck.sol_attn(q2, k2, v2, block_len=block_len, **select)[:, valid],
                       got[:, valid])


def _masked_dense(q, k, v, valid):
    qq, kk, vv = (x.permute(0, 2, 1, 3).float() for x in (q, k, v))
    mask = torch.zeros(1, 1, 1, q.shape[1], device="cuda")
    mask[..., ~valid] = float("-inf")
    out = torch.nn.functional.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, scale=HD ** -0.5)
    return out.permute(0, 2, 1, 3)


def test_no_tail_matches_eager():
    """tail=False: softmax over the routed blocks only (the SLA / VSA fine stage).
    Against the fp32 reference the bar is loose because without the tail every
    int8-vs-fp32 block-selection flip shows in full; with every block routed
    (sink_q over all query blocks) it must equal dense attention."""
    q, k, v = _qkv(1, 4096, 4)
    got = ck.sol_attn(q, k, v, topk_ratio=0.2, tail=False)
    assert _cos(got, sol_attn_eager(q, k, v, topk_ratio=0.2, tail=False)) > 0.99
    assert not torch.equal(got, ck.sol_attn(q, k, v, topk_ratio=0.2))
    q, k, v, block_len, valid = _padded_case(t=64 * 30)
    dense = ck.sol_attn(q, k, v, tau=1.4, tail=False, block_len=block_len, sink_q=[0, 30])
    assert _cos_rows(dense, _masked_dense(q, k, v, valid), valid) > 0.9999


def _coarse_reference(q, k, v, valid, block_len, gate, scale=HD ** -0.5):
    """Independent per-block loop: masked dense attention plus gate * coarse term."""
    from comfy_kitchen.backends.eager.sol_attn import _block_lengths
    t = q.shape[1]
    n = (t + 63) // 64
    lengths = _block_lengths(t, n, "cuda", block_len)
    x = [xx.float() * valid.view(1, -1, 1, 1) for xx in (q, k, v)]
    means = [torch.stack([xx[:, 64 * i:64 * i + 64].sum(1) / lengths[i] for i in range(n)], 1)
             for xx in x]                                            # 3 x (B, N, H, D)
    qm, km, vm = (m.permute(0, 2, 1, 3) for m in means)              # (B, H, N, D)
    oc = torch.softmax(qm @ km.transpose(-1, -2) * scale, -1) @ vm   # (B, H, N, D)
    out = _masked_dense(q, k, v, valid).float()
    for i in range(n):
        rows = slice(64 * i, min(64 * i + 64, t))
        out[:, rows] += gate[:, rows].float() * oc[:, :, i].unsqueeze(1)
    return out


def test_coarse_gate_matches_eager():
    """VSA's coarse branch: gate * softmax(q_mean k_mean^T) v_mean per block,
    checked with every block routed so selection cannot blur it, against both
    the shared eager path and an independent per-block reference."""
    t = 64 * 30 + 17                     # ragged tail
    q, k, v, block_len, valid = _padded_case(t=t)
    n = (t + 63) // 64
    gate = torch.randn(q.shape, device="cuda", dtype=torch.bfloat16) * 0.5
    kw = {"tau": 1.4, "tail": False, "block_len": block_len, "sink_q": [0, n], "coarse_gate": gate}
    got = ck.sol_attn(q, k, v, **kw)
    assert _cos_rows(got, sol_attn_eager(q, k, v, **kw), valid) > 0.9999
    assert _cos_rows(got, _coarse_reference(q, k, v, valid, block_len, gate), valid) > 0.9999
    assert _cos_rows(got, _masked_dense(q, k, v, valid), valid) < 0.999   # the gate did something


def test_coarse_gate_batch():
    """The [B*H] ordering of the coarse means: each batch must equal itself run alone."""
    q, k, v, block_len, valid = _padded_case(t=64 * 20, b=2, seed=8)
    gate = torch.randn(q.shape, device="cuda", dtype=torch.bfloat16) * 0.5
    kw = {"topk_ratio": 0.3, "tail": False, "block_len": block_len, "coarse_gate": gate}
    got = ck.sol_attn(q, k, v, **kw)
    for i in range(2):
        alone = ck.sol_attn(q[i:i + 1].contiguous(), k[i:i + 1].contiguous(), v[i:i + 1].contiguous(),
                            **{**kw, "coarse_gate": gate[i:i + 1].contiguous()})
        assert _cos_rows(got[i:i + 1], alone, valid) > 0.9999


def test_topk_kernel_budget_excludes_sinks():
    """The fused kernels pick the top-k threshold from their own pooled scores: every query
    block routes its sinks, the budget counted over the other blocks, and at most the three
    always-exact neighbour blocks on top."""
    from comfy_kitchen.backends.eager.sol_attn import _topk_count

    ext, w = backend._C, _wrap
    n, h = 32, 3
    t = 64 * n
    q, k, v = _qkv(1, t, h)
    p = ext.sol_attn_plan(1, t, h)
    ws = torch.empty(p["total"], dtype=torch.uint8, device="cuda")
    for sinks, n_eff in (((0, 16), 16), ((28, 40), 28), ((0, 0), 32)):
        kk = _topk_count(n_eff, 0.2)
        ext.sol_attn(w(q), w(k), w(v), w(torch.empty_like(q)), w(ws), 1, t, h, HD, 1.0, HD ** -0.5,
                     sinks[0], sinks[1], 0, 0, torch.cuda.current_stream().cuda_stream, tail=0, topk_count=kk)
        routed = ws[p["cnt"]:p["cnt"] + h * n * 4].view(torch.int32) - (n - n_eff)   # beyond the sinks
        assert routed.min() >= kk and routed.max() <= kk + 3, sinks


def test_topk_zero_budget_routes_nothing():
    """One selectable block after sink exclusion is a zero budget (the n-1
    clamp never routes everything): block 4 must go to the tail, so with
    tail=False query blocks 0..2 see only the sink keys."""
    q, k, v = _qkv(1, 320, 2)                              # n = 5
    kw = {"topk_ratio": 0.5, "sink_blocks": [0, 4], "tail": False}
    valid = torch.arange(320, device="cuda") < 256           # keys of blocks 0..3
    ref = _masked_dense(q, k, v, valid)
    assert _cos(sol_attn_eager(q, k, v, **kw)[:, :192], ref[:, :192]) > 0.9999
    assert _cos(ck.sol_attn(q, k, v, **kw)[:, :192], ref[:, :192]) > 0.999


def test_topk_ties_over_select():
    """A tied group straddling the budget must be kept whole. Blocks 8..31 are
    identical and score highest for every query block, so with k = 8 the
    boundary is always inside the group; the kernel must agree with eager."""
    q, k, v = _qkv(1, 64 * 32, 2)
    u = q.mean(dim=1, keepdim=True) * 640           # scores highest for every query block
    k = k.clone()
    k[:, 8 * 64:] = u
    kw = {"topk_ratio": 0.25, "tail": False}
    assert _cos(ck.sol_attn(q, k, v, **kw), sol_attn_eager(q, k, v, **kw)) > 0.99


def test_chunked_vsa_mode():
    """The producer path with block_len + no tail + coarse gate must match the
    direct path on the same post-rope q/k/v (means come from the workspace)."""
    c = _chunked_case(seed=17, rot=96)
    t, h = c["t"], c["h"]
    g = torch.Generator(device="cuda").manual_seed(5)
    block_len = torch.randint(32, 65, ((t + 63) // 64,), device="cuda", generator=g).to(torch.int32)
    block_len[-1] = min(int(block_len[-1]), (t - 1) % 64 + 1)   # ragged last block
    valid = (torch.arange(t, device="cuda") % 64) < block_len.repeat_interleave(64)[:t]
    gate = torch.randn(1, t, h, HD, device="cuda", dtype=torch.bfloat16) * 0.5
    kw = {"topk_ratio": 0.2, "tail": False, "block_len": block_len, "coarse_gate": gate,
          "sink_blocks": [0, 2]}
    ref = backend.sol_attn(c["q"], c["k"], c["v"], **kw)
    _, km, vs = backend.sol_attn_chunked(c["chunks"], t, h, c["freqs"], c["norm"], **kw)
    out, _, _ = backend.sol_attn_chunked(c["chunks"], t, h, c["freqs"], c["norm"],
                                              kmean=km, vscale=vs, **kw)
    assert torch.isfinite(out.float()).all()
    assert _cos_rows(out, ref, valid) > 0.995


def test_block_len_validation():
    """block_len / coarse_gate are checked by the shared rule (every entry) and
    again by the chunked entry, which has no q."""
    q, k, v = _qkv(1, 512, 4)
    bad_n = torch.ones(7, dtype=torch.int32, device="cuda")
    bad_dtype = torch.ones(8, dtype=torch.int64, device="cuda")
    bad_gate = torch.zeros(1, 256, 4, HD, device="cuda")
    for bad in ({"block_len": bad_n}, {"block_len": bad_dtype}, {"coarse_gate": bad_gate}):
        name = next(iter(bad))
        with pytest.raises(ValueError, match=name):
            backend.sol_attn(q, k, v, tau=1.4, **bad)
        with pytest.raises(NoCapableBackendError, match=name):
            ck.sol_attn(q, k, v, tau=1.4, **bad)
    c = _chunked_case(seed=11, rot=64)
    with pytest.raises(ValueError, match="block_len"):
        backend.sol_attn_chunked(c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], block_len=bad_dtype)


# ---- k/v with their own length: keys the queries leave out (a conditioning prefix) ----

# t queries against prefix + t + extra keys: a ragged prefix, a suffix
@pytest.mark.parametrize("t,prefix,extra", [(1000, 100, 0), (1024, 0, 300)])
@pytest.mark.parametrize("select", [{"tau": 1.0}, {"topk_ratio": 0.2}])
def test_key_prefix_matches_eager(t, prefix, extra, select):
    q = _qkv(1, t, 4)[0]
    _, k, v = _qkv(1, prefix + t + extra, 4, seed=1)
    kw = dict(sink_blocks=[0, (prefix + 63) // 64], q_offset=prefix, **select)
    got = ck.sol_attn(q, k, v, **kw)
    assert got.shape == q.shape
    assert _cos(got, sol_attn_eager(q, k, v, **kw)) > 0.998


@pytest.mark.parametrize("select", [{"tau": 1.0}, {"topk_ratio": 0.2}])
def test_key_prefix_rows_equal_the_full_sequence_call(select):
    """With a block-aligned prefix a query block routes exactly as it does when the
    prefix rows are queries too; a batch and a key_bias ride along."""
    prefix = 128
    q, k, v = _qkv(2, prefix + 1000, 4, seed=5)
    part_q = q[:, prefix:].contiguous()
    bias = torch.zeros(prefix + 1000, device="cuda")
    bias[:64] = float("-inf")
    kw = dict(sink_blocks=[0, prefix // 64], key_bias=bias, **select)
    assert torch.equal(ck.sol_attn(part_q, k, v, q_offset=prefix, **kw), ck.sol_attn(q, k, v, **kw)[:, prefix:])
    # the token stage splits its tile list by the query count, so its sums differ in order
    kw["token_aug"] = 256
    assert _cos(ck.sol_attn(part_q, k, v, q_offset=prefix, **kw), ck.sol_attn(q, k, v, **kw)[:, prefix:]) > 0.9999


def test_diagonal_band_follows_q_offset():
    """Each query block's own keys and the 64 tokens on either side stay exact, also when
    q_offset is off the key-block grid. Query i has one strong key, at q_offset + i + shift,
    and every key block's mean is zero: no pooled score clears a threshold, so only the
    band can find it."""
    t, prefix, g = 1024, 100, torch.Generator(device="cuda").manual_seed(11)
    for shift, in_band in ((-64, True), (64, True), (-192, False), (192, False)):
        q = 1.25 * torch.randn(1, t, 2, HD, device="cuda", generator=g)
        k = 0.05 * torch.randn(1, prefix + t, 2, HD, device="cuda", generator=g)
        j = prefix + torch.arange(t, device="cuda") + shift
        ok = (j >= 0) & (j < prefix + t)
        k[:, j[ok]] = q[:, ok]
        for a in range(0, prefix + t, 64):
            k[:, a:a + 64] -= k[:, a:a + 64].mean(dim=1, keepdim=True)
        v = torch.randn(1, prefix + t, 2, HD, device="cuda", generator=g)
        q, k, v = (x.to(torch.bfloat16) for x in (q, k, v))
        for fn in (ck.sol_attn, sol_attn_eager):
            found = _cos(fn(q, k, v, tau=6.0, q_offset=prefix)[:, ok], _dense(q, k, v)[:, ok])
            assert (found > 0.99) if in_band else (found < 0.5), (shift, fn.__module__, found)


def test_key_length_validation():
    """q is not empty, the keys are at least as long, q_offset keeps the queries inside
    them, and block_len / coarse_gate describe one sequence."""
    q, k, v = _qkv(1, 512, 4)
    longer = [torch.cat([x, x[:, :128]], dim=1) for x in (k, v)]
    for bad in (192, 2**32 + 128):   # past the 128 spare keys; wraps to 128 as a C int
        with pytest.raises(ValueError, match="q_offset"):
            backend.sol_attn(q, *longer, tau=1.4, q_offset=bad)
    # fewer keys than queries: the last query blocks would have no always-exact band
    for bad, why in (((q[:, :0], k, v), "at least one token"), ((q, k[:, :256], v[:, :256]), "as many rows as q")):
        with pytest.raises(ValueError, match=why):
            backend.sol_attn(*bad, tau=1.4)
    for bad in ({"block_len": torch.full((8,), 64, dtype=torch.int32, device="cuda")}, {"coarse_gate": torch.zeros_like(q)}):
        for fn in (backend.sol_attn, sol_attn_eager):
            with pytest.raises(ValueError, match="same length"):
                fn(q, *longer, tau=1.4, **bad)


def _row_order(t, h, lo, gen):
    """int32 [1, h, t]: rows below ``lo`` in place, the rest permuted per head."""
    order = torch.arange(t).expand(h, t).clone()
    for hh in range(h):
        order[hh, lo:] = lo + torch.randperm(t - lo, generator=gen)
    return order.to(torch.int32).unsqueeze(0).cuda()


def _gathered(x, order):
    """[1, T, H, D] with head h's rows taken in order[0, h]."""
    return torch.gather(x[0], 0, order[0].long().T.unsqueeze(-1).expand(-1, -1, x.shape[-1])).unsqueeze(0)


def _scattered(x, order):
    """Inverse of _gathered: row order[0, h, t] of head h receives x[0, t, h]."""
    out = torch.empty_like(x)
    out[0].scatter_(0, order[0].long().T.unsqueeze(-1).expand(-1, -1, x.shape[-1]), x[0])
    return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_order_is_gather_attend_scatter(dtype):
    """order= equals gather -> sol_attn(identity order) -> scatter; the tail's mean query is summed
    in block order, hence a tolerance with the tail and bit equality without."""
    g = torch.Generator().manual_seed(3)
    t, h = 64 * 40 + 37, 3
    q, k, v = (torch.randn(1, t, h, HD, generator=g).to(dtype).cuda() for _ in range(3))
    order = _row_order(t, h, 128, g)
    ident = torch.arange(t, dtype=torch.int32, device="cuda").expand(1, h, t).contiguous()
    kw = {"tau": 1.2, "sink_blocks": [0, 2], "sink_q": [1, 2]}
    got = backend.sol_attn(q, k, v, order=order, **kw)
    ref = _scattered(backend.sol_attn(_gathered(q, order), _gathered(k, order), _gathered(v, order), order=ident, **kw), order)
    assert _rel(got, ref) < 1e-3
    exact = {**kw, "tail": False}
    assert torch.equal(backend.sol_attn(q, k, v, order=order, **exact),
                       _scattered(backend.sol_attn(_gathered(q, order), _gathered(k, order), _gathered(v, order),
                                                        order=ident, **exact), order))
    with pytest.raises(ValueError, match="token_aug"):
        backend.sol_attn(q, k, v, order=order, token_aug=256, **kw)


def test_order_topk_selects_over_reordered_blocks():
    """top-k with order= selects over the reordered blocks: equal to the same path on pre-gathered tensors."""
    g = torch.Generator().manual_seed(5)
    t, h = 64 * 33 + 20, 3
    q, k, v = (torch.randn(1, t, h, HD, generator=g).bfloat16().cuda() for _ in range(3))
    order = _row_order(t, h, 64, g)
    ident = torch.arange(t, dtype=torch.int32, device="cuda").expand(1, h, t).contiguous()
    kw = {"topk_ratio": 0.2, "sink_blocks": [0, 1], "sink_q": [0, 1]}
    got = backend.sol_attn(q, k, v, order=order, **kw)
    ref = _scattered(backend.sol_attn(_gathered(q, order), _gathered(k, order), _gathered(v, order), order=ident, **kw), order)
    assert _rel(got, ref) < 1e-3
    wide = {**kw, "topk_ratio": 0.95}   # random rows: reordered blocks are no worse than raster ones
    dense = _dense(q, k, v)
    assert _rel(backend.sol_attn(q, k, v, order=order, **wide), dense) < 1.2 * _rel(backend.sol_attn(q, k, v, **wide), dense)


def test_order_tail_is_per_row():
    """Under order= the tail is per row: with keys and values constant inside each block the
    summaries are lossless, so 10% top-k matches dense on unrelated queries, and only with the tail."""
    g = torch.Generator().manual_seed(21)
    blocks, h = 40, 2
    t = 64 * blocks
    k, v = (torch.randn(1, blocks, 1, h, HD, generator=g).expand(1, blocks, 64, h, HD).reshape(1, t, h, HD)
            .bfloat16().cuda() for _ in range(2))
    q = torch.randn(1, t, h, HD, generator=g).bfloat16().cuda()
    ident = torch.arange(t, dtype=torch.int32, device="cuda").expand(1, h, t).contiguous()
    dense = _dense(q, k, v)
    per_row = _rel(backend.sol_attn(q, k, v, topk_ratio=0.1, order=ident), dense)
    no_tail = _rel(backend.sol_attn(q, k, v, topk_ratio=0.1, order=ident, tail=False), dense)
    assert per_row < 0.05 and no_tail > 3 * per_row, (per_row, no_tail)


def test_order_rejects_bad_input():
    g = torch.Generator().manual_seed(1)
    t, h = 512, 2
    q, k, v = (torch.randn(1, t, h, HD, generator=g).bfloat16().cuda() for _ in range(3))
    order = _row_order(t, h, 0, g)
    with pytest.raises(ValueError):   # int64
        backend.sol_attn(q, k, v, order=order.long())
    with pytest.raises(ValueError):   # a row outside the sequence
        bad = order.clone()
        bad[0, 1, 7] = t
        backend.sol_attn(q, k, v, order=bad)
    with pytest.raises(ValueError, match="once per head"):   # a repeated row leaves another one unwritten
        bad = order.clone()
        bad[0, 0, 5] = bad[0, 0, 6]
        backend.sol_attn(q, k, v, order=bad)
    with pytest.raises(ValueError):   # longer keys
        k2, v2 = (torch.cat([x, x[:, :64]], 1) for x in (k, v))
        backend.sol_attn(q, k2, v2, order=order)
    with pytest.raises(ValueError):   # block_len
        backend.sol_attn(q, k, v, order=order, block_len=torch.full((t // 64,), 64, dtype=torch.int32, device="cuda"))


def _clustered_keys(t, h, clusters, noise, gen, d=HD):
    """q, k, v [1, t, h, d] bf16, rows shuffled over `clusters` key directions; queries point at
    their own cluster, values carry its signature. Also the cluster of each row, [h, t]."""
    centres = torch.nn.functional.normalize(torch.randn(h, clusters, d, generator=gen), dim=-1)
    member = torch.stack([torch.randperm(t, generator=gen) % clusters for _ in range(h)])          # [h, t]
    base = torch.gather(centres, 1, member.unsqueeze(-1).expand(-1, -1, d)).transpose(0, 1)        # [t, h, d]
    k = base * 6 + noise * torch.randn(t, h, d, generator=gen)
    q = base * 6 + noise * torch.randn(t, h, d, generator=gen)
    v = base + 0.1 * torch.randn(t, h, d, generator=gen)
    return tuple(x.unsqueeze(0).bfloat16().cuda() for x in (q, k, v)), member.cuda()


@pytest.mark.parametrize("blocks, pure", [(70, 0.65), (1030, 0.2)])   # one and three passes of the tree's upper levels
def test_key_order_groups_similar_keys(blocks, pure):
    """sol_key_order: a reproducible per-head permutation that leaves the prefix alone and packs a
    key cluster's rows into the same blocks (clusters are ~2 blocks long, so some blocks straddle)."""
    g = torch.Generator().manual_seed(11)
    t, h, start, clusters = 64 * blocks + 30, 3, 128, blocks // 2
    (q, k, _), member = _clustered_keys(t, h, clusters, 0.5, g)
    order = backend.sol_key_order(q, k, start)
    assert order.dtype == torch.int32 and tuple(order.shape) == (1, h, t)
    assert torch.equal(order.long().sort(-1).values, torch.arange(t, device="cuda").expand(1, h, t))
    assert torch.equal(order[..., :start], torch.arange(start, device="cuda", dtype=torch.int32).expand(1, h, start))
    assert torch.equal(order, backend.sol_key_order(q, k, start))
    # purity: share of a full block's rows that belong to its most common cluster
    full = (t - start) // 64 * 64
    lab = torch.gather(member, 1, order[0, :, start:start + full].long()).view(h, -1, 64)
    purity = (lab.unsqueeze(-1) == lab.mode(-1).values[..., None, None]).float().mean().item()
    raster = member[:, start:start + full].view(h, -1, 64)
    raster_purity = (raster.unsqueeze(-1) == raster.mode(-1).values[..., None, None]).float().mean().item()
    assert purity > pure and raster_purity < 0.3 * pure, (purity, raster_purity)


def test_key_order_lowers_topk_error():
    """On clustered keys in shuffled rows, top-k over regrouped blocks is far closer to dense than over raster ones."""
    g = torch.Generator().manual_seed(12)
    t, h = 64 * 70, 3
    (q, k, v), _ = _clustered_keys(t, h, 32, 0.5, g)
    dense = _dense(q, k, v)
    kw = {"topk_ratio": 0.1, "sink_blocks": [0, 1], "sink_q": [0, 1]}
    raster = _rel(backend.sol_attn(q, k, v, **kw), dense)
    grouped = _rel(backend.sol_attn(q, k, v, order=backend.sol_key_order(q, k, 64), **kw), dense)
    assert grouped < 0.5 * raster, (grouped, raster)


def test_public_key_order_from():
    """ck.sol_attn(key_order_from=) is the fused path under sol_key_order's order; the eager
    reference declines it."""
    g = torch.Generator().manual_seed(14)
    t, h = 64 * 30 + 9, 2
    (q, k, v), _ = _clustered_keys(t, h, 16, 0.5, g)
    kw = {"topk_ratio": 0.1, "sink_blocks": [0, 1], "sink_q": [0, 1]}
    got = ck.sol_attn(q, k, v, key_order_from=64, **kw)
    order = backend.sol_key_order(q, k, 64)
    assert torch.equal(got, backend.sol_attn(q, k, v, order=order, **kw))
    with pytest.raises(ValueError, match="not both"):
        backend.sol_attn(q, k, v, order=order, key_order_from=64, **kw)
    with pytest.raises(NoCapableBackendError, match="key_order_from"):
        ck.sol_attn(*(x[:, :256].cpu() for x in (q, k, v)), key_order_from=0, **kw)


@pytest.mark.skipif(
    backend is not cuda_backend or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((7, 5), (8, 0)),
    reason="native FP32 Sol attention requires SM75 or SM80",
)
@pytest.mark.parametrize("d", [64, 128, 256])
def test_native_fp32_sol_and_spark(d):
    if d not in cuda_backend.SOL_ATTN_HEAD_DIMS:
        pytest.skip("head width was omitted from this build")
    rng = torch.Generator(device="cuda").manual_seed(47)
    q, k, v = (torch.randn(1, 513, 2, d, device="cuda", generator=rng) for _ in range(3))
    q *= 131072
    k /= 131072
    dense = _dense(q, k, v)
    full = ck.sol_attn(q, k, v, tau=-1e9)
    assert full.dtype == torch.float32
    assert _rel(full, dense) < 0.04

    order = cuda_backend.sol_key_order(q, k, 0)
    spark = ck.sol_attn(q, k, v, topk_ratio=0.25, key_order_from=0)
    expected = cuda_backend.sol_attn(q, k, v, topk_ratio=0.25, order=order)
    assert spark.dtype == torch.float32
    assert torch.isfinite(spark).all()
    assert torch.equal(spark, expected)


def test_fp32_topk_routes_with_threshold_scores():
    if backend is not cuda_backend or torch.cuda.get_device_capability() not in ((7, 5), (8, 0)):
        pytest.skip("native FP32 Sol attention requires SM75 or SM80")
    q = torch.zeros(1, 512, 1, 128, device="cuda")
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    q[..., 0], q[..., 1] = 1, 0.001
    k[:, :384, :, 1], k[:, 384:, :, 1] = -1000, 3000
    v[:, 384:] = 1
    # The second query channel rounds to zero on the INT8 grid. Only the
    # precise ranking selects the final two blocks in addition to the diagonal.
    out = ck.sol_attn(q, k, v, topk_ratio=0.25, tail=False)
    assert out[0, 0, 0, 0] > 0.4


def test_turing_hd256_token_aug():
    if backend is not cuda_backend or torch.cuda.get_device_capability() != (7, 5) or 256 not in WIDTHS:
        pytest.skip("requires Turing with HD256")
    q, k, v = (x.half() for x in _token_routing_case(t=1024, h=1, d=256))
    reference = _dense(q, k, v)
    plain = ck.sol_attn(q, k, v, topk_ratio=0.1)
    augmented = ck.sol_attn(q, k, v, topk_ratio=0.1, token_aug=64)
    assert _rel(augmented, reference) < _rel(plain, reference)


def test_key_order_rejects_bad_start():
    q = torch.randn(1, 512, 2, HD).bfloat16().cuda()
    for bad in (-64, 100, 512):
        with pytest.raises(ValueError):
            backend.sol_key_order(q, q, bad)


def test_key_order_batched_fp16():
    g = torch.Generator().manual_seed(13)
    t, start = 64 * 9 + 5, 64
    q, k = (torch.randn(2, t, 2, HD, generator=g).half().cuda() for _ in range(2))
    order = backend.sol_key_order(q, k, start)
    assert torch.equal(order.long().sort(-1).values, torch.arange(t, device="cuda").expand(2, 2, t))
    assert torch.equal(order[..., :start], torch.arange(start, device="cuda", dtype=torch.int32).expand(2, 2, start))


def test_key_order_with_constant_queries():
    """A head whose queries are all equal has no query covariance to compare keys in (on CUDA its rows tie at
    every split, HIP takes the plain key metric): still a valid order on the direct path and a finite output on
    the producer path."""
    g = torch.Generator().manual_seed(17)
    t, h, rot = 64 * 40, 2, 64
    q, k, v = (torch.randn(1, t, h, HD, generator=g).bfloat16().cuda() for _ in range(3))
    q[:, :, 0] = 0
    order = backend.sol_key_order(q, k, 64)
    assert torch.equal(order.long().sort(-1).values, torch.arange(t, device="cuda").expand(1, h, t))
    qkv = torch.cat([x.reshape(t, h * HD) for x in (q, k, v)], 1)
    freqs = torch.eye(2, device="cuda").expand(1, t, 1, rot // 2, 2, 2).contiguous()   # no rotation
    norm = (torch.ones(HD, device="cuda", dtype=torch.bfloat16),) * 2
    out = backend.sol_attn_chunked(list(qkv.split(1024)), t, h, freqs, norm, topk_ratio=0.1,
                                        sink_blocks=[0, 1], sink_q=[0, 1], key_order_from=64)[0]
    assert torch.isfinite(out.float()).all()


@pytest.mark.skipif(backend is not cuda_backend, reason="the CUDA planner's kernel")
@pytest.mark.parametrize("d", [64, 96, 128, 256])
def test_key_basis_spans_the_leading_subspace(d):
    """W of the basis kernel against the top eigenvectors of M S, M the queries' covariance and S the keys' second
    moment: W^T S W has their eigenvalues only if W spans them and is orthonormal in M^-1. Heads: plain, a large mean
    query, queries of 3 directions, constant queries."""
    g = torch.Generator(device="cuda").manual_seed(19)
    rand = lambda *shape: torch.randn(*shape, device="cuda", generator=g)   # noqa: E731
    decay = 0.85 ** torch.arange(d, device="cuda")   # little beyond 16 directions
    q = torch.stack([rand(3000, d) * decay @ rand(d, d) for _ in range(4)])
    q[1] += 3 * q[1].std() * rand(d)
    q[2] = rand(3000, 3) @ rand(3, d)
    q[3] = q[3, :1]
    k = torch.stack([rand(1500, d) * decay @ rand(d, d) for _ in range(4)])
    q8, k8 = ((x / x.abs().amax(-1, keepdim=True) * 127).round().to(torch.int8) for x in (q, k))
    kmean = rand(4, d).contiguous()
    strided = torch.zeros(3000, 5, d, dtype=torch.int8, device="cuda")   # queries come as [rows, heads, D]
    strided[:, :4] = q8.transpose(0, 1)
    dir8, dsc, doff = cuda_backend._key_basis(strided[:, :4].transpose(0, 1), k8, kmean)
    again = cuda_backend._key_basis(strided[:, :4].transpose(0, 1), k8, kmean)
    assert all(torch.equal(a, b) for a, b in zip((dir8, dsc, doff), again, strict=True))
    w = (dir8.double() * dsc.double().unsqueeze(-1)).mT
    assert torch.isfinite(w).all() and (w[3] == 0).all()   # no query varies: no features, rows stay in sequence
    x, y = q8[:3].double() / 127, k8[:3].double() / 127
    m, s = torch.stack([c.T.cov(correction=0) for c in x]), y.mT @ y / y.shape[1]
    vals, vecs = torch.linalg.eigh(m)
    root = vecs * vals.clamp_min(0).sqrt()[:, None] @ vecs.mT
    best = torch.linalg.eigvalsh(root @ s @ root)[:, -16:]
    kept = torch.linalg.eigvalsh(w[:3].mT @ s @ w[:3])
    assert (kept.sum(-1) > 0.98 * best.sum(-1)).all(), (kept, best)
    assert ((kept - best).abs() < 0.02 * best[:, -1:]).all(), (kept, best)
    # the carriers store channel c at perm_d(c), the mean key comes in logical order
    stored = kmean[:3].view(3, -1, 2, 4, 4).transpose(2, 3).reshape(3, d).double()
    assert _rel(doff[:3], torch.einsum("bd,bdr->br", stored, w[:3])) < 0.02


def _block_spread(rows):
    """Variance within the 64-row blocks of _group_rows' order, as a share of the rows' variance; rows [heads, n, 16]."""
    h, n, _ = rows.shape
    feat = torch.nn.functional.pad(rows / rows.norm(dim=-1, keepdim=True), (0, 0, 0, 1))   # row n: zero
    feat = (feat * 127).round().to(torch.int8)
    order = torch.arange(n, device="cuda", dtype=torch.int32).expand(h, n).contiguous()
    cuda_backend._group_rows(feat, order, 0)
    assert torch.equal(order.long().sort(-1).values, torch.arange(n, device="cuda").expand_as(order))
    rows = feat.float().gather(1, order.long()[..., None].expand(-1, -1, 16))
    blocks = rows.unflatten(1, (-1, 64))
    return (blocks.var(2, correction=0).sum(-1).mean(-1) / rows.var(1, correction=0).sum(-1)).mean().item()


@pytest.mark.skipif(backend is not cuda_backend, reason="CUDA kernels")
def test_grouping_sees_the_whole_sequence():
    """Rows of two scenes with a cut at a block are grouped as well as the same rows shuffled."""
    g = torch.Generator(device="cuda").manual_seed(23)
    rand = lambda *shape: torch.randn(*shape, device="cuda", generator=g)   # noqa: E731
    decay = 0.7 ** torch.arange(16, device="cuda")
    n, cut, mean = 64 * 62, 64 * 32, 3 * rand(16, 1, 16)
    rows = rand(16, n, 16)
    rows[:, :cut] = rows[:, :cut] @ (rand(16, 16, 16) * decay).mT + mean
    rows[:, cut:] = rows[:, cut:] @ (rand(16, 16, 16) * decay).mT - mean
    in_sequence, shuffled = _block_spread(rows), _block_spread(rows[:, torch.randperm(n, device="cuda", generator=g)])
    assert in_sequence < 1.1 * shuffled, (in_sequence, shuffled)


@pytest.mark.skipif(backend is not cuda_backend, reason="CUDA kernels")
def test_grouping_along_a_direction_of_zero_sum():
    """Two opposite kinds of rows end up apart, also when the entries of the line between them cancel."""
    rows = torch.zeros(1, 64 * 62, 16, device="cuda")
    side = torch.randn(64 * 62, device="cuda", generator=torch.Generator(device="cuda").manual_seed(24)).sign()
    rows[0, :, 0], rows[0, :, 1] = side, -side
    assert _block_spread(rows) < 0.1


def test_chunked_order_matches_direct():
    """The producer path under order= against the direct path with the same order."""
    c = _chunked_case(seed=13, rot=64)
    order = _row_order(c["t"], c["h"], 128, torch.Generator().manual_seed(7))
    kw = {"topk_ratio": 0.2, "sink_blocks": [0, 2], "sink_q": [0, 2], "order": order}
    _, km, vs = backend.sol_attn_chunked(c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], **kw)
    chunked = lambda **k: backend.sol_attn_chunked(   # noqa: E731
        c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], kmean=km, vscale=vs, **k)[0]
    everything = {**kw, "topk_ratio": 0.0, "tau": -100.0}   # every block routed: carriers and scatter only
    assert _cos(chunked(**everything), backend.sol_attn(c["q"], c["k"], c["v"], **everything)) > 0.9995
    # routing: block statistics are pooled from int8 rows here, so decisions move at the margin on random rows
    assert _cos(chunked(**kw), backend.sol_attn(c["q"], c["k"], c["v"], **kw)) > 0.97
    with pytest.raises(ValueError, match="token_aug"):
        chunked(**kw, token_aug=256)
    with pytest.raises(ValueError):
        backend.sol_attn_chunked(c["chunks"], c["t"], c["h"], c["freqs"], c["norm"], **kw,
                                      block_len=torch.full(((c["t"] + 63) // 64,), 64, dtype=torch.int32, device="cuda"))


@pytest.mark.parametrize("d", [HD, *(pytest.param(d, marks=_other_widths) for d in OTHER_WIDTHS)])
def test_chunked_key_order_from(d):
    """key_order_from: the producer path plans its own order from the staged carriers, as good as
    the direct path's sol_key_order on clustered keys in shuffled rows, at every head width."""
    t, h, rot = 64 * 60 + 20, 16, d // 2
    (q, k, v), _ = _clustered_keys(t, h, 24, 0.5, torch.Generator().manual_seed(31), d)
    qkv = torch.cat([x.reshape(t, h * d) for x in (q, k, v)], 1)
    freqs = torch.eye(2, device="cuda").expand(1, t, 1, rot // 2, 2, 2).contiguous()   # no rotation
    norm = (torch.ones(d, device="cuda", dtype=torch.bfloat16),) * 2
    ck.rms_rope_split_half_(q, k, freqs, *norm, epsilon=1e-6, rot_dim=rot)
    dense = _dense(q, k, v)
    chunks = list(qkv.split(1024))
    kw = {"topk_ratio": 0.1, "sink_blocks": [0, 1], "sink_q": [0, 1]}
    _, km, vs = backend.sol_attn_chunked(chunks, t, h, freqs, norm, **kw)
    raster = _rel(backend.sol_attn_chunked(chunks, t, h, freqs, norm, kmean=km, vscale=vs, **kw)[0], dense)
    grouped = _rel(backend.sol_attn_chunked(chunks, t, h, freqs, norm, kmean=km, vscale=vs,
                                                 key_order_from=64, **kw)[0], dense)
    direct = _rel(backend.sol_attn(q, k, v, order=backend.sol_key_order(q, k, 64), **kw), dense)
    assert grouped < 0.5 * raster and grouped < 1.3 * direct, (grouped, raster, direct)
    again = backend.sol_attn_chunked(chunks, t, h, freqs, norm, kmean=km, vscale=vs,
                                          key_order_from=64, **kw)[0]
    assert _rel(again, dense) == grouped
    with pytest.raises(ValueError):
        backend.sol_attn_chunked(chunks, t, h, freqs, norm, key_order_from=100, **kw)
    ident = torch.arange(t, dtype=torch.int32, device="cuda").expand(1, h, t).contiguous()
    with pytest.raises(ValueError, match="not both"):
        backend.sol_attn_chunked(chunks, t, h, freqs, norm, key_order_from=64, order=ident, **kw)
    with pytest.raises(ValueError, match="one size"):   # first call: a V scale per chunk needs equal chunks
        backend.sol_attn_chunked([qkv[:512], qkv[512:1536], qkv[1536:]], t, h, freqs, norm,
                                      key_order_from=64, **kw)
