import time
from types import SimpleNamespace

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen import prefetch_ring
from comfy_kitchen.backends import cuda as cuda_backend
from tests.conftest import requires_cuda_backend

@pytest.fixture
def require_ring():
    if not ck.prefetch_ring_is_available():
        pytest.skip("prefetch ring requires SM90+ (or COMFY_KITCHEN_PREFETCH_RING_SM89=1 on sm_89)")


requires_ring = pytest.mark.usefixtures("require_ring")

LOOKAHEAD = 1 << 20
# DeltaNet shape of the deferred-decode credit test
B, HV, HK, DK, DV, HD, KS = 2, 4, 2, 128, 128, 256, 4
C = 2 * HK * DK + HV * DV


# ---------------------------------------------------------------------------
# CPU-runnable API, lifecycle, device-guard forwarding & PDL env-gate tests
# ---------------------------------------------------------------------------


def test_top_level_exports_and_constants():
    assert ck.prefetch_ring is prefetch_ring
    assert ck.prefetch_ring_is_available is prefetch_ring.is_available
    assert ck.configure_prefetch_ring is prefetch_ring.configure
    assert ck.start_prefetch_ring is prefetch_ring.start
    assert ck.prefetch_ring_once is prefetch_ring.prefetch_once
    assert ck.disable_prefetch_ring is prefetch_ring.disable
    assert ck.retire_prefetch_ring is prefetch_ring.retire
    assert prefetch_ring.CREDIT_KV == 1
    assert prefetch_ring.CREDIT_DELTA == 2
    assert prefetch_ring.SELF_CREDIT == 1


def test_cpu_safe_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert prefetch_ring.is_available() is False
    assert prefetch_ring.is_available(0) is False
    assert prefetch_ring.is_available(torch.device("cpu")) is False
    # disable/retire must be safe no-ops without CUDA
    prefetch_ring.disable()
    prefetch_ring.disable(0, sync=True)
    prefetch_ring.retire()
    prefetch_ring.retire(0, sync=False)
    assert prefetch_ring.counters() == (0, 0, 0)
    assert prefetch_ring.stats() == {
        "total": 0,
        "consumed": 0,
        "stalled": 0,
        "generation": 0,
        "launches": 0,
        "enabled": 0,
        "count": 0,
        "oneshot_launches": 0,
    }
    cpu_regions = torch.zeros((0, 3), dtype=torch.uint64)
    with pytest.raises(ValueError, match="CUDA tensor"):
        prefetch_ring.configure(cpu_regions, 0, LOOKAHEAD)
    with pytest.raises(ValueError, match="CUDA tensor"):
        prefetch_ring.prefetch_once(cpu_regions, 0)


def test_explicit_device_forwarding_and_retire_flags(monkeypatch):
    calls = []

    class FakeC:
        def prefetch_ring_available(self, device):
            calls.append(("available", device))
            return True

        def prefetch_ring_configure(self, regions, count, lookahead, min_lead, chunk, credits, device, stream):
            calls.append(("configure", count, lookahead, min_lead, chunk, credits, device, stream))

        def prefetch_ring_start(self, device, stream):
            calls.append(("start", device, stream))

        def prefetch_ring_once(self, regions, count, max_bytes, chunk, device, stream):
            calls.append(("once", count, max_bytes, chunk, device, stream))

        def prefetch_ring_disable(self, device, stream, sync):
            calls.append(("disable", device, stream, sync))

        def prefetch_ring_retire(self, device, stream, sync):
            calls.append(("retire", device, stream, sync))

        def prefetch_ring_counters(self, device):
            calls.append(("counters", device))
            return (1024, 512, 0)

        def prefetch_ring_stats(self, device):
            calls.append(("stats", device))
            return (1024, 512, 0, 7, 3, 1, 2, 5)

    fake_cuda_backend = SimpleNamespace(
        _EXT_AVAILABLE=True,
        _C=FakeC(),
        _wrap_for_dlpack=lambda t: t,
    )
    monkeypatch.setattr(prefetch_ring, "_cuda", lambda: fake_cuda_backend)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: SimpleNamespace(cuda_stream=0x1000 + (0 if dev is None else int(dev))),
    )
    synced = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: synced.append(dev))

    class FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda", 2)

    assert prefetch_ring.is_available(torch.device("cuda", 2)) is True
    prefetch_ring.configure(FakeCudaTensor(), 0, LOOKAHEAD, min_lead_bytes=4096, chunk_bytes=32768, credits=3)
    with pytest.raises(ValueError, match="multiple of 16"):
        prefetch_ring.configure(FakeCudaTensor(), 1, LOOKAHEAD, chunk_bytes=100)
    prefetch_ring.start(torch.device("cuda", 2))
    prefetch_ring.prefetch_once(FakeCudaTensor(), 4, max_bytes=1 << 20, chunk_bytes=65536, device=torch.device("cuda", 2))
    with pytest.raises(ValueError, match="multiple of 16"):
        prefetch_ring.prefetch_once(FakeCudaTensor(), 1, chunk_bytes=100)
    with pytest.raises(ValueError, match="does not match"):
        prefetch_ring.prefetch_once(FakeCudaTensor(), 1, device=0)
    prefetch_ring.disable(2)
    prefetch_ring.disable(2, sync=True)
    prefetch_ring.retire(torch.device("cuda", 2))
    prefetch_ring.retire(2, sync=False)
    assert prefetch_ring.counters(2, sync=True) == (1024, 512, 0)
    assert prefetch_ring.stats(torch.device("cuda", 2), sync=False) == {
        "total": 1024,
        "consumed": 512,
        "stalled": 0,
        "generation": 7,
        "launches": 3,
        "enabled": 1,
        "count": 2,
        "oneshot_launches": 5,
    }
    assert synced == [2]
    assert calls == [
        ("available", 2),
        ("configure", 0, LOOKAHEAD, 4096, 32768, 3, 2, 0x1002),
        ("start", 2, 0x1002),
        ("once", 4, 1 << 20, 65536, 2, 0x1002),
        ("disable", 2, 0x1002, False),
        ("disable", 2, 0x1002, True),
        ("retire", 2, 0x1002, True),
        ("retire", 2, 0x1002, False),
        ("counters", 2),
        ("stats", 2),
    ]


def test_w4a8_pdl_env_gate_default_on(monkeypatch):
    if not cuda_backend._EXT_AVAILABLE or not hasattr(cuda_backend._C, "w4a8_pdl_enabled"):
        pytest.skip("CUDA extension not built")
    # Enabled by default on sm_90+; COMFY_KITCHEN_W4A8_PDL=0 disables for A/B testing.
    monkeypatch.delenv("COMFY_KITCHEN_W4A8_PDL", raising=False)
    assert cuda_backend._C.w4a8_pdl_enabled() is True
    for falsy in ("0", "false", "FALSE", "no", "NO", "off", "OFF"):
        monkeypatch.setenv("COMFY_KITCHEN_W4A8_PDL", falsy)
        assert cuda_backend._C.w4a8_pdl_enabled() is False
    for truthy_or_malformed in ("1", "true", "TRUE", "yes", "on", "0garbage", "1garbage", "10"):
        monkeypatch.setenv("COMFY_KITCHEN_W4A8_PDL", truthy_or_malformed)
        assert cuda_backend._C.w4a8_pdl_enabled() is True


def test_sm89_env_gate_and_tuning_defaults(monkeypatch):
    if not cuda_backend._EXT_AVAILABLE or not hasattr(cuda_backend._C, "prefetch_ring_sm89_enabled"):
        pytest.skip("CUDA extension not built")
    monkeypatch.delenv("COMFY_KITCHEN_PREFETCH_RING_SM89", raising=False)
    monkeypatch.delenv("COMFY_KITCHEN_PREFETCH_RING_SM89_CTAS", raising=False)
    monkeypatch.delenv("COMFY_KITCHEN_PREFETCH_RING_PACE_FRAC", raising=False)
    # Enabled by default on sm_89; COMFY_KITCHEN_PREFETCH_RING_SM89=0 disables for A/B testing.
    assert cuda_backend._C.prefetch_ring_sm89_enabled() is True
    assert cuda_backend._C.prefetch_ring_sm89_ctas() == 6
    assert cuda_backend._C.prefetch_ring_pace_fraction(True) == pytest.approx(0.85)
    assert cuda_backend._C.prefetch_ring_pace_fraction(False) == pytest.approx(0.90)

    for falsy in ("0", "false", "FALSE", "no", "NO", "off", "OFF"):
        monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_SM89", falsy)
        assert cuda_backend._C.prefetch_ring_sm89_enabled() is False
    for truthy_or_malformed in ("1", "true", "TRUE", "yes", "on", "0garbage", "1garbage", "10"):
        monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_SM89", truthy_or_malformed)
        assert cuda_backend._C.prefetch_ring_sm89_enabled() is True

    monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_SM89_CTAS", "8")
    assert cuda_backend._C.prefetch_ring_sm89_ctas() == 8
    monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_SM89_CTAS", "99")
    assert cuda_backend._C.prefetch_ring_sm89_ctas() == 12
    monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_SM89_CTAS", "0")
    assert cuda_backend._C.prefetch_ring_sm89_ctas() == 1

    monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_PACE_FRAC", "0.75")
    assert cuda_backend._C.prefetch_ring_pace_fraction(True) == pytest.approx(0.75)
    monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_PACE_FRAC", "0.0")
    assert cuda_backend._C.prefetch_ring_pace_fraction(True) == pytest.approx(0.0)
    # Tiny positive fractions clamp to 0.05 so pace_ns can never overflow.
    for tiny in ("1e-12", "1e-6", "0.001", "0.049"):
        monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_PACE_FRAC", tiny)
        assert cuda_backend._C.prefetch_ring_pace_fraction(True) == pytest.approx(0.05)
    for bad in ("invalid", "-0.1", "1.5", "nan", "inf", "0.5garbage"):
        monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_PACE_FRAC", bad)
        assert cuda_backend._C.prefetch_ring_pace_fraction(True) == pytest.approx(0.85)


def test_per_split_kv_partition_formula_exact_across_edge_cases():
    # Verify the exact flash_decode_credit_kv<Traits, Split> per-split row partition
    # (matching compute_decode) across head_dim=64/128/256, non-multiple capacities,
    # partial tail blocks, zero length, wrapped ring kv_lengths > cap, and trailing idle splits.
    block_n_by_d = {64: 256, 128: 128, 256: 64}
    for d, k_block_n in block_n_by_d.items():
        row_bytes = d * 2 * 2  # K + V, bf16
        for cap in (64, 137, 512, 4096, 8192, 16384):
            for num_splits in (1, 2, 4, 8, 16):
                n_blocks_per_split = ((cap + k_block_n - 1) // k_block_n + num_splits - 1) // num_splits
                for kv_len in sorted({0, 1, min(cap, k_block_n - 1), min(cap, k_block_n), min(cap, k_block_n + 1), min(cap, 2700), cap, cap + 1, cap * 3 + 17}):
                    seqlen_k = max(0, min(kv_len, cap))
                    per_split = []
                    for s in range(num_splits):
                        row_begin = s * n_blocks_per_split * k_block_n
                        row_end = min(seqlen_k, (s + 1) * n_blocks_per_split * k_block_n)
                        per_split.append(max(0, row_end - row_begin) * row_bytes)
                    assert sum(per_split) == seqlen_k * row_bytes
                    # Non-zero seqlen_k split across >1 active split must NOT credit everything from split 0.
                    if seqlen_k > n_blocks_per_split * k_block_n and num_splits > 1:
                        assert per_split[0] < seqlen_k * row_bytes
                        assert any(b > 0 for b in per_split[1:])
                    # Trailing splits past seqlen_k must credit strictly 0.
                    for s, b in enumerate(per_split):
                        if s * n_blocks_per_split * k_block_n >= seqlen_k:
                            assert b == 0


def test_w4a8_packed_linear_device_guard_precedes_capture_lut_check(monkeypatch):
    # torch.cuda.device(x.device) must wrap is_current_stream_capturing() so LUT
    # capture-invalidation checks the operand device, not a different current CUDA device.
    events = []

    class FakeDevCtx:
        def __init__(self, dev):
            self.dev = dev

        def __enter__(self):
            events.append(("enter", self.dev))

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", self.dev))

    fake_dev = SimpleNamespace(type="cuda", index=1)

    class FakeTensor:
        def __init__(self, shape, dtype=torch.bfloat16, numel=None):
            self.shape = shape
            self.dtype = dtype
            self._numel = numel if numel is not None else int(torch.tensor(shape).prod().item())
            self.device = fake_dev

        def dim(self):
            return len(self.shape)

        def numel(self):
            return self._numel

        def reshape(self, *s):
            return self

        def contiguous(self):
            return self

        def to(self, **kwargs):
            return self

    def fake_capturing():
        events.append(("capturing",))
        return True

    def fake_mma(*args, **kwargs):
        events.append(("mma", args[-2], args[-1]))

    monkeypatch.setattr(torch.cuda, "device", FakeDevCtx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_capturing)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: SimpleNamespace(cuda_stream=0x42))
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: FakeTensor(a if len(a) > 1 else (a[0],)))
    monkeypatch.setattr(cuda_backend, "_cuda_device_capability", lambda idx: (9, 0))
    monkeypatch.setattr(cuda_backend, "_w4a8_cluster_quantizer_ok", lambda k, act, dev: True)
    monkeypatch.setattr(cuda_backend, "_w4a8_mma_linear", fake_mma)

    n, k = 16, 256
    x = FakeTensor((1, k), dtype=torch.bfloat16)
    qdata = FakeTensor((n * k * 9 // 16,), dtype=torch.int8)
    s_rel = FakeTensor((0,), dtype=torch.float8_e4m3fn, numel=0)
    s_channel = FakeTensor((n,), dtype=torch.float32)
    codebook = FakeTensor((16,), dtype=torch.float32)
    decode_lut = FakeTensor((256, 16), dtype=torch.int8)

    cuda_backend.w4a8_packed_linear(x, qdata, s_rel, s_channel, codebook=codebook, decode_lut=decode_lut)
    assert events[0] == ("enter", fake_dev)
    assert events[1] == ("capturing",)
    assert events[2][0] == "mma"
    # decode_lut must be cleared to None and stream_codebook passed when capturing on x.device
    assert events[2][1] is None and events[2][2] is codebook
    assert events[3] == ("exit", fake_dev)


# ---------------------------------------------------------------------------
# Live CUDA (sm_89+) ring issuer, lifecycle & consumer credit tests
# ---------------------------------------------------------------------------


def _run_step(regions, credits, consume, *, expect_credit=None):
    """Configure a ring over `regions` ((base, bytes) or (base, bytes, flags)), start one step, run
    `consume` and check the counters.

    The regions total less than LOOKAHEAD, so the issuers request everything up front and then
    wait for credit; without any they give up (100 ms) and count as stalled (all but the CTAs
    whose stride already carried them past the wrap-around end). Self-crediting regions are
    credited by the issuer itself, exactly once although its walk wraps past them again.
    """
    consume()   # first launches load modules, which would exceed the issuers' give-up time
    regions = [r if len(r) == 3 else (*r, 0) for r in regions]
    descriptors = torch.tensor(regions, dtype=torch.uint64, device="cuda")
    prefetch_ring.configure(descriptors, len(regions), LOOKAHEAD, credits=credits)
    prefetch_ring.start(descriptors.device)
    consume()
    torch.cuda.synchronize()   # the issuers run on a side stream
    total, consumed, stalled = prefetch_ring.counters(descriptors.device)
    prefetch_ring.retire(descriptors.device)
    assert total == sum(bytes_ for _, bytes_, _ in regions)
    credit_active = bool(credits) if expect_credit is None else bool(expect_credit)
    expected = sum(bytes_ for _, bytes_, flags in regions if flags & prefetch_ring.SELF_CREDIT or credit_active)
    assert consumed == expected
    assert (stalled == 0) == (expected == total)


def _self_credit(tensor):
    return (tensor.data_ptr(), tensor.numel() * tensor.element_size(), prefetch_ring.SELF_CREDIT)


@requires_ring
def test_self_credit_regions_need_no_consumer():
    # nothing reads these: the issuer credits them as it passes and the step completes
    tensors = [torch.empty(n, device="cuda", dtype=torch.uint8) for n in (16, 8192, 65536, 48, 256)]
    _run_step([_self_credit(t) for t in tensors], 0, lambda: None)


@requires_ring
@pytest.mark.parametrize("capacity", [0, 4])
def test_empty_ring_count_zero_short_circuits(capacity):
    # count=0 must never dereference invalid descriptors or hang in advance().
    descriptors = torch.zeros((capacity, 3), dtype=torch.uint64, device="cuda")
    prefetch_ring.configure(descriptors, 0, LOOKAHEAD)
    gen_after_cfg = prefetch_ring.stats(descriptors.device)["generation"]
    t0 = time.monotonic()
    prefetch_ring.start(descriptors.device)
    st = prefetch_ring.stats(descriptors.device)
    elapsed = time.monotonic() - t0
    prefetch_ring.retire(descriptors.device)
    assert elapsed < 0.05
    assert st["total"] == 0
    assert st["consumed"] == 0
    assert st["stalled"] == 0
    assert st["enabled"] == 0
    assert st["count"] == 0
    assert st["launches"] == 0
    assert st["generation"] > gen_after_cfg


@requires_ring
def test_all_zero_byte_regions_short_circuits():
    # count > 0 with all-zero region byte counts must short-circuit before pos.load()/advance().
    buf = torch.empty(4096, device="cuda", dtype=torch.uint8)
    descriptors = torch.tensor(
        [(buf.data_ptr(), 0, prefetch_ring.SELF_CREDIT), (buf.data_ptr(), 0, 0), (0, 0, 0)],
        dtype=torch.uint64,
        device="cuda",
    )
    prefetch_ring.configure(descriptors, 3, LOOKAHEAD)
    t0 = time.monotonic()
    prefetch_ring.start(descriptors.device)
    st = prefetch_ring.stats(descriptors.device)
    elapsed = time.monotonic() - t0
    prefetch_ring.retire(descriptors.device)
    assert elapsed < 0.05
    assert (st["total"], st["consumed"], st["stalled"], st["enabled"]) == (0, 0, 0, 0)
    assert st["launches"] == 0


@requires_ring
def test_mixed_zero_and_nonzero_regions():
    # Zero-byte regions mixed before/between/after live regions must not stall or issue 0-byte bulk prefetches.
    a = torch.empty(32768, device="cuda", dtype=torch.uint8)
    b = torch.empty(65536, device="cuda", dtype=torch.uint8)
    regions = [
        (0, 0, prefetch_ring.SELF_CREDIT),
        _self_credit(a),
        (a.data_ptr(), 0, 0),
        _self_credit(b),
        (0, 0, 0),
    ]
    _run_step(regions, 0, lambda: None)


@requires_ring
def test_issuer_exits_when_the_next_step_resets():
    # step 1's issuer credits `scale` and then waits for credit on `unread` that never comes;
    # step 2 (with `unread` shrunk to nothing) resets the count underneath it. The stale issuer
    # must see the generation advance and exit, not stall for 100 ms.
    scale = torch.empty(65536, device="cuda", dtype=torch.uint8)
    unread = torch.empty(1 << 19, device="cuda", dtype=torch.uint8)
    descriptors = torch.tensor([_self_credit(scale), (unread.data_ptr(), unread.numel(), 0)], dtype=torch.uint64, device="cuda")
    prefetch_ring.configure(descriptors, 2, LOOKAHEAD)
    prefetch_ring.start(descriptors.device)
    time.sleep(0.02)
    descriptors[1, 1] = 0
    prefetch_ring.start(descriptors.device)
    total, consumed, stalled = prefetch_ring.counters(descriptors.device)
    prefetch_ring.retire(descriptors.device)
    assert (total, consumed, stalled) == (scale.numel(), scale.numel(), 0)


@requires_ring
def test_lifecycle_rejects_cuda_graph_capture_and_eager_multi_replay():
    # Lifecycle calls must reject CUDA graph capture cleanly without corrupting host state,
    # while eager start() outside graph replay advances generation cleanly across repeated replays.
    buf = torch.empty(65536, device="cuda", dtype=torch.uint8)
    descriptors = torch.tensor([_self_credit(buf)], dtype=torch.uint64, device="cuda")
    prefetch_ring.configure(descriptors, 1, LOOKAHEAD)
    capture_stream = torch.cuda.Stream()
    for op in (
        lambda: prefetch_ring.configure(descriptors, 1, LOOKAHEAD),
        lambda: prefetch_ring.start(descriptors.device),
        lambda: prefetch_ring.disable(descriptors.device),
        lambda: prefetch_ring.retire(descriptors.device),
    ):
        g = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="eager-only"), torch.cuda.graph(g, stream=capture_stream):
            op()
        torch.cuda.synchronize()

    # Eager start() + captured consumer replay across 10 consecutive replays.
    x = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = x + 1.0
    prev_gen = prefetch_ring.stats(descriptors.device)["generation"]
    for _ in range(10):
        prefetch_ring.start(descriptors.device)
        g.replay()
        st = prefetch_ring.stats(descriptors.device)
        assert st["total"] == buf.numel()
        assert st["consumed"] == buf.numel()
        assert st["stalled"] == 0
        assert st["generation"] > prev_gen
        prev_gen = st["generation"]
    assert y.shape == x.shape
    prefetch_ring.retire(descriptors.device)


@requires_ring
def test_unstaged_zero_mutation_exits_bounded():
    # >2,037 descriptors bypasses shared-memory staging. Even under adversarial mutation
    # zeroing the last positive entry while the issuer runs, RingCursor's bounded zero_streak
    # and generation check must let retire() finish promptly without hanging.
    unread = torch.empty(1 << 20, device="cuda", dtype=torch.uint8)
    descriptors = torch.zeros((2048, 3), dtype=torch.uint64, device="cuda")
    descriptors[0, 0] = unread.data_ptr()
    descriptors[0, 1] = unread.numel()
    prefetch_ring.configure(descriptors, 2048, LOOKAHEAD)
    prefetch_ring.start(descriptors.device)
    descriptors[0, 1] = 0
    t0 = time.monotonic()
    prefetch_ring.retire(descriptors.device, sync=True)
    elapsed = time.monotonic() - t0
    st = prefetch_ring.stats(descriptors.device, sync=False)
    assert elapsed < 0.05
    assert st["enabled"] == 0
    assert st["stalled"] == 0


@requires_ring
def test_cross_stream_async_retire_preserves_completion_dependency():
    # Start on stream A, async retire on stream B, reconfigure + start on stream C.
    # Async retire on B must not drop the completion dependency for stream C, and retire(sync=True)
    # after a configure-only step must drain pending configure work cleanly.
    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()
    stream_c = torch.cuda.Stream()
    unread = torch.empty(1 << 20, device="cuda", dtype=torch.uint8)
    live = torch.empty(65536, device="cuda", dtype=torch.uint8)
    d1 = torch.tensor([(unread.data_ptr(), unread.numel(), 0)], dtype=torch.uint64, device="cuda")
    d2 = torch.tensor([_self_credit(live)], dtype=torch.uint64, device="cuda")

    with torch.cuda.stream(stream_a):
        prefetch_ring.configure(d1, 1, LOOKAHEAD)
        prefetch_ring.start(d1.device)
    with torch.cuda.stream(stream_b):
        prefetch_ring.retire(d1.device, sync=False)
    with torch.cuda.stream(stream_c):
        prefetch_ring.configure(d2, 1, LOOKAHEAD)
        prefetch_ring.start(d2.device)
    stream_c.synchronize()
    st = prefetch_ring.stats(d2.device)
    assert (st["total"], st["consumed"], st["stalled"]) == (live.numel(), live.numel(), 0)

    # Configure without start, then host-retire must drain pending configure safely.
    with torch.cuda.stream(stream_a):
        prefetch_ring.configure(d1, 1, LOOKAHEAD)
    prefetch_ring.retire(d1.device, sync=True)
    assert prefetch_ring.stats(d1.device, sync=False)["enabled"] == 0

    # Delayed caller-stream disable(sync=False) on stream B followed by start on stream C
    # must NOT disable stream C's newer step.
    with torch.cuda.stream(stream_a):
        prefetch_ring.configure(d2, 1, LOOKAHEAD)
        prefetch_ring.start(d2.device)
    with torch.cuda.stream(stream_b):
        prefetch_ring.disable(d2.device, sync=False)
    with torch.cuda.stream(stream_c):
        prefetch_ring.start(d2.device)
    stream_c.synchronize()
    st = prefetch_ring.stats(d2.device)
    assert (st["total"], st["consumed"], st["stalled"]) == (live.numel(), live.numel(), 0)
    prefetch_ring.retire(d2.device, sync=True)


@requires_ring
def test_rapid_reset_generation_prevents_stale_self_credit():
    # Rapid back-to-back resets where step 2 has a larger self-credited footprint than
    # step 1's partial consumed count (which defeated the old `now >= consumed` heuristic).
    small = torch.empty(32768, device="cuda", dtype=torch.uint8)
    unread = torch.empty(1 << 19, device="cuda", dtype=torch.uint8)
    big = torch.empty(262144, device="cuda", dtype=torch.uint8)
    d1 = torch.tensor([_self_credit(small), (unread.data_ptr(), unread.numel(), 0)], dtype=torch.uint64, device="cuda")
    d2 = torch.tensor([_self_credit(big)], dtype=torch.uint64, device="cuda")

    prefetch_ring.configure(d1, 2, LOOKAHEAD)
    gen0 = prefetch_ring.stats(d1.device)["generation"]
    for _ in range(5):
        prefetch_ring.start(d1.device)
        # Immediately reconfigure and start step 2 without sleeping: step 1 issuer is retired
        # by generation bump before descriptor replacement and cannot self-credit step 2.
        prefetch_ring.configure(d2, 1, LOOKAHEAD)
        prefetch_ring.start(d2.device)
        st = prefetch_ring.stats(d2.device)
        assert st["total"] == big.numel()
        assert st["consumed"] == big.numel()
        assert st["stalled"] == 0
        assert st["generation"] > gen0
        gen0 = st["generation"]
        prefetch_ring.configure(d1, 2, LOOKAHEAD)
    prefetch_ring.retire(d1.device)


@requires_ring
def test_retire_drains_inflight_issuer_before_host_reclamation():
    # retire(sync=True) must stop and host-join an in-flight waiting issuer promptly
    # (well below the 100 ms watchdog), even if disable(sync=False) was called just before.
    unread = torch.empty(1 << 20, device="cuda", dtype=torch.uint8)
    descriptors = torch.tensor([(unread.data_ptr(), unread.numel(), 0)], dtype=torch.uint64, device="cuda")
    prefetch_ring.configure(descriptors, 1, LOOKAHEAD)
    prefetch_ring.start(descriptors.device)
    time.sleep(0.01)

    t0 = time.monotonic()
    prefetch_ring.disable(descriptors.device, sync=False)
    prefetch_ring.retire(descriptors.device, sync=True)
    elapsed = time.monotonic() - t0

    st = prefetch_ring.stats(descriptors.device, sync=False)
    assert elapsed < 0.05
    assert st["enabled"] == 0
    assert st["stalled"] == 0
    # Overwriting descriptors immediately after retire(sync=True) is race-free.
    descriptors.zero_()


@requires_ring
def test_device_guard_lifecycle_preserves_current_device():
    # Explicit device forms (int, torch.device, None) operate consistently and leave
    # the active CUDA device unchanged.
    dev_idx = torch.cuda.current_device()
    buf = torch.empty(65536, device=f"cuda:{dev_idx}", dtype=torch.uint8)
    descriptors = torch.tensor([_self_credit(buf)], dtype=torch.uint64, device=buf.device)
    for dev_arg in (None, dev_idx, torch.device("cuda", dev_idx)):
        assert prefetch_ring.is_available(dev_arg) is True
        prefetch_ring.configure(descriptors, 1, LOOKAHEAD)
        prefetch_ring.start(dev_arg)
        total, consumed, stalled = prefetch_ring.counters(dev_arg)
        prefetch_ring.retire(dev_arg)
        assert (total, consumed, stalled) == (buf.numel(), buf.numel(), 0)
        assert torch.cuda.current_device() == dev_idx


@requires_ring
@pytest.mark.skipif(not ck.flash_attention_decode_gqa_is_available(), reason="requires the GQA decode kernel")
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("query_length", [1, 4])
@pytest.mark.parametrize("credits", [prefetch_ring.CREDIT_KV, 0])
def test_flash_decode_gqa_credits_live_kv_rows(head_dim, query_length, credits):
    # one credit per (batch, kv head) of the K and V rows up to kv_lengths, regardless of the
    # group-head packing (query_length 1) or split count; nothing without the KV credit bit
    torch.manual_seed(0)
    batch, kv_heads, heads, capacity = 2, 2, 8, 512
    q = torch.randn(batch, heads, query_length, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, kv_heads, capacity, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    lengths = [100, 300]
    kv_lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    row_bytes = head_dim * k.element_size()
    regions = [(t[b, h].data_ptr(), lengths[b] * row_bytes) for t in (k, v) for b in range(batch) for h in range(kv_heads)]
    scale, bias = torch.empty(256, device="cuda", dtype=torch.bfloat16), torch.empty(2048, device="cuda", dtype=torch.bfloat16)
    regions = [_self_credit(scale), *regions, _self_credit(bias)]   # norm scale ahead, bias after: issuer-credited either side
    _run_step(regions, credits, lambda: ck.flash_attention_decode_gqa(q, k, v, kv_lengths))


@requires_ring
@pytest.mark.skipif(not ck.flash_attention_decode_gqa_is_available(), reason="requires the GQA decode kernel")
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("lengths", [[512, 2700], [0, 65]])
def test_flash_decode_gqa_per_split_kv_credits_exact_with_trailing_idle_splits(head_dim, lengths):
    # Large capacity triggers num_splits > 1 with active full splits, a partial split,
    # zero-length batch entries, and trailing idle splits (row_begin >= seqused_k). Sum across
    # all splits must equal exact live K+V bytes with zero over-credit and zero stalls.
    torch.manual_seed(0)
    batch, kv_heads, heads, capacity = 2, 2, 16, 4096
    q = torch.randn(batch, heads, 16, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, kv_heads, capacity, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    kv_lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    row_bytes = head_dim * k.element_size()
    regions = [(t[b, h].data_ptr(), lengths[b] * row_bytes) for t in (k, v) for b in range(batch) for h in range(kv_heads)]
    _run_step(regions, prefetch_ring.CREDIT_KV, lambda: ck.flash_attention_decode_gqa(q, k, v, kv_lengths))


@requires_ring
@pytest.mark.parametrize("bits", [3, 4, 5, 6])
def test_w4a8_packed_mma_m16_credits_exact_weight_bytes(bits):
    # Verify M=16 (TOKEN_TILES=2) streamed W4A8/W6A8 MMA unconditionally credits
    # exact packed weight bytes (even with credits=0, since weight credits are always active).
    from comfy_kitchen.backends.eager import w4a8_int8 as eager_w4a8

    torch.manual_seed(0)
    n, k = 1024, 2048
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    qdata, s_rel, s_channel, _, cb = eager_w4a8.quantize_w4a8_int8_weight(w, bits=bits)
    packed = torch.cat((qdata.flatten(), s_rel.view(torch.int8).flatten()))
    cuda_backend.pack_w4a8_mma_weight_(packed, s_rel)
    empty = torch.empty(0, device="cuda", dtype=torch.float8_e4m3fn)
    x = torch.randn(16, k, device="cuda", dtype=torch.bfloat16)
    _run_step(
        [(packed.data_ptr(), packed.numel() * packed.element_size())],
        0,
        lambda: ck.w4a8_int8_linear(x, packed, empty, s_channel, codebook=cb, mma_packed=True),
        expect_credit=True,
    )


@requires_ring
def test_disable_isolates_subsequent_w4a8_consumer_credits():
    # Stream-ordered disable(sync=False) (prefetch_ring_end) must prevent trailing W4A8
    # consumers (lm_head / DFlash drafter) from incrementing ring->consumed.
    from comfy_kitchen.backends.eager import w4a8_int8 as eager_w4a8

    torch.manual_seed(0)
    n, k = 1024, 2048
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    qdata, s_rel, s_channel, _, cb = eager_w4a8.quantize_w4a8_int8_weight(w, bits=4)
    packed = torch.cat((qdata.flatten(), s_rel.view(torch.int8).flatten()))
    cuda_backend.pack_w4a8_mma_weight_(packed, s_rel)
    empty = torch.empty(0, device="cuda", dtype=torch.float8_e4m3fn)
    x = torch.randn(16, k, device="cuda", dtype=torch.bfloat16)
    # Warm up module loading
    ck.w4a8_int8_linear(x, packed, empty, s_channel, codebook=cb, mma_packed=True)
    torch.cuda.synchronize()

    nbytes = packed.numel() * packed.element_size()
    descriptors = torch.tensor([(packed.data_ptr(), nbytes, 0)], dtype=torch.uint64, device="cuda")
    prefetch_ring.configure(descriptors, 1, LOOKAHEAD, credits=0)
    prefetch_ring.start(descriptors.device)
    ck.w4a8_int8_linear(x, packed, empty, s_channel, codebook=cb, mma_packed=True)
    prefetch_ring.disable(descriptors.device, sync=False)
    # Trailing consumer after disable() must NOT add to ring->consumed.
    ck.w4a8_int8_linear(x, packed, empty, s_channel, codebook=cb, mma_packed=True)
    total, consumed, stalled = prefetch_ring.counters(descriptors.device, sync=True)
    prefetch_ring.retire(descriptors.device)
    assert (total, consumed, stalled) == (nbytes, nbytes, 0)


@requires_ring
def test_unaligned_region_and_bad_chunk_handled_safely():
    # Defensive 16B alignment guard: unaligned base/size never raises CUDA_ERROR_MISALIGNED_ADDRESS,
    # and invalid chunk_bytes (% 16 != 0 or 0) is rejected cleanly by configure().
    buf = torch.empty(4096, device="cuda", dtype=torch.uint8)
    descriptors = torch.tensor(
        [(buf.data_ptr() + 1, 100, prefetch_ring.SELF_CREDIT), (buf.data_ptr() + 128, 7, prefetch_ring.SELF_CREDIT)],
        dtype=torch.uint64,
        device="cuda",
    )
    with pytest.raises(ValueError, match="multiple of 16"):
        prefetch_ring.configure(descriptors, 2, LOOKAHEAD, chunk_bytes=100)
    _run_step(
        [(buf.data_ptr() + 1, 100, prefetch_ring.SELF_CREDIT), (buf.data_ptr() + 128, 7, prefetch_ring.SELF_CREDIT)],
        0,
        lambda: None,
    )


@requires_cuda_backend
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires physical sm_89 (RTX 4090)",
)
def test_sm89_default_on_and_env_disable_issuer(monkeypatch):
    # sm_89 ring is ON by default and disables cleanly when COMFY_KITCHEN_PREFETCH_RING_SM89=0.
    monkeypatch.delenv("COMFY_KITCHEN_PREFETCH_RING_SM89", raising=False)
    assert prefetch_ring.is_available() is True
    monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_SM89_CTAS", "6")
    monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_PACE_FRAC", "0.85")

    tensors = [torch.empty(n, device="cuda", dtype=torch.uint8) for n in (16, 8192, 65536, 131072)]
    _run_step([_self_credit(t) for t in tensors], 0, lambda: None)

    monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_SM89", "0")
    assert prefetch_ring.is_available() is False
    monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_SM89", "1")
    assert prefetch_ring.is_available() is True


@requires_ring
def test_prefetch_once_finite_max_bytes_retire_and_capture_rejection():
    # Finite event-ordered prefetch_once works without consumer credits, respects
    # max_bytes, handles empty/zero/unaligned regions, drains cleanly on retire(), and rejects capture.
    a = torch.empty(262144, device="cuda", dtype=torch.uint8)
    b = torch.empty(524288, device="cuda", dtype=torch.uint8)
    regions = torch.tensor(
        [
            (0, 0, 0),
            (a.data_ptr() + 1, 100, 0),
            (a.data_ptr(), a.numel(), 0),
            (b.data_ptr(), b.numel(), 0),
        ],
        dtype=torch.uint64,
        device="cuda",
    )
    st0 = prefetch_ring.stats(regions.device)

    # Empty count=0 and all-zero regions exit cleanly without incrementing oneshot_launches.
    prefetch_ring.prefetch_once(regions, 0)
    zero_desc = torch.tensor([(a.data_ptr(), 0, 0), (0, 0, 0)], dtype=torch.uint64, device="cuda")
    prefetch_ring.prefetch_once(zero_desc, 2)
    st_empty = prefetch_ring.stats(regions.device)
    assert st_empty["oneshot_launches"] == st0["oneshot_launches"]

    # Finite prefetch_once with max_bytes cap completes promptly with zero stalls and no spin-wait.
    t0 = time.monotonic()
    prefetch_ring.prefetch_once(regions, 4, max_bytes=300000, chunk_bytes=65536)
    prefetch_ring.retire(regions.device, sync=True)
    elapsed = time.monotonic() - t0
    st1 = prefetch_ring.stats(regions.device, sync=False)
    assert elapsed < 0.05
    assert st1["oneshot_launches"] == st0["oneshot_launches"] + 1
    assert st1["stalled"] == 0
    assert st1["enabled"] == 0

    # Full-span prefetch_once (max_bytes=0) works cleanly after disable(sync=False) (MoE Phase A -> C).
    prefetch_ring.disable(regions.device, sync=False)
    prefetch_ring.prefetch_once(regions, 4, max_bytes=0, chunk_bytes=96 * 1024)
    prefetch_ring.retire(regions.device, sync=True)
    st2 = prefetch_ring.stats(regions.device, sync=False)
    assert st2["oneshot_launches"] == st1["oneshot_launches"] + 1
    assert st2["stalled"] == 0

    # Eager-only: rejects CUDA graph capture cleanly.
    capture_stream = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="eager-only"), torch.cuda.graph(g, stream=capture_stream):
        prefetch_ring.prefetch_once(regions, 4, max_bytes=65536)
    torch.cuda.synchronize()
    prefetch_ring.retire(regions.device, sync=True)


@requires_ring
def test_prefetch_once_retire_cancels_under_slow_pacing(monkeypatch):
    # Under slow DRAM-BW pacing (0.05 fraction, 32 MiB span -> long paced duration),
    # retire(sync=True) must cancel the in-flight oneshot promptly via generation check.
    monkeypatch.setenv("COMFY_KITCHEN_PREFETCH_RING_PACE_FRAC", "0.05")
    big = torch.empty(32 << 20, device="cuda", dtype=torch.uint8)
    regions = torch.tensor([(big.data_ptr(), big.numel(), 0)], dtype=torch.uint64, device="cuda")
    prefetch_ring.prefetch_once(regions, 1, max_bytes=0, chunk_bytes=16384)
    t0 = time.monotonic()
    prefetch_ring.retire(regions.device, sync=True)
    elapsed = time.monotonic() - t0
    st = prefetch_ring.stats(regions.device, sync=False)
    assert elapsed < 0.05
    assert st["stalled"] == 0
    assert st["enabled"] == 0
    # Safe to reclaim/overwrite descriptors immediately after retire(sync=True).
    regions.zero_()


@requires_cuda_backend
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize("m", [1, 8, 16])
@pytest.mark.parametrize("mma_packed", [False, True])
def test_convrot_groupsize64_k640_w4a8_w6a8_cuda_parity(bits, m, mma_packed):
    # Down-projection shapes like K=640 (640 % 256 != 0) use convrot_groupsize=64.
    # Verify native CUDA path matches eager reference across GEMV (M=1,8), chunked GEMM (M=16),
    # and MMA-packed (M=1,8,16) for both W4A8 and W6A8 without falling back to eager.
    from comfy_kitchen.backends.eager import w4a8_int8 as eager_w4a8

    torch.manual_seed(bits * 100 + m)
    n, k = 256, 640
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    qdata, s_rel, s_channel, _, cb = eager_w4a8.quantize_w4a8_int8_weight(
        w, group_size=16, convrot_groupsize=64, bits=bits,
    )
    ref = eager_w4a8.w4a8_int8_linear(
        x, qdata, s_rel, s_channel, codebook=cb, group_size=16, convrot_groupsize=64,
    )
    if mma_packed:
        packed = torch.cat((qdata.flatten(), s_rel.view(torch.int8).flatten()))
        cuda_backend.pack_w4a8_mma_weight_(packed, s_rel)
        empty = torch.empty(0, device="cuda", dtype=torch.float8_e4m3fn)
        out = cuda_backend.w4a8_packed_linear(
            x, packed, empty, s_channel, codebook=cb, group_size=16, convrot_groupsize=64,
        )
    else:
        out = cuda_backend.w4a8_int8_linear(
            x, qdata, s_rel, s_channel, codebook=cb, group_size=16, convrot_groupsize=64,
        )
    assert out.shape == ref.shape and out.dtype == ref.dtype
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert cos > 0.999, f"convrot64 parity cos={cos:.6f} (bits={bits}, m={m}, mma_packed={mma_packed})"
    max_diff = (out.float() - ref.float()).abs().max().item()
    assert max_diff < 0.08, f"convrot64 parity max_diff={max_diff:.5f}"


def test_convrot_groupsize64_cuda_dispatch_does_not_fallback_to_eager(monkeypatch):
    # CPU unit test verifying w4a8_int8_linear accepts convrot_groupsize=64 natively
    # (no eager fallback at line 2663) while still rejecting unsupported group sizes.
    called = []
    monkeypatch.setattr(cuda_backend, "_cuda_device_is_turing", lambda dev: False)
    monkeypatch.setattr(cuda_backend, "eager_w4a8_int8_linear", lambda *a, **kw: called.append("eager") or "EAGER")

    class DummyTensor:
        dtype = torch.float8_e4m3fn
        shape = (1, 640)
        ndim = 2
        device = torch.device("cpu")

        def get_device(self):
            return 0

        def contiguous(self):
            return self

    # Unsupported convrot_groupsize=32 must still fall back to eager.
    assert cuda_backend.w4a8_int8_linear(
        DummyTensor(), DummyTensor(), DummyTensor(), DummyTensor(), convrot_groupsize=32,
    ) == "EAGER"
    assert called == ["eager"]

    # convrot_groupsize=64 must NOT hit eager_w4a8_int8_linear (proceeds into native validation).
    called.clear()
    monkeypatch.setattr(
        cuda_backend,
        "validate_w4a8_operands",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("REACHED_NATIVE_PATH")),
    )
    with pytest.raises(RuntimeError, match="REACHED_NATIVE_PATH"):
        cuda_backend.w4a8_int8_linear(
            DummyTensor(), DummyTensor(), DummyTensor(), DummyTensor(), convrot_groupsize=64,
        )
    assert called == []


@pytest.mark.parametrize("convrot_groupsize", [32, 128])
def test_try_relayout_w4a8_rejects_unsupported_convrot_groupsize_without_writes(convrot_groupsize):
    from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor

    n, k = 16, 256
    qbytes = n * k * 4 // 8
    buf = torch.full((qbytes + 4096,), 73, dtype=torch.uint8)
    span = buf[64:-64]
    qdata = span[:qbytes].view(torch.int8).view(n, k * 4 // 8)
    s_rel = torch.ones((n, k // 16), dtype=torch.float8_e4m3fn)
    s_channel = torch.ones((n,), dtype=torch.float32)
    codebook = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
    params = AsymW4A8Int8Layout.Params(
        scale=s_rel,
        s_channel=s_channel,
        codebook=codebook,
        orig_dtype=torch.bfloat16,
        orig_shape=(n, k),
        group_size=16,
        convrot_groupsize=convrot_groupsize,
    )
    weight = QuantizedTensor(qdata, "AsymW4A8Int8Layout", params)
    before = buf.clone()
    assert ck.try_relayout_weights((weight,), span) is NotImplemented
    assert torch.equal(buf, before)


def test_try_relayout_w4a8_rejects_unaligned_start_without_writes():
    from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor

    n, k = 16, 256
    qbytes = n * k * 4 // 8
    buf = torch.full((qbytes + 4096,), 73, dtype=torch.uint8)
    # Pick a contiguous 1D slice whose start code pointer is not 16-byte aligned.
    misalign = (16 - (buf.data_ptr() % 16)) % 16 + 8
    span = buf[misalign:]
    qdata = span[:qbytes].view(torch.int8).view(n, k * 4 // 8)
    assert qdata.data_ptr() % 16 != 0
    s_rel = torch.ones((n, k // 16), dtype=torch.float8_e4m3fn)
    s_channel = torch.ones((n,), dtype=torch.float32)
    codebook = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
    params = AsymW4A8Int8Layout.Params(
        scale=s_rel,
        s_channel=s_channel,
        codebook=codebook,
        orig_dtype=torch.bfloat16,
        orig_shape=(n, k),
        group_size=16,
        convrot_groupsize=256,
    )
    weight = QuantizedTensor(qdata, "AsymW4A8Int8Layout", params)
    before = buf.clone()
    assert ck.try_relayout_weights((weight,), span) is NotImplemented
    assert torch.equal(buf, before)


@requires_ring
@pytest.mark.skipif(not ck.gated_delta_deferred_is_available(), reason="deferred DeltaNet decode kernels unavailable")
@pytest.mark.parametrize("credits", [prefetch_ring.CREDIT_DELTA, 0])
def test_gated_delta_deferred_credits_state(credits):
    torch.manual_seed(0)
    key_dim = HK * DK
    dtype = torch.bfloat16
    w = torch.randn(C, 1, KS, device="cuda", dtype=dtype) * 0.5
    b = torch.randn(C, device="cuda", dtype=dtype) * 0.1
    w_a = torch.randn(HV, HD, device="cuda", dtype=dtype) * 0.05
    w_b = torch.randn(HV, HD, device="cuda", dtype=dtype) * 0.05
    dt_bias = torch.randn(HV, device="cuda")
    g_decay = -torch.rand(HV, device="cuda") - 0.5
    norm_w = torch.rand(DV, device="cuda", dtype=dtype) + 0.5
    conv_state = torch.randn(B, C, KS - 1, device="cuda", dtype=dtype)
    state = torch.randn(B, HV, DK, DV, device="cuda") * 0.1
    qkv_buf, proj_buf, gates_buf, sumsq_buf = ck.gated_delta_deferred_buffers(B, C, HV, HK, dtype, torch.device("cuda"))
    slot_max = ck.gated_delta_slot_max
    ctl = torch.zeros((ck.gated_delta_ctl_ints,), dtype=torch.int32, device="cuda")
    ctl[2:2 + slot_max] = torch.arange(slot_max, device="cuda", dtype=torch.int32)
    ctl[2 + slot_max:2 + 2 * slot_max] = torch.arange(-1, slot_max - 1, device="cuda", dtype=torch.int32)
    ctl[2 + 2 * slot_max:2 + 3 * slot_max] = torch.arange(slot_max, device="cuda", dtype=torch.int32) | 32   # straight chain, every row commits
    proj = torch.randn(B, 1, C, device="cuda", dtype=dtype)
    x = torch.randn(B, 1, HD, device="cuda", dtype=dtype)
    z = torch.randn(B, 1, HV * DV, device="cuda", dtype=dtype)

    def consume():
        ck.deltanet_conv_step_deferred(proj, conv_state, w, b, proj_buf, qkv_buf, ctl)
        ck.gated_delta_decode_deferred(x, w_a, w_b, dt_bias, g_decay, state, key_dim, HK, DK ** -0.5,
                                       z, norm_w, 1e-6, qkv_buf, gates_buf, sumsq_buf, ctl)

    _run_step([(state.data_ptr(), state.numel() * state.element_size())], credits, consume)
