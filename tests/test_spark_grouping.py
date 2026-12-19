import pytest
import torch

from comfy_kitchen.backends import cuda


@pytest.mark.parametrize("active", [0, 1, 16])
def test_reference_metric(active):
    from samples.compare_spark_grouping import reference_basis

    x = torch.eye(32, dtype=torch.int8) * 127
    x[active:] = 0
    q = torch.cat([x, -x])[None]
    codes, scales, offset = reference_basis(q, q)
    w = codes * scales.unsqueeze(-1)
    torch.testing.assert_close(w.mT @ w, (q.float().mT @ q.float()) / (64 * 127**2))
    assert not offset.any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("rows", [2179, 192], ids=["recursive", "leaf_only"])
def test_native_leaf_permutation(rows):
    if torch.version.hip or torch.cuda.get_device_capability() < (7, 5) or not cuda._C:
        pytest.skip("native Sol leaf grouping requires CUDA sm_75 or newer")
    with torch.cuda.stream(torch.cuda.Stream()):
        if rows == 192:
            # Two blocks bypass recursive sorting. Only the leaf kernel can
            # separate the two alternating, antipodal clusters.
            q = torch.zeros(1, rows, 1, 128, device="cuda", dtype=torch.float16)
            q[:, 64::2, :, 0] = 1
            q[:, 65::2, :, 0] = -1
            k = q.clone()
        else:
            q, k = torch.randn(2, 1, rows, 4, 128, device="cuda", dtype=torch.float16)
        order = cuda.sol_key_order(q, k, start=64)
        expected = torch.arange(rows, device="cuda").expand_as(order)
        assert torch.equal(order.sort().values, expected)
        assert torch.equal(order[..., :64], expected[..., :64])
        if rows == 192:
            # |mean sign| is zero for a balanced block and one for a pure
            # block, independent of eigenvector sign and within-block ties.
            signs = k[0, order[0, 0, 64:].long(), 0, 0].view(2, 64)
            assert (signs.float().mean(dim=1).abs() > 0.95).all()


def test_retained_keys_are_compared_in_original_coordinates():
    from samples.compare_spark_grouping import retained

    order = torch.arange(129).roll(64).view(1, 1, -1)
    workspace = torch.zeros(32, dtype=torch.uint8)
    workspace[:18].view(torch.int16).copy_(torch.tensor([2, -1, -1, 0, 2, -1, 1, -1, -1]))
    workspace[20:].view(torch.int32).copy_(torch.tensor([1, 2, 1]))
    counts, mask = retained(workspace, {"NQ": 3, "NTB": 3, "cnt": 20, "idx": 0}, order,
                            torch.tensor([65, 0, 64]))
    assert counts.tolist() == [[1, 2, 1]]
    assert mask.sum(-1).tolist() == [[1, 65, 64]]
    assert mask[0, 0, 64] and mask[0, 1, 65:].all() and mask[0, 2, :64].all()


def test_feature_stages_are_distinct(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from samples.compare_spark_grouping import reference_basis

    labels = []

    @contextmanager
    def mark(label):
        labels.append(label)
        yield

    def basis(q8, k8, kmean):
        assert q8.dtype == k8.dtype == torch.int8
        assert not kmean.any()
        return reference_basis(q8, k8)

    monkeypatch.setattr(cuda, "_spark_profile_range", mark)
    monkeypatch.setattr(cuda, "_key_basis", basis)
    monkeypatch.setattr(cuda, "_wrap_for_dlpack", lambda x: x)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(cuda, "_C", SimpleNamespace(sol_group_top=lambda *args: None,
                                                    sol_group_leaves=lambda *args: None))
    sample = torch.randn(1, 2049, 1, 32)
    cuda.sol_key_order(sample, sample)
    assert labels == ["feature_basis", "feature_projection", "group_top", "group_leaves"]


def test_benchmark_output_only_baseline(monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import create_autospec

    from samples import benchmark_spark_lse as bench

    args = SimpleNamespace(seed=42, dtype="float16", heads=2, width=64, keep=0.2, repeats=1, query_samples=3)
    monkeypatch.setattr(bench, "measure", lambda run, repeats, device: (run(), {"first_call_ms": 1}))
    monkeypatch.setattr(bench.ck, "spark_attention_with_lse",
                        lambda q, k, v, **kw: (q, torch.zeros(1, 2, 8)))
    monkeypatch.setattr(cuda, "sol_attn", lambda q, k, v, **kw: q)
    baseline = create_autospec(bench.ck.int8_attention, side_effect=lambda q, k, v, *, scale: torch.zeros_like(q))
    monkeypatch.setattr(bench.ck, "int8_attention", baseline)
    result = bench.run_size(8, args, torch.device("cpu"))
    assert result["dense_int8"] == {"first_call_ms": 1, "image_output_relative_rms": 1.0}
    assert "image_lse_abs_error_nats" in result["spark"]
    json.dumps(result, allow_nan=False)
