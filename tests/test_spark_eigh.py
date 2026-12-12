"""Numerics and dispatch for the optional grouped Spark basis solver."""
import os
import sys

import pytest
import torch

from comfy_kitchen.backends import cuda
from comfy_kitchen.backends.cuda import _spark_eigh as solver


def _gram(device):
    g = torch.Generator(device=device).manual_seed(938)
    x = torch.randn(4, 512, 128, generator=g, device=device)
    return x.mT @ x


def test_cut_and_residual_guard():
    a = _gram("cpu")
    w, v = torch.linalg.eigh(a)
    info = torch.zeros(4, dtype=torch.int32)
    assert solver._valid(a, w, v, info, 16)
    assert not solver._valid(a, w, v, info + 129, 16)
    assert not solver._valid(a, w, v.roll(1, -2), info, 16)
    assert not solver._valid(a, w, v * 1.01, info, 16)
    # An unresolved or degenerate rank cut is a valid invariant subspace.
    for gap in (0., 1e-7):
        w = torch.zeros(1, 128)
        w[:, -17:] = 1
        w[:, -16:] += gap
        assert solver._valid(w.diag_embed(), w, torch.eye(128)[None], info[:1], 16)


def test_device_mask_retains_valid_peers_in_mixed_batch():
    a = _gram("cpu")
    w, v = torch.linalg.eigh(a)
    info = torch.tensor([0, 129, 0, 0], dtype=torch.int32)
    w[2, -1] = torch.inf
    v[3] = v[3].roll(1, -2)
    assert solver._valid_heads(a, w, v, info, 16).tolist() == [True, False, False, False]
    assert not solver._valid(a, w, v, info, 16)


@pytest.mark.parametrize("kind", ["zero", "rank8", "constant"])
def test_rank_deficient_gram_is_accepted(kind):
    """Few distinct key directions leave no gap at the cut; the checked
    eigenpairs are still exact, so they must not force the fallback."""
    g = torch.Generator().manual_seed(11)
    x = torch.randn(3, 512, 128, generator=g)
    if kind == "zero":
        x.zero_()
    elif kind == "rank8":
        x[..., 8:] = 0
    else:
        x[:] = torch.randn(3, 1, 128, generator=g)
    x /= x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    a = x.mT @ x
    w, v = torch.linalg.eigh(a)
    assert solver._valid(a, w, v, torch.zeros(3, dtype=torch.int32), 16)


def test_reference_retry_preserves_original(monkeypatch):
    a = _gram("cpu")
    original = torch.linalg.eigh
    calls = []

    def fail_fp32(x):
        calls.append(x.dtype)
        if x.dtype == torch.float32:
            raise torch.linalg.LinAlgError("not converged")
        return original(x)

    monkeypatch.setattr(cuda, "_SPARK_BATCHED", True)
    monkeypatch.setattr(torch.linalg, "eigh", fail_fp32)
    result = cuda._basis_vectors(a, 16)
    assert calls == [torch.float32, torch.float64]
    torch.testing.assert_close(result, original(a.double())[1].float())


@pytest.mark.parametrize("kind", ["constant", "zero", "low_rank", "ill_conditioned"])
def test_metric_degeneracies(kind, monkeypatch):
    g = torch.Generator().manual_seed(7)
    q, k = torch.randn(2, 3, 384, 128, generator=g)
    if kind == "constant":
        q.fill_(1)
        k.fill_(2)
    elif kind == "zero":
        k.zero_()
    elif kind == "low_rank":
        k[..., 8:] = 0
    else:
        q.mul_(torch.logspace(-9, 0, 128))
    monkeypatch.setattr(cuda, "_SPARK_BATCHED", True)
    w = cuda._feature_basis(q.clone, k.clone, 16)
    assert w.shape == (3, 128, 16) and torch.isfinite(w).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_batched_solver():
    torch.linalg.cholesky_ex(torch.eye(4, device="cuda"))
    if not solver._library():
        pytest.skip("loaded XsyevBatched required")
    with torch.cuda.stream(torch.cuda.Stream()):
        a = _gram("cuda")
        saved = a.clone()
        v = solver.candidate(a, 16)
        assert v is not None and torch.equal(saved, a)
        ref = torch.linalg.eigh(a.double())[1][..., -16:]
        top = v[..., -16:].double()
        assert (top @ top.mT - ref @ ref.mT).norm(dim=(1, 2)).max() < 0.003
        assert torch.linalg.svdvals(top.mT @ ref).min() > 0.99999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_native_leaf_permutation(monkeypatch):
    if torch.version.hip or torch.cuda.get_device_capability() < (8, 0) or not cuda._C:
        pytest.skip("native Sol leaf grouping requires CUDA sm_80 or newer")
    with torch.cuda.stream(torch.cuda.Stream()):
        monkeypatch.setattr(cuda, "_SPARK_BATCHED", True)
        q, k = torch.randn(2, 1, 2179, 4, 128, device="cuda", dtype=torch.float16)
        order = cuda.sol_key_order(q, k, start=64)
        rows = torch.arange(2179, device="cuda").expand_as(order)
        assert torch.equal(order.sort().values, rows)
        assert torch.equal(order[..., :64], rows[..., :64])


def test_packed_call_abi_and_workspace_lifetime(monkeypatch):
    """Simulate the in-place column-major API and a failed info entry."""
    import ctypes as ct
    from types import SimpleNamespace

    a = _gram("cpu")
    w, v = torch.linalg.eigh(a)
    fail = False

    class Library:
        def cusolverDnCreate(self, *args):
            return 0

        def cusolverDnCreateParams(self, *args):
            return 0

        def cusolverDnSetStream(self, handle, stream):
            assert stream == 72
            return 0

        def cusolverDnXsyevBatched_bufferSize(self, *args):
            args[-3]._obj.value = 128
            args[-2]._obj.value = 32
            return 0

        def cusolverDnXsyevBatched(self, handle, params, job, uplo, n, dtype, ptr, lda,
                                   wtype, values, compute, work, size, host, hsize, info, batch):
            assert (job, uplo, n, dtype, lda, wtype, compute, batch) == (1, 0, 128, 0, 128, 0, 0, 4)
            assert ptr != a.data_ptr() and work and host and (size, hsize) == (128, 32)
            ct.memmove(ptr, v.data_ptr(), 4 * v.numel())
            ct.memmove(values, w.data_ptr(), 4 * w.numel())
            ct.memset(info, 0, 4 * batch)
            if fail:
                ct.c_int.from_address(info + 4).value = n + 1
            return 0

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=72))
    instance = solver._Solver(Library())
    torch.testing.assert_close(instance.solve(a, 16), v)
    fail = True
    with pytest.raises(solver._UnavailableError):
        instance.solve(a, 16)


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


@pytest.mark.skipif(not hasattr(os, "RTLD_NOLOAD"), reason="Linux loader")
@pytest.mark.parametrize("case", ["split", "unsplit", "aliases", "unmatched", "ambiguous", "static"])
def test_solver_provider_follows_torch_dependency(monkeypatch, case):
    import ctypes as ct
    from types import SimpleNamespace

    torch_lib = "/torch/lib"
    old_path, new_path = "/cuda12/libcusolver.so.11", "/cuda13/libcusolver.so.12"
    alias_path = "/alias/libcusolver.so.12"
    callback = ct.CFUNCTYPE(ct.c_int)
    old = SimpleNamespace(_handle=11, cusolverDnCreate=callback(lambda: 0),
                          cusolverDnSetStream=callback(lambda: 0))
    new = SimpleNamespace(_handle=12, cusolverDnCreate=callback(lambda: 0),
                          cusolverDnSetStream=callback(lambda: 0))
    owner = SimpleNamespace(cusolverDnCreate=new.cusolverDnCreate,
                            cusolverDnSetStream=new.cusolverDnSetStream)
    split = os.path.join(torch_lib, "libtorch_cuda_linalg.so")
    unsplit = os.path.join(torch_lib, "libtorch_cuda.so")
    libraries = {old_path: old, new_path: new, split: owner}
    paths = {old_path, new_path}
    if case == "unsplit":
        libraries[unsplit] = libraries.pop(split)
    elif case == "aliases":
        libraries[alias_path] = new
        paths.add(alias_path)
    elif case == "unmatched":
        paths.remove(new_path)
    elif case == "ambiguous":
        libraries[alias_path] = SimpleNamespace(
            _handle=13, cusolverDnCreate=new.cusolverDnCreate,
            cusolverDnSetStream=new.cusolverDnSetStream)
        paths.add(alias_path)
    elif case == "static":
        libraries[split] = SimpleNamespace()
        libraries[unsplit] = owner

    def open_loaded(path, mode):
        assert mode == os.RTLD_NOLOAD | os.RTLD_LOCAL
        if path not in libraries:
            raise OSError("not loaded")
        return libraries[path]

    monkeypatch.setattr(ct, "CDLL", open_loaded)
    if case in ("unmatched", "ambiguous", "static"):
        with pytest.raises(solver._UnavailableError):
            solver._linked_library(paths, torch_lib)
    else:
        assert solver._linked_library(paths, torch_lib) is new


@pytest.mark.skipif(sys.platform != "linux" or not hasattr(os, "RTLD_NOLOAD"), reason="Linux loader")
def test_real_loader_selects_linked_provider(tmp_path):
    """Two loaded SONAMEs with the same exports must not make discovery fail."""
    import shutil
    import subprocess

    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler required for loader fixture")
    # Use a subprocess so synthetic cuSOLVER SONAMEs never enter the test
    # runner's process or conflict with a real CUDA installation.
    for version in (11, 12):
        name = f"libcusolver.so.{version}"
        src = tmp_path / f"{name}.c"
        src.write_text(
            f"int cusolverDnCreate(void) {{ return {version}; }}\n"
            f"int cusolverDnSetStream(void) {{ return {version}; }}\n",
            encoding="utf-8")
        subprocess.run([cc, "-shared", "-fPIC", str(src), f"-Wl,-soname,{name}",
                        "-o", str(tmp_path / name)], check=True)
    src = tmp_path / "owner.c"
    src.write_text(
        "extern int cusolverDnCreate(void); extern int cusolverDnSetStream(void); "
        "int owner(void) { return cusolverDnCreate() + cusolverDnSetStream(); }\n",
        encoding="utf-8")
    for version in (11, 12):
        dest = tmp_path / f"torch{version}"
        dest.mkdir()
        subprocess.run([cc, "-shared", "-fPIC", str(src), f"-L{tmp_path}",
                        f"-l:libcusolver.so.{version}", f"-Wl,-rpath,{tmp_path}",
                        "-o", str(dest / "libtorch_cuda_linalg.so")], check=True)

    # Extract the exact production function without importing torch in the
    # child: this tests the actual loader semantics independently of CUDA.
    import inspect

    code = "import ctypes as ct, os, sys\n"
    code += inspect.getsource(solver._UnavailableError) + "\n"
    code += inspect.getsource(solver._linked_library) + "\n"
    code += """
from pathlib import Path
root = Path(sys.argv[1])
paths = {str(root / f"libcusolver.so.{n}") for n in (11, 12)}
loaded = [ct.CDLL(p, mode=os.RTLD_LOCAL) for p in sorted(paths)]
owners = [ct.CDLL(str(root / f"torch{n}" / "libtorch_cuda_linalg.so"), mode=os.RTLD_LOCAL)
          for n in (11, 12)]
for n in (11, 12):
    provider = _linked_library(paths, str(root / f"torch{n}"))
    assert provider.cusolverDnCreate() == n
try:
    _linked_library({str(root / "libcusolver.so.11")}, str(root / "torch12"))
except _UnavailableError:
    pass
else:
    raise AssertionError("incorrectly selected an unrelated cuSOLVER")
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)


def test_feature_stages_are_distinct(monkeypatch):
    from contextlib import contextmanager

    labels = []

    @contextmanager
    def mark(label):
        labels.append(label)
        yield

    monkeypatch.setattr(cuda, "_spark_profile_range", mark)
    monkeypatch.setattr(cuda, "_SPARK_BATCHED", False)
    sample = torch.randn(2, 65, 16)
    basis = cuda._feature_basis(sample.clone, sample.clone, 8)
    assert basis.shape == (2, 16, 8)
    assert labels == ["query_covariance", "cholesky", "key_gram", "basis_eigh"]


def test_zero_gram_report(monkeypatch):
    import json

    from samples import compare_spark_grouping as grouping

    q = torch.zeros(1, 4, 2, 128)
    arm = dict(gram=torch.zeros(2, 128, 128), v=torch.eye(128, dtype=torch.double)[None, :, -16:].expand(2, -1, -1),
               counts=torch.ones(2), keys=torch.ones(2, 4, dtype=torch.bool), order=torch.arange(4),
               lse=torch.zeros(2), y=q)
    monkeypatch.setattr(grouping, "observe", lambda *args: arm)
    result = grouping.compare(q, q, q, 0.2, 4)
    for name in ("torch", "batched"):
        assert result[name]["max_relative_residual"] == 0
    json.dumps(result, allow_nan=False)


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
