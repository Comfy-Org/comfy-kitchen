"""Compare the two grouped Spark planners on identical post-RoPE inputs.

Run in a dedicated process. The untimed pass intercepts the real Gram
matrix and maps the exact branch's retained keys to original row IDs.
"""
import argparse
import json
from unittest.mock import patch

import torch

from comfy_kitchen.backends import cuda
from comfy_kitchen.backends.cuda import _spark_eigh


def retained(workspace, plan, order, queries):
    b, h, t = order.shape
    blocks = (t + 63) // 64
    assert blocks == plan["NQ"] == plan["NTB"] < 32768
    n = b * h * blocks
    idx = workspace[plan["idx"]:][:2*n*blocks].view(torch.int16).view(b*h, blocks, blocks)
    cnt = workspace[plan["cnt"]:][:4*n].view(torch.int32).view(b*h, blocks)
    slots = torch.arange(t, device=order.device).expand(b*h, t)
    inverse = torch.empty_like(slots).scatter_(1, order.reshape(b*h, t).long(), slots)
    selected = inverse[:, queries] // 64
    counts = cnt.gather(1, selected)
    ids = idx.gather(1, selected[:, :, None].expand(-1, -1, blocks)).long()
    live = torch.arange(blocks, device=order.device) < counts[..., None]
    # The uninitialized suffix of a routed list has no meaning. Scatter
    # those slots into an extra column, never into a live block.
    mask = torch.zeros((*ids.shape[:2], blocks + 1), dtype=torch.bool, device=order.device)
    mask.scatter_(2, ids.masked_fill(~live, blocks), True)
    keys = mask.gather(2, (inverse // 64)[:, None, :].expand(-1, len(queries), -1))
    return counts, keys


def observe(q, k, v, keep, queries, batched):
    data = {}
    original = cuda._basis_vectors

    def basis(gram, rank):
        vec = original(gram, rank)
        data["gram"] = gram
        data["v"] = vec[..., -rank:].double()
        return vec

    def routes(ws, plan, order):
        data["order"] = order
        data["counts"], data["keys"] = retained(ws, plan, order, queries)

    before = _spark_eigh.counts()
    with patch.object(cuda, "_basis_vectors", basis), patch.object(cuda, "_SPARK_BATCHED", batched):
        lse = torch.empty(q.shape[0], q.shape[2], q.shape[1], dtype=torch.float32, device=q.device)
        y = cuda.sol_attn(q, k, v, key_order_from=0, topk_ratio=keep, _lse=lse, _inspect_routes=routes)
        data["y"] = y[:, queries].float()
        data["lse"] = lse[:, :, queries]
    if batched and _spark_eigh.counts().get("batched", 0) <= before.get("batched", 0):
        raise RuntimeError("batched solve did not qualify, refusing a baseline vs baseline comparison")
    return data


def compare(q, k, v, keep, samples):
    rows = torch.linspace(0, q.shape[1]-1, min(q.shape[1], samples), device=q.device).long()
    old, new = (observe(q, k, v, keep, rows, flag) for flag in (False, True))
    assert torch.equal(old["gram"], new["gram"])
    g = old["gram"].double()
    w, ref = torch.linalg.eigh(g)
    ref = ref[..., -16:]
    # At zero spectral scale, report the absolute residual for that head.
    scale = w[:, -1]
    denominator = scale.masked_fill(scale == 0, 1)
    result = {}
    for name, arm in (("torch", old), ("batched", new)):
        vec = arm["v"]
        singular = torch.linalg.svdvals(torch.linalg.qr(vec).Q.mT @ ref)
        result[name] = {
            "worst_principal_angle_rad": float(singular.min().clamp(0, 1).acos()),
            "max_projector_frobenius": float((vec @ vec.mT - ref @ ref.mT).norm(dim=(1, 2)).max()),
            "max_orthogonality_frobenius": float((vec.mT @ vec - torch.eye(16, device=q.device)).norm(dim=(1, 2)).max()),
            "max_relative_residual": float(((g @ vec - vec * w[:, None, -16:]).norm(dim=(1, 2))
                                           / denominator).max()),
            "mean_retained_blocks": float(arm["counts"].float().mean()),
        }
    a, b = old["keys"], new["keys"]
    return result | {
        "same_position_fraction": float((old["order"] == new["order"]).float().mean()),
        "same_block_fraction": float((old["order"].argsort(-1) // 64 == new["order"].argsort(-1) // 64).float().mean()),
        "mean_retained_key_jaccard": float(((a & b).sum(-1) / (a | b).sum(-1)).mean()),
        "max_lse_difference_nats": float((new["lse"] - old["lse"]).abs().max()),
        "relative_output_rms": float((new["y"] - old["y"]).norm() / old["y"].norm().clamp_min(1e-30)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", help="torch.save mapping with BHND q, k and v")
    parser.add_argument("--tokens", type=int, default=73984)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--keep", type=float, default=.2)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    args = parser.parse_args()
    if args.tokens < 65 or args.samples < 1 or not 0 < args.keep < 1:
        parser.error("need >64 tokens, positive samples and a keep ratio in (0,1)")
    if args.fixture:
        data = torch.load(args.fixture, map_location="cuda", weights_only=True)
        q, k, v = (data[key].transpose(1, 2) for key in ("q", "k", "v"))
    else:
        rng = torch.Generator(device="cuda").manual_seed(754)
        q, k, v = (torch.randn(1, args.tokens, 48, 128, generator=rng, device="cuda",
                               dtype=getattr(torch, args.dtype)) for _ in range(3))
    if q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 128 or q.shape[1] <= 64:
        parser.error("need matching BHND images of width 128 with >64 rows")
    print(json.dumps(compare(q, k, v, args.keep, args.samples), allow_nan=False))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
