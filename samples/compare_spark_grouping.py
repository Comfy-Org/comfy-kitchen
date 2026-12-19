"""Compare native Spark grouping with an FP64 basis solve on identical post-RoPE inputs.

Run in a dedicated process. The untimed pass intercepts the sampled INT8
rows and maps the exact branch's retained keys to original row IDs.
"""
import argparse
import json
from unittest.mock import patch

import torch

from comfy_kitchen.backends import cuda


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


def reference_basis(q8, k8):
    """Solve the direct planner's metric with zero key offset in FP64."""
    q, k = q8.double() / 127, k8.double() / 127
    q -= q.mean(1, keepdim=True)
    m = (q.mT @ q) / q.shape[1]
    # M = L L^T. The leading eigenvectors U of L^T K L give directions
    # W = L U for M K, including when M is singular.
    values, vectors = torch.linalg.eigh(m)
    factor = vectors * values.clamp_min(0).sqrt().unsqueeze(1)
    x = k @ factor
    directions = factor @ torch.linalg.eigh(x.mT @ x)[1][..., -cuda._SOL_GROUP_DIMS:]
    peak = directions.abs().amax(1)
    codes = (directions.mT * (127 / peak.clamp_min(1e-20)).unsqueeze(-1)).round().to(torch.int8)
    return codes, (peak / 127).float(), torch.zeros_like(peak, dtype=torch.float32)


def observe(q, k, v, keep, queries, fp64):
    data = {}
    original = cuda._key_basis

    def basis(q8, k8, kmean):
        result = reference_basis(q8, k8) if fp64 else original(q8, k8, kmean)
        codes, scales, _ = result
        w = codes.double() * scales.unsqueeze(-1)
        data["metric"] = w.mT @ w
        return result

    def routes(ws, plan, order):
        data["order"] = order
        data["counts"], data["keys"] = retained(ws, plan, order, queries)

    with patch.object(cuda, "_key_basis", basis):
        lse = torch.empty(q.shape[0], q.shape[2], q.shape[1], dtype=torch.float32, device=q.device)
        y = cuda.sol_attn(q, k, v, key_order_from=0, topk_ratio=keep, _lse=lse, _inspect_routes=routes)
        data["y"] = y[:, queries].float()
        data["lse"] = lse[:, :, queries]
    return data


def compare(q, k, v, keep, samples):
    rows = torch.linspace(0, q.shape[1]-1, min(q.shape[1], samples), device=q.device).long()
    old, new = (observe(q, k, v, keep, rows, flag) for flag in (False, True))
    # W W^T is invariant to changes of basis by an orthogonal rotation.
    result = {
        "max_metric_frobenius": float((old["metric"] - new["metric"]).norm(dim=(1, 2)).max()),
        "cuda_mean_retained_blocks": float(old["counts"].float().mean()),
        "fp64_mean_retained_blocks": float(new["counts"].float().mean()),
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
