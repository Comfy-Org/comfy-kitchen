"""VSA2 sparse attention (Zhang et al., "Improving Video Sparse Attention with Fine-grained Router and Sparse
Rebasing", ICML 2026) over a joint text and video sequence, as FastVideo's VSA-H3 ``vsa2`` variant runs it. The
full-precision reference; the CUDA backend shares the layout and the router's top-k.

Layout: 128-row blocks, ceil(text_len / 128) of text, then one per 4 x 4 x 8 video tile (a short tile at the end of
an axis), each with its tokens first, in raster order, then zero padding rows, which are never keys.

- Router, over the video alone: Q and K mean-pooled over 2 x 2 x 2 windows (16 per tile), a softmax of each query
  window over every key window, summed over a tile pair's 16 x 16 window pairs / 256; per head the top N_v * topk
  tile pairs are kept, plus every tile with itself.
- Fine branch: exact attention of each query row over the blocks its block keeps: every block for text, every text
  block and the selected tiles for a video tile.
- Coarse branch: dense attention between the blocks' means, added as gate * coarse on the video rows.

FastVideo tiles the frames last to first (its ``first`` tile policy); ``token_order`` gives a caller that partition.
"""

import functools
import math

import torch

from ...allocation import allocation_context
from ...registry import registry

TILE = (4, 4, 8)
WINDOW = (2, 2, 2)
ROWS = 128
WINDOWS_PER_TILE = 16
# bounds of the router's softmax and the eager fine branch's score tiles, fp32 elements
_ROUTER_CHUNK_ELEMENTS = 1 << 27
_FINE_CHUNK_ELEMENTS = 1 << 26


class Layout:
    """Block geometry of one (thw, text_len) sequence."""

    def __init__(self, thw, text_len, device):
        t, h, w = (int(x) for x in thw)
        self.thw, self.text_len = (t, h, w), int(text_len)
        self.grid = tuple(math.ceil(n / b) for n, b in zip(self.thw, TILE, strict=True))
        self.prefix_blocks = math.ceil(self.text_len / ROWS)
        self.video_tiles = math.prod(self.grid)
        self.blocks = self.prefix_blocks + self.video_tiles
        self.seq = self.blocks * ROWS
        _, nh, nw = self.grid
        tile = torch.arange(self.video_tiles, device=device)
        origin = torch.stack([tile // (nh * nw) * TILE[0], tile // nw % nh * TILE[1], tile % nw * TILE[2]], -1)
        extent = torch.minimum(torch.tensor(TILE, device=device), torch.tensor(self.thw, device=device) - origin)
        r = torch.arange(ROWS, device=device)
        eh, ew = extent[:, 1:2], extent[:, 2:3]
        lt, lh, lw = r // (eh * ew), r // ew % eh, r % ew
        counts = extent.prod(-1)
        live = r < counts[:, None]                                            # [N_v, 128]
        (wt, wh, ww), (_, bh, bw) = WINDOW, (b // s for b, s in zip(TILE, WINDOW, strict=True))
        self.window = torch.where(live, (lt // wt * bh + lh // wh) * bw + lw // ww, -1)   # [N_v, 128], -1 = padding
        # layout row of each token
        raster = ((origin[:, :1] + lt) * h + origin[:, 1:2] + lh) * w + origin[:, 2:] + lw
        self.token_pos = torch.empty(self.text_len + t * h * w, dtype=torch.long, device=device)
        self.token_pos[:self.text_len] = torch.arange(self.text_len, device=device)
        self.token_pos[self.text_len + raster[live]] = ((self.prefix_blocks + tile[:, None]) * ROWS + r)[live]
        text_counts = (self.text_len - torch.arange(self.prefix_blocks, device=device) * ROWS).clamp(max=ROWS)
        self.counts = torch.cat([text_counts, counts])                        # [N] live rows per 128-row block
        # live rows per 64-row half block, sol's block_len
        self.half_counts = torch.stack([self.counts.clamp(max=64), (self.counts - 64).clamp(min=0)], -1).reshape(-1).int()
        win_counts = torch.zeros(self.video_tiles, WINDOWS_PER_TILE, device=device)
        win_counts.scatter_add_(1, self.window.clamp(min=0), live.float())
        self.window_counts = win_counts.reshape(-1)                           # [N_v * 16]
        self.window_live = self.window_counts > 0
        # for the CUDA router: tile rows sorted by window (padding last), each window's start, live-window bits
        self.window_order = torch.where(live, self.window * ROWS + r, WINDOWS_PER_TILE * ROWS).argsort(-1).to(torch.int16)
        starts = win_counts.cumsum(-1)
        self.window_start = torch.cat([torch.zeros_like(starts[:, :1]), starts], -1).to(torch.int16)   # [N_v, 17]
        bits = torch.arange(WINDOWS_PER_TILE, device=device, dtype=torch.int32)
        self.window_mask = ((win_counts > 0).int() << bits).sum(-1, dtype=torch.int32)                # [N_v]


@functools.lru_cache(maxsize=8)
def layout(thw: tuple, text_len: int, device: torch.device) -> Layout:
    with allocation_context():   # the cache outlives the call
        return Layout(thw, text_len, device)


def to_layout(x: torch.Tensor, pos: torch.Tensor, lay: Layout) -> torch.Tensor:
    """Input rows ``(B, T', H, D)``, T' <= T, at their layout rows ``pos[:T']`` of a zero ``(B, S, H, D)``."""
    return x.new_zeros(x.shape[0], lay.seq, *x.shape[2:]).index_copy_(1, pos[:x.shape[1]], x)


def block_means(x: torch.Tensor, lay: Layout) -> torch.Tensor:
    """``(B, S, H, D)`` with zero padding rows -> ``[B, H, N, D]`` fp32 means over each block's live rows."""
    b, _, h, d = x.shape
    sums = x.view(b, lay.blocks, ROWS, h, d).sum(2, dtype=torch.float32)
    return (sums / lay.counts.view(1, -1, 1, 1)).permute(0, 2, 1, 3)


def coarse_branch(q, k, v, lay: Layout, scale: float) -> torch.Tensor:
    """Dense attention between the block means: ``[B, H, N, D]`` fp32."""
    qm, km, vm = (block_means(x, lay) for x in (q, k, v))
    return torch.softmax(qm @ km.transpose(-1, -2) * scale, dim=-1) @ vm


def window_means(x: torch.Tensor, lay: Layout) -> torch.Tensor:
    """Video rows of ``(B, S, H, D)`` -> ``[B, H, N_v * 16, D]`` fp32 router-window means (zero for empty windows)."""
    b, _, h, d = x.shape
    video = x[:, lay.prefix_blocks * ROWS:].view(b, lay.video_tiles, ROWS, h * d)
    onehot = torch.nn.functional.one_hot(lay.window.clamp(min=0), WINDOWS_PER_TILE).float()
    onehot = onehot * (lay.window >= 0).unsqueeze(-1)                         # [N_v, 128, 16]
    out = torch.empty(b, lay.video_tiles, WINDOWS_PER_TILE, h * d, device=x.device, dtype=torch.float32)
    step = max(1, _ROUTER_CHUNK_ELEMENTS // (b * ROWS * h * d))
    for a in range(0, lay.video_tiles, step):
        z = slice(a, a + step)
        out[:, z] = torch.einsum("nrg,bnrc->bngc", onehot[z], video[:, z].float())
    out /= lay.window_counts.view(1, lay.video_tiles, WINDOWS_PER_TILE, 1).clamp(min=1)
    return out.view(b, -1, h, d).permute(0, 2, 1, 3)


def router_scores(q, k, lay: Layout, scale: float) -> torch.Tensor:
    """``[B, H, N_v, N_v]`` fp32, the pooled window softmax of every tile pair."""
    qw, kw = window_means(q, lay), window_means(k, lay)
    b, h, nwin, _ = qw.shape
    n, g = lay.video_tiles, WINDOWS_PER_TILE
    key_bias = torch.where(lay.window_live, 0.0, float("-inf"))
    query_live = lay.window_live.float()
    scores = torch.empty(b, h, n, n, device=q.device, dtype=torch.float32)
    step = max(1, _ROUTER_CHUNK_ELEMENTS // (b * h * g * nwin))
    for a in range(0, n, step):
        rows = slice(a * g, min(a + step, n) * g)
        p = torch.softmax(qw[:, :, rows] @ kw.transpose(-1, -2) * scale + key_bias, dim=-1)
        p *= query_live[rows, None]                                           # empty windows are no query
        scores[:, :, a:a + step] = p.view(b, h, -1, g, n, g).sum(dim=(3, 5)) / (g * g)
    return scores


def top_pairs(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Router scores -> ``[B, H, N_v, N_v]`` bool: per head the top N_v * topk pairs, plus every tile with itself."""
    b, h, n, _ = scores.shape
    keep = min(max(int(topk), 0) * n, n * n)
    select = torch.zeros(b, h, n * n, device=scores.device, dtype=torch.bool)
    if keep:
        select.scatter_(-1, scores.view(b, h, n * n).topk(keep, dim=-1, sorted=False).indices, True)
    select = select.view(b, h, n, n)
    select.diagonal(dim1=-2, dim2=-1).fill_(True)
    return select


def block_keep(select: torch.Tensor, lay: Layout) -> torch.Tensor:
    """``[B, H, N, N]`` bool, the key blocks each query block attends in the fine branch."""
    b, h = select.shape[:2]
    keep = torch.ones(b, h, lay.blocks, lay.blocks, device=select.device, dtype=torch.bool)
    keep[:, :, lay.prefix_blocks:, lay.prefix_blocks:] = select
    return keep


def add_gated_coarse_(out, gate, coarse, lay: Layout):
    """out[video rows] += gate * coarse[tile of the row], in place."""
    b, _, h, d = out.shape
    p = lay.prefix_blocks * ROWS
    oc = coarse[:, :, lay.prefix_blocks:].permute(0, 2, 1, 3).unsqueeze(2).to(out.dtype)   # [B, N_v, 1, H, D]
    out[:, p:].view(b, lay.video_tiles, ROWS, h, d).addcmul_(gate[:, p:].view(b, lay.video_tiles, ROWS, h, d), oc)
    return out


def _fine_branch(q, k, v, keep, lay: Layout, scale: float) -> torch.Tensor:
    b, s, h, d = q.shape
    key_live = torch.arange(ROWS, device=q.device) < lay.counts[:, None]      # [N, 128]
    out = torch.zeros(b, s, h, d, device=q.device, dtype=torch.float32)
    step = max(1, _FINE_CHUNK_ELEMENTS // (ROWS * s))
    for bi in range(b):
        for hi in range(h):
            kh, vh = k[bi, :, hi].float(), v[bi, :, hi].float()
            for a in range(0, lay.blocks, step):
                z = slice(a, a + step)
                usable = (keep[bi, hi, z, :, None] & key_live).reshape(-1, 1, s)   # [c, 1, S]
                rows = slice(a * ROWS, min(a + step, lay.blocks) * ROWS)
                scores = (q[bi, rows, hi].float() @ kh.T * scale).view(usable.shape[0], ROWS, s)
                scores.masked_fill_(~usable, float("-inf"))
                out[bi, rows, hi] = (torch.softmax(scores, dim=-1) @ vh).view(-1, d)
    return out


def vsa2_attn(q, k, v, gate, thw, text_len, topk, scale=None, token_order=None):
    lay = layout(tuple(int(x) for x in thw), int(text_len), q.device)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    pos = lay.token_pos if token_order is None else lay.token_pos[token_order.long()]
    q, k, v = (to_layout(x, pos, lay) for x in (q, k, v))
    keep = block_keep(top_pairs(router_scores(q, k, lay, scale), topk), lay)
    out = _fine_branch(q, k, v, keep, lay, scale)
    if gate is not None:
        add_gated_coarse_(out, to_layout(gate, pos, lay).float(), coarse_branch(q, k, v, lay, scale), lay)
    return out[:, pos].to(q.dtype)


@torch.library.custom_op("comfy_kitchen::vsa2_attn", mutates_args=())
def _op_vsa2_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor | None,
    thw: list[int],
    text_len: int,
    topk: int,
    scale: float | None,
    token_order: torch.Tensor | None,
) -> torch.Tensor:
    kwargs = {"q": q, "k": k, "v": v, "gate": gate, "thw": thw, "text_len": text_len, "topk": topk, "scale": scale,
              "token_order": token_order}
    impl = registry.get_implementation("vsa2_attn", kwargs=kwargs)
    return impl(**kwargs)


@_op_vsa2_attn.register_fake
def _op_vsa2_attn_fake(q, k, v, gate, thw, text_len, topk, scale, token_order):
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)
