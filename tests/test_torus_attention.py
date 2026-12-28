# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda

HEAD_DIMS = (64, 96, 128, 256)


def _inputs(batch, heads, h, w, text, device, head_dim=128):
    def tensor(tokens):
        x = torch.randn(batch, tokens, heads, head_dim, dtype=torch.bfloat16, device=device)
        return x.transpose(1, 2)

    def rope(n, frequency):
        positions = torch.arange(-n, n + 1, device=device)
        angles = positions[:, None] * frequency
        c, s = angles.cos(), angles.sin()
        return torch.stack((c, -s, s, c), dim=-1).unflatten(-1, (2, 2))

    freq = torch.linspace(0.01, 0.27, head_dim // 2, device=device)
    return (
        tensor(h * w),
        tensor(h * w + text),
        tensor(h * w + text),
        rope(h, freq),
        rope(w, -freq.flip(0)),
    )


def _rotate(x, matrix):
    pairs = x.float().unflatten(-1, (-1, 2))
    return (matrix * pairs.unsqueeze(-2)).sum(-1).flatten(-2).to(x.dtype)


def _axis(n, blocks, phase, rope):
    positions = torch.arange(n, device=rope.device)
    for i in range(blocks):
        lo, hi = i * n // blocks, (i + 1) * n // blocks
        start = (lo + hi) // 2 + phase - n // 2
        # Move each key into the interval [start, start + n) by a whole number of periods.
        delta = (positions - start) % n + start - positions
        yield slice(lo, hi), rope[n + delta], rope[n + start]


def _reference(q, k, v, ty, tx, blocks_y, blocks_x, phase_y, phase_x):
    h, w = len(ty) // 2, len(tx) // 2
    text = k.shape[2] - h * w
    grid = q.unflatten(2, (h, w)).roll((-phase_y, -phase_x), dims=(2, 3))
    if phase_y:
        grid[:, :, -phase_y:] = _rotate(grid[:, :, -phase_y:], ty[-1])
    if phase_x:
        grid[:, :, :, -phase_x:] = _rotate(grid[:, :, :, -phase_x:], tx[-1])
    out = torch.empty_like(grid)
    for rows, image_y, text_y in _axis(h, blocks_y, phase_y, ty):
        for cols, image_x, text_x in _axis(w, blocks_x, phase_x, tx):
            image = (image_y[:, None] @ image_x[None, :]).flatten(0, 1)
            prefix = (text_y @ text_x).expand(text, -1, -1, -1)
            keys = _rotate(k, torch.cat((prefix, image)))
            queries = grid[:, :, rows, cols]
            result = scaled_dot_product_attention(
                queries.flatten(2, 3).float(), keys.float(), v.float()
            )
            out[:, :, rows, cols] = result.view_as(queries)
    return out.roll((phase_y, phase_x), dims=(2, 3)).flatten(2, 3).transpose(1, 2).flatten(2)


@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_identity_rotations_recover_dense_attention(seed, head_dim):
    q, k, v, ty, tx = _inputs(1, 2, 7, 9, 3, "cpu", head_dim)
    ty[:] = tx[:] = torch.eye(2)
    actual = _reference(q, k, v, ty, tx, 2, 3, 1, 2)
    dense = scaled_dot_product_attention(q.float(), k.float(), v.float())
    torch.testing.assert_close(actual, dense.to(q.dtype).transpose(1, 2).flatten(2))


requires_torus = pytest.mark.skipif(
    not ck.torus_attention_is_available(), reason="requires CUDA torus attention"
)


@requires_torus
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize(
    "batch,heads,h,w,text,by,bx,py,px",
    [
        (1, 4, 32, 48, 359, 2, 3, 0, 0),  # 16 x 16 windows and a text tail
        (2, 3, 23, 35, 7, 3, 4, 6, 7),  # ragged windows, rolled on both axes
        (2, 23, 23, 35, 359, 3, 4, 6, 7),  # ragged windows with a larger batch
        (1, 2, 9, 25, 0, 1, 3, 0, 5),  # horizontal only, no text
        (1, 1, 19, 8, 64, 2, 1, 3, 0),  # vertical only, exact text tile
        # The first window has 64 queries and 72 keys, the last has 72 queries and 64 keys.
        (1, 2, 8, 25, 65, 1, 3, 0, 7),
        (1, 2, 25, 8, 63, 3, 1, 7, 0),
        (1, 1, 17, 17, 1, 2, 2, 7, 7),  # opposite corners have an empty Q or K tile
        (1, 2, 7, 11, 17, 1, 1, 0, 0),  # no wrap on either axis
        (1, 1, 2, 3, 1, 2, 3, 0, 0),  # one query per window
    ],
)
def test_torus_attention(seed, batch, heads, h, w, text, by, bx, py, px, head_dim):
    inputs = _inputs(batch, heads, h, w, text, "cuda", head_dim)
    expected = _reference(*inputs, by, bx, py, px)
    result = ck.torus_attention(*inputs, blocks_y=by, blocks_x=bx, phase_y=py, phase_x=px)
    torch.testing.assert_close(result, expected, rtol=0.01, atol=0.003)


@requires_torus
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_torus_cuda_graph_replays_new_values(seed, head_dim):
    inputs = _inputs(1, 2, 16, 16, 9, "cuda", head_dim)
    options = {"blocks_y": 2, "blocks_x": 2, "phase_y": 3, "phase_x": 2}
    ck.torus_attention(*inputs, **options)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ck.torus_attention(*inputs, **options)
    inputs[0].normal_()
    inputs[2].neg_()
    query = inputs[0].clone()
    out.fill_(float("nan"))
    graph.replay()
    assert torch.equal(inputs[0], query)
    torch.testing.assert_close(out, _reference(*inputs, **options), rtol=0.01, atol=0.003)


@pytest.mark.parametrize("by,bx,py,px", [(0, 2, 0, 0), (2, 9, 0, 0), (1, 2, 1, 0), (2, 2, 0, 4)])
def test_torus_rejects_bad_windows(by, bx, py, px):
    inputs = _inputs(1, 1, 8, 8, 3, "cpu")
    with pytest.raises(ValueError):
        ck.torus_attention(*inputs, blocks_y=by, blocks_x=bx, phase_y=py, phase_x=px)


def test_torus_rejects_unsupported_device():
    inputs = _inputs(1, 1, 8, 8, 3, "cpu")
    assert not ck.torus_attention_is_available(inputs[0].device)
    with pytest.raises(RuntimeError, match="CUDA"):
        ck.torus_attention(*inputs, blocks_y=2, blocks_x=2)


@requires_torus
def test_torus_respects_disabled_backend():
    inputs = _inputs(1, 1, 8, 8, 0, "cuda")
    ck.disable_backend("cuda")
    assert not ck.torus_attention_is_available()
    with pytest.raises(RuntimeError, match="CUDA"):
        ck.torus_attention(*inputs, blocks_y=2, blocks_x=2)


@requires_torus
def test_torus_native_rejects_overlapping_writes():
    q, k, v, ty, tx = _inputs(1, 1, 8, 8, 0, "cuda")
    shape = (1, 1, 8, 8, 0, 2, 2, 0, 0, 128)
    size = cuda._C.torus_attention_workspace_size(*shape)
    scratch = torch.empty(size, device=q.device, dtype=torch.uint8)
    inside = scratch[16 : 16 + q.nbytes].view(q.dtype).view_as(q)
    for query, out in [(q, q), (q, inside), (inside, torch.empty_like(q))]:
        args = (query, k, v, ty, tx, out.view(1, 64, 128), scratch)
        with pytest.raises(ValueError, match="overlap"):
            cuda._C.torus_attention(
                *map(cuda._wrap_for_dlpack, args), *shape, torch.cuda.current_stream().cuda_stream
            )


@requires_torus
def test_torus_unaligned_input_and_shared_kv(seed):
    q, k, _, ty, tx = _inputs(1, 1, 8, 8, 3, "cuda")
    shifted = q.new_empty(q.numel() + 1)[1:].view_as(q).copy_(q)
    inputs = (shifted, k, k, ty, tx)
    out = ck.torus_attention(*inputs, blocks_y=2, blocks_x=2)
    torch.testing.assert_close(out, _reference(*inputs, 2, 2, 0, 0), rtol=0.01, atol=0.003)


@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_torus_meta_and_invalid_inputs(head_dim):
    q, k, v, ty, tx = _inputs(2, 3, 32, 48, 359, "meta", head_dim)
    options = {"blocks_y": 2, "blocks_x": 3}
    out = ck.torus_attention(q, k, v, ty, tx, **options)
    assert out.shape == (2, 32 * 48, 3 * head_dim)
    assert out.dtype == q.dtype and out.device == q.device
    with pytest.raises(ValueError):
        ck.torus_attention(q, k, v[:, :, 1:], ty, tx, **options)
    with pytest.raises(ValueError):
        ck.torus_attention(q, k, v, ty[:-1], tx, **options)
    with pytest.raises(ValueError):
        ck.torus_attention(q, k, v, ty, tx[:, :-1], **options)
    with pytest.raises(ValueError):
        ck.torus_attention(q.float(), k, v, ty, tx, **options)


def test_torus_meta_rejects_unsupported_head_dim():
    inputs = _inputs(1, 2, 16, 16, 3, "meta", 80)
    with pytest.raises(ValueError):
        ck.torus_attention(*inputs, blocks_y=2, blocks_x=2)


def test_torus_meta_rejects_excessive_workspace():
    # Each window needs its own rotated copy of the text keys.
    inputs = _inputs(1, 1, 64, 64, 4096, "meta")
    with pytest.raises(ValueError):
        ck.torus_attention(*inputs, blocks_y=64, blocks_x=64)


def test_torus_meta_counts_only_reachable_key_rotations():
    # Four rotations plus the text prefix would exceed the per-head packing limit.
    inputs = _inputs(1, 1, 512, 512, 1, "meta", 64)
    out = ck.torus_attention(*inputs, blocks_y=1, blocks_x=2)
    assert out.shape == (1, 512 * 512, 64)
    with pytest.raises(ValueError, match="packing limit"):
        ck.torus_attention(*inputs, blocks_y=2, blocks_x=2)


@requires_torus
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_torus_fully_padded_key_tiles_do_not_change_softmax(head_dim):
    # A 7x9 window has 63 keys, while an 8x9 neighbor requires two 64-key tiles.
    q, k, v, ty, tx = _inputs(1, 1, 23, 35, 7, "cuda", head_dim)
    out = ck.torus_attention(q.zero_(), k.zero_(), v.fill_(1), ty, tx, blocks_y=3, blocks_x=4)
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)


@requires_torus
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_torus_chunked_heads_preserve_batch_and_head_order(head_dim):
    # Per-window text keys force multiple passes and a partial final
    # chunk at every supported width, including chunks spanning batches.
    batch, heads = 5, 11
    q, k, v, ty, tx = _inputs(batch, heads, 32, 32, 3072, "cuda", head_dim)
    tags = torch.arange(batch * heads, device=q.device, dtype=q.dtype).view(batch, heads, 1, 1)
    v.copy_(tags)
    out = ck.torus_attention(q.zero_(), k, v, ty, tx, blocks_y=4, blocks_x=4)
    torch.testing.assert_close(
        out.view(batch, 1024, heads, head_dim),
        tags.transpose(1, 2).expand(batch, 1024, heads, head_dim),
        rtol=0,
        atol=0,
    )
