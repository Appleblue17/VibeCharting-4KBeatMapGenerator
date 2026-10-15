"""Microbenchmark for the v2 banded cross-attention kernel.

The v2 decoder reads a +/-cross_band window of encoder memory per query. The first
implementation (src/vc4k/v2/attention.py) builds the windowed K/V with torch.gather over an
expanded (B, H, L, M, d) tensor, which materialises (B, H, L, 2W+1, d) twice plus the same-sized
multiply temporaries. On a whole-song sequence that is over a gigabyte per tensor, and it loses
the fused SDPA kernel the dense baseline uses -- so v2 trained no faster than the dense control.

This script measures that implementation against alternatives on realistic shapes, forward and
backward, reporting wall time and peak memory, and checks every candidate against the current one
for numerical equivalence.

Candidates
  gather          current implementation (materialises the window via expand+gather)
  offsets         offset accumulation: one gather of (B,H,L,d) per window slot, then a softmax
  offsets_online  same, but online softmax so no (B,H,L,W) score/prob tensor is materialised
  union           chunk queries, gather each chunk's union key span once, one SDPA per chunk
  dense           no mask at all (the v2ctrl baseline): the fused ceiling to beat

Run:  python scripts/bench_banded_cross.py --device cuda --shape long
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F


def _masked(idx, memory_len):
    return (idx >= 0) & (idx < memory_len)


def k_gather(q, k, v, centers, band, dropout=0.0, training=False):
    """Current src/vc4k/v2/attention.py implementation, verbatim in spirit."""
    batch, heads, length, dim = q.shape
    memory_len = k.shape[2]
    offsets = torch.arange(-band, band + 1, device=q.device)
    index = centers.unsqueeze(-1) + offsets.view(1, 1, -1)
    valid = _masked(index, memory_len)
    index = index.clamp(0, memory_len - 1)
    gather = index.unsqueeze(1).unsqueeze(-1).expand(
        batch, heads, length, 2 * band + 1, dim)
    key = torch.gather(k.unsqueeze(2).expand(batch, heads, length, memory_len, dim), 3, gather)
    value = torch.gather(v.unsqueeze(2).expand(batch, heads, length, memory_len, dim), 3, gather)
    scores = (q.unsqueeze(-2) * key).sum(-1) * (dim ** -0.5)
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    probs = F.dropout(F.softmax(scores, dim=-1), p=dropout, training=training)
    return (probs.unsqueeze(-1) * value).sum(-2)


def _gather_one(x, index):
    """Gather x: (B,H,M,d) at index: (B,L) on the memory axis -> (B,H,L,d)."""
    batch, heads, _, dim = x.shape
    length = index.shape[1]
    gather = index.view(batch, 1, length, 1).expand(batch, heads, length, dim)
    return torch.gather(x, 2, gather)


def k_offsets(q, k, v, centers, band, dropout=0.0, training=False):
    """Offset accumulation: one small gather per window slot, then a normal softmax."""
    dim = q.shape[-1]
    memory_len = k.shape[2]
    scale = dim ** -0.5
    logits = []
    for offset in range(-band, band + 1):
        raw = centers + offset
        valid = _masked(raw, memory_len)
        key = _gather_one(k, raw.clamp(0, memory_len - 1))
        score = (q * key).sum(-1, keepdim=True) * scale
        logits.append(score.masked_fill(~valid.unsqueeze(1).unsqueeze(-1), float("-inf")))
    probs = F.dropout(F.softmax(torch.cat(logits, dim=-1), dim=-1),
                      p=dropout, training=training)
    out = None
    for position, offset in enumerate(range(-band, band + 1)):
        value = _gather_one(v, (centers + offset).clamp(0, memory_len - 1))
        term = probs[..., position:position + 1] * value
        out = term if out is None else out + term
    return out


def k_offsets_online(q, k, v, centers, band, dropout=0.0, training=False):
    """Online softmax over window slots: no (B,H,L,W) score or prob tensor is ever materialised."""
    dim = q.shape[-1]
    memory_len = k.shape[2]
    scale = dim ** -0.5
    floor = -1e30
    running_max = running_sum = out = None
    for offset in range(-band, band + 1):
        raw = centers + offset
        valid = _masked(raw, memory_len)
        key = _gather_one(k, raw.clamp(0, memory_len - 1))
        score = (q * key).sum(-1) * scale
        score = score.masked_fill(~valid.unsqueeze(1), float("-inf"))
        value = _gather_one(v, raw.clamp(0, memory_len - 1))
        if running_max is None:
            running_max = torch.full_like(score, floor)
            running_sum = torch.zeros_like(score)
            out = torch.zeros_like(value)
        new_max = torch.maximum(running_max, score)
        alpha = torch.exp(running_max - new_max)
        weight = torch.exp(score - new_max)
        running_sum = running_sum * alpha + weight
        out = out * alpha.unsqueeze(-1) + weight.unsqueeze(-1) * value
        running_max = new_max
    return out / running_sum.clamp_min(1e-30).unsqueeze(-1)


def k_union(q, k, v, centers, band, chunk=512, dropout=0.0, training=False):
    """Chunk queries; gather each chunk's union key span once and run one SDPA over it."""
    batch, heads, length, dim = q.shape
    memory_len = k.shape[2]
    out = torch.empty_like(q)
    for start in range(0, length, chunk):
        stop = min(start + chunk, length)
        column = centers[:, start:stop]
        lo = max(int(column.min().item()) - band, 0)
        hi = min(int(column.max().item()) + band, memory_len - 1)
        index = torch.arange(lo, hi + 1, device=q.device)
        key, value = k[:, :, index], v[:, :, index]
        positions = index.view(1, 1, -1)
        allowed = ((positions >= (column - band).unsqueeze(-1))
                   & (positions <= (column + band).unsqueeze(-1)))
        mask = allowed.unsqueeze(1).expand(batch, heads, stop - start, index.numel())
        out[:, :, start:stop] = F.scaled_dot_product_attention(
            q[:, :, start:stop], key, value, attn_mask=mask)
    return out


def k_dense(q, k, v, centers, band, dropout=0.0, training=False):
    """No mask: the v2ctrl baseline's fused SDPA (reference for what 'fast' looks like)."""
    return F.scaled_dot_product_attention(q, k, v)


KERNELS = {
    "gather": k_gather,
    "offsets": k_offsets,
    "offsets_online": k_offsets_online,
    "union": k_union,
    "dense": k_dense,
}

SHAPES = {
    "tiny": dict(batch=1, heads=4, length=64, memory=96, dim=64, band=4),
    "short": dict(batch=1, heads=4, length=1500, memory=2000, dim=64, band=32),
    "long": dict(batch=1, heads=4, length=6000, memory=8000, dim=64, band=32),
    "huge": dict(batch=1, heads=4, length=12000, memory=12000, dim=64, band=32),
}


def make_inputs(shape, device, seed=0):
    generator = torch.Generator().manual_seed(seed)
    batch, heads, length, memory, dim, band = (
        shape["batch"], shape["heads"], shape["length"], shape["memory"],
        shape["dim"], shape["band"])
    q = torch.randn(batch, heads, length, dim, generator=generator).to(device)
    k = torch.randn(batch, heads, memory, dim, generator=generator).to(device)
    v = torch.randn(batch, heads, memory, dim, generator=generator).to(device)
    # Realistic monotone centres: row r lands around r/memory of the span, one audio token per
    # 8 slots. This is the only property the kernels rely on.
    centers = torch.arange(length, dtype=torch.long) * max(memory * 8 // length, 1) // 8
    centers = centers.clamp(0, memory - 1).view(1, length)
    return q, k, v, centers.to(device), band


def _run(fn, q, k, v, centers, band, backwards):
    if backwards:
        qq = q.detach().requires_grad_(True)
        kk = k.detach().requires_grad_(True)
        vv = v.detach().requires_grad_(True)
        fn(qq, kk, vv, centers, band).square().mean().backward()
    else:
        fn(q.detach(), k.detach(), v.detach(), centers, band)


def time_kernel(fn, q, k, v, centers, band, backwards, warmup, iters, device):
    for _ in range(warmup):
        _run(fn, q, k, v, centers, band, backwards)
    on_cuda = device == "cuda" and torch.cuda.is_available()
    if on_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for _ in range(iters):
        _run(fn, q, k, v, centers, band, backwards)
    if on_cuda:
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) / iters
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if on_cuda else float("nan")
    return elapsed, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shape", action="append", choices=sorted(SHAPES), default=None)
    parser.add_argument("--kernels", default="gather,offsets,offsets_online,union,dense")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--forward-only", action="store_true")
    args = parser.parse_args()

    shapes = args.shape or ["tiny", "short", "long"]
    names = [name.strip() for name in args.kernels.split(",") if name.strip()]
    device = args.device
    print("torch {} device {} backward={}".format(
        torch.__version__, device, not args.forward_only), flush=True)

    for shape_name in shapes:
        shape = SHAPES[shape_name]
        q, k, v, centers, band = make_inputs(shape, device)
        print("\n== {}  B={batch} H={heads} L={length} M={memory} d={dim} band={band}".format(
            shape_name, **shape), flush=True)
        with torch.no_grad():
            reference = KERNELS["gather"](q, k, v, centers, band)
        for name in names:
            fn = KERNELS[name]
            with torch.no_grad():
                error = (fn(q, k, v, centers, band) - reference).abs().max().item()
            try:
                seconds, peak = time_kernel(
                    fn, q, k, v, centers, band, not args.forward_only,
                    args.warmup, args.iters, device)
            except RuntimeError as failure:
                print("  {:16s} failed: {}".format(name, str(failure)[:90]), flush=True)
                continue
            print("  {:16s} {:9.2f} ms   peak {:8.1f} MiB   max|diff| {:.2e}".format(
                name, seconds * 1e3, peak, error), flush=True)


if __name__ == "__main__":
    main()
