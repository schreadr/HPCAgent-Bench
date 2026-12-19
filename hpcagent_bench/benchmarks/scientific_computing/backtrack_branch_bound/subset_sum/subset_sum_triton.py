# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Triton subset-sum count: the reference's dynamic program over reachable sums, one Triton launch per item
(ways'[s] = ways[s] + ways[s - v], double-buffered so an item is used at most once)."""

import torch
import triton
import triton.language as tl

# Autotune Block Size
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 1024}, num_warps=8),
        triton.Config({"BLOCK": 1024}, num_warps=4),
        triton.Config({"BLOCK": 512}, num_warps=4),
        triton.Config({"BLOCK": 256}, num_warps=4),
        triton.Config({"BLOCK": 256}, num_warps=2),
        triton.Config({"BLOCK": 128}, num_warps=2),
    ],
    key=["width"],
    cache_results=True
)

@triton.jit
def add_item_kernel(prev, ways, v, width, BLOCK: tl.constexpr):
    s = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = s < width
    shifted = tl.load(prev + s - v, mask=mask & (s >= v), other=0)
    tl.store(ways + s, tl.load(prev + s, mask=mask) + shifted, mask=mask)


def kernel(items, target, count, N):
    goal = int(target[0])
    width = goal + 1
    prev = torch.zeros(width, dtype=torch.int64)
    prev[0] = 1
    ways = torch.empty_like(prev)
    grid = lambda meta: (triton.cdiv(width, meta["BLOCK"]),)
    for v in items[: int(N)].tolist():
        if v <= goal:
            add_item_kernel[grid](prev, ways, v, width)
            prev, ways = ways, prev
    count[0] = prev[goal].item()
