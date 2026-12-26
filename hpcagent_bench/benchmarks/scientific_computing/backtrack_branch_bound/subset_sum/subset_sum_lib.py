# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU library reference for subset_sum: torch DP over reachable sums.

Same algorithm as the NumPy reference: count subsets by dynamic programming
over reachable sums (ways[s] = number of subsets totaling s), one torch
kernel per item on the GPU. The per-item update is a shifted add; torch
refuses the in-place form when source and destination slices overlap, so
the add reads a clone of the source slice (the clone is the only extra
work; the recurrence itself is unchanged).
"""

from __future__ import annotations

import torch

LIB_META = {
    "library": "PyTorch (vectorized DP)",
    "api": "torch.add on shifted slices, one kernel per item",
    "fairness": "exact",
    "caveat": (
        "Same DP recurrence; the descending scalar loop becomes one shifted "
        "add per item. torch forbids overlapping in-place slices, so the "
        "source slice is cloned first (integer adds, exact)."
    ),
    "upstream_alt": "",
}


def kernel(items: torch.Tensor, target: torch.Tensor, count: torch.Tensor,
           N: int) -> None:
    goal = int(target[0])
    ways = torch.zeros(goal + 1, dtype=torch.int64, device=items.device)
    ways[0] = 1
    for d in range(int(N)):
        v = int(items[d])
        if v <= goal:
            ways[v:] += ways[: goal + 1 - v].clone()
    count[0] = ways[goal]



kernel = kernel
