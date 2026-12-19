# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU library reference for lu_solver: unpivoted batched LU in torch.

The CLOUDSC kernel factors and solves KLON independent NCLV x NCLV systems
stored column-major in zqlhs (NCLV, NCLV, KLON) with UNPIVOTED Gaussian
elimination (the systems are strictly diagonally dominant by construction,
so no pivot search is needed). torch.linalg.solve pivots, which would leave
a different factor layout in the graded zqlhs buffer; instead the
elimination, forward substitution, and backward substitution are expressed
as batched torch ops over the KLON axis, reproducing the reference's
unpivoted factor layout exactly.
"""

from __future__ import annotations

import torch

LIB_META = {
    "library": "PyTorch (batched elementwise LU)",
    "api": "batched div/sub over the KLON axis, no pivoting",
    "fairness": "exact",
    "caveat": (
        "Same unpivoted elimination as the reference (inputs are strictly "
        "diagonally dominant); the loop nest is vectorized over the KLON "
        "axis, so results agree to rounding, not bitwise."
    ),
    "upstream_alt": "NVIDIA cuSOLVER cusolverDnZgetrfBatched + getrsBatched",
}


def kernel(zqlhs: torch.Tensor, zqxn: torch.Tensor, NCLV: int, KLON: int) -> None:
    n = int(NCLV)
    # Group 1 -- unpivoted Gaussian elimination, batched over KLON.
    # zqlhs[jn, jm, jl]: eliminate column jn from rows below.
    for jn in range(n - 1):
        # The reference interleaves, per column jm: divide zqlhs[jn, jm, :]
        # by the pivot, THEN rank-1 update the trailing block with the
        # just-divided pivot-row entry and the untouched L column. The
        # update's factor zqlhs[jn, jm, jl] is the POST-divide value, and
        # zqlhs[ik, jn, jl] (the L column) is never divided -- so the whole
        # step is one batched op with the post-divide pivot row.
        pivot_row = zqlhs[jn, jn + 1 :, :] / zqlhs[jn, jn, :].view(1, KLON)
        zqlhs[jn, jn + 1 :, :] = pivot_row
        zqlhs[jn + 1 :, jn + 1 :, :] -= (
            zqlhs[jn + 1 :, jn, :].unsqueeze(1) * pivot_row.unsqueeze(0)
        )
    # Group 2 -- forward substitution.
    for jn in range(1, n):
        for jm in range(jn):
            zqxn[jn, :] -= zqlhs[jm, jn, :] * zqxn[jm, :]
    # Group 3 -- backward substitution, last variable.
    zqxn[n - 1, :] /= zqlhs[n - 1, n - 1, :]
    # Group 4 -- backward substitution, remaining variables.
    for jn in range(n - 2, -1, -1):
        for jm in range(jn + 1, n):
            zqxn[jn, :] -= zqlhs[jm, jn, :] * zqxn[jm, :]
        zqxn[jn, :] /= zqlhs[jn, jn, :]



kernel = kernel
