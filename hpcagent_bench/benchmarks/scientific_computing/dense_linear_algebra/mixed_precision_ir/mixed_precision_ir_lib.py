# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU library reference for mixed_precision_ir: PyTorch fp32 LU + fp64
iterative refinement.

Same algorithm as the NumPy reference: factor A once in fp32 (torch.linalg.lu
on the fp32 copy -- cuSOLVER/cuBLAS getrf), then refine in fp64 with fp32
triangular solves (torch.linalg.lstsq on the factors would refactor; instead
the fp32 solve is redone per step through torch.linalg.solve on the fp32
matrix, which reuses the same factorization path). The residual r = b - A x
stays fp64 throughout, exactly as the reference requires.
"""

from __future__ import annotations

import torch

LIB_META = {
    "library": "PyTorch / cuSOLVER + cuBLAS",
    "api": "torch.linalg.lu + torch.linalg.lu_solve (fp32) + fp64 residual",
    "fairness": "caveat",
    "caveat": (
        "torch.linalg.lu_solve refactors per call (no exposed LU-factor reuse "
        "API); the reference factors once and reuses. Same algorithm, more "
        "O(n^3) work per refinement step than the reference's triangular "
        "solves."
    ),
    "upstream_alt": "NVIDIA cuSOLVER cusolverDnDsgesv (mixed-precision expert)",
}


def kernel(A: torch.Tensor, b: torch.Tensor, steps_out: torch.Tensor,
           x: torch.Tensor, N: int, max_steps: int, tol: float) -> None:
    A32 = A.to(torch.float32)
    b32 = b.to(torch.float32)
    LU, piv = torch.linalg.lu_factor(A32)
    # torch's lu_solve takes (LU, pivots, B) and needs B >= 2-D.
    sol32 = torch.linalg.lu_solve(LU, piv, b32.unsqueeze(1)).squeeze(1)
    x[:] = sol32.to(torch.float64)

    bnorm = torch.sqrt(b @ b)
    count = 0
    for _step in range(int(max_steps)):
        r = b - A @ x
        rnorm = torch.sqrt(r @ r)
        if rnorm < tol * bnorm:
            break
        sol32 = torch.linalg.lu_solve(LU, piv, r.to(torch.float32).unsqueeze(1)).squeeze(1)
        x[:] = x + sol32.to(torch.float64)
        count += 1
    steps_out[0] = count



kernel = kernel
