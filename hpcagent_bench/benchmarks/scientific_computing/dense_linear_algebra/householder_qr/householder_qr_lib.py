# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU library reference for householder_qr: PyTorch (cuSOLVER) QR + least
squares.

torch.linalg.qr (cuSOLVER geqrf + ormqr) produces the reduced QR; the
least-squares solution comes from torch.linalg.lstsq on the same factors.
A is a graded output: the reference leaves it in its factored (upper
triangular) state, so the library path writes R's content back over A's
upper triangle and zeros the strictly-lower part, matching the reference's
post-condition layout.
"""

from __future__ import annotations

import torch

LIB_META = {
    "library": "PyTorch / cuSOLVER",
    "api": "torch.linalg.qr (cusolver geqrf) + torch.linalg.lstsq",
    "fairness": "caveat",
    "caveat": (
        "Library QR: Q's column signs may differ from the explicit-reflector "
        "form (a reflector sign flip leaves QR = A intact); x is the same "
        "least-squares solution. R's diagonal may carry negative entries. "
        "A is written back in factored (upper-triangular) form like the "
        "reference, but from a different factorization path."
    ),
    "upstream_alt": "NVIDIA cuSOLVER cusolverDnDgeqrf + Dormqr",
}


def kernel(A: torch.Tensor, b: torch.Tensor, Q: torch.Tensor, R: torch.Tensor,
           x: torch.Tensor, M: int, N: int) -> None:
    QR, RR = torch.linalg.qr(A)
    Q[:] = QR
    R[:] = RR
    sol = torch.linalg.lstsq(A, b.unsqueeze(1)).solution.squeeze(1)
    x[:] = sol
    # A is graded: leave it in the reference's factored state -- upper
    # triangle = R, strictly lower = 0.
    A[:, :] = 0.0
    A[:N, :] = RR



kernel = kernel
