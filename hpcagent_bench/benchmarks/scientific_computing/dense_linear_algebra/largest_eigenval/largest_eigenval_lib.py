# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU library reference for largest_eigenval: PyTorch (cuSOLVER) eigvalsh/eigh.

The largest-magnitude eigenvalue of the symmetric matrix and its unit
eigenvector, signed so its largest-magnitude component is positive -- the same
result the NumPy reference's np.linalg.eigh + select produces, via torch's
symmetric eigensolver (cuSOLVER syevd on GPU).
"""

from __future__ import annotations

import torch

LIB_META = {
    "library": "PyTorch / cuSOLVER",
    "api": "torch.linalg.eigh (cusolver syevd)",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "NVIDIA cuSOLVER cusolverDnDsyevd",
}


def kernel(a: torch.Tensor, wmax: torch.Tensor, vmax: torch.Tensor) -> None:
    w, v = torch.linalg.eigh(a)
    idx = int(torch.argmax(w.abs()))
    wmax[0] = w[idx]
    col = v[:, idx]
    lead = int(torch.argmax(col.abs()))
    sign = 1.0 if col[lead] >= 0.0 else -1.0
    vmax[:] = sign * col



kernel = kernel
