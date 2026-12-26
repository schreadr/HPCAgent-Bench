# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU library reference for eigh_test: PyTorch (cuSOLVER) generalized Hermitian
eigh.

Same algorithm as the NumPy reference: mirror the stored triangle, reduce
through b^(-1/2) built from b's eigendecomposition, diagonalize the reduced
Hermitian matrix with torch.linalg.eigh (cuSOLVER), back-transform, and pin the
per-column phase gauge on the largest-magnitude entry.
"""

from __future__ import annotations

import torch

LIB_META = {
    "library": "PyTorch / cuSOLVER",
    "api": "torch.linalg.eigh (cusolver heevd) + matmuls",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "NVIDIA cuSOLVER cusolverDnZhegv (native generalized)",
}


def _hermitian_from_triangle(m: torch.Tensor, lower: bool) -> torch.Tensor:
    n = m.shape[0]
    row = torch.arange(n, device=m.device).reshape(n, 1)
    col = torch.arange(n, device=m.device).reshape(1, n)
    stored = row >= col if lower else row <= col
    return torch.where(stored, m, torch.conj(m.T))


def kernel(a: torch.Tensor, b: torch.Tensor, wout: torch.Tensor,
           vout: torch.Tensor, lower: bool = False) -> None:
    afull = _hermitian_from_triangle(a, lower)
    bfull = _hermitian_from_triangle(b, lower)
    bw, bu = torch.linalg.eigh(bfull)
    inv_root = 1.0 / torch.sqrt(bw)
    binv_sqrt = (bu * inv_root) @ bu.conj().T
    reduced = binv_sqrt @ afull @ binv_sqrt
    reduced = 0.5 * (reduced + reduced.conj().T)
    w, y = torch.linalg.eigh(reduced)
    v = binv_sqrt @ y
    wout[:] = w.real
    mag = v.real * v.real + v.imag * v.imag
    lead = v[mag.argmax(dim=0), torch.arange(v.shape[1], device=v.device)]
    vout[:] = v * (lead.abs() / lead)



kernel = kernel
