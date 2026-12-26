# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU library reference for portfolio_optimization: PyTorch (cuBLAS) matvec.

risk = sqrt(w^T Sigma w), ret = w^T r -- the same two BLAS-2 products the
NumPy reference computes, on the GPU. All work runs inside the timed hook.
"""

from __future__ import annotations

import torch

LIB_META = {
    "library": "PyTorch / cuBLAS",
    "api": "torch.mv + torch.dot (cublas{S,D}gemv)",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "NVIDIA cuBLAS cublasDgemv",
}


def kernel(cov: torch.Tensor, w: torch.Tensor, r: torch.Tensor,
           risk: torch.Tensor, ret: torch.Tensor) -> None:
    cw = torch.mv(cov, w)
    risk[0] = torch.sqrt(torch.dot(w, cw))
    ret[0] = torch.dot(w, r)



kernel = kernel
