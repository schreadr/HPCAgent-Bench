# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU library reference for comet_int4_gemm: float64 matmuls on popcount
planes.

Same algorithm as the NumPy reference: unpack the 2-bit CCC codes into the
cnt_1/cnt_0 planes (bit ops on the int8 storage), then four matmuls
(li0@rj0.T, li0@rj1.T, li1@rj0.T, li1@rj1.T) fill the 2x2 output blocks.
torch has no integer GEMM on CUDA (addmm_cuda is unimplemented for int32/
int64), so the planes run through cuBLAS float64 GEMM instead: the entries
are 0..2 and the sums are far below 2^53, so the float64 result is exact
and casts back to int32 without loss.
"""

from __future__ import annotations

import torch

LIB_META = {
    "library": "PyTorch / cuBLAS float64 GEMM",
    "api": "4x torch.matmul on float64 popcount planes, cast back to int32",
    "fairness": "exact",
    "caveat": (
        "No integer GEMM exists on CUDA in torch; the 0/1/2-valued planes go "
        "through float64 cuBLAS, which is exact for these magnitudes."
    ),
    "upstream_alt": "NVIDIA cutlass int4 tensor-core GEMM (CoMet tc_solve)",
}


def kernel(codes_left: torch.Tensor, codes_right: torch.Tensor,
           out: torch.Tensor) -> None:
    li1 = (codes_left & 1).to(torch.float64) + ((codes_left >> 1) & 1).to(torch.float64)
    li0 = 2.0 - li1
    rj1 = (codes_right & 1).to(torch.float64) + ((codes_right >> 1) & 1).to(torch.float64)
    rj0 = 2.0 - rj1

    out[:, :, 0, 0] = (li0 @ rj0.T).to(torch.int32)
    out[:, :, 0, 1] = (li0 @ rj1.T).to(torch.int32)
    out[:, :, 1, 0] = (li1 @ rj0.T).to(torch.int32)
    out[:, :, 1, 1] = (li1 @ rj1.T).to(torch.int32)



kernel = kernel
