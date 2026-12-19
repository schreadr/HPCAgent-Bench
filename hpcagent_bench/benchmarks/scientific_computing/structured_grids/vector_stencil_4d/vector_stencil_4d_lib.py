# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for vector_stencil_4d: NDHWC Micikevicius 2.5D __shared__ halo CUDA C++."""

from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (Micikevicius 2.5D NDHWC)",
    "api": "NDHWC 2.5D __shared__ halo + register sliding window",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "GT4Py / GridTools / cuDNN F.conv3d",
}


def vector_stencil_4d(
    in_grid: torch.Tensor,
    out_grid: torch.Tensor,
    w_dist: torch.Tensor,
    B: int,
    N: int,
    R: int,
) -> None:
    b_int = int(B)
    n_int = int(N)
    if b_int <= 0 or n_int <= 0:
        return
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = (
        lib.ref_vector_stencil_4d_f32
        if in_grid.dtype == torch.float32
        else lib.ref_vector_stencil_4d_f64
    )
    rc = fn(
        in_grid.data_ptr(),
        out_grid.data_ptr(),
        w_dist.data_ptr(),
        n_int,
        b_int,
        int(R),
        int(in_grid.stride(0)),
        int(in_grid.stride(1)),
        int(in_grid.stride(2)),
        int(in_grid.stride(3)),
        int(out_grid.stride(0)),
        int(out_grid.stride(1)),
        int(out_grid.stride(2)),
        int(out_grid.stride(3)),
        stream,
    )
    check_rc(lib, rc, "ref_vector_stencil_4d")


kernel = vector_stencil_4d