# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for warpx_boris_push: Upstream WarpX relativistic Boris CUDA C++ pusher."""

from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (WarpX Boris)",
    "api": "Upstream WarpX relativistic Boris pusher",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "WarpX C++/AMReX / NVIDIA Warp",
}


def warpx_boris_push(
    Bx: torch.Tensor,
    By: torch.Tensor,
    Bz: torch.Tensor,
    Ex: torch.Tensor,
    Ey: torch.Tensor,
    Ez: torch.Tensor,
    ux: torch.Tensor,
    uy: torch.Tensor,
    uz: torch.Tensor,
    dt: float,
    m: float,
    momentum_push_type: int,
    nsteps: int,
    q: float,
) -> None:
    N = int(ux.numel())
    nsteps_int = int(nsteps)
    if N <= 0 or nsteps_int <= 0:
        return
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = (
        lib.ref_warpx_boris_push_f32
        if ux.dtype == torch.float32
        else lib.ref_warpx_boris_push_f64
    )
    rc = fn(
        Bx.data_ptr(),
        By.data_ptr(),
        Bz.data_ptr(),
        Ex.data_ptr(),
        Ey.data_ptr(),
        Ez.data_ptr(),
        ux.data_ptr(),
        uy.data_ptr(),
        uz.data_ptr(),
        float(dt),
        float(m),
        float(q),
        int(momentum_push_type),
        nsteps_int,
        N,
        stream,
    )
    check_rc(lib, rc, "ref_warpx_boris_push")


kernel = warpx_boris_push