# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for cloudsc_liq_ice_frac: custom CUDA C++ liquid / ice partition."""
from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (custom kernel)",
    "api": "one fused elementwise kernel, 4 independent elements per thread",
    "fairness": "exact",
    "caveat": "The division runs only in cells that hold condensate; Triton evaluates it in every cell.",
    "upstream_alt": "",
}


def cloudsc_liq_ice_frac(
    zqx_l: torch.Tensor,
    zqx_i: torch.Tensor,
    za: torch.Tensor,
    zli: torch.Tensor,
    zliqfrac: torch.Tensor,
    zicefrac: torch.Tensor,
    KLEV: int,
    KLON: int,
) -> None:
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_cloudsc_liq_ice_frac_f32 if zqx_l.dtype == torch.float32 else lib.ref_cloudsc_liq_ice_frac_f64
    rc = fn(
        zqx_l.data_ptr(),
        zqx_i.data_ptr(),
        za.data_ptr(),
        zli.data_ptr(),
        zliqfrac.data_ptr(),
        zicefrac.data_ptr(),
        int(KLEV) * int(KLON),
        stream,
    )
    check_rc(lib, rc, "ref_cloudsc_liq_ice_frac")


kernel = cloudsc_liq_ice_frac
