# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for icon_one_loop: custom CUDA C++ half-level edge nest."""
from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (custom kernel)",
    "api": "one fused streaming kernel, 3D grid (edge, level, block)",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "",
}


def icon_one_loop(
    vn: torch.Tensor,
    vt: torch.Tensor,
    wgtfac_e: torch.Tensor,
    vn_ie: torch.Tensor,
    z_kin_hor_e: torch.Tensor,
    NB: int,
    NLEV: int,
    NPROMA: int,
) -> None:
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_icon_one_loop_f32 if vn.dtype == torch.float32 else lib.ref_icon_one_loop_f64
    rc = fn(
        vn.data_ptr(),
        vt.data_ptr(),
        wgtfac_e.data_ptr(),
        vn_ie.data_ptr(),
        z_kin_hor_e.data_ptr(),
        int(NB),
        int(NLEV),
        int(NPROMA),
        stream,
    )
    check_rc(lib, rc, "ref_icon_one_loop")


kernel = icon_one_loop
