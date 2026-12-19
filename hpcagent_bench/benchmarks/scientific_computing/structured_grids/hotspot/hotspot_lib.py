# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for hotspot: custom CUDA C++ thermal stencil."""
from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (custom kernel)",
    "api": "one 2D-block stencil kernel per iteration, ping-pong with a scratch grid",
    "fairness": "caveat",
    "caveat": "Plain global-memory stencil (no shared-memory tiling or temporal blocking); the update weights are folded on the host.",
    "upstream_alt": "",
}


def hotspot(
    temp: torch.Tensor,
    power: torch.Tensor,
    niter: int,
    cx: float,
    cy: float,
    cz: float,
    cpow: float,
    amb: float,
    T: torch.Tensor,
) -> None:
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_hotspot_f32 if temp.dtype == torch.float32 else lib.ref_hotspot_f64
    rc = fn(
        temp.data_ptr(),
        power.data_ptr(),
        T.data_ptr(),
        int(temp.shape[0]),
        int(niter),
        float(cx),
        float(cy),
        float(cz),
        float(cpow),
        float(amb),
        stream,
    )
    check_rc(lib, rc, "ref_hotspot")


kernel = hotspot
