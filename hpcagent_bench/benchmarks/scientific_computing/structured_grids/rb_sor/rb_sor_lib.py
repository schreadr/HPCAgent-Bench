# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for rb_sor: custom CUDA C++ red-black SOR."""
from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (custom kernel)",
    "api": "two colour half-sweep kernels per sweep, one thread per cell of the colour",
    "fairness": "caveat",
    "caveat": "Plain global-memory sweeps (no shared-memory tiling or temporal blocking); the update weights are folded on the host.",
    "upstream_alt": "",
}


def rb_sor(f: torch.Tensor, u: torch.Tensor, N: int, TSTEPS: int, omega: float) -> None:
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_rb_sor_f32 if u.dtype == torch.float32 else lib.ref_rb_sor_f64
    rc = fn(
        f.data_ptr(),
        u.data_ptr(),
        int(N),
        int(TSTEPS),
        float(omega),
        stream,
    )
    check_rc(lib, rc, "ref_rb_sor")


kernel = rb_sor
