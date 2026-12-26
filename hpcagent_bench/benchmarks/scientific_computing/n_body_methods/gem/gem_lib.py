# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for gem: GPU Gems 3 __shared__-tiled CUDA C++ screened Coulomb sum."""

from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (GPU Gems 3 N-Body)",
    "api": "__shared__-tiled screened Coulomb (rsqrt + exp2)",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "PyKeOps / JAX jax.jit",
}


def gem(
    pos: torch.Tensor,
    apos: torch.Tensor,
    charge: torch.Tensor,
    kappa: float,
    diel: float,
    phi: torch.Tensor,
    npoints: int,
) -> None:
    npts = int(npoints)
    natoms = int(apos.shape[0])
    if npts <= 0:
        return
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_gem_f32 if pos.dtype == torch.float32 else lib.ref_gem_f64
    rc = fn(
        pos.data_ptr(),
        apos.data_ptr(),
        charge.data_ptr(),
        phi.data_ptr(),
        float(kappa),
        float(diel),
        npts,
        natoms,
        stream,
    )
    check_rc(lib, rc, "ref_gem")


kernel = gem