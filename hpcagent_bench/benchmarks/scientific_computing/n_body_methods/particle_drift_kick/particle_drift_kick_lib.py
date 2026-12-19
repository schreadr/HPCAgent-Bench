# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for particle_drift_kick: NVIDIA Thrust/CCCL fused zip_iterator for_each."""

from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "NVIDIA Thrust (CCCL)",
    "api": "thrust::for_each + thrust::zip_iterator",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "PyTorch torch.compile / CuPy ElementwiseKernel",
}


def particle_drift_kick(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    vz: torch.Tensor,
    q: torch.Tensor,
    m: torch.Tensor,
    N: int,
    dt: float = 1.0e-3,
) -> None:
    n_int = int(N)
    if n_int <= 0:
        return
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = (
        lib.ref_particle_drift_kick_f32
        if x.dtype == torch.float32
        else lib.ref_particle_drift_kick_f64
    )
    rc = fn(
        x.data_ptr(),
        y.data_ptr(),
        z.data_ptr(),
        vx.data_ptr(),
        vy.data_ptr(),
        vz.data_ptr(),
        q.data_ptr(),
        m.data_ptr(),
        n_int,
        float(dt),
        stream,
    )
    check_rc(lib, rc, "ref_particle_drift_kick")


kernel = particle_drift_kick