# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for force_lj: GPU Gems 3 __shared__-tiled CUDA C++ all-pairs LJ."""

from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (GPU Gems 3 N-Body)",
    "api": "__shared__-tiled all-pairs LJ + SIMT cutoff skip (IEEE non-FMA)",
    "fairness": "exact",
    "caveat": "Uses IEEE non-FMA intrinsics (__fmul_rn/__fadd_rn) for exact parity with Triton enable_fp_fusion=False validation.",
    "upstream_alt": "PyKeOps / LAMMPS (KOKKOS/GPU) / OpenMM",
}


def force_lj(
    pos: torch.Tensor,
    cutoff: float,
    force: torch.Tensor,
    epsilon: float = 1.0,
    sigma: float = 1.0,
) -> None:
    N = int(pos.shape[0])
    if N <= 0:
        return
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_force_lj_f32 if pos.dtype == torch.float32 else lib.ref_force_lj_f64
    rc = fn(
        pos.data_ptr(),
        force.data_ptr(),
        float(cutoff),
        float(epsilon),
        float(sigma),
        N,
        stream,
    )
    check_rc(lib, rc, "ref_force_lj")


kernel = force_lj