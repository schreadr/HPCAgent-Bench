# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for cloudsc_tidy: custom CUDA C++ small-cloud cleanup."""
from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (custom kernel)",
    "api": "one fused in-place elementwise kernel, 4 independent elements per thread",
    "fairness": "caveat",
    "caveat": "Cells that are not tidied are not written; Triton stores all six arrays for every cell.",
    "upstream_alt": "",
}


def cloudsc_tidy(
    zqx_l: torch.Tensor,
    zqx_i: torch.Tensor,
    zqx_v: torch.Tensor,
    za: torch.Tensor,
    ptend_q: torch.Tensor,
    ptend_t: torch.Tensor,
    KLEV: int,
    KLON: int,
) -> None:
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_cloudsc_tidy_f32 if zqx_l.dtype == torch.float32 else lib.ref_cloudsc_tidy_f64
    rc = fn(
        zqx_l.data_ptr(),
        zqx_i.data_ptr(),
        zqx_v.data_ptr(),
        za.data_ptr(),
        ptend_q.data_ptr(),
        ptend_t.data_ptr(),
        int(KLEV) * int(KLON),
        stream,
    )
    check_rc(lib, rc, "ref_cloudsc_tidy")


kernel = cloudsc_tidy
