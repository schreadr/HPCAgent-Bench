# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for cloudsc_init: custom CUDA C++ fused tendency update."""
from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (custom kernel)",
    "api": "one fused elementwise kernel, 4 independent elements per thread",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "",
}


def cloudsc_init(
    pt: torch.Tensor,
    pa: torch.Tensor,
    pq: torch.Tensor,
    pclv: torch.Tensor,
    ptend_t: torch.Tensor,
    ptend_a: torch.Tensor,
    ptend_q: torch.Tensor,
    ptend_cld: torch.Tensor,
    ztp1: torch.Tensor,
    za: torch.Tensor,
    zqx: torch.Tensor,
    KLEV: int,
    KLON: int,
    NCLV: int,
) -> None:
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_cloudsc_init_f32 if pt.dtype == torch.float32 else lib.ref_cloudsc_init_f64
    rc = fn(
        pt.data_ptr(),
        pa.data_ptr(),
        pq.data_ptr(),
        pclv.data_ptr(),
        ptend_t.data_ptr(),
        ptend_a.data_ptr(),
        ptend_q.data_ptr(),
        ptend_cld.data_ptr(),
        ztp1.data_ptr(),
        za.data_ptr(),
        zqx.data_ptr(),
        int(KLEV),
        int(KLON),
        int(NCLV),
        stream,
    )
    check_rc(lib, rc, "ref_cloudsc_init")


kernel = cloudsc_init
