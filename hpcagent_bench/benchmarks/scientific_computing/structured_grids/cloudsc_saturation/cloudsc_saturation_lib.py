# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for cloudsc_saturation: custom CUDA C++ saturation humidity."""
from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (custom kernel)",
    "api": "one fused elementwise kernel (exp2f, __fdividef), 4 independent elements per thread",
    "fairness": "caveat",
    "caveat": "float32 divisions are __fdividef and exp is exp2f, the same approximations Triton compiles to; the algebra is the Triton kernel's.",
    "upstream_alt": "",
}


def cloudsc_saturation(
    ztp1: torch.Tensor,
    pap: torch.Tensor,
    zfoealfa: torch.Tensor,
    zfoeewmt: torch.Tensor,
    zqsmix: torch.Tensor,
    zfoeew: torch.Tensor,
    zqsice: torch.Tensor,
    zfoeeliqt: torch.Tensor,
    zqsliq: torch.Tensor,
    KLEV: int,
    KLON: int,
) -> None:
    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_cloudsc_saturation_f32 if ztp1.dtype == torch.float32 else lib.ref_cloudsc_saturation_f64
    rc = fn(
        ztp1.data_ptr(),
        pap.data_ptr(),
        zfoealfa.data_ptr(),
        zfoeewmt.data_ptr(),
        zqsmix.data_ptr(),
        zfoeew.data_ptr(),
        zqsice.data_ptr(),
        zfoeeliqt.data_ptr(),
        zqsliq.data_ptr(),
        int(KLEV) * int(KLON),
        stream,
    )
    check_rc(lib, rc, "ref_cloudsc_saturation")


kernel = cloudsc_saturation
