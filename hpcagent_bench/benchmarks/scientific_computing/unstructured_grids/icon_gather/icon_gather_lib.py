# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for icon_gather: ICON CUDA C++ vertical k-fusion + __ldg indirect gather."""

from __future__ import annotations

import ctypes

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (ICON Gather)",
    "api": "Vertical k-fusion + __ldg indirect gather",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "icon4py / GT4Py / PyG torch-scatter",
}


def icon_gather(
    A: torch.Tensor,
    nbr_idx: torch.Tensor,
    nbr_blk: torch.Tensor,
    coef: torch.Tensor,
    out: torch.Tensor,
    out_semi: torch.Tensor,
    nproma: int,
    nlev: int,
    nblks: int,
    nnbr: int,
) -> None:
    if int(nproma) <= 0 or int(nlev) <= 0 or int(nblks) <= 0 or int(nnbr) <= 0:
        return
    if nbr_idx.dtype not in (torch.int32, torch.int64):
        nbr_idx = nbr_idx.to(torch.int64)
    if nbr_blk.dtype != nbr_idx.dtype:
        nbr_blk = nbr_blk.to(nbr_idx.dtype)
    idx_is_i64 = int(nbr_idx.dtype == torch.int64)

    strides = (ctypes.c_int64 * 18)(
        *A.stride(),
        *nbr_idx.stride(),
        *nbr_blk.stride(),
        *coef.stride(),
        *out.stride(),
        *out_semi.stride(),
    )

    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_icon_gather_f32 if A.dtype == torch.float32 else lib.ref_icon_gather_f64
    rc = fn(
        A.data_ptr(),
        nbr_idx.data_ptr(),
        nbr_blk.data_ptr(),
        idx_is_i64,
        coef.data_ptr(),
        out.data_ptr(),
        out_semi.data_ptr(),
        int(nproma),
        int(nlev),
        int(nblks),
        int(nnbr),
        ctypes.addressof(strides),
        stream,
    )
    check_rc(lib, rc, "ref_icon_gather")


kernel = icon_gather