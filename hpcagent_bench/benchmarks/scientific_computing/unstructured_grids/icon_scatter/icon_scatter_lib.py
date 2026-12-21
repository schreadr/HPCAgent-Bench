# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for icon_scatter: ICON CUDA C++ vertical k-fusion + direct hardware RED.ADD atomics."""

from __future__ import annotations

import ctypes

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (ICON Scatter)",
    "api": "Vertical k-fusion + direct hardware RED.ADD atomics + __ldcs",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "icon4py / GT4Py / PyG torch-scatter / CuPy scatter_add",
}


def icon_scatter(
    val: torch.Tensor,
    nbr_idx: torch.Tensor,
    nbr_blk: torch.Tensor,
    out: torch.Tensor,
    out_semi: torch.Tensor,
    nlev: int,
    nnbr: int,
) -> None:
    nblks = int(val.shape[0])
    nproma = int(val.shape[2])
    if nblks <= 0 or int(nlev) <= 0 or nproma <= 0 or int(nnbr) <= 0:
        return
    if nbr_idx.dtype not in (torch.int32, torch.int64):
        nbr_idx = nbr_idx.to(torch.int64)
    if nbr_blk.dtype != nbr_idx.dtype:
        nbr_blk = nbr_blk.to(nbr_idx.dtype)
    idx_is_i64 = int(nbr_idx.dtype == torch.int64)

    strides = (ctypes.c_int64 * 14)(
        *val.stride(),
        *nbr_idx.stride(),
        *nbr_blk.stride(),
        *out.stride(),
        int(out_semi.stride(1)),
        int(out_semi.stride(2)),
    )

    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_icon_scatter_f32 if val.dtype == torch.float32 else lib.ref_icon_scatter_f64
    rc = fn(
        val.data_ptr(),
        nbr_idx.data_ptr(),
        nbr_blk.data_ptr(),
        idx_is_i64,
        out.data_ptr(),
        out_semi.data_ptr(),
        nblks,
        int(nlev),
        nproma,
        int(nnbr),
        ctypes.addressof(strides),
        stream,
    )
    check_rc(lib, rc, "ref_icon_scatter")


kernel = icon_scatter
