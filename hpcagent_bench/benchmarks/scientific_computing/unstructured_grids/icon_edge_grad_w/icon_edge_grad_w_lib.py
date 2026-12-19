# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for icon_edge_grad_w: ICON CUDA C++ 2D (k, edge) tile + __ldg gathers."""

from __future__ import annotations

import ctypes

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (ICON Edge Grad)",
    "api": "2D (k, edge) tile + __ldg indirect gathers",
    "fairness": "exact",
    "caveat": "",
    "upstream_alt": "icon4py / GT4Py",
}


def icon_edge_grad_w(
    w: torch.Tensor,
    z_w_v: torch.Tensor,
    cell_idx: torch.Tensor,
    cell_blk: torch.Tensor,
    vert_idx: torch.Tensor,
    vert_blk: torch.Tensor,
    vn_ie: torch.Tensor,
    z_vt_ie: torch.Tensor,
    inv_dual: torch.Tensor,
    inv_primal: torch.Tensor,
    tangent: torch.Tensor,
    z_v_grad_w: torch.Tensor,
    nproma: int,
    nlev: int,
    nblks_c: int,
    nblks_e: int,
    nblks_v: int,
) -> None:
    if int(nproma) <= 0 or int(nlev) <= 0 or int(nblks_e) <= 0:
        return
    if cell_idx.dtype not in (torch.int32, torch.int64):
        cell_idx = cell_idx.to(torch.int64)
    idx_dtype = cell_idx.dtype
    if cell_blk.dtype != idx_dtype:
        cell_blk = cell_blk.to(idx_dtype)
    if vert_idx.dtype != idx_dtype:
        vert_idx = vert_idx.to(idx_dtype)
    if vert_blk.dtype != idx_dtype:
        vert_blk = vert_blk.to(idx_dtype)
    idx_is_i64 = int(idx_dtype == torch.int64)

    strides = (ctypes.c_int64 * 33)(
        *w.stride(),
        *z_w_v.stride(),
        *vn_ie.stride(),
        *z_vt_ie.stride(),
        *z_v_grad_w.stride(),
        *inv_dual.stride(),
        *inv_primal.stride(),
        *tangent.stride(),
        *cell_idx.stride(),
        *cell_blk.stride(),
        *vert_idx.stride(),
        *vert_blk.stride(),
    )

    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = (
        lib.ref_icon_edge_grad_w_f32
        if w.dtype == torch.float32
        else lib.ref_icon_edge_grad_w_f64
    )
    rc = fn(
        w.data_ptr(),
        z_w_v.data_ptr(),
        cell_idx.data_ptr(),
        cell_blk.data_ptr(),
        vert_idx.data_ptr(),
        vert_blk.data_ptr(),
        idx_is_i64,
        vn_ie.data_ptr(),
        z_vt_ie.data_ptr(),
        inv_dual.data_ptr(),
        inv_primal.data_ptr(),
        tangent.data_ptr(),
        z_v_grad_w.data_ptr(),
        int(nproma),
        int(nlev),
        int(nblks_e),
        ctypes.addressof(strides),
        stream,
    )
    check_rc(lib, rc, "ref_icon_edge_grad_w")


kernel = icon_edge_grad_w