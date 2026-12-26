# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for lavamd: Upstream Rodinia CUDA C++ lavaMD (1 CTA/box + __shared__)."""

from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "CUDA C++ (Rodinia lavaMD)",
    "api": "1 CTA/box + __shared__ neighbor-box staging (exp2)",
    "fairness": "exact",
    "caveat": "Canonical Rodinia CUDA kernel; omits Triton wrapper's per-call GPU->CPU .item() input-validation sync.",
    "upstream_alt": "Rodinia CUDA lavaMD",
}


def lavamd(
    alpha: float,
    box_offsets: torch.Tensor,
    neighbor_counts: torch.Tensor,
    neighbor_list: torch.Tensor,
    rv: torch.Tensor,
    qv: torch.Tensor,
    fv: torch.Tensor,
) -> None:
    n_boxes = int(box_offsets.shape[0])
    if n_boxes <= 0:
        return
    n_particles = int(rv.shape[0])
    ppb = n_particles // n_boxes
    if ppb <= 0:
        return
    width = int(neighbor_list.shape[1])

    if box_offsets.dtype not in (torch.int32, torch.int64):
        box_offsets = box_offsets.to(torch.int64)
    idx_dtype = box_offsets.dtype
    if neighbor_counts.dtype != idx_dtype:
        neighbor_counts = neighbor_counts.to(idx_dtype)
    if neighbor_list.dtype != idx_dtype:
        neighbor_list = neighbor_list.to(idx_dtype)
    if not neighbor_list.is_contiguous():
        neighbor_list = neighbor_list.contiguous()
    idx_is_i64 = int(idx_dtype == torch.int64)

    lib = get_cuda_lib()
    stream = int(torch.cuda.current_stream().cuda_stream)
    fn = lib.ref_lavamd_f32 if rv.dtype == torch.float32 else lib.ref_lavamd_f64
    rc = fn(
        rv.data_ptr(),
        qv.data_ptr(),
        fv.data_ptr(),
        box_offsets.data_ptr(),
        neighbor_counts.data_ptr(),
        neighbor_list.data_ptr(),
        idx_is_i64,
        float(alpha),
        n_boxes,
        ppb,
        width,
        stream,
    )
    check_rc(lib, rc, "ref_lavamd")


kernel = lavamd