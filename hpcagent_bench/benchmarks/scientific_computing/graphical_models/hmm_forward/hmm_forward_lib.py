# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library reference for hmm_forward: NVIDIA cuBLAS GEMV + CUB Sum (zero host sync)."""

from __future__ import annotations

import torch

from lib_references.cuda_binding import check_rc, get_cuda_lib

LIB_META = {
    "library": "NVIDIA cuBLAS + CUB",
    "api": "cublas{S,D}gemv + cub::DeviceReduce::Sum",
    "fairness": "exact",
    "caveat": "Sequential T-1 cuBLAS GEMV + CUB reduction (reads trans T-1x, zero host sync) vs. bidirectional Triton.",
    "upstream_alt": "Pomegranate DenseHMM / Dynamax (JAX)",
}


def hmm_forward(
    init: torch.Tensor,
    trans: torch.Tensor,
    emit: torch.Tensor,
    obs: torch.Tensor,
    loglik: torch.Tensor,
    T: int,
) -> None:
    lib = get_cuda_lib()
    if not trans.is_contiguous():
        trans = trans.contiguous()
    stream = int(torch.cuda.current_stream().cuda_stream)
    N = int(trans.shape[0])
    obs_is_i64 = int(obs.dtype == torch.int64)
    if obs.dtype not in (torch.int32, torch.int64):
        obs = obs.to(torch.int64)
        obs_is_i64 = 1

    same_ll_dtype = loglik.dtype == init.dtype
    ll_buf = loglik if same_ll_dtype else torch.empty(1, dtype=init.dtype, device=init.device)

    fn = lib.ref_hmm_forward_f32 if init.dtype == torch.float32 else lib.ref_hmm_forward_f64
    rc = fn(
        init.data_ptr(),
        trans.data_ptr(),
        emit.data_ptr(),
        obs.data_ptr(),
        obs_is_i64,
        ll_buf.data_ptr(),
        N,
        int(T),
        int(init.stride(0)),
        int(obs.stride(0)),
        int(emit.stride(0)),
        int(emit.stride(1)),
        stream,
    )
    check_rc(lib, rc, "ref_hmm_forward")
    if not same_ll_dtype:
        loglik[0] = ll_buf[0].to(loglik.dtype)


kernel = hmm_forward