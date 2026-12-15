"""Optimized pure-Triton PageRank: fused 2D-tiled GEMV + CTA partial sums + pure-Triton L1 normalize."""

import torch
import triton
import triton.language as tl


def get_configs():
    return [
        triton.Config({"BLOCK_M": 16, "BLOCK_K": 64}, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_K": 64}, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_K": 128}, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_K": 128}, num_warps=8),
        triton.Config({"BLOCK_M": 8, "BLOCK_K": 64}, num_warps=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_K": 32}, num_warps=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_warps=8),
        triton.Config({"BLOCK_M": 32, "BLOCK_K": 32}, num_warps=4),
    ]


@triton.autotune(configs=get_configs(), key=["N"], cache_results=True)
@triton.jit
def _pagerank_gemv_kernel(
    trans_ptr,
    rank_ptr,
    next_rank_ptr,
    part_sums_ptr,
    n_parts_ptr,
    params_ptr,
    N,
    stride_trans_m,
    stride_trans_k,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DTYPE: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < N

    acc = tl.zeros((BLOCK_M,), dtype=DTYPE)
    stride_m_64 = tl.zeros((), dtype=tl.int64) + stride_trans_m
    stride_k_64 = tl.zeros((), dtype=tl.int64) + stride_trans_k
    offs_m_64 = offs_m.to(tl.int64)

    for k0 in range(0, tl.cdiv(N, BLOCK_K)):
        offs_k = k0 * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < N

        trans_ptrs = trans_ptr + offs_m_64[:, None] * stride_m_64 + offs_k.to(tl.int64)[None, :] * stride_k_64
        trans_tile = tl.load(trans_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)

        rank_tile = tl.load(rank_ptr + offs_k, mask=mask_k, other=0.0)
        acc += tl.sum(trans_tile * rank_tile[None, :], axis=1)

    teleport = tl.load(params_ptr)
    damping = tl.load(params_ptr + 1)
    out = tl.where(mask_m, teleport + damping * acc, 0.0)

    tl.store(next_rank_ptr + offs_m, out, mask=mask_m)
    tl.store(part_sums_ptr + pid_m, tl.sum(out, axis=0))
    if pid_m == 0:
        tl.store(n_parts_ptr, tl.num_programs(axis=0))


@triton.jit
def _pagerank_norm_kernel(
    next_rank_ptr,
    rank_ptr,
    part_sums_ptr,
    n_parts_ptr,
    N,
    BLOCK_N: tl.constexpr,
    BLOCK_S: tl.constexpr,
    DTYPE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    n_parts = tl.load(n_parts_ptr)
    total = tl.zeros((), dtype=DTYPE)
    s_base = tl.arange(0, BLOCK_S)
    for s0 in range(0, tl.cdiv(n_parts, BLOCK_S)):
        s_offs = s0 * BLOCK_S + s_base
        vals = tl.load(part_sums_ptr + s_offs, mask=s_offs < n_parts, other=0.0)
        total += tl.sum(vals, axis=0)

    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    nr = tl.load(next_rank_ptr + offs, mask=mask, other=0.0)
    tl.store(rank_ptr + offs, nr / total, mask=mask)


def kernel(
    trans: torch.Tensor,
    rank: torch.Tensor,
    N: int | None = None,
    damping: float = 0.85,
    max_iterations: int = 100,
):
    if N is None:
        N = trans.shape[0]
    N = int(N)
    max_iterations = int(max_iterations)
    if N <= 0 or max_iterations <= 0:
        return rank

    DTYPE = tl.float32 if trans.dtype == torch.float32 else tl.float64
    teleport = (1.0 - float(damping)) / N
    params = torch.tensor([teleport, float(damping)], dtype=trans.dtype, device=trans.device)

    stride_m = trans.stride(0)
    stride_k = trans.stride(1)

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_M"]),)
    next_rank = torch.empty_like(rank)
    max_parts = triton.cdiv(N, 8)
    part_sums = torch.empty(max_parts, dtype=trans.dtype, device=trans.device)
    n_parts = torch.empty(1, dtype=torch.int32, device=trans.device)
    norm_blocks = triton.cdiv(N, 1024)

    for _ in range(max_iterations):
        _pagerank_gemv_kernel[grid](
            trans,
            rank,
            next_rank,
            part_sums,
            n_parts,
            params,
            N,
            stride_m,
            stride_k,
            DTYPE=DTYPE,
        )
        _pagerank_norm_kernel[(norm_blocks,)](
            next_rank,
            rank,
            part_sums,
            n_parts,
            N,
            BLOCK_N=1024,
            BLOCK_S=1024,
            DTYPE=DTYPE,
            num_warps=4,
        )

    return rank
