"""Optimized Triton SeisSol ADER-DG Tall-Skinny Batched GEMM (`Q += I @ star`, precision-generic)."""

import torch
import triton
import triton.language as tl


def get_configs():
    return [
        triton.Config({"BLOCK_M": 128}, num_warps=4),
        triton.Config({"BLOCK_M": 64}, num_warps=4),
        triton.Config({"BLOCK_M": 256}, num_warps=8),
        triton.Config({"BLOCK_M": 128}, num_warps=8),
        triton.Config({"BLOCK_M": 64}, num_warps=2),
        triton.Config({"BLOCK_M": 256}, num_warps=4),
    ]


@triton.autotune(configs=get_configs(), key=["R"], cache_results=True, restore_value=["Q_ptr"])
@triton.jit
def _seissol_gemm_kernel(
    Q_ptr,
    I_ptr,
    star_ptr,
    R,
    stride_qm,
    stride_qn,
    stride_im,
    stride_ik,
    stride_stark,
    stride_starn,
    BLOCK_M: tl.constexpr,
    DTYPE: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, 16)

    mask_m = offs_m < R
    mask_n = offs_n < 9
    offs_m_64 = offs_m.to(tl.int64)

    q_ptrs = Q_ptr + offs_m_64[:, None] * stride_qm + offs_n[None, :] * stride_qn
    q_mask = mask_m[:, None] & mask_n[None, :]
    q_tile = tl.load(q_ptrs, mask=q_mask, other=0.0)

    if IS_FP64:
        acc = tl.zeros((BLOCK_M, 16), dtype=DTYPE)
        for k in range(0, 9):
            i_col = tl.load(I_ptr + offs_m_64 * stride_im + k * stride_ik, mask=mask_m, other=0.0)
            s_row = tl.load(star_ptr + k * stride_stark + offs_n * stride_starn, mask=mask_n, other=0.0)
            acc += i_col[:, None] * s_row[None, :]
        q_tile += acc
    else:
        offs_k = tl.arange(0, 16)
        mask_k = offs_k < 9
        i_ptrs = I_ptr + offs_m_64[:, None] * stride_im + offs_k[None, :] * stride_ik
        i_tile = tl.load(i_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)

        star_ptrs = star_ptr + offs_k[:, None] * stride_stark + offs_n[None, :] * stride_starn
        star_tile = tl.load(star_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)

        prod = tl.dot(i_tile, star_tile, out_dtype=DTYPE, input_precision="ieee")
        q_tile += prod

    tl.store(q_ptrs, q_tile, mask=q_mask)


def kernel(Q: torch.Tensor, I: torch.Tensor, star: torch.Tensor):
    batch = I.shape[0]
    nb = I.shape[1]
    R = int(batch * nb)
    if R <= 0:
        return Q

    stride_qm = 9
    stride_qn = 1
    stride_im = 9
    stride_ik = 1
    stride_stark = star.stride(0)
    stride_starn = star.stride(1)

    is_fp64 = Q.dtype == torch.float64
    DTYPE = tl.float64 if is_fp64 else tl.float32

    grid = lambda meta: (triton.cdiv(R, meta["BLOCK_M"]),)
    _seissol_gemm_kernel[grid](
        Q,
        I,
        star,
        R,
        stride_qm,
        stride_qn,
        stride_im,
        stride_ik,
        stride_stark,
        stride_starn,
        DTYPE=DTYPE,
        IS_FP64=is_fp64,
    )
    return Q
