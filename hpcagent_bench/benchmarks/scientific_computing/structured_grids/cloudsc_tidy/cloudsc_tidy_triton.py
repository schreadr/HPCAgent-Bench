import itertools
import triton
import triton.language as tl

_PTSPHY  = 50.0
_RALVDCP = 2489.0792795374246
_RALSDCP = 2821.2152982440934


RLMIN    = tl.constexpr(1.0e-8)
RAMIN    = tl.constexpr(1.0e-8)
ZQTMST   = tl.constexpr(1.0 / _PTSPHY)
K_LIQ    = tl.constexpr(_RALVDCP / _PTSPHY)
K_ICE    = tl.constexpr(_RALSDCP / _PTSPHY)

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": b}, num_warps=w)
        for b, w in itertools.product([128, 64, 32, 16, 8], [1, 2, 4, 8])
    ],
    key=["N"],
    restore_value=["zqx_l_ptr", "zqx_i_ptr", "zqx_v_ptr", "za_ptr", "ptend_q_ptr", "ptend_t_ptr"],
    cache_results=True,
)
@triton.jit
def _kernel(zqx_l_ptr, zqx_i_ptr, zqx_v_ptr, za_ptr, ptend_q_ptr, ptend_t_ptr, N, BLOCK_SIZE: tl.constexpr):
    dtype = zqx_l_ptr.dtype.element_ty
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    zqx_l = tl.load(zqx_l_ptr + offs, mask=mask, other=0.0)
    zqx_i = tl.load(zqx_i_ptr + offs, mask=mask, other=0.0)
    zqx_v = tl.load(zqx_v_ptr + offs, mask=mask, other=0.0)
    za = tl.load(za_ptr + offs, mask=mask, other=0.0)
    ptend_q = tl.load(ptend_q_ptr + offs, mask=mask, other=0.0)
    ptend_t = tl.load(ptend_t_ptr + offs, mask=mask, other=0.0)

    total = zqx_l + zqx_i
    tidy = (total < tl.full((), RLMIN, dtype)) | (za < tl.full((), RAMIN, dtype))

    ptend_q = tl.where(tidy, tl.fma(total, tl.full((), ZQTMST, dtype), ptend_q), ptend_q)
    ptend_t = tl.where(
        tidy,
        tl.fma(zqx_i, -tl.full((), K_ICE, dtype), tl.fma(zqx_l, -tl.full((), K_LIQ, dtype), ptend_t)),
        ptend_t,
    )
    zqx_v = tl.where(tidy, zqx_v + total, zqx_v)

    zqx_l = tl.where(tidy, 0.0, zqx_l)
    zqx_i = tl.where(tidy, 0.0, zqx_i)
    za = tl.where(tidy, 0.0, za)

    tl.store(zqx_l_ptr + offs, zqx_l, mask=mask)
    tl.store(zqx_i_ptr + offs, zqx_i, mask=mask)
    tl.store(zqx_v_ptr + offs, zqx_v, mask=mask)
    tl.store(za_ptr + offs, za, mask=mask)
    tl.store(ptend_q_ptr + offs, ptend_q, mask=mask)
    tl.store(ptend_t_ptr + offs, ptend_t, mask=mask)


def cloudsc_tidy(zqx_l, zqx_i, zqx_v, za, ptend_q, ptend_t, KLEV, KLON):
    N = KLEV * KLON
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    _kernel[grid](zqx_l, zqx_i, zqx_v, za, ptend_q, ptend_t, N)
