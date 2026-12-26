"""Chebyshev subspace filter with the eighth-order periodic Hamiltonian stencil, one vector at a time inside L2.

The k vectors are independent, so _split stores each one as its own (x, y, z) field and _filter takes one vector through
every degree before the next; a vector's fields fit in L2, so only its input and result stream from DRAM. Within a
vector the x axis is cut into slabs: a slab runs all degrees before the next slab starts, its bounds moving by the
stencil radius per degree so that it only reads values that exist and are still needed. Two fields are enough, as a
degree overwrites the one before the last. _filter is one cooperative launch with a grid barrier after each degree.

Fields carry four border cells in y and z that mirror the opposite side, so all in-plane neighbours lie at fixed
offsets, and rows are padded to groups of four, which a thread loads and stores at once. The stencil's scale and shift
are folded into its weights. All arithmetic runs in the data's precision, as the reference's does: fp64 coefficients
would promote every float32 stencil operation to fp64, which consumer GPUs issue at 1/64 rate.
"""

import numpy as np
import torch
import triton
import triton.language as tl

from hpcagent_bench.support.helpers.triton_utilities import grid_sync, persistent_zeros

_FIRST, _SLAB, _CHUNK = 81, 24, 12  # x planes of the first slab, of the others, and of one unit of work


# The field is overwritten (JOIN: X is), never read, so trials need no restore.
@triton.autotune(
    configs=[triton.Config({"TZ": tz}, num_warps=w) for tz, w in [(32, 8), (32, 4), (64, 8)]],
    key=["N", "K", "JOIN"],
    cache_results=True,
)
@triton.jit
def _split(X, U, N: tl.constexpr, K: tl.constexpr, PZ: tl.constexpr, TK: tl.constexpr, JOIN: tl.constexpr,
           TZ: tl.constexpr):  # fmt: skip
    """X[x, y, z, k] -> U[k, x, y, z] with its border cells (JOIN: back, without them)."""
    NZ: tl.constexpr = (N * N * N + TZ - 1) // TZ
    pid = tl.program_id(0)
    i = (pid % NZ) * TZ + tl.arange(0, TZ)[:, None]
    k = (pid // NZ) * TK + tl.arange(0, TK)[None, :]
    m = (i < N * N * N) & (k < K)
    x, y, z = i // (N * N), i // N % N, i % N
    a = X + i.to(tl.int64) * K + k
    b = U + (k.to(tl.int64) * (N * (N + 8) * PZ) + ((x * (N + 8) + y + 4) * PZ + z + 4))
    if JOIN:
        tl.store(a, tl.load(b, mask=m), mask=m)
    else:
        v = tl.load(a, mask=m)
        tl.store(b, v, mask=m)
        tl.store(b + N * PZ, v, mask=m & (y < 4))
        tl.store(b - N * PZ, v, mask=m & (y >= N - 4))
        tl.store(b + N, v, mask=m & (z < 4))
        tl.store(b - N, v, mask=m & (z >= N - 4))


@triton.jit
def _quad(p, L: tl.constexpr):  # the four values at each lane's aligned pointer, by one load
    even, odd = tl.split(tl.reshape(tl.load(p[:, None] + tl.arange(0, 4)[None, :]), (L, 2, 2)))
    (c0, c2), (c1, c3) = tl.split(even), tl.split(odd)
    return (c0, c1, c2, c3)


@triton.jit
def _y_neighbours(p, PZ: tl.constexpr, L: tl.constexpr):
    out = ()
    for d in tl.static_range(1, 5):
        out = out + (_quad(p + d * PZ, L), _quad(p - d * PZ, L))
    return out


@triton.jit
def _store(p, c, y, zq, m, N: tl.constexpr, PZ: tl.constexpr, L: tl.constexpr):
    """Stores the quad c at p and at the border cells that mirror it; the last quad of a row may pass its end."""
    q = tl.arange(0, 4)[None, :]
    v = tl.reshape(tl.join(tl.join(c[0], c[2]), tl.join(c[1], c[3])), (L, 4))
    a, inside = p[:, None] + q, m[:, None] & ((4 * zq)[:, None] + q < N)
    tl.store(a, v, mask=inside)
    tl.store(a + N * PZ, v, mask=inside & (y < 4)[:, None])
    tl.store(a - N * PZ, v, mask=inside & (y >= N - 4)[:, None])
    for i in tl.static_range(4):
        z = 4 * zq + i
        tl.store(p + N + i, c[i], mask=m & (zq == 0))
        tl.store(p - N + i, c[i], mask=m & (z >= N - 4) & (z < N))


@triton.jit
def _stencil(p, near, rows, w, pot, scale, diag, L: tl.constexpr):
    """The scaled and shifted Hamiltonian on a quad: rows holds its x - 4 .. x + 4 planes, near its y neighbours."""
    c = rows[4]
    z = _quad(p - 4, L) + c + _quad(p + 4, L)
    out = ()
    for i in tl.static_range(4):
        acc = (pot[i] * scale + diag) * c[i]
        for d in tl.static_range(1, 5):
            pair_x, pair_y = rows[4 + d][i] + rows[4 - d][i], near[2 * d - 2][i] + near[2 * d - 1][i]
            acc += w[d - 1] * ((pair_x + pair_y) + (z[4 + i + d] + z[4 + i - d]))
        out = out + (acc,)
    return out


# restore_value: the fields are filtered in place. PER_SM programs of L quads must all fit on the GPU at once.
@triton.autotune(
    # Best-first (XL float32).
    configs=[triton.Config({"L": n, "PER_SM": p}, num_warps=w)
             for n, w, p in [(256, 8, 2), (128, 4, 2), (256, 8, 1), (128, 4, 1)]],
    key=["N", "K", "M"],
    restore_value=["U"],
    cache_results=True,
)
@triton.jit
def _filter(U, vloc, coef, barrier, sms, N: tl.constexpr, K: tl.constexpr, M: tl.constexpr, PZ: tl.constexpr,
            FIRST: tl.constexpr, SLAB: tl.constexpr, SLABS: tl.constexpr, CHUNK: tl.constexpr, L: tl.constexpr,
            PER_SM: tl.constexpr):  # fmt: skip
    """Degrees 1 .. M of every vector. Even degrees overwrite the vector's own field (degree 0), odd ones field K, or
    K + k if M is odd, as the result must then outlive the vector."""
    PLANE: tl.constexpr = (N + 8) * PZ
    NQ: tl.constexpr = (N + 3) // 4  # quads per row
    TILES: tl.constexpr = (N * NQ + L - 1) // L
    pid, programs = tl.program_id(0), tl.num_programs(0)
    # Programs pid and pid + sms share an SM: neighbouring tiles, so they share halo rows in its L1.
    first = pid % sms * (programs // sms) + pid // sms
    for k in range(K):
        other = K + k * (M % 2)
        for slab in range(SLABS):
            for t in range(1, M + 1):
                back = 4 * (t - 1)
                if SLABS == 1:
                    lo, hi = back * 0, back * 0 + N
                else:  # the first slab shrinks on both sides, the next ones lean back, the last one closes the ring
                    lo, hi = FIRST + (slab - 1) * SLAB - back, FIRST + slab * SLAB - back
                    if slab == 0:
                        lo = back
                    if slab == SLABS - 1:
                        hi = N + back
                odd = t % 2 == 1
                cur = U + tl.where(odd, k, other).to(tl.int64) * (N * PLANE)
                dst = U + tl.where(odd, other, k).to(tl.int64) * (N * PLANE)
                f = coef + 8 * t
                w = (tl.load(f), tl.load(f + 1), tl.load(f + 2), tl.load(f + 3))
                diag, scale, beta = tl.load(f + 4), tl.load(f + 5), tl.load(f + 6)
                chunks = tl.maximum((hi - lo + CHUNK // 2) // CHUNK, 1)
                for unit in range(first, chunks * TILES, programs):
                    c, tile = unit // TILES, unit % TILES
                    x0, x1 = lo + (hi - lo) * c // chunks, lo + (hi - lo) * (c + 1) // chunks
                    j = tile * L + tl.arange(0, L)
                    m = j < N * NQ
                    j = tl.where(m, j, 0)
                    y, zq = j // NQ, j % NQ
                    q = ((y + 4) * (PZ // 4) + zq + 1) * 4
                    # Slides along x: nine planes of the tile and the next plane's y neighbours stay in registers.
                    rows = ()
                    for d in tl.static_range(8):
                        rows = rows + (_quad(cur + (x0 + N - 4 + d) % N * PLANE + q, L),)
                    near = _y_neighbours(cur + x0 % N * PLANE + q, PZ, L)
                    for x in range(x0, x1):
                        upcoming = _y_neighbours(cur + (x + 1) % N * PLANE + q, PZ, L)
                        rows = rows + (_quad(cur + (x + 4) % N * PLANE + q, L),)
                        o = x % N * PLANE
                        a = _stencil(cur + o + q, near, rows, w, _quad(vloc + o + q, L), scale, diag, L)
                        if t > 1:
                            b = _quad(dst + o + q, L)
                            a = (a[0] - beta * b[0], a[1] - beta * b[1], a[2] - beta * b[2], a[3] - beta * b[3])
                        _store(dst + o + q, a, y, zq, m, N, PZ, L)
                        rows, near = rows[1:], upcoming
                grid_sync(barrier)


def _coefficients(a, b, a0, half_inv_h2, degree, f):
    """Per degree: the four stencil weights, the centre weight, the factor of vloc and that of the degree before the
    last, from the recurrence scalars in the data's precision."""
    a, b, a0, h = f(float(a)), f(float(b)), f(float(a0)), f(float(half_inv_h2))
    e, c = f(0.5) * (b - a), f(0.5) * (b + a)
    sigma = sigma1 = e / (a0 - c)
    out = np.zeros((degree + 1, 8), f)
    scale, beta = sigma1 / e, f(0.0)
    for t in range(1, degree + 1):
        if t > 1:
            sigma_new = f(1.0) / (f(2.0) / sigma1 - sigma)
            scale, beta, sigma = f(2.0) * sigma_new / e, sigma * sigma_new, sigma_new
        out[t, :4] = [-h * scale * f(w) for w in (8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0, -1.0 / 560.0)]
        out[t, 4:7] = (f(3.0 * 205.0 / 72.0) * h - c) * scale, scale, beta
    return out


def chebyshev_filter_subspace(a, b, a0, half_inv_h2, m, vloc, X, out, N):
    """Write the filtered block to out without modifying the trial block X."""
    n, k = int(N), X.shape[3]
    degree = max(int(m), 1)  # the reference evaluates the first-degree expression even when m < 1
    f = np.float32 if X.dtype == torch.float32 else np.float64
    coef = torch.from_numpy(_coefficients(a, b, a0, half_inv_h2, degree, f)).to(X.device)
    pz = triton.cdiv(n, 4) * 4 + 8
    field = n * (n + 8) * pz
    fields = torch.empty(field * (2 * k if degree % 2 else k + 1), dtype=X.dtype, device=X.device)
    potential = torch.empty(field, dtype=X.dtype, device=X.device)
    tk = min(64, triton.next_power_of_2(k))
    grid = lambda META: (triton.cdiv(n**3, META["TZ"]) * triton.cdiv(k, tk),)  # noqa: E731
    _split[grid](X, fields, n, k, pz, tk, False)
    _split[lambda META: (triton.cdiv(n**3, META["TZ"]),)](vloc, potential, n, 1, pz, 1, False)
    # The first slab must not vanish before the last degree; small grids take every degree whole.
    first = max(_FIRST, 8 * degree)
    slabs = 1 + triton.cdiv(n - first, _SLAB) if n > first else 1
    sms = torch.cuda.get_device_properties(X.device).multi_processor_count
    most = 2 if f is np.float32 and degree >= 8 else 1  # programs per SM whose registers fit
    _filter[lambda META: (sms * min(META["PER_SM"], most),)](
        fields, potential, coef, persistent_zeros("chebyshev_filter_subspace.barrier", 1, torch.int32, X.device), sms,
        n, k, degree, pz, first, _SLAB, slabs, _CHUNK, launch_cooperative_grid=True,
    )  # fmt: skip
    _split[grid](out, fields[k * field:] if degree % 2 else fields, n, k, pz, tk, True)
