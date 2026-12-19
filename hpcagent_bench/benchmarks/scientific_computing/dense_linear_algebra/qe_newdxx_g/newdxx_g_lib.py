# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU library reference for newdxx_g: PyTorch complex einsum contractions.

Same math as the NumPy reference (QE us_exx::newdxx_g, flag='c' branch):
the aux2 augmentation-channel projection and the deexx dot products over G,
vectorized over (na, ih, jh, ig) with torch contractions instead of the
sequential loop nest.
"""

from __future__ import annotations

import torch

LIB_META = {
    "library": "PyTorch (complex einsum)",
    "api": "torch.einsum + gather on nl",
    "fairness": "exact",
    "caveat": (
        "Vectorized over the loop nest; summation order differs from the "
        "sequential reference, so results agree to rounding, not bitwise."
    ),
    "upstream_alt": "",
}


def kernel(
    vc, deexx, becphi_c, xk, xkq, tau, ityp, tvanp, nh_type, ofsbeta,
    nij_type, ijtoh, qgm, mill, eigts1, eigts2, eigts3, nl, omega, ngms, nnr,
    nr1, nr2, nr3, nat, ntyp, nkb, nhm, nij_tot,
) -> None:
    tpi = 2.0 * torch.pi
    dev = vc.device

    dq = (xk - xkq).to(torch.float64)
    arg = tpi * (tau.to(torch.float64) @ dq)
    eigqts = torch.cos(arg) - 1j * torch.sin(arg)

    m0 = mill[:, 0] + nr1
    m1 = mill[:, 1] + nr2
    m2 = mill[:, 2] + nr3
    sf = eigts1[:, m0] * eigts2[:, m1] * eigts3[:, m2]  # (nat, ngms)

    auxvc = vc[nl]  # (ngms,)
    fact = float(omega)

    for na in range(int(nat)):
        nt = int(ityp[na])
        if not bool(tvanp[nt]):
            continue
        nij = int(nij_type[nt])
        nh = int(nh_type[nt])
        ijkb0 = int(ofsbeta[na])
        aux2 = torch.conj(auxvc) * eigqts[na] * sf[na]  # (ngms,)
        ih_idx = torch.arange(nh, device=dev)
        jh_idx = torch.arange(nh, device=dev)
        rows = nij + ijtoh[nt][jh_idx[:, None], ih_idx[None, :]]  # (nh, nh)
        qrows = qgm[rows.flatten()].reshape(nh, nh, ngms)  # [jh, ih, ig]
        bec = becphi_c[ijkb0 + jh_idx]  # (nh,)
        # aux1[ih, ig] = sum_jh bec[jh] * conj(qgm[nij+ijtoh[nt,jh,ih], ig])
        aux1 = torch.einsum("j,jig->ig", bec, torch.conj(qrows))
        # acc[ih] = sum_ig conj(aux2[ig]) * aux1[ih, ig]
        acc = torch.einsum("g,ig->i", torch.conj(aux2), aux1)
        deexx[ijkb0 + ih_idx] = deexx[ijkb0 + ih_idx] + fact * acc



kernel = kernel
