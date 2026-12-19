# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU library reference for addusxx_g: PyTorch complex einsum contractions.

Same math as the NumPy reference (QE us_exx::addusxx_g, flag='c' branch):
the aux1/aux2 augmentation sums over the projector pairs, the eigqts phase
factors, and the structure-factor products, gathered/scattered through the
nl index map. Vectorized over (na, ih, jh, ig) with torch contractions
instead of the sequential loop nest.
"""

from __future__ import annotations

import torch

LIB_META = {
    "library": "PyTorch (complex einsum)",
    "api": "torch.einsum + gather/scatter on nl",
    "fairness": "exact",
    "caveat": (
        "Vectorized over the loop nest; summation order differs from the "
        "sequential reference, so results agree to rounding, not bitwise."
    ),
    "upstream_alt": "",
}


def kernel(
    rhoc, becphi_c, becpsi_c, xk, xkq, tau, ityp, tvanp, nh_type, ofsbeta,
    nij_type, ijtoh, qgm, mill, eigts1, eigts2, eigts3, nl, ngms, nnr, nr1,
    nr2, nr3, nat, ntyp, nkb, nhm, nij_tot,
) -> None:
    tpi = 2.0 * torch.pi
    dev = rhoc.device

    # eigqts[na] = exp(-2*pi*i*(xk-xkq).tau[na])
    dq = (xk - xkq).to(torch.float64)
    arg = tpi * (tau.to(torch.float64) @ dq)
    eigqts = torch.cos(arg) - 1j * torch.sin(arg)

    # Structure factors per (na, ig): product of the three eigts at mill+nr.
    m0 = mill[:, 0] + nr1
    m1 = mill[:, 1] + nr2
    m2 = mill[:, 2] + nr3
    sf = eigts1[:, m0] * eigts2[:, m1] * eigts3[:, m2]  # (nat, ngms)

    for nt in range(int(ntyp)):
        if not bool(tvanp[nt]):
            continue
        nij = int(nij_type[nt])
        nh = int(nh_type[nt])
        atoms = torch.nonzero(ityp == nt).flatten()
        for na in atoms.tolist():
            ijkb0 = int(ofsbeta[na])
            ih_idx = torch.arange(nh, device=dev)
            jh_idx = torch.arange(nh, device=dev)
            rows = nij + ijtoh[nt][jh_idx[:, None], ih_idx[None, :]]  # (nh, nh)
            qrows = qgm[rows.flatten()].reshape(nh, nh, ngms)  # [jh, ih, ig]
            bec = becpsi_c[ijkb0 + jh_idx]  # (nh,)
            aux1 = torch.einsum("jig,j->ig", qrows, bec)  # (nh, ngms)
            aux2 = torch.einsum("ig,i->g", aux1, torch.conj(becphi_c[ijkb0 + ih_idx]))
            aux2 = aux2 * eigqts[na] * sf[na]
            rhoc[nl] = rhoc[nl] + aux2



kernel = kernel
