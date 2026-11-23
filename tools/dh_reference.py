"""CPU reference of the RI-PT2 energy and analytic gradient (NumPy + PySCF).

pt2_intermediates() computes what the C++ and CUDA programs compute (the
expensive part, docs/problem.md); pt2_gradient() completes the analytic
gradient of a double hybrid from those intermediates (the cheap part: CPKS,
energy-weighted density, one-electron and SCF-like derivative terms).
docs/theory.md derives every formula used here. This module is the
specification of the project and the blueprint of a GPU4PySCF version.

Conventions: closed shell, canonical orbitals of the reference (RHF or the
RKS hybrid part of a double hybrid), frozen core orbitals first. Index names:
I frozen core, i j active occupied, o all occupied, a b virtual, mu nu AO,
P Q auxiliary. Arrays are row-major in the index order of their names.
"""

import numpy as np
import scipy.linalg
from pyscf import dft, scf
from pyscf.df import incore
from pyscf.scf import cphf

# Largest (nao x nao x naux-batch) block of 3-index integrals held at once.
BATCH_BYTES = 1_000_000_000


def run_scf(mol, method, conv_tol=1e-11, grid_level=3):
    """Converged reference: RHF for xc None, otherwise RKS with method.xc."""
    if method.xc is None:
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol)
        mf.xc = method.xc
        mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = np.sqrt(conv_tol) * 0.1
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF did not converge")
    return mf


def aux_batches(mol, auxmol, comp=1):
    """Contiguous ranges of auxiliary shells, (shell0, shell1, p0, p1)."""
    ao_loc = auxmol.ao_loc_nr()
    max_cols = max(1, BATCH_BYTES // (8 * comp * mol.nao**2))
    s0 = 0
    while s0 < auxmol.nbas:
        s1 = s0 + 1
        while s1 < auxmol.nbas and ao_loc[s1 + 1] - ao_loc[s0] <= max_cols:
            s1 += 1
        yield s0, s1, ao_loc[s0], ao_loc[s1]
        s0 = s1


def int3c(mol, auxmol, s0, s1, intor="int3c2e", comp=None):
    """(mu nu|P) for auxiliary shells s0..s1-1: nao x nao x nP (comp 3: 3 x nao x nao x nP)."""
    return incore.aux_e2(mol, auxmol, intor, aosym="s1", comp=comp,
                         shls_slice=(0, mol.nbas, 0, mol.nbas, s0, s1))


def orbital_spaces(mf, nfrozen):
    mol = mf.mol
    nocc = mol.nelectron // 2
    nmo = mf.mo_coeff.shape[1]
    return nocc, nfrozen, nocc - nfrozen, nmo - nocc


def metric_cholesky(auxmol):
    """Lower-triangular L with (P|Q) = L L^T."""
    return scipy.linalg.cholesky(auxmol.intor("int2c2e"), lower=True)


def build_b(mf, auxmol, chol):
    """B^Q_oa = sum_P (L^-1)_QP (P|oa) for every occupied o: nocc x nvir x naux."""
    mol = mf.mol
    nocc = mol.nelectron // 2
    c_occ = mf.mo_coeff[:, :nocc]
    c_vir = mf.mo_coeff[:, nocc:]
    naux = auxmol.nao
    ovp = np.empty((nocc, c_vir.shape[1], naux))
    for s0, s1, p0, p1 in aux_batches(mol, auxmol):
        a3 = int3c(mol, auxmol, s0, s1)                        # mu nu P
        half = np.einsum("mnP,na->maP", a3, c_vir, optimize=True)
        ovp[:, :, p0:p1] = np.einsum("mo,maP->oaP", c_occ, half, optimize=True)
    b = scipy.linalg.solve_triangular(chol, ovp.reshape(-1, naux).T, lower=True)
    return b.T.reshape(ovp.shape)


def pt2_pair_loop(b_act, e_act, e_vir, c_os, c_ss, densities=True):
    """The O(N^5) pair loop over active occupied i.

    For each i, V_i[a][j][b] = (ia|jb), t = V / (e_i + e_j - e_a - e_b) and
    Tt = (c_os + c_ss) t - c_ss t^T, with t^T[a][j][b] = t[b][j][a].
    Returns E_os, E_ss and, with densities, Gh (active x nvir x naux,
    Gh^Q_ia = sum_jb Tt_ij^ab B^Q_jb), P_occ and P_vir.
    """
    nact, nvir, naux = b_act.shape
    b_mat = b_act.reshape(nact * nvir, naux)
    e_os = e_ss = 0.0
    gh = np.empty_like(b_act) if densities else None
    p_occ = np.zeros((nact, nact))
    p_vir = np.zeros((nvir, nvir))
    denom_jb = e_act[None, :, None] - e_vir[:, None, None] - e_vir[None, None, :]
    for i in range(nact):
        v = (b_act[i] @ b_mat.T).reshape(nvir, nact, nvir)
        t = v / (e_act[i] + denom_jb)
        t_swap = t.transpose(2, 1, 0)
        e_os += np.vdot(v, t)
        e_ss += np.vdot(v, t - t_swap)
        if not densities:
            continue
        tt = (c_os + c_ss) * t - c_ss * t_swap
        gh[i] = tt.reshape(nvir, -1) @ b_mat
        p_vir += 2.0 * tt.reshape(nvir, -1) @ t.reshape(nvir, -1).T
        tt_j = tt.transpose(1, 0, 2).reshape(nact, -1)
        t_j = t.transpose(1, 0, 2).reshape(nact, -1)
        p_occ -= 2.0 * tt_j @ t_j.T
    return e_os, e_ss, gh, p_occ, p_vir


def pt2_energy(mf, auxmol, nfrozen):
    """(E_os, E_ss) of the RI-PT2 energy on the orbitals of mf."""
    nocc, nf, _, _ = orbital_spaces(mf, nfrozen)
    b = build_b(mf, auxmol, metric_cholesky(auxmol))
    e = mf.mo_energy
    e_os, e_ss, *_ = pt2_pair_loop(b[nf:], e[nf:nocc], e[nocc:], 1.0, 1.0, densities=False)
    return e_os, e_ss


def pt2_intermediates(mf, auxmol, nfrozen, c_os, c_ss, with_gradient=True):
    """Everything the GPU program computes, as a dict of arrays:

    e_os, e_ss   energy components, E_PT2 = c_os e_os + c_ss e_ss
    p_occ        active x active block of the unrelaxed PT2 density
    p_vir        nvir x nvir block of the unrelaxed PT2 density
    y_occ        nmo x active, Y_pi = 4 sum_aQ B^Q_pa Gh^Q_ia
    y_vir        nmo x nvir,   Y_pa = 4 sum_iQ B^Q_pi Gh^Q_ia
    grad_ns      natm x 3, 4 sum Gamma^P_mn d(mn|P) - 2 sum gamma_PQ d(P|Q)
    """
    mol = mf.mol
    c = mf.mo_coeff
    e = mf.mo_energy
    nocc, nf, nact, nvir = orbital_spaces(mf, nfrozen)
    naux = auxmol.nao
    c_act = c[:, nf:nocc]
    c_vir = c[:, nocc:]

    chol = metric_cholesky(auxmol)
    b = build_b(mf, auxmol, chol)
    b_act = b[nf:]
    e_os, e_ss, gh, p_occ, p_vir = pt2_pair_loop(b_act, e[nf:nocc], e[nocc:], c_os, c_ss)

    # Back to the raw auxiliary basis: Gamma = L^-T Gh, fitting coefficients c = L^-T B.
    gam = scipy.linalg.solve_triangular(chol.T, gh.reshape(-1, naux).T, lower=False).T
    coef = scipy.linalg.solve_triangular(chol.T, b_act.reshape(-1, naux).T, lower=False).T
    gamma2 = gam.T @ coef
    gamma2 = 0.5 * (gamma2 + gamma2.T)
    gam = gam.reshape(nact, nvir, naux)

    x = np.zeros((mol.nao, nact))
    z = np.zeros((mol.nao, nvir))
    grad_ns = np.zeros((mol.natm, 3))
    ao_atom = np.repeat(np.arange(mol.natm), [p1 - p0 for _, _, p0, p1 in mol.aoslice_by_atom()])
    aux_atom = np.repeat(np.arange(auxmol.natm), [p1 - p0 for _, _, p0, p1 in auxmol.aoslice_by_atom()])
    for s0, s1, p0, p1 in aux_batches(mol, auxmol, comp=3 if with_gradient else 1):
        a3 = int3c(mol, auxmol, s0, s1)
        g = gam[:, :, p0:p1]
        half_v = np.einsum("mnP,na->maP", a3, c_vir, optimize=True)
        half_o = np.einsum("mnP,ni->miP", a3, c_act, optimize=True)
        x += np.einsum("maP,iaP->mi", half_v, g, optimize=True)
        z += np.einsum("miP,iaP->ma", half_o, g, optimize=True)
        if not with_gradient:
            continue
        gam_ao = np.einsum("mi,na,iaP->mnP", c_act, c_vir, g, optimize=True)
        ip1 = int3c(mol, auxmol, s0, s1, "int3c2e_ip1", 3)    # (nabla mu nu|P)
        g_bra = np.einsum("xmnP,mnP->xm", ip1, gam_ao + gam_ao.transpose(1, 0, 2), optimize=True)
        del ip1
        ip2 = int3c(mol, auxmol, s0, s1, "int3c2e_ip2", 3)    # (mu nu|nabla P)
        g_aux = np.einsum("xmnP,mnP->xP", ip2, gam_ao, optimize=True)
        del ip2
        # d/dA = -nabla on the functions centered on atom A.
        np.add.at(grad_ns, ao_atom, -4.0 * g_bra.T)
        np.add.at(grad_ns, aux_atom[p0:p1], -4.0 * g_aux.T)
    if with_gradient:
        ip1_2c = auxmol.intor("int2c2e_ip1")                     # (nabla P|Q)
        np.add.at(grad_ns, aux_atom, 4.0 * np.einsum("xPQ,PQ->Px", ip1_2c, gamma2))

    return {
        "e_os": e_os, "e_ss": e_ss, "p_occ": p_occ, "p_vir": p_vir,
        "y_occ": 4.0 * c.T @ x, "y_vir": 4.0 * c.T @ z, "grad_ns": grad_ns,
    }


def relaxed_densities(mf, nfrozen, inter, cphf_tol=1e-11):
    """Relaxed PT2 density P and energy-weighted density W in the MO basis."""
    c = mf.mo_coeff
    e = mf.mo_energy
    nocc, nf, nact, nvir = orbital_spaces(mf, nfrozen)
    nmo = nocc + nvir
    act = slice(nf, nocc)
    vir = slice(nocc, nmo)
    occ = slice(0, nocc)

    p = np.zeros((nmo, nmo))
    p[act, act] = inter["p_occ"]
    p[vir, vir] = inter["p_vir"]
    y = np.zeros((nmo, nmo))
    y[:, act] = inter["y_occ"]
    y[:, vir] = inter["y_vir"]
    if nf:
        # Frozen-active rotations are not redundant: P_Ii = -Y_Ii / (2 (e_I - e_i)).
        p[:nf, act] = -0.5 * y[:nf, act] / (e[:nf, None] - e[None, act])
        p[act, :nf] = p[:nf, act].T

    # Z-vector (CPKS): (e_a - e_o) P_ao + 2 G[P_vo]_ao = -1/2 (Y_ao - Y_oa) - 2 G[P_fixed]_ao,
    # G[D] = J[D] - a_x/2 K[D] + f_xc[D], the response of the reference Fock matrix.
    vresp = mf.gen_response(singlet=None, hermi=1)
    c_occ = c[:, occ]
    c_vir = c[:, vir]
    g_fixed = vresp(c @ p @ c.T)
    h1 = 0.5 * (y[vir, occ] - y[occ, vir].T) + 2.0 * c_vir.T @ g_fixed @ c_occ

    def fvind(x):
        dm = c_vir @ x.reshape(nvir, nocc) @ c_occ.T
        return 2.0 * c_vir.T @ vresp(dm + dm.T) @ c_occ

    p_vo = cphf.solve(fvind, e, mf.mo_occ, h1, max_cycle=200, tol=cphf_tol)[0]
    p[vir, occ] = p_vo
    p[occ, vir] = p_vo.T

    g_rel = c.T @ vresp(c @ p @ c.T) @ c
    w = np.zeros((nmo, nmo))
    w[occ, occ] = 2.0 * g_rel[occ, occ]
    w[act, act] += 0.25 * (y[act, act] + y[act, act].T) + 0.5 * (e[act, None] + e[None, act]) * p[act, act]
    w[vir, vir] += 0.25 * (y[vir, vir] + y[vir, vir].T) + 0.5 * (e[vir, None] + e[None, vir]) * p[vir, vir]
    w[vir, occ] = 0.5 * y[occ, vir].T + e[None, occ] * p[vir, occ]
    w[occ, vir] = w[vir, occ].T
    if nf:
        w_fa = e[None, act] * p[:nf, act]
        w[:nf, act] += w_fa
        w[act, :nf] += w_fa.T
    return p, w


def fock_derivative(mf):
    """dF/dR_A at fixed MO coefficients, natm x 3 x nao x nao (PySCF Hessian code)."""
    hess = mf.Hessian()
    return np.asarray(hess.make_h1(mf.mo_coeff, mf.mo_occ))


def pt2_gradient(mf, nfrozen, inter, h1ao=None):
    """Analytic gradient of c_os E_os + c_ss E_ss, natm x 3 (hartree/bohr)."""
    mol = mf.mol
    c = mf.mo_coeff
    p, w = relaxed_densities(mf, nfrozen, inter)
    p_ao = c @ p @ c.T
    w_ao = c @ w @ c.T
    if h1ao is None:
        h1ao = fock_derivative(mf)
    s1 = mf.nuc_grad_method().get_ovlp(mol)                     # -(nabla mu|nu)
    de = inter["grad_ns"].copy()
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        de[atom] += np.einsum("xij,ij->x", h1ao[atom], p_ao)
        de[atom] -= 2.0 * np.einsum("xij,ij->x", s1[:, p0:p1], w_ao[p0:p1])
    return de


def scf_gradient(mf, grid_response=False):
    g = mf.nuc_grad_method()
    if hasattr(g, "grid_response"):
        g.grid_response = grid_response
    g.verbose = 0
    return g.kernel()
