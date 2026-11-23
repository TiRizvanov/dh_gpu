# Theory: RI-PT2 energy and analytic gradient

The formulas behind `tools/dh_reference.py` and the C++/CUDA code. Read
[problem.md](problem.md) for the computation as a programming problem; this
page is for checking and extending the chemistry.

## Notation

Closed shell, canonical orbitals `C` and energies `e` of the reference: RHF,
or for a double hybrid the Kohn-Sham solution of its hybrid part. Frozen core
orbitals come first.

| symbol | meaning |
|---|---|
| `I` | frozen core orbitals |
| `i, j, k` | active occupied orbitals |
| `o` | all occupied orbitals (`I` and `i`) |
| `a, b, c` | virtual orbitals |
| `p, q` | any orbital |
| `mu, nu` | orbital basis functions |
| `P, Q` | auxiliary (RI) basis functions |

## Energy

Resolution of the identity with the Coulomb metric `J_PQ = (P|Q) = (L L^T)_PQ`:

```
(ia|jb) = sum_Q B^Q_ia B^Q_jb,      B^Q_ia = sum_P (L^-1)_QP (P|ia)
t_ij^ab = (ia|jb) / D_ij^ab,        D_ij^ab = e_i + e_j - e_a - e_b
E_os = sum_ijab (ia|jb) t_ij^ab
E_ss = sum_ijab (ia|jb) (t_ij^ab - t_ij^ba)
E_PT2 = c_os E_os + c_ss E_ss = sum_ijab (ia|jb) Tt_ij^ab,   Tt = (c_os + c_ss) t - c_ss t^T
```

`t^T` swaps `a` and `b`. `c_os = c_ss = 1` is MP2, `6/5, 1/3` SCS-MP2, and
`0.27, 0.27` the PT2 part of B2PLYP, whose SCF part has 53% exact exchange,
47% B88 exchange and 73% LYP correlation (Grimme 2006,
doi:10.1063/1.2148954). A double hybrid's energy is `E_SCF + E_PT2`.

## Gradient

With the Hylleraas functional, which is stationary in the amplitudes,

```
dE_PT2/dx = 2 sum_ijab Tt_ij^ab d(ia|jb)/dx + sum_ab P_ab dF_ab/dx + sum_ij P_ij dF_ij/dx
```

where `F` is the reference Fock (Kohn-Sham) matrix in the MO basis, the
derivatives are total (orbital response included), and the unrelaxed PT2
densities are

```
P_ab = 2 sum_ijc Tt_ij^ac t_ij^bc
P_jl = -2 sum_iab Tt_ij^ab t_il^ab
```

### The three-index two-particle density

```
Gh^Q_ia = sum_jb Tt_ij^ab B^Q_jb                     (fitted basis)
Gamma^P_ia = sum_Q (L^-T)_PQ Gh^Q_ia                  (raw auxiliary basis)
c^P_ia = sum_Q (L^-T)_PQ B^Q_ia                       (fitting coefficients)
gamma_PQ = sum_ia Gamma^P_ia c^Q_ia
Gamma^P_mu nu = sum_ia C_mu i C_nu a Gamma^P_ia
```

Differentiating `(ia|jb) = sum_PQ (ia|P) (J^-1)_PQ (Q|jb)` at fixed orbitals
gives the integral-derivative terms

```
2 sum Tt d(ia|jb) = 4 sum_mu nu P Gamma^P_mu nu d(mu nu|P) - 2 sum_PQ gamma_PQ d(P|Q)      (grad_ns)
```

and the orbital-rotation terms collect into

```
Y_pi = 4 sum_aQ B^Q_pa Gh^Q_ia = 4 sum_mu C_mu p X_mu i,     X_mu i = sum_nu P (mu nu|P) sum_a C_nu a Gamma^P_ia
Y_pa = 4 sum_iQ B^Q_pi Gh^Q_ia = 4 sum_mu C_mu p Z_mu a,     Z_mu a = sum_nu P (mu nu|P) sum_i C_nu i Gamma^P_ia
```

for every orbital `p` (`Y_pI = 0`). `grad_ns`, `Y`, `P_ij`, `P_ab`, `E_os`
and `E_ss` are what the GPU program computes; everything below is cheap.

### Orbital response

Write the orbital response as `C(x) = C U(x)` with `U + U^T = -S^(x)`
(`S^(x)` the MO overlap derivative). The PT2 energy is invariant to rotations
within the active occupied and within the virtual space (the Hylleraas
functional with off-diagonal Fock elements), so only three kinds of
rotations remain:

1. **Frozen-active**: not redundant, fixed by `F_Ii = 0`. Contributes
   `P_Ii = -Y_Ii / (2 (e_I - e_i))`.
2. **Occupied-virtual**: the Z-vector (CPKS) equation for `P_ao`,

   ```
   (e_a - e_o) P_ao + 2 G[P_vo]_ao = -1/2 (Y_ao - Y_oa) - 2 G[P_fixed]_ao
   ```

   with `G[D] = J[D] - a_x/2 K[D] + f_xc[D]` the response of the reference
   Fock matrix to a density change (`mf.gen_response` in PySCF), `P_vo` the
   occupied-virtual block, and `P_fixed` the `AA`, `VV` and frozen-active
   blocks.
3. **Within the occupied space** (through the overlap only).

The relaxed density `P` (all blocks, symmetric) and the energy-weighted
density `W` (symmetric) are

```
W_oo'  = 2 G[P]_oo'                                         (all occupied pairs)
W_ij  += (Y_ij + Y_ji)/4 + (e_i + e_j) P_ij / 2
W_ab  += (Y_ab + Y_ba)/4 + (e_a + e_b) P_ab / 2
W_ao   = Y_oa / 2 + e_o P_ao
W_Ii  += e_i P_Ii
```

and the PT2 gradient is

```
dE_PT2/dx = sum_mu nu P_mu nu F^(x)_mu nu - sum_mu nu W_mu nu S^(x)_mu nu + grad_ns
```

with `P` and `W` in the AO basis and `F^(x)` the derivative of the reference
Fock matrix at fixed MO coefficients: core Hamiltonian, Coulomb and scaled
exchange integral derivatives and, for a DFT reference, the XC potential
derivative (PySCF's Hessian code computes it, `make_h1`). The double-hybrid
gradient adds the SCF gradient of the reference.

## Validation

`tools/check_gradient.py` compares the analytic gradient with central
differences of the total energy (step 5e-4 bohr, PySCF 2.14, def2-SVP and
def2-SVP-RI, Cartesian):

| system | max deviation (hartree/bohr) |
|---|---:|
| water1, MP2, frozen core | 4.4e-8 |
| water1, MP2, all electrons | 4.6e-8 |
| water2, SCS-MP2, frozen core | 3.4e-8 |
| water1, B2PLYP, frozen core, grid level 3 | 4.5e-8 |

The deviations are the finite-difference error: for water1 MP2 it was 1.5e-7
with a step of 1e-3 bohr and 4.4e-8 with 5e-4. For a DFT reference the SCF gradient must include the response
of the integration grid (`grid_response=True`); without it the B2PLYP
deviation is 3.8e-6 at grid level 3, an error of the grid, not of the
formulas. The energies agree with PySCF's DF-MP2 (`pyscf.mp.dfmp2`) to 1e-14.

## Literature

- Weigend and Haser 1997, Theor. Chem. Acc., doi:10.1007/s002140050269 (RI-MP2 gradients)
- Neese, Schwabe and Grimme 2007, J. Chem. Phys., doi:10.1063/1.2712433 (double-hybrid gradients)
- Grimme 2006, J. Chem. Phys., doi:10.1063/1.2148954 (B2PLYP)
- Helgaker, Jorgensen and Olsen, Molecular Electronic-Structure Theory, sections 9.5 and 9.9 (McMurchie-Davidson integrals)
