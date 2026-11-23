// Three-center (ab|k) and two-center (c|d) Coulomb integrals over Cartesian
// Gaussians and their first derivatives, contracted over primitives, for one
// orbital shell pair and one auxiliary shell, or one auxiliary shell pair.
// McMurchie-Davidson (Helgaker eq. 9.9.33): for primitive charge
// distributions with exponents p (bra) and q (ket),
//   (bra|ket) = 2 pi^(5/2) / (p q sqrt(p + q))
//               sum_tuv E^bra_tuv sum_{tau nu phi} (-1)^(tau+nu+phi) E^ket_{tau nu phi} R_{t+tau,u+nu,v+phi}
// with R taken at the reduced exponent p q / (p + q). The orbital pair is the
// bra; an auxiliary Gaussian (one center) is the ket.
//
// The angular momenta are template parameters, so the loop bounds are
// compile-time constants and the GPU kernels instantiate one class each.
// The loops here are deliberately not force-unrolled: full unrolling of the
// large classes (up to (dd|f) with derivatives) would produce very long
// kernels and compile times. Unrolling the small, frequent classes is an
// optimization to measure (docs/optimization_ideas.md). The CPU reference
// calls the same functions.
#pragma once

#include <cmath>

#include "hermite.h"

constexpr double TWO_PI_POW_2_5 = 34.986836655249725;  // 2 pi^(5/2)

// W[hermite_index(t, u, v)] for t + u + v <= M: the Hermite integrals of a
// bra Hermite Gaussian against one Cartesian component (kx, ky, kz) of an
// auxiliary Gaussian with center table Ec (hermite_center_table). Only
// tau = kx, kx - 2, ... are nonzero in Ec, so the sign (-1)^(tau+nu+phi) is
// (-1)^(kx+ky+kz) for every term. R must hold orders up to M + kx + ky + kz.
template <int M, int LE>
HOST_DEVICE inline void contract_ket(int kx, int ky, int kz, const double Ec[LE + 1][LE + 1],
                                     const double *R, double *W)
{
    const double sign = ((kx + ky + kz) & 1) ? -1.0 : 1.0;
    for (int t = 0; t <= M; ++t) {
        for (int u = 0; u <= M - t; ++u) {
            for (int v = 0; v <= M - t - u; ++v) {
                double sum = 0.0;
                for (int tau = kx; tau >= 0; tau -= 2)
                    for (int nu = ky; nu >= 0; nu -= 2)
                        for (int phi = kz; phi >= 0; phi -= 2)
                            sum += Ec[kx][tau] * Ec[ky][nu] * Ec[kz][phi] *
                                   R[hermite_index(t + tau, u + nu, v + phi)];
                W[hermite_index(t, u, v)] = sign * sum;
            }
        }
    }
}

// sum_tuv E^{ab}_tuv W_tuv for one function pair, a = (ax, ay, az) on the
// first shell and b on the second, from the stored tables of class (LA, LB).
// ax may be LA + 1 (derivative), so W must hold orders up to ax + ay + az + LB.
template <int LA, int LB>
HOST_DEVICE inline double contract_bra(const double *Ex, const double *Ey, const double *Ez, int ax, int ay,
                                       int az, int bx, int by, int bz, const double *W)
{
    const double *ex = Ex + hermite_table_index(LA, LB, ax, bx, 0);
    const double *ey = Ey + hermite_table_index(LA, LB, ay, by, 0);
    const double *ez = Ez + hermite_table_index(LA, LB, az, bz, 0);
    double sum = 0.0;
    for (int t = 0; t <= ax + bx; ++t) {
        for (int u = 0; u <= ay + by; ++u) {
            const double exy = ex[t] * ey[u];
            for (int v = 0; v <= az + bz; ++v)
                sum += exy * ez[v] * W[hermite_index(t, u, v)];
        }
    }
    return sum;
}

// sum_tuv Ec[cx][t] Ec[cy][u] Ec[cz][v] W_tuv: an auxiliary Gaussian as the bra.
template <int LE>
HOST_DEVICE inline double contract_center(const double Ec[LE + 1][LE + 1], int cx, int cy, int cz,
                                          const double *W)
{
    double sum = 0.0;
    for (int t = cx; t >= 0; t -= 2)
        for (int u = cy; u >= 0; u -= 2)
            for (int v = cz; v >= 0; v -= 2)
                sum += Ec[cx][t] * Ec[cy][u] * Ec[cz][v] * W[hermite_index(t, u, v)];
    return sum;
}

// Three-center integrals of one shell pair of make_pair_data (l_i = LA >=
// l_j = LB, primitive pairs prims[0 .. nprim-1], tables in hermite_E) and one
// auxiliary shell of angular momentum LC:
//   out[(a * ncart(LB) + b) * ncart(LC) + k] = (ab|k),
// functions of each shell in PySCF order. out is overwritten.
template <int LA, int LB, int LC>
HOST_DEVICE inline void shell_triple_3c(const PrimPair *prims, int nprim, const double *hermite_E,
                                        const Shell &aux, const double *aux_exponents,
                                        const double *aux_coefficients, double *out)
{
    constexpr int NB = ncart(LB);
    constexpr int NC = ncart(LC);
    constexpr int LAB = LA + LB;
    constexpr int TABLE = hermite_table_size(LA, LB);
    for (int n = 0; n < ncart(LA) * NB * NC; ++n)
        out[n] = 0.0;

    for (int ip = 0; ip < nprim; ++ip) {
        const PrimPair pp = prims[ip];
        const double *Ex = hermite_E + pp.e_offset;
        const double *Ey = Ex + TABLE;
        const double *Ez = Ey + TABLE;
        for (int ic = 0; ic < aux.nprim; ++ic) {
            const double gamma = aux_exponents[aux.prim_offset + ic];
            const double pq = pp.p + gamma;
            const double pc[3] = {pp.P[0] - aux.center[0], pp.P[1] - aux.center[1], pp.P[2] - aux.center[2]};
            const double pref = TWO_PI_POW_2_5 / (pp.p * gamma * sqrt(pq)) * pp.kab *
                                aux_coefficients[aux.prim_offset + ic];
            double R[hermite_count(LAB + LC)];
            hermite_coulomb<LAB + LC>(pp.p * gamma / pq, pc, R);
            double Ec[LC + 1][LC + 1];
            hermite_center_table<LC>(gamma, Ec);

            int k = 0;
            for (int kx = LC; kx >= 0; --kx) {
                for (int ky = LC - kx; ky >= 0; --ky) {
                    double W[hermite_count(LAB)];
                    contract_ket<LAB, LC>(kx, ky, LC - kx - ky, Ec, R, W);
                    int ab = 0;
                    for (int ax = LA; ax >= 0; --ax) {
                        for (int ay = LA - ax; ay >= 0; --ay) {
                            for (int bx = LB; bx >= 0; --bx) {
                                for (int by = LB - bx; by >= 0; --by) {
                                    out[ab * NC + k] += pref * contract_bra<LA, LB>(
                                        Ex, Ey, Ez, ax, ay, LA - ax - ay, bx, by, LB - bx - by, W);
                                    ++ab;
                                }
                            }
                        }
                    }
                    ++k;
                }
            }
        }
    }
}

// Derivatives of the same integrals contracted with a density block,
//   dA[x] += sum_{abk} G[(a NB + b) NC + k] d(ab|k)/dA_x
//   dC[x] += sum_{abk} G[(a NB + b) NC + k] d(ab|k)/dC_x
// with A the center of the first orbital shell and C the auxiliary center;
// the derivative with respect to the second orbital center is -dA - dC
// (translational invariance). For a Gaussian x_A^l exp(-alpha x_A^2),
//   d/dA_x = 2 alpha (l + 1 in x) - l_x (l - 1 in x),
// and likewise for the auxiliary function with its exponent gamma.
template <int LA, int LB, int LC>
HOST_DEVICE inline void shell_triple_3c_deriv(const PrimPair *prims, int nprim, const double *hermite_E,
                                              const Shell &aux, const double *aux_exponents,
                                              const double *aux_coefficients, const double *G, double dA[3],
                                              double dC[3])
{
    constexpr int NC = ncart(LC);
    constexpr int LAB = LA + LB;
    constexpr int TABLE = hermite_table_size(LA, LB);

    for (int ip = 0; ip < nprim; ++ip) {
        const PrimPair pp = prims[ip];
        const double *Ex = hermite_E + pp.e_offset;
        const double *Ey = Ex + TABLE;
        const double *Ez = Ey + TABLE;
        for (int ic = 0; ic < aux.nprim; ++ic) {
            const double gamma = aux_exponents[aux.prim_offset + ic];
            const double pq = pp.p + gamma;
            const double pc[3] = {pp.P[0] - aux.center[0], pp.P[1] - aux.center[1], pp.P[2] - aux.center[2]};
            const double pref = TWO_PI_POW_2_5 / (pp.p * gamma * sqrt(pq)) * pp.kab *
                                aux_coefficients[aux.prim_offset + ic];
            double R[hermite_count(LAB + LC + 1)];
            hermite_coulomb<LAB + LC + 1>(pp.p * gamma / pq, pc, R);
            double Ec[LC + 2][LC + 2];
            hermite_center_table<LC + 1>(gamma, Ec);

            int k = 0;
            for (int kx = LC; kx >= 0; --kx) {
                for (int ky = LC - kx; ky >= 0; --ky) {
                    const int kc[3] = {kx, ky, LC - kx - ky};
                    // Ket integrals of component k up to order LAB + 1 (shift of a),
                    // and of k + 1_d and k - 1_d up to order LAB (shift of k).
                    double W0[hermite_count(LAB + 1)];
                    contract_ket<LAB + 1, LC + 1>(kc[0], kc[1], kc[2], Ec, R, W0);
                    double Wup[3][hermite_count(LAB)];
                    double Wdown[3][hermite_count(LAB)];
                    for (int d = 0; d < 3; ++d) {
                        contract_ket<LAB, LC + 1>(kc[0] + (d == 0), kc[1] + (d == 1), kc[2] + (d == 2), Ec, R,
                                                  Wup[d]);
                        if (kc[d] > 0)
                            contract_ket<LAB, LC + 1>(kc[0] - (d == 0), kc[1] - (d == 1), kc[2] - (d == 2), Ec,
                                                      R, Wdown[d]);
                    }

                    int ab = 0;
                    for (int ax = LA; ax >= 0; --ax) {
                        for (int ay = LA - ax; ay >= 0; --ay) {
                            const int ac[3] = {ax, ay, LA - ax - ay};
                            for (int bx = LB; bx >= 0; --bx) {
                                for (int by = LB - bx; by >= 0; --by) {
                                    const int bz = LB - bx - by;
                                    const double g = pref * G[ab * NC + k];
                                    ++ab;
                                    for (int d = 0; d < 3; ++d) {
                                        const double up = contract_bra<LA, LB>(
                                            Ex, Ey, Ez, ac[0] + (d == 0), ac[1] + (d == 1), ac[2] + (d == 2),
                                            bx, by, bz, W0);
                                        const double down = ac[d] > 0
                                            ? contract_bra<LA, LB>(Ex, Ey, Ez, ac[0] - (d == 0),
                                                                   ac[1] - (d == 1), ac[2] - (d == 2), bx, by,
                                                                   bz, W0)
                                            : 0.0;
                                        dA[d] += g * (2.0 * pp.alpha * up - ac[d] * down);

                                        const double kup = contract_bra<LA, LB>(Ex, Ey, Ez, ac[0], ac[1], ac[2],
                                                                                bx, by, bz, Wup[d]);
                                        const double kdown = kc[d] > 0
                                            ? contract_bra<LA, LB>(Ex, Ey, Ez, ac[0], ac[1], ac[2], bx, by, bz,
                                                                   Wdown[d])
                                            : 0.0;
                                        dC[d] += g * (2.0 * gamma * kup - kc[d] * kdown);
                                    }
                                }
                            }
                        }
                    }
                    ++k;
                }
            }
        }
    }
}

// Two-center integrals of two auxiliary shells, out[kc * ncart(LD) + kd] = (c|d).
template <int LC, int LD>
HOST_DEVICE inline void shell_pair_2c(const Shell &sc, const Shell &sd, const double *aux_exponents,
                                      const double *aux_coefficients, double *out)
{
    constexpr int ND = ncart(LD);
    for (int n = 0; n < ncart(LC) * ND; ++n)
        out[n] = 0.0;
    const double cd[3] = {sc.center[0] - sd.center[0], sc.center[1] - sd.center[1], sc.center[2] - sd.center[2]};

    for (int ic = 0; ic < sc.nprim; ++ic) {
        const double gc = aux_exponents[sc.prim_offset + ic];
        double Ec[LC + 1][LC + 1];
        hermite_center_table<LC>(gc, Ec);
        for (int id = 0; id < sd.nprim; ++id) {
            const double gd = aux_exponents[sd.prim_offset + id];
            const double pq = gc + gd;
            const double pref = TWO_PI_POW_2_5 / (gc * gd * sqrt(pq)) * aux_coefficients[sc.prim_offset + ic] *
                                aux_coefficients[sd.prim_offset + id];
            double R[hermite_count(LC + LD)];
            hermite_coulomb<LC + LD>(gc * gd / pq, cd, R);
            double Ed[LD + 1][LD + 1];
            hermite_center_table<LD>(gd, Ed);

            int kd = 0;
            for (int dx = LD; dx >= 0; --dx) {
                for (int dy = LD - dx; dy >= 0; --dy) {
                    double W[hermite_count(LC)];
                    contract_ket<LC, LD>(dx, dy, LD - dx - dy, Ed, R, W);
                    int kc = 0;
                    for (int cx = LC; cx >= 0; --cx) {
                        for (int cy = LC - cx; cy >= 0; --cy) {
                            out[kc * ND + kd] += pref * contract_center<LC>(Ec, cx, cy, LC - cx - cy, W);
                            ++kc;
                        }
                    }
                    ++kd;
                }
            }
        }
    }
}

// dC[x] += sum_{kc kd} G[kc * ncart(LD) + kd] d(c|d)/dC_x, C the center of
// the first shell; the derivative with respect to the second center is -dC.
template <int LC, int LD>
HOST_DEVICE inline void shell_pair_2c_deriv(const Shell &sc, const Shell &sd, const double *aux_exponents,
                                            const double *aux_coefficients, const double *G, double dC[3])
{
    constexpr int ND = ncart(LD);
    const double cd[3] = {sc.center[0] - sd.center[0], sc.center[1] - sd.center[1], sc.center[2] - sd.center[2]};

    for (int ic = 0; ic < sc.nprim; ++ic) {
        const double gc = aux_exponents[sc.prim_offset + ic];
        double Ec[LC + 2][LC + 2];
        hermite_center_table<LC + 1>(gc, Ec);
        for (int id = 0; id < sd.nprim; ++id) {
            const double gd = aux_exponents[sd.prim_offset + id];
            const double pq = gc + gd;
            const double pref = TWO_PI_POW_2_5 / (gc * gd * sqrt(pq)) * aux_coefficients[sc.prim_offset + ic] *
                                aux_coefficients[sd.prim_offset + id];
            double R[hermite_count(LC + LD + 1)];
            hermite_coulomb<LC + LD + 1>(gc * gd / pq, cd, R);
            double Ed[LD + 1][LD + 1];
            hermite_center_table<LD>(gd, Ed);

            int kd = 0;
            for (int dx = LD; dx >= 0; --dx) {
                for (int dy = LD - dx; dy >= 0; --dy) {
                    double W[hermite_count(LC + 1)];
                    contract_ket<LC + 1, LD>(dx, dy, LD - dx - dy, Ed, R, W);
                    int kc = 0;
                    for (int cx = LC; cx >= 0; --cx) {
                        for (int cy = LC - cx; cy >= 0; --cy) {
                            const int c[3] = {cx, cy, LC - cx - cy};
                            const double g = pref * G[kc * ND + kd];
                            ++kc;
                            for (int d = 0; d < 3; ++d) {
                                const double up = contract_center<LC + 1>(Ec, c[0] + (d == 0), c[1] + (d == 1),
                                                                          c[2] + (d == 2), W);
                                const double down = c[d] > 0
                                    ? contract_center<LC + 1>(Ec, c[0] - (d == 0), c[1] - (d == 1),
                                                              c[2] - (d == 2), W)
                                    : 0.0;
                                dC[d] += g * (2.0 * gc * up - c[d] * down);
                            }
                        }
                    }
                    ++kd;
                }
            }
        }
    }
}
