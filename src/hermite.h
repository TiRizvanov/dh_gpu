// Hermite Gaussians of the McMurchie-Davidson scheme (Helgaker, Jorgensen,
// Olsen, "Molecular Electronic-Structure Theory", sections 9.5 and 9.9):
//   - E coefficients: a product of two Cartesian Gaussians, or one Gaussian,
//     written as a sum of Hermite Gaussians;
//   - Hermite Coulomb integrals R_tuv, built from the Boys function.
// integrals.h combines them into three- and two-center integrals.
#pragma once

#include <cmath>

#include "boys.h"
#include "common.h"

// Hermite triples (t, u, v) with t + u + v <= L are stored compactly, level
// n = t + u + v after level n - 1, and inside a level by m = u + v, then v.
HOST_DEVICE constexpr int hermite_count(int L) { return (L + 1) * (L + 2) * (L + 3) / 6; }

HOST_DEVICE constexpr int hermite_index(int t, int u, int v)
{
    return (t + u + v) * (t + u + v + 1) * (t + u + v + 2) / 6 + (u + v) * (u + v + 1) / 2 + v;
}

// Highest Hermite order: (dd|f) integrals differentiated once.
constexpr int HERMITE_LMAX = 2 * LMAX + LMAX_AUX + 1;

// Stored E tables of one primitive pair of class (la, lb) (PrimPair::e_offset):
// E^x, then E^y, then E^z, each hermite_table_size(la, lb) doubles, entry
// (i, j, t) for i <= la + 1, j <= lb, t <= i + j. The extra i = la + 1 row
// serves the derivative with respect to the center of the first shell.
HOST_DEVICE constexpr int hermite_table_size(int la, int lb) { return (la + 2) * (lb + 1) * (la + lb + 2); }

HOST_DEVICE constexpr int hermite_table_index(int la, int lb, int i, int j, int t)
{
    return (i * (lb + 1) + j) * (la + lb + 2) + t;
}

// Fills one stored E table (one Cartesian direction) for exponents with
// p = alpha + beta and mu = alpha beta / p (Helgaker eqs. 9.5.6 and 9.5.7):
//   E[0][0][0]   = exp(-mu x_ab^2)
//   E[i+1][j][t] = E[i][j][t-1] / (2p) + x_pa E[i][j][t] + (t+1) E[i][j][t+1]
//   E[i][j+1][t] = E[i][j][t-1] / (2p) + x_pb E[i][j][t] + (t+1) E[i][j][t+1]
// with x_ab = A - B, x_pa = P - A, x_pb = P - B. Run once per primitive pair
// on the host (make_pair_data).
inline void hermite_pair_table(int la, int lb, double p, double mu, double x_ab, double x_pa,
                               double x_pb, double *table)
{
    const int imax = la + 1;
    const int tdim = la + lb + 2;
    for (int k = 0; k < hermite_table_size(la, lb); ++k)
        table[k] = 0.0;
    auto at = [&](int i, int j, int t) -> double & { return table[(i * (lb + 1) + j) * tdim + t]; };

    at(0, 0, 0) = exp(-mu * x_ab * x_ab);
    const double one_over_2p = 0.5 / p;
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j <= lb; ++j) {
            if (i == 0 && j == 0)
                continue;
            // Build (i, j) from (i - 1, j) when i > 0, otherwise from (0, j - 1).
            const int pi = (i > 0) ? i - 1 : 0;
            const int pj = (i > 0) ? j : j - 1;
            const double x = (i > 0) ? x_pa : x_pb;
            const int tmax_prev = pi + pj;
            for (int t = 0; t <= i + j; ++t) {
                double e = 0.0;
                if (t > 0)
                    e += one_over_2p * at(pi, pj, t - 1);
                if (t <= tmax_prev)
                    e += x * at(pi, pj, t);
                if (t + 1 <= tmax_prev)
                    e += (t + 1) * at(pi, pj, t + 1);
                at(i, j, t) = e;
            }
        }
    }
}

// E coefficients of a single Cartesian Gaussian x^l exp(-gamma x^2) about
// its own center (an auxiliary function), E[l][t] for l <= lmax, t <= l:
// the recursion above with P = A, so x_pa = 0 and there is no x_ab factor.
// Only t = l, l - 2, ... are nonzero.
template <int LMAXC>
HOST_DEVICE inline void hermite_center_table(double gamma, double E[LMAXC + 1][LMAXC + 1])
{
    const double one_over_2g = 0.5 / gamma;
    UNROLL
    for (int l = 0; l <= LMAXC; ++l)
        UNROLL
        for (int t = 0; t <= LMAXC; ++t)
            E[l][t] = 0.0;
    E[0][0] = 1.0;
    UNROLL
    for (int l = 0; l < LMAXC; ++l) {
        UNROLL
        for (int t = 0; t <= l + 1; ++t) {
            double e = 0.0;
            if (t > 0)
                e += one_over_2g * E[l][t - 1];
            if (t + 1 <= l)
                e += (t + 1) * E[l][t + 1];
            E[l + 1][t] = e;
        }
    }
}

// Hermite Coulomb integrals R[hermite_index(t, u, v)] = R^0_tuv(a, pc) for
// t + u + v <= L (Helgaker eqs. 9.9.18 to 9.9.20):
//   R^n_000       = (-2a)^n F_n(a |pc|^2)
//   R^n_{t+1,u,v} = t R^{n+1}_{t-1,u,v} + pc_x R^{n+1}_{t,u,v}
// and the same for u with pc_y and for v with pc_z. a is the reduced exponent
// of the two charge distributions and pc the vector between their centers.
// Levels run from n = L down to 0; only two are alive at a time, so even
// levels go to R and odd levels to a scratch array, and level 0 ends in R.
template <int L>
HOST_DEVICE inline void hermite_coulomb(double a, const double pc[3], double R[hermite_count(L)])
{
    double F[L + 1];
    boys_function(L, a * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]), F);

    double minus_2a_pow[L + 1];
    minus_2a_pow[0] = 1.0;
    UNROLL
    for (int n = 1; n <= L; ++n)
        minus_2a_pow[n] = -2.0 * a * minus_2a_pow[n - 1];

    double scratch[hermite_count(L)];
    UNROLL
    for (int n = L; n >= 0; --n) {
        double *cur = (n % 2 == 0) ? R : scratch;
        const double *prev = (n % 2 == 0) ? scratch : R;  // level n + 1
        cur[0] = minus_2a_pow[n] * F[n];
        const int top = L - n;
        UNROLL
        for (int t = 0; t <= top; ++t) {
            UNROLL
            for (int u = 0; u <= top - t; ++u) {
                UNROLL
                for (int v = 0; v <= top - t - u; ++v) {
                    if (t > 0) {
                        cur[hermite_index(t, u, v)] =
                            pc[0] * prev[hermite_index(t - 1, u, v)] +
                            (t > 1 ? (t - 1) * prev[hermite_index(t - 2, u, v)] : 0.0);
                    } else if (u > 0) {
                        cur[hermite_index(0, u, v)] =
                            pc[1] * prev[hermite_index(0, u - 1, v)] +
                            (u > 1 ? (u - 1) * prev[hermite_index(0, u - 2, v)] : 0.0);
                    } else if (v > 0) {
                        cur[hermite_index(0, 0, v)] =
                            pc[2] * prev[hermite_index(0, 0, v - 1)] +
                            (v > 1 ? (v - 1) * prev[hermite_index(0, 0, v - 2)] : 0.0);
                    }
                }
            }
        }
    }
}
