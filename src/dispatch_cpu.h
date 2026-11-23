// Run-time angular momenta -> template instances of integrals.h, for the CPU
// reference. The GPU driver instantiates the same templates as kernels.
#pragma once

#include <array>

#include "integrals.h"

static_assert(LMAX == 2 && LMAX_AUX == 3, "update the dispatch tables in dispatch_cpu.h");

using Block3cFn = void (*)(const PrimPair *, int, const double *, const Shell &, const double *, const double *,
                           double *);
using Deriv3cFn = void (*)(const PrimPair *, int, const double *, const Shell &, const double *, const double *,
                           const double *, double *, double *);
using Block2cFn = void (*)(const Shell &, const Shell &, const double *, const double *, double *);
using Deriv2cFn = void (*)(const Shell &, const Shell &, const double *, const double *, const double *, double *);

template <int LA, int LB>
constexpr std::array<Block3cFn, LMAX_AUX + 1> row_3c()
{
    return {&shell_triple_3c<LA, LB, 0>, &shell_triple_3c<LA, LB, 1>, &shell_triple_3c<LA, LB, 2>,
            &shell_triple_3c<LA, LB, 3>};
}

template <int LA, int LB>
constexpr std::array<Deriv3cFn, LMAX_AUX + 1> row_3c_deriv()
{
    return {&shell_triple_3c_deriv<LA, LB, 0>, &shell_triple_3c_deriv<LA, LB, 1>,
            &shell_triple_3c_deriv<LA, LB, 2>, &shell_triple_3c_deriv<LA, LB, 3>};
}

template <int LC>
constexpr std::array<Block2cFn, LMAX_AUX + 1> row_2c()
{
    return {&shell_pair_2c<LC, 0>, &shell_pair_2c<LC, 1>, &shell_pair_2c<LC, 2>, &shell_pair_2c<LC, 3>};
}

template <int LC>
constexpr std::array<Deriv2cFn, LMAX_AUX + 1> row_2c_deriv()
{
    return {&shell_pair_2c_deriv<LC, 0>, &shell_pair_2c_deriv<LC, 1>, &shell_pair_2c_deriv<LC, 2>,
            &shell_pair_2c_deriv<LC, 3>};
}

// Rows in pair_class order: ss, ps, pp, ds, dp, dd; columns l of the auxiliary shell.
static const std::array<Block3cFn, LMAX_AUX + 1> TABLE_3C[NPAIR_CLASSES] = {
    row_3c<0, 0>(), row_3c<1, 0>(), row_3c<1, 1>(), row_3c<2, 0>(), row_3c<2, 1>(), row_3c<2, 2>()};
static const std::array<Deriv3cFn, LMAX_AUX + 1> TABLE_3C_DERIV[NPAIR_CLASSES] = {
    row_3c_deriv<0, 0>(), row_3c_deriv<1, 0>(), row_3c_deriv<1, 1>(),
    row_3c_deriv<2, 0>(), row_3c_deriv<2, 1>(), row_3c_deriv<2, 2>()};
static const std::array<Block2cFn, LMAX_AUX + 1> TABLE_2C[LMAX_AUX + 1] = {row_2c<0>(), row_2c<1>(), row_2c<2>(),
                                                                          row_2c<3>()};
static const std::array<Deriv2cFn, LMAX_AUX + 1> TABLE_2C_DERIV[LMAX_AUX + 1] = {
    row_2c_deriv<0>(), row_2c_deriv<1>(), row_2c_deriv<2>(), row_2c_deriv<3>()};
