// CPU reference of the RI-PT2 energy and gradient intermediates: the steps of
// docs/problem.md written as plain loops, parallel with OpenMP, using the
// same integral headers as the GPU code and the same auxiliary batches. It is
// the readable specification of what the GPU code computes.
// Usage: dh_cpu <system dir> [--repeat N] [--tol X] [--batch-mb M] [--save DIR]
// Threads: set OMP_NUM_THREADS.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dispatch_cpu.h"
#include "harness.h"
#include "linalg_cpu.h"
#include "system.h"

using Clock = std::chrono::steady_clock;

// Default size of one batch of 3-index integrals (nao x nao x batch functions).
constexpr double DEFAULT_BATCH_MB = 512.0;

static double ms_since(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// (P|Q) for all auxiliary functions, every ordered shell pair computed once.
static void metric(const System &sys, std::vector<double> &J)
{
    const int naux = sys.naux;
    const int nshells = (int)sys.aux_shells.size();
    J.assign((size_t)naux * naux, 0.0);
#pragma omp parallel for schedule(dynamic)
    for (int c = 0; c < nshells; ++c) {
        double block[MAX_CART_AUX * MAX_CART_AUX];
        const Shell &sc = sys.aux_shells[c];
        for (int d = 0; d < nshells; ++d) {
            const Shell &sd = sys.aux_shells[d];
            TABLE_2C[sc.l][sd.l](sc, sd, sys.aux_exponents.data(), sys.aux_coefficients.data(), block);
            const int nd = ncart(sd.l);
            for (int kc = 0; kc < ncart(sc.l); ++kc)
                for (int kd = 0; kd < nd; ++kd)
                    J[(size_t)(sc.offset + kc) * naux + sd.offset + kd] = block[kc * nd + kd];
        }
    }
}

// A3[(mu * nao + nu) * np + P - p0] = (mu nu|P) for the auxiliary shells of one batch.
static void int3c_batch(const System &sys, const PairData &pd, const AuxBatch &batch, std::vector<double> &A3)
{
    const int nao = sys.nao;
    const int np = batch.p1 - batch.p0;
    for (int cls = 0; cls < NPAIR_CLASSES; ++cls) {
        for (int l = 0; l <= LMAX_AUX; ++l) {
            const int pair0 = pd.class_offset[cls];
            const int npairs = pd.class_offset[cls + 1] - pair0;
            const int shell0 = batch.l_offset[l];
            const int nshells = batch.l_offset[l + 1] - shell0;
            const Block3cFn block_fn = TABLE_3C[cls][l];
#pragma omp parallel for schedule(dynamic)
            for (int task = 0; task < npairs * nshells; ++task) {
                const ShellPair pair = pd.pairs[pair0 + task / nshells];
                const Shell &aux = sys.aux_shells[shell0 + task % nshells];
                const Shell &si = sys.shells[pair.i];
                const Shell &sj = sys.shells[pair.j];
                double block[MAX_CART * MAX_CART * MAX_CART_AUX];
                block_fn(&pd.prims[pair.prim_offset], pair.nprim, pd.hermite_E.data(), aux,
                         sys.aux_exponents.data(), sys.aux_coefficients.data(), block);
                const int ni = ncart(si.l);
                const int nj = ncart(sj.l);
                const int nk = ncart(aux.l);
                const int p = aux.offset - batch.p0;
                for (int a = 0; a < ni; ++a) {
                    for (int b = 0; b < nj; ++b) {
                        const double *v = &block[(a * nj + b) * nk];
                        double *ab = &A3[((size_t)(si.offset + a) * nao + sj.offset + b) * np + p];
                        double *ba = &A3[((size_t)(sj.offset + b) * nao + si.offset + a) * np + p];
                        for (int k = 0; k < nk; ++k) {
                            ab[k] = v[k];
                            ba[k] = v[k];  // the same element when pair.i == pair.j and a == b
                        }
                    }
                }
            }
        }
    }
}

// grad += 4 sum_{mu nu P} Gamma^P_mu nu d(mu nu|P) for the auxiliary shells of
// one batch; gamma_ao[(mu * nao + nu) * np + P - p0] = Gamma^P_mu nu.
static void deriv3c_batch(const System &sys, const PairData &pd, const AuxBatch &batch,
                          const std::vector<double> &gamma_ao, std::vector<double> &grad)
{
    const int nao = sys.nao;
    const int np = batch.p1 - batch.p0;
    for (int cls = 0; cls < NPAIR_CLASSES; ++cls) {
        for (int l = 0; l <= LMAX_AUX; ++l) {
            const int pair0 = pd.class_offset[cls];
            const int npairs = pd.class_offset[cls + 1] - pair0;
            const int shell0 = batch.l_offset[l];
            const int nshells = batch.l_offset[l + 1] - shell0;
            const Deriv3cFn deriv_fn = TABLE_3C_DERIV[cls][l];
#pragma omp parallel
            {
                std::vector<double> local(grad.size(), 0.0);
#pragma omp for schedule(dynamic)
                for (int task = 0; task < npairs * nshells; ++task) {
                    const ShellPair pair = pd.pairs[pair0 + task / nshells];
                    const Shell &aux = sys.aux_shells[shell0 + task % nshells];
                    const Shell &si = sys.shells[pair.i];
                    const Shell &sj = sys.shells[pair.j];
                    // Translational invariance: three centers on one atom add nothing.
                    if (si.atom == sj.atom && si.atom == aux.atom)
                        continue;
                    const int ni = ncart(si.l);
                    const int nj = ncart(sj.l);
                    const int nk = ncart(aux.l);
                    const int p = aux.offset - batch.p0;
                    // (mu nu|P) = (nu mu|P): a pair of two shells carries Gamma_mu nu + Gamma_nu mu.
                    double G[MAX_CART * MAX_CART * MAX_CART_AUX];
                    for (int a = 0; a < ni; ++a) {
                        for (int b = 0; b < nj; ++b) {
                            const size_t ab = ((size_t)(si.offset + a) * nao + sj.offset + b) * np + p;
                            const size_t ba = ((size_t)(sj.offset + b) * nao + si.offset + a) * np + p;
                            for (int k = 0; k < nk; ++k)
                                G[(a * nj + b) * nk + k] =
                                    gamma_ao[ab + k] + (pair.i != pair.j ? gamma_ao[ba + k] : 0.0);
                        }
                    }
                    double dA[3] = {0.0, 0.0, 0.0};
                    double dC[3] = {0.0, 0.0, 0.0};
                    deriv_fn(&pd.prims[pair.prim_offset], pair.nprim, pd.hermite_E.data(), aux,
                             sys.aux_exponents.data(), sys.aux_coefficients.data(), G, dA, dC);
                    for (int d = 0; d < 3; ++d) {
                        local[3 * si.atom + d] += 4.0 * dA[d];
                        local[3 * sj.atom + d] -= 4.0 * (dA[d] + dC[d]);
                        local[3 * aux.atom + d] += 4.0 * dC[d];
                    }
                }
#pragma omp critical
                for (size_t n = 0; n < grad.size(); ++n)
                    grad[n] += local[n];
            }
        }
    }
}

// grad += -2 sum_PQ gamma_PQ d(P|Q), every ordered pair of shells on different atoms.
static void deriv2c(const System &sys, const std::vector<double> &gamma2, std::vector<double> &grad)
{
    const int naux = sys.naux;
    const int nshells = (int)sys.aux_shells.size();
#pragma omp parallel
    {
        std::vector<double> local(grad.size(), 0.0);
#pragma omp for schedule(dynamic)
        for (int c = 0; c < nshells; ++c) {
            const Shell &sc = sys.aux_shells[c];
            for (int d = 0; d < nshells; ++d) {
                const Shell &sd = sys.aux_shells[d];
                if (sc.atom == sd.atom)
                    continue;
                const int nd = ncart(sd.l);
                double G[MAX_CART_AUX * MAX_CART_AUX];
                for (int kc = 0; kc < ncart(sc.l); ++kc)
                    for (int kd = 0; kd < nd; ++kd)
                        G[kc * nd + kd] = gamma2[(size_t)(sc.offset + kc) * naux + sd.offset + kd];
                double dC[3] = {0.0, 0.0, 0.0};
                TABLE_2C_DERIV[sc.l][sd.l](sc, sd, sys.aux_exponents.data(), sys.aux_coefficients.data(), G, dC);
                for (int x = 0; x < 3; ++x) {
                    local[3 * sc.atom + x] -= 2.0 * dC[x];
                    local[3 * sd.atom + x] += 2.0 * dC[x];
                }
            }
        }
#pragma omp critical
        for (size_t n = 0; n < grad.size(); ++n)
            grad[n] += local[n];
    }
}

// T1[mu][a][p] = sum_nu C_vir[nu][a] A3[mu][nu][p] (any orbital block: c_block, ncols columns).
static void half_transform(const System &sys, const double *c_block, int ncols, int np, const std::vector<double> &A3,
                           std::vector<double> &out)
{
    const int nao = sys.nao;
    out.resize((size_t)nao * ncols * np);
    for (int mu = 0; mu < nao; ++mu)
        gemm(true, false, ncols, np, nao, 1.0, c_block, sys.nmo, &A3[(size_t)mu * nao * np], np, 0.0,
             &out[(size_t)mu * ncols * np], np);
}

// One PT2 build: everything in Results, timed per step.
static StepTimes dh_cpu(const System &sys, const PairData &pd, const std::vector<AuxBatch> &batches, Results &res)
{
    const int nao = sys.nao;
    const int naux = sys.naux;
    const int nmo = sys.nmo;
    const int nocc = sys.nocc;
    const int nf = sys.nfrozen;
    const int nact = sys.nact();
    const int nvir = sys.nvir();
    const double *C = sys.mo_coeff.data();
    const double *c_occ = C;
    const double *c_act = C + nf;
    const double *c_vir = C + nocc;
    const double *e_act = sys.mo_energy.data() + nf;
    const double *e_vir = sys.mo_energy.data() + nocc;

    StepTimes times;
    const Clock::time_point start = Clock::now();

    // 1. Metric and its Cholesky factor, (P|Q) = L L^T.
    Clock::time_point t = Clock::now();
    std::vector<double> L;
    metric(sys, L);
    cholesky_lower(naux, L.data());
    times.ms[STEP_METRIC] = ms_since(t);

    // 2, 3. B^Q_oa = sum_P (L^-1)_QP (oa|P), batch by batch over P.
    std::vector<double> B((size_t)nocc * nvir * naux);
    std::vector<double> A3, T1, Rb, H, Gb, GbT, G2;
    for (const AuxBatch &batch : batches) {
        const int np = batch.p1 - batch.p0;
        t = Clock::now();
        A3.assign((size_t)nao * nao * np, 0.0);
        int3c_batch(sys, pd, batch, A3);
        times.ms[STEP_INT3C_B] += ms_since(t);

        t = Clock::now();
        half_transform(sys, c_vir, nvir, np, A3, T1);
        Rb.resize((size_t)nocc * nvir * np);
        gemm(true, false, nocc, nvir * np, nao, 1.0, c_occ, nmo, T1.data(), nvir * np, 0.0, Rb.data(), nvir * np);
        for (size_t row = 0; row < (size_t)nocc * nvir; ++row)
            std::copy(&Rb[row * np], &Rb[row * np] + np, &B[row * naux + batch.p0]);
        times.ms[STEP_TRANSFORM_B] += ms_since(t);
    }
    t = Clock::now();
    solve_lower_rows(naux, L.data(), nocc * nvir, B.data(), naux);
    times.ms[STEP_TRANSFORM_B] += ms_since(t);

    // 4. Pair loop over active i: V_i[a][j][b] = (ia|jb), amplitudes, densities.
    t = Clock::now();
    double *b_act = &B[(size_t)nf * nvir * naux];
    const size_t block = (size_t)nvir * nact * nvir;
    std::vector<double> V(block), amp(block), amp_t(block), amp_p(block), amp_tp(block);
    std::vector<double> gamma3((size_t)nact * nvir * naux);
    res.p_occ.assign((size_t)nact * nact, 0.0);
    res.p_vir.assign((size_t)nvir * nvir, 0.0);
    double e_os = 0.0;
    double e_ss = 0.0;
    for (int i = 0; i < nact; ++i) {
        gemm(false, true, nvir, nact * nvir, naux, 1.0, b_act + (size_t)i * nvir * naux, naux, b_act, naux, 0.0,
             V.data(), nact * nvir);
        // t = V / D and Tt = (c_os + c_ss) t - c_ss t^T, in [a][j][b] and [j][a][b] order.
#pragma omp parallel for reduction(+ : e_os, e_ss) schedule(static)
        for (int a = 0; a < nvir; ++a) {
            for (int j = 0; j < nact; ++j) {
                for (int b = 0; b < nvir; ++b) {
                    const size_t idx = ((size_t)a * nact + j) * nvir + b;
                    const double v = V[idx];
                    const double v_swap = V[((size_t)b * nact + j) * nvir + a];
                    const double denom = e_act[i] + e_act[j] - e_vir[a] - e_vir[b];
                    const double t_ab = v / denom;
                    const double t_ba = v_swap / denom;
                    const double tt = (sys.c_os + sys.c_ss) * t_ab - sys.c_ss * t_ba;
                    const size_t perm = ((size_t)j * nvir + a) * nvir + b;
                    amp[idx] = t_ab;
                    amp_t[idx] = tt;
                    amp_p[perm] = t_ab;
                    amp_tp[perm] = tt;
                    e_os += v * t_ab;
                    e_ss += v * (t_ab - t_ba);
                }
            }
        }
        gemm(false, false, nvir, naux, nact * nvir, 1.0, amp_t.data(), nact * nvir, b_act, naux, 0.0,
             &gamma3[(size_t)i * nvir * naux], naux);
        gemm(false, true, nvir, nvir, nact * nvir, 2.0, amp_t.data(), nact * nvir, amp.data(), nact * nvir, 1.0,
             res.p_vir.data(), nvir);
        gemm(false, true, nact, nact, nvir * nvir, -2.0, amp_tp.data(), nvir * nvir, amp_p.data(), nvir * nvir, 1.0,
             res.p_occ.data(), nact);
    }
    res.e_os = e_os;
    res.e_ss = e_ss;
    times.ms[STEP_PAIR_LOOP] = ms_since(t);

    // 5. Raw auxiliary basis: Gamma = L^-T Gh, c = L^-T B; gamma_PQ = sum_ia Gamma^P_ia c^Q_ia.
    t = Clock::now();
    solve_lower_transpose_rows(naux, L.data(), nact * nvir, gamma3.data(), naux);
    solve_lower_transpose_rows(naux, L.data(), nact * nvir, b_act, naux);
    std::vector<double> gamma2((size_t)naux * naux);
    gemm(true, false, naux, naux, nact * nvir, 1.0, gamma3.data(), naux, b_act, naux, 0.0, gamma2.data(), naux);
    times.ms[STEP_BACK_TRANSFORM] = ms_since(t);

    // 6, 7, 8. Gradient pass over the same batches.
    std::vector<double> X((size_t)nao * nact, 0.0);
    std::vector<double> Z((size_t)nao * nvir, 0.0);
    res.grad_ns.assign((size_t)sys.natoms * 3, 0.0);
    for (const AuxBatch &batch : batches) {
        const int np = batch.p1 - batch.p0;
        t = Clock::now();
        A3.assign((size_t)nao * nao * np, 0.0);
        int3c_batch(sys, pd, batch, A3);
        times.ms[STEP_INT3C_GRAD] += ms_since(t);

        t = Clock::now();
        Gb.resize((size_t)nact * nvir * np);
        for (size_t row = 0; row < (size_t)nact * nvir; ++row)
            std::copy(&gamma3[row * naux + batch.p0], &gamma3[row * naux + batch.p0] + np, &Gb[row * np]);
        // X_mu,i = sum_aP (mu a|P) Gamma^P_ia
        half_transform(sys, c_vir, nvir, np, A3, T1);
        gemm(false, true, nao, nact, nvir * np, 1.0, T1.data(), nvir * np, Gb.data(), nvir * np, 1.0, X.data(), nact);
        // Z_mu,a = sum_iP (mu i|P) Gamma^P_ia
        half_transform(sys, c_act, nact, np, A3, H);
        GbT.resize(Gb.size());
        for (int i = 0; i < nact; ++i)
            for (int a = 0; a < nvir; ++a)
                std::copy(&Gb[((size_t)i * nvir + a) * np], &Gb[((size_t)i * nvir + a) * np] + np,
                          &GbT[((size_t)a * nact + i) * np]);
        gemm(false, true, nao, nvir, nact * np, 1.0, H.data(), nact * np, GbT.data(), nact * np, 1.0, Z.data(), nvir);
        // Gamma^P_mu nu = sum_ia C_mu,i C_nu,a Gamma^P_ia, written over A3.
        G2.resize((size_t)nact * nao * np);
        for (int i = 0; i < nact; ++i)
            gemm(false, false, nao, np, nvir, 1.0, c_vir, nmo, &Gb[(size_t)i * nvir * np], np, 0.0,
                 &G2[(size_t)i * nao * np], np);
        gemm(false, false, nao, nao * np, nact, 1.0, c_act, nmo, G2.data(), nao * np, 0.0, A3.data(), nao * np);
        times.ms[STEP_TRANSFORM_GRAD] += ms_since(t);

        t = Clock::now();
        deriv3c_batch(sys, pd, batch, A3, res.grad_ns);
        times.ms[STEP_DERIV_3C] += ms_since(t);
    }

    // 9. Y = 4 C^T [X Z] and the two-center derivative terms.
    t = Clock::now();
    res.y_occ.resize((size_t)nmo * nact);
    res.y_vir.resize((size_t)nmo * nvir);
    gemm(true, false, nmo, nact, nao, 4.0, C, nmo, X.data(), nact, 0.0, res.y_occ.data(), nact);
    gemm(true, false, nmo, nvir, nao, 4.0, C, nmo, Z.data(), nvir, 0.0, res.y_vir.data(), nvir);
    deriv2c(sys, gamma2, res.grad_ns);
    times.ms[STEP_FINISH] = ms_since(t);

    times.total = ms_since(start);
    return times;
}

int main(int argc, char **argv)
{
    Options opt = parse_options(argc, argv, 1);
    if (opt.mixed) {
        fprintf(stderr, "Error: --mixed is an option of dh_gpu\n");
        return EXIT_FAILURE;
    }

    System sys;
    load_system(opt.dir, sys);
    PairData pair_data = make_pair_data(sys);
    print_system(sys, (int)pair_data.all_shell_pairs);
    print_pair_data(pair_data);

    const double batch_mb = opt.batch_mb > 0 ? opt.batch_mb : DEFAULT_BATCH_MB;
    const int max_functions = std::max(1, (int)(batch_mb * 1e6 / (8.0 * sys.nao * sys.nao)));
    std::vector<AuxBatch> batches = plan_aux_batches(sys, max_functions);
    printf("auxiliary batches: %zu of at most %d functions (%.3g MB of 3-index integrals each)\n", batches.size(),
           max_functions, batch_mb);
#ifdef _OPENMP
    printf("device CPU, %d OpenMP threads\n", omp_get_max_threads());
#else
    printf("device CPU, 1 thread (built without OpenMP)\n");
#endif

    Results res;
    std::vector<StepTimes> runs;
    for (int run = 0; run < opt.repeats; ++run) {
        runs.push_back(dh_cpu(sys, pair_data, batches, res));
        // Check outside the timed region, before the next build overwrites res.
        if (!check_results(sys, res, opt.tolerance, false).pass) {
            fprintf(stderr, "Correctness check failed on run %d of %d\n", run + 1, opt.repeats);
            break;
        }
    }

    StepTimes median = median_run(runs);
    print_times(median, (int)runs.size());
    CheckResult check = check_results(sys, res, opt.tolerance);
    print_result_line(sys, median, check);
    if (!opt.save_dir.empty())
        save_results(opt.save_dir, res);
    return check.pass ? 0 : 1;
}
