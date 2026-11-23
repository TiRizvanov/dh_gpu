#include "harness.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

static const char *STEP_LABELS[NSTEPS] = {
    "1  metric (P|Q), Cholesky",
    "2  3c integrals, B pass",
    "3  transform to B",
    "4  PT2 pair loop",
    "5  back-transform, gamma",
    "6  3c integrals, gradient pass",
    "7  transforms, gradient pass",
    "8  3c derivative contraction",
    "9  Y, 2c derivatives",
    "   download",
};

static void usage(const char *program)
{
    fprintf(stderr, "Usage: %s <system dir> [--repeat N] [--tol X] [--batch-mb M] [--save DIR] [--mixed]\n",
            program);
    fprintf(stderr, "  e.g. %s data/water16_def2svp_b2plyp --repeat 3\n", program);
    exit(EXIT_FAILURE);
}

Options parse_options(int argc, char **argv, int default_repeats)
{
    Options opt{"", default_repeats, 1e-8, 0.0, "", false};
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc)
            opt.repeats = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tol") == 0 && i + 1 < argc)
            opt.tolerance = atof(argv[++i]);
        else if (strcmp(argv[i], "--batch-mb") == 0 && i + 1 < argc)
            opt.batch_mb = atof(argv[++i]);
        else if (strcmp(argv[i], "--save") == 0 && i + 1 < argc)
            opt.save_dir = argv[++i];
        else if (strcmp(argv[i], "--mixed") == 0)
            opt.mixed = true;
        else if (argv[i][0] != '-' && opt.dir.empty())
            opt.dir = argv[i];
        else
            usage(argv[0]);
    }
    if (opt.dir.empty() || opt.repeats < 1 || opt.tolerance <= 0 || opt.batch_mb < 0)
        usage(argv[0]);
    return opt;
}

void print_system(const System &sys, int nshell_pairs)
{
    printf("system %s (%s): %d atoms, %d basis functions, %zu shells, %d shell pairs, %d auxiliary functions, "
           "%zu auxiliary shells\n",
           sys.name.c_str(), sys.method.c_str(), sys.natoms, sys.nao, sys.shells.size(), nshell_pairs, sys.naux,
           sys.aux_shells.size());
    printf("orbitals: %d occupied (%d frozen, %d active), %d virtual; c_os %.4f, c_ss %.4f\n", sys.nocc,
           sys.nfrozen, sys.nact(), sys.nvir(), sys.c_os, sys.c_ss);
}

StepTimes median_run(std::vector<StepTimes> runs)
{
    std::sort(runs.begin(), runs.end(), [](const StepTimes &a, const StepTimes &b) { return a.total < b.total; });
    return runs[runs.size() / 2];
}

void print_times(const StepTimes &m, int nruns)
{
    printf("time in ms, run with the median total of %d run%s\n", nruns, nruns == 1 ? "" : "s");
    for (int s = 0; s < NSTEPS; ++s)
        printf("  %-32s %12.3f\n", STEP_LABELS[s], m.ms[s]);
    printf("  %-32s %12.3f\n", "total", m.total);
}

// max |a - b| over all entries; NaN in a counts as an infinite error.
static double max_abs_diff(const std::vector<double> &a, const std::vector<double> &b)
{
    if (a.size() != b.size())
        return INFINITY;
    double err = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(a[i] - b[i]);
        if (!(d <= err))  // also catches NaN
            err = std::isnan(d) ? INFINITY : d;
    }
    return err;
}

CheckResult check_results(const System &sys, const Results &res, double tolerance, bool print_details)
{
    const double err_os = std::fabs(res.e_os - sys.ref_e_os);
    const double err_ss = std::fabs(res.e_ss - sys.ref_e_ss);
    const double errors[] = {
        std::isnan(err_os) ? INFINITY : err_os,
        std::isnan(err_ss) ? INFINITY : err_ss,
        max_abs_diff(res.p_occ, sys.ref_p_occ),
        max_abs_diff(res.p_vir, sys.ref_p_vir),
        max_abs_diff(res.y_occ, sys.ref_y_occ),
        max_abs_diff(res.y_vir, sys.ref_y_vir),
        max_abs_diff(res.grad_ns, sys.ref_grad_ns),
    };
    double max_error = 0.0;
    for (double e : errors)
        max_error = std::max(max_error, e);
    const bool pass = max_error <= tolerance;
    if (!print_details)
        return {max_error, pass};

    const double e_pt2 = sys.c_os * res.e_os + sys.c_ss * res.e_ss;
    const double e_pt2_ref = sys.c_os * sys.ref_e_os + sys.c_ss * sys.ref_e_ss;
    printf("check against the reference (tools/dh_reference.py, PySCF integrals)\n");
    printf("  E_os                      %18.12f Ha   (reference %.12f, diff %.1e)\n", res.e_os, sys.ref_e_os,
           res.e_os - sys.ref_e_os);
    printf("  E_ss                      %18.12f Ha   (reference %.12f, diff %.1e)\n", res.e_ss, sys.ref_e_ss,
           res.e_ss - sys.ref_e_ss);
    printf("  max |P_occ - ref|         %12.3e\n", errors[2]);
    printf("  max |P_vir - ref|         %12.3e\n", errors[3]);
    printf("  max |Y_occ - ref|         %12.3e\n", errors[4]);
    printf("  max |Y_vir - ref|         %12.3e\n", errors[5]);
    printf("  max |grad_ns - ref|       %12.3e   (tolerance %.1e for every line)\n", errors[6], tolerance);
    printf("  E_PT2 = c_os E_os + c_ss E_ss %14.10f Ha (reference %.10f)\n", e_pt2, e_pt2_ref);
    printf("  E_total = E_SCF + E_PT2   %18.10f Ha\n", sys.e_scf + e_pt2);
    printf("%s\n", pass ? "PASS" : "FAIL");
    return {max_error, pass};
}

void print_result_line(const System &sys, const StepTimes &m, const CheckResult &check)
{
    printf("RESULT %s total_ms=%.3f pair_loop_ms=%.3f int3c_ms=%.3f deriv3c_ms=%.3f max_err=%.2e %s\n",
           sys.name.c_str(), m.total, m.ms[STEP_PAIR_LOOP], m.ms[STEP_INT3C_B] + m.ms[STEP_INT3C_GRAD],
           m.ms[STEP_DERIV_3C], check.max_error, check.pass ? "PASS" : "FAIL");
}

static void write_doubles(const std::string &path, const std::vector<double> &values)
{
    FILE *file = fopen(path.c_str(), "wb");
    if (!file || fwrite(values.data(), sizeof(double), values.size(), file) != values.size()) {
        fprintf(stderr, "Error: cannot write %s\n", path.c_str());
        exit(EXIT_FAILURE);
    }
    fclose(file);
}

void save_results(const std::string &dir, const Results &res)
{
    std::error_code ignored;  // a failure shows up when the files are opened below
    std::filesystem::create_directories(dir, ignored);
    FILE *file = fopen((dir + "/pt2_energy.txt").c_str(), "w");
    if (!file) {
        fprintf(stderr, "Error: cannot write to %s\n", dir.c_str());
        exit(EXIT_FAILURE);
    }
    fprintf(file, "e_os %.17g\ne_ss %.17g\n", res.e_os, res.e_ss);
    fclose(file);
    write_doubles(dir + "/p_occ.bin", res.p_occ);
    write_doubles(dir + "/p_vir.bin", res.p_vir);
    write_doubles(dir + "/y_occ.bin", res.y_occ);
    write_doubles(dir + "/y_vir.bin", res.y_vir);
    write_doubles(dir + "/grad_ns.bin", res.grad_ns);
    printf("results written to %s\n", dir.c_str());
}
