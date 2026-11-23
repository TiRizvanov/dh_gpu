// Command-line options, timing table, correctness check and output files
// shared by the CPU driver (dh_cpu.cpp) and the GPU driver (dh_gpu.cu).
#pragma once

#include <string>
#include <vector>

#include "system.h"

struct Options {
    std::string dir;       // data/<system>
    int repeats;           // number of timed PT2 builds
    double tolerance;      // largest allowed error of any checked result
    double batch_mb;       // auxiliary batch size in MB of 3-index integrals; 0 = automatic
    std::string save_dir;  // write the results there (tools/finish_gradient.py); empty = no
    bool mixed;            // dh_gpu only: the V and Gh products of the pair loop in FP32
};

// <program> <system dir> [--repeat N] [--tol X] [--batch-mb M] [--save DIR] [--mixed]
Options parse_options(int argc, char **argv, int default_repeats);

// The parts of one PT2 build (docs/problem.md), in milliseconds.
enum Step {
    STEP_METRIC,          // 1  (P|Q) and its Cholesky factor L
    STEP_INT3C_B,         // 2  (mu nu|P), B pass
    STEP_TRANSFORM_B,     // 3  (mu nu|P) -> (ia|P) -> B = L^-1 (ia|P)
    STEP_PAIR_LOOP,       // 4  amplitudes, E_os, E_ss, Gh, P_occ, P_vir
    STEP_BACK_TRANSFORM,  // 5  Gamma = L^-T Gh, c = L^-T B, gamma = Gamma^T c
    STEP_INT3C_GRAD,      // 6  (mu nu|P), gradient pass
    STEP_TRANSFORM_GRAD,  // 7  X, Z and Gamma^P_mu nu
    STEP_DERIV_3C,        // 8  4 sum Gamma^P_mu nu d(mu nu|P)
    STEP_FINISH,          // 9  Y = 4 C^T [X Z], -2 sum gamma_PQ d(P|Q)
    STEP_DOWNLOAD,        //    results to the host (GPU only)
    NSTEPS
};

struct StepTimes {
    double ms[NSTEPS] = {};
    double total = 0;
};

// What both drivers compute (tools/dh_reference.py, pt2_intermediates).
struct Results {
    double e_os = 0;
    double e_ss = 0;
    std::vector<double> p_occ;    // nact x nact
    std::vector<double> p_vir;    // nvir x nvir
    std::vector<double> y_occ;    // nmo x nact
    std::vector<double> y_vir;    // nmo x nvir
    std::vector<double> grad_ns;  // natoms x 3
};

struct CheckResult {
    double max_error;  // largest error over all checked quantities
    bool pass;
};

void print_system(const System &sys, int nshell_pairs);

// The run with the median total time (the upper one for an even count), so
// the printed steps add up to the printed total.
StepTimes median_run(std::vector<StepTimes> runs);
void print_times(const StepTimes &median, int nruns);

// Compares res with the reference in sys. Repeated builds skip the report.
CheckResult check_results(const System &sys, const Results &res, double tolerance, bool print_details = true);

// One line to paste into log.txt.
void print_result_line(const System &sys, const StepTimes &median, const CheckResult &check);

// pt2_energy.txt (e_os e_ss) and the arrays as raw float64 .bin files.
void save_results(const std::string &dir, const Results &res);
