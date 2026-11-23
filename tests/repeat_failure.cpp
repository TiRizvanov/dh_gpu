// Exercise the real CPU driver with a bad result on a chosen repetition.
// Only the check is wrapped; the numerical calculation is unchanged.
#include <cstdlib>

#include "../src/harness.h"

static CheckResult test_check_results(const System &sys, const Results &res, double tolerance,
                                      bool print_details = true);

#define check_results test_check_results
#include "../src/dh_cpu.cpp"
#undef check_results

static CheckResult test_check_results(const System &sys, const Results &res, double tolerance, bool print_details)
{
    static int run = 0;
    if (!print_details) {
        ++run;
        fprintf(stderr, "checked run %d\n", run);
    }

    const char *fail_run = std::getenv("TEST_FAIL_RUN");
    if (fail_run && run == std::atoi(fail_run)) {
        Results bad = res;
        bad.e_os += 1.0;
        return check_results(sys, bad, tolerance, print_details);
    }
    return check_results(sys, res, tolerance, print_details);
}
