// Definitions shared by the CPU and the GPU code. The headers that include
// this file compile with the host compiler (CPU build) and with nvcc (GPU
// build), so the integral code is written once and runs on both.
#pragma once

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

// Full unrolling of a loop whose trip count is a compile-time constant in the
// class kernels, so that the arrays it indexes can stay in registers. Device
// code only: host compilers warn about the pragma under -Wall.
#ifdef __CUDA_ARCH__
#define UNROLL _Pragma("unroll")
#else
#define UNROLL
#endif

constexpr double PI = 3.14159265358979323846;

// Highest angular momentum: s, p, d in the orbital basis (def2-SVP, cc-pVDZ)
// and s, p, d, f in their RI auxiliary bases.
constexpr int LMAX = 2;
constexpr int LMAX_AUX = 3;

// Number of Cartesian functions in a shell: 1, 3, 6, 10, 15 for l = 0 .. 4.
HOST_DEVICE constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }

constexpr int MAX_CART = ncart(LMAX);
constexpr int MAX_CART_AUX = ncart(LMAX_AUX);

// A shell is a group of functions on one atom that share exponents and
// coefficients and differ only in the polynomial x^lx y^ly z^lz with
// lx + ly + lz = l, in PySCF order (for d: xx, xy, xz, yy, yz, zz). Orbital
// and auxiliary shells use the same struct, each indexing its own arrays.
struct Shell {
    int l;             // angular momentum
    int nprim;         // number of primitive Gaussians
    int prim_offset;   // first primitive in the exponent/coefficient arrays
    int offset;        // index of the first function of this shell
    int atom;          // atom the shell sits on
    double center[3];  // atom position, bohr
};

// Orbital shell-pair classes ss, ps, pp, ds, dp, dd (l_i >= l_j), one kernel
// instance each; make_pair_data orders the shell pairs by class.
constexpr int NPAIR_CLASSES = (LMAX + 1) * (LMAX + 2) / 2;

HOST_DEVICE constexpr int pair_class(int la, int lb) { return la * (la + 1) / 2 + lb; }

// A pair of orbital shells with l_i >= l_j. Its primitive pairs that survive
// screening are prims[prim_offset .. prim_offset + nprim - 1].
struct ShellPair {
    int i;
    int j;
    int prim_offset;
    int nprim;
};

// Everything about one pair of primitive Gaussians (alpha on shell i, beta on
// shell j) that does not depend on the auxiliary function, computed once on
// the host:
//   p = alpha + beta, P = (alpha A + beta B) / p, kab = c_alpha c_beta,
// and the Hermite tables E^x, E^y, E^z at e_offset (layout in hermite.h; the
// Gaussian product factor exp(-mu |A - B|^2) is inside E_000). alpha is kept
// for the derivative with respect to the center of shell i.
struct PrimPair {
    double P[3];
    double p;
    double alpha;
    double kab;
    int e_offset;
};

// make_pair_data keeps a primitive pair only when
//   |c_alpha c_beta| (2 pi / p) exp(-mu |A - B|^2) >= PRIM_PAIR_THRESHOLD,
// mu = alpha beta / p, the factor that multiplies every integral of the pair.
// The reference checks decide whether the threshold is safe.
constexpr double PRIM_PAIR_THRESHOLD = 1e-14;
