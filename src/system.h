// One test system as written by tools/export_system.py: orbital and
// auxiliary basis, MO coefficients and energies, and the reference results.
// Host memory only.
#pragma once

#include <string>
#include <vector>

#include "common.h"

struct Atom {
    int charge;
    double xyz[3];  // bohr
};

struct System {
    std::string name;
    std::string method;
    int natoms = 0;
    int nao = 0;      // orbital basis functions
    int naux = 0;     // auxiliary basis functions
    int nmo = 0;      // molecular orbitals
    int nocc = 0;     // doubly occupied orbitals, frozen core included
    int nfrozen = 0;  // frozen core orbitals, the lowest nfrozen
    double c_os = 0;  // E_PT2 = c_os E_os + c_ss E_ss
    double c_ss = 0;
    double e_scf = 0;
    std::vector<Atom> atoms;

    std::vector<Shell> shells;  // orbital basis, file order
    std::vector<double> exponents;
    std::vector<double> coefficients;  // normalization included

    // Auxiliary basis, sorted by angular momentum (stable), functions
    // renumbered in that order: shells aux_l_offset[l] .. aux_l_offset[l+1]-1
    // have angular momentum l. The PT2 results do not depend on the order of
    // the auxiliary functions.
    std::vector<Shell> aux_shells;
    std::vector<double> aux_exponents;
    std::vector<double> aux_coefficients;
    int aux_l_offset[LMAX_AUX + 2] = {};

    std::vector<double> mo_coeff;   // nao x nmo, column p is orbital p
    std::vector<double> mo_energy;  // nmo

    // Reference results (tools/dh_reference.py).
    double ref_e_os = 0;
    double ref_e_ss = 0;
    std::vector<double> ref_p_occ;    // nact x nact
    std::vector<double> ref_p_vir;    // nvir x nvir
    std::vector<double> ref_y_occ;    // nmo x nact
    std::vector<double> ref_y_vir;    // nmo x nvir
    std::vector<double> ref_grad_ns;  // natoms x 3

    int nact() const { return nocc - nfrozen; }
    int nvir() const { return nmo - nocc; }
};

// Reads data/<name>/ into sys. Prints an error and exits on any problem.
void load_system(const std::string &dir, System &sys);

// Orbital shell pairs with their precomputed primitive pairs. Primitive pairs
// below the threshold are dropped, and so are shell pairs left with none.
// Pairs hold the higher-l shell first and are ordered by class, then by
// decreasing primitive count: class c is
// pairs[class_offset[c] .. class_offset[c + 1] - 1].
struct PairData {
    std::vector<ShellPair> pairs;
    int class_offset[NPAIR_CLASSES + 1] = {};
    std::vector<PrimPair> prims;    // by ShellPair::prim_offset
    std::vector<double> hermite_E;  // E tables, by PrimPair::e_offset (hermite.h)
    size_t all_shell_pairs = 0;     // before screening
    size_t all_prim_pairs = 0;
};

PairData make_pair_data(const System &sys, double threshold = PRIM_PAIR_THRESHOLD);

// One line: how many primitive and shell pairs survived; one line per class.
void print_pair_data(const PairData &data);

// A contiguous range of auxiliary shells processed together: functions
// p0 .. p1-1, shells shell_begin .. shell_end-1, of which the shells
// l_offset[l] .. l_offset[l+1]-1 have angular momentum l.
struct AuxBatch {
    int shell_begin;
    int shell_end;
    int p0;
    int p1;
    int l_offset[LMAX_AUX + 2];
};

// Splits the auxiliary shells into the fewest batches of at most max_functions
// functions (at least one shell per batch), the remainder in the first batch:
// dh_gpu reuses the last batch of the B pass in the gradient pass, so the
// batches it recomputes are as small as they can be.
std::vector<AuxBatch> plan_aux_batches(const System &sys, int max_functions);
