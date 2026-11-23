#include "system.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "hermite.h"

static void fail(const std::string &message)
{
    fprintf(stderr, "Error: %s\n", message.c_str());
    exit(EXIT_FAILURE);
}

// Reads exactly count float64 values; a size mismatch means a wrong or stale file.
static std::vector<double> read_doubles(const std::string &path, size_t count)
{
    FILE *file = fopen(path.c_str(), "rb");
    if (!file)
        fail("cannot open " + path);

    std::vector<double> values(count);
    const size_t got = fread(values.data(), sizeof(double), count, file);
    const bool at_end = (fgetc(file) == EOF);
    fclose(file);
    if (got != count || !at_end)
        fail(path + ": expected exactly " + std::to_string(count) + " doubles");
    return values;
}

// system.txt: one "key value..." pair per line, '#' starts a comment line.
static void read_header(const std::string &path, System &sys)
{
    std::ifstream in(path);
    if (!in)
        fail("cannot open " + path);

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream fields(line);
        std::string key;
        fields >> key;
        if (key == "name")
            fields >> sys.name;
        else if (key == "method")
            fields >> sys.method;
        else if (key == "natoms")
            fields >> sys.natoms;
        else if (key == "nao")
            fields >> sys.nao;
        else if (key == "naux")
            fields >> sys.naux;
        else if (key == "nmo")
            fields >> sys.nmo;
        else if (key == "nocc")
            fields >> sys.nocc;
        else if (key == "nfrozen")
            fields >> sys.nfrozen;
        else if (key == "c_os")
            fields >> sys.c_os;
        else if (key == "c_ss")
            fields >> sys.c_ss;
        else if (key == "e_scf")
            fields >> sys.e_scf;
        else if (key == "e_os")
            fields >> sys.ref_e_os;
        else if (key == "e_ss")
            fields >> sys.ref_e_ss;
        else if (key == "atom") {
            Atom atom;
            fields >> atom.charge >> atom.xyz[0] >> atom.xyz[1] >> atom.xyz[2];
            if (!fields)
                fail(path + ": bad atom line: " + line);
            sys.atoms.push_back(atom);
        }
    }
    if (sys.nao <= 0 || sys.naux <= 0 || sys.nmo <= 0 || sys.nocc <= sys.nfrozen || sys.nfrozen < 0 ||
        sys.nmo <= sys.nocc || sys.natoms != (int)sys.atoms.size())
        fail(path + ": missing or inconsistent sizes");
}

// basis.txt / auxbasis.txt: "shell l nprim offset atom x y z", then nprim
// lines "exponent coefficient".
static void read_basis(const std::string &path, int lmax, int nfunctions, int natoms, std::vector<Shell> &shells,
                       std::vector<double> &exponents, std::vector<double> &coefficients)
{
    std::ifstream in(path);
    if (!in)
        fail("cannot open " + path);

    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string word;
        if (!(fields >> word) || word != "shell")
            continue;

        Shell sh;
        fields >> sh.l >> sh.nprim >> sh.offset >> sh.atom >> sh.center[0] >> sh.center[1] >> sh.center[2];
        if (!fields || sh.l < 0 || sh.l > lmax || sh.nprim <= 0 || sh.atom < 0 || sh.atom >= natoms)
            fail(path + ": bad shell line (l > " + std::to_string(lmax) + "?): " + line);
        if (sh.offset < 0 || sh.offset + ncart(sh.l) > nfunctions)
            fail(path + ": shell goes past the number of functions: " + line);

        sh.prim_offset = (int)exponents.size();
        for (int p = 0; p < sh.nprim; ++p) {
            double exponent, coefficient;
            if (!(in >> exponent >> coefficient))
                fail(path + ": missing primitives after: " + line);
            exponents.push_back(exponent);
            coefficients.push_back(coefficient);
        }
        shells.push_back(sh);
    }
    int count = 0;
    for (const Shell &sh : shells)
        count += ncart(sh.l);
    if (shells.empty() || count != nfunctions)
        fail(path + ": the shells do not cover the " + std::to_string(nfunctions) + " functions");
}

// Stable sort of the auxiliary shells by angular momentum, functions renumbered.
static void sort_aux_shells(System &sys)
{
    std::stable_sort(sys.aux_shells.begin(), sys.aux_shells.end(),
                     [](const Shell &a, const Shell &b) { return a.l < b.l; });
    int offset = 0;
    for (int l = 0; l <= LMAX_AUX + 1; ++l)
        sys.aux_l_offset[l] = 0;
    for (size_t s = 0; s < sys.aux_shells.size(); ++s) {
        sys.aux_shells[s].offset = offset;
        offset += ncart(sys.aux_shells[s].l);
        ++sys.aux_l_offset[sys.aux_shells[s].l + 1];
    }
    for (int l = 0; l <= LMAX_AUX; ++l)
        sys.aux_l_offset[l + 1] += sys.aux_l_offset[l];
}

void load_system(const std::string &dir, System &sys)
{
    read_header(dir + "/system.txt", sys);
    read_basis(dir + "/basis.txt", LMAX, sys.nao, sys.natoms, sys.shells, sys.exponents, sys.coefficients);
    read_basis(dir + "/auxbasis.txt", LMAX_AUX, sys.naux, sys.natoms, sys.aux_shells, sys.aux_exponents,
               sys.aux_coefficients);
    sort_aux_shells(sys);

    const int nact = sys.nact();
    const int nvir = sys.nvir();
    sys.mo_coeff = read_doubles(dir + "/mo_coeff.bin", (size_t)sys.nao * sys.nmo);
    sys.mo_energy = read_doubles(dir + "/mo_energy.bin", sys.nmo);
    sys.ref_p_occ = read_doubles(dir + "/ref_p_occ.bin", (size_t)nact * nact);
    sys.ref_p_vir = read_doubles(dir + "/ref_p_vir.bin", (size_t)nvir * nvir);
    sys.ref_y_occ = read_doubles(dir + "/ref_y_occ.bin", (size_t)sys.nmo * nact);
    sys.ref_y_vir = read_doubles(dir + "/ref_y_vir.bin", (size_t)sys.nmo * nvir);
    sys.ref_grad_ns = read_doubles(dir + "/ref_grad_ns.bin", (size_t)sys.natoms * 3);
}

PairData make_pair_data(const System &sys, double threshold)
{
    PairData data;
    const int nshells = (int)sys.shells.size();
    for (int i = 0; i < nshells; ++i) {
        for (int j = 0; j <= i; ++j) {
            // The shell with the higher l goes first, so the E tables of a class
            // always have the same (la, lb) layout.
            int ia = i;
            int ib = j;
            if (sys.shells[ia].l < sys.shells[ib].l)
                std::swap(ia, ib);
            const Shell &sa = sys.shells[ia];
            const Shell &sb = sys.shells[ib];
            double ab[3];
            for (int d = 0; d < 3; ++d)
                ab[d] = sa.center[d] - sb.center[d];
            const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            const int table_size = hermite_table_size(sa.l, sb.l);

            ShellPair pair{ia, ib, (int)data.prims.size(), 0};
            for (int ip = 0; ip < sa.nprim; ++ip) {
                const double alpha = sys.exponents[sa.prim_offset + ip];
                const double ca = sys.coefficients[sa.prim_offset + ip];
                for (int jp = 0; jp < sb.nprim; ++jp) {
                    const double beta = sys.exponents[sb.prim_offset + jp];
                    const double cb = sys.coefficients[sb.prim_offset + jp];
                    ++data.all_prim_pairs;

                    const double p = alpha + beta;
                    const double mu = alpha * beta / p;
                    if (std::fabs(ca * cb) * (2.0 * PI / p) * std::exp(-mu * ab2) < threshold)
                        continue;

                    PrimPair pp;
                    pp.p = p;
                    pp.alpha = alpha;
                    pp.kab = ca * cb;
                    pp.e_offset = (int)data.hermite_E.size();
                    data.hermite_E.resize(data.hermite_E.size() + 3 * (size_t)table_size);
                    for (int d = 0; d < 3; ++d) {
                        pp.P[d] = (alpha * sa.center[d] + beta * sb.center[d]) / p;
                        hermite_pair_table(sa.l, sb.l, p, mu, ab[d], pp.P[d] - sa.center[d], pp.P[d] - sb.center[d],
                                           &data.hermite_E[pp.e_offset + d * (size_t)table_size]);
                    }
                    data.prims.push_back(pp);
                    ++pair.nprim;
                }
            }
            ++data.all_shell_pairs;
            if (pair.nprim > 0)
                data.pairs.push_back(pair);
        }
    }

    // Order the shell pairs by class (ss, ps, pp, ds, dp, dd) so that each
    // class is one contiguous range with its own kernel instance, and inside a
    // class by primitive count, so that the pairs one GPU warp takes together
    // have loops of similar length. The sort is stable; the primitive pairs
    // stay where they are.
    auto class_of = [&sys](const ShellPair &pair) { return pair_class(sys.shells[pair.i].l, sys.shells[pair.j].l); };
    std::stable_sort(data.pairs.begin(), data.pairs.end(), [&class_of](const ShellPair &a, const ShellPair &b) {
        return class_of(a) != class_of(b) ? class_of(a) < class_of(b) : a.nprim > b.nprim;
    });
    for (const ShellPair &pair : data.pairs)
        ++data.class_offset[class_of(pair) + 1];
    for (int c = 0; c < NPAIR_CLASSES; ++c)
        data.class_offset[c + 1] += data.class_offset[c];
    return data;
}

void print_pair_data(const PairData &data)
{
    const double bytes = data.prims.size() * sizeof(PrimPair) + data.hermite_E.size() * sizeof(double) +
                         data.pairs.size() * sizeof(ShellPair);
    printf("pair screening (threshold %.0e): %zu of %zu primitive pairs kept (%.1f%% dropped), "
           "%zu of %zu shell pairs kept; pair data %.2f MB\n",
           PRIM_PAIR_THRESHOLD, data.prims.size(), data.all_prim_pairs,
           100.0 * (1.0 - (double)data.prims.size() / data.all_prim_pairs), data.pairs.size(), data.all_shell_pairs,
           bytes / 1e6);
    const int *n = data.class_offset;
    printf("pair classes: %d ss, %d ps, %d pp, %d ds, %d dp, %d dd shell pairs\n", n[1] - n[0], n[2] - n[1],
           n[3] - n[2], n[4] - n[3], n[5] - n[4], n[6] - n[5]);
}

std::vector<AuxBatch> plan_aux_batches(const System &sys, int max_functions)
{
    // Batches are cut from the last shell backwards, so every batch is as full
    // as the shells allow except the first one, which takes the remainder.
    std::vector<AuxBatch> batches;
    int end = (int)sys.aux_shells.size();
    while (end > 0) {
        AuxBatch batch;
        batch.shell_end = end;
        batch.p1 = sys.aux_shells[end - 1].offset + ncart(sys.aux_shells[end - 1].l);
        int begin = end - 1;
        while (begin > 0 && batch.p1 - sys.aux_shells[begin - 1].offset <= max_functions)
            --begin;
        batch.shell_begin = begin;
        batch.p0 = sys.aux_shells[begin].offset;
        // Shells are sorted by l, so each l is one contiguous range of the batch.
        for (int l = 0; l <= LMAX_AUX + 1; ++l)
            batch.l_offset[l] = std::min(std::max(sys.aux_l_offset[l], begin), end);
        batches.push_back(batch);
        end = begin;
    }
    std::reverse(batches.begin(), batches.end());
    return batches;
}
