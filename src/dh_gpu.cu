// GPU pipeline and driver: memory, the cuBLAS and cuSOLVER steps and the
// timing. The integral kernels are in int2c.cu and int3c.cu, the elementwise
// kernels in pt2.cu.
// Usage: dh_gpu <system dir> [--repeat N] [--tol X] [--batch-mb M] [--save DIR]
// Run it on a GPU node, e.g. srun --gres=gpu:1 ./dh_gpu data/water16_def2svp_b2plyp

#include "dh_gpu.h"

#include <algorithm>
#include <chrono>
#include <vector>

#include "harness.h"
#include "system.h"

// Memory kept free for cuBLAS and cuSOLVER workspaces and the CUDA context.
constexpr size_t RESERVED_BYTES = 512ull << 20;

// Local memory of the integral kernels: the driver allocates the largest
// stack frame for every thread the device can hold, at the first launch that
// needs it (about 0.8 GB on a V100 for a 4.8 KB frame).
static size_t kernel_local_bytes(const cudaDeviceProp &prop)
{
    return std::max(int2c_local_bytes(), int3c_local_bytes()) * prop.multiProcessorCount *
           prop.maxThreadsPerMultiProcessor;
}

template <typename T>
static T *to_device(const std::vector<T> &h_values)
{
    T *d_values = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_values, std::max<size_t>(1, h_values.size()) * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d_values, h_values.data(), h_values.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d_values;
}

static double *device_doubles(size_t count)
{
    double *d_values = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_values, std::max<size_t>(1, count) * sizeof(double)));
    return d_values;
}

static float *device_floats(size_t count)
{
    float *d_values = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_values, std::max<size_t>(1, count) * sizeof(float)));
    return d_values;
}

// Bytes of the arrays that live through one PT2 build; --mixed replaces the
// FP64 V by FP32 copies of B, V, Tt and Gh.
static size_t persistent_bytes(const System &sys, bool mixed)
{
    const size_t nao = sys.nao, naux = sys.naux, nmo = sys.nmo, nocc = sys.nocc;
    const size_t nact = sys.nact(), nvir = sys.nvir();
    const size_t block = nvir * nact * nvir;
    const size_t doubles = 2 * naux * naux + nocc * nvir * naux + nact * nvir * naux + (mixed ? 2 : 3) * block +
                           nvir * nact * nact + nvir + nact * nact + nvir * nvir + nao * (nact + nvir) +
                           nmo * (nact + nvir) + 3 * sys.natoms + 2;
    const size_t floats = mixed ? nact * nvir * naux + 2 * block + nvir * naux : 0;
    return doubles * sizeof(double) + floats * sizeof(float);
}

// Workspace bytes per auxiliary function of a batch (DeviceData, last block).
static size_t batch_bytes_per_function(const System &sys)
{
    const size_t nao = sys.nao, nocc = sys.nocc, nact = sys.nact(), nvir = sys.nvir();
    return (nao * nao + nocc * nao + nocc * nvir + nao * nact + 2 * nact * nvir + nact * nao) * sizeof(double);
}

// Largest batch: --batch-mb if given (MB of (mu nu|P)), otherwise what fits
// in the free device memory next to the persistent arrays and the reserve.
static int max_batch_functions(const System &sys, const Options &opt, size_t reserved_bytes)
{
    if (opt.batch_mb > 0)
        return std::max(1, (int)(opt.batch_mb * 1e6 / (8.0 * sys.nao * sys.nao)));
    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const size_t needed = persistent_bytes(sys, opt.mixed) + reserved_bytes;
    if (free_bytes <= needed) {
        fprintf(stderr, "Error: %zu MB of device memory free, the persistent arrays alone need %zu MB\n",
                free_bytes >> 20, needed >> 20);
        exit(EXIT_FAILURE);
    }
    const size_t fit = (free_bytes - needed) / batch_bytes_per_function(sys);
    return (int)std::max<size_t>(1, std::min<size_t>(fit, sys.naux));
}

// Copies basis, pair data and orbitals to the GPU and allocates the work
// arrays. Done once per system: the timed builds only compute.
static DeviceData upload_system(const System &sys, const PairData &pair_data, int max_batch, bool mixed)
{
    DeviceData gpu;
    gpu.nao = sys.nao;
    gpu.naux = sys.naux;
    gpu.nmo = sys.nmo;
    gpu.nocc = sys.nocc;
    gpu.nfrozen = sys.nfrozen;
    gpu.nact = sys.nact();
    gpu.nvir = sys.nvir();
    gpu.natoms = sys.natoms;
    gpu.c_os = sys.c_os;
    gpu.c_ss = sys.c_ss;
    gpu.max_batch = max_batch;
    std::copy(pair_data.class_offset, pair_data.class_offset + NPAIR_CLASSES + 1, gpu.class_offset);
    std::copy(sys.aux_l_offset, sys.aux_l_offset + LMAX_AUX + 2, gpu.aux_l_offset);

    gpu.d_shells = to_device(sys.shells);
    gpu.d_pairs = to_device(pair_data.pairs);
    gpu.d_prims = to_device(pair_data.prims);
    gpu.d_hermite_E = to_device(pair_data.hermite_E);
    gpu.d_aux_shells = to_device(sys.aux_shells);
    std::vector<Shell> prim_shells;
    gpu.aux_prim_first.push_back(0);
    for (const Shell &sh : sys.aux_shells) {
        for (int ic = 0; ic < sh.nprim; ++ic) {
            Shell prim = sh;
            prim.nprim = 1;
            prim.prim_offset = sh.prim_offset + ic;
            prim_shells.push_back(prim);
        }
        gpu.aux_prim_first.push_back((int)prim_shells.size());
    }
    gpu.d_aux_prim_shells = to_device(prim_shells);
    gpu.d_aux_exponents = to_device(sys.aux_exponents);
    gpu.d_aux_coefficients = to_device(sys.aux_coefficients);
    gpu.d_mo_coeff = to_device(sys.mo_coeff);
    gpu.d_mo_energy = to_device(sys.mo_energy);

    const size_t nao = gpu.nao, naux = gpu.naux, nmo = gpu.nmo, nocc = gpu.nocc;
    const size_t nact = gpu.nact, nvir = gpu.nvir, np = max_batch;
    const size_t block = nvir * nact * nvir;
    gpu.d_metric = device_doubles(naux * naux);
    gpu.d_B = device_doubles(nocc * nvir * naux);
    gpu.d_gamma3 = device_doubles(nact * nvir * naux);
    gpu.d_gamma2 = device_doubles(naux * naux);
    gpu.mixed = mixed;
    gpu.d_V = mixed ? nullptr : device_doubles(block);
    gpu.d_B32 = mixed ? device_floats(nact * nvir * naux) : nullptr;
    gpu.d_V32 = mixed ? device_floats(block) : nullptr;
    gpu.d_amp_t32 = mixed ? device_floats(block) : nullptr;
    gpu.d_gh32 = mixed ? device_floats(nvir * naux) : nullptr;
    gpu.d_amp = device_doubles(block);
    gpu.d_amp_t = device_doubles(block);
    gpu.d_p_occ_a = device_doubles(nvir * nact * nact);
    gpu.d_ones = to_device(std::vector<double>(nvir, 1.0));
    gpu.d_p_occ = device_doubles(nact * nact);
    gpu.d_p_vir = device_doubles(nvir * nvir);
    gpu.d_X = device_doubles(nao * nact);
    gpu.d_Z = device_doubles(nao * nvir);
    gpu.d_y_occ = device_doubles(nmo * nact);
    gpu.d_y_vir = device_doubles(nmo * nvir);
    gpu.d_grad = device_doubles(3 * (size_t)gpu.natoms);
    gpu.d_energy = device_doubles(2);
    gpu.d_A3 = device_doubles(nao * nao * np);
    gpu.d_Ho = device_doubles(nocc * nao * np);
    gpu.d_Rb = device_doubles(nocc * nvir * np);
    gpu.d_H = device_doubles(nao * nact * np);
    gpu.d_Gb = device_doubles(nact * nvir * np);
    gpu.d_GbT = device_doubles(nact * nvir * np);
    gpu.d_G2 = device_doubles(nact * nao * np);

    CUBLAS_CHECK(cublasCreate(&gpu.cublas));
    CUSOLVER_CHECK(cusolverDnCreate(&gpu.cusolver));
    for (cudaStream_t &stream : gpu.class_streams)
        CUDA_CHECK(cudaStreamCreate(&stream));
    CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(gpu.cusolver, CUBLAS_FILL_MODE_LOWER, gpu.naux, gpu.d_metric,
                                               gpu.naux, &gpu.solver_lwork));
    gpu.d_solver_work = device_doubles(gpu.solver_lwork);
    CUDA_CHECK(cudaMalloc((void **)&gpu.d_info, sizeof(int)));
    return gpu;
}

static void free_device(DeviceData &gpu)
{
    double *arrays[] = {gpu.d_hermite_E, gpu.d_aux_exponents, gpu.d_aux_coefficients, gpu.d_mo_coeff,
                        gpu.d_mo_energy, gpu.d_metric, gpu.d_B, gpu.d_gamma3, gpu.d_gamma2, gpu.d_V, gpu.d_amp,
                        gpu.d_amp_t, gpu.d_p_occ_a, gpu.d_ones, gpu.d_p_occ, gpu.d_p_vir, gpu.d_X, gpu.d_Z,
                        gpu.d_y_occ, gpu.d_y_vir, gpu.d_grad, gpu.d_energy, gpu.d_A3, gpu.d_Ho, gpu.d_Rb, gpu.d_H,
                        gpu.d_Gb, gpu.d_GbT, gpu.d_G2, gpu.d_solver_work};
    for (double *d_array : arrays)
        CUDA_CHECK(cudaFree(d_array));
    CUDA_CHECK(cudaFree(gpu.d_shells));
    CUDA_CHECK(cudaFree(gpu.d_pairs));
    CUDA_CHECK(cudaFree(gpu.d_prims));
    CUDA_CHECK(cudaFree(gpu.d_aux_shells));
    CUDA_CHECK(cudaFree(gpu.d_aux_prim_shells));
    for (float *d_array : {gpu.d_B32, gpu.d_V32, gpu.d_amp_t32, gpu.d_gh32})
        CUDA_CHECK(cudaFree(d_array));
    CUDA_CHECK(cudaFree(gpu.d_info));
    CUBLAS_CHECK(cublasDestroy(gpu.cublas));
    CUSOLVER_CHECK(cusolverDnDestroy(gpu.cusolver));
    for (cudaStream_t stream : gpu.class_streams)
        CUDA_CHECK(cudaStreamDestroy(stream));
}

// GPU time per step from CUDA events on the default stream. A step can be
// opened and closed several times per build (once per batch); its times add.
class StepTimer {
public:
    void begin(Step step)
    {
        step_ = step;
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventRecord(start_));
    }
    void end()
    {
        cudaEvent_t stop;
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(stop));
        marks_.push_back({step_, start_, stop});
    }
    // Waits for the GPU, fills times.ms and destroys the events.
    void collect(StepTimes &times)
    {
        for (const Mark &mark : marks_) {
            CUDA_CHECK(cudaEventSynchronize(mark.stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, mark.start, mark.stop));
            times.ms[mark.step] += ms;
            CUDA_CHECK(cudaEventDestroy(mark.start));
            CUDA_CHECK(cudaEventDestroy(mark.stop));
        }
        marks_.clear();
    }

private:
    struct Mark {
        Step step;
        cudaEvent_t start;
        cudaEvent_t stop;
    };
    Step step_ = STEP_METRIC;
    cudaEvent_t start_ = nullptr;
    std::vector<Mark> marks_;
};

// One PT2 build: the steps of docs/problem.md. Results are downloaded into
// res at the end; everything in between stays on the GPU.
static StepTimes dh_gpu(const System &sys, DeviceData &gpu, const std::vector<AuxBatch> &batches, Results &res)
{
    const int nao = gpu.nao;
    const int naux = gpu.naux;
    const int nmo = gpu.nmo;
    const int nocc = gpu.nocc;
    const int nf = gpu.nfrozen;
    const int nact = gpu.nact;
    const int nvir = gpu.nvir;
    const double *d_c_occ = gpu.d_mo_coeff;
    const double *d_c_act = gpu.d_mo_coeff + nf;
    const double *d_c_vir = gpu.d_mo_coeff + nocc;
    double *d_b_act = gpu.d_B + (size_t)nf * nvir * naux;
    const double one = 1.0;
    const double zero = 0.0;
    const double minus_two = -2.0;
    cublasHandle_t cublas = gpu.cublas;

    StepTimer timer;
    cudaEvent_t total_start, total_stop;
    CUDA_CHECK(cudaEventCreate(&total_start));
    CUDA_CHECK(cudaEventCreate(&total_stop));
    CUDA_CHECK(cudaEventRecord(total_start));

    CUDA_CHECK(cudaMemset(gpu.d_energy, 0, 2 * sizeof(double)));
    CUDA_CHECK(cudaMemset(gpu.d_p_occ_a, 0, (size_t)nvir * nact * nact * sizeof(double)));
    CUDA_CHECK(cudaMemset(gpu.d_p_vir, 0, (size_t)nvir * nvir * sizeof(double)));
    CUDA_CHECK(cudaMemset(gpu.d_X, 0, (size_t)nao * nact * sizeof(double)));
    CUDA_CHECK(cudaMemset(gpu.d_Z, 0, (size_t)nao * nvir * sizeof(double)));
    CUDA_CHECK(cudaMemset(gpu.d_grad, 0, 3 * (size_t)gpu.natoms * sizeof(double)));

    // 1. Metric (P|Q) and its Cholesky factor L, (P|Q) = L L^T. potrf works on
    // column-major storage; (P|Q) is symmetric, so row- and column-major agree,
    // and L ends up in the column-major lower triangle.
    timer.begin(STEP_METRIC);
    metric_gpu(gpu);
    CUSOLVER_CHECK(cusolverDnDpotrf(gpu.cusolver, CUBLAS_FILL_MODE_LOWER, naux, gpu.d_metric, naux,
                                    gpu.d_solver_work, gpu.solver_lwork, gpu.d_info));
    timer.end();

    // 2, 3. (oa|P) batch by batch, then B = L^-1 (oa|P).
    for (const AuxBatch &batch : batches) {
        const int np = batch.p1 - batch.p0;
        timer.begin(STEP_INT3C_B);
        int3c_batch_gpu(gpu, batch);
        timer.end();

        timer.begin(STEP_TRANSFORM_B);
        // The occupied index first, nocc < nvir: Ho[o][(nu p)] = sum_mu C_occ[mu][o] A3[mu][(nu p)].
        gemm_rm(cublas, true, false, nocc, nao * np, nao, 1.0, d_c_occ, nmo, gpu.d_A3, nao * np, 0.0, gpu.d_Ho,
                nao * np);
        // Rb[o][a][p] = sum_nu C_vir[nu][a] Ho[o][nu][p], one product per o
        gemm_rm_batched(cublas, true, false, nvir, np, nao, 1.0, d_c_vir, nmo, 0, gpu.d_Ho, np, (long long)nao * np,
                        0.0, gpu.d_Rb, np, (long long)nvir * np, nocc);
        // B[o][a][p0 + p] = Rb[o][a][p]: nocc * nvir rows of np doubles
        CUDA_CHECK(cudaMemcpy2D(gpu.d_B + batch.p0, (size_t)naux * sizeof(double), gpu.d_Rb, (size_t)np * sizeof(double),
                                (size_t)np * sizeof(double), (size_t)nocc * nvir, cudaMemcpyDeviceToDevice));
        timer.end();
    }
    // Each row (o, a) of B, read column-major as a column of length naux: x <- L^-1 x.
    timer.begin(STEP_TRANSFORM_B);
    CUBLAS_CHECK(cublasDtrsm(cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, naux,
                             nocc * nvir, &one, gpu.d_metric, naux, gpu.d_B, naux));
    timer.end();

    // 4. Pair loop over active i: V_i = B_i B_act^T, amplitudes, Gh_i, P_vir, P_occ. With --mixed
    // the V and Gh products run in FP32 on an FP32 copy of B; amplitudes, energies, P_vir, P_occ
    // and Gh stay FP64.
    timer.begin(STEP_PAIR_LOOP);
    if (gpu.mixed)
        convert_gpu(d_b_act, (size_t)nact * nvir * naux, gpu.d_B32);
    for (int i = 0; i < nact; ++i) {
        double *d_gh_i = gpu.d_gamma3 + (size_t)i * nvir * naux;
        if (gpu.mixed)
            gemm_rm(cublas, false, true, nvir, nact * nvir, naux, 1.0f, gpu.d_B32 + (size_t)i * nvir * naux, naux,
                    gpu.d_B32, naux, 0.0f, gpu.d_V32, nact * nvir);
        else
            gemm_rm(cublas, false, true, nvir, nact * nvir, naux, 1.0, d_b_act + (size_t)i * nvir * naux, naux,
                    d_b_act, naux, 0.0, gpu.d_V, nact * nvir);
        amplitudes_gpu(gpu, sys.mo_energy[nf + i]);
        if (gpu.mixed) {
            gemm_rm(cublas, false, false, nvir, naux, nact * nvir, 1.0f, gpu.d_amp_t32, nact * nvir, gpu.d_B32, naux,
                    0.0f, gpu.d_gh32, naux);
            convert_gpu(gpu.d_gh32, (size_t)nvir * naux, d_gh_i);
        } else {
            gemm_rm(cublas, false, false, nvir, naux, nact * nvir, 1.0, gpu.d_amp_t, nact * nvir, d_b_act, naux, 0.0,
                    d_gh_i, naux);
        }
        gemm_rm(cublas, false, true, nvir, nvir, nact * nvir, 2.0, gpu.d_amp_t, nact * nvir, gpu.d_amp, nact * nvir,
                1.0, gpu.d_p_vir, nvir);
        // P_occ_a[a][j][l] += sum_b Tt[a][j][b] t[a][l][b], one product per a. A single product over
        // k = (a, b) has an nact x nact result, too few output tiles to fill the GPU (5x slower).
        gemm_rm_batched(cublas, false, true, nact, nact, nvir, 1.0, gpu.d_amp_t, nvir, (long long)nact * nvir,
                        gpu.d_amp, nvir, (long long)nact * nvir, 1.0, gpu.d_p_occ_a, nact, (long long)nact * nact,
                        nvir);
    }
    // P_occ = -2 sum_a P_occ_a[a]: P_occ_a read column-major is (nact nact) x nvir.
    CUBLAS_CHECK(cublasDgemv(cublas, CUBLAS_OP_N, nact * nact, nvir, &minus_two, gpu.d_p_occ_a, nact * nact,
                             gpu.d_ones, 1, &zero, gpu.d_p_occ, 1));
    timer.end();

    // 5. Raw auxiliary basis: Gamma = L^-T Gh, and gamma_PQ = sum_ia Gamma^P_ia c^Q_ia with the
    // fitting coefficients c = L^-T B, so gamma = (Gamma^T B) L^-1: a solve with naux right-hand
    // sides instead of one with nact * nvir. Each row of the row-major gamma, read column-major as
    // a column, is x <- L^-T x like the rows of Gamma.
    timer.begin(STEP_BACK_TRANSFORM);
    CUBLAS_CHECK(cublasDtrsm(cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, naux,
                             nact * nvir, &one, gpu.d_metric, naux, gpu.d_gamma3, naux));
    gemm_rm(cublas, true, false, naux, naux, nact * nvir, 1.0, gpu.d_gamma3, naux, d_b_act, naux, 0.0, gpu.d_gamma2,
            naux);
    CUBLAS_CHECK(cublasDtrsm(cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, naux,
                             naux, &one, gpu.d_metric, naux, gpu.d_gamma2, naux));
    timer.end();

    // 6, 7, 8. Gradient pass: the integrals of each batch again, contracted with Gamma. The batches
    // run in reverse order: the first is the last of the B pass, whose integrals (A3) and
    // half-transformed integrals (Ho) are still on the GPU. With one batch nothing is recomputed.
    for (auto batch = batches.rbegin(); batch != batches.rend(); ++batch) {
        const int np = batch->p1 - batch->p0;
        const bool recompute = batch != batches.rbegin();
        if (recompute) {
            timer.begin(STEP_INT3C_GRAD);
            int3c_batch_gpu(gpu, *batch);
            timer.end();
        }

        timer.begin(STEP_TRANSFORM_GRAD);
        double *d_h_act = gpu.d_Ho + (size_t)nf * nao * np;
        if (recompute)
            gemm_rm(cublas, true, false, nact, nao * np, nao, 1.0, d_c_act, nmo, gpu.d_A3, nao * np, 0.0, d_h_act,
                    nao * np);
        // Gb[i][a][p] = Gamma^(p0 + p)_ia
        CUDA_CHECK(cudaMemcpy2D(gpu.d_Gb, (size_t)np * sizeof(double), gpu.d_gamma3 + batch->p0,
                                (size_t)naux * sizeof(double), (size_t)np * sizeof(double), (size_t)nact * nvir,
                                cudaMemcpyDeviceToDevice));
        // G2[i][nu][p] = sum_a C_nu,a Gamma^P_ia, one product per i
        gemm_rm_batched(cublas, false, false, nao, np, nvir, 1.0, d_c_vir, nmo, 0, gpu.d_Gb, np, (long long)nvir * np,
                        0.0, gpu.d_G2, np, (long long)nao * np, nact);
        // X[mu][i] += sum_(a p) (mu a|P) Gamma^P_ia = sum_(nu p) (mu nu|P) G2[i][nu][p]
        gemm_rm(cublas, false, true, nao, nact, nao * np, 1.0, gpu.d_A3, nao * np, gpu.d_G2, nao * np, 1.0, gpu.d_X,
                nact);
        // Z[mu][a] += sum_(i p) (mu i|P) Gamma^P_ia, with (mu i|P) = (i mu|P) from Ho
        swap_leading_axes_gpu(d_h_act, nact, nao, np, gpu.d_H);
        swap_leading_axes_gpu(gpu.d_Gb, nact, nvir, np, gpu.d_GbT);
        gemm_rm(cublas, false, true, nao, nvir, nact * np, 1.0, gpu.d_H, nact * np, gpu.d_GbT, nact * np, 1.0, gpu.d_Z,
                nvir);
        // Gamma^P_mu nu = sum_i C_mu,i G2[i][nu][p], written over the integrals in A3
        gemm_rm(cublas, false, false, nao, nao * np, nact, 1.0, d_c_act, nmo, gpu.d_G2, nao * np, 0.0, gpu.d_A3,
                nao * np);
        timer.end();

        timer.begin(STEP_DERIV_3C);
        deriv3c_batch_gpu(gpu, *batch);
        timer.end();
    }

    // 9. Y = 4 C^T [X Z] and the two-center derivative terms.
    timer.begin(STEP_FINISH);
    gemm_rm(cublas, true, false, nmo, nact, nao, 4.0, gpu.d_mo_coeff, nmo, gpu.d_X, nact, 0.0, gpu.d_y_occ, nact);
    gemm_rm(cublas, true, false, nmo, nvir, nao, 4.0, gpu.d_mo_coeff, nmo, gpu.d_Z, nvir, 0.0, gpu.d_y_vir, nvir);
    deriv2c_gpu(gpu);
    timer.end();

    timer.begin(STEP_DOWNLOAD);
    double h_energy[2];
    res.p_occ.resize((size_t)nact * nact);
    res.p_vir.resize((size_t)nvir * nvir);
    res.y_occ.resize((size_t)nmo * nact);
    res.y_vir.resize((size_t)nmo * nvir);
    res.grad_ns.resize(3 * (size_t)gpu.natoms);
    CUDA_CHECK(cudaMemcpy(h_energy, gpu.d_energy, sizeof(h_energy), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.p_occ.data(), gpu.d_p_occ, res.p_occ.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.p_vir.data(), gpu.d_p_vir, res.p_vir.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.y_occ.data(), gpu.d_y_occ, res.y_occ.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.y_vir.data(), gpu.d_y_vir, res.y_vir.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(res.grad_ns.data(), gpu.d_grad, res.grad_ns.size() * sizeof(double), cudaMemcpyDeviceToHost));
    timer.end();
    CUDA_CHECK(cudaEventRecord(total_stop));
    CUDA_CHECK(cudaEventSynchronize(total_stop));
    res.e_os = h_energy[0];
    res.e_ss = h_energy[1];

    // A failed factorization leaves garbage in L; the check would fail too, but say why.
    int h_info = 0;
    CUDA_CHECK(cudaMemcpy(&h_info, gpu.d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_info != 0) {
        fprintf(stderr, "Error: Cholesky factorization of the auxiliary metric failed (info %d)\n", h_info);
        exit(EXIT_FAILURE);
    }

    StepTimes times;
    timer.collect(times);
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, total_start, total_stop));
    times.total = total_ms;
    CUDA_CHECK(cudaEventDestroy(total_start));
    CUDA_CHECK(cudaEventDestroy(total_stop));
    return times;
}

int main(int argc, char **argv)
{
    Options opt = parse_options(argc, argv, 3);

    System sys;
    load_system(opt.dir, sys);
    // The pair data is built once per system, outside the timed builds.
    const auto setup_start = std::chrono::steady_clock::now();
    PairData pair_data = make_pair_data(sys);
    const double pair_data_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - setup_start).count();
    print_system(sys, (int)pair_data.all_shell_pairs);
    print_pair_data(pair_data);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("device %s (sm_%d%d), %.1f GB\n", prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1e9);
    if (opt.mixed)
        printf("mixed precision: the V and Gh products of the pair loop in FP32\n");

    const auto upload_start = std::chrono::steady_clock::now();
    const size_t reserved_bytes = RESERVED_BYTES + kernel_local_bytes(prop);
    std::vector<AuxBatch> batches = plan_aux_batches(sys, max_batch_functions(sys, opt, reserved_bytes));
    int max_batch = 0;
    for (const AuxBatch &batch : batches)
        max_batch = std::max(max_batch, batch.p1 - batch.p0);
    DeviceData gpu = upload_system(sys, pair_data, max_batch, opt.mixed);
    const double setup_ms =
        pair_data_ms +
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - upload_start).count();
    const size_t array_bytes = persistent_bytes(sys, opt.mixed) + max_batch * batch_bytes_per_function(sys);
    printf("setup (pair data %.1f ms, upload, allocate, handles): %.1f ms; device arrays %.2f GB "
           "(%.2f GB kept free), %zu auxiliary batch%s of up to %d functions\n",
           pair_data_ms, setup_ms, array_bytes / 1e9, reserved_bytes / 1e9, batches.size(),
           batches.size() == 1 ? "" : "es", max_batch);

    Results res;
    std::vector<StepTimes> runs;
    for (int run = 0; run < opt.repeats; ++run) {
        runs.push_back(dh_gpu(sys, gpu, batches, res));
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

    free_device(gpu);
    return check.pass ? 0 : 1;
}
