#!/bin/bash
# CPU baselines on one GPU node with all 80 hardware threads
# (README.md, "CPU baselines"): dh_cpu, our C++ reference, dh_cpu_blas (the
# same with BLAS and LAPACK) if it is built, and tools/pyscf_baseline.py,
# PySCF's DF-MP2 energy and the NumPy reference.
# Build on the head node first (make dh_cpu, and .venv with pyscf==2.14.0),
# then from the repository root, on the node of the GPU run to compare with:
#   sbatch --nodelist=gpu1 scripts/run_cpu.sbatch [system dir ...]
#SBATCH --job-name=dh_cpu
#SBATCH --output=dh_cpu_%j.out
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --exclusive
#SBATCH --time=01:00:00

set -euo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-80}
export MKL_THREADING_LAYER=GNU  # MKL threads on the OpenMP runtime of dh_cpu_blas
echo "node $(hostname), $OMP_NUM_THREADS threads"
for system in "${@:-data/water16_def2svp_b2plyp}"; do
    ./dh_cpu "$system"
    if [[ -x ./dh_cpu_blas ]]; then
        ./dh_cpu_blas "$system"
    fi
    .venv/bin/python tools/pyscf_baseline.py "$(basename "$system")"
    echo
done
