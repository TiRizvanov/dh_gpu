#!/bin/bash
# Times the versions of log.txt on one node for a summary table: the dh_gpu
# builds of the given commits (scripts/build_at.sh) on one system, then the
# CPU baselines on the same node: dh_cpu as of the first commit and as of the
# working tree (it shares the integral headers, so it gains from some GPU
# versions too), and tools/pyscf_baseline.py. Build first on the head node
# (scripts/build_at.sh <commit> for each, make -C bench/<first> dh_cpu,
# make dh_cpu), then from the repository root:
#   sbatch --nodelist=gpu2 scripts/versions_table.sbatch data/water16_def2svp_b2plyp <commit> ...
#SBATCH --job-name=dh_versions
#SBATCH --output=dh_versions_%j.out
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --time=02:00:00

set -euo pipefail

system=$1
shift
echo "node $(hostname)"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,temperature.gpu --format=csv,noheader
for commit in "$@"; do
    echo "== dh_gpu $commit"
    "bench/$commit/dh_gpu" "$system" --repeat 3 | sed -n '/^time in ms/,/^  total/p;/^RESULT/p'
done
nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-80}
for cpu in "bench/$1/dh_cpu" ./dh_cpu; do
    echo "== $cpu, $OMP_NUM_THREADS threads"
    "$cpu" "$system" | sed -n '/^time in ms/,/^  total/p;/^RESULT/p'
done
echo "== tools/pyscf_baseline.py"
.venv/bin/python tools/pyscf_baseline.py "$(basename "$system")"
