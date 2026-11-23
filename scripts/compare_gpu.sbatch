#!/bin/bash
# Times two builds of dh_gpu on the same V100 node for a log.txt entry
# (README.md, "Workflow"): the previous best and the candidate, alternating
# per system so both see the same node state. Build both on the head node
# first (scripts/build_at.sh <commit>), then from the repository root:
#   sbatch scripts/compare_gpu.sbatch bench/<old>/dh_gpu bench/<new>/dh_gpu [system dir ...]
# Default systems: water8 and water16.
#SBATCH --job-name=dh_compare
#SBATCH --output=dh_compare_%j.out
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --time=00:30:00

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch scripts/compare_gpu.sbatch <old dh_gpu> <new dh_gpu> [system dir ...]" >&2
    exit 2
fi
OLD=$1
NEW=$2
shift 2
if [[ $# -eq 0 ]]; then
    set -- data/water8_def2svp_b2plyp data/water16_def2svp_b2plyp
fi

echo "node $(hostname)"
for system in "$@"; do
    for binary in "$OLD" "$NEW"; do
        echo "$binary"
        "$binary" "$system" --repeat 3 | sed -n '/^time in ms/,/^  total/p;/^RESULT/p'
    done
done
