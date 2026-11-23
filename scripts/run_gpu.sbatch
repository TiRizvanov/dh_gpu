#!/bin/bash
# Runs dh_gpu on every system in data/ on one V100 node.
# Build on the head node first (make), then from the repository root:
#   sbatch scripts/run_gpu.sbatch
#SBATCH --job-name=dh_gpu
#SBATCH --output=dh_gpu_%j.out
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00

set -euo pipefail

for system in data/*/; do
    ./dh_gpu "$system" --repeat 3
    echo
done
