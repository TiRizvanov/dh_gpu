#!/bin/bash
# Correctness checks of the GPU code, for the first build and after any
# change to the memory layout or the batching. From the repository root,
# after make and make dh_gpu_debug:
#   sbatch scripts/check_gpu.sbatch
# 1. Every small system with one auxiliary batch and with many (the batch
#    loops and the gather/scatter copies run many times).
# 2. compute-sanitizer memcheck (with leak check) and initcheck on the
#    smallest systems with the debug build, and racecheck (shared memory of
#    the amplitude kernel and the block sums) on the smallest one.
#SBATCH --job-name=dh_check
#SBATCH --output=dh_check_%j.out
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00

set -euo pipefail

CUDA_BIN=${CUDA_HOME:-/usr/local/cuda}/bin
SMALL_SYSTEMS="data/water1_def2svp_mp2 data/water1_def2svp_b2plyp data/water4_def2svp_b2plyp"

for system in $SMALL_SYSTEMS; do
    ./dh_gpu "$system" --repeat 1 | tail -n 1
    ./dh_gpu "$system" --repeat 1 --batch-mb 0.05 | tail -n 1
done

for system in data/water1_def2svp_mp2 data/water1_def2svp_b2plyp; do
    "$CUDA_BIN/compute-sanitizer" --tool memcheck --leak-check full --error-exitcode 1 \
        ./dh_gpu_debug "$system" --repeat 1 --batch-mb 0.05 | tail -n 3
    "$CUDA_BIN/compute-sanitizer" --tool initcheck --error-exitcode 1 \
        ./dh_gpu_debug "$system" --repeat 1 | tail -n 3
done
"$CUDA_BIN/compute-sanitizer" --tool racecheck --error-exitcode 1 \
    ./dh_gpu_debug data/water1_def2svp_mp2 --repeat 1 | tail -n 3
