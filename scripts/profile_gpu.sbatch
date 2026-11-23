#!/bin/bash
# Profiles one run: Nsight Systems on the whole PT2 build (every kernel and
# cuBLAS call), Nsight Compute on chosen kernels. From the repository root,
# after make:
#   sbatch scripts/profile_gpu.sbatch [system dir] [tag] [kernel regex] [launch count]
#   sbatch scripts/profile_gpu.sbatch data/water4_def2svp_b2plyp v1
#   sbatch scripts/profile_gpu.sbatch data/water16_def2svp_b2plyp v1 'deriv3c_kernel<2, 1, 1>' 1
# Reports: reports/<tag>_<system>.nsys-rep and .ncu-rep (tag defaults to the
# commit hash). Existing reports are never overwritten. The kernel regex is
# matched against the demangled name; the default takes the first launches
# of the three-center and amplitude kernels. The full Nsight Compute set
# replays each kernel about 40 times; keep the launch count low and the
# system small (water4), or raise the time limit with sbatch --time.
#SBATCH --job-name=dh_profile
#SBATCH --output=dh_profile_%j.out
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00

set -euo pipefail

CUDA_BIN=${CUDA_HOME:-/usr/local/cuda}/bin
SYSTEM=${1:-data/water4_def2svp_b2plyp}
TAG=${2:-$(git rev-parse --short HEAD)}
KERNELS=${3:-deriv3c_kernel|int3c_kernel|amplitudes_kernel}
LAUNCHES=${4:-12}
REPORT=reports/${TAG}_$(basename "$SYSTEM")
mkdir -p reports

"$CUDA_BIN/nsys" profile --trace=cuda,cublas --stats=true -o "$REPORT" ./dh_gpu "$SYSTEM" --repeat 1
"$CUDA_BIN/ncu" --kernel-name-base demangled --kernel-name regex:"$KERNELS" --launch-count "$LAUNCHES" --set full \
    -o "$REPORT" ./dh_gpu "$SYSTEM" --repeat 1
