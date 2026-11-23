#!/bin/bash
# Builds dh_gpu exactly as committed at <commit>, into bench/<short id>/,
# for scripts/compare_gpu.sbatch. Run on the head node from the repository root:
#   scripts/build_at.sh HEAD~1
set -euo pipefail

commit=$(git rev-parse --short "${1:?usage: scripts/build_at.sh <commit>}")
dir=bench/$commit
if [[ -x $dir/dh_gpu ]]; then
    echo "$dir/dh_gpu"
    exit 0
fi
rm -rf "$dir"
mkdir -p "$dir"
git archive "$commit" src Makefile | tar -x -C "$dir"
make -C "$dir" dh_gpu > /dev/null
echo "$dir/dh_gpu"
