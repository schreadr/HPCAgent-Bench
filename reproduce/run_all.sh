#!/usr/bin/env bash
#SBATCH --job-name=hpcagent-full-eval
#SBATCH -A dphpc
#SBATCH --gpus=5060ti:1
#SBATCH --time=08:00:00
#SBATCH --output=hpcagent_full_eval_%j.out
#SBATCH --error=hpcagent_full_eval_%j.err
#
# Full GPU evaluation Slurm batch script for the student cluster.
# Runs Triton evaluation, GPU library comparison + combined speedup plot
# (Numba baseline + GPU Lib/CUDA + Triton), DB merge, NCU roofline profiling
# (with NCU_SAMPLES_PER_KERNEL=5), artifact system-info capture, and zipping.
#
# Submit from the repository root:
#   sbatch reproduce/run_all.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"

REPO_ROOT=""
for cand in "$SUBMIT_DIR" "$(cd "$SUBMIT_DIR/.." 2>/dev/null && pwd || true)" "$(cd "$SCRIPT_DIR/.." && pwd)" "$PWD"; do
    if [[ -n "$cand" && -f "$cand/run_full_eval.sh" ]]; then
        REPO_ROOT="$cand"
        break
    fi
done

if [[ -z "$REPO_ROOT" ]]; then
    echo "ERROR: Could not locate HPCAgent-Bench repository root containing run_full_eval.sh." >&2
    exit 1
fi

cd "$REPO_ROOT"

# shellcheck disable=SC1091
source "${REPO_ROOT}/node_setup.sh"
export NCU_SAMPLES_PER_KERNEL="${NCU_SAMPLES_PER_KERNEL:-5}"

./run_full_eval.sh \
    --numba-db "${NUMBA_DB:-results/numba_XL_fp32-if-allowed.db}" \
    --file all_kernels.txt \
    --preset-l-file preset_l_kernels.txt \
    --roofline-file rooflining/benchmarks_all_kernels.txt \
    -p XL -r 10 -d fp32-if-allowed \
    --clean-triton-db --rebuild-libs \
    "$@"
