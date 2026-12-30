#!/usr/bin/env bash
# One-time setup script for the student GPU cluster (run on a login node before sbatch).
#
# Usage (from repository root on the student cluster):
#   ./reproduce/setup_student.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: 'uv' not found on PATH. Install uv first (https://docs.astral.sh/uv/)." >&2
    exit 1
fi

ARCH="$(uname -m)"
if [[ "$ARCH" == "aarch64" ]]; then
    export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-.venv-arm64}"
else
    export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-.venv-x86}"
fi

echo "=============================================================================="
echo "HPCAgent-Bench Student Cluster Setup"
echo "=============================================================================="
echo "Repository root: $REPO_ROOT"
echo "Architecture:    $ARCH"
echo "UV environment:  $UV_PROJECT_ENVIRONMENT"

# 1. Sync exact locked GPU environment from pyproject.toml + uv.lock
echo "--> Installing locked NVIDIA GPU environment (uv sync --frozen --extra nvgpu)..."
uv sync --frozen --extra nvgpu

# 2. Pre-cache SuiteSparse matrices on the login node (compute nodes may lack outbound internet)
echo "--> Pre-caching SuiteSparse matrices for sptrsv_level..."
uv run python - <<'PY'
from hpcagent_bench.support.helpers.sparse.generators import fetch_suitesparse

for matrix in ("Schmid/thermal1", "Um/offshore", "Schmid/thermal2", "Oberwolfach/boneS10"):
    path = fetch_suitesparse(matrix)
    print(f"    Cached: {matrix} -> {path}")
PY

# 3. Ensure scripts are executable and verify imports
chmod +x \
    "${REPO_ROOT}/node_setup.sh" \
    "${REPO_ROOT}/data.sh" \
    "${REPO_ROOT}/triton_eval.sh" \
    "${REPO_ROOT}/run_full_eval.sh" \
    "${REPO_ROOT}/lib_references/lib_compare_eval.sh" \
    "${REPO_ROOT}/rooflining/profile_roofline.sh" \
    "${REPO_ROOT}/reproduce/run_all.sh"

mkdir -p "${REPO_ROOT}/results"

echo "--> Verifying Python environment..."
uv run python -c "import hpcagent_bench, torch, triton; print('    OK: torch=%s, triton=%s' % (torch.__version__, triton.__version__))"

echo "=============================================================================="
echo "Student cluster setup complete!"
echo "Place results/numba_baseline_XL_fp32-if-allowed.zip from Euler into results/,"
echo "then submit:"
echo "  sbatch reproduce/run_all.sh"
echo "=============================================================================="
