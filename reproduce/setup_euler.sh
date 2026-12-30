#!/usr/bin/env bash
# One-time setup script for the Euler CPU cluster (run on a login node before sbatch).
#
# Usage (from repository root on Euler):
#   ./reproduce/setup_euler.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${HPCAGENT_VENV:-$HOME/hpcagent-bench}"

echo "=============================================================================="
echo "HPCAgent-Bench Euler Setup"
echo "=============================================================================="
echo "Repository root: $REPO_ROOT"
echo "Virtualenv dir:  $VENV_DIR"

# 1. Load required Euler modules
if ! command -v module >/dev/null 2>&1 && [[ -f /etc/profile.d/modules.sh ]]; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh
fi
if command -v module >/dev/null 2>&1; then
    module load stack/2024-06 gcc/12.2.0 python/3.12.8
    module load openmpi 2>/dev/null || true
fi

# 2. Create (or reuse) the Python virtual environment
if [[ ! -d "$VENV_DIR" ]]; then
    echo "--> Creating Python venv at $VENV_DIR..."
    python -m venv "$VENV_DIR"
else
    echo "--> Reusing existing Python venv at $VENV_DIR."
fi
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

# 3. Install directly from this repository checkout (no external PyPI hpcagent-bench pin)
echo "--> Installing hpcagent-bench directly from checked-out repository..."
pip install --upgrade pip
pip install -e "${REPO_ROOT}/agent" -e "${REPO_ROOT}"

# 4. Pre-cache SuiteSparse matrices on the login node (compute nodes may lack outbound internet)
echo "--> Pre-caching SuiteSparse matrices for sptrsv_level..."
python - <<'PY'
from hpcagent_bench.support.helpers.sparse.generators import fetch_suitesparse

for matrix in ("Schmid/thermal1", "Um/offshore", "Schmid/thermal2", "Oberwolfach/boneS10"):
    path = fetch_suitesparse(matrix)
    print(f"    Cached: {matrix} -> {path}")
PY

# 5. Sanity checks
echo "--> Verifying installation and required evaluation files..."
for f in \
    "numba_eval.sh" \
    "reproduce/run_euler.sh" \
    "kernels_eval/all_kernels.txt" \
    "kernels_eval/preset_l_kernels.txt"; do
    if [[ ! -f "${REPO_ROOT}/${f}" ]]; then
        echo "ERROR: Required file missing: ${REPO_ROOT}/${f}" >&2
        exit 1
    fi
done

chmod +x "${REPO_ROOT}/numba_eval.sh" "${REPO_ROOT}/reproduce/run_euler.sh"
python -c "import hpcagent_bench, numba, numpy, scipy; print('    OK: hpcagent_bench=%s, numba=%s, numpy=%s' % (getattr(hpcagent_bench, '__version__', 'editable'), numba.__version__, numpy.__version__))"
command -v hpcagent-bench >/dev/null

echo "=============================================================================="
echo "Euler setup complete! Next, submit the Numba baseline job:"
echo "  sbatch reproduce/run_euler.sh"
echo "=============================================================================="
