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
if [[ -z "${SSL_CERT_FILE:-}" ]]; then
    for _ca in /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/certs/ca-certificates.crt /etc/ssl/cert.pem; do
        if [[ -f "$_ca" ]]; then
            export SSL_CERT_FILE="$_ca"
            break
        fi
    done
    if [[ -z "${SSL_CERT_FILE:-}" ]]; then
        _certifi="$(uv run python -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"
        [[ -n "$_certifi" && -f "$_certifi" ]] && export SSL_CERT_FILE="$_certifi"
    fi
fi

uv run python - <<'PY'
import shutil, subprocess, tarfile, tempfile
from pathlib import Path
from hpcagent_bench.support.helpers.sparse.generators import (
    SuiteSparseUnavailable,
    cache_dir,
    fetch_suitesparse,
)

FALLBACK_MIRRORS = (
    "https://www.cise.ufl.edu/research/sparse/MM",
    "https://sparse.vanderbilt.edu/MM",
)

def ensure_matrix(matrix: str) -> Path:
    try:
        return fetch_suitesparse(matrix)
    except SuiteSparseUnavailable as exc:
        print(f"    [warn] Python urllib fetch failed for {matrix} ({exc}); trying curl fallback...")
    group, name = matrix.split("/", 1)
    ss_dir = cache_dir() / "suitesparse"
    extracted = ss_dir / name
    mtx_path = extracted / f"{name}.mtx"
    if mtx_path.exists():
        return mtx_path
    if not shutil.which("curl"):
        raise RuntimeError(f"Could not download {matrix} and 'curl' is not available.")
    staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=ss_dir))
    try:
        tarball = staging / f"{name}.tar.gz"
        for root in FALLBACK_MIRRORS:
            url = f"{root}/{group}/{name}.tar.gz"
            res = subprocess.run(["curl", "-fSL", "--retry", "3", "-o", str(tarball), url], check=False)
            if res.returncode == 0 and tarball.exists() and tarball.stat().st_size > 0:
                break
        else:
            raise RuntimeError(f"All mirrors failed for {matrix} (also check system CA certs or pre-seed {ss_dir}).")
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall(staging, filter="data")
        if not (staging / name / f"{name}.mtx").exists():
            raise RuntimeError(f"Archive for {matrix} did not contain {name}.mtx")
        (staging / name).replace(extracted)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return mtx_path

for matrix in ("Schmid/thermal1", "Um/offshore", "Schmid/thermal2", "Oberwolfach/boneS10"):
    path = ensure_matrix(matrix)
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
