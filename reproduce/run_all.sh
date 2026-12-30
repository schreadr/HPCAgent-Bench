#!/usr/bin/env bash
#SBATCH --job-name=hpcagent-full-eval
#SBATCH -A dphpc
#SBATCH --gpus=5060ti:1
#SBATCH --time=08:00:00
#SBATCH --output=hpcagent_full_eval_%j.out
#SBATCH --error=hpcagent_full_eval_%j.err
#
# Full GPU evaluation Slurm batch script for the student cluster.
# Automatically extracts the Euler Numba baseline zip archive (if present),
# then runs Triton evaluation, GPU library comparison + combined speedup plot
# (Numba baseline + GPU Lib/CUDA + Triton), DB merge, NCU roofline profiling,
# artifact system-info capture, and final zipping.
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

# Auto-extract Euler Numba baseline zip archive when present
NUMBA_ZIP_PATH=""
for zcand in \
    "${NUMBA_ZIP:-}" \
    "${REPO_ROOT}/results/numba_baseline_XL_fp32-if-allowed.zip" \
    "${REPO_ROOT}/numba_baseline_XL_fp32-if-allowed.zip"; do
    if [[ -n "$zcand" && -f "$zcand" ]]; then
        NUMBA_ZIP_PATH="$zcand"
        break
    fi
done

if [[ -n "$NUMBA_ZIP_PATH" ]]; then
    echo "--> Extracting Numba baseline archive: $NUMBA_ZIP_PATH"
    python3 - "$NUMBA_ZIP_PATH" "$REPO_ROOT" <<'PY'
import pathlib, sys, zipfile

zip_path = pathlib.Path(sys.argv[1]).resolve()
repo_root = pathlib.Path(sys.argv[2]).resolve()

with zipfile.ZipFile(zip_path, "r") as zf:
    for info in zf.infolist():
        if info.is_dir():
            continue
        rel = pathlib.Path(info.filename)
        # Guard against path traversal; place bare files into results/
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unsafe zip entry: {info.filename}")
        dest = (repo_root / rel) if len(rel.parts) > 1 else (repo_root / "results" / rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info, "r") as src, dest.open("wb") as dst:
            dst.write(src.read())
        print(f"  extracted -> {dest.relative_to(repo_root)}")
PY
fi

NUMBA_DB_PATH="${NUMBA_DB:-results/numba_XL_fp32-if-allowed.db}"
if [[ ! -f "$NUMBA_DB_PATH" ]]; then
    echo "ERROR: Numba baseline DB not found at '$NUMBA_DB_PATH'." >&2
    echo "Copy results/numba_baseline_XL_fp32-if-allowed.zip from Euler into results/ first." >&2
    exit 1
fi

# shellcheck disable=SC1091
source "${REPO_ROOT}/node_setup.sh"

./run_full_eval.sh \
    --numba-db "$NUMBA_DB_PATH" \
    --file all_kernels.txt \
    --preset-l-file preset_l_kernels.txt \
    --roofline-file rooflining/benchmarks_all_kernels.txt \
    -p XL -r 10 -d fp32-if-allowed \
    --clean-triton-db --rebuild-libs \
    "$@"
