#!/usr/bin/env bash
#SBATCH --job-name=numba-baseline
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --sockets-per-node=1
#SBATCH --hint=nomultithread
#SBATCH --mem-per-cpu=2G
#SBATCH --time=24:00:00
#SBATCH --output=numba-baseline-%j.out
#
# Full Numba CPU baseline Slurm batch script for Euler.
# Runs all kernels at XL (with preset_l_kernels.txt forced to L) with a 1-hour
# per-kernel timeout, collects artifact system metadata, and packages a single
# zip archive ready to transfer to the student cluster.
#
# Submit from the repository root on Euler:
#   sbatch reproduce/run_euler.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"

REPO_ROOT=""
for cand in "$SUBMIT_DIR" "$(cd "$SUBMIT_DIR/.." 2>/dev/null && pwd || true)" "$(cd "$SCRIPT_DIR/.." && pwd)" "$PWD"; do
    if [[ -n "$cand" && -f "$cand/numba_eval.sh" ]]; then
        REPO_ROOT="$cand"
        break
    fi
done

if [[ -z "$REPO_ROOT" ]]; then
    echo "ERROR: Could not locate HPCAgent-Bench repository root containing numba_eval.sh." >&2
    exit 1
fi

cd "$REPO_ROOT"

PRESET="XL"
DATATYPE="fp32-if-allowed"
ZIP_OUT="${REPO_ROOT}/results/numba_baseline_${PRESET}_${DATATYPE}.zip"

set +e
./numba_eval.sh \
    --file all_kernels.txt \
    --preset-l-file preset_l_kernels.txt \
    -p "$PRESET" -r 10 -t 3600 -d "$DATATYPE" \
    "$@"
RC_NUMBA=$?
set -e

echo
echo "=============================================================================="
echo "Packaging Numba baseline archive -> $ZIP_OUT"
echo "=============================================================================="

mkdir -p "${REPO_ROOT}/results"
rm -f "$ZIP_OUT"

python3 - "$REPO_ROOT" "$ZIP_OUT" "$PRESET" "$DATATYPE" <<'PY'
import pathlib, sys, zipfile

repo = pathlib.Path(sys.argv[1]).resolve()
zip_out = pathlib.Path(sys.argv[2]).resolve()
preset = sys.argv[3]
datatype = sys.argv[4]

candidates = [
    repo / "results" / f"numba_{preset}_{datatype}.db",
    repo / "results" / f"numba_{preset}_{datatype}_system_info.md",
    repo / "results" / f"numba_{preset}_{datatype}_system_info.json",
]
log_dir = repo / "eval_logs"
if log_dir.is_dir():
    candidates.extend(sorted(log_dir.glob("*_numba.log")))

added = 0
with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in candidates:
        if p.is_file():
            arc = p.relative_to(repo).as_posix()
            zf.write(p, arc)
            added += 1
            print(f"  + {arc}")

print(f"Archived {added} file(s) -> {zip_out}")
PY

echo "Move this archive to results/ on the student cluster, then run:"
echo "  sbatch reproduce/run_all.sh"
echo "=============================================================================="

exit "$RC_NUMBA"
